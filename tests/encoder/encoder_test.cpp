// Text encoder cases (owner WP3). All need a HIP device.
//
// Synthetic (no weights): rmsnorm, qk_norm_rope, rope_table, attention_causal,
// gather_tap, rejects_bad_ids. Each compares a device kernel with a host
// oracle: an emulation of transformers' BF16 rounding where one exists, and a
// float64 oracle without intermediate rounding as a sanity bound.
//
// Real weights (GUFO_IDEOGRAM46_MODEL): smoke (finite features, stacking
// order checked against the per-tap dumps), memory (device memory of the
// loaded tower vs 14.1 GiB), layer_oracle (decoder layers 0, 17, 35 vs a
// float64 CPU oracle built from the same BF16 weights).
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/common/memory.hpp"
#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"
#include "ideogram46/hip/encoder/text_encoder.hpp"
#include "ideogram46/hip/encoder/text_ops.hpp"
#include "ideogram46/loader/weights.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tests/harness/check.hpp"

namespace {
using namespace gufo::models::ideogram46;
namespace fs = std::filesystem;

void RequireDevice() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0)
    ideogram46_test::Skip("no HIP device");
}

float RoundBf16(float v) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  bits = (bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U;
  return std::bit_cast<float>(bits);
}

float Bf16Bits(std::uint16_t b) { return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U); }

std::vector<float> RandomBf16(std::size_t n, std::mt19937& rng, float scale, float offset = 0.0F) {
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<float> v(n);
  for (auto& x : v)
    x = RoundBf16(offset + scale * dist(rng));
  return v;
}

double RelL2(const std::vector<float>& a, const std::vector<double>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

double Cosine(const std::vector<float>& a, const std::vector<double>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    ab += a[i] * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += b[i] * b[i];
  }
  return ab / std::sqrt(std::max(aa * bb, 1e-300));
}

void Report(const std::string& what, double value) {
  std::cout << "  " << what << " = " << value << "\n";
}

// ------------------------------------------------------------ host oracles

// Rows of x [rows, cols]; HF rounding emulated (emulate) or float64.
std::vector<double> RmsNormHost(const std::vector<float>& x, const std::vector<float>& w, int rows,
                                int cols, float eps, bool emulate) {
  std::vector<double> y(x.size());
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    for (int c = 0; c < cols; ++c)
      ss += static_cast<double>(x[r * cols + c]) * x[r * cols + c];
    const double inv = 1.0 / std::sqrt(ss / cols + eps);
    for (int c = 0; c < cols; ++c) {
      const std::size_t i = static_cast<std::size_t>(r) * cols + c;
      y[i] = emulate ? RoundBf16(w[c] * RoundBf16(static_cast<float>(x[i] * inv)))
                     : static_cast<double>(w[c]) * x[i] * inv;
    }
  }
  return y;
}

double InvFreq(int i, double theta) { return std::pow(theta, -static_cast<double>(2 * i) / 128.0); }

// q/k norm + RoPE of one head vector (128) at position p, float64 or HF rounding
// with the given BF16 tables.
void NormRopeHost(const float* x, const float* w, int p, double theta, float eps, bool emulate,
                  const std::vector<float>& cos_t, const std::vector<float>& sin_t, double* out) {
  double ss = 0;
  for (int d = 0; d < 128; ++d)
    ss += static_cast<double>(x[d]) * x[d];
  const double inv = 1.0 / std::sqrt(ss / 128 + eps);
  double y[128];
  for (int d = 0; d < 128; ++d)
    y[d] = emulate ? RoundBf16(w[d] * RoundBf16(static_cast<float>(x[d] * inv)))
                   : static_cast<double>(w[d]) * x[d] * inv;
  for (int d = 0; d < 128; ++d) {
    const int i = d & 63;
    const double rot = d < 64 ? -y[d + 64] : y[d - 64];
    if (emulate) {
      const float c = cos_t[static_cast<std::size_t>(p) * 64 + i];
      const float s = sin_t[static_cast<std::size_t>(p) * 64 + i];
      out[d] = RoundBf16(RoundBf16(static_cast<float>(y[d]) * c) +
                         RoundBf16(static_cast<float>(rot) * s));
    } else {
      const double a = p * InvFreq(i, theta);
      out[d] = y[d] * std::cos(a) + rot * std::sin(a);
    }
  }
}

// Causal GQA attention, head-major q [heads*n, 128], k/v [kv*n, 128];
// output token-major [n, heads*128].
std::vector<double> CausalAttentionHost(const std::vector<float>& q, const std::vector<float>& k,
                                        const std::vector<float>& v, int n, int heads, int kv) {
  std::vector<double> out(static_cast<std::size_t>(n) * heads * 128);
  std::vector<double> p(static_cast<std::size_t>(n));
  for (int h = 0; h < heads; ++h) {
    const int g = h / (heads / kv);
    for (int i = 0; i < n; ++i) {
      double m = -1e300;
      for (int j = 0; j <= i; ++j) {
        double dot = 0;
        for (int d = 0; d < 128; ++d)
          dot += static_cast<double>(q[(static_cast<std::size_t>(h) * n + i) * 128 + d]) *
                 k[(static_cast<std::size_t>(g) * n + j) * 128 + d];
        p[j] = dot / std::sqrt(128.0);
        m = std::max(m, p[j]);
      }
      double sum = 0;
      for (int j = 0; j <= i; ++j) {
        p[j] = std::exp(p[j] - m);
        sum += p[j];
      }
      for (int d = 0; d < 128; ++d) {
        double acc = 0;
        for (int j = 0; j <= i; ++j)
          acc += p[j] * v[(static_cast<std::size_t>(g) * n + j) * 128 + d];
        out[(static_cast<std::size_t>(i) * heads + h) * 128 + d] = acc / sum;
      }
    }
  }
  return out;
}

// Y[n, out] = X[n, in] . W[out, in]^T with W BF16 from the checkpoint, float64,
// threaded over output features.
std::vector<double> MatmulBf16(const std::vector<double>& x, int n, const Weight& w) {
  const int out_f = w.shape[0], in_f = w.shape[1];
  std::vector<double> y(static_cast<std::size_t>(n) * out_f);
  const auto* wb = reinterpret_cast<const std::uint16_t*>(w.data);
  const unsigned threads = std::max(1U, std::min(32U, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      std::vector<double> row(static_cast<std::size_t>(in_f));
      for (int o = static_cast<int>(t); o < out_f; o += static_cast<int>(threads)) {
        for (int c = 0; c < in_f; ++c)
          row[c] = Bf16Bits(wb[static_cast<std::size_t>(o) * in_f + c]);
        for (int r = 0; r < n; ++r) {
          double acc = 0;
          const double* xr = x.data() + static_cast<std::size_t>(r) * in_f;
          for (int c = 0; c < in_f; ++c)
            acc += xr[c] * row[c];
          y[static_cast<std::size_t>(r) * out_f + o] = acc;
        }
      }
    });
  for (auto& th : pool)
    th.join();
  return y;
}

std::vector<double> RmsNormD(const std::vector<double>& x, int rows, int cols, const std::vector<float>& w,
                             double eps) {
  std::vector<double> y(x.size());
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    for (int c = 0; c < cols; ++c)
      ss += x[r * cols + c] * x[r * cols + c];
    const double inv = 1.0 / std::sqrt(ss / cols + eps);
    for (int c = 0; c < cols; ++c)
      y[static_cast<std::size_t>(r) * cols + c] = x[static_cast<std::size_t>(r) * cols + c] * inv * w[c];
  }
  return y;
}

// One Qwen3-VL decoder layer in float64 from the checkpoint's BF16 weights
// (transformers Qwen3VLTextDecoderLayer without intermediate rounding).
std::vector<double> LayerOracle(const Weights& weights, int l, const std::vector<float>& input, int n) {
  using T = TextConfig;
  const std::string p = "text_encoder.language_model.layers." + std::to_string(l) + ".";
  const int H = T::kHidden;
  std::vector<double> x(input.begin(), input.end());
  const auto xn = RmsNormD(x, n, H, weights.ReadFloat(p + "input_layernorm.weight"), T::kRmsEps);
  auto q = MatmulBf16(xn, n, weights.Get(p + "self_attn.q_proj.weight"));
  auto k = MatmulBf16(xn, n, weights.Get(p + "self_attn.k_proj.weight"));
  const auto v = MatmulBf16(xn, n, weights.Get(p + "self_attn.v_proj.weight"));
  const auto qw = weights.ReadFloat(p + "self_attn.q_norm.weight");
  const auto kw = weights.ReadFloat(p + "self_attn.k_norm.weight");
  const auto norm_rope = [&](std::vector<double>& t, int heads, const std::vector<float>& w) {
    for (int r = 0; r < n; ++r)
      for (int h = 0; h < heads; ++h) {
        double* hv = t.data() + (static_cast<std::size_t>(r) * heads + h) * 128;
        double ss = 0;
        for (int d = 0; d < 128; ++d)
          ss += hv[d] * hv[d];
        const double inv = 1.0 / std::sqrt(ss / 128 + T::kRmsEps);
        double y[128];
        for (int d = 0; d < 128; ++d)
          y[d] = hv[d] * inv * w[d];
        for (int d = 0; d < 128; ++d) {
          const double a = r * InvFreq(d & 63, T::kRopeTheta);
          const double rot = d < 64 ? -y[d + 64] : y[d - 64];
          hv[d] = y[d] * std::cos(a) + rot * std::sin(a);
        }
      }
  };
  norm_rope(q, T::kHeads, qw);
  norm_rope(k, T::kKvHeads, kw);
  std::vector<double> attn(static_cast<std::size_t>(n) * H);
  const int rep = T::kHeads / T::kKvHeads;
  std::vector<double> pr(static_cast<std::size_t>(n));
  for (int h = 0; h < T::kHeads; ++h) {
    const int g = h / rep;
    for (int i = 0; i < n; ++i) {
      double m = -1e300;
      for (int j = 0; j <= i; ++j) {
        double dot = 0;
        for (int d = 0; d < 128; ++d)
          dot += q[(static_cast<std::size_t>(i) * T::kHeads + h) * 128 + d] *
                 k[(static_cast<std::size_t>(j) * T::kKvHeads + g) * 128 + d];
        pr[j] = dot / std::sqrt(128.0);
        m = std::max(m, pr[j]);
      }
      double sum = 0;
      for (int j = 0; j <= i; ++j)
        sum += (pr[j] = std::exp(pr[j] - m));
      for (int d = 0; d < 128; ++d) {
        double acc = 0;
        for (int j = 0; j <= i; ++j)
          acc += pr[j] * v[(static_cast<std::size_t>(j) * T::kKvHeads + g) * 128 + d];
        attn[(static_cast<std::size_t>(i) * T::kHeads + h) * 128 + d] = acc / sum;
      }
    }
  }
  const auto o = MatmulBf16(attn, n, weights.Get(p + "self_attn.o_proj.weight"));
  std::vector<double> h(x.size());
  for (std::size_t i = 0; i < h.size(); ++i)
    h[i] = x[i] + o[i];
  const auto hn = RmsNormD(h, n, H, weights.ReadFloat(p + "post_attention_layernorm.weight"), T::kRmsEps);
  const auto g = MatmulBf16(hn, n, weights.Get(p + "mlp.gate_proj.weight"));
  const auto u = MatmulBf16(hn, n, weights.Get(p + "mlp.up_proj.weight"));
  std::vector<double> a(g.size());
  for (std::size_t i = 0; i < a.size(); ++i)
    a[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
  const auto down = MatmulBf16(a, n, weights.Get(p + "mlp.down_proj.weight"));
  for (std::size_t i = 0; i < h.size(); ++i)
    h[i] += down[i];
  return h;
}

// A template-shaped sequence of valid ids: <|im_start|> user \n, eight
// ordinary vocabulary ids, <|im_end|> \n <|im_start|> assistant \n. These
// cases need valid ids, not the tokenization of any particular text.
const std::vector<std::int32_t> kPromptIds = {151644, 872, 198, 32, 2518, 23268, 389, 264, 22360,
                                              1965, 151645, 198, 151644, 77091, 198};

struct TempDir {
  fs::path path;
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("ideogram46-encoder-" + std::to_string(rd()) + std::to_string(rd()));
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

}  // namespace

// ------------------------------------------------------------- synthetic

IDEOGRAM46_CASE(encoder, rmsnorm) {
  RequireDevice();
  std::mt19937 rng(5);
  const int rows = 7, cols = TextConfig::kHidden;
  auto x = RandomBf16(static_cast<std::size_t>(rows) * cols, rng, 2.0F);
  x[3] = 300.0F;  // an outlier channel, as the real residual stream has
  const auto w = RandomBf16(cols, rng, 0.2F, 1.0F);
  hip::Runtime rt(nullptr);
  const auto out = rt.Download(hip::text::RmsNorm(rt, rt.Upload(x, rows, cols), rt.Upload(w, 1, cols),
                                                  TextConfig::kRmsEps));
  const double emu = RelL2(out, RmsNormHost(x, w, rows, cols, TextConfig::kRmsEps, true));
  const double f64 = RelL2(out, RmsNormHost(x, w, rows, cols, TextConfig::kRmsEps, false));
  Report("rel L2 vs HF-rounding emulation", emu);
  Report("rel L2 vs float64", f64);
  CHECK(emu <= 1e-3);
  CHECK(f64 <= 6e-3);
}

IDEOGRAM46_CASE(encoder, rope_table) {
  // BF16 tables from float32 angles vs exact float64 cos/sin: at most one
  // BF16 rounding step (2^-8) plus the float32 angle error (p * 2^-24).
  const int rows = TextConfig::kMaxTokens;
  const auto c = hip::text::RopeTableHost(rows, TextConfig::kRopeTheta, false);
  const auto s = hip::text::RopeTableHost(rows, TextConfig::kRopeTheta, true);
  double worst = 0;
  for (int p = 0; p < rows; ++p)
    for (int i = 0; i < 64; ++i) {
      const double a = p * InvFreq(i, TextConfig::kRopeTheta);
      const double bound = std::ldexp(1.0, -8) + p * std::ldexp(1.0, -23);
      const double ec = std::fabs(c[p * 64 + i] - std::cos(a));
      const double es = std::fabs(s[p * 64 + i] - std::sin(a));
      worst = std::max(worst, std::max(ec, es) / bound);
    }
  Report("worst error / bound", worst);
  CHECK(worst <= 1.0);
  CHECK_EQ(c[0], 1.0F);
  CHECK_EQ(s[0], 0.0F);
}

IDEOGRAM46_CASE(encoder, mrope_table) {
  // Interleaved sections 24, 20, 20: t at 0, 3, ..., 57 and 60..63, h at
  // 1, 4, ..., 58 and w at 2, 5, ..., 59.
  const std::vector<Position3> positions{{3, 50, 700}};
  const auto c = hip::text::RopeTableHost(positions, TextConfig::kRopeTheta, false);
  CHECK_EQ(c.size(), 64U);
  int per_axis[3] = {0, 0, 0};
  for (int i = 0; i < 64; ++i) {
    const int axis = i >= 60 ? 0 : i % 3;
    ++per_axis[axis];
    CHECK_NEAR(c[static_cast<std::size_t>(i)],
               std::cos(positions[0][static_cast<std::size_t>(axis)] *
                        InvFreq(i, TextConfig::kRopeTheta)),
               5e-3);
  }
  CHECK_EQ(per_axis[0], 24);
  CHECK_EQ(per_axis[1], 20);
  CHECK_EQ(per_axis[2], 20);
}

IDEOGRAM46_CASE(encoder, lora_delta) {
  RequireDevice();
  std::mt19937 rng(11);
  hip::Runtime rt(nullptr);
  const int in = 256, out = 384, rank = 8;
  for (const int rows : {1, 70}) {
    const auto x = RandomBf16(static_cast<std::size_t>(rows) * in, rng, 1.0F);
    const auto base = RandomBf16(static_cast<std::size_t>(rows) * out, rng, 2.0F);
    const auto a = RandomBf16(static_cast<std::size_t>(rank) * in, rng, 0.1F);
    const auto b = RandomBf16(static_cast<std::size_t>(out) * rank, rng, 0.1F);
    hip::Matrix y = rt.Upload(base, rows, out);
    hip::AddLora(rt, rt.UploadF32(x, rows, in),
                 {rt.UploadF32(a, rank, in), rt.UploadF32(b, out, rank)}, 0.25F, y);
    const auto got = rt.Download(y);
    std::vector<double> want(got.size());
    for (int r = 0; r < rows; ++r)
      for (int o = 0; o < out; ++o) {
        double sum = 0;
        for (int k = 0; k < rank; ++k) {
          double ax = 0;
          for (int i = 0; i < in; ++i)
            ax += static_cast<double>(a[k * in + i]) * x[r * in + i];
          sum += ax * b[o * rank + k];
        }
        want[r * out + o] = base[r * out + o] + 0.25 * sum;
      }
    CHECK(RelL2(got, want) <= 4e-3);
  }
}

IDEOGRAM46_CASE(encoder, gated_product) {
  RequireDevice();
  std::mt19937 rng(12);
  hip::Runtime rt(nullptr);
  const auto gate = RandomBf16(3 * 300, rng, 2.0F);
  const auto up = RandomBf16(3 * 300, rng, 2.0F);
  const auto got =
      rt.Download(hip::GatedProduct(rt, rt.Upload(gate, 3, 300), rt.Upload(up, 3, 300)));
  std::vector<double> want(got.size());
  for (std::size_t i = 0; i < want.size(); ++i)
    want[i] = gate[i] / (1.0 + std::exp(-static_cast<double>(gate[i]))) * up[i];
  CHECK(RelL2(got, want) <= 6e-3);
}

IDEOGRAM46_CASE(encoder, sample_token) {
  const std::vector<float> logits{0.0F, 3.0F, 1.0F, 3.0F, 2.0F};
  CHECK_EQ(hip::SampleToken(logits, {}, 0.9), 1);  // greedy, the first of equals
  SamplingConfig config{1.0F, 3, 1.0F, {}};        // keeps 1, 3 and 4
  CHECK_EQ(hip::SampleToken(logits, config, 0.0), 1);
  CHECK_EQ(hip::SampleToken(logits, config, 0.5), 3);
  CHECK_EQ(hip::SampleToken(logits, config, 0.999999), 4);
  config.top_p = 0.4F;  // the first token alone has 0.422
  CHECK_EQ(hip::SampleToken(logits, config, 0.999999), 1);
}

IDEOGRAM46_CASE(encoder, qk_norm_rope) {
  RequireDevice();
  std::mt19937 rng(7);
  const int rows = TextConfig::kMaxTokens, heads = 2;
  const auto x = RandomBf16(static_cast<std::size_t>(rows) * heads * 128, rng, 1.5F);
  const auto w = RandomBf16(128, rng, 0.3F, 1.0F);
  hip::Runtime rt(nullptr);
  const auto tables = hip::text::MakeRopeTables(rt, rows, TextConfig::kRopeTheta);
  hip::Matrix out_hm = rt.New(heads * rows, 128);
  hip::text::QkNormRope(rt, rt.Upload(x, rows, heads * 128), rt.Upload(w, 1, 128), tables, out_hm,
                        heads, TextConfig::kRmsEps);
  const auto out = rt.Download(out_hm);
  const auto c = hip::text::RopeTableHost(rows, TextConfig::kRopeTheta, false);
  const auto s = hip::text::RopeTableHost(rows, TextConfig::kRopeTheta, true);
  std::vector<double> emu(out.size()), f64(out.size());
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < heads; ++h) {
      const float* xv = x.data() + (static_cast<std::size_t>(r) * heads + h) * 128;
      NormRopeHost(xv, w.data(), r, TextConfig::kRopeTheta, TextConfig::kRmsEps, true, c, s,
                   emu.data() + (static_cast<std::size_t>(h) * rows + r) * 128);
      NormRopeHost(xv, w.data(), r, TextConfig::kRopeTheta, TextConfig::kRmsEps, false, c, s,
                   f64.data() + (static_cast<std::size_t>(h) * rows + r) * 128);
    }
  const double e = RelL2(out, emu), f = RelL2(out, f64);
  Report("rel L2 vs HF-rounding emulation", e);
  Report("rel L2 vs float64", f);
  CHECK(e <= 1e-3);
  CHECK(f <= 1e-2);
}

IDEOGRAM46_CASE(encoder, attention_causal) {
  RequireDevice();
  using T = TextConfig;
  hip::Runtime rt(nullptr);
  for (const int n : {7, 129, 300}) {
    std::mt19937 rng(static_cast<unsigned>(n));
    const auto q = RandomBf16(static_cast<std::size_t>(T::kHeads) * n * 128, rng, 1.0F);
    const auto k = RandomBf16(static_cast<std::size_t>(T::kKvHeads) * n * 128, rng, 1.0F);
    const auto v = RandomBf16(static_cast<std::size_t>(T::kKvHeads) * n * 128, rng, 1.0F);
    std::vector<int> limits(n);
    for (int i = 0; i < n; ++i)
      limits[i] = i + 1;
    const auto lim = rt.UploadRaw(limits.data(), limits.size() * sizeof(int));
    const auto out = rt.Download(rt.Attention(rt.Upload(q, T::kHeads * n, 128),
                                              rt.Upload(k, T::kKvHeads * n, 128),
                                              rt.Upload(v, T::kKvHeads * n, 128), T::kHeads,
                                              T::kKvHeads, n, n, 0, n,
                                              reinterpret_cast<const int*>(lim.data)));
    const auto ref = CausalAttentionHost(q, k, v, n, T::kHeads, T::kKvHeads);
    const double e = RelL2(out, ref);
    Report("n=" + std::to_string(n) + " rel L2 vs float64", e);
    CHECK(e <= 5e-3);
    // Query 0 sees key 0 only: its output is v[0] of its KV head, exactly.
    for (int h = 0; h < T::kHeads; ++h)
      for (int d = 0; d < 128; ++d)
        CHECK_EQ(out[static_cast<std::size_t>(h) * 128 + d],
                 v[(static_cast<std::size_t>(h / (T::kHeads / T::kKvHeads)) * n) * 128 + d]);
  }
}

IDEOGRAM46_CASE(encoder, gather_tap) {
  RequireDevice();
  using T = TextConfig;
  const int rows = 3;
  hip::Runtime rt(nullptr);
  hip::Matrix stacked = rt.New(rows, T::kTapCount * T::kHidden);
  for (int slot = 0; slot < T::kTapCount; ++slot) {
    std::vector<float> src(static_cast<std::size_t>(rows) * T::kHidden);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < T::kHidden; ++c)  // integers below 256: exact in BF16
        src[static_cast<std::size_t>(r) * T::kHidden + c] = static_cast<float>((c % 7) + 16 * slot + r);
    hip::text::GatherTap(rt, rt.Upload(src, rows, T::kHidden), stacked, slot, T::kTapCount);
  }
  const auto out = rt.Download(stacked);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < T::kHidden; ++c)
      for (int slot = 0; slot < T::kTapCount; ++slot)
        CHECK_EQ(out[(static_cast<std::size_t>(r) * T::kHidden + c) * T::kTapCount + slot],
                 static_cast<float>((c % 7) + 16 * slot + r));
}

IDEOGRAM46_CASE(encoder, rejects_bad_ids) {
  RequireDevice();
  hip::Runtime rt(nullptr);  // no weights: the checks run before any load
  hip::TextEncoder encoder(rt);
  const std::vector<std::int32_t> too_long(TextConfig::kMaxTokens + 1, 198);
  const std::vector<std::int32_t> bad_high{151644, TextConfig::kVocab};
  const std::vector<std::int32_t> bad_negative{-1};
  CHECK_THROWS(encoder.Encode(std::span<const std::int32_t>(), {}));
  CHECK_THROWS(encoder.Encode(too_long, {}));
  CHECK_THROWS(encoder.Encode(bad_high, {}));
  CHECK_THROWS(encoder.Encode(bad_negative, {}));
  CHECK(!encoder.Loaded());
}

// ----------------------------------------------------------- real weights

IDEOGRAM46_CASE(encoder, smoke) {
  using T = TextConfig;
  const auto root = ideogram46_test::Context::ModelOrSkip();
  RequireDevice();
  const Weights weights(root);
  hip::Runtime rt(&weights);
  hip::TextEncoder encoder(rt);
  TempDir dir;
  hip::Matrix features;
  {
    StageDump dump(dir.path, {"enc.tap*", "enc.features"});
    const hip::StageObserver observer{&dump};
    features = encoder.Encode(kPromptIds, {}, &observer);
  }
  const int n = static_cast<int>(kPromptIds.size());
  CHECK_EQ(features.rows, n);
  CHECK_EQ(features.cols, T::kTapCount * T::kHidden);
  const auto f = rt.Download(features);
  for (float v : f)
    CHECK(std::isfinite(v));
  // features[p, c * 13 + i] == tap_i[p, c], exactly.
  const DumpCase c(dir.path);
  for (int i = 0; i < T::kTapCount; ++i) {
    const auto tap = c.Read("enc.tap" + std::string(i < 10 ? "0" : "") + std::to_string(i));
    CHECK_EQ(tap.numel(), static_cast<std::int64_t>(n) * T::kHidden);
    for (int p = 0; p < n; ++p)
      for (int ch = 0; ch < T::kHidden; ++ch)
        CHECK_EQ(f[(static_cast<std::size_t>(p) * T::kHidden + ch) * T::kTapCount + i],
                 tap.f32[static_cast<std::size_t>(p) * T::kHidden + ch]);
  }
  // A second encode of the same ids is deterministic.
  const auto again = rt.Download(encoder.Encode(kPromptIds, {}));
  CHECK(again == f);
}

IDEOGRAM46_CASE(encoder, memory) {
  // Acceptance: device memory after the encoder load within 5% of 14.1 GiB
  // (language_model.* only; the visual tower is not indexed, so not loaded).
  const auto root = ideogram46_test::Context::ModelOrSkip();
  RequireDevice();
  const Weights weights(root);
  const double kGiB = 1024.0 * 1024.0 * 1024.0;
  const double expected = 14.1;
  hip::Runtime rt(&weights);
  rt.Trim();
  const auto before = hip::QueryDeviceMemory();
  hip::TextEncoder encoder(rt);
  const auto t0 = std::chrono::steady_clock::now();
  encoder.Load();
  rt.Synchronize();
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rt.Trim();
  const auto after = hip::QueryDeviceMemory();
  const double weights_gib = static_cast<double>(rt.WeightBytes()) / kGiB;
  const double used_gib = (static_cast<double>(before.hip_free) - static_cast<double>(after.hip_free)) / kGiB;
  Report("load seconds", load_s);
  Report("weight bytes (GiB)", weights_gib);
  Report("device used by the load (GiB)", used_gib);
  std::cout << "  before: " << before.Describe() << "\n  after:  " << after.Describe() << "\n";
  CHECK(encoder.Loaded());
  CHECK_EQ(rt.WeightBytes(), weights.GroupBytes("text_encoder.language_model."));
  CHECK(std::fabs(weights_gib - expected) <= 0.05 * expected);
  CHECK(before.hip_valid && after.hip_valid);
  CHECK(std::fabs(used_gib - expected) <= 0.05 * expected);
  encoder.Release();
  CHECK_EQ(rt.WeightBytes(), std::size_t{0});
}

IDEOGRAM46_CASE(encoder, layer_oracle) {
  // Decoder layers 0, 17 and 35 on their real inputs (from an encode of a
  // short prompt) vs a float64 CPU oracle from the same BF16 weights. The
  // output check uses G5's matched-layer threshold (rel L2 <= 0.01); the
  // layer delta (output - input) is checked too, because the residual
  // stream dominates the output norm.
  using T = TextConfig;
  const auto root = ideogram46_test::Context::ModelOrSkip();
  RequireDevice();
  const Weights weights(root);
  hip::Runtime rt(&weights);
  hip::TextEncoder encoder(rt);
  TempDir dir;
  {
    StageDump dump(dir.path, {"enc.embed", "enc.layer*", "enc.tap00", "enc.tap12"});
    const hip::StageObserver observer{&dump};
    (void)encoder.Encode(kPromptIds, {}, &observer);
  }
  const DumpCase c(dir.path);
  const int n = static_cast<int>(kPromptIds.size());
  struct Item {
    int layer;
    std::string input;
    std::string output;  // empty: run Layer() on the device
  };
  for (const Item& item : {Item{0, "enc.embed", "enc.tap00"}, Item{17, "enc.layer17.in", ""},
                           Item{35, "enc.layer35.in", "enc.tap12"}}) {
    const auto in = c.Read(item.input).f32;
    if (item.layer == 0)  // enc.embed is the input of layer 0
      CHECK(in == c.Read("enc.layer00.in").f32);
    std::vector<float> out;
    if (item.output.empty())
      out = rt.Download(encoder.Layer(item.layer, rt.Upload(in, n, T::kHidden)));
    else
      out = c.Read(item.output).f32;
    const auto t0 = std::chrono::steady_clock::now();
    const auto ref = LayerOracle(weights, item.layer, in, n);
    const double oracle_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float> delta(out.size());
    std::vector<double> ref_delta(ref.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
      delta[i] = out[i] - in[i];
      ref_delta[i] = ref[i] - in[i];
    }
    const double rel = RelL2(out, ref), rel_delta = RelL2(delta, ref_delta);
    const std::string tag = "layer " + std::to_string(item.layer);
    Report(tag + " output rel L2", rel);
    Report(tag + " output cosine", Cosine(out, ref));
    Report(tag + " delta rel L2", rel_delta);
    Report(tag + " oracle seconds", oracle_s);
    CHECK(rel <= 0.01);
    CHECK(rel_delta <= 0.05);
  }
}
