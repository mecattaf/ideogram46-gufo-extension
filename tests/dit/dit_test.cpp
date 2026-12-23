// DiT cases (owner WP4). Synthetic kernel oracles (CPU emulation of the
// reference's BF16 rounding sequence, plus an FP64 check for QK norm + MRoPE),
// a host check of the timestep features, and a 12-step loop on the real
// transformer weights (GUFO_IDEOGRAM46_MODEL) that must give finite latents.
// G7 and G8 (matched reference inputs) are `ideogram46_parity dit`.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/hip/dit/dit.hpp"
#include "ideogram46/hip/dit/dit_kernels.hpp"
#include "ideogram46/hip/dit/rope.hpp"
#include "ideogram46/host/noise.hpp"
#include "ideogram46/host/schedule.hpp"
#include "ideogram46/loader/weights.hpp"
#include "tests/dit/rope_oracle.hpp"
#include "tests/harness/check.hpp"

namespace {

using namespace gufo::models::ideogram46;
using namespace gufo::models::ideogram46::hip;
using dit::RoundBf16Host;

float Rb(float x) { return RoundBf16Host(x); }

bool HaveGpu() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

void RequireGpu() {
  if (!HaveGpu())
    ideogram46_test::Skip("no HIP device");
}

std::vector<float> RandomBf16(std::size_t n, float mean, float stddev, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(mean, stddev);
  std::vector<float> v(n);
  for (auto& x : v)
    x = Rb(dist(rng));
  return v;
}

// Distance in BF16 units of the last place between two BF16-representable values.
int UlpDistance(float a, float b) {
  if (a == b)
    return 0;
  const auto key = [](float x) {
    const auto bits = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(x) >> 16);
    return bits < 0x8000 ? bits : 0x8000 - bits;  // sign-magnitude -> ordered
  };
  return std::abs(key(a) - key(b));
}

struct Agreement {
  std::size_t mismatched{0};
  int max_ulp{0};
  double rel_l2{0};
};

Agreement Agree(const std::vector<float>& got, const std::vector<float>& want) {
  Agreement a;
  double num = 0, den = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const int u = UlpDistance(got[i], want[i]);
    a.mismatched += u != 0;
    a.max_ulp = std::max(a.max_ulp, u);
    num += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
    den += static_cast<double>(want[i]) * want[i];
  }
  a.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  return a;
}

// Reductions in the kernels run in a different order (and the CPU mean in
// double), so a few elements may round to a neighbouring BF16 value; values
// next to zero after a mean subtraction may move by two. Anything else is a
// defect.
void CheckEmulated(const char* what, const std::vector<float>& got,
                   const std::vector<float>& want) {
  CHECK_EQ(got.size(), want.size());
  for (float g : got)
    CHECK(std::isfinite(g));
  const auto a = Agree(got, want);
  std::cout << what << ": " << a.mismatched << " of " << got.size()
            << " elements off by <= " << a.max_ulp << " BF16 ulp, rel_l2=" << a.rel_l2 << "\n";
  CHECK(a.max_ulp <= 2);
  CHECK(a.mismatched <= got.size() / 100);
  CHECK(a.rel_l2 <= 1e-3);
}

float RmsInv(const float* x, int n, float eps, float mean = 0) {
  double s = 0;
  for (int i = 0; i < n; ++i)
    s += (static_cast<double>(x[i]) - mean) * (static_cast<double>(x[i]) - mean);
  return 1.0F / std::sqrt(static_cast<float>(s / n) + eps);
}

}  // namespace

// QK RMSNorm + MRoPE: CPU emulation of the reference rounding and an FP64
// check, on text rows and on image rows at the 65536 offset.
IDEOGRAM46_CASE(dit, qk_norm_rope) {
  RequireGpu();
  constexpr int heads = DitConfig::kHeads, dim = DitConfig::kHeadDim;
  const int n_text = 40, grid_h = 8, grid_w = 8;
  const auto positions = ideogram46_dit_oracle::TextToImagePositions(n_text, grid_h, grid_w);
  const int rows = static_cast<int>(positions.size());
  const auto tables = ideogram46_dit_oracle::Tables(positions);
  const auto x = RandomBf16(static_cast<std::size_t>(rows) * heads * dim, 0.0F, 2.0F, 11);
  const auto w = RandomBf16(dim, 1.0F, 0.2F, 12);
  const float eps = DitConfig::kNormEps;

  Runtime rt(nullptr);
  const auto out = rt.Download(QkNormRope(rt, rt.Upload(x, rows, heads * dim), rt.Upload(w, 1, dim),
                                          rt.UploadF32(tables.cos, rows, dim),
                                          rt.UploadF32(tables.sin, rows, dim), heads, eps));

  std::vector<float> emulated(x.size());
  double num = 0, den = 0;
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < heads; ++h) {
      const float* xr = &x[(static_cast<std::size_t>(r) * heads + h) * dim];
      const float inv = RmsInv(xr, dim, eps);
      std::vector<float> n(dim);
      std::vector<double> n64(dim);
      double s64 = 0;
      for (int d = 0; d < dim; ++d)
        s64 += static_cast<double>(xr[d]) * xr[d];
      const double inv64 = 1.0 / std::sqrt(s64 / dim + eps);
      for (int d = 0; d < dim; ++d) {
        n[d] = Rb(xr[d] * inv * w[d]);
        n64[d] = xr[d] * inv64 * w[d];
      }
      for (int d = 0; d < dim; ++d) {
        const float rot = d < dim / 2 ? -n[d + dim / 2] : n[d - dim / 2];
        const double rot64 = d < dim / 2 ? -n64[d + dim / 2] : n64[d - dim / 2];
        const std::size_t t = static_cast<std::size_t>(r) * dim + d;
        const float c = Rb(tables.cos[t]), s = Rb(tables.sin[t]);
        const std::size_t i = (static_cast<std::size_t>(r) * heads + h) * dim + d;
        emulated[i] = Rb(Rb(n[d] * c) + Rb(rot * s));
        const double ref = n64[d] * tables.cos[t] + rot64 * tables.sin[t];
        num += (out[i] - ref) * (out[i] - ref);
        den += ref * ref;
      }
    }
  }
  CheckEmulated("qk_norm_rope vs BF16 emulation", out, emulated);
  const double rel64 = std::sqrt(num / den);
  std::cout << "qk_norm_rope vs FP64 (FP32 tables): rel_l2=" << rel64 << "\n";
  CHECK(rel64 <= 1e-2);
  // Neighbouring image columns near 65536 must get different angles on a
  // w-driven frequency (d = 2); a BF16 table would collapse them.
  CHECK(tables.cos[static_cast<std::size_t>(n_text) * dim + 2] !=
        tables.cos[static_cast<std::size_t>(n_text + 1) * dim + 2]);
}

IDEOGRAM46_CASE(dit, norm_scale) {
  RequireGpu();
  const int rows = 37, cols = DitConfig::kHidden;
  const auto x = RandomBf16(static_cast<std::size_t>(rows) * cols, 0.3F, 3.0F, 21);
  const auto w = RandomBf16(cols, 1.0F, 0.1F, 22);
  const auto mod = RandomBf16(DitConfig::kModulation, 0.0F, 0.5F, 23);
  Runtime rt(nullptr);
  const auto dx = rt.Upload(x, rows, cols);
  const auto dw = rt.Upload(w, 1, cols);
  const auto dmod = rt.Upload(mod, 1, DitConfig::kModulation);
  for (int kind : {0, 1}) {
    const int offset = kind == 0 ? 2 * cols : 0;
    const float eps = kind == 0 ? DitConfig::kNormEps : DitConfig::kFinalNormEps;
    const auto out = rt.Download(dit::NormScale(rt, dx, kind == 0 ? &dw : nullptr, eps, dmod,
                                                offset, kind));
    std::vector<float> want(x.size());
    for (int r = 0; r < rows; ++r) {
      const float* xr = &x[static_cast<std::size_t>(r) * cols];
      double sum = 0;
      for (int c = 0; c < cols; ++c)
        sum += xr[c];
      const float mean = kind == 1 ? static_cast<float>(sum / cols) : 0.0F;
      const float inv = RmsInv(xr, cols, eps, mean);
      for (int c = 0; c < cols; ++c) {
        float v = (xr[c] - mean) * inv;
        if (kind == 0)
          v = v * w[c];
        want[static_cast<std::size_t>(r) * cols + c] = Rb(Rb(v) * Rb(1.0F + mod[offset + c]));
      }
    }
    CheckEmulated(kind == 0 ? "norm_scale rms" : "norm_scale layernorm", out, want);
  }
}

IDEOGRAM46_CASE(dit, norm_gate_add) {
  RequireGpu();
  const int rows = 29, cols = DitConfig::kHidden;
  const auto residual = RandomBf16(static_cast<std::size_t>(rows) * cols, 0.0F, 8.0F, 31);
  const auto x = RandomBf16(residual.size(), 0.1F, 1.5F, 32);
  const auto w = RandomBf16(cols, 0.5F, 0.2F, 33);
  const auto mod = RandomBf16(DitConfig::kModulation, 0.0F, 1.0F, 34);
  const int offset = 3 * cols;
  const float eps = DitConfig::kNormEps;
  Runtime rt(nullptr);
  const auto out = rt.Download(dit::NormGateAdd(rt, rt.Upload(residual, rows, cols),
                                                rt.Upload(x, rows, cols), rt.Upload(w, 1, cols),
                                                eps, rt.Upload(mod, 1, DitConfig::kModulation),
                                                offset));
  std::vector<float> want(x.size());
  for (int r = 0; r < rows; ++r) {
    const auto base = static_cast<std::size_t>(r) * cols;
    const float inv = RmsInv(&x[base], cols, eps);
    for (int c = 0; c < cols; ++c) {
      const float normed = Rb(x[base + c] * inv * w[c]);
      const float gate = Rb(std::tanh(mod[offset + c]));
      want[base + c] = Rb(residual[base + c] + Rb(gate * normed));
    }
  }
  CheckEmulated("norm_gate_add", out, want);
}

IDEOGRAM46_CASE(dit, rms_norm_long) {
  RequireGpu();
  const int rows = 5, cols = DitConfig::kLlmFeatures;
  const auto x = RandomBf16(static_cast<std::size_t>(rows) * cols, 0.0F, 20.0F, 41);
  const auto w = RandomBf16(cols, 1.0F, 0.3F, 42);
  const float eps = DitConfig::kLlmCondNormEps;
  Runtime rt(nullptr);
  const auto out =
      rt.Download(dit::RmsNorm(rt, rt.Upload(x, rows, cols), rt.Upload(w, 1, cols), eps));
  std::vector<float> want(x.size());
  for (int r = 0; r < rows; ++r) {
    const auto base = static_cast<std::size_t>(r) * cols;
    const float inv = RmsInv(&x[base], cols, eps);
    for (int c = 0; c < cols; ++c)
      want[base + c] = Rb(x[base + c] * inv * w[c]);
  }
  CheckEmulated("rms_norm_long", out, want);
}

IDEOGRAM46_CASE(dit, assemble_tokens) {
  RequireGpu();
  const int n_text = 7, n_ref = 5, n_img = 9, cols = DitConfig::kHidden;
  const auto cond = RandomBf16(static_cast<std::size_t>(n_text) * cols, 0, 1, 51);
  const auto ref = RandomBf16(static_cast<std::size_t>(n_ref) * cols, 0, 1, 52);
  const auto image = RandomBf16(static_cast<std::size_t>(n_img) * cols, 0, 1, 53);
  const auto e_img = RandomBf16(2 * static_cast<std::size_t>(cols), 0, 0.3F, 54);
  const auto e_ref = RandomBf16(2 * static_cast<std::size_t>(cols), 0, 0.3F, 55);
  Runtime rt(nullptr);
  const auto dref = rt.Upload(ref, n_ref, cols);
  const auto out = rt.Download(dit::AssembleTokens(
      rt, rt.Upload(cond, n_text, cols), &dref, rt.Upload(image, n_img, cols),
      rt.Upload(e_img, 2, cols), rt.Upload(e_ref, 2, cols), n_text, n_ref, n_img));
  std::size_t bad = 0;
  for (int r = 0; r < n_text + n_ref + n_img; ++r) {
    const bool is_ref = r >= n_text && r < n_text + n_ref, is_img = r >= n_text + n_ref;
    for (int c = 0; c < cols; ++c) {
      const float base = r < n_text ? cond[static_cast<std::size_t>(r) * cols + c]
                         : is_ref   ? ref[static_cast<std::size_t>(r - n_text) * cols + c]
                                    : image[static_cast<std::size_t>(r - n_text - n_ref) * cols + c];
      const float h = Rb(Rb(base + e_img[static_cast<std::size_t>(is_img) * cols + c]) +
                         e_ref[static_cast<std::size_t>(is_ref) * cols + c]);
      bad += out[static_cast<std::size_t>(r) * cols + c] != h;
    }
  }
  std::cout << "assemble_tokens: " << bad << " mismatched elements\n";
  CHECK_EQ(bad, std::size_t{0});
  // Text-to-image: no reference rows.
  const auto t2i = rt.Download(dit::AssembleTokens(
      rt, rt.Upload(cond, n_text, cols), nullptr, rt.Upload(image, n_img, cols),
      rt.Upload(e_img, 2, cols), rt.Upload(e_ref, 2, cols), n_text, 0, n_img));
  CHECK_EQ(t2i[static_cast<std::size_t>(n_text) * cols],
           Rb(Rb(image[0] + e_img[static_cast<std::size_t>(cols)]) + e_ref[0]));
}

IDEOGRAM46_CASE(dit, euler_step) {
  RequireGpu();
  const int rows = 300, cols = DitConfig::kInChannels;
  std::mt19937 rng(61);
  std::normal_distribution<float> dist(0, 1);
  std::vector<float> z(static_cast<std::size_t>(rows) * cols), v(z.size());
  for (auto& x : z)
    x = dist(rng);
  for (auto& x : v)
    x = dist(rng) * 3;
  const float t = 0.6410913F, s = 0.4802886F;
  const auto delta = static_cast<float>(static_cast<double>(s) - static_cast<double>(t));
  Runtime rt(nullptr);
  const auto out = rt.Download(
      dit::EulerStep(rt, rt.UploadF32(z, rows, cols), rt.UploadF32(v, rows, cols), delta));
  std::size_t bad = 0;
  for (std::size_t i = 0; i < z.size(); ++i) {
    volatile float product = v[i] * delta;  // no contraction into an FMA
    bad += out[i] != z[i] + product;
  }
  std::cout << "euler_step: " << bad << " mismatched of " << z.size() << "\n";
  CHECK_EQ(bad, std::size_t{0});
}

// Host only: the time is rounded to BF16 first, sin then cos, and the
// frequencies follow exp(-ln(1e4) * i / (half - 1)).
IDEOGRAM46_CASE(dit, timestep_features) {
  constexpr int half = DitConfig::kTimestepHalf;
  CHECK_EQ(RoundBf16Host(0.99945F), 1.0F);
  {
    const float small = RoundBf16Host(0.00012339458F);
    CHECK_EQ(std::bit_cast<std::uint32_t>(small) & 0xFFFFU, 0U);
    CHECK(std::fabs(small - 0.00012339458F) <= 0.00012339458F / 256);
  }
  const auto f1 = dit::TimestepFeatures(0.9994472);
  CHECK_EQ(f1.size(), static_cast<std::size_t>(2 * half));
  // bf16(0.9994472) = 1, so scaled = 1e4; i = 0 has freq 1.
  CHECK_NEAR(f1[0], std::sin(1e4), 1e-6);
  CHECK_NEAR(f1[half], std::cos(1e4), 1e-6);
  // Last frequency is 1e-4: argument 1.
  CHECK_NEAR(f1[half - 1], std::sin(1.0), 2e-6);
  CHECK_NEAR(f1[2 * half - 1], std::cos(1.0), 2e-6);
  const auto f0 = dit::TimestepFeatures(0.0);
  for (int i = 0; i < half; ++i) {
    CHECK_EQ(f0[i], 0.0F);
    CHECK_EQ(f0[half + i], 1.0F);
  }
  // A time that is not BF16-representable embeds as its BF16 neighbour.
  const auto fa = dit::TimestepFeatures(0.3481);
  const auto fb = dit::TimestepFeatures(RoundBf16Host(0.3481F));
  CHECK(fa == fb);
}

// G6 (generic path), printed with full precision: the same oracle as
// tests/attention (FP64 on BF16-rounded q, k, v, 18 heads x 256, the same
// seeds; 96 query rows spread over the sequence for N > 257). hipBLASLt
// leaves std::cout in fixed two-digit mode, so this case uses printf.
IDEOGRAM46_CASE(dit, g6_generic) {
  RequireGpu();
  constexpr int heads = 18, dim = 256;
  for (int n : {257, 1024, 4296}) {
    const std::size_t elems = static_cast<std::size_t>(n) * heads * dim;
    std::mt19937 rng(1234 + n);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> q(elems), k(elems), v(elems);
    for (auto* t : {&q, &k, &v})
      for (auto& x : *t)
        x = Rb(dist(rng));
    Runtime rt(nullptr);
    const auto out = rt.Download(Attend(rt, AttentionPath::kGeneric, rt.Upload(q, n, heads * dim),
                                        rt.Upload(k, n, heads * dim),
                                        rt.Upload(v, n, heads * dim), heads, dim));
    std::vector<int> rows;
    for (int i = 0; i < (n <= 257 ? n : 96); ++i)
      rows.push_back(n <= 257 ? i : static_cast<int>(static_cast<long long>(i) * (n - 1) / 95));
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    double num = 0, den = 0;
    std::vector<double> p(n);
    for (int h = 0; h < heads; ++h) {
      for (int r : rows) {
        double maximum = -1e300;
        for (int j = 0; j < n; ++j) {
          double dot = 0;
          for (int d = 0; d < dim; ++d)
            dot += static_cast<double>(q[(static_cast<std::size_t>(r) * heads + h) * dim + d]) *
                   k[(static_cast<std::size_t>(j) * heads + h) * dim + d];
          p[j] = dot * scale;
          maximum = std::max(maximum, p[j]);
        }
        double sum = 0;
        for (int j = 0; j < n; ++j)
          sum += (p[j] = std::exp(p[j] - maximum));
        for (int d = 0; d < dim; ++d) {
          double ref = 0;
          for (int j = 0; j < n; ++j)
            ref += p[j] * v[(static_cast<std::size_t>(j) * heads + h) * dim + d];
          ref /= sum;
          const double got = out[(static_cast<std::size_t>(r) * heads + h) * dim + d];
          num += (got - ref) * (got - ref);
          den += ref * ref;
        }
      }
    }
    const double rel = std::sqrt(num / den);
    std::printf("G6 generic N=%d rel_l2=%.4e threshold=2.5e-3\n", n, rel);
    CHECK(rel <= 2.5e-3);
  }
}

// Real transformer weights, synthetic features, TorchRandn noise, 12 steps at
// 1024x1024: finite latents, and the per-step time on the generic path.
IDEOGRAM46_CASE(dit, sample_finite) {
  const auto model = ideogram46_test::Context::ModelOrSkip();
  RequireGpu();
  using D = DitConfig;
  Weights weights(model);
  Runtime rt(&weights);
  rt.SetCacheLimit(4ULL << 30U);
  Dit dit(rt, AttentionPath::kGeneric);
  const auto t0 = std::chrono::steady_clock::now();
  dit.Load();
  rt.Synchronize();
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("dit load: %.3f s, %zu MiB resident\n", load_s, rt.WeightBytes() >> 20);

  SequenceLayout layout;
  layout.text_tokens = 48;
  layout.grid_h = 64;
  layout.grid_w = 64;
  const auto features = rt.Upload(
      RandomBf16(static_cast<std::size_t>(layout.text_tokens) * D::kLlmFeatures, 0, 1, 71),
      layout.text_tokens, D::kLlmFeatures);
  const auto rope = ideogram46_dit_oracle::Tables(
      ideogram46_dit_oracle::TextToImagePositions(layout.text_tokens, layout.grid_h, layout.grid_w));
  const auto inputs = dit.Prepare(layout, features, nullptr, rope);
  std::vector<StepPair> steps;
  try {
    steps = Schedule(1024, 1024, 12);
  } catch (const std::logic_error&) {
    // Host schedule not available in this tree: RESEARCH 3.4 boundaries for
    // 1024x1024 (4 digits; enough for a finiteness check).
    const double b[13] = {0.0001, 0.0089, 0.0225, 0.0425, 0.0714, 0.1120, 0.1685,
                          0.2454, 0.3481, 0.4803, 0.6411, 0.8198, 0.9994};
    for (int k = 0; k < 12; ++k)
      steps.push_back({b[12 - k], b[11 - k]});
    std::cout << "schedule: host Schedule() unavailable, using the 4-digit fixture\n";
  }
  const auto noise = rt.UploadF32(TorchRandn(static_cast<std::size_t>(layout.image_tokens()) *
                                                 D::kInChannels,
                                             42),
                                  layout.image_tokens(), D::kInChannels);
  const auto t1 = std::chrono::steady_clock::now();
  const auto z = rt.Download(dit.Sample(inputs, noise, steps, {}));
  const double sample_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  std::size_t nonfinite = 0;
  double sum2 = 0;
  for (float v : z) {
    nonfinite += !std::isfinite(v);
    sum2 += static_cast<double>(v) * v;
  }
  std::printf("dit sample 1024x1024 x12 (generic attention): %.3f s (%.3f s/step), "
              "rms(z)=%.6g, nonfinite=%zu\n",
              sample_s, sample_s / 12, std::sqrt(sum2 / z.size()), nonfinite);
  CHECK_EQ(nonfinite, std::size_t{0});
  CHECK(sum2 > 0);

  // Cancellation: polled once before each step's adaln, once per block and
  // once before the final layer (36 polls per step); a request cancelled in
  // the second step stops at the poll that returned true.
  int polls = 0;
  const int stop_at = 36 + 10;
  bool thrown = false;
  try {
    (void)dit.Sample(inputs, noise, steps, [&] { return ++polls >= stop_at; });
  } catch (const std::runtime_error& e) {
    thrown = std::string(e.what()) == "image request cancelled";
  }
  std::printf("cancellation: thrown=%d after %d polls (expected %d)\n", thrown ? 1 : 0, polls,
              stop_at);
  CHECK(thrown);
  CHECK_EQ(polls, stop_at);
}
