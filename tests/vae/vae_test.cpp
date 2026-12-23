// VAE GPU cases (owner WP5). Synthetic kernel oracles need only a HIP device;
// the real-weight cases also need GUFO_IDEOGRAM46_MODEL. The CPU references
// here are FP64 implementations of the reference decoder's layers
// (ideogram-oss/ideogram4.6@8d4685de autoencoder.py), written for the test.
// G9 (reference latents of cases A and C) runs through `ideogram46_parity vae`.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/hip/vae/vae.hpp"
#include "ideogram46/hip/vae/vae_host.hpp"
#include "ideogram46/hip/vae/vae_internal.hpp"
#include "ideogram46/hip/vae/vae_kernels.hpp"
#include "ideogram46/loader/weights.hpp"
#include "tests/harness/check.hpp"

namespace {
using namespace gufo::models::ideogram46;
using Vec = std::vector<double>;

void RequireDevice() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0)
    ideogram46_test::Skip("no HIP device");
}

std::vector<float> Normal(std::size_t n, unsigned seed, float mean = 0.0F, float stddev = 1.0F) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(mean, stddev);
  std::vector<float> v(n);
  for (auto& x : v)
    x = dist(gen);
  return v;
}

float RoundBf16(float f) {
  if (!std::isfinite(f))
    return f;
  std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  bits &= 0xFFFF0000U;
  return std::bit_cast<float>(bits);
}

Vec ToVec(const std::vector<float>& v) { return Vec(v.begin(), v.end()); }

// The BF16 value `steps` representable values away (finite inputs).
float StepBf16(float bf16_value, int steps) {
  auto bits = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(bf16_value) >> 16);
  const bool negative = bits & 0x8000;
  const int magnitude = bits & 0x7FFF;
  int next = (negative ? -magnitude : magnitude) + steps;
  bits = next < 0 ? (0x8000 | -next) : next;
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

// swish as the reference's eager BF16 graph: bf16(y * bf16(sigmoid(y))).
float Swish(float y) { return RoundBf16(y * RoundBf16(1.0F / (1.0F + std::exp(-y)))); }

double RelL2(const std::vector<float>& got, const Vec& want) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    num += (got[i] - want[i]) * (got[i] - want[i]);
    den += want[i] * want[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

// ---------------------------------------------------------------- FP64 CPU
// Channel-last [pixels, C] throughout.

Vec CpuGroupNorm(const Vec& x, int pixels, int channels, const std::vector<float>& gamma,
                 const std::vector<float>& beta, double eps, bool silu) {
  Vec y(x.size());
  const int cg = channels / 32;
  for (int g = 0; g < 32; ++g) {
    double s = 0;
    for (int p = 0; p < pixels; ++p)
      for (int c = g * cg; c < (g + 1) * cg; ++c)
        s += x[static_cast<std::size_t>(p) * channels + c];
    const double n = static_cast<double>(pixels) * cg;
    const double mean = s / n;
    double q = 0;
    for (int p = 0; p < pixels; ++p)
      for (int c = g * cg; c < (g + 1) * cg; ++c) {
        const double d = x[static_cast<std::size_t>(p) * channels + c] - mean;
        q += d * d;
      }
    const double inv = 1.0 / std::sqrt(q / n + eps);
    for (int p = 0; p < pixels; ++p)
      for (int c = g * cg; c < (g + 1) * cg; ++c) {
        const std::size_t i = static_cast<std::size_t>(p) * channels + c;
        double v = (x[i] - mean) * inv * gamma[c] + beta[c];
        if (silu)
          v = v / (1.0 + std::exp(-v));
        y[i] = v;
      }
  }
  return y;
}

// Conv2d with kernel k (1 or 3), stride 1, padding k / 2, after an optional
// nearest x2 upsample. weight [cout, cin, k, k], bias [cout] or empty.
Vec CpuConv(const Vec& x, int h, int w, int cin, const std::vector<float>& weight,
            const std::vector<float>& bias, int cout, int k, int up) {
  const int oh = h * up, ow = w * up, pad = k / 2;
  const int taps = k * k;
  Vec wt(static_cast<std::size_t>(taps) * cin * cout);  // [tap][ci][co]
  for (int co = 0; co < cout; ++co)
    for (int ci = 0; ci < cin; ++ci)
      for (int t = 0; t < taps; ++t)
        wt[(static_cast<std::size_t>(t) * cin + ci) * cout + co] =
            weight[(static_cast<std::size_t>(co) * cin + ci) * taps + t];
  Vec y(static_cast<std::size_t>(oh) * ow * cout);
  Vec acc(cout);
  for (int oy = 0; oy < oh; ++oy)
    for (int ox = 0; ox < ow; ++ox) {
      for (int co = 0; co < cout; ++co)
        acc[co] = bias.empty() ? 0.0 : bias[co];
      for (int t = 0; t < taps; ++t) {
        const int sy = oy + t / k - pad, sx = ox + t % k - pad;
        if (sy < 0 || sx < 0 || sy >= oh || sx >= ow)
          continue;
        const double* src = x.data() + (static_cast<std::size_t>(sy / up) * w + sx / up) * cin;
        for (int ci = 0; ci < cin; ++ci) {
          const double v = src[ci];
          const double* wrow = wt.data() + (static_cast<std::size_t>(t) * cin + ci) * cout;
          for (int co = 0; co < cout; ++co)
            acc[co] += v * wrow[co];
        }
      }
      std::copy(acc.begin(), acc.end(), y.begin() + (static_cast<std::ptrdiff_t>(oy) * ow + ox) * cout);
    }
  return y;
}

Vec CpuAttention(const Vec& q, const Vec& k, const Vec& v, int n, int d) {
  Vec out(static_cast<std::size_t>(n) * d, 0.0);
  Vec s(n);
  const double scale = 1.0 / std::sqrt(static_cast<double>(d));
  for (int i = 0; i < n; ++i) {
    double mx = -1e300;
    for (int j = 0; j < n; ++j) {
      double dot = 0;
      for (int c = 0; c < d; ++c)
        dot += q[static_cast<std::size_t>(i) * d + c] * k[static_cast<std::size_t>(j) * d + c];
      s[j] = dot * scale;
      mx = std::max(mx, s[j]);
    }
    double sum = 0;
    for (int j = 0; j < n; ++j) {
      s[j] = std::exp(s[j] - mx);
      sum += s[j];
    }
    for (int j = 0; j < n; ++j)
      for (int c = 0; c < d; ++c)
        out[static_cast<std::size_t>(i) * d + c] += s[j] / sum * v[static_cast<std::size_t>(j) * d + c];
  }
  return out;
}

struct CpuDecoder {
  const Weights& wts;

  std::vector<float> F(const std::string& name) const { return wts.ReadFloat(name); }
  bool Has(const std::string& name) const { return wts.Contains(name); }

  Vec Conv(const Vec& x, int h, int w, const std::string& p, int up = 1) const {
    const auto& meta = wts.Get(p + ".weight");
    return CpuConv(x, h, w, meta.shape[1], F(p + ".weight"), F(p + ".bias"), meta.shape[0],
                   meta.shape[2], up);
  }
  Vec Norm(const Vec& x, int pixels, int channels, const std::string& p, bool silu) const {
    return CpuGroupNorm(x, pixels, channels, F(p + ".weight"), F(p + ".bias"), 1e-6, silu);
  }
  Vec Resnet(const Vec& x, int h, int w, int cin, const std::string& p, int* cout_out) const {
    const int cout = wts.Get(p + ".conv1.weight").shape[0];
    Vec t = Norm(x, h * w, cin, p + ".norm1", true);
    t = Conv(t, h, w, p + ".conv1");
    t = Norm(t, h * w, cout, p + ".norm2", true);
    t = Conv(t, h, w, p + ".conv2");
    const Vec sc = Has(p + ".conv_shortcut.weight") ? Conv(x, h, w, p + ".conv_shortcut") : x;
    for (std::size_t i = 0; i < t.size(); ++i)
      t[i] += sc[i];
    *cout_out = cout;
    return t;
  }
  Vec Linear(const Vec& x, int n, const std::string& p) const {
    const auto& meta = wts.Get(p + ".weight");
    return CpuConv(x, n, 1, meta.shape[1], F(p + ".weight"), F(p + ".bias"), meta.shape[0], 1, 1);
  }
  Vec MidAttn(const Vec& x, int n, const std::string& p) const {
    const Vec h = Norm(x, n, 512, p + ".group_norm", false);
    const Vec q = Linear(h, n, p + ".to_q"), k = Linear(h, n, p + ".to_k"),
              v = Linear(h, n, p + ".to_v");
    Vec a = Linear(CpuAttention(q, k, v, n, 512), n, p + ".to_out.0");
    for (std::size_t i = 0; i < a.size(); ++i)
      a[i] += x[i];
    return a;
  }
  // latent channel-last [h * w, 32] -> RGB channel-last [(8h) * (8w), 3]
  Vec Decode(Vec x, int h, int w) const {
    int c = 32;
    x = Conv(x, h, w, "vae.post_quant_conv");
    x = Conv(x, h, w, "vae.decoder.conv_in");
    c = 512;
    x = Resnet(x, h, w, c, "vae.decoder.mid_block.resnets.0", &c);
    x = MidAttn(x, h * w, "vae.decoder.mid_block.attentions.0");
    x = Resnet(x, h, w, c, "vae.decoder.mid_block.resnets.1", &c);
    for (int b = 0; b < 4; ++b) {
      const std::string bp = "vae.decoder.up_blocks." + std::to_string(b);
      for (int r = 0; r < 3; ++r)
        x = Resnet(x, h, w, c, bp + ".resnets." + std::to_string(r), &c);
      if (b < 3) {
        x = Conv(x, h, w, bp + ".upsamplers.0.conv", 2);
        h *= 2;
        w *= 2;
      }
    }
    x = Norm(x, h * w, c, "vae.decoder.conv_norm_out", true);
    return Conv(x, h, w, "vae.decoder.conv_out");
  }
};

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

double GiB(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

}  // namespace

// Deterministic GroupNorm32 against an FP64 GroupNorm and against a CPU
// emulation of its own rounding points; run twice for bitwise determinism.
IDEOGRAM46_CASE(vae, groupnorm_oracle) {
  RequireDevice();
  hip::Runtime rt(nullptr);
  struct Shape {
    int pixels, channels;
  };
  for (const Shape s : {Shape{1000, 128}, Shape{1000, 256}, Shape{777, 512}, Shape{70001, 128}}) {
    for (const bool silu : {false, true}) {
      const std::size_t n = static_cast<std::size_t>(s.pixels) * s.channels;
      auto xs = Normal(n, 5U + s.channels, 0.0F, 0.5F);
      for (std::size_t i = 0; i < n; ++i)
        xs[i] += 3.0F + 0.01F * static_cast<float>(i % s.channels);  // large mean
      auto gamma = Normal(s.channels, 6U, 1.0F, 0.1F);
      auto beta = Normal(s.channels, 7U, 0.0F, 0.1F);
      const auto x = rt.Upload(xs, s.pixels, s.channels);
      const auto w = rt.Upload(gamma, 1, s.channels);
      const auto b = rt.Upload(beta, 1, s.channels);
      const auto xr = rt.Download(x);  // BF16-rounded inputs
      for (auto& g : gamma)
        g = RoundBf16(g);
      for (auto& g : beta)
        g = RoundBf16(g);
      const auto y1 = rt.Download(hip::VaeGroupNorm(rt, x, w, b, 1e-6F, silu));
      const auto y2 = rt.Download(hip::VaeGroupNorm(rt, x, w, b, 1e-6F, silu));
      CHECK(y1 == y2);
      const Vec ref = CpuGroupNorm(ToVec(xr), s.pixels, s.channels, gamma, beta, 1e-6, silu);
      const double rel = RelL2(y1, ref);
      // Emulated rounding points (FP64 stats, FP32 a/b with fma, BF16 rounds).
      const int cg = s.channels / 32;
      std::size_t exact = 0, beyond_one_ulp = 0;
      for (int g = 0; g < 32; ++g) {
        double sum = 0;
        for (int p = 0; p < s.pixels; ++p)
          for (int c = g * cg; c < (g + 1) * cg; ++c)
            sum += xr[static_cast<std::size_t>(p) * s.channels + c];
        const double cnt = static_cast<double>(s.pixels) * cg;
        const float mean = static_cast<float>(sum / cnt);
        double q = 0;
        for (int p = 0; p < s.pixels; ++p)
          for (int c = g * cg; c < (g + 1) * cg; ++c) {
            const float d = xr[static_cast<std::size_t>(p) * s.channels + c] - mean;
            q += static_cast<double>(d) * d;
          }
        const float rstd = 1.0F / std::sqrt(static_cast<float>(q / cnt) + 1e-6F);
        for (int p = 0; p < s.pixels; ++p)
          for (int c = g * cg; c < (g + 1) * cg; ++c) {
            const std::size_t i = static_cast<std::size_t>(p) * s.channels + c;
            const float a = rstd * gamma[c];
            const float sh = std::fma(-a, mean, beta[c]);
            const float pre = RoundBf16(std::fma(a, xr[i], sh));
            const float e = silu ? Swish(pre) : pre;
            exact += y1[i] == e;
            // Allowed: one BF16 step of the normalised value (a last-bit
            // change of the FP32 statistics can flip its rounding), carried
            // through swish when it applies; absolute floor near zero.
            bool near = false;
            for (const float y : {StepBf16(pre, -1), pre, StepBf16(pre, 1)}) {
              const float want = silu ? Swish(y) : y;
              const float tol = std::max(std::fabs(want) * (1.0F / 128.0F), 1e-4F);
              near = near || std::fabs(y1[i] - want) <= tol;
            }
            beyond_one_ulp += !near;
          }
      }
      // Shared kernel, for the record (float atomics, one rounding).
      const auto shared = rt.Download(rt.GroupNorm32(x, w, b, 1e-6F, silu));
      std::printf("groupnorm %dx%d silu=%d: rel_l2_vs_fp64=%.3e exact_vs_emulation=%.5f "
                  "beyond_1ulp=%zu shared_kernel_rel_l2_vs_fp64=%.3e\n",
                  s.pixels, s.channels, silu ? 1 : 0, rel,
                  static_cast<double>(exact) / static_cast<double>(n), beyond_one_ulp,
                  RelL2(shared, ref));
      CHECK(rel <= 4e-3);
      CHECK(static_cast<double>(exact) / static_cast<double>(n) >= 0.999);
      CHECK_EQ(beyond_one_ulp, std::size_t{0});
    }
  }
}

IDEOGRAM46_CASE(vae, attention512_oracle) {
  RequireDevice();
  hip::Runtime rt(nullptr);
  for (const int n : {16, 300}) {
    const auto q = rt.Upload(Normal(static_cast<std::size_t>(n) * 512, 21U, 0.0F, 1.0F), n, 512);
    const auto k = rt.Upload(Normal(static_cast<std::size_t>(n) * 512, 22U, 0.0F, 1.0F), n, 512);
    const auto v = rt.Upload(Normal(static_cast<std::size_t>(n) * 512, 23U, 0.0F, 1.0F), n, 512);
    const auto got = rt.Download(rt.SingleHeadAttention512(q, k, v));
    const Vec ref = CpuAttention(ToVec(rt.Download(q)), ToVec(rt.Download(k)),
                                 ToVec(rt.Download(v)), n, 512);
    const double rel = RelL2(got, ref);
    std::printf("attention512 n=%d: rel_l2_vs_fp64=%.3e\n", n, rel);
    CHECK(rel <= 4e-3);
  }
}

// Every convolution kind of the decoder (fallback im2col, implicit GEMM,
// fused nearest upsample, 1x1) with the checkpoint's weights against FP64.
IDEOGRAM46_CASE(vae, conv_oracle) {
  const auto root = ideogram46_test::Context::ModelOrSkip();
  RequireDevice();
  const Weights weights(root);
  hip::Runtime rt(&weights);
  CpuDecoder cpu{weights};
  struct Case {
    const char* prefix;
    int h, w, up;
  };
  for (const Case c : {Case{"vae.post_quant_conv", 8, 6, 1}, Case{"vae.decoder.conv_in", 8, 6, 1},
                       Case{"vae.decoder.up_blocks.0.resnets.0.conv1", 8, 6, 1},
                       Case{"vae.decoder.up_blocks.0.upsamplers.0.conv", 8, 6, 2},
                       Case{"vae.decoder.up_blocks.2.resnets.0.conv1", 8, 6, 1},
                       Case{"vae.decoder.up_blocks.2.resnets.0.conv_shortcut", 8, 6, 1},
                       Case{"vae.decoder.up_blocks.3.resnets.0.conv1", 8, 6, 1},
                       Case{"vae.decoder.conv_out", 16, 12, 1}}) {
    const auto& meta = weights.Get(std::string(c.prefix) + ".weight");
    const int cin = meta.shape[1];
    const auto x = rt.Upload(Normal(static_cast<std::size_t>(c.h) * c.w * cin, 31U + cin), c.h * c.w, cin);
    const int pad = meta.shape[2] == 3 ? 1 : 0;
    const auto got = rt.Download(rt.Convolve(x, c.h, c.w, c.prefix, 1, pad, c.up));
    const Vec ref = cpu.Conv(ToVec(rt.Download(x)), c.h, c.w, c.prefix, c.up);
    CHECK_EQ(got.size(), ref.size());
    const double rel = RelL2(got, ref);
    std::printf("conv %s %dx%d up=%d: rel_l2_vs_fp64=%.3e\n", c.prefix, c.h, c.w, c.up, rel);
    CHECK(rel <= 5e-3);
  }
}

// Whole decoder on a 2x2-token latent (32x32 image) against the FP64 CPU
// decoder; the Decode wrapper must give the same bytes as the inner path.
IDEOGRAM46_CASE(vae, decode_cpu_oracle) {
  const auto root = ideogram46_test::Context::ModelOrSkip();
  RequireDevice();
  const Weights weights(root);
  hip::Runtime rt(&weights);
  hip::Vae vae(rt);
  vae.Load();
  const int gh = 2, gw = 2, h = 4, w = 4;
  const auto tokens = Normal(static_cast<std::size_t>(gh) * gw * 128, 41U);
  const auto nhwc = vae_host::DenormUnpackNhwc(tokens, gh, gw, vae.norm());
  const auto latent = rt.Upload(nhwc, h * w, 32);
  const auto got = rt.Download(hip::vae_detail::DecodeLatent(rt, latent, h, w, {}));
  const auto t0 = std::chrono::steady_clock::now();
  const Vec ref = CpuDecoder{weights}.Decode(ToVec(rt.Download(latent)), h, w);
  const double cpu_s = Seconds(t0);
  CHECK_EQ(got.size(), ref.size());
  const double rel = RelL2(got, ref);
  std::vector<float> ref_f(ref.begin(), ref.end());
  const auto img_gpu = vae_host::ToRgba8(got, 32, 32);
  const auto img_cpu = vae_host::ToRgba8(ref_f, 32, 32);
  const auto d = vae_host::CompareRgb(img_gpu, img_cpu);
  std::printf("decode 32x32 vs FP64 CPU (%.1f s): dec.out rel_l2=%.3e; uint8 psnr=%.2f dB "
              "mean_abs=%.4f max_abs=%d\n",
              cpu_s, rel, d.psnr_db, d.mean_abs, d.max_abs);
  const auto packed = rt.UploadF32(tokens, gh * gw, 128);
  const auto img = vae.Decode(packed, gh, gw, {});
  CHECK(img.rgba == img_gpu.rgba);
  CHECK(rel <= 0.03);
  CHECK(d.psnr_db >= 35.0);
}

IDEOGRAM46_CASE(vae, decode_determinism) {
  const auto root = ideogram46_test::Context::ModelOrSkip();
  RequireDevice();
  const Weights weights(root);
  hip::Runtime rt(&weights);
  hip::Vae vae(rt);
  const int g = 16;  // 256x256
  const auto packed = rt.UploadF32(Normal(static_cast<std::size_t>(g) * g * 128, 51U), g * g, 128);
  const auto a = vae.Decode(packed, g, g, {});
  const auto b = vae.Decode(packed, g, g, {});
  CHECK_EQ(a.width, 256);
  CHECK_EQ(a.height, 256);
  CHECK(a.rgba == b.rgba);
  bool cancelled_thrown = false;
  try {
    (void)vae.Decode(packed, g, g, [] { return true; });
  } catch (const std::runtime_error&) {
    cancelled_thrown = true;
  }
  CHECK(cancelled_thrown);
  CHECK_THROWS(vae.Decode(packed, g, g + 1, {}));
}

// Sizes of the gates and the largest envelope size: completes, finite, and
// prints wall time and device memory.
IDEOGRAM46_CASE(vae, decode_2048) {
  const auto root = ideogram46_test::Context::ModelOrSkip();
  RequireDevice();
  const Weights weights(root);
  hip::Runtime rt(&weights);
  hip::Vae vae(rt);
  std::size_t free0 = 0, total = 0;
  (void)hipMemGetInfo(&free0, &total);
  vae.Load();
  rt.Synchronize();
  struct Size {
    int gh, gw;
  };
  for (const Size s : {Size{64, 64}, Size{64, 64}, Size{58, 104}, Size{104, 58}, Size{128, 128}}) {
    const auto packed =
        rt.UploadF32(Normal(static_cast<std::size_t>(s.gh) * s.gw * 128, 61U), s.gh * s.gw, 128);
    rt.Synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    const auto img = vae.Decode(packed, s.gh, s.gw, {});
    const double secs = Seconds(t0);
    std::size_t free1 = 0;
    (void)hipMemGetInfo(&free1, &total);
    CHECK_EQ(img.width, s.gw * 16);
    CHECK_EQ(img.height, s.gh * 16);
    std::printf("decode %dx%d: %.3f s; device used since start %.2f GiB (weights %.3f GiB, "
                "pool cache %.2f GiB)\n",
                img.width, img.height, secs,
                (static_cast<double>(free0) - static_cast<double>(free1)) / (1024.0 * 1024.0 * 1024.0), GiB(rt.WeightBytes()),
                GiB(rt.CachedBytes()));
  }
}
