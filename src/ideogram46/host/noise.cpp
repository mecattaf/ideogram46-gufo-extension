// Torch-CPU-generator-equivalent start noise (owner WP2).
//
// Started from ming_image's TorchRandn (mminggmmingg/ming-image-gufo-extension
// @1cd92eda1c42f64f07b59bda9eed254ab08954d1, MIT) and corrected against
// torch 2.13 (ATen/native/cpu/DistributionTemplates.h, avx_mathfun.h,
// ATen/core/DistributionsHelper.h, TransformationHelper.h, DispatchStub.h)
// for torch.randn(count, generator=torch.Generator("cpu").manual_seed(seed)):
//   - MT19937 seeded with the low 32 bits of the seed;
//   - count >= 16: float uniforms (24-bit), then the AVX2 NormalFill16 kernel
//     per 16 values. On x86-64 torch runs that kernel on AVX2 and on AVX512
//     CPUs (REGISTER_DISPATCH maps the AVX512 slot to the AVX2 kernel). It is
//     Box-Muller with avx_mathfun's log256_ps and sincos256_ps (cephes
//     polynomials),
//     theta = float(2 pi) * u2 in float, and fma(r * cos, std, mean). The
//     torch wheel is built with FMA contraction; the std::fma calls below
//     reproduce where its compiler fused (gate G4, tests/host/noise_test.cpp);
//     the last 16 values are redrawn when count % 16 != 0;
//   - count < 16 (normal_distribution<double>): 53-bit double uniforms from
//     two 32-bit draws, r = sqrt(-2 log1p(-u2)), theta = 2 pi u1, the sine
//     sample cached for the next value.
// Not reproduced: torch's generic (non-AVX2) kernel used on other CPUs.
// Compiled with -ffp-contract=off (host/sources.cmake).
//
// Log256 and SinCos256 below, with their constants, are an altered version
// of log256_ps and sincos256_ps of avx_mathfun.h (Copyright (C) 2012 Giovanni
// Garberoglio, based on sse_mathfun.h, Copyright (C) 2007 Julien Pommier;
// zlib licence), translated from AVX2 intrinsics to scalar C++ from the copy
// in PyTorch 2.13.0 (aten/src/ATen/native/cpu/avx_mathfun.h). This file is
// not the original software. The notices and the licence text are in
// LICENSES/Zlib-avx_mathfun.txt.
#include "ideogram46/host/noise.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>

#include "ideogram46/stage_dump.hpp"

namespace gufo::models::ideogram46 {
namespace {

std::uint32_t Bits(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}

float FromBits(std::uint32_t u) {
  float x;
  std::memcpy(&x, &u, sizeof x);
  return x;
}

// avx_mathfun.h constants: double literals rounded to float, as its
// _PS256_CONST initialisers do.
constexpr float F(double v) { return static_cast<float>(v); }
constexpr float kSqrtHf = F(0.707106781186547524);
constexpr float kLogP[9] = {F(7.0376836292E-2), F(-1.1514610310E-1), F(1.1676998740E-1),
                            F(-1.2420140846E-1), F(1.4249322787E-1), F(-1.6668057665E-1),
                            F(2.0000714765E-1),  F(-2.4999993993E-1), F(3.3333331174E-1)};
constexpr float kLogQ1 = F(-2.12194440e-4);
constexpr float kLogQ2 = F(0.693359375);
constexpr float kMinusDp1 = F(-0.78515625);
constexpr float kMinusDp2 = F(-2.4187564849853515625e-4);
constexpr float kMinusDp3 = F(-3.77489497744594108e-8);
constexpr float kSin0 = F(-1.9515295891E-4);
constexpr float kSin1 = F(8.3321608736E-3);
constexpr float kSin2 = F(-1.6666654611E-1);
constexpr float kCos0 = F(2.443315711809948E-005);
constexpr float kCos1 = F(-1.388731625493765E-003);
constexpr float kCos2 = F(4.166664568298827E-002);
constexpr float kFourOverPi = F(1.27323954473516);
constexpr float kTwoPi = F(2.0 * std::numbers::pi);

// log256_ps for one lane, x in (0, 1].
float Log256(float x) {
  x = std::max(x, FromBits(0x00800000U));
  const std::uint32_t xb = Bits(x);
  const auto imm0 = static_cast<std::int32_t>(xb >> 23U) - 0x7f;
  x = FromBits((xb & ~0x7f800000U) | Bits(0.5F));
  float e = static_cast<float>(imm0);
  e = e + 1.0F;
  const bool below = x < kSqrtHf;
  const float tmp = below ? x : 0.0F;
  x = x - 1.0F;
  e = e - (below ? 1.0F : 0.0F);
  x = x + tmp;
  const float z = x * x;
  float y = kLogP[0];
  for (int i = 1; i < 9; ++i)
    y = std::fma(y, x, kLogP[i]);
  y = y * x;
  y = std::fma(y, z, e * kLogQ1);
  y = std::fma(-z, 0.5F, y);
  x = x + y;
  return std::fma(e, kLogQ2, x);
}

// sincos256_ps for one lane, x in [0, 2 pi).
void SinCos256(float x, float& sin_out, float& cos_out) {
  std::uint32_t sign_sin = Bits(x) & 0x80000000U;
  x = FromBits(Bits(x) & 0x7fffffffU);
  float y = x * kFourOverPi;
  auto imm2 = static_cast<std::int32_t>(y);  // cvttps: truncation
  imm2 = (imm2 + 1) & ~1;
  y = static_cast<float>(imm2);
  const std::uint32_t swap_sign_sin = static_cast<std::uint32_t>(imm2 & 4) << 29U;
  const bool sin_poly_first = (imm2 & 2) == 0;
  x = std::fma(y, kMinusDp1, x);
  x = std::fma(y, kMinusDp2, x);
  x = std::fma(y, kMinusDp3, x);
  const std::uint32_t sign_cos = static_cast<std::uint32_t>(~(imm2 - 2) & 4) << 29U;
  sign_sin ^= swap_sign_sin;
  const float z = x * x;
  float yc = std::fma(kCos0, z, kCos1);
  yc = std::fma(yc, z, kCos2);
  yc = yc * z;
  yc = std::fma(yc, z, -(z * 0.5F));
  yc = yc + 1.0F;
  float ys = std::fma(kSin0, z, kSin1);
  ys = std::fma(ys, z, kSin2);
  ys = ys * z;
  ys = std::fma(ys, x, x);
  const float s = sin_poly_first ? ys : yc;
  const float c = sin_poly_first ? yc : ys;
  sin_out = FromBits(Bits(s) ^ sign_sin);
  cos_out = FromBits(Bits(c) ^ sign_cos);
}

// NormalFill16 (AVX2 kernel) with mean 0 and std 1.
void BoxMuller16(float* data) {
  for (int j = 0; j < 8; ++j) {
    const float u1 = 1.0F - data[j];
    const float u2 = data[j + 8];
    const float radius = std::sqrt(-2.0F * Log256(u1));
    const float theta = kTwoPi * u2;
    float s = 0;
    float c = 0;
    SinCos256(theta, s, c);
    data[j] = std::fma(radius * c, 1.0F, 0.0F);
    data[j + 8] = std::fma(radius * s, 1.0F, 0.0F);
  }
}

}  // namespace

std::vector<float> TorchRandn(std::size_t count, std::uint64_t seed) {
  std::mt19937 generator(static_cast<std::uint32_t>(seed));
  std::vector<float> data(count);
  if (count < 16) {
    const auto uniform53 = [&] {
      const std::uint64_t hi = generator();
      const std::uint64_t lo = generator();
      const std::uint64_t bits = ((hi << 32U) | lo) & ((1ULL << 53U) - 1ULL);
      return static_cast<double>(bits) * (1.0 / static_cast<double>(1ULL << 53U));
    };
    bool cached = false;
    double next = 0.0;
    for (float& value : data) {
      if (cached) {
        cached = false;
        value = static_cast<float>(next * 1.0 + 0.0);
        continue;
      }
      const double u1 = uniform53();
      const double u2 = uniform53();
      const double r = std::sqrt(-2.0 * std::log1p(-u2));
      const double theta = 2.0 * std::numbers::pi * u1;
      next = r * std::sin(theta);
      cached = true;
      value = static_cast<float>(r * std::cos(theta) * 1.0 + 0.0);
    }
    return data;
  }
  const auto uniform24 = [&] {
    return static_cast<float>(generator() & ((1U << 24U) - 1U)) *
           (1.0F / static_cast<float>(1U << 24U));
  };
  for (float& value : data)
    value = uniform24();
  for (std::size_t offset = 0; offset + 16 <= count; offset += 16)
    BoxMuller16(data.data() + offset);
  if (count % 16 != 0) {
    for (std::size_t i = count - 16; i < count; ++i)
      data[i] = uniform24();
    BoxMuller16(data.data() + count - 16);
  }
  return data;
}

std::vector<float> ReadNoiseFile(const std::filesystem::path& path, std::size_t count) {
  auto array = ReadNpy(path);
  if (!array.is_float || array.f32.size() != count)
    throw std::invalid_argument("noise file " + path.string() + " must hold " +
                                std::to_string(count) + " float values");
  for (const float v : array.f32)
    if (!std::isfinite(v))
      throw std::invalid_argument("noise file " + path.string() + " holds a non-finite value");
  return std::move(array.f32);
}

}  // namespace gufo::models::ideogram46
