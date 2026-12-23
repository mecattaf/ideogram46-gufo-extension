// Pillow-compatible bicubic resize of RGB8 images (owner WP2; used by edits).
//
// Ported from granite-gufo-extension (src/granite/image.cpp,
// ResizeRgbBicubic, PIL backend; mecattaf/granite-gufo-extension@
// 5425dae4e05075ac368869e5a32045fa1143dfe0, Apache-2.0), which reproduces
// Pillow's Resample.c: separable passes (horizontal, then vertical) with the
// a = -0.5 cubic, support 2 * max(1, scale), coefficients normalised in
// double and quantised to 22 fractional bits, rounding by adding half and
// shifting, and clipping to [0, 255]. Changes: Pillow's multiplication by
// 1 / filterscale (not a division) in the filter argument, int64 sums, and
// the ideogram46 RgbImage type. The reference resizes with
// PIL.Image.resize(size, Image.Resampling.BICUBIC) (Ideogram4_6Pipeline.
// _encode_reference_image).
#include "ideogram46/host/resize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::models::ideogram46 {
namespace {

constexpr unsigned kPrecisionBits = 32 - 8 - 2;  // Pillow's PRECISION_BITS
constexpr long long kMaxPixels = 64LL * 1024 * 1024;

struct Coefficients {
  int first{0};
  std::vector<std::int32_t> weights;
};

double Cubic(double x) {
  constexpr double a = -0.5;
  if (x < 0.0)
    x = -x;
  if (x < 1.0)
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0)
    return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

// precompute_coeffs + normalize_coeffs_8bpc of Pillow's Resample.c.
std::vector<Coefficients> MakeCoefficients(int input, int output) {
  const double scale = static_cast<double>(input) / output;
  const double filterscale = std::max(1.0, scale);
  const double support = 2.0 * filterscale;
  const double ss = 1.0 / filterscale;
  std::vector<Coefficients> result(static_cast<std::size_t>(output));
  for (int xx = 0; xx < output; ++xx) {
    const double center = (xx + 0.5) * scale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0)
      xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > input)
      xmax = input;
    xmax -= xmin;
    std::vector<double> k(static_cast<std::size_t>(std::max(xmax, 0)));
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      const double w = Cubic((x + xmin - center + 0.5) * ss);
      k[static_cast<std::size_t>(x)] = w;
      ww += w;
    }
    auto& c = result[static_cast<std::size_t>(xx)];
    c.first = xmin;
    c.weights.reserve(k.size());
    for (double w : k) {
      if (ww != 0.0)
        w /= ww;
      const double fixed = w * static_cast<double>(1U << kPrecisionBits);
      c.weights.push_back(static_cast<std::int32_t>(w < 0 ? -0.5 + fixed : 0.5 + fixed));
    }
  }
  return result;
}

std::uint8_t Clip8(long long value) {
  return static_cast<std::uint8_t>(std::clamp<long long>(value >> kPrecisionBits, 0, 255));
}

}  // namespace

RgbImage ResizeBicubic(const RgbImage& image, int width, int height) {
  if (image.width <= 0 || image.height <= 0 ||
      static_cast<long long>(image.width) * image.height > kMaxPixels ||
      image.rgb.size() != static_cast<std::size_t>(image.width) *
                              static_cast<std::size_t>(image.height) * 3U)
    throw std::invalid_argument("resize: invalid or oversized RGB image");
  if (width <= 0 || height <= 0 || static_cast<long long>(width) * height > kMaxPixels)
    throw std::invalid_argument("resize: invalid target size " + std::to_string(width) + "x" +
                                std::to_string(height));
  if (width == image.width && height == image.height)
    return image;
  const auto sw = static_cast<std::size_t>(image.width);
  const auto dw = static_cast<std::size_t>(width);
  // Horizontal pass (skipped when the width is unchanged, as Pillow does).
  std::vector<std::uint8_t> horizontal;
  if (width == image.width) {
    horizontal = image.rgb;
  } else {
    const auto coeffs = MakeCoefficients(image.width, width);
    horizontal.resize(dw * static_cast<std::size_t>(image.height) * 3U);
    for (std::size_t y = 0; y < static_cast<std::size_t>(image.height); ++y) {
      const std::uint8_t* src = image.rgb.data() + y * sw * 3U;
      std::uint8_t* dst = horizontal.data() + y * dw * 3U;
      for (std::size_t x = 0; x < dw; ++x) {
        const auto& c = coeffs[x];
        long long acc[3] = {1LL << (kPrecisionBits - 1), 1LL << (kPrecisionBits - 1),
                            1LL << (kPrecisionBits - 1)};
        for (std::size_t k = 0; k < c.weights.size(); ++k) {
          const std::uint8_t* p = src + (static_cast<std::size_t>(c.first) + k) * 3U;
          for (int ch = 0; ch < 3; ++ch)
            acc[ch] += static_cast<long long>(p[ch]) * c.weights[k];
        }
        for (int ch = 0; ch < 3; ++ch)
          dst[x * 3U + static_cast<std::size_t>(ch)] = Clip8(acc[ch]);
      }
    }
  }
  if (height == image.height)
    return RgbImage{width, height, std::move(horizontal)};
  // Vertical pass.
  const auto coeffs = MakeCoefficients(image.height, height);
  RgbImage out{width, height, std::vector<std::uint8_t>(dw * static_cast<std::size_t>(height) * 3U)};
  for (std::size_t y = 0; y < static_cast<std::size_t>(height); ++y) {
    const auto& c = coeffs[y];
    std::uint8_t* dst = out.rgb.data() + y * dw * 3U;
    for (std::size_t x = 0; x < dw * 3U; ++x) {
      long long acc = 1LL << (kPrecisionBits - 1);
      for (std::size_t k = 0; k < c.weights.size(); ++k)
        acc += static_cast<long long>(
                   horizontal[(static_cast<std::size_t>(c.first) + k) * dw * 3U + x]) *
               c.weights[k];
      dst[x] = Clip8(acc);
    }
  }
  return out;
}

}  // namespace gufo::models::ideogram46
