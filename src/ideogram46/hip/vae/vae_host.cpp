// Host-side VAE helpers (owner WP5). Compiled with -ffp-contract=off (see
// sources.cmake) so that z * scale + shift rounds the product before the add,
// as the reference's separate multiply and add kernels do.
#include "ideogram46/hip/vae/vae_host.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"
#include "ideogram46/host/image_io.hpp"
#include "ideogram46/host/request.hpp"

namespace gufo::models::ideogram46::vae_host {
namespace {

constexpr int kC = VaeConfig::kLatentChannels;  // 32
constexpr int kP = VaeConfig::kPatch;           // 2
constexpr int kTokenWidth = kP * kP * kC;       // 128

void CheckGrid(int grid_h, int grid_w) {
  if (grid_h <= 0 || grid_w <= 0 || grid_h > 4096 || grid_w > 4096)
    throw std::invalid_argument("invalid VAE latent grid " + std::to_string(grid_h) + "x" +
                                std::to_string(grid_w));
}

}  // namespace

std::vector<float> DenormUnpackNhwc(std::span<const float> packed, int grid_h, int grid_w,
                                    const LatentNorm& norm) {
  CheckGrid(grid_h, grid_w);
  const auto tokens = static_cast<std::size_t>(grid_h) * static_cast<std::size_t>(grid_w);
  if (packed.size() != tokens * kTokenWidth)
    throw std::invalid_argument("VAE decode: packed latent has " + std::to_string(packed.size()) +
                                " values, expected " + std::to_string(tokens * kTokenWidth));
  if (norm.shift.size() != kTokenWidth || norm.scale.size() != kTokenWidth)
    throw std::invalid_argument("VAE decode: latent statistics must have 128 values");
  const int lat_w = grid_w * kP;
  std::vector<float> out(packed.size());
  for (int i = 0; i < grid_h; ++i) {
    for (int j = 0; j < grid_w; ++j) {
      const std::size_t token = static_cast<std::size_t>(i) * grid_w + j;
      const float* src = packed.data() + token * kTokenWidth;
      for (int pr = 0; pr < kP; ++pr) {
        for (int pc = 0; pc < kP; ++pc) {
          const int y = i * kP + pr;
          const int x = j * kP + pc;
          float* dst = out.data() + (static_cast<std::size_t>(y) * lat_w + x) * kC;
          const int k0 = (pr * kP + pc) * kC;
          for (int c = 0; c < kC; ++c) {
            const float scaled = src[k0 + c] * norm.scale[k0 + c];
            dst[c] = scaled + norm.shift[k0 + c];
          }
        }
      }
    }
  }
  return out;
}

std::vector<float> NhwcToNchw(std::span<const float> nhwc, int height, int width, int channels) {
  const std::size_t pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  if (height <= 0 || width <= 0 || channels <= 0 || nhwc.size() != pixels * channels)
    throw std::invalid_argument("NhwcToNchw: size mismatch");
  std::vector<float> out(nhwc.size());
  for (std::size_t p = 0; p < pixels; ++p)
    for (int c = 0; c < channels; ++c)
      out[static_cast<std::size_t>(c) * pixels + p] = nhwc[p * channels + c];
  return out;
}

std::vector<float> NchwToNhwc(std::span<const float> nchw, int height, int width, int channels) {
  const std::size_t pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  if (height <= 0 || width <= 0 || channels <= 0 || nchw.size() != pixels * channels)
    throw std::invalid_argument("NchwToNhwc: size mismatch");
  std::vector<float> out(nchw.size());
  for (int c = 0; c < channels; ++c)
    for (std::size_t p = 0; p < pixels; ++p)
      out[p * channels + c] = nchw[static_cast<std::size_t>(c) * pixels + p];
  return out;
}

ext::ImageBuffer ToRgba8(std::span<const float> rgb, int width, int height) {
  const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  if (width <= 0 || height <= 0 || rgb.size() != pixels * 3)
    throw std::invalid_argument("ToRgba8: size mismatch");
  ext::ImageBuffer out{width, height, std::vector<std::uint8_t>(pixels * 4)};
  for (std::size_t i = 0; i < pixels; ++i) {
    for (int c = 0; c < 3; ++c) {
      const float raw = rgb[i * 3 + c];
      if (!std::isfinite(raw))
        throw std::runtime_error("nonfinite Ideogram 4.6 image output");
      const float clamped = std::clamp(raw, -1.0F, 1.0F);
      const float level = (clamped + 1.0F) * 127.5F;
      // Default rounding mode: ties to even, as torch.round.
      out.rgba[i * 4 + c] = static_cast<std::uint8_t>(std::nearbyint(level));
    }
    out.rgba[i * 4 + 3] = 255;
  }
  return out;
}

ImageDiff CompareRgb(const ext::ImageBuffer& a, const ext::ImageBuffer& b) {
  if (a.width != b.width || a.height != b.height || a.rgba.size() != b.rgba.size() ||
      a.rgba.size() != static_cast<std::size_t>(a.width) * a.height * 4)
    throw std::invalid_argument("CompareRgb: images differ in size (" + std::to_string(a.width) +
                                "x" + std::to_string(a.height) + " vs " +
                                std::to_string(b.width) + "x" + std::to_string(b.height) + ")");
  ImageDiff d;
  double sq = 0, abs_sum = 0;
  const std::size_t pixels = static_cast<std::size_t>(a.width) * a.height;
  for (std::size_t i = 0; i < pixels; ++i) {
    for (int c = 0; c < 3; ++c) {
      const int diff = std::abs(static_cast<int>(a.rgba[i * 4 + c]) - b.rgba[i * 4 + c]);
      sq += static_cast<double>(diff) * diff;
      abs_sum += diff;
      d.max_abs = std::max(d.max_abs, diff);
      d.differing += diff != 0;
    }
  }
  d.values = pixels * 3;
  const double mse = d.values ? sq / static_cast<double>(d.values) : 0.0;
  d.mean_abs = d.values ? abs_sum / static_cast<double>(d.values) : 0.0;
  d.psnr_db = mse > 0 ? 10.0 * std::log10(255.0 * 255.0 / mse)
                      : std::numeric_limits<double>::infinity();
  return d;
}

TensorDiff CompareTensors(std::span<const float> a, std::span<const float> b) {
  if (a.size() != b.size())
    throw std::invalid_argument("CompareTensors: size mismatch (" + std::to_string(a.size()) +
                                " vs " + std::to_string(b.size()) + ")");
  double num = 0, den = 0, aa = 0, ab = 0, mx = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    num += (x - y) * (x - y);
    den += y * y;
    aa += x * x;
    ab += x * y;
    mx = std::max(mx, std::fabs(x - y));
  }
  TensorDiff d;
  d.rel_l2 = den > 0 ? std::sqrt(num / den) : (num > 0 ? std::numeric_limits<double>::infinity() : 0);
  d.cosine = (aa > 0 && den > 0) ? ab / std::sqrt(aa * den) : (aa == den ? 1.0 : 0.0);
  d.max_abs = mx;
  return d;
}

// ---- Edits (owner WP10) ------------------------------------------------------
// Translated from Ideogram4_6Pipeline._encode_reference_image
// (ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d,
// pipeline_ideogram4_6.py:536-577, Apache-2.0): convert("RGB"), snap and
// bicubic resize, x / 127.5 - 1, and the normalisation and 4x4 packing of the
// mean latent.

PreparedReference PrepareReference(const ext::ImageBuffer& image) {
  constexpr int kSide = VaeConfig::kPixelsPerRefToken;  // 32
  PreparedReference out;
  out.image = ToRgb(image);  // throws std::invalid_argument on bad geometry
  const auto [w, h] = SnapReferenceSize(image.width, image.height);
  if (w != image.width || h != image.height) {
    out.image = ResizeBicubic(out.image, w, h);
    out.resized = true;
  }
  if (out.image.width != w || out.image.height != h || w % kSide || h % kSide)
    throw std::logic_error("reference preparation produced " + std::to_string(out.image.width) +
                           "x" + std::to_string(out.image.height));
  out.grid = ReferenceGrid{h / kSide, w / kSide};
  return out;
}

std::vector<float> ReferencePixelsNhwc(const RgbImage& image) {
  const std::size_t n = static_cast<std::size_t>(image.width) * image.height * 3U;
  if (image.width <= 0 || image.height <= 0 || image.rgb.size() != n)
    throw std::invalid_argument("reference pixels: invalid RGB image");
  // torch on the GPU divides by a CPU scalar as a * (1 / b) in float32
  // (div_true_kernel_cuda), so the reference's x / 127.5 is x * float(1 / 127.5f).
  constexpr float kInv = 1.0F / 127.5F;
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const float q = static_cast<float>(image.rgb[i]) * kInv;
    out[i] = q - 1.0F;
  }
  return out;
}

std::vector<float> NormalizePackReference(std::span<const float> mean_nhwc, int latent_h,
                                          int latent_w, const LatentNorm& norm) {
  constexpr int kR = VaeConfig::kRefPatch;          // 4
  constexpr int kRefWidth = kR * kR * kC;           // 512
  if (latent_h <= 0 || latent_w <= 0 || latent_h % kR || latent_w % kR || latent_h > 4096 ||
      latent_w > 4096)
    throw std::invalid_argument("reference latent " + std::to_string(latent_h) + "x" +
                                std::to_string(latent_w) + " is not a multiple of 4");
  if (mean_nhwc.size() != static_cast<std::size_t>(latent_h) * latent_w * kC)
    throw std::invalid_argument("reference latent has " + std::to_string(mean_nhwc.size()) +
                                " values, expected " +
                                std::to_string(static_cast<std::size_t>(latent_h) * latent_w * kC));
  if (norm.shift.size() != kTokenWidth || norm.scale.size() != kTokenWidth)
    throw std::invalid_argument("reference latent: statistics must have 128 values");
  const int gh = latent_h / kR;
  const int gw = latent_w / kR;
  std::vector<float> out(static_cast<std::size_t>(gh) * gw * kRefWidth);
  std::size_t i = 0;
  for (int ty = 0; ty < gh; ++ty)
    for (int tx = 0; tx < gw; ++tx)
      for (int pr = 0; pr < kR; ++pr)
        for (int pc = 0; pc < kR; ++pc) {
          const int y = ty * kR + pr;
          const int x = tx * kR + pc;
          const float* src = mean_nhwc.data() + (static_cast<std::size_t>(y) * latent_w + x) * kC;
          const int k0 = ((y % kP) * kP + (x % kP)) * kC;
          for (int c = 0; c < kC; ++c) {
            const float centred = src[c] - norm.shift[k0 + c];
            out[i++] = centred / norm.scale[k0 + c];
          }
        }
  return out;
}

}  // namespace gufo::models::ideogram46::vae_host
