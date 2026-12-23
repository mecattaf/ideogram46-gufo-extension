// Host-side (CPU) parts of the VAE decode: latent denormalisation, unpacking
// of output tokens, image output conversion and the uint8 image comparison of
// G9. No HIP headers: this file is compiled into gufo_ideogram46_host so that
// CPU tests can check it. Owner: WP5.
//
// Translated from the Apache-2.0 reference (ideogram-oss/ideogram4.6@8d4685de,
// pipeline_ideogram4_6.py `_decode`, lines 960-978); see THIRD_PARTY_NOTICES.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include <span>
#include <vector>

#include "ideogram46/host/latent_norm.hpp"
#include "ideogram46/host/resize.hpp"
#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46::vae_host {

/// Sampler output tokens [grid_h * grid_w, 128] (FP32, normalised, element
/// k = (patch_row * 2 + patch_col) * 32 + channel) -> denormalised latent in
/// NHWC order [(2 grid_h) * (2 grid_w), 32]: z * scale[k] + shift[k] in FP32
/// (one multiply, one add, as the reference's two elementwise kernels), then
/// view(gh, gw, 2, 2, 32).permute(c, gh, pr, gw, pc) written channel-last.
std::vector<float> DenormUnpackNhwc(std::span<const float> packed, int grid_h, int grid_w,
                                    const LatentNorm& norm);

/// [h * w, c] channel-last -> [c, h, w] channel-major (for stage dumps, which
/// follow the reference's NCHW layout).
std::vector<float> NhwcToNchw(std::span<const float> nhwc, int height, int width, int channels);
/// [c, h, w] -> [h * w, c].
std::vector<float> NchwToNhwc(std::span<const float> nchw, int height, int width, int channels);

/// Decoder output, RGB channel-last [width * height, 3] in model range ->
/// RGBA (alpha 255): clamp(-1, 1), round((x + 1) * 127.5) with ties to even
/// (torch.round). Throws std::runtime_error on a non-finite value.
ext::ImageBuffer ToRgba8(std::span<const float> rgb, int width, int height);

/// uint8 comparison over the RGB channels (alpha ignored) for G9/G11.
struct ImageDiff {
  double psnr_db{0};        // 10 log10(255^2 / MSE); +inf when identical
  double mean_abs{0};       // mean |a - b| in levels
  int max_abs{0};           // largest |a - b| in levels
  std::size_t values{0};    // compared channel values
  std::size_t differing{0}; // values with a != b
};
/// Throws std::invalid_argument when the sizes differ.
ImageDiff CompareRgb(const ext::ImageBuffer& a, const ext::ImageBuffer& b);

/// Relative L2 norm ||a - b|| / ||b|| (FP64 accumulation) and cosine.
struct TensorDiff {
  double rel_l2{0};
  double cosine{0};
  double max_abs{0};
};
TensorDiff CompareTensors(std::span<const float> a, std::span<const float> b);

// ---- Edits (owner WP10). Translated from the Apache-2.0 reference's
// `_encode_reference_image` (pipeline_ideogram4_6.py:536-577).

/// One reference image as the VAE encoder receives it: RGB, both sides
/// multiples of 32 (`_snap_reference_size`), and its grid in reference tokens.
struct PreparedReference {
  RgbImage image;
  ReferenceGrid grid;
  bool resized{false};  // Pillow bicubic was applied (the size was not snapped)
};

/// image.convert("RGB") (alpha dropped), then `_snap_reference_size` and
/// Image.resize(BICUBIC) only when the snapped size differs. Expects a request
/// that ValidateRequest accepted; throws std::invalid_argument otherwise.
PreparedReference PrepareReference(const ext::ImageBuffer& image);

/// x = pixels / 127.5 - 1.0 as torch computes it on the device: p * float(1 / 127.5)
/// then - 1, each rounded to float32; channel-last [h * w, 3]. The caller rounds
/// to BF16 on upload, as the reference's x.to(bfloat16).
std::vector<float> ReferencePixelsNhwc(const RgbImage& image);

/// Mean latent of one reference, channel-last [latent_h * latent_w, 32]
/// (FP32 values of the BF16 encoder output) -> normalised, 4x4-packed tokens
/// [(latent_h / 4) * (latent_w / 4), 512]: (z - shift) / scale in float32 with
/// the 128 statistics tiled over the latent grid (slot (y % 2, x % 2, c)),
/// then z.view(32, gh, 4, gw, 4).permute(gh, gw, 4, 4, c).
std::vector<float> NormalizePackReference(std::span<const float> mean_nhwc, int latent_h,
                                          int latent_w, const LatentNorm& norm);

}  // namespace gufo::models::ideogram46::vae_host
