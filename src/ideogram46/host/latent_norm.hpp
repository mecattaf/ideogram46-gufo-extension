// Latent normalisation statistics of the VAE, read from the checkpoint's
// vae/bn.running_mean and vae/bn.running_var (128 values each, in the packed
// (patch_row, patch_col, channel) order, channel fastest). Decode applies
// z * scale + shift to packed output tokens, encode (z - shift) / scale.
// Frozen after scaffold-1; WP2 implements, WP5/WP10 use.
#pragma once

#include <span>
#include <vector>

namespace gufo::models::ideogram46 {

struct LatentNorm {
  std::vector<float> shift;  // 128 values: bn.running_mean
  std::vector<float> scale;  // 128 values: sqrt(bn.running_var + 1e-4)

  /// Build from the raw running statistics (FP32, 128 values each).
  static LatentNorm FromRunningStats(std::span<const float> running_mean,
                                     std::span<const float> running_var,
                                     float eps = 1e-4F);
  /// For reference tokens: the 128-vector tiled to 512 in (pr, pc, c) order
  /// of the 4x4 patch (see packing.hpp).
  LatentNorm TiledForReference() const;
};

}  // namespace gufo::models::ideogram46
