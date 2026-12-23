// Latent statistics from vae/bn.* (owner WP2). The tiling for reference
// tokens translates the shift/scale tiling of
// Ideogram4_6Pipeline._encode_reference_image (ideogram-oss/ideogram4.6@8d4685de,
// Apache-2.0): the 128 statistics are per (patch_row, patch_col, channel) slot
// of the 2x2 output patch, repeated over the latent grid, so slot
// (pr, pc, c) of a 4x4 reference token reads statistic
// (pr % 2, pc % 2, c).
#include "ideogram46/host/latent_norm.hpp"

#include <cmath>
#include <stdexcept>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {

LatentNorm LatentNorm::FromRunningStats(std::span<const float> running_mean,
                                        std::span<const float> running_var, float eps) {
  if (running_mean.size() != 128 || running_var.size() != 128)
    throw std::runtime_error("vae bn statistics must have 128 values each");
  LatentNorm norm;
  norm.shift.assign(running_mean.begin(), running_mean.end());
  norm.scale.resize(128);
  for (std::size_t i = 0; i < 128; ++i) {
    if (!(running_var[i] >= 0) || !std::isfinite(running_var[i]))
      throw std::runtime_error("invalid vae bn.running_var");
    norm.scale[i] = std::sqrt(running_var[i] + eps);
  }
  return norm;
}

LatentNorm LatentNorm::TiledForReference() const {
  constexpr int kC = VaeConfig::kLatentChannels;
  constexpr int kP = VaeConfig::kPatch;
  constexpr int kR = VaeConfig::kRefPatch;
  if (shift.size() != static_cast<std::size_t>(kP * kP * kC) || scale.size() != shift.size())
    throw std::logic_error("LatentNorm::TiledForReference needs 128 statistics");
  LatentNorm out;
  out.shift.resize(static_cast<std::size_t>(kR * kR * kC));
  out.scale.resize(out.shift.size());
  std::size_t j = 0;
  for (int pr = 0; pr < kR; ++pr)
    for (int pc = 0; pc < kR; ++pc)
      for (int c = 0; c < kC; ++c, ++j) {
        const auto k = static_cast<std::size_t>(((pr % kP) * kP + (pc % kP)) * kC + c);
        out.shift[j] = shift[k];
        out.scale[j] = scale[k];
      }
  return out;
}

}  // namespace gufo::models::ideogram46
