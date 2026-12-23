// Latent packing index maps (owner WP2).
//
// Translates the unpack of Ideogram4_6Pipeline._decode and the reference
// packing of _encode_reference_image (pipeline_ideogram4_6.py,
// ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d,
// Apache-2.0):
//   output:    (gh*gw, 128) -> view(gh, gw, 2, 2, 32).permute(c, gh, 2, gw, 2)
//   reference: (32, 4gh, 4gw) -> view(32, gh, 4, gw, 4).permute(gh, gw, 4, 4, c)
// In both, a token's channel index is (patch_row, patch_col, channel) with the
// channel fastest.
#include "ideogram46/host/packing.hpp"

#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {
namespace {

std::vector<std::int32_t> PatchMap(int grid_h, int grid_w, int patch) {
  constexpr int kC = VaeConfig::kLatentChannels;  // 32
  if (grid_h <= 0 || grid_w <= 0)
    throw std::invalid_argument("pack map: grid must be positive");
  const long long latent_h = static_cast<long long>(grid_h) * patch;
  const long long latent_w = static_cast<long long>(grid_w) * patch;
  const long long total = latent_h * latent_w * kC;
  if (total > (1LL << 30))
    throw std::invalid_argument("pack map: grid " + std::to_string(grid_h) + "x" +
                                std::to_string(grid_w) + " is too large");
  const long long plane = latent_h * latent_w;
  std::vector<std::int32_t> map(static_cast<std::size_t>(total));
  std::size_t i = 0;
  for (int gy = 0; gy < grid_h; ++gy)
    for (int gx = 0; gx < grid_w; ++gx)
      for (int pr = 0; pr < patch; ++pr)
        for (int pc = 0; pc < patch; ++pc) {
          const long long y = static_cast<long long>(gy) * patch + pr;
          const long long x = static_cast<long long>(gx) * patch + pc;
          for (int c = 0; c < kC; ++c)
            map[i++] = static_cast<std::int32_t>(c * plane + y * latent_w + x);
        }
  return map;
}

}  // namespace

std::vector<std::int32_t> OutputPackMap(int grid_h, int grid_w) {
  return PatchMap(grid_h, grid_w, VaeConfig::kPatch);
}

std::vector<std::int32_t> ReferencePackMap(int grid_h, int grid_w) {
  return PatchMap(grid_h, grid_w, VaeConfig::kRefPatch);
}

std::vector<float> Pack(std::span<const float> latent, std::span<const std::int32_t> map) {
  std::vector<float> out(map.size());
  for (std::size_t i = 0; i < map.size(); ++i) {
    const auto j = static_cast<std::size_t>(map[i]);
    if (map[i] < 0 || j >= latent.size())
      throw std::out_of_range("pack index out of range");
    out[i] = latent[j];
  }
  return out;
}

std::vector<float> Unpack(std::span<const float> packed, std::span<const std::int32_t> map,
                          std::size_t latent_size) {
  if (packed.size() != map.size())
    throw std::invalid_argument("unpack size mismatch");
  std::vector<float> out(latent_size);
  for (std::size_t i = 0; i < map.size(); ++i) {
    const auto j = static_cast<std::size_t>(map[i]);
    if (map[i] < 0 || j >= latent_size)
      throw std::out_of_range("unpack index out of range");
    out[j] = packed[i];
  }
  return out;
}

}  // namespace gufo::models::ideogram46
