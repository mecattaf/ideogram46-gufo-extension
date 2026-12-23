// Latent packing in Ideogram's (patch_row, patch_col, channel) order.
// Output tokens: (B, gh*gw, 128) <-> latent (32, 2gh, 2gw) through
// view(B, gh, gw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4). Reference tokens:
// z.view(1, 32, gh4, 4, gw4, 4).permute(0, 2, 4, 3, 5, 1).reshape(gh4*gw4, 512).
// Index maps give, for each packed element, the flat index into the
// channel-major latent (c, y, x). Frozen after scaffold-1; WP2 implements.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::ideogram46 {

/// map[token * 128 + j] = flat index of latent (c, y, x) with shape
/// (32, 2*grid_h, 2*grid_w).
std::vector<std::int32_t> OutputPackMap(int grid_h, int grid_w);

/// map[token * 512 + j] = flat index of latent (c, y, x) with shape
/// (32, 4*grid_h, 4*grid_w).
std::vector<std::int32_t> ReferencePackMap(int grid_h, int grid_w);

/// Gather: packed[i] = latent[map[i]]. Scatter: latent[map[i]] = packed[i].
std::vector<float> Pack(std::span<const float> latent, std::span<const std::int32_t> map);
std::vector<float> Unpack(std::span<const float> packed, std::span<const std::int32_t> map,
                          std::size_t latent_size);

}  // namespace gufo::models::ideogram46
