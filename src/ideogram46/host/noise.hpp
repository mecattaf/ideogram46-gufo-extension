// Start noise. TorchRandn reproduces
// torch.randn(count, generator=torch.Generator("cpu").manual_seed(seed))
// (MT19937, 24-bit uniforms, 16-wide Box-Muller). Noise files replay the
// reference's captured noise for parity. Frozen after scaffold-1; WP2 owns.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace gufo::models::ideogram46 {

std::vector<float> TorchRandn(std::size_t count, std::uint64_t seed);

/// Read a float32 .npy file holding exactly `count` values (any shape).
std::vector<float> ReadNoiseFile(const std::filesystem::path& path, std::size_t count);

}  // namespace gufo::models::ideogram46
