// Internal to the host package (not a frozen interface): the float32 inverse
// frequency table behind DitRopeTables, exposed for the G3 check.
#pragma once

#include <span>

namespace gufo::models::ideogram46 {

/// The 128 inv_freq values of the DiT MRoPE (head_dim 256, theta 5e6).
std::span<const float> DitRopeInvFreq();

}  // namespace gufo::models::ideogram46
