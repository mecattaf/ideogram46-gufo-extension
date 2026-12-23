// Position ids, segment ids and indicators of the packed sequence, and the
// FP32 MRoPE tables for the DiT (RESEARCH 3.1, pipeline _build_inputs and
// _reference_position_ids). Frozen after scaffold-1; implementation owned by
// WP2.
#pragma once

#include <vector>

#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46 {

/// Text (p,p,p) for p in [0, n_text); references per Qwen-VL vision recipe
/// shifted to start at n_text; output image (0,row,col) + 65536.
std::vector<Position3> PositionIds(const SequenceLayout& layout);

/// Segment id 1 for every token (batch 1, no padding).
std::vector<std::int32_t> SegmentIds(const SequenceLayout& layout);

/// kTextIndicator / kReferenceIndicator / kOutputImageIndicator per token.
std::vector<std::int32_t> Indicators(const SequenceLayout& layout);

/// MRoPE tables for head_dim 256, one row per token, 256 floats per row in
/// the rotate-half layout emb = cat(freqs, freqs): cos[row * 256 + d] and
/// sin[row * 256 + d]. inv_freq and the products are float32 in torch's
/// order (float32 multiply, then float32 cos/sin).
struct RopeTables {
  int rows{0};
  int dim{256};
  std::vector<float> cos;
  std::vector<float> sin;
};
RopeTables DitRopeTables(const std::vector<Position3>& positions);

}  // namespace gufo::models::ideogram46
