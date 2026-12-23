// Qwen3-VL-8B text tower (language_model.* only) producing the 13-tap
// conditioning features of Ideogram 4.6. Frozen after scaffold-1; the
// implementation (text_encoder.cpp and any private files here) is owned by
// WP3.
//
// Contract: causal attention over the n prompt tokens (batch 1, no padding),
// text-only RoPE (positions (p,p,p) collapse interleaved MRoPE to 1D RoPE,
// theta 5e6); taps after decoder layers TextConfig::kTaps (layer 35 raw, before
// the final norm); features[p, c * 13 + i] = tap_i[p, c] (layer index fastest),
// [n, 53248] BF16.
#pragma once

#include <cstdint>
#include <gufo/ext/image.hpp>
#include <span>

#include "ideogram46/hip/common/observe.hpp"
#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

class TextEncoder {
public:
  explicit TextEncoder(Runtime& rt);

  /// Uploads text_encoder.language_model.* (bounded staged upload); idempotent.
  void Load();
  /// Drops the encoder's device weights.
  void Release();
  bool Loaded() const { return loaded_; }

  /// Dumps: enc.embed, enc.layer{00,17,35}.in, enc.tap{00..12}, enc.features.
  Matrix Encode(std::span<const std::int32_t> ids, const ext::CancellationCheck& cancelled,
                const StageObserver* observer = nullptr);

  /// One decoder layer on a matched input [n, 4096] BF16 (G5 layers 0/17/35).
  Matrix Layer(int layer, const Matrix& hidden);

private:
  Runtime& rt_;
  bool loaded_{false};
};

}  // namespace gufo::models::ideogram46::hip
