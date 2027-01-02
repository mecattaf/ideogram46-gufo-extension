// Private device helpers of the Qwen3-VL text tower (owner WP3; not a frozen
// header). The two norm helpers round like transformers' Qwen3VLText
// modules in BF16 rather than like the shared runtime's single-rounding
// kernels:
//   RMSNorm:   y = bf16(w * bf16(x * rsqrt(mean(x^2) + eps)))
//   q/k norm:  the same over each 128-wide head, then
//   RoPE:      out = bf16(bf16(y * cos) + bf16(rotate_half(y) * sin)),
//              cos/sin computed in float32 (inv_freq = 1 / theta^(2i/128),
//              angle = inv_freq * p) and rounded to BF16, rotate-half layout.
#pragma once

#include <span>
#include <vector>

#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46::hip::text {

/// [rows, cols] BF16 RMSNorm with HF Qwen3 rounding; `w` is [cols].
Matrix RmsNorm(Runtime& rt, const Matrix& x, const Matrix& w, float eps);

/// Text RoPE tables for positions 0..rows-1, [rows, 64] BF16 each.
struct RopeTables {
  Matrix cos;
  Matrix sin;
  int rows{0};
};
/// Host float values of the tables (already rounded to BF16), row-major
/// [rows, 64]; `sine` picks sin over cos.
std::vector<float> RopeTableHost(int rows, double theta, bool sine);
RopeTables MakeRopeTables(Runtime& rt, int rows, double theta);
/// The same for interleaved MRoPE positions (sections 24, 20, 20): frequency i
/// rotates by h for i = 1, 4, ..., 58, by w for i = 2, 5, ..., 59 and by t
/// otherwise (transformers, Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope).
std::vector<float> RopeTableHost(std::span<const Position3> positions, double theta, bool sine);
RopeTables MakeRopeTables(Runtime& rt, std::span<const Position3> positions, double theta);

/// q_norm/k_norm + RoPE on token-major x [rows, heads * 128], written
/// head-major to out_hm [heads * rows, 128] (the layout of Runtime::Attention).
void QkNormRope(Runtime& rt, const Matrix& x, const Matrix& w, const RopeTables& tables,
                Matrix& out_hm, int heads, float eps);

/// stacked[p, c * taps + slot] = src[p, c] (the layer index varies fastest,
/// reference: stack(dim=-1).reshape).
void GatherTap(Runtime& rt, const Matrix& src, Matrix& stacked, int slot, int taps);

}  // namespace gufo::models::ideogram46::hip::text
