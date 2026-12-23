// QK RMSNorm over head_dim 256 followed by rotate-half MRoPE with FP32
// tables (positions.hpp DitRopeTables uploaded as FP32 [rows, 256]). Frozen
// after scaffold-1; implementation (rope.hip) owned by WP4.
#pragma once

#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

/// x: token-major [rows, heads * 256] BF16; norm_w: [256] BF16; cos/sin FP32
/// [rows, 256]. Returns token-major BF16, rounding as the reference.
Matrix QkNormRope(Runtime& rt, const Matrix& x, const Matrix& norm_w, const Matrix& cos,
                  const Matrix& sin, int heads, float eps);

}  // namespace gufo::models::ideogram46::hip
