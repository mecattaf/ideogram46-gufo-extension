// DiT attention behind one frozen signature: bidirectional, no mask, batch 1.
// q, k, v are token-major [tokens, heads * head_dim] BF16, with QK RMSNorm and
// MRoPE already applied to q and k (WP4's rope kernels); the result is
// token-major [tokens, heads * head_dim] BF16, softmax scale 1/sqrt(head_dim).
// Frozen after scaffold-1. Owner of this directory: WP7 (fused path); the
// generic path is Runtime::GenericAttention (shared runtime).
#pragma once

#include <string_view>

#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

enum class AttentionPath { kGeneric, kFused };

/// True when the fused kernel is built for this head_dim (WP7).
bool FusedAttentionAvailable(int head_dim);

/// "auto" -> kFused if available and adopted as default (section 6 keep rule),
/// else kGeneric; "generic"; "fused" (throws std::invalid_argument when not
/// available). Empty means "auto".
AttentionPath ResolveAttentionPath(std::string_view option, int head_dim);

Matrix Attend(Runtime& rt, AttentionPath path, const Matrix& q, const Matrix& k,
              const Matrix& v, int heads, int head_dim);

/// The fused kernel (attention_fused.hip). Returns false when the shape is
/// not supported; never falls back silently inside Attend.
bool FusedAttention256(Runtime& rt, const Matrix& q, const Matrix& k, const Matrix& v,
                       Matrix& out, int heads, int head_dim);

}  // namespace gufo::models::ideogram46::hip
