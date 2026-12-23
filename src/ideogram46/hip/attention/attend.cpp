// Attention dispatcher (owner WP7 after scaffold-1).
#include <stdexcept>
#include <string>

#include "ideogram46/hip/attention/attention.hpp"

namespace gufo::models::ideogram46::hip {

// Whether "auto" picks the fused kernel. The keep rule (docs/QUALITY.md,
// "Attention path") holds on gfx1151: G6 with the fused kernel, G8 and G11
// with it in the full request path, and a median denoise time at 1024x1024
// 49% below the generic path's.
constexpr bool kFusedIsDefault = true;

AttentionPath ResolveAttentionPath(std::string_view option, int head_dim) {
  if (option.empty() || option == "auto")
    return kFusedIsDefault && FusedAttentionAvailable(head_dim) ? AttentionPath::kFused
                                                                : AttentionPath::kGeneric;
  if (option == "generic")
    return AttentionPath::kGeneric;
  if (option == "fused") {
    if (!FusedAttentionAvailable(head_dim))
      throw std::invalid_argument("--ideogram46-attention fused: the fused kernel is not built");
    return AttentionPath::kFused;
  }
  throw std::invalid_argument("unsupported --ideogram46-attention value: " + std::string(option) +
                              " (expected auto, generic or fused)");
}

Matrix Attend(Runtime& rt, AttentionPath path, const Matrix& q, const Matrix& k,
              const Matrix& v, int heads, int head_dim) {
  if (q.rows != k.rows || k.rows != v.rows || q.cols != heads * head_dim ||
      k.cols != q.cols || v.cols != q.cols || q.fp32 || k.fp32 || v.fp32)
    throw std::logic_error("ideogram46 Attend shape mismatch");
  if (path == AttentionPath::kFused) {
    Matrix out = rt.New(q.rows, q.cols);
    if (!FusedAttention256(rt, q, k, v, out, heads, head_dim))
      throw std::logic_error("fused attention does not support this shape");
    return out;
  }
  return rt.GenericAttention(q, k, v, heads, heads, head_dim);
}

}  // namespace gufo::models::ideogram46::hip
