// Variants and diagnostics of the fused head_dim-256 attention kernel (WP7),
// for the tests, the parity driver and the benchmark report. Production code
// reaches the kernel only through Attend() / FusedAttention256() in
// attention.hpp, which use kFusedDefaultPrecision.
#pragma once

#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

/// How the softmax probabilities P enter the P@V product.
enum class FusedPrecision {
  kBf16P,   // P narrowed to BF16 (one WMMA per tile, as krea2 and FlashAttention-2)
  kSplitP,  // P as a BF16 pair hi + lo (two WMMAs per tile, ~16-bit P)
};

/// The precision Attend(kFused) uses.
inline constexpr FusedPrecision kFusedDefaultPrecision = FusedPrecision::kSplitP;

/// FusedAttention256 with an explicit precision. Same contract and checks.
bool FusedAttention256With(Runtime& rt, const Matrix& q, const Matrix& k, const Matrix& v,
                           Matrix& out, int heads, int head_dim, FusedPrecision precision);

/// What the HIP runtime reports for the compiled kernel (hipFuncGetAttributes).
struct FusedKernelInfo {
  bool valid{false};
  int registers{0};            // numRegs (VGPRs per lane)
  long long shared_bytes{0};   // static LDS per workgroup
  long long private_bytes{0};  // scratch per lane; non-zero means register spills
  int max_threads{0};
};

FusedKernelInfo FusedAttention256Info(FusedPrecision precision = kFusedDefaultPrecision);

inline const char* FusedPrecisionName(FusedPrecision precision) {
  return precision == FusedPrecision::kSplitP ? "split-p" : "bf16-p";
}

}  // namespace gufo::models::ideogram46::hip
