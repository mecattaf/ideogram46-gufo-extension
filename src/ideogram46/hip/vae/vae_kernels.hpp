// Device kernels private to the VAE area (owner WP5).
#pragma once

#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

/// GroupNorm with 32 groups on channel-last BF16 activations [pixels, C]
/// (C a multiple of 32, at most 1024), optionally followed by swish.
///
/// Unlike the shared Runtime::GroupNorm32 (float atomics, one rounding), this
/// one is deterministic (fixed reduction order: per-chunk partial sums, then
/// one FP64 combine per group; two passes for mean and centred variance) and
/// rounds where the reference's eager PyTorch BF16 graph rounds:
///   y = bf16(a * x + b), a = rstd * gamma, b = beta - a * mean (FP32);
///   swish: bf16(y * bf16(1 / (1 + exp(-y)))).
Matrix VaeGroupNorm(Runtime& rt, const Matrix& x, const Matrix& w, const Matrix& b, float eps,
                    bool silu);

}  // namespace gufo::models::ideogram46::hip
