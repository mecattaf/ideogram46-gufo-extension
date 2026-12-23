// QK RMSNorm + MRoPE for head_dim 256 (WP4). One 256-thread block per
// (token, head), in the spirit of ming_image's NormalizeRope
// (mminggmmingg/ming-image-gufo-extension@1cd92eda hip/kernels.hip:1388, MIT)
// widened to 256 with FP32 tables. Rounding as the reference
// (ideogram4.6@8d4685de modeling_ideogram4_6.py L54-L65, L146-L154; Apache-2.0):
//   n   = R(x * rstd * w)                 F.rms_norm (torch 2.13 fused: one rounding)
//   c,s = R(cos), R(sin)                  cos.to(h.dtype) in Transformer.forward
//   y   = R(R(n * c) + R(rotate_half(n) * s)),  rotate_half(n) = cat(-n[128:], n[:128])
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <stdexcept>

#include "ideogram46/hip/common/bf16.hpp"
#include "ideogram46/hip/dit/rope.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

using B = hip_bfloat16;
constexpr int kDim = 256;

__device__ __forceinline__ float R(float x) { return static_cast<float>(Bf16(x)); }

__global__ __launch_bounds__(kDim) void QkNormRope256Kernel(const B* x, const B* w,
                                                            const float* cos, const float* sin,
                                                            B* y, int heads, float eps) {
  __shared__ float partial[kDim / 32];
  __shared__ float normed[kDim];
  const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
  const auto base = (static_cast<std::size_t>(row) * heads + head) * kDim;
  const float v = float(x[base + d]);
  float square = v * v;
#pragma unroll
  for (int off = 16; off; off /= 2)
    square += __shfl_xor(square, off, 32);
  if (d % 32 == 0)
    partial[d / 32] = square;
  __syncthreads();
  float total = 0;
#pragma unroll
  for (int i = 0; i < kDim / 32; ++i)
    total += partial[i];
  const float rstd = rsqrtf(total / static_cast<float>(kDim) + eps);
  const float n = R(v * rstd * float(w[d]));
  normed[d] = n;
  __syncthreads();
  const float rotated = d < kDim / 2 ? -normed[d + kDim / 2] : normed[d - kDim / 2];
  const auto table = static_cast<std::size_t>(row) * kDim + d;
  const float c = R(cos[table]), s = R(sin[table]);
  y[base + d] = Bf16(R(n * c) + R(rotated * s));
}

}  // namespace

Matrix QkNormRope(Runtime& rt, const Matrix& x, const Matrix& norm_w, const Matrix& cos,
                  const Matrix& sin, int heads, float eps) {
  if (x.packed || x.fp32 || heads <= 0 || x.cols != heads * kDim || norm_w.fp32 ||
      norm_w.size() != static_cast<std::size_t>(kDim) || !cos.fp32 || !sin.fp32 ||
      cos.rows != x.rows || sin.rows != x.rows || cos.cols != kDim || sin.cols != kDim)
    throw std::logic_error("ideogram46 QkNormRope shape mismatch (x [rows, heads*256] BF16, "
                           "w [256] BF16, cos/sin FP32 [rows, 256])");
  auto out = rt.New(x.rows, x.cols);
  if (x.rows == 0)
    return out;
  QkNormRope256Kernel<<<dim3(x.rows, heads), kDim, 0, rt.stream()>>>(
      reinterpret_cast<const B*>(x.data), reinterpret_cast<const B*>(norm_w.data),
      reinterpret_cast<const float*>(cos.data), reinterpret_cast<const float*>(sin.data),
      reinterpret_cast<B*>(out.data), heads, eps);
  Check(hipGetLastError());
  return out;
}

}  // namespace gufo::models::ideogram46::hip
