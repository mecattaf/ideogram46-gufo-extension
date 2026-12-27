// Device kernels for MagicPrompt LoRA merge and last-token LM head logits.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

// Computes W[row, col] = bf16(float(W[row, col]) + scale * sum_k B[row, k] * A[k, col]).
// W: [out_dim, in_dim] BF16, A: [rank, in_dim] F32, B: [out_dim, rank] F32.
__global__ void MergeLoraBf16Kernel(std::uint16_t* __restrict__ w_raw,
                                     const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     int out_dim, int in_dim, int rank, float scale, int packed) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= out_dim || col >= in_dim)
    return;

  __shared__ float b_tile[16][16];
  __shared__ float a_tile[16][16];

  float acc = 0.0F;
  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  for (int k0 = 0; k0 < rank; k0 += 16) {
    const int bk = k0 + tx;
    b_tile[ty][tx] = (row < out_dim && bk < rank) ? b[static_cast<std::size_t>(row) * rank + bk] : 0.0F;
    const int ak = k0 + ty;
    a_tile[ty][tx] = (ak < rank && col < in_dim) ? a[static_cast<std::size_t>(ak) * in_dim + col] : 0.0F;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 16; ++k)
      acc = fmaf(b_tile[ty][k], a_tile[k][tx], acc);
    __syncthreads();
  }

  auto* w = reinterpret_cast<__hip_bfloat16*>(w_raw);
  // PackDense layout: [col / 16][row][col % 16] vs row-major [row][col].
  const std::size_t idx =
      packed ? (static_cast<std::size_t>(col / 16) * out_dim * 16 +
                static_cast<std::size_t>(row) * 16 + (col % 16))
             : (static_cast<std::size_t>(row) * in_dim + col);
  const float base = __bfloat162float(w[idx]);
  w[idx] = __float2bfloat16(base + scale * acc);
}

}  // namespace

void MergeLoraBf16(std::uint16_t* weight_bf16, const float* a_f32, const float* b_f32, int out_dim,
                   int in_dim, int rank, float scale, bool packed, hipStream_t stream) {
  const dim3 block(16, 16);
  const dim3 grid((in_dim + 15) / 16, (out_dim + 15) / 16);
  hipLaunchKernelGGL(MergeLoraBf16Kernel, grid, block, 0, stream, weight_bf16, a_f32, b_f32,
                     out_dim, in_dim, rank, scale, packed ? 1 : 0);
  Check(hipGetLastError());
}

void ComputeLastTokenLogits(Runtime& rt, const Matrix& last_hidden_bf16, const Matrix& lm_head_bf16,
                            std::vector<float>& logits_host) {
  // last_hidden_bf16: [1, kHidden] BF16
  // lm_head_bf16:     [kVocab, kHidden] BF16
  // out:              [1, kVocab] FP32
  if (last_hidden_bf16.rows != 1 || last_hidden_bf16.cols != lm_head_bf16.cols)
    throw std::invalid_argument("ComputeLastTokenLogits shape mismatch");
  const int vocab = lm_head_bf16.rows;
  const int hidden = lm_head_bf16.cols;
  Matrix out_f32 = rt.NewF32(1, vocab);

  const float alpha = 1.0F;
  const float beta = 0.0F;
  // Row-major out[1, vocab] = x[1, hidden] * W[vocab, hidden]^T
  // In col-major: out[vocab, 1] = W^T_cm[vocab, hidden] * x_cm[hidden, 1]
  // Since W row-major [vocab, hidden] is col-major [hidden, vocab], op(W)=T.
  BlasCheck(hipblasGemmEx(
      rt.blas(), HIPBLAS_OP_T, HIPBLAS_OP_N, vocab, 1, hidden, &alpha, lm_head_bf16.data,
      HIP_R_16BF, hidden, last_hidden_bf16.data, HIP_R_16BF, hidden, &beta, out_f32.data,
      HIP_R_32F, vocab, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

  logits_host.resize(static_cast<std::size_t>(vocab));
  Check(hipMemcpyAsync(logits_host.data(), out_f32.data,
                       static_cast<std::size_t>(vocab) * sizeof(float), hipMemcpyDeviceToHost,
                       rt.stream()));
  rt.Synchronize();
}

}  // namespace gufo::models::ideogram46::hip
