// Device kernels of the magic prompt: the LoRA's output delta, the MLP's gated
// product and the last token's logits. Rounding follows HookedLora._hook of
// ideogram-oss/ideogram4.6@8d4685de (the delta in FP32, one rounding back to
// BF16) and Qwen3VLTextMLP (BF16 after the activation and after the product).
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <stdexcept>
#include <vector>

#include "ideogram46/hip/common/bf16.hpp"
#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

__global__ void AddScaledKernel(hip_bfloat16* __restrict__ out, const float* __restrict__ delta,
                                float scale, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = Bf16(float(out[i]) + delta[i] * scale);
}

__global__ void GatedProductKernel(const hip_bfloat16* __restrict__ gate,
                                   const hip_bfloat16* __restrict__ up,
                                   hip_bfloat16* __restrict__ out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = Bf16(float(SiluBf16(gate[i])) * float(up[i]));
}

dim3 Blocks(std::size_t n) { return dim3(static_cast<std::uint32_t>((n + 255) / 256)); }

// y = x w^T in FP32, all row-major.
Matrix Gemm32(Runtime& rt, const Matrix& x, const Matrix& w) {
  if (!x.fp32 || !w.fp32 || x.cols != w.cols)
    throw std::logic_error("ideogram46 magic prompt: LoRA shape mismatch");
  Matrix y = rt.NewF32(x.rows, w.rows);
  const float alpha = 1.0F, beta = 0.0F;
  BlasCheck(hipblasSgemm(rt.blas(), HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, x.rows, x.cols, &alpha,
                         static_cast<const float*>(w.data), w.cols,
                         static_cast<const float*>(x.data), x.cols, &beta,
                         static_cast<float*>(y.data), y.cols));
  return y;
}

}  // namespace

void AddLora(Runtime& rt, const Matrix& x_f32, const LoraPair& lora, float scale, Matrix& out) {
  const Matrix delta = Gemm32(rt, Gemm32(rt, x_f32, lora.a), lora.b);
  if (out.fp32 || out.rows != delta.rows || out.cols != delta.cols)
    throw std::logic_error("ideogram46 magic prompt: LoRA output shape mismatch");
  hipLaunchKernelGGL(AddScaledKernel, Blocks(out.size()), dim3(256), 0, rt.stream(),
                     static_cast<hip_bfloat16*>(out.data), static_cast<const float*>(delta.data),
                     scale, out.size());
  Check(hipGetLastError());
}

Matrix GatedProduct(Runtime& rt, const Matrix& gate, const Matrix& up) {
  if (gate.fp32 || up.fp32 || gate.rows != up.rows || gate.cols != up.cols)
    throw std::logic_error("ideogram46 magic prompt: gate and up differ in shape");
  Matrix out = rt.New(gate.rows, gate.cols);
  hipLaunchKernelGGL(GatedProductKernel, Blocks(out.size()), dim3(256), 0, rt.stream(),
                     static_cast<const hip_bfloat16*>(gate.data),
                     static_cast<const hip_bfloat16*>(up.data),
                     static_cast<hip_bfloat16*>(out.data), out.size());
  Check(hipGetLastError());
  return out;
}

std::vector<float> Logits(Runtime& rt, const Matrix& hidden, const Matrix& lm_head) {
  if (hidden.rows != 1 || hidden.cols != lm_head.cols)
    throw std::logic_error("ideogram46 magic prompt: logits shape mismatch");
  Matrix out = rt.NewF32(1, lm_head.rows);
  const float alpha = 1.0F, beta = 0.0F;
  BlasCheck(hipblasGemmEx(rt.blas(), HIPBLAS_OP_T, HIPBLAS_OP_N, lm_head.rows, 1, hidden.cols,
                          &alpha, lm_head.data, HIP_R_16BF, lm_head.cols, hidden.data, HIP_R_16BF,
                          hidden.cols, &beta, out.data, HIP_R_32F, lm_head.rows,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  return rt.Download(out);
}

}  // namespace gufo::models::ideogram46::hip
