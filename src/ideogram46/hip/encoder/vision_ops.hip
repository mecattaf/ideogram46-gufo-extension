// Device kernels for the Qwen3-VL-8B Vision Tower (hidden=1152, heads=16, head_dim=72).
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "ideogram46/hip/encoder/vision_tower.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

__device__ __forceinline__ float ToF(std::uint16_t v) {
  return __bfloat162float(*reinterpret_cast<const __hip_bfloat16*>(&v));
}

__device__ __forceinline__ std::uint16_t ToB(float v) {
  __hip_bfloat16 b = __float2bfloat16(v);
  return *reinterpret_cast<const std::uint16_t*>(&b);
}

__global__ void LayerNormKernel(const std::uint16_t* __restrict__ x,
                                const std::uint16_t* __restrict__ w,
                                const std::uint16_t* __restrict__ b,
                                std::uint16_t* __restrict__ out,
                                int rows, int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows)
    return;
  const std::uint16_t* xr = x + static_cast<std::size_t>(row) * cols;
  std::uint16_t* yr = out + static_cast<std::size_t>(row) * cols;

  __shared__ float s_sum[256];
  float local_sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    local_sum += ToF(xr[c]);
  s_sum[threadIdx.x] = local_sum;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
    __syncthreads();
  }
  const float mean = s_sum[0] / static_cast<float>(cols);

  float local_var = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float d = ToF(xr[c]) - mean;
    local_var += d * d;
  }
  s_sum[threadIdx.x] = local_var;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_sum[0] / static_cast<float>(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float y = (ToF(xr[c]) - mean) * inv_std;
    yr[c] = ToB(y * ToF(w[c]) + ToF(b[c]));
  }
}

__global__ void GeluTanhKernel(std::uint16_t* __restrict__ x, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float v = ToF(x[i]);
  const float c = 0.7978845608028654F * (v + 0.044715F * v * v * v);
  x[i] = ToB(0.5F * v * (1.0F + tanhf(c)));
}

__global__ void AddBiasKernel(std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ b,
                              int rows, int cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (idx >= total)
    return;
  x[idx] = ToB(ToF(x[idx]) + ToF(b[idx % static_cast<std::size_t>(cols)]));
}

__global__ void AddInplaceKernel(std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ y,
                                 std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  x[i] = ToB(ToF(x[i]) + ToF(y[i]));
}

// qkv: [seq, 3 * dim] BF16 -> q_hm, k_hm, v_hm: [heads, seq, head_dim] BF16
// Applies rotate-half 2D vision RoPE to Q and K.
__global__ void QkvSplitRopeKernel(const std::uint16_t* __restrict__ qkv,
                                   const float* __restrict__ cos_tab,
                                   const float* __restrict__ sin_tab,
                                   std::uint16_t* __restrict__ q_hm,
                                   std::uint16_t* __restrict__ k_hm,
                                   std::uint16_t* __restrict__ v_hm,
                                   int seq_len, int heads, int head_dim) {
  const int d = threadIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.x;
  if (t >= seq_len || h >= heads || d >= head_dim)
    return;
  const int dim = heads * head_dim;
  const int half = head_dim / 2;
  const std::size_t row_off = static_cast<std::size_t>(t) * (3 * dim);
  const std::size_t hm_idx = (static_cast<std::size_t>(h) * seq_len + t) * head_dim + d;
  const std::size_t c_idx = static_cast<std::size_t>(t) * half + (d % half);

  const float cv = cos_tab[c_idx];
  const float sv = sin_tab[c_idx];

  const int q_base = h * head_dim;
  const float q0 = ToF(qkv[row_off + q_base + d]);
  const float qr = (d < half) ? -ToF(qkv[row_off + q_base + d + half])
                              : ToF(qkv[row_off + q_base + d - half]);
  q_hm[hm_idx] = ToB(q0 * cv + qr * sv);

  const int k_base = dim + h * head_dim;
  const float k0 = ToF(qkv[row_off + k_base + d]);
  const float kr = (d < half) ? -ToF(qkv[row_off + k_base + d + half])
                              : ToF(qkv[row_off + k_base + d - half]);
  k_hm[hm_idx] = ToB(k0 * cv + kr * sv);

  const int v_base = 2 * dim + h * head_dim;
  v_hm[hm_idx] = qkv[row_off + v_base + d];
}

__global__ void SoftmaxRowsKernel(float* __restrict__ scores, int total_rows, int seq_len,
                                  float scale) {
  const int row = blockIdx.x;
  if (row >= total_rows)
    return;
  float* s = scores + static_cast<std::size_t>(row) * seq_len;
  __shared__ float buf[256];
  float mx = -1e30F;
  for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
    const float v = s[i] * scale;
    s[i] = v;
    mx = fmaxf(mx, v);
  }
  buf[threadIdx.x] = mx;
  __syncthreads();
  for (unsigned int k = blockDim.x / 2; k > 0; k >>= 1) {
    if (threadIdx.x < k)
      buf[threadIdx.x] = fmaxf(buf[threadIdx.x], buf[threadIdx.x + k]);
    __syncthreads();
  }
  mx = buf[0];
  float sum = 0.0F;
  for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
    const float e = expf(s[i] - mx);
    s[i] = e;
    sum += e;
  }
  buf[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int k = blockDim.x / 2; k > 0; k >>= 1) {
    if (threadIdx.x < k)
      buf[threadIdx.x] += buf[threadIdx.x + k];
    __syncthreads();
  }
  const float inv = 1.0F / buf[0];
  for (int i = threadIdx.x; i < seq_len; i += blockDim.x)
    s[i] *= inv;
}

__global__ void F32ToBf16Kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  dst[i] = ToB(src[i]);
}

__global__ void HeadMajorToTokenMajorKernel(const std::uint16_t* __restrict__ hm,
                                            std::uint16_t* __restrict__ tm,
                                            int seq_len, int heads, int head_dim) {
  const int d = threadIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.x;
  if (t >= seq_len || h >= heads || d >= head_dim)
    return;
  const int dim = heads * head_dim;
  tm[static_cast<std::size_t>(t) * dim + h * head_dim + d] =
      hm[(static_cast<std::size_t>(h) * seq_len + t) * head_dim + d];
}

__global__ void Merge2x2Kernel(const std::uint16_t* __restrict__ src,
                               std::uint16_t* __restrict__ dst,
                               int num_merged, int dim) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(num_merged) * 4 * dim;
  if (idx >= total)
    return;
  dst[idx] = src[idx];
}

}  // namespace

void VisionLayerNorm(Runtime& rt, const Matrix& x, const Matrix& weight, const Matrix& bias,
                     Matrix& out, float eps) {
  hipLaunchKernelGGL(LayerNormKernel, dim3(x.rows), dim3(256), 0, rt.stream(),
                     reinterpret_cast<const std::uint16_t*>(x.data),
                     reinterpret_cast<const std::uint16_t*>(weight.data),
                     reinterpret_cast<const std::uint16_t*>(bias.data),
                     reinterpret_cast<std::uint16_t*>(out.data), x.rows, x.cols, eps);
  Check(hipGetLastError());
}

void VisionGeluTanhInplace(Runtime& rt, Matrix& x) {
  const std::size_t n = x.size();
  hipLaunchKernelGGL(GeluTanhKernel, dim3((n + 255) / 256), dim3(256), 0, rt.stream(),
                     reinterpret_cast<std::uint16_t*>(x.data), n);
  Check(hipGetLastError());
}

void VisionAddBiasInplace(Runtime& rt, Matrix& x, const Matrix& bias) {
  const std::size_t n = x.size();
  hipLaunchKernelGGL(AddBiasKernel, dim3((n + 255) / 256), dim3(256), 0, rt.stream(),
                     reinterpret_cast<std::uint16_t*>(x.data),
                     reinterpret_cast<const std::uint16_t*>(bias.data), x.rows, x.cols);
  Check(hipGetLastError());
}

void VisionAddPosEmbedInplace(Runtime& rt, Matrix& x, const Matrix& pos_embed) {
  const std::size_t n = x.size();
  hipLaunchKernelGGL(AddInplaceKernel, dim3((n + 255) / 256), dim3(256), 0, rt.stream(),
                     reinterpret_cast<std::uint16_t*>(x.data),
                     reinterpret_cast<const std::uint16_t*>(pos_embed.data), n);
  Check(hipGetLastError());
}

void VisionQkvSplitRope(Runtime& rt, const Matrix& qkv, const Matrix& cos_tab,
                        const Matrix& sin_tab, Matrix& q_hm, Matrix& k_hm, Matrix& v_hm,
                        int seq_len, int heads, int head_dim) {
  hipLaunchKernelGGL(QkvSplitRopeKernel, dim3(seq_len, heads), dim3(head_dim), 0, rt.stream(),
                     reinterpret_cast<const std::uint16_t*>(qkv.data),
                     reinterpret_cast<const float*>(cos_tab.data),
                     reinterpret_cast<const float*>(sin_tab.data),
                     reinterpret_cast<std::uint16_t*>(q_hm.data),
                     reinterpret_cast<std::uint16_t*>(k_hm.data),
                     reinterpret_cast<std::uint16_t*>(v_hm.data), seq_len, heads, head_dim);
  Check(hipGetLastError());
}

void VisionAttention(Runtime& rt, const Matrix& q_hm, const Matrix& k_hm, const Matrix& v_hm,
                     Matrix& out, int seq_len, int heads, int head_dim) {
  const float alpha = 1.0F;
  const float beta = 0.0F;
  const std::size_t qkv_stride = static_cast<std::size_t>(seq_len) * head_dim;
  const std::size_t s_stride = static_cast<std::size_t>(seq_len) * seq_len;

  Matrix scores_f32 = rt.NewF32(heads * seq_len, seq_len);
  // Row-major S[seq, seq] = Q[seq, d] @ K[seq, d]^T
  // Col-major S_cm[seq, seq] = K_cm^T * Q_cm
  BlasCheck(hipblasGemmStridedBatchedEx(
      rt.blas(), HIPBLAS_OP_T, HIPBLAS_OP_N, seq_len, seq_len, head_dim, &alpha, k_hm.data,
      HIP_R_16BF, head_dim, qkv_stride, q_hm.data, HIP_R_16BF, head_dim, qkv_stride, &beta,
      scores_f32.data, HIP_R_32F, seq_len, s_stride, heads, HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT));

  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  hipLaunchKernelGGL(SoftmaxRowsKernel, dim3(heads * seq_len), dim3(256), 0, rt.stream(),
                     reinterpret_cast<float*>(scores_f32.data), heads * seq_len, seq_len, scale);
  Check(hipGetLastError());

  Matrix probs_bf16 = rt.New(heads * seq_len, seq_len);
  const std::size_t sn = scores_f32.size();
  hipLaunchKernelGGL(F32ToBf16Kernel, dim3((sn + 255) / 256), dim3(256), 0, rt.stream(),
                     reinterpret_cast<const float*>(scores_f32.data),
                     reinterpret_cast<std::uint16_t*>(probs_bf16.data), sn);
  Check(hipGetLastError());

  Matrix out_hm = rt.New(heads * seq_len, head_dim);
  // Row-major O[seq, d] = P[seq, seq] @ V[seq, d]
  // Col-major O_cm[d, seq] = V_cm[d, seq] * P_cm[seq, seq]
  BlasCheck(hipblasGemmStridedBatchedEx(
      rt.blas(), HIPBLAS_OP_N, HIPBLAS_OP_N, head_dim, seq_len, seq_len, &alpha, v_hm.data,
      HIP_R_16BF, head_dim, qkv_stride, probs_bf16.data, HIP_R_16BF, seq_len, s_stride, &beta,
      out_hm.data, HIP_R_16BF, head_dim, qkv_stride, heads, HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT));

  hipLaunchKernelGGL(HeadMajorToTokenMajorKernel, dim3(seq_len, heads), dim3(head_dim), 0,
                     rt.stream(), reinterpret_cast<const std::uint16_t*>(out_hm.data),
                     reinterpret_cast<std::uint16_t*>(out.data), seq_len, heads, head_dim);
  Check(hipGetLastError());
}

void VisionMerge2x2(Runtime& rt, const Matrix& src, Matrix& dst, int num_patches, int dim) {
  const int num_merged = num_patches / 4;
  const std::size_t total = static_cast<std::size_t>(num_merged) * 4 * dim;
  hipLaunchKernelGGL(Merge2x2Kernel, dim3((total + 255) / 256), dim3(256), 0, rt.stream(),
                     reinterpret_cast<const std::uint16_t*>(src.data),
                     reinterpret_cast<std::uint16_t*>(dst.data), num_merged, dim);
  Check(hipGetLastError());
}

}  // namespace gufo::models::ideogram46::hip
