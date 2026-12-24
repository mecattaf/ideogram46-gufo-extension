// Forked from accemlcc/flux-klein-gufo-extension@9a4aea23c4fb2aea24344dee3bf9affa72a1d458
// (hip/kernels.hip), MIT: Flux DiT, INT8, LoRA and BatchNorm patchify paths
// removed; FP32 matrices, ming_image NormScale/NormGateAdd (MIT) and krea2
// generic attention (MIT) added. Frozen shared runtime (scaffold-1).
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "ideogram46/hip/common/bf16.hpp"
#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("HIP error: ") +
                             hipGetErrorString(status));
}

void BlasCheck(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("hipBLAS error " +
                             std::to_string(static_cast<int>(status)));
}

struct Pool {
  std::mutex mutex;
  std::map<std::size_t, std::vector<void*>> free;
  std::size_t cached_bytes{0};
  std::size_t max_cached_bytes{16ULL << 30U};
  bool alive{true};

  void Clear() {
    std::vector<void*> to_free;
    {
      std::lock_guard lock(mutex);
      for (auto& [bytes, ptrs] : free) {
        for (void* p : ptrs)
          to_free.push_back(p);
      }
      free.clear();
      cached_bytes = 0;
    }
    for (void* p : to_free)
      (void)hipFree(p);
  }

  ~Pool() {
    alive = false;
    Clear();
  }
};

namespace {

using B = hip_bfloat16;

constexpr int Blocks(std::size_t n, int threads = 256) {
  return static_cast<int>((n + threads - 1) / threads);
}

B* Ptr(const Matrix& m) { return reinterpret_cast<B*>(m.data); }
const B* CPtr(const Matrix& m) { return reinterpret_cast<const B*>(m.data); }
std::uint16_t* UPtr(const Matrix& m) {
  return reinterpret_cast<std::uint16_t*>(m.data);
}
const std::uint16_t* CUPtr(const Matrix& m) {
  return reinterpret_cast<const std::uint16_t*>(m.data);
}

__device__ __forceinline__ float SiluF(float x) {
  return x / (1.0F + expf(-x));
}

__global__ void FloatToBf16(const float* src, B* dst, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = Bf16(src[i]);
}

__global__ void Bf16ToFloat(const B* src, float* dst, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = float(src[i]);
}

__global__ void AddInplaceKernel(B* dst, const B* src, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = Bf16(float(dst[i]) + float(src[i]));
}

__global__ void ScaleAddInplaceKernel(B* dst, const B* src, float scale,
                                      std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = Bf16(float(dst[i]) + scale * float(src[i]));
}

__global__ void AddKernel(const B* a, const B* b, B* out, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = Bf16(float(a[i]) + float(b[i]));
}

__global__ void SiluKernel(const B* src, B* dst, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = Bf16(SiluF(float(src[i])));
}

template<bool ConvolveBias>
__global__ void BiasKernel(const float* src, const B* bias, B* dst, int cols,
                           std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = ConvolveBias ? float(Bf16(src[i])) : src[i];
    dst[i] = Bf16(v + float(bias[i % cols]));
  }
}

__global__ void LookupKernel(const B* table, const std::uint32_t* tokens,
                             B* out, int seq, int dim) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < seq && col < dim) {
    out[static_cast<std::size_t>(row) * dim + col] =
        table[static_cast<std::size_t>(tokens[row]) * dim + col];
  }
}

__global__ void RmsNormKernel(const B* x, const B* w, B* out, int rows,
                              int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows)
    return;
  __shared__ float shared[8];
  const B* xr = x + static_cast<std::size_t>(row) * cols;
  B* yr = out + static_cast<std::size_t>(row) * cols;
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(xr[c]);
    sum += v * v;
  }
  for (int off = 16; off; off /= 2)
    sum += __shfl_xor(sum, off, 32);
  if (threadIdx.x % 32 == 0)
    shared[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 8) {
    float s = shared[threadIdx.x];
    for (int off = 4; off; off /= 2)
      s += __shfl_xor(s, off, 8);
    if (threadIdx.x == 0)
      shared[0] = rsqrtf(s / static_cast<float>(cols) + eps);
  }
  __syncthreads();
  const float inv = shared[0];
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    yr[c] = Bf16(float(xr[c]) * inv * float(w[c]));
}

__global__ void TextRmsRotary128Kernel(const B* src, const B* w,
                                       const int* pos_ids, B* dst_hm, int seq,
                                       int heads, float eps, double theta) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  if (row >= seq || head >= heads)
    return;
  __shared__ float norm_buf[128];
  __shared__ float warp_sum[4];
  const B* xr =
      src + (static_cast<std::size_t>(row) * heads + head) * 128;
  const float v = float(xr[d]);
  float sq = v * v;
  for (int off = 16; off; off /= 2)
    sq += __shfl_xor(sq, off, 32);
  if (d % 32 == 0)
    warp_sum[d / 32] = sq;
  __syncthreads();
  if (d < 4) {
    float s = warp_sum[d];
    for (int off = 2; off; off /= 2)
      s += __shfl_xor(s, off, 4);
    if (d == 0)
      warp_sum[0] = rsqrtf(s * (1.0F / 128.0F) + eps);
  }
  __syncthreads();
  norm_buf[d] = v * warp_sum[0] * float(w[d]);
  __syncthreads();
  const int pair = d & 63;
  const double inv_freq =
      1.0 / pow(theta, static_cast<double>(2 * pair) / 128.0);
  const double angle = static_cast<double>(pos_ids[row]) * inv_freq;
  const float c = static_cast<float>(cos(angle));
  const float s = static_cast<float>(sin(angle));
  const float x0 = norm_buf[pair];
  const float x1 = norm_buf[pair + 64];
  const float rotated = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  dst_hm[(static_cast<std::size_t>(head) * seq + row) * 128 + d] =
      Bf16(rotated);
}

__global__ void TransposeHeadMajor128Kernel(const B* src, B* dst_hm,
                                            int src_stride, int src_col_offset,
                                            int rows, int dst_row_offset,
                                            int dst_total_rows, int heads) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  if (row >= rows || head >= heads)
    return;
  dst_hm[(static_cast<std::size_t>(head) * dst_total_rows + dst_row_offset +
          row) *
             128 +
         d] = src[static_cast<std::size_t>(row) * src_stride + src_col_offset +
                  head * 128 + d];
}

__global__ void GatherSelectedLayerKernel(const B* src, B* stacked, int seq,
                                          int dim, int slot_idx,
                                          int num_slots) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < seq && col < dim) {
    stacked[static_cast<std::size_t>(row) * (num_slots * dim) +
            slot_idx * dim + col] =
        src[static_cast<std::size_t>(row) * dim + col];
  }
}

__global__ void CopySubColsKernel(const B* src, int src_cols, B* dst,
                                  int dst_cols, int dst_col_offset, int rows) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows && col < src_cols) {
    dst[static_cast<std::size_t>(row) * dst_cols + dst_col_offset + col] =
        src[static_cast<std::size_t>(row) * src_cols + col];
  }
}

__global__ void CopyHeadMajorSliceKernel(const B* src, int src_total,
                                         int src_row, B* dst, int dst_total,
                                         int dst_row, int count, int heads) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  if (row < count && head < heads) {
    dst[(static_cast<std::size_t>(head) * dst_total + dst_row + row) * 128 +
        d] = src[(static_cast<std::size_t>(head) * src_total + src_row + row) *
                     128 +
                 d];
  }
}

// AutoencoderKLFlux2 GroupNorm32 (NHWC [pixels, C], 32 groups).
__global__ void GroupNorm32StatsKernel(const B* x, float* stats, int pixels,
                                       int channels) {
  const int group = blockIdx.y;
  const int g_size = channels / 32;
  const int c0 = group * g_size;
  __shared__ float sm_s[8];
  __shared__ float sm_q[8];
  float s = 0.0F, q = 0.0F;
  const int p_start = blockIdx.x * 256;
  const int p_end = min(pixels, p_start + 256);
  for (int p = p_start; p < p_end; ++p) {
    const B* row = x + static_cast<std::size_t>(p) * channels + c0;
    for (int i = threadIdx.x; i < g_size; i += blockDim.x) {
      const float v = float(row[i]);
      s += v;
      q += v * v;
    }
  }
  for (int off = 16; off; off /= 2) {
    s += __shfl_xor(s, off, 32);
    q += __shfl_xor(q, off, 32);
  }
  if (threadIdx.x % 32 == 0) {
    sm_s[threadIdx.x / 32] = s;
    sm_q[threadIdx.x / 32] = q;
  }
  __syncthreads();
  if (threadIdx.x < 8) {
    float ts = sm_s[threadIdx.x];
    float tq = sm_q[threadIdx.x];
    for (int off = 4; off; off /= 2) {
      ts += __shfl_xor(ts, off, 8);
      tq += __shfl_xor(tq, off, 8);
    }
    if (threadIdx.x == 0) {
      atomicAdd(&stats[group * 2], ts);
      atomicAdd(&stats[group * 2 + 1], tq);
    }
  }
}

template<bool SiluAct>
__global__ void GroupNorm32ApplyKernel(const B* x, const B* w, const B* b,
                                       const float* stats, B* out, int pixels,
                                       int channels, float eps) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(pixels) * channels;
  if (idx >= total)
    return;
  const int c = static_cast<int>(idx % channels);
  const int g_size = channels / 32;
  const int g = c / g_size;
  const float count = static_cast<float>(pixels) * static_cast<float>(g_size);
  const float mean = stats[g * 2] / count;
  const float var = fmaxf(stats[g * 2 + 1] / count - mean * mean, 0.0F);
  const float inv = rsqrtf(var + eps);
  float v = (float(x[idx]) - mean) * inv * float(w[c]) + float(b[c]);
  if constexpr (SiluAct)
    v = SiluF(v);
  out[idx] = Bf16(v);
}

// Tiled single-head online-softmax attention for VAE mid_block (D=512).
// 8 waves (256 threads) per block = 8 query rows per block (1 wave / query).
// Each lane owns 16 dims (32 * 16 = 512), staging 8 keys & 8 values in LDS.
__global__ __launch_bounds__(256) void SingleHeadAttention512Kernel(
    const B* q_mat, const B* k_mat, const B* v_mat, B* out_mat, int seq) {
  __shared__ B k_tile[8][512];
  __shared__ B v_tile[8][512];

  const int tid = threadIdx.x;
  const int wave = tid / 32;  // 0..7
  const int lane = tid % 32;  // 0..31
  const int q_row = blockIdx.x * 8 + wave;
  const bool q_valid = q_row < seq;

  float q_reg[16];
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int d = lane * 16 + i;
    q_reg[i] = q_valid
                   ? float(q_mat[static_cast<std::size_t>(q_row) * 512 + d])
                   : 0.0F;
    acc[i] = 0.0F;
  }
  float m_val = -INFINITY;
  float l_val = 0.0F;
  constexpr float kScale = 0.04419417382415922F;  // 1 / sqrt(512)

  for (int k0 = 0; k0 < seq; k0 += 8) {
    // Load 8 rows of K and V (8 * 512 = 4096 elements; 256 threads -> 16 each).
#pragma unroll
    for (int z = 0; z < 16; ++z) {
      const int idx = tid + z * 256;
      const int kr = idx / 512;
      const int d = idx % 512;
      const int gkr = k0 + kr;
      if (gkr < seq) {
        k_tile[kr][d] = k_mat[static_cast<std::size_t>(gkr) * 512 + d];
        v_tile[kr][d] = v_mat[static_cast<std::size_t>(gkr) * 512 + d];
      } else {
        k_tile[kr][d] = Bf16(0.0F);
        v_tile[kr][d] = Bf16(0.0F);
      }
    }
    __syncthreads();

    const int k_count = min(8, seq - k0);
    if (q_valid) {
      for (int kr = 0; kr < k_count; ++kr) {
        float dot = 0.0F;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          dot += q_reg[i] * float(k_tile[kr][lane * 16 + i]);
        for (int off = 16; off; off /= 2)
          dot += __shfl_xor(dot, off, 32);
        const float score = dot * kScale;
        const float new_m = fmaxf(m_val, score);
        const float corr = expf(m_val - new_m);
        const float p = expf(score - new_m);
        l_val = l_val * corr + p;
        m_val = new_m;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          acc[i] = acc[i] * corr + p * float(v_tile[kr][lane * 16 + i]);
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = 1.0F / l_val;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = lane * 16 + i;
      out_mat[static_cast<std::size_t>(q_row) * 512 + d] = Bf16(acc[i] * inv_l);
    }
  }
}

__global__ void SliceFirstHalfChannelsKernel(const B* src64, B* dst32,
                                             int pixels) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pixels)
    return;
  for (int c = 0; c < 32; ++c)
    dst32[static_cast<std::size_t>(p) * 32 + c] =
        src64[static_cast<std::size_t>(p) * 64 + c];
}

__global__ void GenericIm2col3Kernel(const B* src, B* dst, int height,
                                     int width, int cin, int stride,
                                     int padding, int upscale, int out_w,
                                     int start, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int pix = start + i;
  const int py = (pix / out_w) * stride - padding;
  const int px = (pix % out_w) * stride - padding;
  const int cols = cin * 9;
  B* row = dst + static_cast<std::size_t>(i) * cols;
  for (int c = 0; c < cin; ++c) {
    for (int tap = 0; tap < 9; ++tap) {
      const int sy = py + tap / 3;
      const int sx = px + tap % 3;
      B val = Bf16(0.0F);
      if (sy >= 0 && sx >= 0 && sy < height * upscale && sx < width * upscale)
        val = src[(static_cast<std::size_t>(sy / upscale) * width +
                   sx / upscale) *
                      cin +
                  c];
      row[c * 9 + tap] = val;
    }
  }
}


// ---- added for ideogram46 (ming_image NormScale/NormGateAdd; krea2 generic
// attention helpers), see THIRD_PARTY_NOTICES.md.

__device__ float RoundBf16(float x) { return static_cast<float>(Bf16(x)); }

template<bool Maximum>
__device__ float BlockReduce256(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  if (tid < 128)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 128])
                          : shared[tid] + shared[tid + 128];
  __syncthreads();
  if (tid < 64)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 64])
                          : shared[tid] + shared[tid + 64];
  __syncthreads();
  value = tid < 32 ? (Maximum ? fmaxf(shared[tid], shared[tid + 32])
                              : shared[tid] + shared[tid + 32])
                   : 0;
#pragma unroll
  for (int stride = 16; stride; stride /= 2) {
    const float peer = __shfl_down(value, stride, 32);
    if (tid < stride)
      value = Maximum ? fmaxf(value, peer) : value + peer;
  }
  if (tid == 0)
    shared[0] = value;
  __syncthreads();
  return shared[0];
}

__device__ float BlockSum256(float value, float* shared) {
  return BlockReduce256<false>(value, shared);
}

// y = norm(x) [* w] * (1 + mod[c]); kind 0 = RMS (weighted), 1 = LayerNorm
// without affine. Rounds where the PyTorch BF16 graph rounds. 256 threads.
__global__ void NormScaleKernel(const B* x, B* y, const B* w, const B* mod,
                                int cols, int kind, float eps) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float mean = 0;
  if (kind == 1) {
    float value = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
      value += float(x[offset + c]);
    mean = BlockSum256(value, scratch) / cols;
    __syncthreads();
  }
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]) - mean;
    square += v * v;
  }
  const float inv = rsqrtf(BlockSum256(square, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = RoundBf16((float(x[offset + c]) - mean) * inv);
    if (w)
      v = RoundBf16(v * float(w[c]));
    const float scale = RoundBf16(1.0F + float(mod[c]));
    y[offset + c] = Bf16(v * scale);
  }
}

// out = residual + tanh(mod[c]) * (rmsnorm(x) * w).
__global__ void NormGateAddKernel(const B* residual, const B* x, B* y,
                                  const B* w, const B* mod, int cols,
                                  float eps) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]);
    square += v * v;
  }
  const float inv = rsqrtf(BlockSum256(square, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float normed = RoundBf16(RoundBf16(float(x[offset + c]) * inv) * float(w[c]));
    const float gate = RoundBf16(tanhf(float(mod[c])));
    y[offset + c] = Bf16(float(residual[offset + c]) + RoundBf16(gate * normed));
  }
}

// Token-major [rows, heads*dim] <-> head-major [heads, rows, dim], with GQA
// expansion of kv heads on the forward direction.
__global__ void HeadLayoutKernel(const B* x, B* y, int rows, int heads,
                                 int kv_heads, int dim, bool inverse) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * heads * dim)
    return;
  const int d = i % dim, row = (i / dim) % rows, head = i / (static_cast<std::size_t>(dim) * rows);
  if (inverse)
    y[(static_cast<std::size_t>(row) * heads + head) * dim + d] = x[i];
  else
    y[i] = x[(static_cast<std::size_t>(row) * kv_heads +
              head / (heads / kv_heads)) *
                 dim +
             d];
}

// Row softmax of FP32 scores * scale over kv_rows keys (no mask).
__global__ void ScaledSoftmaxKernel(const float* scores, float* probabilities,
                                    int kv_rows, float scale) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * kv_rows;
  float maximum = -INFINITY;
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    maximum = fmaxf(maximum, scores[offset + i] * scale);
  maximum = BlockReduce256<true>(maximum, scratch);
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    sum += expf(scores[offset + i] * scale - maximum);
  sum = BlockSum256(sum, scratch);
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    probabilities[offset + i] = expf(scores[offset + i] * scale - maximum) / sum;
}

}  // namespace

Runtime::Runtime(const Weights* weights)
    : weights_(weights), pool_(std::make_unique<Pool>()) {
  Check(hipStreamCreate(&stream_));
  BlasCheck(hipblasCreate(&blas_));
  BlasCheck(hipblasSetStream(blas_, stream_));
  std::size_t free_bytes = 0, total_bytes = 0;
  Check(hipMemGetInfo(&free_bytes, &total_bytes));
  total_memory_ = total_bytes;
}

Runtime::~Runtime() {
  Synchronize();
  packed_source_ = {};
  packed_input_ = {};
  device_weights_.clear();
  pool_->Clear();
  if (blas_)
    (void)hipblasDestroy(blas_);
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

const Weights& Runtime::W() const {
  if (!weights_)
    throw std::logic_error("ideogram46 runtime has no weights");
  return *weights_;
}

void Runtime::Synchronize() {
  if (stream_)
    Check(hipStreamSynchronize(stream_));
}

Matrix Runtime::Raw(std::size_t bytes) {
  const std::size_t aligned = std::max<std::size_t>(256, (bytes + 255) & ~255ULL);
  void* ptr = nullptr;
  {
    std::lock_guard lock(pool_->mutex);
    const auto it = pool_->free.find(aligned);
    if (it != pool_->free.end() && !it->second.empty()) {
      ptr = it->second.back();
      it->second.pop_back();
      pool_->cached_bytes -= aligned;
    }
  }
  if (!ptr) {
    const hipError_t st = hipMalloc(&ptr, aligned);
    if (st != hipSuccess) {
      pool_->Clear();
      const hipError_t st2 = hipMalloc(&ptr, aligned);
      if (st2 != hipSuccess)
        throw InsufficientMemory("GPU out of memory allocating " +
                                 std::to_string(aligned >> 20) + " MiB");
    }
  }
  Pool* pool = pool_.get();
  std::shared_ptr<void> owner(ptr, [pool, aligned](void* p) {
    if (!pool->alive) {
      (void)hipFree(p);
      return;
    }
    std::lock_guard lock(pool->mutex);
    if (pool->cached_bytes + aligned <= pool->max_cached_bytes) {
      pool->free[aligned].push_back(p);
      pool->cached_bytes += aligned;
    } else {
      (void)hipFree(p);
    }
  });
  Matrix m;
  m.owner = std::move(owner);
  m.data = ptr;
  m.rows = 1;
  m.cols = static_cast<int>(bytes);
  return m;
}

Matrix Runtime::New(int rows, int cols) {
  const std::size_t bytes =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * 2;
  Matrix m = Raw(bytes);
  m.rows = rows;
  m.cols = cols;
  return m;
}

Matrix Runtime::Upload(std::span<const float> values, int rows, int cols) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  if (values.size() != n)
    throw std::logic_error("Upload size mismatch");
  auto staging = Raw(n * sizeof(float));
  Check(hipMemcpyAsync(staging.data, values.data(), n * sizeof(float),
                       hipMemcpyHostToDevice, stream_));
  Matrix out = New(rows, cols);
  FloatToBf16<<<Blocks(n), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(staging.data), Ptr(out), n);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UploadRaw(const void* data, std::size_t bytes) {
  Matrix out = Raw(bytes);
  Check(hipMemcpyAsync(out.data, data, bytes, hipMemcpyHostToDevice, stream_));
  return out;
}

std::vector<float> Runtime::Download(const Matrix& m) {
  const std::size_t n = m.size();
  if (m.packed)
    throw std::logic_error("cannot download a packed matrix");
  if (m.fp32) {
    std::vector<float> host(n);
    Check(hipMemcpyAsync(host.data(), m.data, n * sizeof(float),
                         hipMemcpyDeviceToHost, stream_));
    Synchronize();
    return host;
  }
  auto tmp = Raw(n * sizeof(float));
  Bf16ToFloat<<<Blocks(n), 256, 0, stream_>>>(
      CPtr(m), reinterpret_cast<float*>(tmp.data), n);
  Check(hipGetLastError());
  std::vector<float> host(n);
  Check(hipMemcpyAsync(host.data(), tmp.data, n * sizeof(float),
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  return host;
}

Runtime::StagedWeight Runtime::Stage(const ideogram46::Weight& w) {
  int rows = 1, cols = 1;
  if (w.shape.size() == 1) {
    rows = 1;
    cols = w.shape[0];
  } else if (w.shape.size() == 2) {
    rows = w.shape[0];
    cols = w.shape[1];
  } else if (w.shape.size() == 4) {
    rows = w.shape[0];
    cols = w.shape[1] * w.shape[2] * w.shape[3];
  } else {
    throw std::runtime_error("unsupported weight rank");
  }
  StagedWeight s;
  s.m = New(rows, cols);
  if (!w.bf16())
    s.raw = Raw(w.bytes);
  return s;
}

Matrix Runtime::Store(std::string_view name, const ideogram46::Weight& w,
                      StagedWeight target) {
  Matrix m = std::move(target.m);
  const int rows = m.rows, cols = m.cols;
  const auto count = static_cast<std::size_t>(rows) * cols;
  if (target.raw.data) {
    FloatToBf16<<<Blocks(count), 256, 0, stream_>>>(
        reinterpret_cast<const float*>(target.raw.data), Ptr(m), count);
    target.raw = {};
  }

  const bool is_embedding = name.ends_with("embed_tokens.weight");
  const bool packed_conv = w.shape.size() == 4 && w.shape[2] == 3 &&
                           w.shape[3] == 3 &&
                           Convolve3Shape(w.shape[1], rows);
  const bool is_dense_no_bias =
      !is_embedding && w.shape.size() == 2 && DenseShape(rows, cols) &&
      name.ends_with(".weight") &&
      !W().Contains(std::string(name.substr(0, name.size() - 7)) +
                         ".bias");
  if (packed_conv || is_dense_no_bias) {
    auto packed = New(rows, cols);
    PackDense16(CUPtr(m), UPtr(packed), rows, cols, stream_);
    packed.packed = true;
    m = std::move(packed);
  }
  Synchronize();
  weight_bytes_ += m.byte_size();
  device_weights_.emplace(std::string(name), m);
  return m;
}

bool Runtime::UploadGroupDirect(
    std::span<const std::pair<std::string_view, const ideogram46::Weight*>>
        missing) {
  std::string error;
  std::vector<core::GgufMappedRegion> regions;
  for (const auto& file : W().Files())
    regions.push_back({.data = file.data,
                       .size = file.size,
                       .file_descriptor = file.handle,
                       .source_path = file.path});
  auto uploader = ::gufo::hip::WeightUpload::Create(regions, &error);
  if (!uploader)
    return false;
  Synchronize();
  constexpr std::size_t kBatchBytes = 256ULL << 20U;
  std::vector<std::tuple<std::string_view, const ideogram46::Weight*, StagedWeight>>
      staged;
  std::size_t staged_bytes = 0;
  const auto flush = [&] {
    if (staged.empty())
      return;
    std::string sync_err;
    if (!uploader->Finish(&sync_err))
      throw std::runtime_error("direct weight upload failed: " + sync_err);
    for (auto& [n, w, t] : staged)
      Store(n, *w, std::move(t));
    staged.clear();
    staged_bytes = 0;
  };
  for (const auto& [name, w] : missing) {
    const std::size_t bytes = w->bytes;
    if (!staged.empty() &&
        bytes > kBatchBytes - std::min(staged_bytes, kBatchBytes))
      flush();
    auto target = Stage(*w);
    void* destination = target.raw.data ? target.raw.data : target.m.data;
    if (!uploader->Copy(w->file, w->offset, w->bytes, destination, &error)) {
      // Store only the tensors whose copies were queued; the failed one and
      // the rest go through UploadMissing's fallback (ideogram46 fix: the
      // donor stored the failed tensor with uninitialised data).
      flush();
      return false;
    }
    staged.emplace_back(name, w, std::move(target));
    staged_bytes += bytes;
  }
  flush();
  return true;
}

void Runtime::UploadMissing(std::string_view prefix) {
  std::vector<std::pair<std::string_view, const ideogram46::Weight*>> missing;
  for (const auto& [name, w] : W().Group(prefix))
    if (!device_weights_.contains(name))
      missing.emplace_back(name, w);
  if (missing.empty())
    return;
  if (UploadGroupDirect(missing))
    return;
  if (std::find(prefetched_groups_.begin(), prefetched_groups_.end(), prefix) ==
      prefetched_groups_.end()) {
    W().Prefetch(prefix);
    prefetched_groups_.emplace_back(prefix);
  }
  for (const auto& [name, w] : missing) {
    if (device_weights_.contains(name))
      continue;  // stored by a partial direct upload
    auto target = Stage(*w);
    void* dst = target.raw.data ? target.raw.data : target.m.data;
    Check(hipMemcpyAsync(dst, w->data, w->bytes, hipMemcpyHostToDevice, stream_));
    Store(name, *w, std::move(target));
  }
}

Matrix Runtime::Weight(std::string_view name) {
  if (const auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  const auto& w = W().Get(name);
  auto target = Stage(w);
  void* dst = target.raw.data ? target.raw.data : target.m.data;
  Check(hipMemcpyAsync(dst, w.data, w.bytes, hipMemcpyHostToDevice, stream_));
  return Store(name, w, std::move(target));
}

const std::vector<float>& Runtime::FloatWeight(std::string_view name) {
  if (const auto it = float_weights_.find(name); it != float_weights_.end())
    return it->second;
  const auto& w = W().Get(name);
  const std::size_t n = w.bytes / (w.bf16() ? 2 : 4);
  std::vector<float> out(n);
  if (!w.bf16()) {
    std::memcpy(out.data(), w.data, w.bytes);
  } else {
    const auto* src = reinterpret_cast<const std::uint16_t*>(w.data);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16U;
      out[i] = std::bit_cast<float>(bits);
    }
  }
  weight_bytes_ += n * sizeof(float);
  return float_weights_.emplace(std::string(name), std::move(out)).first->second;
}

void Runtime::Evict(std::string_view prefix) {
  Synchronize();
  for (auto it = device_weights_.begin(); it != device_weights_.end();) {
    if (it->first.starts_with(prefix)) {
      weight_bytes_ -= it->second.byte_size();
      it = device_weights_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = float_weights_.begin(); it != float_weights_.end();) {
    if (it->first.starts_with(prefix)) {
      weight_bytes_ -= it->second.size() * sizeof(float);
      it = float_weights_.erase(it);
    } else {
      ++it;
    }
  }
  std::erase(prefetched_groups_, std::string(prefix));
  Trim();
}

std::size_t Runtime::CachedBytes() const { return pool_->cached_bytes; }

std::size_t Runtime::MissingBytes(std::string_view prefix) const {
  std::size_t bytes = 0;
  for (const auto& [name, w] : W().Group(prefix))
    if (!device_weights_.contains(name))
      bytes += w->bytes / (w->bf16() ? 1 : 2);
  return bytes;
}

void Runtime::SetCacheLimit(std::size_t bytes) {
  pool_->max_cached_bytes = bytes;
}

void Runtime::Trim() {
  Synchronize();
  packed_source_ = {};
  packed_input_ = {};
  pool_->Clear();
}

Matrix Runtime::PackedInput(const Matrix& x) {
  if (x.packed)
    return x;
  if (packed_source_.data != x.data || packed_source_.rows != x.rows ||
      packed_source_.cols != x.cols) {
    auto packed = New(x.rows, x.cols);
    PackDense16(CUPtr(x), UPtr(packed), x.rows, x.cols, stream_);
    packed.packed = true;
    packed_source_ = x;
    packed_input_ = std::move(packed);
  }
  return packed_input_;
}

void Runtime::InvalidateInputCache(const void* ptr) {
  if (!ptr || packed_source_.data == ptr) {
    packed_source_ = {};
    packed_input_ = {};
  }
}

void Runtime::Matmul(const Matrix& x, const Matrix& w, Matrix& output,
                     const Matrix* bias, bool convolution) {
  InvalidateInputCache(output.data);
  if (x.cols != w.cols || output.cols != w.rows || output.rows != x.rows)
    throw std::logic_error("Ideogram 4.6 GEMM shape mismatch");
  if (bias && bias->size() != static_cast<std::size_t>(output.cols))
    throw std::logic_error("Ideogram 4.6 bias shape mismatch");
  if (w.packed) {
    if (bias)
      throw std::logic_error("packed projection contract mismatch");
    const auto packed = PackedInput(x);
    if (!DenseBf16(CUPtr(w), CUPtr(packed), UPtr(output), x.rows, w.rows,
                   x.cols, stream_))
      throw std::logic_error("unsupported packed projection");
    Check(hipGetLastError());
    return;
  }
  const float alpha = 1.0F, beta = 0.0F;
  Matrix accumulation;
  void* dst = output.data;
  if (bias) {
    accumulation = Raw(output.size() * 4);
    dst = accumulation.data;
  }
  if (!gemm_.Run(w.data, x.data, dst, x.rows, w.rows, x.cols, bias != nullptr,
                 stream_))
    BlasCheck(hipblasGemmEx(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, x.rows,
                            x.cols, &alpha, w.data, HIP_R_16BF, w.cols, x.data,
                            HIP_R_16BF, x.cols, &beta, dst,
                            bias ? HIP_R_32F : HIP_R_16BF, output.cols,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  if (bias) {
    if (convolution)
      BiasKernel<true><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), CPtr(*bias), Ptr(output),
          output.cols, output.size());
    else
      BiasKernel<false><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), CPtr(*bias), Ptr(output),
          output.cols, output.size());
  }
  Check(hipGetLastError());
}

Matrix Runtime::Linear(const Matrix& x, std::string_view prefix,
                       bool has_bias) {
  const auto w = Weight(std::string(prefix) + ".weight");
  if (has_bias) {
    const auto b = Weight(std::string(prefix) + ".bias");
    return LinearWeight(x, w, &b);
  }
  return LinearWeight(x, w, nullptr);
}

Matrix Runtime::LinearWeight(const Matrix& x, const Matrix& w,
                             const Matrix* bias) {
  Matrix out = New(x.rows, w.rows);
  Matmul(x, w, out, bias);
  return out;
}

Matrix Runtime::GatedMlp(const Matrix& x, std::string_view gate_name,
                         std::string_view up_name, std::string_view down_name) {
  const auto gw = Weight(gate_name);
  const auto uw = Weight(up_name);
  const auto dw = Weight(down_name);
  Matrix hidden = New(x.rows, gw.rows);
  const auto px = PackedInput(x);
  if (!DenseSwiGlu(CUPtr(gw), CUPtr(uw), CUPtr(px), UPtr(hidden), x.rows,
                   gw.rows, x.cols, stream_))
    throw std::logic_error("unsupported DenseSwiGlu shape");
  hidden.packed = true;
  Check(hipGetLastError());
  Matrix out = New(x.rows, dw.rows);
  Matmul(hidden, dw, out);
  return out;
}

Matrix Runtime::Lookup(const Matrix& table,
                       std::span<const std::uint32_t> tokens) {
  const int seq = static_cast<int>(tokens.size());
  auto tok_buf = UploadRaw(tokens.data(), tokens.size() * sizeof(std::uint32_t));
  Matrix out = New(seq, table.cols);
  LookupKernel<<<dim3((table.cols + 255) / 256, seq), 256, 0, stream_>>>(
      CPtr(table), reinterpret_cast<const std::uint32_t*>(tok_buf.data),
      Ptr(out), seq, table.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::RmsNorm(const Matrix& x, const Matrix& w, float eps) {
  Matrix out = New(x.rows, x.cols);
  RmsNormKernel<<<x.rows, 256, 0, stream_>>>(CPtr(x), CPtr(w), Ptr(out), x.rows,
                                             x.cols, eps);
  Check(hipGetLastError());
  return out;
}

void Runtime::TextRmsRotary128(const Matrix& x, const Matrix& w,
                               const Matrix& pos_ids, Matrix& out_hm, int heads,
                               float eps, double theta) {
  TextRmsRotary128Kernel<<<dim3(x.rows, heads), 128, 0, stream_>>>(
      CPtr(x), CPtr(w), reinterpret_cast<const int*>(pos_ids.data), Ptr(out_hm),
      x.rows, heads, eps, theta);
  Check(hipGetLastError());
}

void Runtime::TransposeHeadMajor128(const Matrix& src, Matrix& dst_hm,
                                    int heads) {
  TransposeHeadMajor128Kernel<<<dim3(src.rows, heads), 128, 0, stream_>>>(
      CPtr(src), Ptr(dst_hm), src.cols, 0, src.rows, 0, src.rows, heads);
  Check(hipGetLastError());
}

void Runtime::GatherSelectedLayer(const Matrix& layer_out, Matrix& stacked,
                                  int slot_idx, int num_slots) {
  GatherSelectedLayerKernel<<<dim3((layer_out.cols + 255) / 256, layer_out.rows),
                              256, 0, stream_>>>(
      CPtr(layer_out), Ptr(stacked), layer_out.rows, layer_out.cols, slot_idx,
      num_slots);
  Check(hipGetLastError());
}

Matrix Runtime::Attention(const Matrix& q_hm, const Matrix& k_hm,
                          const Matrix& v_hm, int heads, int kv_heads,
                          int q_rows, int kv_rows, int query_start,
                          int query_count, const int* limits) {
  if (query_count < 0)
    query_count = q_rows - query_start;
  Matrix out = New(q_rows, heads * 128);
  AttentionInto(q_hm, k_hm, v_hm, out, heads, kv_heads, q_rows, kv_rows,
                query_start, query_count, limits);
  return out;
}

void Runtime::AttentionInto(const Matrix& q_hm, const Matrix& k_hm,
                            const Matrix& v_hm, Matrix& out, int heads,
                            int kv_heads, int q_rows, int kv_rows,
                            int query_start, int query_count,
                            const int* limits) {
  if (query_count < 0)
    query_count = q_rows - query_start;
  if (query_count == 0)
    return;
  FusedAttention128(CUPtr(q_hm), CUPtr(k_hm), CUPtr(v_hm), nullptr, UPtr(out),
                    heads, kv_heads, q_rows, kv_rows, query_start, stream_,
                    query_count, limits);
  Check(hipGetLastError());
}

Matrix Runtime::Silu(const Matrix& x) {
  Matrix out = New(x.rows, x.cols);
  SiluKernel<<<Blocks(x.size()), 256, 0, stream_>>>(CPtr(x), Ptr(out), x.size());
  Check(hipGetLastError());
  return out;
}

void Runtime::AddInplace(Matrix& dst, const Matrix& src) {
  InvalidateInputCache(dst.data);
  AddInplaceKernel<<<Blocks(dst.size()), 256, 0, stream_>>>(Ptr(dst), CPtr(src),
                                                            dst.size());
  Check(hipGetLastError());
}

void Runtime::ScaleAddInplace(Matrix& dst, const Matrix& src, float scale) {
  InvalidateInputCache(dst.data);
  ScaleAddInplaceKernel<<<Blocks(dst.size()), 256, 0, stream_>>>(
      Ptr(dst), CPtr(src), scale, dst.size());
  Check(hipGetLastError());
}

Matrix Runtime::Add(const Matrix& a, const Matrix& b) {
  Matrix out = New(a.rows, a.cols);
  AddKernel<<<Blocks(a.size()), 256, 0, stream_>>>(CPtr(a), CPtr(b), Ptr(out),
                                                   a.size());
  Check(hipGetLastError());
  return out;
}

void Runtime::CopySubCols(const Matrix& src, Matrix& dst, int dst_col_offset) {
  InvalidateInputCache(dst.data);
  CopySubColsKernel<<<dim3((src.cols + 255) / 256, src.rows), 256, 0,
                      stream_>>>(CPtr(src), src.cols, Ptr(dst), dst.cols,
                                 dst_col_offset, src.rows);
  Check(hipGetLastError());
}

void Runtime::CopyRows(const Matrix& src, int src_row, Matrix& dst, int dst_row,
                       int count) {
  if (count <= 0)
    return;
  InvalidateInputCache(dst.data);
  const std::size_t row_bytes = static_cast<std::size_t>(src.cols) * 2;
  Check(hipMemcpyAsync(static_cast<char*>(dst.data) + dst_row * row_bytes,
                       static_cast<const char*>(src.data) + src_row * row_bytes,
                       static_cast<std::size_t>(count) * row_bytes,
                       hipMemcpyDeviceToDevice, stream_));
}

void Runtime::CopyHeadMajorSlice(const Matrix& src_hm, int src_total,
                                 int src_row, Matrix& dst_hm, int dst_total,
                                 int dst_row, int count, int heads) {
  if (count <= 0)
    return;
  CopyHeadMajorSliceKernel<<<dim3(count, heads), 128, 0, stream_>>>(
      CPtr(src_hm), src_total, src_row, Ptr(dst_hm), dst_total, dst_row, count,
      heads);
  Check(hipGetLastError());
}

Matrix Runtime::GroupNorm32(const Matrix& x, const Matrix& w, const Matrix& b,
                            float eps, bool silu) {
  const int pixels = x.rows;
  const int channels = x.cols;
  auto stats = Raw(64 * sizeof(float));
  Check(hipMemsetAsync(stats.data, 0, 64 * sizeof(float), stream_));
  GroupNorm32StatsKernel<<<dim3((pixels + 255) / 256, 32), 256, 0, stream_>>>(
      CPtr(x), reinterpret_cast<float*>(stats.data), pixels, channels);
  Matrix out = New(pixels, channels);
  if (silu)
    GroupNorm32ApplyKernel<true><<<Blocks(x.size()), 256, 0, stream_>>>(
        CPtr(x), CPtr(w), CPtr(b), reinterpret_cast<const float*>(stats.data),
        Ptr(out), pixels, channels, eps);
  else
    GroupNorm32ApplyKernel<false><<<Blocks(x.size()), 256, 0, stream_>>>(
        CPtr(x), CPtr(w), CPtr(b), reinterpret_cast<const float*>(stats.data),
        Ptr(out), pixels, channels, eps);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Convolve(const Matrix& x, int height, int width,
                         std::string_view prefix, int stride, int padding,
                         int upscale) {
  const auto w_name = std::string(prefix) + ".weight";
  const auto b_name = std::string(prefix) + ".bias";
  const auto& w_meta = W().Get(w_name);
  const bool has_bias = W().Contains(b_name);

  // The loader pins the shapes of the text tower and the transformer, not
  // the VAE's, so everything this function indexes is checked here, before
  // any device work: an OIHW weight with a 1x1 or 3x3 kernel (the only ones
  // implemented below), as many input channels as x has, one bias value per
  // output channel, and x holding height * width pixels.
  if (w_meta.shape.size() != 4)
    throw std::runtime_error("Ideogram 4.6 convolution weight " + w_name +
                             " has rank " + std::to_string(w_meta.shape.size()) +
                             ", expected 4");
  const int cout = w_meta.shape[0];
  const int cin = w_meta.shape[1];
  const int kh = w_meta.shape[2];
  const int kw = w_meta.shape[3];
  const bool kernel1 = kh == 1 && kw == 1 && stride == 1 && upscale == 1;
  const bool kernel3 = kh == 3 && kw == 3;
  if (cout < 1 || cin != x.cols || !(kernel1 || kernel3) ||
      (has_bias && W().Get(b_name).numel() != static_cast<std::size_t>(cout)))
    throw std::runtime_error("Ideogram 4.6 convolution " + std::string(prefix) +
                             " has an unsupported weight or bias shape");
  if (height < 1 || width < 1 ||
      static_cast<long long>(height) * width != x.rows)
    throw std::logic_error("Ideogram 4.6 convolution input is not height * width pixels");

  const auto w = Weight(w_name);
  Matrix b;
  if (has_bias)
    b = Weight(b_name);

  // 1x1 conv is just a linear projection.
  if (kernel1) {
    Matrix out = New(height * width, cout);
    Matmul(x, w, out, has_bias ? &b : nullptr, true);
    return out;
  }

  const int total_pad = (padding == -1) ? 1 : 2 * padding;
  const int out_h = (height * upscale + total_pad - kh) / stride + 1;
  const int out_w = (width * upscale + total_pad - kw) / stride + 1;
  Matrix out = New(out_h * out_w, cout);

  if (kh == 3 && kw == 3 && w.packed &&
      Convolve3(CUPtr(x), CUPtr(w), has_bias ? CUPtr(b) : nullptr, UPtr(out),
                height, width, cin, cout, stream_, stride, padding, upscale)) {
    Check(hipGetLastError());
    return out;
  }

  // Fallback: chunked im2col + GEMM (used for 3->128, 32->512, 128->3, 512->64).
  const int total_pixels = out_h * out_w;
  const int cols_im2col = cin * 9;
  const int max_chunk =
      std::max(64, static_cast<int>((64ULL << 20U) / (cols_im2col * 2)));
  const int eff_pad = std::max(0, padding);

  // Need unpacked weight if it was packed (shouldn't happen for fallback).
  if (w.packed)
    throw std::logic_error("unexpected packed weight in conv fallback: " +
                           w_name);

  for (int start = 0; start < total_pixels; start += max_chunk) {
    const int count = std::min(max_chunk, total_pixels - start);
    Matrix im2col = New(count, cols_im2col);
    if (!ExpandConvolution3(CUPtr(x), UPtr(im2col), height, width, cin, stride,
                            eff_pad, upscale, out_w, start, count, stream_)) {
      GenericIm2col3Kernel<<<Blocks(count), 256, 0, stream_>>>(
          CPtr(x), Ptr(im2col), height, width, cin, stride, eff_pad, upscale,
          out_w, start, count);
      Check(hipGetLastError());
    }
    Matrix sub_out = New(count, cout);
    Matmul(im2col, w, sub_out, has_bias ? &b : nullptr, true);
    CopyRows(sub_out, 0, out, start, count);
  }
  return out;
}

Matrix Runtime::SingleHeadAttention512(const Matrix& q, const Matrix& k,
                                       const Matrix& v) {
  // The kernel reads 512 values per row of q, k and v.
  if (q.cols != 512 || k.cols != 512 || v.cols != 512 || k.rows != q.rows ||
      v.rows != q.rows)
    throw std::runtime_error("Ideogram 4.6 VAE attention expects [n, 512] q, k and v");
  Matrix out = New(q.rows, 512);
  SingleHeadAttention512Kernel<<<(q.rows + 7) / 8, 256, 0, stream_>>>(
      CPtr(q), CPtr(k), CPtr(v), Ptr(out), q.rows);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::SliceFirstHalfChannels(const Matrix& src64) {
  if (src64.cols != 64)
    throw std::runtime_error("Ideogram 4.6 VAE encoder output has " +
                             std::to_string(src64.cols) + " channels, expected 64");
  Matrix out = New(src64.rows, 32);
  SliceFirstHalfChannelsKernel<<<Blocks(src64.rows), 256, 0, stream_>>>(
      CPtr(src64), Ptr(out), src64.rows);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UploadRgbInput(const Image& image) {
  const std::size_t pixels =
      static_cast<std::size_t>(image.width) * image.height;
  std::vector<float> rgb(pixels * 3);
  for (std::size_t i = 0; i < pixels; ++i) {
    rgb[i * 3 + 0] = static_cast<float>(image.rgba[i * 4 + 0]) / 127.5F - 1.0F;
    rgb[i * 3 + 1] = static_cast<float>(image.rgba[i * 4 + 1]) / 127.5F - 1.0F;
    rgb[i * 3 + 2] = static_cast<float>(image.rgba[i * 4 + 2]) / 127.5F - 1.0F;
  }
  return Upload(rgb, static_cast<int>(pixels), 3);
}

Image Runtime::DownloadRgbOutput(const Matrix& nhwc_rgb, int width,
                                 int height) {
  const auto pixels = Download(nhwc_rgb);
  const std::size_t n = static_cast<std::size_t>(width) * height;
  Image out{width, height, std::vector<std::uint8_t>(n * 4)};
  for (std::size_t i = 0; i < n; ++i) {
    for (int c = 0; c < 3; ++c) {
      const float raw = pixels[i * 3 + c];
      if (!std::isfinite(raw))
        throw std::runtime_error("nonfinite Ideogram 4.6 image output");
      const float v = std::clamp(raw * 0.5F + 0.5F, 0.0F, 1.0F);
      out.rgba[i * 4 + c] =
          static_cast<std::uint8_t>(std::nearbyint(v * 255.0F));
    }
    out.rgba[i * 4 + 3] = 255;
  }
  return out;
}

Matrix Runtime::NewF32(int rows, int cols) {
  Matrix m = Raw(static_cast<std::size_t>(rows) * cols * 4);
  m.rows = rows;
  m.cols = cols;
  m.fp32 = true;
  return m;
}

Matrix Runtime::UploadF32(std::span<const float> values, int rows, int cols) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  if (values.size() != n)
    throw std::logic_error("UploadF32 size mismatch");
  Matrix out = NewF32(rows, cols);
  Check(hipMemcpyAsync(out.data, values.data(), n * 4, hipMemcpyHostToDevice, stream_));
  return out;
}

Matrix Runtime::ToF32(const Matrix& bf16) {
  if (bf16.fp32)
    return bf16;
  Matrix out = NewF32(bf16.rows, bf16.cols);
  Bf16ToFloat<<<Blocks(bf16.size()), 256, 0, stream_>>>(
      CPtr(bf16), reinterpret_cast<float*>(out.data), bf16.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ToBf16(const Matrix& fp32) {
  if (!fp32.fp32)
    return fp32;
  Matrix out = New(fp32.rows, fp32.cols);
  FloatToBf16<<<Blocks(fp32.size()), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(fp32.data), Ptr(out), fp32.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::NormScale(const Matrix& x, const Matrix* w, float eps,
                          const Matrix& mod, int offset, int kind) {
  if (x.packed || x.fp32 || mod.rows != 1 || offset < 0 ||
      offset + x.cols > mod.cols || (kind != 0 && kind != 1) ||
      (w && w->size() != static_cast<std::size_t>(x.cols)))
    throw std::logic_error("ideogram46 norm-scale shape mismatch");
  auto out = New(x.rows, x.cols);
  NormScaleKernel<<<x.rows, 256, 0, stream_>>>(
      CPtr(x), Ptr(out), w ? CPtr(*w) : nullptr, CPtr(mod) + offset, x.cols,
      kind, eps);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::NormGateAdd(const Matrix& residual, const Matrix& x,
                            const Matrix& w, float eps, const Matrix& mod,
                            int offset) {
  if (x.packed || x.fp32 || residual.rows != x.rows || residual.cols != x.cols ||
      w.size() != static_cast<std::size_t>(x.cols) || mod.rows != 1 ||
      offset < 0 || offset + x.cols > mod.cols)
    throw std::logic_error("ideogram46 gated residual shape mismatch");
  auto out = New(x.rows, x.cols);
  NormGateAddKernel<<<x.rows, 256, 0, stream_>>>(
      CPtr(residual), CPtr(x), Ptr(out), CPtr(w), CPtr(mod) + offset, x.cols, eps);
  Check(hipGetLastError());
  return out;
}

// krea2's general attention fallback (accemlcc/krea2-gufo-extension@e2dd76d0
// hip/kernels.hip:1593-1640), without its key limits and gate: per query tile
// FP32 scores by a strided batched GEMM, a row softmax, FP32 P@V.
Matrix Runtime::GenericAttention(const Matrix& q, const Matrix& k,
                                 const Matrix& v, int heads, int kv_heads,
                                 int dim) {
  if (q.fp32 || k.fp32 || v.fp32 || q.cols != heads * dim ||
      k.cols != kv_heads * dim || v.cols != k.cols || v.rows != k.rows ||
      heads % kv_heads)
    throw std::logic_error("ideogram46 generic attention shape mismatch");
  auto qh = New(q.rows, heads * dim);
  auto kh = New(k.rows, heads * dim);
  auto vh = New(v.rows, heads * dim);
  auto out = New(q.rows, q.cols);
  const auto layout = [&](const Matrix& src, Matrix& dst, int rows, int src_heads,
                          bool inverse) {
    HeadLayoutKernel<<<Blocks(static_cast<std::size_t>(rows) * heads * dim), 256, 0,
                       stream_>>>(CPtr(src), Ptr(dst), rows, heads, src_heads, dim,
                                  inverse);
  };
  layout(q, qh, q.rows, heads, false);
  layout(k, kh, k.rows, kv_heads, false);
  layout(v, vh, v.rows, kv_heads, false);

  auto oh = New(q.rows, heads * dim);
  auto vf = Raw(vh.size() * 4), of = Raw(oh.size() * 4);
  Bf16ToFloat<<<Blocks(vh.size()), 256, 0, stream_>>>(
      CPtr(vh), reinterpret_cast<float*>(vf.data), vh.size());
  const int tile = std::min(128, q.rows);
  auto scores = Raw(static_cast<std::size_t>(heads) * tile * k.rows * 4);
  auto probabilities = Raw(static_cast<std::size_t>(heads) * tile * k.rows * 4);
  const float alpha = 1, beta = 0;
  const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
  for (int start = 0; start < q.rows; start += tile) {
    const int count = std::min(tile, q.rows - start);
    const auto* q_tile = static_cast<const std::uint16_t*>(qh.data) +
                         static_cast<std::size_t>(start) * dim;
    if (!gemm_.RunBatched(kh.data, q_tile, scores.data, count, k.rows, dim, heads,
                          static_cast<std::int64_t>(k.rows) * dim,
                          static_cast<std::int64_t>(q.rows) * dim,
                          static_cast<std::int64_t>(k.rows) * count, stream_))
      BlasCheck(hipblasGemmStridedBatchedEx(
          blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, k.rows, count, dim, &alpha,
          kh.data, HIP_R_16BF, dim, static_cast<hipblasStride>(k.rows) * dim,
          q_tile, HIP_R_16BF, dim, static_cast<hipblasStride>(q.rows) * dim,
          &beta, scores.data, HIP_R_32F, k.rows,
          static_cast<hipblasStride>(k.rows) * count, heads, HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT));
    ScaledSoftmaxKernel<<<heads * count, 256, 0, stream_>>>(
        reinterpret_cast<const float*>(scores.data),
        reinterpret_cast<float*>(probabilities.data), k.rows, scale);
    BlasCheck(hipblasGemmStridedBatchedEx(
        blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, count, k.rows, &alpha, vf.data,
        HIP_R_32F, dim, static_cast<hipblasStride>(k.rows) * dim,
        probabilities.data, HIP_R_32F, k.rows,
        static_cast<hipblasStride>(k.rows) * count, &beta,
        reinterpret_cast<float*>(of.data) + static_cast<std::size_t>(start) * dim,
        HIP_R_32F, dim, static_cast<hipblasStride>(q.rows) * dim, heads,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  }
  FloatToBf16<<<Blocks(oh.size()), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(of.data), Ptr(oh), oh.size());
  layout(oh, out, q.rows, heads, true);
  Check(hipGetLastError());
  return out;
}

}  // namespace gufo::models::ideogram46::hip
