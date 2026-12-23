// VAE-private device kernels (owner WP5): deterministic GroupNorm32 with the
// reference's rounding points. Own code; the rounding points follow PyTorch's
// group_norm and sigmoid CUDA kernels (fused a/b parameters, opmath float).
#include "ideogram46/hip/vae/vae_kernels.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

#include "ideogram46/hip/common/bf16.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

using B = hip_bfloat16;
constexpr int kGroups = 32;
constexpr int kPixelsPerChunk = 64;
constexpr int kCombineThreads = 256;

int BlocksFor(std::size_t n, int threads = 256) {
  return static_cast<int>((n + threads - 1) / threads);
}

// One block per chunk of kPixelsPerChunk pixels, one thread per channel.
// Centered = false: partial[chunk * 32 + g] = sum of x; true: sum of
// (x - mean[g])^2. Fixed order: each thread walks its pixels in order, then
// thread g < 32 adds its group's channels in order.
template<bool Centered>
__global__ void GroupPartialKernel(const B* x, const float* mean, float* partial, int pixels,
                                   int channels) {
  extern __shared__ float lane_sum[];
  const int c = threadIdx.x;
  const int chunk = blockIdx.x;
  const int cg = channels / kGroups;
  const int p0 = chunk * kPixelsPerChunk;
  const int p1 = min(pixels, p0 + kPixelsPerChunk);
  const float m = Centered ? mean[c / cg] : 0.0F;
  float acc = 0.0F;
  for (int p = p0; p < p1; ++p) {
    const float v = float(x[static_cast<std::size_t>(p) * channels + c]);
    if constexpr (Centered) {
      const float d = v - m;
      acc += d * d;
    } else {
      acc += v;
    }
  }
  lane_sum[c] = acc;
  __syncthreads();
  if (c < kGroups) {
    float s = 0.0F;
    for (int i = 0; i < cg; ++i)
      s += lane_sum[c * cg + i];
    partial[static_cast<std::size_t>(chunk) * kGroups + c] = s;
  }
}

// One block per group: FP64 sum of the chunk partials in a fixed order.
// Centered = false writes mean[g]; true writes rstd[g] = rsqrt(var + eps).
template<bool Centered>
__global__ __launch_bounds__(kCombineThreads) void GroupCombineKernel(
    const float* partial, float* mean, float* rstd, int chunks, double count, float eps) {
  __shared__ double sm[kCombineThreads];
  const int g = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  double s = 0.0;
  for (int k = tid; k < chunks; k += kCombineThreads)
    s += static_cast<double>(partial[static_cast<std::size_t>(k) * kGroups + g]);
  sm[tid] = s;
  __syncthreads();
  for (int stride = kCombineThreads / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      sm[tid] += sm[tid + stride];
    __syncthreads();
  }
  if (tid == 0) {
    if constexpr (Centered) {
      const float var = static_cast<float>(sm[0] / count);
      rstd[g] = rsqrtf(fmaxf(var, 0.0F) + eps);
    } else {
      mean[g] = static_cast<float>(sm[0] / count);
    }
  }
}

template<bool Silu>
__global__ void GroupApplyKernel(const B* x, const B* w, const B* b, const float* mean,
                                 const float* rstd, B* out, std::size_t total, int channels) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int c = static_cast<int>(idx % static_cast<std::size_t>(channels));
  const int g = c / (channels / kGroups);
  const float a = rstd[g] * float(w[c]);
  const float shift = fmaf(-a, mean[g], float(b[c]));
  const B y = Bf16(fmaf(a, float(x[idx]), shift));
  if constexpr (Silu) {
    const float yf = float(y);
    const B sig = Bf16(1.0F / (1.0F + expf(-yf)));
    out[idx] = Bf16(yf * float(sig));
  } else {
    out[idx] = y;
  }
}

}  // namespace

Matrix VaeGroupNorm(Runtime& rt, const Matrix& x, const Matrix& w, const Matrix& b, float eps,
                    bool silu) {
  const int pixels = x.rows;
  const int channels = x.cols;
  if (x.fp32 || x.packed || w.fp32 || w.packed || b.fp32 || b.packed)
    throw std::logic_error("VaeGroupNorm takes unpacked BF16 matrices");
  if (pixels <= 0 || channels <= 0 || channels % kGroups != 0 || channels > 1024 ||
      static_cast<int>(w.size()) != channels || static_cast<int>(b.size()) != channels)
    throw std::logic_error("VaeGroupNorm: unsupported shape " + std::to_string(pixels) + "x" +
                           std::to_string(channels));
  const int chunks = (pixels + kPixelsPerChunk - 1) / kPixelsPerChunk;
  const auto stream = rt.stream();
  Matrix partial = rt.Raw(static_cast<std::size_t>(chunks) * kGroups * sizeof(float));
  Matrix stats = rt.Raw(2 * kGroups * sizeof(float));
  auto* partial_p = reinterpret_cast<float*>(partial.data);
  auto* mean_p = reinterpret_cast<float*>(stats.data);
  auto* rstd_p = mean_p + kGroups;
  const auto* xp = reinterpret_cast<const B*>(x.data);
  const double count = static_cast<double>(pixels) * (channels / kGroups);
  const std::size_t shared = static_cast<std::size_t>(channels) * sizeof(float);

  GroupPartialKernel<false><<<chunks, channels, shared, stream>>>(xp, nullptr, partial_p, pixels,
                                                                  channels);
  Check(hipGetLastError());
  GroupCombineKernel<false><<<kGroups, kCombineThreads, 0, stream>>>(partial_p, mean_p, rstd_p,
                                                                     chunks, count, eps);
  Check(hipGetLastError());
  GroupPartialKernel<true><<<chunks, channels, shared, stream>>>(xp, mean_p, partial_p, pixels,
                                                                 channels);
  Check(hipGetLastError());
  GroupCombineKernel<true><<<kGroups, kCombineThreads, 0, stream>>>(partial_p, mean_p, rstd_p,
                                                                    chunks, count, eps);
  Check(hipGetLastError());

  Matrix out = rt.New(pixels, channels);
  const std::size_t total = x.size();
  const auto* wp = reinterpret_cast<const B*>(w.data);
  const auto* bp = reinterpret_cast<const B*>(b.data);
  auto* op = reinterpret_cast<B*>(out.data);
  if (silu)
    GroupApplyKernel<true><<<BlocksFor(total), 256, 0, stream>>>(xp, wp, bp, mean_p, rstd_p, op,
                                                                 total, channels);
  else
    GroupApplyKernel<false><<<BlocksFor(total), 256, 0, stream>>>(xp, wp, bp, mean_p, rstd_p, op,
                                                                  total, channels);
  Check(hipGetLastError());
  return out;
}

}  // namespace gufo::models::ideogram46::hip
