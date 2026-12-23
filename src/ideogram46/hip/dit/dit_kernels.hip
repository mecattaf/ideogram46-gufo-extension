// Private device primitives of the Ideogram 4.6 DiT (owner WP4); see
// dit_kernels.hpp for the rounding contract. The norm kernels follow the
// structure of ming_image's NormScale/NormGateAdd
// (mminggmmingg/ming-image-gufo-extension@1cd92eda hip/ming_ops.inc:35-80,
// MIT), with the single rounding of torch 2.13's fused rms_norm.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/common/bf16.hpp"
#include "ideogram46/hip/dit/dit_kernels.hpp"

namespace gufo::models::ideogram46::hip::dit {
namespace {

using B = hip_bfloat16;

constexpr int kThreads = 256;

constexpr int Blocks(std::size_t n, int threads = kThreads) {
  return static_cast<int>((n + threads - 1) / threads);
}

__device__ __forceinline__ float R(float x) { return static_cast<float>(Bf16(x)); }

// Sum over a 256-thread block (any wave size: shuffles stay inside 32 lanes).
__device__ float BlockSum(float value, float* shared) {
#pragma unroll
  for (int off = 16; off; off /= 2)
    value += __shfl_xor(value, off, 32);
  __syncthreads();  // shared may still be read by a previous reduction
  if (threadIdx.x % 32 == 0)
    shared[threadIdx.x / 32] = value;
  __syncthreads();
  float total = 0;
#pragma unroll
  for (int i = 0; i < kThreads / 32; ++i)
    total += shared[i];
  return total;
}

// kind 0: y = R(R(x * rstd * w) * R(1 + mod)); kind 1 (LayerNorm, no affine):
// y = R(R((x - mean) * rstd) * R(1 + mod)).
__global__ __launch_bounds__(kThreads) void NormScaleKernel(const B* x, B* y, const B* w,
                                                            const B* mod, int cols, int kind,
                                                            float eps) {
  __shared__ float scratch[kThreads / 32];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float mean = 0;
  if (kind == 1) {
    float value = 0;
    for (int c = threadIdx.x; c < cols; c += kThreads)
      value += float(x[offset + c]);
    mean = BlockSum(value, scratch) / static_cast<float>(cols);
  }
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += kThreads) {
    const float v = float(x[offset + c]) - mean;
    square += v * v;
  }
  const float rstd = rsqrtf(BlockSum(square, scratch) / static_cast<float>(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += kThreads) {
    float v = (float(x[offset + c]) - mean) * rstd;
    if (w)
      v = v * float(w[c]);
    const float scale = R(1.0F + float(mod[c]));
    y[offset + c] = Bf16(R(v) * scale);
  }
}

// out = R(residual + R(R(tanh(mod)) * R(x * rstd * w))).
__global__ __launch_bounds__(kThreads) void NormGateAddKernel(const B* residual, const B* x,
                                                              B* y, const B* w, const B* mod,
                                                              int cols, float eps) {
  __shared__ float scratch[kThreads / 32];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += kThreads) {
    const float v = float(x[offset + c]);
    square += v * v;
  }
  const float rstd = rsqrtf(BlockSum(square, scratch) / static_cast<float>(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += kThreads) {
    const float normed = R(float(x[offset + c]) * rstd * float(w[c]));
    const float gate = R(tanhf(float(mod[c])));
    y[offset + c] = Bf16(float(residual[offset + c]) + R(gate * normed));
  }
}

__global__ __launch_bounds__(kThreads) void RmsNormKernel(const B* x, B* y, const B* w, int cols,
                                                          float eps) {
  __shared__ float scratch[kThreads / 32];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += kThreads) {
    const float v = float(x[offset + c]);
    square += v * v;
  }
  const float rstd = rsqrtf(BlockSum(square, scratch) / static_cast<float>(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += kThreads)
    y[offset + c] = Bf16(float(x[offset + c]) * rstd * float(w[c]));
}

__global__ void AssembleKernel(const B* cond, const B* ref, const B* image, const B* e_img,
                               const B* e_ref, B* out, int n_text, int n_ref, int n_img,
                               int cols) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto total = static_cast<std::size_t>(n_text + n_ref + n_img) * cols;
  if (i >= total)
    return;
  const int row = static_cast<int>(i / cols), c = static_cast<int>(i % cols);
  float h;
  int is_image = 0, is_ref = 0;
  if (row < n_text) {
    h = float(cond[static_cast<std::size_t>(row) * cols + c]);
  } else if (row < n_text + n_ref) {
    h = float(ref[static_cast<std::size_t>(row - n_text) * cols + c]);
    is_ref = 1;
  } else {
    h = float(image[static_cast<std::size_t>(row - n_text - n_ref) * cols + c]);
    is_image = 1;
  }
  h = R(h + float(e_img[static_cast<std::size_t>(is_image) * cols + c]));
  out[i] = Bf16(h + float(e_ref[static_cast<std::size_t>(is_ref) * cols + c]));
}

__global__ void EulerKernel(const float* z, const float* v, float* out, float delta,
                            std::size_t n) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = __fadd_rn(z[i], __fmul_rn(v[i], delta));
}

const B* CPtr(const Matrix& m) { return reinterpret_cast<const B*>(m.data); }
B* Ptr(const Matrix& m) { return reinterpret_cast<B*>(m.data); }

void RequireBf16(const Matrix& m, const char* what) {
  if (m.fp32 || m.packed || !m.data)
    throw std::logic_error(std::string("ideogram46 DiT: ") + what +
                           " must be a plain BF16 matrix");
}

}  // namespace

Matrix NormScale(Runtime& rt, const Matrix& x, const Matrix* w, float eps, const Matrix& mod,
                 int offset, int kind) {
  RequireBf16(x, "norm input");
  RequireBf16(mod, "modulation");
  if (mod.rows != 1 || offset < 0 || offset + x.cols > mod.cols || (kind != 0 && kind != 1) ||
      (kind == 0) != (w != nullptr) ||
      (w && w->size() != static_cast<std::size_t>(x.cols)))
    throw std::logic_error("ideogram46 DiT norm-scale shape mismatch");
  auto out = rt.New(x.rows, x.cols);
  NormScaleKernel<<<x.rows, kThreads, 0, rt.stream()>>>(
      CPtr(x), Ptr(out), w ? CPtr(*w) : nullptr, CPtr(mod) + offset, x.cols, kind, eps);
  Check(hipGetLastError());
  return out;
}

Matrix NormGateAdd(Runtime& rt, const Matrix& residual, const Matrix& x, const Matrix& w,
                   float eps, const Matrix& mod, int offset) {
  RequireBf16(x, "gated input");
  RequireBf16(residual, "residual");
  RequireBf16(mod, "modulation");
  if (residual.rows != x.rows || residual.cols != x.cols ||
      w.size() != static_cast<std::size_t>(x.cols) || mod.rows != 1 || offset < 0 ||
      offset + x.cols > mod.cols)
    throw std::logic_error("ideogram46 DiT gated residual shape mismatch");
  auto out = rt.New(x.rows, x.cols);
  NormGateAddKernel<<<x.rows, kThreads, 0, rt.stream()>>>(CPtr(residual), CPtr(x), Ptr(out),
                                                          CPtr(w), CPtr(mod) + offset, x.cols,
                                                          eps);
  Check(hipGetLastError());
  return out;
}

Matrix RmsNorm(Runtime& rt, const Matrix& x, const Matrix& w, float eps) {
  RequireBf16(x, "rms input");
  if (w.size() != static_cast<std::size_t>(x.cols))
    throw std::logic_error("ideogram46 DiT rms-norm shape mismatch");
  auto out = rt.New(x.rows, x.cols);
  RmsNormKernel<<<x.rows, kThreads, 0, rt.stream()>>>(CPtr(x), Ptr(out), CPtr(w), x.cols, eps);
  Check(hipGetLastError());
  return out;
}

Matrix AssembleTokens(Runtime& rt, const Matrix& cond, const Matrix* ref, const Matrix& image,
                      const Matrix& e_img, const Matrix& e_ref, int n_text, int n_ref,
                      int n_img) {
  const int cols = image.cols;
  RequireBf16(image, "image projection");
  RequireBf16(e_img, "image indicator table");
  RequireBf16(e_ref, "reference indicator table");
  if (n_text > 0)
    RequireBf16(cond, "condition");
  if (n_ref > 0) {
    if (!ref)
      throw std::logic_error("ideogram46 DiT: reference rows without reference projection");
    RequireBf16(*ref, "reference projection");
  }
  if (image.rows != n_img || (n_text > 0 && (cond.rows != n_text || cond.cols != cols)) ||
      (n_ref > 0 && (ref->rows != n_ref || ref->cols != cols)) || e_img.rows != 2 ||
      e_ref.rows != 2 || e_img.cols != cols || e_ref.cols != cols || n_text < 0 || n_ref < 0)
    throw std::logic_error("ideogram46 DiT token assembly shape mismatch");
  auto out = rt.New(n_text + n_ref + n_img, cols);
  AssembleKernel<<<Blocks(out.size()), kThreads, 0, rt.stream()>>>(
      n_text > 0 ? CPtr(cond) : nullptr, n_ref > 0 ? CPtr(*ref) : nullptr, CPtr(image),
      CPtr(e_img), CPtr(e_ref), Ptr(out), n_text, n_ref, n_img, cols);
  Check(hipGetLastError());
  return out;
}

Matrix EulerStep(Runtime& rt, const Matrix& z, const Matrix& v, float delta) {
  if (!z.fp32 || !v.fp32 || z.rows != v.rows || z.cols != v.cols)
    throw std::logic_error("ideogram46 DiT Euler step needs FP32 z and v of one shape");
  auto out = rt.NewF32(z.rows, z.cols);
  EulerKernel<<<Blocks(z.size()), kThreads, 0, rt.stream()>>>(
      reinterpret_cast<const float*>(z.data), reinterpret_cast<const float*>(v.data),
      reinterpret_cast<float*>(out.data), delta, z.size());
  Check(hipGetLastError());
  return out;
}

Matrix SliceRows(Runtime& rt, const Matrix& x, int start, int count) {
  RequireBf16(x, "row slice source");
  if (start < 0 || count < 0 || start + count > x.rows)
    throw std::logic_error("ideogram46 DiT row slice out of range");
  auto out = rt.New(count, x.cols);
  rt.CopyRows(x, start, out, 0, count);
  return out;
}

float RoundBf16Host(float x) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
  if ((bits & 0x7f800000U) == 0x7f800000U)
    return x;  // inf / nan
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  return std::bit_cast<float>(bits & 0xFFFF0000U);
}

std::vector<float> TimestepFeatures(double t) {
  using D = DitConfig;
  constexpr int half = D::kTimestepHalf;
  // forward(): t.to(bf16); EmbedScalar: x.to(f32); scaled = 1e4 * (x - 0) / (1 - 0).
  const float tb = RoundBf16Host(static_cast<float>(t));
  const float scaled = static_cast<float>(D::kTimestepScale) * tb;
  // _sinusoidal_embedding: freq = exp(arange(half, f32) * -(ln(1e4) / (half - 1))), the
  // Python scalar entering the float32 multiply as float32.
  const auto neg = static_cast<float>(-(std::log(D::kTimestepScale) / (half - 1)));
  std::vector<float> out(2 * static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    const float exponent = static_cast<float>(i) * neg;
    const auto freq = static_cast<float>(std::exp(static_cast<double>(exponent)));
    const float arg = scaled * freq;
    out[i] = static_cast<float>(std::sin(static_cast<double>(arg)));
    out[half + i] = static_cast<float>(std::cos(static_cast<double>(arg)));
  }
  return out;
}

}  // namespace gufo::models::ideogram46::hip::dit
