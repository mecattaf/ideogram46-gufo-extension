// Device helpers of the Qwen3-VL text tower (owner WP3). The RMSNorm and the
// q/k norm + RoPE kernels follow the reduction structure of the shared
// runtime's RmsNormKernel / TextRmsRotary128Kernel (forked from
// accemlcc/flux-klein-gufo-extension@9a4aea23 hip/kernels.hip, MIT) with the
// rounding points of transformers' Qwen3VLTextRMSNorm and apply_rotary_pos_emb
// in BF16, and RoPE tables computed in float32 as transformers does.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ideogram46/hip/common/bf16.hpp"
#include "ideogram46/hip/encoder/text_ops.hpp"

namespace gufo::models::ideogram46::hip::text {
namespace {

using B = hip_bfloat16;

__global__ void RmsNormHfKernel(const B* x, const B* w, B* out, int rows, int cols, float eps) {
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
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float normed = float(Bf16(float(xr[c]) * inv));
    yr[c] = Bf16(float(w[c]) * normed);
  }
}

// One block per (row, head), 128 threads.
__global__ void QkNormRopeKernel(const B* src, const B* w, const B* cos_t, const B* sin_t,
                                 B* dst_hm, int rows, int heads, float eps) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  if (row >= rows || head >= heads)
    return;
  __shared__ float y[128];
  __shared__ float warp_sum[4];
  const float v = float(src[(static_cast<std::size_t>(row) * heads + head) * 128 + d]);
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
  const float normed = float(Bf16(v * warp_sum[0]));
  y[d] = float(Bf16(float(w[d]) * normed));
  __syncthreads();
  const int pair = d & 63;
  const float c = float(cos_t[static_cast<std::size_t>(row) * 64 + pair]);
  const float s = float(sin_t[static_cast<std::size_t>(row) * 64 + pair]);
  const float rotated = d < 64 ? -y[d + 64] : y[d - 64];
  const float a = float(Bf16(y[d] * c));
  const float b = float(Bf16(rotated * s));
  dst_hm[(static_cast<std::size_t>(head) * rows + row) * 128 + d] = Bf16(a + b);
}

__global__ void GatherTapKernel(const B* src, B* stacked, int rows, int hidden, int slot,
                                int taps) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows && col < hidden)
    stacked[(static_cast<std::size_t>(row) * hidden + col) * taps + slot] =
        src[static_cast<std::size_t>(row) * hidden + col];
}

const B* CPtr(const Matrix& m) { return reinterpret_cast<const B*>(m.data); }
B* Ptr(const Matrix& m) { return reinterpret_cast<B*>(m.data); }

void RequireBf16(const Matrix& m, const char* what) {
  if (m.fp32 || m.packed)
    throw std::logic_error(std::string("ideogram46 text encoder: ") + what +
                           " must be a plain BF16 matrix");
}

}  // namespace

Matrix RmsNorm(Runtime& rt, const Matrix& x, const Matrix& w, float eps) {
  RequireBf16(x, "RmsNorm input");
  RequireBf16(w, "RmsNorm weight");
  if (static_cast<int>(w.size()) != x.cols)
    throw std::logic_error("ideogram46 text encoder: RmsNorm weight size mismatch");
  Matrix out = rt.New(x.rows, x.cols);
  RmsNormHfKernel<<<x.rows, 256, 0, rt.stream()>>>(CPtr(x), CPtr(w), Ptr(out), x.rows, x.cols,
                                                    eps);
  Check(hipGetLastError());
  return out;
}

static std::vector<Position3> TextOnly(int rows) {
  std::vector<Position3> positions(static_cast<std::size_t>(rows));
  for (std::int32_t p = 0; p < rows; ++p)
    positions[static_cast<std::size_t>(p)] = {p, p, p};
  return positions;
}

std::vector<float> RopeTableHost(std::span<const Position3> positions, double theta, bool sine) {
  // transformers: inv_freq = 1.0 / (base ** (arange(0, 128, 2).float() / 128))
  // in float32; freqs = inv_freq.float() @ position_ids.float(); cos/sin in
  // float32, then .to(bfloat16).
  float inv_freq[64];
  const float base = static_cast<float>(theta);
  for (int i = 0; i < 64; ++i) {
    const float exponent = static_cast<float>(2 * i) / 128.0F;
    inv_freq[i] = 1.0F / std::pow(base, exponent);
  }
  std::vector<float> out(positions.size() * 64);
  for (std::size_t p = 0; p < positions.size(); ++p)
    for (int i = 0; i < 64; ++i) {
      const auto axis = static_cast<std::size_t>(i < 60 ? i % 3 : 0);
      const float angle = inv_freq[i] * static_cast<float>(positions[p][axis]);
      const float value = static_cast<float>(sine ? std::sin(static_cast<double>(angle))
                                                  : std::cos(static_cast<double>(angle)));
      // Round to nearest even BF16 (finite values only here).
      std::uint32_t bits;
      std::memcpy(&bits, &value, sizeof bits);
      bits = (bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U;
      float rounded;
      std::memcpy(&rounded, &bits, sizeof rounded);
      out[p * 64 + static_cast<std::size_t>(i)] = rounded;
    }
  return out;
}

std::vector<float> RopeTableHost(int rows, double theta, bool sine) {
  return RopeTableHost(TextOnly(rows), theta, sine);
}

RopeTables MakeRopeTables(Runtime& rt, int rows, double theta) {
  return MakeRopeTables(rt, TextOnly(rows), theta);
}

RopeTables MakeRopeTables(Runtime& rt, std::span<const Position3> positions, double theta) {
  RopeTables t;
  const int rows = static_cast<int>(positions.size());
  t.rows = rows;
  const auto c = RopeTableHost(positions, theta, false);
  const auto s = RopeTableHost(positions, theta, true);
  t.cos = rt.Upload(c, rows, 64);
  t.sin = rt.Upload(s, rows, 64);
  // Upload copies from pageable host memory asynchronously; c and s die here.
  rt.Synchronize();
  return t;
}

void QkNormRope(Runtime& rt, const Matrix& x, const Matrix& w, const RopeTables& tables,
                Matrix& out_hm, int heads, float eps) {
  RequireBf16(x, "q/k projection");
  RequireBf16(w, "q/k norm weight");
  if (x.cols != heads * 128 || w.size() != 128 || tables.rows < x.rows ||
      out_hm.size() != static_cast<std::size_t>(heads) * x.rows * 128)
    throw std::logic_error("ideogram46 text encoder: QkNormRope shape mismatch");
  QkNormRopeKernel<<<dim3(x.rows, heads), 128, 0, rt.stream()>>>(
      CPtr(x), CPtr(w), CPtr(tables.cos), CPtr(tables.sin), Ptr(out_hm), x.rows, heads, eps);
  Check(hipGetLastError());
}

void GatherTap(Runtime& rt, const Matrix& src, Matrix& stacked, int slot, int taps) {
  RequireBf16(src, "tap source");
  if (slot < 0 || slot >= taps || stacked.rows != src.rows ||
      stacked.cols != src.cols * taps)
    throw std::logic_error("ideogram46 text encoder: GatherTap shape mismatch");
  GatherTapKernel<<<dim3((src.cols + 255) / 256, src.rows), 256, 0, rt.stream()>>>(
      CPtr(src), Ptr(stacked), src.rows, src.cols, slot, taps);
  Check(hipGetLastError());
}

}  // namespace gufo::models::ideogram46::hip::text
