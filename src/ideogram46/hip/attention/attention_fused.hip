// Fused head_dim-256 FlashAttention-2 for the Ideogram 4.6 DiT (WP7).
//
// Re-tiled from krea2's FusedAttentionGqa
// (accemlcc/krea2-gufo-extension@e2dd76d01abb7e67a3773ed4ff68959cb87f409f,
// hip/attention.hip:23-257, MIT, LICENSES/MIT-krea2-gufo-extension.txt).
// The tile shape, the WMMA fragment layouts, the online softmax and the order
// of the four phases are krea2's. Changes:
//   - head_dim 256: the QK^T loop runs 16 k-steps; each wave accumulates
//     32 queries x 128 dims of O^T (o[2][8] instead of o[2][4]); V^T is staged
//     as 2 x 256 rows of 24 elements;
//   - q, k, v and the output are token-major [tokens, heads * 256], read and
//     written in place (krea2 takes head-major q/k/v); no GQA, no key limits,
//     no gate, softmax scale 1/sqrt(256);
//   - V is loaded with 16-byte loads and staged two keys per LDS word; the
//     two key halves and the rows of odd 8-dim groups live in separate
//     regions whose offsets make the transposed writes of a wave hit 32
//     distinct banks;
//   - the next V tile is fetched after the current one is staged (16 VGPRs
//     live instead of 32);
//   - two P precisions (FusedPrecision): kBf16P narrows P to BF16 for P@V as
//     krea2 does (the softmax denominator then sums the rounded values, so a
//     constant V row is reproduced exactly); kSplitP stores P as a BF16 pair
//     hi + lo and runs P@V twice, so P carries ~16 bits and the result
//     matches the FP32-P generic path to rounding of the output.
// Numerics: BF16 QK^T and P@V on v_wmma_f32_16x16x16_bf16 with FP32
// accumulation, FP32 online softmax through v_exp_f32, BF16 output (round to
// nearest even).
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/hip/attention/attention_fused.hpp"
#include "ideogram46/hip/common/bf16.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

constexpr int kDim = 256;
constexpr int kBlockQueries = 128;  // BM: 4 wave rows x 32 queries
constexpr int kBlockKeys = 32;      // BN: 2 halves x 16 keys
constexpr int kThreads = 256;       // 8 waves of 32
// V^T row: 16 keys + 8 padding elements (48 bytes, 12 banks), as krea2.
// Per key half, rows of even 8-dim groups (d % 16 < 8) fill region A and rows
// of odd groups region B, 128 rows each; region B starts kVtGroupB elements
// in (16 banks mod 32) and the second key half kVtHalf elements in (24 banks),
// so the 32 lanes of a staging write (8 key pairs x 2 halves x 2 groups) use
// distinct banks and no two rows overlap.
constexpr int kVtRow = 24;
constexpr int kVtRegion = (kDim / 2) * kVtRow;   // 3072
constexpr int kVtGroupB = kVtRegion + 32;        // 3104
constexpr int kVtHalf = kVtGroupB + kVtRegion + 16;  // 6192
static_assert((kVtGroupB / 2) % 32 == 16 && (kVtHalf / 2) % 32 == 24);
static_assert(kVtGroupB >= kVtRegion && kVtHalf >= kVtGroupB + kVtRegion);

__device__ __forceinline__ int VtIndex(int key_half, int d) {
  return key_half * kVtHalf + ((d >> 3) & 1) * kVtGroupB + ((d >> 4) * 8 + (d & 7)) * kVtRow;
}
// (1 / sqrt(256)) * log2(e)
constexpr float kScaleLog2 = 0.09016844005556021F;

__device__ __forceinline__ Fragment Load(const std::uint16_t* x) {
  union {
    Fragment b;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(x);
  value.u[1] = *reinterpret_cast<const uint4*>(x + 8);
  return value.b;
}

// Hardware v_exp_f32 (exp2f adds a denormal range fix-up that probabilities
// below 2^-126 do not need). Arguments are <= 0 or -inf.
__device__ __forceinline__ float Exp2(float x) { return __builtin_amdgcn_exp2f(x); }

__device__ __forceinline__ std::uint32_t Half(const uint4& x, int element) {
  // element is a compile-time constant after unrolling.
  const std::uint32_t word = element < 2 ? x.x : element < 4 ? x.y : element < 6 ? x.z : x.w;
  return (element & 1) ? (word >> 16) : (word & 0xFFFFU);
}

// One V tile: 32 keys x 256 dims = 512 units of (2 keys x 8 dims); each
// thread owns units tid and tid + 256. Unit u: key pair u % 16, dims
// 8 * (u / 16) ... + 7.
struct VTile {
  uint4 lo[2];  // key 2 * pair
  uint4 hi[2];  // key 2 * pair + 1
};

__device__ __forceinline__ void FetchV(VTile& tile, const std::uint16_t* values,
                                       std::size_t ld, int base, int count, int tid) {
#pragma unroll
  for (int z = 0; z < 2; ++z) {
    const int u = tid + z * kThreads;
    const int key = base + 2 * (u % 16);
    const int d = 8 * (u / 16);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    tile.lo[z] = key < count
                     ? *reinterpret_cast<const uint4*>(values + static_cast<std::size_t>(key) * ld + d)
                     : zero;
    tile.hi[z] = key + 1 < count ? *reinterpret_cast<const uint4*>(
                                       values + static_cast<std::size_t>(key + 1) * ld + d)
                                 : zero;
  }
}

__device__ __forceinline__ void StageV(const VTile& tile, std::uint16_t* vt, int tid) {
  auto* words = reinterpret_cast<std::uint32_t*>(vt);
#pragma unroll
  for (int z = 0; z < 2; ++z) {
    const int u = tid + z * kThreads;
    const int pair = u % 16;
    const int chunk = u / 16;
    const int key_half = pair / 8;
    const int key16 = 2 * (pair % 8);
    const uint4 lo = tile.lo[z];
    const uint4 hi = tile.hi[z];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::uint32_t word = Half(lo, j) | (Half(hi, j) << 16);
      words[(VtIndex(key_half, 8 * chunk + j) + key16) / 2] = word;
    }
  }
}

// grid: (ceil(rows / 128), heads); block: 256 threads.
template <bool kSplitP>
__global__ __launch_bounds__(256) void FusedAttention256Kernel(
    const std::uint16_t* queries, const std::uint16_t* keys, const std::uint16_t* values,
    hip_bfloat16* output, int heads, int rows, int count) {
  __shared__ union {
    float scores[kBlockQueries][kBlockKeys + 1];
    __align__(16) std::uint16_t vt[2 * kVtHalf];
  } smem;
  __shared__ __align__(16) std::uint16_t p_bf16[2][kBlockQueries][kVtRow];
  // Low halves of P (kSplitP only).
  constexpr int kLo = kSplitP ? 2 : 1;
  constexpr int kLoRows = kSplitP ? kBlockQueries : 1;
  __shared__ __align__(16) std::uint16_t p_lo[kLo][kLoRows][kVtRow];
  __shared__ float stats[kBlockQueries][3];  // running max, running sum, last correction

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int sl = lane % 16;
  const int hl = lane / 16;
  const int wave = tid / 32;
  const int wr = wave / 2;  // 0..3 -> 32 queries per wave
  const int wc = wave % 2;  // 0..1 -> 16 keys (QK) or 128 dims (PV)
  const int col = blockIdx.x * kBlockQueries;
  const int head = blockIdx.y;
  const std::size_t ld = static_cast<std::size_t>(heads) * kDim;

  queries += static_cast<std::size_t>(head) * kDim;
  keys += static_cast<std::size_t>(head) * kDim;
  values += static_cast<std::size_t>(head) * kDim;

  if (tid < kBlockQueries) {
    stats[tid][0] = -INFINITY;
    stats[tid][1] = 0.0F;
    stats[tid][2] = 1.0F;
  }

  const int qr0 = col + wr * 32 + sl;
  const int qr1 = qr0 + 16;
  const bool q0_valid = qr0 < rows;
  const bool q1_valid = qr1 < rows;
  const std::uint16_t* q0_row = queries + static_cast<std::size_t>(q0_valid ? qr0 : 0) * ld;
  const std::uint16_t* q1_row = queries + static_cast<std::size_t>(q1_valid ? qr1 : 0) * ld;

  Accumulator o[2][8]{};
  VTile vtile;
  FetchV(vtile, values, ld, 0, count, tid);
  __syncthreads();

  for (int base = 0; base < count; base += kBlockKeys) {
    // 1. QK^T on BF16 WMMA: each wave computes 32 queries x 16 keys.
    {
      Accumulator dot[2]{};
      const int kr = base + wc * 16 + sl;
      const bool k_valid = kr < count;
      const std::uint16_t* k_row = keys + static_cast<std::size_t>(k_valid ? kr : 0) * ld;
#pragma unroll 2
      for (int d = 0; d < kDim; d += 16) {
        Fragment kf{};
        if (k_valid)
          kf = Load(k_row + d);
        Fragment q0{};
        if (q0_valid)
          q0 = Load(q0_row + d);
        Fragment q1{};
        if (q1_valid)
          q1 = Load(q1_row + d);
        dot[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q0, kf, dot[0]);
        dot[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q1, kf, dot[1]);
      }
      const int k_local = wc * 16 + sl;
      const bool key_visible = base + k_local < count;
#pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int q_local = wr * 32 + qi * 16 + 2 * i + hl;
          smem.scores[q_local][k_local] = key_visible ? dot[qi][i] * kScaleLog2 : -INFINITY;
        }
      }
    }
    __syncthreads();

    // 2. Online softmax, two threads per query (16 keys each).
    {
      const int q = tid / 2;
      const int half = tid % 2;
      float s_vals[16];
      float m = -INFINITY;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        s_vals[k] = smem.scores[q][half * 16 + k];
        m = fmaxf(m, s_vals[k]);
      }
      m = fmaxf(m, __shfl_xor(m, 1, 2));
      const float prev_m = stats[q][0];
      const float new_m = fmaxf(m, prev_m);  // finite: every tile has a visible key
      const float corr = Exp2(prev_m - new_m);
      // Packed in registers (an array whose address is taken would live in
      // scratch memory).
      float sum = 0.0F;
      std::uint32_t packed[8];
      std::uint32_t packed_lo[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float e0 = Exp2(s_vals[2 * k] - new_m);
        const float e1 = Exp2(s_vals[2 * k + 1] - new_m);
        const hip_bfloat16 p0 = Bf16(e0);
        const hip_bfloat16 p1 = Bf16(e1);
        packed[k] = static_cast<std::uint32_t>(p0.data) |
                    (static_cast<std::uint32_t>(p1.data) << 16);
        if constexpr (kSplitP) {
          // P = hi + lo to ~2^-16 relative; the denominator uses P itself.
          const hip_bfloat16 l0 = Bf16(e0 - float(p0));
          const hip_bfloat16 l1 = Bf16(e1 - float(p1));
          packed_lo[k] = static_cast<std::uint32_t>(l0.data) |
                         (static_cast<std::uint32_t>(l1.data) << 16);
          sum += e0 + e1;
        } else {
          packed_lo[k] = 0;
          sum += float(p0) + float(p1);
        }
      }
      sum += __shfl_xor(sum, 1, 2);
      *reinterpret_cast<uint4*>(&p_bf16[half][q][0]) =
          make_uint4(packed[0], packed[1], packed[2], packed[3]);
      *reinterpret_cast<uint4*>(&p_bf16[half][q][8]) =
          make_uint4(packed[4], packed[5], packed[6], packed[7]);
      if constexpr (kSplitP) {
        *reinterpret_cast<uint4*>(&p_lo[half][q][0]) =
            make_uint4(packed_lo[0], packed_lo[1], packed_lo[2], packed_lo[3]);
        *reinterpret_cast<uint4*>(&p_lo[half][q][8]) =
            make_uint4(packed_lo[4], packed_lo[5], packed_lo[6], packed_lo[7]);
      }
      if (half == 0) {
        stats[q][0] = new_m;
        stats[q][1] = stats[q][1] * corr + sum;
        stats[q][2] = corr;
      }
    }
    __syncthreads();

    // 3. Stage V^T (over the scores, which are consumed), then fetch the next tile.
    StageV(vtile, smem.vt, tid);
    if (base + kBlockKeys < count)
      FetchV(vtile, values, ld, base + kBlockKeys, count, tid);
    __syncthreads();

    // 4. Rescale the accumulators and run P@V on WMMA (O^T = V^T P^T).
#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
      const float corr = stats[wr * 32 + qi * 16 + sl][2];
#pragma unroll
      for (int di = 0; di < 8; ++di)
        o[qi][di] *= corr;
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      Fragment pf[2];
      Fragment pl[2];
#pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        pf[qi] = Load(&p_bf16[half][wr * 32 + qi * 16 + sl][0]);
        if constexpr (kSplitP)
          pl[qi] = Load(&p_lo[half][wr * 32 + qi * 16 + sl][0]);
      }
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const Fragment vf = Load(&smem.vt[VtIndex(half, wc * 128 + di * 16 + sl)]);
#pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
          o[qi][di] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vf, pf[qi], o[qi][di]);
          if constexpr (kSplitP)
            o[qi][di] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vf, pl[qi], o[qi][di]);
        }
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: divide by the row sum, round to BF16, write token-major.
#pragma unroll
  for (int qi = 0; qi < 2; ++qi) {
    const int q_local = wr * 32 + qi * 16 + sl;
    const int query = col + q_local;
    if (query < rows) {
      const float inv_sum = 1.0F / stats[q_local][1];
      hip_bfloat16* out = output + static_cast<std::size_t>(query) * ld +
                          static_cast<std::size_t>(head) * kDim;
#pragma unroll
      for (int di = 0; di < 8; ++di) {
#pragma unroll
        for (int z = 0; z < 8; ++z)
          out[wc * 128 + di * 16 + 2 * z + hl] = Bf16(o[qi][di][z] * inv_sum);
      }
    }
  }
}

bool Aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

}  // namespace

bool FusedAttentionAvailable(int head_dim) { return head_dim == kDim; }

bool FusedAttention256(Runtime& rt, const Matrix& q, const Matrix& k, const Matrix& v,
                       Matrix& out, int heads, int head_dim) {
  return FusedAttention256With(rt, q, k, v, out, heads, head_dim, kFusedDefaultPrecision);
}

bool FusedAttention256With(Runtime& rt, const Matrix& q, const Matrix& k, const Matrix& v,
                           Matrix& out, int heads, int head_dim, FusedPrecision precision) {
  if (head_dim != kDim || heads <= 0 || q.rows <= 0 || k.rows <= 0 || v.rows != k.rows ||
      q.cols != heads * kDim || k.cols != q.cols || v.cols != q.cols || out.rows != q.rows ||
      out.cols != q.cols || q.fp32 || k.fp32 || v.fp32 || out.fp32 || q.packed || k.packed ||
      v.packed || out.packed || !q.data || !k.data || !v.data || !out.data ||
      !Aligned16(q.data) || !Aligned16(k.data) || !Aligned16(v.data) || heads > 65535)
    return false;
  const dim3 grid((q.rows + kBlockQueries - 1) / kBlockQueries, heads);
  const auto* qp = static_cast<const std::uint16_t*>(q.data);
  const auto* kp = static_cast<const std::uint16_t*>(k.data);
  const auto* vp = static_cast<const std::uint16_t*>(v.data);
  auto* op = static_cast<hip_bfloat16*>(out.data);
  if (precision == FusedPrecision::kSplitP)
    FusedAttention256Kernel<true><<<grid, kThreads, 0, rt.stream()>>>(qp, kp, vp, op, heads,
                                                                      q.rows, k.rows);
  else
    FusedAttention256Kernel<false><<<grid, kThreads, 0, rt.stream()>>>(qp, kp, vp, op, heads,
                                                                       q.rows, k.rows);
  Check(hipGetLastError());
  return true;
}

FusedKernelInfo FusedAttention256Info(FusedPrecision precision) {
  hipFuncAttributes attributes{};
  FusedKernelInfo info;
  const void* kernel = precision == FusedPrecision::kSplitP
                           ? reinterpret_cast<const void*>(&FusedAttention256Kernel<true>)
                           : reinterpret_cast<const void*>(&FusedAttention256Kernel<false>);
  if (hipFuncGetAttributes(&attributes, kernel) == hipSuccess) {
    info.registers = attributes.numRegs;
    info.shared_bytes = static_cast<long long>(attributes.sharedSizeBytes);
    info.private_bytes = static_cast<long long>(attributes.localSizeBytes);
    info.max_threads = attributes.maxThreadsPerBlock;
    info.valid = true;
  }
  return info;
}

}  // namespace gufo::models::ideogram46::hip
