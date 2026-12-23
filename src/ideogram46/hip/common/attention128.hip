// Imported unchanged in substance from accemlcc/flux-klein-gufo-extension@9a4aea23c4fb2aea24344dee3bf9affa72a1d458
// (hip/attention.hip), MIT; namespace and include paths renamed for ideogram46.
// Part of the frozen shared runtime (scaffold-1).
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "ideogram46/hip/common/bf16.hpp"
#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ Fragment Load(const std::uint16_t* x) {
  union {
    Fragment b;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(x);
  value.u[1] = *reinterpret_cast<const uint4*>(x + 8);
  return value.b;
}

// High-speed RDNA 3.5 FlashAttention-2 (head_dim=128, native GQA, optional
// fused sigmoid(gate) epilogue).
//
// Tile: BM=128 queries x BN=32 keys, 8 waves (256 threads).
//   - Both QK^T and P@V execute on BF16 WMMA (v_wmma_f32_16x16x16_bf16).
//   - Online softmax uses hardware v_exp_f32 (exp2f with log2(e)/sqrt(128)).
//   - Both p_bf16[2][128][24] and vt[2][128][24] use 48-byte (12-bank) row
//     stride for bank-conflict-free ds_read_b128, overlapping scores & vt
//     in 30.7 KB total LDS (<= 32 KB -> 2 WGs/CU = 16 waves/CU on gfx1151).
template<bool Masked, bool Gated>
__global__ __launch_bounds__(256) void FusedAttentionGqa(
    const std::uint16_t* queries, const std::uint16_t* keys,
    const std::uint16_t* values, const hip_bfloat16* gate, hip_bfloat16* output,
    int heads, int kv_heads, int rows, int count, int query_start,
    int query_count, const int* limits) {
  __shared__ union {
    float scores[128][33];
    __align__(16) std::uint16_t vt[2][128][24];
  } smem;
  __shared__ __align__(16) std::uint16_t p_bf16[2][128][24];
  __shared__ float stats[128][3];
  __shared__ int last_key;

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int sl = lane % 16;
  const int hl = lane / 16;
  const int wave = tid / 32;
  const int wr = wave / 2;   // 0..3 -> 32 queries per wave
  const int wc = wave % 2;   // 0..1 -> 16 keys (QK) or 64 dims (PV)
  const int col = blockIdx.x * 128;
  const int head = blockIdx.y;
  const int kv_head = head / (heads / kv_heads);
  const int query_end = query_start + query_count;

  queries += static_cast<std::size_t>(head) * rows * 128;
  keys += static_cast<std::size_t>(kv_head) * count * 128;
  values += static_cast<std::size_t>(kv_head) * count * 128;

  if (tid < 128) {
    stats[tid][0] = -INFINITY;
    stats[tid][1] = 0.0F;
    stats[tid][2] = 1.0F;
  }
  if constexpr (Masked) {
    if (tid < 32) {
      int visible = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int q = query_start + col + tid + i * 32;
        if (q < query_end)
          visible = max(visible, limits[q]);
      }
#pragma unroll
      for (int offset = 16; offset; offset /= 2)
        visible = max(visible, __shfl_xor(visible, offset, 32));
      if (tid == 0)
        last_key = visible;
    }
  }
  __syncthreads();

  Accumulator o[2][4]{};
  const int visible = Masked ? last_key : count;
  constexpr float kScaleLog2 = 0.1275174272031214F;  // (1/sqrt(128)) * log2(e)

  // Prefetch the first 32 V rows.
  std::uint16_t prefetch_v[16];
#pragma unroll
  for (int z = 0; z < 16; ++z) {
    const int i = tid + z * 256;
    const int kr = i / 128;
    prefetch_v[z] =
        kr < count ? values[static_cast<std::size_t>(kr) * 128 + (i % 128)] : 0;
  }

  for (int base = 0; base < visible; base += 32) {
    // 1. QK^T via BF16 WMMA: each wave computes 32 queries x 16 keys.
    {
      Accumulator dot[2]{};
      const int kr = base + wc * 16 + sl;
      const int qr0 = query_start + col + wr * 32 + sl;
      const int qr1 = qr0 + 16;
      const bool k_valid = kr < count;
      const bool q0_valid = qr0 < query_end;
      const bool q1_valid = qr1 < query_end;
#pragma unroll 2
      for (int d = 0; d < 128; d += 16) {
        Fragment kf{};
        if (k_valid)
          kf = Load(keys + static_cast<std::size_t>(kr) * 128 + d);
        Fragment q0{};
        if (q0_valid)
          q0 = Load(queries + static_cast<std::size_t>(qr0) * 128 + d);
        Fragment q1{};
        if (q1_valid)
          q1 = Load(queries + static_cast<std::size_t>(qr1) * 128 + d);
        dot[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q0, kf, dot[0]);
        dot[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q1, kf, dot[1]);
      }
      const int k_local = wc * 16 + sl;
#pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int q_local = wr * 32 + qi * 16 + 2 * i + hl;
          int limit = count;
          if constexpr (Masked) {
            const int position = query_start + col + q_local;
            if (position < query_end)
              limit = limits[position];
          }
          smem.scores[q_local][k_local] =
              (base + k_local < limit) ? (dot[qi][i] * kScaleLog2) : -INFINITY;
        }
      }
    }
    __syncthreads();

    // 2. Online Softmax via hardware exp2f -> bank-conflict-free p_bf16.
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
      const float new_m = fmaxf(m, prev_m);
      const float corr = exp2f(prev_m - new_m);
      float sum = 0.0F;
      std::uint16_t p_local[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float ev = exp2f(s_vals[k] - new_m);
        sum += ev;
        p_local[k] = Bf16(ev).data;
      }
      sum += __shfl_xor(sum, 1, 2);
      *reinterpret_cast<uint4*>(&p_bf16[half][q][0]) =
          *reinterpret_cast<const uint4*>(&p_local[0]);
      *reinterpret_cast<uint4*>(&p_bf16[half][q][8]) =
          *reinterpret_cast<const uint4*>(&p_local[8]);
      if (half == 0) {
        stats[q][0] = new_m;
        stats[q][1] = stats[q][1] * corr + sum;
        stats[q][2] = corr;
      }
    }

    // Grab current V tile into registers and start prefetching next V tile.
    std::uint16_t current_v[16];
#pragma unroll
    for (int z = 0; z < 16; ++z)
      current_v[z] = prefetch_v[z];
    const int next_base = base + 32;
    if (next_base < visible) {
#pragma unroll
      for (int z = 0; z < 16; ++z) {
        const int i = tid + z * 256;
        const int kr = next_base + i / 128;
        prefetch_v[z] =
            kr < count
                ? values[static_cast<std::size_t>(kr) * 128 + (i % 128)]
                : 0;
      }
    }
    __syncthreads();

    // 3. Stage transposed V into conflict-free smem.vt[half][d][k_in_half].
#pragma unroll
    for (int z = 0; z < 16; ++z) {
      const int i = tid + z * 256;
      const int k = i / 128;
      const int d = i % 128;
      smem.vt[k / 16][d][k % 16] = current_v[z];
    }
    __syncthreads();

    // 4. Rescale accumulators & run WMMA P@V.
#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
      const float corr = stats[wr * 32 + qi * 16 + sl][2];
#pragma unroll
      for (int di = 0; di < 4; ++di)
        o[qi][di] *= corr;
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      Fragment pf[2];
#pragma unroll
      for (int qi = 0; qi < 2; ++qi)
        pf[qi] = Load(&p_bf16[half][wr * 32 + qi * 16 + sl][0]);
#pragma unroll
      for (int di = 0; di < 4; ++di) {
        const Fragment vf = Load(&smem.vt[half][wc * 64 + di * 16 + sl][0]);
#pragma unroll
        for (int qi = 0; qi < 2; ++qi)
          o[qi][di] =
              __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vf, pf[qi], o[qi][di]);
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: normalize by row sum + optional fused sigmoid(gate).
#pragma unroll
  for (int qi = 0; qi < 2; ++qi) {
    const int q_local = wr * 32 + qi * 16 + sl;
    const int query = query_start + col + q_local;
    if (query < query_end) {
      const float inv_sum = 1.0F / stats[q_local][1];
      const std::size_t row_base =
          (static_cast<std::size_t>(query) * heads + head) * 128;
#pragma unroll
      for (int di = 0; di < 4; ++di) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int d = wc * 64 + di * 16 + 2 * z + hl;
          const std::size_t idx = row_base + d;
          float val = o[qi][di][z] * inv_sum;
          if constexpr (Gated) {
            val = float(Bf16(val)) * float(SigmoidBf16(gate[idx]));
          }
          output[idx] = Bf16(val);
        }
      }
    }
  }
}

}  // namespace

void FusedAttention128(const std::uint16_t* queries, const std::uint16_t* keys,
                       const std::uint16_t* values, const std::uint16_t* gate,
                       std::uint16_t* output, int heads, int kv_heads, int rows,
                       int count, int query_start, hipStream_t stream,
                       int query_count, const int* limits) {
  const dim3 grid((query_count + 127) / 128, heads);
  const auto* g = reinterpret_cast<const hip_bfloat16*>(gate);
  auto* out = reinterpret_cast<hip_bfloat16*>(output);
  if (limits) {
    if (g)
      FusedAttentionGqa<true, true><<<grid, 256, 0, stream>>>(
          queries, keys, values, g, out, heads, kv_heads, rows, count,
          query_start, query_count, limits);
    else
      FusedAttentionGqa<true, false><<<grid, 256, 0, stream>>>(
          queries, keys, values, nullptr, out, heads, kv_heads, rows, count,
          query_start, query_count, limits);
  } else {
    if (g)
      FusedAttentionGqa<false, true><<<grid, 256, 0, stream>>>(
          queries, keys, values, g, out, heads, kv_heads, rows, count,
          query_start, query_count, nullptr);
    else
      FusedAttentionGqa<false, false><<<grid, 256, 0, stream>>>(
          queries, keys, values, nullptr, out, heads, kv_heads, rows, count,
          query_start, query_count, nullptr);
  }
}

}  // namespace gufo::models::ideogram46::hip
