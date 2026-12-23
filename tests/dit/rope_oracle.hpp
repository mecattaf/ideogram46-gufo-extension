// Test-side oracles for the DiT (owner WP4): text-to-image position ids and
// the FP32 MRoPE tables computed in torch's order, translated from the
// Apache-2.0 reference ideogram-oss/ideogram4.6@8d4685de
// (modeling_ideogram4_6.py Ideogram4_6MRoPE L68-L107; pipeline _build_inputs
// L655-L700). Used by tests/dit and by the parity driver when the host
// package's DitRopeTables is not available or to cross-check it; the shipped
// tables come from host/positions.cpp (WP2).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/host/positions.hpp"
#include "ideogram46/host/types.hpp"

namespace ideogram46_dit_oracle {

using gufo::models::ideogram46::DitConfig;
using gufo::models::ideogram46::Position3;
using gufo::models::ideogram46::RopeTables;

/// Batch-1 text-to-image positions: text (p, p, p), image (0, row, col) + 65536.
inline std::vector<Position3> TextToImagePositions(int n_text, int grid_h, int grid_w) {
  std::vector<Position3> out;
  out.reserve(static_cast<std::size_t>(n_text) + static_cast<std::size_t>(grid_h) * grid_w);
  for (int p = 0; p < n_text; ++p)
    out.push_back({p, p, p});
  const auto o = static_cast<std::int32_t>(DitConfig::kImagePositionOffset);
  for (int r = 0; r < grid_h; ++r)
    for (int c = 0; c < grid_w; ++c)
      out.push_back({o, o + r, o + c});
  return out;
}

/// inv_freq = 1 / (theta ** (arange(0, 256, 2, f32) / 256)) in float32.
inline std::vector<float> InvFreq() {
  constexpr int dim = DitConfig::kHeadDim;
  std::vector<float> f(dim / 2);
  for (int j = 0; j < dim / 2; ++j) {
    const float exponent = static_cast<float>(2 * j) / static_cast<float>(dim);
    const auto power =
        static_cast<float>(std::pow(DitConfig::kRopeTheta, static_cast<double>(exponent)));
    f[j] = 1.0F / power;
  }
  return f;
}

/// Axis driving frequency j: interleaved MRoPE with mrope_section (24, 20, 20)
/// on 128 frequencies: j = 1, 4, ..., 58 -> h; j = 2, 5, ..., 59 -> w; else t.
inline int AxisOf(int j) {
  const int h_len = DitConfig::kMropeSection[1] * 3, w_len = DitConfig::kMropeSection[2] * 3;
  if (j % 3 == 1 && j < h_len)
    return 1;
  if (j % 3 == 2 && j < w_len)
    return 2;
  return 0;
}

/// FP32 cos/sin [rows, 256], emb = cat(freqs, freqs); freqs = inv_freq * pos
/// in float32, cos/sin of that float32 value.
inline RopeTables Tables(const std::vector<Position3>& positions) {
  constexpr int dim = DitConfig::kHeadDim;
  const auto inv = InvFreq();
  RopeTables t;
  t.rows = static_cast<int>(positions.size());
  t.dim = dim;
  t.cos.resize(positions.size() * dim);
  t.sin.resize(positions.size() * dim);
  for (std::size_t r = 0; r < positions.size(); ++r) {
    for (int j = 0; j < dim / 2; ++j) {
      const float angle = inv[j] * static_cast<float>(positions[r][AxisOf(j)]);
      const auto c = static_cast<float>(std::cos(static_cast<double>(angle)));
      const auto s = static_cast<float>(std::sin(static_cast<double>(angle)));
      t.cos[r * dim + j] = t.cos[r * dim + j + dim / 2] = c;
      t.sin[r * dim + j] = t.sin[r * dim + j + dim / 2] = s;
    }
  }
  return t;
}

}  // namespace ideogram46_dit_oracle
