// Position ids, segment ids, indicators and the DiT MRoPE tables (owner WP2).
//
// Translates Ideogram4_6Pipeline._build_inputs and _reference_position_ids
// (pipeline_ideogram4_6.py) and Ideogram4_6MRoPE (modeling_ideogram4_6.py) of
// ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d
// (Apache-2.0), for batch 1 without padding.
#include "ideogram46/host/positions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"
#include "ideogram46/host/rope_internal.hpp"

namespace gufo::models::ideogram46 {
namespace {

constexpr int kHeadDim = DitConfig::kHeadDim;  // 256
constexpr int kFreqs = kHeadDim / 2;           // 128

// inv_freq = 1 / 5e6 ** (arange(0, 256, 2, float32) / 256) exactly as torch
// 2.13 computes it on the CPU when the reference builds the transformer
// (Ideogram4_6MRoPE.__init__; _build_transformer keeps this float32 table
// after the BF16 cast). torch's float32 pow is not correctly rounded: entry
// 38 is one ulp below the correctly rounded value, so the table is spelled
// out rather than recomputed. Each entry is within one ulp of
// 1 / pow(5e6, i / 128) (checked by ideogram46.host.rope_tables).
constexpr std::array<float, kFreqs> kInvFreq{
    0x1.0000000000000p+0F, 0x1.c5df780000000p-1F, 0x1.9258500000000p-1F, 0x1.64aabc0000000p-1F,
    0x1.3c2cba0000000p-1F, 0x1.1847920000000p-1F, 0x1.f0eb4e0000000p-2F, 0x1.b881120000000p-2F,
    0x1.867e740000000p-2F, 0x1.5a29500000000p-2F, 0x1.32dca40000000p-2F, 0x1.1006240000000p-2F,
    0x1.e248520000000p-3F, 0x1.ab877c0000000p-3F, 0x1.7afdf80000000p-3F, 0x1.4ff71c0000000p-3F,
    0x1.29d2c60000000p-3F, 0x1.0802f80000000p-3F, 0x1.d413b60000000p-4F, 0x1.9eefba0000000p-4F,
    0x1.6fd4340000000p-4F, 0x1.4611cc0000000p-4F, 0x1.210d0e0000000p-4F, 0x1.003c360000000p-4F,
    0x1.c64a360000000p-5F, 0x1.92b6f00000000p-5F, 0x1.64fea00000000p-5F, 0x1.3c77180000000p-5F,
    0x1.18897e0000000p-5F, 0x1.f1602c0000000p-6F, 0x1.b8e8ac0000000p-6F, 0x1.86da4c0000000p-6F,
    0x1.5a7abc0000000p-6F, 0x1.3324d00000000p-6F, 0x1.10461e0000000p-6F, 0x1.e2b9c00000000p-7F,
    0x1.abec0a0000000p-7F, 0x1.7b571a0000000p-7F, 0x1.5046220000000p-7F, 0x1.2a18d20000000p-7F,
    0x1.0841100000000p-7F, 0x1.d481cc0000000p-8F, 0x1.9f51520000000p-8F, 0x1.702ab80000000p-8F,
    0x1.465e7c0000000p-8F, 0x1.21510a0000000p-8F, 0x1.00787a0000000p-8F, 0x1.c6b50e0000000p-9F,
    0x1.9315a60000000p-9F, 0x1.6552960000000p-9F, 0x1.3cc1860000000p-9F, 0x1.18cb780000000p-9F,
    0x1.f1d5260000000p-10F, 0x1.b950600000000p-10F, 0x1.8736380000000p-10F, 0x1.5acc380000000p-10F,
    0x1.336d0c0000000p-10F, 0x1.1086280000000p-10F, 0x1.e32b4a0000000p-11F, 0x1.ac50ac0000000p-11F,
    0x1.7bb0520000000p-11F, 0x1.5095380000000p-11F, 0x1.2a5eec0000000p-11F, 0x1.087f360000000p-11F,
    0x1.d4effe0000000p-12F, 0x1.9fb3000000000p-12F, 0x1.7081500000000p-12F, 0x1.46ab3e0000000p-12F,
    0x1.2195160000000p-12F, 0x1.00b4cc0000000p-12F, 0x1.c720000000000p-13F, 0x1.9374740000000p-13F,
    0x1.65a69e0000000p-13F, 0x1.3d0c060000000p-13F, 0x1.190d820000000p-13F, 0x1.f24a3e0000000p-14F,
    0x1.b9b8280000000p-14F, 0x1.87923c0000000p-14F, 0x1.5b1dc80000000p-14F, 0x1.33b55a0000000p-14F,
    0x1.10c6400000000p-14F, 0x1.e39cec0000000p-15F, 0x1.acb56a0000000p-15F, 0x1.7c099e0000000p-15F,
    0x1.50e4600000000p-15F, 0x1.2aa51a0000000p-15F, 0x1.08bd6c0000000p-15F, 0x1.d55e460000000p-16F,
    0x1.a014c40000000p-16F, 0x1.70d7f80000000p-16F, 0x1.46f8120000000p-16F, 0x1.21d9320000000p-16F,
    0x1.00f12c0000000p-16F, 0x1.c78b0c0000000p-17F, 0x1.93d3560000000p-17F, 0x1.65fabe0000000p-17F,
    0x1.3d56960000000p-17F, 0x1.194f9e0000000p-17F, 0x1.f2bf6c0000000p-18F, 0x1.ba200c0000000p-18F,
    0x1.87ee540000000p-18F, 0x1.5b6f6c0000000p-18F, 0x1.33fdb80000000p-18F, 0x1.1106680000000p-18F,
    0x1.e40eaa0000000p-19F, 0x1.ad1a3e0000000p-19F, 0x1.7c63000000000p-19F, 0x1.51339c0000000p-19F,
    0x1.2aeb560000000p-19F, 0x1.08fbb00000000p-19F, 0x1.d5ccaa0000000p-20F, 0x1.a076a00000000p-20F,
    0x1.712eba0000000p-20F, 0x1.4744f80000000p-20F, 0x1.221d5c0000000p-20F, 0x1.012d9a0000000p-20F,
    0x1.c7f6300000000p-21F, 0x1.9432520000000p-21F, 0x1.664eee0000000p-21F, 0x1.3da13a0000000p-21F,
    0x1.1991c60000000p-21F, 0x1.f334bc0000000p-22F, 0x1.ba880a0000000p-22F, 0x1.884a800000000p-22F,
    0x1.5bc1220000000p-22F, 0x1.3446280000000p-22F, 0x1.11469e0000000p-22F, 0x1.e480840000000p-23F,
};

void CheckLayout(const SequenceLayout& layout) {
  constexpr long long kMaxTokens = 1LL << 20;
  if (layout.text_tokens < 0 || layout.grid_h < 0 || layout.grid_w < 0)
    throw std::invalid_argument("sequence layout: negative size");
  long long total = static_cast<long long>(layout.text_tokens) +
                    static_cast<long long>(layout.grid_h) * layout.grid_w;
  for (const auto& r : layout.references) {
    if (r.grid_h <= 0 || r.grid_w <= 0)
      throw std::invalid_argument("sequence layout: empty reference grid");
    total += static_cast<long long>(r.grid_h) * r.grid_w;
  }
  if (total > kMaxTokens)
    throw std::invalid_argument("sequence layout: " + std::to_string(total) +
                                " tokens exceed the supported sequence length");
}

}  // namespace

std::span<const float> DitRopeInvFreq() { return kInvFreq; }

std::vector<Position3> PositionIds(const SequenceLayout& layout) {
  CheckLayout(layout);
  std::vector<Position3> out;
  out.reserve(static_cast<std::size_t>(layout.total_tokens()));
  // Text: (p, p, p).
  for (int p = 0; p < layout.text_tokens; ++p)
    out.push_back({p, p, p});
  // References (_reference_position_ids): each grid is (0, row, col) plus an
  // offset one past the previous block, whose extent is max(grid_h, grid_w);
  // the run is then translated so that its minimum lands on n_text.
  if (!layout.references.empty()) {
    const std::size_t first = out.size();
    int next_start = 0;
    for (const auto& r : layout.references) {
      const int offset = next_start + 1;
      for (int y = 0; y < r.grid_h; ++y)
        for (int x = 0; x < r.grid_w; ++x)
          out.push_back({offset, y + offset, x + offset});
      next_start = offset + std::max(r.grid_h, r.grid_w);
    }
    int minimum = std::numeric_limits<int>::max();
    for (std::size_t i = first; i < out.size(); ++i)
      for (int a = 0; a < 3; ++a)
        minimum = std::min(minimum, out[i][static_cast<std::size_t>(a)]);
    for (std::size_t i = first; i < out.size(); ++i)
      for (int a = 0; a < 3; ++a)
        out[i][static_cast<std::size_t>(a)] += layout.text_tokens - minimum;
  }
  // Output image: (0, row, col) + IMAGE_POSITION_OFFSET on every axis.
  constexpr auto kOff = static_cast<std::int32_t>(DitConfig::kImagePositionOffset);
  for (int y = 0; y < layout.grid_h; ++y)
    for (int x = 0; x < layout.grid_w; ++x)
      out.push_back({kOff, y + kOff, x + kOff});
  return out;
}

std::vector<std::int32_t> SegmentIds(const SequenceLayout& layout) {
  CheckLayout(layout);
  return std::vector<std::int32_t>(static_cast<std::size_t>(layout.total_tokens()), 1);
}

std::vector<std::int32_t> Indicators(const SequenceLayout& layout) {
  CheckLayout(layout);
  std::vector<std::int32_t> out;
  out.reserve(static_cast<std::size_t>(layout.total_tokens()));
  out.insert(out.end(), static_cast<std::size_t>(layout.text_tokens), kTextIndicator);
  out.insert(out.end(), static_cast<std::size_t>(layout.reference_tokens()), kReferenceIndicator);
  out.insert(out.end(), static_cast<std::size_t>(layout.image_tokens()), kOutputImageIndicator);
  return out;
}

RopeTables DitRopeTables(const std::vector<Position3>& positions) {
  // Interleaved MRoPE (Ideogram4_6MRoPE.forward): every frequency starts on
  // the t axis; idx = arange(1, 60, 3) take h and arange(2, 60, 3) take w
  // (mrope_section[1] * 3 = mrope_section[2] * 3 = 60); section[0] is unused.
  std::array<int, kFreqs> axis{};
  constexpr int kHLimit = DitConfig::kMropeSection[1] * 3;
  constexpr int kWLimit = DitConfig::kMropeSection[2] * 3;
  for (int i = 1; i < kHLimit; i += 3)
    axis[static_cast<std::size_t>(i)] = 1;
  for (int i = 2; i < kWLimit; i += 3)
    axis[static_cast<std::size_t>(i)] = 2;

  RopeTables t;
  t.rows = static_cast<int>(positions.size());
  t.dim = kHeadDim;
  t.cos.resize(positions.size() * kHeadDim);
  t.sin.resize(positions.size() * kHeadDim);
  for (std::size_t row = 0; row < positions.size(); ++row) {
    float* c = t.cos.data() + row * kHeadDim;
    float* s = t.sin.data() + row * kHeadDim;
    for (int i = 0; i < kFreqs; ++i) {
      // freqs = inv_freq @ pos in float32 (a single rounded product), then
      // float32 cos/sin; here cos/sin are evaluated in double and rounded.
      const float p = static_cast<float>(positions[row][static_cast<std::size_t>(axis[i])]);
      const float f = kInvFreq[static_cast<std::size_t>(i)] * p;
      const float cv = static_cast<float>(std::cos(static_cast<double>(f)));
      const float sv = static_cast<float>(std::sin(static_cast<double>(f)));
      // emb = cat(freqs, freqs)
      c[i] = cv;
      c[i + kFreqs] = cv;
      s[i] = sv;
      s[i + kFreqs] = sv;
    }
  }
  return t;
}

}  // namespace gufo::models::ideogram46
