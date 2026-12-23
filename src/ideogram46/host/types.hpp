// Shared host-side value types. Frozen after scaffold-1.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace gufo::models::ideogram46 {

/// Token ids as the reference uses them (int64 in torch; every id fits int32).
using TokenIds = std::vector<std::int32_t>;

/// (t, h, w) rotary position of one sequence token.
using Position3 = std::array<std::int32_t, 3>;

/// Sequence indicator values (ideogram4/constants.py).
enum Indicator : std::int32_t {
  kPaddingIndicator = -1,
  kOutputImageIndicator = 2,
  kTextIndicator = 3,
  kReferenceIndicator = 5,
};

/// Grid of one reference image in reference tokens (32x32 pixels each).
struct ReferenceGrid {
  int grid_h{0};
  int grid_w{0};
  int tokens() const { return grid_h * grid_w; }
};

/// The packed sequence of one request, batch 1, no padding:
/// [text tokens][reference tokens (in order)][output image tokens].
struct SequenceLayout {
  int text_tokens{0};
  std::vector<ReferenceGrid> references;
  int grid_h{0};  // output image grid in output tokens (16x16 pixels each)
  int grid_w{0};

  int reference_tokens() const {
    int n = 0;
    for (const auto& r : references)
      n += r.tokens();
    return n;
  }
  int image_tokens() const { return grid_h * grid_w; }
  int cond_tokens() const { return text_tokens + reference_tokens(); }
  int total_tokens() const { return cond_tokens() + image_tokens(); }
  int reference_start() const { return text_tokens; }
  int image_start() const { return cond_tokens(); }
};

/// One Euler step in loop order (the first pair is the noisiest). Model time
/// 0 is noise and 1 is clean data; the update is z += v * (s - t). Values are
/// the float64 schedule; casting to float32 is the caller's choice.
struct StepPair {
  double t{0};
  double s{0};
};

/// A host float32 tensor, row-major, for dumps, fixtures and parity.
struct HostTensor {
  std::vector<std::int64_t> shape;
  std::vector<float> data;
  std::int64_t numel() const {
    std::int64_t n = 1;
    for (auto d : shape)
      n *= d;
    return n;
  }
};

}  // namespace gufo::models::ideogram46
