// Edit host-side cases (owner WP10), CPU only: reference preparation (convert
// to RGB, snap, bicubic only when needed), the encoder's pixel input, the
// normalisation and 4x4 packing of reference latents against a generic
// implementation of the reference's view/permute and against WP2's pack maps,
// and the [text][refs][image] layout for 1, 2 and 10 references.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/vae/vae_host.hpp"
#include "ideogram46/host/latent_norm.hpp"
#include "ideogram46/host/packing.hpp"
#include "ideogram46/host/positions.hpp"
#include "ideogram46/host/request.hpp"
#include "tests/harness/check.hpp"

namespace {
using namespace gufo::models::ideogram46;

std::vector<float> Random(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<float> v(n);
  for (auto& x : v)
    x = dist(gen);
  return v;
}

LatentNorm RandomNorm(unsigned seed) {
  LatentNorm norm;
  const auto s = Random(128, seed), m = Random(128, seed + 1);
  for (int k = 0; k < 128; ++k) {
    norm.scale.push_back(0.5F + std::fabs(s[k]));
    norm.shift.push_back(m[k]);
  }
  return norm;
}

// Generic torch semantics: contiguous `src` of shape `shape`, permuted by
// `perm` and made contiguous.
template<std::size_t R>
std::vector<float> PermuteContiguous(const std::vector<float>& src, std::array<int, R> shape,
                                     std::array<int, R> perm) {
  std::array<std::size_t, R> stride{};
  stride[R - 1] = 1;
  for (int d = static_cast<int>(R) - 2; d >= 0; --d)
    stride[d] = stride[d + 1] * static_cast<std::size_t>(shape[d + 1]);
  std::array<int, R> out_shape{};
  for (std::size_t k = 0; k < R; ++k)
    out_shape[k] = shape[perm[k]];
  std::vector<float> out(src.size());
  std::array<int, R> idx{};
  for (std::size_t flat = 0; flat < out.size(); ++flat) {
    std::size_t rem = flat;
    for (int k = static_cast<int>(R) - 1; k >= 0; --k) {
      idx[k] = static_cast<int>(rem % static_cast<std::size_t>(out_shape[k]));
      rem /= static_cast<std::size_t>(out_shape[k]);
    }
    std::size_t offset = 0;
    for (std::size_t k = 0; k < R; ++k)
      offset += static_cast<std::size_t>(idx[k]) * stride[perm[k]];
    out[flat] = src[offset];
  }
  return out;
}

// _encode_reference_image on a channel-major latent z [32, lh, lw]:
//   shift.view(2, 2, 32).permute(2, 0, 1).repeat(1, lh/2, lw/2), same for scale,
//   z = (z - shift) / scale; z.view(1, 32, gh, 4, gw, 4).permute(0, 2, 4, 3, 5, 1)
std::vector<float> ReferenceEncodeTail(const std::vector<float>& z, int lh, int lw,
                                       const LatentNorm& norm) {
  std::vector<float> n(z.size());
  for (int c = 0; c < 32; ++c)
    for (int y = 0; y < lh; ++y)
      for (int x = 0; x < lw; ++x) {
        const int k = ((y % 2) * 2 + (x % 2)) * 32 + c;  // view(2, 2, 32)[y%2, x%2, c]
        const std::size_t i = (static_cast<std::size_t>(c) * lh + y) * lw + x;
        const float centred = z[i] - norm.shift[k];
        n[i] = centred / norm.scale[k];
      }
  return PermuteContiguous<6>(n, {1, 32, lh / 4, 4, lw / 4, 4}, {0, 2, 4, 3, 5, 1});
}

gufo::ext::ImageBuffer Pattern(int width, int height, unsigned seed) {
  gufo::ext::ImageBuffer image{width, height, {}};
  image.rgba.resize(static_cast<std::size_t>(width) * height * 4U);
  std::mt19937 gen(seed);
  for (auto& v : image.rgba)
    v = static_cast<std::uint8_t>(gen() & 0xffU);
  return image;
}

// _reference_position_ids (pipeline_ideogram4_6.py:595-616), written out.
std::vector<Position3> ReferencePositions(const std::vector<ReferenceGrid>& grids, int start) {
  std::vector<Position3> out;
  int next_start = 0;
  for (const auto& g : grids) {
    const int offset = next_start + 1;
    for (int r = 0; r < g.grid_h; ++r)
      for (int c = 0; c < g.grid_w; ++c)
        out.push_back({offset, r + offset, c + offset});
    next_start = offset + std::max(g.grid_h, g.grid_w);
  }
  int lo = out.empty() ? 0 : out[0][0];
  for (const auto& p : out)
    lo = std::min({lo, p[0], p[1], p[2]});
  for (auto& p : out)
    for (auto& v : p)
      v = v - lo + start;
  return out;
}

}  // namespace

// Normalise + 4x4 pack: bit-equal to the generic view/permute and to WP2's
// ReferencePackMap with TiledForReference statistics.
IDEOGRAM46_CASE(vae, edit_reference_pack) {
  const std::array<std::array<int, 2>, 5> grids{{{1, 1}, {2, 3}, {5, 2}, {8, 64}, {32, 32}}};
  for (const auto& [gh, gw] : grids) {
    const int lh = gh * 4, lw = gw * 4;
    const auto z = Random(static_cast<std::size_t>(32) * lh * lw, 100U + gh * 7U + gw);
    const auto norm = RandomNorm(200U + gh);
    const auto want = ReferenceEncodeTail(z, lh, lw, norm);
    const auto got =
        vae_host::NormalizePackReference(vae_host::NchwToNhwc(z, lh, lw, 32), lh, lw, norm);
    CHECK_EQ(got.size(), static_cast<std::size_t>(gh) * gw * 512);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
      mismatches += got[i] != want[i];
    CHECK_EQ(mismatches, std::size_t{0});

    // Same through the G3-checked maps: pack the latent, then normalise each
    // token slot with the 512-wide tiled statistics.
    const auto map = ReferencePackMap(gh, gw);
    const auto packed = Pack(z, map);
    const auto tiled = norm.TiledForReference();
    mismatches = 0;
    for (std::size_t i = 0; i < packed.size(); ++i) {
      const std::size_t j = i % 512;
      const float centred = packed[i] - tiled.shift[j];
      mismatches += got[i] != centred / tiled.scale[j];
    }
    CHECK_EQ(mismatches, std::size_t{0});
  }
  const auto norm = RandomNorm(1U);
  CHECK_THROWS(vae_host::NormalizePackReference(std::vector<float>(32 * 4 * 6), 4, 6, norm));
  CHECK_THROWS(vae_host::NormalizePackReference(std::vector<float>(32 * 16 - 1), 4, 4, norm));
}

// x = p / 127.5 - 1 as torch on the device: p * float(1 / 127.5), then - 1, in
// float32; the 256 values, exact at both ends. (A true division differs in
// 111 of the 256 float32 values and, after the BF16 rounding, at p = 127; the
// reference capture's ref.pixels of case D match the reciprocal form in all
// 3,145,728 values, the division in all but the 7,350 values of 127.)
IDEOGRAM46_CASE(vae, edit_reference_pixels) {
  RgbImage image{256, 1, {}};
  for (int p = 0; p < 256; ++p)
    for (int c = 0; c < 3; ++c)
      image.rgb.push_back(static_cast<std::uint8_t>(p));
  const auto x = vae_host::ReferencePixelsNhwc(image);
  CHECK_EQ(x.size(), std::size_t{768});
  CHECK_EQ(x[0], -1.0F);
  CHECK_EQ(x[255 * 3], 1.0F);
  for (int p = 0; p < 256; ++p) {
    const float inv = 1.0F / 127.5F;
    const float q = static_cast<float>(p) * inv;  // float32 multiply, then subtraction
    CHECK_EQ(x[static_cast<std::size_t>(p) * 3], q - 1.0F);
    // Two float32 roundings (product, difference): within 2 ulp of 1.
    CHECK_NEAR(x[static_cast<std::size_t>(p) * 3], p / 127.5 - 1.0, 2.4e-7);
    if (p > 0)
      CHECK(x[static_cast<std::size_t>(p) * 3] > x[static_cast<std::size_t>(p - 1) * 3]);
  }
  CHECK_THROWS(vae_host::ReferencePixelsNhwc(RgbImage{2, 2, std::vector<std::uint8_t>(11)}));
}

// The [text][refs][image] request layout for 1, 2 and 10 references: each
// accepted by ValidateRequest with edits on, snapped (bicubic only when the size
// changes, bytes kept otherwise), positions as _reference_position_ids,
// indicators text / reference / output image, and n_ref * 512 packed values.
IDEOGRAM46_CASE(vae, edit_layout_1_2_10) {
  using Sizes = std::vector<std::array<int, 2>>;  // (width, height)
  const std::array<Sizes, 3> sets{{
      {{1024, 1024}},
      {{1024, 768}, {500, 700}},
      {{256, 256}, {288, 320}, {300, 300}, {512, 256}, {256, 1536}, {640, 480}, {333, 517},
       {1024, 1024}, {768, 768}, {1000, 600}},
  }};
  const int n_text = 37;
  for (const auto& sizes : sets) {
    gufo::ext::ImageRequest request;
    request.prompt = "edit";
    for (std::size_t i = 0; i < sizes.size(); ++i)
      request.images.push_back(
          Pattern(sizes[i][0], sizes[i][1], 300U + static_cast<unsigned>(i)));
    ValidateRequest(request, true);
    CHECK_THROWS(ValidateRequest(request, false));

    SequenceLayout layout;
    layout.text_tokens = n_text;
    layout.grid_h = 64;
    layout.grid_w = 48;
    int n_ref = 0;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      const auto& image = request.images[i];
      const auto ref = vae_host::PrepareReference(image);
      const auto [sw, sh] = SnapReferenceSize(image.width, image.height);
      CHECK_EQ(ref.image.width, sw);
      CHECK_EQ(ref.image.height, sh);
      CHECK_EQ(ref.grid.grid_w, sw / 32);
      CHECK_EQ(ref.grid.grid_h, sh / 32);
      CHECK_EQ(ref.resized, sw != image.width || sh != image.height);
      if (!ref.resized) {  // convert("RGB"): alpha dropped, bytes unchanged
        std::size_t diff = 0;
        for (std::size_t p = 0; p < static_cast<std::size_t>(sw) * sh; ++p)
          for (int c = 0; c < 3; ++c)
            diff += ref.image.rgb[p * 3 + c] != image.rgba[p * 4 + c];
        CHECK_EQ(diff, std::size_t{0});
      }
      layout.references.push_back(ref.grid);
      n_ref += ref.grid.tokens();
      const auto tokens = vae_host::NormalizePackReference(
          std::vector<float>(static_cast<std::size_t>(sw / 8) * (sh / 8) * 32, 0.5F), sh / 8,
          sw / 8, RandomNorm(9U));
      CHECK_EQ(tokens.size(), static_cast<std::size_t>(ref.grid.tokens()) * 512);
    }
    CHECK_EQ(layout.reference_tokens(), n_ref);
    CHECK(n_ref <= RequestLimits::kMaxReferenceTokens);
    CHECK_EQ(layout.total_tokens(), n_text + n_ref + 64 * 48);

    const auto positions = PositionIds(layout);
    CHECK_EQ(positions.size(), static_cast<std::size_t>(layout.total_tokens()));
    const auto want = ReferencePositions(layout.references, n_text);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(n_ref); ++i)
      mismatches += positions[static_cast<std::size_t>(n_text) + i] != want[i];
    CHECK_EQ(mismatches, std::size_t{0});
    for (int i = 0; i < n_text; ++i)
      mismatches += positions[static_cast<std::size_t>(i)] != Position3{i, i, i};
    CHECK_EQ(mismatches, std::size_t{0});
    // Output image positions start at 65536 on every axis.
    CHECK((positions[static_cast<std::size_t>(n_text + n_ref)] == Position3{65536, 65536, 65536}));

    const auto indicator = Indicators(layout);
    const auto segment = SegmentIds(layout);
    CHECK_EQ(indicator.size(), positions.size());
    CHECK_EQ(segment.size(), positions.size());
    for (std::size_t i = 0; i < indicator.size(); ++i) {
      const int want_ind = i < static_cast<std::size_t>(n_text) ? kTextIndicator
                           : i < static_cast<std::size_t>(n_text + n_ref) ? kReferenceIndicator
                                                                          : kOutputImageIndicator;
      mismatches += indicator[i] != want_ind;
      mismatches += segment[i] != 1;
    }
    CHECK_EQ(mismatches, std::size_t{0});
  }
  // Eleven references are refused before any device work.
  gufo::ext::ImageRequest eleven;
  eleven.prompt = "edit";
  for (int i = 0; i < 11; ++i)
    eleven.images.push_back(Pattern(256, 256, 1U));
  CHECK_THROWS(ValidateRequest(eleven, true));
}
