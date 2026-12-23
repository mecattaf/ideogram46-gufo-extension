// VAE host-side cases (owner WP5), CPU only: the unpack order against a
// generic implementation of the reference's view/permute, denormalisation,
// uint8 output rounding and the G9 image comparison.
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "ideogram46/hip/vae/vae_host.hpp"
#include "tests/harness/check.hpp"

namespace {
using namespace gufo::models::ideogram46;

LatentNorm Identity() {
  LatentNorm n;
  n.shift.assign(128, 0.0F);
  n.scale.assign(128, 1.0F);
  return n;
}

std::vector<float> Random(std::size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<float> v(n);
  for (auto& x : v)
    x = dist(gen);
  return v;
}

// Generic torch semantics: src of shape `shape` (contiguous), permuted by
// `perm`, made contiguous. Returns the permuted tensor's flat values.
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

}  // namespace

// z.view(B, gh, gw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).view(B, 32, 2gh, 2gw)
IDEOGRAM46_CASE(vae, unpack_order) {
  const std::array<std::array<int, 2>, 4> grids{{{1, 1}, {3, 5}, {8, 4}, {58, 104}}};
  for (const auto& [gh, gw] : grids) {
    const auto packed = Random(static_cast<std::size_t>(gh) * gw * 128, 7U + gh);
    const auto expected = PermuteContiguous<6>(packed, {1, gh, gw, 2, 2, 32}, {0, 5, 1, 3, 2, 4});
    const auto nhwc = vae_host::DenormUnpackNhwc(packed, gh, gw, Identity());
    const auto nchw = vae_host::NhwcToNchw(nhwc, 2 * gh, 2 * gw, 32);
    CHECK_EQ(nchw.size(), expected.size());
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < nchw.size(); ++i)
      mismatches += nchw[i] != expected[i];
    CHECK_EQ(mismatches, std::size_t{0});
  }
  CHECK_THROWS(vae_host::DenormUnpackNhwc(std::vector<float>(127), 1, 1, Identity()));
  CHECK_THROWS(vae_host::DenormUnpackNhwc(std::vector<float>(128), 0, 1, Identity()));
}

// z * scale[k] + shift[k] with k = (pr * 2 + pc) * 32 + c of the token.
IDEOGRAM46_CASE(vae, denorm_unpack) {
  const int gh = 3, gw = 2;
  const auto packed = Random(static_cast<std::size_t>(gh) * gw * 128, 11U);
  LatentNorm norm;
  const auto s = Random(128, 12U), m = Random(128, 13U);
  for (int k = 0; k < 128; ++k) {
    norm.scale.push_back(1.5F + std::fabs(s[k]));
    norm.shift.push_back(m[k]);
  }
  const auto nhwc = vae_host::DenormUnpackNhwc(packed, gh, gw, norm);
  for (int i = 0; i < gh; ++i)
    for (int j = 0; j < gw; ++j)
      for (int pr = 0; pr < 2; ++pr)
        for (int pc = 0; pc < 2; ++pc)
          for (int c = 0; c < 32; ++c) {
            const int k = (pr * 2 + pc) * 32 + c;
            const double v = packed[(static_cast<std::size_t>(i) * gw + j) * 128 + k];
            const double want = v * norm.scale[k] + norm.shift[k];
            const float got =
                nhwc[(static_cast<std::size_t>(2 * i + pr) * (2 * gw) + 2 * j + pc) * 32 + c];
            CHECK_NEAR(got, want, 4e-7 * (std::fabs(v * norm.scale[k]) + std::fabs(norm.shift[k])));
          }
}

// clamp(-1, 1), round((x + 1) * 127.5) with ties to even, alpha 255.
IDEOGRAM46_CASE(vae, rgba_rounding) {
  const std::vector<float> rgb{-2.0F, -1.0F, 0.0F, 1.0F, 2.0F, 0.5F, -0.5F, 0.25F, -0.99609375F};
  const std::vector<int> want{0, 0, 128, 255, 255, 191, 64, 159, 0};
  const auto img = vae_host::ToRgba8(rgb, 3, 1);
  CHECK_EQ(img.width, 3);
  CHECK_EQ(img.height, 1);
  for (std::size_t i = 0; i < rgb.size(); ++i)
    CHECK_EQ(static_cast<int>(img.rgba[(i / 3) * 4 + i % 3]), want[i]);
  for (int p = 0; p < 3; ++p)
    CHECK_EQ(static_cast<int>(img.rgba[p * 4 + 3]), 255);
  // -0.99609375 = -1 + 2^-8: (2^-8) * 127.5 = 0.498 -> 0.
  std::vector<float> bad(3, 0.0F);
  bad[1] = std::numeric_limits<float>::quiet_NaN();
  CHECK_THROWS(vae_host::ToRgba8(bad, 1, 1));
  bad[1] = std::numeric_limits<float>::infinity();
  CHECK_THROWS(vae_host::ToRgba8(bad, 1, 1));
  CHECK_THROWS(vae_host::ToRgba8(rgb, 2, 1));
}

IDEOGRAM46_CASE(vae, compare_rgb) {
  gufo::ext::ImageBuffer a{2, 1, {10, 20, 30, 255, 40, 50, 60, 255}};
  auto b = a;
  auto same = vae_host::CompareRgb(a, b);
  CHECK(std::isinf(same.psnr_db));
  CHECK_EQ(same.max_abs, 0);
  CHECK_EQ(same.values, std::size_t{6});
  b.rgba[0] = 13;  // +3
  b.rgba[6] = 59;  // -1
  b.rgba[3] = 0;   // alpha ignored
  const auto d = vae_host::CompareRgb(a, b);
  CHECK_EQ(d.max_abs, 3);
  CHECK_EQ(d.differing, std::size_t{2});
  CHECK_NEAR(d.mean_abs, 4.0 / 6.0, 1e-12);
  CHECK_NEAR(d.psnr_db, 10.0 * std::log10(255.0 * 255.0 / (10.0 / 6.0)), 1e-9);
  gufo::ext::ImageBuffer c{1, 2, a.rgba};
  CHECK_THROWS(vae_host::CompareRgb(a, c));
  const auto t = vae_host::CompareTensors(std::vector<float>{1, 2, 3}, std::vector<float>{1, 2, 4});
  CHECK_NEAR(t.rel_l2, 1.0 / std::sqrt(21.0), 1e-12);
  CHECK_NEAR(t.max_abs, 1.0, 0);
}

IDEOGRAM46_CASE(vae, nchw_roundtrip) {
  const auto v = Random(5 * 7 * 3, 3U);
  const auto nchw = vae_host::NhwcToNchw(v, 5, 7, 3);
  CHECK_EQ(nchw[1], v[3]);  // channel 0 of pixel 1
  CHECK_EQ(nchw[35], v[1]);  // channel 1 of pixel 0
  const auto back = vae_host::NchwToNhwc(nchw, 5, 7, 3);
  CHECK(back == v);
}
