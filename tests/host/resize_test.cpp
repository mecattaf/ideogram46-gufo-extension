// Pillow-compatible bicubic resize against PIL.Image.resize(BICUBIC)
// (Pillow 12.3.0) on a synthetic picture, and _snap_reference_size. 0
// mismatched bytes.
#include <cstdio>
#include <string>

#include "ideogram46/host/request.hpp"
#include "ideogram46/host/resize.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tests/harness/check.hpp"
#include "tests/host/host_fixtures.hpp"

namespace {
using namespace gufo::models::ideogram46;
using namespace ideogram46_test;

// Same picture as synthetic_rgb() in tools/reference/host_twin.py.
RgbImage Synthetic(int width, int height) {
  RgbImage img{width, height, std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height * 3)};
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c) {
        const auto ux = static_cast<std::uint32_t>(x), uy = static_cast<std::uint32_t>(y);
        std::uint32_t h = (ux * 73856093U) ^ (uy * 19349663U) ^
                          static_cast<std::uint32_t>(83492791U * static_cast<std::uint32_t>(c + 1));
        h ^= h >> 13U;
        h *= 0x5bd1e995U;
        h ^= h >> 15U;
        const std::uint32_t noise = h & 255U;
        const std::uint32_t grad =
            (ux * static_cast<std::uint32_t>(c + 1) * 3U + uy * static_cast<std::uint32_t>(3 - c) * 2U) & 255U;
        const std::uint32_t block = ((ux / 7U) + (uy / 5U)) % 2U * 255U;
        const int sel = (x + y + c) % 3;
        const std::uint32_t v = sel == 0 ? noise : (sel == 1 ? grad : block);
        img.rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c] = static_cast<std::uint8_t>(v);
      }
  return img;
}

}  // namespace

IDEOGRAM46_CASE(host, resize_bicubic) {
  const auto fixture = LoadFixture("resize_bicubic.json");
  int cases = 0, equal = 0;
  for (const auto& c : fixture.find("cases")->items()) {
    const int sw = Int(c.find("src")->items()[0]), sh = Int(c.find("src")->items()[1]);
    const int dw = Int(c.find("dst")->items()[0]), dh = Int(c.find("dst")->items()[1]);
    const auto src = Synthetic(sw, sh);
    CHECK_EQ(Sha256Of(std::span<const std::uint8_t>(src.rgb)), c.member_str("src_sha256"));
    const auto out = ResizeBicubic(src, dw, dh);
    CHECK_EQ(out.width, dw);
    CHECK_EQ(out.height, dh);
    ++cases;
    if (Sha256Of(std::span<const std::uint8_t>(out.rgb)) == c.member_str("sha256")) {
      ++equal;
      continue;
    }
    long long bad = 0;
    int max_diff = 0;
    if (const auto* file = c.find("file")) {
      const auto want = ReadNpy(HostFixtureDir() / file->str());
      for (std::size_t i = 0; i < out.rgb.size(); ++i) {
        const int d = std::abs(static_cast<int>(out.rgb[i]) - want.i32[i]);
        bad += d != 0;
        max_diff = std::max(max_diff, d);
      }
    }
    std::printf("%dx%d -> %dx%d differs (%lld bytes, max %d levels where stored)\n", sw, sh, dw,
                dh, bad, max_diff);
  }
  std::printf("resize: %d of %d cases byte-equal to Pillow\n", equal, cases);
  CHECK_EQ(equal, cases);
  CHECK_THROWS(ResizeBicubic(RgbImage{2, 2, std::vector<std::uint8_t>(11)}, 4, 4));
  CHECK_THROWS(ResizeBicubic(Synthetic(4, 4), 0, 4));
}

IDEOGRAM46_CASE(host, snap_reference_size) {
  const auto fixture = LoadFixture("resize_bicubic.json");
  int bad = 0, n = 0;
  for (const auto& s : fixture.find("snap")->items()) {
    const int w = Int(s.find("size")->items()[0]), h = Int(s.find("size")->items()[1]);
    const auto [sw, sh] = SnapReferenceSize(w, h);
    ++n;
    if (sw != Int(s.find("snapped")->items()[0]) || sh != Int(s.find("snapped")->items()[1])) {
      ++bad;
      std::printf("snap %dx%d -> %dx%d, reference %dx%d\n", w, h, sw, sh,
                  Int(s.find("snapped")->items()[0]), Int(s.find("snapped")->items()[1]));
    }
  }
  std::printf("snap: %d sizes, %d mismatches\n", n, bad);
  CHECK_EQ(bad, 0);
  CHECK_THROWS(SnapReferenceSize(0, 10));
}
