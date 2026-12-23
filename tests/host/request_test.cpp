// Host CPU cases (owner WP2). Scaffold cases: the request envelope, the
// TorchRandn port and the .npy writer/reader round trip. WP2 adds G1-G4 in
// further files listed in src/ideogram46/host/sources.cmake.
#include <cmath>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/host/noise.hpp"
#include "ideogram46/host/request.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tests/harness/check.hpp"

namespace {
using namespace gufo::models::ideogram46;
}

IDEOGRAM46_CASE(host, request_envelope) {
  gufo::ext::ImageRequest r;
  r.prompt = "a cat";
  r.width = 1024;
  r.height = 1024;
  ValidateRequest(r, false);
  r.width = 1000;
  CHECK_THROWS(ValidateRequest(r, false));
  r.width = 2048;
  r.height = 2080;
  CHECK_THROWS(ValidateRequest(r, false));
  r.height = 2048;
  ValidateRequest(r, false);
  r.negative_prompt = "blurry";
  CHECK_THROWS(ValidateRequest(r, false));
  r.negative_prompt.clear();
  r.images.push_back({});
  CHECK_THROWS(ValidateRequest(r, false));
  r.images.clear();
  CHECK_EQ(ResolveSteps(0), 12);
  CHECK_EQ(ResolveSteps(30), 30);
  CHECK_THROWS(ResolveSteps(1));
  CHECK_THROWS(ResolveSteps(101));
}

IDEOGRAM46_CASE(host, torch_randn) {
  // Smoke only: determinism, tail path and moments. Bit equality with
  // torch.randn is gate G4 (WP2, against reference noise dumps).
  CHECK(TorchRandn(1000, 7) == TorchRandn(1000, 7));
  CHECK(TorchRandn(1000, 7) != TorchRandn(1000, 8));
  for (float v : TorchRandn(17, 3))
    CHECK(std::isfinite(v));
  const auto big = TorchRandn(1 << 16, 42);
  double mean = 0, var = 0;
  for (float v : big)
    mean += v;
  mean /= big.size();
  for (float v : big)
    var += (v - mean) * (v - mean);
  var /= big.size();
  CHECK(std::abs(mean) < 0.02);
  CHECK(std::abs(var - 1.0) < 0.03);
}

IDEOGRAM46_CASE(host, npy_roundtrip) {
  std::random_device rd;
  const auto dir = std::filesystem::temp_directory_path() /
                   ("ideogram46-npy-" + std::to_string(rd()) + std::to_string(rd()));
  {
    StageDump dump(dir);
    const std::vector<float> f{1.5F, -2.0F, 3.25F, 0.0F, 7.0F, -1e-3F};
    const std::vector<std::int32_t> i{1, -1, 65536};
    dump.WriteF32("dit.v.first", f, {2, 3});
    dump.WriteI32("pos.ids", i, {3});
    dump.Note("case", "unit");
  }
  const DumpCase c(dir);
  const auto f = c.Read("dit.v.first");
  CHECK(f.is_float);
  CHECK_EQ(f.shape.size(), 2U);
  CHECK_EQ(f.shape[1], 3);
  CHECK_NEAR(f.f32[2], 3.25, 0);
  const auto i = c.Read("pos.ids");
  CHECK(!i.is_float);
  CHECK_EQ(i.i32[2], 65536);
  CHECK_EQ(c.NoteOr("case", ""), std::string("unit"));
  CHECK(!c.Has("absent"));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

namespace {

gufo::ext::ImageBuffer Rgba(int width, int height) {
  gufo::ext::ImageBuffer image;
  image.width = width;
  image.height = height;
  image.rgba.assign(static_cast<std::size_t>(width) * height * 4, 128);
  return image;
}

gufo::ext::ImageRequest Valid() {
  gufo::ext::ImageRequest r;
  r.prompt = "a lighthouse at dusk";
  r.width = 1024;
  r.height = 1024;
  return r;
}

}  // namespace

IDEOGRAM46_CASE(host, reject_then_valid) {
  // Validation keeps no state: a rejected request leaves the next valid
  // request unaffected, and each rejection is std::invalid_argument (400).
  const auto expect_400 = [](const gufo::ext::ImageRequest& r) {
    bool invalid = false;
    try {
      ValidateRequest(r, true);
    } catch (const std::invalid_argument&) {
      invalid = true;
    }
    CHECK(invalid);
  };
  auto r = Valid();
  r.width = 2048;
  r.height = 256;  // 8:1, beyond the model's 6:1
  expect_400(r);
  ValidateRequest(Valid(), true);
  r = Valid();
  r.width = 1536;
  r.height = 256;  // exactly 6:1
  ValidateRequest(r, true);
  r = Valid();
  r.prompt = std::string("caf\xc3", 4);  // truncated UTF-8
  expect_400(r);
  ValidateRequest(Valid(), true);
  r = Valid();
  r.prompt.clear();
  expect_400(r);
  r = Valid();
  r.guidance_scale = 4.0F;
  expect_400(r);
  r.guidance_scale = 1.0F;
  ValidateRequest(r, true);
  r = Valid();
  r.steps = 1;
  expect_400(r);
  r = Valid();
  r.background = gufo::ext::ImageBackground::kTransparent;
  expect_400(r);
  r = Valid();
  r.init_image = Rgba(64, 64);
  expect_400(r);
  r = Valid();
  r.strength = 0.5;
  expect_400(r);
  // References (edits): malformed, too small after snapping, too many,
  // too many tokens; then valid ones.
  r = Valid();
  r.images.push_back(Rgba(512, 512));
  r.images.back().rgba.pop_back();
  expect_400(r);
  r = Valid();
  r.images.push_back(Rgba(200, 512));  // snaps to 192x512: side below 256
  expect_400(r);
  r = Valid();
  r.images.push_back(Rgba(300, 2000));  // snaps to 288x1984: 6.9:1
  expect_400(r);
  r = Valid();
  for (int i = 0; i < 11; ++i)
    r.images.push_back(Rgba(256, 256));
  expect_400(r);
  r = Valid();
  for (int i = 0; i < 6; ++i)
    r.images.push_back(Rgba(2048, 2048));  // 6 x 4096 tokens > 20480
  expect_400(r);
  // The 0.1.0 reference envelope (WP10): references and output together at
  // most 16,384 image tokens, each snapped reference at most 2048 per side and
  // 2048x2048 pixels. The model would accept the next two requests.
  r = Valid();
  for (int i = 0; i < 5; ++i)
    r.images.push_back(Rgba(2048, 2048));  // exactly 20480 reference tokens
  expect_400(r);
  r = Valid();
  r.images.push_back(Rgba(5000, 4000));  // snaps to 4576x3648 (<= 4096^2)
  expect_400(r);
  r = Valid();
  r.images.push_back(Rgba(2080, 1024));  // snaps to 2080x1024: side above 2048
  expect_400(r);
  r = Valid();
  r.width = r.height = 2048;  // 16384 output tokens leave no room for a reference
  r.images.push_back(Rgba(256, 256));
  expect_400(r);
  r = Valid();
  for (int i = 0; i < 3; ++i)
    r.images.push_back(Rgba(2048, 2048));  // 12288 + 4096 output tokens = 16384
  ValidateRequest(r, true);
  CHECK_THROWS(ValidateRequest(r, false));  // edits disabled
  r = Valid();
  r.images.push_back(Rgba(2048, 1536));
  r.images.push_back(Rgba(700, 500));  // snaps to 672x480
  ValidateRequest(r, true);
  ValidateRequest(Valid(), true);
  ValidateRequest(Valid(), false);
}
