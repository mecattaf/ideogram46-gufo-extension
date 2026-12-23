// G3: position ids, segment and indicator arrays, pack/unpack index maps,
// reference statistic tiling and the MRoPE tables against the official code
// on the CPU (tools/reference/host_twin.py). 0 integer mismatches; cos/sin
// max abs diff <= 2.4e-7.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "ideogram46/host/latent_norm.hpp"
#include "ideogram46/host/packing.hpp"
#include "ideogram46/host/positions.hpp"
#include "ideogram46/host/rope_internal.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tests/harness/check.hpp"
#include "tests/host/host_fixtures.hpp"

namespace {
using namespace gufo::models::ideogram46;
using namespace ideogram46_test;

SequenceLayout LayoutOf(const gufo::json::Value& c) {
  SequenceLayout layout;
  layout.text_tokens = Int(*c.find("n_text"));
  for (const auto& g : c.find("reference_grids")->items())
    layout.references.push_back({Int(g.items()[0]), Int(g.items()[1])});
  layout.grid_h = Int(*c.find("height")) / 16;
  layout.grid_w = Int(*c.find("width")) / 16;
  return layout;
}

NpyArray Npy(const std::string& file) { return ReadNpy(HostFixtureDir() / file); }

long long CountIntMismatches(const std::vector<std::int32_t>& got, const NpyArray& want) {
  if (want.is_float || static_cast<std::size_t>(want.numel()) != got.size())
    return static_cast<long long>(std::max<std::size_t>(got.size(), 1));
  long long bad = 0;
  for (std::size_t i = 0; i < got.size(); ++i)
    bad += got[i] != want.i32[i];
  return bad;
}

}  // namespace

IDEOGRAM46_CASE(host, g3_positions) {
  const auto fixture = LoadFixture("g3_positions.json");
  long long mismatches = 0, compared = 0;
  for (const auto& c : fixture.find("layouts")->items()) {
    const auto name = c.member_str("name");
    const auto layout = LayoutOf(c);
    CHECK_EQ(layout.total_tokens(), Int(*c.find("total")));
    CHECK_EQ(layout.cond_tokens(), Int(*c.find("cond_len")));
    const auto pos = PositionIds(layout);
    std::vector<std::int32_t> flat;
    for (const auto& p : pos)
      flat.insert(flat.end(), p.begin(), p.end());
    const auto bad_pos = CountIntMismatches(flat, Npy("g3/" + name + ".positions.npy"));
    const auto bad_seg = CountIntMismatches(SegmentIds(layout), Npy("g3/" + name + ".segments.npy"));
    const auto bad_ind = CountIntMismatches(Indicators(layout), Npy("g3/" + name + ".indicators.npy"));
    CHECK_EQ(Sha256Of(std::span<const std::int32_t>(flat)), c.member_str("positions_sha256"));
    compared += static_cast<long long>(flat.size()) + 2LL * layout.total_tokens();
    if (bad_pos + bad_seg + bad_ind)
      std::printf("%s: %lld position, %lld segment, %lld indicator mismatches\n", name.c_str(),
                  bad_pos, bad_seg, bad_ind);
    mismatches += bad_pos + bad_seg + bad_ind;
  }
  std::printf("G3 positions: %lld integers compared, %lld mismatches\n", compared, mismatches);
  CHECK_EQ(mismatches, 0);
}

IDEOGRAM46_CASE(host, g3_pack_maps) {
  const auto fixture = LoadFixture("g3_positions.json");
  long long mismatches = 0;
  int maps = 0;
  const auto check = [&](const gufo::json::Value& c, const std::vector<std::int32_t>& got) {
    ++maps;
    const bool hash_ok = Sha256Of(std::span<const std::int32_t>(got)) == c.member_str("sha256");
    if (!hash_ok) {
      ++mismatches;
      std::printf("%s: index map differs\n", c.member_str("name").c_str());
    }
    if (const auto* file = c.find("file"))
      mismatches += CountIntMismatches(got, Npy(file->str()));
    // Pack then unpack is the identity on the latent.
    std::vector<float> latent(got.size());
    for (std::size_t i = 0; i < latent.size(); ++i)
      latent[i] = static_cast<float>(i);
    const auto packed = Pack(latent, got);
    CHECK(Unpack(packed, got, latent.size()) == latent);
  };
  for (const auto& c : fixture.find("output_pack_maps")->items())
    check(c, OutputPackMap(Int(*c.find("grid_h")), Int(*c.find("grid_w"))));
  for (const auto& c : fixture.find("reference_pack_maps")->items())
    check(c, ReferencePackMap(Int(*c.find("grid_h")), Int(*c.find("grid_w"))));
  std::printf("G3 pack maps: %d maps, %lld mismatches\n", maps, mismatches);
  CHECK_EQ(mismatches, 0);
  CHECK_THROWS(OutputPackMap(0, 4));
  CHECK_THROWS(ReferencePackMap(4, -1));
}

IDEOGRAM46_CASE(host, g3_latent_norm_tiling) {
  const auto fixture = LoadFixture("g3_positions.json");
  const auto& index = fixture.find("reference_stat_index")->items();
  CHECK_EQ(index.size(), 512U);
  std::vector<float> mean(128), var(128);
  for (int i = 0; i < 128; ++i) {
    mean[static_cast<std::size_t>(i)] = static_cast<float>(i) * 0.25F - 7.0F;
    var[static_cast<std::size_t>(i)] = static_cast<float>(i) + 0.5F;
  }
  const auto norm = LatentNorm::FromRunningStats(mean, var);
  CHECK_NEAR(norm.scale[3], std::sqrt(3.5F + 1e-4F), 0);
  const auto tiled = norm.TiledForReference();
  CHECK_EQ(tiled.shift.size(), 512U);
  int bad = 0;
  for (std::size_t j = 0; j < 512; ++j) {
    const auto k = static_cast<std::size_t>(Int(index[j]));
    bad += tiled.shift[j] != norm.shift[k] || tiled.scale[j] != norm.scale[k];
  }
  std::printf("G3 latent statistics tiling: %d mismatched slots of 512\n", bad);
  CHECK_EQ(bad, 0);
  std::vector<float> short_stats(127);
  CHECK_THROWS(LatentNorm::FromRunningStats(short_stats, short_stats));
}

IDEOGRAM46_CASE(host, g3_rope_tables) {
  const auto fixture = LoadFixture("g3_positions.json");
  // inv_freq: bit-equal to torch, and within one ulp of the correctly rounded
  // 1 / 5e6 ** (i / 128).
  const auto inv = DitRopeInvFreq();
  const auto& bits = fixture.find("inv_freq_f32_bits")->items();
  CHECK_EQ(inv.size(), bits.size());
  int inv_bad = 0;
  for (std::size_t i = 0; i < inv.size(); ++i) {
    inv_bad += Bits(inv[i]) != Bits(F32FromBits(bits[i].str()));
    const auto cr = static_cast<float>(1.0 / std::pow(5e6, static_cast<double>(i) / 128.0));
    const auto ulps = std::abs(static_cast<long long>(Bits(inv[i])) - static_cast<long long>(Bits(cr)));
    CHECK(ulps <= 1);
  }
  CHECK_EQ(inv_bad, 0);
  double max_diff = 0;
  long long compared = 0, exact = 0;
  int full_hash_equal = 0, layouts = 0;
  for (const auto& c : fixture.find("layouts")->items()) {
    const auto name = c.member_str("name");
    const auto tables = DitRopeTables(PositionIds(LayoutOf(c)));
    ++layouts;
    full_hash_equal += Sha256Of(std::span<const float>(tables.cos)) == c.member_str("rope_cos_sha256") &&
                       Sha256Of(std::span<const float>(tables.sin)) == c.member_str("rope_sin_sha256");
    const auto rows = Npy("g3/" + name + ".rope_rows.npy");
    const auto want_cos = Npy("g3/" + name + ".rope_cos.npy");
    const auto want_sin = Npy("g3/" + name + ".rope_sin.npy");
    CHECK_EQ(want_cos.numel(), rows.numel() * 256);
    for (std::int64_t r = 0; r < rows.numel(); ++r) {
      const auto row = static_cast<std::size_t>(rows.i32[static_cast<std::size_t>(r)]);
      for (std::size_t d = 0; d < 256; ++d) {
        const float gc = tables.cos[row * 256 + d], gs = tables.sin[row * 256 + d];
        const float wc = want_cos.f32[static_cast<std::size_t>(r) * 256 + d];
        const float ws = want_sin.f32[static_cast<std::size_t>(r) * 256 + d];
        max_diff = std::max({max_diff, std::fabs(double(gc) - wc), std::fabs(double(gs) - ws)});
        exact += (Bits(gc) == Bits(wc)) + (Bits(gs) == Bits(ws));
        compared += 2;
      }
    }
  }
  std::printf("G3 MRoPE: inv_freq bit-equal; %lld sampled cos/sin values, %lld bit-exact, max abs "
              "diff %.3g; full tables bit-equal for %d of %d layouts\n",
              compared, exact, max_diff, full_hash_equal, layouts);
  CHECK(max_diff <= 2.4e-7);
}

IDEOGRAM46_CASE(host, rope_full) {
  // Optional: the complete torch tables written by host_twin.py --full (not
  // committed; tens of MB). Skips unless IDEOGRAM46_HOST_TWIN_FULL is set.
  const auto dir = Context::Env("IDEOGRAM46_HOST_TWIN_FULL");
  if (dir.empty())
    Skip("IDEOGRAM46_HOST_TWIN_FULL is not set");
  const auto fixture = LoadFixture("g3_positions.json");
  double max_diff = 0;
  long long compared = 0, exact = 0;
  for (const auto& c : fixture.find("layouts")->items()) {
    const auto name = c.member_str("name");
    const auto tables = DitRopeTables(PositionIds(LayoutOf(c)));
    const auto want_cos = ReadNpy(std::filesystem::path(dir) / (name + ".rope_cos.npy"));
    const auto want_sin = ReadNpy(std::filesystem::path(dir) / (name + ".rope_sin.npy"));
    CHECK_EQ(static_cast<std::size_t>(want_cos.numel()), tables.cos.size());
    for (std::size_t i = 0; i < tables.cos.size(); ++i) {
      max_diff = std::max({max_diff, std::fabs(double(tables.cos[i]) - want_cos.f32[i]),
                           std::fabs(double(tables.sin[i]) - want_sin.f32[i])});
      exact += (Bits(tables.cos[i]) == Bits(want_cos.f32[i])) +
               (Bits(tables.sin[i]) == Bits(want_sin.f32[i]));
      compared += 2;
    }
  }
  std::printf("G3 MRoPE full tables: %lld values, %lld bit-exact, max abs diff %.3g\n", compared,
              exact, max_diff);
  CHECK(max_diff <= 2.4e-7);
}
