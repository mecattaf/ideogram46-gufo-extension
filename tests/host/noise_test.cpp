// G4 (informative): TorchRandn against torch.randn on the CPU generator,
// seeds 0, 42, 46 at (1, 1024, 128) and (1, 4096, 128), plus the tail path
// (count % 16 != 0) and the small-count path; bit-equal (sha256 of the
// float32 bytes).
#include <cstdio>
#include <string>

#include "ideogram46/host/noise.hpp"
#include "tests/harness/check.hpp"
#include "tests/host/host_fixtures.hpp"

namespace {
using namespace gufo::models::ideogram46;
using namespace ideogram46_test;
}  // namespace

IDEOGRAM46_CASE(host, g4_noise) {
  const auto fixture = LoadFixture("g4_noise.json");
  int cases = 0, equal = 0;
  for (const auto& c : fixture.find("cases")->items()) {
    std::size_t count = 1;
    std::string shape;
    for (const auto& d : c.find("shape")->items()) {
      count *= static_cast<std::size_t>(Int(d));
      shape += (shape.empty() ? "" : "x") + std::to_string(Int(d));
    }
    const auto seed = static_cast<std::uint64_t>(c.find("seed")->as_double());
    const auto noise = TorchRandn(count, seed);
    ++cases;
    if (Sha256Of(std::span<const float>(noise)) == c.member_str("sha256")) {
      ++equal;
      continue;
    }
    int head_bad = 0, tail_bad = 0;
    const auto& head = c.find("head_bits")->items();
    const auto& tail = c.find("tail_bits")->items();
    for (std::size_t i = 0; i < head.size(); ++i)
      head_bad += Bits(noise[i]) != Bits(F32FromBits(head[i].str()));
    for (std::size_t i = 0; i < tail.size(); ++i)
      tail_bad += Bits(noise[count - tail.size() + i]) != Bits(F32FromBits(tail[i].str()));
    std::printf("seed %llu shape %s: differs (first 16: %d bad, last 16: %d bad)\n",
                static_cast<unsigned long long>(seed), shape.c_str(), head_bad, tail_bad);
  }
  std::printf("G4: %d of %d cases bit-equal to torch.randn (CPU generator, capability %s)\n",
              equal, cases, fixture.member_str("cpu_capability").c_str());
  CHECK_EQ(equal, cases);
}
