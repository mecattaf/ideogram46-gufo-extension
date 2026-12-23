// G2: the V4_6_TURBO_12 schedule against the official scheduler on the CPU
// (torch 2.13 float32), 7 (width, height, steps) cases; max abs diff
// <= 1.2e-7 and TensorFold's fixture to 7 significant digits. Also the
// float64 Ndtri against torch.special.ndtri.
#include <cmath>
#include <cstdio>
#include <limits>

#include "ideogram46/host/schedule.hpp"
#include "tests/harness/check.hpp"
#include "tests/host/host_fixtures.hpp"

namespace {
using namespace gufo::models::ideogram46;
using namespace ideogram46_test;
}  // namespace

IDEOGRAM46_CASE(host, g2_schedule) {
  const auto fixture = LoadFixture("g2_schedule.json");
  double max_diff = 0;
  int exact = 0, values = 0;
  for (const auto& c : fixture.find("cases")->items()) {
    const int w = Int(*c.find("width")), h = Int(*c.find("height")), n = Int(*c.find("steps"));
    const auto bounds = ScheduleBoundaries(w, h, n);
    const auto& bits = c.find("boundaries_f32_bits")->items();
    CHECK_EQ(bounds.size(), bits.size());
    for (std::size_t i = 0; i < bounds.size(); ++i) {
      const float want = F32FromBits(bits[i].str());
      ++values;
      if (Bits(static_cast<float>(bounds[i])) == Bits(want))
        ++exact;
      max_diff = std::max(max_diff, std::fabs(bounds[i] - static_cast<double>(want)));
    }
    const auto pairs = Schedule(w, h, n);
    const auto& want_pairs = c.find("pairs")->items();
    CHECK_EQ(pairs.size(), want_pairs.size());
    for (std::size_t k = 0; k < pairs.size(); ++k) {
      const double t = want_pairs[k].items()[0].as_double();
      const double s = want_pairs[k].items()[1].as_double();
      max_diff = std::max(max_diff, std::fabs(pairs[k].t - t));
      max_diff = std::max(max_diff, std::fabs(pairs[k].s - s));
    }
  }
  std::printf("G2: %d boundary values, %d bit-exact, max abs diff over boundaries and (t, s) "
              "pairs %.3g\n", values, exact, max_diff);
  CHECK(max_diff <= 1.2e-7);
  // TensorFold's fixture: 1024x1024, 12 steps.
  const auto pairs = Schedule(1024, 1024, 12);
  const auto& tf = *fixture.find("tensorfold");
  const auto near7 = [](double got, double want) {
    return std::fabs(got - want) <= 1e-7 * std::fabs(want);
  };
  const auto& p0 = tf.find("pair0")->items();
  const auto& p11 = tf.find("pair11")->items();
  CHECK(near7(pairs[0].t, p0[0].as_double()));
  CHECK(near7(pairs[0].s, p0[1].as_double()));
  CHECK(near7(pairs[11].t, p11[0].as_double()));
  CHECK(near7(pairs[11].s, p11[1].as_double()));
  CHECK_THROWS(Schedule(1024, 1024, 0));
  CHECK_THROWS(Schedule(0, 1024, 12));
}

IDEOGRAM46_CASE(host, ndtri) {
  const auto fixture = LoadFixture("g2_schedule.json");
  double max_rel = 0;
  for (const auto& e : fixture.find("ndtri")->items()) {
    const double p = e.find("p")->as_double();
    const double want = e.find("x")->as_double();
    const double got = Ndtri(p);
    const double rel = want == 0 ? std::fabs(got) : std::fabs(got - want) / std::fabs(want);
    max_rel = std::max(max_rel, rel);
  }
  std::printf("Ndtri: max relative diff vs torch.special.ndtri %.3g\n", max_rel);
  CHECK(max_rel <= 1e-13);
  CHECK(Ndtri(0.0) == -std::numeric_limits<double>::infinity());
  CHECK(Ndtri(1.0) == std::numeric_limits<double>::infinity());
  CHECK(std::isnan(Ndtri(-0.1)));
  CHECK(std::isnan(Ndtri(1.5)));
  CHECK(std::isnan(Ndtri(std::numeric_limits<double>::quiet_NaN())));
  CHECK_EQ(Ndtri(0.5), 0.0);
}
