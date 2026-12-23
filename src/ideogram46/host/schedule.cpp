// Logit-normal Euler schedule of preset V4_6_TURBO_12 (owner WP2).
//
// Translates scheduler.py (LogitNormalSchedule, get_schedule_for_resolution,
// make_step_intervals) and the step loop of Ideogram4_6Pipeline.__call__ of
// ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d
// (Apache-2.0). Reproduced exactly, operation by operation:
//   - the step grid is torch.linspace(0, 1, steps + 1) in float32 on the CPU;
//     torch 2.13 evaluates it as fma(step, i, start) for the first half and
//     fma(-step, steps - i, end) for the second (measured, G2);
//   - each grid value is widened to float64, mapped through
//     clamp(1 - expit(mean + std * ndtri(u)), t_min, t_max), and rounded back
//     to float32 (the reference schedule returns float32).
// The values returned here are those float32 numbers widened to double, which
// is exactly what the reference loop holds in `t_val` and `s_val`; the update
// delta `s - t` is then a double difference as in the reference.
// This file is compiled with -ffp-contract=off (host/sources.cmake) so that
// only the explicit std::fma calls fuse.
#include "ideogram46/host/schedule.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {
namespace {

// Acklam's rational approximation of the inverse normal CDF (relative error
// below 1.15e-9), for p in (0, 0.5]; refined below by one Halley step.
double AcklamLowerHalf(double p) {
  static constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                                 -2.759285104469687e+02, 1.383577518672690e+02,
                                 -3.066479806614716e+01, 2.506628277459239e+00};
  static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                                 -1.556989798598866e+02, 6.680131188771972e+01,
                                 -1.328068155288572e+01};
  static constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                                 -2.400758277161838e+00, -2.549732539343734e+00,
                                 4.374664141464968e+00,  2.938163982698783e+00};
  static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                                 2.445134137142996e+00, 3.754408661907416e+00};
  constexpr double kLow = 0.02425;
  if (p < kLow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  const double q = p - 0.5;
  const double r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
         (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
}

// p in (0, 0.5]: Acklam, then one Halley step on Phi(x) - p with
// Phi(x) = erfc(-x / sqrt(2)) / 2, accurate in the lower tail.
double NdtriLowerHalf(double p) {
  double x = AcklamLowerHalf(p);
  const double half_x2 = 0.5 * x * x;
  if (half_x2 < 700.0) {
    const double e = 0.5 * std::erfc(-x / std::numbers::sqrt2) - p;
    const double u = e * std::sqrt(2.0 * std::numbers::pi) * std::exp(half_x2);
    x = x - u / (1.0 + x * u / 2.0);
  }
  return x;
}

// torch.linspace(0, 1, n) in float32 on the CPU (torch 2.13, see above).
float LinspaceF32(int index, int n) {
  const float start = 0.0F;
  const float end = 1.0F;
  const float step = (end - start) / static_cast<float>(n - 1);
  const int halfway = n / 2;
  if (index < halfway)
    return std::fma(step, static_cast<float>(index), start);
  return std::fma(-step, static_cast<float>(n - index - 1), end);
}

void CheckArgs(int width, int height, int steps) {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("schedule: width and height must be positive");
  if (steps < 1 || steps > 10000)
    throw std::invalid_argument("schedule: steps must be in [1, 10000], got " +
                                std::to_string(steps));
}

}  // namespace

double Ndtri(double p) {
  if (std::isnan(p) || p < 0.0 || p > 1.0)
    return std::numeric_limits<double>::quiet_NaN();
  if (p == 0.0)
    return -std::numeric_limits<double>::infinity();
  if (p == 1.0)
    return std::numeric_limits<double>::infinity();
  if (p <= 0.5)
    return NdtriLowerHalf(p);
  // 1 - p is exact for p in [0.5, 1] (Sterbenz), and the lower half keeps the
  // relative accuracy of the tail.
  return -NdtriLowerHalf(1.0 - p);
}

std::vector<double> ScheduleBoundaries(int width, int height, int steps) {
  CheckArgs(width, height, steps);
  using S = SamplerConfig;
  // get_schedule_for_resolution: mean = mu + alpha * log(pixels / 512^2).
  const double pixels = static_cast<double>(width) * static_cast<double>(height);
  const double mean = S::kMu + S::kAlpha * std::log(pixels / (512.0 * 512.0));
  // LogitNormalSchedule: t_min / t_max from the logSNR range.
  const double t_min = 1.0 / (1.0 + std::exp(0.5 * S::kLogSnrMax));
  const double t_max = 1.0 / (1.0 + std::exp(0.5 * S::kLogSnrMin));
  std::vector<double> out(static_cast<std::size_t>(steps) + 1);
  for (int i = 0; i <= steps; ++i) {
    const double u = static_cast<double>(LinspaceF32(i, steps + 1));
    const double z = Ndtri(u);
    const double y = mean + S::kStd * z;
    double t = 1.0 / (1.0 + std::exp(-y));  // expit
    t = 1.0 - t;
    t = t < t_min ? t_min : (t > t_max ? t_max : t);
    out[static_cast<std::size_t>(i)] = static_cast<double>(static_cast<float>(t));
  }
  return out;
}

std::vector<StepPair> Schedule(int width, int height, int steps) {
  const auto b = ScheduleBoundaries(width, height, steps);
  std::vector<StepPair> pairs;
  pairs.reserve(static_cast<std::size_t>(steps));
  // for i in range(steps - 1, -1, -1): t = sched(u[i + 1]), s = sched(u[i])
  for (int i = steps - 1; i >= 0; --i)
    pairs.push_back({b[static_cast<std::size_t>(i) + 1], b[static_cast<std::size_t>(i)]});
  return pairs;
}

}  // namespace gufo::models::ideogram46
