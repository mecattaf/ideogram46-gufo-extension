// Logit-normal Euler schedule of preset V4_6_TURBO_12 (RESEARCH 3.4), in
// float64, with an own inverse normal CDF (no C++ std ndtri). Frozen after
// scaffold-1; implementation owned by WP2.
#pragma once

#include <vector>

#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46 {

/// Inverse standard normal CDF; -inf at 0, +inf at 1, NaN outside [0, 1].
double Ndtri(double p);

/// t(u) for u = i/steps, i = 0..steps (steps + 1 boundaries, clamped to
/// [t_min, t_max]) for an output of width x height pixels.
std::vector<double> ScheduleBoundaries(int width, int height, int steps);

/// The `steps` Euler steps in loop order: pair k uses
/// t = t((steps-k)/steps), s = t((steps-k-1)/steps).
/// Boundaries and pairs are the reference's float32-rounded values
/// (scheduler output .to(float32)) widened to double; the reference's Euler
/// delta is s - t of those float32 values.
std::vector<StepPair> Schedule(int width, int height, int steps);

}  // namespace gufo::models::ideogram46
