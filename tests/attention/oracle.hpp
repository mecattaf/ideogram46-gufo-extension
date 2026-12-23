// G6 attention oracle shared by tests/attention/attention_test.cpp and the
// `ideogram46_parity attention` command (owner WP7): synthetic BF16-rounded
// q, k, v (token-major [n, heads * dim]) and an FP64 CPU reference of
// softmax(q k^T / sqrt(dim)) v, bidirectional, no mask.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ideogram46_attention {

inline float RoundBf16(float x) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  return std::bit_cast<float>(bits & 0xFFFF0000U);
}

struct Inputs {
  int n{0};
  int heads{18};
  int dim{256};
  std::vector<float> q, k, v;  // BF16-representable values
  std::size_t At(int row, int head, int d) const {
    return (static_cast<std::size_t>(row) * heads + head) * dim + d;
  }
};

// Unit-variance normal q, k, v (post-norm q and k have unit RMS per element;
// RoPE keeps the norm), so the logits have unit spread: the softmax is
// neither flat nor one-hot. `q_scale` sharpens it (scale 4: logit spread 4).
// Seed and draw order are those of the scaffold-1 test (mt19937(1234 + n)).
inline Inputs MakeInputs(int n, float q_scale = 1.0F, int heads = 18, int dim = 256) {
  Inputs in;
  in.n = n;
  in.heads = heads;
  in.dim = dim;
  const std::size_t elems = static_cast<std::size_t>(n) * heads * dim;
  std::mt19937 rng(1234 + n);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  in.q.resize(elems);
  in.k.resize(elems);
  in.v.resize(elems);
  for (auto* t : {&in.q, &in.k, &in.v})
    for (auto& x : *t)
      x = RoundBf16(dist(rng));
  if (q_scale != 1.0F)
    for (auto& x : in.q)
      x = RoundBf16(x * q_scale);
  return in;
}

// Query rows the oracle evaluates: all rows up to 257, else 96 rows spread
// evenly over the sequence (first and last included); every key is used.
inline std::vector<int> OracleRows(int n) {
  std::vector<int> rows;
  if (n <= 257) {
    for (int r = 0; r < n; ++r)
      rows.push_back(r);
  } else {
    for (int i = 0; i < 96; ++i)
      rows.push_back(static_cast<int>(static_cast<long long>(i) * (n - 1) / 95));
  }
  return rows;
}

// rel L2 of `out` (token-major, same layout as q) against the FP64 oracle,
// over the oracle rows and every head and dim.
inline double RelL2VsOracle(const Inputs& in, const std::vector<float>& out,
                            const std::vector<int>& rows) {
  const int n = in.n;
  const double scale = 1.0 / std::sqrt(static_cast<double>(in.dim));
  double num = 0, den = 0;
  std::vector<double> p(n);
  for (int h = 0; h < in.heads; ++h) {
    for (int r : rows) {
      double maximum = -1e300;
      for (int j = 0; j < n; ++j) {
        double dot = 0;
        for (int d = 0; d < in.dim; ++d)
          dot += static_cast<double>(in.q[in.At(r, h, d)]) * in.k[in.At(j, h, d)];
        p[j] = dot * scale;
        maximum = std::max(maximum, p[j]);
      }
      double sum = 0;
      for (int j = 0; j < n; ++j)
        sum += (p[j] = std::exp(p[j] - maximum));
      for (int d = 0; d < in.dim; ++d) {
        double ref = 0;
        for (int j = 0; j < n; ++j)
          ref += p[j] * in.v[in.At(j, h, d)];
        ref /= sum;
        const double got = out[in.At(r, h, d)];
        num += (got - ref) * (got - ref);
        den += ref * ref;
      }
    }
  }
  return std::sqrt(num / den);
}

// Where the error sits, for a failing case: rel L2 per head and per dim modulo
// 16 against the same FP64 oracle (worst three of each), as one line.
inline std::string Breakdown(const Inputs& in, const std::vector<float>& out,
                             const std::vector<int>& rows) {
  const int n = in.n;
  const double scale = 1.0 / std::sqrt(static_cast<double>(in.dim));
  std::vector<double> head_num(in.heads), head_den(in.heads), dim_num(16), dim_den(16);
  std::vector<double> p(n);
  for (int h = 0; h < in.heads; ++h) {
    for (int r : rows) {
      double maximum = -1e300;
      for (int j = 0; j < n; ++j) {
        double dot = 0;
        for (int d = 0; d < in.dim; ++d)
          dot += static_cast<double>(in.q[in.At(r, h, d)]) * in.k[in.At(j, h, d)];
        p[j] = dot * scale;
        maximum = std::max(maximum, p[j]);
      }
      double sum = 0;
      for (int j = 0; j < n; ++j)
        sum += (p[j] = std::exp(p[j] - maximum));
      for (int d = 0; d < in.dim; ++d) {
        double ref = 0;
        for (int j = 0; j < n; ++j)
          ref += p[j] * in.v[in.At(j, h, d)];
        ref /= sum;
        const double e = out[in.At(r, h, d)] - ref;
        head_num[h] += e * e;
        head_den[h] += ref * ref;
        dim_num[d % 16] += e * e;
        dim_den[d % 16] += ref * ref;
      }
    }
  }
  const auto worst = [](const std::vector<double>& num, const std::vector<double>& den,
                        const char* label) {
    std::vector<std::pair<double, int>> v;
    for (std::size_t i = 0; i < num.size(); ++i)
      v.emplace_back(den[i] > 0 ? std::sqrt(num[i] / den[i]) : 0.0, static_cast<int>(i));
    std::sort(v.rbegin(), v.rend());
    std::string text;
    for (std::size_t i = 0; i < std::min<std::size_t>(3, v.size()); ++i)
      text += std::string(" ") + label + std::to_string(v[i].second) + "=" +
              std::to_string(v[i].first);
    return text;
  };
  return "worst" + worst(head_num, head_den, "head") + worst(dim_num, dim_den, "dim%16=");
}

// rel L2 of a against b over all elements (b is the reference).
inline double RelL2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0, den = 0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double diff = static_cast<double>(a[i]) - b[i];
    num += diff * diff;
    den += static_cast<double>(b[i]) * b[i];
  }
  return a.size() == b.size() && den > 0 ? std::sqrt(num / den) : INFINITY;
}

// Largest |a - b| and whether either holds a non-finite value.
inline double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b,
                         bool* non_finite = nullptr) {
  double worst = 0;
  bool bad = a.size() != b.size();
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      bad = true;
    else
      worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
  }
  if (non_finite)
    *non_finite = bad;
  return worst;
}

}  // namespace ideogram46_attention
