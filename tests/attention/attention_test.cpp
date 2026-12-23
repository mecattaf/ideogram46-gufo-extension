// G6: DiT attention vs an FP64 CPU oracle on BF16-rounded q, k, v, 18 heads x
// 256, N in {257, 1024, 4296}; generic and fused separately. Threshold (frozen
// in tests/gates.json): rel L2 <= 2.5e-3 with BF16 output. For N > 257 the
// oracle evaluates 96 query rows spread over the sequence (all keys).
// Written by WP1 against the frozen Attend signature; owner WP7, which moved
// the oracle to oracle.hpp (shared with `ideogram46_parity attention`) and
// added informative cases outside G6: both fused P precisions explicitly,
// tiny N, a sharp softmax, fused against generic on every row.
#include <hip/hip_runtime_api.h>

#include <iostream>
#include <optional>
#include <vector>

#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/hip/attention/attention_fused.hpp"
#include "tests/attention/oracle.hpp"
#include "tests/harness/check.hpp"

namespace {

using namespace gufo::models::ideogram46;
using namespace gufo::models::ideogram46::hip;
namespace oracle = ideogram46_attention;

constexpr double kG6 = 2.5e-3;

bool HaveGpu() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

void RequirePath(AttentionPath path) {
  if (!HaveGpu())
    ideogram46_test::Skip("no HIP device");
  if (path == AttentionPath::kFused && !FusedAttentionAvailable(256))
    ideogram46_test::Skip("fused head_dim-256 attention is not built");
}

// Attend() for the path (the fused default precision), or the fused kernel
// with an explicit precision.
std::vector<float> Run(Runtime& rt, AttentionPath path, const oracle::Inputs& in,
                       std::optional<FusedPrecision> precision = std::nullopt) {
  const int cols = in.heads * in.dim;
  const auto dq = rt.Upload(in.q, in.n, cols);
  const auto dk = rt.Upload(in.k, in.n, cols);
  const auto dv = rt.Upload(in.v, in.n, cols);
  if (!precision)
    return rt.Download(Attend(rt, path, dq, dk, dv, in.heads, in.dim));
  Matrix out = rt.New(in.n, cols);
  CHECK(FusedAttention256With(rt, dq, dk, dv, out, in.heads, in.dim, *precision));
  return rt.Download(out);
}

void Gate(AttentionPath path, int n, float q_scale = 1.0F, const char* tag = "G6",
          std::optional<FusedPrecision> precision = std::nullopt) {
  RequirePath(path);
  std::string name = path == AttentionPath::kFused ? "fused" : "generic";
  if (path == AttentionPath::kFused) {
    const auto used = precision.value_or(kFusedDefaultPrecision);
    name += std::string("(") + FusedPrecisionName(used) + ")";
    const auto info = FusedAttention256Info(used);
    if (info.valid)
      std::cout << "fused kernel " << FusedPrecisionName(used) << ": vgprs=" << info.registers
                << " lds_bytes=" << info.shared_bytes << " scratch_bytes=" << info.private_bytes
                << "\n";
  }
  const auto in = oracle::MakeInputs(n, q_scale);
  Runtime rt(nullptr);
  const auto out = Run(rt, path, in, precision);
  bool non_finite = false;
  (void)oracle::MaxAbsDiff(out, out, &non_finite);
  const auto rows = oracle::OracleRows(n);
  const double rel = oracle::RelL2VsOracle(in, out, rows);
  std::cout.unsetf(std::ios::floatfield);
  std::cout.precision(6);
  std::cout << tag << " " << name << " N=" << n << " q_scale=" << q_scale << " rel_l2=" << rel
            << " threshold=" << kG6 << (non_finite ? " NON-FINITE" : "") << "\n";
  if (non_finite || rel > kG6)
    std::cout << "breakdown: " << oracle::Breakdown(in, out, rows) << "\n";
  CHECK(!non_finite);
  CHECK(rel <= kG6);
}

}  // namespace

IDEOGRAM46_CASE(attention, generic_n257) { Gate(AttentionPath::kGeneric, 257); }
IDEOGRAM46_CASE(attention, generic_n1024) { Gate(AttentionPath::kGeneric, 1024); }
IDEOGRAM46_CASE(attention, generic_n4296) { Gate(AttentionPath::kGeneric, 4296); }
IDEOGRAM46_CASE(attention, fused_n257) { Gate(AttentionPath::kFused, 257); }
IDEOGRAM46_CASE(attention, fused_n1024) { Gate(AttentionPath::kFused, 1024); }
IDEOGRAM46_CASE(attention, fused_n4296) { Gate(AttentionPath::kFused, 4296); }

// Informative, not part of G6. Both P precisions explicitly at the G6 sizes,
// a single partial query tile and two key tiles (33 = 32 + 1), and a sharp
// softmax (logit spread 4) that exercises the online rescaling, all against
// the G6 threshold.
IDEOGRAM46_CASE(attention, fused_bf16p_n257) {
  Gate(AttentionPath::kFused, 257, 1.0F, "extra", FusedPrecision::kBf16P);
}
IDEOGRAM46_CASE(attention, fused_bf16p_n1024) {
  Gate(AttentionPath::kFused, 1024, 1.0F, "extra", FusedPrecision::kBf16P);
}
IDEOGRAM46_CASE(attention, fused_bf16p_n4296) {
  Gate(AttentionPath::kFused, 4296, 1.0F, "extra", FusedPrecision::kBf16P);
}
IDEOGRAM46_CASE(attention, fused_splitp_n257) {
  Gate(AttentionPath::kFused, 257, 1.0F, "extra", FusedPrecision::kSplitP);
}
IDEOGRAM46_CASE(attention, fused_splitp_n1024) {
  Gate(AttentionPath::kFused, 1024, 1.0F, "extra", FusedPrecision::kSplitP);
}
IDEOGRAM46_CASE(attention, fused_splitp_n4296) {
  Gate(AttentionPath::kFused, 4296, 1.0F, "extra", FusedPrecision::kSplitP);
}
IDEOGRAM46_CASE(attention, fused_n33) { Gate(AttentionPath::kFused, 33, 1.0F, "extra"); }
IDEOGRAM46_CASE(attention, fused_n4296_sharp) {
  Gate(AttentionPath::kFused, 4296, 4.0F, "extra");
}

// Informative: fused (default precision) against generic on every row and
// head at N = 4296. Each is within 2.5e-3 of the oracle, so they must agree
// within 5e-3.
IDEOGRAM46_CASE(attention, fused_vs_generic_n4296) {
  RequirePath(AttentionPath::kFused);
  const auto in = oracle::MakeInputs(4296);
  Runtime rt(nullptr);
  const auto generic = Run(rt, AttentionPath::kGeneric, in);
  const auto fused = Run(rt, AttentionPath::kFused, in);
  bool non_finite = false;
  const double max_abs = oracle::MaxAbsDiff(fused, generic, &non_finite);
  const double rel = oracle::RelL2(fused, generic);
  std::cout.unsetf(std::ios::floatfield);
  std::cout.precision(6);
  std::cout << "extra fused(" << FusedPrecisionName(kFusedDefaultPrecision)
            << ")-vs-generic N=4296 rel_l2=" << rel << " max_abs=" << max_abs
            << " threshold=5e-3" << (non_finite ? " NON-FINITE" : "") << "\n";
  CHECK(!non_finite);
  CHECK(rel <= 2 * kG6);
}
