// ideogram46_parity attention commands (owner WP7). Register more commands here with
// IDEOGRAM46_PARITY_COMMAND; this file is added by the area's sources.cmake.
//
//   attention        G6 on synthetic data against the FP64 oracle
//                    (tests/attention/oracle.hpp): --n 257,1024,4296
//                    --paths generic,fused-bf16p,fused-splitp (also "fused", the
//                    default precision) --q-scale 1 --out DIR (attention-oracle.json)
//   attention-bench  attention and block-time microbenchmark, generic against
//                    the fused paths: --n 4296,7300 --warmup 2 --iters 7 --block 1
//                    --paths generic,... --out DIR (attention-bench.json)
//
// The synthetic block is the DiT block's seven projections at their real shapes
// (to_q, to_k, to_v, to_out 4608x4608; SwiGLU 4608->12288->4608 through the
// shared dense kernels with packed random weights) around one attention call.
// Norms, modulation and RoPE (elementwise, a few percent of a block) are left
// out, so the block ratio it reports is an upper bound of the real block's.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/hip/attention/attention_fused.hpp"
#include "tests/attention/oracle.hpp"
#include "tools/parity/parity.hpp"

namespace {

using namespace gufo::models::ideogram46::hip;
namespace oracle = ideogram46_attention;
namespace fs = std::filesystem;

constexpr int kHeads = 18;
constexpr int kDim = 256;
constexpr int kWidth = kHeads * kDim;  // 4608
constexpr int kMlp = 12288;
constexpr double kG6 = 2.5e-3;

std::vector<int> IntList(const ideogram46_parity::Args& args, std::string_view name,
                         std::vector<int> fallback) {
  const auto items = args.GetList(name);
  if (items.empty())
    return fallback;
  std::vector<int> out;
  for (const auto& s : items)
    out.push_back(std::stoi(s));
  return out;
}

bool HaveGpu() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

std::string DeviceJson() {
  hipDeviceProp_t prop{};
  int device = 0;
  (void)hipGetDevice(&device);
  std::ostringstream o;
  if (hipGetDeviceProperties(&prop, device) == hipSuccess)
    o << "{\"name\": \"" << prop.name << "\", \"arch\": \"" << prop.gcnArchName
      << "\", \"compute_units\": " << prop.multiProcessorCount << "}";
  else
    o << "null";
  return o.str();
}

std::string KernelJson() {
  std::ostringstream o;
  o << "{\"default_precision\": \"" << FusedPrecisionName(kFusedDefaultPrecision) << "\"";
  for (const auto precision : {FusedPrecision::kBf16P, FusedPrecision::kSplitP}) {
    const auto info = FusedAttention256Info(precision);
    if (info.valid)
      o << ", \"" << FusedPrecisionName(precision) << "\": {\"vgprs\": " << info.registers
        << ", \"lds_bytes\": " << info.shared_bytes
        << ", \"scratch_bytes\": " << info.private_bytes << "}";
  }
  o << "}";
  return o.str();
}

void WriteFile(const std::string& dir, const std::string& name, const std::string& text) {
  if (dir.empty())
    return;
  fs::create_directories(dir);
  std::ofstream out(fs::path(dir) / name, std::ios::trunc);
  out << text;
  std::cout << "wrote " << (fs::path(dir) / name).string() << "\n";
}

// The paths a command can run: "generic", "fused" (Attend's fused path, the
// default precision), "fused-bf16p" and "fused-splitp" (explicit precision).
Matrix RunPath(Runtime& rt, const std::string& name, const Matrix& q, const Matrix& k,
               const Matrix& v) {
  if (name == "generic")
    return Attend(rt, AttentionPath::kGeneric, q, k, v, kHeads, kDim);
  if (name == "fused")
    return Attend(rt, AttentionPath::kFused, q, k, v, kHeads, kDim);
  if (name == "fused-bf16p" || name == "fused-splitp") {
    Matrix out = rt.New(q.rows, q.cols);
    const auto precision =
        name == "fused-splitp" ? FusedPrecision::kSplitP : FusedPrecision::kBf16P;
    if (!FusedAttention256With(rt, q, k, v, out, kHeads, kDim, precision))
      throw std::logic_error("fused attention rejected the shape");
    return out;
  }
  throw std::invalid_argument("unknown attention path " + name +
                              " (generic, fused, fused-bf16p, fused-splitp)");
}

// Cheap deterministic uniform values in [-scale, scale) (xorshift32), for
// benchmark inputs only: values do not change the kernels' work.
Matrix RandomMatrix(Runtime& rt, int rows, int cols, float scale, std::uint32_t seed) {
  std::vector<float> host(static_cast<std::size_t>(rows) * cols);
  std::uint32_t s = seed * 2654435761U + 1U;
  for (auto& x : host) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    x = (static_cast<float>(s >> 8) * (1.0F / 8388608.0F) - 1.0F) * scale;
  }
  return rt.Upload(host, rows, cols);
}

Matrix PackedWeight(Runtime& rt, int rows, int cols, std::uint32_t seed) {
  const auto plain = RandomMatrix(rt, rows, cols, std::sqrt(3.0F / cols), seed);
  if (!DenseShape(rows, cols))
    throw std::logic_error("benchmark weight shape is not a dense-kernel shape");
  Matrix packed = rt.New(rows, cols);
  PackDense16(static_cast<const std::uint16_t*>(plain.data),
              static_cast<std::uint16_t*>(packed.data), rows, cols, rt.stream());
  packed.packed = true;
  Check(hipGetLastError());
  rt.Synchronize();
  return packed;
}

struct Samples {
  std::vector<double> ms;
  double Median() const {
    auto v = ms;
    std::sort(v.begin(), v.end());
    if (v.empty())
      return NAN;
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  }
  double Min() const { return ms.empty() ? NAN : *std::min_element(ms.begin(), ms.end()); }
  std::string Json() const {
    std::ostringstream o;
    o << std::setprecision(6) << "{\"median_ms\": " << Median() << ", \"min_ms\": " << Min()
      << ", \"samples_ms\": [";
    for (std::size_t i = 0; i < ms.size(); ++i)
      o << (i ? ", " : "") << ms[i];
    o << "]}";
    return o.str();
  }
};

class EventTimer {
public:
  explicit EventTimer(hipStream_t stream) : stream_(stream) {
    Check(hipEventCreate(&start_));
    Check(hipEventCreate(&stop_));
  }
  ~EventTimer() {
    (void)hipEventDestroy(start_);
    (void)hipEventDestroy(stop_);
  }
  double Time(const std::function<void()>& fn) {
    Check(hipStreamSynchronize(stream_));
    Check(hipEventRecord(start_, stream_));
    fn();
    Check(hipEventRecord(stop_, stream_));
    Check(hipEventSynchronize(stop_));
    float ms = 0;
    Check(hipEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

private:
  hipStream_t stream_;
  hipEvent_t start_{}, stop_{};
};

}  // namespace

IDEOGRAM46_PARITY_COMMAND(attention, "attention",
                          "G6 on synthetic data: generic/fused attention vs the FP64 oracle (WP7)") {
  if (!HaveGpu()) {
    std::cerr << "attention: no HIP device\n";
    return 77;
  }
  if (!FusedAttentionAvailable(kDim)) {
    std::cerr << "attention: fused path not built\n";
    return 2;
  }
  std::cout << std::defaultfloat << std::setprecision(6);
  const auto ns = IntList(args, "n", {257, 1024, 4296});
  auto paths = args.GetList("paths");
  if (paths.empty())
    paths = {"generic", "fused-bf16p", "fused-splitp"};
  const float q_scale = std::stof(args.Get("q-scale", "1"));
  Runtime rt(nullptr);
  bool ok = true;
  std::ostringstream json;
  json << std::setprecision(6) << "{\n  \"gate\": \"G6\",\n  \"threshold_rel_l2\": " << kG6
       << ",\n  \"q_scale\": " << q_scale << ",\n  \"device\": " << DeviceJson()
       << ",\n  \"fused_kernel\": " << KernelJson() << ",\n  \"cases\": [";
  bool first = true;
  for (int n : ns) {
    const auto in = oracle::MakeInputs(n, q_scale, kHeads, kDim);
    const auto rows = oracle::OracleRows(n);
    const auto dq = rt.Upload(in.q, n, kWidth);
    const auto dk = rt.Upload(in.k, n, kWidth);
    const auto dv = rt.Upload(in.v, n, kWidth);
    for (const auto& name : paths) {
      const auto out = rt.Download(RunPath(rt, name, dq, dk, dv));
      bool non_finite = false;
      (void)oracle::MaxAbsDiff(out, out, &non_finite);
      const double rel = oracle::RelL2VsOracle(in, out, rows);
      const bool pass = !non_finite && rel <= kG6;
      ok = ok && pass;
      std::cout << "G6 " << name << " N=" << n << " rel_l2=" << rel
                << (non_finite ? " NON-FINITE" : "") << (pass ? " pass" : " FAIL") << "\n";
      json << (first ? "\n" : ",\n") << "    {\"path\": \"" << name << "\", \"n\": " << n
           << ", \"oracle_rows\": " << rows.size() << ", \"rel_l2\": " << rel
           << ", \"non_finite\": " << (non_finite ? "true" : "false")
           << ", \"pass\": " << (pass ? "true" : "false") << "}";
      first = false;
    }
  }
  json << "\n  ],\n  \"pass\": " << (ok ? "true" : "false") << "\n}\n";
  WriteFile(args.Get("out"), "attention-oracle.json", json.str());
  return ok ? 0 : 1;
}

IDEOGRAM46_PARITY_COMMAND(attention_bench, "attention-bench",
                          "attention and block-time microbenchmark, generic vs fused (WP7)") {
  if (!HaveGpu()) {
    std::cerr << "attention-bench: no HIP device\n";
    return 77;
  }
  if (!FusedAttentionAvailable(kDim)) {
    std::cerr << "attention-bench: fused path not built\n";
    return 2;
  }
  std::cout << std::defaultfloat << std::setprecision(4);
  const auto ns = IntList(args, "n", {4296, 7300});
  const int warmup = static_cast<int>(args.GetInt("warmup", 2));
  const int iters = static_cast<int>(args.GetInt("iters", 7));
  const bool with_block = args.GetInt("block", 1) != 0;
  auto paths = args.GetList("paths");
  if (paths.empty())
    paths = {"generic", "fused-bf16p", "fused-splitp"};
  if (paths.front() != "generic")
    throw std::invalid_argument("--paths must start with generic (the baseline)");
  Runtime rt(nullptr);
  EventTimer timer(rt.stream());

  Matrix wq, wk, wv, wo, w1, w3, w2;
  if (with_block) {
    wq = PackedWeight(rt, kWidth, kWidth, 11);
    wk = PackedWeight(rt, kWidth, kWidth, 12);
    wv = PackedWeight(rt, kWidth, kWidth, 13);
    wo = PackedWeight(rt, kWidth, kWidth, 14);
    w1 = PackedWeight(rt, kMlp, kWidth, 15);
    w3 = PackedWeight(rt, kMlp, kWidth, 16);
    w2 = PackedWeight(rt, kWidth, kMlp, 17);
  }

  std::ostringstream json;
  json << std::setprecision(6) << "{\n  \"device\": " << DeviceJson()
       << ",\n  \"fused_kernel\": " << KernelJson() << ",\n  \"heads\": " << kHeads
       << ", \"head_dim\": " << kDim << ", \"warmup\": " << warmup << ", \"iters\": " << iters
       << ",\n  \"block\": \"to_q, to_k, to_v, to_out (4608x4608), SwiGLU 4608->12288->4608 "
          "(packed dense kernels) around one attention call; norms, modulation and RoPE "
          "omitted\",\n"
          "  \"order\": \"warm-up of every path, then the paths alternate per iteration\",\n"
          "  \"results\": [";
  bool first = true;
  for (int n : ns) {
    const auto x = RandomMatrix(rt, n, kWidth, 1.0F, 100 + n);
    const auto q = RandomMatrix(rt, n, kWidth, 1.7F, 200 + n);
    const auto k = RandomMatrix(rt, n, kWidth, 1.7F, 300 + n);
    const auto v = RandomMatrix(rt, n, kWidth, 1.7F, 400 + n);
    rt.Synchronize();

    // Consistency of each fused path with generic on these inputs (every row and head).
    const auto out_generic = rt.Download(RunPath(rt, "generic", q, k, v));
    std::vector<std::string> consistency;
    for (std::size_t p = 1; p < paths.size(); ++p) {
      const auto out = rt.Download(RunPath(rt, paths[p], q, k, v));
      bool non_finite = false;
      const double max_abs = oracle::MaxAbsDiff(out, out_generic, &non_finite);
      std::ostringstream c;
      c << std::setprecision(6) << "\"" << paths[p] << "\": {\"rel_l2\": "
        << oracle::RelL2(out, out_generic) << ", \"max_abs\": " << max_abs
        << ", \"non_finite\": " << (non_finite ? "true" : "false") << "}";
      consistency.push_back(c.str());
    }

    const auto attend = [&](const std::string& name) -> std::function<void()> {
      return [&, name] { (void)RunPath(rt, name, q, k, v); };
    };
    const auto block = [&](const std::string& name) -> std::function<void()> {
      return [&, name] {
        const auto bq = rt.LinearWeight(x, wq);
        const auto bk = rt.LinearWeight(x, wk);
        const auto bv = rt.LinearWeight(x, wv);
        const auto a = RunPath(rt, name, bq, bk, bv);
        const auto o = rt.LinearWeight(a, wo);
        Matrix hidden = rt.New(n, kMlp);
        const auto po = rt.PackedInput(o);
        if (!DenseSwiGlu(static_cast<const std::uint16_t*>(w1.data),
                         static_cast<const std::uint16_t*>(w3.data),
                         static_cast<const std::uint16_t*>(po.data),
                         static_cast<std::uint16_t*>(hidden.data), n, kMlp, kWidth, rt.stream()))
          throw std::logic_error("DenseSwiGlu shape");
        hidden.packed = true;
        (void)rt.LinearWeight(hidden, w2);
      };
    };
    const auto measure = [&](const std::function<std::function<void()>(const std::string&)>& make) {
      std::vector<std::function<void()>> fns;
      for (const auto& name : paths)
        fns.push_back(make(name));
      std::vector<Samples> samples(paths.size());
      for (int i = 0; i < warmup; ++i)
        for (auto& fn : fns)
          (void)timer.Time(fn);
      for (int i = 0; i < iters; ++i)
        for (std::size_t p = 0; p < fns.size(); ++p)
          samples[p].ms.push_back(timer.Time(fns[p]));
      return samples;
    };
    const auto report = [&](const char* what, const std::vector<Samples>& samples) {
      std::ostringstream o;
      o << std::setprecision(6) << "\"" << what << "\": {";
      std::cout << "N=" << n << " " << what << ":";
      for (std::size_t p = 0; p < paths.size(); ++p) {
        o << (p ? ", " : "") << "\"" << paths[p] << "\": " << samples[p].Json();
        std::cout << " " << paths[p] << " " << samples[p].Median() << " ms";
        if (p)
          std::cout << " (" << samples[0].Median() / samples[p].Median() << "x)";
      }
      o << "}, \"" << what << "_speedup\": {";
      for (std::size_t p = 1; p < paths.size(); ++p)
        o << (p > 1 ? ", " : "") << "\"" << paths[p]
          << "\": " << samples[0].Median() / samples[p].Median();
      o << "}";
      std::cout << "\n";
      return o.str();
    };
    const auto attention_samples = measure(attend);
    json << (first ? "\n" : ",\n") << "    {\"n\": " << n << ",\n     "
         << report("attention", attention_samples);
    if (with_block)
      json << ",\n     " << report("block", measure(block));
    json << ",\n     \"fused_vs_generic\": {";
    for (std::size_t c = 0; c < consistency.size(); ++c)
      json << (c ? ", " : "") << consistency[c];
    json << "}}";
    first = false;
  }
  json << "\n  ]\n}\n";
  WriteFile(args.Get("out"), "attention-bench.json", json.str());
  return 0;
}
