// ideogram46_parity encoder commands (owner WP3).
//
//   ideogram46_parity encoder --ref <case dump dir> [--model DIR] [--out DIR]
//
// Gate G5 (PLAN section 6) for one case, from the reference token ids:
//   - 13 taps (enc.tap00..12): rel L2 <= 0.03 and cosine >= 0.9995 each;
//   - matched-input layers: layer 0 from enc.layer00.in vs enc.tap00, layer
//     35 from enc.layer35.in vs enc.tap12, layer 17 from enc.layer17.in vs
//     enc.layer17.out when the reference has it, otherwise layers 17 and 18
//     chained vs enc.tap06 (the frozen dumps hold no layer-17 output):
//     rel L2 <= 0.01 each;
//   - dit.cond = llm_cond_proj(llm_cond_norm(features)) from our features:
//     rel L2 <= 0.03 over the text rows.
// Informative (not gated): enc.embed max abs diff, enc.features rel L2,
// dit.cond from the reference features (projection error alone), layer
// deltas, load and encode seconds, device memory of the loaded tower.
// Writes <out>/ours (our enc.* dumps) and <out>/report-encoder.json; exit 0
// pass, 1 a gate failed, 77 reference inputs absent.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/common/memory.hpp"
#include "ideogram46/hip/encoder/text_encoder.hpp"
#include "ideogram46/loader/weights.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tools/parity/parity.hpp"

namespace {

using namespace gufo::models::ideogram46;
namespace fs = std::filesystem;

// PLAN section 6, G5 (the same values as tests/gates.json).
constexpr double kTapRelL2 = 0.03;
constexpr double kTapCosine = 0.9995;
constexpr double kLayerRelL2 = 0.01;
constexpr double kCondRelL2 = 0.03;

struct Stats {
  double rel_l2{0};
  double cosine{0};
  double max_abs{0};
};

// a = ours, b = reference; the first `count` values of each.
Stats Compare(const std::vector<float>& a, const std::vector<float>& b, std::size_t count) {
  if (a.size() < count || b.size() < count)
    throw std::runtime_error("compare: arrays shorter than the text rows");
  double num = 0, den = 0, ab = 0, aa = 0;
  Stats s;
  for (std::size_t i = 0; i < count; ++i) {
    const double x = a[i], y = b[i], d = x - y;
    num += d * d;
    den += y * y;
    ab += x * y;
    aa += x * x;
    s.max_abs = std::max(s.max_abs, std::fabs(d));
  }
  s.rel_l2 = std::sqrt(num / std::max(den, 1e-300));
  s.cosine = ab / std::sqrt(std::max(aa * den, 1e-300));
  return s;
}

std::string TwoDigits(int v) { return (v < 10 ? "0" : "") + std::to_string(v); }

struct Row {
  std::string name;
  Stats stats;
  std::string gate;  // "" informative, else the rule text
  bool pass{true};
};

std::string Json(const std::string& s) {
  std::string out = "\"";
  for (char c : s)
    out += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
  return out + "\"";
}

std::string Num(double v) {
  if (!std::isfinite(v))
    return "null";
  std::ostringstream o;
  o << std::setprecision(9) << v;
  return o.str();
}

// Text rows of a reference array whose leading dims may be [1, L] with L >= n.
std::vector<float> TextRows(const NpyArray& a, int n, int width, const char* name) {
  if (a.numel() < static_cast<std::int64_t>(n) * width || a.numel() % width != 0)
    throw std::runtime_error(std::string("reference ") + name + " has " + std::to_string(a.numel()) +
                             " values, expected a multiple of " + std::to_string(width) +
                             " covering " + std::to_string(n) + " text rows");
  return {a.f32.begin(), a.f32.begin() + static_cast<std::ptrdiff_t>(n) * width};
}

}  // namespace

IDEOGRAM46_PARITY_COMMAND(encoder, "encoder", "G5: text encoder taps, matched layers and dit.cond vs a reference case") {
  using T = TextConfig;
  using D = DitConfig;
  const fs::path ref_dir = args.Require("ref");
  if (!fs::exists(ref_dir / "manifest.json")) {
    std::cerr << "encoder: no manifest.json in " << ref_dir << "\n";
    return 77;
  }
  const fs::path model = args.Require("model");
  const fs::path out_dir = args.Get("out", (ref_dir.filename().string() + "-encoder"));
  fs::create_directories(out_dir);
  const DumpCase ref(ref_dir);
  const std::string case_id = args.Get("case", ref.NoteOr("case", ref_dir.filename().string()));

  // Token ids: the text rows of tok.ids (batch 1, no left padding).
  const auto tok = ref.Read("tok.ids");
  if (tok.is_float)
    throw std::runtime_error("tok.ids must be an integer array");
  // The manifest note when present; otherwise the end of the chat template
  // ("<|im_start|>assistant\n", or "<|im_end|>\n" with references), which
  // also covers a tok.ids dumped over the whole packed sequence.
  long long n_text = std::stoll(ref.NoteOr("num_text_tokens", ref.NoteOr("n_text", "-1")));
  if (n_text < 0) {
    const auto& t = tok.i32;
    for (long long i = static_cast<long long>(t.size()) - 3; i >= 0 && n_text < 0; --i)
      if (t[i] == 151644 && t[i + 1] == 77091 && t[i + 2] == 198)
        n_text = i + 3;
    for (long long i = static_cast<long long>(t.size()) - 2; i >= 0 && n_text < 0; --i)
      if (t[i] == 151645 && t[i + 1] == 198)
        n_text = i + 2;
    if (n_text < 0)
      n_text = tok.numel();
    if (n_text != tok.numel())
      std::cout << "encoder: tok.ids has " << tok.numel() << " entries; using the first " << n_text
                << " (end of the chat template)\n";
  }
  if (n_text < 1 || n_text > T::kMaxTokens || n_text > tok.numel())
    throw std::runtime_error("reference text token count out of range: " + std::to_string(n_text));
  const int n = static_cast<int>(n_text);
  const std::vector<std::int32_t> ids(tok.i32.begin(), tok.i32.begin() + n);
  const std::size_t text_values = static_cast<std::size_t>(n) * T::kHidden;

  const Weights weights(model);
  hip::Runtime rt(&weights);
  rt.Trim();
  const auto mem_before = hip::QueryDeviceMemory();
  hip::TextEncoder encoder(rt);
  auto t0 = std::chrono::steady_clock::now();
  encoder.Load();
  rt.Synchronize();
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rt.Trim();
  const auto mem_after = hip::QueryDeviceMemory();
  const std::size_t tower_weight_bytes = rt.WeightBytes();
  const double kGiB = 1024.0 * 1024.0 * 1024.0;
  const double tower_gib = (static_cast<double>(mem_before.hip_free) - static_cast<double>(mem_after.hip_free)) / kGiB;

  // Our encode, dumped through the stage observer.
  const fs::path ours_dir = out_dir / "ours";
  hip::Matrix features;
  t0 = std::chrono::steady_clock::now();
  {
    StageDump dump(ours_dir, {"enc.*"});
    dump.Note("case", case_id);
    dump.Note("num_text_tokens", std::to_string(n));
    const hip::StageObserver observer{&dump};
    features = encoder.Encode(ids, {}, &observer);
  }
  const double encode_dump_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t0 = std::chrono::steady_clock::now();
  (void)encoder.Encode(ids, {});
  const double encode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const DumpCase ours(ours_dir);

  std::vector<Row> rows;
  const auto add = [&](std::string name, Stats s, std::string gate, bool pass) {
    rows.push_back({std::move(name), s, std::move(gate), pass});
  };

  if (ref.Has("enc.embed")) {
    const auto s = Compare(ours.Read("enc.embed").f32, TextRows(ref.Read("enc.embed"), n, T::kHidden, "enc.embed"),
                           text_values);
    add("enc.embed", s, "", true);
  }
  for (int i = 0; i < T::kTapCount; ++i) {
    const auto name = "enc.tap" + TwoDigits(i);
    const auto s = Compare(ours.Read(name).f32, TextRows(ref.Read(name), n, T::kHidden, name.c_str()), text_values);
    add(name, s, "rel_l2 <= 0.03 and cosine >= 0.9995", s.rel_l2 <= kTapRelL2 && s.cosine >= kTapCosine);
  }
  if (ref.Has("enc.features")) {
    const auto s = Compare(ours.Read("enc.features").f32,
                           TextRows(ref.Read("enc.features"), n, D::kLlmFeatures, "enc.features"),
                           static_cast<std::size_t>(n) * D::kLlmFeatures);
    add("enc.features", s, "", true);
  }

  // Matched-input layers.
  const auto matched = [&](int layer, const std::string& input, const std::vector<int>& chain,
                           const std::string& target, const std::string& label) {
    const auto in = TextRows(ref.Read(input), n, T::kHidden, input.c_str());
    hip::Matrix h = rt.Upload(in, n, T::kHidden);
    for (int l : chain)
      h = encoder.Layer(l, h);
    const auto got = rt.Download(h);
    const auto want = TextRows(ref.Read(target), n, T::kHidden, target.c_str());
    const auto s = Compare(got, want, text_values);
    add(label, s, "rel_l2 <= 0.01", s.rel_l2 <= kLayerRelL2);
    std::vector<float> d_got(text_values), d_want(text_values);
    for (std::size_t i = 0; i < text_values; ++i) {
      d_got[i] = got[i] - in[i];
      d_want[i] = want[i] - in[i];
    }
    add(label + ".delta", Compare(d_got, d_want, text_values), "", true);
    (void)layer;
  };
  if (ref.Has("enc.layer00.in"))
    matched(0, "enc.layer00.in", {0}, "enc.tap00", "matched.layer00");
  if (ref.Has("enc.layer17.in")) {
    if (ref.Has("enc.layer17.out"))
      matched(17, "enc.layer17.in", {17}, "enc.layer17.out", "matched.layer17");
    else
      matched(17, "enc.layer17.in", {17, 18}, "enc.tap06", "matched.layers17-18");
  }
  if (ref.Has("enc.layer35.in"))
    matched(35, "enc.layer35.in", {35}, "enc.tap12", "matched.layer35");

  // dit.cond = llm_cond_proj(llm_cond_norm(features)), F.rms_norm rounding
  // (single rounding; the shared runtime's RmsNorm), bias in the GEMM epilogue.
  if (ref.Has("dit.cond")) {
    const auto want = TextRows(ref.Read("dit.cond"), n, D::kHidden, "dit.cond");
    const auto cond = [&](const hip::Matrix& f) {
      const auto normed = rt.RmsNorm(f, rt.Weight("transformer.llm_cond_norm.weight"), D::kLlmCondNormEps);
      return rt.Download(rt.Linear(normed, "transformer.llm_cond_proj", true));
    };
    const auto s = Compare(cond(features), want, static_cast<std::size_t>(n) * D::kHidden);
    add("dit.cond", s, "rel_l2 <= 0.03", s.rel_l2 <= kCondRelL2);
    if (ref.Has("enc.features")) {
      const auto rf = TextRows(ref.Read("enc.features"), n, D::kLlmFeatures, "enc.features");
      const auto s2 = Compare(cond(rt.Upload(rf, n, D::kLlmFeatures)), want, static_cast<std::size_t>(n) * D::kHidden);
      add("dit.cond.from_ref_features", s2, "", true);
    }
  }

  bool pass = true;
  int gated = 0;
  std::cout << "G5 case " << case_id << " (" << n << " text tokens)\n";
  std::cout << std::left << std::setw(30) << "stage" << std::setw(14) << "rel_l2" << std::setw(14) << "cosine"
            << std::setw(14) << "max_abs" << "gate\n";
  for (const auto& r : rows) {
    std::cout << std::left << std::setw(30) << r.name << std::setw(14) << Num(r.stats.rel_l2) << std::setw(14)
              << Num(r.stats.cosine) << std::setw(14) << Num(r.stats.max_abs)
              << (r.gate.empty() ? "info" : (r.pass ? "PASS " : "FAIL ") + r.gate) << "\n";
    if (!r.gate.empty()) {
      ++gated;
      pass = pass && r.pass;
    }
  }
  // 13 taps + 3 matched layers + dit.cond.
  const bool complete = gated == T::kTapCount + 4;
  std::cout << "tower load " << Num(load_s) << " s, device " << Num(tower_gib) << " GiB (weights "
            << Num(static_cast<double>(tower_weight_bytes) / kGiB) << " GiB); encode " << Num(encode_s)
            << " s (" << Num(encode_dump_s) << " s with dumps)\n";
  std::cout << "G5 " << case_id << ": " << (pass && complete ? "PASS" : pass ? "INCOMPLETE" : "FAIL") << " ("
            << gated << " gated stages)\n";

  std::ofstream report(out_dir / "report-encoder.json");
  report << "{\n  \"gate\": \"G5\",\n  \"case\": " << Json(case_id) << ",\n  \"num_text_tokens\": " << n
         << ",\n  \"thresholds\": {\"tap_rel_l2\": " << kTapRelL2 << ", \"tap_cosine\": " << kTapCosine
         << ", \"layer_rel_l2\": " << kLayerRelL2 << ", \"cond_rel_l2\": " << kCondRelL2 << "},\n"
         << "  \"result\": " << Json(pass && complete ? "pass" : pass ? "incomplete" : "fail") << ",\n"
         << "  \"load_s\": " << Num(load_s) << ",\n  \"encode_s\": " << Num(encode_s)
         << ",\n  \"tower_device_gib\": " << Num(tower_gib)
         << ",\n  \"tower_weight_gib\": " << Num(static_cast<double>(tower_weight_bytes) / kGiB) << ",\n  \"stages\": [\n";
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    report << "    {\"name\": " << Json(r.name) << ", \"rel_l2\": " << Num(r.stats.rel_l2)
           << ", \"cosine\": " << Num(r.stats.cosine) << ", \"max_abs\": " << Num(r.stats.max_abs)
           << ", \"gate\": " << Json(r.gate) << ", \"pass\": " << (r.pass ? "true" : "false") << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
  }
  report << "  ]\n}\n";
  return pass && complete ? 0 : 1;
}

// Writes a self-reference case from this extension's own encoder: tok.ids,
// enc.* and dit.cond in the reference layout. `encoder --ref <that dir>` must
// then pass with zero error; it checks the G5 command's plumbing (ids,
// template detection, layer chains, dit.cond) before real dumps exist.
IDEOGRAM46_PARITY_COMMAND(encoder_dump, "encoder-dump",
                          "write tok.ids, enc.* and dit.cond from our encoder (--ids a,b,... --out DIR)") {
  using T = TextConfig;
  using D = DitConfig;
  const fs::path model = args.Require("model");
  const fs::path out_dir = args.Require("out");
  std::vector<std::int32_t> ids;
  for (const auto& s : args.GetList("ids"))
    ids.push_back(static_cast<std::int32_t>(std::stol(s)));
  if (ids.empty())
    throw std::invalid_argument("missing --ids");
  const Weights weights(model);
  hip::Runtime rt(&weights);
  hip::TextEncoder encoder(rt);
  StageDump dump(out_dir, {"tok.ids", "enc.*", "dit.cond"});
  dump.Note("case", args.Get("case", "self"));
  dump.WriteI32("tok.ids", ids, {static_cast<std::int64_t>(ids.size())});
  const hip::StageObserver observer{&dump};
  const auto features = encoder.Encode(ids, {}, &observer);
  const auto normed = rt.RmsNorm(features, rt.Weight("transformer.llm_cond_norm.weight"), D::kLlmCondNormEps);
  const auto cond = rt.Download(rt.Linear(normed, "transformer.llm_cond_proj", true));
  dump.WriteF32("dit.cond", cond, {1, static_cast<std::int64_t>(ids.size()), D::kHidden});
  std::cout << "encoder-dump: " << ids.size() << " tokens, " << T::kTapCount << " taps -> " << out_dir << "\n";
  return 0;
}
