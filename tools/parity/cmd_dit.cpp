// ideogram46_parity dit commands (owner WP4).
//
//   ideogram46_parity dit --ref <case dir> --out <dir> [--model M]
//       [--gates g7,g8,loop,steps] [--attention generic|fused|auto]
//       [--t-first T --t-last T] [--steps 12] [--width W --height H]
//
// G7 (one block, matched input): blocks 0, 16, 33 at the first step and block
// 16 at the last; output rel L2 <= 0.01 over all tokens and over the image
// tokens. Inputs: the reference's dit.block{NN}.in, dit.adaln (first step),
// dit.cond and dit.rope.{cos,sin}; dit.adaln.last (capture.py extra) for the
// last step, else ours from t_last.
// G8 (full step, matched dit.cond, z, t): velocity on the image tokens, rel L2
// <= 0.03 and cosine >= 0.9995, first step (z = sample.z.12) and last step
// (z = sample.z.01).
// steps (diagnostic): every step with the reference's z_k as input against
// the reference velocity (z_{k+1} - z_k) / delta_k.
// loop (acceptance of WP4, informative numbers): 12 steps on the replayed
// reference noise with matched dit.cond; the final latent must be finite and
// is compared with sample.z.00 (G10 proper, with our encoder, is WP9's).
// Also reported, not gated: our Prepare() on enc.features vs dit.cond, our
// Adaln vs dit.t_emb / dit.adaln, our dit.tokens0, our host rope tables vs
// the reference's.
//
// Times and the loop's schedule: the reference's sample.ts when present
// (matched input; the host Schedule() is then compared with it), else the
// host Schedule() (WP2), else (1024x1024x12 loop only) the 4-digit fixture;
// --t-first/--t-last override G8's times. The last step's adaln is the
// reference's dit.adaln.last when present. Writes <out>/dit-report.json.
// Exit 0: every requested gate ran and passed; 1: a gate failed; 3: a gate
// could not run (missing input) and none failed; 77: no reference dumps.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/hip/dit/dit.hpp"
#include "ideogram46/hip/dit/dit_kernels.hpp"
#include "ideogram46/hip/dit/rope.hpp"
#include "ideogram46/host/noise.hpp"
#include "ideogram46/host/positions.hpp"
#include "ideogram46/host/schedule.hpp"
#include "ideogram46/loader/weights.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tests/dit/rope_oracle.hpp"
#include "tools/parity/parity.hpp"

namespace {

namespace fs = std::filesystem;
using namespace gufo::models::ideogram46;
using namespace gufo::models::ideogram46::hip;
using D = DitConfig;

struct Stat {
  double rel_l2{NAN};
  double cosine{NAN};
  double max_abs{NAN};
  std::size_t count{0};
  std::size_t nonfinite{0};
};

Stat Compare(const float* got, const float* ref, std::size_t n) {
  Stat s;
  s.count = n;
  double num = 0, den = 0, dot = 0, gg = 0, maximum = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double g = got[i], r = ref[i];
    if (!std::isfinite(g)) {
      ++s.nonfinite;
      continue;
    }
    num += (g - r) * (g - r);
    den += r * r;
    dot += g * r;
    gg += g * g;
    maximum = std::max(maximum, std::fabs(g - r));
  }
  s.rel_l2 = std::sqrt(num / den);
  s.cosine = dot / std::sqrt(gg * den);
  s.max_abs = maximum;
  return s;
}

Stat Compare(const std::vector<float>& got, const std::vector<float>& ref) {
  if (got.size() != ref.size())
    throw std::runtime_error("compare: " + std::to_string(got.size()) + " vs " +
                             std::to_string(ref.size()) + " elements");
  return Compare(got.data(), ref.data(), got.size());
}

std::string Num(double v) {
  if (!std::isfinite(v))
    return "null";
  char b[32];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}

std::string StatJson(const Stat& s) {
  return "{\"rel_l2\": " + Num(s.rel_l2) + ", \"cosine\": " + Num(s.cosine) +
         ", \"max_abs\": " + Num(s.max_abs) + ", \"count\": " + std::to_string(s.count) +
         ", \"nonfinite\": " + std::to_string(s.nonfinite) + "}";
}

/// The last `rows` rows of an array whose trailing dimension is `cols`
/// (reference dumps keep the batch dimension and may hold the whole sequence).
std::vector<float> TailRows(const NpyArray& a, int rows, int cols, std::string_view name) {
  if (!a.is_float || a.f32.size() % cols)
    throw std::runtime_error(std::string(name) + ": unexpected dtype or width");
  const auto have = static_cast<std::int64_t>(a.f32.size() / cols);
  if (have < rows)
    throw std::runtime_error(std::string(name) + ": " + std::to_string(have) + " rows, need " +
                             std::to_string(rows));
  return {a.f32.end() - static_cast<std::ptrdiff_t>(rows) * cols, a.f32.end()};
}

std::vector<float> HeadRows(const NpyArray& a, int rows, int cols, std::string_view name) {
  if (!a.is_float || a.f32.size() % cols)
    throw std::runtime_error(std::string(name) + ": unexpected dtype or width");
  if (static_cast<std::int64_t>(a.f32.size() / cols) < rows)
    throw std::runtime_error(std::string(name) + ": too few rows");
  return {a.f32.begin(), a.f32.begin() + static_cast<std::ptrdiff_t>(rows) * cols};
}

struct GateResult {
  std::string id;
  std::string status;  // pass | fail | not-run
  std::string detail;  // JSON object
};

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

}  // namespace

IDEOGRAM46_PARITY_COMMAND(dit, "dit",
                          "G7/G8 and a 12-step loop against one case's reference dumps (WP4)") {
  const fs::path ref_dir = args.Get("ref");
  if (ref_dir.empty() || !fs::exists(ref_dir / "manifest.json")) {
    std::cerr << "dit: no reference dumps (--ref <case dir> with manifest.json)\n";
    return 77;
  }
  const fs::path out_dir = args.Require("out");
  fs::create_directories(out_dir);
  const auto gates = args.Has("gates") ? args.GetList("gates")
                                       : std::vector<std::string>{"g7", "g8", "loop"};
  const auto wants = [&](std::string_view g) {
    return std::find(gates.begin(), gates.end(), g) != gates.end();
  };
  const DumpCase ref(ref_dir);

  // ---- layout from the dumps
  const auto noise_ref = ref.Read("sample.noise");
  const int n_img = static_cast<int>(noise_ref.f32.size() / D::kInChannels);
  int total = -1;
  for (const char* name : {"dit.block00.in", "dit.tokens0", "dit.rope.cos"}) {
    if (ref.Has(name)) {
      const auto a = ref.Read(name);
      total = static_cast<int>(a.f32.size() / (std::string_view(name) == "dit.rope.cos"
                                                   ? D::kHeadDim
                                                   : D::kHidden));
      break;
    }
  }
  if (total < 0 && ref.NoteOr("n_text", "") != "")
    total = static_cast<int>(std::stoll(ref.NoteOr("n_text", "0"))) + n_img;
  if (total < 0 && ref.Has("tok.ids"))
    total = static_cast<int>(ref.Read("tok.ids").numel()) + n_img;
  if (total <= n_img)
    throw std::runtime_error("cannot infer the sequence length from the dumps");
  int width = static_cast<int>(args.GetInt("width", std::stoll(ref.NoteOr("width", "0"))));
  int height = static_cast<int>(args.GetInt("height", std::stoll(ref.NoteOr("height", "0"))));
  if (width <= 0 || height <= 0) {
    const int side = static_cast<int>(std::lround(std::sqrt(n_img)));
    if (side * side != n_img)
      throw std::runtime_error("non-square case: pass --width and --height");
    width = height = side * 16;
  }
  SequenceLayout layout;
  layout.text_tokens = total - n_img;
  layout.grid_h = height / 16;
  layout.grid_w = width / 16;
  if (layout.image_tokens() != n_img)
    throw std::runtime_error("width/height do not match the noise length");
  const int n_text = layout.text_tokens;
  const int steps_n = static_cast<int>(args.GetInt("steps", 12));
  std::cout << "dit: case " << ref.NoteOr("case", "?") << " " << width << "x" << height
            << " n_text=" << n_text << " n_img=" << n_img << " total=" << total << "\n";

  // ---- times
  std::optional<double> t_first, t_last;
  std::vector<StepPair> schedule;
  std::string t_source, schedule_source = "none";
  std::optional<double> schedule_vs_reference;
  try {
    schedule = Schedule(width, height, steps_n);
    t_first = static_cast<float>(schedule.front().t);
    t_last = static_cast<float>(schedule.back().t);
    t_source = schedule_source = "host Schedule()";
  } catch (const std::logic_error& e) {
    std::cout << "dit: host Schedule() unavailable (" << e.what() << ")\n";
    if (width == 1024 && height == 1024 && steps_n == 12) {
      // RESEARCH 3.4 boundaries (4 digits): enough for the loop's finiteness
      // check, never used as G8's times.
      const double b[13] = {0.0001, 0.0089, 0.0225, 0.0425, 0.0714, 0.1120, 0.1685,
                            0.2454, 0.3481, 0.4803, 0.6411, 0.8198, 0.9994};
      for (int k = 0; k < 12; ++k)
        schedule.push_back({b[12 - k], b[11 - k]});
      schedule_source = "RESEARCH 3.4 fixture (4 digits)";
      std::cout << "dit: loop uses the 4-digit 1024x1024 fixture schedule\n";
    }
  }
  // The reference's own (t, s) pairs (capture.py extra sample.ts, float64
  // [steps, 2] of float32 values) are the matched input; they replace the host
  // schedule for G8 and the loop, and the host schedule is compared with them.
  if (ref.Has("sample.ts")) {
    const auto ts = ref.Read("sample.ts");
    std::vector<StepPair> pairs;
    for (std::size_t i = 0; i + 1 < ts.f32.size(); i += 2)
      pairs.push_back({ts.f32[i], ts.f32[i + 1]});
    if (static_cast<int>(pairs.size()) != steps_n)
      throw std::runtime_error("sample.ts has " + std::to_string(pairs.size()) + " steps");
    if (schedule_source == "host Schedule()") {
      double worst = 0;
      for (int k = 0; k < steps_n; ++k)
        worst = std::max({worst, std::fabs(static_cast<float>(schedule[k].t) - pairs[k].t),
                          std::fabs(static_cast<float>(schedule[k].s) - pairs[k].s)});
      std::cout << "dit: host schedule vs sample.ts max abs " << worst << "\n";
      schedule_vs_reference = worst;
    }
    schedule = pairs;
    t_first = pairs.front().t;
    t_last = pairs.back().t;
    t_source = schedule_source = "reference sample.ts";
  }
  if (args.Has("t-first") && args.Has("t-last")) {
    t_first = static_cast<float>(std::stod(args.Get("t-first")));
    t_last = static_cast<float>(std::stod(args.Get("t-last")));
    t_source = "--t-first/--t-last";
  }

  // ---- device
  const auto t_load = std::chrono::steady_clock::now();
  Weights weights(args.Require("model"));
  Runtime rt(&weights);
  rt.SetCacheLimit(4ULL << 30U);
  Dit dit(rt, ResolveAttentionPath(args.Get("attention", "generic"), D::kHeadDim));
  dit.Load();
  rt.Synchronize();
  const double load_s = Seconds(t_load);
  std::cout << "dit: loaded " << (rt.WeightBytes() >> 20) << " MiB in " << load_s << " s\n";

  std::vector<GateResult> results;
  std::ostringstream info;  // informative numbers (JSON members)
  const auto add_info = [&](const std::string& key, const std::string& json) {
    info << (info.tellp() > 0 ? ",\n    " : "") << "\"" << key << "\": " << json;
  };
  add_info("load_s", Num(load_s));
  add_info("t_source", "\"" + t_source + "\"");
  add_info("schedule_source", "\"" + schedule_source + "\"");
  if (schedule_vs_reference)
    add_info("host_schedule_vs_reference_max_abs", Num(*schedule_vs_reference));
  if (t_first) {
    add_info("t_first", Num(*t_first));
    add_info("t_last", Num(*t_last));
  }

  // ---- rope tables: the reference's (matched input), cross-checked with ours
  RopeTables rope;
  std::string rope_source;
  if (ref.Has("dit.rope.cos") && ref.Has("dit.rope.sin")) {
    rope.rows = total;
    rope.cos = TailRows(ref.Read("dit.rope.cos"), total, D::kHeadDim, "dit.rope.cos");
    rope.sin = TailRows(ref.Read("dit.rope.sin"), total, D::kHeadDim, "dit.rope.sin");
    rope_source = "reference dit.rope.{cos,sin}";
  }
  {
    RopeTables ours;
    std::string ours_source = "host DitRopeTables()";
    try {
      ours = DitRopeTables(PositionIds(layout));
    } catch (const std::logic_error&) {
      ours = ideogram46_dit_oracle::Tables(ideogram46_dit_oracle::TextToImagePositions(
          n_text, layout.grid_h, layout.grid_w));
      ours_source = "test oracle (host positions unavailable)";
    }
    if (rope_source.empty()) {
      rope = ours;
      rope_source = ours_source;
    } else {
      add_info("rope_cos_vs_reference", StatJson(Compare(ours.cos, rope.cos)));
      add_info("rope_sin_vs_reference", StatJson(Compare(ours.sin, rope.sin)));
      add_info("rope_ours_source", "\"" + ours_source + "\"");
    }
  }
  add_info("rope_source", "\"" + rope_source + "\"");

  // ---- inputs with matched dit.cond
  DitInputs inputs;
  std::string cond_source;
  if (ref.Has("enc.features")) {
    const auto f = HeadRows(ref.Read("enc.features"), n_text, D::kLlmFeatures, "enc.features");
    const auto features = rt.Upload(f, n_text, D::kLlmFeatures);
    inputs = dit.Prepare(layout, features, nullptr, rope);
    cond_source = "ours (Prepare on enc.features)";
  } else {
    inputs.layout = layout;
    inputs.rope_cos = rt.UploadF32(rope.cos, total, D::kHeadDim);
    inputs.rope_sin = rt.UploadF32(rope.sin, total, D::kHeadDim);
  }
  if (ref.Has("dit.cond")) {
    const auto c = HeadRows(ref.Read("dit.cond"), n_text, D::kHidden, "dit.cond");
    if (inputs.cond.data) {
      const auto ours = rt.Download(inputs.cond);
      add_info("prepare_cond_vs_reference", StatJson(Compare(ours, c)));
    }
    inputs.cond = rt.Upload(c, n_text, D::kHidden);
    cond_source = "reference dit.cond (matched)";
  }
  add_info("cond_source", "\"" + cond_source + "\"");
  const bool have_cond = inputs.cond.data != nullptr;

  // ---- adaln
  // Ours from t (compared with the reference's dit.t_emb / dit.adaln and
  // their .last extras); the reference's adaln is the matched input of G7.
  Matrix adaln_first, adaln_last;
  std::string adaln_first_source = "none", adaln_last_source = "none";
  if (t_first) {
    for (const bool last : {false, true}) {
      const std::string suffix = last ? ".last" : "";
      const fs::path dir = out_dir / (last ? "dumps-adaln-last" : "dumps-adaln");
      Matrix ours;
      {
        StageDump scratch(dir, {"dit.t_emb", "dit.adaln"});
        StageObserver observer{&scratch};
        ours = dit.Adaln(last ? *t_last : *t_first, &observer);
      }
      (last ? adaln_last : adaln_first) = ours;
      (last ? adaln_last_source : adaln_first_source) = "ours";
      const DumpCase mine(dir);
      for (const char* name : {"dit.t_emb", "dit.adaln"}) {
        const std::string ref_name = std::string(name) + suffix;
        if (ref.Has(ref_name))
          add_info(std::string(name + 4) + suffix + "_vs_reference",
                   StatJson(Compare(mine.Read(name).f32, ref.Read(ref_name).f32)));
      }
    }
  }
  if (ref.Has("dit.adaln")) {
    adaln_first = rt.Upload(ref.Read("dit.adaln").f32, 1, D::kAdalnDim);
    adaln_first_source = "reference dit.adaln";
  }
  if (ref.Has("dit.adaln.last")) {
    adaln_last = rt.Upload(ref.Read("dit.adaln.last").f32, 1, D::kAdalnDim);
    adaln_last_source = "reference dit.adaln.last";
  }
  add_info("adaln_first_source", "\"" + adaln_first_source + "\"");
  add_info("adaln_last_source", "\"" + adaln_last_source + "\"");

  const auto image_slice = [&](const std::vector<float>& v, int cols) {
    return std::vector<float>(v.end() - static_cast<std::ptrdiff_t>(n_img) * cols, v.end());
  };

  // ---- G7
  if (wants("g7")) {
    struct Case {
      int layer;
      std::string tag;
    };
    for (const Case& c : {Case{0, ""}, Case{16, ""}, Case{33, ""}, Case{16, ".last"}}) {
      char name[32];
      std::snprintf(name, sizeof name, "dit.block%02d", c.layer);
      const std::string in = std::string(name) + ".in" + c.tag;
      const std::string out = std::string(name) + ".out" + c.tag;
      GateResult g{"G7:" + std::string(name + 4) + c.tag, "not-run", "{}"};
      const Matrix& adaln = c.tag.empty() ? adaln_first : adaln_last;
      if (!ref.Has(in) || !ref.Has(out) || !have_cond || !adaln.data) {
        g.detail = "{\"missing\": \"" + in + "/" + out + "/cond/adaln\"}";
        results.push_back(g);
        continue;
      }
      const auto x = TailRows(ref.Read(in), total, D::kHidden, in);
      const auto want = TailRows(ref.Read(out), total, D::kHidden, out);
      const auto t0 = std::chrono::steady_clock::now();
      const auto got = rt.Download(dit.Block(c.layer, rt.Upload(x, total, D::kHidden), adaln,
                                             inputs));
      const double block_s = Seconds(t0);
      const auto all = Compare(got, want);
      const auto img = Compare(image_slice(got, D::kHidden), image_slice(want, D::kHidden));
      const bool pass = all.nonfinite == 0 && all.rel_l2 <= 0.01 && img.rel_l2 <= 0.01;
      g.status = pass ? "pass" : "fail";
      g.detail = "{\"all_tokens\": " + StatJson(all) + ", \"image_tokens\": " + StatJson(img) +
                 ", \"threshold_rel_l2\": 0.01, \"adaln\": \"" +
                 (c.tag.empty() ? adaln_first_source : adaln_last_source) +
                 "\", \"block_s\": " + Num(block_s) + "}";
      std::cout << g.id << " " << g.status << " rel_l2 all=" << Num(all.rel_l2)
                << " image=" << Num(img.rel_l2) << " (<= 0.01)\n";
      results.push_back(g);
    }
  }

  // ---- G8
  if (wants("g8")) {
    struct Step {
      std::string id, z, v, tag;
      std::optional<double> t;
    };
    for (const Step& s : {Step{"G8:first", "sample.z.12", "dit.v.first", "", t_first},
                          Step{"G8:last", "sample.z.01", "dit.v.last", ".last", t_last}}) {
      GateResult g{s.id, "not-run", "{}"};
      // Cases B-D carry no sample.z.12: the first step's z is the noise.
      const std::string z_name =
          s.z == "sample.z.12" && !ref.Has(s.z) ? std::string("sample.noise") : s.z;
      if (!ref.Has(z_name) || !ref.Has(s.v) || !have_cond || !s.t) {
        g.detail = "{\"missing\": \"" + s.z + "/" + s.v + "/cond/t\"}";
        results.push_back(g);
        continue;
      }
      const auto z = TailRows(ref.Read(z_name), n_img, D::kInChannels, z_name);
      const auto want = TailRows(ref.Read(s.v), n_img, D::kInChannels, s.v);
      StageDump dump(out_dir / "dumps-step", {"dit.tokens0"});
      StageObserver observer{&dump};
      const auto t0 = std::chrono::steady_clock::now();
      const auto got = rt.Download(dit.Velocity(inputs, rt.UploadF32(z, n_img, D::kInChannels),
                                                *s.t, {}, s.tag.empty() ? &observer : nullptr,
                                                s.tag));
      const double step_s = Seconds(t0);
      const auto st = Compare(got, want);
      const bool pass = st.nonfinite == 0 && st.rel_l2 <= 0.03 && st.cosine >= 0.9995;
      g.status = pass ? "pass" : "fail";
      g.detail = "{\"velocity_image_tokens\": " + StatJson(st) +
                 ", \"threshold\": {\"rel_l2\": 0.03, \"cosine\": 0.9995}, \"t\": " + Num(*s.t) +
                 ", \"step_s\": " + Num(step_s) + "}";
      std::cout << g.id << " " << g.status << " rel_l2=" << Num(st.rel_l2)
                << " cosine=" << Num(st.cosine) << " (<= 0.03, >= 0.9995), " << step_s
                << " s\n";
      results.push_back(g);
      if (s.tag.empty() && ref.Has("dit.tokens0")) {
        dump.WriteManifest();
        const auto o = DumpCase(out_dir / "dumps-step").Read("dit.tokens0");
        const auto r = TailRows(ref.Read("dit.tokens0"), total, D::kHidden, "dit.tokens0");
        add_info("tokens0_vs_reference", StatJson(Compare(o.f32, r)));
      }
    }
  }

  // ---- every step with matched z (diagnostic): z_k = sample.z.{N-k}, the
  // reference velocity recovered as (z_{k+1} - z_k) / delta_k in double.
  if (wants("steps")) {
    GateResult g{"steps", "not-run", "{}"};
    const int n = static_cast<int>(schedule.size());
    bool have = have_cond && n > 0;
    for (int k = 0; have && k <= n; ++k) {
      char name[24];
      std::snprintf(name, sizeof name, "sample.z.%02d", n - k);
      have = ref.Has(name) || (k == 0 && ref.Has("sample.noise"));
    }
    if (!have) {
      g.detail = "{\"missing\": \"sample.z.* or cond or schedule\"}";
    } else {
      const auto z_at = [&](int k) {
        char name[24];
        std::snprintf(name, sizeof name, "sample.z.%02d", n - k);
        return TailRows(ref.Read(ref.Has(name) ? std::string(name) : std::string("sample.noise")),
                        n_img, D::kInChannels, name);
      };
      std::string rows;
      double worst_rel = 0, worst_cos = 1;
      auto z = z_at(0);
      for (int k = 0; k < n; ++k) {
        const auto next = z_at(k + 1);
        const float t = static_cast<float>(schedule[k].t), s = static_cast<float>(schedule[k].s);
        const double delta = static_cast<double>(s) - static_cast<double>(t);
        std::vector<float> want(z.size());
        for (std::size_t i = 0; i < z.size(); ++i)
          want[i] = static_cast<float>((static_cast<double>(next[i]) - z[i]) / delta);
        const auto got = rt.Download(dit.Velocity(inputs, rt.UploadF32(z, n_img, D::kInChannels),
                                                  t, {}, nullptr, ".step"));
        const auto st = Compare(got, want);
        worst_rel = std::max(worst_rel, st.rel_l2);
        worst_cos = std::min(worst_cos, st.cosine);
        rows += std::string(k ? ", " : "") + "{\"k\": " + std::to_string(k) + ", \"t\": " + Num(t) +
                ", \"rel_l2\": " + Num(st.rel_l2) + ", \"cosine\": " + Num(st.cosine) + "}";
        std::printf("steps: k=%2d t=%.6g rel_l2=%.4e cosine=%.6f\n", k, t, st.rel_l2, st.cosine);
        z = next;
      }
      g.status = worst_rel <= 0.03 && worst_cos >= 0.9995 ? "pass" : "fail";
      g.detail = "{\"informative\": \"G8 thresholds applied to every step\", \"worst_rel_l2\": " +
                 Num(worst_rel) + ", \"worst_cosine\": " + Num(worst_cos) + ", \"per_step\": [" +
                 rows + "]}";
    }
    results.push_back(g);
  }

  // ---- 12-step loop on the replayed noise
  if (wants("loop")) {
    GateResult g{"loop", "not-run", "{}"};
    if (!have_cond || schedule.empty()) {
      g.detail = "{\"missing\": \"cond or host schedule\"}";
    } else {
      const auto noise = rt.UploadF32(TailRows(noise_ref, n_img, D::kInChannels, "sample.noise"),
                                      n_img, D::kInChannels);
      const auto t0 = std::chrono::steady_clock::now();
      const auto z = rt.Download(dit.Sample(inputs, noise, schedule, {}));
      const double sample_s = Seconds(t0);
      std::size_t nonfinite = 0;
      for (float v : z)
        nonfinite += !std::isfinite(v);
      std::string vs_ref = "null";
      if (ref.Has("sample.z.00")) {
        const auto r = TailRows(ref.Read("sample.z.00"), n_img, D::kInChannels, "sample.z.00");
        vs_ref = StatJson(Compare(z, r));
      }
      g.status = nonfinite == 0 ? "pass" : "fail";
      g.detail = "{\"steps\": " + std::to_string(schedule.size()) +
                 ", \"nonfinite\": " + std::to_string(nonfinite) + ", \"sample_s\": " +
                 Num(sample_s) + ", \"s_per_step\": " + Num(sample_s / schedule.size()) +
                 ", \"final_z_vs_reference_informative\": " + vs_ref + "}";
      std::cout << "loop " << g.status << ": " << schedule.size() << " steps in " << sample_s
                << " s, nonfinite=" << nonfinite << ", vs sample.z.00 " << vs_ref << "\n";
    }
    results.push_back(g);
  }

  // ---- report
  std::ofstream report(out_dir / "dit-report.json");
  report << "{\n  \"command\": \"dit\",\n  \"case\": \"" << ref.NoteOr("case", "?")
         << "\",\n  \"attention\": \""
         << (dit.attention() == AttentionPath::kFused ? "fused" : "generic")
         << "\",\n  \"layout\": {\"width\": " << width << ", \"height\": " << height
         << ", \"n_text\": " << n_text << ", \"n_img\": " << n_img << "},\n  \"gates\": [";
  bool failed = false, missing = false;
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    failed |= r.status == "fail";
    missing |= r.status == "not-run";
    report << (i ? "," : "") << "\n    {\"id\": \"" << r.id << "\", \"status\": \"" << r.status
           << "\", \"detail\": " << r.detail << "}";
  }
  report << "\n  ],\n  \"info\": {\n    " << info.str() << "\n  }\n}\n";
  std::cout << "dit: report " << (out_dir / "dit-report.json").string() << "\n";
  return failed ? 1 : missing ? 3 : 0;
}

// Self-reference case for plumbing checks of `dit`: our own dumps in the
// layout of tools/reference/capture.py (all rows [1, L, ...] for dit.block*,
// dit.tokens0, dit.rope.*; text rows for enc.features and dit.cond; image
// rows for dit.v.*, sample.*; extras sample.ts and dit.adaln.last), from
// synthetic features and TorchRandn noise. `dit --ref <this>` must then give
// zero distances: it checks the driver, and that the DiT is deterministic.
IDEOGRAM46_PARITY_COMMAND(dit_selfdump, "dit-selfdump",
                          "write a self-reference DiT case (our own dumps) for `dit` (WP4)") {
  const fs::path out_dir = args.Require("out");
  const int width = static_cast<int>(args.GetInt("width", 512));
  const int height = static_cast<int>(args.GetInt("height", 512));
  const int steps_n = static_cast<int>(args.GetInt("steps", 12));
  const auto seed = static_cast<std::uint64_t>(args.GetInt("seed", 42));
  SequenceLayout layout;
  layout.text_tokens = static_cast<int>(args.GetInt("text-tokens", 32));
  layout.grid_h = height / 16;
  layout.grid_w = width / 16;
  const int n_text = layout.text_tokens, n_img = layout.image_tokens();

  Weights weights(args.Require("model"));
  Runtime rt(&weights);
  rt.SetCacheLimit(4ULL << 30U);
  Dit dit(rt, ResolveAttentionPath(args.Get("attention", "generic"), D::kHeadDim));
  dit.Load();

  StageDump dump(out_dir);
  StageObserver observer{&dump};
  std::vector<float> f(static_cast<std::size_t>(n_text) * D::kLlmFeatures);
  {
    const auto n = TorchRandn(f.size(), seed + 1);
    for (std::size_t i = 0; i < f.size(); ++i)
      f[i] = n[i] * 4.0F;
  }
  const auto features = rt.Upload(f, n_text, D::kLlmFeatures);
  dump.WriteF32("enc.features", rt.Download(features), {1, n_text, D::kLlmFeatures});
  RopeTables rope;
  try {
    rope = DitRopeTables(PositionIds(layout));
  } catch (const std::logic_error&) {
    rope = ideogram46_dit_oracle::Tables(
        ideogram46_dit_oracle::TextToImagePositions(n_text, layout.grid_h, layout.grid_w));
  }
  const auto inputs = dit.Prepare(layout, features, nullptr, rope, &observer);
  std::vector<StepPair> steps;
  try {
    steps = Schedule(width, height, steps_n);
  } catch (const std::logic_error&) {
    for (int k = 0; k < steps_n; ++k)  // any decreasing-noise schedule will do here
      steps.push_back({1.0 - 0.999 * k / steps_n, 1.0 - 0.999 * (k + 1) / steps_n});
  }
  std::vector<float> ts;
  for (auto& p : steps) {
    p = {static_cast<float>(p.t), static_cast<float>(p.s)};
    ts.push_back(static_cast<float>(p.t));
    ts.push_back(static_cast<float>(p.s));
  }
  dump.WriteF32("sample.ts", ts, {steps_n, 2});
  dump.WriteF32("dit.adaln.last", rt.Download(dit.Adaln(steps.back().t)), {1, 1, D::kAdalnDim});
  const auto noise = rt.UploadF32(TorchRandn(static_cast<std::size_t>(n_img) * D::kInChannels, seed),
                                  n_img, D::kInChannels);
  const auto z = dit.Sample(inputs, noise, steps, {}, &observer);
  rt.Synchronize();
  dump.Note("case", "self");
  dump.Note("width", std::to_string(width));
  dump.Note("height", std::to_string(height));
  dump.Note("n_text", std::to_string(n_text));
  dump.Note("n_img", std::to_string(n_img));
  dump.Note("n_ref", "0");
  dump.Note("seed", std::to_string(seed));
  dump.WriteManifest();
  std::cout << "dit-selfdump: wrote " << out_dir.string() << " (" << width << "x" << height
            << ", n_text=" << n_text << ", " << steps_n << " steps)\n";
  return 0;
}

// Where a block's time goes: each operation of Dit::Block on layer 16 with
// real weights and random activations, synchronised and timed separately
// (median of --reps, after one warm-up), plus the whole Block(). Default
// sequence: --text-tokens 451 + a 64x64 image grid (case A, 4547 tokens).
IDEOGRAM46_PARITY_COMMAND(dit_profile, "dit-profile",
                          "time the operations of one DiT block (WP4)") {
  const int n_text = static_cast<int>(args.GetInt("text-tokens", 451));
  const int grid = static_cast<int>(args.GetInt("grid", 64));
  const int reps = static_cast<int>(std::max<long long>(1, args.GetInt("reps", 5)));
  const int layer = static_cast<int>(args.GetInt("layer", 16));
  SequenceLayout layout;
  layout.text_tokens = n_text;
  layout.grid_h = layout.grid_w = grid;
  const int total = layout.total_tokens();

  Weights weights(args.Require("model"));
  Runtime rt(&weights);
  rt.SetCacheLimit(4ULL << 30U);
  const auto path = ResolveAttentionPath(args.Get("attention", "generic"), D::kHeadDim);
  Dit model(rt, path);
  model.Load();
  const auto rope = ideogram46_dit_oracle::Tables(
      ideogram46_dit_oracle::TextToImagePositions(n_text, grid, grid));
  DitInputs inputs;
  inputs.layout = layout;
  inputs.rope_cos = rt.UploadF32(rope.cos, total, D::kHeadDim);
  inputs.rope_sin = rt.UploadF32(rope.sin, total, D::kHeadDim);
  const auto x = rt.Upload(TorchRandn(static_cast<std::size_t>(total) * D::kHidden, 5), total,
                           D::kHidden);
  auto adaln_host = TorchRandn(D::kAdalnDim, 6);
  for (auto& v : adaln_host)
    v *= 0.5F;
  const auto adaln = rt.Upload(adaln_host, 1, D::kAdalnDim);

  const std::string p = "transformer.layers." + std::to_string(layer) + ".";
  const float eps = D::kNormEps;
  std::map<std::string, std::vector<double>> times;
  std::vector<std::string> order;
  const auto timed = [&](const std::string& name, auto&& fn) {
    rt.Synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    auto r = fn();
    rt.Synchronize();
    if (!times.contains(name))
      order.push_back(name);
    times[name].push_back(Seconds(t0) * 1e3);
    return r;
  };
  for (int rep = 0; rep <= reps; ++rep) {
    const auto mod = timed("adaln_modulation", [&] { return rt.Linear(adaln, p + "adaln_modulation", true); });
    const auto norm1 = rt.Weight(p + "attention_norm1.weight");
    const auto h = timed("norm1_scale", [&] { return hip::dit::NormScale(rt, x, &norm1, eps, mod, 0, 0); });
    const auto q0 = timed("to_q", [&] { return rt.Linear(h, p + "attention.to_q"); });
    const auto k0 = timed("to_k", [&] { return rt.Linear(h, p + "attention.to_k"); });
    const auto v = timed("to_v", [&] { return rt.Linear(h, p + "attention.to_v"); });
    const auto q = timed("qk_norm_rope_q", [&] {
      return QkNormRope(rt, q0, rt.Weight(p + "attention.norm_q.weight"), inputs.rope_cos,
                        inputs.rope_sin, D::kHeads, eps);
    });
    const auto k = timed("qk_norm_rope_k", [&] {
      return QkNormRope(rt, k0, rt.Weight(p + "attention.norm_k.weight"), inputs.rope_cos,
                        inputs.rope_sin, D::kHeads, eps);
    });
    const auto a = timed("attention", [&] { return Attend(rt, path, q, k, v, D::kHeads, D::kHeadDim); });
    const auto o = timed("to_out", [&] { return rt.Linear(a, p + "attention.to_out.0"); });
    const auto x1 = timed("norm2_gate_add", [&] {
      return hip::dit::NormGateAdd(rt, x, o, rt.Weight(p + "attention_norm2.weight"), eps, mod, D::kHidden);
    });
    const auto ffn_norm1 = rt.Weight(p + "ffn_norm1.weight");
    const auto h2 = timed("ffn_norm1_scale", [&] {
      return hip::dit::NormScale(rt, x1, &ffn_norm1, eps, mod, 2 * D::kHidden, 0);
    });
    const auto f = timed("swiglu_mlp", [&] {
      return rt.GatedMlp(h2, p + "feed_forward.w1.weight", p + "feed_forward.w3.weight",
                         p + "feed_forward.w2.weight");
    });
    (void)timed("ffn_norm2_gate_add", [&] {
      return hip::dit::NormGateAdd(rt, x1, f, rt.Weight(p + "ffn_norm2.weight"), eps, mod, 3 * D::kHidden);
    });
    (void)timed("block_total", [&] { return model.Block(layer, x, adaln, inputs); });
  }
  const auto median = [&](std::vector<double> v) {
    v.erase(v.begin());  // warm-up
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  double parts = 0;
  std::printf("dit-profile: layer %d, %d tokens (%d text + %dx%d), attention %s, median of %d\n",
              layer, total, n_text, grid, grid,
              path == AttentionPath::kFused ? "fused" : "generic", reps);
  for (const auto& name : order) {
    const double ms = median(times[name]);
    if (name != "block_total")
      parts += ms;
    std::printf("  %-20s %9.3f ms\n", name.c_str(), ms);
  }
  std::printf("  %-20s %9.3f ms\n", "sum_of_parts", parts);
  return 0;
}
