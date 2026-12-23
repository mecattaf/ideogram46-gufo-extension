// ideogram46_parity sample: one full request through the Pipeline with
// optional stage dumps and replayed noise (owner WP1, then the integrator).
//
//   sample --model M --prompt TEXT [--width --height --steps --seed] --out DIR
//   sample --model M --case B --prompts tests/fixtures/prompts.json [--ref REF/B] --out DIR
//   sample --model M --case D --prompts ... --ref REF/D --out DIR        (edit case)
//   sample ... --images a.png,b.png                                      (reference images)
//
// --case reads prompt, size, steps and seed from the fixture file (explicit
// flags still win). --ref DIR replays DIR/sample.noise.npy (unless
// --noise-file is given) and copies the case id into the dump notes. --dump
// or --only writes stage dumps (format ideogram46-stage-dump/1) beside
// image.png; --repeat N runs the same request N times on one pipeline and
// reports each run's metrics (the first includes the weight upload).
// Reference images (edits, WP10): --images lists PNG or JPEG files in order;
// otherwise a case's "references" are read relative to --ref-root, or to the
// parent of --ref (the reference dump root, e.g. "B/image.png").
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <memory>
#include <sstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/host/image_io.hpp"
#include "ideogram46/pipeline.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tools/parity/parity.hpp"

namespace {

struct CaseSpec {
  std::string prompt;
  int width{1024}, height{1024}, steps{0};
  std::uint64_t seed{0};
  std::vector<std::string> references;  // relative to the reference dump root
};

std::vector<std::uint8_t> ReadBytes(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read the image " + file.filename().string());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

CaseSpec ReadCase(const std::filesystem::path& file, const std::string& id) {
  std::ifstream in(file, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read the prompts file " + file.filename().string());
  std::stringstream ss;
  ss << in.rdbuf();
  const auto root = gufo::json::parse(ss.str());
  const auto* cases = root.find("cases");
  const auto* c = cases && cases->is_object() ? cases->find(id) : nullptr;
  if (!c || !c->is_object())
    throw std::invalid_argument("no case " + id + " in " + file.filename().string());
  CaseSpec spec;
  spec.prompt = c->member_str("prompt");
  spec.width = static_cast<int>(c->member_double("width", 1024));
  spec.height = static_cast<int>(c->member_double("height", 1024));
  spec.steps = static_cast<int>(c->member_double("steps", 0));
  spec.seed = static_cast<std::uint64_t>(c->member_double("seed", 0));
  if (const auto* refs = c->find("references"); refs && refs->is_array())
    for (const auto& r : refs->items())
      spec.references.push_back(r.str());
  if (spec.prompt.empty())
    throw std::invalid_argument("case " + id + " has no prompt");
  return spec;
}

}  // namespace

IDEOGRAM46_PARITY_COMMAND(sample, "sample",
                          "generate one image: --model (--prompt | --case --prompts) [--width "
                          "--height --steps --seed --ref --ref-root --images --noise-file --out "
                          "--dump --only --attention --repeat]") {
  using namespace gufo::models::ideogram46;
  CaseSpec spec;
  const std::string case_id = args.Get("case");
  if (!case_id.empty())
    spec = ReadCase(args.Get("prompts", "tests/fixtures/prompts.json"), case_id);
  if (args.Has("prompt"))
    spec.prompt = args.Require("prompt");
  if (spec.prompt.empty())
    throw std::invalid_argument("give --prompt or --case");

  PipelineOptions options;
  options.model_root = args.Require("model");
  options.attention = args.Get("attention", "auto");
  Pipeline pipeline(options);
  gufo::ext::ImageRequest request;
  request.prompt = spec.prompt;
  request.width = static_cast<int>(args.GetInt("width", spec.width));
  request.height = static_cast<int>(args.GetInt("height", spec.height));
  request.steps = static_cast<int>(args.GetInt("steps", spec.steps));
  request.seed = static_cast<std::uint64_t>(args.GetInt("seed", static_cast<long long>(spec.seed)));
  std::vector<std::filesystem::path> images;
  if (args.Has("images")) {
    for (const auto& f : args.GetList("images"))
      images.emplace_back(f);
  } else if (!spec.references.empty()) {
    std::filesystem::path root = args.Get("ref-root");
    if (root.empty() && args.Has("ref")) {
      auto ref = std::filesystem::path(args.Get("ref")).lexically_normal();
      if (ref.filename().empty())
        ref = ref.parent_path();  // a trailing separator
      root = ref.parent_path();
    }
    if (root.empty())
      throw std::invalid_argument("case " + case_id +
                                  " has reference images: give --ref or --ref-root");
    for (const auto& r : spec.references)
      images.push_back(root / r);
  }
  for (const auto& f : images) {
    const auto bytes = ReadBytes(f);
    request.images.push_back(DecodeImage(bytes));
  }
  const std::filesystem::path out = args.Get("out", ".");
  std::filesystem::create_directories(out);

  GenerateExtras extras;
  if (args.Has("noise-file"))
    extras.noise_file = args.Get("noise-file");
  else if (args.Has("ref"))
    extras.noise_file = std::filesystem::path(args.Get("ref")) / "sample.noise.npy";

  const int repeat = static_cast<int>(args.GetInt("repeat", 1));
  if (repeat < 1)
    throw std::invalid_argument("--repeat must be at least 1");
  for (int run = 0; run < repeat; ++run) {
    // Dumps only on the first run.
    std::unique_ptr<StageDump> dump;
    if (run == 0 && (args.Has("only") || args.Has("dump"))) {
      dump = std::make_unique<StageDump>(out, args.GetList("only"));
      if (!case_id.empty())
        dump->Note("case", case_id);
    }
    extras.dump = dump.get();
    const auto result = pipeline.Generate(request, {}, extras);
    if (run == 0) {
      const auto png = EncodePng(result.image);
      std::ofstream(out / "image.png", std::ios::binary)
          .write(reinterpret_cast<const char*>(png.data()),
                 static_cast<std::streamsize>(png.size()));
      if (dump)
        dump->RecordFile("image.png", "image.png", "png");
    }
    std::printf(
        "sample: run %d case %s %dx%d refs %zu steps %d seed %llu noise %s: prompt_ms %.1f "
        "denoise_ms %.1f vae_ms %.1f total_ms %.1f resident_weight_bytes %zu\n",
        run, case_id.empty() ? "-" : case_id.c_str(), request.width, request.height,
        request.images.size(),
        result.metrics.steps, static_cast<unsigned long long>(request.seed),
        extras.noise_file ? "file" : "seed", result.metrics.prompt_ms, result.metrics.denoise_ms,
        result.metrics.vae_ms, result.metrics.total_ms, result.metrics.resident_weight_bytes);
    std::fflush(stdout);
  }
  std::cout << "sample: wrote " << (out / "image.png").filename().string() << "\n";
  return 0;
}
