// Probe acceptance (WP1): a directory holding only model_index.json of class
// Ideogram46Pipeline matches; QwenImagePipeline, a missing file and invalid
// JSON do not. No server is started.
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include "ideogram46/probe.hpp"
#include "tests/harness/check.hpp"

namespace {

namespace fs = std::filesystem;
using gufo::models::ideogram46::ProbeIdeogram46;

struct TempDir {
  fs::path path;
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("ideogram46-probe-" + std::to_string(rd()) + "-" +
                                        std::to_string(rd()));
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  void Write(const std::string& name, const std::string& text) const {
    std::ofstream(path / name, std::ios::binary | std::ios::trunc) << text;
  }
};

}  // namespace

IDEOGRAM46_CASE(probe, matches_class) {
  TempDir dir;
  dir.Write("model_index.json",
            R"({"_class_name": "Ideogram46Pipeline", "_diffusers_version": "0.36.0"})");
  CHECK(ProbeIdeogram46(dir.path.string()));
}

IDEOGRAM46_CASE(probe, rejects_other_class) {
  TempDir dir;
  dir.Write("model_index.json", R"({"_class_name": "QwenImagePipeline"})");
  CHECK(!ProbeIdeogram46(dir.path.string()));
  dir.Write("model_index.json", R"({"_class_name": "Ideogram46PipelineX"})");
  CHECK(!ProbeIdeogram46(dir.path.string()));
  dir.Write("model_index.json", R"({"_class_name": "ideogram46pipeline"})");
  CHECK(!ProbeIdeogram46(dir.path.string()));
}

IDEOGRAM46_CASE(probe, rejects_missing_or_invalid) {
  TempDir dir;
  CHECK(!ProbeIdeogram46(dir.path.string()));
  CHECK(!ProbeIdeogram46((dir.path / "absent").string()));
  dir.Write("model_index.json", "{not json");
  CHECK(!ProbeIdeogram46(dir.path.string()));
  dir.Write("model_index.json", R"({"_class_name": 46})");
  CHECK(!ProbeIdeogram46(dir.path.string()));
  // A file, not a directory.
  CHECK(!ProbeIdeogram46((dir.path / "model_index.json").string()));
}
