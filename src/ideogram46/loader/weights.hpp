// Weight catalogue of an Ideogram 4.6 dev diffusers directory: probes the
// directory, validates every config.json against config.hpp, maps the
// safetensors files and indexes their tensors. No device work. Frozen after
// scaffold-1; weights.cpp is owned by WP3.
//
// Tensor names: "transformer.<name>" (both shards), "text_encoder.<name>"
// (language_model.* only; visual.* is not indexed), "vae.<name>".
#ifndef GUFO_MODELS_IDEOGRAM46_WEIGHTS_HPP_
#define GUFO_MODELS_IDEOGRAM46_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::ideogram46 {

enum class WeightDtype : std::uint8_t { kBF16, kF32 };

struct Weight {
  std::vector<int> shape;
  WeightDtype dtype{WeightDtype::kBF16};
  const char* data{nullptr};  // inside the read-only mapping
  std::size_t offset{0};      // byte offset in the file
  std::size_t bytes{0};
  std::uint32_t file{0};      // index into Weights::Files()
  bool bf16() const { return dtype == WeightDtype::kBF16; }
  std::size_t numel() const {
    std::size_t n = 1;
    for (int d : shape)
      n *= static_cast<std::size_t>(d);
    return n;
  }
};

/// One mapped safetensors file, in the shape WeightUpload expects.
struct WeightFile {
  const void* data{nullptr};
  std::size_t size{0};
  platform::PlatformFile handle{platform::kInvalidFile};
  std::filesystem::path path;
};

json::Value ReadJson(const std::filesystem::path& path);

class Weights {
public:
  /// Throws std::runtime_error with a reason when the directory is not the
  /// pinned Ideogram 4.6 dev layout.
  explicit Weights(const std::filesystem::path& root);
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  const Weight& Get(std::string_view name) const;
  bool Contains(std::string_view name) const;
  std::vector<std::pair<std::string_view, const Weight*>> Group(std::string_view prefix) const;
  std::size_t GroupBytes(std::string_view prefix) const;
  /// Host float copy of a (small) tensor, BF16 or F32 on disk.
  std::vector<float> ReadFloat(std::string_view name) const;
  void Prefetch(std::string_view prefix) const;

  std::span<const WeightFile> Files() const { return files_; }
  const std::filesystem::path& Root() const { return root_; }
  std::filesystem::path TokenizerJson() const { return root_ / "tokenizer" / "tokenizer.json"; }

private:
  void Load(const std::filesystem::path& path, const std::string& prefix,
            bool text_encoder);
  void LoadDirectory(const std::filesystem::path& dir, const std::string& filename,
                     const std::string& prefix, bool text_encoder);

  std::filesystem::path root_;
  std::vector<std::shared_ptr<platform::ReadOnlyMappedFile>> mappings_;
  std::vector<WeightFile> files_;
  std::map<std::string, Weight, std::less<>> weights_;
};

}  // namespace gufo::models::ideogram46

#endif
