// The files of the optional magic prompt: <model>/magic_prompt_lora/ and the
// vision tower (visual.*) of <model>/text_encoder/model.safetensors. CPU only;
// everything is checked here, before any device work: the configuration, the
// system prompts, and name, dtype and shape of every tensor.
#pragma once

#include <cstdint>
#include <filesystem>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ideogram46/loader/weights.hpp"

namespace gufo::models::ideogram46 {

/// Qwen3-VL-8B vision tower (text_encoder/config.json, vision_config).
struct VisionConfig {
  static constexpr int kLayers = 27;
  static constexpr int kHidden = 1152;
  static constexpr int kIntermediate = 4304;
  static constexpr int kHeads = 16;
  static constexpr int kHeadDim = kHidden / kHeads;  // 72
  static constexpr int kPatch = 16;
  static constexpr int kTemporalPatch = 2;
  static constexpr int kMerge = 2;
  static constexpr int kMergedHidden = kHidden * kMerge * kMerge;            // 4608
  static constexpr int kPatchDim = 3 * kTemporalPatch * kPatch * kPatch;     // 1536
  static constexpr int kPositionGrid = 48;                                   // 48 x 48 table
  static constexpr int kDeepstack[3] = {8, 16, 24};
  static constexpr float kNormEps = 1e-6F;
  static constexpr double kRopeTheta = 10000.0;
};

struct ExpectedTensor {
  std::string name;
  std::vector<std::uint64_t> shape;
  safetensors::Dtype dtype{safetensors::Dtype::kBF16};
};
/// The 736 tensors of adapter_model.safetensors: A [rank, in] and B [out, rank]
/// for 252 language-model and 116 vision projections.
std::vector<ExpectedTensor> AdapterTensors(int rank);
/// The 351 visual.* tensors of the text encoder file.
std::vector<ExpectedTensor> VisualTensors();
/// The adapted projections, e.g. "visual.blocks.0.attn.qkv".
std::vector<std::string> AdaptedLayers();
/// Throws std::runtime_error unless the header's tensors whose names start
/// with `prefix` are exactly `expected`.
void CheckTensors(const safetensors::Header& header, const std::vector<ExpectedTensor>& expected,
                  std::string_view prefix, std::string_view file);

/// generation_config.json.
struct SamplingConfig {
  float temperature{0};  // 0: greedy
  int top_k{0};          // 0: off
  float top_p{1};        // 1: off
  std::vector<std::int32_t> eos;
};

class MagicPromptFiles {
public:
  /// Throws std::runtime_error with the reason.
  explicit MagicPromptFiles(const std::filesystem::path& model_root);

  /// "lm_head.weight", "visual.<name>", or the adapter's
  /// "language_model.<layer>.lora_A.weight" and "visual.<layer>.lora_A.weight"
  /// (and lora_B).
  const Weight& Get(std::string_view name) const;
  /// Bytes of the tensors whose names start with `prefix`.
  std::size_t Bytes(std::string_view prefix) const;

  float lora_scale() const { return lora_scale_; }
  const SamplingConfig& sampling() const { return sampling_; }
  const std::string& brief_prompt() const { return brief_prompt_; }
  const std::string& caption_prompt() const { return caption_prompt_; }
  const std::string& edit_prompt() const { return edit_prompt_; }

private:
  void Load(const std::filesystem::path& path, const std::vector<ExpectedTensor>& expected,
            std::string_view prefix, std::size_t strip);

  std::vector<std::shared_ptr<platform::ReadOnlyMappedFile>> mappings_;
  std::map<std::string, Weight, std::less<>> tensors_;
  float lora_scale_{0};
  SamplingConfig sampling_;
  std::string brief_prompt_;
  std::string caption_prompt_;
  std::string edit_prompt_;
};

}  // namespace gufo::models::ideogram46
