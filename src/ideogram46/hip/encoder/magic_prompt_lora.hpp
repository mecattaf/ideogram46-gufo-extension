// Magic-prompt LoRA loader, bit-exact RAII merge/restore guard, and
// KV-cached autoregressive text generator for ideogram46 (Stage 1: T2I).
//
// Reads <model_dir>/magic_prompt_lora/:
//   - adapter_config.json        (r=128, lora_alpha=32, scale=0.25)
//   - adapter_model.safetensors  (504 F32 language_model.* A/B tensors)
//   - lm_head.safetensors        (lm_head.weight BF16 [151936, 4096])
//   - generation_config.json     (temperature, top_k, top_p, eos_token_id)
//
// Stage 1 keeps text_encoder.hpp / runtime.hpp / config.hpp untouched and
// handles text-only generation cleanly. Stage 2 will add the Qwen3-VL vision
// tower + 232 visual.* LoRA tensors for edit requests.
#pragma once

#include <cstdint>
#include <functional>
#include <gufo/ext/image.hpp>
#include <span>
#include <string>
#include <vector>

#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

struct MagicPromptGenConfig {
  int max_new_tokens{1024};
  float temperature{0.7F};
  int top_k{20};
  float top_p{0.8F};
  std::uint64_t seed{42};
  std::vector<std::int32_t> eos_token_ids{151645, 151643};
};

struct LoraPairEntry {
  std::string base_weight_name;  // e.g. text_encoder.language_model.layers.0.mlp.down_proj.weight
  std::size_t a_offset{0};       // byte offset in adapter_model.safetensors data section
  std::size_t b_offset{0};
  int rank{0};
  int in_dim{0};
  int out_dim{0};
};

/// Parsed metadata for <model_dir>/magic_prompt_lora/ (no GPU allocations).
struct MagicPromptAssets {
  std::string dir;
  std::string adapter_path;
  std::string lm_head_path;
  float scale{0.25F};
  int rank{128};
  std::vector<LoraPairEntry> lm_pairs;
  std::size_t visual_pair_count{0};
  std::size_t lm_head_offset{0};
  int lm_head_rows{0};
  int lm_head_cols{0};
  std::string t2i_brief_system_prompt;
  std::string t2i_caption_system_prompt;
  std::string edit_system_prompt;
  MagicPromptGenConfig gen_config;

  /// Returns true if magic_prompt_lora/ exists and parses cleanly.
  static bool Load(const std::string& magic_prompt_dir, MagicPromptAssets& out, std::string& error);
};

// HIP kernels (magic_prompt_ops.hip).
void MergeLoraBf16(std::uint16_t* weight_bf16, const float* a_f32, const float* b_f32, int out_dim,
                   int in_dim, int rank, float scale, bool packed, hipStream_t stream);
void ComputeLastTokenLogits(Runtime& rt, const Matrix& last_hidden_bf16, const Matrix& lm_head_bf16,
                            std::vector<float>& logits_host);

/// RAII guard that merges language_model.* LoRA deltas into cached BF16 device
/// weights and restores the exact original BF16 bytes on destruction.
class MagicPromptLoraGuard {
public:
  MagicPromptLoraGuard(Runtime& rt, const MagicPromptAssets& assets);
  ~MagicPromptLoraGuard();
  MagicPromptLoraGuard(const MagicPromptLoraGuard&) = delete;
  MagicPromptLoraGuard& operator=(const MagicPromptLoraGuard&) = delete;

  int MergedCount() const { return static_cast<int>(backups_.size()); }

private:
  struct Backup {
    void* device_ptr{nullptr};
    std::size_t bytes{0};
    void* backup_ptr{nullptr};
  };
  Runtime& rt_;
  std::vector<Backup> backups_;
};

/// Autoregressive text generator using Qwen3-VL-8B language_model.* +
/// MagicPrompt LoRA + lm_head.weight.
class MagicPromptGenerator {
public:
  MagicPromptGenerator(Runtime& rt, const MagicPromptAssets& assets);

  /// Generates new token IDs (excluding prompt_ids and trailing EOS).
  /// When ``image_embeds`` is non-empty, replaces ``<|image_pad|>`` (151655)
  /// token embeddings during prefill and adds ``deepstack[0..2]`` at layers 0..2.
  std::vector<std::int32_t> Generate(std::span<const std::int32_t> prompt_ids,
                                     const MagicPromptGenConfig& cfg,
                                     const ext::CancellationCheck& cancelled,
                                     const Matrix* image_embeds = nullptr,
                                     const Matrix* deepstack = nullptr);

  /// Two-pass official T2I prompt expansion (brief -> minified JSON caption).
  std::string ExpandTextToImage(const std::string& short_prompt, int width, int height,
                                std::uint64_t seed,
                                const std::function<std::vector<std::int32_t>(std::string_view)>& encode,
                                const std::string& tokenizer_json_path,
                                const ext::CancellationCheck& cancelled);

  /// Single-pass official Edit prompt expansion using Qwen3-VL VisionTower.
  std::string ExpandEdit(const std::string& edit_request,
                         std::span<const ext::ImageBuffer> images,
                         const std::string& text_encoder_safetensors_path,
                         std::uint64_t seed,
                         const std::function<std::vector<std::int32_t>(std::string_view)>& encode,
                         const std::string& tokenizer_json_path,
                         const ext::CancellationCheck& cancelled);

private:
  Runtime& rt_;
  const MagicPromptAssets& assets_;
  Matrix lm_head_;
};

}  // namespace gufo::models::ideogram46::hip
