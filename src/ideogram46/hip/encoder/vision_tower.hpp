// Qwen3-VL-8B Vision Tower (visual.*) for ideogram46 MagicPrompt Edit (Stage 2).
//
// Loads the 351 BF16 visual.* tensors directly from
// <model_root>/text_encoder/model.safetensors (leaving loader/weights.cpp
// untouched) and merges the 232 F32 visual.* LoRA tensors (116 pairs) from
// <model_root>/magic_prompt_lora/adapter_model.safetensors on top.
#pragma once

#include <cstdint>
#include <gufo/ext/image.hpp>
#include <map>
#include <string>
#include <vector>

#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip {

struct VisionTokens {
  Matrix embeds;                // [num_tokens, 4096] BF16
  Matrix deepstack[3];          // [num_tokens, 4096] BF16 (after visual blocks 8, 16, 24)
  int merged_h{0};
  int merged_w{0};
  int num_tokens() const { return merged_h * merged_w; }
};

class VisionTower {
public:
  VisionTower(Runtime& rt, const std::string& text_encoder_safetensors_path,
              const std::string& adapter_safetensors_path, float lora_scale);
  ~VisionTower();
  VisionTower(const VisionTower&) = delete;
  VisionTower& operator=(const VisionTower&) = delete;

  /// Encodes one RGB image (resized to multiples of 32, capped to max_pixels).
  VisionTokens Encode(const ext::ImageBuffer& image, int max_pixels = 512 * 512);

private:
  Matrix& W(const std::string& name);
  Matrix LinearBias(const Matrix& x, const std::string& prefix);

  Runtime& rt_;
  std::map<std::string, Matrix> weights_;
};

// HIP kernels (vision_ops.hip).
void VisionLayerNorm(Runtime& rt, const Matrix& x, const Matrix& weight, const Matrix& bias,
                     Matrix& out, float eps);
void VisionGeluTanhInplace(Runtime& rt, Matrix& x);
void VisionAddBiasInplace(Runtime& rt, Matrix& x, const Matrix& bias);
void VisionAddPosEmbedInplace(Runtime& rt, Matrix& x, const Matrix& pos_embed);
void VisionQkvSplitRope(Runtime& rt, const Matrix& qkv, const Matrix& cos_tab,
                        const Matrix& sin_tab, Matrix& q_hm, Matrix& k_hm, Matrix& v_hm,
                        int seq_len, int heads, int head_dim);
void VisionAttention(Runtime& rt, const Matrix& q_hm, const Matrix& k_hm, const Matrix& v_hm,
                     Matrix& out, int seq_len, int heads, int head_dim);
void VisionMerge2x2(Runtime& rt, const Matrix& src, Matrix& dst, int num_patches, int dim);

}  // namespace gufo::models::ideogram46::hip
