// Qwen3-VL-8B vision tower (visual.*) for the magic prompt of an edit: turns a
// reference image into the embeddings and the three deepstack features that
// the text encoder's first layers add. The LoRA is applied to each projection's
// output, as in the text encoder (magic_prompt_lora.hpp).
#pragma once

#include <array>
#include <map>
#include <string>

#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"
#include "ideogram46/host/resize.hpp"
#include "ideogram46/host/types.hpp"
#include "ideogram46/loader/magic_prompt_files.hpp"

namespace gufo::models::ideogram46::hip {

/// One image's tokens, row by row over the merged 2x2 patches.
struct VisionTokens {
  Matrix embeds;                    // [count, 4096] BF16
  std::array<Matrix, 3> deepstack;  // [count, 4096] BF16, after blocks 8, 16 and 24
  ReferenceGrid grid;
  int count() const { return grid.tokens(); }
};

class VisionTower {
public:
  /// Uploads the tower and its LoRA. `files` must outlive the tower.
  VisionTower(Runtime& rt, const MagicPromptFiles& files);

  /// One token per 32x32 pixels.
  static ReferenceGrid Grid(const RgbImage& image);
  /// `image` as magic_prompt::PrepareReference returns it.
  VisionTokens Encode(const RgbImage& image);

private:
  const Matrix& W(const std::string& name) const;
  Matrix Linear(const Matrix& x, const std::string& prefix);
  Matrix Norm(const Matrix& x, const std::string& prefix);
  Matrix Merge(const Matrix& x, const std::string& prefix, bool norm_after_merge);

  Runtime& rt_;
  const MagicPromptFiles& files_;
  std::map<std::string, Matrix> weights_;
  std::map<std::string, LoraPair> lora_;
};

// HIP kernels (vision_ops.hip).
void VisionLayerNorm(Runtime& rt, const Matrix& x, const Matrix& weight, const Matrix& bias,
                     Matrix& out, float eps);
void VisionGeluTanhInplace(Runtime& rt, Matrix& x);  // the blocks' MLP
void VisionGeluErfInplace(Runtime& rt, Matrix& x);   // the mergers
void VisionQkvSplitRope(Runtime& rt, const Matrix& qkv, const Matrix& cos_tab,
                        const Matrix& sin_tab, Matrix& q_hm, Matrix& k_hm, Matrix& v_hm,
                        int seq_len, int heads, int head_dim);
void VisionAttention(Runtime& rt, const Matrix& q_hm, const Matrix& k_hm, const Matrix& v_hm,
                     Matrix& out, int seq_len, int heads, int head_dim);

}  // namespace gufo::models::ideogram46::hip
