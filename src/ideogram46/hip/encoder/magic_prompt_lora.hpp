// The official magic prompt on the pipeline's own text encoder: rewrites a
// plain prompt into the JSON caption the image model was trained on.
//
// The LoRA is added to each projection's output (B(A(x)) * scale, as PEFT and
// the reference's HookedLora compute it) and never merged, so the text
// encoder's weights stay as they are and need no backup.
//
// Text-to-image takes two calls (brief, then caption), an edit one call that
// also reads the reference images through the vision tower. Everything the
// expansion needs loads on first use and stays resident.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <gufo/ext/image.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/hip/encoder/text_ops.hpp"
#include "ideogram46/host/magic_prompt.hpp"
#include "ideogram46/host/tokenizer.hpp"
#include "ideogram46/loader/magic_prompt_files.hpp"

namespace gufo::models::ideogram46::hip {

/// One adapted projection: A [rank, in] and B [out, rank], FP32.
struct LoraPair {
  Matrix a;
  Matrix b;
};

/// A checkpoint tensor in device memory, row-major in its own dtype; the
/// first dimension gives the rows (a vector is one row). The copy is
/// asynchronous.
Matrix UploadTensor(Runtime& rt, const Weight& weight);
LoraPair UploadLora(Runtime& rt, const MagicPromptFiles& files, const std::string& layer);

// Kernels (magic_prompt_ops.hip).
/// out = bf16(out + scale * B(A(x))), x in FP32.
void AddLora(Runtime& rt, const Matrix& x_f32, const LoraPair& lora, float scale, Matrix& out);
/// bf16(bf16(silu(gate)) * up).
Matrix GatedProduct(Runtime& rt, const Matrix& gate, const Matrix& up);
/// FP32 logits of one hidden row.
std::vector<float> Logits(Runtime& rt, const Matrix& hidden, const Matrix& lm_head);

class VisionTower;
struct VisionTokens;

/// What one call generated. `complete` is false when it ran out of tokens.
struct Generated {
  TokenIds ids;
  bool complete{false};
};

/// Receives a named intermediate (the parity driver; null otherwise).
using MagicPromptProbe = std::function<void(std::string_view name, const Matrix& value)>;

class MagicPromptGenerator {
public:
  /// `files` and `tokenizer` must outlive the generator. No device work.
  MagicPromptGenerator(Runtime& rt, const MagicPromptFiles& files, const Tokenizer& tokenizer);
  ~MagicPromptGenerator();

  /// The JSON caption for `prompt`. Throws std::invalid_argument for a prompt
  /// that cannot be expanded, ext::ImageResourceError when the device lacks
  /// memory, and std::runtime_error when the model's answer is unusable. The
  /// text encoder must be loaded.
  std::string Expand(const std::string& prompt, int width, int height,
                     std::span<const ext::ImageBuffer> images, std::uint64_t seed,
                     const ext::CancellationCheck& cancelled);

  /// One call; `images` are the encoded references in prompt order.
  Generated Generate(const TokenIds& ids, std::span<const VisionTokens> images,
                     std::uint64_t seed, const ext::CancellationCheck& cancelled);

  std::size_t ResidentBytes() const;

  void SetGreedy() { sampling_.temperature = 0; }             // parity driver
  void SetProbe(MagicPromptProbe probe) { probe_ = std::move(probe); }  // parity driver

private:
  struct Layer {
    LoraPair q, k, v, o, gate, up, down;
  };
  struct Cache;

  void Load(bool vision, int prompt_tokens);
  Matrix Project(const Matrix& x, const Matrix& x_f32, const std::string& name,
                 const LoraPair& lora);
  Matrix Forward(Matrix h, Cache& cache, std::span<const VisionTokens> images,
                 std::span<const int> image_rows, const ext::CancellationCheck& cancelled);
  std::string Answer(const Generated& generated) const;

  Runtime& rt_;
  const MagicPromptFiles& files_;
  const Tokenizer& tokenizer_;
  SamplingConfig sampling_;
  MagicPromptProbe probe_;
  std::vector<Layer> layers_;
  Matrix lm_head_;
  std::unique_ptr<VisionTower> vision_;
};

/// One draw: temperature, then the top_k largest, then the smallest set whose
/// probability reaches top_p (transformers' order). Greedy at temperature 0.
std::int32_t SampleToken(std::span<const float> logits, const SamplingConfig& config,
                         double uniform);

}  // namespace gufo::models::ideogram46::hip
