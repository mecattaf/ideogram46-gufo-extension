// End-to-end text-to-image pipeline: request -> tokens -> features -> sampled
// latents -> RGBA image. Owner: WP1, then the integrator (WP8 wires it).
#pragma once

#include <filesystem>
#include <gufo/ext/image.hpp>
#include <memory>
#include <optional>
#include <string>

namespace gufo::models::ideogram46 {

class StageDump;

struct PipelineOptions {
  std::string model_root;
  std::string attention{"auto"};  // --ideogram46-attention: auto | generic | fused
  bool magic_prompt{false};        // --ideogram46-magic-prompt (T2I brief -> JSON caption)
};

/// Development-only inputs of one call (the parity driver; never set by the
/// serve path).
struct GenerateExtras {
  StageDump* dump{nullptr};                         // frozen stage dumps
  std::optional<std::filesystem::path> noise_file;  // replayed FP32 noise [n_img * 128]
};

class Pipeline {
public:
  /// Maps the weights and the tokenizer and checks the configs; device
  /// components load on the first request.
  explicit Pipeline(PipelineOptions options);
  ~Pipeline();
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  /// Throws std::invalid_argument for requests ValidateRequest rejects,
  /// ext::ImageResourceError when the device cannot hold the request.
  ext::ImageResult Generate(const ext::ImageRequest& request,
                            const ext::CancellationCheck& cancelled,
                            const GenerateExtras& extras = {});
  bool DeviceLost() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::ideogram46
