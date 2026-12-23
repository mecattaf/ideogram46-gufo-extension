// Gufo image runner and provider registration of ideogram46 (HIP target).
// Owner: WP1, then the integrator.
#pragma once

#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>
#include <memory>

#include "ideogram46/pipeline.hpp"

namespace gufo::models::ideogram46 {

/// What 0.1.0 accepts beyond text-to-image: reference images (edits, WP10;
/// this branch is merged only if G12 passes). No guidance, negative prompt,
/// image-to-image, inpainting or transparency (D7, D8, D13).
inline constexpr ext::ImageCapabilities kCapabilities{
    .edits = true,
    .transparent_background = false,
    .guidance = false,
    .image_to_image = false,
    .inpainting = false,
};

class Ideogram46Runner final : public ext::ImageRunner {
public:
  explicit Ideogram46Runner(std::unique_ptr<Pipeline> pipeline);
  ext::ImageResult Generate(const ext::ImageRequest& request,
                            const ext::CancellationCheck& is_cancelled) override;
  std::optional<ext::ImageCapabilities> Capabilities() const override;
  void ValidateRequest(const ext::ImageRequest& request) const override;
  bool DeviceLost() const override;

private:
  std::unique_ptr<Pipeline> pipeline_;
};

/// Parses the provider options (--ideogram46-attention); throws
/// std::invalid_argument for unknown values.
PipelineOptions ParseOptions(const ext::ImageRunnerOptions& options);

}  // namespace gufo::models::ideogram46

void ideogram46_provider_register(gufo::ext::Registry& registry);
