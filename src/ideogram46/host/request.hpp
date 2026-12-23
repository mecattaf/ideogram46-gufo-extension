// Request validation for 0.1.0 (decision D13) and reference-size snapping.
// Everything here runs before any device work; failures throw
// std::invalid_argument, which the host answers with HTTP 400. Frozen after
// scaffold-1; WP2 implements.
#pragma once

#include <gufo/ext/image.hpp>
#include <utility>

namespace gufo::models::ideogram46 {

/// Size, steps, prompt, references and unsupported fields (negative_prompt,
/// guidance, init_image, mask, LoRAs). `edits_enabled` admits references.
void ValidateRequest(const ext::ImageRequest& request, bool edits_enabled);

/// Steps after resolving 0 to the default (12).
int ResolveSteps(int requested);

/// The official _snap_reference_size: downscale to at most the area limit,
/// floor each side to a multiple of 32, never upscale. Returns (width, height).
std::pair<int, int> SnapReferenceSize(int width, int height);

}  // namespace gufo::models::ideogram46
