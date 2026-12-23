// Request validation (decision D13) and reference-size snapping (owner WP2).
//
// The size rules intersect D13 with _check_image_size and check_sizes of
// ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d
// (pipeline_ideogram4_6.py, Apache-2.0); SnapReferenceSize translates
// _snap_reference_size and the reference checks translate
// _check_reference_sizes. Every failure is std::invalid_argument (HTTP 400)
// and nothing here touches the device or keeps state between requests.
#include "ideogram46/host/request.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {
namespace {

// Ideogram4_6PipelineConfig defaults.
constexpr int kModelMinSide = 256;
constexpr int kModelMaxSide = 8192;
constexpr long long kModelMaxPixels = 4096LL * 4096LL;
constexpr double kModelMaxAspect = 6.0;
constexpr long long kMaxReferencePixels = 4096LL * 4096LL;
constexpr int kRefPixelsPerSide = VaeConfig::kPixelsPerRefToken;  // 32

bool ValidUtf8(std::string_view s) {
  std::size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    std::size_t len = 0;
    std::uint32_t cp = 0;
    if (c < 0x80) {
      ++i;
      continue;
    }
    if ((c & 0xe0) == 0xc0) {
      len = 2;
      cp = c & 0x1f;
    } else if ((c & 0xf0) == 0xe0) {
      len = 3;
      cp = c & 0x0f;
    } else if ((c & 0xf8) == 0xf0) {
      len = 4;
      cp = c & 0x07;
    } else {
      return false;
    }
    if (i + len > s.size())
      return false;
    for (std::size_t k = 1; k < len; ++k) {
      const auto cc = static_cast<unsigned char>(s[i + k]);
      if ((cc & 0xc0) != 0x80)
        return false;
      cp = (cp << 6) | (cc & 0x3f);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
        cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
      return false;
    i += len;
  }
  return true;
}

// _check_image_size (model limits) for a reference image after snapping.
bool ModelSizeOk(int width, int height) {
  const int lo = std::min(width, height);
  const int hi = std::max(width, height);
  return lo >= kModelMinSide && hi <= kModelMaxSide &&
         static_cast<long long>(width) * height <= kModelMaxPixels &&
         !(static_cast<double>(hi) > kModelMaxAspect * static_cast<double>(lo));
}

std::string Size(int width, int height) {
  return std::to_string(width) + "x" + std::to_string(height);
}

}  // namespace

int ResolveSteps(int requested) {
  if (requested == 0)
    return SamplerConfig::kDefaultSteps;
  if (requested < SamplerConfig::kMinSteps || requested > SamplerConfig::kMaxSteps)
    throw std::invalid_argument("steps must be 0 (default " +
                                std::to_string(SamplerConfig::kDefaultSteps) + ") or in [" +
                                std::to_string(SamplerConfig::kMinSteps) + ", " +
                                std::to_string(SamplerConfig::kMaxSteps) + "]");
  return requested;
}

std::pair<int, int> SnapReferenceSize(int width, int height) {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("reference image size must be positive, got " + Size(width, height));
  // scale = min(1.0, (max_reference_pixels / float(width * height)) ** 0.5)
  const double area = static_cast<double>(width) * static_cast<double>(height);
  const double scale =
      std::min(1.0, std::pow(static_cast<double>(kMaxReferencePixels) / area, 0.5));
  // max(32, int(side * scale) // 32 * 32)
  const auto snap = [&](int side) {
    const auto scaled = static_cast<long long>(static_cast<double>(side) * scale);
    return static_cast<int>(
        std::max<long long>(kRefPixelsPerSide, scaled / kRefPixelsPerSide * kRefPixelsPerSide));
  };
  return {snap(width), snap(height)};
}

void ValidateRequest(const ext::ImageRequest& request, bool edits_enabled) {
  using L = RequestLimits;
  if (request.prompt.empty())
    throw std::invalid_argument("prompt must not be empty");
  if (!ValidUtf8(request.prompt))
    throw std::invalid_argument("prompt must be valid UTF-8");
  const int w = request.width;
  const int h = request.height;
  if (w % L::kSideMultiple || h % L::kSideMultiple || w < L::kMinSide || h < L::kMinSide ||
      w > L::kMaxSide || h > L::kMaxSide || static_cast<long long>(w) * h > L::kMaxPixels)
    throw std::invalid_argument("width and height must be multiples of " +
                                std::to_string(L::kSideMultiple) + " in [" +
                                std::to_string(L::kMinSide) + ", " + std::to_string(L::kMaxSide) +
                                "], got " + Size(w, h));
  if (static_cast<double>(std::max(w, h)) > kModelMaxAspect * static_cast<double>(std::min(w, h)))
    throw std::invalid_argument("aspect ratio of " + Size(w, h) +
                                " exceeds the model's 6:1 limit");
  (void)ResolveSteps(request.steps);
  if (!request.negative_prompt.empty() ||
      (request.guidance_scale && *request.guidance_scale > 1.0F))
    throw std::invalid_argument("Ideogram 4.6 dev is guidance-distilled: negative_prompt and "
                                "guidance_scale above 1 are not supported");
  if (!request.loras.empty())
    throw std::invalid_argument("Ideogram 4.6 does not accept LoRA adapters");
  if (request.init_image || request.mask || request.strength != 1)
    throw std::invalid_argument("image-to-image and inpainting are not supported");
  if (request.background == ext::ImageBackground::kTransparent)
    throw std::invalid_argument("transparent backgrounds are not supported");
  if (request.images.empty())
    return;
  if (!edits_enabled)
    throw std::invalid_argument("reference images (edits) are not supported");
  if (static_cast<int>(request.images.size()) > L::kMaxReferences)
    throw std::invalid_argument("at most " + std::to_string(L::kMaxReferences) +
                                " reference images are supported");
  // _check_reference_sizes: each snapped size within the model limits, and
  // the references together at most max_reference_tokens.
  long long tokens = 0;
  for (std::size_t i = 0; i < request.images.size(); ++i) {
    const auto& image = request.images[i];
    if (image.width <= 0 || image.height <= 0 ||
        image.rgba.size() != static_cast<std::size_t>(image.width) *
                                 static_cast<std::size_t>(image.height) * 4U)
      throw std::invalid_argument("reference image " + std::to_string(i) + " is malformed");
    const auto [sw, sh] = SnapReferenceSize(image.width, image.height);
    if (!ModelSizeOk(sw, sh))
      throw std::invalid_argument("reference image " + std::to_string(i) + " (" +
                                  Size(image.width, image.height) + " before resizing) is " +
                                  Size(sw, sh) +
                                  ", outside the model's sizes: each side 256 to 8192, at most "
                                  "4096x4096 pixels and an aspect ratio of at most 6:1");
    tokens += static_cast<long long>(sw / kRefPixelsPerSide) * (sh / kRefPixelsPerSide);
  }
  if (tokens > L::kMaxReferenceTokens)
    throw std::invalid_argument(std::to_string(request.images.size()) +
                                " reference image(s) need " + std::to_string(tokens) +
                                " tokens; at most " + std::to_string(L::kMaxReferenceTokens) +
                                " are supported");
  // The 0.1.0 envelope for references (D13 applied to edits, WP10): each
  // snapped reference within the output size bounds, and reference plus
  // output tokens at most those of the largest output (2048x2048, 16,384), so
  // an edit never runs a larger VAE encode or a longer DiT sequence than the
  // largest text-to-image request, whose memory was measured. The model
  // itself allows references up to 4096x4096 pixels and 20,480 tokens.
  constexpr long long kMaxSequenceImageTokens =
      L::kMaxPixels / (VaeConfig::kPixelsPerToken * VaeConfig::kPixelsPerToken);
  for (std::size_t i = 0; i < request.images.size(); ++i) {
    const auto& image = request.images[i];
    const auto [sw, sh] = SnapReferenceSize(image.width, image.height);
    if (sw > L::kMaxSide || sh > L::kMaxSide || static_cast<long long>(sw) * sh > L::kMaxPixels)
      throw std::invalid_argument("reference image " + std::to_string(i) + " is " +
                                  Size(sw, sh) + " after snapping to multiples of 32; " +
                                  "ideogram46 0.1.0 accepts references up to " +
                                  std::to_string(L::kMaxSide) + " pixels per side and " +
                                  Size(L::kMaxSide, L::kMaxSide) +
                                  " pixels in total: resize it first");
  }
  const long long image_tokens = static_cast<long long>(w / VaeConfig::kPixelsPerToken) *
                                 (h / VaeConfig::kPixelsPerToken);
  if (tokens + image_tokens > kMaxSequenceImageTokens)
    throw std::invalid_argument(
        std::to_string(request.images.size()) + " reference image(s) (" +
        std::to_string(tokens) + " tokens) and a " + Size(w, h) + " output (" +
        std::to_string(image_tokens) + " tokens) exceed ideogram46 0.1.0's " +
        std::to_string(kMaxSequenceImageTokens) +
        " image tokens per request: use smaller references or a smaller output");
}

}  // namespace gufo::models::ideogram46
