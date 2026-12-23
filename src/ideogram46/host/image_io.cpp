// Image decode/encode through Gufo's core codecs (as flux_klein's image.cpp,
// accemlcc/flux-klein-gufo-extension@9a4aea23, MIT). Owner WP2.
#include "ideogram46/host/image_io.hpp"

#include <cstdint>
#include <stdexcept>

namespace gufo::models::ideogram46 {
namespace {

void CheckImage(int width, int height, std::size_t bytes, std::size_t channels) {
  if (width <= 0 || height <= 0 ||
      static_cast<std::uint64_t>(width) * height > core::kMaxImagePixels ||
      bytes != static_cast<std::size_t>(width) * height * channels)
    throw std::invalid_argument("invalid image geometry");
}

}  // namespace

ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.size() > core::kMaxEncodedImageBytes || bytes.size() < 8)
    throw std::invalid_argument("invalid or oversized input image");
  auto image = core::DecodeImageRgba(bytes);
  return {static_cast<int>(image.width), static_cast<int>(image.height), std::move(image.rgba)};
}

std::vector<std::uint8_t> EncodePng(const ext::ImageBuffer& image) {
  CheckImage(image.width, image.height, image.rgba.size(), 4);
  return core::EncodePngRgba(static_cast<std::uint32_t>(image.width),
                             static_cast<std::uint32_t>(image.height), image.rgba);
}

RgbImage ToRgb(const ext::ImageBuffer& image) {
  CheckImage(image.width, image.height, image.rgba.size(), 4);
  RgbImage out{image.width, image.height, {}};
  const std::size_t n = static_cast<std::size_t>(image.width) * image.height;
  out.rgb.resize(n * 3);
  for (std::size_t i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c)
      out.rgb[i * 3 + c] = image.rgba[i * 4 + c];
  return out;
}

ext::ImageBuffer ToRgba(const RgbImage& image) {
  CheckImage(image.width, image.height, image.rgb.size(), 3);
  ext::ImageBuffer out{image.width, image.height, {}};
  const std::size_t n = static_cast<std::size_t>(image.width) * image.height;
  out.rgba.resize(n * 4);
  for (std::size_t i = 0; i < n; ++i) {
    for (int c = 0; c < 3; ++c)
      out.rgba[i * 4 + c] = image.rgb[i * 3 + c];
    out.rgba[i * 4 + 3] = 255;
  }
  return out;
}

}  // namespace gufo::models::ideogram46
