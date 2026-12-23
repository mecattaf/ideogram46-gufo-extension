// Pillow-compatible bicubic resize (Image.resize(..., Image.BICUBIC)) of RGB
// images, for reference preprocessing. Frozen after scaffold-1; WP2 owns.
#pragma once

#include <cstdint>
#include <vector>

namespace gufo::models::ideogram46 {

struct RgbImage {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgb;  // row-major, 3 bytes per pixel
};

RgbImage ResizeBicubic(const RgbImage& image, int width, int height);

}  // namespace gufo::models::ideogram46
