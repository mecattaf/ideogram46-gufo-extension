// PNG encode/decode through Gufo's image codecs, and RGBA/RGB conversions.
// Frozen after scaffold-1; owner WP1 then the integrator.
#pragma once

#include <cstdint>
#include <gufo/ext/image.hpp>
#include <span>
#include <vector>

#include "ideogram46/host/resize.hpp"

namespace gufo::models::ideogram46 {

ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> EncodePng(const ext::ImageBuffer& image);
RgbImage ToRgb(const ext::ImageBuffer& image);  // alpha dropped
ext::ImageBuffer ToRgba(const RgbImage& image);  // alpha 255

}  // namespace gufo::models::ideogram46
