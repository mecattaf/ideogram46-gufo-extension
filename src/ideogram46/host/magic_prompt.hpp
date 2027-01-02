// Text, caption and geometry rules of the official magic prompt (CPU only).
//
// Translated from ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d
// (Apache-2.0), src/ideogram4/lora_magic_prompt.py and magic_prompt.py; the
// image sizes and the 3D positions follow transformers' Qwen2VL image
// processor and Qwen3VLModel.get_rope_index (5.23.0, Apache-2.0). Each
// function names its source in magic_prompt.cpp.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ideogram46/host/resize.hpp"
#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46::magic_prompt {

inline constexpr std::string_view kImagePad = "<|image_pad|>";
inline constexpr std::int32_t kImagePadId = 151655;
// DEFAULT_MAX_NEW_TOKENS: long captions run past 2k tokens.
inline constexpr int kMaxNewTokens = 4096;
// Largest prompt of one call. Ten references of 1024x1024 are 10,240 tokens;
// the request text is at most TextConfig::kMaxTokens and a brief at most
// kMaxNewTokens, plus the system prompt.
inline constexpr int kMaxPromptTokens = 16384;

/// True when the prompt already is a JSON caption: its first character after
/// white space is '{'. Such prompts are never expanded.
bool IsJsonCaption(std::string_view prompt);

/// "W:H" in lowest terms, clamped to 1:6..6:1.
std::string LowestTermsAspect(int width, int height);

/// The chat text of one call, with the assistant turn opened.
std::string ChatPrompt(std::string_view system, std::string_view user);
std::string TextToImageUserTurn(std::string_view aspect_ratio, std::string_view text);
/// `image_tokens[i]` pads for reference i, then the list of the references'
/// original aspect ratios and the edit request. Throws std::invalid_argument
/// when the request itself spells an image or video placeholder.
std::string ImageToImageUserTurn(std::string_view prompt,
                                 std::span<const std::pair<int, int>> reference_sizes,
                                 std::span<const int> image_tokens);

/// The three response parsers. They throw std::runtime_error when the model
/// did not answer with the JSON the next step needs.
std::string ParseBrief(std::string_view response);
std::string ParseTextToImageCaption(std::string_view response);
std::string ParseInstructionCaption(std::string_view response);

/// Size the vision tower sees: at most 1024 pixels on the longest side, then
/// both sides rounded to multiples of 32.
std::pair<int, int> ThumbnailSize(int width, int height);
std::pair<int, int> ProcessorSize(int width, int height);
RgbImage PrepareReference(const RgbImage& image);

/// (t, h, w) position of every prompt token, and the position of the first
/// generated token. Without `grids` this is 0, 1, 2, ... on all three axes.
struct Positions {
  std::vector<Position3> prompt;
  std::int32_t next{0};
};
Positions TextPositions(std::span<const std::int32_t> ids, std::span<const ReferenceGrid> grids);

}  // namespace gufo::models::ideogram46::magic_prompt
