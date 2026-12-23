// Prompt template of the official pipeline (no system prompt):
//   text-to-image: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
//   with references: "<|im_start|>user\n{prompt}<|im_end|>\n"
// Frozen after scaffold-1; implementation owned by WP2.
#pragma once

#include <string>
#include <string_view>

#include "ideogram46/host/tokenizer.hpp"
#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46 {

std::string ApplyTemplate(std::string_view prompt, bool has_references);

/// Template + Encode. Throws std::invalid_argument (HTTP 400) when the result
/// exceeds TextConfig::kMaxTokens or is empty.
TokenIds TokenizePrompt(const Tokenizer& tokenizer, std::string_view prompt,
                        bool has_references);

}  // namespace gufo::models::ideogram46
