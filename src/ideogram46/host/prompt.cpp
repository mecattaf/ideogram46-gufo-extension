// Prompt template and the 2048-token cap (owner WP2). The template is
// Ideogram4_6Pipeline._tokenize of ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d
// (Apache-2.0): the assistant turn is opened only without references.
#include "ideogram46/host/prompt.hpp"

#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {

std::string ApplyTemplate(std::string_view prompt, bool has_references) {
  std::string out = "<|im_start|>user\n";
  out.append(prompt);
  out.append("<|im_end|>\n");
  if (!has_references)
    out.append("<|im_start|>assistant\n");
  return out;
}

TokenIds TokenizePrompt(const Tokenizer& tokenizer, std::string_view prompt,
                        bool has_references) {
  // No prompt above this many bytes can fit 2048 tokens: a token is at most
  // 128 bytes after NFC, and NFC shrinks text by at most a factor of 3
  // (Hangul jamo). Gufo's own 64 KiB cap is stricter; this one bounds work
  // for other callers.
  if (prompt.size() > (1U << 20U))
    throw std::invalid_argument("prompt is longer than 1 MiB");
  auto ids = tokenizer.Encode(ApplyTemplate(prompt, has_references));
  if (ids.empty())
    throw std::invalid_argument("empty prompt");
  if (static_cast<int>(ids.size()) > TextConfig::kMaxTokens)
    throw std::invalid_argument("prompt is " + std::to_string(ids.size()) +
                                " tokens with the template; at most " +
                                std::to_string(TextConfig::kMaxTokens) + " are supported");
  return ids;
}

}  // namespace gufo::models::ideogram46
