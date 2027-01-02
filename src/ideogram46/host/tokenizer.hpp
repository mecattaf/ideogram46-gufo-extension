// Qwen2-family byte-level BPE tokenizer read from tokenizer/tokenizer.json
// (NFC normalizer, Split regex + ByteLevel pre-tokenizer, BPE, added tokens).
// Encode matches HF `tokenizers` with add_special_tokens=False: added tokens
// spelled inside the text are matched as single ids. Frozen after scaffold-1;
// implementation owned by WP2.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46 {

class Tokenizer {
public:
  /// `tokenizer_json` is the path of tokenizer/tokenizer.json. Throws
  /// std::runtime_error on a missing or unsupported file.
  explicit Tokenizer(const std::filesystem::path& tokenizer_json);
  ~Tokenizer();
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;

  TokenIds Encode(std::string_view text) const;
  /// Id of a vocabulary or added token; throws std::out_of_range if absent.
  std::int32_t TokenId(std::string_view token) const;
  /// The bytes the ids stand for, as HF decode(skip_special_tokens=True):
  /// special tokens are left out, and ids without a token are ignored. The
  /// result can end inside a UTF-8 sequence when `ids` does.
  std::string Decode(std::span<const std::int32_t> ids) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::ideogram46
