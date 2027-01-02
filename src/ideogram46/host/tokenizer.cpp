// Byte-level BPE tokenizer for the Ideogram 4.6 tokenizer/tokenizer.json
// (owner WP2). Started from flux_klein's tokenizer.cpp
// (accemlcc/flux-klein-gufo-extension@9a4aea23c4fb2aea24344dee3bf9affa72a1d458,
// MIT) and rewritten to reproduce HF `tokenizers` 0.23 with
// add_special_tokens=False, which is what the reference's
// AutoTokenizer.from_pretrained(<snapshot>, subfolder="tokenizer") runs:
//
//   1. Added tokens (all `normalized: false`, no lstrip/rstrip/single_word in
//      this file) are split off the raw text first, leftmost-longest.
//   2. Each remaining segment is NFC-normalised (ICU).
//   3. Split pre-tokenizer, behaviour "Isolated": regex matches and the gaps
//      between them are pieces. The regex is the file's own; Oniguruma's `\s`
//      (U+0009-000D, U+0085, Zs, Zl, Zp) is spelled out as an explicit class
//      so the ICU engine matches exactly the same characters.
//   4. ByteLevel (no prefix space, no regex): bytes to GPT-2 characters.
//   5. BPE with `ignore_merges: false`: lowest merge rank first, ties to the
//      leftmost pair (a heap over a linked list, as tokenizers' Word::merge_all),
//      so long pieces stay O(n log n). No whole-word shortcut.
//
// Anything else in the file (other normalizers, pre-tokenizers, BPE options
// or added-token flags) is refused at load, so a different tokenizer.json
// cannot be tokenized silently in a different way.
#include "ideogram46/host/tokenizer.hpp"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gufo::models::ideogram46 {
namespace {

constexpr std::uintmax_t kMaxTokenizerBytes = 256ULL << 20U;

bool GptPrintable(std::uint32_t b) noexcept {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

void Utf8Append(std::string& out, std::uint32_t cp) {
  if (cp <= 0x7f) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

// GPT-2 byte-to-unicode table (ByteLevel).
const std::array<std::string, 256>& ByteToGpt2Utf8() {
  static const auto kTable = [] {
    std::array<std::string, 256> t;
    std::uint32_t n = 0;
    for (std::uint32_t x = 0; x < 256; ++x) {
      const std::uint32_t cp = GptPrintable(x) ? x : (256 + n++);
      Utf8Append(t[x], cp);
    }
    return t;
  }();
  return kTable;
}

// Bytes of a vocabulary entry: the inverse of ByteToGpt2Utf8 per character.
std::string Gpt2Utf8ToBytes(std::string_view token) {
  static const auto kInverse = [] {
    std::unordered_map<std::string, char> t;
    for (std::size_t b = 0; b < 256; ++b)
      t.emplace(ByteToGpt2Utf8()[b], static_cast<char>(b));
    return t;
  }();
  std::string out;
  for (std::size_t i = 0; i < token.size();) {
    const auto lead = static_cast<unsigned char>(token[i]);
    const std::size_t n = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    const std::string character(token.substr(i, n));
    const auto it = kInverse.find(character);
    if (it == kInverse.end())
      out += character;
    else
      out.push_back(it->second);
    i += n;
  }
  return out;
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    throw std::runtime_error("cannot open " + path.string());
  const auto size = in.tellg();
  if (size <= 0 || static_cast<std::uintmax_t>(size) > kMaxTokenizerBytes)
    throw std::runtime_error("invalid size for " + path.string());
  in.seekg(0);
  std::string out(static_cast<std::size_t>(size), '\0');
  if (!in.read(out.data(), size))
    throw std::runtime_error("cannot read " + path.string());
  return out;
}

[[noreturn]] void Unsupported(const std::string& what) {
  throw std::runtime_error("ideogram46 tokenizer.json: unsupported " + what);
}

const json::Value& Require(const json::Value& parent, const char* key, const char* where) {
  const auto* v = parent.find(key);
  if (!v)
    throw std::runtime_error(std::string("ideogram46 tokenizer.json: missing ") + where + "." + key);
  return *v;
}

// True when `key` is absent, null, false, or (for strings) empty.
bool Unset(const json::Value& parent, const char* key) {
  const auto* v = parent.find(key);
  if (!v || v->is_null())
    return true;
  if (v->is_bool())
    return !v->as_bool();
  if (v->is_string())
    return v->str().empty();
  return false;
}

// Oniguruma's \s for UTF-8 (doc/RE): 0009-000D, 0085, Line_Separator,
// Paragraph_Separator, Space_Separator.
constexpr std::string_view kOnigSpaceMembers = "\\t\\n\\x{0B}\\f\\r\\x{85}\\p{Z}";

// Rewrites \s and \S into explicit classes; everything else is passed
// through. Nested classes and \S inside a class are not used by the Qwen2
// pattern and are refused.
std::string TranslateRegex(std::string_view pattern) {
  std::string out;
  out.reserve(pattern.size() + 64);
  bool in_class = false;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    const char ch = pattern[i];
    if (ch == '\\') {
      if (i + 1 >= pattern.size())
        Unsupported("regex (trailing backslash)");
      const char next = pattern[++i];
      if (next == 's') {
        if (in_class) {
          out.append(kOnigSpaceMembers);
        } else {
          out.push_back('[');
          out.append(kOnigSpaceMembers);
          out.push_back(']');
        }
      } else if (next == 'S') {
        if (in_class)
          Unsupported("regex (\\S inside a character class)");
        out.append("[^");
        out.append(kOnigSpaceMembers);
        out.push_back(']');
      } else {
        out.push_back('\\');
        out.push_back(next);
      }
      continue;
    }
    if (ch == '[') {
      if (in_class)
        Unsupported("regex (nested character class)");
      in_class = true;
      out.push_back(ch);
      // A ']' or '^]' right after '[' is a literal in both engines.
      if (i + 1 < pattern.size() && pattern[i + 1] == '^') {
        out.push_back('^');
        ++i;
      }
      if (i + 1 < pattern.size() && pattern[i + 1] == ']') {
        out.append("\\]");
        ++i;
      }
      continue;
    }
    if (ch == ']' && in_class)
      in_class = false;
    out.push_back(ch);
  }
  if (in_class)
    Unsupported("regex (unterminated character class)");
  return out;
}

struct Merge {
  std::uint32_t rank;
  std::uint32_t new_id;
};

std::uint64_t PairKey(std::uint32_t a, std::uint32_t b) noexcept {
  return (static_cast<std::uint64_t>(a) << 32U) | b;
}

}  // namespace

struct Tokenizer::Impl {
  std::string pattern;  // translated for ICU
  std::unique_ptr<icu::RegexPattern> regex;
  const icu::Normalizer2* nfc{nullptr};
  std::unordered_map<std::string, std::uint32_t> vocab;
  std::unordered_map<std::uint64_t, Merge> merges;
  std::array<std::uint32_t, 256> byte_ids{};
  std::unordered_set<std::uint32_t> special;
  // Added tokens, longest first within one starting byte.
  std::vector<std::pair<std::string, std::uint32_t>> added;
  std::array<bool, 256> added_first{};

  void Load(const json::Value& root);
  void EncodeBpePiece(std::string_view piece, std::vector<std::uint32_t>& out) const;
  void EncodeSegment(std::string_view segment, std::vector<std::uint32_t>& out) const;
  std::vector<std::uint32_t> Encode(std::string_view input) const;
};

void Tokenizer::Impl::Load(const json::Value& root) {
  // Normalizer: NFC only.
  const auto& norm = Require(root, "normalizer", "");
  if (!norm.is_object() || norm.member_str("type") != "NFC")
    Unsupported("normalizer (expected NFC)");

  // Pre-tokenizer: Sequence[Split(Regex, Isolated), ByteLevel(no prefix, no regex)].
  const auto& pre = Require(root, "pre_tokenizer", "");
  const auto* list = pre.find("pretokenizers");
  if (pre.member_str("type") != "Sequence" || !list || !list->is_array() || list->size() != 2)
    Unsupported("pre_tokenizer (expected Sequence of Split and ByteLevel)");
  const auto& split = list->items()[0];
  const auto& byte_level = list->items()[1];
  const auto* split_pattern = split.find("pattern");
  if (split.member_str("type") != "Split" || split.member_str("behavior") != "Isolated" ||
      !Unset(split, "invert") || !split_pattern || !split_pattern->is_object() ||
      split_pattern->member_str("Regex").empty())
    Unsupported("Split pre-tokenizer (expected an Isolated, non-inverted Regex split)");
  if (byte_level.member_str("type") != "ByteLevel" || !Unset(byte_level, "add_prefix_space") ||
      !Unset(byte_level, "use_regex"))
    Unsupported("ByteLevel pre-tokenizer (expected no prefix space and no regex)");
  pattern = TranslateRegex(split_pattern->member_str("Regex"));

  // Model: plain byte-level BPE.
  const auto& model = Require(root, "model", "");
  if (!model.is_object() || model.member_str("type") != "BPE")
    Unsupported("model (expected BPE)");
  if (!Unset(model, "dropout") || !Unset(model, "ignore_merges") ||
      !Unset(model, "byte_fallback") || !Unset(model, "fuse_unk") ||
      !Unset(model, "continuing_subword_prefix") || !Unset(model, "end_of_word_suffix"))
    Unsupported("BPE options (dropout, ignore_merges, byte_fallback, fuse_unk or affixes)");
  const auto& vocab_json = Require(model, "vocab", "model");
  if (!vocab_json.is_object() || vocab_json.empty())
    throw std::runtime_error("ideogram46 tokenizer.json: model.vocab must be a non-empty object");
  vocab.reserve(vocab_json.size() + 64);
  for (const auto& [token, id] : vocab_json.members()) {
    const double v = id.as_double(-1.0);
    if (token.empty() || !id.is_number() || v < 0 || v > 4.0e9 || v != static_cast<double>(static_cast<std::uint32_t>(v)))
      throw std::runtime_error("ideogram46 tokenizer.json: invalid vocab entry");
    vocab.emplace(token, static_cast<std::uint32_t>(v));
  }
  const auto& table = ByteToGpt2Utf8();
  for (std::size_t b = 0; b < 256; ++b) {
    const auto it = vocab.find(table[b]);
    if (it == vocab.end())
      throw std::runtime_error("ideogram46 tokenizer.json: vocab lacks a byte-level symbol");
    byte_ids[b] = it->second;
  }
  const auto& merges_json = Require(model, "merges", "model");
  if (!merges_json.is_array())
    throw std::runtime_error("ideogram46 tokenizer.json: model.merges must be an array");
  merges.reserve(merges_json.size());
  std::uint32_t rank = 0;
  for (const auto& entry : merges_json.items()) {
    std::string a, b;
    if (entry.is_array() && entry.size() == 2 && entry.items()[0].is_string() &&
        entry.items()[1].is_string()) {
      a = entry.items()[0].str();
      b = entry.items()[1].str();
    } else if (entry.is_string()) {
      const auto& s = entry.str();
      const auto space = s.find(' ');
      if (space == std::string::npos || s.find(' ', space + 1) != std::string::npos)
        throw std::runtime_error("ideogram46 tokenizer.json: invalid merge entry");
      a = s.substr(0, space);
      b = s.substr(space + 1);
    } else {
      throw std::runtime_error("ideogram46 tokenizer.json: invalid merge entry");
    }
    const auto ia = vocab.find(a);
    const auto ib = vocab.find(b);
    const auto inew = vocab.find(a + b);
    if (ia == vocab.end() || ib == vocab.end() || inew == vocab.end())
      throw std::runtime_error("ideogram46 tokenizer.json: merge token outside the vocab");
    // The first occurrence of a pair keeps its rank, as tokenizers does.
    merges.emplace(PairKey(ia->second, ib->second), Merge{rank, inew->second});
    ++rank;
  }

  // Added tokens: matched on the raw text, so they must be non-normalised and
  // free of strip/word options.
  if (const auto* list_added = root.find("added_tokens"); list_added && !list_added->is_null()) {
    if (!list_added->is_array())
      throw std::runtime_error("ideogram46 tokenizer.json: added_tokens must be an array");
    for (const auto& item : list_added->items()) {
      const auto content = item.member_str("content");
      const auto* id = item.find("id");
      if (content.empty() || !id || !id->is_number() || id->as_double() < 0)
        throw std::runtime_error("ideogram46 tokenizer.json: invalid added token");
      if (!Unset(item, "normalized") || !Unset(item, "lstrip") || !Unset(item, "rstrip") ||
          !Unset(item, "single_word"))
        Unsupported("added token flags for " + content);
      const auto value = static_cast<std::uint32_t>(id->as_double());
      vocab[content] = value;
      if (!Unset(item, "special"))
        special.insert(value);
      added.emplace_back(content, value);
      added_first[static_cast<unsigned char>(content[0])] = true;
    }
  }
  std::stable_sort(added.begin(), added.end(),
                   [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });

  UErrorCode status = U_ZERO_ERROR;
  regex.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
  if (U_FAILURE(status) || !regex)
    throw std::runtime_error("ideogram46 tokenizer: the pre-tokenizer regex does not compile");
  status = U_ZERO_ERROR;
  nfc = icu::Normalizer2::getNFCInstance(status);
  if (U_FAILURE(status) || !nfc)
    throw std::runtime_error("ideogram46 tokenizer: ICU NFC normalizer unavailable");
}

void Tokenizer::Impl::EncodeBpePiece(std::string_view piece, std::vector<std::uint32_t>& out) const {
  if (piece.empty())
    return;
  // Symbols as a doubly linked list over token ids (tokenizers' Word).
  struct Symbol {
    std::uint32_t id;
    int prev;
    int next;
    bool alive;
  };
  const int n = static_cast<int>(piece.size());
  std::vector<Symbol> sym(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    sym[static_cast<std::size_t>(i)] = {byte_ids[static_cast<unsigned char>(piece[static_cast<std::size_t>(i)])],
                                        i - 1, i + 1 < n ? i + 1 : -1, true};
  struct Candidate {
    std::uint32_t rank;
    int pos;
    std::uint32_t new_id;
  };
  // Min-heap on (rank, pos).
  const auto later = [](const Candidate& a, const Candidate& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> queue(later);
  const auto push = [&](int left) {
    const int right = sym[static_cast<std::size_t>(left)].next;
    if (right < 0)
      return;
    const auto it = merges.find(PairKey(sym[static_cast<std::size_t>(left)].id,
                                        sym[static_cast<std::size_t>(right)].id));
    if (it != merges.end())
      queue.push({it->second.rank, left, it->second.new_id});
  };
  for (int i = 0; i + 1 < n; ++i)
    push(i);
  while (!queue.empty()) {
    const Candidate top = queue.top();
    queue.pop();
    auto& left = sym[static_cast<std::size_t>(top.pos)];
    if (!left.alive || left.next < 0)
      continue;
    auto& right = sym[static_cast<std::size_t>(left.next)];
    const auto it = merges.find(PairKey(left.id, right.id));
    if (it == merges.end() || it->second.new_id != top.new_id)
      continue;  // stale entry
    left.id = top.new_id;
    right.alive = false;
    left.next = right.next;
    if (right.next >= 0)
      sym[static_cast<std::size_t>(right.next)].prev = top.pos;
    if (left.prev >= 0)
      push(left.prev);
    push(top.pos);
  }
  for (int i = 0; i >= 0; i = sym[static_cast<std::size_t>(i)].next)
    out.push_back(sym[static_cast<std::size_t>(i)].id);
}

void Tokenizer::Impl::EncodeSegment(std::string_view segment, std::vector<std::uint32_t>& out) const {
  if (segment.empty())
    return;
  if (segment.size() > static_cast<std::size_t>(INT32_MAX))
    throw std::invalid_argument("ideogram46 tokenizer: text too long");
  UErrorCode status = U_ZERO_ERROR;
  const auto original = icu::UnicodeString::fromUTF8(
      icu::StringPiece(segment.data(), static_cast<std::int32_t>(segment.size())));
  icu::UnicodeString text;
  nfc->normalize(original, text, status);
  if (U_FAILURE(status))
    throw std::runtime_error("ideogram46 tokenizer: NFC normalization failed");
  const auto matcher = std::unique_ptr<icu::RegexMatcher>(regex->matcher(text, status));
  if (U_FAILURE(status) || !matcher)
    throw std::runtime_error("ideogram46 tokenizer: regex matcher failed");
  std::string piece;
  const auto emit = [&](std::int32_t begin, std::int32_t end) {
    if (end <= begin)
      return;
    piece.clear();
    text.tempSubStringBetween(begin, end).toUTF8String(piece);
    EncodeBpePiece(piece, out);
  };
  std::int32_t consumed = 0;
  while (matcher->find(status)) {
    const std::int32_t start = matcher->start(status);
    const std::int32_t end = matcher->end(status);
    if (U_FAILURE(status))
      break;
    emit(consumed, start);  // Isolated: a gap is a piece of its own
    emit(start, end);
    consumed = end;
  }
  if (U_FAILURE(status))
    throw std::runtime_error("ideogram46 tokenizer: regex matching failed");
  emit(consumed, text.length());
}

std::vector<std::uint32_t> Tokenizer::Impl::Encode(std::string_view input) const {
  std::vector<std::uint32_t> result;
  result.reserve(input.size() / 3 + 8);
  std::size_t segment_start = 0;
  std::size_t i = 0;
  while (i < input.size()) {
    const auto first = static_cast<unsigned char>(input[i]);
    const std::pair<std::string, std::uint32_t>* match = nullptr;
    if (added_first[first]) {
      for (const auto& candidate : added) {  // longest first
        const auto& s = candidate.first;
        if (static_cast<unsigned char>(s[0]) == first && input.size() - i >= s.size() &&
            std::memcmp(input.data() + i, s.data(), s.size()) == 0) {
          match = &candidate;
          break;
        }
      }
    }
    if (!match) {
      ++i;
      continue;
    }
    EncodeSegment(input.substr(segment_start, i - segment_start), result);
    result.push_back(match->second);
    i += match->first.size();
    segment_start = i;
  }
  EncodeSegment(input.substr(segment_start), result);
  return result;
}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Tokenizer::Tokenizer(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
  impl_->Load(json::parse(ReadFile(path)));
}

TokenIds Tokenizer::Encode(std::string_view text) const {
  const auto ids = impl_->Encode(text);
  return TokenIds(ids.begin(), ids.end());
}

std::string Tokenizer::Decode(std::span<const std::int32_t> ids) const {
  // Only the magic prompt decodes, a few times per request, so the id -> text
  // direction is looked up here instead of being kept for every process.
  std::unordered_map<std::uint32_t, std::string> text;
  for (const auto id : ids)
    text.emplace(static_cast<std::uint32_t>(id), std::string());
  for (const auto& [token, id] : impl_->vocab)
    if (const auto it = text.find(id); it != text.end() && !impl_->special.contains(id))
      it->second = Gpt2Utf8ToBytes(token);
  std::string out;
  for (const auto id : ids)
    out += text[static_cast<std::uint32_t>(id)];
  return out;
}

std::int32_t Tokenizer::TokenId(std::string_view token) const {
  for (const auto& [s, id] : impl_->added)
    if (s == token)
      return static_cast<std::int32_t>(id);
  if (const auto it = impl_->vocab.find(std::string(token)); it != impl_->vocab.end())
    return static_cast<std::int32_t>(it->second);
  throw std::out_of_range("unknown tokenizer token: " + std::string(token));
}

}  // namespace gufo::models::ideogram46
