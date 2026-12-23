// G1: tokenizer and prompt template against the official _tokenize with the
// snapshot's tokenizer (HF tokenizers 0.23.1 / transformers 5.23.0), 240
// prompts, 0 mismatched ids allowed. Needs GUFO_IDEOGRAM46_MODEL for
// tokenizer/tokenizer.json (the file is not part of this repository).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "ideogram46/host/prompt.hpp"
#include "ideogram46/host/tokenizer.hpp"
#include "tests/harness/check.hpp"
#include "tests/host/host_fixtures.hpp"

namespace {
using namespace gufo::models::ideogram46;
using namespace ideogram46_test;
}  // namespace

IDEOGRAM46_CASE(host, g1_tokenizer) {
  const auto model = std::filesystem::path(Context::ModelOrSkip());
  const auto path = model / "tokenizer" / "tokenizer.json";
  const auto fixture = LoadFixture("g1_tokenizer.json");
  const auto& source = *fixture.find("source");
  CHECK_EQ(Sha256File(path), source.member_str("tokenizer_json_sha256"));
  const Tokenizer tokenizer(path);
  int cases = 0, mismatched_cases = 0, rejected = 0;
  long long ids = 0, mismatched_ids = 0;
  for (const auto& c : fixture.find("cases")->items()) {
    ++cases;
    const auto& prompt = c.find("prompt")->str();
    const bool refs = c.find("has_references")->as_bool();
    const auto* expect_reject = c.find("rejected");
    if (expect_reject && expect_reject->as_bool()) {
      ++rejected;
      bool threw = false;
      try {
        (void)TokenizePrompt(tokenizer, prompt, refs);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      if (!threw) {
        ++mismatched_cases;
        std::printf("case %d: expected a 400 rejection (%d tokens)\n", Int(*c.find("id")),
                    Int(*c.find("token_count")));
      }
      continue;
    }
    const auto& expected = c.find("ids")->items();
    TokenIds got;
    try {
      got = TokenizePrompt(tokenizer, prompt, refs);
    } catch (const std::exception& e) {
      ++mismatched_cases;
      mismatched_ids += static_cast<long long>(expected.size());
      std::printf("case %d (%s): threw %s\n", Int(*c.find("id")), c.member_str("kind").c_str(),
                  e.what());
      continue;
    }
    ids += static_cast<long long>(expected.size());
    long long bad = std::abs(static_cast<long long>(got.size()) -
                             static_cast<long long>(expected.size()));
    for (std::size_t i = 0; i < std::min(got.size(), expected.size()); ++i)
      if (got[i] != Int(expected[i]))
        ++bad;
    if (bad) {
      ++mismatched_cases;
      mismatched_ids += bad;
      std::printf("case %d (%s): %lld mismatched ids (%zu vs %zu)\n", Int(*c.find("id")),
                  c.member_str("kind").c_str(), bad, got.size(), expected.size());
    }
  }
  std::printf("G1: %d prompts (%d rejected as expected), %lld ids, %d mismatched prompts, "
              "%lld mismatched ids\n",
              cases, rejected, ids, mismatched_cases, mismatched_ids);
  CHECK_EQ(cases, 240);
  CHECK_EQ(mismatched_cases, 0);
}

IDEOGRAM46_CASE(host, tokenizer_rejects_other_files) {
  // A tokenizer.json that differs in a way this tokenizer does not implement
  // is refused at load rather than tokenized differently.
  const auto dir = std::filesystem::temp_directory_path() /
                   ("ideogram46-tok-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  // Minimal valid file: the 256 byte-level symbols and one merge.
  std::string vocab;
  {
    // GPT-2 printable mapping as in the tokenizer.
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
      const unsigned cp = printable ? static_cast<unsigned>(b) : 256U + static_cast<unsigned>(n++);
      char buf[16];
      std::snprintf(buf, sizeof buf, "\\u%04x", cp);
      vocab += (vocab.empty() ? "\"" : ",\"") + std::string(buf) + "\":" + std::to_string(b);
    }
    vocab += ",\"ab\":256";
  }
  const auto write = [&](const std::string& name, const std::string& normalizer,
                         const std::string& bpe_extra, const std::string& added) {
    const std::string text =
        "{\"normalizer\":" + normalizer +
        ",\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\","
        "\"pattern\":{\"Regex\":\"\\\\p{L}+|\\\\s+|[^\\\\s\\\\p{L}]+\"},\"behavior\":\"Isolated\","
        "\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,"
        "\"use_regex\":false}]},\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,"
        "\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\",\"fuse_unk\":false,"
        "\"byte_fallback\":false" + bpe_extra + ",\"vocab\":{" + vocab +
        "},\"merges\":[[\"a\",\"b\"]]},\"added_tokens\":[" + added + "]}";
    std::ofstream(dir / name) << text;
    return dir / name;
  };
  const std::string ok_added =
      "{\"id\":300,\"content\":\"<|x|>\",\"single_word\":false,\"lstrip\":false,"
      "\"rstrip\":false,\"normalized\":false,\"special\":true}";
  const auto good = write("good.json", "{\"type\":\"NFC\"}", ",\"ignore_merges\":false", ok_added);
  const Tokenizer t(good);
  // "ab ab<|x|>a": "ab" merges, the space is its own piece, the added token
  // is matched inside the text.
  const auto ids = t.Encode("ab ab<|x|>a");
  CHECK_EQ(ids.size(), 5U);
  CHECK_EQ(ids[0], 256);
  CHECK_EQ(ids[1], 32);
  CHECK_EQ(ids[2], 256);
  CHECK_EQ(ids[3], 300);
  CHECK_EQ(ids[4], 97);
  CHECK_EQ(t.TokenId("<|x|>"), 300);
  CHECK_THROWS(t.TokenId("absent"));
  CHECK_THROWS((void)Tokenizer(write("nfkc.json", "{\"type\":\"NFKC\"}", "", ok_added)));
  CHECK_THROWS((void)Tokenizer(write("ignore.json", "{\"type\":\"NFC\"}", ",\"ignore_merges\":true",
                               ok_added)));
  CHECK_THROWS((void)Tokenizer(write("norm.json", "{\"type\":\"NFC\"}", "",
                               "{\"id\":300,\"content\":\"<|x|>\",\"normalized\":true}")));
  CHECK_THROWS((void)Tokenizer(write("strip.json", "{\"type\":\"NFC\"}", "",
                               "{\"id\":300,\"content\":\"<|x|>\",\"lstrip\":true}")));
  CHECK_THROWS((void)Tokenizer(dir / "missing.json"));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}
