// Magic prompt: text, caption and geometry rules. Expected strings and sizes
// were computed with the official lora_magic_prompt.py and magic_prompt.py
// (ideogram-oss/ideogram4.6@8d4685de), Pillow 12 and transformers 5.23.0.
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ideogram46/host/magic_prompt.hpp"
#include "ideogram46/host/tokenizer.hpp"
#include "tests/harness/check.hpp"

namespace {
using namespace gufo::models::ideogram46;
namespace mp = magic_prompt;
using ideogram46_test::Context;

std::string Text(const std::pair<int, int>& size) {
  return std::to_string(size.first) + "x" + std::to_string(size.second);
}
}  // namespace

IDEOGRAM46_CASE(host, magic_json_check) {
  CHECK(mp::IsJsonCaption("{\"a\":1}"));
  CHECK(mp::IsJsonCaption(" \n\t{\"a\":1}"));
  CHECK(!mp::IsJsonCaption("a cat {with braces}"));
  CHECK(!mp::IsJsonCaption(""));
  CHECK(!mp::IsJsonCaption("  "));
}

IDEOGRAM46_CASE(host, magic_turns) {
  CHECK_EQ(mp::LowestTermsAspect(1024, 1024), "1:1");
  CHECK_EQ(mp::LowestTermsAspect(1664, 928), "52:29");
  CHECK_EQ(mp::LowestTermsAspect(2048, 256), "6:1");
  CHECK_EQ(mp::LowestTermsAspect(256, 2048), "1:6");
  CHECK_EQ(mp::TextToImageUserTurn("52:29", "a cat"), "Aspect ratio: 52:29\nPrompt: a cat");
  CHECK_EQ(mp::ChatPrompt("S", "U"),
           "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
           "<|im_start|>assistant\n");
  const std::vector<std::pair<int, int>> sizes{{1024, 768}, {640, 640}};
  const std::vector<int> tokens{2, 1};
  CHECK_EQ(mp::ImageToImageUserTurn("make it red", sizes, tokens),
           "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"
           "<|vision_start|><|image_pad|><|vision_end|>"
           "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 4:3\n  image 2: 1:1\n\n"
           "USER PROMPT:\nmake it red");
  bool rejected = false;
  try {
    (void)mp::ImageToImageUserTurn("a <|image_pad|> b", sizes, tokens);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
}

IDEOGRAM46_CASE(host, magic_brief) {
  CHECK_EQ(mp::ParseBrief(R"({"prompt": "A cat \"x\"\nline"})"), "A cat \"x\"\nline");
  CHECK_EQ(mp::ParseBrief("```json\n{\"prompt\": \"A cat\"}\n```\n"), "A cat");
  CHECK_THROWS(mp::ParseBrief("A cat on a mat."));
  CHECK_THROWS(mp::ParseBrief(R"({"prompt": "cut o)"));
  CHECK_THROWS(mp::ParseBrief(R"({"text": "A cat"})"));
  CHECK_THROWS(mp::ParseBrief(R"({"prompt": "  "})"));
  CHECK_THROWS(mp::ParseBrief(R"(["a"])"));
}

IDEOGRAM46_CASE(host, magic_caption) {
  CHECK_EQ(mp::ParseTextToImageCaption(R"({"aspect_ratio": "1:1", "high_level_description": "Café",
      "compositional_deconstruction": {"background": "wall", "elements": [
        {"desc": "a cat", "bbox": [1, 2, 3, 4], "type": "obj"},
        {"color_palette": ["#FFFFFF"], "text": "HI", "desc": "sign", "extra": 1.50, "type": "text"},
        "loose"]}})"),
           "{\"high_level_description\":\"Café\",\"compositional_deconstruction\":{"
           "\"background\":\"wall\",\"elements\":[{\"type\":\"obj\",\"desc\":\"a cat\"},"
           "{\"type\":\"text\",\"text\":\"HI\",\"desc\":\"sign\",\"color_palette\":[\"#FFFFFF\"],"
           "\"extra\":1.50},\"loose\"]}}");
  CHECK_THROWS(mp::ParseTextToImageCaption("no json"));
}

IDEOGRAM46_CASE(host, magic_instruction) {
  CHECK_EQ(mp::ParseInstructionCaption(R"({"target_canvas": {"aspect_ratio": "1:1"},
      "instruction_caption": {"style_that_stay_the_same": [], "note": "dropped",
        "content_change_instructions": [{"desc": "red hat", "type": "add", "bbox": [1]}],
        "high_level_instruction": "Add a hat"}})"),
           "{\"instruction_caption\":{\"high_level_instruction\":\"Add a hat\","
           "\"content_change_instructions\":[{\"type\":\"add\",\"desc\":\"red hat\"}],"
           "\"style_that_stay_the_same\":[]}}");
  CHECK_THROWS(mp::ParseInstructionCaption(R"({"prompt": "x"})"));
  CHECK_THROWS(mp::ParseInstructionCaption(R"({"instruction_caption": "x"})"));
}

IDEOGRAM46_CASE(host, magic_sizes) {
#include "tests/fixtures/host/magic_sizes.inc"
  for (const auto& c : kCases) {
    const auto thumbnail = mp::ThumbnailSize(c[0], c[1]);
    CHECK_EQ(Text(thumbnail), Text({c[2], c[3]}));
    CHECK_EQ(Text(mp::ProcessorSize(thumbnail.first, thumbnail.second)), Text({c[4], c[5]}));
  }
}

IDEOGRAM46_CASE(host, magic_positions) {
  constexpr auto P = mp::kImagePadId;
  const auto text = mp::TextPositions(std::vector<std::int32_t>{5, 6, 7}, {});
  CHECK(text.prompt == (std::vector<Position3>{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}}));
  CHECK_EQ(text.next, 3);
  // start, 2x3 image, end: the text continues at start + max(2, 3).
  const std::vector<ReferenceGrid> grid{{2, 3}};
  const auto one = mp::TextPositions(std::vector<std::int32_t>{5, P, P, P, P, P, P, 6}, grid);
  CHECK(one.prompt == (std::vector<Position3>{
                          {0, 0, 0}, {1, 1, 1}, {1, 1, 2}, {1, 1, 3}, {1, 2, 1}, {1, 2, 2},
                          {1, 2, 3}, {4, 4, 4}}));
  CHECK_EQ(one.next, 5);
  CHECK_THROWS(mp::TextPositions(std::vector<std::int32_t>{5, P, P, 6}, grid));
  CHECK_THROWS(mp::TextPositions(std::vector<std::int32_t>{5, 6}, grid));
}

IDEOGRAM46_CASE(host, tokenizer_decode) {
  const auto model = std::filesystem::path(Context::ModelOrSkip());
  const Tokenizer tokenizer(model / "tokenizer" / "tokenizer.json");
  for (const std::string s : {"A cat", "  two  spaces\n\n\ttab", "Café 東京 \xF0\x9F\x90\x88",
                              "{\"prompt\":\"x\"}"})
    CHECK_EQ(tokenizer.Decode(tokenizer.Encode(s)), s);
  // Special tokens are dropped, the other added tokens are kept.
  CHECK_EQ(tokenizer.Decode(tokenizer.Encode("<|im_start|>a<think>b<|im_end|>")), "a<think>b");
}
