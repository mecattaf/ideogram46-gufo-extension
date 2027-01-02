// See magic_prompt.hpp. "ref" below is ideogram-oss/ideogram4.6@8d4685de
// (Apache-2.0), src/ideogram4/.
#include "ideogram46/host/magic_prompt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gufo/ext/json.hpp>
#include <numeric>
#include <stdexcept>

namespace gufo::models::ideogram46::magic_prompt {
namespace {

constexpr int kReferenceMaxSide = 1024;   // ref lora_magic_prompt.REFERENCE_MAX_SIDE_PX
constexpr int kMaxAspectQuotient = 6;     // ref lora_magic_prompt.MAX_ASPECT_QUOTIENT
constexpr int kProcessorFactor = 32;      // patch_size 16 x merge_size 2
constexpr double kMinPixels = 65536;      // processor_config.json size.shortest_edge
constexpr std::string_view kSpace = " \t\n\v\f\r";

std::string_view Strip(std::string_view text) {
  const auto begin = text.find_first_not_of(kSpace);
  if (begin == std::string_view::npos)
    return {};
  return text.substr(begin, text.find_last_not_of(kSpace) - begin + 1);
}

// ref magic_prompt._strip_code_fences
std::string_view StripCodeFences(std::string_view text) {
  text = Strip(text);
  if (!text.starts_with("```"))
    return text;
  const auto first_line = text.find('\n');
  text = first_line == std::string_view::npos ? std::string_view{} : text.substr(first_line + 1);
  const auto last_line = text.rfind('\n');
  const auto begin = last_line == std::string_view::npos ? 0 : last_line + 1;
  if (Strip(text.substr(begin)) == "```")
    text = text.substr(0, begin);
  return Strip(text);
}

json::Value ParseObject(std::string_view response, const char* what) {
  json::Value value;
  try {
    value = json::parse(StripCodeFences(response));
  } catch (const std::runtime_error&) {
    value = {};
  }
  if (!value.is_object())
    throw std::runtime_error(std::string("ideogram46 magic prompt: the model did not return ") +
                             what + "; try another seed or send a JSON caption");
  return value;
}

// json.dumps(..., ensure_ascii=False, separators=(",", ":"))
std::string Minified(const json::Value& value) {
  return value.dump(json::Value::Numbers::kAsParsed);
}

// The members of `object` named in `order`, then (if `keep_others`) the rest.
json::Value Ordered(const json::Value& object, std::span<const std::string_view> order,
                    bool keep_others) {
  auto out = json::Value::object();
  for (const auto key : order)
    if (const auto* value = object.find(std::string(key)))
      out.append_member(std::string(key), *value);
  if (keep_others)
    for (const auto& [key, value] : object.members())
      if (std::find(order.begin(), order.end(), key) == order.end())
        out.append_member(key, value);
  return out;
}

}  // namespace

bool IsJsonCaption(std::string_view prompt) { return Strip(prompt).starts_with('{'); }

// ref lora_magic_prompt.lowest_terms_aspect
std::string LowestTermsAspect(int width, int height) {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("image size must be positive");
  if (width > static_cast<long long>(kMaxAspectQuotient) * height)
    return std::to_string(kMaxAspectQuotient) + ":1";
  if (height > static_cast<long long>(kMaxAspectQuotient) * width)
    return "1:" + std::to_string(kMaxAspectQuotient);
  const int divisor = std::gcd(width, height);
  return std::to_string(width / divisor) + ":" + std::to_string(height / divisor);
}

// chat_template.jinja with a system and a user message and
// add_generation_prompt=True.
std::string ChatPrompt(std::string_view system, std::string_view user) {
  std::string out = "<|im_start|>system\n";
  out.append(system).append("<|im_end|>\n<|im_start|>user\n");
  out.append(user).append("<|im_end|>\n<|im_start|>assistant\n");
  return out;
}

// ref lora_magic_prompt.text_to_image_user_turn
std::string TextToImageUserTurn(std::string_view aspect_ratio, std::string_view text) {
  std::string out = "Aspect ratio: ";
  return out.append(aspect_ratio).append("\nPrompt: ").append(text);
}

// The image parts as chat_template.jinja renders them (each pad repeated once
// per merged patch, Qwen3VLProcessor), then
// ref lora_magic_prompt.image_to_image_user_text.
std::string ImageToImageUserTurn(std::string_view prompt,
                                 std::span<const std::pair<int, int>> reference_sizes,
                                 std::span<const int> image_tokens) {
  if (reference_sizes.size() != image_tokens.size())
    throw std::logic_error("ideogram46 magic prompt: one token count per reference expected");
  for (const auto placeholder : {kImagePad, std::string_view("<|video_pad|>")})
    if (prompt.find(placeholder) != std::string_view::npos)
      throw std::invalid_argument("the prompt must not contain " + std::string(placeholder));
  std::string out;
  for (const int count : image_tokens) {
    out.append("<|vision_start|>");
    for (int i = 0; i < count; ++i)
      out.append(kImagePad);
    out.append("<|vision_end|>");
  }
  out.append("REFERENCE IMAGE ASPECT RATIOS:\n");
  for (std::size_t i = 0; i < reference_sizes.size(); ++i) {
    if (i)
      out.push_back('\n');
    out.append("  image " + std::to_string(i + 1) + ": " +
               LowestTermsAspect(reference_sizes[i].first, reference_sizes[i].second));
  }
  return out.append("\n\nUSER PROMPT:\n").append(prompt);
}

// ref lora_magic_prompt.parse_brief
std::string ParseBrief(std::string_view response) {
  const auto brief = ParseObject(response, "a JSON brief").member_str("prompt");
  if (Strip(brief).empty())
    throw std::runtime_error(
        "ideogram46 magic prompt: the model returned no brief; try another seed or send a JSON "
        "caption");
  return brief;
}

// ref lora_magic_prompt.parse_text_to_image_caption: strip_aspect_ratio_and_bboxes
// followed by order_element_keys.
std::string ParseTextToImageCaption(std::string_view response) {
  constexpr std::array<std::string_view, 5> kElementOrder{"type", "bbox", "text", "desc",
                                                          "color_palette"};
  const auto caption = ParseObject(response, "a JSON caption");
  auto out = json::Value::object();
  for (const auto& [key, value] : caption.members()) {
    if (key == "aspect_ratio")
      continue;
    const auto* elements = value.find("elements");
    if (key != "compositional_deconstruction" || !elements || !elements->is_array()) {
      out.append_member(key, value);
      continue;
    }
    auto list = json::Value::array();
    for (const auto& element : elements->items()) {
      if (!element.is_object()) {
        list.push_back(element);
        continue;
      }
      auto kept = json::Value::object();
      for (const auto& [name, member] : element.members())
        if (name != "bbox")
          kept.append_member(name, member);
      list.push_back(Ordered(kept, kElementOrder, true));
    }
    auto composition = json::Value::object();
    for (const auto& [name, member] : value.members())
      composition.append_member(name, name == "elements" ? list : member);
    out.append_member(key, std::move(composition));
  }
  return Minified(out);
}

// ref magic_prompt.extract_instruction_caption: target_canvas is dropped, the
// output size is the request's.
std::string ParseInstructionCaption(std::string_view response) {
  constexpr std::array<std::string_view, 5> kCaptionOrder{
      "high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
      "style_change_instructions", "style_that_stay_the_same"};
  constexpr std::array<std::string_view, 2> kEntryOrder{"type", "desc"};
  const auto answer = ParseObject(response, "a JSON edit specification");
  const auto* caption = answer.find("instruction_caption");
  if (!caption || !caption->is_object())
    throw std::runtime_error(
        "ideogram46 magic prompt: the model returned no instruction_caption; try another seed or "
        "send a JSON caption");
  const auto known = Ordered(*caption, kCaptionOrder, false);
  auto ordered = json::Value::object();
  for (const auto& [key, value] : known.members()) {
    if (!value.is_array()) {
      ordered.append_member(key, value);
      continue;
    }
    auto list = json::Value::array();
    for (const auto& entry : value.items())
      list.push_back(entry.is_object() ? Ordered(entry, kEntryOrder, false) : entry);
    ordered.append_member(key, std::move(list));
  }
  auto out = json::Value::object();
  out.append_member("instruction_caption", std::move(ordered));
  return Minified(out);
}

// Pillow's Image.thumbnail((1024, 1024)), which ref
// lora_magic_prompt.shrink_reference calls for larger images.
std::pair<int, int> ThumbnailSize(int width, int height) {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("image size must be positive");
  if (std::max(width, height) <= kReferenceMaxSide)
    return {width, height};
  const double aspect = static_cast<double>(width) / height;
  const double side = kReferenceMaxSide;
  // The neighbour of `exact` whose aspect ratio is nearest, the lower on ties.
  const auto nearest = [](double exact, auto error) {
    const double lower = std::floor(exact), upper = std::ceil(exact);
    return std::max(1, static_cast<int>(error(lower) <= error(upper) ? lower : upper));
  };
  if (1.0 >= aspect)
    return {nearest(side * aspect, [&](double n) { return std::abs(aspect - n / side); }),
            kReferenceMaxSide};
  return {kReferenceMaxSide, nearest(side / aspect, [&](double n) {
            return n == 0 ? 0.0 : std::abs(aspect - side / n);
          })};
}

// transformers' smart_resize (Qwen2VLImageProcessor) with factor 32. The
// processor's upper limit (16.8 million pixels) is never reached after
// ThumbnailSize.
std::pair<int, int> ProcessorSize(int width, int height) {
  const auto rounded = [](double side) {  // Python's round(): half to even
    return static_cast<int>(std::nearbyint(side / kProcessorFactor)) * kProcessorFactor;
  };
  int w = std::max(kProcessorFactor, rounded(width));
  int h = std::max(kProcessorFactor, rounded(height));
  if (static_cast<double>(w) * h < kMinPixels) {
    const double beta = std::sqrt(kMinPixels / (static_cast<double>(width) * height));
    const auto up = [&](int side) {
      return static_cast<int>(std::ceil(side * beta / kProcessorFactor)) * kProcessorFactor;
    };
    w = up(width);
    h = up(height);
  }
  return {w, h};
}

// ref lora_magic_prompt.shrink_reference and the processor's resize, both
// bicubic. The reference also stores a shrunk image as JPEG (quality 90)
// before the model reads it; that step is left out.
RgbImage PrepareReference(const RgbImage& image) {
  const auto [tw, th] = ThumbnailSize(image.width, image.height);
  const auto [w, h] = ProcessorSize(tw, th);
  const bool shrink = tw != image.width || th != image.height;
  RgbImage out = shrink ? ResizeBicubic(image, tw, th) : image;
  if (w != tw || h != th)
    out = ResizeBicubic(out, w, h);
  return out;
}

// transformers' Qwen3VLModel.get_rope_index for one sequence with images:
// an image's tokens are at (start, start + row, start + column) and the text
// after it continues from the largest position + 1.
Positions TextPositions(std::span<const std::int32_t> ids, std::span<const ReferenceGrid> grids) {
  Positions out;
  out.prompt.reserve(ids.size());
  std::size_t image = 0;
  for (std::size_t i = 0; i < ids.size();) {
    if (grids.empty() || ids[i] != kImagePadId) {
      out.prompt.push_back({out.next, out.next, out.next});
      ++out.next;
      ++i;
      continue;
    }
    if (image == grids.size())
      throw std::logic_error("ideogram46 magic prompt: more image tokens than references");
    const auto& grid = grids[image++];
    const auto count = static_cast<std::size_t>(grid.tokens());
    if (count == 0 || count > ids.size() - i ||
        std::any_of(ids.begin() + static_cast<std::ptrdiff_t>(i),
                    ids.begin() + static_cast<std::ptrdiff_t>(i + count),
                    [](std::int32_t id) { return id != kImagePadId; }))
      throw std::logic_error("ideogram46 magic prompt: image tokens do not match the reference");
    for (int row = 0; row < grid.grid_h; ++row)
      for (int col = 0; col < grid.grid_w; ++col)
        out.prompt.push_back({out.next, out.next + row, out.next + col});
    out.next += std::max(grid.grid_h, grid.grid_w);
    i += count;
  }
  if (image != grids.size())
    throw std::logic_error("ideogram46 magic prompt: fewer image tokens than references");
  return out;
}

}  // namespace gufo::models::ideogram46::magic_prompt
