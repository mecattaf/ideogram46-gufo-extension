// ideogram46_parity magic-prompt: runs the magic prompt alone and writes what
// the official implementation can be compared with.
//
//   ideogram46_parity magic-prompt --prompt TEXT --out DIR [--model DIR]
//     [--image a.png,b.png] [--width W --height H] [--seed N] [--greedy 1]
//
// Writes caption.json and mp.<name>.<call>.npy for every probed value (prompt
// and generated ids, layer outputs of the prefill, the first logits, the vision
// features; call counts the generations or images) and prints the seconds taken.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"
#include "ideogram46/hip/encoder/text_encoder.hpp"
#include "ideogram46/host/image_io.hpp"
#include "ideogram46/host/tokenizer.hpp"
#include "ideogram46/loader/magic_prompt_files.hpp"
#include "ideogram46/loader/weights.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tools/parity/parity.hpp"

IDEOGRAM46_PARITY_COMMAND(magic, "magic-prompt",
                          "the magic prompt alone: caption, layer outputs, logits") {
  using namespace gufo::models::ideogram46;
  namespace fs = std::filesystem;
  const fs::path model = args.Require("model");
  const fs::path out = args.Require("out");
  fs::create_directories(out);
  const Weights weights(model);
  const Tokenizer tokenizer(weights.TokenizerJson());
  const MagicPromptFiles files(model);
  hip::Runtime rt(&weights);
  hip::TextEncoder encoder(rt);
  encoder.Load();

  std::vector<gufo::ext::ImageBuffer> images;
  if (args.Has("image"))
    for (const auto& path : args.GetList("image")) {
      std::ifstream in(path, std::ios::binary);
      const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in), {}};
      images.push_back(DecodeImage(bytes));
    }
  hip::MagicPromptGenerator magic(rt, files, tokenizer);
  if (args.GetInt("greedy", 0) != 0)
    magic.SetGreedy();
  std::map<std::string, int> calls;
  magic.SetProbe([&](std::string_view name, const hip::Matrix& value) {
    const auto key = std::string(name);
    const auto path = out / ("mp." + key + "." + std::to_string(calls[key]++) + ".npy");
    const std::vector<std::int64_t> shape{value.rows, value.cols};
    WriteNpyF32(path, rt.Download(value), shape);
  });
  const auto start = std::chrono::steady_clock::now();
  const auto caption = magic.Expand(
      args.Require("prompt"), static_cast<int>(args.GetInt("width", 1024)),
      static_cast<int>(args.GetInt("height", 1024)), images,
      static_cast<std::uint64_t>(args.GetInt("seed", 0)), {});
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::ofstream(out / "caption.json", std::ios::binary) << caption;
  std::cout << caption << "\nmagic-prompt: " << seconds << " s, "
            << tokenizer.Encode(caption).size() << " caption tokens\n";
  return 0;
}
