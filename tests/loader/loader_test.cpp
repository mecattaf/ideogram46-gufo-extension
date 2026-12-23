// Loader cases (owner WP3). `loader.catalogue` and `loader.real_counts` need
// the official weights (GUFO_IDEOGRAM46_MODEL); the `loader.rejects_*` cases
// build small synthetic directories and need nothing.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/loader/weights.hpp"
#include "tests/harness/check.hpp"

namespace {
using namespace gufo::models::ideogram46;
namespace fs = std::filesystem;

struct Tensor {
  std::string name;
  std::string dtype;            // "BF16", "F32", "I64"
  std::vector<int> shape;
  std::int64_t bytes{-1};       // -1: shape x dtype (a wrong value tests the length check)
};

std::size_t DtypeBytes(const std::string& dtype) { return dtype == "BF16" ? 2 : dtype == "F32" ? 4 : 8; }

void WriteText(const fs::path& path, const std::string& text) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  out << text;
}

// Minimal safetensors writer: 8-byte little-endian header length, JSON
// header padded with spaces to 8 bytes, zero payload.
void WriteSafetensors(const fs::path& path, const std::vector<Tensor>& tensors) {
  std::string header = "{";
  std::size_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    std::size_t n = 1;
    std::string shape = "[";
    for (std::size_t d = 0; d < t.shape.size(); ++d) {
      n *= static_cast<std::size_t>(t.shape[d]);
      shape += (d ? "," : "") + std::to_string(t.shape[d]);
    }
    shape += "]";
    const std::size_t bytes = t.bytes >= 0 ? static_cast<std::size_t>(t.bytes) : n * DtypeBytes(t.dtype);
    header += (i ? "," : "") + std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dtype +
              "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  while (header.size() % 8)
    header += ' ';
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t len = header.size();
  for (int i = 0; i < 8; ++i)
    out.put(static_cast<char>((len >> (8 * i)) & 0xFF));
  out << header;
  out << std::string(offset, '\0');
}

std::string TransformerConfig(int layers = 34) {
  return R"({"_class_name": "Ideogram46Transformer2DModel", "adaln_dim": 512, "attention_head_dim": 256,
  "in_channels": 128, "intermediate_size": 12288, "llm_features_dim": 53248, "mrope_section": [24, 20, 20],
  "norm_eps": 1e-05, "num_attention_heads": 18, "num_layers": )" +
         std::to_string(layers) + R"(, "ref_in_channels": 512, "rope_theta": 5000000.0})";
}

std::string TextConfigJson(const std::string& extra = "") {
  return R"({"architectures": ["Qwen3VLModel"], "model_type": "qwen3_vl", )" + extra +
         R"("text_config": {"attention_bias": false, "head_dim": 128, "hidden_act": "silu",
  "hidden_size": 4096, "intermediate_size": 12288, "num_attention_heads": 32, "num_hidden_layers": 36,
  "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "vocab_size": 151936,
  "rope_parameters": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_theta": 5000000,
  "rope_type": "default"}}})";
}

constexpr const char* kVaeConfig =
    R"({"_class_name": "AutoencoderKLFlux2", "in_channels": 3, "out_channels": 3, "latent_channels": 32,
  "layers_per_block": 2, "norm_num_groups": 32, "batch_norm_eps": 0.0001,
  "block_out_channels": [128, 256, 512, 512], "patch_size": [2, 2]})";

// A temporary synthetic model directory, removed on destruction.
struct Synthetic {
  fs::path root;
  Synthetic() {
    std::random_device rd;
    root = fs::temp_directory_path() / ("ideogram46-loader-" + std::to_string(rd()) + std::to_string(rd()));
    WriteText(root / "model_index.json", R"({"_class_name": "Ideogram46Pipeline"})");
    WriteText(root / "transformer" / "config.json", TransformerConfig());
    WriteText(root / "text_encoder" / "config.json", TextConfigJson());
    WriteText(root / "vae" / "config.json", kVaeConfig);
    WriteSafetensors(root / "text_encoder" / "model.safetensors",
                     {{"language_model.embed_tokens.weight", "BF16", {4, 4}},
                      {"visual.patch_embed.proj.weight", "BF16", {2, 2}}});
    Transformer({{"input_proj.weight", "BF16", {2, 2}}}, R"("input_proj.weight": "s1.safetensors")");
    WriteSafetensors(root / "vae" / "diffusion_pytorch_model.safetensors",
                     {{"bn.running_mean", "F32", {128}},
                      {"bn.running_var", "F32", {128}},
                      {"bn.num_batches_tracked", "I64", {}},
                      {"decoder.conv_out.weight", "BF16", {3, 128, 3, 3}},
                      {"encoder.conv_in.weight", "BF16", {128, 3, 3, 3}}});
  }
  ~Synthetic() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
  // Sharded transformer: shard s1.safetensors holds `tensors`; `map` is the
  // body of the index's weight_map.
  void Transformer(const std::vector<Tensor>& tensors, const std::string& map) {
    WriteSafetensors(root / "transformer" / "s1.safetensors", tensors);
    WriteText(root / "transformer" / "diffusion_pytorch_model.safetensors.index.json",
              R"({"metadata": {"total_size": 8}, "weight_map": {)" + map + "}}");
  }
};

// Runs the constructor and requires a std::runtime_error whose message
// contains `needle`.
void ExpectRefused(const fs::path& root, const std::string& needle) {
  try {
    const Weights weights(root);
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    if (what.find(needle) == std::string::npos)
      ideogram46_test::Fail(__FILE__, __LINE__, "refused for another reason: " + what + " (wanted: " + needle + ")");
    return;
  }
  ideogram46_test::Fail(__FILE__, __LINE__, "accepted a directory that must be refused (" + needle + ")");
}

}  // namespace

IDEOGRAM46_CASE(loader, catalogue) {
  const auto root = ideogram46_test::Context::ModelOrSkip();
  const Weights weights(root);
  CHECK(weights.Contains("transformer.input_proj.weight"));
  CHECK(weights.Contains("transformer.layers.33.feed_forward.w2.weight"));
  CHECK(weights.Contains("text_encoder.language_model.layers.35.mlp.down_proj.weight"));
  CHECK(weights.Contains("vae.bn.running_mean"));
  CHECK(!weights.Contains("text_encoder.visual.patch_embed.proj.weight"));
}

// Tensor counts and bytes of the pinned snapshot (PLAN section 2): text
// tower 398 tensors (36 x 11 + embed + norm) = 15,136,811,008 B = 14.10 GiB,
// no visual tensor; transformer 529 tensors = 18,563,323,136 B (the index's
// total_size); both transformer shards and the text encoder file mapped.
IDEOGRAM46_CASE(loader, real_counts) {
  const auto root = ideogram46_test::Context::ModelOrSkip();
  const Weights weights(root);
  CHECK_EQ(weights.Group("text_encoder.").size(), std::size_t{398});
  CHECK_EQ(weights.Group("text_encoder.visual.").size(), std::size_t{0});
  CHECK_EQ(weights.GroupBytes("text_encoder.language_model."), std::size_t{15136811008ULL});
  CHECK_EQ(weights.Group("transformer.").size(), std::size_t{529});
  CHECK_EQ(weights.GroupBytes("transformer."), std::size_t{18563323136ULL});
  CHECK(!weights.Contains("vae.bn.num_batches_tracked"));
  CHECK_EQ(weights.Files().size(), std::size_t{4});
  const auto mean = weights.ReadFloat("vae.bn.running_mean");
  CHECK_EQ(mean.size(), std::size_t{128});
  const auto& embed = weights.Get("text_encoder.language_model.embed_tokens.weight");
  CHECK(embed.bf16());
  CHECK_EQ(embed.bytes, std::size_t{151936ULL * 4096ULL * 2ULL});
}

IDEOGRAM46_CASE(loader, rejects_wrong_class) {
  Synthetic s;
  WriteText(s.root / "model_index.json", R"({"_class_name": "QwenImagePipeline"})");
  ExpectRefused(s.root, "not an Ideogram 4.6 directory");
}

IDEOGRAM46_CASE(loader, rejects_config_mismatch) {
  {
    Synthetic s;
    WriteText(s.root / "transformer" / "config.json", TransformerConfig(35));
    ExpectRefused(s.root, "num_layers");
  }
  {
    Synthetic s;
    WriteText(s.root / "text_encoder" / "config.json",
              TextConfigJson(R"("quantization_config": {"load_in_4bit": true}, )"));
    ExpectRefused(s.root, "quantised");
  }
}

IDEOGRAM46_CASE(loader, rejects_shard_names) {
  for (const std::string bad : {"../s1.safetensors", "/tmp/s1.safetensors", "sub/s1.safetensors", "..",
                                "s1.bin", "sub\\\\s1.safetensors"}) {
    Synthetic s;
    s.Transformer({{"input_proj.weight", "BF16", {2, 2}}}, "\"input_proj.weight\": \"" + bad + "\"");
    ExpectRefused(s.root, "invalid safetensors shard name");
  }
}

IDEOGRAM46_CASE(loader, rejects_index_missing_tensor) {
  Synthetic s;
  s.Transformer({{"input_proj.weight", "BF16", {2, 2}}},
                R"("input_proj.weight": "s1.safetensors", "llm_cond_proj.weight": "s1.safetensors")");
  ExpectRefused(s.root, "names missing tensor llm_cond_proj.weight");
}

IDEOGRAM46_CASE(loader, rejects_byte_length) {
  Synthetic s;
  // Shape [3] BF16 is 6 bytes; the header says 8.
  WriteSafetensors(s.root / "text_encoder" / "model.safetensors",
                   {{"language_model.embed_tokens.weight", "BF16", {3}, 8}});
  try {
    const Weights weights(s.root);
  } catch (const std::runtime_error&) {
    return;  // refused by the safetensors parser or by the loader's own check
  }
  ideogram46_test::Fail(__FILE__, __LINE__, "accepted a tensor whose byte length does not match");
}

IDEOGRAM46_CASE(loader, rejects_shape_mismatch) {
  // Structurally complete, but the first pinned tensor has the wrong shape.
  Synthetic s;
  ExpectRefused(s.root, "embed_tokens.weight has shape [4, 4], expected [151936, 4096]");
}

IDEOGRAM46_CASE(loader, rejects_missing_tensor) {
  Synthetic s;
  WriteSafetensors(s.root / "vae" / "diffusion_pytorch_model.safetensors",
                   {{"bn.running_mean", "F32", {128}}, {"bn.running_var", "F32", {128}}});
  ExpectRefused(s.root, "missing tensor vae.decoder.conv_out.weight");
}
