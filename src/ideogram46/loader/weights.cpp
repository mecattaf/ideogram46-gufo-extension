// Safetensors catalogue for Ideogram 4.6 dev. Forked from flux_klein's
// weights.cpp (accemlcc/flux-klein-gufo-extension@9a4aea23, MIT): the Flux
// DiT remapping, GGUF and ComfyUI paths are removed; configs are checked
// against the hard-pinned values of config.hpp; shard names from
// *.index.json must be plain file names; every tensor's byte length must equal
// shape x dtype. Owner: WP3.
#include "ideogram46/loader/weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <gufo/ext/mapped_prefetch.hpp>
#include <gufo/ext/safetensors.hpp>
#include <set>
#include <stdexcept>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {
namespace {

std::size_t Integer(const json::Value& value) {
  const double number = value.as_double(-1);
  if (!value.is_number() || !std::isfinite(number) || number < 0 ||
      number > (1ULL << 40) ||
      number != static_cast<double>(static_cast<std::uint64_t>(number)))
    throw std::runtime_error("invalid Ideogram 4.6 integer metadata");
  return static_cast<std::size_t>(number);
}

const json::Value& Member(const json::Value& object, std::string_view key) {
  const auto* v = object.find(std::string(key));
  if (!v)
    throw std::runtime_error("missing Ideogram 4.6 config key: " + std::string(key));
  return *v;
}

void Equal(const json::Value& object, std::string_view key, double expected) {
  const auto& value = Member(object, key);
  if (!value.is_number() || value.as_double() != expected)
    throw std::runtime_error("unsupported Ideogram 4.6 configuration: " + std::string(key));
}

void EqualStr(const json::Value& object, std::string_view key, std::string_view expected) {
  if (object.member_str(std::string(key)) != expected)
    throw std::runtime_error("unsupported Ideogram 4.6 configuration: " + std::string(key) +
                             " (expected " + std::string(expected) + ")");
}

template <std::size_t N>
void ArrayEqual(const json::Value& object, std::string_view key, const std::array<int, N>& expected) {
  const auto& value = Member(object, key);
  if (!value.is_array() || value.size() != expected.size())
    throw std::runtime_error("invalid Ideogram 4.6 array: " + std::string(key));
  for (std::size_t i = 0; i < N; ++i)
    if (Integer(value.items()[i]) != static_cast<std::size_t>(expected[i]))
      throw std::runtime_error("unsupported Ideogram 4.6 array: " + std::string(key));
}

void ValidateTransformer(const json::Value& c) {
  using D = DitConfig;
  EqualStr(c, "_class_name", "Ideogram46Transformer2DModel");
  Equal(c, "num_layers", D::kLayers);
  Equal(c, "num_attention_heads", D::kHeads);
  Equal(c, "attention_head_dim", D::kHeadDim);
  Equal(c, "in_channels", D::kInChannels);
  Equal(c, "ref_in_channels", D::kRefInChannels);
  Equal(c, "intermediate_size", D::kIntermediate);
  Equal(c, "adaln_dim", D::kAdalnDim);
  Equal(c, "llm_features_dim", D::kLlmFeatures);
  Equal(c, "norm_eps", static_cast<double>(1e-5));
  Equal(c, "rope_theta", D::kRopeTheta);
  ArrayEqual(c, "mrope_section", D::kMropeSection);
}

void EqualBool(const json::Value& object, std::string_view key, bool expected) {
  const auto& value = Member(object, key);
  if (!value.is_bool() || value.as_bool() != expected)
    throw std::runtime_error("unsupported Ideogram 4.6 configuration: " + std::string(key));
}

void ValidateTextEncoder(const json::Value& c) {
  using T = TextConfig;
  EqualStr(c, "model_type", "qwen3_vl");
  // A quantised (fp8 / nf4) text encoder carries one of these; only the
  // official BF16 tower is supported.
  if (c.contains("quantization_config") || c.contains("ideogram_fp8_weight_only"))
    throw std::runtime_error("unsupported Ideogram 4.6 text encoder: quantised checkpoint");
  const auto& t = Member(c, "text_config");
  EqualStr(t, "hidden_act", "silu");
  EqualBool(t, "attention_bias", false);
  Equal(t, "num_hidden_layers", T::kLayers);
  Equal(t, "hidden_size", T::kHidden);
  Equal(t, "intermediate_size", T::kIntermediate);
  Equal(t, "num_attention_heads", T::kHeads);
  Equal(t, "num_key_value_heads", T::kKvHeads);
  Equal(t, "head_dim", T::kHeadDim);
  Equal(t, "vocab_size", T::kVocab);
  Equal(t, "rms_norm_eps", static_cast<double>(1e-6));
  const auto& rope = Member(t, "rope_parameters");
  Equal(rope, "rope_theta", T::kRopeTheta);
  EqualStr(rope, "rope_type", "default");
  // Text-only positions are (p, p, p), so the interleaved MRoPE sections
  // collapse to 1D RoPE; check them anyway so a different tower is refused.
  EqualBool(rope, "mrope_interleaved", true);
  ArrayEqual(rope, "mrope_section", std::array<int, 3>{24, 20, 20});
}

void ValidateVae(const json::Value& c) {
  using V = VaeConfig;
  EqualStr(c, "_class_name", "AutoencoderKLFlux2");
  Equal(c, "in_channels", 3);
  Equal(c, "out_channels", 3);
  Equal(c, "latent_channels", V::kLatentChannels);
  Equal(c, "layers_per_block", 2);
  Equal(c, "norm_num_groups", V::kGroups);
  Equal(c, "batch_norm_eps", static_cast<double>(1e-4));
  ArrayEqual(c, "block_out_channels", V::kBlockOut);
  ArrayEqual(c, "patch_size", std::array<int, 2>{2, 2});
}

std::size_t ElementBytes(WeightDtype dtype) { return dtype == WeightDtype::kBF16 ? 2 : 4; }

struct Expected {
  std::string name;
  std::vector<int> shape;
};

// Every tensor of the text tower and the transformer with its pinned shape
// (config.hpp). Kernels index these tensors by the pinned sizes, so a
// checkpoint whose shapes differ is refused here, before any device work.
std::vector<Expected> ExpectedTensors() {
  using D = DitConfig;
  using T = TextConfig;
  std::vector<Expected> e;
  const std::string te = "text_encoder.language_model.";
  e.push_back({te + "embed_tokens.weight", {T::kVocab, T::kHidden}});
  e.push_back({te + "norm.weight", {T::kHidden}});
  for (int l = 0; l < T::kLayers; ++l) {
    const auto p = te + "layers." + std::to_string(l) + ".";
    e.push_back({p + "input_layernorm.weight", {T::kHidden}});
    e.push_back({p + "post_attention_layernorm.weight", {T::kHidden}});
    e.push_back({p + "self_attn.q_proj.weight", {T::kHeads * T::kHeadDim, T::kHidden}});
    e.push_back({p + "self_attn.k_proj.weight", {T::kKvHeads * T::kHeadDim, T::kHidden}});
    e.push_back({p + "self_attn.v_proj.weight", {T::kKvHeads * T::kHeadDim, T::kHidden}});
    e.push_back({p + "self_attn.o_proj.weight", {T::kHidden, T::kHeads * T::kHeadDim}});
    e.push_back({p + "self_attn.q_norm.weight", {T::kHeadDim}});
    e.push_back({p + "self_attn.k_norm.weight", {T::kHeadDim}});
    e.push_back({p + "mlp.gate_proj.weight", {T::kIntermediate, T::kHidden}});
    e.push_back({p + "mlp.up_proj.weight", {T::kIntermediate, T::kHidden}});
    e.push_back({p + "mlp.down_proj.weight", {T::kHidden, T::kIntermediate}});
  }
  const std::string tr = "transformer.";
  e.push_back({tr + "input_proj.weight", {D::kHidden, D::kInChannels}});
  e.push_back({tr + "input_proj.bias", {D::kHidden}});
  e.push_back({tr + "ref_latent_proj.weight", {D::kHidden, D::kRefInChannels}});
  e.push_back({tr + "ref_latent_proj.bias", {D::kHidden}});
  e.push_back({tr + "llm_cond_norm.weight", {D::kLlmFeatures}});
  e.push_back({tr + "llm_cond_proj.weight", {D::kHidden, D::kLlmFeatures}});
  e.push_back({tr + "llm_cond_proj.bias", {D::kHidden}});
  e.push_back({tr + "t_embedding.mlp_in.weight", {D::kHidden, D::kHidden}});
  e.push_back({tr + "t_embedding.mlp_in.bias", {D::kHidden}});
  e.push_back({tr + "t_embedding.mlp_out.weight", {D::kHidden, D::kHidden}});
  e.push_back({tr + "t_embedding.mlp_out.bias", {D::kHidden}});
  e.push_back({tr + "adaln_proj.weight", {D::kAdalnDim, D::kHidden}});
  e.push_back({tr + "adaln_proj.bias", {D::kAdalnDim}});
  e.push_back({tr + "embed_image_indicator.weight", {2, D::kHidden}});
  e.push_back({tr + "reference_latent_indicator.weight", {2, D::kHidden}});
  e.push_back({tr + "final_layer.adaln_modulation.weight", {D::kHidden, D::kAdalnDim}});
  e.push_back({tr + "final_layer.adaln_modulation.bias", {D::kHidden}});
  e.push_back({tr + "final_layer.linear.weight", {D::kInChannels, D::kHidden}});
  e.push_back({tr + "final_layer.linear.bias", {D::kInChannels}});
  for (int l = 0; l < D::kLayers; ++l) {
    const auto p = tr + "layers." + std::to_string(l) + ".";
    e.push_back({p + "adaln_modulation.weight", {D::kModulation, D::kAdalnDim}});
    e.push_back({p + "adaln_modulation.bias", {D::kModulation}});
    for (const char* n : {"to_q", "to_k", "to_v", "to_out.0"})
      e.push_back({p + "attention." + n + ".weight", {D::kHidden, D::kHidden}});
    e.push_back({p + "attention.norm_q.weight", {D::kHeadDim}});
    e.push_back({p + "attention.norm_k.weight", {D::kHeadDim}});
    for (const char* n : {"attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"})
      e.push_back({p + n + ".weight", {D::kHidden}});
    e.push_back({p + "feed_forward.w1.weight", {D::kIntermediate, D::kHidden}});
    e.push_back({p + "feed_forward.w3.weight", {D::kIntermediate, D::kHidden}});
    e.push_back({p + "feed_forward.w2.weight", {D::kHidden, D::kIntermediate}});
  }
  // The latent statistics are read as 128 FP32 values (latent_norm.hpp).
  e.push_back({"vae.bn.running_mean", {D::kInChannels}});
  e.push_back({"vae.bn.running_var", {D::kInChannels}});
  return e;
}

std::string ShapeString(const std::vector<int>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + "]";
}

}  // namespace

json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  if (!in || size <= 0 || size > (64 << 20))
    throw std::runtime_error("cannot read Ideogram 4.6 metadata: " + path.string());
  std::string data(static_cast<std::size_t>(size), '\0');
  in.seekg(0);
  if (!in.read(data.data(), size))
    throw std::runtime_error("truncated Ideogram 4.6 metadata: " + path.string());
  return json::parse(data);
}

Weights::~Weights() = default;

Weights::Weights(const std::filesystem::path& root) : root_(root) {
  const auto index = ReadJson(root / "model_index.json");
  if (index.member_str("_class_name") != kPipelineClass)
    throw std::runtime_error("not an Ideogram 4.6 directory (model_index.json): " + root.string());
  ValidateTransformer(ReadJson(root / "transformer" / "config.json"));
  ValidateTextEncoder(ReadJson(root / "text_encoder" / "config.json"));
  ValidateVae(ReadJson(root / "vae" / "config.json"));

  LoadDirectory(root / "text_encoder", "model.safetensors", "text_encoder.", true);
  LoadDirectory(root / "transformer", "diffusion_pytorch_model.safetensors", "transformer.", false);
  LoadDirectory(root / "vae", "diffusion_pytorch_model.safetensors", "vae.", false);

  for (std::string_view required : {"vae.decoder.conv_out.weight", "vae.encoder.conv_in.weight"}) {
    if (!Contains(required))
      throw std::runtime_error("Ideogram 4.6 checkpoint is missing tensor " + std::string(required));
  }
  // Pinned names and shapes; the text tower and the transformer must hold
  // exactly these tensors (no extra, no missing).
  const auto expected = ExpectedTensors();
  std::size_t text = 0, transformer = 0;
  for (const auto& e : expected) {
    const auto it = weights_.find(e.name);
    if (it == weights_.end())
      throw std::runtime_error("Ideogram 4.6 checkpoint is missing tensor " + e.name);
    if (it->second.shape != e.shape)
      throw std::runtime_error("Ideogram 4.6 tensor " + e.name + " has shape " +
                               ShapeString(it->second.shape) + ", expected " +
                               ShapeString(e.shape));
    text += e.name.starts_with("text_encoder.");
    transformer += e.name.starts_with("transformer.");
  }
  if (Group("text_encoder.").size() != text || Group("transformer.").size() != transformer)
    throw std::runtime_error("Ideogram 4.6 checkpoint has unexpected text encoder or transformer tensors");
  if (Get("vae.bn.running_mean").dtype != WeightDtype::kF32 ||
      Get("vae.bn.running_var").dtype != WeightDtype::kF32)
    throw std::runtime_error("Ideogram 4.6 vae.bn statistics must be F32");
}

void Weights::LoadDirectory(const std::filesystem::path& dir, const std::string& filename,
                            const std::string& prefix, bool text_encoder) {
  const auto single = dir / filename;
  if (std::filesystem::exists(single)) {
    Load(single, prefix, text_encoder);
    return;
  }
  const auto manifest = ReadJson(dir / (filename + ".index.json"));
  const auto* weight_map = manifest.find("weight_map");
  if (!weight_map || !weight_map->is_object())
    throw std::runtime_error("missing safetensors weight map in " + dir.string());
  std::set<std::string> shards;
  for (const auto& [name, file] : weight_map->members()) {
    (void)name;
    // Plain file names only: no directories, no "..", no absolute paths.
    if (!file.is_string() || file.str().empty() || file.str() == "." || file.str() == ".." ||
        std::filesystem::path(file.str()).filename().string() != file.str() ||
        file.str().find('/') != std::string::npos || file.str().find('\\') != std::string::npos ||
        file.str().find('\0') != std::string::npos || !file.str().ends_with(".safetensors"))
      throw std::runtime_error("invalid safetensors shard name in " + dir.string());
    shards.insert(file.str());
  }
  if (shards.empty())
    throw std::runtime_error("empty safetensors weight map in " + dir.string());
  for (const auto& shard : shards)
    Load(dir / shard, prefix, text_encoder);
  // Every tensor the index names must be present in the shards.
  for (const auto& [name, file] : weight_map->members()) {
    (void)file;
    if (text_encoder && !name.starts_with("language_model."))
      continue;
    if (name == "bn.num_batches_tracked")
      continue;
    if (!Contains(prefix + name))
      throw std::runtime_error("safetensors index of " + dir.string() + " names missing tensor " +
                               name);
  }
}

void Weights::Load(const std::filesystem::path& path, const std::string& prefix,
                   bool text_encoder) {
  std::string open_error;
  auto mapped = std::make_shared<platform::ReadOnlyMappedFile>(
      platform::ReadOnlyMappedFile::Open(path, &open_error));
  if (!mapped->valid())
    throw std::runtime_error("cannot open " + path.string() +
                             (open_error.empty() ? "" : ": " + open_error));
  const auto size = mapped->size();
  const void* data = mapped->data();
  safetensors::Header header;
  try {
    header = safetensors::Parse(std::span(static_cast<const std::byte*>(data), size));
  } catch (const safetensors::Error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
  const auto file_index = static_cast<std::uint32_t>(files_.size());
  for (const auto& entry : header.tensors) {
    const std::string& name = entry.name;
    // Text encoder: only the language model. The vision tower serves the
    // optional magic prompt, which loads it itself (magic_prompt_files.hpp).
    if (text_encoder && !name.starts_with("language_model."))
      continue;
    if (name == "bn.num_batches_tracked")
      continue;
    WeightDtype dtype;
    if (entry.dtype == safetensors::Dtype::kBF16)
      dtype = WeightDtype::kBF16;
    else if (entry.dtype == safetensors::Dtype::kF32)
      dtype = WeightDtype::kF32;
    else
      throw std::runtime_error("unsupported Ideogram 4.6 weight dtype " +
                               std::string(safetensors::Name(entry.dtype)) + " for " + name);
    Weight weight;
    weight.dtype = dtype;
    for (const auto dim : entry.shape) {
      if (dim == 0 || dim > (1ULL << 31))
        throw std::runtime_error(path.string() + ": " + name + ": invalid shape");
      weight.shape.push_back(static_cast<int>(dim));
    }
    weight.bytes = entry.end - entry.begin;
    if (weight.bytes == 0 || weight.bytes != weight.numel() * ElementBytes(dtype))
      throw std::runtime_error(path.string() + ": " + name +
                               ": byte length does not match shape and dtype");
    weight.offset = header.payload_offset + entry.begin;
    weight.data = static_cast<const char*>(data) + weight.offset;
    weight.file = file_index;
    if (!weights_.emplace(prefix + name, std::move(weight)).second)
      throw std::runtime_error("duplicate tensor " + prefix + name);
  }
  files_.push_back({.data = data, .size = size, .handle = mapped->PlatformHandle(), .path = path});
  mappings_.push_back(std::move(mapped));
}

void Weights::Prefetch(std::string_view prefix) const {
  for (const auto& file : files_) {
    const auto base = reinterpret_cast<std::uintptr_t>(file.data);
    std::size_t begin = file.size, end = 0;
    for (auto it = weights_.lower_bound(prefix);
         it != weights_.end() && it->first.starts_with(prefix); ++it) {
      const auto address = reinterpret_cast<std::uintptr_t>(it->second.data);
      if (address < base || address - base >= file.size)
        continue;
      const auto offset = address - base;
      begin = std::min(begin, offset);
      end = std::max(end, offset + it->second.bytes);
    }
    if (end > begin)
      core::PrefaultMappedRange(static_cast<const std::byte*>(file.data) + begin, end - begin);
  }
}

std::vector<std::pair<std::string_view, const Weight*>> Weights::Group(
    std::string_view prefix) const {
  std::vector<std::pair<std::string_view, const Weight*>> group;
  for (auto it = weights_.lower_bound(prefix);
       it != weights_.end() && it->first.starts_with(prefix); ++it)
    group.emplace_back(it->first, &it->second);
  return group;
}

std::size_t Weights::GroupBytes(std::string_view prefix) const {
  std::size_t bytes = 0;
  for (const auto& [name, w] : Group(prefix))
    bytes += w->bytes;
  return bytes;
}

std::vector<float> Weights::ReadFloat(std::string_view name) const {
  const auto& w = Get(name);
  const std::size_t n = w.numel();
  std::vector<float> out(n);
  if (!w.bf16()) {
    std::memcpy(out.data(), w.data, n * sizeof(float));
  } else {
    const auto* src = reinterpret_cast<const std::uint16_t*>(w.data);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16U);
  }
  return out;
}

const Weight& Weights::Get(std::string_view name) const {
  const auto it = weights_.find(name);
  if (it == weights_.end())
    throw std::runtime_error("missing Ideogram 4.6 tensor " + std::string(name));
  return it->second;
}

bool Weights::Contains(std::string_view name) const { return weights_.contains(name); }

}  // namespace gufo::models::ideogram46
