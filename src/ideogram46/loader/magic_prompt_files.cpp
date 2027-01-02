// See magic_prompt_files.hpp. The adapter's rules (which PEFT options are
// refused, scale = lora_alpha / r, every layer must have both halves) follow
// HookedLora and load_system_prompts of ideogram-oss/ideogram4.6@8d4685de
// (Apache-2.0), src/ideogram4/lora_magic_prompt.py.
#include "ideogram46/loader/magic_prompt_files.hpp"

#include <span>
#include <stdexcept>
#include <unordered_map>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {
namespace {

constexpr std::string_view kAdapterPrefix = "base_model.model.model.";

[[noreturn]] void Refuse(const std::string& what) {
  throw std::runtime_error("ideogram46 magic prompt: " + what);
}

double Number(const json::Value& object, const char* key, const char* file) {
  const auto* value = object.find(key);
  if (!value || !value->is_number())
    Refuse(std::string(file) + " has no number " + key);
  return value->as_double();
}

json::Value ReadObject(const std::filesystem::path& path) {
  auto value = ReadJson(path);
  if (!value.is_object())
    Refuse(path.filename().string() + " is not a JSON object");
  return value;
}

struct Projection {
  std::string name;
  int out;
  int in;
};

// Every linear layer the adapter patches.
std::vector<Projection> Projections() {
  using T = TextConfig;
  using V = VisionConfig;
  std::vector<Projection> p;
  for (int l = 0; l < T::kLayers; ++l) {
    const auto layer = "language_model.layers." + std::to_string(l) + ".";
    p.push_back({layer + "self_attn.q_proj", T::kHeads * T::kHeadDim, T::kHidden});
    p.push_back({layer + "self_attn.k_proj", T::kKvHeads * T::kHeadDim, T::kHidden});
    p.push_back({layer + "self_attn.v_proj", T::kKvHeads * T::kHeadDim, T::kHidden});
    p.push_back({layer + "self_attn.o_proj", T::kHidden, T::kHeads * T::kHeadDim});
    p.push_back({layer + "mlp.gate_proj", T::kIntermediate, T::kHidden});
    p.push_back({layer + "mlp.up_proj", T::kIntermediate, T::kHidden});
    p.push_back({layer + "mlp.down_proj", T::kHidden, T::kIntermediate});
  }
  for (int l = 0; l < V::kLayers; ++l) {
    const auto block = "visual.blocks." + std::to_string(l) + ".";
    p.push_back({block + "attn.qkv", 3 * V::kHidden, V::kHidden});
    p.push_back({block + "attn.proj", V::kHidden, V::kHidden});
    p.push_back({block + "mlp.linear_fc1", V::kIntermediate, V::kHidden});
    p.push_back({block + "mlp.linear_fc2", V::kHidden, V::kIntermediate});
  }
  for (const std::string merger :
       {"visual.merger", "visual.deepstack_merger_list.0", "visual.deepstack_merger_list.1",
        "visual.deepstack_merger_list.2"}) {
    p.push_back({merger + ".linear_fc1", V::kMergedHidden, V::kMergedHidden});
    p.push_back({merger + ".linear_fc2", T::kHidden, V::kMergedHidden});
  }
  return p;
}

std::uint64_t U(int value) { return static_cast<std::uint64_t>(value); }

}  // namespace

std::vector<std::string> AdaptedLayers() {
  std::vector<std::string> names;
  for (auto& p : Projections())
    names.push_back(std::move(p.name));
  return names;
}

std::vector<ExpectedTensor> AdapterTensors(int rank) {
  std::vector<ExpectedTensor> e;
  for (const auto& p : Projections()) {
    const auto name = std::string(kAdapterPrefix) + p.name;
    e.push_back({name + ".lora_A.weight", {U(rank), U(p.in)}, safetensors::Dtype::kF32});
    e.push_back({name + ".lora_B.weight", {U(p.out), U(rank)}, safetensors::Dtype::kF32});
  }
  return e;
}

std::vector<ExpectedTensor> VisualTensors() {
  using V = VisionConfig;
  std::vector<ExpectedTensor> e;
  e.push_back({"visual.patch_embed.proj.weight",
               {U(V::kHidden), 3, U(V::kTemporalPatch), U(V::kPatch), U(V::kPatch)}});
  e.push_back({"visual.patch_embed.proj.bias", {U(V::kHidden)}});
  e.push_back({"visual.pos_embed.weight", {U(V::kPositionGrid * V::kPositionGrid), U(V::kHidden)}});
  for (const auto& p : Projections()) {
    if (!p.name.starts_with("visual."))
      continue;
    e.push_back({p.name + ".weight", {U(p.out), U(p.in)}});
    e.push_back({p.name + ".bias", {U(p.out)}});
  }
  const auto norm = [&](const std::string& name, int size) {
    e.push_back({name + ".weight", {U(size)}});
    e.push_back({name + ".bias", {U(size)}});
  };
  for (int l = 0; l < V::kLayers; ++l)
    for (const char* n : {".norm1", ".norm2"})
      norm("visual.blocks." + std::to_string(l) + n, V::kHidden);
  norm("visual.merger.norm", V::kHidden);
  for (int i = 0; i < 3; ++i)
    norm("visual.deepstack_merger_list." + std::to_string(i) + ".norm", V::kMergedHidden);
  return e;
}

void CheckTensors(const safetensors::Header& header, const std::vector<ExpectedTensor>& expected,
                  std::string_view prefix, std::string_view file) {
  std::unordered_map<std::string_view, const safetensors::Tensor*> found;
  for (const auto& tensor : header.tensors)
    if (tensor.name.starts_with(prefix) && !found.emplace(tensor.name, &tensor).second)
      Refuse(std::string(file) + " names " + tensor.name + " twice");
  for (const auto& e : expected) {
    const auto it = found.find(e.name);
    if (it == found.end())
      Refuse(std::string(file) + " lacks tensor " + e.name);
    const auto& tensor = *it->second;
    std::uint64_t bytes = safetensors::Bits(e.dtype) / 8;
    for (const auto dim : e.shape)
      bytes *= dim;
    if (tensor.dtype != e.dtype || tensor.shape != e.shape || tensor.end - tensor.begin != bytes)
      Refuse(std::string(file) + ": tensor " + e.name + " has an unexpected type or shape");
  }
  if (found.size() != expected.size())
    Refuse(std::string(file) + " has " + std::to_string(found.size()) + " tensors, expected " +
           std::to_string(expected.size()));
}

MagicPromptFiles::MagicPromptFiles(const std::filesystem::path& model_root) {
  const auto dir = model_root / "magic_prompt_lora";
  if (!std::filesystem::is_directory(dir))
    Refuse("the model directory has no magic_prompt_lora/; install it with `gufo model install " +
           std::string(kModelId) + " --component magic-prompt`");

  const auto adapter = ReadObject(dir / "adapter_config.json");
  if (adapter.member_str("peft_type") != "LORA")
    Refuse("adapter_config.json is not a LoRA adapter");
  for (const char* key : {"use_dora", "use_rslora", "fan_in_fan_out", "lora_bias", "rank_pattern",
                          "alpha_pattern"}) {
    const auto* value = adapter.find(key);
    if (value && (value->as_bool() || ((value->is_object() || value->is_array()) && !value->empty())))
      Refuse(std::string("adapter_config.json uses ") + key + ", which is not supported");
  }
  const double rank = Number(adapter, "r", "adapter_config.json");
  const double alpha = Number(adapter, "lora_alpha", "adapter_config.json");
  if (!(rank >= 1 && rank <= 1024) || rank != static_cast<int>(rank) || !(alpha > 0))
    Refuse("adapter_config.json has an invalid r or lora_alpha");
  lora_scale_ = static_cast<float>(alpha / rank);

  const auto generation = ReadObject(dir / "generation_config.json");
  const auto* sample = generation.find("do_sample");
  const auto* repetition = generation.find("repetition_penalty");
  if (repetition && repetition->as_double(1.0) != 1.0)
    Refuse("generation_config.json uses repetition_penalty, which is not supported");
  if (sample && sample->as_bool()) {
    const double temperature = Number(generation, "temperature", "generation_config.json");
    const double top_k = Number(generation, "top_k", "generation_config.json");
    const double top_p = Number(generation, "top_p", "generation_config.json");
    if (!(temperature > 0) || !(top_k >= 0 && top_k <= TextConfig::kVocab) ||
        !(top_p > 0 && top_p <= 1))
      Refuse("generation_config.json has invalid sampling settings");
    sampling_ = {static_cast<float>(temperature), static_cast<int>(top_k),
                 static_cast<float>(top_p), {}};
  }
  const auto* eos = generation.find("eos_token_id");
  const auto add_eos = [&](const json::Value& id) {
    const double v = id.as_double(-1);
    if (!(v >= 0 && v < TextConfig::kVocab) || v != static_cast<int>(v))
      Refuse("generation_config.json has an invalid eos_token_id");
    sampling_.eos.push_back(static_cast<std::int32_t>(v));
  };
  if (eos && eos->is_array())
    for (const auto& id : eos->items())
      add_eos(id);
  else if (eos)
    add_eos(*eos);
  if (sampling_.eos.empty())
    Refuse("generation_config.json has no eos_token_id");

  const auto prompts = ReadObject(dir / "system_prompts.json");
  const auto prompt = [&](const char* key) {
    const auto* entry = prompts.find(key);
    auto text = entry ? entry->member_str("text") : std::string();
    if (text.empty())
      Refuse(std::string("system_prompts.json lacks ") + key);
    return text;
  };
  brief_prompt_ = prompt("text_to_image_brief");
  caption_prompt_ = prompt("text_to_image_caption");
  edit_prompt_ = prompt("image_to_image");

  Load(dir / "adapter_model.safetensors", AdapterTensors(static_cast<int>(rank)), "",
       kAdapterPrefix.size());
  Load(dir / "lm_head.safetensors",
       {{"lm_head.weight", {U(TextConfig::kVocab), U(TextConfig::kHidden)}}}, "", 0);
  Load(model_root / "text_encoder" / "model.safetensors", VisualTensors(), "visual.", 0);
}

void MagicPromptFiles::Load(const std::filesystem::path& path,
                            const std::vector<ExpectedTensor>& expected, std::string_view prefix,
                            std::size_t strip) {
  const auto file = path.filename().string();
  std::string error;
  auto mapped = std::make_shared<platform::ReadOnlyMappedFile>(
      platform::ReadOnlyMappedFile::Open(path, &error));
  if (!mapped->valid())
    Refuse("cannot open " + path.string() + (error.empty() ? "" : ": " + error));
  const auto* data = reinterpret_cast<const std::byte*>(mapped->data());
  safetensors::Header header;
  try {
    header = safetensors::Parse(std::span(data, mapped->size()));
  } catch (const safetensors::Error& e) {
    Refuse(path.string() + ": " + e.what());
  }
  CheckTensors(header, expected, prefix, file);
  for (const auto& tensor : header.tensors) {
    if (!tensor.name.starts_with(prefix))
      continue;
    Weight weight;
    weight.dtype =
        tensor.dtype == safetensors::Dtype::kF32 ? WeightDtype::kF32 : WeightDtype::kBF16;
    weight.shape.assign(tensor.shape.begin(), tensor.shape.end());
    weight.offset = header.payload_offset + tensor.begin;
    weight.bytes = tensor.end - tensor.begin;
    weight.data = reinterpret_cast<const char*>(data) + weight.offset;
    tensors_.emplace(tensor.name.substr(strip), std::move(weight));
  }
  mappings_.push_back(std::move(mapped));
}

const Weight& MagicPromptFiles::Get(std::string_view name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end())
    Refuse("no tensor " + std::string(name));
  return it->second;
}

std::size_t MagicPromptFiles::Bytes(std::string_view prefix) const {
  std::size_t bytes = 0;
  for (auto it = tensors_.lower_bound(prefix); it != tensors_.end() && it->first.starts_with(prefix);
       ++it)
    bytes += it->second.bytes;
  return bytes;
}

}  // namespace gufo::models::ideogram46
