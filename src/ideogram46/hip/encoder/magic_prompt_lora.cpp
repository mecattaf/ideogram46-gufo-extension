// Magic-prompt LoRA loader, RAII merge/restore guard, and KV-cached
// autoregressive text generator for ideogram46 (Stage 1: T2I).
#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/encoder/text_ops.hpp"
#include "ideogram46/hip/encoder/vision_tower.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

constexpr std::string_view kLmPrefix = "text_encoder.language_model.";
constexpr std::string_view kAdapterLmPrefix = "base_model.model.model.language_model.";
constexpr std::string_view kAdapterVisPrefix = "base_model.model.model.visual.";

std::string ReadTextFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

struct SafetensorsHeader {
  std::uint64_t data_offset{0};
  json::Value tensors;
};

bool ReadSafetensorsHeader(const std::string& path, SafetensorsHeader& out, std::string& error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    error = "cannot open safetensors: " + path;
    return false;
  }
  std::uint64_t header_len = 0;
  in.read(reinterpret_cast<char*>(&header_len), 8);
  if (!in || header_len == 0 || header_len > (64ULL << 20U)) {
    error = "invalid safetensors header length: " + path;
    return false;
  }
  std::string json_buf(static_cast<std::size_t>(header_len), '\0');
  in.read(json_buf.data(), static_cast<std::streamsize>(header_len));
  if (!in) {
    error = "truncated safetensors header: " + path;
    return false;
  }
  out.data_offset = 8ULL + header_len;
  try {
    out.tensors = json::parse(json_buf);
  } catch (const std::exception& exc) {
    error = std::string("invalid safetensors JSON header: ") + exc.what();
    return false;
  }
  if (!out.tensors.is_object()) {
    error = "safetensors JSON header is not an object: " + path;
    return false;
  }
  return true;
}

void ReadFileSlice(const std::string& path, std::uint64_t offset, void* dst, std::size_t bytes) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open file: " + path);
  in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
  if (!in)
    throw std::runtime_error("short read from file: " + path);
}

std::string LayerPrefix(int l) { return std::string(kLmPrefix) + "layers." + std::to_string(l) + "."; }

std::int32_t SampleToken(std::vector<float>& logits, const MagicPromptGenConfig& cfg,
                         std::mt19937_64& rng) {
  const int vocab = static_cast<int>(logits.size());
  if (cfg.temperature <= 1e-6F) {
    auto it = std::max_element(logits.begin(), logits.end());
    return static_cast<std::int32_t>(it - logits.begin());
  }

  const float inv_t = 1.0F / cfg.temperature;
  std::vector<int> idx(static_cast<std::size_t>(vocab));
  std::iota(idx.begin(), idx.end(), 0);

  int k = cfg.top_k > 0 ? std::min(cfg.top_k, vocab) : vocab;
  if (k < vocab) {
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(static_cast<std::size_t>(k));
  } else {
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
  }

  float max_logit = logits[idx[0]] * inv_t;
  std::vector<double> probs(idx.size(), 0.0);
  double sum = 0.0;
  for (std::size_t i = 0; i < idx.size(); ++i) {
    double p = std::exp(static_cast<double>(logits[idx[i]] * inv_t - max_logit));
    probs[i] = p;
    sum += p;
  }
  for (double& p : probs)
    p /= sum;

  // Top-p nucleus filtering
  if (cfg.top_p > 0.0F && cfg.top_p < 1.0F) {
    double cum = 0.0;
    std::size_t keep = probs.size();
    for (std::size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i];
      if (cum >= static_cast<double>(cfg.top_p)) {
        keep = i + 1;
        break;
      }
    }
    probs.resize(keep);
    idx.resize(keep);
    double kept_sum = 0.0;
    for (double p : probs)
      kept_sum += p;
    for (double& p : probs)
      p /= kept_sum;
  }

  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double r = dist(rng);
  double acc = 0.0;
  for (std::size_t i = 0; i < probs.size(); ++i) {
    acc += probs[i];
    if (r <= acc)
      return idx[i];
  }
  return idx.back();
}

}  // namespace

bool MagicPromptAssets::Load(const std::string& magic_prompt_dir, MagicPromptAssets& out,
                             std::string& error) {
  out = {};
  out.dir = magic_prompt_dir;
  out.adapter_path = magic_prompt_dir + "/adapter_model.safetensors";
  out.lm_head_path = magic_prompt_dir + "/lm_head.safetensors";

  // 1. adapter_config.json
  const std::string cfg_txt = ReadTextFile(magic_prompt_dir + "/adapter_config.json");
  if (cfg_txt.empty()) {
    error = "missing adapter_config.json in " + magic_prompt_dir;
    return false;
  }
  json::Value cfg_json;
  try {
    cfg_json = json::parse(cfg_txt);
  } catch (const std::exception& exc) {
    error = std::string("invalid adapter_config.json: ") + exc.what();
    return false;
  }
  if (!cfg_json.is_object()) {
    error = "adapter_config.json is not an object";
    return false;
  }
  const int r = static_cast<int>(cfg_json.find("r") ? cfg_json.find("r")->as_double(128) : 128);
  const double alpha =
      cfg_json.find("lora_alpha") ? cfg_json.find("lora_alpha")->as_double(32.0) : 32.0;
  out.rank = r;
  out.scale = r > 0 ? static_cast<float>(alpha / static_cast<double>(r)) : 0.25F;

  // 2. generation_config.json (optional)
  const std::string gen_txt = ReadTextFile(magic_prompt_dir + "/generation_config.json");
  if (!gen_txt.empty()) {
    try {
      auto g = json::parse(gen_txt);
      if (g.is_object()) {
        if (const auto* v = g.find("temperature"))
          out.gen_config.temperature = static_cast<float>(v->as_double(0.7));
        if (const auto* v = g.find("top_k"))
          out.gen_config.top_k = static_cast<int>(v->as_double(20));
        if (const auto* v = g.find("top_p"))
          out.gen_config.top_p = static_cast<float>(v->as_double(0.8));
        if (const auto* eos = g.find("eos_token_id"); eos && eos->is_array()) {
          out.gen_config.eos_token_ids.clear();
          for (const auto& v : eos->items())
            out.gen_config.eos_token_ids.push_back(static_cast<std::int32_t>(v.as_double()));
        }
      }
    } catch (...) {
    }
  }

  // 2b. system_prompts.json (official T2I brief, T2I caption, and edit prompts)
  const std::string sys_txt = ReadTextFile(magic_prompt_dir + "/system_prompts.json");
  if (!sys_txt.empty()) {
    try {
      auto s = json::parse(sys_txt);
      if (s.is_object()) {
        if (const auto* b = s.find("text_to_image_brief"); b && b->is_object())
          out.t2i_brief_system_prompt = b->member_str("text");
        if (const auto* c = s.find("text_to_image_caption"); c && c->is_object())
          out.t2i_caption_system_prompt = c->member_str("text");
        if (const auto* e = s.find("image_to_image"); e && e->is_object())
          out.edit_system_prompt = e->member_str("text");
      }
    } catch (...) {
    }
  }

  // 3. adapter_model.safetensors header
  SafetensorsHeader adapter_hdr;
  if (!ReadSafetensorsHeader(out.adapter_path, adapter_hdr, error))
    return false;

  struct Partial {
    bool has_a{false}, has_b{false};
    std::size_t a_off{0}, b_off{0};
    int a_r{0}, a_in{0}, b_out{0}, b_r{0};
  };
  std::map<std::string, Partial> partials;
  std::map<std::string, int> vis_seen;

  for (const auto& [name, info] : adapter_hdr.tensors.members()) {
    if (name == "__metadata__" || !info.is_object())
      continue;
    if (name.rfind(kAdapterVisPrefix, 0) == 0) {
      vis_seen[name] = 1;
      continue;
    }
    if (name.rfind(kAdapterLmPrefix, 0) != 0)
      continue;
    const auto* dt = info.find("dtype");
    const std::string dtype = dt && dt->is_string() ? dt->str() : "";
    if (dtype != "F32") {
      error = "expected F32 LoRA tensor for " + name + ", got " + dtype;
      return false;
    }
    const auto* shape = info.find("shape");
    const auto* offs = info.find("data_offsets");
    if (!shape || !shape->is_array() || shape->items().size() != 2 || !offs ||
        !offs->is_array() || offs->items().size() != 2) {
      error = "invalid shape/offsets for " + name;
      return false;
    }
    const int d0 = static_cast<int>(shape->items()[0].as_double());
    const int d1 = static_cast<int>(shape->items()[1].as_double());
    const std::size_t data_off = static_cast<std::size_t>(adapter_hdr.data_offset) +
                                 static_cast<std::size_t>(offs->items()[0].as_double());

    const std::string a_suffix = ".lora_A.weight";
    const std::string b_suffix = ".lora_B.weight";
    if (name.size() > a_suffix.size() &&
        name.compare(name.size() - a_suffix.size(), a_suffix.size(), a_suffix) == 0) {
      std::string base = "text_encoder.language_model." +
                         name.substr(kAdapterLmPrefix.size(),
                                     name.size() - kAdapterLmPrefix.size() - a_suffix.size()) +
                         ".weight";
      auto& p = partials[base];
      p.has_a = true;
      p.a_off = data_off;
      p.a_r = d0;
      p.a_in = d1;
    } else if (name.size() > b_suffix.size() &&
               name.compare(name.size() - b_suffix.size(), b_suffix.size(), b_suffix) == 0) {
      std::string base = "text_encoder.language_model." +
                         name.substr(kAdapterLmPrefix.size(),
                                     name.size() - kAdapterLmPrefix.size() - b_suffix.size()) +
                         ".weight";
      auto& p = partials[base];
      p.has_b = true;
      p.b_off = data_off;
      p.b_out = d0;
      p.b_r = d1;
    }
  }
  out.visual_pair_count = vis_seen.size() / 2;

  for (const auto& [base, p] : partials) {
    if (!p.has_a || !p.has_b || p.a_r != p.b_r) {
      error = "incomplete/mismatched LoRA pair for " + base;
      return false;
    }
    out.lm_pairs.push_back(LoraPairEntry{base, p.a_off, p.b_off, p.a_r, p.a_in, p.b_out});
  }

  // 4. lm_head.safetensors header
  SafetensorsHeader lm_hdr;
  if (!ReadSafetensorsHeader(out.lm_head_path, lm_hdr, error))
    return false;
  const auto* lm_info = lm_hdr.tensors.find("lm_head.weight");
  if (!lm_info || !lm_info->is_object()) {
    error = "lm_head.weight missing in " + out.lm_head_path;
    return false;
  }
  const auto* lm_shape = lm_info->find("shape");
  const auto* lm_offs = lm_info->find("data_offsets");
  if (!lm_shape || !lm_shape->is_array() || lm_shape->items().size() != 2 || !lm_offs ||
      !lm_offs->is_array() || lm_offs->items().size() != 2) {
    error = "invalid lm_head.weight shape/offsets";
    return false;
  }
  out.lm_head_rows = static_cast<int>(lm_shape->items()[0].as_double());
  out.lm_head_cols = static_cast<int>(lm_shape->items()[1].as_double());
  out.lm_head_offset = static_cast<std::size_t>(lm_hdr.data_offset) +
                       static_cast<std::size_t>(lm_offs->items()[0].as_double());
  return true;
}

MagicPromptLoraGuard::MagicPromptLoraGuard(Runtime& rt, const MagicPromptAssets& assets) : rt_(rt) {
  std::vector<float> a_host;
  std::vector<float> b_host;
  backups_.reserve(assets.lm_pairs.size());

  try {
    for (const auto& pair : assets.lm_pairs) {
      Matrix w = rt_.Weight(pair.base_weight_name);
      if (w.fp32 || w.rows != pair.out_dim || w.cols != pair.in_dim)
        throw std::runtime_error("LoRA shape/layout mismatch for " + pair.base_weight_name);

      Backup bk;
      bk.device_ptr = w.data;
      bk.bytes = w.byte_size();
      Check(hipMalloc(&bk.backup_ptr, bk.bytes));
      Check(hipMemcpyAsync(bk.backup_ptr, bk.device_ptr, bk.bytes, hipMemcpyDeviceToDevice,
                           rt_.stream()));
      backups_.push_back(bk);

      const std::size_t a_elems = static_cast<std::size_t>(pair.rank) * pair.in_dim;
      const std::size_t b_elems = static_cast<std::size_t>(pair.out_dim) * pair.rank;
      a_host.resize(a_elems);
      b_host.resize(b_elems);
      ReadFileSlice(assets.adapter_path, pair.a_offset, a_host.data(), a_elems * sizeof(float));
      ReadFileSlice(assets.adapter_path, pair.b_offset, b_host.data(), b_elems * sizeof(float));

      Matrix a_dev = rt_.UploadRaw(a_host.data(), a_elems * sizeof(float));
      Matrix b_dev = rt_.UploadRaw(b_host.data(), b_elems * sizeof(float));
      MergeLoraBf16(reinterpret_cast<std::uint16_t*>(w.data),
                    reinterpret_cast<const float*>(a_dev.data),
                    reinterpret_cast<const float*>(b_dev.data), pair.out_dim, pair.in_dim,
                    pair.rank, assets.scale, w.packed, rt_.stream());
      rt_.Synchronize();
    }
  } catch (...) {
    for (const auto& bk : backups_) {
      (void)hipMemcpy(bk.device_ptr, bk.backup_ptr, bk.bytes, hipMemcpyDeviceToDevice);
      (void)hipFree(bk.backup_ptr);
    }
    backups_.clear();
    throw;
  }
}

MagicPromptLoraGuard::~MagicPromptLoraGuard() {
  for (const auto& bk : backups_) {
    if (bk.backup_ptr != nullptr && bk.device_ptr != nullptr) {
      (void)hipMemcpyAsync(bk.device_ptr, bk.backup_ptr, bk.bytes, hipMemcpyDeviceToDevice,
                           rt_.stream());
      (void)hipFree(bk.backup_ptr);
    }
  }
  if (!backups_.empty())
    (void)hipStreamSynchronize(rt_.stream());
}

MagicPromptGenerator::MagicPromptGenerator(Runtime& rt, const MagicPromptAssets& assets)
    : rt_(rt), assets_(assets) {
  const std::size_t bytes =
      static_cast<std::size_t>(assets.lm_head_rows) * assets.lm_head_cols * sizeof(std::uint16_t);
  std::vector<std::uint16_t> host(bytes / sizeof(std::uint16_t));
  ReadFileSlice(assets.lm_head_path, assets.lm_head_offset, host.data(), bytes);
  lm_head_ = rt_.Raw(bytes);
  lm_head_.rows = assets.lm_head_rows;
  lm_head_.cols = assets.lm_head_cols;
  Check(hipMemcpyAsync(lm_head_.data, host.data(), bytes, hipMemcpyHostToDevice, rt_.stream()));
  rt_.Synchronize();
}

std::vector<std::int32_t> MagicPromptGenerator::Generate(
    std::span<const std::int32_t> prompt_ids, const MagicPromptGenConfig& cfg,
    const ext::CancellationCheck& cancelled, const Matrix* image_embeds,
    const Matrix* deepstack) {
  using T = TextConfig;
  if (prompt_ids.empty())
    throw std::invalid_argument("MagicPromptGenerator: empty prompt");
  const int n_prompt = static_cast<int>(prompt_ids.size());
  const int max_total = std::min(T::kMaxTokens, n_prompt + std::max(1, cfg.max_new_tokens));

  // Locate <|image_pad|> (151655) positions in prefill prompt for vision injection.
  std::vector<int> img_positions;
  if (image_embeds != nullptr && image_embeds->rows > 0) {
    for (int i = 0; i < n_prompt; ++i) {
      if (prompt_ids[static_cast<std::size_t>(i)] == 151655)
        img_positions.push_back(i);
    }
    if (static_cast<int>(img_positions.size()) != image_embeds->rows) {
      throw std::runtime_error("MagicPromptGenerator: image_pad count (" +
                               std::to_string(img_positions.size()) + ") != vision tokens (" +
                               std::to_string(image_embeds->rows) + ")");
    }
  }

  MagicPromptLoraGuard guard(rt_, assets_);

  // Precompute RoPE tables for the full sequence [0..max_total-1]
  text::RopeTables rope_full = text::MakeRopeTables(rt_, max_total, T::kRopeTheta);
  // Pre-allocate head-major KV cache per layer: [kKvHeads * max_total, kHeadDim] BF16
  std::vector<Matrix> k_cache(T::kLayers);
  std::vector<Matrix> v_cache(T::kLayers);
  for (int l = 0; l < T::kLayers; ++l) {
    k_cache[static_cast<std::size_t>(l)] = rt_.New(T::kKvHeads * max_total, T::kHeadDim);
    v_cache[static_cast<std::size_t>(l)] = rt_.New(T::kKvHeads * max_total, T::kHeadDim);
  }

  auto run_step = [&](std::span<const std::int32_t> step_ids, int start_pos) -> Matrix {
    const int n = static_cast<int>(step_ids.size());
    const int kv_len = start_pos + n;
    std::vector<std::uint32_t> tok(step_ids.begin(), step_ids.end());
    Matrix h = rt_.Lookup(rt_.Weight(std::string(kLmPrefix) + "embed_tokens.weight"), tok);
    rt_.Synchronize();

    // Inject Qwen3-VL vision embeddings into <|image_pad|> rows during prefill.
    if (start_pos == 0 && image_embeds != nullptr && !img_positions.empty()) {
      for (std::size_t k = 0; k < img_positions.size(); ++k) {
        rt_.CopyRows(*image_embeds, static_cast<int>(k), h, img_positions[k], 1);
      }
    }

    // Slice RoPE rows [start_pos, start_pos + n)
    text::RopeTables rope_step;
    rope_step.rows = n;
    rope_step.cos = rt_.New(n, rope_full.cos.cols);
    rope_step.sin = rt_.New(n, rope_full.sin.cols);
    rt_.CopyRows(rope_full.cos, start_pos, rope_step.cos, 0, n);
    rt_.CopyRows(rope_full.sin, start_pos, rope_step.sin, 0, n);

    std::vector<int> limits_host(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
      limits_host[static_cast<std::size_t>(i)] = start_pos + i + 1;
    Matrix limits = rt_.UploadRaw(limits_host.data(), limits_host.size() * sizeof(int));

    Matrix q_hm = rt_.New(T::kHeads * n, T::kHeadDim);
    Matrix k_hm = rt_.New(T::kKvHeads * n, T::kHeadDim);
    Matrix v_hm = rt_.New(T::kKvHeads * n, T::kHeadDim);

    for (int l = 0; l < T::kLayers; ++l) {
      if (cancelled && cancelled())
        throw std::runtime_error("magic prompt generation cancelled");
      const auto lp = LayerPrefix(l);
      Matrix x = text::RmsNorm(rt_, h, rt_.Weight(lp + "input_layernorm.weight"), T::kRmsEps);
      Matrix q = rt_.Linear(x, lp + "self_attn.q_proj", false);
      Matrix k = rt_.Linear(x, lp + "self_attn.k_proj", false);
      Matrix v = rt_.Linear(x, lp + "self_attn.v_proj", false);
      text::QkNormRope(rt_, q, rt_.Weight(lp + "self_attn.q_norm.weight"), rope_step, q_hm,
                       T::kHeads, T::kRmsEps);
      text::QkNormRope(rt_, k, rt_.Weight(lp + "self_attn.k_norm.weight"), rope_step, k_hm,
                       T::kKvHeads, T::kRmsEps);
      rt_.TransposeHeadMajor128(v, v_hm, T::kKvHeads);

      // Append new K/V into per-layer cache
      rt_.CopyHeadMajorSlice(k_hm, n, 0, k_cache[l], max_total, start_pos, n, T::kKvHeads);
      rt_.CopyHeadMajorSlice(v_hm, n, 0, v_cache[l], max_total, start_pos, n, T::kKvHeads);

      // Gather active prefix [0, kv_len) for attention
      Matrix k_view = rt_.New(T::kKvHeads * kv_len, T::kHeadDim);
      Matrix v_view = rt_.New(T::kKvHeads * kv_len, T::kHeadDim);
      rt_.CopyHeadMajorSlice(k_cache[l], max_total, 0, k_view, kv_len, 0, kv_len, T::kKvHeads);
      rt_.CopyHeadMajorSlice(v_cache[l], max_total, 0, v_view, kv_len, 0, kv_len, T::kKvHeads);

      Matrix attn = rt_.Attention(q_hm, k_view, v_view, T::kHeads, T::kKvHeads, n, kv_len, 0, n,
                                  reinterpret_cast<const int*>(limits.data));
      Matrix o = rt_.Linear(attn, lp + "self_attn.o_proj", false);
      Matrix out = rt_.Add(h, o);
      Matrix m =
          text::RmsNorm(rt_, out, rt_.Weight(lp + "post_attention_layernorm.weight"), T::kRmsEps);
      Matrix mlp = rt_.GatedMlp(m, lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight",
                                lp + "mlp.down_proj.weight");
      rt_.AddInplace(out, mlp);
      // Add DeepStack vision features after text decoder layers 0, 1, 2 during prefill.
      if (start_pos == 0 && deepstack != nullptr && l < 3 && !img_positions.empty() &&
          deepstack[l].data != nullptr && deepstack[l].rows == static_cast<int>(img_positions.size())) {
        Matrix ds_row = rt_.New(1, T::kHidden);
        Matrix h_row = rt_.New(1, T::kHidden);
        for (std::size_t k = 0; k < img_positions.size(); ++k) {
          rt_.CopyRows(deepstack[l], static_cast<int>(k), ds_row, 0, 1);
          rt_.CopyRows(out, img_positions[k], h_row, 0, 1);
          rt_.AddInplace(h_row, ds_row);
          rt_.CopyRows(h_row, 0, out, img_positions[k], 1);
        }
      }
      h = std::move(out);
    }

    // Take last token hidden state and apply final norm
    Matrix last = rt_.New(1, T::kHidden);
    rt_.CopyRows(h, n - 1, last, 0, 1);
    return text::RmsNorm(rt_, last, rt_.Weight(std::string(kLmPrefix) + "norm.weight"), T::kRmsEps);
  };

  std::mt19937_64 rng(cfg.seed);
  std::vector<float> logits;
  std::vector<std::int32_t> generated;

  // 1. Prefill
  Matrix last_h = run_step(prompt_ids, 0);
  ComputeLastTokenLogits(rt_, last_h, lm_head_, logits);
  int cur_pos = n_prompt;

  // 2. Autoregressive decode
  while (cur_pos < max_total && static_cast<int>(generated.size()) < cfg.max_new_tokens) {
    if (cancelled && cancelled())
      throw std::runtime_error("magic prompt generation cancelled");
    const std::int32_t next_id = SampleToken(logits, cfg, rng);
    if (std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), next_id) !=
        cfg.eos_token_ids.end()) {
      break;
    }
    generated.push_back(next_id);
    std::int32_t one = next_id;
    last_h = run_step(std::span<const std::int32_t>(&one, 1), cur_pos);
    ComputeLastTokenLogits(rt_, last_h, lm_head_, logits);
    ++cur_pos;
  }
  return generated;
}

namespace {

std::string ReducedAspectRatio(int w, int h) {
  const int g = std::gcd(std::max(1, w), std::max(1, h));
  return std::to_string(std::max(1, w) / g) + ":" + std::to_string(std::max(1, h) / g);
}

// Reconstructs raw UTF-8 text from Qwen2 byte-level BPE token ids using
// tokenizer.json's model.vocab and added_tokens.
std::string DecodeTokensFromFile(const std::string& tokenizer_json_path,
                                 std::span<const std::int32_t> ids) {
  const std::string txt = ReadTextFile(tokenizer_json_path);
  if (txt.empty())
    return {};
  json::Value root;
  try {
    root = json::parse(txt);
  } catch (...) {
    return {};
  }
  std::map<std::int32_t, std::string> id_to_piece;
  if (const auto* model = root.find("model"); model && model->is_object()) {
    if (const auto* vocab = model->find("vocab"); vocab && vocab->is_object()) {
      for (const auto& [tok, val] : vocab->members())
        id_to_piece[static_cast<std::int32_t>(val.as_double())] = tok;
    }
  }
  if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
    for (const auto& item : added->items()) {
      if (!item.is_object())
        continue;
      const auto* idv = item.find("id");
      const auto* cv = item.find("content");
      if (idv && cv && cv->is_string())
        id_to_piece[static_cast<std::int32_t>(idv->as_double())] = cv->str();
    }
  }

  // Build GPT-2 byte decoder map: unicode codepoint -> byte (0..255)
  std::map<std::uint32_t, std::uint8_t> cp_to_byte;
  std::uint32_t extra = 0;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    cp_to_byte[direct ? static_cast<std::uint32_t>(b) : (256U + extra++)] =
        static_cast<std::uint8_t>(b);
  }

  std::string out;
  for (std::int32_t id : ids) {
    if (id == 151645 || id == 151643)
      continue;
    const auto it = id_to_piece.find(id);
    if (it == id_to_piece.end())
      continue;
    const std::string& piece = it->second;
    std::size_t i = 0;
    while (i < piece.size()) {
      const auto c0 = static_cast<unsigned char>(piece[i]);
      std::uint32_t cp = c0;
      std::size_t step = 1;
      if ((c0 & 0xE0U) == 0xC0U && i + 1 < piece.size()) {
        cp = ((c0 & 0x1FU) << 6U) | (static_cast<unsigned char>(piece[i + 1]) & 0x3FU);
        step = 2;
      } else if ((c0 & 0xF0U) == 0xE0U && i + 2 < piece.size()) {
        cp = ((c0 & 0x0FU) << 12U) | ((static_cast<unsigned char>(piece[i + 1]) & 0x3FU) << 6U) |
             (static_cast<unsigned char>(piece[i + 2]) & 0x3FU);
        step = 3;
      } else if ((c0 & 0xF8U) == 0xF0U && i + 3 < piece.size()) {
        cp = ((c0 & 0x07U) << 18U) | ((static_cast<unsigned char>(piece[i + 1]) & 0x3FU) << 12U) |
             ((static_cast<unsigned char>(piece[i + 2]) & 0x3FU) << 6U) |
             (static_cast<unsigned char>(piece[i + 3]) & 0x3FU);
        step = 4;
      }
      if (const auto bit = cp_to_byte.find(cp); bit != cp_to_byte.end())
        out.push_back(static_cast<char>(bit->second));
      else
        out.append(piece.data() + i, step);
      i += step;
    }
  }
  return out;
}

std::string FormatChatPrompt(const std::string& system_text, const std::string& user_text) {
  return "<|im_start|>system\n" + system_text + "<|im_end|>\n<|im_start|>user\n" + user_text +
         "<|im_end|>\n<|im_start|>assistant\n";
}

}  // namespace

std::string MagicPromptGenerator::ExpandTextToImage(
    const std::string& short_prompt, int width, int height, std::uint64_t seed,
    const std::function<std::vector<std::int32_t>(std::string_view)>& encode,
    const std::string& tokenizer_json_path, const ext::CancellationCheck& cancelled) {
  if (assets_.t2i_brief_system_prompt.empty() || assets_.t2i_caption_system_prompt.empty())
    return short_prompt;
  const std::string ar = ReducedAspectRatio(width, height);

  // Pass 1: brief expansion
  MagicPromptGenConfig cfg = assets_.gen_config;
  cfg.seed = seed;
  cfg.max_new_tokens = 512;
  const std::string p1 = FormatChatPrompt(
      assets_.t2i_brief_system_prompt, "Aspect ratio: " + ar + "\nPrompt: " + short_prompt);
  const auto ids1 = encode(p1);
  const auto gen1 = Generate(ids1, cfg, cancelled);
  const std::string brief = DecodeTokensFromFile(tokenizer_json_path, gen1);
  if (brief.empty())
    return short_prompt;

  // Pass 2: minified JSON caption composition
  cfg.seed = seed + 1;
  cfg.max_new_tokens = 1024;
  const std::string p2 = FormatChatPrompt(
      assets_.t2i_caption_system_prompt, "Aspect ratio: " + ar + "\nPrompt: " + brief);
  const auto ids2 = encode(p2);
  const auto gen2 = Generate(ids2, cfg, cancelled);
  const std::string caption = DecodeTokensFromFile(tokenizer_json_path, gen2);
  return caption.empty() ? short_prompt : caption;
}

std::string MagicPromptGenerator::ExpandEdit(
    const std::string& edit_request, std::span<const ext::ImageBuffer> images,
    const std::string& text_encoder_safetensors_path, std::uint64_t seed,
    const std::function<std::vector<std::int32_t>(std::string_view)>& encode,
    const std::string& tokenizer_json_path, const ext::CancellationCheck& cancelled) {
  if (images.empty() || assets_.edit_system_prompt.empty())
    return edit_request;

  // 1. Encode each reference image with the Qwen3-VL VisionTower + visual LoRA.
  VisionTower vision(rt_, text_encoder_safetensors_path, assets_.adapter_path, assets_.scale);
  std::vector<VisionTokens> encoded;
  encoded.reserve(images.size());
  int total_tokens = 0;
  for (const auto& img : images) {
    if (cancelled && cancelled())
      throw std::runtime_error("magic prompt edit cancelled");
    auto vt = vision.Encode(img, 512 * 512);
    total_tokens += vt.num_tokens();
    encoded.push_back(std::move(vt));
  }

  // 2. Concatenate image embeddings & deepstack[0..2] across all reference images.
  Matrix all_embeds = rt_.New(total_tokens, TextConfig::kHidden);
  Matrix all_ds[3];
  for (int ds = 0; ds < 3; ++ds)
    all_ds[ds] = rt_.New(total_tokens, TextConfig::kHidden);
  int offset = 0;
  for (const auto& vt : encoded) {
    const int cnt = vt.num_tokens();
    rt_.CopyRows(vt.embeds, 0, all_embeds, offset, cnt);
    for (int ds = 0; ds < 3; ++ds)
      rt_.CopyRows(vt.deepstack[ds], 0, all_ds[ds], offset, cnt);
    offset += cnt;
  }

  // 3. Build official Qwen3-VL image_to_image chat prompt.
  std::string user_text;
  for (std::size_t i = 0; i < images.size(); ++i) {
    const std::string ar = ReducedAspectRatio(images[i].width, images[i].height);
    user_text += "Image " + std::to_string(i + 1) + " (aspect ratio " + ar +
                 "): <|vision_start|>";
    for (int t = 0; t < encoded[i].num_tokens(); ++t)
      user_text += "<|image_pad|>";
    user_text += "<|vision_end|>\n";
  }
  user_text += "Edit request: " + edit_request;

  const std::string chat = FormatChatPrompt(assets_.edit_system_prompt, user_text);
  const auto prompt_ids = encode(chat);

  MagicPromptGenConfig cfg = assets_.gen_config;
  cfg.seed = seed;
  cfg.max_new_tokens = 1024;
  const auto gen = Generate(prompt_ids, cfg, cancelled, &all_embeds, all_ds);
  const std::string caption = DecodeTokensFromFile(tokenizer_json_path, gen);
  return caption.empty() ? edit_request : caption;
}

}  // namespace gufo::models::ideogram46::hip
