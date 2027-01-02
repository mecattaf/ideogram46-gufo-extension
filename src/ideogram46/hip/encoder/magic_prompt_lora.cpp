// Magic prompt: KV-cached generation with the LoRA on the text encoder. The
// procedure is expand_as_trained and Qwen3VlLoraMagicPrompt._generate of
// ideogram-oss/ideogram4.6@8d4685de (Apache-2.0),
// src/ideogram4/lora_magic_prompt.py; the decoder layer and the injection of
// the image features follow transformers 5.23.0 modeling_qwen3_vl.py
// (Apache-2.0): Qwen3VLTextDecoderLayer, Qwen3VLModel.forward and
// Qwen3VLTextModel._deepstack_process.
#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

#include "ideogram46/hip/common/memory.hpp"
#include "ideogram46/hip/encoder/vision_tower.hpp"
#include "ideogram46/host/image_io.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

using T = TextConfig;
namespace mp = magic_prompt;

constexpr std::string_view kPrefix = "text_encoder.language_model.";
constexpr std::uint64_t kHostReserve = 4ULL << 30U;
// Activations of the prefill per prompt token (the FP32 inputs and outputs of
// the 12,288-wide MLP projections dominate), of one 1024x1024 reference in the
// vision tower (4,096 x 4,096 scores for 16 heads in FP32 and BF16), and room
// for everything else.
constexpr std::uint64_t kPrefillBytesPerToken = 384ULL << 10U;
constexpr std::uint64_t kVisionActivations = 2ULL << 30U;
constexpr std::uint64_t kHeadroom = 1ULL << 30U;

void Cancel(const ext::CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

std::uint64_t CacheBytes(std::uint64_t tokens) {
  return tokens * T::kLayers * 2 * T::kKvHeads * T::kHeadDim * sizeof(std::uint16_t);
}

// Rows [row, row + count) of `m`, sharing its memory.
Matrix Rows(const Matrix& m, int row, int count) {
  Matrix view = m;
  view.data = static_cast<char*>(m.data) +
              static_cast<std::size_t>(row) * m.cols * m.element_size();
  view.rows = count;
  return view;
}

}  // namespace

std::int32_t SampleToken(std::span<const float> logits, const SamplingConfig& config,
                         double uniform) {
  if (logits.empty())
    throw std::logic_error("ideogram46 magic prompt: no logits");
  if (!(config.temperature > 0))
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                     logits.begin());
  std::vector<std::int32_t> order(logits.size());
  std::iota(order.begin(), order.end(), 0);
  const auto keep =
      config.top_k > 0 ? std::min<std::size_t>(static_cast<std::size_t>(config.top_k), order.size())
                       : order.size();
  const auto larger = [&](std::int32_t a, std::int32_t b) {
    const float x = logits[static_cast<std::size_t>(a)], y = logits[static_cast<std::size_t>(b)];
    return x != y ? x > y : a < b;
  };
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                    larger);
  order.resize(keep);
  std::vector<double> p(keep);
  const double top = logits[static_cast<std::size_t>(order[0])];
  for (std::size_t i = 0; i < keep; ++i)
    p[i] = std::exp((logits[static_cast<std::size_t>(order[i])] - top) / config.temperature);
  const double total = std::accumulate(p.begin(), p.end(), 0.0);
  std::size_t nucleus = 0;
  double mass = 0;
  while (nucleus < keep && mass < config.top_p * total)
    mass += p[nucleus++];
  double left = uniform * mass;
  for (std::size_t i = 0; i < nucleus; ++i) {
    left -= p[i];
    if (left < 0)
      return order[i];
  }
  return order[nucleus - 1];
}

Matrix UploadTensor(Runtime& rt, const Weight& weight) {
  const int rows = weight.shape.size() > 1 ? weight.shape[0] : 1;
  const int cols = static_cast<int>(weight.numel() / static_cast<std::size_t>(rows));
  Matrix m = weight.bf16() ? rt.New(rows, cols) : rt.NewF32(rows, cols);
  Check(hipMemcpyAsync(m.data, weight.data, weight.bytes, hipMemcpyHostToDevice, rt.stream()));
  return m;
}

LoraPair UploadLora(Runtime& rt, const MagicPromptFiles& files, const std::string& layer) {
  return {UploadTensor(rt, files.Get(layer + ".lora_A.weight")),
          UploadTensor(rt, files.Get(layer + ".lora_B.weight"))};
}

// State of one call. The keys and values of all tokens live in buffers sized
// for the whole call, so a step allocates only same-sized activations; they
// start as zeros because the attention kernel loads (and masks) the rest of
// the last 32-key tile.
struct MagicPromptGenerator::Cache {
  int capacity;
  int length{0};
  text::RopeTables rope;
  std::vector<int> limits_host;
  Matrix limits;
  std::vector<Matrix> k, v;

  Cache(Runtime& rt, const mp::Positions& positions, int new_tokens)
      : capacity(static_cast<int>(positions.prompt.size()) + new_tokens) {
    auto all = positions.prompt;
    for (int i = 0; i < new_tokens; ++i)
      all.push_back({positions.next + i, positions.next + i, positions.next + i});
    rope = text::MakeRopeTables(rt, all, T::kRopeTheta);
    limits_host.resize(static_cast<std::size_t>(capacity));
    std::iota(limits_host.begin(), limits_host.end(), 1);
    limits = rt.UploadRaw(limits_host.data(), limits_host.size() * sizeof(int));
    for (int l = 0; l < T::kLayers; ++l)
      for (auto* list : {&k, &v}) {
        list->push_back(rt.New(T::kKvHeads * capacity, T::kHeadDim));
        Check(hipMemsetAsync(list->back().data, 0, list->back().byte_size(), rt.stream()));
      }
    rt.Synchronize();  // limits_host is pageable
  }
};

MagicPromptGenerator::MagicPromptGenerator(Runtime& rt, const MagicPromptFiles& files,
                                           const Tokenizer& tokenizer)
    : rt_(rt), files_(files), tokenizer_(tokenizer), sampling_(files.sampling()) {
  if (tokenizer.TokenId(mp::kImagePad) != mp::kImagePadId)
    throw std::runtime_error("ideogram46 magic prompt: unexpected image token id");
}

MagicPromptGenerator::~MagicPromptGenerator() = default;

std::size_t MagicPromptGenerator::ResidentBytes() const {
  return (layers_.empty() ? 0 : files_.Bytes("language_model.") + files_.Bytes("lm_head.")) +
         (vision_ ? files_.Bytes("visual.") : 0);
}

void MagicPromptGenerator::Load(bool vision, int prompt_tokens) {
  const bool load_text = layers_.empty();
  const bool load_vision = vision && !vision_;
  std::uint64_t needed = CacheBytes(static_cast<std::uint64_t>(prompt_tokens) + mp::kMaxNewTokens) +
                         static_cast<std::uint64_t>(prompt_tokens) * kPrefillBytesPerToken +
                         kHeadroom;
  if (vision)
    needed += kVisionActivations;
  if (load_text)
    needed += files_.Bytes("language_model.") + files_.Bytes("lm_head.");
  if (load_vision)
    needed += files_.Bytes("visual.");
  const auto memory = QueryDeviceMemory();
  const std::uint64_t available = memory.Available(kHostReserve);
  if (memory.hip_valid && available < needed)
    throw ext::ImageResourceError("ideogram46 magic prompt needs " + std::to_string(needed >> 20U) +
                                  " MiB of device memory, " + std::to_string(available >> 20U) +
                                  " MiB available");
  if (load_text) {
    // Only complete sets are kept, so a later request retries a failed load.
    std::vector<Layer> layers;
    for (int l = 0; l < T::kLayers; ++l) {
      const auto p = "language_model.layers." + std::to_string(l) + ".";
      const auto lora = [&](const char* name) { return UploadLora(rt_, files_, p + name); };
      layers.push_back({lora("self_attn.q_proj"), lora("self_attn.k_proj"),
                        lora("self_attn.v_proj"), lora("self_attn.o_proj"), lora("mlp.gate_proj"),
                        lora("mlp.up_proj"), lora("mlp.down_proj")});
    }
    lm_head_ = UploadTensor(rt_, files_.Get("lm_head.weight"));
    rt_.Synchronize();
    layers_ = std::move(layers);
  }
  if (load_vision)
    vision_ = std::make_unique<VisionTower>(rt_, files_);
}

Matrix MagicPromptGenerator::Project(const Matrix& x, const Matrix& x_f32, const std::string& name,
                                     const LoraPair& lora) {
  Matrix out = rt_.Linear(x, name, false);
  AddLora(rt_, x_f32, lora, files_.lora_scale(), out);
  return out;
}

// Runs the tokens embedded in `h` at positions [cache.length, +rows) through
// the 36 layers and returns the normed last row.
Matrix MagicPromptGenerator::Forward(Matrix h, Cache& cache, std::span<const VisionTokens> images,
                                     std::span<const int> image_rows,
                                     const ext::CancellationCheck& cancelled) {
  const int n = h.rows;
  const int start = cache.length;
  if (n < 1 || start + n > cache.capacity)
    throw std::logic_error("ideogram46 magic prompt: sequence exceeds its cache");
  const text::RopeTables rope{Rows(cache.rope.cos, start, n), Rows(cache.rope.sin, start, n), n};
  const auto* limits = reinterpret_cast<const int*>(cache.limits.data) + start;
  Matrix q_hm = rt_.New(T::kHeads * n, T::kHeadDim);
  Matrix k_hm = rt_.New(T::kKvHeads * n, T::kHeadDim);
  Matrix v_hm = rt_.New(T::kKvHeads * n, T::kHeadDim);
  for (int l = 0; l < T::kLayers; ++l) {
    Cancel(cancelled);
    const auto index = static_cast<std::size_t>(l);
    const auto lp = std::string(kPrefix) + "layers." + std::to_string(l) + ".";
    const auto& lora = layers_[index];
    Matrix x = text::RmsNorm(rt_, h, rt_.Weight(lp + "input_layernorm.weight"), T::kRmsEps);
    Matrix x_f32 = rt_.ToF32(x);
    Matrix q = Project(x, x_f32, lp + "self_attn.q_proj", lora.q);
    Matrix k = Project(x, x_f32, lp + "self_attn.k_proj", lora.k);
    Matrix v = Project(x, x_f32, lp + "self_attn.v_proj", lora.v);
    text::QkNormRope(rt_, q, rt_.Weight(lp + "self_attn.q_norm.weight"), rope, q_hm, T::kHeads,
                     T::kRmsEps);
    text::QkNormRope(rt_, k, rt_.Weight(lp + "self_attn.k_norm.weight"), rope, k_hm, T::kKvHeads,
                     T::kRmsEps);
    rt_.TransposeHeadMajor128(v, v_hm, T::kKvHeads);
    rt_.CopyHeadMajorSlice(k_hm, n, 0, cache.k[index], cache.capacity, start, n, T::kKvHeads);
    rt_.CopyHeadMajorSlice(v_hm, n, 0, cache.v[index], cache.capacity, start, n, T::kKvHeads);
    Matrix attn = rt_.Attention(q_hm, cache.k[index], cache.v[index], T::kHeads, T::kKvHeads, n,
                                cache.capacity, 0, n, limits);
    Matrix o = Project(attn, rt_.ToF32(attn), lp + "self_attn.o_proj", lora.o);
    Matrix out = rt_.Add(h, o);
    Matrix m =
        text::RmsNorm(rt_, out, rt_.Weight(lp + "post_attention_layernorm.weight"), T::kRmsEps);
    Matrix m_f32 = rt_.ToF32(m);
    Matrix hidden = GatedProduct(rt_, Project(m, m_f32, lp + "mlp.gate_proj", lora.gate),
                                 Project(m, m_f32, lp + "mlp.up_proj", lora.up));
    Matrix mlp = Project(hidden, rt_.ToF32(hidden), lp + "mlp.down_proj", lora.down);
    rt_.AddInplace(out, mlp);
    if (l < 3)
      for (std::size_t i = 0; i < images.size(); ++i) {
        Matrix rows = Rows(out, image_rows[i], images[i].count());
        rt_.AddInplace(rows, images[i].deepstack[index]);
      }
    if (probe_ && start == 0)
      probe_("layer" + std::to_string(l), out);
    h = std::move(out);
  }
  cache.length += n;
  return text::RmsNorm(rt_, Rows(h, n - 1, 1), rt_.Weight(std::string(kPrefix) + "norm.weight"),
                       T::kRmsEps);
}

Generated MagicPromptGenerator::Generate(const TokenIds& ids, std::span<const VisionTokens> images,
                                         std::uint64_t seed,
                                         const ext::CancellationCheck& cancelled) {
  if (ids.empty() || static_cast<int>(ids.size()) > mp::kMaxPromptTokens)
    throw std::invalid_argument("the magic prompt needs " + std::to_string(ids.size()) +
                                " prompt tokens; at most " +
                                std::to_string(mp::kMaxPromptTokens) + " are supported");
  std::vector<ReferenceGrid> grids;
  std::vector<int> image_rows;
  for (const auto& image : images)
    grids.push_back(image.grid);
  const auto positions = mp::TextPositions(ids, grids);
  if (!images.empty())
    for (std::size_t i = 0; i < ids.size();)
      if (ids[i] == mp::kImagePadId) {
        image_rows.push_back(static_cast<int>(i));
        i += static_cast<std::size_t>(grids[image_rows.size() - 1].tokens());
      } else {
        ++i;
      }

  const auto probe_ids = [&](std::string_view name, const TokenIds& values) {
    if (probe_ && !values.empty())
      probe_(name, rt_.UploadF32(std::vector<float>(values.begin(), values.end()), 1,
                                 static_cast<int>(values.size())));
  };
  probe_ids("prompt_ids", ids);

  Cache cache(rt_, positions, mp::kMaxNewTokens);
  const Matrix table = rt_.Weight(std::string(kPrefix) + "embed_tokens.weight");
  const auto embed = [&](std::span<const std::int32_t> tokens) {
    const std::vector<std::uint32_t> rows(tokens.begin(), tokens.end());
    Matrix h = rt_.Lookup(table, rows);
    rt_.Synchronize();  // Lookup copies `rows` from pageable memory
    return h;
  };
  Matrix h = embed(ids);
  for (std::size_t i = 0; i < images.size(); ++i)
    rt_.CopyRows(images[i].embeds, 0, h, image_rows[i], images[i].count());

  std::mt19937_64 rng(seed);
  Generated out;
  Matrix last = Forward(std::move(h), cache, images, image_rows, cancelled);
  // The prefill's buffers are the size of the prompt; the steps cannot reuse
  // them.
  rt_.Trim();
  for (int step = 0; step < mp::kMaxNewTokens; ++step) {
    const auto logits = Logits(rt_, last, lm_head_);
    if (probe_ && step == 0)
      probe_("logits", rt_.UploadF32(logits, 1, static_cast<int>(logits.size())));
    const double uniform = static_cast<double>(rng() >> 11U) * 0x1p-53;
    const auto id = SampleToken(logits, sampling_, uniform);
    if (std::find(sampling_.eos.begin(), sampling_.eos.end(), id) != sampling_.eos.end()) {
      out.complete = true;
      break;
    }
    out.ids.push_back(id);
    if (step + 1 < mp::kMaxNewTokens)
      last = Forward(embed({&out.ids.back(), 1}), cache, {}, {}, cancelled);
  }
  probe_ids("ids", out.ids);
  return out;
}

std::string MagicPromptGenerator::Answer(const Generated& generated) const {
  if (!generated.complete)
    throw std::runtime_error("ideogram46 magic prompt: the answer did not end within " +
                             std::to_string(mp::kMaxNewTokens) +
                             " tokens; try another seed or send a JSON caption");
  return tokenizer_.Decode(generated.ids);
}

std::string MagicPromptGenerator::Expand(const std::string& prompt, int width, int height,
                                         std::span<const ext::ImageBuffer> images,
                                         std::uint64_t seed,
                                         const ext::CancellationCheck& cancelled) {
  if (images.empty()) {
    const auto aspect = mp::LowestTermsAspect(width, height);
    const auto call = [&](const std::string& system, const std::string& text) {
      const auto ids =
          tokenizer_.Encode(mp::ChatPrompt(system, mp::TextToImageUserTurn(aspect, text)));
      Load(false, static_cast<int>(ids.size()));
      auto answer = Answer(Generate(ids, {}, seed, cancelled));
      rt_.Trim();
      return answer;
    };
    const auto brief = mp::ParseBrief(call(files_.brief_prompt(), prompt));
    return mp::ParseTextToImageCaption(call(files_.caption_prompt(), brief));
  }

  // Everything that can reject the request comes before the device work.
  std::vector<RgbImage> prepared;
  std::vector<std::pair<int, int>> sizes;
  std::vector<int> counts;
  for (const auto& image : images) {
    prepared.push_back(mp::PrepareReference(ToRgb(image)));
    sizes.emplace_back(image.width, image.height);
    counts.push_back(VisionTower::Grid(prepared.back()).tokens());
  }
  const auto ids = tokenizer_.Encode(
      mp::ChatPrompt(files_.edit_prompt(), mp::ImageToImageUserTurn(prompt, sizes, counts)));
  Load(true, static_cast<int>(ids.size()));
  std::vector<VisionTokens> encoded;
  for (const auto& image : prepared) {
    Cancel(cancelled);
    encoded.push_back(vision_->Encode(image));
    if (probe_) {
      probe_("vision.embeds", encoded.back().embeds);
      for (int i = 0; i < 3; ++i)
        probe_("vision.deepstack" + std::to_string(i),
               encoded.back().deepstack[static_cast<std::size_t>(i)]);
    }
  }
  rt_.Trim();
  auto answer = Answer(Generate(ids, encoded, seed, cancelled));
  encoded.clear();
  rt_.Trim();
  return mp::ParseInstructionCaption(answer);
}

}  // namespace gufo::models::ideogram46::hip
