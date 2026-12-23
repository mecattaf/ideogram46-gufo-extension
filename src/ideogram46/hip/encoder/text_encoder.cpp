// Qwen3-VL text tower. Forked from flux_klein's EncodePrompt
// (accemlcc/flux-klein-gufo-extension@9a4aea23 hip/pipeline.cpp:150-235, MIT):
// no padding (batch 1, causal limits only), loop over all 36 layers, taps per
// TextConfig::kTaps with layer 35 raw, features stacked with the layer index
// fastest. RMSNorm, q/k norm and RoPE use text_ops (transformers' BF16
// rounding); projections, causal GQA attention (FusedAttention128 with
// per-query key limits) and the fused SwiGLU are the shared runtime's.
// Owner: WP3.
#include "ideogram46/hip/encoder/text_encoder.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/common/memory.hpp"
#include "ideogram46/hip/encoder/text_ops.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

constexpr std::string_view kPrefix = "text_encoder.language_model.";
// Device headroom asked for on top of the tower's weights before uploading:
// staging batches of the bounded upload plus the per-request activations
// (at 2,048 tokens the 13-tap feature buffer alone is 218 MB).
constexpr std::uint64_t kLoadHeadroom = 2ULL << 30U;
constexpr std::uint64_t kHostReserve = 4ULL << 30U;

void Cancel(const ext::CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

std::string LayerPrefix(int l) { return std::string(kPrefix) + "layers." + std::to_string(l) + "."; }

std::string TwoDigits(int v) { return (v < 10 ? "0" : "") + std::to_string(v); }

// Per-sequence state shared by every layer of one forward: RoPE tables,
// causal key limits (query i sees keys [0, i]) and the head-major q/k/v
// buffers. `limits_host` stays alive until the forward has synchronised.
struct Scratch {
  text::RopeTables rope;
  std::vector<int> limits_host;
  Matrix limits;
  Matrix q_hm, k_hm, v_hm;

  Scratch(Runtime& rt, int n) {
    using T = TextConfig;
    rope = text::MakeRopeTables(rt, n, T::kRopeTheta);
    limits_host.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
      limits_host[static_cast<std::size_t>(i)] = i + 1;
    limits = rt.UploadRaw(limits_host.data(), limits_host.size() * sizeof(int));
    q_hm = rt.New(T::kHeads * n, T::kHeadDim);
    k_hm = rt.New(T::kKvHeads * n, T::kHeadDim);
    v_hm = rt.New(T::kKvHeads * n, T::kHeadDim);
  }
};

// One Qwen3-VL decoder layer (transformers Qwen3VLTextDecoderLayer):
//   h = x + o_proj(attn(rope(q_norm(q)), rope(k_norm(k)), v))   with x' = input_layernorm(x)
//   out = h + down(silu(gate(h')) * up(h'))                      with h' = post_attention_layernorm(h)
Matrix RunLayer(Runtime& rt, int l, const Matrix& h, Scratch& s) {
  using T = TextConfig;
  const int n = h.rows;
  const auto lp = LayerPrefix(l);
  Matrix x = text::RmsNorm(rt, h, rt.Weight(lp + "input_layernorm.weight"), T::kRmsEps);
  Matrix q = rt.Linear(x, lp + "self_attn.q_proj", false);
  Matrix k = rt.Linear(x, lp + "self_attn.k_proj", false);
  Matrix v = rt.Linear(x, lp + "self_attn.v_proj", false);
  text::QkNormRope(rt, q, rt.Weight(lp + "self_attn.q_norm.weight"), s.rope, s.q_hm, T::kHeads,
                   T::kRmsEps);
  text::QkNormRope(rt, k, rt.Weight(lp + "self_attn.k_norm.weight"), s.rope, s.k_hm, T::kKvHeads,
                   T::kRmsEps);
  rt.TransposeHeadMajor128(v, s.v_hm, T::kKvHeads);
  Matrix attn = rt.Attention(s.q_hm, s.k_hm, s.v_hm, T::kHeads, T::kKvHeads, n, n, 0, n,
                             reinterpret_cast<const int*>(s.limits.data));
  Matrix o = rt.Linear(attn, lp + "self_attn.o_proj", false);
  Matrix out = rt.Add(h, o);
  Matrix m = text::RmsNorm(rt, out, rt.Weight(lp + "post_attention_layernorm.weight"), T::kRmsEps);
  Matrix mlp = rt.GatedMlp(m, lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight",
                           lp + "mlp.down_proj.weight");
  rt.AddInplace(out, mlp);
  return out;
}

}  // namespace

TextEncoder::TextEncoder(Runtime& rt) : rt_(rt) {}

void TextEncoder::Load() {
  if (loaded_)
    return;
  const std::uint64_t missing = rt_.MissingBytes(kPrefix);
  if (missing > 0) {
    const auto memory = QueryDeviceMemory();
    const std::uint64_t available = memory.Available(kHostReserve);
    if (memory.hip_valid && available < missing + kLoadHeadroom)
      throw InsufficientMemory("ideogram46 text encoder needs " +
                               std::to_string((missing + kLoadHeadroom) >> 20U) +
                               " MiB of device memory, " + std::to_string(available >> 20U) +
                               " MiB available");
    try {
      rt_.UploadMissing(kPrefix);
    } catch (...) {
      // Leave no half-loaded tower behind (a later request retries the load).
      rt_.Evict(kPrefix);
      throw;
    }
  }
  loaded_ = true;
}

void TextEncoder::Release() {
  rt_.Evict(kPrefix);
  loaded_ = false;
}

Matrix TextEncoder::Layer(int l, const Matrix& h_in) {
  using T = TextConfig;
  if (l < 0 || l >= T::kLayers || h_in.cols != T::kHidden || h_in.rows < 1 ||
      h_in.rows > T::kMaxTokens || h_in.fp32 || h_in.packed)
    throw std::invalid_argument("ideogram46 text encoder layer input out of range");
  Scratch scratch(rt_, h_in.rows);
  Matrix out = RunLayer(rt_, l, h_in, scratch);
  rt_.Synchronize();
  return out;
}

Matrix TextEncoder::Encode(std::span<const std::int32_t> ids,
                           const ext::CancellationCheck& cancelled,
                           const StageObserver* observer) {
  using T = TextConfig;
  if (ids.empty() || static_cast<int>(ids.size()) > T::kMaxTokens)
    throw std::invalid_argument("ideogram46 prompt token count out of range");
  for (const auto id : ids)
    if (id < 0 || id >= T::kVocab)
      throw std::invalid_argument("ideogram46 prompt token id out of range");
  Load();
  const int n = static_cast<int>(ids.size());
  const std::vector<std::uint32_t> tokens(ids.begin(), ids.end());
  Matrix h = rt_.Lookup(rt_.Weight(std::string(kPrefix) + "embed_tokens.weight"), tokens);
  // Lookup copies `tokens` asynchronously from pageable memory.
  rt_.Synchronize();
  Observe(rt_, observer, "enc.embed", h);

  Scratch scratch(rt_, n);
  Matrix stacked = rt_.New(n, T::kTapCount * T::kHidden);
  int slot = 0;
  for (int l = 0; l < T::kLayers; ++l) {
    Cancel(cancelled);
    if (l == 0 || l == 17 || l == 35)
      Observe(rt_, observer, "enc.layer" + TwoDigits(l) + ".in", h);
    h = RunLayer(rt_, l, h, scratch);
    if (slot < T::kTapCount && T::kTaps[static_cast<std::size_t>(slot)] == l) {
      text::GatherTap(rt_, h, stacked, slot, T::kTapCount);
      Observe(rt_, observer, "enc.tap" + TwoDigits(slot), h);
      ++slot;
    }
  }
  if (slot != T::kTapCount)
    throw std::logic_error("ideogram46 text encoder: tap schedule mismatch");
  Observe(rt_, observer, "enc.features", stacked);
  rt_.Synchronize();
  return stacked;
}

}  // namespace gufo::models::ideogram46::hip
