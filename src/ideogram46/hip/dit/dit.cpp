// Ideogram 4.6 DiT. Block skeleton from ming_image's DitBlock
// (mminggmmingg/ming-image-gufo-extension@1cd92eda hip/pipeline.cpp:428-452,
// MIT): the same sandwich-norm block with tanh gates and 1 + scale, here with
// split q/k/v, head_dim 256, QK norm + MRoPE (rope.hpp) and Attend(). The
// modulation chunks are [scale_msa, gate_msa, scale_mlp, gate_mlp] (offsets
// 0, D, 2D, 3D) of layers.N.adaln_modulation(adaln).
//
// Semantics translated from the Apache-2.0 reference
// ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d
// (modeling_ideogram4_6.py Ideogram4_6Transformer.forward L321-L406, the
// block L195-L218, EmbedScalar L235-L253, FinalLayer L256-L265;
// pipeline_ideogram4_6.py sampling loop L929-L945). Owner: WP4.
#include "ideogram46/hip/dit/dit.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/dit/dit_kernels.hpp"
#include "ideogram46/hip/dit/rope.hpp"
#include "ideogram46/stage_dump.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

constexpr std::string_view kPrefix = "transformer.";

std::string Name(std::string_view rest) { return std::string(kPrefix) + std::string(rest); }

std::string LayerPrefix(int l) { return Name("layers.") + std::to_string(l) + "."; }

void ThrowIfCancelled(const ext::CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

/// Observe only frozen dump names (docs/MODEL-CONTRACTS.md).
void ObserveFrozen(Runtime& rt, const StageObserver* observer, const std::string& name,
                   const Matrix& m, std::vector<std::int64_t> shape) {
  if (observer && IsFrozenDumpName(name))
    Observe(rt, observer, name, m, std::move(shape));
}

std::string TwoDigits(int n) {
  char buffer[8];
  std::snprintf(buffer, sizeof buffer, "%02d", n);
  return buffer;
}

}  // namespace

Dit::Dit(Runtime& rt, AttentionPath attention) : rt_(rt), attention_(attention) {}

void Dit::Load() {
  if (loaded_)
    return;
  rt_.UploadMissing(kPrefix);
  loaded_ = true;
}

void Dit::Release() {
  rt_.Evict(kPrefix);
  loaded_ = false;
}

DitInputs Dit::Prepare(const SequenceLayout& layout, const Matrix& features,
                       const Matrix* ref_tokens, const RopeTables& rope,
                       const StageObserver* observer) {
  using D = DitConfig;
  const int n_text = layout.text_tokens, n_ref = layout.reference_tokens();
  const int total = layout.total_tokens();
  if (n_text <= 0 || layout.image_tokens() <= 0)
    throw std::logic_error("ideogram46 DiT: empty text or image segment");
  if (features.fp32 || features.packed || features.rows != n_text ||
      features.cols != D::kLlmFeatures)
    throw std::logic_error("ideogram46 DiT: features must be BF16 [n_text, 53248]");
  if (rope.dim != D::kHeadDim || rope.rows != total ||
      rope.cos.size() != static_cast<std::size_t>(total) * D::kHeadDim ||
      rope.sin.size() != rope.cos.size())
    throw std::logic_error("ideogram46 DiT: rope tables must be [total, 256]");
  if ((n_ref > 0) != (ref_tokens != nullptr && ref_tokens->rows > 0) ||
      (n_ref > 0 && (ref_tokens->rows != n_ref || ref_tokens->cols != D::kRefInChannels)))
    throw std::logic_error("ideogram46 DiT: reference tokens must be [n_ref, 512]");

  DitInputs inputs;
  inputs.layout = layout;
  // llm_cond_proj(llm_cond_norm(features)); the token mask is all ones for
  // the text rows of a batch-1 sequence without padding.
  const auto normed = dit::RmsNorm(rt_, features, rt_.Weight(Name("llm_cond_norm.weight")),
                                   D::kLlmCondNormEps);
  inputs.cond = rt_.Linear(normed, Name("llm_cond_proj"), true);
  if (n_ref > 0)
    inputs.ref_tokens = ref_tokens->fp32 ? rt_.ToBf16(*ref_tokens) : *ref_tokens;
  inputs.rope_cos = rt_.UploadF32(rope.cos, total, D::kHeadDim);
  inputs.rope_sin = rt_.UploadF32(rope.sin, total, D::kHeadDim);
  ObserveFrozen(rt_, observer, "dit.cond", inputs.cond, {1, n_text, D::kHidden});
  ObserveFrozen(rt_, observer, "dit.rope.cos", inputs.rope_cos, {1, total, D::kHeadDim});
  ObserveFrozen(rt_, observer, "dit.rope.sin", inputs.rope_sin, {1, total, D::kHeadDim});
  return inputs;
}

Matrix Dit::Adaln(double t, const StageObserver* observer) {
  using D = DitConfig;
  const auto features = dit::TimestepFeatures(t);
  const auto embedded = rt_.Upload(features, 1, D::kHidden);  // emb.to(bf16)
  const auto hidden = rt_.Silu(rt_.Linear(embedded, Name("t_embedding.mlp_in"), true));
  const auto t_emb = rt_.Linear(hidden, Name("t_embedding.mlp_out"), true);
  auto adaln = rt_.Silu(rt_.Linear(t_emb, Name("adaln_proj"), true));
  ObserveFrozen(rt_, observer, "dit.t_emb", t_emb, {1, D::kHidden});
  ObserveFrozen(rt_, observer, "dit.adaln", adaln, {1, 1, D::kAdalnDim});
  return adaln;
}

Matrix Dit::Block(int layer, const Matrix& x_in, const Matrix& adaln, const DitInputs& inputs) {
  using D = DitConfig;
  if (layer < 0 || layer >= D::kLayers || x_in.rows != inputs.layout.total_tokens() ||
      x_in.cols != D::kHidden || adaln.rows != 1 || adaln.cols != D::kAdalnDim)
    throw std::logic_error("ideogram46 DiT block shape mismatch");
  const auto p = LayerPrefix(layer);
  const float eps = D::kNormEps;
  const Matrix mod = rt_.Linear(adaln, p + "adaln_modulation", true);  // [1, 18432]
  const auto norm1 = rt_.Weight(p + "attention_norm1.weight");
  auto h = dit::NormScale(rt_, x_in, &norm1, eps, mod, 0, 0);
  const auto q = QkNormRope(rt_, rt_.Linear(h, p + "attention.to_q"),
                            rt_.Weight(p + "attention.norm_q.weight"), inputs.rope_cos,
                            inputs.rope_sin, D::kHeads, eps);
  const auto k = QkNormRope(rt_, rt_.Linear(h, p + "attention.to_k"),
                            rt_.Weight(p + "attention.norm_k.weight"), inputs.rope_cos,
                            inputs.rope_sin, D::kHeads, eps);
  const auto v = rt_.Linear(h, p + "attention.to_v");
  const auto attention = rt_.Linear(Attend(rt_, attention_, q, k, v, D::kHeads, D::kHeadDim),
                                    p + "attention.to_out.0");
  const auto x = dit::NormGateAdd(rt_, x_in, attention, rt_.Weight(p + "attention_norm2.weight"),
                                  eps, mod, D::kHidden);
  const auto ffn_norm1 = rt_.Weight(p + "ffn_norm1.weight");
  h = dit::NormScale(rt_, x, &ffn_norm1, eps, mod, 2 * D::kHidden, 0);
  const auto ffn = rt_.GatedMlp(h, p + "feed_forward.w1.weight", p + "feed_forward.w3.weight",
                                p + "feed_forward.w2.weight");
  return dit::NormGateAdd(rt_, x, ffn, rt_.Weight(p + "ffn_norm2.weight"), eps, mod,
                          3 * D::kHidden);
}

Matrix Dit::Velocity(const DitInputs& inputs, const Matrix& z, double t,
                     const ext::CancellationCheck& cancelled, const StageObserver* observer,
                     std::string_view step_tag) {
  using D = DitConfig;
  const auto& layout = inputs.layout;
  const int n_text = layout.text_tokens, n_ref = layout.reference_tokens();
  const int n_img = layout.image_tokens(), total = layout.total_tokens();
  if (z.rows != n_img || z.cols != D::kInChannels || z.packed)
    throw std::logic_error("ideogram46 DiT: z must be [n_img, 128]");
  if (inputs.cond.rows != n_text || inputs.cond.cols != D::kHidden ||
      inputs.rope_cos.rows != total || inputs.rope_sin.rows != total ||
      (n_ref > 0 && inputs.ref_tokens.rows != n_ref))
    throw std::logic_error("ideogram46 DiT: inputs do not match the layout");
  const bool first = step_tag.empty();
  const std::string tag(step_tag);
  ThrowIfCancelled(cancelled);

  const auto adaln = Adaln(t, first ? observer : nullptr);
  // x = input_proj(z.to(bf16)) at the output image rows; the other rows are
  // masked to zero before the sum, so only these rows are computed.
  const auto image = rt_.Linear(rt_.ToBf16(z), Name("input_proj"), true);
  Matrix ref;
  if (n_ref > 0)
    ref = rt_.Linear(inputs.ref_tokens, Name("ref_latent_proj"), true);
  auto h = dit::AssembleTokens(rt_, inputs.cond, n_ref > 0 ? &ref : nullptr, image,
                               rt_.Weight(Name("embed_image_indicator.weight")),
                               rt_.Weight(Name("reference_latent_indicator.weight")), n_text,
                               n_ref, n_img);
  if (first)
    ObserveFrozen(rt_, observer, "dit.tokens0", h, {1, total, D::kHidden});

  for (int l = 0; l < D::kLayers; ++l) {
    ThrowIfCancelled(cancelled);
    const std::string block = "dit.block" + TwoDigits(l);
    ObserveFrozen(rt_, observer, block + ".in" + tag, h, {1, total, D::kHidden});
    h = Block(l, h, adaln, inputs);
    ObserveFrozen(rt_, observer, block + ".out" + tag, h, {1, total, D::kHidden});
  }
  ThrowIfCancelled(cancelled);

  // Final layer on the image rows (rows are independent there):
  // linear(LayerNorm(h) * (1 + adaln_modulation(silu(adaln)))).
  const auto final_mod = rt_.Linear(rt_.Silu(adaln), Name("final_layer.adaln_modulation"), true);
  const auto image_rows = dit::SliceRows(rt_, h, layout.image_start(), n_img);
  const auto normed =
      dit::NormScale(rt_, image_rows, nullptr, D::kFinalNormEps, final_mod, 0, 1);
  return rt_.ToF32(rt_.Linear(normed, Name("final_layer.linear"), true));
}

Matrix Dit::Sample(const DitInputs& inputs, const Matrix& noise, std::span<const StepPair> steps,
                   const ext::CancellationCheck& cancelled, const StageObserver* observer) {
  using D = DitConfig;
  const int n_img = inputs.layout.image_tokens();
  const int count = static_cast<int>(steps.size());
  if (count < 1)
    throw std::logic_error("ideogram46 DiT: no sampling steps");
  if (noise.rows != n_img || noise.cols != D::kInChannels)
    throw std::logic_error("ideogram46 DiT: noise must be [n_img, 128]");
  const std::vector<std::int64_t> shape{1, n_img, D::kInChannels};
  Matrix z = noise.fp32 ? noise : rt_.ToF32(noise);
  ObserveFrozen(rt_, observer, "sample.noise", z, shape);
  ObserveFrozen(rt_, observer, "sample.z." + TwoDigits(count), z, shape);
  for (int k = 0; k < count; ++k) {
    // The schedule is float32 in the reference (scheduler returns
    // .to(float32)); delta = s_val - t_val in double, entering the FP32
    // multiply as float32.
    const float t = static_cast<float>(steps[k].t);
    const float s = static_cast<float>(steps[k].s);
    const auto delta = static_cast<float>(static_cast<double>(s) - static_cast<double>(t));
    const bool first = k == 0, last = k == count - 1;
    const StageObserver* step_observer = first || last ? observer : nullptr;
    const auto v = Velocity(inputs, z, t, cancelled, step_observer, first ? "" : ".last");
    if (first)
      ObserveFrozen(rt_, observer, "dit.v.first", v, shape);
    if (last)
      ObserveFrozen(rt_, observer, "dit.v.last", v, shape);
    z = dit::EulerStep(rt_, z, v, delta);
    ObserveFrozen(rt_, observer, "sample.z." + TwoDigits(count - 1 - k), z, shape);
  }
  return z;
}

}  // namespace gufo::models::ideogram46::hip
