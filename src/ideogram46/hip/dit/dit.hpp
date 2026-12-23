// Ideogram 4.6 single-stream DiT (34 blocks, 4608 wide, 18 x 256 heads) and
// its Euler sampler. Frozen after scaffold-1; dit.cpp, rope.hip and any
// private files in this directory are owned by WP4.
//
// Shapes: image latents z are FP32 [n_img, 128] packed tokens; the hidden
// sequence is BF16 [total, 4608] ordered [text][references][image]; the
// velocity is FP32 [n_img, 128] (the reference returns FP32).
#pragma once

#include <gufo/ext/image.hpp>
#include <span>
#include <string_view>

#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/hip/common/observe.hpp"
#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/host/positions.hpp"
#include "ideogram46/host/types.hpp"

namespace gufo::models::ideogram46::hip {

/// Per-request inputs, built once and reused by every step.
struct DitInputs {
  SequenceLayout layout;
  Matrix cond;        // [n_text, 4608] BF16 = llm_cond_proj(llm_cond_norm(features))
  Matrix ref_tokens;  // [n_ref, 512] normalised reference tokens; empty for text-to-image
  Matrix rope_cos;    // FP32 [total, 256]
  Matrix rope_sin;    // FP32 [total, 256]
};

class Dit {
public:
  Dit(Runtime& rt, AttentionPath attention);

  void Load();     // transformer.* (bounded staged upload); idempotent
  void Release();
  bool Loaded() const { return loaded_; }
  AttentionPath attention() const { return attention_; }

  /// Dumps dit.cond, dit.rope.cos, dit.rope.sin.
  DitInputs Prepare(const SequenceLayout& layout, const Matrix& features,
                    const Matrix* ref_tokens, const RopeTables& rope,
                    const StageObserver* observer = nullptr);

  /// silu(adaln_proj(t_embedding(t))): [1, 512] BF16. Dumps dit.t_emb, dit.adaln.
  Matrix Adaln(double t, const StageObserver* observer = nullptr);

  /// One block on a matched input (G7): x [total, 4608] BF16, adaln [1, 512].
  Matrix Block(int layer, const Matrix& x, const Matrix& adaln, const DitInputs& inputs);

  /// One full forward (G8). `step_tag` is "" for the first step and ".last"
  /// for the last; dumps dit.tokens0, dit.block{00,16,33}.{in,out}[tag].
  Matrix Velocity(const DitInputs& inputs, const Matrix& z, double t,
                  const ext::CancellationCheck& cancelled,
                  const StageObserver* observer = nullptr, std::string_view step_tag = "");

  /// Euler loop z += v * (s - t) over `steps` (loop order). `noise` is FP32
  /// [n_img, 128]. Dumps sample.noise, sample.z.{NN..00}, dit.v.{first,last}.
  /// Checks cancellation once per block.
  Matrix Sample(const DitInputs& inputs, const Matrix& noise, std::span<const StepPair> steps,
                const ext::CancellationCheck& cancelled,
                const StageObserver* observer = nullptr);

private:
  Runtime& rt_;
  AttentionPath attention_;
  bool loaded_{false};
};

}  // namespace gufo::models::ideogram46::hip
