// Private device primitives of the Ideogram 4.6 DiT (owner WP4). Free
// functions on the frozen Runtime, as runtime.hpp asks areas to add kernels.
//
// Rounding follows the reference graph in BF16 on torch 2.13 (the reference
// environment): F.rms_norm there is the fused kernel, which computes
// x * rstd * weight in FP32 and rounds once (torch/_decomp/decompositions.py
// _fused_rms_norm). The shared runtime's NormScale/NormGateAdd/RmsNorm round
// twice (R(R(x * rstd) * w), the older composite); the DiT uses these
// single-rounding variants instead. Every other elementwise op of the
// reference (1 + scale, tanh, products, residual adds) rounds to BF16 once.
#pragma once

#include <cstdint>
#include <vector>

#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip::dit {

/// y = R( R(norm(x) [* w]) * R(1 + mod[offset + c]) ). kind 0: RMSNorm with
/// weight `w`; kind 1: LayerNorm without affine (w must be null). x BF16
/// [rows, cols], mod BF16 [1, >= offset + cols].
Matrix NormScale(Runtime& rt, const Matrix& x, const Matrix* w, float eps, const Matrix& mod,
                 int offset, int kind);

/// out = R( residual + R( R(tanh(mod[offset + c])) * R(rms(x) * w) ) ).
Matrix NormGateAdd(Runtime& rt, const Matrix& residual, const Matrix& x, const Matrix& w,
                   float eps, const Matrix& mod, int offset);

/// R(rms(x) * w) for any row width (llm_cond_norm over 53248 channels).
Matrix RmsNorm(Runtime& rt, const Matrix& x, const Matrix& w, float eps);

/// The packed token sequence before the first block (dit.tokens0), batch 1:
/// rows [0, n_text) take `cond`, rows [n_text, n_text + n_ref) take `ref`
/// (ref_latent_proj output; may be null when n_ref == 0), the last n_img rows
/// take `image` (input_proj output). Then, as the reference does for every
/// token, h = R(h + e_img[row is output image]) and
/// h = R(h + e_ref[row is reference]); e_img and e_ref are the [2, 4608]
/// indicator embedding tables.
Matrix AssembleTokens(Runtime& rt, const Matrix& cond, const Matrix* ref, const Matrix& image,
                      const Matrix& e_img, const Matrix& e_ref, int n_text, int n_ref,
                      int n_img);

/// Euler update in FP32 as the reference: out = z + (v * delta), each
/// operation rounded to FP32 (no fused multiply-add). z and v FP32, same shape.
Matrix EulerStep(Runtime& rt, const Matrix& z, const Matrix& v, float delta);

/// Rows [start, start + count) of a BF16 matrix as a new matrix.
Matrix SliceRows(Runtime& rt, const Matrix& x, int start, int count);

/// Host part of t_embedding: the reference's FP32 sinusoidal features of
/// the BF16-rounded time (forward() casts t to the parameter dtype first):
/// scaled = 1e4 * bf16(t); freq_i = exp(i * -(ln 1e4 / (half - 1)));
/// [sin(scaled * freq), cos(scaled * freq)], 4608 floats.
std::vector<float> TimestepFeatures(double t);

/// BF16 round-to-nearest-even of a float, on the host.
float RoundBf16Host(float x);

}  // namespace gufo::models::ideogram46::hip::dit
