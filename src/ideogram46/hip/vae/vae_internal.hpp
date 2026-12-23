// VAE internals shared by vae.cpp, the VAE tests and the parity driver's vae
// command (owner WP5). Not part of the frozen interface.
#pragma once

#include <gufo/ext/image.hpp>

#include "ideogram46/hip/common/observe.hpp"
#include "ideogram46/hip/common/runtime.hpp"

namespace gufo::models::ideogram46::hip::vae_detail {

/// AutoencoderKLFlux2 decoder on a denormalised, unpacked latent, channel-last
/// BF16 [h * w, 32] -> RGB channel-last BF16 [(8h) * (8w), 3] (model range,
/// before clamping). Uploads missing decoder weights on first use.
Matrix DecodeLatent(Runtime& rt, Matrix latent, int h, int w,
                    const ext::CancellationCheck& cancelled);

/// DecodeLatent, then the vae.dec.out dump (FP32, [1, 3, 8h, 8w]) and the
/// conversion to RGBA (clamp, round((x + 1) * 127.5)).
ext::ImageBuffer DecodeToImage(Runtime& rt, const Matrix& latent, int h, int w,
                               const ext::CancellationCheck& cancelled,
                               const StageObserver* observer);

}  // namespace gufo::models::ideogram46::hip::vae_detail
