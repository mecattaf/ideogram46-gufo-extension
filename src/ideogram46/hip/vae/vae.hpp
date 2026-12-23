// AutoencoderKLFlux2 decoder (and encoder for edits) with Ideogram's latent
// normalisation and (patch_row, patch_col, channel) packing. Frozen after
// scaffold-1; vae.cpp and private files here are owned by WP5 (EncodeMean is
// wired by WP10).
#pragma once

#include <gufo/ext/image.hpp>

#include "ideogram46/hip/common/observe.hpp"
#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/host/latent_norm.hpp"
#include "ideogram46/host/resize.hpp"

namespace gufo::models::ideogram46::hip {

class Vae {
public:
  explicit Vae(Runtime& rt);

  void Load();  // vae.* weights and the bn.* statistics; idempotent
  void Release();
  bool Loaded() const { return loaded_; }
  const LatentNorm& norm() const { return norm_; }

  /// packed: FP32 [grid_h * grid_w, 128] sampler output (normalised latent
  /// tokens). Applies z * scale + shift, unpacks to (32, 2gh, 2gw), decodes,
  /// clamps to [-1, 1] and rounds (x + 1) * 127.5 to RGBA (alpha 255).
  /// Dumps vae.z_in (denormalised, unpacked latent) and vae.dec.out (FP32
  /// decoder output before clamping).
  ext::ImageBuffer Decode(const Matrix& packed, int grid_h, int grid_w,
                          const ext::CancellationCheck& cancelled,
                          const StageObserver* observer = nullptr);

  /// Edits: RGB image (sides multiples of 32) -> mean half of the moments,
  /// normalised with the tiled bn statistics and packed 4x4 to FP32
  /// [(h/32) * (w/32), 512]. Dumps ref.latent_mean, ref.tokens.
  Matrix EncodeMean(const RgbImage& image, const ext::CancellationCheck& cancelled,
                    const StageObserver* observer = nullptr);

private:
  Runtime& rt_;
  LatentNorm norm_;
  bool loaded_{false};
};

}  // namespace gufo::models::ideogram46::hip
