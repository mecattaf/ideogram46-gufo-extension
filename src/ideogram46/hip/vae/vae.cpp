// AutoencoderKLFlux2 for Ideogram 4.6. The conv stack is forked from
// flux_klein's RunVaeResnet / RunVaeMidAttn / EncodeVae / DecodeVae
// (accemlcc/flux-klein-gufo-extension@9a4aea23 hip/pipeline.cpp:225-318,
// MIT). flux's BatchNormPatchify/Unpatchify (channel-major) is not used:
// latent normalisation and packing follow Ideogram's (patch_row, patch_col,
// channel) order (vae_host.cpp, translated from the Apache-2.0 reference's
// `_decode`). GroupNorm uses the VAE's own deterministic kernel
// (vae_kernels.hip) with the reference's rounding points. Owner: WP5
// (EncodeMean: WP10, which wires the encoder for edits).
#include "ideogram46/hip/vae/vae.hpp"

#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/vae/vae_host.hpp"
#include "ideogram46/hip/vae/vae_internal.hpp"
#include "ideogram46/hip/vae/vae_kernels.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

void Cancel(const ext::CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

Matrix Norm(Runtime& rt, const Matrix& x, const std::string& prefix, bool silu) {
  return VaeGroupNorm(rt, x, rt.Weight(prefix + ".weight"), rt.Weight(prefix + ".bias"),
                      VaeConfig::kGroupNormEps, silu);
}

Matrix RunVaeResnet(Runtime& rt, const Matrix& x, int height, int width, std::string_view pfx) {
  const std::string p(pfx);
  Matrix h = Norm(rt, x, p + ".norm1", true);
  h = rt.Convolve(h, height, width, p + ".conv1", 1, 1);
  h = Norm(rt, h, p + ".norm2", true);
  h = rt.Convolve(h, height, width, p + ".conv2", 1, 1);
  if (rt.weights().Contains(p + ".conv_shortcut.weight")) {
    Matrix sc = rt.Convolve(x, height, width, p + ".conv_shortcut", 1, 0);
    rt.AddInplace(h, sc);  // reference: nin_shortcut(x) + h
  } else {
    rt.AddInplace(h, x);
  }
  return h;
}

Matrix RunVaeMidAttn(Runtime& rt, const Matrix& x, std::string_view pfx) {
  const std::string p(pfx);
  Matrix h = Norm(rt, x, p + ".group_norm", false);
  Matrix q = rt.Linear(h, p + ".to_q", true);
  Matrix k = rt.Linear(h, p + ".to_k", true);
  Matrix v = rt.Linear(h, p + ".to_v", true);
  Matrix a = rt.SingleHeadAttention512(q, k, v);
  a = rt.Linear(a, p + ".to_out.0", true);
  rt.AddInplace(a, x);
  return a;
}

// RGB NHWC [H * W, 3] BF16 in [-1, 1] -> mean latent NHWC [H/8 * W/8, 32].
Matrix EncodeLatentMean(Runtime& rt, Matrix x, int h, int w,
                        const ext::CancellationCheck& cancelled) {
  x = rt.Convolve(x, h, w, "vae.encoder.conv_in", 1, 1);
  for (int b = 0; b < 4; ++b) {
    Cancel(cancelled);
    const std::string bp = "vae.encoder.down_blocks." + std::to_string(b);
    x = RunVaeResnet(rt, x, h, w, bp + ".resnets.0");
    x = RunVaeResnet(rt, x, h, w, bp + ".resnets.1");
    if (b < 3) {
      x = rt.Convolve(x, h, w, bp + ".downsamplers.0.conv", 2, -1, 1);
      h /= 2;
      w /= 2;
    }
  }
  Cancel(cancelled);
  x = RunVaeResnet(rt, x, h, w, "vae.encoder.mid_block.resnets.0");
  x = RunVaeMidAttn(rt, x, "vae.encoder.mid_block.attentions.0");
  x = RunVaeResnet(rt, x, h, w, "vae.encoder.mid_block.resnets.1");
  x = Norm(rt, x, "vae.encoder.conv_norm_out", true);
  x = rt.Convolve(x, h, w, "vae.encoder.conv_out", 1, 1);
  x = rt.Convolve(x, h, w, "vae.quant_conv", 1, 0);
  return rt.SliceFirstHalfChannels(x);  // mean half of the moments
}

}  // namespace

namespace vae_detail {

// Reference: autoencoder.py Decoder.forward (diffusers key layout; diffusers
// up_blocks.b is the reference's up[3 - b], so b = 0 runs first).
Matrix DecodeLatent(Runtime& rt, Matrix x, int h, int w, const ext::CancellationCheck& cancelled) {
  if (x.fp32 || x.packed || x.rows != h * w || x.cols != VaeConfig::kLatentChannels)
    throw std::logic_error("VAE decode expects a BF16 [h * w, 32] latent");
  rt.UploadMissing("vae.post_quant_conv.");
  rt.UploadMissing("vae.decoder.");
  Cancel(cancelled);
  x = rt.Convolve(x, h, w, "vae.post_quant_conv", 1, 0);
  x = rt.Convolve(x, h, w, "vae.decoder.conv_in", 1, 1);
  x = RunVaeResnet(rt, x, h, w, "vae.decoder.mid_block.resnets.0");
  x = RunVaeMidAttn(rt, x, "vae.decoder.mid_block.attentions.0");
  x = RunVaeResnet(rt, x, h, w, "vae.decoder.mid_block.resnets.1");
  for (int b = 0; b < 4; ++b) {
    Cancel(cancelled);
    const std::string bp = "vae.decoder.up_blocks." + std::to_string(b);
    x = RunVaeResnet(rt, x, h, w, bp + ".resnets.0");
    x = RunVaeResnet(rt, x, h, w, bp + ".resnets.1");
    x = RunVaeResnet(rt, x, h, w, bp + ".resnets.2");
    if (b < 3) {
      // Upsample: nearest x2, then conv 3x3 (fused through upscale = 2).
      x = rt.Convolve(x, h, w, bp + ".upsamplers.0.conv", 1, 1, 2);
      h *= 2;
      w *= 2;
    }
  }
  Cancel(cancelled);
  x = Norm(rt, x, "vae.decoder.conv_norm_out", true);
  return rt.Convolve(x, h, w, "vae.decoder.conv_out", 1, 1);
}

ext::ImageBuffer DecodeToImage(Runtime& rt, const Matrix& latent, int h, int w,
                               const ext::CancellationCheck& cancelled,
                               const StageObserver* observer) {
  const Matrix rgb = DecodeLatent(rt, latent, h, w, cancelled);
  const int width = w * VaeConfig::kScale;
  const int height = h * VaeConfig::kScale;
  const auto values = rt.Download(rgb);  // BF16 -> float, synchronises
  if (observer && observer->Wants("vae.dec.out"))
    observer->dump->WriteF32("vae.dec.out", vae_host::NhwcToNchw(values, height, width, 3),
                             {1, 3, height, width});
  return vae_host::ToRgba8(values, width, height);
}

}  // namespace vae_detail

Vae::Vae(Runtime& rt) : rt_(rt) {}

void Vae::Load() {
  if (loaded_)
    return;
  norm_ = LatentNorm::FromRunningStats(rt_.weights().ReadFloat("vae.bn.running_mean"),
                                       rt_.weights().ReadFloat("vae.bn.running_var"),
                                       VaeConfig::kBatchNormEps);
  // Text-to-image needs the decoder only; the encoder (edits) is fetched on
  // first use by Runtime::Weight. bn.* stays on the host.
  rt_.UploadMissing("vae.post_quant_conv.");
  rt_.UploadMissing("vae.decoder.");
  loaded_ = true;
}

void Vae::Release() {
  rt_.Evict("vae.");
  loaded_ = false;
}

ext::ImageBuffer Vae::Decode(const Matrix& packed, int grid_h, int grid_w,
                             const ext::CancellationCheck& cancelled,
                             const StageObserver* observer) {
  constexpr int kTokenWidth = VaeConfig::kPatch * VaeConfig::kPatch * VaeConfig::kLatentChannels;
  if (packed.packed || grid_h <= 0 || grid_w <= 0 || packed.rows != grid_h * grid_w ||
      packed.cols != kTokenWidth)
    throw std::logic_error("VAE decode expects packed latent tokens [grid_h * grid_w, 128]");
  Load();
  Cancel(cancelled);
  const int h = grid_h * VaeConfig::kPatch;
  const int w = grid_w * VaeConfig::kPatch;
  // z * scale + shift and the unpack in FP32 on the host (2 MB at 1024x1024),
  // then one rounding to BF16 as the reference's z.to(bfloat16).
  const auto nhwc = vae_host::DenormUnpackNhwc(rt_.Download(packed), grid_h, grid_w, norm_);
  const Matrix latent = rt_.Upload(nhwc, h * w, VaeConfig::kLatentChannels);
  if (observer && observer->Wants("vae.z_in"))
    observer->dump->WriteF32(
        "vae.z_in", vae_host::NhwcToNchw(rt_.Download(latent), h, w, VaeConfig::kLatentChannels),
        {1, VaeConfig::kLatentChannels, h, w});
  return vae_detail::DecodeToImage(rt_, latent, h, w, cancelled, observer);
}

// Edits (WP10): `_encode_reference_image` of the reference
// (pipeline_ideogram4_6.py:552-577): x / 127.5 - 1 rounded once to BF16, the
// encoder (with quant_conv) in BF16, the mean half to float32, then the
// normalisation and 4x4 packing on the host in float32 (vae_host.cpp).
Matrix Vae::EncodeMean(const RgbImage& image, const ext::CancellationCheck& cancelled,
                       const StageObserver* observer) {
  constexpr int kSide = VaeConfig::kPixelsPerRefToken;  // 32
  constexpr int kC = VaeConfig::kLatentChannels;
  constexpr int kRefWidth = VaeConfig::kRefPatch * VaeConfig::kRefPatch * kC;
  const int w = image.width;
  const int h = image.height;
  if (w <= 0 || h <= 0 || w % kSide || h % kSide)
    throw std::logic_error("VAE encode expects a reference with sides multiples of 32, got " +
                           std::to_string(w) + "x" + std::to_string(h));
  Load();
  // Staged upload of the encoder (it is not preloaded for text-to-image).
  rt_.UploadMissing("vae.encoder.");
  rt_.UploadMissing("vae.quant_conv.");
  Cancel(cancelled);
  const auto pixels = vae_host::ReferencePixelsNhwc(image);
  const Matrix x = rt_.Upload(pixels, h * w, 3);
  if (observer && observer->Wants("ref.pixels"))
    observer->dump->WriteF32("ref.pixels", vae_host::NhwcToNchw(rt_.Download(x), h, w, 3),
                             {1, 3, h, w});
  const int lh = h / VaeConfig::kScale;
  const int lw = w / VaeConfig::kScale;
  const Matrix mean = EncodeLatentMean(rt_, x, h, w, cancelled);
  if (mean.rows != lh * lw || mean.cols != kC)
    throw std::logic_error("VAE encode produced an unexpected latent shape");
  const auto values = rt_.Download(mean);  // BF16 -> float, synchronises
  if (observer && observer->Wants("ref.latent_mean"))
    observer->dump->WriteF32("ref.latent_mean", vae_host::NhwcToNchw(values, lh, lw, kC),
                             {1, kC, lh, lw});
  const auto tokens = vae_host::NormalizePackReference(values, lh, lw, norm_);
  const int n = static_cast<int>(tokens.size() / kRefWidth);
  if (observer && observer->Wants("ref.tokens"))
    observer->dump->WriteF32("ref.tokens", tokens, {n, kRefWidth});
  Matrix out = rt_.UploadF32(tokens, n, kRefWidth);
  rt_.Synchronize();  // the copy reads `tokens`, a pageable host buffer
  return out;
}

}  // namespace gufo::models::ideogram46::hip
