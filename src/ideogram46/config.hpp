// Hard-pinned hyperparameters of ideogram-ai/Ideogram-4.6-dev at revision
// 3293483fef40536b15b2edbb9696ecb870432493 (transformer/, text_encoder/,
// vae/ config.json). The loader validates the checkpoint's configs against
// these values and refuses anything else. Frozen after scaffold-1.
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace gufo::models::ideogram46 {

inline constexpr std::string_view kPipelineClass = "Ideogram46Pipeline";
inline constexpr std::string_view kModelId = "ideogram-4.6-dev";
inline constexpr std::string_view kRevision = "3293483fef40536b15b2edbb9696ecb870432493";

// ------------------------------------------------------------ transformer
struct DitConfig {
  static constexpr int kLayers = 34;
  static constexpr int kHeads = 18;
  static constexpr int kHeadDim = 256;
  static constexpr int kHidden = kHeads * kHeadDim;      // 4608
  static constexpr int kIntermediate = 12288;            // SwiGLU, no bias
  static constexpr int kInChannels = 128;                // 2x2 patch x 32
  static constexpr int kRefInChannels = 512;             // 4x4 patch x 32
  static constexpr int kAdalnDim = 512;
  static constexpr int kModulation = 4 * kHidden;        // 18432
  static constexpr int kLlmFeatures = 53248;             // 13 taps x 4096
  static constexpr float kNormEps = 1e-5F;               // block RMSNorm, QK norm
  static constexpr float kLlmCondNormEps = 1e-6F;
  static constexpr float kFinalNormEps = 1e-6F;          // LayerNorm, no affine
  static constexpr double kRopeTheta = 5e6;
  static constexpr std::array<int, 3> kMropeSection{24, 20, 20};
  static constexpr int kTimestepHalf = kHidden / 2;      // 2304
  static constexpr double kTimestepScale = 1e4;
  // Output image positions start here on every axis (RESEARCH 3.1).
  static constexpr std::int64_t kImagePositionOffset = 65536;
};

// ------------------------------------------------------------ text encoder
struct TextConfig {
  static constexpr int kLayers = 36;
  static constexpr int kHidden = 4096;
  static constexpr int kIntermediate = 12288;
  static constexpr int kHeads = 32;
  static constexpr int kKvHeads = 8;
  static constexpr int kHeadDim = 128;
  static constexpr int kVocab = 151936;
  static constexpr double kRopeTheta = 5e6;
  static constexpr float kRmsEps = 1e-6F;
  // Decoder layers whose outputs are tapped (0-indexed, after the layer);
  // layer 35 is taken before the final norm.
  static constexpr std::array<int, 13> kTaps{0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35};
  static constexpr int kTapCount = 13;
  static constexpr int kMaxTokens = 2048;
};
static_assert(TextConfig::kTapCount * TextConfig::kHidden == DitConfig::kLlmFeatures);

// -------------------------------------------------------------------- VAE
struct VaeConfig {
  static constexpr int kLatentChannels = 32;
  static constexpr int kScale = 8;                       // pixels per latent cell
  static constexpr int kPatch = 2;                       // output tokens: 2x2 cells
  static constexpr int kRefPatch = 4;                    // reference tokens: 4x4 cells
  static constexpr int kGroups = 32;
  static constexpr float kGroupNormEps = 1e-6F;
  static constexpr float kBatchNormEps = 1e-4F;          // bn.running_var eps
  static constexpr std::array<int, 4> kBlockOut{128, 256, 512, 512};
  static constexpr int kPixelsPerToken = kScale * kPatch;        // 16
  static constexpr int kPixelsPerRefToken = kScale * kRefPatch;  // 32
};

// ---------------------------------------------------------------- sampler
struct SamplerConfig {
  static constexpr int kDefaultSteps = 12;
  static constexpr int kMinSteps = 2;
  static constexpr int kMaxSteps = 100;
  // Preset V4_6_TURBO_12 (logit-normal schedule, RESEARCH 3.4).
  static constexpr double kMu = 1.25;
  static constexpr double kStd = 2.25;
  static constexpr double kAlpha = 0.25;
  static constexpr double kLogSnrMin = -15.0;            // t_min = expit(-9)
  static constexpr double kLogSnrMax = 18.0;             // t_max = expit(7.5)
};

// ------------------------------------------------------- request envelope
// Decision D13 for 0.1.0: sides multiples of 32 (the host rule), each side in
// [256, 2048], at most 2048x2048 pixels.
struct RequestLimits {
  static constexpr int kSideMultiple = 32;
  static constexpr int kMinSide = 256;
  static constexpr int kMaxSide = 2048;
  static constexpr std::int64_t kMaxPixels = 2048LL * 2048LL;
  static constexpr int kMaxReferences = 10;
  static constexpr int kMaxReferenceTokens = 20480;
};

}  // namespace gufo::models::ideogram46
