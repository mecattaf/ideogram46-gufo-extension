// Pipeline (owner WP1, then the integrator, WP8; reference images WP10). One
// request runs
//   validate -> tokenize -> [magic prompt] -> text encoder ->
//   [VAE encode of the references] -> DiT Prepare -> Euler sampler ->
//   VAE decode -> RGBA
// Everything that can reject a request (ValidateRequest, the tokenizer's
// 2,048-token cap, reference preparation, the schedule, the position ids, a
// replayed noise file) runs before any device work and throws
// std::invalid_argument (HTTP 400) unchanged. Device components load on the
// first request and stay resident; the activation pool is trimmed after every
// request. A HIP or hipBLAS failure marks the device lost for good (the host
// then restarts the process), the same rule as flux_klein's pipeline
// (accemlcc/flux-klein-gufo-extension@9a4aea23 hip/pipeline.cpp:1144-1158, MIT).
#include "ideogram46/pipeline.hpp"

#include <hip/hip_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/hip/common/memory.hpp"
#include "ideogram46/hip/common/observe.hpp"
#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/hip/dit/dit.hpp"
#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"
#include "ideogram46/hip/encoder/text_encoder.hpp"
#include "ideogram46/hip/vae/vae.hpp"
#include "ideogram46/hip/vae/vae_host.hpp"
#include "ideogram46/host/noise.hpp"
#include "ideogram46/host/positions.hpp"
#include "ideogram46/host/prompt.hpp"
#include "ideogram46/host/request.hpp"
#include "ideogram46/host/schedule.hpp"
#include "ideogram46/host/tokenizer.hpp"
#include "ideogram46/loader/weights.hpp"
#include "ideogram46/runner.hpp"
#include "ideogram46/stage_dump.hpp"

namespace gufo::models::ideogram46 {
namespace {

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr std::string_view kDitPrefix = "transformer.";
// Free device memory asked for on top of the DiT's weights before uploading
// them: staging batches plus the activations of one 2048x2048 step.
constexpr std::uint64_t kDitLoadHeadroom = 4ULL << 30U;
constexpr std::uint64_t kHostReserve = 4ULL << 30U;

}  // namespace

struct Pipeline::Impl {
  explicit Impl(PipelineOptions o)
      : options(std::move(o)),
        attention(hip::ResolveAttentionPath(options.attention, DitConfig::kHeadDim)),
        weights(options.model_root),
        tokenizer(weights.TokenizerJson()),
        runtime(&weights),
        encoder(runtime),
        dit(runtime, attention),
        vae(runtime) {
    // A missing or unsuitable adapter stops the start, not a later request.
    if (options.magic_prompt) {
      magic_files.emplace(options.model_root);
      magic.emplace(runtime, *magic_files, tokenizer);
    }
  }

  void LoadDit() {
    if (dit.Loaded())
      return;
    const std::uint64_t missing = runtime.MissingBytes(kDitPrefix);
    if (missing > 0) {
      const auto memory = hip::QueryDeviceMemory();
      const std::uint64_t available = memory.Available(kHostReserve);
      if (memory.hip_valid && available < missing + kDitLoadHeadroom)
        throw ext::ImageResourceError(
            "ideogram46 transformer needs " + std::to_string((missing + kDitLoadHeadroom) >> 20U) +
            " MiB of device memory, " + std::to_string(available >> 20U) + " MiB available");
    }
    try {
      dit.Load();
    } catch (...) {
      runtime.Evict(kDitPrefix);  // no half-loaded transformer; a later request retries
      throw;
    }
  }

  // Token ids of the caption the magic prompt writes for the request.
  TokenIds ExpandPrompt(const ext::ImageRequest& request,
                        const ext::CancellationCheck& cancelled) {
    const auto caption =
        magic->Expand(request.prompt, request.width, request.height, request.images,
                      static_cast<std::uint64_t>(request.seed), cancelled);
    try {
      return TokenizePrompt(tokenizer, caption, !request.images.empty());
    } catch (const std::invalid_argument& error) {
      // The caption is the model's, so this is not the request's fault.
      throw std::runtime_error(std::string("ideogram46 magic prompt: unusable caption: ") +
                               error.what());
    }
  }

  PipelineOptions options;
  hip::AttentionPath attention;
  Weights weights;
  Tokenizer tokenizer;
  hip::Runtime runtime;
  hip::TextEncoder encoder;
  hip::Dit dit;
  hip::Vae vae;
  std::optional<MagicPromptFiles> magic_files;  // with --ideogram46-magic-prompt
  std::optional<hip::MagicPromptGenerator> magic;
  std::mutex mutex;
  std::atomic<bool> lost{false};
};

Pipeline::Pipeline(PipelineOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}
Pipeline::~Pipeline() = default;

ext::ImageResult Pipeline::Generate(const ext::ImageRequest& request,
                                    const ext::CancellationCheck& cancelled,
                                    const GenerateExtras& extras) {
  const auto total_start = Clock::now();
  // ---- host work: everything that can reject the request, before the device
  ValidateRequest(request, kCapabilities.edits);
  const bool has_references = !request.images.empty();
  // Without references the template ends with the assistant tag; with them it
  // does not (the reference's _tokenize, add_generation_prompt=not images).
  auto ids = TokenizePrompt(impl_->tokenizer, request.prompt, has_references);
  const bool expand = impl_->magic && !magic_prompt::IsJsonCaption(request.prompt);
  const int steps = ResolveSteps(request.steps);
  SequenceLayout layout;
  layout.text_tokens = static_cast<int>(ids.size());
  layout.grid_h = request.height / VaeConfig::kPixelsPerToken;
  layout.grid_w = request.width / VaeConfig::kPixelsPerToken;
  // Reference images: RGB, snapped to multiples of 32 (bicubic only when the
  // size changes), in request order: sequence [text][refs][image].
  std::vector<vae_host::PreparedReference> references;
  references.reserve(request.images.size());
  for (const auto& image : request.images) {
    references.push_back(vae_host::PrepareReference(image));
    layout.references.push_back(references.back().grid);
  }
  const int n_img = layout.image_tokens();
  const int n_ref = layout.reference_tokens();
  const auto schedule = Schedule(request.width, request.height, steps);
  auto positions = PositionIds(layout);
  auto rope = DitRopeTables(positions);
  const auto noise_count = static_cast<std::size_t>(n_img) * DitConfig::kInChannels;
  const auto noise = extras.noise_file ? ReadNoiseFile(*extras.noise_file, noise_count)
                                       : TorchRandn(noise_count, request.seed);

  StageDump* dump = extras.dump;
  if (dump && expand)
    throw std::logic_error("ideogram46: stage dumps are of requests without the magic prompt");
  if (dump) {
    if (dump->Wants("tok.ids"))
      dump->WriteI32("tok.ids", ids, {1, static_cast<std::int64_t>(ids.size())});
    dump->Note("width", std::to_string(request.width));
    dump->Note("height", std::to_string(request.height));
    dump->Note("steps", std::to_string(steps));
    dump->Note("seed", std::to_string(request.seed));
    dump->Note("n_text", std::to_string(layout.text_tokens));
    dump->Note("n_ref", std::to_string(n_ref));
    dump->Note("n_img", std::to_string(n_img));
    if (n_ref > 0) {
      const auto total = static_cast<std::int64_t>(layout.total_tokens());
      if (dump->Wants("ref.positions")) {
        std::vector<std::int32_t> flat;
        flat.reserve(static_cast<std::size_t>(n_ref) * 3U);
        for (int i = 0; i < n_ref; ++i)
          for (const auto v : positions[static_cast<std::size_t>(layout.reference_start() + i)])
            flat.push_back(v);
        dump->WriteI32("ref.positions", flat, {n_ref, 3});
      }
      if (dump->Wants("edit.segment_ids"))
        dump->WriteI32("edit.segment_ids", SegmentIds(layout), {1, total});
      if (dump->Wants("edit.indicator"))
        dump->WriteI32("edit.indicator", Indicators(layout), {1, total});
      std::string grids;
      for (const auto& r : references)
        grids += (grids.empty() ? "" : ",") + std::to_string(r.grid.grid_h) + "x" +
                 std::to_string(r.grid.grid_w) + (r.resized ? " (resized)" : "");
      dump->Note("ref_grids", grids);
      if (references.size() > 1)
        dump->Note("ref_dumps", "ref.pixels, ref.latent_mean and ref.tokens are of reference 0");
    }
    dump->Note("noise", extras.noise_file ? "file" : "TorchRandn(seed)");
    dump->Note("attention",
               impl_->attention == hip::AttentionPath::kFused ? "fused" : "generic");
  }
  const hip::StageObserver observer{dump};
  const hip::StageObserver* obs = dump ? &observer : nullptr;

  // ---- device work, one request at a time
  std::lock_guard lock(impl_->mutex);
  if (impl_->lost.load(std::memory_order_acquire))
    throw std::runtime_error("ideogram46: the HIP device was lost by an earlier request");
  auto& rt = impl_->runtime;
  ext::ImageResult result;
  result.metrics.steps = steps;
  try {
    const auto prompt_start = Clock::now();
    impl_->encoder.Load();
    if (expand) {
      ids = impl_->ExpandPrompt(request, cancelled);
      layout.text_tokens = static_cast<int>(ids.size());
      positions = PositionIds(layout);
      rope = DitRopeTables(positions);
    }
    hip::Matrix z;
    {
      const auto features = impl_->encoder.Encode(ids, cancelled, obs);
      rt.Synchronize();

      // Reference latents: the VAE encoder's mean, normalised and packed 4x4,
      // concatenated in request order (FP32 [n_ref, 512]). Counted in
      // prompt_ms (conditioning).
      hip::Matrix ref_tokens;
      if (n_ref > 0) {
        impl_->vae.Load();
        std::vector<float> all;
        all.reserve(static_cast<std::size_t>(n_ref) * DitConfig::kRefInChannels);
        for (std::size_t i = 0; i < references.size(); ++i) {
          const auto tokens =
              impl_->vae.EncodeMean(references[i].image, cancelled, i == 0 ? obs : nullptr);
          const auto values = rt.Download(tokens);
          all.insert(all.end(), values.begin(), values.end());
        }
        if (all.size() != static_cast<std::size_t>(n_ref) * DitConfig::kRefInChannels)
          throw std::logic_error("ideogram46: reference tokens do not match the layout");
        // The encoder's activations go back before the DiT allocates its own.
        rt.Trim();
        ref_tokens = rt.UploadF32(all, n_ref, DitConfig::kRefInChannels);
        rt.Synchronize();  // the copy reads `all`, a pageable host buffer
      }
      result.metrics.prompt_ms = Milliseconds(prompt_start);

      const auto denoise_start = Clock::now();
      impl_->LoadDit();
      const auto inputs =
          impl_->dit.Prepare(layout, features, n_ref > 0 ? &ref_tokens : nullptr, rope, obs);
      const auto start = rt.UploadF32(noise, n_img, DitConfig::kInChannels);
      z = impl_->dit.Sample(inputs, start, schedule, cancelled, obs);
      rt.Synchronize();
      result.metrics.denoise_ms = Milliseconds(denoise_start);
    }
    // Hand the DiT's cached activations back before the decode allocates its
    // own, so the peak is the larger stage, not their sum.
    rt.Trim();

    const auto vae_start = Clock::now();
    impl_->vae.Load();
    result.image = impl_->vae.Decode(z, layout.grid_h, layout.grid_w, cancelled, obs);
    rt.Synchronize();
    result.metrics.vae_ms = Milliseconds(vae_start);
    result.metrics.resident_weight_bytes =
        rt.WeightBytes() + (impl_->magic ? impl_->magic->ResidentBytes() : 0);
    z = {};
    // Return the request's activations (2.6 GiB after a 1024x1024 decode,
    // 14 GiB after 2048x2048); the weights stay resident.
    rt.Trim();
  } catch (const ext::ImageResourceError&) {
    rt.Trim();
    throw;
  } catch (const std::exception& error) {
    const auto status = hipStreamSynchronize(rt.stream());
    const std::string_view what = error.what();
    if (status != hipSuccess || what.starts_with("HIP error") ||
        what.starts_with("hipBLAS error"))
      impl_->lost.store(true, std::memory_order_release);
    else
      rt.Trim();
    throw;
  } catch (...) {
    (void)hipStreamSynchronize(rt.stream());
    throw;
  }
  result.metrics.total_ms = Milliseconds(total_start);
  return result;
}

bool Pipeline::DeviceLost() const { return impl_->lost.load(std::memory_order_acquire); }

}  // namespace gufo::models::ideogram46
