// Runner and provider registration (owner WP1, then the integrator).
#include "ideogram46/runner.hpp"

#include <gufo/ext/generated/ideogram46_constants.hpp>
#include <stdexcept>
#include <string>
#include <variant>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/attention/attention.hpp"
#include "ideogram46/host/request.hpp"
#include "ideogram46/probe.hpp"

namespace gufo::models::ideogram46 {

Ideogram46Runner::Ideogram46Runner(std::unique_ptr<Pipeline> pipeline)
    : pipeline_(std::move(pipeline)) {}

ext::ImageResult Ideogram46Runner::Generate(const ext::ImageRequest& request,
                                            const ext::CancellationCheck& is_cancelled) {
  return pipeline_->Generate(request, is_cancelled);
}

std::optional<ext::ImageCapabilities> Ideogram46Runner::Capabilities() const {
  return kCapabilities;
}

void Ideogram46Runner::ValidateRequest(const ext::ImageRequest& request) const {
  ideogram46::ValidateRequest(request, kCapabilities.edits);
}

bool Ideogram46Runner::DeviceLost() const { return pipeline_->DeviceLost(); }

PipelineOptions ParseOptions(const ext::ImageRunnerOptions& options) {
  PipelineOptions result;
  result.model_root = options.model_root;
  if (const auto it = options.options.find("--ideogram46-attention");
      it != options.options.end()) {
    if (const auto* value = std::get_if<std::string>(&it->second); value && !value->empty())
      result.attention = *value;
  }
  if (const auto it = options.options.find("--ideogram46-magic-prompt");
      it != options.options.end()) {
    if (const auto* value = std::get_if<bool>(&it->second))
      result.magic_prompt = *value;
  }
  // Fails early on an unknown or unavailable path.
  (void)hip::ResolveAttentionPath(result.attention, DitConfig::kHeadDim);
  return result;
}

namespace {

std::unique_ptr<ext::ImageRunner> Create(const PipelineOptions& options, std::string* error) {
  try {
    return std::make_unique<Ideogram46Runner>(std::make_unique<Pipeline>(options));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

std::unique_ptr<ext::ImageRunner> CreateRunner(const std::string& model_root, std::string* error) {
  PipelineOptions options;
  options.model_root = model_root;
  return Create(options, error);
}

std::unique_ptr<ext::ImageRunner> CreateRunnerWithOptions(const ext::ImageRunnerOptions& options,
                                                          std::string* error) {
  try {
    return Create(ParseOptions(options), error);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace
}  // namespace gufo::models::ideogram46

void ideogram46_provider_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::ideogram46;
  registry.AddProvider(gufo::ext::generated::extension_ideogram46::kProvider_ideogram46);
  registry.AddImageProvider({
      .id = "ideogram46",
      .probe = &ProbeIdeogram46,
      .resolve = &ResolveIdeogram46Artifacts,
      .create = &CreateRunner,
      .create_with_options = &CreateRunnerWithOptions,
  });
}
