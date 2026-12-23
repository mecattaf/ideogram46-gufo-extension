// Exact probe for the Ideogram 4.6 dev diffusers directory. Fast,
// deterministic, GPU-free: it reads only model_index.json. Frozen after
// scaffold-1.
#pragma once

#include <string>
#include <string_view>

namespace gufo::models::ideogram46 {

/// True when `model_root/model_index.json` has `_class_name` exactly
/// "Ideogram46Pipeline". Never throws.
bool ProbeIdeogram46(std::string_view model_root);

/// The same check with a reason on failure (for `gufo diagnose`/serve).
bool ResolveIdeogram46Artifacts(std::string_view model_root, std::string* error);

}  // namespace gufo::models::ideogram46
