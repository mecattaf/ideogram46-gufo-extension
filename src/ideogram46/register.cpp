// Registration entry of the ideogram46 extension (CPU target). With HIP, the
// provider target's ideogram46_provider_register (runner.cpp) registers the
// provider and its runner factory. Without HIP, Gufo's generated registration
// adds the provider metadata itself (unavailable, "requires hip"); calling
// AddProvider here as well would throw "duplicate provider ID", so this entry
// only adds the exact probe so the directory is still recognised.
// Owner: WP1, then the integrator.
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>

#include "ideogram46/probe.hpp"

void ideogram46_register(gufo::ext::Registry& registry) {
#if !defined(IDEOGRAM46_HIP_BUILD)
  using namespace gufo::models::ideogram46;
  registry.AddImageProvider({
      .id = "ideogram46",
      .probe = &ProbeIdeogram46,
      .resolve = &ResolveIdeogram46Artifacts,
      .create = nullptr,
      .create_with_options = nullptr,
  });
#else
  (void)registry;
#endif
}
