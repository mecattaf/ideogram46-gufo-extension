// Imported unchanged in substance from accemlcc/flux-klein-gufo-extension@9a4aea23c4fb2aea24344dee3bf9affa72a1d458
// (hip/memory.hpp), MIT; namespace and include paths renamed for ideogram46.
// Part of the frozen shared runtime (scaffold-1).
#ifndef GUFO_MODELS_IDEOGRAM46_HIP_MEMORY_HPP_
#define GUFO_MODELS_IDEOGRAM46_HIP_MEMORY_HPP_

#include <cstdint>
#include <string>

namespace gufo::models::ideogram46::hip {

struct DeviceMemory {
  bool hip_valid{false};
  std::uint64_t hip_free{0};
  std::uint64_t hip_total{0};
  std::uint64_t host_available{0};

  std::uint64_t Available(std::uint64_t host_reserve) const;
  std::string Describe() const;
};

DeviceMemory QueryDeviceMemory();

}  // namespace gufo::models::ideogram46::hip

#endif
