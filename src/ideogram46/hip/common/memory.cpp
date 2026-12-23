// Imported unchanged in substance from accemlcc/flux-klein-gufo-extension@9a4aea23c4fb2aea24344dee3bf9affa72a1d458
// (hip/memory.cpp), MIT; namespace and include paths renamed for ideogram46.
// Part of the frozen shared runtime (scaffold-1).
#include "ideogram46/hip/common/memory.hpp"

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/platform/os_info.hpp>
#include <sstream>

namespace gufo::models::ideogram46::hip {
namespace {

constexpr std::uint64_t kMiB = 1ULL << 20;

}  // namespace

std::uint64_t DeviceMemory::Available(std::uint64_t host_reserve) const {
  (void)host_reserve;
  return hip_valid ? hip_free : UINT64_MAX;
}

std::string DeviceMemory::Describe() const {
  std::ostringstream out;
  out << "hip_free_mib=" << hip_free / kMiB
      << " hip_total_mib=" << hip_total / kMiB
      << " host_available_mib=" << host_available / kMiB;
  return out.str();
}

DeviceMemory QueryDeviceMemory() {
  DeviceMemory memory;
  std::size_t free = 0, total = 0;
  if (mem::MemGetInfo(&free, &total) == hipSuccess) {
    memory.hip_valid = true;
    memory.hip_free = free;
    memory.hip_total = total;
  } else {
    (void)hipGetLastError();
  }
  memory.host_available = platform::AvailableMemoryBytes();
  return memory;
}

}  // namespace gufo::models::ideogram46::hip
