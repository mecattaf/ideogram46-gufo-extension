// Stage observation on the device side: download a matrix and hand it to the
// stage-dump writer when the dump wants that name. Frozen after scaffold-1.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "ideogram46/hip/common/runtime.hpp"
#include "ideogram46/stage_dump.hpp"

namespace gufo::models::ideogram46::hip {

/// Observer handed down the pipeline; a null pointer or a null dump observes
/// nothing. Names are the frozen dump names of docs/MODEL-CONTRACTS.md.
struct StageObserver {
  StageDump* dump{nullptr};
  bool Wants(std::string_view name) const { return dump && dump->Wants(name); }
};

/// Writes `m` as float32 with `shape` (default {rows, cols}) if wanted.
inline void Observe(Runtime& rt, const StageObserver* observer, std::string_view name,
                    const Matrix& m, std::vector<std::int64_t> shape = {}) {
  if (!observer || !observer->Wants(name))
    return;
  if (shape.empty())
    shape = {m.rows, m.cols};
  const auto values = rt.Download(m);
  observer->dump->WriteF32(name, values, shape);
}

}  // namespace gufo::models::ideogram46::hip
