// Stage dumps: NumPy .npy v1 files (little-endian float32 or int32) plus one
// manifest.json per case, the format the reference capture (tools/reference)
// writes and tools/compare_stages.py reads. Names are the frozen dump names of
// docs/MODEL-CONTRACTS.md. Frozen after scaffold-1; owner WP1.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::ideogram46 {

class StageDump {
public:
  /// Creates `dir` if needed. `include` holds exact names or prefixes ending
  /// in '*'; empty dumps everything.
  explicit StageDump(std::filesystem::path dir, std::vector<std::string> include = {});
  ~StageDump();  // writes manifest.json
  StageDump(const StageDump&) = delete;
  StageDump& operator=(const StageDump&) = delete;

  bool Wants(std::string_view name) const;
  void WriteF32(std::string_view name, std::span<const float> values,
                std::vector<std::int64_t> shape);
  void WriteI32(std::string_view name, std::span<const std::int32_t> values,
                std::vector<std::int64_t> shape);
  /// A file written by the caller into Dir() (e.g. "image.png").
  void RecordFile(std::string_view name, std::string_view file, std::string_view kind);
  /// Free-form string metadata ("case", "seed", "width", ...).
  void Note(std::string_view key, std::string_view value);
  void WriteManifest() const;
  const std::filesystem::path& Dir() const { return dir_; }

private:
  struct Entry {
    std::string file;
    std::string dtype;
    std::vector<std::int64_t> shape;
  };
  std::filesystem::path dir_;
  std::vector<std::string> include_;
  std::map<std::string, Entry, std::less<>> entries_;
  std::map<std::string, std::string, std::less<>> notes_;
};

/// The frozen stage-dump names of docs/MODEL-CONTRACTS.md (PLAN section 6),
/// expanded; text-to-image names first, then the edit names.
const std::vector<std::string>& FrozenDumpNames();
bool IsFrozenDumpName(std::string_view name);

/// A .npy array read back (float32, int32; int64 and float64 are narrowed;
/// uint8 widened to int32).
struct NpyArray {
  std::vector<std::int64_t> shape;
  bool is_float{true};
  std::vector<float> f32;
  std::vector<std::int32_t> i32;
  std::int64_t numel() const;
};

NpyArray ReadNpy(const std::filesystem::path& path);
void WriteNpyF32(const std::filesystem::path& path, std::span<const float> values,
                 std::span<const std::int64_t> shape);
void WriteNpyI32(const std::filesystem::path& path, std::span<const std::int32_t> values,
                 std::span<const std::int64_t> shape);

/// Reference dump directory of one case, with its manifest.json.
class DumpCase {
public:
  explicit DumpCase(std::filesystem::path dir);
  bool Has(std::string_view name) const;
  NpyArray Read(std::string_view name) const;  // throws if absent
  std::string NoteOr(std::string_view key, std::string_view fallback) const;
  const std::filesystem::path& Dir() const { return dir_; }

private:
  std::filesystem::path dir_;
  std::map<std::string, std::string, std::less<>> files_;
  std::map<std::string, std::string, std::less<>> notes_;
};

}  // namespace gufo::models::ideogram46
