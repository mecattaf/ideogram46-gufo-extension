// ideogram46_parity: development driver for the parity ladder. One command per
// area in cmd_<area>.cpp, registered with IDEOGRAM46_PARITY_COMMAND and added
// through the area's sources.cmake. Frozen after scaffold-1 (owner WP1).
//
// Common flags (every command reads what it needs):
//   --model DIR       official snapshot (default $GUFO_IDEOGRAM46_MODEL)
//   --ref DIR         reference dumps of one case (manifest.json inside)
//   --out DIR         where this run writes its own dumps and report
//   --case A|B|C|D    case id (tests/fixtures/prompts.json)
//   --seed N, --width W, --height H, --steps N, --prompt TEXT
//   --noise-file F    replayed FP32 noise (.npy), D12
//   --attention auto|generic|fused
//   --only a,b*,...   dump filter (names or prefixes ending in '*')
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace ideogram46_parity {

struct Args {
  std::vector<std::string> positional;
  std::map<std::string, std::string, std::less<>> flags;

  bool Has(std::string_view name) const { return flags.contains(name); }
  std::string Get(std::string_view name, std::string_view fallback = {}) const;
  std::string Require(std::string_view name) const;  // throws std::invalid_argument
  long long GetInt(std::string_view name, long long fallback) const;
  std::vector<std::string> GetList(std::string_view name) const;  // comma-separated
};

/// Returns the process exit code: 0 pass, 1 gate failed, 2 usage or not
/// implemented, 77 skipped (inputs absent).
using CommandFn = int (*)(const Args&);

struct Command {
  std::string help;
  CommandFn fn{nullptr};
};

std::map<std::string, Command>& Commands();

struct CommandRegistrar {
  CommandRegistrar(const char* name, const char* help, CommandFn fn) {
    Commands()[name] = Command{help, fn};
  }
};

/// Prints `<command>: not implemented yet (<owner>)` and returns 2.
int NotImplemented(std::string_view command, std::string_view owner);

}  // namespace ideogram46_parity

#define IDEOGRAM46_PARITY_CAT2(a, b) a##b
#define IDEOGRAM46_PARITY_CAT(a, b) IDEOGRAM46_PARITY_CAT2(a, b)
#define IDEOGRAM46_PARITY_COMMAND(id, name, help)                                         \
  static int IDEOGRAM46_PARITY_CAT(parity_cmd_, id)(const ::ideogram46_parity::Args&);     \
  static const ::ideogram46_parity::CommandRegistrar IDEOGRAM46_PARITY_CAT(parity_reg_, id)( \
      name, help, &IDEOGRAM46_PARITY_CAT(parity_cmd_, id));                               \
  static int IDEOGRAM46_PARITY_CAT(parity_cmd_, id)(                                      \
      [[maybe_unused]] const ::ideogram46_parity::Args& args)
