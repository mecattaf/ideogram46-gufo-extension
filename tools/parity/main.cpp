// ideogram46_parity driver (owner WP1). Usage:
//   ideogram46_parity --list
//   ideogram46_parity <command> [positional...] [--flag value | --flag=value]...
// Built-in commands: dump-names, selftest. Area commands live in cmd_<area>.cpp.
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/stage_dump.hpp"
#include "tools/parity/parity.hpp"

namespace ideogram46_parity {

std::map<std::string, Command>& Commands() {
  static std::map<std::string, Command> commands;
  return commands;
}

std::string Args::Get(std::string_view name, std::string_view fallback) const {
  const auto it = flags.find(name);
  return it == flags.end() ? std::string(fallback) : it->second;
}

std::string Args::Require(std::string_view name) const {
  const auto it = flags.find(name);
  if (it == flags.end() || it->second.empty())
    throw std::invalid_argument("missing --" + std::string(name));
  return it->second;
}

long long Args::GetInt(std::string_view name, long long fallback) const {
  const auto it = flags.find(name);
  return it == flags.end() ? fallback : std::stoll(it->second);
}

std::vector<std::string> Args::GetList(std::string_view name) const {
  std::vector<std::string> out;
  const auto value = Get(name);
  std::size_t start = 0;
  while (start < value.size()) {
    const auto end = value.find(',', start);
    out.push_back(value.substr(start, end == std::string::npos ? std::string::npos : end - start));
    if (end == std::string::npos)
      break;
    start = end + 1;
  }
  return out;
}

int NotImplemented(std::string_view command, std::string_view owner) {
  std::cerr << command << ": not implemented yet (" << owner << ")\n";
  return 2;
}

}  // namespace ideogram46_parity

namespace {

using namespace ideogram46_parity;
namespace fs = std::filesystem;

}  // namespace

IDEOGRAM46_PARITY_COMMAND(dump_names, "dump-names", "print the frozen stage-dump names") {
  for (const auto& name : gufo::models::ideogram46::FrozenDumpNames())
    std::cout << name << "\n";
  return 0;
}

IDEOGRAM46_PARITY_COMMAND(selftest, "selftest",
                          "write and read back a stage dump in a temporary directory") {
  using namespace gufo::models::ideogram46;
  std::random_device rd;
  const auto dir = fs::temp_directory_path() /
                   ("ideogram46-parity-selftest-" + std::to_string(rd()) + std::to_string(rd()));
  {
    StageDump dump(dir, {"tok.*", "sample.noise"});
    const std::vector<std::int32_t> ids{151644, 872, 198};
    const std::vector<float> noise{0.5F, -1.25F, 2.0F, 0.0F};
    if (dump.Wants("tok.ids"))
      dump.WriteI32("tok.ids", ids, {3});
    if (dump.Wants("sample.noise"))
      dump.WriteF32("sample.noise", noise, {1, 2, 2});
    if (dump.Wants("enc.embed"))
      throw std::logic_error("filter let enc.embed through");
    dump.Note("case", "selftest");
  }
  const DumpCase c(dir);
  const auto ids = c.Read("tok.ids");
  const auto noise = c.Read("sample.noise");
  const bool ok = !ids.is_float && ids.i32.size() == 3 && ids.i32[0] == 151644 &&
                  noise.is_float && noise.shape.size() == 3 && noise.f32[1] == -1.25F &&
                  c.NoteOr("case", "") == "selftest" && !c.Has("enc.embed") &&
                  FrozenDumpNames().size() == 58 && IsFrozenDumpName("dit.block16.out.last");
  std::error_code ec;
  fs::remove_all(dir, ec);
  std::cout << "selftest: " << (ok ? "ok" : "FAILED") << " (" << FrozenDumpNames().size()
            << " frozen dump names)\n";
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  const auto usage = [] {
    std::cerr << "usage: ideogram46_parity <command> [args] [--flag value]...\n"
                 "       ideogram46_parity --list\n";
  };
  if (argc < 2) {
    usage();
    return 2;
  }
  const std::string command = argv[1];
  if (command == "--list" || command == "--help" || command == "-h") {
    for (const auto& [name, c] : Commands())
      std::cout << name << "\t" << c.help << "\n";
    return 0;
  }
  const auto it = Commands().find(command);
  if (it == Commands().end()) {
    std::cerr << "unknown command: " << command << "\n";
    usage();
    return 2;
  }
  Args args;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--", 0) == 0) {
      const auto eq = a.find('=');
      if (eq != std::string::npos) {
        args.flags[a.substr(2, eq - 2)] = a.substr(eq + 1);
      } else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
        args.flags[a.substr(2)] = argv[++i];
      } else {
        args.flags[a.substr(2)] = "";
      }
    } else {
      args.positional.push_back(std::move(a));
    }
  }
  if (!args.Has("model"))
    if (const char* m = std::getenv("GUFO_IDEOGRAM46_MODEL"))
      args.flags["model"] = m;
  try {
    return it->second.fn(args);
  } catch (const std::exception& e) {
    std::cerr << command << ": " << e.what() << "\n";
    return 1;
  }
}
