// Entry point of every ideogram46 test executable: `<exe> <area>.<case> [args]`
// runs one case; `<exe> --list` prints the registered cases; no argument runs
// all of them (exit 77 if every case skipped). Frozen after scaffold-1.
#include <exception>
#include <iostream>
#include <string>

#include "tests/harness/check.hpp"

int main(int argc, char** argv) {
  using namespace ideogram46_test;
  auto& cases = Cases();
  if (argc > 1 && std::string(argv[1]) == "--list") {
    for (const auto& [name, fn] : cases)
      std::cout << name << "\n";
    return 0;
  }
  const auto run = [&](const std::string& name, const CaseFn& fn, Context& ctx) {
    try {
      fn(ctx);
      std::cout << "PASS " << name << "\n";
      return 0;
    } catch (const SkipCase& skip) {
      std::cout << "SKIP " << name << ": " << skip.reason << "\n";
      return 77;
    } catch (const std::exception& e) {
      std::cout << "FAIL " << name << ": " << e.what() << "\n";
      return 1;
    }
  };
  if (argc > 1) {
    const std::string name = argv[1];
    const auto it = cases.find(name);
    if (it == cases.end()) {
      std::cerr << "unknown case " << name << " (try --list)\n";
      return 2;
    }
    Context ctx;
    for (int i = 2; i < argc; ++i)
      ctx.args.emplace_back(argv[i]);
    return run(name, it->second, ctx);
  }
  int failed = 0, passed = 0;
  for (const auto& [name, fn] : cases) {
    Context ctx;
    const int rc = run(name, fn, ctx);
    failed += rc == 1;
    passed += rc == 0;
  }
  if (failed)
    return 1;
  return passed || cases.empty() ? 0 : 77;
}
