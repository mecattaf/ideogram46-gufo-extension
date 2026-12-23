// Minimal test harness shared by every ideogram46 test executable.
//
// A case is a function registered with IDEOGRAM46_CASE(area, name); ctest runs
// `<test executable> <area>.<name> [args...]` (see ideogram46_test() in
// extension.cmake). A case returns normally to pass, calls Skip() (exit 77)
// when its inputs (model, reference dumps) are absent, and fails through
// CHECK/CHECK_NEAR or any exception. Frozen after scaffold-1.
#pragma once

#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ideogram46_test {

struct Context {
  std::vector<std::string> args;  // arguments after the case name
  // Value of an environment variable, or empty.
  static std::string Env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
  }
  // Root of the extension checkout (set by ctest), for tests/fixtures.
  static std::string SourceDir() { return Env("IDEOGRAM46_SOURCE_DIR"); }
  // Model directory from GUFO_IDEOGRAM46_MODEL, or Skip().
  static std::string ModelOrSkip();
  // Reference dump directory from IDEOGRAM46_REF_DUMPS, or Skip().
  static std::string DumpsOrSkip();
};

using CaseFn = std::function<void(Context&)>;

inline std::map<std::string, CaseFn>& Cases() {
  static std::map<std::string, CaseFn> cases;
  return cases;
}

struct Registrar {
  Registrar(const char* name, CaseFn fn) { Cases().emplace(name, std::move(fn)); }
};

struct SkipCase {
  std::string reason;
};

[[noreturn]] inline void Skip(const std::string& reason) { throw SkipCase{reason}; }

[[noreturn]] inline void Fail(const char* file, int line, const std::string& what) {
  std::ostringstream out;
  out << file << ":" << line << ": " << what;
  throw std::runtime_error(out.str());
}

inline std::string Context::ModelOrSkip() {
  auto dir = Env("GUFO_IDEOGRAM46_MODEL");
  if (dir.empty())
    Skip("GUFO_IDEOGRAM46_MODEL is not set");
  return dir;
}

inline std::string Context::DumpsOrSkip() {
  auto dir = Env("IDEOGRAM46_REF_DUMPS");
  if (dir.empty())
    Skip("IDEOGRAM46_REF_DUMPS is not set");
  return dir;
}

}  // namespace ideogram46_test

#define IDEOGRAM46_CAT2(a, b) a##b
#define IDEOGRAM46_CAT(a, b) IDEOGRAM46_CAT2(a, b)
#define IDEOGRAM46_CASE(area, name)                                         \
  static void IDEOGRAM46_CAT(case_, IDEOGRAM46_CAT(area, IDEOGRAM46_CAT(_, name)))( \
      ::ideogram46_test::Context&);                                        \
  static const ::ideogram46_test::Registrar IDEOGRAM46_CAT(                \
      reg_, IDEOGRAM46_CAT(area, IDEOGRAM46_CAT(_, name)))(                 \
      #area "." #name,                                                     \
      &IDEOGRAM46_CAT(case_, IDEOGRAM46_CAT(area, IDEOGRAM46_CAT(_, name)))); \
  static void IDEOGRAM46_CAT(case_, IDEOGRAM46_CAT(area, IDEOGRAM46_CAT(_, name)))( \
      [[maybe_unused]] ::ideogram46_test::Context& ctx)

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond))                                                           \
      ::ideogram46_test::Fail(__FILE__, __LINE__, "CHECK failed: " #cond); \
  } while (0)

#define CHECK_EQ(a, b)                                                     \
  do {                                                                     \
    const auto& _va = (a);                                                 \
    const auto& _vb = (b);                                                 \
    if (!(_va == _vb)) {                                                   \
      std::ostringstream _m;                                               \
      _m << "CHECK_EQ failed: " #a " == " #b " (" << _va << " vs " << _vb << ")"; \
      ::ideogram46_test::Fail(__FILE__, __LINE__, _m.str());               \
    }                                                                      \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                              \
  do {                                                                     \
    const double _va = (a), _vb = (b), _vt = (tol);                        \
    if (!(std::fabs(_va - _vb) <= _vt)) {                                  \
      std::ostringstream _m;                                               \
      _m.precision(10);                                                    \
      _m << "CHECK_NEAR failed: " #a " ~ " #b " (" << _va << " vs " << _vb \
         << ", tol " << _vt << ")";                                        \
      ::ideogram46_test::Fail(__FILE__, __LINE__, _m.str());               \
    }                                                                      \
  } while (0)

#define CHECK_THROWS(stmt)                                                 \
  do {                                                                     \
    bool _thrown = false;                                                  \
    try {                                                                  \
      stmt;                                                                \
    } catch (...) {                                                        \
      _thrown = true;                                                      \
    }                                                                      \
    if (!_thrown)                                                          \
      ::ideogram46_test::Fail(__FILE__, __LINE__, "expected exception: " #stmt); \
  } while (0)
