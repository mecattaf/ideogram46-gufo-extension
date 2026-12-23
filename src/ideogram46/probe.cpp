#include "ideogram46/probe.hpp"

#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <stdexcept>
#include <string>

#include "ideogram46/config.hpp"

namespace gufo::models::ideogram46 {
namespace {

// model_index.json is a few hundred bytes; refuse anything absurd.
constexpr std::streamoff kMaxIndexBytes = 1 << 20;

std::string PipelineClass(const std::filesystem::path& root) {
  const auto path = root / "model_index.json";
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    throw std::runtime_error("no model_index.json in " + root.string());
  const auto size = static_cast<std::streamoff>(in.tellg());
  if (size <= 0 || size > kMaxIndexBytes)
    throw std::runtime_error("invalid model_index.json size in " + root.string());
  std::string text(static_cast<std::size_t>(size), '\0');
  in.seekg(0);
  if (!in.read(text.data(), size))
    throw std::runtime_error("cannot read " + path.string());
  const auto index = json::parse(text);
  if (!index.is_object())
    throw std::runtime_error(path.string() + " is not a JSON object");
  return index.member_str("_class_name");
}

}  // namespace

bool ProbeIdeogram46(std::string_view model_root) {
  try {
    return PipelineClass(std::filesystem::path(model_root)) == kPipelineClass;
  } catch (...) {
    return false;
  }
}

bool ResolveIdeogram46Artifacts(std::string_view model_root, std::string* error) {
  try {
    const auto root = std::filesystem::path(model_root);
    const auto cls = PipelineClass(root);
    if (cls != kPipelineClass) {
      if (error)
        *error = "model_index.json in " + root.string() + " names " +
                 (cls.empty() ? std::string("no _class_name") : cls) +
                 ", not Ideogram46Pipeline";
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}

}  // namespace gufo::models::ideogram46
