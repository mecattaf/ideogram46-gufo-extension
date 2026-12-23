#include "ideogram46/stage_dump.hpp"

#include <bit>
#include <cctype>
#include <climits>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <stdexcept>

namespace gufo::models::ideogram46 {
namespace {

static_assert(std::endian::native == std::endian::little,
              "stage dumps are written little-endian");

std::string ShapeTuple(std::span<const std::int64_t> shape) {
  std::string s = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    s += std::to_string(shape[i]);
    if (shape.size() == 1 || i + 1 < shape.size())
      s += ",";
    if (i + 1 < shape.size())
      s += " ";
  }
  return s + ")";
}

std::int64_t Count(std::span<const std::int64_t> shape) {
  std::int64_t n = 1;
  for (auto d : shape) {
    if (d < 0)
      throw std::invalid_argument("negative npy dimension");
    n *= d;
  }
  return n;
}

void WriteNpy(const std::filesystem::path& path, const void* data, std::size_t bytes,
              std::string_view descr, std::span<const std::int64_t> shape) {
  std::string header = "{'descr': '" + std::string(descr) +
                       "', 'fortran_order': False, 'shape': " + ShapeTuple(shape) + ", }";
  // magic(6) + version(2) + len(2) + header + '\n' padded to 64 bytes.
  const std::size_t unpadded = 10 + header.size() + 1;
  header.append((64 - unpadded % 64) % 64, ' ');
  header.push_back('\n');
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    throw std::runtime_error("cannot write " + path.string());
  const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
  out.write(magic, 8);
  const auto len = static_cast<std::uint16_t>(header.size());
  out.write(reinterpret_cast<const char*>(&len), 2);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  if (!out)
    throw std::runtime_error("short write " + path.string());
}

std::string Field(const std::string& header, const std::string& key) {
  const auto at = header.find("'" + key + "'");
  if (at == std::string::npos)
    throw std::runtime_error("npy header lacks " + key);
  auto colon = header.find(':', at);
  auto start = header.find_first_not_of(' ', colon + 1);
  if (header[start] == '(') {
    return header.substr(start, header.find(')', start) - start + 1);
  }
  if (header[start] == '\'') {
    const auto end = header.find('\'', start + 1);
    return header.substr(start + 1, end - start - 1);
  }
  const auto end = header.find_first_of(",}", start);
  return header.substr(start, end - start);
}

std::string FileSafe(std::string_view name) {
  std::string s(name);
  for (char& c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-'))
      c = '_';
  return s;
}

}  // namespace

std::int64_t NpyArray::numel() const { return Count(shape); }

const std::vector<std::string>& FrozenDumpNames() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> n{"tok.ids", "enc.embed"};
    for (const char* l : {"00", "17", "35"})
      n.push_back(std::string("enc.layer") + l + ".in");
    for (int i = 0; i <= 12; ++i)
      n.push_back(std::string("enc.tap") + (i < 10 ? "0" : "") + std::to_string(i));
    for (const char* s : {"enc.features", "dit.cond", "dit.tokens0", "dit.t_emb", "dit.adaln",
                          "dit.rope.cos", "dit.rope.sin"})
      n.emplace_back(s);
    for (const char* b : {"00", "16", "33"})
      for (const char* io : {"in", "out"})
        n.push_back(std::string("dit.block") + b + "." + io);
    n.emplace_back("dit.block16.in.last");
    n.emplace_back("dit.block16.out.last");
    n.emplace_back("dit.v.first");
    n.emplace_back("dit.v.last");
    n.emplace_back("sample.noise");
    for (int i = 12; i >= 0; --i)
      n.push_back(std::string("sample.z.") + (i < 10 ? "0" : "") + std::to_string(i));
    for (const char* s : {"vae.z_in", "vae.dec.out", "image.png", "ref.pixels",
                          "ref.latent_mean", "ref.tokens", "ref.positions", "edit.segment_ids",
                          "edit.indicator"})
      n.emplace_back(s);
    return n;
  }();
  return names;
}

bool IsFrozenDumpName(std::string_view name) {
  for (const auto& n : FrozenDumpNames())
    if (n == name)
      return true;
  return false;
}

void WriteNpyF32(const std::filesystem::path& path, std::span<const float> values,
                 std::span<const std::int64_t> shape) {
  if (Count(shape) != static_cast<std::int64_t>(values.size()))
    throw std::invalid_argument("npy shape does not match " + path.string());
  WriteNpy(path, values.data(), values.size_bytes(), "<f4", shape);
}

void WriteNpyI32(const std::filesystem::path& path, std::span<const std::int32_t> values,
                 std::span<const std::int64_t> shape) {
  if (Count(shape) != static_cast<std::int64_t>(values.size()))
    throw std::invalid_argument("npy shape does not match " + path.string());
  WriteNpy(path, values.data(), values.size_bytes(), "<i4", shape);
}

NpyArray ReadNpy(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open " + path.string());
  char magic[8];
  if (!in.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0)
    throw std::runtime_error("not a .npy file: " + path.string());
  std::size_t header_len = 0;
  if (magic[6] == 1) {
    std::uint16_t len = 0;
    in.read(reinterpret_cast<char*>(&len), 2);
    header_len = len;
  } else {
    std::uint32_t len = 0;
    in.read(reinterpret_cast<char*>(&len), 4);
    header_len = len;
  }
  std::string header(header_len, '\0');
  if (!in.read(header.data(), static_cast<std::streamsize>(header_len)))
    throw std::runtime_error("truncated npy header: " + path.string());
  if (Field(header, "fortran_order") != "False")
    throw std::runtime_error("fortran-order npy unsupported: " + path.string());
  const auto descr = Field(header, "descr");
  NpyArray out;
  const auto tuple = Field(header, "shape");
  std::string inner = tuple.substr(1, tuple.size() - 2);
  std::stringstream ss(inner);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.find_first_not_of(' ') == std::string::npos)
      continue;
    out.shape.push_back(std::stoll(item));
  }
  const auto n = static_cast<std::size_t>(out.numel());
  const auto read = [&](void* dst, std::size_t bytes) {
    if (!in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes)))
      throw std::runtime_error("truncated npy payload: " + path.string());
  };
  if (descr == "<f4") {
    out.f32.resize(n);
    read(out.f32.data(), n * 4);
  } else if (descr == "<f8") {
    std::vector<double> v(n);
    read(v.data(), n * 8);
    out.f32.assign(v.begin(), v.end());
  } else if (descr == "<i4") {
    out.is_float = false;
    out.i32.resize(n);
    read(out.i32.data(), n * 4);
  } else if (descr == "<i8") {
    out.is_float = false;
    std::vector<std::int64_t> v(n);
    read(v.data(), n * 8);
    out.i32.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (v[i] < INT32_MIN || v[i] > INT32_MAX)
        throw std::runtime_error("int64 npy value out of int32 range: " + path.string());
      out.i32[i] = static_cast<std::int32_t>(v[i]);
    }
  } else if (descr == "|u1") {
    out.is_float = false;
    std::vector<std::uint8_t> v(n);
    read(v.data(), n);
    out.i32.assign(v.begin(), v.end());
  } else {
    throw std::runtime_error("unsupported npy dtype " + descr + ": " + path.string());
  }
  return out;
}

StageDump::StageDump(std::filesystem::path dir, std::vector<std::string> include)
    : dir_(std::move(dir)), include_(std::move(include)) {
  std::filesystem::create_directories(dir_);
}

StageDump::~StageDump() {
  try {
    WriteManifest();
  } catch (...) {
  }
}

bool StageDump::Wants(std::string_view name) const {
  if (include_.empty())
    return true;
  for (const auto& pattern : include_) {
    if (!pattern.empty() && pattern.back() == '*') {
      if (name.starts_with(std::string_view(pattern).substr(0, pattern.size() - 1)))
        return true;
    } else if (name == pattern) {
      return true;
    }
  }
  return false;
}

void StageDump::WriteF32(std::string_view name, std::span<const float> values,
                         std::vector<std::int64_t> shape) {
  const auto file = FileSafe(name) + ".npy";
  WriteNpyF32(dir_ / file, values, shape);
  entries_[std::string(name)] = {file, "float32", std::move(shape)};
}

void StageDump::WriteI32(std::string_view name, std::span<const std::int32_t> values,
                         std::vector<std::int64_t> shape) {
  const auto file = FileSafe(name) + ".npy";
  WriteNpyI32(dir_ / file, values, shape);
  entries_[std::string(name)] = {file, "int32", std::move(shape)};
}

void StageDump::RecordFile(std::string_view name, std::string_view file, std::string_view kind) {
  entries_[std::string(name)] = {std::string(file), std::string(kind), {}};
}

void StageDump::Note(std::string_view key, std::string_view value) {
  notes_[std::string(key)] = std::string(value);
}

void StageDump::WriteManifest() const {
  json::Value root = json::Value::object();
  json::Value arrays = json::Value::object();
  for (const auto& [name, e] : entries_) {
    json::Value entry = json::Value::object();
    entry["file"] = json::Value(e.file);
    entry["dtype"] = json::Value(e.dtype);
    json::Value shape = json::Value::array();
    for (auto d : e.shape)
      shape.push_back(json::Value(static_cast<double>(d)));
    entry["shape"] = std::move(shape);
    arrays[name] = std::move(entry);
  }
  json::Value notes = json::Value::object();
  for (const auto& [k, v] : notes_)
    notes[k] = json::Value(v);
  root["format"] = json::Value("ideogram46-stage-dump/1");
  root["arrays"] = std::move(arrays);
  root["notes"] = std::move(notes);
  std::ofstream out(dir_ / "manifest.json", std::ios::trunc);
  out << root.dump() << "\n";
}

DumpCase::DumpCase(std::filesystem::path dir) : dir_(std::move(dir)) {
  std::ifstream in(dir_ / "manifest.json", std::ios::binary);
  if (!in)
    throw std::runtime_error("no manifest.json in " + dir_.string());
  std::stringstream ss;
  ss << in.rdbuf();
  const auto root = json::parse(ss.str());
  if (const auto* arrays = root.find("arrays"); arrays && arrays->is_object())
    for (const auto& [name, entry] : arrays->members())
      files_[name] = entry.member_str("file");
  if (const auto* notes = root.find("notes"); notes && notes->is_object())
    for (const auto& [key, value] : notes->members())
      notes_[key] = value.is_string() ? value.str() : value.dump();
}

bool DumpCase::Has(std::string_view name) const { return files_.contains(name); }

NpyArray DumpCase::Read(std::string_view name) const {
  const auto it = files_.find(name);
  if (it == files_.end())
    throw std::runtime_error("dump " + dir_.string() + " has no " + std::string(name));
  const std::filesystem::path file(it->second);
  if (file.is_absolute() || file.filename() != file)
    throw std::runtime_error("dump file name must be plain: " + it->second);
  return ReadNpy(dir_ / file);
}

std::string DumpCase::NoteOr(std::string_view key, std::string_view fallback) const {
  const auto it = notes_.find(key);
  return it == notes_.end() ? std::string(fallback) : it->second;
}

}  // namespace gufo::models::ideogram46
