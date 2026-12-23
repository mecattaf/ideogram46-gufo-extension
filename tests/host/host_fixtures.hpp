// Fixture access for the host CPU cases (owner WP2). Fixtures live in
// tests/fixtures/host/ and are written by tools/reference/host_twin.py
// (tests/fixtures/PROVENANCE.md).
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/harness/check.hpp"

namespace ideogram46_test {

inline std::filesystem::path HostFixtureDir() {
  const auto root = Context::SourceDir();
  if (root.empty())
    throw std::runtime_error("IDEOGRAM46_SOURCE_DIR is not set (run through ctest)");
  return std::filesystem::path(root) / "tests" / "fixtures" / "host";
}

inline std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open fixture " + path.string());
  return std::string(std::istreambuf_iterator<char>(in), {});
}

inline gufo::json::Value LoadFixture(const char* name) {
  return gufo::json::parse(ReadText(HostFixtureDir() / name));
}

// "abaaaa3d" (little-endian bytes of a float32) -> float.
inline float F32FromBits(const std::string& hex) {
  if (hex.size() != 8)
    throw std::runtime_error("bad float32 bits: " + hex);
  std::uint8_t b[4];
  for (int i = 0; i < 4; ++i)
    b[i] = static_cast<std::uint8_t>(std::stoul(hex.substr(static_cast<std::size_t>(i) * 2, 2), nullptr, 16));
  float f;
  std::memcpy(&f, b, 4);
  return f;
}

inline std::uint32_t Bits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// Plain FIPS 180-4 SHA-256 for fixture hashes (test-only, keeps the test
// target free of extra link dependencies).
inline std::string Sha256Hex(const std::uint8_t* data, std::size_t size) {
  static constexpr std::uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
      0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
      0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
      0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
      0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
      0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
      0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
      0xc67178f2};
  std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  const auto block = [&](const std::uint8_t* p) {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t(p[4 * i]) << 24) | (std::uint32_t(p[4 * i + 1]) << 16) |
             (std::uint32_t(p[4 * i + 2]) << 8) | std::uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) +
                               k[i] + w[i];
      const std::uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };
  std::size_t i = 0;
  for (; i + 64 <= size; i += 64)
    block(data + i);
  std::uint8_t tail[128] = {};
  const std::size_t rest = size - i;
  if (rest)
    std::memcpy(tail, data + i, rest);
  tail[rest] = 0x80;
  const std::size_t tail_len = rest + 1 + 8 <= 64 ? 64 : 128;
  const std::uint64_t bits = static_cast<std::uint64_t>(size) * 8U;
  for (int b = 0; b < 8; ++b)
    tail[tail_len - 1 - b] = static_cast<std::uint8_t>(bits >> (8 * b));
  block(tail);
  if (tail_len == 128)
    block(tail + 64);
  static constexpr char hex[] = "0123456789abcdef";
  std::string out;
  for (std::uint32_t v : h)
    for (int b = 3; b >= 0; --b) {
      out.push_back(hex[(v >> (8 * b + 4)) & 15]);
      out.push_back(hex[(v >> (8 * b)) & 15]);
    }
  return out;
}

template <typename T>
std::string Sha256Of(std::span<const T> values) {
  return Sha256Hex(reinterpret_cast<const std::uint8_t*>(values.data()), values.size_bytes());
}

inline std::string Sha256File(const std::filesystem::path& path) {
  const auto text = ReadText(path);
  return Sha256Hex(reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
}

inline int Int(const gufo::json::Value& v) { return static_cast<int>(v.as_double()); }

}  // namespace ideogram46_test
