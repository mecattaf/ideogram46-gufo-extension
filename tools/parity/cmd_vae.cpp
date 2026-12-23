// ideogram46_parity vae commands (owner WP5).
//
//   vae         G9: decode one case's reference final latent (sample.z.00)
//               and compare the image with the reference image.png; with
//               reference vae.z_in / vae.dec.out also compare those and run
//               the decoder on the reference vae.z_in (matched input).
//   vae-decode  decode a packed latent .npy ([1, n, 128] or [n, 128]) to PNG.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "ideogram46/config.hpp"
#include "ideogram46/hip/common/observe.hpp"
#include "ideogram46/hip/vae/vae.hpp"
#include "ideogram46/hip/vae/vae_host.hpp"
#include "ideogram46/hip/vae/vae_internal.hpp"
#include "ideogram46/host/image_io.hpp"
#include "ideogram46/loader/weights.hpp"
#include "ideogram46/stage_dump.hpp"
#include "tools/parity/parity.hpp"

namespace {

using namespace gufo::models::ideogram46;
namespace fs = std::filesystem;

// G9 thresholds (PLAN section 6; tests/gates.json carries the same values).
constexpr double kG9MinPsnrDb = 40.0;
constexpr double kG9MaxMeanAbs = 1.0;

std::string ModelDir(const ideogram46_parity::Args& args) {
  if (args.Has("model"))
    return args.Get("model");
  const char* env = std::getenv("GUFO_IDEOGRAM46_MODEL");
  if (!env || !*env)
    throw std::invalid_argument("missing --model (or GUFO_IDEOGRAM46_MODEL)");
  return env;
}

gufo::ext::ImageBuffer ReadPng(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path.string());
  const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
  return DecodeImage(bytes);
}

void WritePng(const fs::path& path, const gufo::ext::ImageBuffer& image) {
  const auto png = EncodePng(image);
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
}

std::string Num(double v) {
  if (std::isinf(v))
    return "null";
  std::ostringstream s;
  s.precision(8);
  s << v;
  return s.str();
}

std::string ImageJson(const vae_host::ImageDiff& d) {
  std::ostringstream s;
  s << "{\"psnr_db\": " << Num(d.psnr_db) << ", \"identical\": " << (std::isinf(d.psnr_db) ? "true" : "false")
    << ", \"mean_abs\": " << Num(d.mean_abs) << ", \"max_abs\": " << d.max_abs
    << ", \"differing\": " << d.differing << ", \"values\": " << d.values << "}";
  return s.str();
}

std::string TensorJson(const vae_host::TensorDiff& d, std::size_t exact, std::size_t n) {
  std::ostringstream s;
  s << "{\"rel_l2\": " << Num(d.rel_l2) << ", \"cosine\": " << Num(d.cosine)
    << ", \"max_abs\": " << Num(d.max_abs) << ", \"exact\": " << exact << ", \"values\": " << n << "}";
  return s.str();
}

std::size_t ExactCount(const std::vector<float>& a, const std::vector<float>& b) {
  std::size_t n = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
    n += a[i] == b[i];
  return n;
}

double Since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

IDEOGRAM46_PARITY_COMMAND(vae, "vae",
                          "G9: --ref <case dumps> --out <dir> [--model --width --height]; decodes "
                          "sample.z.00 and compares with the reference image.png") {
  if (!args.Has("ref")) {
    std::cerr << "vae: missing --ref\n";
    return 2;
  }
  const fs::path ref_dir = args.Get("ref");
  if (!fs::exists(ref_dir / "manifest.json")) {
    std::cerr << "vae: skipped, no reference dumps at " << ref_dir << "\n";
    return 77;
  }
  const DumpCase ref(ref_dir);
  if (!ref.Has("sample.z.00")) {
    std::cerr << "vae: skipped, " << ref_dir << " has no sample.z.00\n";
    return 77;
  }
  const bool have_image = ref.Has("image.png") && fs::exists(ref_dir / "image.png");
  gufo::ext::ImageBuffer ref_image;
  if (have_image)
    ref_image = ReadPng(ref_dir / "image.png");
  int width = static_cast<int>(args.GetInt("width", have_image ? ref_image.width : 0));
  int height = static_cast<int>(args.GetInt("height", have_image ? ref_image.height : 0));
  if (width <= 0)
    width = std::stoi(ref.NoteOr("width", "0"));
  if (height <= 0)
    height = std::stoi(ref.NoteOr("height", "0"));
  const int px = VaeConfig::kPixelsPerToken;
  if (width <= 0 || height <= 0 || width % px || height % px) {
    std::cerr << "vae: cannot determine the output size (--width/--height)\n";
    return 2;
  }
  const int gh = height / px, gw = width / px;
  const auto z = ref.Read("sample.z.00");
  if (!z.is_float || z.f32.size() != static_cast<std::size_t>(gh) * gw * 128) {
    std::cerr << "vae: sample.z.00 has " << z.f32.size() << " values, expected " << gh * gw * 128
              << " for " << width << "x" << height << "\n";
    return 2;
  }

  const fs::path out = args.Get("out", "vae-parity");
  fs::create_directories(out);
  const std::string case_id = args.Get("case", ref.NoteOr("case", ref_dir.filename().string()));
  const Weights weights(ModelDir(args));
  hip::Runtime rt(&weights);
  hip::Vae vae(rt);
  vae.Load();
  std::ostringstream report;
  report << "{\"gate\": \"G9\", \"case\": \"" << case_id << "\", \"width\": " << width
         << ", \"height\": " << height << ", \"thresholds\": {\"psnr_db_min\": " << kG9MinPsnrDb
         << ", \"mean_abs_max\": " << kG9MaxMeanAbs << "}";

  gufo::ext::ImageBuffer image;
  double decode_s = 0;
  {
    StageDump dump(out, {"vae.*"});
    dump.Note("case", case_id);
    dump.Note("width", std::to_string(width));
    dump.Note("height", std::to_string(height));
    const hip::StageObserver observer{&dump};
    const auto packed = rt.UploadF32(z.f32, gh * gw, 128);
    rt.Synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    image = vae.Decode(packed, gh, gw, {}, &observer);
    decode_s = Since(t0);
    WritePng(out / "image.png", image);
    dump.RecordFile("image.png", "image.png", "png");
  }
  report << ", \"decode_s\": " << Num(decode_s);

  bool pass = false;
  if (have_image) {
    const auto d = vae_host::CompareRgb(image, ref_image);
    pass = d.psnr_db >= kG9MinPsnrDb && d.mean_abs <= kG9MaxMeanAbs;
    report << ", \"image\": " << ImageJson(d);
    std::printf("G9 %s %dx%d: psnr=%.3f dB mean_abs=%.4f max_abs=%d differing=%zu/%zu -> %s\n",
                case_id.c_str(), width, height, d.psnr_db, d.mean_abs, d.max_abs, d.differing,
                d.values, pass ? "pass" : "FAIL");
  } else {
    std::printf("G9 %s: reference image.png absent, gate not evaluated\n", case_id.c_str());
  }

  const auto ours_zin = ReadNpy(out / "vae.z_in.npy").f32;
  if (ref.Has("vae.z_in")) {
    const auto rz = ref.Read("vae.z_in").f32;
    if (rz.size() == ours_zin.size()) {
      const auto t = vae_host::CompareTensors(ours_zin, rz);
      const auto exact = ExactCount(ours_zin, rz);
      report << ", \"vae_z_in\": " << TensorJson(t, exact, rz.size());
      std::printf("  vae.z_in: rel_l2=%.3e max_abs=%.3e exact=%zu/%zu\n", t.rel_l2, t.max_abs,
                  exact, rz.size());
      // Matched input: the decoder on the reference's own latent.
      const int h = gh * 2, w = gw * 2;
      const auto latent = rt.Upload(vae_host::NchwToNhwc(rz, h, w, 32), h * w, 32);
      const auto matched = hip::vae_detail::DecodeToImage(rt, latent, h, w, {}, nullptr);
      WritePng(out / "image.matched.png", matched);
      if (have_image) {
        const auto d = vae_host::CompareRgb(matched, ref_image);
        report << ", \"image_matched_input\": " << ImageJson(d);
        std::printf("  matched vae.z_in: psnr=%.3f dB mean_abs=%.4f max_abs=%d\n", d.psnr_db,
                    d.mean_abs, d.max_abs);
      }
    } else {
      std::printf("  vae.z_in: size differs (%zu vs %zu), not compared\n", ours_zin.size(),
                  rz.size());
    }
  }
  if (ref.Has("vae.dec.out")) {
    const auto rd = ref.Read("vae.dec.out").f32;
    const auto ours = ReadNpy(out / "vae.dec.out.npy").f32;
    if (rd.size() == ours.size()) {
      const auto t = vae_host::CompareTensors(ours, rd);
      report << ", \"vae_dec_out\": " << TensorJson(t, ExactCount(ours, rd), rd.size());
      std::printf("  vae.dec.out: rel_l2=%.3e cosine=%.6f max_abs=%.3e\n", t.rel_l2, t.cosine,
                  t.max_abs);
      if (have_image) {
        // The reference's own uint8 conversion of its decoder output must
        // reproduce its image.png exactly if our conversion formula is its.
        const auto conv = vae_host::ToRgba8(vae_host::NchwToNhwc(rd, height, width, 3), width, height);
        const auto d = vae_host::CompareRgb(conv, ref_image);
        report << ", \"reference_conversion_check\": " << ImageJson(d);
        std::printf("  ToRgba8(reference vae.dec.out) vs reference image.png: max_abs=%d differing=%zu\n",
                    d.max_abs, d.differing);
      }
    }
  }
  report << ", \"pass\": " << (have_image ? (pass ? "true" : "false") : "null") << "}\n";
  std::ofstream(out / "report.json") << report.str();
  std::cout << report.str();
  if (!have_image)
    return 77;
  return pass ? 0 : 1;
}

IDEOGRAM46_PARITY_COMMAND(vae_decode, "vae-decode",
                          "decode a packed latent: --latent <npy [1,n,128]> --width --height "
                          "--out <dir> [--model]") {
  const fs::path latent_path = args.Require("latent");
  const int width = static_cast<int>(args.GetInt("width", 0));
  const int height = static_cast<int>(args.GetInt("height", 0));
  const int px = VaeConfig::kPixelsPerToken;
  if (width <= 0 || height <= 0 || width % px || height % px) {
    std::cerr << "vae-decode: --width and --height must be positive multiples of 16\n";
    return 2;
  }
  const int gh = height / px, gw = width / px;
  const auto z = ReadNpy(latent_path);
  if (!z.is_float || z.f32.size() != static_cast<std::size_t>(gh) * gw * 128) {
    std::cerr << "vae-decode: latent has " << z.f32.size() << " values, expected " << gh * gw * 128
              << "\n";
    return 2;
  }
  const fs::path out = args.Get("out", ".");
  fs::create_directories(out);
  const Weights weights(ModelDir(args));
  hip::Runtime rt(&weights);
  hip::Vae vae(rt);
  StageDump dump(out, args.GetList("only"));
  const hip::StageObserver observer{&dump};
  const auto packed = rt.UploadF32(z.f32, gh * gw, 128);
  const auto t0 = std::chrono::steady_clock::now();
  const auto image = vae.Decode(packed, gh, gw, {}, args.Has("only") ? &observer : nullptr);
  const double secs = Since(t0);
  WritePng(out / "image.png", image);
  std::printf("vae-decode %dx%d: %.3f s (first call includes the decoder upload)\n", width, height,
              secs);
  return 0;
}
