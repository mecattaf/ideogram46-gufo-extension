// Qwen3-VL-8B Vision Tower (visual.*) loader, LoRA merger, and forward pass.
#include "ideogram46/hip/encoder/vision_tower.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "ideogram46/hip/encoder/magic_prompt_lora.hpp"

namespace gufo::models::ideogram46::hip {
namespace {

constexpr int kVisHidden = 1152;
constexpr int kVisDepth = 27;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 72;
constexpr int kVisPatch = 16;
constexpr int kVisMerge = 2;
constexpr int kVisPatchDim = 3 * 2 * kVisPatch * kVisPatch;  // 1536
constexpr int kVisPosGrid = 48;                              // 48x48 = 2304
constexpr int kVisOutHidden = 4096;
constexpr float kVisEps = 1e-6F;
constexpr double kVisRopeTheta = 10000.0;
constexpr int kDeepstackLayers[3] = {8, 16, 24};
constexpr std::string_view kAdapterVisPrefix = "base_model.model.model.visual.";

struct StHeader {
  std::uint64_t data_offset{0};
  json::Value tensors;
};

StHeader ReadStHeader(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open safetensors: " + path);
  std::uint64_t len = 0;
  in.read(reinterpret_cast<char*>(&len), 8);
  if (!in || len == 0 || len > (64ULL << 20U))
    throw std::runtime_error("invalid safetensors header length: " + path);
  std::string buf(static_cast<std::size_t>(len), '\0');
  in.read(buf.data(), static_cast<std::streamsize>(len));
  if (!in)
    throw std::runtime_error("truncated safetensors header: " + path);
  StHeader out;
  out.data_offset = 8ULL + len;
  out.tensors = json::parse(buf);
  return out;
}

void ReadSlice(const std::string& path, std::uint64_t offset, void* dst, std::size_t bytes) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open file: " + path);
  in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
  if (!in)
    throw std::runtime_error("short read from file: " + path);
}

void GemmBf16Out(Runtime& rt, const Matrix& x, const Matrix& w, Matrix& out) {
  // Row-major out[M, N] = x[M, K] @ w[N, K]^T
  // Col-major out_cm[N, M] = w_cm^T * x_cm
  const int m = x.rows;
  const int k = x.cols;
  const int n = w.rows;
  const float alpha = 1.0F;
  const float beta = 0.0F;
  BlasCheck(hipblasGemmEx(rt.blas(), HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &alpha, w.data,
                          HIP_R_16BF, k, x.data, HIP_R_16BF, k, &beta, out.data, HIP_R_16BF, n,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

// Bilinearly resize RGB image (H, W, 3) uint8 -> (out_h, out_w, 3) float in [-1, 1].
std::vector<float> ResizeNormalizeRgb(const ext::ImageBuffer& img, int out_h, int out_w) {
  std::vector<float> out(static_cast<std::size_t>(out_h) * out_w * 3);
  const int ih = img.height;
  const int iw = img.width;
  const int ch = 4;  // ext::ImageBuffer is RGBA
  for (int y = 0; y < out_h; ++y) {
    const float sy = (static_cast<float>(y) + 0.5F) * ih / out_h - 0.5F;
    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, ih - 1);
    const int y1 = std::min(y0 + 1, ih - 1);
    const float fy = std::clamp(sy - y0, 0.0F, 1.0F);
    for (int x = 0; x < out_w; ++x) {
      const float sx = (static_cast<float>(x) + 0.5F) * iw / out_w - 0.5F;
      const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, iw - 1);
      const int x1 = std::min(x0 + 1, iw - 1);
      const float fx = std::clamp(sx - x0, 0.0F, 1.0F);
      for (int c = 0; c < 3; ++c) {
        const float p00 = img.rgba[(static_cast<std::size_t>(y0) * iw + x0) * ch + c];
        const float p01 = img.rgba[(static_cast<std::size_t>(y0) * iw + x1) * ch + c];
        const float p10 = img.rgba[(static_cast<std::size_t>(y1) * iw + x0) * ch + c];
        const float p11 = img.rgba[(static_cast<std::size_t>(y1) * iw + x1) * ch + c];
        const float v = (p00 * (1.0F - fx) + p01 * fx) * (1.0F - fy) +
                        (p10 * (1.0F - fx) + p11 * fx) * fy;
        out[(static_cast<std::size_t>(y) * out_w + x) * 3 + c] = (v / 255.0F - 0.5F) / 0.5F;
      }
    }
  }
  return out;
}

// Reorder image into Qwen3-VL 2x2-merged patch order: [gh/2, gw/2, 2, 2, C, 2, P, P].
std::vector<float> Patchify2x2Merge(const std::vector<float>& rgb, int h, int w) {
  const int gh = h / kVisPatch;
  const int gw = w / kVisPatch;
  const int mh = gh / kVisMerge;
  const int mw = gw / kVisMerge;
  const int num_patches = gh * gw;
  std::vector<float> out(static_cast<std::size_t>(num_patches) * kVisPatchDim);

  std::size_t p_idx = 0;
  for (int by = 0; by < mh; ++by) {
    for (int bx = 0; bx < mw; ++bx) {
      for (int my = 0; my < kVisMerge; ++my) {
        for (int mx = 0; mx < kVisMerge; ++mx) {
          const int py = by * kVisMerge + my;
          const int px = bx * kVisMerge + mx;
          float* dst = out.data() + p_idx * kVisPatchDim;
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < 2; ++t) {
              for (int dy = 0; dy < kVisPatch; ++dy) {
                for (int dx = 0; dx < kVisPatch; ++dx) {
                  const int iy = py * kVisPatch + dy;
                  const int ix = px * kVisPatch + dx;
                  dst[((c * 2 + t) * kVisPatch + dy) * kVisPatch + dx] =
                      rgb[(static_cast<std::size_t>(iy) * w + ix) * 3 + c];
                }
              }
            }
          }
          ++p_idx;
        }
      }
    }
  }
  return out;
}

std::vector<float> InterpolatePosEmbed(const std::vector<float>& pos_48, int gh, int gw) {
  const int mh = gh / kVisMerge;
  const int mw = gw / kVisMerge;
  std::vector<float> out(static_cast<std::size_t>(gh * gw) * kVisHidden);
  std::size_t p_idx = 0;
  for (int by = 0; by < mh; ++by) {
    for (int bx = 0; bx < mw; ++bx) {
      for (int my = 0; my < kVisMerge; ++my) {
        for (int mx = 0; mx < kVisMerge; ++mx) {
          const int py = by * kVisMerge + my;
          const int px = bx * kVisMerge + mx;
          const float sy = (gh > 1) ? static_cast<float>(py) * (kVisPosGrid - 1) / (gh - 1) : 0.0F;
          const float sx = (gw > 1) ? static_cast<float>(px) * (kVisPosGrid - 1) / (gw - 1) : 0.0F;
          const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, kVisPosGrid - 1);
          const int y1 = std::min(y0 + 1, kVisPosGrid - 1);
          const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, kVisPosGrid - 1);
          const int x1 = std::min(x0 + 1, kVisPosGrid - 1);
          const float fy = sy - y0;
          const float fx = sx - x0;
          const float* p00 = pos_48.data() + (y0 * kVisPosGrid + x0) * kVisHidden;
          const float* p01 = pos_48.data() + (y0 * kVisPosGrid + x1) * kVisHidden;
          const float* p10 = pos_48.data() + (y1 * kVisPosGrid + x0) * kVisHidden;
          const float* p11 = pos_48.data() + (y1 * kVisPosGrid + x1) * kVisHidden;
          float* dst = out.data() + p_idx * kVisHidden;
          for (int d = 0; d < kVisHidden; ++d) {
            dst[d] = (p00[d] * (1.0F - fx) + p01[d] * fx) * (1.0F - fy) +
                     (p10[d] * (1.0F - fx) + p11[d] * fx) * fy;
          }
          ++p_idx;
        }
      }
    }
  }
  return out;
}

void Build2dRopeTables(int gh, int gw, std::vector<float>& cos_out, std::vector<float>& sin_out) {
  const int half = kVisHeadDim / 2;   // 36
  const int quarter = half / 2;       // 18
  const int mh = gh / kVisMerge;
  const int mw = gw / kVisMerge;
  const int seq = gh * gw;
  cos_out.resize(static_cast<std::size_t>(seq) * half);
  sin_out.resize(static_cast<std::size_t>(seq) * half);
  std::vector<float> inv_freq(quarter);
  for (int i = 0; i < quarter; ++i)
    inv_freq[i] = static_cast<float>(std::pow(kVisRopeTheta, -2.0 * i / half));

  std::size_t p_idx = 0;
  for (int by = 0; by < mh; ++by) {
    for (int bx = 0; bx < mw; ++bx) {
      for (int my = 0; my < kVisMerge; ++my) {
        for (int mx = 0; mx < kVisMerge; ++mx) {
          const float py = static_cast<float>(by * kVisMerge + my);
          const float px = static_cast<float>(bx * kVisMerge + mx);
          float* c = cos_out.data() + p_idx * half;
          float* s = sin_out.data() + p_idx * half;
          for (int i = 0; i < quarter; ++i) {
            c[i] = std::cos(py * inv_freq[i]);
            s[i] = std::sin(py * inv_freq[i]);
            c[quarter + i] = std::cos(px * inv_freq[i]);
            s[quarter + i] = std::sin(px * inv_freq[i]);
          }
          ++p_idx;
        }
      }
    }
  }
}

}  // namespace

VisionTower::VisionTower(Runtime& rt, const std::string& text_encoder_safetensors_path,
                         const std::string& adapter_safetensors_path, float lora_scale)
    : rt_(rt) {
  // 1. Load all visual.* BF16 tensors directly from text_encoder/model.safetensors
  const auto hdr = ReadStHeader(text_encoder_safetensors_path);
  std::vector<std::uint16_t> host_buf;
  for (const auto& [name, info] : hdr.tensors.members()) {
    if (name == "__metadata__" || !info.is_object())
      continue;
    if (name.rfind("visual.", 0) != 0)
      continue;
    const auto* shape = info.find("shape");
    const auto* offs = info.find("data_offsets");
    if (!shape || !offs)
      continue;
    const std::uint64_t off0 = static_cast<std::uint64_t>(offs->items()[0].as_double());
    const std::uint64_t off1 = static_cast<std::uint64_t>(offs->items()[1].as_double());
    const std::size_t bytes = static_cast<std::size_t>(off1 - off0);
    host_buf.resize(bytes / sizeof(std::uint16_t));
    ReadSlice(text_encoder_safetensors_path, hdr.data_offset + off0, host_buf.data(), bytes);

    Matrix m = rt_.Raw(bytes);
    const auto& sh = shape->items();
    if (sh.size() == 1) {
      m.rows = 1;
      m.cols = static_cast<int>(sh[0].as_double());
    } else if (sh.size() == 2) {
      m.rows = static_cast<int>(sh[0].as_double());
      m.cols = static_cast<int>(sh[1].as_double());
    } else {
      // patch_embed.proj.weight [1152, 3, 2, 16, 16] -> flatten to [1152, 1536]
      m.rows = static_cast<int>(sh[0].as_double());
      m.cols = static_cast<int>(bytes / sizeof(std::uint16_t) / static_cast<std::size_t>(m.rows));
    }
    Check(hipMemcpyAsync(m.data, host_buf.data(), bytes, hipMemcpyHostToDevice, rt_.stream()));
    rt_.Synchronize();
    weights_[name] = std::move(m);
  }

  // 2. Merge all 232 visual.* F32 LoRA tensors (116 pairs) permanently on top
  if (!adapter_safetensors_path.empty() && lora_scale != 0.0F) {
    const auto ahdr = ReadStHeader(adapter_safetensors_path);
    struct Pair {
      bool has_a{false}, has_b{false};
      std::size_t a_off{0}, b_off{0};
      int r{0}, in_d{0}, out_d{0};
    };
    std::map<std::string, Pair> pairs;
    for (const auto& [name, info] : ahdr.tensors.members()) {
      if (name.rfind(kAdapterVisPrefix, 0) != 0 || !info.is_object())
        continue;
      const auto* sh = info.find("shape");
      const auto* offs = info.find("data_offsets");
      if (!sh || !offs)
        continue;
      const int d0 = static_cast<int>(sh->items()[0].as_double());
      const int d1 = static_cast<int>(sh->items()[1].as_double());
      const std::size_t doff = static_cast<std::size_t>(ahdr.data_offset) +
                               static_cast<std::size_t>(offs->items()[0].as_double());
      const std::string a_suf = ".lora_A.weight";
      const std::string b_suf = ".lora_B.weight";
      if (name.size() > a_suf.size() && name.compare(name.size() - a_suf.size(), a_suf.size(), a_suf) == 0) {
        std::string base = "visual." + name.substr(kAdapterVisPrefix.size(),
                                                   name.size() - kAdapterVisPrefix.size() - a_suf.size()) + ".weight";
        pairs[base].has_a = true;
        pairs[base].a_off = doff;
        pairs[base].r = d0;
        pairs[base].in_d = d1;
      } else if (name.size() > b_suf.size() && name.compare(name.size() - b_suf.size(), b_suf.size(), b_suf) == 0) {
        std::string base = "visual." + name.substr(kAdapterVisPrefix.size(),
                                                   name.size() - kAdapterVisPrefix.size() - b_suf.size()) + ".weight";
        pairs[base].has_b = true;
        pairs[base].b_off = doff;
        pairs[base].out_d = d0;
      }
    }
    std::vector<float> a_host, b_host;
    for (const auto& [base, p] : pairs) {
      if (!p.has_a || !p.has_b)
        continue;
      auto it = weights_.find(base);
      if (it == weights_.end())
        continue;
      const std::size_t ae = static_cast<std::size_t>(p.r) * p.in_d;
      const std::size_t be = static_cast<std::size_t>(p.out_d) * p.r;
      a_host.resize(ae);
      b_host.resize(be);
      ReadSlice(adapter_safetensors_path, p.a_off, a_host.data(), ae * sizeof(float));
      ReadSlice(adapter_safetensors_path, p.b_off, b_host.data(), be * sizeof(float));
      Matrix a_dev = rt_.UploadRaw(a_host.data(), ae * sizeof(float));
      Matrix b_dev = rt_.UploadRaw(b_host.data(), be * sizeof(float));
      MergeLoraBf16(reinterpret_cast<std::uint16_t*>(it->second.data),
                    reinterpret_cast<const float*>(a_dev.data),
                    reinterpret_cast<const float*>(b_dev.data), p.out_d, p.in_d, p.r,
                    lora_scale, false, rt_.stream());
      rt_.Synchronize();
    }
  }
}

VisionTower::~VisionTower() = default;

Matrix& VisionTower::W(const std::string& name) {
  auto it = weights_.find(name);
  if (it == weights_.end())
    throw std::runtime_error("missing vision weight: " + name);
  return it->second;
}

Matrix VisionTower::LinearBias(const Matrix& x, const std::string& prefix) {
  const auto& w = W(prefix + ".weight");
  const auto& b = W(prefix + ".bias");
  Matrix out = rt_.New(x.rows, w.rows);
  GemmBf16Out(rt_, x, w, out);
  VisionAddBiasInplace(rt_, out, b);
  return out;
}

VisionTokens VisionTower::Encode(const ext::ImageBuffer& image, int max_pixels) {
  // Choose dimensions snapped to 32 px (merge=2 * patch=16) within max_pixels.
  const double cur = static_cast<double>(image.width) * image.height;
  const double scale = (cur > max_pixels) ? std::sqrt(max_pixels / cur) : 1.0;
  const int w = std::max(32, static_cast<int>(std::round((image.width * scale) / 32.0)) * 32);
  const int h = std::max(32, static_cast<int>(std::round((image.height * scale) / 32.0)) * 32);
  const int gh = h / kVisPatch;
  const int gw = w / kVisPatch;
  const int num_patches = gh * gw;
  const int num_merged = num_patches / 4;

  const auto rgb = ResizeNormalizeRgb(image, h, w);
  const auto patches = Patchify2x2Merge(rgb, h, w);
  Matrix p_dev = rt_.Upload(patches, num_patches, kVisPatchDim);
  Matrix x = LinearBias(p_dev, "visual.patch_embed.proj");

  // Add bilinearly interpolated 2D pos_embed
  const auto pos_48 = rt_.Download(W("visual.pos_embed.weight"));
  const auto pos_interp = InterpolatePosEmbed(pos_48, gh, gw);
  Matrix pos_dev = rt_.Upload(pos_interp, num_patches, kVisHidden);
  VisionAddPosEmbedInplace(rt_, x, pos_dev);

  // Build 2D RoPE tables
  std::vector<float> cos_h, sin_h;
  Build2dRopeTables(gh, gw, cos_h, sin_h);
  Matrix cos_dev = rt_.UploadF32(cos_h, num_patches, kVisHeadDim / 2);
  Matrix sin_dev = rt_.UploadF32(sin_h, num_patches, kVisHeadDim / 2);

  Matrix norm_buf = rt_.New(num_patches, kVisHidden);
  Matrix q_hm = rt_.New(kVisHeads * num_patches, kVisHeadDim);
  Matrix k_hm = rt_.New(kVisHeads * num_patches, kVisHeadDim);
  Matrix v_hm = rt_.New(kVisHeads * num_patches, kVisHeadDim);
  Matrix attn_out = rt_.New(num_patches, kVisHidden);

  VisionTokens result;
  result.merged_h = gh / kVisMerge;
  result.merged_w = gw / kVisMerge;

  auto run_merger = [&](const std::string& prefix, const Matrix& src, bool pre_norm_4608) -> Matrix {
    Matrix merged = rt_.New(num_merged, kVisHidden * 4);
    if (pre_norm_4608) {
      VisionMerge2x2(rt_, src, merged, num_patches, kVisHidden);
      Matrix nm = rt_.New(num_merged, kVisHidden * 4);
      VisionLayerNorm(rt_, merged, W(prefix + ".norm.weight"), W(prefix + ".norm.bias"), nm, kVisEps);
      Matrix f1 = LinearBias(nm, prefix + ".linear_fc1");
      VisionGeluTanhInplace(rt_, f1);
      return LinearBias(f1, prefix + ".linear_fc2");
    }
    Matrix nm = rt_.New(num_patches, kVisHidden);
    VisionLayerNorm(rt_, src, W(prefix + ".norm.weight"), W(prefix + ".norm.bias"), nm, kVisEps);
    VisionMerge2x2(rt_, nm, merged, num_patches, kVisHidden);
    Matrix f1 = LinearBias(merged, prefix + ".linear_fc1");
    VisionGeluTanhInplace(rt_, f1);
    return LinearBias(f1, prefix + ".linear_fc2");
  };

  for (int l = 0; l < kVisDepth; ++l) {
    const std::string lp = "visual.blocks." + std::to_string(l) + ".";
    VisionLayerNorm(rt_, x, W(lp + "norm1.weight"), W(lp + "norm1.bias"), norm_buf, kVisEps);
    Matrix qkv = LinearBias(norm_buf, lp + "attn.qkv");
    VisionQkvSplitRope(rt_, qkv, cos_dev, sin_dev, q_hm, k_hm, v_hm, num_patches, kVisHeads,
                       kVisHeadDim);
    VisionAttention(rt_, q_hm, k_hm, v_hm, attn_out, num_patches, kVisHeads, kVisHeadDim);
    Matrix proj = LinearBias(attn_out, lp + "attn.proj");
    rt_.AddInplace(x, proj);

    VisionLayerNorm(rt_, x, W(lp + "norm2.weight"), W(lp + "norm2.bias"), norm_buf, kVisEps);
    Matrix fc1 = LinearBias(norm_buf, lp + "mlp.linear_fc1");
    VisionGeluTanhInplace(rt_, fc1);
    Matrix fc2 = LinearBias(fc1, lp + "mlp.linear_fc2");
    rt_.AddInplace(x, fc2);

    for (int ds = 0; ds < 3; ++ds) {
      if (l == kDeepstackLayers[ds]) {
        result.deepstack[ds] =
            run_merger("visual.deepstack_merger_list." + std::to_string(ds), x, true);
      }
    }
  }
  result.embeds = run_merger("visual.merger", x, false);
  rt_.Synchronize();
  return result;
}

}  // namespace gufo::models::ideogram46::hip
