// See vision_tower.hpp. The forward pass follows Qwen3VLVisionModel of
// transformers 5.23.0, modeling_qwen3_vl.py (Apache-2.0).
#include "ideogram46/hip/encoder/vision_tower.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::models::ideogram46::hip {
namespace {

using V = VisionConfig;

// Pixels scaled to [-1, 1] in the processor's patch order: the four patches of
// each merged token follow one another, [gh/2, gw/2, 2, 2, C, T, P, P], and the
// still image fills both temporal slots.
std::vector<float> Patchify(const RgbImage& image) {
  const int mh = image.height / V::kPatch / V::kMerge;
  const int mw = image.width / V::kPatch / V::kMerge;
  std::vector<float> out(image.rgb.size() * V::kTemporalPatch);
  auto* dst = out.data();
  for (int by = 0; by < mh; ++by)
    for (int bx = 0; bx < mw; ++bx)
      for (int my = 0; my < V::kMerge; ++my)
        for (int mx = 0; mx < V::kMerge; ++mx)
          for (int c = 0; c < 3; ++c)
            for (int t = 0; t < V::kTemporalPatch; ++t)
              for (int dy = 0; dy < V::kPatch; ++dy)
                for (int dx = 0; dx < V::kPatch; ++dx) {
                  const int y = (by * V::kMerge + my) * V::kPatch + dy;
                  const int x = (bx * V::kMerge + mx) * V::kPatch + dx;
                  const auto v = image.rgb[(static_cast<std::size_t>(y) * image.width + x) * 3 + c];
                  *dst++ = (static_cast<float>(v) - 127.5F) / 127.5F;
                }
  return out;
}

std::vector<float> InterpolatePosEmbed(const std::vector<float>& pos_48, int gh, int gw) {
  const int mh = gh / V::kMerge;
  const int mw = gw / V::kMerge;
  std::vector<float> out(static_cast<std::size_t>(gh * gw) * V::kHidden);
  std::size_t p_idx = 0;
  for (int by = 0; by < mh; ++by) {
    for (int bx = 0; bx < mw; ++bx) {
      for (int my = 0; my < V::kMerge; ++my) {
        for (int mx = 0; mx < V::kMerge; ++mx) {
          const int py = by * V::kMerge + my;
          const int px = bx * V::kMerge + mx;
          const float sy = (gh > 1) ? static_cast<float>(py) * (V::kPositionGrid - 1) / (gh - 1) : 0.0F;
          const float sx = (gw > 1) ? static_cast<float>(px) * (V::kPositionGrid - 1) / (gw - 1) : 0.0F;
          const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, V::kPositionGrid - 1);
          const int y1 = std::min(y0 + 1, V::kPositionGrid - 1);
          const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, V::kPositionGrid - 1);
          const int x1 = std::min(x0 + 1, V::kPositionGrid - 1);
          const float fy = sy - y0;
          const float fx = sx - x0;
          const float* p00 = pos_48.data() + (y0 * V::kPositionGrid + x0) * V::kHidden;
          const float* p01 = pos_48.data() + (y0 * V::kPositionGrid + x1) * V::kHidden;
          const float* p10 = pos_48.data() + (y1 * V::kPositionGrid + x0) * V::kHidden;
          const float* p11 = pos_48.data() + (y1 * V::kPositionGrid + x1) * V::kHidden;
          float* dst = out.data() + p_idx * V::kHidden;
          for (int d = 0; d < V::kHidden; ++d) {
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
  const int half = V::kHeadDim / 2;   // 36
  const int quarter = half / 2;       // 18
  const int mh = gh / V::kMerge;
  const int mw = gw / V::kMerge;
  const int seq = gh * gw;
  cos_out.resize(static_cast<std::size_t>(seq) * half);
  sin_out.resize(static_cast<std::size_t>(seq) * half);
  std::vector<float> inv_freq(quarter);
  for (int i = 0; i < quarter; ++i)
    inv_freq[i] = static_cast<float>(std::pow(V::kRopeTheta, -2.0 * i / half));

  std::size_t p_idx = 0;
  for (int by = 0; by < mh; ++by) {
    for (int bx = 0; bx < mw; ++bx) {
      for (int my = 0; my < V::kMerge; ++my) {
        for (int mx = 0; mx < V::kMerge; ++mx) {
          const float py = static_cast<float>(by * V::kMerge + my);
          const float px = static_cast<float>(bx * V::kMerge + mx);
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

VisionTower::VisionTower(Runtime& rt, const MagicPromptFiles& files) : rt_(rt), files_(files) {
  for (const auto& tensor : VisualTensors())
    weights_.emplace(tensor.name, UploadTensor(rt_, files_.Get(tensor.name)));
  for (const auto& layer : AdaptedLayers())
    if (layer.starts_with("visual."))
      lora_.emplace(layer, UploadLora(rt_, files_, layer));
  rt_.Synchronize();
}

const Matrix& VisionTower::W(const std::string& name) const {
  const auto it = weights_.find(name);
  if (it == weights_.end())
    throw std::logic_error("ideogram46 vision tower: no weight " + name);
  return it->second;
}

Matrix VisionTower::Linear(const Matrix& x, const std::string& prefix) {
  Matrix out = rt_.LinearWeight(x, W(prefix + ".weight"), &W(prefix + ".bias"));
  if (const auto it = lora_.find(prefix); it != lora_.end())
    AddLora(rt_, rt_.ToF32(x), it->second, files_.lora_scale(), out);
  return out;
}

Matrix VisionTower::Norm(const Matrix& x, const std::string& prefix) {
  Matrix out = rt_.New(x.rows, x.cols);
  VisionLayerNorm(rt_, x, W(prefix + ".weight"), W(prefix + ".bias"), out, V::kNormEps);
  return out;
}

// The four patches of a merged token are adjacent, so merging them is a
// reshape from [4 n, 1152] to [n, 4608].
Matrix VisionTower::Merge(const Matrix& x, const std::string& prefix, bool norm_after_merge) {
  const auto merged = [](Matrix m) {
    m.rows /= V::kMerge * V::kMerge;
    m.cols *= V::kMerge * V::kMerge;
    return m;
  };
  Matrix h = norm_after_merge ? Norm(merged(x), prefix + ".norm") : merged(Norm(x, prefix + ".norm"));
  h = Linear(h, prefix + ".linear_fc1");
  VisionGeluErfInplace(rt_, h);
  return Linear(h, prefix + ".linear_fc2");
}

ReferenceGrid VisionTower::Grid(const RgbImage& image) {
  constexpr int kToken = V::kPatch * V::kMerge;
  if (image.width < kToken || image.height < kToken || image.width % kToken ||
      image.height % kToken)
    throw std::logic_error("ideogram46 vision tower: image sides must be multiples of 32");
  return {image.height / kToken, image.width / kToken};
}

VisionTokens VisionTower::Encode(const RgbImage& image) {
  VisionTokens result;
  result.grid = Grid(image);
  const int gh = result.grid.grid_h * V::kMerge;
  const int gw = result.grid.grid_w * V::kMerge;
  const int n = gh * gw;

  const auto patches = Patchify(image);
  Matrix x = Linear(rt_.Upload(patches, n, V::kPatchDim), "visual.patch_embed.proj");
  const auto positions = InterpolatePosEmbed(rt_.Download(W("visual.pos_embed.weight")), gh, gw);
  rt_.AddInplace(x, rt_.Upload(positions, n, V::kHidden));
  std::vector<float> cos_host, sin_host;
  Build2dRopeTables(gh, gw, cos_host, sin_host);
  const Matrix cos_dev = rt_.UploadF32(cos_host, n, V::kHeadDim / 2);
  const Matrix sin_dev = rt_.UploadF32(sin_host, n, V::kHeadDim / 2);
  rt_.Synchronize();  // the host buffers are pageable

  Matrix q = rt_.New(V::kHeads * n, V::kHeadDim);
  Matrix k = rt_.New(V::kHeads * n, V::kHeadDim);
  Matrix v = rt_.New(V::kHeads * n, V::kHeadDim);
  for (int l = 0; l < V::kLayers; ++l) {
    const auto block = "visual.blocks." + std::to_string(l) + ".";
    Matrix attention = rt_.New(n, V::kHidden);
    VisionQkvSplitRope(rt_, Linear(Norm(x, block + "norm1"), block + "attn.qkv"), cos_dev, sin_dev,
                       q, k, v, n, V::kHeads, V::kHeadDim);
    VisionAttention(rt_, q, k, v, attention, n, V::kHeads, V::kHeadDim);
    rt_.AddInplace(x, Linear(attention, block + "attn.proj"));
    Matrix h = Linear(Norm(x, block + "norm2"), block + "mlp.linear_fc1");
    VisionGeluTanhInplace(rt_, h);
    rt_.AddInplace(x, Linear(h, block + "mlp.linear_fc2"));
    for (std::size_t i = 0; i < result.deepstack.size(); ++i)
      if (l == V::kDeepstack[i])
        result.deepstack[i] = Merge(x, "visual.deepstack_merger_list." + std::to_string(i), true);
  }
  result.embeds = Merge(x, "visual.merger", false);
  rt_.Synchronize();
  return result;
}

}  // namespace gufo::models::ideogram46::hip
