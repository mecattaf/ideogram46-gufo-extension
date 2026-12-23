// Shared HIP runtime of the ideogram46 extension: device matrices, the
// weight cache with bounded staged upload, GEMM, and the primitives the text
// encoder, DiT and VAE build on. Forked from flux_klein's hip/runtime.hpp
// (accemlcc/flux-klein-gufo-extension@9a4aea23, MIT, itself forked from
// Gufo's Qwen-Image-2.1 runtime); the Flux DiT, INT8, KV-cache and LoRA paths
// are removed, ming_image's NormScale/NormGateAdd and krea2's generic
// attention are added. Frozen after scaffold-1: areas add their own kernels
// as free functions in their own files.
#ifndef GUFO_MODELS_IDEOGRAM46_HIP_RUNTIME_HPP_
#define GUFO_MODELS_IDEOGRAM46_HIP_RUNTIME_HPP_

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ideogram46/hip/common/blas.hpp"
#include "ideogram46/loader/weights.hpp"

namespace gufo::models::ideogram46::hip {

using Image = ext::ImageBuffer;
using InsufficientMemory = ext::ImageResourceError;

struct Pool;

/// A device matrix, row-major. BF16 unless `fp32`. `packed` marks the dense
/// kernel's WMMA layout (weights without bias, see DenseShape).
struct Matrix {
  std::shared_ptr<void> owner;
  void* data{nullptr};
  int rows{0};
  int cols{0};
  bool packed{false};
  bool fp32{false};

  std::size_t size() const {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  }
  std::size_t element_size() const { return fp32 ? 4 : 2; }
  std::size_t byte_size() const { return size() * element_size(); }
};

void Check(hipError_t status);
void BlasCheck(hipblasStatus_t status);

// Dense WMMA BF16 projections (dense.hip).
bool DenseShape(int rows, int cols);
void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream);
bool DenseBf16(const std::uint16_t* weights, const std::uint16_t* input,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream);
bool DenseSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                 const std::uint16_t* input, std::uint16_t* output, int rows,
                 int channels, int inner, hipStream_t stream);

// Implicit-GEMM 3x3 convolution (convolution.hip).
bool Convolve3Shape(int channels, int output_channels);
bool Convolve3(const std::uint16_t* input, const std::uint16_t* weights,
               const std::uint16_t* bias, std::uint16_t* output, int height,
               int width, int channels, int output_channels, hipStream_t stream,
               int stride = 1, int padding = 1, int upscale = 1);
bool ExpandConvolution3(const std::uint16_t* input, std::uint16_t* output,
                        int height, int width, int channels, int stride,
                        int padding, int upscale, int output_width, int start,
                        int count, hipStream_t stream);

// FlashAttention-2 for head_dim 128 with GQA and optional per-query key
// limits (causal text encoder) (attention128.hip). Head-major q/k/v.
void FusedAttention128(const std::uint16_t* queries, const std::uint16_t* keys,
                       const std::uint16_t* values, const std::uint16_t* gate,
                       std::uint16_t* output, int heads, int kv_heads, int rows,
                       int count, int query_start, hipStream_t stream,
                       int query_count, const int* limits);

class Runtime {
public:
  /// `weights` may be null for synthetic kernel tests; Weight() then throws.
  explicit Runtime(const Weights* weights);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  // Allocation (pooled) and transfers.
  Matrix New(int rows, int cols);       // BF16
  Matrix NewF32(int rows, int cols);    // FP32
  Matrix Raw(std::size_t bytes);
  Matrix Upload(std::span<const float> values, int rows, int cols);     // -> BF16
  Matrix UploadF32(std::span<const float> values, int rows, int cols);  // -> FP32
  Matrix UploadRaw(const void* data, std::size_t bytes);
  std::vector<float> Download(const Matrix& m);  // BF16 or FP32 -> float
  Matrix ToF32(const Matrix& bf16);
  Matrix ToBf16(const Matrix& fp32);

  // Weights. Names as Weights::Get ("transformer.", "text_encoder.", "vae.").
  Matrix Weight(std::string_view name);
  const std::vector<float>& FloatWeight(std::string_view name);
  void UploadMissing(std::string_view prefix);
  void Evict(std::string_view prefix);

  void Synchronize();
  void Trim();
  void SetCacheLimit(std::size_t bytes);
  std::size_t WeightBytes() const { return weight_bytes_; }
  std::size_t CachedBytes() const;
  std::size_t MissingBytes(std::string_view prefix) const;
  std::size_t TotalMemory() const { return total_memory_; }
  hipStream_t stream() const { return stream_; }
  hipblasHandle_t blas() const { return blas_; }
  Gemm& gemm() { return gemm_; }
  const Weights& weights() const { return W(); }
  bool has_weights() const { return weights_ != nullptr; }

  // Projections. `w` is [out, in]; x is [rows, in]; BF16 out.
  Matrix PackedInput(const Matrix& x);
  void Matmul(const Matrix& x, const Matrix& w, Matrix& output,
              const Matrix* bias = nullptr, bool convolution = false);
  Matrix Linear(const Matrix& x, std::string_view prefix, bool has_bias = false);
  Matrix LinearWeight(const Matrix& x, const Matrix& w, const Matrix* bias = nullptr);
  Matrix GatedMlp(const Matrix& x, std::string_view gate_name,
                  std::string_view up_name, std::string_view down_name);

  // Qwen3 / Qwen3-VL text primitives (head_dim 128).
  Matrix Lookup(const Matrix& table, std::span<const std::uint32_t> tokens);
  Matrix RmsNorm(const Matrix& x, const Matrix& w, float eps);
  void TextRmsRotary128(const Matrix& x, const Matrix& w, const Matrix& pos_ids,
                        Matrix& out_hm, int heads, float eps, double theta);
  void TransposeHeadMajor128(const Matrix& src, Matrix& dst_hm, int heads);
  void GatherSelectedLayer(const Matrix& layer_out, Matrix& stacked,
                           int slot_idx, int num_slots);
  Matrix Attention(const Matrix& q_hm, const Matrix& k_hm, const Matrix& v_hm,
                   int heads, int kv_heads, int q_rows, int kv_rows,
                   int query_start = 0, int query_count = -1,
                   const int* limits = nullptr);
  void AttentionInto(const Matrix& q_hm, const Matrix& k_hm, const Matrix& v_hm,
                     Matrix& out, int heads, int kv_heads, int q_rows,
                     int kv_rows, int query_start = 0, int query_count = -1,
                     const int* limits = nullptr);

  // Elementwise (BF16).
  Matrix Silu(const Matrix& x);
  void AddInplace(Matrix& dst, const Matrix& src);
  void ScaleAddInplace(Matrix& dst, const Matrix& src, float scale);
  Matrix Add(const Matrix& a, const Matrix& b);
  void CopySubCols(const Matrix& src, Matrix& dst, int dst_col_offset);
  void CopyRows(const Matrix& src, int src_row, Matrix& dst, int dst_row, int count);
  void CopyHeadMajorSlice(const Matrix& src_hm, int src_total, int src_row,
                          Matrix& dst_hm, int dst_total, int dst_row, int count,
                          int heads);

  // Sandwich-norm modulation (ming_image, rounding as PyTorch BF16):
  // NormScale: y = rmsnorm(x) * w * (1 + mod[offset + c]); w may be null
  // (no affine). kind 0 = RMS, 1 = LayerNorm without affine.
  Matrix NormScale(const Matrix& x, const Matrix* w, float eps, const Matrix& mod,
                   int offset, int kind = 0);
  // NormGateAdd: out = residual + tanh(mod[offset + c]) * (rmsnorm(x) * w).
  Matrix NormGateAdd(const Matrix& residual, const Matrix& x, const Matrix& w,
                     float eps, const Matrix& mod, int offset);

  // Generic attention for any head_dim (krea2's GEMM + softmax path, FP32
  // scores and P@V): q/k/v token-major [rows, heads*dim] BF16, no mask.
  Matrix GenericAttention(const Matrix& q, const Matrix& k, const Matrix& v,
                          int heads, int kv_heads, int dim);

  // AutoencoderKLFlux2 primitives (NHWC BF16 activations).
  Matrix GroupNorm32(const Matrix& x, const Matrix& w, const Matrix& b,
                     float eps, bool silu);
  Matrix Convolve(const Matrix& x, int height, int width, std::string_view prefix,
                  int stride = 1, int padding = 1, int upscale = 1);
  Matrix SingleHeadAttention512(const Matrix& q, const Matrix& k, const Matrix& v);
  Matrix SliceFirstHalfChannels(const Matrix& src64);
  Matrix UploadRgbInput(const Image& image);
  Image DownloadRgbOutput(const Matrix& nhwc_rgb, int width, int height);

private:
  struct StagedWeight {
    Matrix m;
    Matrix raw;
  };
  StagedWeight Stage(const ideogram46::Weight& w);
  Matrix Store(std::string_view name, const ideogram46::Weight& w, StagedWeight target);
  bool UploadGroupDirect(
      std::span<const std::pair<std::string_view, const ideogram46::Weight*>> missing);
  void InvalidateInputCache(const void* ptr);
  const Weights& W() const;

  const Weights* weights_{nullptr};
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  Gemm gemm_;
  std::unique_ptr<Pool> pool_;
  std::map<std::string, Matrix, std::less<>> device_weights_;
  std::map<std::string, std::vector<float>, std::less<>> float_weights_;
  std::vector<std::string> prefetched_groups_;
  Matrix packed_source_;
  Matrix packed_input_;
  std::size_t weight_bytes_{0};
  std::size_t total_memory_{0};
};

}  // namespace gufo::models::ideogram46::hip

#endif
