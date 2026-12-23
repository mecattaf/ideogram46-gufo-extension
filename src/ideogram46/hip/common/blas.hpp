// Imported unchanged in substance from accemlcc/flux-klein-gufo-extension@9a4aea23c4fb2aea24344dee3bf9affa72a1d458
// (hip/blas.hpp), MIT; namespace and include paths renamed for ideogram46.
// Part of the frozen shared runtime (scaffold-1).
#ifndef GUFO_MODELS_IDEOGRAM46_HIP_BLAS_HPP_
#define GUFO_MODELS_IDEOGRAM46_HIP_BLAS_HPP_

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <memory>

namespace gufo::models::ideogram46::hip {

class Gemm {
public:
  Gemm();
  ~Gemm();
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;
  bool Run(const void* weight, const void* input, void* output, int rows,
           int channels, int inner, bool float_output, hipStream_t stream);
  bool RunBatched(const void* weight, const void* input, void* output, int rows,
                  int channels, int inner, int batches,
                  std::int64_t weight_stride, std::int64_t input_stride,
                  std::int64_t output_stride, hipStream_t stream);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::ideogram46::hip

#endif
