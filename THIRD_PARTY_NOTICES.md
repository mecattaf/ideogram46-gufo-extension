# Third-party notices

The extension's own code is MIT ([LICENSE](LICENSE)). The scheduler, position
ids, packing, latent normalisation, magic prompt and test oracles are
translated from the Apache-2.0 Ideogram 4.6 reference code and Transformers,
and two functions of the noise
generator are translated from the Zlib-licensed avx_mathfun, so the SPDX
expression for the extension is `MIT AND Apache-2.0 AND Zlib`. The repository
contains no model weights and no file from the weights repository.

| Project | Used for | License | Revision | Source |
| --- | --- | --- | --- | --- |
| flux-klein-gufo-extension | Fork base: safetensors loader (`src/ideogram46/loader/weights.cpp`), byte-level BPE tokenizer (`src/ideogram46/host/tokenizer.cpp`), the Qwen3-VL text forward (`src/ideogram46/hip/encoder/text_encoder.cpp`), the AutoencoderKLFlux2 conv stack (`src/ideogram46/hip/vae/vae.cpp`), the shared HIP runtime, dense, BF16 GEMM, convolution and head_dim-128 attention kernels (`src/ideogram46/hip/common/`), runner and provider plumbing and the device-lost rule (`src/ideogram46/{runner,pipeline}.cpp`), image codec glue (`src/ideogram46/host/image_io.cpp`). Changes: renamed to ideogram46; Flux DiT, GGUF, INT8, KV-cache and LoRA paths removed; BatchNorm patchify removed; FP32 matrices added; a failed direct weight copy no longer stores the failed tensor (`Runtime::UploadGroupDirect`) | `MIT` | `9a4aea23c4fb2aea24344dee3bf9affa72a1d458` | [accemlcc/flux-klein-gufo-extension](https://github.com/accemlcc/flux-klein-gufo-extension) |
| ming-image-gufo-extension | `TorchRandn` (`src/ideogram46/host/noise.cpp`), the sandwich-norm DiT block skeleton (`src/ideogram46/hip/dit/dit.cpp`), the NormScale and NormGateAdd kernels (`src/ideogram46/hip/common/runtime.hip`), the starting point of the QK norm + rope kernel (`src/ideogram46/hip/dit/rope.hip`). Changes: renamed; kernels take weight matrices; head_dim 256 | `MIT` | `1cd92eda1c42f64f07b59bda9eed254ab08954d1` | [mminggmmingg/ming-image-gufo-extension](https://github.com/mminggmmingg/ming-image-gufo-extension) |
| krea2-gufo-extension | The generic GEMM + softmax attention path (`Runtime::GenericAttention`, `hip/kernels.hip:1593-1640` upstream) and its head-layout and softmax kernels. Changes: no key limits or gate; unmasked. The fused head_dim-256 attention (`src/ideogram46/hip/attention/attention_fused.hip`) is re-tiled from `FusedAttentionGqa` (`hip/attention.hip:23-257` upstream). Changes: head_dim 256, token-major q/k/v/out, no GQA, key limits or gate, conflict-free V^T staging layout, optional split (hi + lo) BF16 probabilities | `MIT` | `e2dd76d01abb7e67a3773ed4ff68959cb87f409f` | [accemlcc/krea2-gufo-extension](https://github.com/accemlcc/krea2-gufo-extension) |
| Gufo | The donors' runtime descends from Gufo's Qwen-Image-2.1 runtime; the extension builds against the Gufo SDK (not vendored) | `MIT` | `6162ae2b8e6a1368fa421eddf60ecca300c2869d` | [gufo-org/gufo](https://github.com/gufo-org/gufo) |
| Ideogram 4.6 reference code | Specification of the pipeline. Translated, no code copied verbatim: the timestep schedule (`src/ideogram46/host/schedule.cpp`), position ids, segment and indicator arrays (`host/positions.cpp`), latent packing (`host/packing.cpp`), the prompt template (`host/prompt.cpp`), reference preprocessing (`host/request.cpp`, `host/resize.cpp`), the latent denormalisation, unpack order and `round((x + 1) * 127.5)` conversion of `_decode` (`hip/vae/vae_host.cpp`, `pipeline_ideogram4_6.py:960-978`), the reference-image preparation, pixel scaling, latent normalisation and 4x4 packing of `_encode_reference_image` (`hip/vae/vae_host.cpp`, `pipeline_ideogram4_6.py:536-577`), the DiT forward and Euler loop semantics (`hip/dit/dit.cpp`: `modeling_ideogram4_6.py` `Ideogram4_6Transformer.forward`, the block, `EmbedScalar`, `FinalLayer`; the sampling loop of `pipeline_ideogram4_6.py`), and the magic prompt: its calls, user turns, caption parsing and LoRA rule (`host/magic_prompt.cpp`, `loader/magic_prompt_files.cpp`, `hip/encoder/magic_prompt_lora.cpp`, `hip/encoder/magic_prompt_ops.hip`: `lora_magic_prompt.py` and `magic_prompt.py`). Changes: C++ translation; each file names the function it translates | `Apache-2.0` | `8d4685de27e2ba222dee8c757842c923f4cbb67d` | [ideogram-oss/ideogram4.6](https://github.com/ideogram-oss/ideogram4.6) |
| Transformers | Translated, no code copied verbatim: the Qwen3-VL vision tower (`src/ideogram46/hip/encoder/vision_tower.cpp`, `vision_ops.hip`), the cached decoder layer and the injection of image features (`hip/encoder/magic_prompt_lora.cpp`), the interleaved rotary table (`hip/encoder/text_ops.hip`) from `modeling_qwen3_vl.py`; the image positions of `get_rope_index` and the processor's `smart_resize` (`host/magic_prompt.cpp`). Changes: C++ and HIP translation, one sequence, still images only. Copyright The Qwen Team and The HuggingFace Inc. team | `Apache-2.0` | 5.23.0 | [huggingface/transformers](https://github.com/huggingface/transformers) |
| granite-gufo-extension | The Pillow-compatible bicubic resize (`src/ideogram46/host/resize.cpp`, from `ResizeRgbBicubic` in `src/granite/image.cpp`). Changes: the filter argument multiplies by `1 / filterscale` as Pillow does; int64 sums; renamed types | `Apache-2.0` | `5425dae4e05075ac368869e5a32045fa1143dfe0` | [mecattaf/granite-gufo-extension](https://github.com/mecattaf/granite-gufo-extension) |
| Pillow | Algorithm only, reimplemented: the separable bicubic resampling of `src/libImaging/Resample.c` (support, coefficient normalisation, 22-bit fixed point, rounding and clipping) that `host/resize.cpp` reproduces byte for byte. No Pillow code is copied | `MIT-CMU` (HPND) | 12.3.0 (behaviour checked against) | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) |
| avx_mathfun (as shipped in PyTorch `aten/src/ATen/native/cpu/avx_mathfun.h`) | `log256_ps` and `sincos256_ps` translated to scalar float code in `src/ideogram46/host/noise.cpp` (`Log256`, `SinCos256` and their constants), so that `TorchRandn` reproduces torch's AVX2 `normal` kernel bit for bit. avx_mathfun.h is Copyright (C) 2012 Giovanni Garberoglio and is based on sse_mathfun.h, Copyright (C) 2007 Julien Pommier. Changes: one lane instead of eight; explicit `std::fma` where the torch build fuses; the source file says that it is an altered version | `Zlib` | PyTorch 2.13.0 (`cf30153c4c131c8164ee7798e5022d810682e2cb`) | [pytorch/pytorch](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cpu/avx_mathfun.h) |
| ROCm HIP, hipBLAS, hipBLASLt | Linked from the Gufo SDK's ROCm; not vendored | `MIT` | the SDK's | [ROCm](https://github.com/ROCm) |
| ICU | NFC normalisation and the pre-tokenizer regex, linked through pkg-config; not vendored | `Unicode-3.0` | the system's | [unicode-org/icu](https://github.com/unicode-org/icu) |

| License text | Projects |
| --- | --- |
| [LICENSE](LICENSE) | this extension |
| [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) | files translated from the Ideogram 4.6 reference code and from Transformers; granite-gufo-extension |
| [LICENSES/MIT-flux-klein-gufo-extension.txt](LICENSES/MIT-flux-klein-gufo-extension.txt) | flux-klein-gufo-extension |
| [LICENSES/MIT-ming-image-gufo-extension.txt](LICENSES/MIT-ming-image-gufo-extension.txt) | ming-image-gufo-extension |
| [LICENSES/MIT-krea2-gufo-extension.txt](LICENSES/MIT-krea2-gufo-extension.txt) | krea2-gufo-extension |
| [LICENSES/MIT-gufo.txt](LICENSES/MIT-gufo.txt) | Gufo |
| [LICENSES/Zlib-avx_mathfun.txt](LICENSES/Zlib-avx_mathfun.txt) | avx_mathfun and sse_mathfun: both copyright notices and the zlib licence text |

All of these are installed with the module.

Model weights: `ideogram-ai/Ideogram-4.6-dev` at revision
`3293483fef40536b15b2edbb9696ecb870432493` is distributed by its authors under
the Ideogram 4.6 Non-Commercial licence; the extension downloads nothing by
itself and the weights are not part of this repository.
