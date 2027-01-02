# Model contracts

Status: released as 0.1.0, 0.1.1, 0.1.2 and 0.2.0 (text-to-image and edits; the scaffold froze the interfaces at `scaffold-1`). This
file records the interfaces the work packages built against. Evidence labels used in this repository:
written / compiled / cpu-tested / reference-captured / measured. A skipped
test is not a pass.

Model: `ideogram-ai/Ideogram-4.6-dev` at `3293483fef40536b15b2edbb9696ecb870432493`,
pipeline class `Ideogram46Pipeline`, BF16 safetensors, loaded as published
(no conversion). Reference code: `ideogram-oss/ideogram4.6` at
`8d4685de27e2ba222dee8c757842c923f4cbb67d`.

## Layout and ownership

`extension.cmake` defines every target declared in `extension.json` and
includes one `sources.cmake` fragment per area. A package edits only its own
fragment and the files of its own area; the shared files have one owner.

| Area | Files | Owner |
| --- | --- | --- |
| Manifest, build, registration, runner, pipeline | `extension.json`, `extension.cmake`, `src/ideogram46/{config.hpp,probe.*,register.cpp,runner.*,pipeline.*,stage_dump.*}`, `tools/parity/{main.cpp,parity.hpp,cmd_sample.cpp,sources.cmake}`, `tests/harness/`, `tests/probe/` | scaffold, then the integrator |
| Frozen headers | every `*.hpp` named below | scaffold, then the integrator |
| Shared HIP runtime | `src/ideogram46/hip/common/` | scaffold (frozen) |
| Host components (CPU) | `src/ideogram46/host/*.cpp`, `tests/host/`, `tools/parity/cmd_host.cpp`, `tools/reference/*_twin.py` | host package |
| Loader, text encoder | `src/ideogram46/loader/weights.cpp`, `src/ideogram46/hip/encoder/`, `tests/{loader,encoder}/`, `tools/parity/cmd_encoder.cpp` | encoder package |
| DiT, rope, sampler | `src/ideogram46/hip/dit/`, `tests/dit/`, `tools/parity/cmd_dit.cpp` | DiT package |
| VAE | `src/ideogram46/hip/vae/`, `tests/vae/`, `tools/parity/cmd_vae.cpp` | VAE package (EncodeMean: edits package) |
| Fused attention | `src/ideogram46/hip/attention/` (`attend.cpp` dispatch, `attention_fused.{hip,hpp}`), `tests/attention/` (`oracle.hpp`: FP64 oracle), `tools/parity/cmd_attention.cpp` | attention package |
| Serving check, release docs | `tools/serving_check.py`, `tools/edit_check.py`, `tests/fixtures/task-quality.json`, `README.md`, `docs/{QUALITY,RELEASING,BENCHMARKS}.md`, `models.lock.json` | release packages |
| Reference capture and gates | `tools/reference/`, `tools/compare_stages.py`, `tests/gates.json`, `tests/fixtures/` | reference package |

Fragment helpers (paths relative to the fragment unless absolute; a call for a
target this configuration does not define is ignored):

- `ideogram46_sources(<target> files...)`: C++ sources.
- `ideogram46_hip_sources(<target> files... [OPTIONS ...])`: HIP sources (only
  HIP targets: `gufo_ideogram46_hip` and the GPU test targets).
- `ideogram46_test(NAME ideogram46.<area>.<case> TARGET <test target> ARGS <area>.<case> LABELS ...)`:
  one ctest case. Labels must contain `cpu` or `gpu`; `gpu` cases share the
  `ideogram46_gpu` resource lock; exit code 77 is a skip.

Targets: `gufo_ideogram46` (registration, CPU), `gufo_ideogram46_host` (host
components, loader, probe, stage dumps; CPU, no HIP headers),
`gufo_ideogram46_hip` (runner, pipeline, device code). Test targets:
`ideogram46_{probe,host,loader}_test` (CPU), `ideogram46_{encoder,dit,vae,attention}_test`
(HIP), `ideogram46_parity` (HIP; the driver). Test cases use the harness in
`tests/harness/check.hpp`: `IDEOGRAM46_CASE(area, name) { ... }`, `CHECK`,
`CHECK_EQ`, `CHECK_NEAR`, `CHECK_THROWS`, `ideogram46_test::Skip(reason)`,
`Context::ModelOrSkip()` (`GUFO_IDEOGRAM46_MODEL`), `Context::DumpsOrSkip()`
(`IDEOGRAM46_REF_DUMPS`).

## Frozen headers

Namespace `gufo::models::ideogram46` (device code in `...::hip`).

| Header | Contract |
| --- | --- |
| `config.hpp` | Hard-pinned hyperparameters (DiT, text tower, VAE, sampler preset `V4_6_TURBO_12`, request envelope D13). `ValidateRequest` also applies the model's own 6:1 aspect limit (`_check_image_size`), so for example 2048x256 is rejected. |
| `host/types.hpp` | `TokenIds` (int32), `Position3`, indicator values (padding -1, output image 2, text 3, reference 5), `SequenceLayout` (order `[text][references][image]`), `StepPair{t, s}`. |
| `host/tokenizer.hpp` | `Tokenizer(tokenizer.json)`, `Encode(text) -> TokenIds` with added tokens matched inside user text (`add_special_tokens=False`). |
| `host/prompt.hpp` | `ApplyTemplate(prompt, has_references)`: `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`, no assistant tag with references. `TokenizePrompt` throws `std::invalid_argument` above 2,048 tokens. |
| `host/schedule.hpp` | `Ndtri`, `ScheduleBoundaries(w, h, steps)` (steps + 1 values), `Schedule(w, h, steps)` -> `(t, s)` pairs in loop order; float64. |
| `host/positions.hpp` | `PositionIds(layout)` (text, image +65536, references), `SegmentIds` (all 1), `Indicators`, `DitRopeTables(positions)` -> FP32 cos/sin `[rows, 256]` (MRoPE sections [24, 20, 20], theta 5e6, rotate-half layout). |
| `host/packing.hpp` | `OutputPackMap(gh, gw)`, `ReferencePackMap(gh, gw)`: token-major index maps in (patch_row, patch_col, channel) order; `Pack`/`Unpack`. |
| `host/latent_norm.hpp` | `LatentNorm::FromRunningStats(bn.running_mean, bn.running_var, 1e-4)`: shift = mean, scale = sqrt(var + eps), 128 values; `TiledForReference()` for 4x4 reference packing. |
| `host/noise.hpp` | `TorchRandn(count, seed)` (torch CPU generator), `ReadNoiseFile(path, count)` (`.npy` float32). |
| `host/request.hpp` | `ValidateRequest(request, edits_enabled)` throws `std::invalid_argument` (HTTP 400); `ResolveSteps` (0 -> 12, 2..100); `SnapReferenceSize`. |
| `host/resize.hpp`, `host/image_io.hpp` | `RgbImage`, Pillow-compatible `ResizeBicubic`; PNG/JPEG/WebP decode and PNG encode through Gufo's codecs. |
| `loader/weights.hpp` | `Weights(root)`: validated catalogue of BF16/F32 tensors named `transformer.*`, `text_encoder.language_model.*` (the visual tower is skipped), `vae.*`; `Get`, `Contains`, `Group`, `GroupBytes`, `ReadFloat`, `Prefetch`, `Files`, `TokenizerJson`. |
| `hip/common/runtime.hpp` | `Matrix` (row-major device matrix, BF16 unless `fp32`), `Runtime(const Weights*)` (null for synthetic tests): allocation, upload/download, weight cache with bounded staged upload, GEMM, text-tower primitives, `NormScale`, `NormGateAdd`, `GenericAttention`, VAE primitives. |
| `hip/common/observe.hpp` | `StageObserver{StageDump*}`, `Observe(rt, observer, name, matrix[, shape])`. |
| `hip/encoder/text_encoder.hpp` | `TextEncoder::Encode(ids) -> [n, 53248]` BF16, features `[p, c * 13 + i] = tap_i[p, c]` (layer index fastest), taps after layers 0, 3, ..., 33 and 35 (raw, no final norm); `Layer(l, hidden)` for matched-input checks. |
| `hip/dit/rope.hpp` | `QkNormRope(rt, x, norm_w, cos, sin, heads, eps)` on token-major `[rows, heads * 256]`. |
| `hip/dit/dit.hpp` | `Dit::Prepare -> DitInputs`, `Adaln(t)`, `Block(layer, x, adaln, inputs)`, `Velocity(inputs, z, t) -> FP32 [n_img, 128]`, `Sample(inputs, noise, steps)` with `z += v * (s - t)`; cancellation once per block. |
| `hip/attention/attention.hpp` | `Attend(rt, path, q, k, v, heads, head_dim)`: q, k, v token-major `[N, heads * head_dim]` BF16 with QK norm and rope already applied; unmasked; scale `1/sqrt(head_dim)`; `AttentionPath{kGeneric, kFused}`, `ResolveAttentionPath("auto"|"generic"|"fused")` (`auto` resolves to fused: `kFusedIsDefault` in `attend.cpp`, set after the keep rule held), `FusedAttentionAvailable`. |
| `hip/attention/attention_fused.hpp` (not frozen; tests and the parity driver only) | `FusedPrecision{kBf16P, kSplitP}`, `kFusedDefaultPrecision = kSplitP` (probabilities as a BF16 hi + lo pair, two P@V WMMAs; error equal to the generic path), `FusedAttention256With(..., precision)`, `FusedAttention256Info(precision)` (registers, LDS, occupancy). |
| `hip/vae/vae.hpp` | `Vae::Decode(packed FP32 [gh * gw, 128], gh, gw) -> RGBA` (denorm `z * scale + shift`, unpack, decode, clamp, `round((x + 1) * 127.5)`); `EncodeMean(RgbImage) -> FP32 [(h/32) * (w/32), 512]` (implemented for edits: the encoder with `quant_conv` in BF16, the mean half of the moments, then the host's normalisation and 4x4 packing). |
| `stage_dump.hpp` | `StageDump`, `DumpCase`, `ReadNpy`, `WriteNpyF32/I32`, `FrozenDumpNames()`. |
| `pipeline.hpp`, `runner.hpp` | `Pipeline(PipelineOptions).Generate(request, cancelled, GenerateExtras{dump, noise_file})`; `Ideogram46Runner` with explicit capabilities (0.1.0: edits on, since G12 passed; guidance, negative prompt, image-to-image, inpainting and transparency off). |

## Stage dumps

One directory per case. Every array is a NumPy `.npy` version 1.0 file,
little-endian `<f4` (float32) or `<i4` (int32), C order, named
`<dump name>.npy`. `manifest.json`:

```json
{"format": "ideogram46-stage-dump/1",
 "arrays": {"<dump name>": {"file": "<dump name>.npy", "dtype": "float32", "shape": [1, 2]}},
 "notes": {"case": "A", "seed": "46"}}
```

Non-array files (`image.png`) are listed under `arrays` with dtype `png` and
an empty shape. The reader also accepts `<f8`, `<i8` and `|u1`.

Frozen dump names (58, `ideogram46_parity dump-names` prints them):
`tok.ids`, `enc.embed`, `enc.layer{00,17,35}.in`, `enc.tap{00..12}`,
`enc.features`, `dit.cond`, `dit.tokens0`, `dit.t_emb`, `dit.adaln`,
`dit.rope.{cos,sin}`, `dit.block{00,16,33}.{in,out}` (first step),
`dit.block16.{in,out}.last`, `dit.v.{first,last}`, `sample.noise`,
`sample.z.{12..00}`, `vae.z_in`, `vae.dec.out`, `image.png`; edits add
`ref.pixels`, `ref.latent_mean`, `ref.tokens`, `ref.positions`,
`edit.segment_ids`, `edit.indicator`.

Shapes drop the batch dimension of the reference only where the reference
itself has none; otherwise they keep it (`sample.noise` is `[1, n_img, 128]`).
`sample.z.NN` is the latent after the step that leaves NN steps to go
(`sample.z.12` is the noise itself).

The reference capture writes more names than the frozen list; `tools/compare_stages.py`
accepts them: `enc.layer{00,17,35}.out`, `dit.t_emb.last`, `dit.adaln.last`,
`dit.block16.in.last` / `dit.block16.out.last`, `sample.ts` (float64 `[12, 2]`,
the float32 `(t, s)` pairs), `seq.*` (token, position, segment and indicator
arrays of the packed sequence) and `edit.*`.

## Area notes added at integration

- VAE: `hip/vae/vae_host.{hpp,cpp}` (latent denormalisation, unpack, RGBA
  conversion; CPU, no HIP) is compiled into `gufo_ideogram46_host`, and the CPU
  cases `ideogram46.vae.*` into `ideogram46_host_test`, through
  `hip/vae/sources.cmake`. GroupNorm in the decoder is `VaeGroupNorm`
  (`hip/vae/vae_kernels.hip`, deterministic, torch's rounding points); the
  shared `Runtime::GroupNorm32` is not used by the VAE. `Vae::Load` uploads
  only `vae.post_quant_conv.*` and `vae.decoder.*`; `bn.*` stays on the host.
- DiT: the block norms are the DiT area's own single-rounding kernels
  (`hip/dit/dit_kernels.*`, matching torch's fused RMSNorm); the shared
  `Runtime::NormScale` / `NormGateAdd` round twice and are not used by the DiT.
  `Dit::Prepare` computes `dit.cond` as RMSNorm(eps 1e-6) then `llm_cond_proj`
  with bias.
- Edits: `hip/vae/vae_host.{hpp,cpp}` also holds the reference helpers,
  translated from the reference's `_encode_reference_image`:
  `PrepareReference` (RGB, `_snap_reference_size`, Pillow bicubic only when the
  size changes), `ReferencePixelsNhwc` (`p * float(1 / 127.5) - 1`, as torch
  divides by a CPU scalar on the device) and `NormalizePackReference`
  (`(z - shift) / scale` with the statistics tiled over the latent grid, then
  the 4x4 packing to 512 channels). `Vae::EncodeMean` uploads
  `vae.encoder.*` and `vae.quant_conv.*` on the first edit. The sequence is
  `[text][references][image]`; the template drops the assistant tag when
  references are present. `ValidateRequest` accepts at most 10 references,
  each within 2048 per side and 2048x2048 pixels after snapping, and at most
  16,384 reference plus output tokens (the model allows 4096x4096 references
  and 20,480 reference tokens; the narrower envelope keeps every edit inside
  the measured memory of a 2048x2048 generation). Edit dumps: `ref.pixels`,
  `ref.latent_mean` and `ref.tokens` of reference 0, `ref.positions`,
  `edit.segment_ids`, `edit.indicator`. CPU cases `ideogram46.vae.edit_*`
  (label `edits`).
- Pipeline (`pipeline.cpp`): validation, tokenization, schedule, positions,
  rope tables, reference preprocessing and the noise (seed or replayed file)
  are computed before any device work; the text encoder, DiT and VAE decoder load on the first request
  and stay resident; the activation pool is trimmed after every request; a
  HIP or hipBLAS error marks the device lost; `ImageResourceError` when the
  free device memory cannot hold a component.

## Parity driver

`ideogram46_parity <command> [--flag value]...`; `--list` prints the
commands. Common flags: `--model`, `--ref` (one case's dump directory),
`--out`, `--case`, `--seed`, `--width`, `--height`, `--steps`, `--prompt`,
`--noise-file` (replayed noise, D12; a driver flag, not a serve option),
`--attention`, `--only` (dump filter). Exit codes: 0 pass, 1 gate failed, 2
usage or not implemented, 77 skipped.

`sample` runs one request through `Pipeline::Generate`: `--case X --prompts
tests/fixtures/prompts.json` takes prompt, size, steps and seed from the
fixture, `--ref DIR` replays `DIR/sample.noise.npy`, `--dump` writes every
stage dump beside `image.png`, `--repeat N` reruns the request on the same
pipeline and prints each run's metrics. Reference images: `--images a.png,b.png`,
or a case's `references` (relative to `--ref-root`, or to the parent of
`--ref`).

`attention` writes the G6 report (generic, fused split-p and fused BF16-p
against the FP64 oracle at N = 257, 1024, 4296); `attention-bench` times
attention alone and a synthetic block (the seven real-shape projections around
one attention call), generic against fused, medians of 9 alternating runs
after 2 warm-ups.

## Serving check

`tools/serving_check.py` starts `gufo serve image` from an installed module
store on a free loopback port with Gufo's own server lifecycle
(`tools/gufo/model_bench/servers.py` of the pinned Gufo checkout, checked by
SHA-256) and writes `report.json`: the model listing, the main request (a
fixture case's prompt, size, seed and steps) against
`ideogram46_parity sample --case <case>` (seeded noise), a repeat, the
defaults (omitted size, omitted steps), every bad request of G13 and of the
extension's own validation each followed by a valid request, the
task-quality captions (`tests/fixtures/task-quality.json`), a clean stop, and
each request's `prompt_ms`, `denoise_ms`, `vae_ms` and `total_ms` from the
server's log line.

`tools/edit_check.py` does the same for one edit: `POST /v1/images/edits`
(multipart) with a fixture case's reference images, the served PNG against
`ideogram46_parity sample` of the same request, an invalid edit (size
1000x1000) that must return 400 followed by a valid one, and a clean stop.
