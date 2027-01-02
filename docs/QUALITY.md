# Quality

How close the extension comes to the official Ideogram 4.6 pipeline, gate by
gate, with every number measured. Evidence labels: **written**, **compiled**,
**cpu-tested**, **reference-captured**, **measured**. A skipped test is not a
pass.

## What 0.2.0 changes and what was run

The optional magic prompt (`--ideogram46-magic-prompt`), its files in the
model recipe, and the Gufo floor (0.46.0). The image path is unchanged. Run on
Strix Halo with Gufo 0.46.0 (`bfb658d4`, API 0.3.154):

- **CPU tests** (cpu-tested): `ctest -L cpu -R '^ideogram46\.'` with the real
  weights, 48 pass and `host.rope_full` is skipped as before.
- **GPU unit tests** (measured): `ctest -L gpu -R '^ideogram46\.'`, 42 of 42
  pass and none is skipped.
- **Images** (measured): without the option, six served images are
  byte-identical to 0.1.2's, and the five benchmark samples to 0.1.1's. The
  gates against a reference capture (G5 to G12) were therefore not run again.
- **Magic prompt** (measured): see [Magic prompt](#magic-prompt).
- **Unsuitable files** (measured): with the option, a model directory without
  `magic_prompt_lora/` and one with a changed tensor shape in the adapter both
  stop the server at the start with the extension's own error.
- **Recipe** (measured): `gufo model install`, without and then with
  `--component magic-prompt`, from a local server with the files of the lock;
  every size and SHA-256 was accepted.

## What 0.1.2 changes

Only `extension.json` (`version`, and `api_version` without its upper bound)
and Markdown. The code is 0.1.1's. 0.1.2 was compiled and loaded with Gufo
0.46.0 (`bfb658d4`, extension API 0.3.154) in a Nix sandbox on Strix Halo. No
gate, serving check or benchmark was run again on that Gufo.

## What 0.1.1 changes and what was run again

Every gate number in the sections below was measured on 0.1.0's code. 0.1.1
changes no arithmetic. It adds the zlib notices for the two functions that
the noise generator translates from avx_mathfun, checks the shapes of the
VAE's tensors before the convolution, the 512-wide attention and the moments
slice, says "ideogram46 0.1" instead of "ideogram46 0.1.0" in two error
messages, and corrects the README.

Run again on 0.1.1's code commit
(`2c1d11a03e105e7f08a5445df200d4912793c3e3`) with Gufo 0.44.0 (`6162ae2b`).
Each GPU job had the GPU to itself. Other jobs used the host's CPU at times,
which can change the timings below but not the results.
The in-tree jobs ran on the tree just before it was committed; the commit
differs from it in `README.md` only.

- **CPU tests** (cpu-tested): `ctest -L cpu -R '^ideogram46\.'` with the real
  weights, 37 pass and `host.rope_full` is skipped as before.
- **GPU unit tests** (measured, `ideogram46-r011-gpu-tests-20261224T180449Z`):
  every case of the VAE, attention, DiT and encoder test programs, 39 of 39
  pass and none is skipped. They include the G6 attention oracle and every
  kind of decoder convolution against FP64 CPU code.
- **G9** (measured, `ideogram46-r011-check-20261224T175433Z`): case A
  58.876 dB with mean abs 0.0841, case C 59.426 dB with 0.0742. These are
  0.1.0's values.
- **Images**: the parity driver's image of case B (1024x1024, seed 42) and of
  the edit case D are byte-identical to 0.1.0's, and so are the five sample
  images that the benchmark run served (512x512 to 1344x1344).
- **G12** on case D (measured, same job): latent mean rel L2 0.005638,
  positions 0 of 3,072 mismatches, cosine 0.999945, 53.38 dB. These are
  0.1.0's values.
- **G13** (measured): with the module built from the tree, and again with
  the module installed by URL from the commit
  (`ideogram46-r011-url-smoke-20261224T180110Z`). Both times the served PNG
  was byte-identical to the driver's, the repeat was identical, all nine bad
  requests returned 400 with a 200 after each, the server exited 0, and one
  served edit (case D) was byte-identical to the driver's. From the
  URL-installed module the server was ready in 0.36 s; the first request took
  41.2 s and the second 33.9 s; the edit took 54.6 s first and 47.1 s warm.
  The out-of-envelope edit now answers "... ideogram46 0.1 accepts references
  up to 2048 pixels per side ...".
- **Malformed VAE files** (measured, the `r011-check` job): two copies of the
  VAE file in which the header shape of `decoder.conv_in.weight`
  (`[512, 32, 3, 3]`) was rewritten, once to rank 2 (`[512, 288]`) and once
  to `[256, 64, 3, 3]`, with the data bytes unchanged. `ideogram46_parity vae`
  stopped with "convolution weight vae.decoder.conv_in.weight has rank 2,
  expected 4" and with "convolution vae.decoder.conv_in has an unsupported
  weight or bias shape". The same job then decoded the real VAE (G9 above).
  0.1.0 read `shape[2]` and `shape[3]` of such a weight without checking its
  rank. No test in the tree feeds a malformed VAE, because the loader refuses
  a synthetic directory earlier, at the pinned text-encoder shapes; this was a
  manual check with the real model directory and a rewritten VAE header.

Not run again on 0.1.1: G5, G7, G8, G10 and G11 against the reference
capture for cases A and C; the six task-quality captions; the server with
`--ideogram46-attention generic`; the 2048x2048 memory point. 0.1.0 itself
was not run against the malformed files.

## What is compared

- **Reference**: the official code `ideogram-oss/ideogram4.6` at
  `8d4685de27e2ba222dee8c757842c923f4cbb67d`, BF16 weights and activations on
  the same GPU (AMD Radeon 8060S, gfx1151) with torch 2.13.0+rocm10.1.0 and
  transformers 5.23.0, offline. Noise comes from the torch CPU generator
  seeded with the case seed and is saved, so the extension replays the same
  draw. The VAE's attention runs under the math SDPA backend: the fused
  backends fail on its single 512-wide head on this ROCm build. Captured once
  (`docs/artifacts/reference-capture.json`).
- **Model**: `ideogram-ai/Ideogram-4.6-dev` at
  `3293483fef40536b15b2edbb9696ecb870432493`, official BF16 safetensors.
- **Extension**: the integrated tree (the text encoder, DiT and VAE wired
  through `Pipeline::Generate`). The ladder G5 to G11 below ran on
  `integrate-base` with the generic DiT attention (GEMM + FP32 softmax). The
  fused head_dim-256 attention, which 0.1.0 uses by default, was then run
  through G7, G8, G10 and G11 again ([Attention path](#attention-path)), and
  the serve-path check G13 ran with it ([Serving](#serving-g13)). Edits
  (G12) ran on the edits branch with generic attention and again on the
  merged tree with the fused default ([Edits](#edits-g12)).
- **Cases** (`tests/fixtures/prompts.json`, our own prompts): **A** JSON
  caption of a poster, 1024x1024, seed 46 (451 tokens with the template);
  **B** a 13-token plain prompt, 1024x1024, seed 42; **C** a 1,451-token JSON
  caption, 1664x928, seed 7; **D** an edit of B's reference image (one
  1024x1024 reference, an instruction caption, 1024x1024 output, seed 11;
  170 text tokens, 1,024 reference tokens, 5,290 in the sequence).
- **Thresholds**: `tests/gates.json`, committed before the reference capture
  and never edited (sha256 `5e436c83a4012b7731ca716e2b16178da358e4214e9efc6f209cf8b56e6294f1`).

## Results

| Gate | What | Case | Threshold | Measured | Result | Evidence | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | token ids incl. template vs HF `tokenizers` | 240 prompts | 0 mismatches | 0 of 16,469 ids; the 2,049-token prompt is rejected (400) | pass | cpu-tested | `tests/fixtures/host/g1_tokenizer.json` |
| G2 | schedule `(t, s)` vs torch float32 | 7 sizes/steps | max abs <= 1.2e-7 | 0 (bit-exact); TensorFold values to 7 digits | pass | cpu-tested | `tests/fixtures/host/g2_schedule.json` |
| G3 | positions, segments, indicators, pack maps, MRoPE | 3 sizes, 1/2/10 refs | 0 int mismatches; cos/sin <= 2.4e-7 | 0 of 110,445; tables 1.19e-7 | pass | cpu-tested | `tests/fixtures/host/g3*` |
| G4 | `TorchRandn` vs torch CPU generator (informative) | seeds 0/42/46 | bit-equal | 9 of 9 bit-equal (x86-64 AVX2/AVX-512 kernel) | pass | cpu-tested | `tests/fixtures/host/g4_noise.json` |
| G5 | text encoder: 13 taps, matched layers 0/17/35, `dit.cond` | A | taps rel L2 <= 0.03, cos >= 0.9995; layers <= 0.01; cond <= 0.03 | worst tap12 0.02169 / 0.999765; layers 1.62e-3 / 1.59e-4 / 1.83e-3; cond 0.01144 | pass | measured | `parity-G5.json` |
| G5 | | B | same | worst tap12 0.01652 / 0.999892; layers 1.63e-3 / 2.9e-5 / 1.25e-3; cond 0.00713 | pass | measured | `parity-G5.json` |
| G5 | | C | same | tap12 **0.04324 / 0.999065**; taps 0-11 pass (tap11 0.02902 / 0.999579); layers 1.67e-3 / 2.98e-4 / 1.87e-3; cond 0.02605 | **restated** (below) | measured | `parity-G5.json`, `spread-G5-C.json` |
| G6 | attention vs FP64 oracle, generic path (synthetic) | N = 257 / 1024 / 4296 | rel L2 <= 2.5e-3 | 1.6549e-3 / 1.6564e-3 / 1.6537e-3 | pass | measured (DiT package build; the generic path is unchanged on `integrate-base`) | DiT package kernel job |
| G6 | attention vs FP64 oracle, fused path (synthetic; default precision: probabilities as a BF16 hi + lo pair) | N = 257 / 1024 / 4296 | rel L2 <= 2.5e-3 | 1.65488e-3 / 1.65638e-3 / 1.65381e-3 | pass | measured (attention package build) | `attention-g6.json` |
| G7 | one block, matched input (all / image tokens) | A | rel L2 <= 0.01 | block00 7.26e-4 / 6.60e-4; block16 8.20e-4 / 1.018e-3; block33 1.937e-3 / 2.053e-3; block16 last step 7.26e-4 / 8.74e-4 | pass | measured | `parity-G7.json` |
| G8 | full step, matched input, image-token velocity | A | rel L2 <= 0.03, cos >= 0.9995 | first 9.586e-3 / 0.999954; last 7.068e-3 / 0.999975 | pass | measured | `parity-G8.json` |
| G9 | VAE decode of the reference final latent | A | PSNR >= 40 dB, mean abs <= 1.0 | 58.876 dB, 0.0841 (max 4); `vae.z_in` bit-identical | pass | measured | `parity-G9.json` |
| G9 | | C | same | 59.426 dB, 0.0742 (max 2); `vae.z_in` bit-identical | pass | measured | `parity-G9.json` |
| G10 | 12 steps, our encoder, replayed noise: final latent | A | cos >= 0.995, rel L2 <= 0.10 | 0.999776 / 0.02119 | pass | measured | `parity-G10.json` |
| G10 | | B | same | **0.990373 / 0.13883** | **restated** (below) | measured | `parity-G10.json`, `spread-G10.json` |
| G10 | | C | same | **0.977166 / 0.21373** | **restated** (below) | measured | `parity-G10.json`, `spread-G10-C.json` |
| G11 | final PNG vs reference PNG | A | PSNR >= 28 dB; text reads the same | 39.843 dB; text reads the same | pass | measured; agent read | `parity-G11.json` |
| G11 | | B | PSNR >= 28 dB | 32.372 dB | pass | measured | `parity-G11.json` |
| G11 | | C | PSNR >= 28 dB; text reads the same | **27.398 dB**; text reads the same | **restated** (below) | measured; agent read | `parity-G11.json`, `spread-G11-C.json` |
| G12 | edit: reference latent mean (matched pixels), reference positions, final latent, image | D | `ref.latent_mean` rel L2 <= 0.02; positions exact; final latent cos >= 0.99; PSNR >= 26 dB | 0.005638; 0 of 3,072 mismatches; 0.996990; 31.945 dB | pass | measured (edits branch, generic attention) | `parity-G12.json` |
| G12 | the same on the merged tree, fused default | D | same | 0.005638; 0 mismatches; **0.999945**; **53.38 dB** | pass | measured | `parity-G12-fused.json` |
| G13 | serve path vs `ideogram46_parity sample`, same case and seed, 1024x1024; bad requests | B | max abs diff 0 (or PSNR >= 50 dB); each bad request 400, the next valid one 200 | max abs diff **0** (identical PNG bytes); 9 of 9 bad requests 400, each followed by a 200 with identical bytes | pass | measured (fused default) | `serving-G13.json` |
| G13 | the same with `--ideogram46-attention generic` on the server and the driver | B | same | max abs diff **0**; 9 of 9 bad requests 400, next valid 200 | pass | measured | `serving-G13-generic.json` |
| G13 | the same on the merged tree with edits served (the edits case replaced by an out-of-envelope edit) | B | same | max abs diff **0**; 9 of 9 bad requests 400, next valid 200 | pass | measured | `serving-G13-edits.json` |

G1 to G4 ran in `ctest -L cpu` against fixtures captured from the official
helpers (`tools/reference/host_twin.py`). G5, G7, G8 and G9 ran in one GPU job
on `integrate-base` with the package parity commands
(`ideogram46-ladder-stages-20261222T221848Z`); G10 and G11 in one GPU job that
ran `ideogram46_parity sample` (the full `Pipeline::Generate` path, our
tokenizer and encoder, the reference's noise) for A, B and C
(`ideogram46-ladder-e2e-20261222T222138Z`) and compared with
`tools/compare_stages.py`. Each gate passed or failed on its first attempt; no
gate was rerun. The pipeline's token ids equal the reference ids for A, B and
C (0 mismatches), and the host schedule equals the reference's `sample.ts`
exactly.

Rendered text (G11, read by an agent from both images side by side):

- A: both images read "GARDEN FESTIVAL" (green), "SATURDAY 14 JUNE" (red) and
  "FREE ENTRY" (green), with the same layout, sunflower and corner leaves.
- C: both images read "THE LANTERN BOOKSHOP", "OPEN LATE", "COFFEE & BOOKS"
  and, on the chalkboard, "Poetry Night / 7 PM" (mixed case in both, although
  the caption asks for capitals). Visible differences: the door's fanlight and
  the chalkboard's border dots.

## Restatements

`tests/gates.json` allows a failed GPU gate to be restated once, only if the
extension's error is at most twice the reference's own spread for the same
stage: the official pipeline in BF16 on the GPU versus the same official
modules in FP32 on the CPU, from the same inputs. The limits below are the
ones `tools/compare_stages.py` computes: twice the rel L2, twice `1 - cosine`,
and for PSNR twice the RMS error (spread minus 6.02 dB). The original
thresholds stay in force everywhere else.

Each gate below is restated once; the amendment covers only the listed
cases and checks.

**G5, case C, tap 12** (`parity-G5.json`, `spread-G5-C.json`)

| | rel L2 | cosine (1 - cosine) |
| --- | --- | --- |
| Original threshold | <= 0.03 | >= 0.9995 |
| Extension vs BF16 reference | 0.04324 | 0.999065 (9.35e-4) |
| Reference spread, case C | 0.04501 | 0.998987 (1.013e-3) |
| Restated limit (2x spread) | <= 0.0900 | >= 0.99797 |
| Extension / spread | 0.96x | 0.92x |

The reference's own FP32 run also misses the tap threshold on C at taps 9,
10, 11 and 12 (0.0312, 0.0324, 0.0317, 0.0450). Every other G5 check on A, B
and C passes at the original thresholds.

**G10, cases B and C** (`parity-G10.json`, `spread-G10.json` for B,
`spread-G10-C.json` for C)

| Case | | cosine (1 - cosine) | rel L2 |
| --- | --- | --- | --- |
| | Original threshold | >= 0.995 | <= 0.10 |
| B | Extension vs BF16 reference | 0.990373 (9.63e-3) | 0.13883 |
| B | Reference spread | 0.977984 (0.02202) | 0.20991 |
| B | Restated limit (2x spread) | >= 0.95597 | <= 0.41982 |
| B | Extension / spread | 0.44x | 0.66x |
| C | Extension vs BF16 reference | 0.977166 (0.02283) | 0.21373 |
| C | Reference spread | 0.969166 (0.03083) | 0.24833 |
| C | Restated limit (2x spread) | >= 0.93833 | <= 0.49667 |
| C | Extension / spread | 0.74x | 0.86x |

On both cases the extension's final latent is closer to the BF16 reference
than the reference's own FP32 run is. Case A passes at the original
thresholds.

**G11, case C, PSNR** (`parity-G11.json`, `spread-G11-C.json`)

| | PSNR |
| --- | --- |
| Original threshold | >= 28 dB |
| Extension vs BF16 reference | 27.398 dB |
| Reference spread (FP32 image vs BF16 image), case C | 25.802 dB |
| Restated limit (twice the RMS error: spread - 6.02 dB) | >= 19.78 dB |
| Stricter reading (twice the mean squared error: spread - 3.01 dB) | >= 22.79 dB |

The extension's image is closer to the BF16 reference than the reference's
own FP32 image is, so it is within the limit under either reading. The text
check passes at its original rule: the extension's, the BF16 reference's and
the FP32 reference's images all read the same strings.

With these three amendments, bar item (a) holds: G5, G7, G8, G9, G10 and G11
pass or are restated under the rule. The fused attention path's numbers for
the same cases and checks (G10 on B and C, G11 PSNR on C) are within the same
restated limits; they are listed under [Attention path](#attention-path).

## Attention path

0.1.0 runs the DiT's attention with a fused head_dim-256 flash attention
kernel by default (`--ideogram46-attention auto`, or `fused`); the generic
GEMM + softmax path stays available with `--ideogram46-attention generic`.
The fused kernel became the default only because all four parts of the keep
rule held. One GPU job (`ideogram46-attn-ab-20261222T230607Z`, commit
`93ec0db`, no other job on either lane):

| Part of the keep rule | Measured with fused | Result | Artifact |
| --- | --- | --- | --- |
| G6 fused (synthetic, vs FP64 oracle) | 1.65488e-3 / 1.65638e-3 / 1.65381e-3 at N = 257 / 1024 / 4296 (generic: 1.6549e-3 / 1.6564e-3 / 1.6537e-3) | pass | `attention-g6.json` |
| G8 (case A, matched input) | first step 0.0107968 / cos 0.999942; last step 0.0069885 / 0.999976 | pass | `parity-G8-fused.json` |
| G11 (A, B, C) | A 40.342 dB, B 33.943 dB, C 26.940 dB; text in A and C reads the same as the reference | A, B pass; C within the G11 restatement (limit 19.78 dB; the reference's own spread is 25.80 dB) | `parity-G11-fused.json` |
| Median denoise at 1024x1024 (one warm-up, median of three) | fused 32,709.6 ms vs generic 64,678.1 ms | 49.4% lower (>= 20% needed): pass | `attention-ab.json` |

G11 on case C does not pass the fixed 28 dB with either path (generic
27.398 dB, fused 26.940 dB); both are closer to the BF16 reference than the
reference's own FP32 image is (25.80 dB) and within the restatement above, so the fused path meets G11
on the same terms as the generic one. The keep rule was applied with that
reading.

The other gates with fused, same job: G7 on A passes (block00 7.24e-4 /
6.56e-4 all / image tokens, block16 8.23e-4 / 1.021e-3, block33 1.932e-3 /
2.049e-3, block16 last step 7.11e-4 / 8.74e-4; `parity-G7-fused.json`); the
12-step loop with matched conditioning ends at 0.00994 / 0.999951 against
`sample.z.00`. G10 (`parity-G10-fused.json`):

| Case | cosine | rel L2 | Result |
| --- | --- | --- | --- |
| A | 0.999821 | 0.018921 | pass |
| B | 0.991654 | 0.129114 | within the G10 restatement (0.38x / 0.62x of the spread) |
| C | 0.976877 | 0.214945 | within the G10 restatement (0.75x / 0.87x of the spread) |

Rendered text with fused (agent read): A reads "GARDEN FESTIVAL", "SATURDAY
14 JUNE", "FREE ENTRY"; C reads "THE LANTERN BOOKSHOP", "OPEN LATE",
"COFFEE & BOOKS" and "Poetry Night / 7 PM", as the reference does, with the
same fanlight difference as the generic path. The fused and generic images of
case B differ from each other by 29.85 dB: each sits closer to the reference
(33.94 and 32.37 dB) than to the other, the same trajectory sensitivity as in
G10.

Timing runs (case B, 1024x1024, 12 steps, replayed noise; denoise ms):

| Path | Warm-up | Runs 1 / 2 / 3 | Median | Warm total per request |
| --- | --- | --- | --- | --- |
| generic | 64,296.8 | 66,607.8 / 64,678.1 / 60,519.3 | 64,678.1 | 61.5 to 67.6 s |
| fused | 36,656.4 | 32,662.3 / 32,709.6 / 32,733.5 | 32,709.6 | 33.6 to 33.7 s |

The fused kernel's design and its synthetic numbers are in the attention
package's notes: BM = 128 x BN = 32 tiles, 8 waves, BF16 WMMA for QK^T and
P@V, online softmax, and the probabilities kept as a BF16 hi + lo pair so the
error equals the generic path's (243 VGPRs, 50,880 B LDS, 4 waves per SIMD,
no spills; 4.28x the generic attention time at N = 4296,
`attention-bench.json`).

## Serving (G13)

`tools/serving_check.py` started `gufo serve image` from a module installed
with `gufo extension install` into an empty store (commit `0d7a4f3`, fused
default) on a private loopback port, and compared it with
`ideogram46_parity sample` from the in-tree build of the same commit (job
`ideogram46-serve-20261222T231928Z`, no other job on either lane;
`serving-G13.json`):

- Main request (case B prompt, 1024x1024, seed 42, 12 steps, seeded noise):
  HTTP 200, PNG bytes identical to the parity driver's (max abs diff 0). The
  repeated request returned identical bytes.
- Each bad request returned 400 and the next valid request (512x512, 2 steps)
  returned 200 with the same bytes as before:

| Request | Status | Message |
| --- | --- | --- |
| `negative_prompt` | 400 | model ideogram-4.6-dev does not support negative_prompt or guidance_scale |
| `guidance_scale: 4` | 400 | the same |
| `size: 1000x1000` | 400 | image size must be multiples of 32, at most 4096 per side and 4.5 megapixels (Gufo's host) |
| `/v1/images/edits` with a reference | 400 | model ideogram-4.6-dev does not support image edits |
| prompt of 2,109 tokens | 400 | prompt is 2109 tokens with the template; at most 2048 are supported |
| `size: 2048x256` | 400 | aspect ratio of 2048x256 exceeds the model's 6:1 limit |
| `steps: 1` | 400 | invalid steps |
| `image` (start image) | 400 | image-to-image and inpainting are not supported |
| `background: transparent` | 400 | model ideogram-4.6-dev does not support transparent backgrounds; use background auto or opaque |

- The server became ready in 0.36 s (components load on the first request),
  returned 18 images and 9 rejections, stopped on SIGTERM with exit status 0,
  and logged the timings of every image.
- A second run (`ideogram46-serve-generic-20261222T233101Z`,
  `serving-G13-generic.json`) started the server with
  `--ideogram46-attention generic` and the driver with `--attention generic`:
  the main request was again byte-identical to the driver's, all nine bad
  requests returned 400 with a 200 after each, and the server's denoise times
  (64.9 s first, 61.0 s second request) show that the option reached the
  runner. The same run checked the defaults: a request without `size` returns
  1024x1024, and a request without `steps` returns the same bytes as
  `steps: 12`. Peak GTT during the job: 37,225,590,784
  bytes (34.67 GiB); server RSS 0.70 GiB.
- A third run on the tree with edits merged (commit `7a1a17a`,
  `ideogram46-merged-check-20261222T235002Z`, `serving-G13-edits.json`,
  fused default) repeated the check: byte-identical to the driver, repeat
  identical, defaults as above, and all nine bad requests 400 with a 200
  after each. With edits served, the "/v1/images/edits" row of the table
  above no longer applies; in its place an edit whose 2560x2560 reference is
  outside the 0.1.0 envelope returned 400 ("reference image 0 is 2560x2560
  after snapping to multiples of 32; ideogram46 0.1.0 accepts references up
  to 2048 pixels per side and 2048x2048 pixels in total: resize it first").

## Install from the published commit

The release's code commit (`988fb7950788330e7185120fa648b437bb0ca697`, the
benchmarked commit; the release commit adds only Markdown and benchmark
files) was installed twice with Gufo 0.44.0 (`6162ae2`, extension API
0.3.122):

- By URL into an empty extension store:
  `gufo extension install https://github.com/mecattaf/ideogram46-gufo-extension@988fb7950788330e7185120fa648b437bb0ca697`
  exited 0; `gufo extension list` shows `ideogram46 0.1.0 [installed, ready]`
  and `gufo diagnose --section extensions` shows the provider available. The
  installed tree digest is
  `sha256:1ac849fab6a96cc1ea15cb217b06792714f42f057fa255bbd76061ac8a1b0747`.
  One GPU job (`ideogram46-url-smoke-20261223T000340Z`, no other job on
  either lane) then ran the G13 check against `gufo serve image` from that
  store: the 1024x1024 case-B image was byte-identical to the parity
  driver's (max abs diff 0), the repeat identical, all nine bad requests
  400 with a 200 after each, and the server exited 0 (first request 40.9 s,
  second 33.8 s; peak GTT 34.65 GiB).
- From a clean clone of the same commit with no network (`unshare -rn` in
  front of `gufo`, a network namespace with no interface up) into another
  empty store: exited 0, `[installed, ready]`, provider available, the same
  digest, and the clone had no new or ignored files afterwards. The install
  downloads nothing.

0.1.1's code commit (`2c1d11a03e105e7f08a5445df200d4912793c3e3`) was
installed the same two ways: by URL into an empty store (`ideogram46 0.1.1
[installed, ready]`, provider available, extension API 0.3.122) and from a
clean clone with no network. Both stores record the tree digest
`sha256:27f78a7bb28a0a10b4afb055e46516687e9efa63ccd8b7a3370ea48cd72ffa1f`,
and the clone had no new or ignored files afterwards. The G13 check and the
benchmarks of 0.1.1 ran from the URL-installed store.

## Edits (G12)

G12 compares one edit (case D) with the official pipeline's edit of the same
reference image, with the same instruction caption and the reference's noise
replayed. Two runs, each on its first or second GPU attempt and with no other
job on either lane:

| Run | Attention | `ref.latent_mean` rel L2 (<= 0.02) | `ref.positions` mismatches (0) | final latent cosine (>= 0.99) | image PSNR (>= 26 dB) | Result | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| edits branch, commit `cae83b4` (`ideogram46-edit-parity-20261222T232336Z`) | generic | 0.005638 | 0 of 3,072 | 0.996990 (rel L2 0.0776) | 31.945 dB | pass | `parity-G12.json` |
| merged tree, commit `7a1a17a` (`ideogram46-merged-check-20261222T235002Z`) | fused (default) | 0.005638 | 0 of 3,072 | 0.999945 (rel L2 0.0105) | 53.38 dB | pass | `parity-G12-fused.json` |

The first attempt on the edits branch also passed (0.005649 / 0 / 0.996891 /
31.78 dB) but showed 7,350 reference pixels (all of value 127) one BF16 ulp
off: torch on the GPU divides by a CPU scalar as a multiplication by its
float32 reciprocal. After that fix the reference pixels are bit-identical to
the reference's (`ref.pixels`, both runs above).

Matched-input checks on D (informative; `edit-matched-D.json` generic,
`edit-matched-D-fused.json` fused): token ids, reference positions, the
indicator and segment arrays of all 5,290 rows exact; `ref.tokens` rel L2
0.0058; text features 0.0070; `dit.cond` 0.0087; first-step velocity 0.0123
(generic) and 0.0118 (fused). The text encoder's 13 taps on D pass G5's
thresholds (tap 12 cosine 0.99984); its matched layers were not dumped for D.
Why the two runs' final latents differ this much (0.0776 against 0.0105) was
not investigated: both pass, and the per-step velocity errors are alike, so
it is the same trajectory sensitivity as in G10. Agent read: the fused image
and the reference show the same fox, pose and framing on fallen autumn
leaves with birch trunks behind and the sunrise light kept, and are hard to
tell apart side by side; the edits package read the generic image against
the reference the same way.

Through the serve path (`tools/edit_check.py`, the module installed from the
merged tree, `edit-serve-fused.json`; the edits branch's run is
`edit-serve.json`): `POST /v1/images/edits` with the reference PNG returned
200 and a PNG byte-identical to the parity driver's (max abs diff 0; with a
numeric seed the serve path's noise equals the reference's CPU-generator
draw); size 1000x1000 returned 400 and the next edit 200; the server stopped
with exit status 0. First edit 54.3 s (prompt 4.35 s with the VAE encoder's
upload, denoise 49.1 s, VAE 0.86 s), later edits 47.0 s; peak GTT
37,298,991,104 bytes (34.74 GiB), server RSS 0.76 GiB.

Not compared with a reference: several references, other reference or
output sizes, JPEG and WebP uploads. A two-reference smoke run (1024x1024
and a 700x500 poster resized to 672x480, 1024x768 output, through the parity
driver; `edit-smoke-2ref.json`) finished in 80.0 s cold with the expected
reference positions, and an agent read the image as the fox on a bench with
the poster's text legible behind it.

## Task quality

Six typography-heavy JSON captions of our own
(`tests/fixtures/task-quality.json`; all six pass the official
`CaptionVerifier`), rendered through the serve path with the fused default,
12 steps. An agent read every image; `task-quality.json` has the readings and
PNG hashes.

| Caption | Size | Requested strings | Read |
| --- | --- | --- | --- |
| bakery-chalkboard | 1024x1024 | MORNING BAKERY, SOURDOUGH, RYE LOAF, CROISSANTS | all 4 correct |
| book-cover | 768x1344 | THE QUIET HARBOR, A NOVEL, Second Edition | all 3 correct |
| street-sign | 1024x1024 | MAPLE AVENUE, ONE WAY | both correct |
| honey-label | 1024x1024 | Wildflower Honey, RAW & UNFILTERED, NET WT 12 OZ | all 3 correct (script and mixed case kept) |
| concert-poster | 768x1344 | NIGHT SKY ORCHESTRA, LIVE AT THE OBSERVATORY, OCTOBER 3 | all 3 correct |
| lemonade-banner | 1344x768 | FRESH LEMONADE, ICE COLD, OPEN TODAY | all 3 correct |

19 of 19 strings are rendered correctly in 6 of 6 images. Non-text details
were not scored; one visible miss is two glasses instead of three on the
lemonade stand. A comparison with other image models was not run.

## The reference's own spread

The official pipeline in BF16 on the GPU against the same official modules in
FP32 on the CPU, from the same inputs (`tools/reference/spread.py`). These are
the reference's own numerical limits; several frozen thresholds are tighter
than them.

| Gate | Case | Stage | Reference spread | Frozen threshold |
| --- | --- | --- | --- | --- |
| G5 | B | taps 0-1 / 2-11 / 12 (rel L2) | 3.6e-3, 3.9e-3 / 0.0248-0.0280 / **0.0384** | <= 0.03 |
| G5 | B | tap 12 cosine | 0.999605 | >= 0.9995 |
| G5 | B | matched layers 0 / 17 / 35 | 3.6e-3 / 2.3e-4 / 4.4e-3 | <= 0.01 |
| G5 | B | `dit.cond` | 1.78e-3 | <= 0.03 |
| G5 | C | taps 9 / 10 / 11 / 12 (rel L2) | **0.0312 / 0.0324 / 0.0317 / 0.0450** | <= 0.03 |
| G5 | C | tap 12 cosine | **0.998987** | >= 0.9995 |
| G5 | C | matched layers 0 / 17 / 35 | 3.9e-3 / 7.1e-4 / 4.95e-3 | <= 0.01 |
| G5 | C | `dit.cond` | 1.75e-3 | <= 0.03 |
| G7 | A | blocks 0 / 16 / 33, block 16 last step (all tokens) | 2.21e-3 / 2.27e-3 / 3.27e-3 / 2.35e-3 | <= 0.01 |
| G8 | A | velocity first / last step | 0.0152 (cos 0.999884) / 0.0104 (0.999949) | <= 0.03, >= 0.9995 |
| G9 | A | decode of the final latent | 55.39 dB, mean abs 0.188 | >= 40 dB, <= 1.0 |
| G10 | B | final latent | **0.2099 (cos 0.977984)** | <= 0.10, >= 0.995 |
| G10 | C | final latent | **0.2483 (cos 0.969166)** | <= 0.10, >= 0.995 |
| G11 | B | image | 30.10 dB | >= 28 dB |
| G11 | C | image | **25.80 dB** | >= 28 dB |

Bold: the reference's own spread misses the frozen threshold. Artifacts:
`spread-G5.json`, `spread-G5-C.json`, `spread-G7.json`, `spread-G8.json`,
`spread-G9.json`, `spread-G10.json`, `spread-G10-C.json`, `spread-G11.json`,
`spread-G11-C.json`, `spread-trajectory-B.json`.

Why the free-running stages drift: per-step errors are small (G8 on A: 0.96%
and 0.71% against the BF16 reference, while the reference's own FP32 spread
for the same steps is 1.52% and 1.04%), but the 12-step trajectory amplifies
them from the middle of the schedule on. Our B trajectory against the BF16
reference: z.09 1.4e-3, z.07 0.011, z.05 0.039, z.04 0.063, z.03 0.093,
z.01 0.135, z.00 0.139. The reference against its own FP32 run: 4.7e-3,
0.022, 0.063, 0.098, 0.143, 0.204, 0.210. The text encoder's tap 12 drift on C
sits in a few digit and capital-letter rows of the JSON caption whose row
cosine falls to 0.64-0.75 after layer 15, while every matched single layer
stays below 2.3e-3 (the encoder package's row analysis); the reference's own
FP32 run differs from its BF16 run at tap 12 by a similar amount (0.0450).

## Memory and time

With the fused default (`attention-ab.json`, `serving-G13.json`; no other job
on either lane):

| Path | Size | Prompt (ms) | Denoise, 12 steps (ms) | VAE (ms) | Total (ms) |
| --- | --- | --- | --- | --- | --- |
| parity driver, first request (cases A / B, one process each) | 1024x1024 | 3,401 / 3,195 | 40,674 / 36,535 | 1,166 / 1,191 | 45,267 / 40,945 |
| parity driver, first request, case C | 1664x928 | 4,012 | 74,762 | 1,918 | 80,729 |
| parity driver, warm (median of three) | 1024x1024 | 70 | 32,710 | 857 | 33,655 |
| serve path, first request | 1024x1024 | 3,159 | 37,498 | 1,715 | 42,420 |
| serve path, second request | 1024x1024 | 118 | 34,314 | 859 | 35,332 |
| serve path, task-quality captions (six) | 1024x1024, 768x1344, 1344x768 | 169 to 224 | 35,763 to 37,302 | 847 to 910 | 36,826 to 38,414 |
| serve path, 2 steps | 512x512 | 70 | 1,237 to 1,244 | 156 to 161 | 1,477 to 1,489 |

Peak GTT with fused: 38,340,681,728 bytes (35.71 GiB) during case C at
1664x928; with generic it was 38,341,099,520 bytes, so the attention path
does not set the peak.

The generic-path numbers of the ladder follow.

Measured in the end-to-end GPU job (one process per case, generic attention,
weights read from the page cache of a local NVMe copy; no other job on the
GPU or CPU lanes). The second-request row comes from the integration smoke
job (`ideogram46-integrate-smoke-20261222T221423Z`, same tree, same
conditions):

| Case | Size | Prompt (ms) | Denoise, 12 steps (ms) | VAE (ms) | Total (ms) |
| --- | --- | --- | --- | --- | --- |
| A | 1024x1024 | 3,399 | 73,182 | 1,173 | 77,782 |
| B | 1024x1024 | 3,197 | 64,242 | 1,155 | 68,618 |
| B, second request in the same process | 1024x1024 | 70 | 60,232 | 854 | 61,182 |
| C | 1664x928 | 3,986 | 160,351 | 1,885 | 166,260 |

The first request of a process includes the weight upload (prompt time is
mostly the text encoder's upload; the DiT's upload is in the first denoise
time). Resident weights after the first request: 33,799,374,662 bytes
(31.48 GiB: text tower 14.10 GiB, DiT, VAE decoder).

Peak memory: GTT 38,341,099,520 bytes (35.71 GiB, during case C at 1664x928;
37,055,545,344 bytes at 1024x1024), process RSS 0.72 GiB, VRAM carve-out
0.15 GB. The activation pool is returned after the DiT loop and after every
request, so the peak is the larger stage, not their sum.

Top of the request envelope: one 2048x2048 request (case B's prompt, seed
42, 2 steps; the per-step peak does not depend on the step count) peaked at
GTT 45,062,471,680 bytes (41.97 GiB) with process RSS 0.73 GiB, in the VAE
decode (the denoise steps held 35.64 GiB). Denoise took 55.9 s per step on the generic path and the decode 8.2 s.
The 2-step image is a recognisable but blurred fox, as expected after 2 steps
of a 12-step schedule; image quality at 2048x2048 with 12 steps was not
checked.

So a host needs about 37 GiB of GPU-visible memory for requests up to
1664x928 and about 43 GiB for 2048x2048, plus whatever else shares the GPU.

## Magic prompt

`ideogram46_parity magic-prompt` against the official `Qwen3VlLoraMagicPrompt`
(`ideogram-oss/ideogram4.6` at `8d4685de`, BF16, torch 2.16.0+rocm10.1,
transformers 5.23.0, peft) on the same gfx1151, both greedy. One prompt at 1:1
and one edit of an 800x600 picture:

| Check | Generation | Edit, one reference |
| --- | --- | --- |
| Prompt tokens of the first call | 280, identical | 770, identical |
| Generated tokens before the first difference | 126 | 71 |
| Official top-2 logit gap at that token | 0.0000 (a tie) | 0.0000 (a tie) |
| First logits, relative L2 | 0.036 | 0.030 |
| Prefill layers 0, 17 and 35, relative L2 | 0.002, 0.023, 0.027 | text rows 0.002, 0.008, 0.028 |

The official code rounds its logits to BF16, which makes ties; it takes one
of the two tokens and the extension, which keeps FP32 logits, the other. From
there the texts differ in wording. No later token was compared. The served
requests sample with the official settings, and torch's random numbers are
not reproduced, so their captions are not those of the official code.

The vision tower on the same picture (800x608 after the processor), relative
L2 from the official tower in FP32:

| Output | Official BF16 | Extension |
| --- | ---: | ---: |
| Deepstack 1 | 0.021 | 0.022 |
| Deepstack 2 | 0.050 | 0.054 |
| Deepstack 3 | 0.081 | 0.090 |
| Embeddings | 0.217 | 0.209 |

Through `gufo serve image` with Gufo 0.46.0:

- Without the option, six requests (four generations at 512x512, 1024x1024
  and 1664x928, two edits with one and two references) gave files
  byte-identical to 0.1.2's.
- With the option, a JSON caption and an edit with a JSON caption gave those
  same files, also right after expanded requests. A plain prompt with the same
  seed gave the same file three times, another seed another picture.
- Expanded: generations at 1024x1024 and 928x1664 and edits with one and two
  references. The pictures were looked at: each shows what was asked for, and
  the poster's title is spelled correctly.
- A client that disconnected 2 s and 8 s into the expansion got its request
  cancelled within 0.1 s (status 499 in the log), and the next request gave
  the expected file.

## Not run

- Magic prompt: more than two references, references above 1024 pixels
  against the official code (it adds a JPEG step there), and prompts near the
  token limits.
- G5 and G9 with fused attention: they do not use the DiT's attention (the
  text encoder has its own causal kernel), so the ladder's numbers stand.
- Edits other than case D against a reference capture; edits at the edge of
  the reference envelope (memory and time there are estimated from the
  2048x2048 generation, not measured).
- The serve path was compared with the parity driver at 1024x1024 only. The
  task-quality captions were served at 1024x1024, 768x1344 and 1344x768, and
  the benchmarks at 512x512, 1024x1024, 1344x1344, 1664x928 and 928x1664,
  without a driver image to compare with. Concurrent requests through HTTP
  were not run.
- End-to-end sizes other than 1024x1024 and 1664x928 with 12 steps
  (2048x2048 ran with 2 steps, for memory only); steps other than 12 against
  the reference.
- G5 to G11 on any device other than gfx1151.
