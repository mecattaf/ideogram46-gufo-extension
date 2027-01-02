# ideogram46: Ideogram 4.6 dev for Gufo

> **Status: 0.1.2, text-to-image and edits.** Serves
> [`ideogram-ai/Ideogram-4.6-dev`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
> (official BF16 safetensors, revision `3293483fef40536b15b2edbb9696ecb870432493`)
> through `gufo serve image` on AMD Strix Halo (gfx1151) with HIP. Built and
> tested with Gufo 0.44.0 (`6162ae2b`), extension API 0.3.122. Every gate
> against the official pipeline, with its number, is in
> [docs/QUALITY.md](docs/QUALITY.md).

## What it does

- Text-to-image from a plain prompt or a JSON caption (the format the model
  was trained on), 12 steps by default.
- Edits (`/v1/images/edits`): one to ten reference images with an instruction
  caption; the references are encoded by the model's VAE and placed in the
  sequence before the output image, as the official pipeline does.
- Runs the whole model natively on the GPU, in BF16 with FP32 accumulation:
  the Qwen3-VL language model as text encoder (36 layers, 13 hidden-state
  taps), the 34-block DiT with a fused head_dim-256 flash attention kernel,
  the Euler sampler with the model's 12-step schedule, and the VAE decoder
  (and encoder, for references).
  No Python, no conversion: the published safetensors are read as they are.
- Optionally rewrites plain prompts into JSON captions with the model's own
  magic prompt LoRA ([`--ideogram46-magic-prompt`](#magic-prompt---ideogram46-magic-prompt)).
- Not available: negative prompts and guidance (the model is
  guidance-distilled), LoRA adapters of your own, image-to-image with a start
  image and strength, masks and transparent backgrounds. Requests that ask for
  them get HTTP 400.

## Requirements

- Gufo 0.46.0 (extension API 0.3.154) or any later 0.3 revision; 0.2.0 was
  built, tested and measured with 0.46.0. Gufo 0.44 and 0.45 cannot read the
  optional part of the model recipe: use 0.1.2 there. The extension uses two
  experimental SDK headers, which Gufo may change without notice
  (`experimental/weight_upload.hpp` for staged weight upload and
  `experimental/state_memory.hpp` for the free-memory query); a release
  follows only if such a change breaks the build.
- Linux on AMD gfx1151 (Radeon 8060S, Strix Halo) with ROCm HIP. The kernels
  also compile for gfx1150, which has not been run.
- GPU-visible memory: about 37 GiB for requests up to 1664x928 and 43 GiB at
  2048x2048 (measured peaks; see [Memory and speed](#memory-and-speed)).
  Disk: 35 GB for the weights.

## Install

```sh
gufo extension install https://github.com/mecattaf/ideogram46-gufo-extension@v0.1.2
gufo diagnose --section extensions   # provider ideogram46: available
```

The install builds the module from this repository's source with the Gufo
SDK.

## Weights and licence

The weights are gated on Hugging Face and are not part of this repository.
Accept the licence on the
[model page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) with your
own account, then fetch revision `3293483fef40536b15b2edbb9696ecb870432493`:

```sh
# Through Gufo, with the files and SHA-256 values of models.lock.json
# (needs your Hugging Face token; see the note below):
gufo model install ideogram-4.6-dev

# Or with any Hugging Face client; the extension reads model_index.json,
# tokenizer/, text_encoder/, transformer/ and vae/ (about 35 GB), opens
# nothing under scheduler/ or assets/, and reads magic_prompt_lora/ only with
# --ideogram46-magic-prompt:
hf download ideogram-ai/Ideogram-4.6-dev \
  --revision 3293483fef40536b15b2edbb9696ecb870432493 --local-dir ./Ideogram-4.6-dev
```

`models.lock.json` was written from a local copy of that revision (sizes and
SHA-256 of all 18 files; the large files match Hugging Face's LFS hashes).
`gufo model install` was run, with and without `--component magic-prompt`,
against a local server with those files, not against the gated repository.

The weights are under the **Ideogram 4.6 Non-Commercial licence**
(`ideogram-4-6-non-commercial`): non-commercial use, or commercial use while
your annual revenue (with your affiliates) is below US$1M. Offering the model
to others as a hosted service (an API, endpoint or similar) for commercial
use is not covered and needs a separate agreement with Ideogram;
`gufo serve image` is an HTTP API, so serving it to third parties
commercially falls under that limit. This is a summary, not legal advice:
read the agreement on the model page.

## Serve

```sh
gufo serve image --model ./Ideogram-4.6-dev --served-model-name ideogram-4.6-dev --port 8080
curl -s http://127.0.0.1:8080/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model": "ideogram-4.6-dev", "prompt": "A red fox sitting in fresh snow at sunrise, soft golden light",
       "size": "1024x1024", "seed": 42}' | jq -r '.data[0].b64_json' | base64 -d > fox.png
```

An edit sends the reference images as multipart `image[]` fields with an
instruction caption (below) as the prompt:

```sh
curl -s http://127.0.0.1:8080/v1/images/edits -F model=ideogram-4.6-dev \
  -F 'image[]=@fox.png' -F size=1024x1024 -F seed=11 -F "prompt=$(cat edit.json)" \
  | jq -r '.data[0].b64_json' | base64 -d > fox-autumn.png
```

After `gufo model install`, Gufo documents `--model ideogram-4.6-dev` for the
installed copy (not run here). The components load on the first request (about 8 s from the page cache, longer from a cold
disk) and stay resident.

## Prompts and the JSON caption format

Prompts are passed to the model verbatim, inside the model's chat template.
Plain text works. The model was trained on structured JSON captions and
renders text and layout best from them. Ideogram's
[prompting guide](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/docs/prompting.md)
describes the schema; in short:

- `high_level_description`: one or two sentences about the whole image.
- `style_description` (optional): `aesthetics`, `lighting`, then either
  `photo` (with `medium: "photograph"`) or `medium` and `art_style`, then an
  optional `color_palette` of uppercase `#RRGGBB` values. The key order
  matters.
- `compositional_deconstruction`: `background`, then `elements`, each with
  `type` (`"obj"` or `"text"`), optional `bbox` as `[y_min, x_min, y_max,
  x_max]` on a 0-1000 grid, `text` (for text elements: the literal string to
  render), `desc` and an optional `color_palette`.

Serialize the caption compactly (`separators=(",", ":")`,
`ensure_ascii=False` in Python) and send it as the `prompt` string. An
example (from `tests/fixtures/task-quality.json`):

```json
{"high_level_description":"A product photograph of a glass jar of honey with a paper label, standing on a light wooden table.",
 "style_description":{"aesthetics":"warm, natural, artisanal, clean","lighting":"soft window light from the left, gentle highlights on the glass",
  "photo":"85mm lens, f/4, shallow depth of field","medium":"photograph","color_palette":["#E0A526","#FFF8E7","#5A3E1B","#C9B79C"]},
 "compositional_deconstruction":{"background":"A light oak table top and a softly blurred kitchen background in cream tones.",
  "elements":[
   {"type":"obj","bbox":[150,270,900,730],"desc":"A round glass jar full of golden honey with a gold metal lid.","color_palette":["#E0A526","#C9A227"]},
   {"type":"text","bbox":[430,320,520,680],"text":"Wildflower Honey","desc":"The product name in brown script lettering on a cream paper label around the jar.","color_palette":["#5A3E1B"]},
   {"type":"text","bbox":[540,340,590,660],"text":"RAW & UNFILTERED","desc":"A small line of brown sans-serif capitals below the product name.","color_palette":["#5A3E1B"]}]}}
```

For edits the caption is an `instruction_caption` with five fields in this
order: `high_level_instruction`, `content_change_instructions`,
`content_that_stay_the_same`, `style_change_instructions` and
`style_that_stay_the_same`; the references are called "image 1", "image 2",
and so on, in upload order (see the prompting guide's section on reference
images; `tests/fixtures/prompts.json` case D is an example).

The extension does not check the caption against the schema (the official
pipeline's `CaptionVerifier` does).

### Magic prompt (`--ideogram46-magic-prompt`)

With this option the server rewrites plain prompts into JSON captions before
the image is made, with the magic prompt LoRA that Ideogram ships next to the
model. It is off by default. A prompt whose first character (after white
space) is `{` counts as a caption and is used as it is.

The option needs five more files (2.9 GB), which Gufo installs as an optional
part of the model:

```sh
gufo model install ideogram-4.6-dev --component magic-prompt
gufo serve image --model ideogram-4.6-dev --ideogram46-magic-prompt
```

With `hf download` they are `adapter_config.json`, `adapter_model.safetensors`,
`generation_config.json`, `lm_head.safetensors` and `system_prompts.json` in
`magic_prompt_lora/`, inside the model directory. If one is missing or does not
fit, the server stops at the start and says why.

- **Generations** take two calls of the text encoder, as Ideogram's code does:
  a short brief, then the caption. Bounding boxes and the aspect ratio are
  dropped from the caption, also as in Ideogram's code.
- **Edits** take one call, which also sees the reference images through the
  vision tower (at most 1024 pixels on the longest side).
- The request's `seed` also seeds the text, so a repeated request gives the
  same caption and the same image. Another seed gives another caption.
- The text encoder's weights are not changed: the LoRA is added to the output
  of each layer. Requests with a JSON caption give the same images as without
  the option.
- If the model's answer is not usable (no valid JSON, no end within 4,096
  tokens, or a caption over 2,048 tokens), the request fails with an error. It
  is never made from the plain prompt instead. Try another seed.
- An edit prompt must not contain the text `<|image_pad|>` or
  `<|video_pad|>` (HTTP 400).

One difference from Ideogram's code: it stores a reference larger than 1024
pixels as JPEG once before the model reads it, and this extension does not.

Measured on a Radeon 8060S at 12 steps, later requests of a process: the
expansion takes 85 to 103 s for a generation (two answers, about 90 ms per
token), 29 s for an edit with one reference and 37 s with two. A generation
at 1024x1024 then takes about 125 s in all and an edit about 75 s. The LoRA
adds 2.6 GiB of resident weights, and 1.4 GiB more from the first edit on.
Peak GPU-visible memory was 38.3 GiB for generations up to 928x1664 and
41.9 GiB for an edit with two references. [docs/QUALITY.md](docs/QUALITY.md#magic-prompt)
has the comparison with Ideogram's code.

The feature was written by [starnix74](https://github.com/starnix74).

## Request settings

| Field | Behaviour |
| --- | --- |
| `prompt` | Plain text or a JSON caption; at most 2,048 tokens with the chat template, else 400. |
| `size` | `WxH`, each side a multiple of 32 from 256 to 2048, aspect ratio at most 6:1. Omitted or `auto`: 1024x1024 (edits: about one megapixel at the last reference's aspect ratio, chosen by Gufo's host). |
| `steps` | 2 to 100; 12 when omitted (the model's 12-step schedule; the schedule is computed for any count). |
| `seed` | Noise is drawn with a port of torch's CPU generator (bit-equal to torch on x86-64). The official pipeline draws on the GPU by default, so its seeds do not give the same image here. |
| `n` | 1 to 10 images with consecutive seeds, one after another (Gufo's host). |
| `image[]` (edits only) | 1 to 10 PNG, JPEG or WebP reference images, converted to RGB. Each is scaled to sides that are multiples of 32 (Pillow-compatible bicubic, only when its size is not already a multiple of 32, as the official pipeline does). After that each must be 256 to 2048 per side, at most 2048x2048 pixels and at most 6:1, and the references and the output together at most 16,384 tokens (an output token covers 16x16 pixels, a reference token 32x32; a 2048x2048 output alone uses all of them, a 1024x1024 output leaves room for 12 megapixels of references), else 400. |
| `negative_prompt`, `guidance_scale` above 1, `image` or `strength` on `/v1/images/generations`, `mask`, `background: transparent`, LoRA | HTTP 400. |

The output is a PNG; the same request, seed and build give the same bytes.

## Options

| Option | Values |
| --- | --- |
| `--ideogram46-magic-prompt` | Off by default. Rewrites plain prompts into JSON captions (above). |
| `--ideogram46-attention` | `auto` (default: the fused head_dim-256 kernel), `generic` (GEMM and softmax, slower) or `fused`. |

`generic` is kept as a fallback and for comparison; both paths meet the same
quality gates, with the same restatements
([docs/QUALITY.md](docs/QUALITY.md#attention-path)).

## Memory and speed

Measured on a Radeon 8060S (gfx1151, 128 GiB unified memory), weights on a
local NVMe disk, fused attention, 12 steps:

| Size | First request in a process | Later requests |
| --- | --- | --- |
| 1024x1024 | 41.0 s (prompt 3.2 s with the encoder upload, denoise 36.7 s with the DiT upload, VAE 1.2 s) | 33.6 s (prompt 0.07 s, denoise 32.7 s, VAE 0.86 s); 35.3 s through `gufo serve image` |
| 1664x928 | 80.7 s (prompt 4.0 s, denoise 74.8 s, VAE 1.9 s) | 57.8 s (prompt 0.12 s, denoise 56.0 s, VAE 1.6 s) |
| Edit, one 1024x1024 reference, 1024x1024 output | 54.3 s (prompt 4.4 s with the VAE encoder's upload, denoise 49.1 s, VAE 0.9 s) | 47.0 s (prompt 0.7 s, denoise 45.4 s, VAE 0.9 s) |

With `--ideogram46-attention generic` the denoise at 1024x1024 takes 60 to
67 s. Peak GPU-visible memory (GTT): 35.7 GiB at 1664x928, 34.5 to 34.7 GiB
at 1024x1024 and 42.0 GiB at 2048x2048 (in the VAE decode); the process itself
uses 0.7 GiB of RAM. Resident weights are 31.5 GiB (text encoder 14.1 GiB,
DiT, VAE decoder).

Gufo's model-bench (the edit row with `tools/edit_bench.py`, filed with
model-bench), through `gufo serve image` with the module installed from
this repository, median of three requests after a warm-up
([docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the tables, memory and
settings):

| Request | Total | Denoise |
| --- | ---: | ---: |
| Generation 512x512 | 8.47 s | 8.16 s |
| Generation 1024x1024 | 35.99 s | 34.94 s |
| Generation 1344x1344 | 72.50 s | 70.20 s |
| Generation 1664x928 | 58.68 s | 56.88 s |
| Generation 928x1664 | 66.21 s | 63.89 s |
| Edit, one 1024x1024 reference, 1024x1024 output | 48.13 s | 46.45 s |

Other jobs used the host's CPU during this run, and the 928x1664 row is
about 8 s slower for it (0.1.0 measured 57.94 s with the same arithmetic);
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the per-request times.

## Quality

The extension was compared stage by stage with the official pipeline
(`ideogram-oss/ideogram4.6` at `8d4685de`, BF16 on the same GPU, the same
noise replayed): tokenizer ids exact on 240 prompts, schedule and positions
bit-exact, one DiT block within 0.21%, one full step within 1.1%, VAE decode
above 58 dB, final images 33.9 to 40.3 dB at 1024x1024 with the same rendered
text, and an edit of a 1024x1024 reference at 53.4 dB from the official
pipeline's edit, with the reference's VAE latent within 0.6%. Three gates miss their fixed thresholds on some cases (the text
encoder's last tap on the 1,451-token caption, the final latent of the plain
prompt and of the long caption, and the long caption's image PSNR); on each,
the extension is closer to the official BF16 output than the official
pipeline's own FP32 run is, and [docs/QUALITY.md](docs/QUALITY.md) states
each one with both numbers. The served image is byte-identical to the parity
driver's, and six typography-heavy captions rendered all 19 requested strings
correctly.

## Limits

- No guidance, negative prompt, LoRA, start-image image-to-image, masks or
  transparency.
- Edits: the reference envelope is narrower than the model's (the model
  allows references up to 4096x4096 and 20,480 reference tokens; 0.1
  accepts what fits the measured memory of a 2048x2048 generation, above).
  The official pipeline's optional "snapback" post-process is not
  implemented. With `size` omitted or `auto`, Gufo's host picks about one
  megapixel at the aspect ratio of the last reference image; the official
  pipeline instead returns the first reference's own size when no size is
  given.
- Edit parity was checked on one case (one 1024x1024 reference, 1024x1024
  output); several references and other sizes ran without a reference
  capture to compare with.
- Without `--ideogram46-magic-prompt`, short prompts are used as they are.
  Ideogram recommends JSON captions.
- Sizes above 2048 per side, and sizes that are multiples of 16 but not 32
  (Gufo's size grid), are not available.
- Seeds do not reproduce the official pipeline's GPU-generator images.
- Only gfx1151 has been run. gfx1150, other GPUs and Windows have not.
- `gufo model install` has not been run against the gated repository itself.
- Image quality has been checked against the reference at 1024x1024 and
  1664x928 with 12 steps. The task-quality captions also ran at 768x1344 and
  1344x768 (text read, no reference); other sizes and step counts were run
  for memory and speed only.

## Moderation

This extension has no network access and no built-in content moderation.
The official inference code screens prompts, reference images and outputs
with a third-party moderation service, and Ideogram expects anyone serving
the model to use those filters or equivalent ones. Run `gufo serve image`
behind your own prompt and output moderation. The extension removes or
weakens no safeguard that is part of the model itself.

## Development

Tests and the parity driver are built in-tree against a Gufo checkout at the
pinned revision: `cmake -S <gufo> -B <build> -DGUFO_EXTENSION_DIRS=<this
directory>`, then `ctest -L cpu -R '^ideogram46\.'` (CPU tests; with
`GUFO_IDEOGRAM46_MODEL` set they also read the real weights). GPU cases carry
the `gpu` label. `ideogram46_parity --list` lists the parity commands
(`sample`, `encoder`, `dit`, `vae`, `attention`, ...).
[docs/MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md) describes the interfaces
and dump format, [docs/RELEASING.md](docs/RELEASING.md) the release steps,
`tools/serving_check.py` and `tools/edit_check.py` the serve-path checks,
and `tools/edit_bench.py` and `tools/evict_files.py` the benchmark helpers.

## Licence

The extension's source is `MIT AND Apache-2.0 AND Zlib`: its own code and the
donor extensions are MIT, the scheduler, position ids, packing and latent
handling are translated from the Apache-2.0 Ideogram 4.6 reference code, and
two functions of the noise generator are translated from the Zlib-licensed
avx_mathfun. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the
licence texts are [LICENSE](LICENSE) and the files under [LICENSES/](LICENSES),
all installed with the module. The model weights are under their own licence
(above).

Maintainer: mecattaf on GitHub. Issues and pull requests are welcome in this
repository.
