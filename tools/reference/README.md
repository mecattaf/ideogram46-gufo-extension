# Reference capture tools

These scripts run the official Ideogram 4.6 reference code
(`ideogram-oss/ideogram4.6` at `8d4685de27e2ba222dee8c757842c923f4cbb67d`,
Apache-2.0, checked out separately and never copied into this repository) to
produce the stage dumps the parity gates compare against. They need Python
with torch, transformers 5.23, safetensors, numpy, Pillow and einops, plus a
local snapshot of `ideogram-ai/Ideogram-4.6-dev`. Nothing here is part of the
extension build or of the shipped module.

| File | Purpose |
| --- | --- |
| `official_import.py` | Imports the official submodules without `ideogram4/__init__.py` (no LoRA magic prompt, no network clients); stubs `bitsandbytes` and `cv2`; forces `trust_remote_code=False` and offline loading. |
| `smoke.py` | Device sanity without weights: BF16 SDPA at head_dim 256, VAE attention/conv/GroupNorm, randn; `--vae-attn-probe` checks the 512-wide VAE attention per SDPA backend; `--path-probe` runs the official MRoPE, one DiT block and the VAE decoder with random weights against FP32 on the CPU. |
| `latent_norm_check.py` | Cross-checks `vae/bn.running_mean` and `sqrt(bn.running_var + 1e-4)` against the official latent constants. |
| `dumpio.py` | Writer and reader of the stage-dump format (`docs/MODEL-CONTRACTS.md`). |
| `capture.py` | The official pipeline in BF16 on the GPU with forward hooks; writes one dump directory per case of `tests/fixtures/prompts.json`. |
| `spread.py` | The reference's own BF16-GPU versus FP32-CPU spread (parts `text`, `blocks`, `step`, `vae`) for the restating rule of `tests/gates.json`. |

`tools/compare_stages.py` (one level up) compares an extension dump directory
with a reference one using the thresholds in `tests/gates.json` and writes
`docs/artifacts/parity-<gate>.json`.

Capture conventions (also written into every `manifest.json`): noise from
`torch.Generator("cpu").manual_seed(seed)`, saved as `sample.noise`; the VAE
encoder and decoder run on the math SDPA path (the fused SDPA kernels of the
ROCm build used fail for the VAE's single 512-wide head); `snapback=False`;
encoder dumps keep the text rows only, DiT block dumps keep every row.

Extra dump names beyond the frozen ones: `enc.layer{00,17,35}.out`,
`dit.t_emb.last`, `dit.adaln.last`, `sample.ts` (float64 `(t, s)` per step in
loop order), `seq.token_ids`, `seq.position_ids`, `seq.text_position_ids`,
`seq.segment_ids`, `seq.indicator`.

Usage of the comparison (any Python with numpy; Pillow optional):

```
python3 tools/compare_stages.py --gate G5 --ref-root <reference dumps> --ext-root <extension dumps>   # cases A, B, C
python3 tools/compare_stages.py --gate G7 --ref <reference dumps>/A --ext <extension dumps>/A --case A \
    --spread docs/artifacts/spread-G7.json --commit <sha> --kit-out <kit output dir>
python3 tools/compare_stages.py --self-test
```

The extension writes the same dump names into its own directory (the parity
driver's `--out`); for matched-input checks it reads the reference inputs
(`enc.layerNN.in`, `dit.blockNN.in`, `dit.adaln`, `dit.rope.*`, `sample.z.*`,
`sample.ts`) and writes the outputs under the reference names.

## Reference behaviour the extension has to match (read from the official code)

Evidence label: written (read from `modeling_ideogram4_6.py` and
`pipeline_ideogram4_6.py` at 8d4685de), confirmed by the dumps where noted.

- The transformer casts its inputs to the weight dtype at entry: `x`, `t`,
  `llm_features` and `ref_latents` become BF16. So the timestep is rounded to
  BF16 before the sinusoidal embedding (`1e4 * t` is then computed in FP32 from
  the BF16 value), and `llm_cond_norm` runs on BF16 features.
- The MRoPE tables are computed in FP32 (the pipeline restores the FP32
  `inv_freq` after the BF16 cast; image positions start at 65536) and then cast
  to BF16 (`cos.to(h.dtype)`) before the blocks; the rotation of q and k runs in
  BF16. `dit.rope.cos/sin` in the dumps are the FP32 tables before that cast.
- The text encoder runs over the whole packed sequence: image (and reference)
  slots carry token id 0, text position 0 and attention-mask 0. Text rows come
  first and the mask is causal, so the text rows equal a text-only run up to
  kernel rounding; the dumps keep the text rows only.
- The velocity is returned in FP32 from the BF16 final linear; the Euler update
  `z = z + v * (s - t)` runs in FP32 with `t`, `s` the FP32 schedule values of
  `sample.ts`. The first step in loop order goes from t = 1.234e-4 (noise) to
  s = 8.94e-3 at 1024x1024.
- Decode: `z * scale + shift` in FP32 with the official constants (equal to
  `bn.*`, see `docs/artifacts/latent-norm-check.json`), unpack, cast to BF16,
  decoder, then `clamp(-1, 1)` and `round((x + 1) * 127.5)` in FP32.
- Edits: the reference image goes to the VAE encoder as BF16 `p / 127.5 - 1`;
  the mean half of the moments is normalised in FP32 and packed 4x4 to 512
  channels; the text template drops the assistant tag (170 tokens for case D).
