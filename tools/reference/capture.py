"""Reference stage-dump capture with the official Ideogram 4.6 pipeline.

Runs `Ideogram4_6Pipeline` (ideogram-oss/ideogram4.6 at 8d4685de, imported by
official_import without its package __init__) in BF16 on the GPU, offline,
on the cases of tests/fixtures/prompts.json, and writes the frozen stage dumps
of docs/MODEL-CONTRACTS.md (plus a few extras listed below) with forward hooks
and instance-method wrappers only. No official file is edited.

Differences from a plain `pipe(...)` call, all recorded in each manifest:
- Noise comes from `torch.Generator("cpu").manual_seed(seed)` (moved to the
  device) instead of the device generator, so it can be replayed; it is saved
  as sample.noise.
- The VAE encoder and decoder run with `sdpa_kernel([SDPBackend.MATH])`: on
  this ROCm build the fused SDPA kernels fail for the VAE's single 512-wide
  attention head (the DiT and text encoder keep the default dispatch).
- snapback=False (the edit post-process is not part of the model).

Row conventions: the official pipeline runs Qwen3-VL over the whole packed
sequence (image and reference slots as token 0, masked out); encoder dumps
keep the text rows only, `[1, n_text, ...]`. DiT dumps keep every row
`[1, L, ...]` with L = n_text + n_ref + n_img; dit.cond keeps the text rows;
dit.v.* and sample.z.* hold the image rows `[1, n_img, 128]`.

Extras beyond the frozen names: enc.layer{00,17,35}.out (G5 matched layers),
dit.t_emb.last, dit.adaln.last (block 16 at the last step), sample.ts
(float64 [steps, 2]: (t, s) per step in loop order, as the pipeline used them),
seq.token_ids, seq.position_ids, seq.text_position_ids, seq.segment_ids,
seq.indicator (int32, the packed-sequence inputs).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
import types

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dumpio import DumpWriter  # noqa: E402
from official_import import OFFICIAL_COMMIT, check_forbidden, load_official, official_commit  # noqa: E402

MODEL_REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
STANDARD_EXCLUDE = ("dit.block*", "dit.tokens0")
ENC_MATCHED_LAYERS = (0, 17, 35)
DIT_BLOCKS = (0, 16, 33)


def utc_now() -> str:
  return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def first(args, kwargs, name):
  if args:
    return args[0]
  return kwargs[name]


def out_tensor(output):
  return output[0] if isinstance(output, (tuple, list)) else output


class Capture:
  def __init__(self, pipe, off) -> None:
    self.pipe = pipe
    self.off = off
    self.w: DumpWriter | None = None
    self.case: dict = {}
    self.step = 0
    self.steps = 0
    self.n_text = 0
    self.cond_len = 0
    self.n_img = 0
    self.t_seen: list[float] = []
    self.handles = []
    self._install()

  # ---- hooks -------------------------------------------------------------------------------
  def _install(self) -> None:
    pipe = self.pipe
    lm = pipe.text_encoder.language_model
    taps = list(self.off.constants.QWEN3_VL_ACTIVATION_LAYERS)
    assert len(taps) == 13 and taps[-1] == 35, taps

    def text_rows(t):
      return t[:, : self.n_text]

    def embed_hook(_m, _a, out):
      if self.w is not None:
        self.w.f32("enc.embed", text_rows(out_tensor(out)))

    self.handles.append(lm.embed_tokens.register_forward_hook(embed_hook))

    def layer_hook(idx):
      def hook(_m, args, kwargs, out):
        if self.w is None:
          return
        if idx in ENC_MATCHED_LAYERS:
          self.w.f32(f"enc.layer{idx:02d}.in", text_rows(first(args, kwargs, "hidden_states")))
          self.w.f32(f"enc.layer{idx:02d}.out", text_rows(out_tensor(out)))
        if idx in taps:
          self.w.f32(f"enc.tap{taps.index(idx):02d}", text_rows(out_tensor(out)))
      return hook

    for idx in sorted(set(taps) | set(ENC_MATCHED_LAYERS)):
      self.handles.append(lm.layers[idx].register_forward_hook(layer_hook(idx), with_kwargs=True))

    dit = pipe.conditional_transformer

    def is_first():
      return self.step == 0

    def is_last():
      return self.step == self.steps - 1

    def dit_pre(_m, args, kwargs):
      if self.w is None:
        return
      x = kwargs["x"]
      z = x[:, self.cond_len:]
      self.w.f32(f"sample.z.{self.steps - self.step:02d}", z)
      self.t_seen.append(float(kwargs["t"].flatten()[0].item()))

    def dit_post(_m, args, kwargs, out):
      if self.w is None:
        return
      v = out[:, self.cond_len:]
      if is_first():
        self.w.f32("dit.v.first", v)
      if is_last():
        self.w.f32("dit.v.last", v)
      self.step += 1

    self.handles.append(dit.register_forward_pre_hook(dit_pre, with_kwargs=True))
    self.handles.append(dit.register_forward_hook(dit_post, with_kwargs=True))

    def t_emb_hook(_m, _a, out):
      if self.w is None:
        return
      if is_first():
        self.w.f32("dit.t_emb", out)
      if is_last():
        self.w.f32("dit.t_emb.last", out)

    def adaln_hook(_m, _a, out):
      if self.w is None:
        return
      # The model applies F.silu to this projection; the block input adaln_input is that.
      if is_first():
        self.w.f32("dit.adaln", F.silu(out))
      if is_last():
        self.w.f32("dit.adaln.last", F.silu(out))

    def cond_hook(_m, _a, out):
      if self.w is not None and is_first():
        self.w.f32("dit.cond", out[:, : self.n_text])

    def rope_hook(_m, _a, out):
      if self.w is not None and is_first():
        cos, sin = out
        self.w.f32("dit.rope.cos", cos)
        self.w.f32("dit.rope.sin", sin)

    self.handles.append(dit.t_embedding.register_forward_hook(t_emb_hook))
    self.handles.append(dit.adaln_proj.register_forward_hook(adaln_hook))
    self.handles.append(dit.llm_cond_proj.register_forward_hook(cond_hook))
    self.handles.append(dit.rotary_emb.register_forward_hook(rope_hook))

    def block_hook(idx):
      def hook(_m, args, kwargs, out):
        if self.w is None:
          return
        x_in = first(args, kwargs, "x")
        if is_first():
          self.w.f32(f"dit.block{idx:02d}.in", x_in)
          self.w.f32(f"dit.block{idx:02d}.out", out)
          if idx == 0:
            self.w.f32("dit.tokens0", x_in)
        if is_last() and idx == 16:
          self.w.f32("dit.block16.in.last", x_in)
          self.w.f32("dit.block16.out.last", out)
      return hook

    for idx in DIT_BLOCKS:
      self.handles.append(dit.layers[idx].register_forward_hook(block_hook(idx), with_kwargs=True))

    ae = pipe.autoencoder

    def dec_hook(_m, args, kwargs, out):
      if self.w is not None:
        self.w.f32("vae.z_in", first(args, kwargs, "z"))
        self.w.f32("vae.dec.out", out)

    def enc_hook(_m, args, kwargs, out):
      if self.w is not None:
        self.w.f32("ref.pixels", first(args, kwargs, "x"))
        ch = self.pipe._ae_channels
        self.w.f32("ref.latent_mean", out[:, :ch])

    self.handles.append(ae.decoder.register_forward_hook(dec_hook, with_kwargs=True))
    self.handles.append(ae.encoder.register_forward_hook(enc_hook, with_kwargs=True))

    # The VAE's single 512-wide attention head needs the math SDPA path on this ROCm build.
    from torch.nn.attention import SDPBackend, sdpa_kernel

    for mod in (ae.decoder, ae.encoder):
      orig = mod.forward

      def fwd(*a, _orig=orig, **k):
        with sdpa_kernel([SDPBackend.MATH]):
          return _orig(*a, **k)

      mod.forward = fwd

    # Instance-method wrappers (the methods themselves are unchanged).
    orig_build = pipe._build_inputs

    def build_inputs(*a, **k):
      inputs = orig_build(*a, **k)
      ind = inputs["indicator"][0]
      llm = self.off.constants.LLM_TOKEN_INDICATOR
      ref = self.off.constants.INPUT_IMAGE_LATENT_INDICATOR
      self.n_text = int((ind == llm).sum())
      self.cond_len = int(inputs["cond_len"])
      self.n_img = int(inputs["num_image_tokens"])
      text_idx = torch.nonzero(ind == llm).flatten()
      assert text_idx.numel() == self.n_text and int(text_idx[0]) == 0 and int(text_idx[-1]) == self.n_text - 1, \
        "capture expects batch 1 without padding: text rows first"
      if self.w is not None:
        w = self.w
        w.i32("tok.ids", inputs["token_ids"][:, : self.n_text])
        w.i32("seq.token_ids", inputs["token_ids"])
        w.i32("seq.position_ids", inputs["position_ids"])
        w.i32("seq.text_position_ids", inputs["text_position_ids"])
        w.i32("seq.segment_ids", inputs["segment_ids"])
        w.i32("seq.indicator", inputs["indicator"])
        n_ref = int((ind == ref).sum())
        if n_ref:
          w.i32("ref.positions", inputs["position_ids"][0][ind == ref])
          w.i32("edit.segment_ids", inputs["segment_ids"])
          w.i32("edit.indicator", inputs["indicator"])
        w.note("n_text", self.n_text)
        w.note("n_ref", n_ref)
        w.note("n_img", self.n_img)
        w.note("cond_len", self.cond_len)
        w.note("seq_len", int(inputs["indicator"].shape[1]))
        w.note("grid", [int(inputs["grid_h"]), int(inputs["grid_w"])])
      return inputs

    pipe._build_inputs = build_inputs

    orig_encode_text = pipe._encode_text

    def encode_text(*a, **k):
      feats = orig_encode_text(*a, **k)
      if self.w is not None:
        self.w.f32("enc.features", feats[:, : self.n_text])
      return feats

    pipe._encode_text = encode_text

    orig_ref = pipe._encode_reference_image

    def encode_reference_image(*a, **k):
      z, grid = orig_ref(*a, **k)
      if self.w is not None:
        self.w.f32("ref.tokens", z)
        self.w.note("ref_grid", [int(grid[0]), int(grid[1])])
      return z, grid

    pipe._encode_reference_image = encode_reference_image

    orig_decode = pipe._decode

    def decode(z, **k):
      if self.w is not None:
        self.w.f32("sample.z.00", z)
      return orig_decode(z, **k)

    pipe._decode = decode

  # ---- one case ----------------------------------------------------------------------------
  @contextlib.contextmanager
  def cpu_noise(self, seed: int, sink: list):
    """Replace the pipeline's device-generator randn by the CPU generator for one call."""
    orig = torch.randn

    def randn(*size, generator=None, device=None, dtype=None, **kw):
      if generator is not None and torch.device(generator.device).type != "cpu":
        g = torch.Generator("cpu")
        g.manual_seed(seed)
        if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
          size = tuple(size[0])
        t = orig(*size, generator=g, dtype=dtype or torch.float32, device="cpu", **kw)
        sink.append(t.clone())
        return t.to(device)
      return orig(*size, generator=generator, device=device, dtype=dtype, **kw)

    torch.randn = randn
    try:
      yield
    finally:
      torch.randn = orig

  def schedule_pairs(self, width: int, height: int, steps: int, preset) -> list[tuple[float, float]]:
    """(t, s) per step in loop order, evaluated exactly as the pipeline's __call__ does."""
    sch = self.off.scheduler
    schedule = sch.get_schedule_for_resolution((height, width), known_mean=preset.mu, std=preset.std, alpha=preset.alpha)
    iv = sch.make_step_intervals(steps).to(self.pipe.device)
    pairs = []
    for i in range(steps - 1, -1, -1):
      t_val = float(schedule(iv[i + 1].unsqueeze(0)).item())
      s_val = float(schedule(iv[i].unsqueeze(0)).item())
      pairs.append((t_val, s_val))
    return pairs

  def run_case(self, cid: str, case: dict, out_root: str, prompts_sha: str, code_commit: str) -> dict:
    from PIL import Image

    preset = self.off.sampler_configs.PRESETS_4_6["V4_6_TURBO_12"]
    steps = int(case["steps"])
    assert steps == preset.num_steps, "cases use the V4_6_TURBO_12 preset"
    final_dir = os.path.join(out_root, cid)
    part_dir = final_dir + ".partial"
    if os.path.exists(part_dir):
      shutil.move(part_dir, f"{part_dir}.stale-{utc_now()}")
    exclude = () if case.get("dumps") == "full" else STANDARD_EXCLUDE
    self.w = DumpWriter(part_dir, exclude=exclude)
    self.case = case
    self.step = 0
    self.steps = steps
    self.t_seen = []
    w = self.w
    width, height, seed = int(case["width"]), int(case["height"]), int(case["seed"])
    refs = []
    for ref in case.get("references", []):
      path = os.path.join(out_root, ref)
      refs.append(Image.open(path).convert("RGB"))
      w.note("reference_sha256", sha256_file(path))
    pairs = self.schedule_pairs(width, height, steps, preset)
    noise: list = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with self.cpu_noise(seed, noise):
      images = self.pipe(
        case["prompt"],
        reference_images=[refs] if refs else None,
        height=height,
        width=width,
        num_steps=steps,
        mu=preset.mu,
        std=preset.std,
        alpha=preset.alpha,
        seed=seed,
        snapback=False,
      )
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    assert len(noise) == 1, f"expected one randn call, got {len(noise)}"
    assert self.step == steps, f"transformer ran {self.step} times, expected {steps}"
    for k, (t_val, _s) in enumerate(pairs):
      if abs(self.t_seen[k] - t_val) > 1e-6:
        raise AssertionError(f"step {k}: transformer saw t={self.t_seen[k]}, schedule t={t_val}")
    w.f32("sample.noise", noise[0])
    w.f64("sample.ts", pairs)
    image = images[0]
    image.save(os.path.join(part_dir, "image.png"))
    w.file("image.png", "image.png", "png")
    w.note("case", cid)
    w.note("name", case["name"])
    w.note("kind", case["kind"])
    w.note("seed", str(seed))
    w.note("width", width)
    w.note("height", height)
    w.note("steps", steps)
    w.note("preset", {"name": "V4_6_TURBO_12", "mu": preset.mu, "std": preset.std, "alpha": preset.alpha})
    w.note("prompts_json_sha256", prompts_sha)
    w.note("prompt_sha256", hashlib.sha256(case["prompt"].encode("utf-8")).hexdigest())
    w.note("noise", "torch.Generator('cpu').manual_seed(seed); torch.randn((1, n_img, 128), float32) moved to the device")
    w.note("vae_sdpa", "math (sdpa_kernel([SDPBackend.MATH]) around the VAE encoder and decoder)")
    w.note("snapback", False)
    w.note("dtype", "bfloat16 weights and activations; dumps are float32 copies")
    w.note("rows", "enc.*, tok.ids, dit.cond: text rows [1, n_text, ...]; dit.block*, dit.tokens0, dit.rope.*: all rows [1, L, ...]; "
           "dit.v.*, sample.*: image rows [1, n_img, 128]; vae.z_in [1, 32, H/8, W/8]; vae.dec.out [1, 3, H, W] before clamp; "
           "ref.pixels: the VAE encoder input (BF16-rounded p/127.5 - 1) [1, 3, h, w]; ref.latent_mean: mean half of the moments "
           "before normalisation [1, 32, h/8, w/8]; ref.tokens: normalised 4x4-packed tokens [n_ref, 512]; ref.positions [n_ref, 3]")
    w.note("model_revision", MODEL_REVISION)
    w.note("official_commit", official_commit(self.off.src_dir))
    w.note("capture_code_commit", code_commit)
    w.note("torch", torch.__version__)
    w.note("hip", str(getattr(torch.version, "hip", "")))
    w.note("device", torch.cuda.get_device_name(0))
    w.note("wall_s", round(wall, 2))
    w.note("peak_allocated_gib", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    w.note("captured_utc", utc_now())
    w.note("dump_bytes", w.bytes)
    w.close()
    self.w = None
    if os.path.exists(final_dir):
      shutil.move(final_dir, f"{final_dir}.prev-{utc_now()}")
    os.replace(part_dir, final_dir)
    return {"case": cid, "wall_s": round(wall, 2), "dump_bytes": w.bytes, "dir": final_dir,
            "n_text": w.notes["n_text"], "n_img": w.notes["n_img"], "n_ref": w.notes["n_ref"]}


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--model", required=True, help="local snapshot of ideogram-ai/Ideogram-4.6-dev")
  ap.add_argument("--official-src", default=os.environ.get("IDEOGRAM46_OFFICIAL_SRC", ""))
  ap.add_argument("--prompts", required=True, help="tests/fixtures/prompts.json")
  ap.add_argument("--cases", default="A,B,C")
  ap.add_argument("--out", required=True, help="dump root; one directory per case")
  ap.add_argument("--ready-after", default="", help="comma list of cases; write <out>/READY when all are dumped")
  ap.add_argument("--code-commit", default="unknown")
  ap.add_argument("--log-json", default="")
  args = ap.parse_args()

  t_start = time.perf_counter()
  off = load_official(args.official_src)
  if official_commit(args.official_src) != OFFICIAL_COMMIT:
    raise SystemExit(f"official checkout is not at {OFFICIAL_COMMIT}")
  with open(args.prompts, "rb") as f:
    prompts_raw = f.read()
  prompts_sha = hashlib.sha256(prompts_raw).hexdigest()
  cases = json.loads(prompts_raw)["cases"]
  wanted = [c for c in args.cases.split(",") if c]
  ready_after = [c for c in args.ready_after.split(",") if c]
  os.makedirs(args.out, exist_ok=True)

  P = off.pipeline
  print(f"{utc_now()} loading pipeline from {args.model}", flush=True)
  t0 = time.perf_counter()
  pipe = P.Ideogram4_6Pipeline.from_pretrained(
    config=P.Ideogram4_6PipelineConfig(weights_repo=args.model), device="cuda", dtype=torch.bfloat16)
  load_s = time.perf_counter() - t0
  load_peak = torch.cuda.max_memory_allocated()
  check_forbidden()
  print(f"{utc_now()} loaded in {load_s:.1f} s; allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB; "
        f"text encoder attn {getattr(pipe.text_encoder.config, '_attn_implementation', '?')}", flush=True)
  cap = Capture(pipe, off)
  summary = {"load_s": round(load_s, 1), "load_peak_allocated_gib": round(load_peak / 2**30, 2),
             "cases": {}, "errors": {}, "started_utc": utc_now()}
  done = set()
  for cid in wanted:
    print(f"{utc_now()} case {cid} start", flush=True)
    try:
      res = cap.run_case(cid, cases[cid], args.out, prompts_sha, args.code_commit)
      summary["cases"][cid] = res
      done.add(cid)
      print(f"{utc_now()} case {cid} done {json.dumps(res)}", flush=True)
    except Exception as e:  # noqa: BLE001
      cap.w = None
      summary["errors"][cid] = traceback.format_exc()
      print(f"{utc_now()} case {cid} FAILED: {e!r}\n{traceback.format_exc()}", flush=True)
    if ready_after and set(ready_after) <= done and not os.path.exists(os.path.join(args.out, "READY")):
      with open(os.path.join(args.out, "READY.tmp"), "w") as f:
        json.dump({"ready_utc": utc_now(), "cases": sorted(ready_after), "model_revision": MODEL_REVISION,
                   "official_commit": OFFICIAL_COMMIT, "capture_code_commit": args.code_commit,
                   "prompts_json_sha256": prompts_sha}, f, indent=1)
        f.write("\n")
      os.replace(os.path.join(args.out, "READY.tmp"), os.path.join(args.out, "READY"))
      print(f"{utc_now()} wrote READY for {sorted(ready_after)}", flush=True)
  check_forbidden()
  summary["total_s"] = round(time.perf_counter() - t_start, 1)
  summary["last_case_peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
  import resource
  summary["max_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
  if args.log_json:
    with open(args.log_json, "w") as f:
      json.dump(summary, f, indent=1)
  print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=1), flush=True)
  return 0 if len(done) == len(wanted) else 1


if __name__ == "__main__":
  sys.exit(main())
