"""The reference's own BF16-GPU versus FP32-CPU spread (restate rule of tests/gates.json).

Re-runs stages of the official model in FP32 on the CPU on the inputs the BF16
GPU capture recorded, and writes the FP32 outputs as stage dumps with the same
names. `tools/compare_stages.py --mode spread --ref-root <fp32 part> --ext-root
<bf16 dumps>` then measures the spread with each gate's metrics.

Parts (each writes <out>/<part>/<case>/):
- text  (G5, case B by default): the Qwen3-VL text tower from the reference ids
        over the same packed sequence (taps enc.tap00..12); layers 0, 17, 35 on
        the GPU's layer inputs (enc.layerNN.out); llm_cond_norm + llm_cond_proj
        on the GPU's features (dit.cond).
- blocks (G7, case A): DiT blocks 0, 16, 33 at the first step and 16 at the
        last on the GPU's block inputs, adaLN input and FP32 rope tables.
- step  (G8, case A): the whole transformer at the first and last step on the
        GPU's features, z and t (dit.v.first, dit.v.last). Needs about 60 GiB.
- vae   (G9, case A): the VAE decoder on the GPU's final latent (image.png).
- traj  (G10, G11, case B): FP32 text features (from the text part), the FP32
        transformer for all 12 steps from the same noise and t values, and the
        FP32 VAE (sample.z.*, dit.v.*, image.png).

FP32 here means FP32 weights (upcast from the BF16 checkpoint) and FP32
activations; the modules are the official ones.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dumpio import DumpCase, DumpWriter  # noqa: E402
from official_import import load_official, official_commit  # noqa: E402

COPY_NOTES = ("case", "name", "kind", "seed", "width", "height", "steps", "n_text", "n_ref", "n_img", "cond_len",
              "seq_len", "grid", "model_revision")
INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"


def writer(out_root: str, part: str, gpu: DumpCase, off) -> DumpWriter:
  w = DumpWriter(os.path.join(out_root, part, gpu.notes["case"]))
  for k in COPY_NOTES:
    if k in gpu.notes:
      w.note(k, gpu.notes[k])
  w.note("oracle", "FP32 CPU (official modules, FP32 weights upcast from BF16, FP32 activations)")
  w.note("official_commit", official_commit(off.src_dir))
  w.note("inputs_from", "BF16 GPU reference capture of the same case (matched inputs)")
  w.note("torch", torch.__version__)
  w.note("threads", torch.get_num_threads())
  return w


def t(gpu: DumpCase, name: str, dtype=torch.float32) -> torch.Tensor:
  return torch.from_numpy(np.array(gpu.read(name))).to(dtype)


def ref_latents(gpu: DumpCase, L: int) -> torch.Tensor:
  """(1, L, 512) reference latents: zeros, or for an edit case the BF16 GPU capture's own ref.tokens at the
  reference rows (the spread then measures the FP32 DiT with matched reference latents; WP10)."""
  out = torch.zeros(1, L, 512)
  n_ref = int(gpu.notes.get("n_ref", 0) or 0)
  if n_ref:
    n_text = int(gpu.notes["n_text"])
    out[0, n_text:n_text + n_ref] = t(gpu, "ref.tokens").reshape(n_ref, 512)
  return out


def dit_tensors(model_dir: str, names: list[str]) -> dict[str, torch.Tensor]:
  from safetensors import safe_open

  index = json.load(open(os.path.join(model_dir, INDEX)))["weight_map"]
  by_file: dict[str, list[str]] = {}
  for n in names:
    by_file.setdefault(index[n], []).append(n)
  out = {}
  for fname, keys in by_file.items():
    with safe_open(os.path.join(model_dir, "transformer", fname), framework="pt") as f:
      for k in keys:
        out[k] = f.get_tensor(k)
  return out


# ---- text tower (G5) ------------------------------------------------------------------------
def part_text(args, off, gpu: DumpCase) -> dict:
  P = off.pipeline
  t0 = time.perf_counter()
  _tok, te = P._load_qwen3_vl(args.model, torch.device("cpu"), torch.float32,
                              tokenizer_subfolder="tokenizer", text_encoder_subfolder="text_encoder")
  load_s = time.perf_counter() - t0
  lm = te.language_model
  w = writer(args.out, "text", gpu, off)
  n_text = int(gpu.notes["n_text"])
  taps = list(off.constants.QWEN3_VL_ACTIVATION_LAYERS)
  handles = []

  def tap_hook(idx):
    def hook(_m, _a, out):
      out = out[0] if isinstance(out, (tuple, list)) else out
      w.f32(f"enc.tap{taps.index(idx):02d}", out[:, :n_text])
    return hook

  for idx in taps:
    handles.append(lm.layers[idx].register_forward_hook(tap_hook(idx)))
  ns = types.SimpleNamespace(text_encoder=te)
  ns._get_qwen3_vl_embeddings = types.MethodType(P.Ideogram4_6Pipeline._get_qwen3_vl_embeddings, ns)
  token_ids = t(gpu, "seq.token_ids", torch.long)
  text_pos = t(gpu, "seq.text_position_ids", torch.long)
  indicator = t(gpu, "seq.indicator", torch.long)
  t1 = time.perf_counter()
  with torch.no_grad():
    feats = P.Ideogram4_6Pipeline._encode_text(ns, token_ids, text_pos, indicator)
  tower_s = time.perf_counter() - t1
  for h in handles:
    h.remove()
  w.f32("enc.features", feats[:, :n_text])

  # Matched layers: one decoder layer on the GPU's layer input (text rows, text positions 0..n-1),
  # built exactly like _get_qwen3_vl_embeddings builds its mask and rotary embeddings.
  from transformers.masking_utils import create_causal_mask

  for layer in (0, 17, 35):
    hidden = t(gpu, f"enc.layer{layer:02d}.in")
    pos_2d = torch.arange(n_text)[None]
    pos4 = pos_2d[None, ...].expand(4, 1, -1)
    with torch.no_grad():
      mask = create_causal_mask(config=lm.config, inputs_embeds=hidden, attention_mask=torch.ones(1, n_text, dtype=torch.long),
                                past_key_values=None, position_ids=pos4[0])
      pe = lm.rotary_emb(hidden, pos4[1:])
      out = lm.layers[layer](hidden, attention_mask=mask, position_ids=pos4[0], past_key_values=None, position_embeddings=pe)
    out = out[0] if isinstance(out, (tuple, list)) else out
    w.f32(f"enc.layer{layer:02d}.out", out)
  del te, lm, ns
  gc.collect()

  # dit.cond: llm_cond_norm (eps 1e-6) + llm_cond_proj in FP32 on the GPU's FP32 features.
  wts = dit_tensors(args.model, ["llm_cond_norm.weight", "llm_cond_proj.weight", "llm_cond_proj.bias"])
  norm = off.modeling.Ideogram4_6RMSNorm(53248, eps=1e-6)
  proj = torch.nn.Linear(53248, 4608, bias=True)
  with torch.no_grad():
    norm.weight.copy_(wts["llm_cond_norm.weight"].float())
    proj.weight.copy_(wts["llm_cond_proj.weight"].float())
    proj.bias.copy_(wts["llm_cond_proj.bias"].float())
    cond = proj(norm(t(gpu, "enc.features")))
  w.f32("dit.cond", cond)
  w.note("load_s", round(load_s, 1))
  w.note("tower_s", round(tower_s, 1))
  w.close()
  return {"part": "text", "case": gpu.notes["case"], "load_s": round(load_s, 1), "tower_s": round(tower_s, 1)}


# ---- DiT blocks (G7) ------------------------------------------------------------------------
def part_blocks(args, off, gpu: DumpCase) -> dict:
  M = off.modeling
  w = writer(args.out, "blocks", gpu, off)
  seg = t(gpu, "seq.segment_ids", torch.long)
  cos, sin = t(gpu, "dit.rope.cos"), t(gpu, "dit.rope.sin")
  index = json.load(open(os.path.join(args.model, INDEX)))["weight_map"]
  timings = {}
  for idx, suffix, adaln_name in ((0, "", "dit.adaln"), (16, "", "dit.adaln"), (33, "", "dit.adaln"),
                                  (16, ".last", "dit.adaln.last")):
    names = [k for k in index if k.startswith(f"layers.{idx}.")]
    sd = off.pipeline._fuse_diffusers_attention_keys(dit_tensors(args.model, names))
    sd = {k[len(f"layers.{idx}."):]: v.float() for k, v in sd.items()}
    blk = M.Ideogram4_6TransformerBlock(4608, 12288, 18, 1e-5, 512)
    blk.load_state_dict(sd)
    blk.eval()
    x = t(gpu, f"dit.block{idx:02d}.in{suffix}")
    ad = t(gpu, adaln_name)
    t0 = time.perf_counter()
    with torch.no_grad():
      out = blk(x, segment_ids=seg, cos=cos, sin=sin, adaln_input=ad)
    timings[f"block{idx:02d}{suffix}"] = round(time.perf_counter() - t0, 1)
    w.f32(f"dit.block{idx:02d}.out{suffix}", out)
    del blk, sd
    gc.collect()
  w.note("rope", "FP32 tables (dit.rope.cos/sin of the capture; the BF16 model rounds them to BF16 before the blocks)")
  w.note("timings_s", timings)
  w.close()
  return {"part": "blocks", "case": gpu.notes["case"], "timings_s": timings}


# ---- full step (G8) -------------------------------------------------------------------------
_DIT: dict = {}


def fp32_transformer(args, off):
  """The official transformer in FP32 on the CPU (loaded once per process)."""
  if "model" not in _DIT:
    P = off.pipeline
    t0 = time.perf_counter()
    sd = P._load_indexed_or_single_state_dict(args.model, INDEX)
    _DIT["model"] = P._build_transformer(off.modeling.Ideogram4_6Config(), sd, torch.device("cpu"), torch.float32)
    del sd
    gc.collect()
    _DIT["load_s"] = round(time.perf_counter() - t0, 1)
  return _DIT["model"], _DIT["load_s"]


def part_step(args, off, gpu: DumpCase) -> dict:
  model, load_s = fp32_transformer(args, off)
  w = writer(args.out, "step", gpu, off)
  n_text, cond_len, steps = int(gpu.notes["n_text"]), int(gpu.notes["cond_len"]), int(gpu.notes["steps"])
  L = int(gpu.notes["seq_len"])
  feats = torch.zeros(1, L, 53248)
  feats[:, :n_text] = t(gpu, "enc.features")
  ts = gpu.read("sample.ts")
  common = dict(llm_features=feats, ref_latents=ref_latents(gpu, L),
                position_ids=t(gpu, "seq.position_ids", torch.long), segment_ids=t(gpu, "seq.segment_ids", torch.long),
                indicator=t(gpu, "seq.indicator", torch.long))
  timings = {}
  for name, z_name, k in (("dit.v.first", f"sample.z.{steps:02d}", 0), ("dit.v.last", "sample.z.01", steps - 1)):
    z = t(gpu, z_name)
    x = torch.cat([torch.zeros(1, cond_len, 128), z], dim=1)
    tt = torch.full((1,), float(ts[k][0]), dtype=torch.float32)
    t1 = time.perf_counter()
    with torch.no_grad():
      out = model(x=x, t=tt, **common)
    timings[name] = round(time.perf_counter() - t1, 1)
    w.f32(name, out[:, cond_len:])
  w.note("load_s", load_s)
  w.note("timings_s", timings)
  w.close()
  return {"part": "step", "case": gpu.notes["case"], "load_s": load_s, "timings_s": timings}


# ---- whole trajectory (G10, G11) ------------------------------------------------------------
def part_traj(args, off, gpu: DumpCase) -> dict:
  """FP32 text features (from the text part), FP32 DiT for every step from the same noise, FP32 VAE."""
  cid = gpu.notes["case"]
  feats_case = DumpCase(os.path.join(args.out, "text", cid))
  model, load_s = fp32_transformer(args, off)
  w = writer(args.out, "traj", gpu, off)
  n_text, cond_len, steps = int(gpu.notes["n_text"]), int(gpu.notes["cond_len"]), int(gpu.notes["steps"])
  L = int(gpu.notes["seq_len"])
  feats = torch.zeros(1, L, 53248)
  feats[:, :n_text] = t(feats_case, "enc.features")
  ts = gpu.read("sample.ts")
  common = dict(llm_features=feats, ref_latents=ref_latents(gpu, L),
                position_ids=t(gpu, "seq.position_ids", torch.long), segment_ids=t(gpu, "seq.segment_ids", torch.long),
                indicator=t(gpu, "seq.indicator", torch.long))
  z = t(gpu, "sample.noise")
  w.f32(f"sample.z.{steps:02d}", z)
  t0 = time.perf_counter()
  for k in range(steps):
    t_val, s_val = float(ts[k][0]), float(ts[k][1])
    x = torch.cat([torch.zeros(1, cond_len, 128), z], dim=1)
    with torch.no_grad():
      v = model(x=x, t=torch.full((1,), t_val, dtype=torch.float32), **common)[:, cond_len:]
    if k == 0:
      w.f32("dit.v.first", v)
    if k == steps - 1:
      w.f32("dit.v.last", v)
    z = z + v * (s_val - t_val)
    w.f32(f"sample.z.{steps - k - 1:02d}", z)
    print(f"traj {cid} step {k} done at {time.perf_counter() - t0:.0f} s", flush=True)
  loop_s = time.perf_counter() - t0
  P = off.pipeline
  ae = P._load_autoencoder(os.path.join(args.model, "vae", "diffusion_pytorch_model.safetensors"), torch.device("cpu"),
                           torch.float32)
  shift, scale = off.latent_norm.get_latent_norm()
  ns = types.SimpleNamespace(config=P.Ideogram4_6PipelineConfig(), latent_shift=shift, latent_scale=scale,
                             dtype=torch.float32, autoencoder=ae)
  gh, gw = (int(v_) for v_ in gpu.notes["grid"])
  with torch.no_grad():
    images = P.Ideogram4_6Pipeline._decode(ns, z, grid_h=gh, grid_w=gw)
  images[0].save(os.path.join(w.dir, "image.png"))
  w.file("image.png", "image.png", "png")
  w.note("features", "FP32 text tower features of the text part (same ids)")
  w.note("noise", "the GPU capture's sample.noise (CPU generator)")
  w.note("loop_s", round(loop_s, 1))
  w.close()
  return {"part": "traj", "case": cid, "load_s": load_s, "loop_s": round(loop_s, 1)}


# ---- VAE decode (G9) ------------------------------------------------------------------------
def part_vae(args, off, gpu: DumpCase) -> dict:
  P = off.pipeline
  ae = P._load_autoencoder(os.path.join(args.model, "vae", "diffusion_pytorch_model.safetensors"), torch.device("cpu"),
                           torch.float32)
  w = writer(args.out, "vae", gpu, off)
  shift, scale = off.latent_norm.get_latent_norm()
  ns = types.SimpleNamespace(config=P.Ideogram4_6PipelineConfig(), latent_shift=shift, latent_scale=scale,
                             dtype=torch.float32, autoencoder=ae)

  def dec_hook(_m, _a, out):
    w.f32("vae.dec.out", out)

  h = ae.decoder.register_forward_hook(dec_hook)
  gh, gw = (int(v) for v in gpu.notes["grid"])
  t0 = time.perf_counter()
  with torch.no_grad():
    images = P.Ideogram4_6Pipeline._decode(ns, t(gpu, "sample.z.00"), grid_h=gh, grid_w=gw)
  dt = time.perf_counter() - t0
  h.remove()
  images[0].save(os.path.join(w.dir, "image.png"))
  w.file("image.png", "image.png", "png")
  w.note("decode_s", round(dt, 1))
  w.close()
  return {"part": "vae", "case": gpu.notes["case"], "decode_s": round(dt, 1)}


PARTS = {"text": (part_text, "B"), "blocks": (part_blocks, "A"), "vae": (part_vae, "A"), "step": (part_step, "A"),
         "traj": (part_traj, "B")}


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--model", required=True)
  ap.add_argument("--official-src", default=os.environ.get("IDEOGRAM46_OFFICIAL_SRC", ""))
  ap.add_argument("--dumps", required=True, help="BF16 GPU reference dump root (one directory per case)")
  ap.add_argument("--out", required=True, help="spread root; writes <out>/<part>/<case>/")
  ap.add_argument("--parts", default="text,blocks,vae")
  ap.add_argument("--case", action="append", default=[], help="part=case override, e.g. text=A")
  ap.add_argument("--threads", type=int, default=16)
  args = ap.parse_args()
  torch.set_num_threads(args.threads)
  off = load_official(args.official_src)
  overrides = dict(item.split("=", 1) for item in args.case)
  summary = []
  rc = 0
  for part in [p for p in args.parts.split(",") if p]:
    fn, default_case = PARTS[part]
    cid = overrides.get(part, default_case)
    gpu = DumpCase(os.path.join(args.dumps, cid))
    t0 = time.perf_counter()
    try:
      res = fn(args, off, gpu)
      res["wall_s"] = round(time.perf_counter() - t0, 1)
      print(json.dumps(res), flush=True)
      summary.append(res)
    except Exception as e:  # noqa: BLE001
      import traceback

      print(f"part {part} FAILED: {e!r}\n{traceback.format_exc()}", flush=True)
      summary.append({"part": part, "case": cid, "error": repr(e)})
      rc = 1
    gc.collect()
  import resource

  print(json.dumps({"summary": summary,
                    "max_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}), flush=True)
  return rc


if __name__ == "__main__":
  sys.exit(main())
