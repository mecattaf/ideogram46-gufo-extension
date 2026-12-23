"""PyTorch ROCm sanity for the reference capture, without model weights.

Checks the operations the official pipeline relies on, on the device, against
an FP32 CPU computation: BF16 scaled-dot-product attention at head_dim 256
(18 heads, with and without the boolean segment mask the DiT passes), the VAE
mid-block attention (one head of 512), BF16 3x3 convolutions and GroupNorm at
VAE shapes, RMSNorm, and torch.randn on the CPU and device generators. Also
imports the official submodules through official_import (no weights).

Writes smoke.json into --out and prints one line per check. Exit 0 when every
check ran and stayed within its tolerance, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  a = a.double().cpu()
  b = b.double().cpu()
  return float((a - b).norm() / b.norm().clamp_min(1e-30))


def timed(fn, reps: int = 3):
  torch.cuda.synchronize()
  fn()
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for _ in range(reps):
    out = fn()
  torch.cuda.synchronize()
  return out, (time.perf_counter() - t0) / reps


def sdpa_reference(q, k, v, mask=None):
  q, k, v = (x.double().cpu() for x in (q, k, v))
  s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
  if mask is not None:
    s = s.masked_fill(~mask.cpu(), float("-inf"))
  return torch.softmax(s, dim=-1) @ v


def vae_attn_probe(out_dir: str) -> int:
  """SDPA with one head of 512 (VAE mid attention) per backend and token count."""
  from torch.nn.attention import SDPBackend, sdpa_kernel
  dev = torch.device("cuda")
  g = torch.Generator("cpu").manual_seed(0)
  res: dict[str, dict] = {}
  for n in (1024, 4096, 16384, 116 * 208):
    q, k, v = (torch.randn(1, 1, n, 512, generator=g).to(torch.bfloat16) for _ in range(3))
    ref = sdpa_reference(q[:, :, :128], k, v)
    qd, kd, vd = q.to(dev), k.to(dev), v.to(dev)
    for be in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, None):
      name = f"n{n}_{'default' if be is None else be.name}"
      try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if be is None:
          out = F.scaled_dot_product_attention(qd, kd, vd)
        else:
          with sdpa_kernel([be]):
            out = F.scaled_dot_product_attention(qd, kd, vd)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        e = rel_l2(out[:, :, :128].float(), ref)
        res[name] = {"ok": True, "ms": round(dt * 1e3, 1), "rel_l2_rows0_127": e, "finite": bool(torch.isfinite(out).all())}
      except Exception as ex:  # noqa: BLE001
        res[name] = {"ok": False, "error": repr(ex)[:300]}
      print(name, json.dumps(res[name]), flush=True)
  json.dump(res, open(os.path.join(out_dir, "vae-attn-probe.json"), "w"), indent=1)
  return 0


def path_probe(out_dir: str, official_src: str) -> int:
  """The official modules with random weights, BF16 on the device vs FP32 on the CPU."""
  from torch.nn.attention import SDPBackend, sdpa_kernel
  from official_import import load_official
  off = load_official(official_src)
  M = off.modeling
  dev = torch.device("cuda")
  torch.manual_seed(0)
  res: dict[str, dict] = {}
  ok = True

  def rec(name, passed, **info):
    nonlocal ok
    ok = ok and passed
    res[name] = {"pass": passed, **info}
    print(f"{'PASS' if passed else 'FAIL'} {name} {json.dumps(info)}", flush=True)

  # MRoPE on 451 text + 4096 image positions (the outer-product bmm path of torch 2.13).
  try:
    n_text, gh, gw = 451, 64, 64
    tp = torch.arange(n_text)
    text = torch.stack([tp, tp, tp], 1)
    h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    img = torch.stack([torch.zeros_like(h), h, w], 1) + 65536
    pos = torch.cat([text, img])[None]
    rope = M.Ideogram4_6MRoPE(256, 5_000_000, (24, 20, 20))
    cos_c, sin_c = rope(pos)
    cos_d, sin_d = rope.to(dev)(pos.to(dev))
    e = max(float((cos_d.cpu() - cos_c).abs().max()), float((sin_d.cpu() - sin_c).abs().max()))
    rec("mrope_device_vs_cpu", e <= 1e-3, max_abs=e, dtype=str(cos_d.dtype))
  except Exception as ex:  # noqa: BLE001
    rec("mrope_device_vs_cpu", False, error=repr(ex), tb=traceback.format_exc()[-1500:])

  # One DiT block, random weights, L = 4547, bool segment mask, BF16 cos/sin as the model passes them.
  try:
    L = 4547
    blk = M.Ideogram4_6TransformerBlock(4608, 12288, 18, 1e-5, 512)
    with torch.no_grad():
      for p_ in blk.parameters():
        p_.normal_(0, 0.02)
      for nm in ("attention_norm1", "ffn_norm1", "attention_norm2", "ffn_norm2"):
        getattr(blk, nm).weight.fill_(1.0)
      blk.attention.norm_q.weight.fill_(1.0)
      blk.attention.norm_k.weight.fill_(1.0)
    x = torch.randn(1, L, 4608).to(torch.bfloat16)
    ad = torch.randn(1, 1, 512).to(torch.bfloat16)
    seg = torch.ones(1, L, dtype=torch.long)
    pos = torch.arange(L)[None, :, None].expand(1, L, 3)
    cos, sin = M.Ideogram4_6MRoPE(256, 5_000_000, (24, 20, 20))(pos)
    with torch.no_grad():
      ref = blk(x.float(), seg, cos, sin, ad.float())
      blk_d = blk.to(dev, torch.bfloat16)
      torch.cuda.synchronize()
      t0 = time.perf_counter()
      out = blk_d(x.to(dev), seg.to(dev), cos.to(dev, torch.bfloat16), sin.to(dev, torch.bfloat16), ad.to(dev))
      torch.cuda.synchronize()
      dt = time.perf_counter() - t0
    e = rel_l2(out.float(), ref)
    rec("dit_block_random_L4547", bool(torch.isfinite(out).all()) and e < 2e-2, rel_l2_vs_fp32_cpu=e, ms=round(dt * 1e3, 1))
    del blk, blk_d
  except Exception as ex:  # noqa: BLE001
    rec("dit_block_random_L4547", False, error=repr(ex), tb=traceback.format_exc()[-1500:])

  # The VAE decoder, random weights, 32x128x128 latent (1024x1024 output), math SDPA.
  try:
    ae = off.autoencoder.AutoEncoder(off.autoencoder.AutoEncoderParams())
    dec = ae.decoder
    z = torch.randn(1, 32, 128, 128)
    with torch.no_grad():
      ref = dec(z.to(torch.bfloat16).float())
      dec_d = dec.to(dev, torch.bfloat16)
      torch.cuda.synchronize()
      t0 = time.perf_counter()
      with sdpa_kernel([SDPBackend.MATH]):
        out = dec_d(z.to(dev, torch.bfloat16))
      torch.cuda.synchronize()
      dt = time.perf_counter() - t0
    e = rel_l2(out.float(), ref)
    rec("vae_decoder_random_1024", bool(torch.isfinite(out).all()) and e < 5e-2, rel_l2_vs_fp32_cpu=e, s=round(dt, 2))
  except Exception as ex:  # noqa: BLE001
    rec("vae_decoder_random_1024", False, error=repr(ex), tb=traceback.format_exc()[-1500:])

  res["pass"] = ok
  json.dump(res, open(os.path.join(out_dir, "path-probe.json"), "w"), indent=1)
  return 0 if ok else 1


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--official-src", default=os.environ.get("IDEOGRAM46_OFFICIAL_SRC", ""))
  ap.add_argument("--vae-attn-probe", action="store_true",
                  help="only probe the VAE mid attention (one head of 512) per SDPA backend and size")
  ap.add_argument("--path-probe", action="store_true",
                  help="only run the official MRoPE, one DiT block and the VAE decoder with random weights on the device "
                       "(math SDPA for the VAE) against FP32 on the CPU")
  args = ap.parse_args()
  os.makedirs(args.out, exist_ok=True)
  if args.vae_attn_probe:
    return vae_attn_probe(args.out)
  if args.path_probe:
    return path_probe(args.out, args.official_src)
  results: dict[str, dict] = {}
  ok = True

  def record(name, passed, **info):
    nonlocal ok
    ok = ok and passed
    results[name] = {"pass": passed, **info}
    print(f"{'PASS' if passed else 'FAIL'} {name} {json.dumps(info)}", flush=True)

  info = {
    "torch": torch.__version__,
    "hip": getattr(torch.version, "hip", None),
    "cuda_available": torch.cuda.is_available(),
  }
  if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    info["device"] = props.name
    info["gcn_arch"] = getattr(props, "gcnArchName", "")
    info["total_memory_gib"] = round(props.total_memory / 2**30, 2)
  print("env", json.dumps(info), flush=True)
  results["env"] = info
  if not torch.cuda.is_available():
    record("device", False, error="torch.cuda.is_available() is False")
    json.dump(results, open(os.path.join(args.out, "smoke.json"), "w"), indent=1)
    return 1
  dev = torch.device("cuda")
  g = torch.Generator("cpu").manual_seed(0)

  # 1. DiT attention: 18 heads x 256, BF16, with and without the bool mask.
  for n in (257, 1024, 4296):
    try:
      q, k, v = (torch.randn(1, 18, n, 256, generator=g).to(torch.bfloat16) for _ in range(3))
      seg = torch.ones(1, n, dtype=torch.long)
      mask = (seg.unsqueeze(2) == seg.unsqueeze(1)).unsqueeze(1)
      ref = sdpa_reference(q, k, v) if n <= 1024 else None
      qd, kd, vd, md = q.to(dev), k.to(dev), v.to(dev), mask.to(dev)
      out_m, t_m = timed(lambda: F.scaled_dot_product_attention(qd, kd, vd, attn_mask=md))
      out_n, t_n = timed(lambda: F.scaled_dot_product_attention(qd, kd, vd))
      finite = bool(torch.isfinite(out_m).all() and torch.isfinite(out_n).all())
      d_mask = rel_l2(out_m.float(), out_n.float())
      entry = {"n": n, "ms_mask": round(t_m * 1e3, 2), "ms_nomask": round(t_n * 1e3, 2),
               "rel_l2_mask_vs_nomask": d_mask, "finite": finite}
      passed = finite and d_mask < 5e-3
      if ref is not None:
        entry["rel_l2_mask_vs_fp64"] = rel_l2(out_m.float(), ref)
        entry["rel_l2_nomask_vs_fp64"] = rel_l2(out_n.float(), ref)
        passed = passed and entry["rel_l2_mask_vs_fp64"] < 1e-2 and entry["rel_l2_nomask_vs_fp64"] < 1e-2
      record(f"sdpa_d256_n{n}", passed, **entry)
    except Exception as e:  # noqa: BLE001
      record(f"sdpa_d256_n{n}", False, error=repr(e), tb=traceback.format_exc()[-800:])

  # Which SDPA backends accept the DiT shape (informative).
  try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.randn(1, 18, 1024, 256, device=dev, dtype=torch.bfloat16)
    mask = torch.ones(1, 1, 1024, 1024, device=dev, dtype=torch.bool)
    backends = {}
    for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
      for masked in (False, True):
        try:
          with sdpa_kernel([be]):
            F.scaled_dot_product_attention(q, q, q, attn_mask=mask if masked else None)
          torch.cuda.synchronize()
          backends[f"{be.name}{'+mask' if masked else ''}"] = "ok"
        except Exception as e:  # noqa: BLE001
          backends[f"{be.name}{'+mask' if masked else ''}"] = repr(e)[:160]
    results["sdpa_backends_d256"] = backends
    print("sdpa_backends_d256", json.dumps(backends), flush=True)
  except Exception as e:  # noqa: BLE001
    results["sdpa_backends_d256"] = {"error": repr(e)}

  # 2. VAE mid attention: one head of 512 over a 128x128 latent (16384 tokens).
  try:
    n = 128 * 128
    q, k, v = (torch.randn(1, 1, n, 512, generator=g).to(torch.bfloat16) for _ in range(3))
    qd, kd, vd = q.to(dev), k.to(dev), v.to(dev)
    out, t = timed(lambda: F.scaled_dot_product_attention(qd, kd, vd), reps=1)
    rows = slice(0, 256)
    ref = sdpa_reference(q[:, :, rows], k, v)
    e = rel_l2(out[:, :, rows].float(), ref)
    record("sdpa_d512_n16384", bool(torch.isfinite(out).all()) and e < 1e-2, ms=round(t * 1e3, 1), rel_l2_rows0_255=e)
  except Exception as e:  # noqa: BLE001
    record("sdpa_d512_n16384", False, error=repr(e), tb=traceback.format_exc()[-800:])

  # 3. VAE convolutions and GroupNorm in BF16 against FP32 on the CPU.
  for name, cin, cout, hw in (("conv3x3_512_128", 512, 512, 128), ("conv3x3_128_1024", 128, 128, 1024),
                              ("conv3x3_32to512_128", 32, 512, 128)):
    try:
      x = torch.randn(1, cin, hw, hw, generator=g)
      conv = torch.nn.Conv2d(cin, cout, 3, padding=1)
      convd = torch.nn.Conv2d(cin, cout, 3, padding=1).to(dev, torch.bfloat16)
      convd.load_state_dict({k_: v_.to(torch.bfloat16) for k_, v_ in conv.state_dict().items()})
      with torch.no_grad():
        xd = x.to(dev, torch.bfloat16)
        out, t = timed(lambda: convd(xd), reps=2)
      conv_bf = torch.nn.Conv2d(cin, cout, 3, padding=1)
      conv_bf.load_state_dict({k_: v_.to(torch.bfloat16).float() for k_, v_ in conv.state_dict().items()})
      with torch.no_grad():
        ref = conv_bf(x.to(torch.bfloat16).float())
      e = rel_l2(out.float(), ref)
      record(name, bool(torch.isfinite(out).all()) and e < 1e-2, ms=round(t * 1e3, 1), rel_l2=e)
    except Exception as e:  # noqa: BLE001
      record(name, False, error=repr(e), tb=traceback.format_exc()[-800:])
  for c, hw in ((512, 128), (128, 1024)):
    try:
      x = torch.randn(1, c, hw, hw, generator=g).to(torch.bfloat16)
      gn = torch.nn.GroupNorm(32, c, eps=1e-6)
      ref = gn(x.float())
      gnd = torch.nn.GroupNorm(32, c, eps=1e-6).to(dev, torch.bfloat16)
      with torch.no_grad():
        out = gnd(x.to(dev))
      e = rel_l2(out.float(), ref)
      record(f"groupnorm_{c}_{hw}", bool(torch.isfinite(out).all()) and e < 1e-2, rel_l2=e)
    except Exception as e:  # noqa: BLE001
      record(f"groupnorm_{c}_{hw}", False, error=repr(e))

  # 4. RMSNorm (F.rms_norm) BF16.
  try:
    x = torch.randn(4096, 4608, generator=g).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(4608, generator=g)).to(torch.bfloat16)
    ref = F.rms_norm(x.float(), (4608,), w.float(), 1e-5)
    out = F.rms_norm(x.to(dev), (4608,), w.to(dev), 1e-5)
    e = rel_l2(out.float(), ref)
    record("rms_norm_4608", e < 1e-2, rel_l2=e)
  except Exception as e:  # noqa: BLE001
    record("rms_norm_4608", False, error=repr(e))

  # 5. randn: CPU generator reproducible, device generator works.
  try:
    a = torch.randn(1, 4096, 128, generator=torch.Generator("cpu").manual_seed(46))
    b = torch.randn(1, 4096, 128, generator=torch.Generator("cpu").manual_seed(46))
    gd = torch.Generator(device=dev)
    gd.manual_seed(46)
    c = torch.randn(1, 4096, 128, device=dev, generator=gd)
    same = bool(torch.equal(a, b))
    record("randn", same and bool(torch.isfinite(c).all()), cpu_seed46_first=[float(x) for x in a.flatten()[:4]],
           cpu_reproducible=same, device_std=float(c.std()))
  except Exception as e:  # noqa: BLE001
    record("randn", False, error=repr(e))

  # 6. Official code imports (no weights).
  if args.official_src:
    try:
      from official_import import check_forbidden, load_official, official_commit
      off = load_official(args.official_src)
      check_forbidden()
      import transformers
      from transformers.utils import is_accelerate_available
      record("official_import", True, commit=official_commit(args.official_src),
             transformers=transformers.__version__, accelerate_available=bool(is_accelerate_available()),
             modules=sorted(m for m in sys.modules if m.startswith("ideogram4")))
      del off
    except Exception as e:  # noqa: BLE001
      record("official_import", False, error=repr(e), tb=traceback.format_exc()[-1500:])

  results["pass"] = ok
  json.dump(results, open(os.path.join(args.out, "smoke.json"), "w"), indent=1)
  print("smoke", "PASS" if ok else "FAIL", flush=True)
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
