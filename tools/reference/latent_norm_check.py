"""Cross-check the VAE latent statistics in the checkpoint against the reference constants.

The extension reads the latent shift and scale from `vae/bn.running_mean` and
`vae/bn.running_var` (scale = sqrt(var + 1e-4)); the official pipeline uses the
LATENT_SHIFT / LATENT_SCALE constants of `ideogram4/latent_norm.py`. This
prints and writes (--out, JSON) the maximum differences. CPU only; reads two
128-float tensors from the VAE file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from official_import import load_official, official_commit  # noqa: E402

EPS = 1e-4


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True)
  ap.add_argument("--official-src", default=os.environ.get("IDEOGRAM46_OFFICIAL_SRC", ""))
  ap.add_argument("--out")
  args = ap.parse_args()
  off = load_official(args.official_src)
  shift_c, scale_c = off.latent_norm.get_latent_norm()
  path = os.path.join(args.model, "vae", "diffusion_pytorch_model.safetensors")
  with safe_open(path, framework="pt") as f:
    keys = [k for k in f.keys() if k.startswith("bn.")]
    mean = f.get_tensor("bn.running_mean")
    var = f.get_tensor("bn.running_var")
  scale = torch.sqrt(var.double() + EPS)
  res = {
    "official_commit": official_commit(args.official_src),
    "bn_keys": sorted(keys),
    "dtype_mean": str(mean.dtype),
    "dtype_var": str(var.dtype),
    "count": int(mean.numel()),
    "shift_max_abs_diff": float((mean.double() - shift_c.double()).abs().max()),
    "shift_equal_float32": bool(torch.equal(mean.float(), shift_c.float())),
    "scale_max_abs_diff": float((scale - scale_c.double()).abs().max()),
    "scale_max_rel_diff": float(((scale - scale_c.double()).abs() / scale_c.double().abs()).max()),
    "eps": EPS,
    "layout": "(patch_row, patch_col, channel), channel fastest, period 32",
  }
  res["pass"] = res["count"] == 128 and res["shift_max_abs_diff"] <= 1e-6 and res["scale_max_rel_diff"] <= 1e-6
  print(json.dumps(res, indent=1))
  if args.out:
    with open(args.out, "w") as fh:
      json.dump(res, fh, indent=1)
  return 0 if res["pass"] else 1


if __name__ == "__main__":
  sys.exit(main())
