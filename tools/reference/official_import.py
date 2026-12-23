"""Load the official Ideogram 4.6 reference code for parity captures.

The reference is ideogram-oss/ideogram4.6 at 8d4685de27e2ba222dee8c757842c923f4cbb67d
(Apache-2.0), checked out next to this repository (never vendored into it).

`load_official(src_dir)` imports only the submodules the text-to-image and edit
paths need, without running `ideogram4/__init__.py`. That keeps the LoRA magic
prompt (peft, accelerate), the hosted magic prompt and the moderation client
(network) out of the process. Two optional imports of the pipeline module are
replaced by empty stubs: `bitsandbytes` (only the 4-bit loading path uses it)
and `cv2` (only the edit "snapback" post-process uses it; captures pass
snapback=False). Any attribute access on a stub raises, so a code path that
really needs one fails loudly instead of silently.

Loading is offline (HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE) and never trusts
remote code: the pipeline module's AutoConfig/AutoModel/AutoTokenizer are
wrapped so `trust_remote_code` is always False (the text encoder is a native
transformers class, Qwen3VLModel).
"""

from __future__ import annotations

import importlib
import os
import sys
import types

OFFICIAL_REPO = "ideogram-oss/ideogram4.6"
OFFICIAL_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"

# Modules that must never be imported by a capture.
FORBIDDEN_MODULES = (
  "peft",
  "accelerate",
  "ideogram4.lora_magic_prompt",
  "ideogram4.magic_prompt",
  "ideogram4.safety",
)


def _stub_module(name: str) -> types.ModuleType:
  stub = types.ModuleType(name)
  stub.__dict__["__ideogram46_stub__"] = True

  def __getattr__(attr: str):  # PEP 562 module __getattr__
    raise AttributeError(
      f"{name} is an empty stub in the ideogram46 reference capture; "
      f"'{name}.{attr}' was needed by a code path the capture does not support"
    )

  stub.__dict__["__getattr__"] = __getattr__
  return stub


class _NoRemoteCode:
  """Wraps a transformers Auto* class so trust_remote_code is always False."""

  def __init__(self, cls) -> None:
    self._cls = cls

  def from_pretrained(self, *args, **kwargs):
    kwargs["trust_remote_code"] = False
    kwargs.setdefault("local_files_only", True)
    return self._cls.from_pretrained(*args, **kwargs)

  def from_config(self, *args, **kwargs):
    kwargs["trust_remote_code"] = False
    return self._cls.from_config(*args, **kwargs)

  def __getattr__(self, attr):
    return getattr(self._cls, attr)


def load_official(src_dir: str) -> types.SimpleNamespace:
  """Import the official submodules from `<src_dir>/ideogram4` and return them."""
  pkg_dir = os.path.join(src_dir, "ideogram4")
  if not os.path.isfile(os.path.join(pkg_dir, "pipeline_ideogram4_6.py")):
    raise FileNotFoundError(f"official ideogram4 package not found under {src_dir}")
  os.environ["HF_HUB_OFFLINE"] = "1"
  os.environ["TRANSFORMERS_OFFLINE"] = "1"
  os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

  for name in ("bitsandbytes", "cv2"):
    if name not in sys.modules:
      sys.modules[name] = _stub_module(name)

  if "ideogram4" not in sys.modules:
    pkg = types.ModuleType("ideogram4")
    pkg.__path__ = [pkg_dir]  # a namespace-like package: __init__.py is not executed
    pkg.__package__ = "ideogram4"
    sys.modules["ideogram4"] = pkg

  pipeline = importlib.import_module("ideogram4.pipeline_ideogram4_6")
  modeling = importlib.import_module("ideogram4.modeling_ideogram4_6")
  constants = importlib.import_module("ideogram4.constants")
  latent_norm = importlib.import_module("ideogram4.latent_norm")
  scheduler = importlib.import_module("ideogram4.scheduler")
  sampler_configs = importlib.import_module("ideogram4.sampler_configs")
  autoencoder = importlib.import_module("ideogram4.autoencoder")
  caption_verifier = importlib.import_module("ideogram4.caption_verifier")

  for attr in ("AutoConfig", "AutoModel", "AutoTokenizer"):
    current = getattr(pipeline, attr)
    if not isinstance(current, _NoRemoteCode):
      setattr(pipeline, attr, _NoRemoteCode(current))

  check_forbidden()
  return types.SimpleNamespace(
    pipeline=pipeline,
    modeling=modeling,
    constants=constants,
    latent_norm=latent_norm,
    scheduler=scheduler,
    sampler_configs=sampler_configs,
    autoencoder=autoencoder,
    caption_verifier=caption_verifier,
    src_dir=src_dir,
  )


def check_forbidden() -> None:
  loaded = [m for m in FORBIDDEN_MODULES if m in sys.modules]
  if loaded:
    raise RuntimeError(f"forbidden modules were imported: {loaded}")


def official_commit(src_dir: str) -> str:
  """HEAD of the official checkout (read from .git without running git)."""
  root = os.path.dirname(os.path.abspath(src_dir))
  head_path = os.path.join(root, ".git", "HEAD")
  try:
    head = open(head_path).read().strip()
  except OSError:
    return "unknown"
  if head.startswith("ref: "):
    ref = head[5:]
    try:
      return open(os.path.join(root, ".git", ref)).read().strip()
    except OSError:
      packed = os.path.join(root, ".git", "packed-refs")
      for line in open(packed):
        if line.strip().endswith(ref):
          return line.split()[0]
      return "unknown"
  return head
