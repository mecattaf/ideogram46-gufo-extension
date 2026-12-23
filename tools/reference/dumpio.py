"""Stage-dump writer and reader (format ideogram46-stage-dump/1, docs/MODEL-CONTRACTS.md).

One directory per case: `<name>.npy` files (NumPy .npy v1.0, little-endian,
C order: float32 `<f4`, int32 `<i4`, float64 `<f8` for a few exact scalars)
and one `manifest.json`:

  {"format": "ideogram46-stage-dump/1",
   "arrays": {"<name>": {"file": "<name>.npy", "dtype": "float32", "shape": [...]}},
   "notes": {"case": "A", ...}}

Non-array files (image.png) are listed with dtype "png" and an empty shape.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable

import numpy as np

FORMAT = "ideogram46-stage-dump/1"


def _to_numpy(value: Any, dtype) -> np.ndarray:
  try:
    import torch

    if isinstance(value, torch.Tensor):
      t = value.detach()
      if dtype == np.float32:
        t = t.float()
      elif dtype == np.float64:
        t = t.double()
      elif dtype == np.int32:
        t = t.to(torch.int64)
      value = t.cpu().contiguous().numpy()
  except ImportError:
    pass
  arr = np.asarray(value)
  if dtype == np.int32:
    if arr.size and (arr.min() < np.iinfo(np.int32).min or arr.max() > np.iinfo(np.int32).max):
      raise ValueError("int32 overflow in dump")
  return np.ascontiguousarray(arr.astype(np.dtype(dtype).newbyteorder("<"), copy=False))


def _file_safe(name: str) -> str:
  return "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)


class DumpWriter:
  """Writes one case directory. `include`: None for all names, else exact names or
  prefixes ending in '*'. `exclude`: the same syntax, applied after include."""

  def __init__(self, directory: str, include: Iterable[str] | None = None,
               exclude: Iterable[str] = ()) -> None:
    self.dir = directory
    os.makedirs(directory, exist_ok=True)
    self.include = list(include) if include is not None else None
    self.exclude = list(exclude)
    self.arrays: dict[str, dict] = {}
    self.notes: dict[str, Any] = {}
    self.bytes = 0

  @staticmethod
  def _match(name: str, patterns: list[str]) -> bool:
    for p in patterns:
      if p.endswith("*"):
        if name.startswith(p[:-1]):
          return True
      elif name == p:
        return True
    return False

  def wants(self, name: str) -> bool:
    if self.include is not None and not self._match(name, self.include):
      return False
    return not self._match(name, self.exclude)

  def _write(self, name: str, value: Any, dtype, label: str) -> None:
    if not self.wants(name):
      return
    arr = _to_numpy(value, dtype)
    fname = _file_safe(name) + ".npy"
    path = os.path.join(self.dir, fname)
    np.save(path, arr, allow_pickle=False)
    self.arrays[name] = {"file": fname, "dtype": label, "shape": [int(d) for d in arr.shape]}
    self.bytes += arr.nbytes

  def f32(self, name: str, value: Any) -> None:
    self._write(name, value, np.float32, "float32")

  def f64(self, name: str, value: Any) -> None:
    self._write(name, value, np.float64, "float64")

  def i32(self, name: str, value: Any) -> None:
    self._write(name, value, np.int32, "int32")

  def file(self, name: str, filename: str, kind: str) -> None:
    self.arrays[name] = {"file": filename, "dtype": kind, "shape": []}

  def note(self, key: str, value: Any) -> None:
    self.notes[key] = value

  def close(self) -> None:
    manifest = {"format": FORMAT, "arrays": dict(sorted(self.arrays.items())), "notes": self.notes}
    tmp = os.path.join(self.dir, "manifest.json.tmp")
    with open(tmp, "w") as f:
      json.dump(manifest, f, indent=1, sort_keys=False)
      f.write("\n")
    os.replace(tmp, os.path.join(self.dir, "manifest.json"))


class DumpCase:
  """Reads one case directory written by DumpWriter or by the extension's StageDump."""

  def __init__(self, directory: str) -> None:
    self.dir = directory
    with open(os.path.join(directory, "manifest.json")) as f:
      self.manifest = json.load(f)
    if self.manifest.get("format") != FORMAT:
      raise ValueError(f"{directory}: unexpected format {self.manifest.get('format')!r}")
    self.arrays = self.manifest.get("arrays", {})
    self.notes = self.manifest.get("notes", {})

  def has(self, name: str) -> bool:
    return name in self.arrays

  def path(self, name: str) -> str:
    return os.path.join(self.dir, self.arrays[name]["file"])

  def read(self, name: str) -> np.ndarray:
    entry = self.arrays[name]
    if entry.get("dtype") == "png":
      raise ValueError(f"{name} is an image; use read_image")
    return np.load(self.path(name), allow_pickle=False)

  def note(self, key: str, default: Any = None) -> Any:
    return self.notes.get(key, default)
