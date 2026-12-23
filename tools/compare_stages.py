#!/usr/bin/env python3
"""Compare extension stage dumps with reference dumps under the frozen gates.

Reads the thresholds from tests/gates.json, compares the dumps named by one
gate's checks between a reference case directory and an extension case
directory (format ideogram46-stage-dump/1, docs/MODEL-CONTRACTS.md) and writes
docs/artifacts/parity-<gate>.json. Needs Python 3.10+ and numpy; PNG files
are decoded by a small built-in reader (8-bit, non-interlaced) or by Pillow
when it is installed.

  compare_stages.py --gate G7 --ref REF_ROOT/A --ext EXT_ROOT/A --case A
  compare_stages.py --gate G5 --ref-root REF_ROOT --ext-root EXT_ROOT       # the gate's cases
  compare_stages.py --gate G5 --mode spread --ref-root FP32_ROOT --ext-root BF16_ROOT
  compare_stages.py --gate G11 ... --manual text_reads_same:A=pass:"both read GARDEN FESTIVAL"
  compare_stages.py --self-test

--mode spread measures the reference's own spread (ref = FP32 CPU oracle
dumps, ext = BF16 GPU reference dumps) and writes spread-<gate>.json;
--spread FILE (parity mode) adds, for every failed check, the restate limit
of tests/gates.json (twice the spread) and whether the measured error is
within it. The restating decision itself is recorded in docs/QUALITY.md.

Exit codes: 0 every computed check passed (or spread recorded), 1 a check
failed, 2 usage error, 3 a dump was missing (status "incomplete").
Absolute paths are never written into the artifact.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GATES = os.path.join(REPO, "tests", "gates.json")
DEFAULT_ARTIFACTS = os.path.join(REPO, "docs", "artifacts")
DUMP_FORMAT = "ideogram46-stage-dump/1"
SAFE_NOTE_KEYS = ("case", "name", "kind", "seed", "width", "height", "steps", "n_text", "n_ref", "n_img",
                  "cond_len", "seq_len", "official_commit", "model_revision", "capture_code_commit", "commit",
                  "git_commit", "attention", "dtype", "torch", "device", "vae_sdpa", "noise", "oracle")
IMAGE_METRICS = ("psnr_u8", "mean_abs_u8", "max_abs_u8")


# ---- dump reading ---------------------------------------------------------------------------
class Case:
  def __init__(self, directory: str) -> None:
    self.dir = directory
    with open(os.path.join(directory, "manifest.json")) as f:
      m = json.load(f)
    if m.get("format") != DUMP_FORMAT:
      raise ValueError(f"{os.path.basename(directory)}: manifest format {m.get('format')!r}")
    self.arrays = m.get("arrays", {})
    self.notes = m.get("notes", {})

  def has(self, name: str) -> bool:
    return name in self.arrays and os.path.exists(os.path.join(self.dir, self.arrays[name]["file"]))

  def read(self, name: str) -> np.ndarray:
    return np.load(os.path.join(self.dir, self.arrays[name]["file"]), allow_pickle=False)

  def image(self, name: str) -> np.ndarray:
    return read_png(os.path.join(self.dir, self.arrays[name]["file"]))

  def note_int(self, key: str) -> int | None:
    v = self.notes.get(key)
    try:
      return int(v)
    except (TypeError, ValueError):
      return None

  def safe_notes(self) -> dict:
    return {k: self.notes[k] for k in SAFE_NOTE_KEYS if k in self.notes}


def _paeth(a: int, b: int, c: int) -> int:
  p = a + b - c
  pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
  if pa <= pb and pa <= pc:
    return a
  return b if pb <= pc else c


def read_png(path: str) -> np.ndarray:
  """8-bit PNG -> uint8 [H, W, 3] (alpha dropped, grey expanded)."""
  try:
    from PIL import Image  # type: ignore

    with Image.open(path) as im:
      return np.asarray(im.convert("RGB"), dtype=np.uint8)
  except ImportError:
    pass
  data = open(path, "rb").read()
  if data[:8] != b"\x89PNG\r\n\x1a\n":
    raise ValueError(f"{os.path.basename(path)}: not a PNG")
  pos, idat, hdr = 8, [], None
  while pos < len(data):
    (length,) = struct.unpack(">I", data[pos:pos + 4])
    kind = data[pos + 4:pos + 8]
    body = data[pos + 8:pos + 8 + length]
    pos += 12 + length
    if kind == b"IHDR":
      hdr = struct.unpack(">IIBBBBB", body)
    elif kind == b"IDAT":
      idat.append(body)
    elif kind == b"IEND":
      break
  if hdr is None:
    raise ValueError("PNG without IHDR")
  w, h, depth, ctype, _comp, _filt, interlace = hdr
  channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
  if depth != 8 or channels is None or interlace != 0:
    raise ValueError(f"unsupported PNG (depth {depth}, colour type {ctype}, interlace {interlace}); install Pillow")
  raw = zlib.decompress(b"".join(idat))
  stride = w * channels
  out = np.zeros((h, stride), dtype=np.uint8)
  prev = np.zeros(stride, dtype=np.int64)
  for y in range(h):
    ft = raw[y * (stride + 1)]
    line = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=y * (stride + 1) + 1).astype(np.int64)
    if ft == 0:
      cur = line
    elif ft == 2:
      cur = (line + prev) & 255
    elif ft in (1, 3, 4):
      cur = np.zeros(stride, dtype=np.int64)
      for x in range(stride):
        a = cur[x - channels] if x >= channels else 0
        if ft == 1:
          pred = a
        elif ft == 3:
          pred = (a + prev[x]) >> 1
        else:
          c = prev[x - channels] if x >= channels else 0
          pred = _paeth(int(a), int(prev[x]), int(c))
        cur[x] = (line[x] + pred) & 255
    else:
      raise ValueError(f"bad PNG filter {ft}")
    out[y] = cur
    prev = cur
  img = out.reshape(h, w, channels)
  if channels == 1:
    img = np.repeat(img, 3, axis=2)
  elif channels == 2:
    img = np.repeat(img[:, :, :1], 3, axis=2)
  return img[:, :, :3].copy()


# ---- metrics --------------------------------------------------------------------------------
def select_rows(arr: np.ndarray, rows: str, ref_case: Case) -> np.ndarray:
  if rows in (None, "all"):
    return arr
  n_img, n_text, seq = ref_case.note_int("n_img"), ref_case.note_int("n_text"), ref_case.note_int("seq_len")
  if arr.ndim < 2:
    raise ValueError(f"rows={rows} needs a [1, L, ...] array, got shape {list(arr.shape)}")
  length = arr.shape[1]
  if rows == "image":
    if n_img is None:
      raise ValueError("reference manifest has no n_img note")
    if length == n_img:
      return arr
    if seq is not None and length != seq:
      raise ValueError(f"axis 1 is {length}, expected seq_len {seq} or n_img {n_img}")
    return arr[:, length - n_img:]
  if rows == "text":
    if n_text is None:
      raise ValueError("reference manifest has no n_text note")
    return arr[:, :n_text]
  raise ValueError(f"unknown rows selection {rows!r}")


def align(ext: np.ndarray, ref: np.ndarray) -> np.ndarray:
  if ext.shape == ref.shape:
    return ext
  if ext.size == ref.size and [d for d in ext.shape if d != 1] == [d for d in ref.shape if d != 1]:
    return ext.reshape(ref.shape)
  raise ValueError(f"shape mismatch: ext {list(ext.shape)} vs ref {list(ref.shape)}")


def array_metric(metric: str, ext: np.ndarray, ref: np.ndarray) -> float:
  if metric == "int_mismatches":
    return float(np.count_nonzero(ext.astype(np.int64) != ref.astype(np.int64)))
  e = ext.astype(np.float64).ravel()
  r = ref.astype(np.float64).ravel()
  if not np.all(np.isfinite(e)):
    return float("nan")
  if metric == "rel_l2":
    den = float(np.linalg.norm(r))
    return float(np.linalg.norm(e - r) / den) if den > 0 else float(np.linalg.norm(e - r))
  if metric == "cosine":
    den = float(np.linalg.norm(e) * np.linalg.norm(r))
    return float(np.dot(e, r) / den) if den > 0 else float("nan")
  if metric == "max_abs":
    return float(np.max(np.abs(e - r))) if e.size else 0.0
  raise ValueError(f"metric {metric} is not an array metric")


def image_metric(metric: str, ext: np.ndarray, ref: np.ndarray) -> float:
  if ext.shape != ref.shape:
    raise ValueError(f"image size mismatch: ext {list(ext.shape)} vs ref {list(ref.shape)}")
  d = ext.astype(np.float64) - ref.astype(np.float64)
  if metric == "psnr_u8":
    mse = float(np.mean(d * d))
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)
  if metric == "mean_abs_u8":
    return float(np.mean(np.abs(d)))
  if metric == "max_abs_u8":
    return float(np.max(np.abs(d)))
  raise ValueError(metric)


def compare(value: float, op: str, threshold) -> bool:
  if isinstance(value, float) and math.isnan(value):
    return False
  if op == "<=":
    return value <= threshold
  if op == ">=":
    return value >= threshold
  if op == "==":
    return value == threshold
  raise ValueError(op)


def scrub(msg: str) -> str:
  """Keep only the last component of any absolute path in a message."""
  return re.sub(r"/(?:[^\s'\"/]+/)+([^\s'\"/]+)", r"\1", msg)


def jsonable(v):
  if isinstance(v, float):
    if math.isinf(v):
      return "inf" if v > 0 else "-inf"
    if math.isnan(v):
      return "nan"
  return v


def restate_limit(metric: str, spread_value: float):
  """Twice the reference spread, expressed in the metric's own direction."""
  if spread_value is None or isinstance(spread_value, str):
    return None
  if metric in ("rel_l2", "max_abs", "mean_abs_u8", "max_abs_u8"):
    return 2.0 * spread_value
  if metric == "cosine":
    return 1.0 - 2.0 * (1.0 - spread_value)
  if metric == "psnr_u8":
    return spread_value - 10.0 * math.log10(4.0)  # twice the RMS error
  return None


# ---- gate evaluation ------------------------------------------------------------------------
def evaluate_case(gate: dict, cid: str, ref: Case, ext: Case, manual: dict, spread: dict | None) -> list[dict]:
  results = []
  for check in gate["checks"]:
    cases = check.get("cases")
    if cases and cid not in cases:
      continue
    dumps = check.get("dumps")
    if not dumps:
      results.append({"id": check["id"], "metric": check.get("metric"), "status": "external",
                      "note": gate.get("checked_by", "not computed from dumps")})
      continue
    for name in dumps:
      entry = {"id": check["id"], "dump": name, "rows": check.get("rows", "all")}
      subs = check.get("any_of") or [{"metric": check["metric"], "op": check["op"], "threshold": check["threshold"]}]
      if check.get("metric") == "agent_read":
        key = f"{check['id']}:{cid}"
        entry.update(metric="agent_read", op=check["op"], threshold=check["threshold"])
        if key in manual:
          ok, note = manual[key]
          entry.update(value=ok, status="pass" if ok else "fail", note=note)
        else:
          entry.update(status="manual-pending", note="an agent reads both images and records the result with --manual")
        results.append(entry)
        continue
      if not ref.has(name) or not ext.has(name):
        missing = [side for side, c in (("ref", ref), ("ext", ext)) if not c.has(name)]
        entry.update(metric=subs[0]["metric"], status="missing", missing=missing)
        results.append(entry)
        continue
      try:
        values = []
        if subs[0]["metric"] in IMAGE_METRICS:
          ri, ei = ref.image(name), ext.image(name)
          for s in subs:
            values.append(image_metric(s["metric"], ei, ri))
          entry["shape"] = list(ri.shape)
        else:
          ra = select_rows(ref.read(name), entry["rows"], ref)
          ea = select_rows(align(ext.read(name), ref.read(name)), entry["rows"], ref)
          for s in subs:
            values.append(array_metric(s["metric"], ea, ra))
          entry["shape"] = list(ra.shape)
        passes = [compare(v, s["op"], s["threshold"]) for v, s in zip(values, subs)]
        if len(subs) == 1:
          entry.update(metric=subs[0]["metric"], op=subs[0]["op"], threshold=subs[0]["threshold"],
                       value=jsonable(values[0]))
        else:
          entry["any_of"] = [{"metric": s["metric"], "op": s["op"], "threshold": s["threshold"],
                              "value": jsonable(v), "pass": p} for s, v, p in zip(subs, values, passes)]
        entry["status"] = "pass" if any(passes) else "fail"
        if spread and len(subs) == 1:
          sp = spread.get(cid, {}).get(f"{check['id']}:{name}")
          if sp is None:
            # A spread measured on another case of the same stage still informs the rule.
            for other in spread.values():
              if f"{check['id']}:{name}" in other:
                sp = other[f"{check['id']}:{name}"]
                break
          if sp is not None:
            lim = restate_limit(subs[0]["metric"], sp)
            entry["spread"] = jsonable(sp)
            entry["restate_limit"] = jsonable(lim)
            if lim is not None and entry["status"] == "fail":
              entry["within_restate_limit"] = compare(values[0], subs[0]["op"], lim)
      except Exception as e:  # noqa: BLE001
        entry.update(metric=subs[0]["metric"], status="error", error=scrub(str(e)))
      results.append(entry)
  return results


def gate_status(cases: dict, mode: str) -> str:
  statuses = [c["status"] for case in cases.values() for c in case["checks"] if c["status"] != "external"]
  if mode == "spread":
    return "recorded" if statuses and all(s in ("pass", "fail") for s in statuses) else "incomplete"
  if any(s in ("fail", "error") for s in statuses):
    return "fail"
  if any(s == "missing" for s in statuses) or not statuses:
    return "incomplete"
  if any(s == "manual-pending" for s in statuses):
    return "pending-manual"
  return "pass"


def load_spread(paths: list[str]) -> dict:
  merged: dict = {}
  for p in paths:
    data = json.load(open(p))
    for cid, case in data.get("cases", {}).items():
      for c in case["checks"]:
        if "value" in c and "dump" in c:
          v = c["value"]
          merged.setdefault(cid, {})[f"{c['id']}:{c['dump']}"] = float(v) if not isinstance(v, str) else None
  return merged


def parse_manual(items: list[str]) -> dict:
  out = {}
  for item in items or []:
    key, _, rest = item.partition("=")
    verdict, _, note = rest.partition(":")
    if verdict not in ("pass", "fail") or ":" not in key:
      raise SystemExit(f"--manual expects check:case=pass|fail[:note], got {item!r}")
    out[key] = (verdict == "pass", note)
  return out


def run(args) -> int:
  gates_raw = open(args.gates, "rb").read()
  gates = json.loads(gates_raw)
  gate = gates["gates"].get(args.gate)
  if gate is None:
    print(f"unknown gate {args.gate}", file=sys.stderr)
    return 2
  pairs: list[tuple[str, str, str]] = []
  if args.ref and args.ext:
    cid = args.case or Case(args.ref).notes.get("case") or "?"
    pairs.append((cid, args.ref, args.ext))
  elif args.ref_root and args.ext_root:
    cases = args.cases.split(",") if args.cases else gate.get("cases", [])
    for cid in cases:
      pairs.append((cid, os.path.join(args.ref_root, cid), os.path.join(args.ext_root, cid)))
  else:
    print("give --ref and --ext, or --ref-root and --ext-root", file=sys.stderr)
    return 2
  manual = parse_manual(args.manual)
  spread = load_spread(args.spread) if args.spread else None
  out_path = args.out or os.path.join(DEFAULT_ARTIFACTS, f"{'spread' if args.mode == 'spread' else 'parity'}-{args.gate}.json")
  report = {}
  if args.merge and os.path.exists(out_path):
    report = json.load(open(out_path))
  report.update({
    "format": "ideogram46-parity/1",
    "gate": args.gate,
    "stage": gate.get("stage"),
    "what": gate.get("what"),
    "mode": args.mode,
    "evidence": args.label,
    "gates_json_sha256": hashlib.sha256(gates_raw).hexdigest(),
    "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
  })
  if args.commit:
    report["commit"] = args.commit
  if args.kit_out:
    report["kit_out"] = os.path.basename(os.path.normpath(args.kit_out))
  if args.note:
    report["note"] = args.note
  report.setdefault("cases", {})
  rc_missing = False
  for cid, ref_dir, ext_dir in pairs:
    try:
      ref, ext = Case(ref_dir), Case(ext_dir)
    except (OSError, ValueError) as e:
      report["cases"][cid] = {"checks": [{"id": "load", "status": "missing", "error": scrub(str(e))}]}
      rc_missing = True
      continue
    checks = evaluate_case(gate, cid, ref, ext, manual, spread)
    report["cases"][cid] = {"ref_notes": ref.safe_notes(), "ext_notes": ext.safe_notes(), "checks": checks}
  report["status"] = gate_status(report["cases"], args.mode)
  if args.mode == "parity":
    report["thresholds_from"] = "tests/gates.json (frozen)"
  os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
  with open(out_path, "w") as f:
    json.dump(report, f, indent=1)
    f.write("\n")
  for cid, case in report["cases"].items():
    for c in case["checks"]:
      val = c.get("value", c.get("any_of", ""))
      print(f"{args.gate} {cid} {c['id']:<18} {c.get('dump', ''):<22} {c.get('rows', ''):<6} "
            f"{c.get('metric', ''):<14} {json.dumps(val)} {c.get('op', '')} {c.get('threshold', '')} -> {c['status']}"
            + (f" (restate limit {c['restate_limit']}, within: {c.get('within_restate_limit')})" if "restate_limit" in c and c["status"] == "fail" else "")
            + (f" [{c['error']}]" if "error" in c else ""))
  print(f"{args.gate} status: {report['status']} -> {os.path.relpath(out_path, REPO) if out_path.startswith(REPO) else os.path.basename(out_path)}")
  if report["status"] in ("pass", "recorded", "pending-manual"):
    return 0
  if report["status"] == "incomplete" or rc_missing:
    return 3
  return 1


# ---- self test ------------------------------------------------------------------------------
def _write_case(d: str, arrays: dict, notes: dict, png: np.ndarray | None = None) -> None:
  os.makedirs(d, exist_ok=True)
  entries = {}
  for name, arr in arrays.items():
    fn = name + ".npy"
    np.save(os.path.join(d, fn), arr)
    entries[name] = {"file": fn, "dtype": str(arr.dtype), "shape": list(arr.shape)}
  if png is not None:
    _write_png(os.path.join(d, "image.png"), png)
    entries["image.png"] = {"file": "image.png", "dtype": "png", "shape": []}
  json.dump({"format": DUMP_FORMAT, "arrays": entries, "notes": notes}, open(os.path.join(d, "manifest.json"), "w"))


def _write_png(path: str, img: np.ndarray) -> None:
  h, w, _ = img.shape
  raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

  def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

  with open(path, "wb") as f:
    f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def self_test() -> int:
  rng = np.random.default_rng(0)
  gates = {"gates": {
    "GX": {"stage": "t", "cases": ["A"], "checks": [
      {"id": "rel", "dumps": ["x"], "rows": "image", "metric": "rel_l2", "op": "<=", "threshold": 0.01},
      {"id": "cos", "dumps": ["x"], "rows": "all", "metric": "cosine", "op": ">=", "threshold": 0.9995},
      {"id": "ints", "dumps": ["p"], "metric": "int_mismatches", "op": "==", "threshold": 0},
      {"id": "img", "dumps": ["image.png"], "metric": "psnr_u8", "op": ">=", "threshold": 40.0},
      {"id": "eq", "dumps": ["image.png"], "any_of": [{"metric": "max_abs_u8", "op": "==", "threshold": 0},
                                                       {"metric": "psnr_u8", "op": ">=", "threshold": 50.0}]},
      {"id": "read", "dumps": ["image.png"], "metric": "agent_read", "op": "==", "threshold": True},
      {"id": "http", "metric": "http_status", "op": "==", "threshold": 400}]}}}
  failures = []
  with tempfile.TemporaryDirectory() as tmp:
    gpath = os.path.join(tmp, "gates.json")
    json.dump(gates, open(gpath, "w"))
    x = rng.standard_normal((1, 10, 8)).astype(np.float32)
    p = np.arange(12, dtype=np.int32).reshape(4, 3)
    img = rng.integers(0, 256, (16, 12, 3), dtype=np.uint8)
    notes = {"case": "A", "n_img": 6, "n_text": 4, "seq_len": 10}
    _write_case(os.path.join(tmp, "ref", "A"), {"x": x, "p": p}, notes, img)
    # ext: noise only on the text rows (image rows exact), batch dim dropped, ints equal, one pixel off by 1.
    xe = x.copy()
    xe[:, :4] += 0.5
    img2 = img.copy()
    img2[0, 0, 0] = (int(img2[0, 0, 0]) + 1) % 256
    _write_case(os.path.join(tmp, "ext", "A"), {"x": xe[0], "p": p}, {"case": "A"}, img2)
    if read_png(os.path.join(tmp, "ref", "A", "image.png")).tolist() != img.tolist():
      failures.append("png round trip")
    out = os.path.join(tmp, "out.json")
    ns = argparse.Namespace(gates=gpath, gate="GX", ref=None, ext=None, case=None, ref_root=os.path.join(tmp, "ref"),
                            ext_root=os.path.join(tmp, "ext"), cases=None, manual=["read:A=pass:same"], spread=None,
                            out=out, merge=False, mode="parity", label="cpu-tested", commit=None, kit_out=None, note=None)
    rc = run(ns)
    rep = json.load(open(out))
    by = {c["id"]: c for c in rep["cases"]["A"]["checks"]}
    expect = {"rel": "pass", "cos": "fail", "ints": "pass", "img": "pass", "eq": "pass", "read": "pass", "http": "external"}
    for k, v in expect.items():
      if by[k]["status"] != v:
        failures.append(f"{k}: {by[k]['status']} != {v}")
    if by["rel"]["value"] != 0.0:
      failures.append("rel on image rows should be 0")
    if rep["status"] != "fail" or rc != 1:
      failures.append(f"gate status {rep['status']} rc {rc}")
    if tmp in json.dumps(rep):
      failures.append("absolute path leaked into the report")
  print("self-test", "PASS" if not failures else f"FAIL {failures}")
  return 0 if not failures else 1


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                               epilog=__doc__.split("\n\n", 1)[1])
  ap.add_argument("--gate")
  ap.add_argument("--gates", default=DEFAULT_GATES)
  ap.add_argument("--ref", help="reference case directory")
  ap.add_argument("--ext", help="extension case directory")
  ap.add_argument("--case", help="case id for --ref/--ext (default: the ref manifest's case note)")
  ap.add_argument("--ref-root", help="reference root with one directory per case")
  ap.add_argument("--ext-root", help="extension root with one directory per case")
  ap.add_argument("--cases", help="comma list (default: the gate's cases)")
  ap.add_argument("--mode", choices=("parity", "spread"), default="parity")
  ap.add_argument("--spread", action="append", help="spread-<gate>.json to annotate failures with the restate limit")
  ap.add_argument("--manual", action="append", help="agent_read result: check:case=pass|fail[:note]")
  ap.add_argument("--out", help="artifact path (default docs/artifacts/<mode>-<gate>.json)")
  ap.add_argument("--merge", action="store_true", help="keep the other cases already in --out")
  ap.add_argument("--label", default="measured", help="evidence label")
  ap.add_argument("--commit", help="extension commit the ext dumps came from")
  ap.add_argument("--kit-out", help="GPU kit output directory (only its basename is recorded)")
  ap.add_argument("--note")
  ap.add_argument("--self-test", action="store_true")
  args = ap.parse_args()
  if args.self_test:
    return self_test()
  if not args.gate:
    ap.error("--gate is required")
  return run(args)


if __name__ == "__main__":
  sys.exit(main())
