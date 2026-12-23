#!/usr/bin/env python3
"""WP10: one edit request through `gufo serve image` with the installed module.

Starts `gufo serve image` on a free loopback port (clean environment: PATH,
HOME, GUFO_EXTENSIONS_DIR only), waits for /ready, then:
  1. POST /v1/images/edits (multipart: image[], prompt, size, seed) with the
     case's reference images; requires 200 and a PNG of the requested size;
  2. compares that PNG with the parity driver's image of the same request
     (--parity-png), reporting max abs diff and PSNR (with a seed the serve
     path draws TorchRandn noise, which equals the reference's CPU-generator
     noise that the parity run replays, so identical images are expected);
  3. POST /v1/images/edits with size 1000x1000 (not a multiple of 32);
     requires 400, then repeats request 1 and requires 200;
  4. stops the server (SIGINT) and requires exit status 0.
Writes report.json, served.png and server.log into --out. Exit 0 = all passed.
"""
import argparse
import base64
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def multipart(fields: dict, files: list) -> tuple:
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n".encode())
        out.write(str(value).encode() + b"\r\n")
    for name, filename, data in files:
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                  f"filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n".encode())
        out.write(data + b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def post(url: str, body: bytes, ctype: str, timeout: float = 1800) -> tuple:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read())
        except Exception:  # noqa: BLE001
            payload = None
        return e.code, payload, time.monotonic() - t0


def rgb(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.int16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gufo-bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--extensions-dir", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--prompts", required=True, help="tests/fixtures/prompts.json")
    ap.add_argument("--case", default="D")
    ap.add_argument("--ref-root", required=True, help="reference dump root (case references are relative)")
    ap.add_argument("--parity-png", help="image of the same request from `ideogram46_parity sample`")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    case = json.loads(Path(args.prompts).read_text())["cases"][args.case]
    images = [(Path(args.ref_root) / r).read_bytes() for r in case["references"]]
    size = f"{case['width']}x{case['height']}"
    fields = {"model": "ideogram-4.6-dev", "prompt": case["prompt"], "size": size, "seed": case["seed"]}
    files = [("image[]", f"ref{i}.png", data) for i, data in enumerate(images)]
    report = {"case": args.case, "size": size, "seed": case["seed"], "references": len(images), "checks": {}}
    ok = True

    def check(name: str, value: bool, **extra) -> None:
        nonlocal ok
        report["checks"][name] = {"pass": bool(value), **extra}
        ok = ok and bool(value)
        print(f"edit_check: {name}: {'pass' if value else 'FAIL'} {extra}", flush=True)

    port = free_port()
    env = {"PATH": "/run/current-system/sw/bin:/usr/bin:/bin", "HOME": args.home,
           "GUFO_EXTENSIONS_DIR": args.extensions_dir}
    cmd = [args.gufo_bin, "serve", "--host", "127.0.0.1", "--port", str(port), "image",
           "--model", args.model_dir, "--served-model-name", "ideogram-4.6-dev"]
    report["server_command"] = ["gufo"] + cmd[1:8] + ["<model dir>"] + cmd[9:]
    base = f"http://127.0.0.1:{port}"
    log = open(out / "server.log", "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 900 and proc.poll() is None:
            try:
                with urllib.request.urlopen(base + "/ready", timeout=5) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1)
        report["ready_s"] = round(time.monotonic() - t0, 2)
        check("ready", ready)
        if not ready:
            return 1
        body, ctype = multipart(fields, files)
        status, payload, secs = post(base + "/v1/images/edits", body, ctype)
        report["edit_s"] = round(secs, 2)
        served = None
        if status == 200 and payload and payload.get("data"):
            served = base64.b64decode(payload["data"][0]["b64_json"])
            (out / "served.png").write_bytes(served)
        check("edit_200", status == 200 and served is not None, status=status,
              error=None if status == 200 else payload)
        if served is not None:
            im = Image.open(io.BytesIO(served))
            check("edit_size", im.size == (case["width"], case["height"]), got=list(im.size))
            if args.parity_png and Path(args.parity_png).exists():
                a, b = rgb(served), rgb(Path(args.parity_png).read_bytes())
                if a.shape == b.shape:
                    d = np.abs(a - b)
                    mse = float(np.mean((a - b).astype(np.float64) ** 2))
                    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
                    report["served_vs_parity"] = {"max_abs": int(d.max()), "mean_abs": float(d.mean()),
                                                  "psnr_db": psnr if np.isfinite(psnr) else "inf"}
                    print(f"edit_check: served vs parity: {report['served_vs_parity']}", flush=True)
        bad, bctype = multipart({**fields, "size": "1000x1000"}, files)
        status, payload, _ = post(base + "/v1/images/edits", bad, bctype)
        check("bad_size_400", status == 400, status=status, error=payload)
        status, payload, secs = post(base + "/v1/images/edits", body, ctype)
        again = None
        if status == 200 and payload and payload.get("data"):
            again = base64.b64decode(payload["data"][0]["b64_json"])
        check("valid_after_400", status == 200 and again is not None, status=status, seconds=round(secs, 2))
        if again is not None and served is not None:
            report["repeat_identical"] = again == served
        check("server_alive", proc.poll() is None)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()
        report["server_exit_status"] = proc.returncode
        (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    check("server_exit_zero", proc.returncode == 0, status=proc.returncode)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
