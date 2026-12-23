#!/usr/bin/env python3
"""G13: exercise the installed ideogram46 module through `gufo serve image`.

Starts one `gufo serve image` on a private loopback port with Gufo's own server
lifecycle (tools/gufo/model_bench/servers.py of the pinned Gufo checkout,
checked by SHA-256), then:

  1. lists /v1/models and requires the served model id;
  2. generates the main request (prompt, size, seed and steps of a fixture
     case) and compares the PNG with `ideogram46_parity sample` for the same
     case: max abs diff 0, or PSNR >= 50 dB (the report names the reason);
  3. repeats the main request (same seed) and requires identical bytes, and
     checks the defaults (omitted size gives 1024x1024, omitted steps equal
     steps 12);
  4. sends each bad request of the G13 list (negative_prompt,
     guidance_scale 4, size 1000x1000) plus the extension's own rejections
     (prompt over 2,048 tokens, 8:1 aspect, steps 1, a start image, a
     transparent background, and an edit whose 2560x2560 reference is outside
     the 0.1.0 reference envelope), requires HTTP 400 for each, and then a
     valid request that must return 200 with the same bytes as before (edits
     are served, so G13's "/v1/images/edits without edits" case does not
     apply; tools/edit_check.py checks a valid edit);
  5. optionally renders the task-quality captions (tests/fixtures/
     task-quality.json) and saves each PNG for an agent to read;
  6. stops the server, requires exit status 0, and reads the per-request
     timings (prompt_ms, denoise_ms, vae_ms, total_ms) from the server log.

Needs numpy and Pillow. Run on the GPU host inside the GPU kit; writes a new
output directory with report.json, the PNGs and the server log.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

GUFO_REVISION = "6162ae2b8e6a1368fa421eddf60ecca300c2869d"
GUFO_HARNESS_FILES = {
    "tools/gufo/model_bench/servers.py": "5f90d9cb5973004f17d593d6d431f6fbf5eec5df79ea04c5155f7ea6b2bcf4ff",
}
PSNR_FLOOR_DB = 50.0
TIMEOUT_S = 1800


def psnr_and_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, int, float]:
    if a.shape != b.shape:
        raise ValueError(f"image shapes differ: {a.shape} vs {b.shape}")
    d = a.astype(np.int32) - b.astype(np.int32)
    mse = float(np.mean(d.astype(np.float64) ** 2))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
    return psnr, int(np.abs(d).max()), float(np.abs(d).mean())


def rgb(png: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(png)) as image:
        return np.asarray(image.convert("RGB"))


def multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = "ideogram46-" + uuid.uuid4().hex
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n".encode())
        out.write(value.encode() + b"\r\n")
    for name, (filename, data, media) in files.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                  f"filename=\"{filename}\"\r\nContent-Type: {media}\r\n\r\n".encode())
        out.write(data + b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gufo-checkout", type=Path, required=True, help="Gufo source at the pinned revision")
    parser.add_argument("--gufo-bin", type=Path, required=True)
    parser.add_argument("--extensions-dir", type=Path, required=True, help="module store (GUFO_EXTENSIONS_DIR)")
    parser.add_argument("--home", type=Path, required=True, help="HOME for the server process")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--served-name", default="ideogram-4.6-dev")
    parser.add_argument("--prompts", type=Path, required=True, help="tests/fixtures/prompts.json")
    parser.add_argument("--case", default="B", help="fixture case of the main request")
    parser.add_argument("--parity-image", type=Path, required=True,
                        help="image.png of `ideogram46_parity sample --case <case>` (seeded noise, no --ref)")
    parser.add_argument("--quality", type=Path, help="task-quality captions (tests/fixtures/task-quality.json)")
    parser.add_argument("--attention", help="pass --ideogram46-attention to the server (default: none)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("--out must be a new directory")
    for relative, expected in GUFO_HARNESS_FILES.items():
        if hashlib.sha256((args.gufo_checkout / relative).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"requires unchanged Gufo {GUFO_REVISION}: {relative}")
    sys.path.insert(0, str(args.gufo_checkout / "tools"))
    from gufo.model_bench.servers import Server  # noqa: E402  (the pinned Gufo harness)

    case = json.loads(args.prompts.read_text())["cases"][args.case]
    main_body = {"model": args.served_name, "prompt": case["prompt"],
                 "size": f"{case['width']}x{case['height']}", "seed": case["seed"], "steps": case["steps"]}
    small_body = {"model": args.served_name, "prompt": "A small blue ceramic teapot on a wooden table",
                  "size": "512x512", "seed": 3, "steps": 2}
    parity_png = args.parity_image.read_bytes()
    args.out.mkdir(parents=True)
    report: dict = {
        "schema": "ideogram46.serving-check.v1", "gate": "G13", "status": "running",
        "gufo_revision": GUFO_REVISION, "harness_files_sha256": GUFO_HARNESS_FILES,
        "served_name": args.served_name, "attention_option": args.attention or "(default)",
        "main_request": {k: v for k, v in main_body.items() if k != "prompt"} | {"case": args.case},
        "parity_image_sha256": hashlib.sha256(parity_png).hexdigest(),
        "requests": [], "checks": {}, "rejections": {}, "quality": [],
    }

    def save() -> None:
        tmp = args.out / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out / "report.json")

    def require(value: bool, label: str) -> None:
        report["checks"][label] = bool(value)
        save()
        if not value:
            raise AssertionError(label)

    def call(server, label: str, path: str, body: bytes, content_type: str) -> tuple[int, dict | None, str]:
        req = urllib.request.Request(server.base_url + path, data=body, headers={"Content-Type": content_type})
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as response:
                status, text = response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            status, text = error.code, error.read().decode(errors="replace")
        seconds = time.perf_counter() - start
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        entry = {"label": label, "path": path, "status": status, "client_s": round(seconds, 3)}
        if status != 200:
            entry["error"] = payload.get("error") if isinstance(payload, dict) else text[:400]
        report["requests"].append(entry)
        save()
        return status, payload, text

    def generate(server, label: str, body: dict) -> tuple[int, bytes | None]:
        status, payload, _ = call(server, label, "/v1/images/generations", json.dumps(body).encode(),
                                  "application/json")
        png = None
        if status == 200 and payload:
            png = base64.b64decode(payload["data"][0]["b64_json"])
            report["requests"][-1]["png_sha256"] = hashlib.sha256(png).hexdigest()
            save()
        return status, png

    env = {"GUFO_EXTENSIONS_DIR": str(args.extensions_dir), "HOME": str(args.home)}
    # The server must not see a Python or torch library path of the caller.
    for key in ("LD_LIBRARY_PATH", "PYTHONPATH", "LD_PRELOAD"):
        os.environ.pop(key, None)
    server = Server([], "/ready", args.out / "server.log", env=env)
    server.command = [str(args.gufo_bin), "serve", "image", "--model", str(args.model_dir),
                      "--served-model-name", args.served_name, "--host", "127.0.0.1",
                      "--port", str(server.port)]
    if args.attention:
        server.command += ["--ideogram46-attention", args.attention]
    report["server_command"] = [Path(server.command[0]).name] + server.command[1:]
    report["server_command"][4] = "<model dir>"
    save()
    try:
        with server:
            report["ready_s"] = round(server.ready_seconds or 0.0, 3)
            with urllib.request.urlopen(server.base_url + "/v1/models", timeout=30) as response:
                models = json.load(response)
            report["v1_models"] = models
            require(any(row.get("id") == args.served_name for row in models.get("data", [])),
                    "model_listed")

            status, served = generate(server, "main", main_body)
            require(status == 200 and served is not None, "main_request_200")
            (args.out / "served.png").write_bytes(served)
            psnr, max_abs, mean_abs = psnr_and_diff(rgb(served), rgb(parity_png))
            report["main_vs_parity"] = {"psnr_db": psnr if psnr != float("inf") else "inf",
                                        "max_abs": max_abs, "mean_abs": mean_abs,
                                        "bytes_identical": served == parity_png}
            if max_abs != 0:
                report["main_vs_parity"]["note"] = ("not bit-identical; the PSNR floor applies. The serve path "
                                                    "runs the module build, the parity driver the in-tree build.")
            require(max_abs == 0 or psnr >= PSNR_FLOOR_DB, "main_matches_parity_sample")

            status, again = generate(server, "main-repeat", main_body)
            require(status == 200 and again == served, "main_repeat_identical")

            status, small = generate(server, "valid-small", small_body)
            require(status == 200 and small is not None, "valid_small_200")

            # Defaults: omitted size is 1024x1024; omitted steps equal steps 12.
            status, auto_size = generate(server, "default-size", {k: v for k, v in small_body.items()
                                                                  if k != "size"})
            require(status == 200 and auto_size is not None and
                    Image.open(io.BytesIO(auto_size)).size == (1024, 1024), "omitted_size_is_1024x1024")
            twelve = small_body | {"steps": 12}
            status, explicit = generate(server, "steps-12", twelve)
            status_default, implicit = generate(server, "steps-default",
                                                {k: v for k, v in twelve.items() if k != "steps"})
            require(status == 200 and status_default == 200 and explicit == implicit,
                    "omitted_steps_equal_steps_12")
            buf = io.BytesIO()
            Image.new("RGB", (512, 512), (40, 90, 160)).save(buf, format="PNG")
            reference_png = buf.getvalue()
            buf = io.BytesIO()
            Image.new("RGB", (2560, 2560), (40, 90, 160)).save(buf, format="PNG")
            large_reference_png = buf.getvalue()
            long_prompt = " ".join(["lantern"] * 2100)
            bad = [
                ("negative_prompt", "generations", main_body | {"negative_prompt": "blurry, low quality",
                                                                 "size": "512x512", "steps": 2}),
                ("guidance_scale_4", "generations", main_body | {"guidance_scale": 4, "size": "512x512",
                                                                  "steps": 2}),
                ("size_1000x1000", "generations", main_body | {"size": "1000x1000", "steps": 2}),
                ("edit_reference_2560x2560", "edits", None),
                ("prompt_over_2048_tokens", "generations", small_body | {"prompt": long_prompt}),
                ("aspect_8_to_1", "generations", small_body | {"size": "2048x256"}),
                ("steps_1", "generations", small_body | {"steps": 1}),
                ("start_image_in_json", "generations", small_body | {
                    "image": "data:image/png;base64," + base64.b64encode(reference_png).decode()}),
                ("background_transparent", "generations", small_body | {"background": "transparent"}),
            ]
            for label, route, body in bad:
                if route == "edits":
                    data, ctype = multipart({"model": args.served_name, "prompt": small_body["prompt"],
                                             "size": "512x512"},
                                            {"image": ("reference.png", large_reference_png, "image/png")})
                    status, payload, _ = call(server, label, "/v1/images/edits", data, ctype)
                else:
                    status, payload, _ = call(server, label, "/v1/images/generations",
                                              json.dumps(body).encode(), "application/json")
                after_status, after_png = generate(server, f"valid-after-{label}", small_body)
                report["rejections"][label] = {
                    "status": status, "error": report["requests"][-2].get("error"),
                    "next_valid_status": after_status, "next_valid_identical": after_png == small}
                require(status == 400, f"{label}_returns_400")
                require(after_status == 200 and after_png == small, f"{label}_next_valid_200")

            if args.quality:
                quality = json.loads(args.quality.read_text())
                (args.out / "quality").mkdir()
                for item in quality["captions"]:
                    body = {"model": args.served_name, "prompt": item["prompt"],
                            "size": f"{item['width']}x{item['height']}", "seed": item["seed"],
                            "steps": item.get("steps", 12)}
                    status, png = generate(server, f"quality-{item['id']}", body)
                    entry = {"id": item["id"], "status": status, "expected_strings": item["strings"]}
                    if png is not None:
                        (args.out / "quality" / f"{item['id']}.png").write_bytes(png)
                        entry["png_sha256"] = hashlib.sha256(png).hexdigest()
                    report["quality"].append(entry)
                    save()
                require(all(q["status"] == 200 for q in report["quality"]), "quality_requests_200")
            require(server.process.poll() is None, "server_alive_before_stop")
        report["server_exit_status"] = server.process.returncode
        require(server.process.returncode == 0, "server_exit_zero")

        # Per-request timings from the server's own log line (image_service.cpp).
        pattern = re.compile(r"event=generated .*?size=(\d+x\d+).*? steps=(\d+).*?prompt_ms=([\d.]+) "
                             r"denoise_ms=([\d.]+) vae_ms=([\d.]+) total_ms=([\d.]+)")
        timings = [dict(zip(("size", "steps", "prompt_ms", "denoise_ms", "vae_ms", "total_ms"), m.groups()))
                   for m in pattern.finditer((args.out / "server.log").read_text(errors="replace"))]
        ok_labels = [r["label"] for r in report["requests"]
                     if r["status"] == 200 and r["path"] == "/v1/images/generations"]
        report["server_timings"] = [{"label": label, **t} for label, t in zip(ok_labels, timings)]
        require(len(timings) == len(ok_labels), "server_logged_every_generated_image")
        report["status"] = "pass"
    except BaseException as error:  # record the failure, then re-raise
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise
    save()
    print(json.dumps({"status": report["status"], "checks": report["checks"],
                      "main_vs_parity": report["main_vs_parity"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
