#!/usr/bin/env python3
"""Time one edit request through `gufo serve image` (the "Edit, one reference" benchmark point).

Gufo's model-bench runs only generation requests for image models, so the
edit point is measured here and filed with `model-bench record --input`:

  1. starts `gufo serve image` from an installed module store on a free
     loopback port (environment: PATH, HOME, GUFO_EXTENSIONS_DIR only) and
     waits for /ready;
  2. sends `--warmup` discarded edits, then `--repetitions` timed edits of a
     fixture case (prompt, size, seed, reference images) to
     /v1/images/edits, each over HTTP, one at a time;
  3. reads each request's prompt_ms, denoise_ms, vae_ms and total_ms from the
     server's log line and takes the median of the timed requests (client
     wall time for `wall_s`);
  4. stops the server (SIGINT), requires exit status 0, and writes
     report.json plus record.json (`gufo-benchmark-record/1`, one result in
     the `single-request` suite: task "Edit, one reference").

Peak GTT (the amdgpu counter) and the server's RSS are sampled every 0.2 s
and reported in report.json only. Needs only the Python standard library.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

LINE = re.compile(r"prompt_ms=([\d.]+) denoise_ms=([\d.]+) vae_ms=([\d.]+) total_ms=([\d.]+)")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def multipart(fields: dict, files: list) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n".encode()
                     + str(value).encode() + b"\r\n")
    for name, filename, data in files:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                     f"filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def post(url: str, body: bytes, ctype: str, timeout: float = 1800) -> tuple[int, float]:
    request = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            return response.status, time.monotonic() - start
    except urllib.error.HTTPError as error:
        error.read()
        return error.code, time.monotonic() - start


class Sampler:
    """Peak GTT bytes and peak server RSS (KiB), sampled every 0.2 s."""

    def __init__(self, pid: int):
        self.pid = pid
        counters = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"))
        self.counter = Path(counters[0]) if counters else None
        self.gtt = 0
        self.rss = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                if self.counter is not None:
                    self.gtt = max(self.gtt, int(self.counter.read_text()))
                for line in Path(f"/proc/{self.pid}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        self.rss = max(self.rss, int(line.split()[1]))
            except (OSError, ValueError):
                pass
            self.stop.wait(0.2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gufo-bin", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--extensions-dir", required=True, help="module store (GUFO_EXTENSIONS_DIR)")
    parser.add_argument("--home", required=True, help="HOME for the server process")
    parser.add_argument("--prompts", type=Path, required=True, help="tests/fixtures/prompts.json")
    parser.add_argument("--case", default="D", help="fixture case with reference images")
    parser.add_argument("--ref-root", type=Path, required=True, help="directory the case's references are relative to")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    case = json.loads(args.prompts.read_text())["cases"][args.case]
    references = [(args.ref_root / r).read_bytes() for r in case["references"]]
    width, height, steps = case["width"], case["height"], case.get("steps", 12)
    fields = {"model": "ideogram-4.6-dev", "prompt": case["prompt"], "size": f"{width}x{height}",
              "seed": case["seed"]}
    if steps != 12:  # 12 is the served default
        fields["steps"] = steps
    body, ctype = multipart(fields, [("image[]", f"ref{i}.png", data) for i, data in enumerate(references)])

    port = free_port()
    env = {"PATH": "/run/current-system/sw/bin:/usr/bin:/bin", "HOME": args.home,
           "GUFO_EXTENSIONS_DIR": args.extensions_dir}
    command = [args.gufo_bin, "serve", "--host", "127.0.0.1", "--port", str(port), "image",
               "--model", args.model_dir, "--served-model-name", "ideogram-4.6-dev"]
    base = f"http://127.0.0.1:{port}"
    log_path = args.out / "server.log"
    report: dict = {"case": args.case, "size": f"{width}x{height}", "steps": steps, "seed": case["seed"],
                    "references": len(references), "warmup": args.warmup, "repetitions": args.repetitions,
                    "requests": []}
    ok = True
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        sampler = Sampler(process.pid)
        sampler.thread.start()
        try:
            start = time.monotonic()
            while time.monotonic() - start < 900 and process.poll() is None:
                try:
                    with urllib.request.urlopen(base + "/ready", timeout=5) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, OSError):
                    pass
                time.sleep(0.5)
            else:
                raise SystemExit("server did not become ready")
            report["ready_s"] = round(time.monotonic() - start, 3)
            for index in range(args.warmup + args.repetitions):
                offset = log_path.stat().st_size
                status, wall = post(base + "/v1/images/edits", body, ctype)
                time.sleep(0.2)  # the log line follows the response
                found = LINE.findall(log_path.read_bytes()[offset:].decode("utf-8", "replace"))
                stages = dict(zip(("prompt_ms", "denoise_ms", "vae_ms", "total_ms"),
                                  map(float, found[-1]))) if found else {}
                report["requests"].append({"index": index, "warmup": index < args.warmup, "status": status,
                                           "wall_s": round(wall, 3), **stages})
                print(f"edit_bench: request {index} status {status} wall {wall:.2f} s {stages}", flush=True)
                ok = ok and status == 200 and bool(stages)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            sampler.stop.set()
            sampler.thread.join()
    report["server_exit_status"] = process.returncode
    report["peak_gtt_bytes"] = sampler.gtt
    report["peak_server_rss_kib"] = sampler.rss
    ok = ok and process.returncode == 0
    timed = [r for r in report["requests"] if not r["warmup"]]
    if ok and timed:
        median = {key: statistics.median(r[key] for r in timed)
                  for key in ("wall_s", "prompt_ms", "denoise_ms", "vae_ms")}
        report["median"] = median
        record = {
            "schema": "gufo-benchmark-record/1",
            "engine": "gufo",
            "label": "edit-one-reference",
            "run": {"command": ["gufo", "serve", "image", "--model", "model", "--served-model-name", "bench"],
                    "notes": [f"edit of fixture case {args.case} (one {width}x{height} PNG reference, its instruction "
                              f"caption, seed {case['seed']}, {steps} steps) over HTTP to /v1/images/edits; "
                              f"{args.warmup} warm-up then {args.repetitions} timed, one at a time "
                              "(tools/edit_bench.py)",
                              "stage times from the server's request log line; total is client wall time"]},
            "suites": [],
            "results": [{"suite": "single-request",
                         "params": {"task": "Edit, one reference", "width": width, "height": height, "steps": steps},
                         "status": "measured",
                         "metrics": {"wall_s": {"value": round(median["wall_s"], 6), "digits": 2},
                                     "prompt_encode_s": {"value": median["prompt_ms"] / 1000, "digits": 3},
                                     "denoise_s": {"value": median["denoise_ms"] / 1000, "digits": 3},
                                     "vae_s": {"value": median["vae_ms"] / 1000, "digits": 3}}}],
        }
        (args.out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    report["status"] = "pass" if ok else "failed"
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"status": report["status"], "median": report.get("median"),
                      "peak_gtt_bytes": sampler.gtt, "peak_server_rss_kib": sampler.rss}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
