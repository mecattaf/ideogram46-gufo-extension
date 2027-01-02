# Releasing

How a release of `ideogram46` is cut and what has to be rerun. Evidence
labels as elsewhere: written / compiled / cpu-tested / reference-captured /
measured. A skipped test is not a pass.

## Pins to check first

- Gufo revision and extension API: `gufo --version` and
  `gufo diagnose --section extensions --json` (`extensionApiVersion`). The
  manifest's `api_version` is a floor, `>= 0.3.154` (Gufo 0.46.0, the first
  release that reads an optional model component without an option), with no
  upper bound: a Gufo update needs no new version of this extension. The code includes two
  experimental SDK headers (`experimental/weight_upload.hpp`,
  `state_memory.hpp`), which carry no compatibility promise, so a new version
  is needed only when a Gufo change to them breaks the build.
- Model revision: `3293483fef40536b15b2edbb9696ecb870432493` in
  `extension.json` (`models[].components[].source.revision`),
  `src/ideogram46/config.hpp` (`kRevision`) and `models.lock.json`. The loader
  validates the configs against hard-pinned values and refuses anything else,
  so a new revision is a code change, not only a lock change.
- Reference code: `ideogram-oss/ideogram4.6` at
  `8d4685de27e2ba222dee8c757842c923f4cbb67d` (`tools/reference/`).

## `models.lock.json`

Gufo's `tools/models/lock.py <dir>` writes the lock from the Hugging Face API
and needs a token for this gated repository. 0.1.0's lock was written from a
local copy of the pinned revision instead, and 0.2.0's `magic-prompt` entry
too: the same schema (`schema 1`, one entry per component with the manifest's
`source`, `include` and `exclude`),
the size of every selected file from the copy, SHA-256 computed on the copy
for the small files and the large safetensors checked against Hugging Face's
LFS hashes. `python3 <gufo>/tools/models/lock.py --check <dir>` (offline)
must pass after any manifest change.

## Checks before a release

1. Build the module: `gufo extension install <checkout> --yes` into an empty
   store; `gufo diagnose --section extensions` shows `ideogram46` available.
2. In-tree build and CPU tests: `ctest -L cpu -R '^ideogram46\.'`, with
   `GUFO_IDEOGRAM46_MODEL` pointing at the weights (48 pass; `host.rope_full`
   runs only with the full MRoPE tables from `tools/reference/host_twin.py`).
3. GPU stage gates with the parity driver against a reference capture
   (`tools/reference/capture.py`, then `tools/compare_stages.py`): G5
   (`ideogram46_parity encoder`), G7/G8 (`dit --gates g7,g8,loop`), G9
   (`vae`), G10/G11 (`sample --case X --ref <dumps>/X --dump`), G12
   (`sample --case D --ref <dumps>/D --dump`, the reference image from the
   case's `references`), with `--attention fused` and `generic`. Thresholds are in `tests/gates.json`
   and are never edited; a restatement follows the rule in
   [QUALITY.md](QUALITY.md#restatements).
4. Serve path (G13): `tools/serving_check.py` against `gufo serve image`
   started from the installed module on a loopback port, with the parity
   driver's image of the same case and seed; `tools/edit_check.py` for one
   edit (case D) against the driver's image of the same edit.
5. Source checks:
   `git grep -nE 'getenv|dlopen|popen|system\(|socket\(|fork\(|exec[lv]p?\(|__asm|curl' -- src`
   prints nothing; no namespace-scope object with a side-effecting
   constructor; no file from the weights repository in the tree.
   Licences: every project in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)
   whose code is copied or translated has its copyright notice and licence
   text in a file under `LICENSES/`, and that file is listed in
   `extension.json` (`licenses`) and in the install rule of
   `extension.cmake`. 0.1.0 named avx_mathfun and its zlib licence without
   shipping the notice; 0.1.1 added `LICENSES/Zlib-avx_mathfun.txt`.
6. Benchmarks with Gufo's `tools/bench/model-bench.py` (see
   [BENCHMARKS.md](BENCHMARKS.md)), with
   `--drop-caches "python3 tools/evict_files.py <model dir>"` for the loading
   table; the edit point with `tools/edit_bench.py`, filed with
   `model-bench.py record --input`; `docs/benchmarks.json` must pass the
   registry's `tools/registry.py benchmarks docs/benchmarks.json ideogram46 <version>`.
   Before the first run the file must already declare the image profile's
   three suites (`single-request`, `loading`, `memory`) with `todo` results:
   model-bench records `memory` first and refuses to write a file in which a
   required suite is missing.

A release that changes the loader or the VAE path also repeats 0.1.1's
malformed-file check: copy the model directory with symlinks, rewrite one VAE
tensor's shape in the safetensors header (same element count) and require
`ideogram46_parity vae --model <copy>` to stop with the extension's own
error. The loader pins the shapes of the text tower and the transformer and
refuses anything else at load; the VAE's shapes are checked where they are
used (`Runtime::Convolve`, the 512-wide attention, the moments slice).

## Cutting the release

1. Bump `version` in `extension.json`.
2. Commit the release tree; benchmark files, `docs/artifacts/bench.json`,
   charts, `docs/samples/` and `*.md` may change after the benchmarked commit,
   nothing else.
3. Annotated tag `v<version>` on that commit, a GitHub release with the
   notes (what it serves, the measured headline, limits, the weights licence
   and the moderation statement).
4. Install by URL from the tag into an empty store
   (`gufo extension install https://github.com/<owner>/ideogram46-gufo-extension@<commit>`)
   and once more from a clean clone with the network unavailable, then serve
   one request from that store.
5. Registry: `extensions/ideogram46.json` with the digest from
   `tools/registry.py digest <clean clone of the release commit>`, then
   `tools/registry.py index`, `check` and `verify ideogram46 --base origin/main`.
