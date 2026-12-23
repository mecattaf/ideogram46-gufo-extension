# Ideogram 4.6 dev benchmarks

AMD Strix Halo (Radeon 8060S, gfx1151, 128 GiB unified memory), official
BF16 weights on a local NVMe disk, Gufo 0.44.0 (`6162ae2b`) built with Nix
and `ideogram46` installed with `gufo extension install` from this
repository at `988fb7950788330e7185120fa648b437bb0ca697` into an empty
extension store. Measured with Gufo's `tools/bench/model-bench.py`
(`--bench-dir docs --extension ideogram46=0.1.0@988fb79...`); the
configuration is [artifacts/bench.json](artifacts/bench.json) and the results
are [benchmarks.json](benchmarks.json). Attention path: the default (the
fused head_dim-256 kernel). Each job had the GPU to itself, with no other
job on the host's CPU lane.

HTTP readiness with the model's files evicted from the page cache
(`posix_fadvise(DONTNEED)` on every file of the model directory with
`tools/evict_files.py`, so the rest of the page cache stays), three
launches; the components load on the first request, so readiness does not
include the weights (median of the three):

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Ideogram 4.6 dev | 0.20 |
<!-- /bench -->

One image per request over HTTP, 12 steps (the model's default), one warm-up
and the median of three timed requests per size. Generation uses seed 42 and
one 174-token JSON caption (a travel poster of a lighthouse with the title
"NORTH CAPE"; it is in `artifacts/bench.json`). "Edit, one reference" is
`/v1/images/edits` with one 1024x1024 PNG reference and the instruction
caption of fixture case D (`tests/fixtures/prompts.json`, seed 11), timed
with `tools/edit_bench.py` the same way (one warm-up, median of three) and
filed with `model-bench.py record`, since model-bench runs only generation
requests for image models. The first request of a server process also
uploads the weights; it is a warm-up here (at 512x512 it took 15.6 s, with
3.2 s of prompt and 12.0 s of denoise time, against 8.4 s for the timed
ones). The generations are one server process, the edits another:

<!-- bench:single-request -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 12 | 0.119 | 8.145 | 0.157 | 8.46 |
| Generation | 1,024 | 1,024 | 12 | 0.119 | 34.874 | 0.861 | 35.93 |
| Generation | 1,344 | 1,344 | 12 | 0.118 | 68.996 | 2.073 | 71.29 |
| Generation | 1,664 | 928 | 12 | 0.119 | 55.996 | 1.592 | 57.80 |
| Generation | 928 | 1,664 | 12 | 0.118 | 56.035 | 1.693 | 57.94 |
| Edit, one reference | 1,024 | 1,024 | 12 | 0.731 | 45.461 | 0.859 | 47.15 |
<!-- /bench -->

Peak memory per size during the timed requests: the server's resident
anonymous and shared memory plus the device memory in use over its value
before the server started (`hipMemGetInfo`), so memory-mapped weight files
are left out. The edit's peak GPU-visible memory (GTT) was 34.8 GiB
(`tools/edit_bench.py`, not in this table):

<!-- bench:memory -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 32.92 |
| 928 | 1,664 | 36.10 |
| 1,024 | 1,024 | 34.86 |
| 1,344 | 1,344 | 36.72 |
| 1,664 | 928 | 36.10 |
<!-- /bench -->

Samples: the timed generation images are in [samples/](samples/) (WebP).
