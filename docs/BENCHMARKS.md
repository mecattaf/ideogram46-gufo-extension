# Ideogram 4.6 dev benchmarks

AMD Strix Halo (Radeon 8060S, gfx1151, 128 GiB unified memory), official
BF16 weights on a local NVMe disk, Gufo 0.44.0 (`6162ae2b`) built with Nix
and `ideogram46` 0.1.1 installed with `gufo extension install` from this
repository at `2c1d11a03e105e7f08a5445df200d4912793c3e3` into an empty
extension store. Measured on 24 December 2026 with Gufo's
`tools/bench/model-bench.py`
(`--bench-dir docs --extension ideogram46=0.1.1@2c1d11a...`); the
configuration is [artifacts/bench.json](artifacts/bench.json) and the results
are [benchmarks.json](benchmarks.json). Attention path: the default (the
fused head_dim-256 kernel). The job had the GPU to itself, but other jobs
ran on the host's CPU during the run, and the 928x1664 row is slower for it:
see the end of this page.

HTTP readiness with the model's files evicted from the page cache
(`posix_fadvise(DONTNEED)` on every file of the model directory with
`tools/evict_files.py`, so the rest of the page cache stays), three
launches; the components load on the first request, so readiness does not
include the weights (median of the three):

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Ideogram 4.6 dev | 0.26 |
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
uploads the weights; it is a warm-up here (at 512x512 it took 15.7 s, with
3.2 s of prompt and 12.1 s of denoise time, against 8.5 s for the timed
ones). The generations are one server process, the edits another:

<!-- bench:single-request -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 12 | 0.117 | 8.158 | 0.157 | 8.47 |
| Generation | 1,024 | 1,024 | 12 | 0.119 | 34.937 | 0.863 | 35.99 |
| Generation | 1,344 | 1,344 | 12 | 0.118 | 70.203 | 2.066 | 72.50 |
| Generation | 1,664 | 928 | 12 | 0.120 | 56.883 | 1.591 | 58.68 |
| Generation | 928 | 1,664 | 12 | 0.133 | 63.894 | 2.083 | 66.21 |
| Edit, one reference | 1,024 | 1,024 | 12 | 0.737 | 46.451 | 0.864 | 48.13 |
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

0.1.1 changes no arithmetic, and the five sample images are byte-identical
to 0.1.0's, so differences from 0.1.0's numbers come from the conditions of
the run. 0.1.0 measured 8.46, 35.93, 71.29, 57.80 and 57.94 s for the five
generation sizes in the table's order and 47.15 s for the edit, with peak
memory within 0.01 GiB of this run's.

Other jobs used the host's CPU during this run; its CPU load was not
recorded. The three timed 928x1664 requests took 66.1, 73.8 and 61.8 s after
a warm-up of 57.9 s, so that row's median is about 8 s above what the size
takes on a free host. The 1344x1344, 1664x928 and edit rows are 1.5 to 2.1%
above 0.1.0's. A second run on the same day was discarded: the host's CPU
was 39% busy on average over it and fully busy during the edit requests
(928x1664 measured 59.19 s in it, 1344x1344 76.31 s and the edit 80.44 s).
