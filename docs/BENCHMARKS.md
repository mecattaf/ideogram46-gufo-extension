# Ideogram 4.6 dev benchmarks

AMD Strix Halo (Radeon 8060S, gfx1151, 128 GiB unified memory), official
BF16 weights on a local NVMe disk, Gufo 0.46.0 (`bfb658d4`) built with Nix
and `ideogram46` 0.2.0 at `fccbf6fe72fe3115b47354de4b1f8b802e0d5eaa`,
installed with `gufo extension install` into an empty extension store.
Measured on 2 January 2027 with Gufo's `tools/bench/model-bench.py`
(`--bench-dir docs --extension ideogram46=0.2.0@fccbf6f...`); the
configuration is [artifacts/bench.json](artifacts/bench.json) and the results
are [benchmarks.json](benchmarks.json). Attention path: the default (the
fused head_dim-256 kernel). The magic prompt was off; its times are in the
[README](../README.md#magic-prompt---ideogram46-magic-prompt). The job had the
GPU to itself, with the host's load average between 0.9 and 1.6.

HTTP readiness with the model's files evicted from the page cache
(`posix_fadvise(DONTNEED)` on every file of the model directory with
`tools/evict_files.py`, so the rest of the page cache stays), three
launches; the components load on the first request, so readiness does not
include the weights (median of the three):

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Ideogram 4.6 dev | 0.31 |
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
uploads the weights; it is a warm-up here.
The generations are one server process, the edits another:

<!-- bench:single-request -->
| Task | Width (px) | Height (px) | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generation | 512 | 512 | 12 | 0.110 | 8.014 | 0.155 | 8.30 |
| Generation | 1,024 | 1,024 | 12 | 0.110 | 34.410 | 0.859 | 35.43 |
| Generation | 1,344 | 1,344 | 12 | 0.110 | 67.943 | 2.031 | 70.16 |
| Generation | 1,664 | 928 | 12 | 0.109 | 55.030 | 1.574 | 56.78 |
| Generation | 928 | 1,664 | 12 | 0.109 | 55.048 | 1.669 | 56.90 |
| Edit, one reference | 1,024 | 1,024 | 12 | 0.696 | 44.902 | 0.859 | 46.52 |
<!-- /bench -->

Peak memory per size during the timed requests: the server's resident
anonymous and shared memory plus the device memory in use over its value
before the server started (`hipMemGetInfo`), so memory-mapped weight files
are left out. The edit's peak GPU-visible memory (GTT) was 34.8 GiB
(`tools/edit_bench.py`, not in this table):

<!-- bench:memory -->
| Width (px) | Height (px) | Peak memory (GiB) |
| ---: | ---: | ---: |
| 512 | 512 | 32.98 |
| 928 | 1,664 | 36.19 |
| 1,024 | 1,024 | 36.24 |
| 1,344 | 1,344 | 36.80 |
| 1,664 | 928 | 36.19 |
<!-- /bench -->

Samples: the timed generation images are in [samples/](samples/) (WebP).

With the option off, 0.2.0 computes images as 0.1.1 did: the five sample
images are byte-identical. 0.1.1's numbers, from Gufo 0.44.0 with other jobs
on the host's CPU, were 8.47, 35.99, 72.50, 58.68 and 66.21 s for the five
generation sizes in the table's order and 48.13 s for the edit. Peak memory at
1024x1024 is 1.4 GiB higher than in that run and the other sizes are within
0.1 GiB; the cause was not looked into.
