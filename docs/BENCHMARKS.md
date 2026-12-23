# Ideogram 4.6 dev benchmarks

AMD Strix Halo (Radeon 8060S, gfx1151, 128 GiB unified memory), official
BF16 weights on a local NVMe disk, Gufo 0.44.0 built with Nix and `ideogram46`
installed with `gufo extension install` from this repository. Measured with
Gufo's `tools/bench/model-bench.py` (`--bench-dir docs --extension ...`); the
configuration is [artifacts/bench.json](artifacts/bench.json) and the results
are [benchmarks.json](benchmarks.json). Attention path: the default (fused
head_dim-256 kernel).

HTTP readiness with the model's files evicted from the page cache; components
load on the first request:

<!-- bench:loading -->
Not measured yet.
<!-- /bench -->

One image per request, 12 steps (the model's default), seed 42, one warm-up
and the median of three timed requests per size:

<!-- bench:single-request -->
Not measured yet.
<!-- /bench -->

Peak memory per size:

<!-- bench:memory -->
Not measured yet.
<!-- /bench -->
