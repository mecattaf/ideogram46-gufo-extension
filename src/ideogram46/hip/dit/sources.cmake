# DiT, MRoPE and sampler (owner WP4).
ideogram46_hip_sources(gufo_ideogram46_hip dit.cpp dit_kernels.hip rope.hip)
ideogram46_sources(ideogram46_dit_test ${IDEOGRAM46_ROOT}/tests/dit/dit_test.cpp)
# Synthetic kernel oracles (no weights).
foreach(_ideogram46_case IN ITEMS qk_norm_rope norm_scale norm_gate_add rms_norm_long
    assemble_tokens euler_step g6_generic)
  ideogram46_test(NAME ideogram46.dit.${_ideogram46_case} TARGET ideogram46_dit_test
    ARGS dit.${_ideogram46_case} LABELS "gpu;dit")
endforeach()
# Host-only check of the timestep features (no device).
ideogram46_test(NAME ideogram46.dit.timestep_features TARGET ideogram46_dit_test
  ARGS dit.timestep_features LABELS "cpu;dit")
# Real weights (GUFO_IDEOGRAM46_MODEL): a 12-step loop on TorchRandn noise with
# synthetic features gives finite latents.
ideogram46_test(NAME ideogram46.dit.sample_finite TARGET ideogram46_dit_test
  ARGS dit.sample_finite LABELS "gpu;dit;model")
ideogram46_sources(ideogram46_parity ${IDEOGRAM46_ROOT}/tools/parity/cmd_dit.cpp)
