# VAE decode, latent norm application, image output (owner WP5); EncodeMean and
# the edit host helpers (WP10).
ideogram46_hip_sources(gufo_ideogram46_hip vae.cpp vae_kernels.hip)
# Host-side helpers (no HIP headers) live in the host library so that CPU
# tests reach them. -ffp-contract=off: z * scale + shift rounds the product
# first, as the reference's separate multiply and add kernels do.
ideogram46_sources(gufo_ideogram46_host vae_host.cpp)
if(TARGET gufo_ideogram46_host)
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/vae_host.cpp" APPEND PROPERTY
    COMPILE_OPTIONS -ffp-contract=off)
endif()

# CPU cases (unpack order, denormalisation, uint8 output, comparisons).
ideogram46_sources(ideogram46_host_test ${IDEOGRAM46_ROOT}/tests/vae/vae_host_test.cpp)
foreach(_ideogram46_case IN ITEMS unpack_order denorm_unpack rgba_rounding compare_rgb nchw_roundtrip)
  ideogram46_test(NAME ideogram46.vae.${_ideogram46_case} TARGET ideogram46_host_test
    ARGS vae.${_ideogram46_case} LABELS "cpu;vae")
endforeach()

# Edit host cases (WP10): reference preparation, pixel input, normalised 4x4
# packing, and the layout for 1, 2 and 10 references.
ideogram46_sources(ideogram46_host_test ${IDEOGRAM46_ROOT}/tests/vae/edit_host_test.cpp)
foreach(_ideogram46_case IN ITEMS edit_reference_pack edit_reference_pixels edit_layout_1_2_10)
  ideogram46_test(NAME ideogram46.vae.${_ideogram46_case} TARGET ideogram46_host_test
    ARGS vae.${_ideogram46_case} LABELS "cpu;vae;edits")
endforeach()

# GPU cases: synthetic kernel oracles (no weights) and real-weight oracles
# (GUFO_IDEOGRAM46_MODEL); G9 itself runs through `ideogram46_parity vae`.
ideogram46_sources(ideogram46_vae_test ${IDEOGRAM46_ROOT}/tests/vae/vae_test.cpp)
foreach(_ideogram46_case IN ITEMS groupnorm_oracle attention512_oracle)
  ideogram46_test(NAME ideogram46.vae.${_ideogram46_case} TARGET ideogram46_vae_test
    ARGS vae.${_ideogram46_case} LABELS "gpu;vae")
endforeach()
foreach(_ideogram46_case IN ITEMS conv_oracle decode_cpu_oracle decode_determinism decode_2048)
  ideogram46_test(NAME ideogram46.vae.${_ideogram46_case} TARGET ideogram46_vae_test
    ARGS vae.${_ideogram46_case} LABELS "gpu;vae;model")
endforeach()
ideogram46_sources(ideogram46_parity ${IDEOGRAM46_ROOT}/tools/parity/cmd_vae.cpp)
