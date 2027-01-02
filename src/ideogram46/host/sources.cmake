# Host components (owner WP2): CPU only, no HIP headers.
set(_ideogram46_host_files
  tokenizer.cpp
  prompt.cpp
  schedule.cpp
  positions.cpp
  packing.cpp
  latent_norm.cpp
  noise.cpp
  request.cpp
  resize.cpp
  image_io.cpp
  magic_prompt.cpp)
ideogram46_sources(gufo_ideogram46_host ${_ideogram46_host_files})
# The schedule, MRoPE table and noise ports reproduce torch's float rounding
# operation by operation; the compiler must not fuse a*b+c on its own
# (explicit std::fma is used where torch fuses).
foreach(_ideogram46_f IN LISTS _ideogram46_host_files)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/${_ideogram46_f}"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endforeach()

# Host cases: request validation, G1 tokenizer, G2 schedule, G3 positions and
# maps, G4 noise, Pillow resize. Fixtures: tests/fixtures/host (PROVENANCE.md).
ideogram46_sources(ideogram46_host_test
  ${IDEOGRAM46_ROOT}/tests/host/request_test.cpp
  ${IDEOGRAM46_ROOT}/tests/host/tokenizer_test.cpp
  ${IDEOGRAM46_ROOT}/tests/host/schedule_test.cpp
  ${IDEOGRAM46_ROOT}/tests/host/positions_test.cpp
  ${IDEOGRAM46_ROOT}/tests/host/noise_test.cpp
  ${IDEOGRAM46_ROOT}/tests/host/resize_test.cpp
  ${IDEOGRAM46_ROOT}/tests/host/magic_prompt_test.cpp)
foreach(_ideogram46_case IN ITEMS
    request_envelope reject_then_valid torch_randn npy_roundtrip
    g1_tokenizer tokenizer_rejects_other_files
    g2_schedule ndtri
    g3_positions g3_pack_maps g3_latent_norm_tiling g3_rope_tables rope_full
    g4_noise
    resize_bicubic snap_reference_size
    magic_json_check magic_turns magic_brief magic_caption magic_instruction magic_sizes
    magic_positions tokenizer_decode)
  ideogram46_test(NAME ideogram46.host.${_ideogram46_case} TARGET ideogram46_host_test
    ARGS host.${_ideogram46_case} LABELS cpu)
endforeach()
ideogram46_sources(ideogram46_parity ${IDEOGRAM46_ROOT}/tools/parity/cmd_host.cpp)
