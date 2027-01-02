# Text encoder (owner WP3).
ideogram46_hip_sources(gufo_ideogram46_hip text_encoder.cpp text_ops.hip magic_prompt_lora.cpp
  magic_prompt_ops.hip vision_tower.cpp vision_ops.hip)
ideogram46_sources(ideogram46_encoder_test ${IDEOGRAM46_ROOT}/tests/encoder/encoder_test.cpp)
# Synthetic kernel cases: a HIP device, no weights.
foreach(_ideogram46_case IN ITEMS rmsnorm rope_table qk_norm_rope attention_causal gather_tap rejects_bad_ids
    mrope_table lora_delta gated_product sample_token)
  ideogram46_test(NAME ideogram46.encoder.${_ideogram46_case} TARGET ideogram46_encoder_test
    ARGS encoder.${_ideogram46_case} LABELS "gpu;encoder;synthetic")
endforeach()
# Real-weight cases: GUFO_IDEOGRAM46_MODEL and a HIP device (about 15 GiB).
foreach(_ideogram46_case IN ITEMS smoke memory layer_oracle)
  ideogram46_test(NAME ideogram46.encoder.${_ideogram46_case} TARGET ideogram46_encoder_test
    ARGS encoder.${_ideogram46_case} LABELS "gpu;encoder;model")
endforeach()
ideogram46_sources(ideogram46_parity ${IDEOGRAM46_ROOT}/tools/parity/cmd_encoder.cpp
  ${IDEOGRAM46_ROOT}/tools/parity/cmd_magic.cpp)
