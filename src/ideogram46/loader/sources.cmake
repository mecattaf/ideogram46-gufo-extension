# Safetensors loader and weight catalogue (owner WP3). CPU.
ideogram46_sources(gufo_ideogram46_host weights.cpp magic_prompt_files.cpp)
ideogram46_sources(ideogram46_loader_test ${IDEOGRAM46_ROOT}/tests/loader/loader_test.cpp)
foreach(_ideogram46_case IN ITEMS catalogue real_counts magic_real_files)
  ideogram46_test(NAME ideogram46.loader.${_ideogram46_case} TARGET ideogram46_loader_test
    ARGS loader.${_ideogram46_case} LABELS "cpu;model")
endforeach()
foreach(_ideogram46_case IN ITEMS rejects_wrong_class rejects_config_mismatch rejects_shard_names
        rejects_index_missing_tensor rejects_byte_length rejects_shape_mismatch rejects_missing_tensor
        magic_tensors magic_rejects_configs)
  ideogram46_test(NAME ideogram46.loader.${_ideogram46_case} TARGET ideogram46_loader_test
    ARGS loader.${_ideogram46_case} LABELS "cpu;loader")
endforeach()
