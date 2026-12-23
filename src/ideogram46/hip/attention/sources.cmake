# DiT attention: dispatcher and fused head_dim-256 kernel (owner WP7).
ideogram46_hip_sources(gufo_ideogram46_hip attend.cpp)
# The fused kernel does not take krea2's iterative-ilp scheduler flag: with
# it the gfx1151 build of this kernel spilled 142 VGPRs (default scheduler:
# none). Configure with -DIDEOGRAM46_KERNEL_REMARKS=ON to print its register,
# LDS and spill use at compile time (kernel-resource-usage remarks).
if(IDEOGRAM46_KERNEL_REMARKS)
  ideogram46_hip_sources(gufo_ideogram46_hip attention_fused.hip
    OPTIONS -Rpass-analysis=kernel-resource-usage)
else()
  ideogram46_hip_sources(gufo_ideogram46_hip attention_fused.hip)
endif()
# G6 oracle cases (generic: WP4 runs them; fused: WP7), then informative
# fused cases outside G6 (label "extra").
ideogram46_sources(ideogram46_attention_test ${IDEOGRAM46_ROOT}/tests/attention/attention_test.cpp)
foreach(_ideogram46_case IN ITEMS generic_n257 generic_n1024 generic_n4296 fused_n257 fused_n1024 fused_n4296)
  ideogram46_test(NAME ideogram46.attention.${_ideogram46_case} TARGET ideogram46_attention_test
    ARGS attention.${_ideogram46_case} LABELS "gpu;attention")
endforeach()
foreach(_ideogram46_case IN ITEMS fused_bf16p_n257 fused_bf16p_n1024 fused_bf16p_n4296
    fused_splitp_n257 fused_splitp_n1024 fused_splitp_n4296 fused_n33 fused_n4296_sharp
    fused_vs_generic_n4296)
  ideogram46_test(NAME ideogram46.attention.${_ideogram46_case} TARGET ideogram46_attention_test
    ARGS attention.${_ideogram46_case} LABELS "gpu;attention;extra")
endforeach()
ideogram46_sources(ideogram46_parity ${IDEOGRAM46_ROOT}/tools/parity/cmd_attention.cpp)
