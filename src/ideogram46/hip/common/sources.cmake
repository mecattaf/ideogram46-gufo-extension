# Shared HIP runtime (owner WP1; frozen after scaffold-1).
ideogram46_hip_sources(gufo_ideogram46_hip
  runtime.hip
  dense.hip
  convolution.hip
  attention128.hip
  blas.cpp
  memory.cpp)
if(TARGET gufo_ideogram46_hip)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/attention128.hip" PROPERTIES
    COMPILE_OPTIONS "-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
endif()
