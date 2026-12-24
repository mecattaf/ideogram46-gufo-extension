# Ideogram 4.6 dev text-to-image extension for Gufo (HIP, gfx1151).
#
# Forked from accemlcc/flux-klein-gufo-extension@9a4aea23c4fb2aea24344dee3bf9affa72a1d458
# (loader, tokenizer, Qwen3-VL text forward, Flux2 VAE, dense/blas/convolution
# kernels, runner plumbing), with the DiT block and norm kernels and TorchRandn
# from mminggmmingg/ming-image-gufo-extension@1cd92eda1c42f64f07b59bda9eed254ab08954d1
# and the generic attention path from
# accemlcc/krea2-gufo-extension@e2dd76d01abb7e67a3773ed4ff68959cb87f409f; all MIT,
# themselves forked from Gufo's Qwen-Image-2.1 runtime (MIT). Translated parts
# of the Apache-2.0 reference and of the Zlib avx_mathfun are listed in
# THIRD_PARTY_NOTICES.md.
#
# Layout. This file defines every target declared in extension.json and then
# includes one sources.cmake fragment per area. Work packages edit only their
# own fragment and the files under their own area; this file, extension.json,
# the frozen headers (docs/MODEL-CONTRACTS.md), runner.* and register.cpp have
# one owner.

set(IDEOGRAM46_ROOT "${GUFO_EXTENSION_BUILD_ROOT}")

# The Gufo SDK's HIP build finds these ROCm CMake packages; the manifest's
# packages field cannot name CMake targets, so check them at configure.
macro(_ideogram46_require_rocm target)
  if(TARGET ${target})
    foreach(_ideogram46_rocm IN ITEMS hip::host roc::hipblas roc::hipblaslt)
      if(NOT TARGET ${_ideogram46_rocm})
        message(FATAL_ERROR "ideogram46: ${target} links ${_ideogram46_rocm}, which this "
          "Gufo SDK did not provide. Install ROCm HIP, hipBLAS and hipBLASLt and use a "
          "Gufo SDK whose HIP build found them.")
      endif()
    endforeach()
  endif()
endmacro()

# ideogram46_sources(<target> <files...>): add C++ sources, relative to the
# calling fragment's directory, to a declared target if this configuration
# enables it (test targets do not exist in an SDK module build).
function(ideogram46_sources target)
  if(NOT TARGET ${target})
    return()
  endif()
  set(files)
  foreach(file IN LISTS ARGN)
    get_filename_component(file "${file}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
    list(APPEND files "${file}")
  endforeach()
  target_sources(${target} PRIVATE ${files})
endfunction()

# ideogram46_hip_sources(<target> <files...> [OPTIONS opts...]): the same for
# HIP translation units (.hip). OPTIONS are per-file compile options.
function(ideogram46_hip_sources target)
  cmake_parse_arguments(ARG "" "" "OPTIONS" ${ARGN})
  if(NOT TARGET ${target})
    return()
  endif()
  set(files)
  foreach(file IN LISTS ARG_UNPARSED_ARGUMENTS)
    get_filename_component(file "${file}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
    list(APPEND files "${file}")
  endforeach()
  gufo_extension_hip_sources(${target} SOURCES ${files} OPTIONS ${ARG_OPTIONS})
endfunction()

# ideogram46_test(NAME <ctest name> TARGET <test target> [ARGS ...] LABELS ...):
# register one ctest case. Names are ideogram46.<area>.<case>. Labels must
# include cpu or gpu; GPU cases also take the ideogram46_gpu resource lock.
# Exit code 77 means skipped (missing model or reference dumps).
function(ideogram46_test)
  cmake_parse_arguments(ARG "" "NAME;TARGET" "ARGS;LABELS" ${ARGN})
  if(NOT TARGET ${ARG_TARGET})
    return()
  endif()
  add_test(NAME ${ARG_NAME} COMMAND ${ARG_TARGET} ${ARG_ARGS})
  set_tests_properties(${ARG_NAME} PROPERTIES LABELS "ideogram46;${ARG_LABELS}"
    SKIP_RETURN_CODE 77
    ENVIRONMENT "IDEOGRAM46_SOURCE_DIR=${IDEOGRAM46_ROOT}")
  if("gpu" IN_LIST ARG_LABELS)
    set_tests_properties(${ARG_NAME} PROPERTIES RESOURCE_LOCK ideogram46_gpu)
  endif()
endfunction()

function(_ideogram46_common target)
  if(TARGET ${target})
    target_include_directories(${target} PRIVATE "${IDEOGRAM46_ROOT}/src" "${IDEOGRAM46_ROOT}")
    set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
  endif()
endfunction()

function(_ideogram46_hip_target target)
  if(TARGET ${target})
    _ideogram46_common(${target})
    target_compile_definitions(${target} PRIVATE IDEOGRAM46_HIP=1 ENGINE_ENABLE_HIP=1)
    set_target_properties(${target} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
    target_compile_options(${target} PRIVATE
      -O3
      $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
      $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  endif()
endfunction()

# ---------------------------------------------------------------- libraries

# Host components (CPU): tokenizer, template, schedule, positions, packing,
# latent norm, noise, request validation, resize, image I/O, safetensors
# loader, stage dumps. No HIP header may be included here.
gufo_extension_target(
  NAME gufo_ideogram46_host
  SOURCES src/ideogram46/probe.cpp src/ideogram46/stage_dump.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core PkgConfig::icu-uc PkgConfig::icu-i18n
)
_ideogram46_common(gufo_ideogram46_host)

# Registration (CPU): manifest constants, exact probe, metadata-only provider
# when HIP is unavailable.
# probe.cpp lives in the host library: the module links the registration
# target before the provider target, and both reference the probe.
gufo_extension_target(
  NAME gufo_ideogram46
  SOURCES src/ideogram46/register.cpp
  LINK_LIBRARIES gufo_ideogram46_host gufo_ext_runtime gufo_ext_core
)
_ideogram46_common(gufo_ideogram46)
if(TARGET gufo_ideogram46 AND ENGINE_ENABLE_HIP)
  set_property(SOURCE "${IDEOGRAM46_ROOT}/src/ideogram46/register.cpp"
    APPEND PROPERTY COMPILE_DEFINITIONS IDEOGRAM46_HIP_BUILD=1)
endif()

# Device provider (HIP): runner, text encoder, DiT, attention, VAE.
gufo_extension_target(
  NAME gufo_ideogram46_hip
  SOURCES src/ideogram46/runner.cpp src/ideogram46/pipeline.cpp
  LINK_LIBRARIES
    gufo_ideogram46_host
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    hip::host
    roc::hipblas
    roc::hipblaslt
)
_ideogram46_require_rocm(gufo_ideogram46_hip)
_ideogram46_hip_target(gufo_ideogram46_hip)

# -------------------------------------------------------------------- tests
# Every test target is declared here with the shared harness; areas add their
# case files through their fragment. CPU tests link the host library only.

set(_ideogram46_cpu_links gufo_ideogram46_host gufo_ext_runtime gufo_ext_core)
set(_ideogram46_gpu_links gufo_ideogram46_hip gufo_ideogram46_host gufo_ext_runtime
  gufo_ext_core gufo_ext_hip hip::host roc::hipblas roc::hipblaslt)

gufo_extension_target(NAME ideogram46_probe_test
  SOURCES tests/harness/main.cpp LINK_LIBRARIES ${_ideogram46_cpu_links})
gufo_extension_target(NAME ideogram46_host_test
  SOURCES tests/harness/main.cpp LINK_LIBRARIES ${_ideogram46_cpu_links})
gufo_extension_target(NAME ideogram46_loader_test
  SOURCES tests/harness/main.cpp LINK_LIBRARIES ${_ideogram46_cpu_links})
foreach(_ideogram46_t IN ITEMS ideogram46_probe_test ideogram46_host_test ideogram46_loader_test)
  _ideogram46_common(${_ideogram46_t})
endforeach()

foreach(_ideogram46_area IN ITEMS encoder dit vae attention)
  gufo_extension_target(NAME ideogram46_${_ideogram46_area}_test
    SOURCES tests/harness/main.cpp LINK_LIBRARIES ${_ideogram46_gpu_links})
  _ideogram46_hip_target(ideogram46_${_ideogram46_area}_test)
endforeach()

# Parity driver: `ideogram46_parity <command> ...`, one cmd_<area>.cpp per area.
gufo_extension_target(NAME ideogram46_parity
  SOURCES tools/parity/main.cpp LINK_LIBRARIES ${_ideogram46_gpu_links})
_ideogram46_hip_target(ideogram46_parity)

# ---------------------------------------------------------------- fragments
# Order: shared device code first, then the areas.
include("${IDEOGRAM46_ROOT}/src/ideogram46/hip/common/sources.cmake")
include("${IDEOGRAM46_ROOT}/src/ideogram46/host/sources.cmake")
include("${IDEOGRAM46_ROOT}/src/ideogram46/loader/sources.cmake")
include("${IDEOGRAM46_ROOT}/src/ideogram46/hip/encoder/sources.cmake")
include("${IDEOGRAM46_ROOT}/src/ideogram46/hip/dit/sources.cmake")
include("${IDEOGRAM46_ROOT}/src/ideogram46/hip/vae/sources.cmake")
include("${IDEOGRAM46_ROOT}/src/ideogram46/hip/attention/sources.cmake")
include("${IDEOGRAM46_ROOT}/tests/probe/sources.cmake")
include("${IDEOGRAM46_ROOT}/tools/parity/sources.cmake")

install(FILES
  "${IDEOGRAM46_ROOT}/LICENSE"
  "${IDEOGRAM46_ROOT}/LICENSES/Apache-2.0.txt"
  "${IDEOGRAM46_ROOT}/LICENSES/MIT-flux-klein-gufo-extension.txt"
  "${IDEOGRAM46_ROOT}/LICENSES/MIT-ming-image-gufo-extension.txt"
  "${IDEOGRAM46_ROOT}/LICENSES/MIT-krea2-gufo-extension.txt"
  "${IDEOGRAM46_ROOT}/LICENSES/MIT-gufo.txt"
  "${IDEOGRAM46_ROOT}/LICENSES/Zlib-avx_mathfun.txt"
  "${IDEOGRAM46_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/ideogram46)
