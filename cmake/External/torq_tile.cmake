if(NOT CPU_RISCV OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR INTERN_BUILD_MOBILE)
  message(FATAL_ERROR "USE_TORQ_TILE requires a RISC-V Linux CPU build")
endif()
set(TORQ_TILE_ROOT "${PROJECT_SOURCE_DIR}/third_party/torq_tile")
if(NOT EXISTS "${TORQ_TILE_ROOT}/src/common/tqt_common.h")
  message(FATAL_ERROR "Missing torq-tile sources; run git submodule update --init --recursive third_party/torq_tile")
endif()

set(TORQ_TILE_ATEN_ROOT "${PROJECT_SOURCE_DIR}/aten/src/ATen/native/torq_tile")
set(TORQ_TILE_COMPILE_OPTIONS -O3 -fno-fast-math -ffp-contract=off -fno-lto)
# Build RVV and FP16 profiles; runtime dispatch checks their requirements.
set(TORQ_TILE_ISA_FLAGS
  -march=rv64gcv_zfh_zvfh -mabi=lp64d)
set(TORQ_TILE_CONFIGURATIONS "${CMAKE_BUILD_TYPE}")
if(CMAKE_CONFIGURATION_TYPES)
  set(TORQ_TILE_CONFIGURATIONS ${CMAKE_CONFIGURATION_TYPES})
endif()

function(torch_torq_tile_add_library)
  # Upstream probes run during add_subdirectory, before target options could be
  # set. Limit these flags to this scope and its dependency directory.
  string(JOIN " " private_flags ${TORQ_TILE_COMPILE_OPTIONS} ${TORQ_TILE_ISA_FLAGS})
  string(APPEND CMAKE_CXX_FLAGS " ${private_flags}")
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
  foreach(configuration IN LISTS TORQ_TILE_CONFIGURATIONS)
    string(TOUPPER "${configuration}" upper_configuration)
    # Configuration flags follow global flags and may contain another -march.
    string(APPEND CMAKE_CXX_FLAGS_${upper_configuration} " ${private_flags}")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_${upper_configuration} OFF)
  endforeach()
  set(TORQ_TILE_BUILD_SHARED OFF)
  set(TORQ_TILE_BUILD_TEST OFF)
  set(TORQ_TILE_BUILD_BENCHMARK OFF)
  set(TORQ_TILE_FREESTANDING OFF CACHE STRING "Core execution environment" FORCE)
  add_subdirectory("${TORQ_TILE_ROOT}" "${CMAKE_BINARY_DIR}/third_party/torq_tile")

  # Both libraries inherit the same standard, PIC and IPO defaults.
  add_library(torch_torq_tile_kernels STATIC
    "${TORQ_TILE_ATEN_ROOT}/KernelOps.cpp"
    "${TORQ_TILE_ATEN_ROOT}/KernelOpsFp16.cpp")
endfunction()
torch_torq_tile_add_library()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # GCC names the native RISC-V half type _Float16.
  target_compile_definitions(torq_tile PRIVATE __fp16=_Float16)
endif()

# The unmodified dependency owns its source selection and generated build facts.
foreach(feature RVV RVV_F16 RVV_BF16)
  get_directory_property(AT_TORQ_TILE_HAS_${feature}
    DIRECTORY "${TORQ_TILE_ROOT}" DEFINITION TORQ_TILE_HAS_${feature})
endforeach()
foreach(feature RVV RVV_F16)
  if(NOT AT_TORQ_TILE_HAS_${feature})
    message(FATAL_ERROR
      "USE_TORQ_TILE requires compiler support for RVV/FP16 profiles; "
      "${feature} failed with ${TORQ_TILE_ISA_FLAGS}. Check the C++ probe diagnostics.")
  endif()
endforeach()
configure_file("${TORQ_TILE_ATEN_ROOT}/BuildConfig.h.in"
  "${CMAKE_BINARY_DIR}/aten/src/ATen/native/torq_tile/BuildConfig.h")

# Upstream generates the public header tree during configuration.
target_include_directories(torch_torq_tile_kernels PRIVATE
  "${CMAKE_BINARY_DIR}/aten/src"
  "${CMAKE_BINARY_DIR}/third_party/torq_tile/install/include")
target_compile_definitions(torch_torq_tile_kernels PRIVATE TORQ_TILE_FREESTANDING=0)
target_compile_options(torch_torq_tile_kernels PRIVATE
  ${TORQ_TILE_COMPILE_OPTIONS} ${TORQ_TILE_ISA_FLAGS})
# LINK_ONLY propagation for this static dependency keeps upstream include paths
# out of baseline ATen compilation while preserving static consumers' linkage.
target_link_libraries(torch_torq_tile_kernels PRIVATE torq_tile)
list(APPEND Caffe2_DEPENDENCY_LIBS torch_torq_tile_kernels)
install(TARGETS torch_torq_tile_kernels ARCHIVE DESTINATION lib)
message(STATUS "torq-tile: upstream static library, required ISA ${TORQ_TILE_ISA_FLAGS}")
