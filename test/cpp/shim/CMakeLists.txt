# Skip on windows, except ROCm builds
if(WIN32 AND NOT USE_ROCM)
  return()
endif()

set(TORCH_SHIM_TEST_ROOT ${TORCH_ROOT}/test/cpp/shim)

# Build the cpp gtest binary containing the cpp-only tests.
set(TORCH_SHIM_TEST_SRCS
  ${TORCH_SHIM_TEST_ROOT}/main.cpp
  ${TORCH_SHIM_TEST_ROOT}/test_c10d.cpp
  ${TORCH_SHIM_TEST_ROOT}/test_stable_ivalue.cpp
  ${TORCH_SHIM_TEST_ROOT}/test_symint.cpp
  ${TORCH_SHIM_TEST_ROOT}/test_pyobject_conversion.cpp
  ${TORCH_SHIM_TEST_ROOT}/test_foreach_copy.cpp
  ${TORCH_SHIM_TEST_ROOT}/test_parse_device_str.cpp
)

# CUDA graph capture isn't supported on ROCm yet.
if(USE_CUDA)
  list(APPEND TORCH_SHIM_TEST_SRCS
    ${TORCH_SHIM_TEST_ROOT}/test_cuda_graph.cpp
    ${TORCH_SHIM_TEST_ROOT}/test_cudagraph_manager.cpp
  )
endif()

add_executable(test_shim
  ${TORCH_SHIM_TEST_SRCS}
)

# TODO temporary until we can delete the old gtest polyfills.
target_compile_definitions(test_shim PRIVATE USE_GTEST)
if(USE_CUDA)
  target_compile_definitions(test_shim PRIVATE USE_CUDA)
endif()


target_link_libraries(test_shim PRIVATE gtest_main torch ${CMAKE_DL_LIBS})
# The AOTI runtime headers (test_parse_device_str.cpp) define internal-linkage
# helpers a test does not call, as test_aoti_inference sees.
target_compile_options_if_supported(test_shim -Wno-unused-function)
target_include_directories(test_shim PRIVATE ${ATen_CPU_INCLUDE})

if(INSTALL_TEST)
  install(TARGETS test_shim DESTINATION bin)
  # Install PDB files for MSVC builds
  if(MSVC AND BUILD_SHARED_LIBS)
    install(FILES $<TARGET_PDB_FILE:test_shim> DESTINATION bin OPTIONAL)
  endif()
endif()
