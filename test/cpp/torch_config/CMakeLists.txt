# Run with a Windows multi-config generator, then ctest -C Debug and -C Release.
cmake_minimum_required(VERSION 3.18)
project(torch_config_test NONE)
enable_testing()

# Exercise the package template without building two copies of LibTorch.
set(BUILD_SHARED_LIBS ON)
set(USE_CUDA OFF)
set(USE_XPU OFF)
set(TORCH_VERSION 1.0.0)
set(templates "${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake")
set(release "${CMAKE_CURRENT_BINARY_DIR}/release")
set(debug "${CMAKE_CURRENT_BINARY_DIR}/debug libs")
set(Torch_DIR "${release}/share/cmake/Torch")
set(Caffe2_DIR "${release}/share/cmake/Caffe2")
configure_file("${templates}/TorchConfig.cmake.in" "${Torch_DIR}/TorchConfig.cmake" @ONLY)
configure_file("${templates}/TorchConfigVersion.cmake.in"
               "${debug}/share/cmake/Torch/TorchConfigVersion.cmake" @ONLY)
file(WRITE "${Caffe2_DIR}/Caffe2Config.cmake" [=[
  foreach(lib torch torch_cpu c10)
    add_library(${lib} SHARED IMPORTED)
    set_target_properties(${lib} PROPERTIES
      IMPORTED_CONFIGURATIONS RELEASE
      IMPORTED_IMPLIB_RELEASE "${TORCH_INSTALL_PREFIX}/lib/${lib}.lib"
      IMPORTED_LOCATION_RELEASE "${TORCH_INSTALL_PREFIX}/lib/${lib}.dll")
  endforeach()
]=])
file(WRITE "${debug}/share/cmake/Caffe2/Caffe2Targets-debug.cmake" [=[
  foreach(lib torch torch_cpu c10)
    set_property(TARGET ${lib} APPEND PROPERTY IMPORTED_CONFIGURATIONS DEBUG)
    set_target_properties(${lib} PROPERTIES
      IMPORTED_IMPLIB_DEBUG "${_IMPORT_PREFIX}/lib/${lib}.lib"
      IMPORTED_LOCATION_DEBUG "${_IMPORT_PREFIX}/lib/${lib}.dll")
  endforeach()
]=])
foreach(prefix "${release}" "${debug}")
  file(MAKE_DIRECTORY "${prefix}/lib")
  foreach(lib torch torch_cpu c10)
    file(TOUCH "${prefix}/lib/${lib}.lib" "${prefix}/lib/${lib}.dll")
  endforeach()
endforeach()

set(TORCH_DEBUG_INSTALL_PREFIX "${debug}")
find_package(Torch REQUIRED)
set(expected "$<IF:$<CONFIG:Debug>,${debug},${release}>/lib")
file(GENERATE OUTPUT actual-$<CONFIG>.txt
     CONTENT "$<TARGET_FILE:torch>;$<TARGET_LINKER_FILE:torch_cpu>;${TORCH_LIBRARIES}")
file(GENERATE OUTPUT expected-$<CONFIG>.txt
     CONTENT "${expected}/torch.dll;${expected}/torch_cpu.lib;torch;${expected}/c10.lib")
add_test(NAME torch_config COMMAND "${CMAKE_COMMAND}" -E compare_files
         actual-$<CONFIG>.txt expected-$<CONFIG>.txt)
