# - Try to find MKLDNN
#
# The following variables are optionally searched for defaults
#  MKL_FOUND             : set to true if a library implementing the CBLAS interface is found
#
# The following are set after configuration is done:
#  MKLDNN_FOUND          : set to true if mkl-dnn is found.
#  MKLDNN_INCLUDE_DIR    : path to mkl-dnn include dir.
#  MKLDNN_LIBRARIES      : list of libraries for mkl-dnn
#
# The following variables are used:
#  MKLDNN_USE_NATIVE_ARCH : Whether native CPU instructions should be used in MKLDNN. This should be turned off for
#  general packaging to avoid incompatible CPU instructions. Default: OFF.

IF(NOT MKLDNN_FOUND)
  SET(MKLDNN_LIBRARIES)
  SET(MKLDNN_INCLUDE_DIR)

  SET(MKLDNN_ROOT "${PROJECT_SOURCE_DIR}/third_party/oneDNN")

  if(USE_XPU) # Build oneDNN GPU library
    if(WIN32)
      # Windows
      set(DNNL_HOST_COMPILER "DEFAULT")
      set(DNNL_C_COMPILER "icx")
      set(SYCL_CXX_DRIVER "icx")
      set(DNNL_LIB_NAME "dnnl.lib")
    elseif(LINUX)
      # Linux
      # g++ is soft linked to /usr/bin/cxx, oneDNN would not treat it as an absolute path
      set(DNNL_HOST_COMPILER "g++")
      if("${XPU_SYCL_COMPILER}" MATCHES "icx")
        set(DNNL_C_COMPILER "icx")
        set(SYCL_CXX_DRIVER "icpx")
      elseif("${XPU_SYCL_COMPILER}" MATCHES "dpclang")
        set(DNNL_C_COMPILER "dpclang")
        set(SYCL_CXX_DRIVER "dpclang++")
      else()
        message(FATAL_ERROR "Unsupported SYCL compiler: ${XPU_SYCL_COMPILER}")
      endif()
      set(DNNL_LIB_NAME "libdnnl.a")
    else()
      MESSAGE(FATAL_ERROR "OneDNN for Intel GPU in PyTorch currently supports only Windows and Linux.
                           Detected system '${CMAKE_SYSTEM_NAME}' is not supported.")
    endif()

    if(XPU_MKLDNN_DIR_PREFIX)
      set(_xpu_mkldnn_prefix "${XPU_MKLDNN_DIR_PREFIX}")
    else()
      set(_xpu_mkldnn_prefix "${CMAKE_CURRENT_BINARY_DIR}/xpu_mkldnn_proj-prefix")
    endif()
    set(_xpu_mkldnn_src_dir "${_xpu_mkldnn_prefix}/src/xpu_mkldnn_proj")
    set(_xpu_mkldnn_build_dir "${_xpu_mkldnn_prefix}/src/xpu_mkldnn_proj-build")
    set(_xpu_mkldnn_lib "${_xpu_mkldnn_build_dir}/src/${DNNL_LIB_NAME}")

    if(EXISTS "${_xpu_mkldnn_lib}"
        AND IS_DIRECTORY "${_xpu_mkldnn_src_dir}/include"
        AND IS_DIRECTORY "${_xpu_mkldnn_build_dir}/include")
      message(STATUS "Reusing existing oneDNN XPU build: ${_xpu_mkldnn_lib}")
      add_custom_target(xpu_mkldnn_proj)
      set(XPU_MKLDNN_LIBRARIES "${_xpu_mkldnn_lib}")
      set(XPU_MKLDNN_INCLUDE "${_xpu_mkldnn_src_dir}/include" "${_xpu_mkldnn_build_dir}/include")
    else()
      set(DNNL_MAKE_COMMAND "cmake" "--build" ".")
      include(ProcessorCount)
      ProcessorCount(proc_cnt)
      if((DEFINED ENV{MAX_JOBS}) AND ("$ENV{MAX_JOBS}" LESS_EQUAL ${proc_cnt}))
        list(APPEND DNNL_MAKE_COMMAND "-j" "$ENV{MAX_JOBS}")
        if(CMAKE_GENERATOR MATCHES "Make|Ninja")
          list(APPEND DNNL_MAKE_COMMAND "--" "-l" "$ENV{MAX_JOBS}")
        endif()
      endif()
      ExternalProject_Add(xpu_mkldnn_proj
        GIT_REPOSITORY https://github.com/uxlfoundation/oneDNN
        GIT_TAG v3.14.2
        PREFIX "${_xpu_mkldnn_prefix}"
        BUILD_IN_SOURCE 0
        CMAKE_ARGS  -DCMAKE_C_COMPILER=${DNNL_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${SYCL_CXX_DRIVER}
        -DDNNL_GPU_RUNTIME=SYCL
        -DDNNL_CPU_RUNTIME=NONE
        -DDNNL_BUILD_TESTS=OFF
        -DDNNL_BUILD_EXAMPLES=OFF
        -DONEDNN_BUILD_GRAPH=ON
        -DDNNL_LIBRARY_TYPE=STATIC
        -DONEDNN_EXPERIMENTAL_GROUPED_MEMORY=ON
        -DDNNL_DPCPP_HOST_COMPILER=${DNNL_HOST_COMPILER}
        -G ${CMAKE_GENERATOR}
        BUILD_COMMAND ${DNNL_MAKE_COMMAND}
        BUILD_BYPRODUCTS "${_xpu_mkldnn_build_dir}/src/${DNNL_LIB_NAME}"
        INSTALL_COMMAND ""
      )

      ExternalProject_Get_Property(xpu_mkldnn_proj SOURCE_DIR BINARY_DIR)
      set(XPU_MKLDNN_LIBRARIES ${BINARY_DIR}/src/${DNNL_LIB_NAME})
      set(XPU_MKLDNN_INCLUDE ${SOURCE_DIR}/include ${BINARY_DIR}/include)
    endif()
    # This target would be further linked to libtorch_xpu.so.
    # The libtorch_xpu.so would contain Conv&GEMM operators that depend on
    # oneDNN primitive implementations inside libdnnl.a.
    add_library(xpu_mkldnn INTERFACE)
    add_dependencies(xpu_mkldnn xpu_mkldnn_proj)
    target_link_libraries(xpu_mkldnn INTERFACE ${XPU_MKLDNN_LIBRARIES})
    target_include_directories(xpu_mkldnn INTERFACE ${XPU_MKLDNN_INCLUDE})
  endif()

  IF(NOT APPLE AND NOT WIN32)
    MESSAGE("-- Will build oneDNN Graph")
    SET(LLGA_ROOT "${MKLDNN_ROOT}")
    SET(BUILD_ONEDNN_GRAPH ON)
    SET(ONEDNN_BUILD_GRAPH ON CACHE BOOL "" FORCE)
  ENDIF(NOT APPLE AND NOT WIN32)

  IF(EXISTS "${MKLDNN_ROOT}/include/oneapi/dnnl/dnnl_ukernel.hpp")
    IF(CPU_POWER OR CPU_RISCV)
      SET(DNNL_EXPERIMENTAL_UKERNEL OFF CACHE BOOL "" FORCE)
    ELSE()
      MESSAGE("-- Will build oneDNN UKERNEL")
      SET(DNNL_EXPERIMENTAL_UKERNEL ON CACHE BOOL "" FORCE)
    ENDIF()
  ENDIF(EXISTS "${MKLDNN_ROOT}/include/oneapi/dnnl/dnnl_ukernel.hpp")

  FIND_PACKAGE(BLAS)
  # Drop results cached from ideep's nested mkl-dnn by older build directories.
  IF(MKLDNN_INCLUDE_DIR MATCHES "/third_party/ideep/")
    UNSET(MKLDNN_INCLUDE_DIR CACHE)
  ENDIF()
  IF(LLGA_INCLUDE_DIR MATCHES "/third_party/ideep/")
    UNSET(LLGA_INCLUDE_DIR CACHE)
  ENDIF()
  FIND_PATH(MKLDNN_INCLUDE_DIR dnnl.hpp dnnl.h dnnl_ukernel.hpp dnnl_ukernel.h PATHS ${MKLDNN_ROOT} PATH_SUFFIXES include/oneapi/dnnl)
  IF(BUILD_ONEDNN_GRAPH)
    FIND_PATH(LLGA_INCLUDE_DIR dnnl_graph.hpp PATHS ${LLGA_ROOT} PATH_SUFFIXES include/oneapi/dnnl)
  ENDIF(BUILD_ONEDNN_GRAPH)

  IF(NOT MKLDNN_INCLUDE_DIR)
    MESSAGE(STATUS "MKLDNN source files not found!")
    RETURN()
  ENDIF(NOT MKLDNN_INCLUDE_DIR)
  IF(BUILD_ONEDNN_GRAPH)
    LIST(APPEND MKLDNN_INCLUDE_DIR ${LLGA_INCLUDE_DIR})
  ENDIF(BUILD_ONEDNN_GRAPH)
  IF(MKL_FOUND)
    # Append to mkldnn dependencies
    LIST(APPEND MKLDNN_LIBRARIES ${MKL_LIBRARIES})
    LIST(APPEND MKLDNN_INCLUDE_DIR ${MKL_INCLUDE_DIR})
  ELSE(MKL_FOUND)
    SET(MKLDNN_USE_MKL "NONE" CACHE STRING "" FORCE)
  ENDIF(MKL_FOUND)

  SET(MKL_cmake_included TRUE)
  IF(NOT MKLDNN_CPU_RUNTIME)
    SET(MKLDNN_CPU_RUNTIME "OMP" CACHE STRING "")
  ELSEIF(MKLDNN_CPU_RUNTIME STREQUAL "TBB")
    IF(TARGET TBB::tbb)
      MESSAGE(STATUS "MKL-DNN is using TBB")

      SET(TBB_cmake_included TRUE)
      SET(Threading_cmake_included TRUE)

      SET(DNNL_CPU_THREADING_RUNTIME ${MKLDNN_CPU_RUNTIME})
      INCLUDE_DIRECTORIES(${TBB_INCLUDE_DIR})
      LIST(APPEND EXTRA_SHARED_LIBS TBB::tbb)
    ELSE()
      MESSAGE(FATAL_ERROR "MKLDNN_CPU_RUNTIME is set to TBB but TBB is not used")
    ENDIF()
  ENDIF()
  MESSAGE(STATUS "MKLDNN_CPU_RUNTIME = ${MKLDNN_CPU_RUNTIME}")

  SET(MKLDNN_CPU_RUNTIME ${MKLDNN_CPU_RUNTIME} CACHE STRING "" FORCE)
  SET(DNNL_BUILD_TESTS FALSE CACHE BOOL "" FORCE)
  SET(DNNL_BUILD_EXAMPLES FALSE CACHE BOOL "" FORCE)
  SET(DNNL_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
  SET(DNNL_ENABLE_PRIMITIVE_CACHE TRUE CACHE BOOL "" FORCE)
  SET(DNNL_GRAPH_CPU_RUNTIME ${MKLDNN_CPU_RUNTIME} CACHE STRING "" FORCE)
  IF(APPLE AND CPU_AARCH64)
    # Without ACL, oneDNN has no optimized kernels for Apple Silicon and falls back to gemm:ref
    SET(ONEDNN_BLAS_VENDOR "ACCELERATE" CACHE STRING "" FORCE)
    # PyTorch's FindBLAS shadows CMake's one and does not define the BLAS::BLAS target oneDNN links to
    IF(NOT TARGET BLAS::BLAS)
      ADD_LIBRARY(BLAS::BLAS INTERFACE IMPORTED)
      SET_TARGET_PROPERTIES(BLAS::BLAS PROPERTIES INTERFACE_LINK_LIBRARIES "${BLAS_LIBRARIES}")
    ENDIF()
    # oneDNN includes the Accelerate.h umbrella header, whose global bfloat16_t from arm_bf16.h clashes
    # with dnnl::impl::bfloat16_t, so shadow it with a header that only provides the CBLAS interface
    # TODO: Replace the shim with -DACCELERATE_NEW_LAPACK once the oneDNN submodule includes
    # https://github.com/uxlfoundation/oneDNN/pull/6436
    SET(ONEDNN_ACCELERATE_SHIM_DIR "${CMAKE_BINARY_DIR}/onednn_accelerate_shim")
    FILE(WRITE "${ONEDNN_ACCELERATE_SHIM_DIR}/Accelerate.h"
      "#pragma once\n#define ACCELERATE_NEW_LAPACK\n#include <vecLib/cblas_new.h>\n")
  ENDIF()

  IF(BUILD_ONEDNN_GRAPH)
    SET(DNNL_GRAPH_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
  ENDIF(BUILD_ONEDNN_GRAPH)
  IF(MKLDNN_USE_NATIVE_ARCH)  # Disable HostOpts in MKLDNN unless MKLDNN_USE_NATIVE_ARCH is set.
    SET(DNNL_ARCH_OPT_FLAGS "HostOpts" CACHE STRING "" FORCE)
  ELSE()
    IF(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      IF(CPU_INTEL)
        # Do not specify arch in oneDNN build option, for the portability in older systems
        SET(DNNL_ARCH_OPT_FLAGS "" CACHE STRING "" FORCE)
      ELSEIF(CPU_AARCH64)
        SET(DNNL_ARCH_OPT_FLAGS "-mcpu=generic" CACHE STRING "" FORCE)
      ENDIF()
    ELSE()
      SET(DNNL_ARCH_OPT_FLAGS "" CACHE STRING "" FORCE)
    ENDIF()
  ENDIF()

  # pin.txt is ZenDNN v6.1.3; recheck its SPDX rows in
  # tools/linter/license_audit_manifest.toml when it changes. oneDNN still
  # prefers a ZenDNN package (ZENDNNROOT, zendnnl_DIR), and
  # ONEDNN_ZENDNN_SOURCE set to the absolute path of a local ZenDNN source tree
  # is kept. Offline builds are tracked in
  # https://github.com/pytorch/pytorch/issues/204439.
  IF(USE_MKLDNN_ZENDNN AND NOT (IS_ABSOLUTE "${ONEDNN_ZENDNN_SOURCE}" AND IS_DIRECTORY "${ONEDNN_ZENDNN_SOURCE}"))
    FILE(READ "${PROJECT_SOURCE_DIR}/third_party/zendnn/pin.txt" ZENDNN_PIN)
    SET_PROPERTY(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/third_party/zendnn/pin.txt")
    STRING(STRIP "${ZENDNN_PIN}" ZENDNN_PIN)
    SET(_zendnn_pinned_source "https://github.com/amd/ZenDNN.git@${ZENDNN_PIN}")
    # Don't warn about the URL a previous configure wrote, even if pin.txt has
    # changed since.
    IF(NOT "${ONEDNN_ZENDNN_SOURCE}" STREQUAL ""
        AND NOT "${ONEDNN_ZENDNN_SOURCE}" STREQUAL "${_zendnn_pinned_source}"
        AND NOT "${ONEDNN_ZENDNN_SOURCE}" STREQUAL "${_ZENDNN_SOURCE_WRITTEN}")
      MESSAGE(WARNING
        "Ignoring ONEDNN_ZENDNN_SOURCE=${ONEDNN_ZENDNN_SOURCE}: only an absolute "
        "path to an existing ZenDNN source tree overrides "
        "third_party/zendnn/pin.txt. Using ${_zendnn_pinned_source}.")
    ENDIF()
    SET(ONEDNN_ZENDNN_SOURCE "${_zendnn_pinned_source}" CACHE STRING "" FORCE)
    SET(_ZENDNN_SOURCE_WRITTEN "${_zendnn_pinned_source}" CACHE INTERNAL "")
  ENDIF()
  SET(ONEDNN_X64_USE_ZEN ${USE_MKLDNN_ZENDNN} CACHE BOOL "" FORCE)

  IF(ONEDNN_ACCELERATE_SHIM_DIR)
    GET_DIRECTORY_PROPERTY(_saved_include_dirs INCLUDE_DIRECTORIES)
    INCLUDE_DIRECTORIES(BEFORE ${ONEDNN_ACCELERATE_SHIM_DIR})
  ENDIF()
  ADD_SUBDIRECTORY(${MKLDNN_ROOT})
  IF(ONEDNN_ACCELERATE_SHIM_DIR)
    SET_DIRECTORY_PROPERTIES(PROPERTIES INCLUDE_DIRECTORIES "${_saved_include_dirs}")
  ENDIF()

  IF(NOT TARGET dnnl)
    MESSAGE("Failed to include MKL-DNN target")
    RETURN()
  ENDIF(NOT TARGET dnnl)

  # oneDNN fetches ZenDNN at configure time, so its notices cannot be listed in
  # pyproject.toml license-files. A ZenDNN package found through zendnnl_DIR
  # does not ship them. Keep the files in sync with oneDNN's
  # zendnn_install_package(), which does not run when oneDNN is a subproject.
  IF(USE_MKLDNN_ZENDNN AND SKBUILD)
    IF(zendnnl_DIR)
      MESSAGE(WARNING
        "ZenDNN license files are not installed into the wheel when building "
        "against the ZenDNN package at ${zendnnl_DIR}.")
    ELSE()
      SET(_zendnn_licenses "${SKBUILD_METADATA_DIR}/licenses/third_party/zendnn")
      SET(_zendnn_deps "${ZENDNNL_SOURCE_DIR}/dependencies")
      INSTALL(FILES
        "${ZENDNNL_SOURCE_DIR}/LICENSE"
        "${ZENDNNL_SOURCE_DIR}/THIRD-PARTY-NOTICES"
        DESTINATION "${_zendnn_licenses}")
      INSTALL(FILES
        "${_zendnn_deps}/aocldlp/LICENSE"
        "${_zendnn_deps}/aocldlp/NOTICES"
        DESTINATION "${_zendnn_licenses}/aocl-dlp")
      INSTALL(FILES
        "${_zendnn_deps}/aoclutils/License.txt"
        "${_zendnn_deps}/aoclutils/NOTICES.txt"
        DESTINATION "${_zendnn_licenses}/aocl-utils")
      INSTALL(FILES "${_zendnn_deps}/json/LICENSE.MIT"
        DESTINATION "${_zendnn_licenses}/nlohmann-json")
    ENDIF()
  ENDIF()

  IF(NOT APPLE AND CMAKE_COMPILER_IS_GNUCC)
    TARGET_COMPILE_OPTIONS(dnnl PRIVATE -Wno-maybe-uninitialized)
    TARGET_COMPILE_OPTIONS(dnnl PRIVATE -Wno-strict-overflow)
    TARGET_COMPILE_OPTIONS(dnnl PRIVATE -Wno-error=strict-overflow)
  ENDIF(NOT APPLE AND CMAKE_COMPILER_IS_GNUCC)
  LIST(APPEND MKLDNN_LIBRARIES ${MKL_OPENMP_LIBRARY})
  LIST(APPEND MKLDNN_LIBRARIES dnnl)

  SET(MKLDNN_FOUND TRUE)
  MESSAGE(STATUS "Found MKL-DNN: TRUE")

ENDIF(NOT MKLDNN_FOUND)
