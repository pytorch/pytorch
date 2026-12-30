# RPATH stuff
# see https://cmake.org/Wiki/CMake_RPATH_handling
if(APPLE)
  set(CMAKE_MACOSX_RPATH ON)
  set(_rpath_portable_origin "@loader_path")
else()
  set(_rpath_portable_origin $ORIGIN)
endif(APPLE)
# Use separate rpaths during build and install phases
set(CMAKE_SKIP_BUILD_RPATH  FALSE)
# Don't use the install-rpath during the build phase
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
set(CMAKE_INSTALL_RPATH "${_rpath_portable_origin}")
# Automatically add all linked folders that are NOT in the build directory to
# the rpath (per library?)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

 # UBSAN triggers when compiling protobuf, so we need to disable it.
set(UBSAN_FLAG "-fsanitize=undefined")

# ---[ CUDA
if(USE_CUDA)
  # public/*.cmake uses CAFFE2_USE_*
  set(CAFFE2_USE_CUDA ${USE_CUDA})
  set(CAFFE2_USE_CUDNN ${USE_CUDNN})
  set(CAFFE2_USE_CUSPARSELT ${USE_CUSPARSELT})
  set(CAFFE2_USE_CUFILE ${USE_CUFILE})
  set(CAFFE2_USE_NVRTC ${USE_NVRTC})
  include(${CMAKE_CURRENT_LIST_DIR}/public/cuda.cmake)
  if(CAFFE2_USE_CUDA)
    # A helper variable recording the list of Caffe2 dependent libraries
    # torch::cudart is dealt with separately, due to CUDA_ADD_LIBRARY
    # design reason (it adds CUDA_LIBRARIES itself).
    set(Caffe2_PUBLIC_CUDA_DEPENDENCY_LIBS )
    list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS caffe2::cufft caffe2::cublas)
    if(CAFFE2_USE_CUDNN)
      if(NOT CAFFE2_USE_NVRTC)
        message(FATAL_ERROR
          "USE_CUDNN requires USE_NVRTC (required by cudnn_frontend 1.21+). "
          "Please set -DUSE_NVRTC=ON or disable cuDNN with -DUSE_CUDNN=OFF.")
      endif()
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS torch::cudnn)
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS caffe2::nvrtc_runtime)
    else()
      caffe2_update_option(USE_CUDNN OFF)
    endif()
    if(NOT CAFFE2_USE_NVRTC)
      caffe2_update_option(USE_NVRTC OFF)
    endif()
    if(CAFFE2_USE_CUSPARSELT)
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS torch::cusparselt)
    else()
      caffe2_update_option(USE_CUSPARSELT OFF)
    endif()
    if(CAFFE2_USE_CUFILE)
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS torch::cufile)
    endif()
    find_program(SCCACHE_EXECUTABLE sccache)
    if(SCCACHE_EXECUTABLE)
      # Using RSP/--options-file renders output noncacheable by sccache
      # as they fall under `multiple input files` non-cacheable rule
      set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES 0)
      set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
      set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS 0)
    endif()
  else()
    message(WARNING
      "Not compiling with CUDA. Suppress this warning with "
      "-DUSE_CUDA=OFF.")
    caffe2_update_option(USE_CUDA OFF)
    caffe2_update_option(USE_CUDNN OFF)
    caffe2_update_option(USE_CUSPARSELT OFF)
    caffe2_update_option(USE_NVRTC OFF)
    set(CAFFE2_USE_CUDA OFF)
    set(CAFFE2_USE_CUDNN OFF)
    set(CAFFE2_USE_CUSPARSELT OFF)
    set(CAFFE2_USE_CUFILE OFF)
    set(CAFFE2_USE_NVRTC OFF)
  endif()
endif()

# ---[ XPU
if(USE_XPU)
  include(${CMAKE_CURRENT_LIST_DIR}/public/xpu.cmake)
  if(NOT PYTORCH_FOUND_XPU)
    message(WARNING "Not compiling with XPU. Could NOT find SYCL. "
    "Suppress this warning with -DUSE_XPU=OFF.")
    caffe2_update_option(USE_XPU OFF)
  endif()
  add_compile_definitions(${XPU_HOST_CXX_DEFINITIONS})
endif()

# ---[ Custom Protobuf
if(CAFFE2_CMAKE_BUILDING_WITH_MAIN_REPO)
  include(${CMAKE_CURRENT_LIST_DIR}/ProtoBuf.cmake)
endif()

if(USE_ASAN OR USE_LSAN OR USE_TSAN)
  find_package(Sanitizer REQUIRED)
  if(USE_ASAN)
    if(TARGET Sanitizer::address)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::address)
      # torch_hip needs the sanitizer linked so HIP-side TUs participate
      # in the libstdc++ container annotations propagated via
      # Sanitizer::address (see cmake/Modules/FindSanitizer.cmake).
      if(USE_ROCM)
        list(APPEND Caffe2_HIP_DEPENDENCY_LIBS Sanitizer::address)
        # Disable jiterator under ROCm + ASAN: jiterator JITs kernels
        # through hiprtc and we haven't set up an ASAN-aware hiprtc
        # runtime. Read by the AT_USE_JITERATOR() gate in
        # aten/src/ATen/jit_macros.h.
        add_compile_definitions(AT_DISABLE_JITERATOR)
      endif()
    else()
      message(WARNING "ASAN not found. Suppress this warning with -DUSE_ASAN=OFF.")
      caffe2_update_option(USE_ASAN OFF)
    endif()
    # UBSan (-fsanitize=undefined) combined with ASAN on ROCm Clang
    # causes ASAN global metadata to reference unaligned original
    # globals instead of aligned __sanitized_padded_global copies,
    # triggering an unconditional alignment check abort in the ASAN
    # runtime. Skip UBSan under USE_ROCM until that interaction is fixed.
    if(TARGET Sanitizer::undefined AND NOT USE_ROCM)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::undefined)
    endif()
  endif()
  if(USE_LSAN)
    if(TARGET Sanitizer::leak)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::leak)
    else()
      message(WARNING "LSAN not found. Suppress this warning with -DUSE_LSAN=OFF.")
      caffe2_update_option(USE_LSAN OFF)
    endif()
  endif()
  if(USE_TSAN)
    if(TARGET Sanitizer::thread)
      # Use global flags so that all targets (including executables like
      # torch_shm_manager that don't link torch_cpu) get TSan instrumentation.
      add_compile_options(-fsanitize=thread)
      add_link_options(-fsanitize=thread)
    else()
      message(WARNING "TSAN not found. Suppress this warning with -DUSE_TSAN=OFF.")
      caffe2_update_option(USE_TSAN OFF)
    endif()
  endif()
endif()

# ---[ Threads
find_package(Threads REQUIRED)
if(TARGET Threads::Threads)
  list(APPEND Caffe2_DEPENDENCY_LIBS Threads::Threads)
else()
  message(FATAL_ERROR
      "Cannot find threading library. PyTorch requires Threads to compile.")
endif()

# ---[ BLAS

set(AT_MKLDNN_ACL_ENABLED 0)
set(AT_MKLDNN_ENABLED 0)
set(AT_MKL_ENABLED 0)
set(AT_KLEIDIAI_ENABLED 0)
set(AT_USE_EIGEN_SPARSE 0)
# setting default preferred BLAS options if not already present.
set(BLAS "MKL" CACHE STRING "Selected BLAS library")
set_property(CACHE BLAS PROPERTY STRINGS "ATLAS;BLIS;Eigen;FLAME;Generic;MKL;OpenBLAS;vecLib;APL")
message(STATUS "Trying to find preferred BLAS backend of choice: " ${BLAS})
set(BLAS_CHECK_F2C 0)

if(BLAS STREQUAL "Eigen")
  # Eigen is header-only and we do not have any dependent libraries
  set(CAFFE2_USE_EIGEN_FOR_BLAS ON)
elseif(BLAS STREQUAL "ATLAS")
  find_package(Atlas REQUIRED)
  include_directories(SYSTEM ${Atlas_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${Atlas_LIBRARIES})
  set(BLAS_INFO "atlas")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${Atlas_LIBRARIES})
  set(BLAS_CHECK_F2C 1)
elseif(BLAS STREQUAL "OpenBLAS")
  find_package(OpenBLAS REQUIRED)
  include_directories(SYSTEM ${OpenBLAS_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${OpenBLAS_LIB})
  set(BLAS_INFO "open")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${OpenBLAS_LIB})
  set(BLAS_CHECK_F2C 1)
elseif(BLAS STREQUAL "BLIS")
  find_package(BLIS REQUIRED)
  include_directories(SYSTEM ${BLIS_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${BLIS_LIB})
  set(BLAS_INFO "blis")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${BLIS_LIB})
  set(BLAS_CHECK_F2C 1)
elseif(BLAS STREQUAL "MKL")
  if(BLAS_SET_BY_USER)
    find_package(MKL REQUIRED)
  else()
    find_package(MKL QUIET)
  endif()
  include(${CMAKE_CURRENT_LIST_DIR}/public/mkl.cmake)
  if(MKL_FOUND)
    message(STATUS "MKL libraries: ${MKL_LIBRARIES}")
    message(STATUS "MKL include directory: ${MKL_INCLUDE_DIR}")
    message(STATUS "MKL OpenMP type: ${MKL_OPENMP_TYPE}")
    message(STATUS "MKL OpenMP library: ${MKL_OPENMP_LIBRARY}")
    include_directories(AFTER SYSTEM ${MKL_INCLUDE_DIR})
    list(APPEND Caffe2_PUBLIC_DEPENDENCY_LIBS caffe2::mkl)
    set(CAFFE2_USE_MKL ON)
    set(BLAS_INFO "mkl")
    set(BLAS_FOUND 1)
    set(BLAS_LIBRARIES ${MKL_LIBRARIES})
  else()
    message(WARNING "MKL could not be found. Defaulting to Eigen")
    set(CAFFE2_USE_EIGEN_FOR_BLAS ON)
    set(CAFFE2_USE_MKL OFF)
  endif()
elseif(BLAS STREQUAL "NVPL")
  find_package(NVPL_BLAS REQUIRED)
  list(APPEND Caffe2_DEPENDENCY_LIBS nvpl::blas_lp64_omp)
  set(BLAS_INFO "nvpl")
  set(BLAS_FOUND 1)
  set(BLAS_USE_CBLAS_DOT TRUE)
  set(BLAS_CHECK_F2C 1)
elseif(BLAS STREQUAL "vecLib")
  find_package(vecLib REQUIRED)
  include_directories(SYSTEM ${vecLib_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${vecLib_LINKER_LIBS})
  set(BLAS_INFO "veclib")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${vecLib_LINKER_LIBS})
elseif(BLAS STREQUAL "FlexiBLAS")
  find_package(FlexiBLAS REQUIRED)
  include_directories(SYSTEM ${FlexiBLAS_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${FlexiBLAS_LIB})
  set(BLAS_INFO "flexi")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${FlexiBLAS_LIB})
  set(BLAS_CHECK_F2C 1)
elseif(BLAS STREQUAL "APL")
  find_package(APL REQUIRED)
  include_directories(SYSTEM ${APL_INCLUDE_DIR})
  set(BLAS_INFO "apl")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${APL_LIBRARIES})
  set(BLAS_CHECK_F2C 1)
elseif(BLAS STREQUAL "Generic")
  # On Debian family, the CBLAS ABIs have been merged into libblas.so
  include(cmake/GenericBLAS.cmake)
  find_library(BLAS_LIBRARIES NAMES ${GENERIC_BLAS})
  message("-- Using BLAS: ${BLAS_LIBRARIES}")
  list(APPEND Caffe2_DEPENDENCY_LIBS ${BLAS_LIBRARIES})
  set(GENERIC_BLAS_FOUND TRUE)
  set(BLAS_INFO "generic")
  set(BLAS_FOUND 1)
  set(BLAS_CHECK_F2C 1)
else()
  message(FATAL_ERROR "Unrecognized BLAS option: " ${BLAS})
endif()

# Determine if blas was compiled with the f2c conventions
if(BLAS_LIBRARIES AND BLAS_CHECK_F2C)
  include(cmake/BLAS_ABI.cmake)
endif()

if(USE_EIGEN_SPARSE AND BLAS_INFO STREQUAL "mkl")
  message(WARNING "Disabling USE_EIGEN_SPARSE because MKL is enabled")
  set(USE_EIGEN_SPARSE OFF)
endif()

if(USE_EIGEN_SPARSE)
  set(AT_USE_EIGEN_SPARSE 1)
endif()

set(AT_MKL_SEQUENTIAL 0)
set(USE_BLAS 1)
if(NOT (ATLAS_FOUND OR BLIS_FOUND OR GENERIC_BLAS_FOUND OR MKL_FOUND OR OpenBLAS_FOUND OR VECLIB_FOUND OR FlexiBLAS_FOUND OR NVPL_BLAS_FOUND OR APL_FOUND))
  message(WARNING "Preferred BLAS (" ${BLAS} ") cannot be found, now searching for a general BLAS library")
  find_package(BLAS)
  if(NOT BLAS_FOUND)
    set(USE_BLAS 0)
  endif()
endif()

if(MKL_FOUND)
  if("${MKL_THREADING}" STREQUAL "SEQ")
    set(AT_MKL_SEQUENTIAL 1)
  endif()
  set(AT_MKL_ENABLED 1)
endif()

# --- [ PocketFFT
set(AT_POCKETFFT_ENABLED 0)
if(NOT AT_MKL_ENABLED)
  set(POCKETFFT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/pocketfft/")
  if(NOT EXISTS "${POCKETFFT_INCLUDE_DIR}")
    message(FATAL_ERROR "pocketfft directory not found, expected ${POCKETFFT_INCLUDE_DIR}")
  elseif(NOT EXISTS "${POCKETFFT_INCLUDE_DIR}/pocketfft_hdronly.h")
    message(FATAL_ERROR "pocketfft headers not found in ${POCKETFFT_INCLUDE_DIR}")
  endif()

  set(AT_POCKETFFT_ENABLED 1)
  message(STATUS "Using pocketfft in directory: ${POCKETFFT_INCLUDE_DIR}")
endif()

# ---[ Dependencies
# NNPACK and family (QNNPACK, PYTORCH_QNNPACK, and XNNPACK) can download and
# compile their dependencies in isolation as part of their build.  These dependencies
# are then linked statically with PyTorch.  To avoid the possibility of a version
# mismatch between these shared dependencies, explicitly declare our intent to these
# libraries that we are interested in using the exact same source dependencies for all.

if(USE_PYTORCH_QNNPACK OR USE_XNNPACK)
  set(DISABLE_NNPACK_AND_FAMILY OFF)

  # Sanity checks - Can we actually build NNPACK and family given the configuration provided?
  # Disable them and warn the user if not.

  if(IOS)
    list(LENGTH IOS_ARCH IOS_ARCH_COUNT)
    if(IOS_ARCH_COUNT GREATER 1)
      message(WARNING
        "Multi-architecture (${IOS_ARCH}) builds are not supported in {Q/X}NNPACK. "
        "Specify a single architecture in IOS_ARCH and re-configure, or "
        "turn this warning off by USE_{Q/X}NNPACK=OFF.")
      set(DISABLE_NNPACK_AND_FAMILY ON)
    endif()
    if(NOT IOS_ARCH MATCHES "^(i386|x86_64|armv7.*|arm64.*)$")
      message(WARNING
        "Target architecture \"${IOS_ARCH}\" is not supported in {Q/X}NNPACK. "
        "Supported architectures are x86, x86-64, ARM, and ARM64. "
        "Turn this warning off by USE_{Q/X}NNPACK=OFF.")
      set(DISABLE_NNPACK_AND_FAMILY ON)
    endif()
  else()
    if(NOT IOS AND NOT (CMAKE_SYSTEM_NAME MATCHES "^(Android|Linux|Darwin|Windows)$"))
      message(WARNING
        "Target platform \"${CMAKE_SYSTEM_NAME}\" is not supported in {Q/X}NNPACK. "
        "Supported platforms are Android, iOS, Linux, and macOS. "
        "Turn this warning off by USE_{Q/X}NNPACK=OFF.")
      set(DISABLE_NNPACK_AND_FAMILY ON)
    endif()
    if(NOT IOS AND NOT (CMAKE_SYSTEM_PROCESSOR MATCHES "^(i686|AMD64|x86_64|armv[0-9].*|arm64|aarch64)$"))
      message(WARNING
        "Target architecture \"${CMAKE_SYSTEM_PROCESSOR}\" is not supported in {Q/X}NNPACK. "
        "Supported architectures are x86, x86-64, ARM, and ARM64. "
        "Turn this warning off by USE_{Q/X}NNPACK=OFF.")
      set(DISABLE_NNPACK_AND_FAMILY ON)
    endif()
  endif()

  if(DISABLE_NNPACK_AND_FAMILY)
    caffe2_update_option(USE_PYTORCH_QNNPACK OFF)
    caffe2_update_option(USE_XNNPACK OFF)
  else()
    # Disable unsupported NNPack combinations with MSVC
    if(MSVC)
      caffe2_update_option(USE_PYTORCH_QNNPACK OFF)
    endif()

    set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party")

    if(NOT DEFINED CPUINFO_SOURCE_DIR)
      set(CPUINFO_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/cpuinfo" CACHE STRING "cpuinfo source directory")
    endif()
    if(NOT DEFINED FP16_SOURCE_DIR)
      set(FP16_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/FP16" CACHE STRING "FP16 source directory")
    endif()
    if(NOT DEFINED FXDIV_SOURCE_DIR)
      set(FXDIV_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/FXdiv" CACHE STRING "FXdiv source directory")
    endif()
    if(NOT DEFINED PSIMD_SOURCE_DIR)
      set(PSIMD_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/psimd" CACHE STRING "PSimd source directory")
    endif()
    if(NOT DEFINED PTHREADPOOL_SOURCE_DIR)
      set(PTHREADPOOL_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/pthreadpool" CACHE STRING "pthreadpool source directory")
    endif()
  endif()
else()
  set(DISABLE_NNPACK_AND_FAMILY ON)
endif()

set(CONFU_DEPENDENCIES_SOURCE_DIR ${PROJECT_BINARY_DIR}/confu-srcs
  CACHE PATH "Confu-style dependencies source directory")
set(CONFU_DEPENDENCIES_BINARY_DIR ${PROJECT_BINARY_DIR}/confu-deps
  CACHE PATH "Confu-style dependencies binary directory")

# ---[ pthreadpool
# Only add a dependency on pthreadpool if we are building any of the
# libraries in the {Q/X}NNPACK family.
if(NOT DISABLE_NNPACK_AND_FAMILY)
  set(USE_PTHREADPOOL ON CACHE BOOL "" FORCE)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DUSE_PTHREADPOOL")

  if(NOT TARGET pthreadpool)
    if(USE_SYSTEM_PTHREADPOOL)
      add_library(pthreadpool SHARED IMPORTED)
      find_library(PTHREADPOOL_LIBRARY pthreadpool)
      set_property(TARGET pthreadpool PROPERTY IMPORTED_LOCATION "${PTHREADPOOL_LIBRARY}")
      if(NOT PTHREADPOOL_LIBRARY)
        message(FATAL_ERROR "Cannot find pthreadpool")
      endif()
      message("-- Found pthreadpool: ${PTHREADPOOL_LIBRARY}")
    else()
      if(NOT DEFINED PTHREADPOOL_SOURCE_DIR)
        set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party")
        set(PTHREADPOOL_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/pthreadpool" CACHE STRING "pthreadpool source directory")
      endif()

      set(PTHREADPOOL_BUILD_TESTS OFF CACHE BOOL "")
      set(PTHREADPOOL_BUILD_BENCHMARKS OFF CACHE BOOL "")
      set(PTHREADPOOL_LIBRARY_TYPE "static" CACHE STRING "")
      set(PTHREADPOOL_ALLOW_DEPRECATED_API ON CACHE BOOL "")
      add_subdirectory(
        "${PTHREADPOOL_SOURCE_DIR}"
        "${CONFU_DEPENDENCIES_BINARY_DIR}/pthreadpool")
      set_property(TARGET pthreadpool PROPERTY POSITION_INDEPENDENT_CODE ON)
    endif()

    list(APPEND Caffe2_DEPENDENCY_LIBS pthreadpool)
  endif()
else()
  set(USE_PTHREADPOOL OFF CACHE BOOL "" FORCE)
endif()

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(s390x|ppc64le)$")
  # ---[ Caffe2 uses cpuinfo library in the thread pool
  # ---[ But it doesn't support s390x/powerpc and thus not used on s390x/powerpc
  if(NOT TARGET cpuinfo AND USE_SYSTEM_CPUINFO)
    add_library(cpuinfo SHARED IMPORTED)
    find_library(CPUINFO_LIBRARY cpuinfo)
    if(NOT CPUINFO_LIBRARY)
      message(FATAL_ERROR "Cannot find cpuinfo")
    endif()
    message("Found cpuinfo: ${CPUINFO_LIBRARY}")
    set_target_properties(cpuinfo PROPERTIES IMPORTED_LOCATION "${CPUINFO_LIBRARY}")
  elseif(NOT TARGET cpuinfo)
    if(NOT DEFINED CPUINFO_SOURCE_DIR)
      set(CPUINFO_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../third_party/cpuinfo" CACHE STRING "cpuinfo source directory")
    endif()

    set(CPUINFO_BUILD_TOOLS OFF CACHE BOOL "")
    set(CPUINFO_BUILD_UNIT_TESTS OFF CACHE BOOL "")
    set(CPUINFO_BUILD_MOCK_TESTS OFF CACHE BOOL "")
    set(CPUINFO_BUILD_BENCHMARKS OFF CACHE BOOL "")
    set(CPUINFO_LIBRARY_TYPE "static" CACHE STRING "")
    set(CPUINFO_LOG_LEVEL "error" CACHE STRING "")
    if(MSVC)
      if(CAFFE2_USE_MSVC_STATIC_RUNTIME)
        set(CPUINFO_RUNTIME_TYPE "static" CACHE STRING "")
      else()
        set(CPUINFO_RUNTIME_TYPE "shared" CACHE STRING "")
      endif()
    endif()
    add_subdirectory(
      "${CPUINFO_SOURCE_DIR}"
      "${CONFU_DEPENDENCIES_BINARY_DIR}/cpuinfo")
    # We build static version of cpuinfo but link
    # them into a shared library for Caffe2, so they need PIC.
    set_property(TARGET cpuinfo PROPERTY POSITION_INDEPENDENT_CODE ON)
  endif()
endif()


# ---[ PYTORCH_QNNPACK
set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party")
if(USE_PYTORCH_QNNPACK)
    if(NOT DEFINED PYTORCH_QNNPACK_SOURCE_DIR)
      set(PYTORCH_QNNPACK_SOURCE_DIR "${PROJECT_SOURCE_DIR}/aten/src/ATen/native/quantized/cpu/qnnpack" CACHE STRING "QNNPACK source directory")
    endif()

    if(NOT TARGET pytorch_qnnpack)
      set(PYTORCH_QNNPACK_BUILD_TESTS OFF CACHE BOOL "")
      set(PYTORCH_QNNPACK_BUILD_BENCHMARKS OFF CACHE BOOL "")
      set(PYTORCH_QNNPACK_LIBRARY_TYPE "static" CACHE STRING "")
      add_subdirectory(
        "${PYTORCH_QNNPACK_SOURCE_DIR}"
        "${CONFU_DEPENDENCIES_BINARY_DIR}/pytorch_qnnpack")
      # We build static versions of QNNPACK and pthreadpool but link
      # them into a shared library for Caffe2, so they need PIC.
      set_property(TARGET pytorch_qnnpack PROPERTY POSITION_INDEPENDENT_CODE ON)
      set_property(TARGET cpuinfo PROPERTY POSITION_INDEPENDENT_CODE ON)
      # QNNPACK depends on gemmlowp headers
      target_include_directories(pytorch_qnnpack PRIVATE "${CAFFE2_THIRD_PARTY_ROOT}/gemmlowp")
    endif()

    list(APPEND Caffe2_DEPENDENCY_LIBS pytorch_qnnpack)
endif()

# ---[ XNNPACK
if(USE_XNNPACK AND NOT USE_SYSTEM_XNNPACK)
  if(NOT DEFINED XNNPACK_SOURCE_DIR)
    set(XNNPACK_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/XNNPACK" CACHE STRING "XNNPACK source directory")
  endif()

  if(NOT DEFINED XNNPACK_INCLUDE_DIR)
    set(XNNPACK_INCLUDE_DIR "${XNNPACK_SOURCE_DIR}/include" CACHE STRING "XNNPACK include directory")
  endif()

  if(NOT TARGET XNNPACK OR NOT TARGET microkernels-prod)
    set(XNNPACK_LIBRARY_TYPE "static" CACHE STRING "")
    set(XNNPACK_BUILD_BENCHMARKS OFF CACHE BOOL "")
    set(XNNPACK_BUILD_TESTS OFF CACHE BOOL "")

    # Disable ARM BF16 and FP16 vector for now; unused and causes build failures because
    # these new ISA features may not be supported on older compilers
    set(XNNPACK_ENABLE_ARM_BF16 OFF CACHE BOOL "")

    # Disable AVXVNNI for now, older clang versions seem not to support it
    # (clang 12 is where avx-vnni support is added)
    set(XNNPACK_ENABLE_AVXVNNI OFF CACHE BOOL "")

    # Disable I8MM For CI since clang 9 does not support neon i8mm.
    set(XNNPACK_ENABLE_ARM_I8MM OFF CACHE BOOL "")

    # Disable avxvnni int8
    set(XNNPACK_ENABLE_AVXVNNIINT8 OFF CACHE BOOL "")

    # Older MSVC versions don't support AVX512FP. TODO Minimum version support?
    IF(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
      set(XNNPACK_ENABLE_AVX512FP16  OFF CACHE BOOL "")
    ENDIF()

    # Setting this global PIC flag for all XNNPACK targets.
    # This is needed for Object libraries within XNNPACK which must
    # be PIC to successfully link this static libXNNPACK with pytorch
    set(__caffe2_CMAKE_POSITION_INDEPENDENT_CODE_FLAG ${CMAKE_POSITION_INDEPENDENT_CODE})
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    if(WIN32)
      # Disable libm dependency explicitly to avoid symbol conflict for XNNPACK as
      # Windows runtime has provided the math functions - #134989
      set(XNNPACK_BUILD_WITH_LIBM OFF CACHE BOOL "")
    endif()

    add_subdirectory(
      "${XNNPACK_SOURCE_DIR}"
      "${CONFU_DEPENDENCIES_BINARY_DIR}/XNNPACK")

    if(CMAKE_C_COMPILER_ID STREQUAL "GNU" AND CMAKE_C_COMPILER_VERSION VERSION_GREATER_EQUAL "14")
      foreach(xnn_tgt IN ITEMS XNNPACK microkernels-prod microkernels-all)
          target_compile_options(${xnn_tgt} PRIVATE -Wno-error=incompatible-pointer-types)
      endforeach()
    endif()

    # Revert to whatever it was before
    set(CMAKE_POSITION_INDEPENDENT_CODE ${__caffe2_CMAKE_POSITION_INDEPENDENT_CODE_FLAG})
  endif()

  include_directories(SYSTEM ${XNNPACK_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS XNNPACK microkernels-prod)
elseif(NOT TARGET XNNPACK AND USE_SYSTEM_XNNPACK)
  add_library(XNNPACK SHARED IMPORTED)
  add_library(microkernels-prod SHARED IMPORTED)
  find_library(XNNPACK_LIBRARY XNNPACK)
  find_library(microkernels-prod_LIBRARY microkernels-prod)
  set_property(TARGET XNNPACK PROPERTY IMPORTED_LOCATION "${XNNPACK_LIBRARY}")
  set_property(TARGET microkernels-prod PROPERTY IMPORTED_LOCATION "${microkernels-prod_LIBRARY}")
  if(NOT XNNPACK_LIBRARY OR NOT microkernels-prod_LIBRARY)
    message(FATAL_ERROR "Cannot find XNNPACK")
  endif()
  message("-- Found XNNPACK: ${XNNPACK_LIBRARY}")
  list(APPEND Caffe2_DEPENDENCY_LIBS XNNPACK microkernels-prod)
endif()

# ---[ gflags
if(USE_GFLAGS)
  include(${CMAKE_CURRENT_LIST_DIR}/public/gflags.cmake)
  if(NOT TARGET gflags)
    message(WARNING
        "gflags is not found. Caffe2 will build without gflags support but "
        "it is strongly recommended that you install gflags. Suppress this "
        "warning with -DUSE_GFLAGS=OFF")
    caffe2_update_option(USE_GFLAGS OFF)
  endif()
endif()

# ---[ Google-glog
if(USE_GLOG)
  include(${CMAKE_CURRENT_LIST_DIR}/public/glog.cmake)
  if(TARGET glog::glog)
    set(CAFFE2_USE_GOOGLE_GLOG 1)
  else()
    message(WARNING
        "glog is not found. Caffe2 will build without glog support but it is "
        "strongly recommended that you install glog. Suppress this warning "
        "with -DUSE_GLOG=OFF")
    caffe2_update_option(USE_GLOG OFF)
  endif()
endif()


# ---[ Googletest and benchmark
if(BUILD_TEST)
  # Preserve build options.
  set(TEMP_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})

  # We will build gtest as static libs and embed it directly into the binary.
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libs" FORCE)

  # For gtest, we will simply embed it into our test binaries, so we won't
  # need to install it.
  set(INSTALL_GTEST OFF CACHE BOOL "Install gtest." FORCE)
  set(BUILD_GMOCK ON CACHE BOOL "Build gmock." FORCE)

  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/googletest)
  include_directories(BEFORE SYSTEM ${CMAKE_CURRENT_LIST_DIR}/../third_party/googletest/googletest/include)
  include_directories(BEFORE SYSTEM ${CMAKE_CURRENT_LIST_DIR}/../third_party/googletest/googlemock/include)

  # We will not need to test benchmark lib itself.
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "Disable benchmark testing as we don't need it.")
  # We will not need to install benchmark since we link it statically.
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "Disable benchmark install to avoid overwriting vendor install.")
  if(NOT USE_SYSTEM_BENCHMARK)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/benchmark)
    # Clang 23+ classifies __COUNTER__ in preprocessor conditions as a C2y
    # extension. benchmark enables -Werror so this becomes fatal. Suppress
    # only that warning on affected compilers without touching the submodule.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "23.0")
      if(TARGET benchmark)
        target_compile_options(benchmark PRIVATE -Wno-c2y-extensions)
      endif()
      if(TARGET benchmark_main)
        target_compile_options(benchmark_main PRIVATE -Wno-c2y-extensions)
      endif()
    endif()
  else()
    add_library(benchmark SHARED IMPORTED)
    find_library(BENCHMARK_LIBRARY benchmark)
    if(NOT BENCHMARK_LIBRARY)
      message(FATAL_ERROR "Cannot find google benchmark library")
    endif()
    message("-- Found benchmark: ${BENCHMARK_LIBRARY}")
    set_property(TARGET benchmark PROPERTY IMPORTED_LOCATION ${BENCHMARK_LIBRARY})
  endif()

  # Recover build options.
  set(BUILD_SHARED_LIBS ${TEMP_BUILD_SHARED_LIBS} CACHE BOOL "Build shared libs" FORCE)
endif()

# ---[ FBGEMM
if(USE_FBGEMM)
  set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party")
  if(NOT DEFINED FBGEMM_SOURCE_DIR)
    set(FBGEMM_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/fbgemm" CACHE STRING "FBGEMM source directory")
  endif()
  if(USE_FBGEMM AND NOT TARGET fbgemm)
    set(FBGEMM_BUILD_TESTS OFF CACHE BOOL "")
    set(FBGEMM_BUILD_BENCHMARKS OFF CACHE BOOL "")
    set(FBGEMM_LIBRARY_TYPE "static" CACHE STRING "")
    add_subdirectory("${FBGEMM_SOURCE_DIR}")

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      target_compile_options_if_supported(asmjit -Wno-extra-semi)
      target_compile_options_if_supported(fbgemm -Wno-extra-semi)
    endif()
    target_compile_options_if_supported(asmjit -Wno-unused-but-set-variable)
    target_compile_options_if_supported(asmjit -Wno-unused-variable)

    # fbgemm passes "/arch:AVX512 /arch:AVX2" to fbgemm_avx512, and clang-cl
    # honors the last /arch. Its AVX512 kernels also use AVX512-BF16, which
    # clang-cl's /arch:AVX512 doesn't enable. MSVC accepts the intrinsics as is.
    if(MSVC AND TARGET fbgemm_avx512)
      get_target_property(FBGEMM_AVX512_OPTIONS fbgemm_avx512 COMPILE_OPTIONS)
      list(REMOVE_ITEM FBGEMM_AVX512_OPTIONS ${CXX_AVX2_FLAGS})
      set_property(TARGET fbgemm_avx512 PROPERTY COMPILE_OPTIONS ${FBGEMM_AVX512_OPTIONS})
      if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(fbgemm_avx512 PRIVATE -mavx512bf16)
      endif()
    endif()

    # fbgemm's cpp_library() gives source-less aggregate targets (like fbgemm
    # itself) a placeholder .cc named via STRING(RANDOM) and rewritten with
    # file(WRITE) on every configure. Since we reconfigure on every build, that
    # placeholder is a perpetually-dirty torch_cpu dependency and forces a full
    # relink of libtorch_cpu.so and everything downstream. Swap in a stable one.
    get_target_property(FBGEMM_SRCS fbgemm SOURCES)
    if(FBGEMM_SRCS MATCHES "gen_placeholder_")
      set(FBGEMM_STABLE_PLACEHOLDER "${CMAKE_BINARY_DIR}/fbgemm_placeholder.cc")
      file(GENERATE OUTPUT "${FBGEMM_STABLE_PLACEHOLDER}" CONTENT "")
      list(FILTER FBGEMM_SRCS EXCLUDE REGEX "gen_placeholder_")
      list(APPEND FBGEMM_SRCS "${FBGEMM_STABLE_PLACEHOLDER}")
      set_property(TARGET fbgemm PROPERTY SOURCES ${FBGEMM_SRCS})
    endif()
  endif()
  if(USE_FBGEMM)
    list(APPEND Caffe2_DEPENDENCY_LIBS fbgemm)
  endif()
endif()

if(USE_FBGEMM)
  caffe2_update_option(USE_FBGEMM ON)
else()
  caffe2_update_option(USE_FBGEMM OFF)
endif()

# ---[ NUMA
if(USE_NUMA)
  if(LINUX)
    find_package(Numa)
    if(NOT NUMA_FOUND)
      message(WARNING "Not compiling with NUMA. Suppress this warning with -DUSE_NUMA=OFF")
      caffe2_update_option(USE_NUMA OFF)
    endif()
  else()
    message(WARNING "NUMA is currently only supported under Linux.")
    caffe2_update_option(USE_NUMA OFF)
  endif()
endif()

if(USE_ITT)
  find_package(ITT)
  if(ITT_FOUND)
    include_directories(SYSTEM ${ITT_INCLUDE_DIR})
    list(APPEND Caffe2_DEPENDENCY_LIBS ${ITT_LIBRARIES})
    list(APPEND TORCH_PYTHON_LINK_LIBRARIES ${ITT_LIBRARIES})
  else()
    message(WARNING "Not compiling with ITT. Suppress this warning with -DUSE_ITT=OFF")
    caffe2_update_option(USE_ITT OFF)
  endif()
endif()

# ---[ Caffe2 depends on FP16 library for half-precision conversions
if(NOT TARGET fp16 AND NOT USE_SYSTEM_FP16)
  set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party")
  # PSIMD is required by FP16
  if(NOT DEFINED PSIMD_SOURCE_DIR)
    set(PSIMD_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/psimd" CACHE STRING "PSimd source directory")
  endif()
  if(NOT DEFINED FP16_SOURCE_DIR)
    set(FP16_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/FP16" CACHE STRING "FP16 source directory")
  endif()

  set(FP16_BUILD_TESTS OFF CACHE BOOL "")
  set(FP16_BUILD_BENCHMARKS OFF CACHE BOOL "")
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.0")
    message(WARNING "FP16 is only cmake-2.8 compatible")
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
    add_subdirectory(
      "${FP16_SOURCE_DIR}"
      "${CONFU_DEPENDENCIES_BINARY_DIR}/FP16")
    unset(CMAKE_POLICY_VERSION_MINIMUM)
  else()
    add_subdirectory(
      "${FP16_SOURCE_DIR}"
      "${CONFU_DEPENDENCIES_BINARY_DIR}/FP16")
  endif()
elseif(NOT TARGET fp16 AND USE_SYSTEM_FP16)
  add_library(fp16 STATIC "/usr/include/fp16.h")
  set_target_properties(fp16 PROPERTIES LINKER_LANGUAGE C)
endif()
list(APPEND Caffe2_DEPENDENCY_LIBS fp16)

# ---[ Python Interpreter
# If not given a Python installation, then use the current active Python
if(NOT Python_EXECUTABLE)
  execute_process(
    COMMAND "which" "python3" RESULT_VARIABLE _exitcode OUTPUT_VARIABLE _py_exe)
  if(${_exitcode} EQUAL 0)
    if(NOT MSVC)
      string(STRIP ${_py_exe} Python_EXECUTABLE)
    endif()
    message(STATUS "Setting Python to ${Python_EXECUTABLE}")
  endif()
endif()


# ---[ EIGEN
# Due to license considerations, we will only use the MPL2 parts of Eigen.
set(EIGEN_MPL2_ONLY 1)
if(USE_SYSTEM_EIGEN_INSTALL)
  find_package(Eigen3)
  if(Eigen3_FOUND)
    get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    message(STATUS "Found system Eigen ${Eigen3_VERSION} at ${EIGEN3_INCLUDE_DIR}")
  else()
    message(STATUS "Did not find system Eigen. Using third party subdirectory.")
    execute_process(COMMAND ${Python_EXECUTABLE} ../tools/optional_submodules.py checkout_eigen
                    WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR})

    set(EIGEN3_INCLUDE_DIR ${CMAKE_CURRENT_LIST_DIR}/../third_party/eigen)
    caffe2_update_option(USE_SYSTEM_EIGEN_INSTALL OFF)
  endif()
else()
  message(STATUS "Using third party subdirectory Eigen.")
  set(EIGEN3_INCLUDE_DIR ${CMAKE_CURRENT_LIST_DIR}/../third_party/eigen)
endif()
include_directories(SYSTEM ${EIGEN3_INCLUDE_DIR})


if(BUILD_PYTHON)
  # On Windows venvs, the Python import library (pythonXX.lib) lives in the
  # base installation's libs/ directory, not in the venv.  Help FindPython
  # locate it by adding sys.base_prefix/libs to the library search path.
  if(WIN32 AND Python_EXECUTABLE)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.base_prefix)"
      OUTPUT_VARIABLE _py_base_prefix
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_py_base_prefix AND IS_DIRECTORY "${_py_base_prefix}/libs")
      list(APPEND CMAKE_LIBRARY_PATH "${_py_base_prefix}/libs")
    endif()
  endif()

  set(PYTHON_COMPONENTS Development.Module)
  if(USE_NUMPY)
    list(APPEND PYTHON_COMPONENTS NumPy)
  endif()
  find_package(Python COMPONENTS Interpreter OPTIONAL_COMPONENTS ${PYTHON_COMPONENTS})
else()
  find_package(Python COMPONENTS Interpreter)
endif()

if(NOT Python_Interpreter_FOUND)
  message(FATAL_ERROR "Python3 could not be found.")
endif()

if(${Python_VERSION} VERSION_LESS 3.11)
  message(FATAL_ERROR
    "Found Python libraries version ${Python_VERSION}. Python < 3.11 is no longer supported by PyTorch.")
endif()

# ---[ Python + Numpy
if(BUILD_PYTHON)
  if(Python_Development.Module_FOUND)
    if(USE_NUMPY)
      if(NOT Python_NumPy_FOUND)
        message(WARNING "NumPy could not be found. Not building with NumPy. Suppress this warning with -DUSE_NUMPY=OFF")
        caffe2_update_option(USE_NUMPY OFF)
      else()
        caffe2_update_option(USE_NUMPY ON)
      endif()
    endif()
    # When cross-compiling, FindPython does not run the interpreter to determine
    # Python_SOABI unless CMAKE_CROSSCOMPILING_EMULATOR is set (policy CMP0190),
    # so it is left empty. Python_add_library with WITH_SOABI would then emit
    # extension modules without a platform suffix -- an untagged _C.so that the
    # target interpreter will not import. A cross-python setup provides a
    # directly runnable interpreter that reports the target's config, so when
    # SOABI is empty, query it from the interpreter and set Python_SOABI once,
    # for every downstream WITH_SOABI consumer.
    #
    # Only fill an *empty* value: a non-empty Python_SOABI is authoritative. With
    # an emulator FindPython ran the target interpreter to compute it, and this
    # bare invocation would run the wrong interpreter (or fail to exec the target
    # binary), so we must not second-guess it.
    if(CMAKE_CROSSCOMPILING AND NOT Python_SOABI)
      execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
                "import sysconfig; print(sysconfig.get_config_var('SOABI') or '')"
        OUTPUT_VARIABLE _python_target_soabi
        OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(_python_target_soabi)
        message(WARNING
          "FindPython left Python_SOABI empty while cross-compiling (it does not run "
          "the interpreter without CMAKE_CROSSCOMPILING_EMULATOR); setting it from the "
          "target interpreter's SOABI '${_python_target_soabi}' so Python extension "
          "modules get a valid suffix.")
        set(Python_SOABI "${_python_target_soabi}")
      endif()
    endif()
  else()
    message(WARNING "Python dependencies not met. Not compiling with python. Suppress this warning with -DBUILD_PYTHON=OFF")
    caffe2_update_option(BUILD_PYTHON OFF)
  endif()
endif()

# ---[ Windows: release vs debug CPython
# Release (pythonXY.dll) and debug (pythonXY_d.dll) CPython differ in ABI
# (Py_DEBUG), so everything that touches the Python C API must target the
# flavor of the interpreter we build for, independently of CMAKE_BUILD_TYPE.
# Out of the box the flavor follows the build type instead: FindPython links
# pythonXY_d.lib and adds a "_d" module postfix for Debug, and pyconfig.h turns
# _DEBUG (implied by /MDd) into Py_DEBUG plus an auto-link of pythonXY_d.lib.
# Override the FindPython side here and define Py_DEBUG only for a debug
# interpreter; torch/csrc/utils/PythonWrapper.h hides _DEBUG from Python.h
# when Py_DEBUG is not defined (the same convention pybind11 uses).
if(MSVC AND TARGET Python::Module)
  # probe if python interpreter has debug capabilities
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import sys; print(hasattr(sys, 'gettotalrefcount'))"
    OUTPUT_VARIABLE _python_is_debug
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  if(_python_is_debug STREQUAL "True")
    set(TORCH_PYTHON_IS_DEBUG ON)
    set(_python_config DEBUG)
  else()
    set(TORCH_PYTHON_IS_DEBUG OFF)
    set(_python_config RELEASE)
  endif()
  set(_python_lib "${Python_LIBRARY_${_python_config}}")
  if(NOT _python_lib)
    message(FATAL_ERROR
      "${Python_EXECUTABLE} is a ${_python_config} CPython, but its import "
      "library was not found (Python_LIBRARY_${_python_config}).")
  endif()
  message(STATUS "Building for ${_python_config} CPython: ${_python_lib}")

  # Undo FindPython's per-build-type choices. When it finds both pythonXY.lib
  # and pythonXY_d.lib, Python::Module gets RELEASE and DEBUG variants (Debug
  # builds pick the _d one), Python_LIBRARIES becomes "optimized ... debug ...",
  # and Python_DEBUG_POSTFIX ("_d") makes Python_add_library rename modules in
  # Debug builds only. Pin all three to the interpreter's flavor instead.
  get_target_property(_python_imported_configs Python::Module IMPORTED_CONFIGURATIONS)
  if(_python_imported_configs)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
      string(TOUPPER "${_cfg}" _cfg)
      set_property(TARGET Python::Module PROPERTY MAP_IMPORTED_CONFIG_${_cfg} ${_python_config})
    endforeach()
  endif()
  set(Python_LIBRARIES "${_python_lib}")
  # torch/CMakeLists.txt adds the "_d" suffix to torch._C itself, for a debug
  # interpreter in every build type.
  set(Python_DEBUG_POSTFIX "")

  # Same on the compiler side: pyconfig.h defines Py_DEBUG only under _DEBUG
  # (Debug builds), so define it for a debug interpreter in every build type.
  # Its value is empty so that pyconfig.h's own "#define Py_DEBUG" is not a
  # redefinition (C4005).
  get_filename_component(_python_lib_name "${_python_lib}" NAME_WE)
  if(TORCH_PYTHON_IS_DEBUG)
    target_compile_definitions(Python::Module INTERFACE "Py_DEBUG=")
    string(REGEX REPLACE "_d$" "" _python_other_lib_name "${_python_lib_name}")
  else()
    set(_python_other_lib_name "${_python_lib_name}_d")
  endif()
  # pyconfig.h also auto-links pythonXY.lib or pythonXY_d.lib depending on
  # _DEBUG. FindPython adds Py_NO_LINK_LIB to prevent that, but Python < 3.14
  # ignores it, so drop the other flavor's library explicitly.
  target_link_options(Python::Module INTERFACE "/NODEFAULTLIB:${_python_other_lib_name}.lib")
endif()

# ---[ pybind11
if(USE_SYSTEM_PYBIND11)
  find_package(pybind11 CONFIG)
  if(NOT pybind11_FOUND)
    find_package(pybind11)
  endif()
  if(NOT pybind11_FOUND)
    message(FATAL "Cannot find system pybind11")
  endif()
else()
    message(STATUS "Using third_party/pybind11.")
    set(pybind11_INCLUDE_DIRS ${CMAKE_CURRENT_LIST_DIR}/../third_party/pybind11/include)
    install(DIRECTORY ${pybind11_INCLUDE_DIRS}
            DESTINATION ${CMAKE_INSTALL_PREFIX}
            FILES_MATCHING PATTERN "*.h")
endif()
message(STATUS "pybind11 include dirs: " "${pybind11_INCLUDE_DIRS}")
add_library(pybind::pybind11 INTERFACE IMPORTED)
target_include_directories(pybind::pybind11 SYSTEM INTERFACE ${pybind11_INCLUDE_DIRS})
target_link_libraries(pybind::pybind11 INTERFACE Python::Module)

# ---[ MPI
if(USE_MPI)
  find_package(MPI)
  if(MPI_CXX_FOUND)
    message(STATUS "MPI support found")
    message(STATUS "MPI compile flags: " ${MPI_CXX_COMPILE_FLAGS})
    message(STATUS "MPI include path: " ${MPI_CXX_INCLUDE_PATH})
    message(STATUS "MPI LINK flags path: " ${MPI_CXX_LINK_FLAGS})
    message(STATUS "MPI libraries: " ${MPI_CXX_LIBRARIES})
    find_program(OMPI_INFO
      NAMES ompi_info
      HINTS ${MPI_CXX_LIBRARIES}/../bin)
    if(OMPI_INFO)
      execute_process(COMMAND ${OMPI_INFO}
                      OUTPUT_VARIABLE _output)
      if(_output MATCHES "smcuda")
        message(STATUS "Found OpenMPI with CUDA support built.")
      else()
        message(WARNING "OpenMPI found, but it is not built with CUDA support.")
        set(CAFFE2_FORCE_FALLBACK_CUDA_MPI 1)
      endif()
    endif()
  else()
    message(WARNING "Not compiling with MPI. Suppress this warning with -DUSE_MPI=OFF")
    caffe2_update_option(USE_MPI OFF)
  endif()
endif()

# ---[ OpenMP
if(USE_OPENMP AND NOT TARGET caffe2::openmp)
  include(${CMAKE_CURRENT_LIST_DIR}/Modules/FindOpenMP.cmake)
  if(OPENMP_FOUND)
    message(STATUS "Adding OpenMP CXX_FLAGS: " ${OpenMP_CXX_FLAGS})
    if(APPLE AND USE_MPS)
      string(APPEND CMAKE_OBJCXX_FLAGS " ${OpenMP_CXX_FLAGS}")
    endif()
    if(OpenMP_CXX_LIBRARIES)
      message(STATUS "Will link against OpenMP libraries: ${OpenMP_CXX_LIBRARIES}")
    endif()
    add_library(caffe2::openmp INTERFACE IMPORTED)
    target_link_libraries(caffe2::openmp INTERFACE OpenMP::OpenMP_CXX)
    list(APPEND Caffe2_DEPENDENCY_LIBS caffe2::openmp)
    if(MSVC AND OpenMP_CXX_LIBRARIES MATCHES ".*libiomp5md\\.lib.*")
      target_compile_definitions(caffe2::openmp INTERFACE _OPENMP_NOFORCE_MANIFEST)
      target_link_options(caffe2::openmp INTERFACE "/NODEFAULTLIB:vcomp" "/NODEFAULTLIB:vcompd")
    endif()
  else()
    message(WARNING "Not compiling with OpenMP. Suppress this warning with -DUSE_OPENMP=OFF")
    caffe2_update_option(USE_OPENMP OFF)
  endif()
endif()



# ---[ Android specific ones
if(ANDROID)
  list(APPEND Caffe2_DEPENDENCY_LIBS log)
endif()

# ---[ LLVM
if(USE_LLVM)
  message(STATUS "Looking for LLVM in ${USE_LLVM}")
  find_package(LLVM PATHS ${USE_LLVM} NO_DEFAULT_PATH)

  if(LLVM_FOUND)
    message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
    message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

    include_directories(${LLVM_INCLUDE_DIRS})
    add_compile_definitions(TORCH_ENABLE_LLVM)
  endif(LLVM_FOUND)
endif(USE_LLVM)

# ---[ cuDNN
if(USE_CUDNN)
  if(CUDNN_VERSION VERSION_LESS 8.5)
    message(FATAL_ERROR "PyTorch needs CuDNN-8.5 or above, but found ${CUDNN_VERSION}. Builds are still possible with `USE_CUDNN=0`")
  endif()
  set(CUDNN_FRONTEND_INCLUDE_DIR ${CMAKE_CURRENT_LIST_DIR}/../third_party/cudnn_frontend/include)
  target_include_directories(torch::cudnn INTERFACE ${CUDNN_FRONTEND_INCLUDE_DIR})
endif()

# ---[ nvtx
if(USE_SYSTEM_NVTX)
  find_path(nvtx3_dir NAMES nvtx3 PATHS ${CUDA_INCLUDE_DIRS})
else()
  find_path(nvtx3_dir NAMES nvtx3 PATHS "${PROJECT_SOURCE_DIR}/third_party/NVTX/c/include" NO_DEFAULT_PATH)
endif()
find_package_handle_standard_args(nvtx3 DEFAULT_MSG nvtx3_dir)
if(nvtx3_FOUND)
  add_library(torch::nvtx3 INTERFACE IMPORTED)
  target_include_directories(torch::nvtx3 INTERFACE "${nvtx3_dir}")
  target_compile_definitions(torch::nvtx3 INTERFACE TORCH_CUDA_USE_NVTX3)
else()
  message(WARNING "Cannot find NVTX3, find old NVTX instead")
  add_library(torch::nvtoolsext INTERFACE IMPORTED)
  set_property(TARGET torch::nvtoolsext PROPERTY INTERFACE_LINK_LIBRARIES CUDA::nvToolsExt)
endif()


# ---[ HIP
if(USE_ROCM)
  include(${CMAKE_CURRENT_LIST_DIR}/public/LoadHIP.cmake)
  if(PYTORCH_FOUND_HIP)
    # PyTorch on Windows with ROCm uses clang-cl for CMAKE_C_COMPILER,
    # CMAKE_CXX_COMPILER, and CMAKE_HIP_COMPILER, as CMake does not support mixing
    # compiler frontend variants. Using clang-cl for CMAKE_HIP_COMPILER requires
    # CMake 4.3 or newer:
    # https://gitlab.kitware.com/cmake/cmake/-/merge_requests/11663
    if(WIN32 AND CMAKE_VERSION VERSION_LESS 4.3)
      message(FATAL_ERROR
        "Building PyTorch with ROCm on Windows requires CMake 4.3 or newer for native clang-cl HIP support. "
        "Found CMake ${CMAKE_VERSION}. "
        "Upgrade with: pip install \"cmake>=4.3\".")
    endif()

    message(INFO "Compiling with HIP for AMD.")
    caffe2_update_option(USE_ROCM ON)

    # Link dirs from the pip ROCm SDK are absolute build-venv paths, and
    # source-built TheRock wheels skip manywheel repair. Record the sibling SDK
    # packages relative to torch/lib; keep in sync with repair_wheel.py rocm_rpaths().
    if(BUILD_SHARED_LIBS AND UNIX AND NOT APPLE AND ROCM_PATH MATCHES "[\\/]_rocm_sdk_")
      foreach(_rocm_rel IN ITEMS
          _rocm_sdk_core/lib
          _rocm_sdk_core/lib/rocm_sysdeps/lib
          _rocm_sdk_core/lib/host-math/lib
          _rocm_sdk_libraries/lib
          _rocm_sdk_core/lib/llvm/lib)
        list(APPEND CMAKE_INSTALL_RPATH "${_rpath_portable_origin}/../../${_rocm_rel}")
      endforeach()
      # libomp.so may live in a per-target LLVM lib dir.
      file(GLOB _rocm_libomp_candidates "${ROCM_PATH}/lib/llvm/lib/*/libomp.so")
      foreach(_rocm_libomp IN LISTS _rocm_libomp_candidates)
        get_filename_component(_rocm_libomp_dir "${_rocm_libomp}" DIRECTORY)
        get_filename_component(_rocm_libomp_triple "${_rocm_libomp_dir}" NAME)
        list(APPEND CMAKE_INSTALL_RPATH
          "${_rpath_portable_origin}/../../_rocm_sdk_core/lib/llvm/lib/${_rocm_libomp_triple}")
      endforeach()
      message(STATUS "ROCm SDK wheel RUNPATH: ${CMAKE_INSTALL_RPATH}")
      unset(_rocm_rel)
      unset(_rocm_libomp_candidates)
      unset(_rocm_libomp)
      unset(_rocm_libomp_dir)
      unset(_rocm_libomp_triple)
    endif()

    if(USE_NCCL AND NOT USE_SYSTEM_NCCL)
      message(INFO "Forcing USE_SYSTEM_NCCL to ON since it's required by using RCCL")
      caffe2_update_option(USE_SYSTEM_NCCL ON)
    endif()

    # HIP_CXX_FLAGS: applied to targets via target_compile_options (definitions, warnings).
    # These are used for both HIP device code and C++ code that needs HIP defines.
    # CMake selects HIP's MSVC runtime flags via CMAKE_MSVC_RUNTIME_LIBRARY.
    if(NOT WIN32)
      string(APPEND CMAKE_HIP_FLAGS " -fPIC")
    endif()
    list(APPEND HIP_CXX_FLAGS -D__HIP_PLATFORM_AMD__=1)
    list(APPEND HIP_CXX_FLAGS -DCUDA_HAS_FP16=1)
    list(APPEND HIP_CXX_FLAGS -DUSE_ROCM)
    list(APPEND HIP_CXX_FLAGS -D__HIP_NO_HALF_OPERATORS__=1)
    list(APPEND HIP_CXX_FLAGS -D__HIP_NO_HALF_CONVERSIONS__=1)
    list(APPEND HIP_CXX_FLAGS -DTORCH_HIP_VERSION=${TORCH_HIP_VERSION})
    list(APPEND HIP_CXX_FLAGS -Wno-shift-count-negative)
    list(APPEND HIP_CXX_FLAGS -Wno-shift-count-overflow)
    list(APPEND HIP_CXX_FLAGS -DCAFFE2_USE_MIOPEN)
    list(APPEND HIP_CXX_FLAGS -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP)
    list(APPEND HIP_CXX_FLAGS -DHIPBLAS_V2)
    list(APPEND HIP_CXX_FLAGS -DHIP_ENABLE_WARP_SYNC_BUILTINS)
    if(HIPBLASLT_OUTER_VEC)
      list(APPEND HIP_CXX_FLAGS -DHIPBLASLT_OUTER_VEC)
    endif()
    if(HIPBLASLT_VEC_EXT)
      list(APPEND HIP_CXX_FLAGS -DHIPBLASLT_VEC_EXT)
    endif()
    # composable_kernel supports CK GEMM only on an allowlist of gfx archs
    # (torch_filter_ck_gemm_arches in cmake/public/utils.cmake; mirrors the
    # allowlist in at::Context::ckGemmSupported()). aten/src/ATen/CMakeLists.txt
    # restricts the ck_gemm target's HIP_ARCHITECTURES to that subset. When none
    # of the requested archs are supported that list is empty and CMake fails at
    # generate time with 'HIP_ARCHITECTURES is empty for target "ck_gemm"', so
    # turn CK GEMM off entirely here -- before -DUSE_ROCM_CK_GEMM is added below,
    # since the non-CK TUs guarded by that define (HIPBlas.cpp, HIPHooks.cpp,
    # GroupedBlas.cpp) would otherwise reference symbols the unbuilt ck_gemm
    # target never provides. Mirrors the USE_ROCM_CK_SDPA / USE_MSLK auto-disable
    # pattern in aten/src/ATen/CMakeLists.txt.
    if(USE_ROCM_CK_GEMM)
      torch_filter_ck_gemm_arches(_ck_gemm_supported_arches)
      if(_ck_gemm_supported_arches STREQUAL "")
        message(STATUS "USE_ROCM_CK_GEMM disabled: PYTORCH_ROCM_ARCH (${PYTORCH_ROCM_ARCH}) has no arch supported by composable_kernel")
        caffe2_update_option(USE_ROCM_CK_GEMM OFF)
      endif()
      unset(_ck_gemm_supported_arches)
    endif()
    if(USE_ROCM_CK_GEMM)
      list(APPEND HIP_CXX_FLAGS -DUSE_ROCM_CK_GEMM)
    endif()
    # add_compile_definitions(AT_DISABLE_JITERATOR) above doesn't reliably
    # propagate to HIP TUs; mirror the pattern used for USE_ROCM and
    # add it explicitly so the AT_USE_JITERATOR() gate in
    # aten/src/ATen/jit_macros.h fires under hipified .cu/.cuh TUs.
    if(USE_ASAN)
      list(APPEND HIP_CXX_FLAGS -DAT_DISABLE_JITERATOR)
    endif()
    # CMAKE_HIP_FLAGS: flags passed to the HIP compiler for device code.
    # Architecture is handled by CMAKE_HIP_ARCHITECTURES (set in LoadHIP.cmake).
    string(APPEND CMAKE_HIP_FLAGS " --offload-compress")
    if(CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      # The MSVC-style frontend (clang-cl) expects -std:c++20 rather than
      # -std=c++20. Let CMake select the appropriate standard flag.
      set(CMAKE_HIP_STANDARD ${CMAKE_CXX_STANDARD})
      set(CMAKE_HIP_STANDARD_REQUIRED ON)
    else()
      # The GNU-style frontend expects -std=c++20 for ISO C++20.
      # HIP_STANDARD with the default HIP_EXTENSIONS=ON would select gnu++20.
      string(APPEND CMAKE_HIP_FLAGS " -std=c++20")
    endif()
    # Set thread/job count for device offloading tasks during HIP compilation.
    set(TORCH_HIP_OFFLOAD_JOBS "1" CACHE STRING
        "Number of device offloading threads per HIP compilation, or 'jobserver'")
    if(NOT TORCH_HIP_OFFLOAD_JOBS STREQUAL "1")
      include(CheckCompilerFlag)
      string(TOUPPER "HIP_SUPPORTS_OFFLOAD_JOBS_${TORCH_HIP_OFFLOAD_JOBS}" _offload_jobs_flag_name)
      check_compiler_flag(HIP "--offload-jobs=${TORCH_HIP_OFFLOAD_JOBS}" ${_offload_jobs_flag_name})
      if(NOT ${_offload_jobs_flag_name})
        message(FATAL_ERROR
          "The HIP compiler does not support --offload-jobs=${TORCH_HIP_OFFLOAD_JOBS}. "
          "Compiler: ${CMAKE_HIP_COMPILER} (ROCm ${ROCM_VERSION_DEV}, HIP ${HIP_VERSION}). "
          "Try updating to ROCm 7.2 or newer, which includes support for this option, "
          "or set TORCH_HIP_OFFLOAD_JOBS=1 to leave the compiler default unchanged.")
      endif()
      string(APPEND CMAKE_HIP_FLAGS " --offload-jobs=${TORCH_HIP_OFFLOAD_JOBS}")
      message(STATUS "Setting --offload-jobs for HIP to: ${TORCH_HIP_OFFLOAD_JOBS}")
    endif()
    # Pass device library path for theRock nightly builds
    if(DEFINED ENV{HIP_DEVICE_LIB_PATH})
      file(TO_CMAKE_PATH "$ENV{HIP_DEVICE_LIB_PATH}" _hip_device_lib_path)
      string(APPEND CMAKE_HIP_FLAGS " --rocm-device-lib-path=${_hip_device_lib_path}")
    elseif(EXISTS "${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
      file(TO_CMAKE_PATH "${ROCM_PATH}/lib/llvm/amdgcn/bitcode" _rocm_device_lib_path)
      string(APPEND CMAKE_HIP_FLAGS " --rocm-device-lib-path=${_rocm_device_lib_path}")
    endif()
    if(WIN32)
      add_compile_definitions(ROCM_ON_WINDOWS)
      list(APPEND HIP_CXX_FLAGS -fms-extensions)
      # Suppress warnings about dllexport.
      list(APPEND HIP_CXX_FLAGS -Wno-ignored-attributes)
    endif()
    add_compile_definitions(ROCM_VERSION=${ROCM_VERSION_DEV_INT})
    add_compile_definitions(TORCH_HIP_VERSION=${TORCH_HIP_VERSION})
    message("TORCH_HIP_VERSION=${TORCH_HIP_VERSION} is added as a compiler defines")

    if(CMAKE_BUILD_TYPE MATCHES Debug)
      if(CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        # CMake supplies corresponding Debug settings (/Od and /Zi) for clang-cl,
        # so the GNU-style -O0 and -g2 flags are unnecessary here.
        string(APPEND CMAKE_HIP_FLAGS " /clang:-fdebug-info-for-profiling")
      else()
        list(APPEND HIP_CXX_FLAGS -g2)
        list(APPEND HIP_CXX_FLAGS -O0)
        string(APPEND CMAKE_HIP_FLAGS " -fdebug-info-for-profiling")
      endif()
    endif()

    # Get EnVar 'USE_LAYERNORM_FAST_RECIPROCAL' (or default to on).
    if(DEFINED ENV{USE_LAYERNORM_FAST_RECIPROCAL})
      set(USE_LAYERNORM_FAST_RECIPROCAL $ENV{USE_LAYERNORM_FAST_RECIPROCAL})
    else()
      set(USE_LAYERNORM_FAST_RECIPROCAL ON)
    endif()

    if(USE_LAYERNORM_FAST_RECIPROCAL)
      add_compile_definitions(USE_LAYERNORM_FAST_RECIPROCAL)
    endif()

    # needed for compat with newer versions of hip-clang that introduced C++20 mangling rules
    if(CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      # Enable C++ exception handling; CMake adds /EHsc to C++ defaults but not HIP.
      string(APPEND CMAKE_HIP_FLAGS " /EHsc -Xclang -fclang-abi-compat=17")
    else()
      string(APPEND CMAKE_HIP_FLAGS " -fclang-abi-compat=17")
    endif()
    # Use host linker instead of device linker (no relocatable device code by default)
    string(APPEND CMAKE_HIP_FLAGS " -fno-gpu-rdc")

    set(Caffe2_HIP_INCLUDE
       $<INSTALL_INTERFACE:include> ${Caffe2_HIP_INCLUDE})

    set(Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS
      hip::host MIOpen hiprtc::hiprtc)

    # intra_node_comm.cpp is the only consumer, and -Wl,--no-as-needed would
    # stamp the DT_NEEDED on even when it is not built.
    if(USE_DISTRIBUTED AND ROCM_VERSION_DEV VERSION_GREATER_EQUAL "7.14.0" AND amd_smi_FOUND)
      list(APPEND Caffe2_HIP_DEPENDENCY_LIBS amd_smi)
    endif()

    # Math libraries
    list(APPEND Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS
      roc::hipblas roc::rocblas hip::hipfft hip::hiprand roc::hipsparse roc::hipsolver roc::hipblaslt roc::rocsolver)
    # hipsparselt is an optional component that will eventually be enabled by default.
    if(hipsparselt_FOUND)
      list(APPEND Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS
        roc::hipsparselt
      )
    endif()
    set(CAFFE2_USE_HIPSPARSELT OFF)
    if(hipsparselt_FOUND AND USE_HIPSPARSELT AND ROCM_VERSION_DEV VERSION_GREATER_EQUAL "7.12.0")
      set(CAFFE2_USE_HIPSPARSELT ON)
    elseif(USE_HIPSPARSELT)
      caffe2_update_option(USE_HIPSPARSELT OFF)
    endif()

    # hipfile only ships with ROCm 7.14 and above, disable the option if not found
    if(USE_CUFILE AND NOT hipfile_FOUND)
      caffe2_update_option(USE_CUFILE OFF)
    endif()

    # ---[ Kernel asserts
    # Kernel asserts is disabled for ROCm by default.
    # It can be turned on by turning on the env USE_ROCM_KERNEL_ASSERT to the build system.
    if(USE_ROCM_KERNEL_ASSERT)
      message(STATUS "Enabling Kernel Assert for ROCm")
    else()
      message(STATUS "Disabling Kernel Assert for ROCm")
    endif()

  else()
    caffe2_update_option(USE_ROCM OFF)
    caffe2_update_option(USE_HIPSPARSELT OFF)
    set(CAFFE2_USE_HIPSPARSELT OFF)
  endif()

  # Add ROCm includes as SYSTEM includes (lower priority than regular includes).
  # This ensures third_party vendored headers take precedence over ROCm headers.
  if(USE_ROCM AND ROCM_INCLUDE_DIRS)
    include_directories(SYSTEM ${ROCM_INCLUDE_DIRS})
  endif()
endif()

# ---[ NCCL
if(USE_NCCL)
  if(NOT (USE_CUDA OR USE_ROCM))
    message(WARNING
        "Not using CUDA/ROCM, so disabling USE_NCCL. Suppress this warning with "
        "-DUSE_NCCL=OFF.")
    caffe2_update_option(USE_NCCL OFF)
  elseif(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(WARNING "NCCL is currently only supported under Linux.")
    caffe2_update_option(USE_NCCL OFF)
  elseif(USE_CUDA)
    include(${CMAKE_CURRENT_LIST_DIR}/External/nccl.cmake)
    list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS __caffe2_nccl)
  elseif(USE_ROCM)
    include(${CMAKE_CURRENT_LIST_DIR}/External/rccl.cmake)
    list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS __caffe2_nccl)
  endif()
endif()

# ---[ NCCL EP
# Defines the __caffe2_nccl_ep interface target (libnccl_ep + headers). It is
# NOT added to Caffe2_CUDA_DEPENDENCY_LIBS: the EP code lives in its own optional
# extension (torch._nccl_ep, see torch/CMakeLists.txt), which links it, so
# libtorch_cuda does not depend on libnccl_ep and torch imports without nccl-extensions.
if(USE_NCCL_EP)
  if(NOT (USE_NCCL AND USE_CUDA))
    caffe2_update_option(USE_NCCL_EP OFF)
  else()
    if(USE_SYSTEM_NCCL)
      file(READ "${NCCL_INCLUDE_DIRS}/nccl.h" __nccl_ep_version_file)
    else()
      file(READ "${PROJECT_SOURCE_DIR}/third_party/nccl/makefiles/version.mk" __nccl_ep_version_file)
    endif()
    set(__nccl_ep_version "")
    foreach(__component MAJOR MINOR PATCH)
      if(__nccl_ep_version_file MATCHES "NCCL_${__component}[ \t]+(:=[ \t]*)?([0-9]+)")
        list(APPEND __nccl_ep_version "${CMAKE_MATCH_2}")
      endif()
    endforeach()
    list(LENGTH __nccl_ep_version __nccl_ep_version_parts)
    list(JOIN __nccl_ep_version "." __nccl_ep_version)
    if(NOT __nccl_ep_version_parts EQUAL 3)
      message(WARNING "Cannot determine NCCL version, so disabling USE_NCCL_EP.")
      caffe2_update_option(USE_NCCL_EP OFF)
    elseif(__nccl_ep_version VERSION_LESS "2.30.4")
      message(STATUS "NCCL EP requires NCCL 2.30.4 or newer; found ${__nccl_ep_version}. Disabling USE_NCCL_EP.")
      caffe2_update_option(USE_NCCL_EP OFF)
    else()
      message(STATUS "USE_NCCL_EP is ON")
      include(${CMAKE_CURRENT_LIST_DIR}/External/nccl_ep.cmake)
    endif()
  endif()
endif()

# ---[ XCCL
if(USE_XCCL)
  if(NOT USE_XPU)
    message(WARNING "Not using XPU, so disabling USE_XCCL. Suppress this warning with -DUSE_XCCL=OFF.")
    caffe2_update_option(USE_XCCL OFF)
  endif()
endif()

# ---[ UCC
if(USE_UCC)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(WARNING "UCC is currently only supported under Linux.")
    caffe2_update_option(USE_UCC OFF)
  else()
    include(${CMAKE_CURRENT_LIST_DIR}/External/ucc.cmake)
  endif()
endif()

# ---[ CUB
if(USE_CUDA AND CUDA_VERSION VERSION_LESS 13.0)
  find_package(CUB)
  if(NOT CUB_FOUND)
    message(FATAL_ERROR "Cannot find CUB.")
  endif()
  include_directories(SYSTEM ${CUB_INCLUDE_DIRS})
endif()

if(USE_CUDA AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # NVCC inserts whitespace into literal operators, triggering a spurious Clang warning.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-deprecated-literal-operator")
endif()

if(USE_DISTRIBUTED AND USE_TENSORPIPE)
  if(MSVC)
    message(WARNING "Tensorpipe cannot be used on Windows.")
  else()
    if(USE_CUDA)
      set(TP_USE_CUDA ON CACHE BOOL "" FORCE)
      set(TP_ENABLE_CUDA_IPC ON CACHE BOOL "" FORCE)
    endif()
    set(TP_BUILD_LIBUV ON CACHE BOOL "" FORCE)
    set(TP_STATIC_OR_SHARED STATIC CACHE STRING "" FORCE)

    # Tensorpipe uses cuda_add_library
    torch_update_find_cuda_flags()
    add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/tensorpipe)
    # Suppress warning to unblock libnop compilation by clang-17
    # See https://github.com/pytorch/pytorch/issues/151316
    target_compile_options_if_supported(tensorpipe -Wno-missing-template-arg-list-after-template-kw)
    # tensorpipe_cuda pulls in the same libnop headers via the host compiler and
    # is only built under USE_CUDA, so it needs the same suppression.
    if(USE_CUDA)
      target_compile_options_if_supported(tensorpipe_cuda -Wno-missing-template-arg-list-after-template-kw)
    endif()

    list(APPEND Caffe2_DEPENDENCY_LIBS tensorpipe)
    list(APPEND Caffe2_DEPENDENCY_LIBS nlohmann)
    list(APPEND Caffe2_DEPENDENCY_LIBS moodycamel)
    if(USE_CUDA)
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS tensorpipe_cuda)
    elseif(USE_ROCM)
      message(WARNING "TensorPipe doesn't yet support ROCm")
      # Not yet...
      # list(APPEND Caffe2_HIP_DEPENDENCY_LIBS tensorpipe_hip)
    endif()
  endif()
endif()

# libuv for the TCPStore server. Windows uses libuv_ROOT, the same libuv Gloo
# uses; elsewhere use the TensorPipe submodule copy.
if(USE_DISTRIBUTED)
  if(WIN32)
    find_library(
      libuv_LIBRARY
      NAMES uv libuv
      HINTS ${libuv_ROOT} ENV libuv_ROOT
      PATH_SUFFIXES lib/release lib/debug lib
      REQUIRED
      NO_DEFAULT_PATH)
    find_path(
      libuv_INCLUDE_DIR
      NAMES uv.h
      HINTS ${libuv_ROOT} ENV libuv_ROOT
      PATH_SUFFIXES include
      REQUIRED
      NO_DEFAULT_PATH)
    include_directories(SYSTEM ${libuv_INCLUDE_DIR})
    list(APPEND Caffe2_DEPENDENCY_LIBS ${libuv_LIBRARY})
  else()
    set(_libuv_dir ${PROJECT_SOURCE_DIR}/third_party/tensorpipe/third_party/libuv)
    # TensorPipe builds libuv as tensorpipe_uv and links it into tensorpipe.
    if(TARGET tensorpipe_uv)
      set(_libuv_target tensorpipe_uv)
    else()
      if(NOT EXISTS "${_libuv_dir}/CMakeLists.txt")
        message(FATAL_ERROR "third_party/tensorpipe/third_party/libuv is missing. Please run: git submodule update --init --recursive")
      endif()
      add_subdirectory(${_libuv_dir} ${PROJECT_BINARY_DIR}/third_party/libuv EXCLUDE_FROM_ALL)
      set_target_properties(uv_a PROPERTIES POSITION_INDEPENDENT_CODE ON)
      list(APPEND Caffe2_DEPENDENCY_LIBS uv_a)
      set(_libuv_target uv_a)
    endif()
    # Workaround for relocation truncated to fit: R_AARCH64_CALL26 against symbol __aarch64_swp4_relax'
    # When compiling for ARMv8.0, build uv with embedded atomics, which are slightly slower
    # But are used only once during shutdown
    if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
      target_compile_options_if_supported(${_libuv_target} -mno-outline-atomics)
    endif()
    include_directories(BEFORE SYSTEM ${_libuv_dir}/include)
  endif()
  add_compile_definitions(TORCH_USE_LIBUV)
endif()

if(USE_GLOO)
  if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(WARNING "Gloo can only be used on 64-bit systems.")
    caffe2_update_option(USE_GLOO OFF)
  else()
    # Don't install gloo
    set(GLOO_INSTALL OFF CACHE BOOL "" FORCE)
    set(GLOO_STATIC_OR_SHARED STATIC CACHE STRING "" FORCE)

    if(USE_GLOO_IBVERBS)
      set(USE_IBVERBS ON)
    endif()

    # Build BFloat16 cuda kernels
    set(GLOO_USE_TORCH_DTYPES 1)
    set(GLOO_TORCH_DIR ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR})

    # Temporarily override variables to avoid building Gloo tests/benchmarks
    set(__BUILD_TEST ${BUILD_TEST})
    set(__BUILD_BENCHMARK ${BUILD_BENCHMARK})
    set(BUILD_TEST OFF)
    set(BUILD_BENCHMARK OFF)
    if(USE_ROCM)
      set(ENV{GLOO_ROCM_ARCH} "${PYTORCH_ROCM_ARCH}")
    endif()
    if(NOT USE_SYSTEM_GLOO)
      set(GLOO_USE_CUDA_TOOLKIT ON CACHE BOOL "" FORCE)

      # Disable NCCL/RCCL since we don't use Gloo+NCCL, make sure to re-enable it!
      set(USE_NCCL_SAVED ${USE_NCCL})
      set(USE_RCCL_SAVED ${USE_RCCL})
      set(USE_NCCL OFF)
      set(USE_RCCL OFF)
      add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/gloo)
      set(USE_NCCL ${USE_NCCL_SAVED})
      set(USE_RCCL ${USE_RCCL_SAVED})

      # Here is a little bit hacky. We have to put PROJECT_BINARY_DIR in front
      # of PROJECT_SOURCE_DIR with/without conda system. The reason is that
      # gloo generates a new config.h in the binary directory.
      include_directories(BEFORE SYSTEM ${CMAKE_CURRENT_LIST_DIR}/../third_party/gloo)
      include_directories(BEFORE SYSTEM ${PROJECT_BINARY_DIR}/third_party/gloo)
    else()
      find_package(Gloo)
      if(NOT Gloo_FOUND)
        message(FATAL_ERROR "Cannot find gloo")
      endif()
      message("Found gloo: ${Gloo_NATIVE_LIBRARY}, cuda lib: ${Gloo_CUDA_LIBRARY}, hip lib: ${Gloo_HIP_LIBRARY}")
      message("Found gloo include directories: ${Gloo_INCLUDE_DIRS}")

      # Validate that the system-installed gloo was built with the GPU flavor
      # PyTorch is requesting. A mismatch (e.g. a CUDA-only gloo used in a
      # ROCm build) causes cryptic compile errors deep in the build; catch it
      # here with a clear message instead.
      set(_gloo_config_h "${Gloo_INCLUDE_DIRS}/gloo/config.h")
      if(EXISTS "${_gloo_config_h}")
        file(READ "${_gloo_config_h}" _gloo_config_contents)
        if(USE_CUDA)
          string(REGEX MATCH "#define GLOO_USE_CUDA ([01])" _match "${_gloo_config_contents}")
          if(NOT "${CMAKE_MATCH_1}" STREQUAL "1")
            message(FATAL_ERROR
              "USE_SYSTEM_GLOO: the gloo found at ${Gloo_INCLUDE_DIRS} was not "
              "built with CUDA support (GLOO_USE_CUDA=${CMAKE_MATCH_1} in "
              "${_gloo_config_h}). Rebuild gloo with -DUSE_CUDA=ON or point "
              "CMAKE_PREFIX_PATH at a CUDA-enabled gloo installation.")
          endif()
        elseif(USE_ROCM)
          string(REGEX MATCH "#define GLOO_USE_ROCM ([01])" _match "${_gloo_config_contents}")
          if(NOT "${CMAKE_MATCH_1}" STREQUAL "1")
            message(FATAL_ERROR
              "USE_SYSTEM_GLOO: the gloo found at ${Gloo_INCLUDE_DIRS} was not "
              "built with ROCm support (GLOO_USE_ROCM=${CMAKE_MATCH_1} in "
              "${_gloo_config_h}). Rebuild gloo with -DUSE_ROCM=ON or point "
              "CMAKE_PREFIX_PATH at a ROCm-enabled gloo installation.")
          endif()
        endif()
      else()
        message(WARNING
          "USE_SYSTEM_GLOO: could not find ${_gloo_config_h} to verify GPU "
          "flavor; proceeding, but the build may fail if gloo was compiled "
          "for a different GPU backend.")
      endif()

      add_library(gloo SHARED IMPORTED)
      set_target_properties(gloo PROPERTIES IMPORTED_LOCATION ${Gloo_NATIVE_LIBRARY})
      if(USE_CUDA)
        add_library(gloo_cuda SHARED IMPORTED)
        set_target_properties(gloo_cuda PROPERTIES IMPORTED_LOCATION ${Gloo_CUDA_LIBRARY})
      elseif(USE_ROCM)
        add_library(gloo_hip SHARED IMPORTED)
        set_target_properties(gloo_hip PROPERTIES IMPORTED_LOCATION ${Gloo_HIP_LIBRARY})
      endif()
      # need to use Gloo_INCLUDE_DIRS over third_party/gloo to find Gloo's auto-generated config.h
      include_directories(BEFORE SYSTEM ${Gloo_INCLUDE_DIRS})
    endif()
    set(BUILD_TEST ${__BUILD_TEST})
    set(BUILD_BENCHMARK ${__BUILD_BENCHMARK})

    # Add explicit dependency since NCCL is built from third_party.
    # Without dependency, make -jN with N>1 can fail if the NCCL build
    # hasn't finished when CUDA targets are linked.
    if(NOT USE_SYSTEM_NCCL AND USE_NCCL AND NOT USE_ROCM)
      add_dependencies(gloo_cuda nccl_external)
    endif()
    # Pick the right dependency depending on USE_CUDA
    list(APPEND Caffe2_DEPENDENCY_LIBS gloo)
    if(USE_CUDA)
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS gloo_cuda)
    elseif(USE_ROCM)
      list(APPEND Caffe2_HIP_DEPENDENCY_LIBS gloo_hip)
    endif()
    add_compile_definitions(CAFFE2_USE_GLOO)
  endif()
endif()

# ---[ Onnx
if(CAFFE2_CMAKE_BUILDING_WITH_MAIN_REPO)
  if(EXISTS "${CAFFE2_CUSTOM_PROTOC_EXECUTABLE}")
    set(ONNX_CUSTOM_PROTOC_EXECUTABLE ${CAFFE2_CUSTOM_PROTOC_EXECUTABLE})
  endif()
  set(TEMP_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
  set(BUILD_SHARED_LIBS OFF)
  set(ONNX_USE_MSVC_STATIC_RUNTIME ${CAFFE2_USE_MSVC_STATIC_RUNTIME})
  # If linking local protobuf, make sure ONNX has the same protobuf
  # patches as Caffe2 and Caffe proto. This forces some functions to
  # not be inline and instead route back to the statically-linked protobuf.
  if(CAFFE2_LINK_LOCAL_PROTOBUF)
    set(ONNX_PROTO_POST_BUILD_SCRIPT ${PROJECT_SOURCE_DIR}/cmake/ProtoBufPatch.cmake)
  endif()
  if(ONNX_ML)
    add_compile_definitions(ONNX_ML=1)
  endif()
  add_compile_definitions(ONNXIFI_ENABLE_EXT=1)
  set(Python3_EXECUTABLE "${Python_EXECUTABLE}")
  if(NOT USE_SYSTEM_ONNX)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/onnx EXCLUDE_FROM_ALL)
  endif()

  add_compile_definitions(ONNX_NAMESPACE=${ONNX_NAMESPACE})
  if(NOT USE_SYSTEM_ONNX)
    # In mobile build we care about code size, and so we need drop
    # everything (e.g. checker) in onnx but the pb definition.
    if(ANDROID OR IOS)
      caffe2_interface_library(onnx_proto onnx_library)
    else()
      caffe2_interface_library(onnx onnx_library)
    endif()
    list(APPEND Caffe2_DEPENDENCY_WHOLE_LINK_LIBS onnx_library)
  else()
    add_library(onnx SHARED IMPORTED)
    find_library(ONNX_LIBRARY onnx)
    if(NOT ONNX_LIBRARY)
      message(FATAL_ERROR "Cannot find onnx")
    endif()
    set_property(TARGET onnx PROPERTY IMPORTED_LOCATION ${ONNX_LIBRARY})
    add_library(onnx_proto SHARED IMPORTED)
    find_library(ONNX_PROTO_LIBRARY onnx_proto)
    if(NOT ONNX_PROTO_LIBRARY)
      message(FATAL_ERROR "Cannot find onnx")
    endif()
    set_property(TARGET onnx_proto PROPERTY IMPORTED_LOCATION ${ONNX_PROTO_LIBRARY})
    message("-- Found onnx: ${ONNX_LIBRARY} ${ONNX_PROTO_LIBRARY}")
    list(APPEND Caffe2_DEPENDENCY_LIBS onnx_proto onnx)
  endif()
  # Recover the build shared libs option.
  set(BUILD_SHARED_LIBS ${TEMP_BUILD_SHARED_LIBS})
endif()

# --[ ATen checks
set(USE_LAPACK 0)

set(TORCH_CUDA_ARCH_LIST $ENV{TORCH_CUDA_ARCH_LIST})
string(APPEND CMAKE_CUDA_FLAGS " $ENV{TORCH_NVCC_FLAGS}")
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

# Top-level build config
############################################
# Flags
# When using MSVC
# Detect CUDA architecture and get best NVCC flags
# finding cuda must be first because other things depend on the result
#
# NB: We MUST NOT run this find_package if NOT USE_CUDA is set, because upstream
# FindCUDA has a bug where it will still attempt to make use of NOTFOUND
# compiler variables to run various probe tests.  We could try to fix
# this, but since FindCUDA upstream is subsumed by first-class support
# for CUDA language, it seemed not worth fixing.

if(MSVC)
  # we want to respect the standard, and we are bored of those **** .
  add_compile_definitions(_CRT_SECURE_NO_DEPRECATE=1)
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/wd4819,/wd4503,/wd4190,/wd4244,/wd4251,/wd4275,/wd4522")
else()
  if(WERROR)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND ${CMAKE_CXX_COMPILER_VERSION} VERSION_GREATER_EQUAL 13)
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-dangling-reference ")
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND ${CMAKE_CXX_COMPILER_VERSION} VERSION_GREATER_EQUAL 12)
      # Match the C++ host-compiler setting without changing public type layouts.
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-interference-size ")
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-extra-semi ")
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-error=pass-failed ")
      # third_party/cutlass is included as a plain (non-SYSTEM) include dir
      # for torch_cuda (caffe2/CMakeLists.txt), so -Wunused-function fires on
      # cutlass header-only helpers (e.g. cutlassGetStatusString, cute's
      # prefetch) that a given translation unit's CUDA-version-gated
      # instantiation path happens not to reference.
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-error=unused-function ")
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND ${CMAKE_CXX_COMPILER_VERSION} VERSION_GREATER_EQUAL 13))
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Werror -Xcompiler -Wno-error=sign-compare ")
    endif()
  endif()
endif()

string(APPEND CMAKE_CUDA_FLAGS " -Wno-deprecated-gpu-targets --expt-extended-lambda")

# use cub in a safe manner, see:
# https://github.com/pytorch/pytorch/pull/55292
string(APPEND CMAKE_CUDA_FLAGS " -DCUB_WRAPPED_NAMESPACE=at_cuda_detail")

# Suppress cusparse warnings
string(APPEND CMAKE_CUDA_FLAGS " -DDISABLE_CUSPARSE_DEPRECATED")

message(STATUS "Found CUDA with FP16 support, compiling with torch.cuda.HalfTensor")
string(APPEND CMAKE_CUDA_FLAGS " -DCUDA_HAS_FP16=1"
                               " -D__CUDA_NO_HALF_OPERATORS__"
                               " -D__CUDA_NO_HALF_CONVERSIONS__"
                               " -D__CUDA_NO_HALF2_OPERATORS__"
                               " -D__CUDA_NO_BFLOAT16_CONVERSIONS__")

string(APPEND CMAKE_C_FLAGS_RELEASE " -DNDEBUG")
string(APPEND CMAKE_CXX_FLAGS_RELEASE " -DNDEBUG")
if(NOT GENERATOR_IS_MULTI_CONFIG)
  if(${CMAKE_BUILD_TYPE} STREQUAL "Release")
    message(STATUS "Adding -DNDEBUG to compile flags")
    string(APPEND CMAKE_C_FLAGS " -DNDEBUG")
    string(APPEND CMAKE_CXX_FLAGS " -DNDEBUG")
  else()
    message(STATUS "Removing -DNDEBUG from compile flags")
    string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_C_FLAGS "" ${CMAKE_C_FLAGS})
    string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_CXX_FLAGS "" ${CMAKE_CXX_FLAGS})
  endif()
endif()
string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_C_FLAGS_DEBUG "" ${CMAKE_C_FLAGS_DEBUG})
string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_CXX_FLAGS_DEBUG "" ${CMAKE_CXX_FLAGS_DEBUG})

set(CUDA_ATTACH_VS_BUILD_RULE_TO_CUDA_FILE OFF)

if(USE_CUDA OR USE_ROCM)
  if(USE_MAGMA)
    find_package(MAGMA)
    if(MAGMA_FOUND)
      message(STATUS "Compiling with MAGMA support")
      message(STATUS "MAGMA INCLUDE DIRECTORIES: ${MAGMA_INCLUDE_DIR}")
      message(STATUS "MAGMA LIBRARIES: ${MAGMA_LIBRARIES}")
      message(STATUS "MAGMA V2 check: ${MAGMA_V2}")
    else()
      message(STATUS "MAGMA not found. Compiling without MAGMA support")
      caffe2_update_option(USE_MAGMA OFF)
    endif()
  endif()
elseif(USE_MAGMA)
  message(WARNING
    "Not compiling with MAGMA. Suppress this warning with "
    "-DUSE_MAGMA=OFF.")
  caffe2_update_option(USE_MAGMA OFF)
endif()

find_package(LAPACK)
if(LAPACK_FOUND)
  set(USE_LAPACK 1)
  list(APPEND Caffe2_PRIVATE_DEPENDENCY_LIBS ${LAPACK_LIBRARIES})
endif()

if(NOT USE_ROCM)
  message("disabling ROCM because NOT USE_ROCM is set")
  message(STATUS "MIOpen not found. Compiling without MIOpen support")
  set(AT_ROCM_ENABLED 0)
else()
  include_directories(BEFORE ${MIOPEN_INCLUDE_DIRS})
  set(AT_ROCM_ENABLED 1)
endif()

if(USE_MKLDNN)
  if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(WARNING
      "x64 operating system is required for MKLDNN. "
      "Not compiling with MKLDNN. "
      "Turn this warning off by USE_MKLDNN=OFF.")
    set(USE_MKLDNN OFF)
  endif()
  if(USE_MKLDNN_ACL)
    set(AT_MKLDNN_ACL_ENABLED 1)
  endif()
endif()
if(USE_MKLDNN)
  include(${CMAKE_CURRENT_LIST_DIR}/public/mkldnn.cmake)
  if(MKLDNN_FOUND)
    set(AT_MKLDNN_ENABLED 1)
    include_directories(AFTER SYSTEM ${MKLDNN_INCLUDE_DIR})
  else()
    message(WARNING "MKLDNN could not be found.")
    caffe2_update_option(USE_MKLDNN OFF)
  endif()
else()
  message("disabling MKLDNN because USE_MKLDNN is not set")
endif()

if(USE_KLEIDIAI)
  set(TEMP_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libs" FORCE)
  set(AT_KLEIDIAI_ENABLED 1)
  set(KLEIDIAI_BUILD_TESTS OFF) # Disable building KLEIDIAI tests
  set(KLEIDIAI_SRC "${PROJECT_SOURCE_DIR}/third_party/kleidiai")
  add_subdirectory(${KLEIDIAI_SRC})
  list(APPEND Caffe2_DEPENDENCY_LIBS kleidiai)
  # Recover build options.
  set(BUILD_SHARED_LIBS ${TEMP_BUILD_SHARED_LIBS} CACHE BOOL "Build shared libs" FORCE)
endif()

if(UNIX AND NOT APPLE)
   include(CheckLibraryExists)
   # https://github.com/libgit2/libgit2/issues/2128#issuecomment-35649830
   CHECK_LIBRARY_EXISTS(rt clock_gettime "time.h" NEED_LIBRT)
   if(NEED_LIBRT)
     list(APPEND Caffe2_DEPENDENCY_LIBS rt)
     set(CMAKE_REQUIRED_LIBRARIES ${CMAKE_REQUIRED_LIBRARIES} rt)
   endif(NEED_LIBRT)
endif(UNIX AND NOT APPLE)

if(UNIX)
  set(CMAKE_EXTRA_INCLUDE_FILES "sys/mman.h")
  CHECK_FUNCTION_EXISTS(mmap HAVE_MMAP)
  if(HAVE_MMAP)
    add_compile_definitions(HAVE_MMAP=1)
  endif(HAVE_MMAP)
  # done for lseek: https://www.gnu.org/software/libc/manual/html_node/File-Position-Primitive.html
  add_compile_definitions(_FILE_OFFSET_BITS=64)
  CHECK_FUNCTION_EXISTS(shm_open HAVE_SHM_OPEN)
  if(HAVE_SHM_OPEN)
    add_compile_definitions(HAVE_SHM_OPEN=1)
  endif(HAVE_SHM_OPEN)
  CHECK_FUNCTION_EXISTS(shm_unlink HAVE_SHM_UNLINK)
  if(HAVE_SHM_UNLINK)
    add_compile_definitions(HAVE_SHM_UNLINK=1)
  endif(HAVE_SHM_UNLINK)
  CHECK_FUNCTION_EXISTS(malloc_usable_size HAVE_MALLOC_USABLE_SIZE)
  if(HAVE_MALLOC_USABLE_SIZE)
    add_compile_definitions(HAVE_MALLOC_USABLE_SIZE=1)
  endif(HAVE_MALLOC_USABLE_SIZE)
  set(CMAKE_EXTRA_INCLUDE_FILES "fcntl.h")
  CHECK_FUNCTION_EXISTS(posix_fallocate HAVE_POSIX_FALLOCATE)
  if(HAVE_POSIX_FALLOCATE)
    add_compile_definitions(HAVE_POSIX_FALLOCATE=1)
  endif(HAVE_POSIX_FALLOCATE)
endif(UNIX)

add_compile_definitions(USE_EXTERNAL_MZCRC)
add_compile_definitions(MINIZ_DISABLE_ZIP_READER_CRC32_CHECKS)

find_package(ZVECTOR) # s390x simd support

#
# End ATen checks
#

# Install `fmtlib` header.
# This was the default behavior before version 12.0.0.
# Since PyTorch C API depends on it, make it available for projects that
# depend on PyTorch.
set(FMT_INSTALL ON)
set(TEMP_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libs" FORCE)
add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/fmt)

# Disable compiler feature checks for `fmt`.
#
# CMake compiles a little program to check compiler features. Some of our build
# configurations (notably the mobile build analyzer) will populate
# CMAKE_CXX_FLAGS in ways that break feature checks. Since we already know
# `fmt` is compatible with a superset of the compilers that PyTorch is, it
# shouldn't be too bad to just disable the checks.
set_target_properties(fmt-header-only PROPERTIES INTERFACE_COMPILE_FEATURES "")

# Keep fmt's header-only type layout stable across mixed C++ modes by forcing
# one no_unique_address spelling for all translation units.
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(_fmt_no_unique_address "[[msvc::no_unique_address]]")
else()
  set(_fmt_no_unique_address "[[no_unique_address]]")
endif()
target_compile_definitions(fmt PUBLIC "FMT_NO_UNIQUE_ADDRESS=${_fmt_no_unique_address}")
target_compile_definitions(fmt-header-only INTERFACE "FMT_NO_UNIQUE_ADDRESS=${_fmt_no_unique_address}")
unset(_fmt_no_unique_address)

list(APPEND Caffe2_DEPENDENCY_LIBS fmt::fmt-header-only)
set(BUILD_SHARED_LIBS ${TEMP_BUILD_SHARED_LIBS} CACHE BOOL "Build shared libs" FORCE)

# ---[ Kineto
if(USE_KINETO)
  if(USE_CUDA)
    set(KINETO_BACKEND "cuda" CACHE STRING "" FORCE)
    message(STATUS "Using Kineto with CUPTI support")
  elseif(USE_ROCM)
    set(KINETO_BACKEND "rocm" CACHE STRING "" FORCE)
    message(STATUS "Using Kineto with Roctracer support")
  elseif(USE_XPU AND XPU_ENABLE_KINETO)
    set(KINETO_BACKEND "xpu" CACHE STRING "" FORCE)
    message(STATUS "Using Kineto with XPUPTI support")
  else()
    set(KINETO_BACKEND "cpu" CACHE STRING "" FORCE)
    message(STATUS "Using CPU-only version of Kineto")
  endif()

  set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party" CACHE STRING "")
  set(KINETO_SOURCE_DIR "${PROJECT_SOURCE_DIR}/torch/csrc/profiler/kineto/libkineto" CACHE STRING "")
  set(KINETO_LIBRARY_TYPE "static" CACHE STRING "")

  # Kineto's unit tests need gtest, which only exists when BUILD_TEST is on.
  set(KINETO_BUILD_TESTS "${BUILD_TEST}" CACHE BOOL "" FORCE)
  # Install alongside PyTorch's own test binaries, where the Windows CI
  # runner looks for C++ tests.
  set(KINETO_INSTALL_TESTS ${INSTALL_TEST} CACHE BOOL "" FORCE)
  set(KINETO_TEST_INSTALL_DIR "test" CACHE STRING "" FORCE)

  # Kineto (output_perfetto and unit tests) links nlohmann_json and
  # perfetto_sdk. Create both targets from PyTorch's copies so Kineto (and
  # torch_cpu's cuspy_pftrace.cpp) share a single instance of each.
  if(NOT TARGET nlohmann_json::nlohmann_json)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    set(JSON_Install OFF CACHE INTERNAL "")
    add_subdirectory("${CAFFE2_THIRD_PARTY_ROOT}/nlohmann"
                     "${CMAKE_BINARY_DIR}/third_party/nlohmann")
  endif()
  if(NOT TARGET perfetto_sdk)
    add_subdirectory("${CAFFE2_THIRD_PARTY_ROOT}/perfetto"
                     "${CMAKE_BINARY_DIR}/third_party/perfetto")
  endif()

  message(STATUS "Configuring Kineto dependency:")
  message(STATUS "  KINETO_SOURCE_DIR = ${KINETO_SOURCE_DIR}")
  message(STATUS "  KINETO_BUILD_TESTS = ${KINETO_BUILD_TESTS}")
  message(STATUS "  KINETO_INSTALL_TESTS = ${KINETO_INSTALL_TESTS}")
  message(STATUS "  KINETO_LIBRARY_TYPE = ${KINETO_LIBRARY_TYPE}")
  message(STATUS "  KINETO_BACKEND = ${KINETO_BACKEND}")

  if(KINETO_BACKEND STREQUAL "rocm")
    if("$ENV{ROCM_SOURCE_DIR}" STREQUAL "")
      set(ENV{ROCM_SOURCE_DIR} "${ROCM_PATH}")
    endif()
  endif()

  if(NOT TARGET kineto)
    # Send Kineto's test binaries to their own subdirectory of build/bin so
    # the CI runner can glob them without sweeping up PyTorch's tests too.
    set(_kineto_saved_runtime_output_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/kineto")
    # Kineto registers its tests with gtest_discover_tests, which defaults to
    # running every test binary during the build to enumerate its cases. Those
    # binaries link CUPTI, whose DLL is not on PATH while a Windows build runs,
    # so each one fails to start and takes the build down with it. Defer
    # discovery to test time instead. Nothing is lost: PyTorch finds these
    # tests by listing the built binaries rather than through CTest.
    set(_kineto_saved_discovery_mode "${CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE}")
    set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)
    add_subdirectory("${KINETO_SOURCE_DIR}")
    set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE "${_kineto_saved_discovery_mode}")
    unset(_kineto_saved_discovery_mode)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${_kineto_saved_runtime_output_dir}")
    unset(_kineto_saved_runtime_output_dir)
    set_property(TARGET kineto PROPERTY POSITION_INDEPENDENT_CODE ON)
  endif()
  list(APPEND Caffe2_DEPENDENCY_LIBS kineto)
  string(APPEND CMAKE_CXX_FLAGS " -DUSE_KINETO")
  if(USE_MPS)
    string(APPEND CMAKE_OBJCXX_FLAGS " -DUSE_KINETO")
  endif()
  # Propagate the backend macro globally so PyTorch TUs outside torch_cpu's
  # link closure (e.g. torch_python) see it. torch_cpu links kineto PRIVATE,
  # so kineto's own PUBLIC HAS_* compile-def doesn't reach those TUs.
  if(KINETO_BACKEND STREQUAL "cuda")
    string(APPEND CMAKE_CXX_FLAGS " -DHAS_CUPTI")
  elseif(KINETO_BACKEND STREQUAL "rocm")
    string(APPEND CMAKE_CXX_FLAGS " -DHAS_ROCTRACER")
  elseif(KINETO_BACKEND STREQUAL "xpu")
    string(APPEND CMAKE_CXX_FLAGS " -DHAS_XPUPTI")
  endif()
  if(KINETO_BACKEND STREQUAL "cpu")
    message(STATUS "Configured Kineto (CPU)")
  else()
    message(STATUS "Configured Kineto")
  endif()
endif()

# Include google/FlatBuffers
include(${CMAKE_CURRENT_LIST_DIR}/FlatBuffers.cmake)

# Include cpp-httplib
add_library(httplib INTERFACE IMPORTED)
target_include_directories(httplib SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)

# Include nlohmann-json
add_library(nlohmann INTERFACE IMPORTED)
include_directories(nlohmann SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party/nlohmann/include)

# Include moodycamel
add_library(moodycamel INTERFACE IMPORTED)
include_directories(moodycamel SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party/concurrentqueue)
