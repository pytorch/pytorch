# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(perfetto_sdk LANGUAGES CXX)

# Shared static library for the vendored Perfetto C++ Tracing SDK amalgamation.
# Both libkineto (PerfettoTraceLogger) and torch_cpu (cuspy_pftrace.cpp) link
# against this single target so perfetto.cc is compiled once without duplicate
# symbols.
if(NOT TARGET perfetto_sdk)
  add_library(perfetto_sdk STATIC "${CMAKE_CURRENT_SOURCE_DIR}/sdk/perfetto.cc")
  target_compile_features(perfetto_sdk PUBLIC cxx_std_17)
  set_target_properties(perfetto_sdk PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(perfetto_sdk SYSTEM PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/sdk>)
  if(MSVC)
    target_compile_options(perfetto_sdk PRIVATE /w)
    target_compile_definitions(perfetto_sdk PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(perfetto_sdk PUBLIC ws2_32)
  else()
    target_compile_options(perfetto_sdk PRIVATE -w)
    find_package(Threads REQUIRED)
    # Link the resolved thread flag/library rather than the Threads::Threads
    # imported target so perfetto_sdk can be exported in plain install(EXPORT)
    # files without requiring downstream consumers to call find_package(Threads).
    target_link_libraries(perfetto_sdk PUBLIC ${CMAKE_THREAD_LIBS_INIT})
  endif()
endif()
