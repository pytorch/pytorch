# Unity (jumbo) builds: compile a target's sources in batches, one translation unit per
# batch, so the headers the sources share are parsed once instead of once per source.
# Enabled by USE_UNITY_BUILD. A source that cannot be batched (it clashes with another
# source, or defines a name that others use) is excluded by setting
# SKIP_UNITY_BUILD_INCLUSION on it; one with its own COMPILE_{DEFINITIONS,FLAGS,OPTIONS}
# is never batched. CI builds with this option on, so a new clash fails there.

# torch_enable_unity_build(<target> LANGUAGES <lang>... [BATCH_SIZE <n>])
#
# Batches the sources of <target> written in one of the listed languages (CUDA, CXX).
# BATCH_SIZE defaults to CMAKE_UNITY_BUILD_BATCH_SIZE (8).
function(torch_enable_unity_build target)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "BATCH_SIZE" "LANGUAGES")
  if(NOT ARG_LANGUAGES)
    message(FATAL_ERROR "torch_enable_unity_build: LANGUAGES is required")
  endif()
  if(CUDA IN_LIST ARG_LANGUAGES AND CMAKE_VERSION VERSION_LESS 3.31)
    message(FATAL_ERROR "USE_UNITY_BUILD of CUDA sources requires CMake >= 3.31 (found ${CMAKE_VERSION})")
  endif()

  set(_regex "")
  foreach(_lang ${ARG_LANGUAGES})
    if(_lang STREQUAL "CUDA")
      list(APPEND _regex "\\.cu$")
    elseif(_lang STREQUAL "CXX")
      list(APPEND _regex "\\.(cpp|cc|cxx)$")
    else()
      message(FATAL_ERROR "torch_enable_unity_build: unsupported language ${_lang}")
    endif()
  endforeach()
  list(JOIN _regex "|" _regex)

  get_target_property(_sources ${target} SOURCES)
  foreach(_src ${_sources})
    if(NOT _src MATCHES "${_regex}")
      set_source_files_properties(${_src} PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    endif()
  endforeach()

  set_target_properties(${target} PROPERTIES
    UNITY_BUILD ON
    # Per-file include guards must not leak into the next source of a batch.
    UNITY_BUILD_CODE_AFTER_INCLUDE
      "#undef TORCH_ASSERT_NO_OPERATORS\n#undef TORCH_ASSERT_ONLY_METHOD_OPERATORS")
  if(ARG_BATCH_SIZE)
    set_target_properties(${target} PROPERTIES UNITY_BUILD_BATCH_SIZE ${ARG_BATCH_SIZE})
  endif()
endfunction()

# torch_unity_skip_unbatchable(<target> [CONTENT_REGEX <regex>] [PATH_REGEX <regex>] [EXPLICIT <file>...])
#
# Excludes the sources of <target> that cannot share a translation unit: generated ones
# (their file-local helpers clash, and each is already large), those with a line matching
# CONTENT_REGEX (e.g. a file-scope using-directive, which changes name lookup for every
# later source), those whose path matches PATH_REGEX, and the EXPLICIT files (paths relative
# to the source root).
function(torch_unity_skip_unbatchable target)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "CONTENT_REGEX;PATH_REGEX" "EXPLICIT")
  get_target_property(_sources ${target} SOURCES)
  foreach(_src ${_sources})
    cmake_path(ABSOLUTE_PATH _src BASE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} NORMALIZE OUTPUT_VARIABLE _abs)
    set(_skip FALSE)
    get_source_file_property(_generated ${_src} GENERATED)
    if(_generated)
      set(_skip TRUE)
    elseif(ARG_PATH_REGEX AND _abs MATCHES "${ARG_PATH_REGEX}")
      set(_skip TRUE)
    elseif(ARG_EXPLICIT)
      foreach(_file ${ARG_EXPLICIT})
        if(_abs STREQUAL "${PROJECT_SOURCE_DIR}/${_file}")
          set(_skip TRUE)
        endif()
      endforeach()
    endif()
    if(NOT _skip AND ARG_CONTENT_REGEX AND _src MATCHES "\\.(cpp|cc|cxx)$")
      file(STRINGS "${_abs}" _hits REGEX "${ARG_CONTENT_REGEX}" LIMIT_COUNT 1)
      if(_hits)
        set(_skip TRUE)
      endif()
    endif()
    if(_skip)
      set_source_files_properties(${_src} PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    endif()
  endforeach()
endfunction()
