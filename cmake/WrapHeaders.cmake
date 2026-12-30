# Installs PyTorch's own headers. All but the stable API headers are wrapped so
# that they error when included with TORCH_STABLE_ONLY or TORCH_TARGET_VERSION.
#
# torch_install_headers() records headers; torch_finalize_headers() adds the
# target that wraps them all into a staging directory, and installs that.

# torch_install_headers(FILES <file>... DESTINATION <dir>)
# torch_install_headers(DIRECTORY <dir>... DESTINATION <dir>
#                       PATTERNS <glob>... [EXCLUDE <subdir>])
# Like install(), but DESTINATION is relative to the include directory.
function(torch_install_headers)
  cmake_parse_arguments(PARSE_ARGV 0 arg "" "DESTINATION;EXCLUDE" "FILES;DIRECTORY;PATTERNS")
  list(JOIN arg_PATTERNS "," patterns)
  foreach(src IN LISTS arg_FILES arg_DIRECTORY)
    cmake_path(ABSOLUTE_PATH src BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
    set_property(GLOBAL APPEND_STRING PROPERTY TORCH_HEADERS "${src}|${arg_DESTINATION}|${patterns}|${arg_EXCLUDE}\n")
  endforeach()
endfunction()

# Extra arguments are targets that must be built first, as they generate headers.
function(torch_finalize_headers destination)
  set(manifest "${CMAKE_BINARY_DIR}/headers.manifest")
  set(staging "${CMAKE_BINARY_DIR}/wrapped_include")
  set(stamp "${CMAKE_BINARY_DIR}/wrapped_include.stamp")
  get_property(headers GLOBAL PROPERTY TORCH_HEADERS)
  file(CONFIGURE OUTPUT "${manifest}" CONTENT "${headers}" @ONLY)
  add_custom_command(
    OUTPUT "${stamp}"
    COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/wrap_headers.py" "${manifest}" "${staging}" "${stamp}"
    DEPENDS "${PROJECT_SOURCE_DIR}/tools/wrap_headers.py" "${manifest}"
    DEPFILE "${stamp}.d"
    COMMENT "Wrapping headers"
    VERBATIM)
  add_custom_target(wrap_headers ALL DEPENDS "${stamp}")
  add_dependencies(wrap_headers ${ARGN})
  install(DIRECTORY "${staging}/" DESTINATION "${destination}")
endfunction()
