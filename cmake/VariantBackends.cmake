# Fails the configure when the enabled backends are not those of the build
# variant, e.g. cu132 with USE_CUDA=0 or without a CUDA toolkit. Call it once
# detection has had its chance to turn a backend off.
function(pytorch_check_variant_backends)
  if(NOT DEFINED PYTORCH_VARIANT)
    return()
  endif()
  set(family "")
  if(PYTORCH_VARIANT MATCHES "^cu[0-9]+$")
    set(family CUDA)
  elseif(PYTORCH_VARIANT MATCHES "^rocm")
    set(family ROCM)
  elseif(PYTORCH_VARIANT STREQUAL "xpu")
    set(family XPU)
  endif()
  foreach(backend CUDA ROCM XPU)
    if(backend STREQUAL family AND NOT USE_${backend})
      message(FATAL_ERROR
        "PYTORCH_VARIANT is '${PYTORCH_VARIANT}', but USE_${backend} is off: it was set "
        "explicitly or its toolkit was not found (see the warnings above). Fix that, or "
        "choose the variant that matches the build, e.g. PYTORCH_VARIANT=cpu.")
    elseif(NOT backend STREQUAL family AND USE_${backend})
      message(FATAL_ERROR
        "PYTORCH_VARIANT is '${PYTORCH_VARIANT}', but USE_${backend} is on. Unset "
        "USE_${backend}, or choose the variant that matches the build.")
    endif()
  endforeach()
endfunction()
