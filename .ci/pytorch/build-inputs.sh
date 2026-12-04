#!/bin/bash

# The three inputs of a CI build, derived from BUILD_ENVIRONMENT:
#   PYTORCH_VARIANT          the backend; pyproject.toml selects the CMake preset of that name
#   PYTORCH_BUILD_PROFILE    "ci"
#   PYTORCH_TARGET_PLATFORM  which platform's settings apply
# CMakePresets.json includes cmake/presets/cell-<profile>-<platform>.json, which gives the
# variant preset the settings of this pipeline. A job that differs from them in one setting
# exports the usual USE_*/BUILD_* variable; the environment wins over a preset.
#
# The riscv64 cross build is left out: it is configured by its toolchain setup.

if [[ "$BUILD_ENVIRONMENT" != *riscv64* ]]; then
  export PYTORCH_BUILD_PROFILE=ci

  case "$BUILD_ENVIRONMENT" in
    *aarch64*) export PYTORCH_TARGET_PLATFORM=linux-aarch64 ;;
    *s390x*) export PYTORCH_TARGET_PLATFORM=linux-s390x ;;
    *) export PYTORCH_TARGET_PLATFORM=linux-x86_64 ;;
  esac

  if [[ "$BUILD_ENVIRONMENT" =~ cuda([0-9]+)\.([0-9]+) ]]; then
    export PYTORCH_VARIANT="cu${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
  elif [[ "$BUILD_ENVIRONMENT" == *rocm-preview* ]]; then
    export PYTORCH_VARIANT=rocmpreview
  elif [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    # The image records the ROCm release it was built from, e.g. 10.1 or 10.1.2.
    if [[ "${ROCM_VERSION:-}" =~ ^([0-9]+\.[0-9]+) ]]; then
      export PYTORCH_VARIANT="rocm${BASH_REMATCH[1]}"
    else
      echo "ROCM_VERSION must name the ROCm release of this image, got '${ROCM_VERSION:-}'" >&2
      exit 1
    fi
  elif [[ "$BUILD_ENVIRONMENT" == *xpu* ]]; then
    export PYTORCH_VARIANT=xpu
  else
    export PYTORCH_VARIANT=cpu
  fi

  # One variant per job: keep the build tree in build/, where the artifact packaging and
  # the test jobs expect it, instead of build/<variant>/.
  export SKBUILD_BUILD_DIR=build
fi
