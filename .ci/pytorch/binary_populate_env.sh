#!/bin/bash
# shellcheck disable=SC2002,SC2004,SC2086,SC2129,SC2155
set -eux -o pipefail
export TZ=UTC

tagged_version() {
  GIT_DIR="${workdir}/pytorch/.git"
  GIT_DESCRIBE="git --git-dir ${GIT_DIR} describe --tags --match v[0-9]*.[0-9]*.[0-9]*"
  if [[ ! -d "${GIT_DIR}" ]]; then
    echo "Abort, abort! Git dir ${GIT_DIR} does not exists!"
    kill $$
  elif ${GIT_DESCRIBE} --exact >/dev/null; then
    ${GIT_DESCRIBE}
  else
    return 1
  fi
}

envfile=${BINARY_ENV_FILE:-/tmp/env}
if [[ -n "${PYTORCH_ROOT}"  ]]; then
  workdir=$(dirname "${PYTORCH_ROOT}")
else
  # docker executor (binary builds)
  workdir="/"
fi

if [[ "$PACKAGE_TYPE" == 'libtorch' ]]; then
  export BUILD_PYTHONLESS=1
fi

# Pick docker image
export DOCKER_IMAGE=${DOCKER_IMAGE:-}
if [[ -z "$DOCKER_IMAGE" ]]; then
  if [[ "$DESIRED_CUDA" == cpu ]]; then
    export DOCKER_IMAGE="pytorch/manylinux2_28:cpu"
  else
    export DOCKER_IMAGE="pytorch/manylinux2_28-builder:${DESIRED_CUDA:2}"
  fi
fi

USE_GOLD_LINKER="OFF"
# GOLD linker can not be used if CUPTI is statically linked into PyTorch, see https://github.com/pytorch/pytorch/issues/57744
if [[ ${DESIRED_CUDA} == "cpu" ]]; then
  USE_GOLD_LINKER="ON"
fi


# Default to nightly, since that's where this normally uploads to
PIP_UPLOAD_FOLDER='nightly/'
# We put this here so that OVERRIDE_PACKAGE_VERSION below can read from it
export DATE="$(date -u +%Y%m%d)"
BASE_BUILD_VERSION="$(cat ${PYTORCH_ROOT}/version.txt|cut -da -f1).dev${DATE}"

# Change BASE_BUILD_VERSION to git tag when on a git tag
# Use 'git -C' to make doubly sure we're in the correct directory for checking
# the git tag
if tagged_version >/dev/null; then
  # Switch upload folder to 'test/' if we are on a tag
  PIP_UPLOAD_FOLDER='test/'
  # Grab git tag, remove prefixed v and remove everything after -
  # Used to clean up tags that are for release candidates like v1.6.0-rc1
  # Turns tag v1.6.0-rc1 -> v1.6.0
  BASE_BUILD_VERSION="$(tagged_version | sed -e 's/^v//' -e 's/-.*$//')"
fi
if [[ "$(uname)" == 'Darwin' ]]; then
  export PYTORCH_BUILD_VERSION="${BASE_BUILD_VERSION}"
else
  export PYTORCH_BUILD_VERSION="${BASE_BUILD_VERSION}+$DESIRED_CUDA"
fi
# Keep stable HUD names while recording the exact preview pin in wheel metadata.
if [[ "$DESIRED_CUDA" == "rocmpreview" ]]; then
  ROCM_PREVIEW_PIN=$(tr -d '[:space:]' < "${PYTORCH_ROOT}/.ci/docker/ci_commit_pins/rocm-preview.txt")
  export PYTORCH_BUILD_VERSION="${BASE_BUILD_VERSION}+rocm${ROCM_PREVIEW_PIN}"
  # The generated matrix leaves the preview rocm requirement unpinned.
  if [[ -n "${PYTORCH_EXTRA_INSTALL_REQUIREMENTS:-}" ]]; then
    export PYTORCH_EXTRA_INSTALL_REQUIREMENTS=$(sed -E \
      "s/(^|\| *)(rocm\[[^]]*\])( *(\||$))/\1\2==${ROCM_PREVIEW_PIN}\3/" <<< "${PYTORCH_EXTRA_INSTALL_REQUIREMENTS}")
    if [[ "${PYTORCH_EXTRA_INSTALL_REQUIREMENTS}" != *"]==${ROCM_PREVIEW_PIN}"* ]]; then
      echo "ERROR: could not pin rocm==${ROCM_PREVIEW_PIN} in: ${PYTORCH_EXTRA_INSTALL_REQUIREMENTS}" >&2
      exit 1
    fi
  fi
fi

export PYTORCH_BUILD_NUMBER=1

# Set triton version as part of PYTORCH_EXTRA_INSTALL_REQUIREMENTS
TRITON_VERSION=$(cat $PYTORCH_ROOT/.ci/docker/triton_version.txt)
TRITON_CONSTRAINT="platform_system == 'Linux' and python_version < '3.16'"

# Opt-in only: torchTLX needs FBTriton, but the default stays upstream triton /
# triton-rocm. One FBTriton wheel carries both the nvidia and amd backends, so
# cuda and rocm share the "fbtriton" name.
#
# Dev builds pin upstream to <ver>+git<shorthash> because CI builds that wheel
# itself from ci_commit_pins/triton.txt, so the pin and the wheel version match
# by construction. FBTriton publishes its own wheels and has never used a +git
# local version (its dev releases are <ver>.devYYYYMMDD), so requesting one
# would be unsatisfiable -- use the plain version for FBTriton instead.
TRITON_CUDA_PKG="triton"
TRITON_ROCM_PKG="triton-rocm"
TRITON_PIN_TO_SHORTHASH=1
if [[ -n "${FBTRITON:-}" && "${FBTRITON}" != "0" ]]; then
    TRITON_CUDA_PKG="fbtriton"
    TRITON_ROCM_PKG="fbtriton"
    TRITON_PIN_TO_SHORTHASH=0
fi

if [[ "$PACKAGE_TYPE" =~ .*wheel.* && ! "$PYTORCH_BUILD_VERSION" =~ .*xpu.* && ! "$PYTORCH_BUILD_VERSION" =~ .*rocm.* ]]; then
  TRITON_REQUIREMENT="${TRITON_CUDA_PKG}~=${TRITON_VERSION}; ${TRITON_CONSTRAINT}"
  if [[ "${TRITON_PIN_TO_SHORTHASH}" == "1" && -n "$PYTORCH_BUILD_VERSION" && "$PYTORCH_BUILD_VERSION" =~ .*dev.* ]]; then
      TRITON_SHORTHASH=$(cut -c1-8 $PYTORCH_ROOT/.ci/docker/ci_commit_pins/triton.txt)
      TRITON_REQUIREMENT="${TRITON_CUDA_PKG}==${TRITON_VERSION}+git${TRITON_SHORTHASH}; ${TRITON_CONSTRAINT}"
  fi
  if [[ -n "${PYTORCH_EXTRA_INSTALL_REQUIREMENTS:-}" ]]; then
    export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${PYTORCH_EXTRA_INSTALL_REQUIREMENTS} | ${TRITON_REQUIREMENT}"
  elif [[ "$DESIRED_CUDA" == cu* ]]; then
    export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${TRITON_REQUIREMENT}"
  fi
fi

# Set triton via PYTORCH_EXTRA_INSTALL_REQUIREMENTS for triton rocm package
if [[ "$PACKAGE_TYPE" =~ .*wheel.* && -n "$PYTORCH_BUILD_VERSION" && "$PYTORCH_BUILD_VERSION" =~ .*rocm.* && $(uname) == "Linux" ]]; then
    TRITON_REQUIREMENT="${TRITON_ROCM_PKG}~=${TRITON_VERSION}; ${TRITON_CONSTRAINT}"
    if [[ "${TRITON_PIN_TO_SHORTHASH}" == "1" && -n "$PYTORCH_BUILD_VERSION" && "$PYTORCH_BUILD_VERSION" =~ .*dev.* ]]; then
        TRITON_SHORTHASH=$(cut -c1-8 $PYTORCH_ROOT/.ci/docker/ci_commit_pins/triton.txt)
        TRITON_REQUIREMENT="${TRITON_ROCM_PKG}==${TRITON_VERSION}+git${TRITON_SHORTHASH}; ${TRITON_CONSTRAINT}"
    fi
    if [[ -z "${PYTORCH_EXTRA_INSTALL_REQUIREMENTS:-}" ]]; then
        export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${TRITON_REQUIREMENT}"
    else
        export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${PYTORCH_EXTRA_INSTALL_REQUIREMENTS} | ${TRITON_REQUIREMENT}"
    fi
fi

# Set triton via PYTORCH_EXTRA_INSTALL_REQUIREMENTS for Windows ROCm wheels. The
# Windows triton-rocm wheel is built from triton-windows, which has no
# free-threaded build.
if [[ "$PACKAGE_TYPE" =~ .*wheel.* && -n "$PYTORCH_BUILD_VERSION" && "$PYTORCH_BUILD_VERSION" =~ .*rocm.* && ( "${OSTYPE}" == "msys" || "${OSTYPE}" == "cygwin" ) && "${DESIRED_PYTHON}" != *t ]]; then
    TRITON_VERSION=$(cat $PYTORCH_ROOT/.github/ci_commit_pins/triton_windows_version.txt)
    WINDOWS_TRITON_CONSTRAINT="platform_system == 'Windows' and python_version < '3.16'"
    TRITON_REQUIREMENT="${TRITON_ROCM_PKG}~=${TRITON_VERSION}; ${WINDOWS_TRITON_CONSTRAINT}"
    if [[ "${TRITON_PIN_TO_SHORTHASH}" == "1" && "$PYTORCH_BUILD_VERSION" =~ .*dev.* ]]; then
        TRITON_SHORTHASH=$(cut -c1-8 $PYTORCH_ROOT/.github/ci_commit_pins/triton-windows.txt)
        TRITON_REQUIREMENT="${TRITON_ROCM_PKG}==${TRITON_VERSION}+git${TRITON_SHORTHASH}; ${WINDOWS_TRITON_CONSTRAINT}"
    fi
    if [[ -z "${PYTORCH_EXTRA_INSTALL_REQUIREMENTS:-}" ]]; then
        export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${TRITON_REQUIREMENT}"
    else
        export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${PYTORCH_EXTRA_INSTALL_REQUIREMENTS} | ${TRITON_REQUIREMENT}"
    fi
fi

# Set triton via PYTORCH_EXTRA_INSTALL_REQUIREMENTS for triton xpu package
if [[ "$PACKAGE_TYPE" =~ .*wheel.* && -n "$PYTORCH_BUILD_VERSION" && "$PYTORCH_BUILD_VERSION" =~ .*xpu.* ]]; then
    TRITON_VERSION=$(cat $PYTORCH_ROOT/.ci/docker/triton_xpu_version.txt)
    # Matches the CUDA/ROCm triton requirements above. Applies to both Linux and
    # Windows xpu.
    XPU_TRITON_CONSTRAINT="python_version < '3.16'"
    TRITON_REQUIREMENT="triton-xpu~=${TRITON_VERSION}; ${XPU_TRITON_CONSTRAINT}"
    if [[ -n "$PYTORCH_BUILD_VERSION" && "$PYTORCH_BUILD_VERSION" =~ .*dev.* ]]; then
        TRITON_SHORTHASH=$(cut -c1-8 $PYTORCH_ROOT/.ci/docker/ci_commit_pins/triton-xpu.txt)
        TRITON_REQUIREMENT="triton-xpu==${TRITON_VERSION}+git${TRITON_SHORTHASH}; ${XPU_TRITON_CONSTRAINT}"
    fi
    if [[ -z "${PYTORCH_EXTRA_INSTALL_REQUIREMENTS:-}" ]]; then
        export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${TRITON_REQUIREMENT}"
    else
        export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${PYTORCH_EXTRA_INSTALL_REQUIREMENTS} | ${TRITON_REQUIREMENT}"
    fi
fi

# The three build inputs. PYTORCH_VARIANT selects the CMake preset of that name
# (pyproject.toml); with the profile and the platform, CMakePresets.json adds the CD
# settings for it (cmake/presets/), and tools/metadata/dependencies.py declares the
# runtime dependencies of the variant.
# The Windows workflows set the platform: the bash of the ARM64 runners is an
# x86_64 build, so uname cannot tell the two Windows platforms apart.
if [[ -z "${PYTORCH_TARGET_PLATFORM:-}" ]]; then
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) PYTORCH_TARGET_PLATFORM=linux-x86_64 ;;
    Linux-aarch64) PYTORCH_TARGET_PLATFORM=linux-aarch64 ;;
    Linux-s390x) PYTORCH_TARGET_PLATFORM=linux-s390x ;;
    Darwin-arm64) PYTORCH_TARGET_PLATFORM=macos-arm64 ;;
    *)
      echo "Cannot tell the target platform from $(uname -s)-$(uname -m); set PYTORCH_TARGET_PLATFORM" >&2
      exit 1
      ;;
  esac
fi

USE_GLOO_WITH_OPENSSL="OFF"
if [[ "$GPU_ARCH_TYPE" =~ .*aarch64.* ]]; then
  USE_GOLD_LINKER="OFF"
fi

cat >"$envfile" <<EOL
# =================== The following code will be executed inside Docker container ===================
export TZ=UTC
echo "Running on $(uname -a) at $(date)"

export PACKAGE_TYPE="$PACKAGE_TYPE"
export DESIRED_PYTHON="${DESIRED_PYTHON:-}"
export DESIRED_CUDA="$DESIRED_CUDA"
export PYTORCH_VARIANT="$DESIRED_CUDA"
export PYTORCH_BUILD_PROFILE=cd
export PYTORCH_TARGET_PLATFORM="${PYTORCH_TARGET_PLATFORM}"
# One variant per job; repair and upload expect the build tree in build/.
export SKBUILD_BUILD_DIR=build
export LIBTORCH_VARIANT="${LIBTORCH_VARIANT:-}"
export BUILD_PYTHONLESS="${BUILD_PYTHONLESS:-}"
if [[ "${OSTYPE}" == "msys" ]]; then
  export LIBTORCH_CONFIG="${LIBTORCH_CONFIG:-}"
  if [[ "${LIBTORCH_CONFIG:-}" == 'debug' ]]; then
    export DEBUG=1
  fi
  export DESIRED_DEVTOOLSET=""
else
  export DESIRED_DEVTOOLSET="${DESIRED_DEVTOOLSET:-}"
fi

export DATE="$DATE"
export NIGHTLIES_DATE_PREAMBLE=1.14.0.dev
export PYTORCH_BUILD_VERSION="$PYTORCH_BUILD_VERSION"
export PYTORCH_BUILD_NUMBER="$PYTORCH_BUILD_NUMBER"
export OVERRIDE_PACKAGE_VERSION="$PYTORCH_BUILD_VERSION"
export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${PYTORCH_EXTRA_INSTALL_REQUIREMENTS:-}"

# TODO: We don't need this anymore IIUC
export TORCH_PACKAGE_NAME='torch'

export USE_FBGEMM=1
export PIP_UPLOAD_FOLDER="$PIP_UPLOAD_FOLDER"
export DOCKER_IMAGE="$DOCKER_IMAGE"


export USE_GOLD_LINKER="${USE_GOLD_LINKER}"
export USE_GLOO_WITH_OPENSSL="${USE_GLOO_WITH_OPENSSL}"
# =================== The above code will be executed inside Docker container ===================
EOL

# nproc doesn't exist on darwin
if [[ "$(uname)" != Darwin ]]; then
  # This was lowered from 18 to 12 to avoid OOMs when compiling FlashAttentionV2
  MEMORY_LIMIT_MAX_JOBS=12
  NUM_CPUS=$(( $(nproc) - 2 ))

  if [[ "$(uname)" == Linux ]]; then
    # Defaults here for **binary** linux builds so they can be changed in one place
    export MAX_JOBS=${MAX_JOBS:-$(( ${NUM_CPUS} > ${MEMORY_LIMIT_MAX_JOBS} ? ${MEMORY_LIMIT_MAX_JOBS} : ${NUM_CPUS} ))}
  else
    # For other builds
    export MAX_JOBS=${NUM_CPUS}
  fi

  cat >>"$envfile" <<EOL
  export MAX_JOBS="${MAX_JOBS}"
EOL
fi

if [[ "${OS:-}" == windows && "$DESIRED_CUDA" == cu* ]]; then
  # FlashAttention TUs are compiled once per arch in TORCH_CUDA_ARCH_LIST and each
  # nvcc invocation is memory-hungry, so bound this target instead of MAX_JOBS.
  echo "export FLASH_ATTENTION_MAX_JOBS=\"${FLASH_ATTENTION_MAX_JOBS:-4}\"" >> "$envfile"
fi

echo 'retry () {' >> "$envfile"
echo '    $*  || (sleep 1 && $*) || (sleep 2 && $*) || (sleep 4 && $*) || (sleep 8 && $*)' >> "$envfile"
echo '}' >> "$envfile"
echo 'export -f retry' >> "$envfile"

cat "$envfile"
