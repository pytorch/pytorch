#!/bin/bash
# The purpose of this script is to:
# 1. Extract the set of parameters to be used for a docker build based on the provided image name.
# 2. Run docker build with the parameters found in step 1.
# 3. Run the built image and print out the expected and actual versions of packages installed.

set -ex

# build.sh is at .ci/docker; no git here, so the plan-only mode runs without it
TOPDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

image="$1"
shift

if [ -z "${image}" ]; then
  echo "Usage: $0 IMAGE"
  exit 1
fi

function extract_version_from_image_name() {
  eval export $2=$(echo "${image}" | perl -n -e"/$1(\d+(\.\d+)?(\.\d+)?t?)/ && print \$1")
  if [ "x${!2}" = x ]; then
    echo "variable '$2' not correctly parsed from image='$image'"
    exit 1
  fi
}

function extract_all_from_image_name() {
  # parts $image into array, splitting on '-'
  keep_IFS="$IFS"
  IFS="-"
  declare -a parts=($image)
  IFS="$keep_IFS"
  unset keep_IFS

  for part in "${parts[@]}"; do
    name=$(echo "${part}" | perl -n -e"/([a-zA-Z]+)\d+(\.\d+)?(\.\d+)?/ && print \$1")
    vername="${name^^}_VERSION"
    # "py" is the odd one out, needs this special case
    if [ "x${name}" = xpy ]; then
      vername=ANACONDA_PYTHON_VERSION
    fi
    # skip non-conforming fields such as "pytorch", "linux" or "bionic" without version string
    if [ -n "${name}" ]; then
      extract_version_from_image_name "${name}" "${vername}"
    fi
  done
}

# Use the same pre-built XLA test image from PyTorch/XLA
if [[ "$image" == *xla* ]]; then
  echo "Using pre-built XLA test image..."
  exit 0
fi

if [[ "$image" == *-jammy* ]]; then
  UBUNTU_VERSION=22.04
elif [[ "$image" == *-noble* ]]; then
  UBUNTU_VERSION=24.04
elif [[ "$image" == *ubuntu* ]]; then
  extract_version_from_image_name ubuntu UBUNTU_VERSION
fi

if [ -n "${UBUNTU_VERSION}" ]; then
  OS="ubuntu"
else
  echo "Unable to derive operating system base..."
  exit 1
fi

DOCKERFILE="${OS}/Dockerfile"
if [[ "$image" == *rocm* ]]; then
  DOCKERFILE="${OS}-rocm/Dockerfile"
elif [[ "$image" == *xpu* ]]; then
  DOCKERFILE="${OS}-xpu/Dockerfile"
elif [[ "$image" == *cuda*linter* ]]; then
  # Use a separate Dockerfile for linter to keep a small image size
  DOCKERFILE="linter-cuda/Dockerfile"
elif [[ "$image" == *linter* ]]; then
  # Use a separate Dockerfile for linter to keep a small image size
  DOCKERFILE="linter/Dockerfile"
elif [[ "$image" == *riscv*cross* ]]; then
  # Use RISC-V cross-compilation specific Dockerfile
  DOCKERFILE="ubuntu-cross-riscv/Dockerfile"
fi

tag=$(echo $image | awk -F':' '{print $2}')
# If no tag (no colon in image name), use the image name itself
if [[ -z "$tag" ]]; then
  tag="$image"
fi

# It's annoying to rename jobs every time you want to rewrite a
# configuration, so we hardcode everything here rather than do it
# from scratch
case "$tag" in
  pytorch-linux-jammy-cuda12.6-cudnn9-py3.11-gcc11)
    CUDA_VERSION=12.6.3
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    ;;
  pytorch-linux-jammy-cuda12.8-cudnn9-py3-gcc11)
    CUDA_VERSION=12.8.1
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INSTALL_MINGW=yes
    ;;
  pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11)
    CUDA_VERSION=13.2.2
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INSTALL_MINGW=yes
    ;;
  pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11-inductor-benchmarks)
    CUDA_VERSION=13.2.2
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INDUCTOR_BENCHMARKS=yes
    ;;
  pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11)
    CUDA_VERSION=13.2.2
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INSTALL_MINGW=yes
    ;;
  pytorch-linux-jammy-cuda13.4-cudnn9-py3-gcc11)
    CUDA_VERSION=13.4.3
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INSTALL_MINGW=yes
    ;;
  pytorch-linux-jammy-cuda13.5-cudnn9-py3-gcc11)
    CUDA_VERSION=13.5.0
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INSTALL_MINGW=yes
    CUPTI_PYTHON=yes
    CUDA_COMPAT=yes
    ;;
  pytorch-linux-jammy-cuda13.4-cudnn9-py3-gcc11-inductor-benchmarks)
    CUDA_VERSION=13.4.3
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INDUCTOR_BENCHMARKS=yes
    ;;
  pytorch-linux-jammy-cuda13.4-cudnn9-py3.12-gcc11)
    CUDA_VERSION=13.4.3
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INSTALL_MINGW=yes
    ;;
  pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11-inductor-benchmarks)
    CUDA_VERSION=13.2.2
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    INDUCTOR_BENCHMARKS=yes
    ;;
  pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11-vllm)
    CUDA_VERSION=13.2.2
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    KATEX=yes
    TRITON=yes
    ;;
  pytorch-linux-jammy-py3.11-clang21)
    ANACONDA_PYTHON_VERSION=3.11
    CLANG_VERSION=21
    GCC_VERSION=11
    KATEX=yes
    DOCS=yes
    ONNX=yes
    TVM=yes
    ;;
  pytorch-linux-jammy-py3.12-clang21)
    ANACONDA_PYTHON_VERSION=3.12
    CLANG_VERSION=21
    TVM=yes
    ;;
  pytorch-linux-jammy-py3.13-clang21)
    ANACONDA_PYTHON_VERSION=3.13
    CLANG_VERSION=21
    TVM=yes
    ;;
  pytorch-linux-jammy-py3.14-clang21)
    ANACONDA_PYTHON_VERSION=3.14
    CLANG_VERSION=21
    ;;
  pytorch-linux-jammy-rocm-n-py3 | pytorch-linux-jammy-rocm-n-py3-benchmarks | pytorch-linux-noble-rocm-n-py3.11)
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=13
    ROCM_VERSION=10.2
    THEROCK_INDEX_URL="https://stable.repo.amd.com/rocm/whl-next/"
    TRITON=yes
    KATEX=yes
    if [[ $tag =~ "benchmarks" ]]; then
      INDUCTOR_BENCHMARKS=yes
    fi
    # MoRI supports gfx942 and gfx950; only the noble image runs distributed
    # tests on them.
    if [[ $tag =~ "noble" ]]; then
      MORI=yes
    fi
    ;;
  pytorch-linux-noble-rocm-preview-py3.11)
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=13
    ROCM_VERSION=$(tr -d '[:space:]' < "${TOPDIR}/.ci/docker/ci_commit_pins/rocm-preview.txt")
    THEROCK_INDEX_URL="https://nightly.repo.amd.com/rocm/core/whl-next/"
    USE_MSLK=1
    TRITON=yes
    KATEX=yes
    MORI=yes
    ;;
  pytorch-linux-jammy-xpu-n-1-py3)
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    XPU_VERSION=2026.1
    OMIX_VERSION=0.4.1
    XPU_DRIVER_TYPE=LTS
    TRITON=yes
    ;;
  pytorch-linux-noble-xpu-n-py3 | pytorch-linux-noble-xpu-n-py3-client | pytorch-linux-noble-xpu-n-py3-inductor-benchmarks)
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=13
    XPU_VERSION=2026.2
    OMIX_VERSION=0.5.0
    if [[ $tag =~ "client" ]]; then
      XPU_DRIVER_TYPE=CLIENT
    else
      XPU_DRIVER_TYPE=LTS
    fi
    TRITON=yes
    if [[ $tag =~ "benchmarks" ]]; then
      INDUCTOR_BENCHMARKS=yes
    fi
    ;;
  pytorch-linux-jammy-py3-gcc11-inductor-benchmarks)
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=11
    KATEX=yes
    DOCS=yes
    INDUCTOR_BENCHMARKS=yes
    ;;
  pytorch-linux-jammy-py3-clang21-executorch)
    ANACONDA_PYTHON_VERSION=3.11
    CLANG_VERSION=21
    EXECUTORCH=yes
    ;;
  pytorch-linux-jammy-py3.12-halide)
    CUDA_VERSION=12.6
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    HALIDE=yes
    TRITON=yes
    ;;
  pytorch-linux-jammy-cuda12.8-py3.12-pallas)
    CUDA_VERSION=12.8.1
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    PALLAS=yes
    TRITON=yes
    ;;
  pytorch-linux-jammy-tpu-py3.12-pallas)
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    PALLAS=yes
    TPU=yes
    ;;
  pytorch-linux-jammy-py3.12-triton-cpu)
    CUDA_VERSION=12.6
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=11
    TRITON_CPU=yes
    ;;
  pytorch-linux-jammy-linter)
    PYTHON_VERSION=3.11
    CLANG_VERSION=18
    ;;
  pytorch-linux-jammy-cuda13.2-cudnn9-py3.11-linter)
    PYTHON_VERSION=3.11
    CUDA_VERSION=13.2.2
    CLANG_VERSION=18
    ;;
  pytorch-linux-jammy-aarch64-py3.11-gcc13)
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=13
    ACL=yes
    OPENBLAS=yes
    ;;
  pytorch-linux-jammy-aarch64-py3.11-clang21)
    ANACONDA_PYTHON_VERSION=3.11
    CLANG_VERSION=21
    ACL=yes
    OPENBLAS=yes
    ;;
  pytorch-linux-jammy-aarch64-cuda13.2-cudnn9-py3.11-gcc13)
    CUDA_VERSION=13.2.2
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=13
    ACL=yes
    KATEX=yes
    TRITON=yes
    ;;
  pytorch-linux-jammy-aarch64-cuda13.2-cudnn9-py3.12-gcc13)
    CUDA_VERSION=13.2.2
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=13
    ACL=yes
    KATEX=yes
    TRITON=yes
    ;;
  pytorch-linux-jammy-aarch64-cuda13.4-cudnn9-py3.12-gcc13)
    CUDA_VERSION=13.4.3
    ANACONDA_PYTHON_VERSION=3.12
    GCC_VERSION=13
    ACL=yes
    KATEX=yes
    TRITON=yes
    ;;
  pytorch-linux-jammy-aarch64-py3.11-gcc13-inductor-benchmarks)
    ANACONDA_PYTHON_VERSION=3.11
    GCC_VERSION=13
    ACL=yes
    OPENBLAS=yes
    INDUCTOR_BENCHMARKS=yes
    ;;
  pytorch-linux-noble-riscv64-py3.12-gcc14)
    GCC_VERSION=14
    PYTHON_VERSION=3.12
    OPENBLAS=yes
    if [[ "$(uname -m)" != "riscv64" ]]; then
      platform_flag="--platform linux/riscv64" # we are building using QEMU
    fi
    # Use a custom PyPI index to get pre-built wheels for RISC-V
    # See https://riseproject-dev.github.io/python-wheels/
    PIP_EXTRA_INDEX_URL=https://pypi.riseproject.dev/simple
    PIP_PREFER_BINARY=1
    ;;
  pytorch-linux-noble-riscv64-py3.12-gcc14-cross-build)
    GCC_VERSION=14
    # Pre-built RISC-V wheels for the target side of the cross environment
    # See https://riseproject-dev.github.io/python-wheels/
    PIP_EXTRA_INDEX_URL=https://pypi.riseproject.dev/simple
    PIP_PREFER_BINARY=1
    ;;
  *)
    # Catch-all for builds that are not hardcoded.
    echo "image '$image' did not match an existing build configuration"
    if [[ "$image" == *py* ]]; then
      extract_version_from_image_name py ANACONDA_PYTHON_VERSION
      if [[ "$ANACONDA_PYTHON_VERSION" == *t ]]
      then
        ANACONDA_PYTHON_VERSION=${ANACONDA_PYTHON_VERSION%?}
        PYTHON_FREETHREADED=1
        TSAN=yes
      fi
    fi
    if [[ "$image" == *cuda* ]]; then
      extract_version_from_image_name cuda CUDA_VERSION
    fi
    if [[ "$image" == *rocm* ]]; then
      if [[ -z "$ROCM_VERSION" ]]; then
        extract_version_from_image_name rocm ROCM_VERSION
      fi
      TRITON=yes
      # To ensure that any ROCm config will build using conda cmake
      # and thus have LAPACK/MKL enabled
      fi
    if [[ "$image" == *gcc* ]]; then
      extract_version_from_image_name gcc GCC_VERSION
    fi
    if [[ "$image" == *clang* ]]; then
      extract_version_from_image_name clang CLANG_VERSION
    fi
    if [[ "$image" == *devtoolset* ]]; then
      extract_version_from_image_name devtoolset DEVTOOLSET_VERSION
    fi
    if [[ "$image" == *glibc* ]]; then
      extract_version_from_image_name glibc GLIBC_VERSION
    fi
  ;;
esac

# The ubuntu and ubuntu-rocm images provision Python from a deadsnakes venv
# keyed on PYTHON_VERSION, while the xpu image still expresses it as
# ANACONDA_PYTHON_VERSION (it keeps conda). Mirror the value so every flavor
# gets what it expects.
if [ -z "${PYTHON_VERSION}" ]; then
  PYTHON_VERSION="${ANACONDA_PYTHON_VERSION}"
fi

tmp_tag=$(basename "$(mktemp -u)" | tr '[:upper:]' '[:lower:]')

progress_flag=""
# Plain (non-TTY) progress output in CI for complete, readable build logs.
if [[ -n "${CI:-}" ]]; then
  progress_flag="--progress=plain"
fi

# On a remote buildkit builder there is no local Docker daemon to receive
# `--load`, so push directly to the registry instead. The caller is expected
# to have logged in to the target registry already (e.g. via ecr-login).
output_flag="--load -t ${tmp_tag}"
cache_flag=""
if [[ -n "${REMOTE_BUILDKIT:-}" ]]; then
  # Provenance makes each push 3 ECR images instead of 1, and ECR caps a repo
  # at 100000 images.
  output_flag="--push --provenance=false"
  # Remote BuildKit pods are ephemeral with pod-private caches, so share a cache
  # via a per-image (hence per-arch) tag in the same registry. mode=max caches
  # intermediate stages; image-manifest/oci-mediatypes keep it ECR-compatible.
  if [[ -n "${DOCKER_IMAGE:-}" ]]; then
    cache_ref="${DOCKER_IMAGE%:*}:${image}-buildcache"
    cache_flag="--cache-from type=registry,ref=${cache_ref}"
    cache_flag="${cache_flag} --cache-to type=registry,ref=${cache_ref},mode=max,image-manifest=true,oci-mediatypes=true"
  fi
fi

# The image's build arguments, as `--build-arg KEY=VALUE` pairs
build_args=(
  --build-arg "BUILD_ENVIRONMENT=${image}"
  --build-arg "LLVMDEV=${LLVMDEV:-}"
  --build-arg "UBUNTU_VERSION=${UBUNTU_VERSION}"
  --build-arg "DEVTOOLSET_VERSION=${DEVTOOLSET_VERSION}"
  --build-arg "GLIBC_VERSION=${GLIBC_VERSION}"
  --build-arg "CLANG_VERSION=${CLANG_VERSION}"
  --build-arg "ANACONDA_PYTHON_VERSION=${ANACONDA_PYTHON_VERSION}"
  --build-arg "PYTHON_FREETHREADED=${PYTHON_FREETHREADED}"
  --build-arg "PYTHON_VERSION=${PYTHON_VERSION}"
  --build-arg "GCC_VERSION=${GCC_VERSION}"
  --build-arg "CUDA_VERSION=${CUDA_VERSION}"
  --build-arg "KATEX=${KATEX:-}"
  --build-arg "ROCM_VERSION=${ROCM_VERSION:-}"
  --build-arg "THEROCK_INDEX_URL=${THEROCK_INDEX_URL:-}"
  --build-arg "USE_MSLK=${USE_MSLK:-}"
  --build-arg "IMAGE_NAME=${IMAGE_NAME}"
  --build-arg "TRITON=${TRITON}"
  --build-arg "MORI=${MORI:-}"
  --build-arg "TRITON_CPU=${TRITON_CPU}"
  --build-arg "ONNX=${ONNX}"
  --build-arg "TVM=${TVM}"
  --build-arg "DOCS=${DOCS}"
  --build-arg "INDUCTOR_BENCHMARKS=${INDUCTOR_BENCHMARKS}"
  --build-arg "EXECUTORCH=${EXECUTORCH}"
  --build-arg "HALIDE=${HALIDE}"
  --build-arg "PALLAS=${PALLAS}"
  --build-arg "TPU=${TPU}"
  --build-arg "TSAN=${TSAN}"
  --build-arg "XPU_VERSION=${XPU_VERSION}"
  --build-arg "XPU_DRIVER_TYPE=${XPU_DRIVER_TYPE}"
  --build-arg "OMIX_VERSION=${OMIX_VERSION}"
  --build-arg "ACL=${ACL:-}"
  --build-arg "OPENBLAS=${OPENBLAS:-}"
  --build-arg "SKIP_SCCACHE_INSTALL=${SKIP_SCCACHE_INSTALL:-}"
  --build-arg "INSTALL_MINGW=${INSTALL_MINGW:-}"
  --build-arg "CUPTI_PYTHON=${CUPTI_PYTHON:-}"
  --build-arg "CUDA_COMPAT=${CUDA_COMPAT:-}"
  --build-arg "PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL:-}"
  --build-arg "PIP_PREFER_BINARY=${PIP_PREFER_BINARY:-}"
)
dockerfile="$(dirname "${DOCKERFILE}")/Dockerfile"

# Plan-only mode: write what to build instead of building it. The trusted
# docker-publish workflow runs this, with no network or credentials, on a
# commit it may not trust, then builds the image itself from the plan.
if [[ -n "${BUILD_PLAN_FILE:-}" ]]; then
  {
    echo "dockerfile=${dockerfile}"
    echo "platform=${platform_flag#--platform }"
    for ((i = 1; i < ${#build_args[@]}; i += 2)); do
      echo "build-arg=${build_args[i]}"
    done
  } > "${BUILD_PLAN_FILE}"
  exit 0
fi

# Build image
build_image() {
  docker buildx build \
       ${progress_flag} \
       ${platform_flag:-} \
       ${cache_flag} \
       "${build_args[@]}" \
       -f "${dockerfile}" \
       ${output_flag} \
       "$@" \
       .
}

if [[ -z "${REMOTE_BUILDKIT:-}" ]]; then
  build_image "$@"
else
  # The autoscaled pool may be cold / at capacity at start, where buildx's ~20s
  # connect (gRPC default) fails before scale-up. Retry connection failures (not
  # build errors) for ~2h so a capacity-limited build waits for a free pod instead
  # of hard-failing — still within the 240m job timeout.
  attempts="${REMOTE_BUILDKIT_CONNECT_ATTEMPTS:-360}"
  delay="${REMOTE_BUILDKIT_CONNECT_DELAY:-15}"
  for attempt in $(seq 1 "${attempts}"); do
    build_log="$(mktemp)"
    set +e
    build_image "$@" 2>&1 | tee "${build_log}"
    rc="${PIPESTATUS[0]}"
    set -e
    if [[ "${rc}" -eq 0 ]]; then
      rm -f "${build_log}"
      break
    fi
    if [[ "${attempt}" -lt "${attempts}" ]] && grep -qiE \
      "waiting for connection|context deadline exceeded|server preface|failed to (dial|list workers)|connection (refused|reset)|no such host|transport: Error|i/o timeout|use of closed network connection|EOF" \
      "${build_log}"; then
      echo "Remote BuildKit not ready yet (attempt ${attempt}/${attempts}); retrying in ${delay}s..." >&2
      rm -f "${build_log}"
      sleep "${delay}"
      continue
    fi
    rm -f "${build_log}"
    exit "${rc}"
  done
fi

# NVIDIA dockers for RC releases use tag names like `11.0-cudnn9-devel-ubuntu18.04-rc`,
# for this case we will set UBUNTU_VERSION to `18.04-rc` so that the Dockerfile could
# find the correct image. As a result, here we have to replace the
#   "$UBUNTU_VERSION" == "18.04-rc"
# with
#   "$UBUNTU_VERSION" == "18.04"
UBUNTU_VERSION=$(echo ${UBUNTU_VERSION} | sed 's/-rc$//')

function drun() {
  docker run --rm "$tmp_tag" "$@"
}

# Post-build sanity checks run the freshly built image locally via `drun`.
# Skip them when we built on a remote buildkit and pushed straight to the
# registry, since the image is not present in any local daemon.
if [[ -n "${REMOTE_BUILDKIT:-}" ]]; then
  echo "REMOTE_BUILDKIT set: skipping local image sanity checks (image was pushed, not loaded)."
  exit 0
fi

if [[ "$OS" == "ubuntu" ]]; then

  if !(drun lsb_release -a 2>&1 | grep -qF Ubuntu); then
    echo "OS=ubuntu, but:"
    drun lsb_release -a
    exit 1
  fi
  if !(drun lsb_release -a 2>&1 | grep -qF "$UBUNTU_VERSION"); then
    echo "UBUNTU_VERSION=$UBUNTU_VERSION, but:"
    drun lsb_release -a
    exit 1
  fi
fi

if [ -n "$ANACONDA_PYTHON_VERSION" ]; then
  if !(drun python --version 2>&1 | grep -qF "Python $ANACONDA_PYTHON_VERSION"); then
    echo "ANACONDA_PYTHON_VERSION=$ANACONDA_PYTHON_VERSION, but:"
    drun python --version
    exit 1
  fi
fi

if [ -n "$GCC_VERSION" ]; then
  if [[ "$image" == *riscv*cross* ]]; then
    # Check RISC-V cross-compilation toolchain version
    if !(drun riscv64-linux-gnu-gcc-${GCC_VERSION} --version 2>&1 | grep -q " $GCC_VERSION\\W"); then
      echo "RISC-V GCC_VERSION=$GCC_VERSION, but:"
      drun riscv64-linux-gnu-gcc-${GCC_VERSION} --version
      exit 1
    fi
  elif !(drun gcc --version 2>&1 | grep -q " $GCC_VERSION\\W"); then
    echo "GCC_VERSION=$GCC_VERSION, but:"
    drun gcc --version
    exit 1
  fi
fi

if [ -n "$CLANG_VERSION" ]; then
  if !(drun clang --version 2>&1 | grep -qF "clang version $CLANG_VERSION"); then
    echo "CLANG_VERSION=$CLANG_VERSION, but:"
    drun clang --version
    exit 1
  fi
fi

if [ -n "$KATEX" ]; then
  if !(drun katex --version); then
    echo "KATEX=$KATEX, but:"
    drun katex --version
    exit 1
  fi
fi

HAS_TRITON=$(drun python -c "import triton" > /dev/null 2>&1 && echo "yes" || echo "no")
if [[ -n "$TRITON" || -n "$TRITON_CPU" ]]; then
  if [ "$HAS_TRITON" = "no" ]; then
    echo "expecting triton to be installed, but it is not"
    exit 1
  fi
elif [ "$HAS_TRITON" = "yes" ]; then
  echo "expecting triton to not be installed, but it is"
  exit 1
fi
