#!/bin/bash

# Common util **functions** that can be sourced in other scripts.

# note: printf is used instead of echo to avoid backslash
# processing and to properly handle values that begin with a '-'.

log() { printf '%s\n' "$*"; }
error() { log "ERROR: $*" >&2; }
fatal() { error "$@"; exit 1; }

retry () {
    "$@" || (sleep 10 && "$@") || (sleep 20 && "$@") || (sleep 40 && "$@")
}

# compositional trap taken from https://stackoverflow.com/a/7287873/23845
# appends a command to a trap
#
# - 1st arg:  code to add
# - remaining args:  names of traps to modify
#
trap_add() {
    trap_add_cmd=$1; shift || fatal "${FUNCNAME[0]} usage error"
    for trap_add_name in "$@"; do
        trap -- "$(
            # helper fn to get existing trap command from output
            # of trap -p
            extract_trap_cmd() { printf '%s\n' "$3"; }
            # print existing trap command with newline
            eval "extract_trap_cmd $(trap -p "${trap_add_name}")"
            # print the new trap command
            printf '%s\n' "${trap_add_cmd}"
        )" "${trap_add_name}" \
            || fatal "unable to add to trap ${trap_add_name}"
    done
}
# set the trace attribute for the above function.  this is
# required to modify DEBUG or RETURN traps because functions don't
# inherit them unless the trace attribute is set
declare -f -t trap_add

function assert_git_not_dirty() {
    # TODO: we should add an option to `build_amd.py` that reverts the repo to
    #       an unmodified state.
    if [[ "$BUILD_ENVIRONMENT" != *rocm* ]] && [[ "$BUILD_ENVIRONMENT" != *xpu* ]] ; then
        git_status=$(git status --porcelain | grep -v '?? third_party' || true)
        if [[ $git_status ]]; then
            echo "Build left local git repository checkout dirty"
            echo "git status --porcelain:"
            echo "${git_status}"
            exit 1
        fi
    fi
}

function pip_install_whl() {
  # This is used to install PyTorch and other build artifacts wheel locally
  # without using any network connection

  # Convert the input arguments into an array
  local args=("$@")

  # Check if the first argument contains multiple paths separated by spaces
  if [[ "${args[0]}" == *" "* ]]; then
    # Split the string by spaces into an array
    IFS=' ' read -r -a paths <<< "${args[0]}"
    # Loop through each path and install individually
    for path in "${paths[@]}"; do
      echo "Installing $path"
      python3 -mpip install --no-index --no-deps "$path"
    done
  else
    # Loop through each argument and install individually
    for path in "${args[@]}"; do
      echo "Installing $path"
      python3 -mpip install --no-index --no-deps "$path"
    done
  fi
}

function pip_build_and_install() {
  local build_target=$1
  local wheel_dir=$2

  local found_whl=0
  for file in "${wheel_dir}"/*.whl
  do
    if [[ -f "${file}" ]]; then
      found_whl=1
      break
    fi
  done

  # Build the wheel if it doesn't exist
  if [ "${found_whl}" == "0" ]; then
    python3 -m pip wheel \
      --no-build-isolation \
      --no-deps \
      -w "${wheel_dir}" \
      "${build_target}"
  fi

  for file in "${wheel_dir}"/*.whl
  do
    pip_install_whl "${file}"
  done
}

function pip_install() {
  # retry 3 times
  pip_install_pkg="python3 -m pip install --progress-bar off"
  ${pip_install_pkg} "$@" || \
    ${pip_install_pkg} "$@" || \
    ${pip_install_pkg} "$@"
}

function pip_uninstall() {
  # uninstall 2 times
  pip3 uninstall -y "$@" || pip3 uninstall -y "$@"
}

# Create a venv at $1 layered on top of the CI image's Python environment, so
# anything the image already has satisfies requirements instead of being
# re-resolved from the index at test time, while packages installed into the
# venv shadow the image's. `venv --system-site-packages` doesn't do this: the
# image Python is itself a venv, and that flag exposes the base interpreter.
# The venv gets no pip or setuptools of its own, so the image's are used. Its
# `pip`, `pip3` and `pip3.<minor>` run `python -m pip` with the venv's
# interpreter, so they install into the venv; without them, `pip` would be the
# image's script and install into the image.
function create_venv_over_image() {
  local venv_dir=$1
  local add_image_sites
  add_image_sites=$(python -c 'import sysconfig; print("; ".join(f"site.addsitedir({p!r})" for p in dict.fromkeys(sysconfig.get_path(k) for k in ("purelib", "platlib"))))')
  python -m venv --without-pip "${venv_dir}"
  local venv_python
  venv_python="$(cd "${venv_dir}" && pwd)/bin/python"
  echo "import site; ${add_image_sites}" > "$("${venv_python}" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/_ci_image.pth"
  for name in pip pip3 "pip3.$("${venv_python}" -c 'import sys; print(sys.version_info.minor)')"; do
    printf '#!/bin/sh\nexec "%s" -m pip "$@"\n' "${venv_python}" > "${venv_dir}/bin/${name}"
    chmod +x "${venv_dir}/bin/${name}"
  done
}

# Fail unless `import torch` in the active venv finds the venv's own torch rather
# than the image's, which create_venv_over_image leaves visible behind it.
function assert_venv_torch() {
  (cd / && python -c 'import os, sys, torch; real = os.path.realpath; sys.exit(0 if real(torch.__file__).startswith(real(os.environ["VIRTUAL_ENV"]) + os.sep) else f"torch {torch.__version__} imported from {torch.__file__}, not from the venv")')
}

function get_pkg_versions() {
  python3 -c "
import importlib.metadata as metadata
import sys

for pkg in sys.argv[1:]:
    try:
        print(f'{pkg}=={metadata.version(pkg)}')
    except metadata.PackageNotFoundError:
        print(f'{pkg}==NOT_INSTALLED')
" "$@"
}

function get_exit_code() {
  set +e
  "$@"
  retcode=$?
  set -e
  return $retcode
}

function install_monkeytype {
  # Install MonkeyType
  pip_install MonkeyType
}


function get_pinned_commit() {
  cat .github/ci_commit_pins/"${1}".txt
}

function detect_cuda_arch() {
  if [[ "${BUILD_ENVIRONMENT}" == *cuda* ]]; then
    if command -v nvidia-smi; then
      TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv | tail -n 1)
    elif [[ "${TEST_CONFIG}" == *nogpu* ]]; then
      # There won't be nvidia-smi in nogpu tests, so just set TORCH_CUDA_ARCH_LIST to the default
      # minimum supported value here
      TORCH_CUDA_ARCH_LIST=8.0
    fi
    export TORCH_CUDA_ARCH_LIST
  fi
}

function install_torchaudio() {
  local commit
  commit=$(get_pinned_commit audio)
  retry pip_build_and_install "git+https://github.com/pytorch/audio.git@${commit}" dist/audio
}

function install_torchtext() {
  local data_commit
  local text_commit
  data_commit=$(get_pinned_commit data)
  text_commit=$(get_pinned_commit text)
  retry pip_build_and_install "git+https://github.com/pytorch/data.git@${data_commit}" dist/data
  retry pip_build_and_install "git+https://github.com/pytorch/text.git@${text_commit}" dist/text
}

function install_torchvision() {
  local orig_preload
  local commit
  commit=$(get_pinned_commit vision)
  orig_preload=${LD_PRELOAD}
  if [ -n "${LD_PRELOAD}" ]; then
    # Silence dlerror to work-around glibc ASAN bug, see https://sourceware.org/bugzilla/show_bug.cgi?id=27653#c9
    echo 'char* dlerror(void) { return "";}'|gcc -fpic -shared -o "${HOME}/dlerror.so" -x c -
    LD_PRELOAD=${orig_preload}:${HOME}/dlerror.so
  fi

  if [[ "${BUILD_ENVIRONMENT}" == *cuda* ]]; then
    # Not sure if both are needed, but why not
    export FORCE_CUDA=1
    export WITH_CUDA=1
  elif [[ "${BUILD_ENVIRONMENT}" == *rocm* ]]; then
    # Build jobs run on headless CPU runners, so torch.cuda.is_available() is
    # false even with a ROCm PyTorch wheel. Without FORCE_CUDA, torchvision
    # picks CppExtension while hipify still emits *_hip.cpp beside the
    # originals, and both vision.cpp and vision_hip.cpp define
    # vision::cuda_version() -> link failure. FORCE_CUDA selects
    # CUDAExtension, which deduplicates hip sources. See pytorch/vision#9298.
    export FORCE_CUDA=1
    local target_arch
    target_arch=$(rocm_target_arch)
    if [[ -n "${target_arch}" ]]; then
      export PYTORCH_ROCM_ARCH="${target_arch}"
    fi
  fi
  retry pip_build_and_install "git+https://github.com/pytorch/vision.git@${commit}" dist/vision

  if [ -n "${LD_PRELOAD}" ]; then
    LD_PRELOAD=${orig_preload}
  fi
}

# Each ROCm CI build environment runs its tests on a single GPU family, so
# companion wheels only need that one gfx target rather than the multi-arch
# PYTORCH_ROCM_ARCH baked into the image. Prints nothing when the build
# environment does not identify a target, in which case callers must keep the
# image default -- a wheel missing the arch under test fails at kernel launch,
# not at build time.
function rocm_target_arch() {
  case "${BUILD_ENVIRONMENT}" in
    *mi200*|*mi210*) echo "gfx90a" ;;
    *mi300*) echo "gfx942" ;;
    *mi35*) echo "gfx950" ;;  # whole MI350 series, MI350X and MI355X alike
    *navi31*) echo "gfx1100" ;;
    *) echo "" ;;
  esac
}

function install_fbgemm() {
  local build_variant=$1

  local fbgemm_commit
  # fbgemm pin is the v1.5.0-rc3 tag commit
  fbgemm_commit=$(get_pinned_commit fbgemm)
  if [[ "$BUILD_ENVIRONMENT" == *rocm* ]] ; then
    fbgemm_commit=$(get_pinned_commit fbgemm_rocm)
  fi

  # Check if the wheel has been already been built
  local wheel_dir=dist/fbgemm_gpu
  local found_whl=0
  for file in "${wheel_dir}"/*.whl
  do
    if [[ -f "${file}" ]]; then
      found_whl=1
      break
    fi
  done

  pip_install tabulate==0.9.0 tensordict==0.10.0  # needed for newer fbgemm
  pip_install patchelf  # needed for rocm fbgemm

  # Build the wheel if it doesn't exist
  if [ "${found_whl}" == "0" ]; then
    git clone --recursive https://github.com/pytorch/fbgemm
    pushd fbgemm/fbgemm_gpu
    git checkout "${fbgemm_commit}" --recurse-submodules
    # FIXME: Remove this worakaround after FBGEMM build is fixed
    # fbgemm emits six empty PT2 wrapper TUs for deprecated optimizers
    # (has_cpu_support=False, has_gpu_support=False). Under CI's S3-backed sccache
    # (classic/preprocessor-off mode, whose key ignores both the input path and -o)
    # these collapse to one cached object that is copied to the other outputs, so every
    # copy carries the same __hip_cuid symbol and the HIP link fails with
    # "multiple definition of __hip_cuid_...". Force every compile in this build to
    # recache so each identical source is compiled independently; clang folds -o into
    # the CUID hash, giving each object a distinct __hip_cuid. Inline (not exported) and
    # scoped to the ROCm build so it does not affect the PyTorch build (already built).
    if [[ "${build_variant}" == "rocm" ]]; then
      # Build for just the arch this job tests on instead of the image's
      # multi-arch default, to cut build time.
      local target_arch
      target_arch=$(rocm_target_arch)
      if [[ -n "${target_arch}" ]]; then
        SCCACHE_RECACHE=1 PYTORCH_ROCM_ARCH="${target_arch}" python setup.py bdist_wheel --build-target=default --build-variant="${build_variant}"
      else
        SCCACHE_RECACHE=1 python setup.py bdist_wheel --build-target=default --build-variant="${build_variant}"
      fi
    else
      python setup.py bdist_wheel --build-target=default --build-variant="${build_variant}"
    fi
    popd

    # Save the wheel before cleaning up
    mkdir -p dist/fbgemm_gpu
    cp fbgemm/fbgemm_gpu/dist/*.whl dist/fbgemm_gpu
  fi

  # Install fbgemm wheel
  for file in "${wheel_dir}"/*.whl
  do
    pip_install_whl "${file}"
  done

  # Clean up
  rm -rf fbgemm
}

function install_torchrec_and_fbgemm() {
  local torchrec_commit
  # torchrec pin is the release/v1.4.0 branch head (untagged)
  torchrec_commit=$(get_pinned_commit torchrec)

  pip_uninstall torchrec-nightly
  pip_uninstall fbgemm-gpu-nightly
  pip_install setuptools-git-versioning scikit-build pyre-extensions

  if [[ "$BUILD_ENVIRONMENT" == *rocm* ]] ; then
    # install torchrec first because it installs fbgemm nightly on top of rocm fbgemm
    pip_build_and_install "git+https://github.com/pytorch/torchrec.git@${torchrec_commit}" dist/torchrec
    pip_uninstall fbgemm-gpu-nightly

    # Find rocm_version.h header file for ROCm version extract
    rocm_version_h="${ROCM_HOME}/include/rocm-core/rocm_version.h"
    if [ ! -f "$rocm_version_h" ]; then
        rocm_version_h="${ROCM_HOME}/include/rocm_version.h"
    fi

    # Error out if rocm_version.h not found
    if [ ! -f "$rocm_version_h" ]; then
        echo "Error: rocm_version.h not found in expected locations." >&2
        exit 1
    fi

    # Extract major, minor and patch ROCm version numbers
    MAJOR_VERSION=$(grep 'ROCM_VERSION_MAJOR' "$rocm_version_h" | awk '{print $3}')
    MINOR_VERSION=$(grep 'ROCM_VERSION_MINOR' "$rocm_version_h" | awk '{print $3}')
    PATCH_VERSION=$(grep 'ROCM_VERSION_PATCH' "$rocm_version_h" | awk '{print $3}')
    ROCM_INT=$((MAJOR_VERSION * 10000 + MINOR_VERSION * 100 + PATCH_VERSION))
    echo "ROCm version: $ROCM_INT"
    export BUILD_ROCM_VERSION="$MAJOR_VERSION.$MINOR_VERSION"

    install_fbgemm "rocm"
  else
    pip_build_and_install "git+https://github.com/pytorch/torchrec.git@${torchrec_commit}" dist/torchrec
    # Skip fbgemm for CUDA 13 as it's not compatible yet
    if [[ "$BUILD_ENVIRONMENT" != *cuda13* ]]; then
      install_fbgemm "cuda"
    fi
  fi
}

function install_torchao() {
  local commit
  commit=$(get_pinned_commit torchao)
  pip_build_and_install "git+https://github.com/pytorch/ao.git@${commit}" dist/ao
}

function install_spmd_types() {
  local commit
  commit=$(get_pinned_commit spmd_types)
  retry pip_build_and_install "git+https://github.com/meta-pytorch/spmd_types.git@${commit}" dist/spmd_types
}

function install_flash_attn_cute() {
  echo "Installing FlashAttention 4 from PyPI..."
  local flash_attn_package=flash-attn-4==4.0.0b31
  if [[ "${DESIRED_CUDA:-}" == 13.* || "${CUDA_VERSION:-}" == 13.* || "${BUILD_ENVIRONMENT:-}" == *cuda13* ]]; then
    flash_attn_package="flash-attn-4[cu13]==4.0.0b31"
  fi
  # FA4 and QuACK do not pin CuTeDSL, so install the pinned version first.
  install_cutlass_dsl
  pip_install \
    "$flash_attn_package" \
    quack-kernels==0.6.5 \
    apache-tvm-ffi==0.1.12
  echo "FlashAttention 4 installation complete."
}

function install_cutlass_dsl() {
  local cutlass_dsl_package=nvidia-cutlass-dsl==4.8.0
  if [[
    "${DESIRED_CUDA:-}" == cu13* ||
    "${DESIRED_CUDA:-}" == 13.* ||
    "${CUDA_VERSION:-}" == 13.* ||
    "${BUILD_ENVIRONMENT:-}" == *cuda13*
  ]]; then
    cutlass_dsl_package="nvidia-cutlass-dsl[cu13]==4.8.0"
  fi

  echo "Installing NVIDIA CUTLASS DSL from PyPI..."
  # Pin to a version accepted by torch._native's cutedsl version gate
  # (_CUTEDSL_REQUIRED_VERSIONS); apache-tvm-ffi is a required runtime dep of
  # the CuTeDSL op overrides but is not pulled in by nvidia-cutlass-dsl.
  pip_install "$cutlass_dsl_package" apache-tvm-ffi==0.1.12 'cuda-bindings>=13.2,<14'
  echo "NVIDIA CUTLASS DSL installation complete."
}

function install_flydsl() {
  echo "Installing FlyDSL from PyPI..."
  # Require the published platform wheel instead of attempting an unsupported source build.
  pip_install --only-binary=:all: flydsl==0.3.4.1
  echo "FlyDSL installation complete."
}

function install_nvmath() {
  echo "Installing nvmath-python from PyPI..."
  pip_install nvmath-python==0.9.0
  # nvmath-python upgrades numpy to 2.x; realign scipy to a matching build. See #189034.
  pip_install "scipy==1.13.1"
  echo "nvmath-python installation complete."
}

function install_cutlass_operators() {
  # cutlass-operators requires Python >= 3.10
  local py_version
  py_version=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
  if [[ "$(echo -e "3.10\n$py_version" | sort -V | head -n1)" != "3.10" ]]; then
    echo "Skipping CUTLASS Operators install: requires Python >= 3.10, have $py_version"
    return 0
  fi

  echo "Installing CUTLASS Operators from PyPI..."

  # Install CuTeDSL dependency first
  install_cutlass_dsl

  # Skip [torch] extra so pip does not pull PyPI torch over the CI build.
  # Pin 0.2.0: Operator.get_workspace_size returns AllocationRequirement
  # (size_bytes) and CompiledArtifact requires compiled_for.
  pip_install nvidia-cutlass-operators==0.3.0

  echo "CUTLASS Operators installation complete."
}

function print_sccache_stats() {
  echo 'PyTorch Build Statistics'
  if ! which sccache &> /dev/null; then
    if [[ -n "${SCCACHE_BUCKET:-}" ]]; then
      # sccache was configured for this build (SCCACHE_BUCKET is set) but the
      # binary is missing: that's a real misconfiguration, not an optional tool
      # being absent, so fail the build (callers run under `set -e`).
      echo "::error::sccache was expected (SCCACHE_BUCKET is set) but the sccache binary was not found; failing the build."
      return 1
    fi
    # sccache genuinely not in use here: warn (#188060) but don't fail the build.
    echo "::warning::sccache not found, skipping build statistics. If this build was expected to use sccache, check its installation/configuration."
    return
  fi
  sccache --show-stats

  if [[ -n "${OUR_GITHUB_JOB_ID}" ]]; then
    sccache --show-stats --stats-format json | jq .stats \
      > "sccache-stats-${BUILD_ENVIRONMENT}-${OUR_GITHUB_JOB_ID}.json"
  else
    echo "env var OUR_GITHUB_JOB_ID not set, will not write sccache stats to json"
  fi
}
