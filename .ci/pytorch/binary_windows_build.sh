#!/bin/bash
# shellcheck disable=SC1090
set -eux -o pipefail

source "${BINARY_ENV_FILE:-/c/w/env}"
mkdir -p "$PYTORCH_FINAL_PACKAGE_DIR"

if [[ "$OS" != "windows-arm64" ]]; then
    export CUDA_VERSION="${DESIRED_CUDA/cu/}"
    export USE_SCCACHE=1
    export SCCACHE_BUCKET=ossci-compiler-cache
    export SCCACHE_IGNORE_SERVER_IO_ERROR=1
    export VC_YEAR=2022
fi

if [[ "$DESIRED_CUDA" == 'xpu' ]]; then
    export VC_YEAR=2022
    export USE_SCCACHE=0
    export XPU_VERSION=2026.2
fi

echo "Free space on filesystem before build:"
df -h

pushd "$PYTORCH_ROOT/.ci/pytorch/"
export NIGHTLIES_PYTORCH_ROOT="$PYTORCH_ROOT"

if [[ "$OS" == "windows-arm64" ]]; then
    if [[ "$PACKAGE_TYPE" == 'libtorch' ]]; then
        ./windows/arm64/build_libtorch.bat
    elif [[ "$PACKAGE_TYPE" == 'wheel' && -n "${DESIRED_PYTHONS:-}" ]]; then
        # Every Python in DESIRED_PYTHONS on this runner, reusing build/.
        bash ../wheel/windows/build_all.sh
    elif [[ "$PACKAGE_TYPE" == 'wheel' ]]; then
        ./windows/arm64/build_pytorch.bat
    fi
else
    # Python pipeline in .ci/wheel/windows: install the requested Python, then
    # chain build_env_setup.py -> build_install_deps.py -> build_wheel.py.
    # Mirrors the Linux split landed in gh-182409.
    case "$DESIRED_CUDA" in
        cpu)  export GPU_ARCH_TYPE=cpu  ;;
        cu*)  export GPU_ARCH_TYPE=cuda ;;
        xpu)  export GPU_ARCH_TYPE=xpu  ;;
        *)    echo "Unsupported DESIRED_CUDA=$DESIRED_CUDA" >&2; exit 1 ;;
    esac

    # Ensure VS2022 BuildTools are present before vcvarsall lookup. The
    # helper bat invokes vs2022_install.ps1 if missing and resolves
    # VS15INSTALLDIR via vswhere.
    cmd /c "windows\\internal\\vc_install_helper.bat"

    if [[ -n "${DESIRED_PYTHONS:-}" ]]; then
        # Every Python in DESIRED_PYTHONS on this runner, reusing build/
        # (mirrors .ci/wheel/linux/build_all.sh).
        bash ../wheel/windows/build_all.sh
    else
        bash ../wheel/windows/build.sh
    fi
fi

echo "Free space on filesystem after build:"
df -h
