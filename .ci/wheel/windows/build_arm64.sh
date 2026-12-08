#!/usr/bin/env bash
# Per-Python Windows ARM64 wheel build, called once per Python by build_all.sh:
# install the requested Python, then run the ARM64 build script with it.
#
# The workflow has already bootstrapped what every Python shares (APL, Rust,
# sccache, libuv) and set DEPENDENCIES_DIR, ENABLE_APL and friends.
#
# Inputs (env):
#   DESIRED_PYTHON             e.g. "3.13" or "3.13t".
#   PYTORCH_FINAL_PACKAGE_DIR  Where the wheel lands.

set -eux -o pipefail

SCRIPTPATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
PYTORCH_ROOT="${PYTORCH_ROOT:-$(cd "${SCRIPTPATH}/../../.." && pwd)}"

: "${DESIRED_PYTHON:?DESIRED_PYTHON must be set}"
: "${PYTORCH_FINAL_PACKAGE_DIR:?PYTORCH_FINAL_PACKAGE_DIR must be set}"

export PYTHON_ARCH=arm64
# shellcheck source=/dev/null
source "${SCRIPTPATH}/set_desired_python.sh"
# build_pytorch.bat makes its venv from this interpreter, at a path per Python.
# With one path for all of them CMake keeps the first Python's FindPython
# results, finds no Development.Module or NumPy, and turns BUILD_PYTHON off.
DESIRED_PYTHON_EXE="$(cygpath -w "${DESIRED_PYTHON_EXE}")"
VENV_DIR="$(cygpath -w "${PYTORCH_ROOT}/.venv-py${DESIRED_PYTHON}")"
export DESIRED_PYTHON_EXE VENV_DIR

# Keep CMake and Ninja stable across the Pythons, as build.sh does on amd64.
# Each venv has its own pip cmake/ninja, and scikit-build-core prefers the
# importable ones over PATH, so pin the first Python's binaries; its venv lives
# until the end of the job.
shared_tools_env="${RUNNER_TEMP:-/tmp}/pytorch-shared-build-tools.env"
if [[ -f "${shared_tools_env}" ]]; then
    # shellcheck source=/dev/null
    source "${shared_tools_env}"
    CMAKE_EXECUTABLE="${SHARED_CMAKE}"
    CMAKE_ARGS="${CMAKE_ARGS:-} -DCMAKE_MAKE_PROGRAM=${SHARED_NINJA}"
    export CMAKE_EXECUTABLE CMAKE_ARGS
fi

mkdir -p "${PYTORCH_FINAL_PACKAGE_DIR}"
cd "${PYTORCH_ROOT}/.ci/pytorch"
./windows/arm64/build_pytorch.bat

if [[ ! -f "${shared_tools_env}" ]]; then
    venv_python="$(cygpath -u "${VENV_DIR}")/Scripts/python.exe"
    # end="" so no \r\n reaches the command substitution.
    cmake_exe="$("${venv_python}" -c 'import cmake, os; print(os.path.join(cmake.CMAKE_BIN_DIR, "cmake.exe"), end="")')"
    ninja_exe="$("${venv_python}" -c 'import ninja, os; print(os.path.join(ninja.BIN_DIR, "ninja.exe"), end="")')"
    # Forward slashes: scikit-build-core shlex-splits CMAKE_ARGS, which would
    # eat backslashes.
    printf 'SHARED_CMAKE=%q\nSHARED_NINJA=%q\n' \
        "$(cygpath -m "${cmake_exe}")" "$(cygpath -m "${ninja_exe}")" > "${shared_tools_env}"
fi
