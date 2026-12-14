#!/usr/bin/env bash
# Per-Python Windows (amd64) wheel build. Mirrors .ci/wheel/linux/build.sh:
# install the requested Python, then chain
# build_env_setup.py -> build_install_deps.py -> build_wheel.py.
#
# Called once per job by .ci/pytorch/binary_windows_build.sh, or once per
# Python by build_all.sh, which builds every Python on one runner. The caller
# sets the toolchain env (CUDA_VERSION, VC_YEAR, USE_SCCACHE, ...) and
# GPU_ARCH_TYPE.
#
# Inputs (env):
#   DESIRED_PYTHON             e.g. "3.13" or "3.13t".
#   PYTORCH_FINAL_PACKAGE_DIR  Where the wheel lands.
#   SKIP_SETUP_CLEAN           Set by build_all.sh after the first Python, to
#                              keep build/ and the downloaded tools.

set -eux -o pipefail

SCRIPTPATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
PYTORCH_ROOT="${PYTORCH_ROOT:-$(cd "${SCRIPTPATH}/../../.." && pwd)}"

: "${DESIRED_PYTHON:?DESIRED_PYTHON must be set}"
: "${PYTORCH_FINAL_PACKAGE_DIR:?PYTORCH_FINAL_PACKAGE_DIR must be set}"

# shellcheck source=/dev/null
source "${SCRIPTPATH}/set_desired_python.sh"

ENV_FILE="$(mktemp)"
trap 'rm -f "$ENV_FILE"' EXIT

# Use the interpreter set_desired_python.sh selected, not a bare `python`, so
# the pip deps land in it and the wheel's ABI tag matches DESIRED_PYTHON.
"$DESIRED_PYTHON_EXE" "${SCRIPTPATH}/build_env_setup.py" --env-out "$ENV_FILE"
# shellcheck source=/dev/null
source "$ENV_FILE"

"$DESIRED_PYTHON_EXE" "${SCRIPTPATH}/build_install_deps.py" --env-out "$ENV_FILE"
# shellcheck source=/dev/null
source "$ENV_FILE"

# Keep CMake and Ninja stable across the Pythons built on one runner, as in
# linux/build.sh. Each venv has its own pip cmake/ninja, and scikit-build-core
# prefers the importable ones over PATH, so pin the first Python's binaries.
# Its venv lives until the end of the job.
shared_tools_env="${RUNNER_TEMP:-/tmp}/pytorch-shared-build-tools.env"
if [[ ! -f "${shared_tools_env}" ]]; then
    # end="" so no \r\n reaches the command substitution.
    cmake_exe="$("$DESIRED_PYTHON_EXE" -c 'import cmake, os; print(os.path.join(cmake.CMAKE_BIN_DIR, "cmake.exe"), end="")')"
    ninja_exe="$("$DESIRED_PYTHON_EXE" -c 'import ninja, os; print(os.path.join(ninja.BIN_DIR, "ninja.exe"), end="")')"
    # Forward slashes: scikit-build-core shlex-splits CMAKE_ARGS, which would
    # eat backslashes.
    printf 'SHARED_CMAKE=%q\nSHARED_NINJA=%q\n' \
        "$(cygpath -m "${cmake_exe}")" "$(cygpath -m "${ninja_exe}")" > "${shared_tools_env}"
fi
# shellcheck source=/dev/null
source "${shared_tools_env}"
CMAKE_EXECUTABLE="${SHARED_CMAKE}"
CMAKE_ARGS="${CMAKE_ARGS:-} -DCMAKE_MAKE_PROGRAM=${SHARED_NINJA}"
export CMAKE_EXECUTABLE CMAKE_ARGS

mkdir -p "$PYTORCH_FINAL_PACKAGE_DIR"
cd "$PYTORCH_ROOT"
"$DESIRED_PYTHON_EXE" "${SCRIPTPATH}/build_wheel.py" "$PYTORCH_FINAL_PACKAGE_DIR"
