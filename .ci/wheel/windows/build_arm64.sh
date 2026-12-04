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
# build_pytorch.bat makes its venv from this interpreter.
DESIRED_PYTHON_EXE="$(cygpath -w "${DESIRED_PYTHON_EXE}")"
export DESIRED_PYTHON_EXE

mkdir -p "${PYTORCH_FINAL_PACKAGE_DIR}"
cd "${PYTORCH_ROOT}/.ci/pytorch"
./windows/arm64/build_pytorch.bat
