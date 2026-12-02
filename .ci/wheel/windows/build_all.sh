#!/usr/bin/env bash
# Build a Windows (amd64) wheel for every CPython version in DESIRED_PYTHONS on
# a single runner. After the first full build, later iterations reuse build/
# (SKIP_SETUP_CLEAN) so only the Python-specific bits (libtorch_python, _C) are
# rebuilt; libtorch_cpu / libtorch_cuda are Python-ABI-free. Mirrors
# .ci/wheel/linux/build_all.sh.
#
# Inputs (env):
#   DESIRED_PYTHONS    Space-separated versions, e.g. "3.11 3.12 3.14 3.14t".
#   PYTORCH_FINAL_PACKAGE_DIR
#                      Parent dir; each Python's wheel lands under
#                      "${PYTORCH_FINAL_PACKAGE_DIR}/${build_name}/".
#   BUILD_NAME_PREFIX  e.g. "wheel-py" -- "${desired//./_}" is appended.
#   BUILD_NAME_SUFFIX  e.g. "-cuda13_2".
# plus the toolchain env build.sh expects from binary_windows_build.sh.

set -eux -o pipefail

: "${DESIRED_PYTHONS:?DESIRED_PYTHONS must be set (space-separated list)}"
: "${BUILD_NAME_PREFIX:?BUILD_NAME_PREFIX must be set (e.g. wheel-py)}"
: "${BUILD_NAME_SUFFIX:?BUILD_NAME_SUFFIX must be set (e.g. -cpu)}"
: "${PYTORCH_FINAL_PACKAGE_DIR:?PYTORCH_FINAL_PACKAGE_DIR must be set}"

SCRIPTPATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
PARENT_OUT_DIR="${PYTORCH_FINAL_PACKAGE_DIR}"
mkdir -p "${PARENT_OUT_DIR}"

iter=0
for desired in ${DESIRED_PYTHONS}; do
    echo "::group::Build wheel for Python ${desired}"
    iter_start=$(date +%s)

    build_name="${BUILD_NAME_PREFIX}${desired//./_}${BUILD_NAME_SUFFIX}"
    out_dir="${PARENT_OUT_DIR}/${build_name}"
    mkdir -p "${out_dir}"

    # Preserve build/ across iterations after the first so libtorch_cpu,
    # libtorch_cuda and third-party libs are reused.
    if [[ "${iter}" -gt 0 ]]; then
        export SKIP_SETUP_CLEAN=1
    fi

    # A child bash per Python, so PATH and the env each build sources do not
    # leak into the next one.
    DESIRED_PYTHON="${desired}" \
    PYTORCH_FINAL_PACKAGE_DIR="${out_dir}" \
        bash "${SCRIPTPATH}/build.sh"

    iter_elapsed=$(( $(date +%s) - iter_start ))
    echo "::endgroup::"

    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        if [[ ! -s "${GITHUB_STEP_SUMMARY}" ]]; then
            printf '| Python | Build time |\n|---|---:|\n' >> "${GITHUB_STEP_SUMMARY}"
        fi
        printf '| %s | %dm %ds |\n' "${desired}" "$((iter_elapsed/60))" "$((iter_elapsed%60))" \
            >> "${GITHUB_STEP_SUMMARY}"
    fi

    iter=$((iter + 1))
done
