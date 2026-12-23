#!/usr/bin/env bash
# Build a macOS arm64 wheel for every CPython version in DESIRED_PYTHONS on
# a single runner. After the first full build, subsequent iterations only
# recompile libtorch_python + _C for the new Python ABI (libtorch_cpu is
# ABI-free and reused) via the cross-Python cache invalidation in
# tools/setup_helpers/cmake.py -- driven by SKIP_SETUP_CLEAN below.
#
# Per-Python orchestration (env setup, deps, build, delocate) lives in
# .ci/wheel/mac/build.sh; this script only selects the interpreter, resolves the
# package version, and loops. Mirrors .ci/wheel/linux/build_all.sh.
#
# Inputs (env):
#   PYTORCH_ROOT     Path to the PyTorch checkout.
#   DESIRED_PYTHONS  Space-separated versions, e.g. "3.10 3.11 3.12 3.13 3.14".
#   RUNNER_TEMP      Work dir (defaults to /tmp).
#   BINARY_ENV_FILE  Rewritten per iteration by binary_populate_env.sh;
#                    defaults to "${RUNNER_TEMP}/env".

set -eux -o pipefail

: "${PYTORCH_ROOT:?PYTORCH_ROOT must be set}"
: "${DESIRED_PYTHONS:?DESIRED_PYTHONS must be set (space-separated list)}"
: "${RUNNER_TEMP:=/tmp}"
export BINARY_ENV_FILE="${BINARY_ENV_FILE:-${RUNNER_TEMP}/env}"

SCRIPTPATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"

# binary_populate_env.sh appends the triton requirement to
# PYTORCH_EXTRA_INSTALL_REQUIREMENTS, and this loop sources what it writes into
# this shell, so each iteration starts from the workflow's value. Otherwise the
# Nth Python's wheel declares triton N times.
base_extra_install_requirements="${PYTORCH_EXTRA_INSTALL_REQUIREMENTS:-}"

iter=0
for desired in ${DESIRED_PYTHONS}; do
    # Wrap each iteration in a GHA log group so long logs collapse nicely
    # in the run UI (one click per Python version).
    echo "::group::Build wheel for Python ${desired}"
    iter_start=$(date +%s)

    # The uv pinned in CI (0.11.14) predates the 3.15 releases in its bundled
    # metadata (it only ships up to 3.15.0b1), and a bare `uv python install/find
    # 3.15` would silently resolve to that beta. Point it at a newer metadata
    # snapshot (same schema) that includes 3.15.0 and later, and request the exact
    # release so an already installed beta cannot satisfy it. The snapshot is pinned
    # by commit (uv 0.13.7, 3.15.0 to 3.15.2); bump the commit and the version
    # together, and drop both once the pinned uv is >= 0.13.
    uv_request="${desired}"
    if [[ "${desired}" == 3.15* ]]; then
        export UV_PYTHON_DOWNLOADS_JSON_URL="https://raw.githubusercontent.com/astral-sh/uv/316c827e058c16b71d5c507a20729c2995a7bcce/crates/uv-python-managed/download-metadata.json"  # uv 0.13.7
        uv_request="3.15.2"
        if [[ "${desired}" == *t ]]; then
            uv_request="3.15.2+freethreaded"
        fi
    fi
    uv python install "${uv_request}"
    py_bin="$(uv python find "${uv_request}")"
    py_bin_dir="$(dirname "${py_bin}")"
    export PATH="${py_bin_dir}:${PATH}"

    # Fail loudly if uv resolved a different interpreter than requested, rather
    # than silently building a wheel with the wrong Python ABI tag, or with a
    # pre-release interpreter whose ABI is not frozen.
    found_minor="$("${py_bin}" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
    if [[ "${found_minor}" != "${desired%t}" ]]; then
        echo "ERROR: uv resolved '${desired}' to Python ${found_minor} at ${py_bin}; expected ${desired%t}" >&2
        exit 1
    fi
    found_level="$("${py_bin}" -c 'import sys; print(sys.version_info.releaselevel)')"
    if [[ "${found_level}" != "final" ]]; then
        echo "ERROR: uv resolved '${desired}' to a ${found_level} release of Python at ${py_bin}; expected a final release" >&2
        exit 1
    fi

    build_name="wheel-py${desired//./_}-cpu"
    export DESIRED_PYTHON="${desired}"
    export PYTORCH_FINAL_PACKAGE_DIR="${RUNNER_TEMP}/artifacts/${build_name}"
    mkdir -p "${PYTORCH_FINAL_PACKAGE_DIR}"

    # Resolve PYTORCH_BUILD_VERSION / OVERRIDE_PACKAGE_VERSION (consumed by
    # `python -m build`); rewritten per Python into BINARY_ENV_FILE.
    export PYTORCH_EXTRA_INSTALL_REQUIREMENTS="${base_extra_install_requirements}"
    "${PYTORCH_ROOT}/.ci/pytorch/binary_populate_env.sh"
    # shellcheck disable=SC1090
    source "${BINARY_ENV_FILE}"

    # Preserve build/ across iterations after the first so libtorch_cpu and
    # third-party libs are reused; the Python-specific bits (libtorch_python,
    # _C.so) are invalidated by cmake.py.
    if [[ "${iter}" -gt 0 ]]; then
        export SKIP_SETUP_CLEAN=1
    fi

    bash "${SCRIPTPATH}/build.sh"

    iter_elapsed=$(( $(date +%s) - iter_start ))
    iter=$((iter + 1))
    echo "::endgroup::"

    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        if [[ ! -s "${GITHUB_STEP_SUMMARY}" ]]; then
            printf '| Python | Build time |\n|---|---:|\n' >> "${GITHUB_STEP_SUMMARY}"
        fi
        printf '| %s | %dm %ds |\n' "${desired}" "$((iter_elapsed/60))" "$((iter_elapsed%60))" \
            >> "${GITHUB_STEP_SUMMARY}"
    fi
done
