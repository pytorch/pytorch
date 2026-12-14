#!/usr/bin/env bash
# Build a Windows wheel for every CPython version in DESIRED_PYTHONS on a single
# runner. After the first full build, later iterations reuse build/
# (SKIP_SETUP_CLEAN) so only the Python-specific bits (libtorch_python, _C) are
# rebuilt; libtorch_cpu / libtorch_cuda are Python-ABI-free. Mirrors
# .ci/wheel/linux/build_all.sh. Each Python is built by build.sh on amd64 and
# by build_arm64.sh on arm64 (OS=windows-arm64).
#
# Inputs (env):
#   DESIRED_PYTHONS    Space-separated versions, e.g. "3.11 3.12 3.14 3.14t".
#   PYTORCH_FINAL_PACKAGE_DIR
#                      Parent dir; each Python's wheel lands under
#                      "${PYTORCH_FINAL_PACKAGE_DIR}/${build_name}/".
#   BUILD_NAME_PREFIX  e.g. "wheel-py" -- "${desired//./_}" is appended.
#   BUILD_NAME_SUFFIX  e.g. "-cuda13_2".
# plus the toolchain env build.sh or build_arm64.sh expects from the workflow
# and binary_windows_build.sh.

set -eux -o pipefail

: "${DESIRED_PYTHONS:?DESIRED_PYTHONS must be set (space-separated list)}"
: "${BUILD_NAME_PREFIX:?BUILD_NAME_PREFIX must be set (e.g. wheel-py)}"
: "${BUILD_NAME_SUFFIX:?BUILD_NAME_SUFFIX must be set (e.g. -cpu)}"
: "${PYTORCH_FINAL_PACKAGE_DIR:?PYTORCH_FINAL_PACKAGE_DIR must be set}"

SCRIPTPATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
PARENT_OUT_DIR="${PYTORCH_FINAL_PACKAGE_DIR}"
mkdir -p "${PARENT_OUT_DIR}"

if [[ "${OS:-}" == "windows-arm64" ]]; then
    BUILD_ONE="${SCRIPTPATH}/build_arm64.sh"
else
    BUILD_ONE="${SCRIPTPATH}/build.sh"
fi

# One MKL and libuv for every Python (see build_install_deps.py). A per-venv
# copy changes CMake's global include dirs, so ninja would rebuild everything.
# (amd64 only; arm64's APL and libuv are already in one place, DEPENDENCIES_DIR.)
BUILD_DEPS_PREFIX="$(cygpath -w "${RUNNER_TEMP:-/tmp}/pytorch-build-deps")"
export BUILD_DEPS_PREFIX

# The object files an iteration wrote are the number of sources it compiled
# (MSVC, nvcc and icx all write .obj, on arm64 too). A marker touched before
# the build marks the start; it lives outside build/, which spin clean deletes
# in the first amd64 iteration. ninja's own log is no measure: it has one line per output, and the
# codegen steps rerun their thousands of outputs for every Python.
#
# /usr/bin/find, since the job's PATH puts C:\Windows\System32 first, whose
# find.exe is a text search. A failed count must not fail a finished build, so
# it reads as 0 (no objects, so no check) rather than stopping the script.
BUILD_DIR="$(cd "${SCRIPTPATH}/../../.." && pwd)/build"
ITER_MARKER="$(cygpath -u "${RUNNER_TEMP:-/tmp}")/pytorch-build-iteration-start"
objects_compiled() {
    if [[ -d "${BUILD_DIR}" ]]; then
        { /usr/bin/find "${BUILD_DIR}" -type f -name '*.obj' -newer "${ITER_MARKER}" || true; } | wc -l
    else
        echo 0
    fi
}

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

    touch "${ITER_MARKER}"

    # A child bash per Python, so PATH and the env each build sources do not
    # leak into the next one.
    DESIRED_PYTHON="${desired}" \
    PYTORCH_FINAL_PACKAGE_DIR="${out_dir}" \
        bash "${BUILD_ONE}"

    iter_elapsed=$(( $(date +%s) - iter_start ))
    iter_objects=$(objects_compiled)
    echo "::endgroup::"

    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        if [[ ! -s "${GITHUB_STEP_SUMMARY}" ]]; then
            printf '| Python | Build time | Objects compiled |\n|---|---:|---:|\n' >> "${GITHUB_STEP_SUMMARY}"
        fi
        printf '| %s | %dm %ds | %d |\n' "${desired}" "$((iter_elapsed/60))" "$((iter_elapsed%60))" \
            "${iter_objects}" >> "${GITHUB_STEP_SUMMARY}"
    fi

    # A later Python should only recompile libtorch_python and _C. Fail now if
    # it recompiled most of the tree, rather than after the remaining Pythons
    # each take a full build and the job times out. It must recompile those,
    # though: none at all means CMake turned BUILD_PYTHON off and the wheel
    # has no torch._C.
    if [[ "${iter}" -eq 0 ]]; then
        first_objects="${iter_objects}"
        if [[ "${first_objects}" -eq 0 ]]; then
            echo "::warning::No .obj files found under ${BUILD_DIR} after the first build;" \
                "not checking that later Pythons build incrementally."
        fi
    elif (( first_objects > 0 && iter_objects == 0 )); then
        echo "Python ${desired} compiled no objects: libtorch_python and _C were not" \
            "rebuilt for it (check for 'BUILD_PYTHON : OFF' in its CMake output)." >&2
        exit 1
    elif (( first_objects > 0 && iter_objects * 2 > first_objects )); then
        echo "Python ${desired} compiled ${iter_objects} objects, more than half of the" \
            "first build's ${first_objects}: build/ was not reused incrementally." >&2
        exit 1
    fi

    iter=$((iter + 1))
done
