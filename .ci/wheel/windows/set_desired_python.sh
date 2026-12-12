#!/usr/bin/env bash
#
# Install the Python.org Python requested by $DESIRED_PYTHON and expose
# it on PATH for the x64 wheel pipeline (in a per-Python venv) and ARM64
# build/test batch scripts.
#
# Windows analog of `.ci/wheel/linux/set_desired_python.sh`. The Linux variant
# just prepends a manylinux-image-shipped /opt/python/cpXY/bin to PATH; the
# Windows AMI doesn't bake Pythons in, so we run the installer.
#
# Source this file (don't exec it) so the PATH export reaches the caller.
# PYTHON_ARCH defaults to amd64. For arm64, DEPENDENCIES_DIR supplies the
# installation root; GitHub Actions receives native paths for later cmd steps.
#
# This was originally a thin wrapper around `internal/install_python.bat`,
# but invoking that bat via `cmd /c` from bash was unreliable on the
# MSYS/Git-Bash + Windows runner combo: cmd received the command line with
# embedded double quotes (around the Windows-style cd /d path) and
# silently swallowed it. We now inline the installer's logic so the
# bash -> cmd boundary is removed and the python.org .exe installer
# runs directly under bash.
#
# build_all.sh builds several Pythons on one runner, so each minor gets its own
# install dir; on amd64 each DESIRED_PYTHON also gets its own venv here, like
# the macOS build (arm64's build_pytorch.bat makes its own venv). The installer
# registers the install (machine-wide on amd64, per user on arm64), and
# re-running the same version's installer only modifies the registered install
# instead of adding a second one. So 3.14 and 3.14t come from one install,
# which always includes the free-threaded interpreter (3.13+). On Windows both
# interpreters share the install's Lib/site-packages, so a cp314 numpy
# installed for 3.14 would satisfy, and break, the 3.14t build without the
# per-Python venv.

set -e

if [[ -z "$DESIRED_PYTHON" ]]; then
    echo "DESIRED_PYTHON must be set" >&2
    exit 1
fi

# This script now lives in .ci/wheel/windows, but the Windows CD workspace
# (Python install, downloads) stays under .ci/pytorch/windows.
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIN_CI_DIR="$(cd "$_HERE/../../pytorch/windows" && pwd)"
PYTHON_ARCH="${PYTHON_ARCH:-amd64}"
case "$PYTHON_ARCH" in
    amd64|arm64) ;;
    *)
        echo "Unsupported PYTHON_ARCH=$PYTHON_ARCH; expected amd64 or arm64" >&2
        exit 1
        ;;
esac

# DESIRED_PYTHON is e.g. "3.13" or, for free-threaded builds, "3.13t".
# Strip the trailing "t" to get the base version and add the freethreaded
# installer option so a single branch covers every t-variant; the legacy
# internal/install_python.bat special-cased only 3.14t.
PYTHON_BASE="${DESIRED_PYTHON%t}"
if [[ "$DESIRED_PYTHON" == *t ]]; then
    echo "Python version is set to ${DESIRED_PYTHON} (free-threaded)"
    ADDITIONAL_OPTIONS="Include_freethreaded=1"
    PYTHON_EXE_NAME="python${PYTHON_BASE}t.exe"
    EXPECT_GIL_DISABLED=1
else
    echo "Python version is set to ${DESIRED_PYTHON}"
    ADDITIONAL_OPTIONS=""
    PYTHON_EXE_NAME="python.exe"
    EXPECT_GIL_DISABLED=0
fi
# One install per minor serves both the regular and the free-threaded Python,
# so include the latter whenever the minor has one.
if [[ "$PYTHON_BASE" != 3.11 && "$PYTHON_BASE" != 3.12 ]]; then
    ADDITIONAL_OPTIONS="Include_freethreaded=1"
fi
# Explicit per-minor patch pin. The old ".0" pin (gh-151035) froze every
# minor on its oldest, CVE-laden release. Security-only minors (3.11-3.12)
# are pinned to their last release that shipped a Windows installer; later
# patches are source-only and 404. Bugfix minors (3.13+) point at the
# current newest installer and should be bumped here deliberately. This table
# serves both generated Windows binary workflows and win-arm64-build-test.yml.
case "$PYTHON_BASE" in
    3.11) PYTHON_FULL="3.11.9" ;;
    3.12) PYTHON_FULL="3.12.10" ;;
    3.13) PYTHON_FULL="3.13.14" ;;
    3.14) PYTHON_FULL="3.14.6" ;;
    3.15) PYTHON_FULL="3.15.2" ;;
    *)
        echo "No patch pin for Python ${PYTHON_BASE}; add one to set_desired_python.sh" >&2
        exit 1
        ;;
esac
echo "Resolved ${DESIRED_PYTHON} to ${PYTHON_FULL}"
# python.org keeps prerelease installers (aN/bN/rcN) under the final release
# directory, e.g. /ftp/python/3.16.0/python-3.16.0rc1-amd64.exe, so strip any
# prerelease suffix to get the download directory. Released versions such as
# 3.14.6 are unchanged.
PYTHON_DL_DIR="${PYTHON_FULL%%[a-z]*}"
# shellcheck disable=SC2034  # consumed below in the install loop
PYTHON_INSTALLER_URL="https://www.python.org/ftp/python/${PYTHON_DL_DIR}/python-${PYTHON_FULL}-${PYTHON_ARCH}.exe"

INSTALLER="$WIN_CI_DIR/python-${PYTHON_ARCH}.exe"
INSTALLER_W="$(cygpath -w "$INSTALLER")"
PYDIR="$WIN_CI_DIR/Python${PYTHON_BASE}"
if [[ "$PYTHON_ARCH" == arm64 ]]; then
    if [[ -z "${DEPENDENCIES_DIR:-}" ]]; then
        echo "DEPENDENCIES_DIR must be set for ARM64 Python installation" >&2
        exit 1
    fi
    PYDIR="$(cygpath -u "$DEPENDENCIES_DIR")/Python${PYTHON_BASE}"
    mkdir -p "$(dirname "$PYDIR")"
fi
PYDIR_W="$(cygpath -w "$PYDIR")"

# Build PowerShell -ArgumentList in array form so each option lands as a
# distinct argument to the installer.
PS_INSTALL_ARGS="'/quiet','InstallAllUsers=1','PrependPath=0','Include_test=0'"
if [[ "$PYTHON_ARCH" == arm64 ]]; then
    PS_INSTALL_ARGS="'/quiet','Include_debug=1','PrependPath=0'"
fi
if [[ -n "$ADDITIONAL_OPTIONS" ]]; then
    PS_INSTALL_ARGS="${PS_INSTALL_ARGS},'${ADDITIONAL_OPTIONS}'"
fi
PS_INSTALL_ARGS="${PS_INSTALL_ARGS},'TargetDir=${PYDIR_W}'"

if [[ -x "$PYDIR/$PYTHON_EXE_NAME" ]]; then
    # An earlier Python of this minor on the same runner (build_all.sh).
    echo "Python ${PYTHON_BASE} is already installed at $PYDIR"
else
    rm -f "$INSTALLER"
    attempts=3
    for ((i = 1; i <= attempts; i++)); do
        # The python.org wrapper .exe returns to its caller while the
        # underlying installer keeps running asynchronously. Direct
        # invocation from bash deadlocks: bash's wait() blocks only for the
        # immediate child, so when the wrapper returns we proceed while the
        # actual install processes are still alive — observed concretely as
        # the wheel-build job hanging in set_desired_python.sh for ~6h and
        # the runner finding two leftover python-amd64.exe processes at
        # cleanup. PowerShell's Start-Process -Wait blocks for the process
        # *and its descendants*, matching what `start /wait` did in the
        # legacy cmd-native chain.
        if curl --retry 3 -fL "$PYTHON_INSTALLER_URL" --output "$INSTALLER" \
            && powershell -NoProfile -NonInteractive -Command \
                "\$p = Start-Process -FilePath '${INSTALLER_W}' -ArgumentList ${PS_INSTALL_ARGS} -Wait -NoNewWindow -PassThru; exit \$p.ExitCode"
        then
            break
        fi
        if [[ $i -eq $attempts ]]; then
            echo "Failed to install Python after $attempts attempts" >&2
            exit 1
        fi
        echo "Python install attempt $i failed, retrying..."
    done
fi

if [[ ! -x "$PYDIR/$PYTHON_EXE_NAME" ]]; then
    echo "Python installer reported success but $PYDIR/$PYTHON_EXE_NAME is missing" >&2
    exit 1
fi

if [[ "$PYTHON_ARCH" == amd64 ]]; then
    # A fresh venv per DESIRED_PYTHON keeps the pip deps of the Pythons built
    # on this runner apart. It must outlive this script: the build runs in it,
    # and build.sh pins the first venv's cmake and ninja for later Pythons.
    VENV_DIR="${RUNNER_TEMP:-$WIN_CI_DIR}/venv-py${DESIRED_PYTHON}"
    "$PYDIR/$PYTHON_EXE_NAME" -m venv --clear "$VENV_DIR"
    VENV_PYTHON="$VENV_DIR/Scripts/python.exe"

    # Fail loudly rather than build a wheel with the wrong ABI tag: the venv's
    # python.exe must be the requested minor, free-threaded only for "t".
    "$VENV_PYTHON" - "$PYTHON_BASE" "$EXPECT_GIL_DISABLED" <<'PY'
import sys
import sysconfig

want_minor, want_gil_disabled = sys.argv[1], sys.argv[2] == "1"
minor = f"{sys.version_info[0]}.{sys.version_info[1]}"
gil_disabled = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
if minor != want_minor or gil_disabled != want_gil_disabled:
    sys.exit(
        f"venv interpreter {sys.executable} is Python {minor} "
        f"(Py_GIL_DISABLED={gil_disabled}); expected {want_minor} "
        f"(Py_GIL_DISABLED={want_gil_disabled})"
    )
PY

    "$VENV_PYTHON" -m pip install --upgrade pip setuptools packaging wheel build

    export VIRTUAL_ENV="$VENV_DIR"
    # `cmake/data/bin` is materialized by the cmake pip install later, but
    # adding it to PATH preemptively is harmless and matches the legacy
    # ordering in setup_build.bat.
    export PATH="$VENV_DIR/Lib/site-packages/cmake/data/bin:$VENV_DIR/Scripts:$PATH"

    # Hand the chosen interpreter to the build wrapper. Downstream build steps
    # must use this exe so the wheel's ABI tag matches DESIRED_PYTHON.
    export DESIRED_PYTHON_EXE="$VENV_PYTHON"
    echo "DESIRED_PYTHON=$DESIRED_PYTHON installed at $PYDIR (venv: $VENV_DIR)"
else
    # `cmake/data/bin` is materialized by the cmake pip install later, but adding
    # it to PATH preemptively is harmless and matches the legacy ordering in
    # setup_build.bat.
    export PATH="$PYDIR/Lib/site-packages/cmake/data/bin:$PYDIR/Scripts:$PYDIR:$PATH"

    # Hand the chosen interpreter to the build wrapper. A free-threaded install
    # ships both python.exe and python3.14t.exe under $PYDIR, so a bare `python`
    # resolves to the regular one and would build a cp314 (not cp314t) wheel that
    # the free-threaded test job rejects. Downstream build steps must use this exe
    # so the wheel's ABI tag matches DESIRED_PYTHON.
    export DESIRED_PYTHON_EXE="$PYDIR/$PYTHON_EXE_NAME"
    # Not for build_all.sh (DESIRED_PYTHONS): each of its Pythons is used only
    # by its own iteration, not by later steps.
    if [[ "$PYTHON_ARCH" == arm64 && -z "${DESIRED_PYTHONS:-}" && -n "${GITHUB_ENV:-}" && -n "${GITHUB_PATH:-}" ]]; then
        printf 'DESIRED_PYTHON_EXE=%s\n' "$(cygpath -w "$DESIRED_PYTHON_EXE")" >> "$GITHUB_ENV"
        printf '%s\n' "$PYDIR_W" "$(cygpath -w "$PYDIR/Scripts")" "$(cygpath -w "$PYDIR/libs")" >> "$GITHUB_PATH"
    fi
    echo "DESIRED_PYTHON=$DESIRED_PYTHON installed at $PYDIR (exe: $DESIRED_PYTHON_EXE)"
fi
