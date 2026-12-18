#!/bin/bash

# Required environment variable: $BUILD_ENVIRONMENT
# (This is set by default in the Docker images we build, so you don't
# need to set it yourself.

set -ex -o pipefail

# Suppress ANSI color escape sequences
export TERM=vt100

# shellcheck source=./common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# shellcheck source=./common-build.sh
source "$(dirname "${BASH_SOURCE[0]}")/common-build.sh"
# shellcheck source=./torch_trace.sh
source "$(dirname "${BASH_SOURCE[0]}")/torch_trace.sh"

# Only change workspace permissions if passwordless sudo is available
# (e.g. ROCm and s390x CI jobs lack it, and changing permissions
# can leave the workspace in a bad state for cancelled jobs)
if sudo -n true 2>/dev/null && [[ -d /var/lib/jenkins/workspace ]]; then
  # Workaround for dind-rootless userid mapping (https://github.com/pytorch/ci-infra/issues/96)
  WORKSPACE_ORIGINAL_OWNER_ID=$(stat -c '%u' "/var/lib/jenkins/workspace")
  cleanup_workspace() {
    echo "sudo may print the following warning message that can be ignored. The chown command will still run."
    echo "    sudo: setrlimit(RLIMIT_STACK): Operation not permitted"
    echo "For more details refer to https://github.com/sudo-project/sudo/issues/42"
    sudo chown -R "$WORKSPACE_ORIGINAL_OWNER_ID" /var/lib/jenkins/workspace
  }
  # Disable shellcheck SC2064 as we want to parse the original owner immediately.
  # shellcheck disable=SC2064
  trap_add cleanup_workspace EXIT
  sudo chown -R jenkins /var/lib/jenkins/workspace
  git config --global --add safe.directory /var/lib/jenkins/workspace
fi


# Patch numba to avoid CUDA-13 crash, see https://github.com/pytorch/pytorch/issues/162878
if [[ "$BUILD_ENVIRONMENT" == *cuda* ]]; then
  NUMBA_CUDA_DIR=$(python -c "import os;import numba.cuda; print(os.path.dirname(numba.cuda.__file__))" 2>/dev/null || true)
  if [ -n "$NUMBA_CUDA_DIR" ]; then
    NUMBA_PATCH="$(dirname "$(realpath "${BASH_SOURCE[0]}")")/numba-cuda-13.patch"
    pushd "$NUMBA_CUDA_DIR"
    patch -p4 <"$NUMBA_PATCH"
    popd
  fi
fi

if [[ "$BUILD_ENVIRONMENT" == *cuda* ]]; then
  # Keep in sync with third_party/nccl_ep/pin.txt.
  pip_install nccl-extensions==0.2.0
fi

# Remove onnxruntime if present to avoid interference with non-ONNX tests
if [[ "$TEST_CONFIG" != "onnx" ]]; then
  pip uninstall -y onnxruntime 2>/dev/null || true
fi

# Remove dill to test that serialization works without it
if [[ "$BUILD_ENVIRONMENT" == *py3.11-gcc11 ]]; then
  pip uninstall -y dill 2>/dev/null || true
fi

echo "Environment variables:"
env

TORCH_INSTALL_DIR=$(python -c "import site; print(site.getsitepackages()[0])")/torch
TORCH_BIN_DIR="$TORCH_INSTALL_DIR"/bin
TORCH_LIB_DIR="$TORCH_INSTALL_DIR"/lib
TORCH_TEST_DIR="$TORCH_INSTALL_DIR"/test

BUILD_DIR="build"
BUILD_RENAMED_DIR="build_renamed"
BUILD_BIN_DIR="$BUILD_DIR"/bin

#Set Default values for these variables in case they are not set
SHARD_NUMBER="${SHARD_NUMBER:=1}"
NUM_TEST_SHARDS="${NUM_TEST_SHARDS:=1}"

# enable debug asserts in serialization
export TORCH_SERIALIZATION_DEBUG=1

# Bound Inductor compile-worker futures on ROCm so a stuck Triton compile
# fails fast with a clear RuntimeError naming the kernel, instead of blocking
# until the outer test timeout kills the shard and loses all context. Scoped
# to ROCm because the known-bad cases (sort-with-index on gfx90a/gfx942) have
# only been observed there; leaving CPU/CUDA jobs unbounded avoids regressing
# any legitimately long compile on those backends.
if [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    export TORCHINDUCTOR_COMPILE_WORKER_WAIT_TIMEOUT=300
    # Cap Inductor compile-worker fan-out on the ROCm test jobs. They run in a
    # multi-pod-per-node ROCm runner fleet where the nested test container sees
    # the host CPU count (nproc=192) instead of the pod's CPU allocation (no
    # cpuset/quota is inherited), so decide_compile_threads() defaults
    # compile_threads to min(32, cpu_count()) = 32 per test process and
    # async_compile forks that many GPU-attached compile workers onto the single
    # visible GPU. That oversubscribes the accelerator scheduler runlist and can
    # thrash/hang a shard until its timeout. Cap the fan-out to a bounded pool of
    # 16 workers: this still creates a GPU-attached SubprocPool (unlike a single
    # thread, which runs compilation inline with no pool) but bounds the number of
    # concurrent GPU-attached workers below the oversubscription threshold.
    export TORCHINDUCTOR_COMPILE_THREADS=16
fi

export VALGRIND=ON
# export TORCH_INDUCTOR_INSTALL_GXX=ON
if [[ "$BUILD_ENVIRONMENT" == *clang9* || "$BUILD_ENVIRONMENT" == *xpu* ]]; then
  # clang9 appears to miscompile code involving std::optional<c10::SymInt>,
  # such that valgrind complains along these lines:
  #
  # Conditional jump or move depends on uninitialised value(s)
  #    at 0x40303A: ~optional_base (Optional.h:281)
  #    by 0x40303A: call (Dispatcher.h:448)
  #    by 0x40303A: call(at::Tensor const&, c10::ArrayRef<c10::SymInt>, c10::ArrayRef<c10::SymInt>, std::optional<c10::SymInt>) (basic.cpp:10)
  #    by 0x403700: main (basic.cpp:16)
  #  Uninitialised value was created by a stack allocation
  #    at 0x402AAA: call(at::Tensor const&, c10::ArrayRef<c10::SymInt>, c10::ArrayRef<c10::SymInt>, std::optional<c10::SymInt>) (basic.cpp:6)
  #
  # The problem does not appear with gcc or newer versions of clang (we tested
  # clang14).  So we suppress valgrind testing for clang9 specifically.
  # You may need to suppress it for other versions of clang if they still have
  # the bug.
  #
  # A minimal repro for the valgrind error is below:
  #
  # #include <ATen/ATen.h>
  # #include <ATen/core/dispatch/Dispatcher.h>
  #
  # using namespace at;
  #
  # Tensor call(const at::Tensor & self, c10::SymIntArrayRef size, c10::SymIntArrayRef stride, std::optional<c10::SymInt> storage_offset) {
  #   auto op = c10::Dispatcher::singleton()
  #       .findSchemaOrThrow(at::_ops::as_strided::name, at::_ops::as_strided::overload_name)
  #       .typed<at::_ops::as_strided::schema>();
  #   return op.call(self, size, stride, storage_offset);
  # }
  #
  # int main(int argv) {
  #   Tensor b = empty({3, 4});
  #   auto z = call(b, b.sym_sizes(), b.sym_strides(), std::nullopt);
  # }
  export VALGRIND=OFF
fi

detect_cuda_arch

if [[ "$BUILD_ENVIRONMENT" == *s390x* ]]; then
  # There are additional warnings on s390x, maybe due to newer gcc.
  # Skip this check for now
  export VALGRIND=OFF
fi

if [[ "${PYTORCH_TEST_RERUN_DISABLED_TESTS}" == "1" ]] || [[ "${CONTINUE_THROUGH_ERROR}" == "1" ]]; then
  # When rerunning disable tests, do not generate core dumps as it could consume
  # the runner disk space when crashed tests are run multiple times. Running out
  # of space is a nasty issue because there is no space left to even download the
  # GHA to clean up the disk
  #
  # We also want to turn off core dump when CONTINUE_THROUGH_ERROR is set as there
  # is a small risk of having multiple core files generated. Arguably, they are not
  # that useful in this case anyway and the test will still continue
  ulimit -c 0

  # Note that by piping the core dump to a script set in /proc/sys/kernel/core_pattern
  # as documented in https://man7.org/linux/man-pages/man5/core.5.html, we could
  # dynamically stop generating more core file when the disk space drops below a
  # certain threshold. However, this is not supported inside Docker container atm
fi

# Get fully qualified path using realpath
CUSTOM_TEST_ARTIFACT_BUILD_DIR=$(realpath "${CUSTOM_TEST_ARTIFACT_BUILD_DIR:-"build/custom_test_artifacts"}")

# Reduce set of tests to include when running run_test.py
if [[ -n $TESTS_TO_INCLUDE ]]; then
  echo "Setting INCLUDE_CLAUSE"
  INCLUDE_CLAUSE="--include $TESTS_TO_INCLUDE"
fi

if [[ "$TEST_CONFIG" == 'periodic' || "$TEST_CONFIG" == 'periodic_daily' ]]; then
  # These custom run_test.py targets cannot use the periodic/daily marker filters:
  # doctests and autoload bypass pytest; AOT builds extensions before pytest;
  # CI sanity expects its unmarked test to fail.
  TESTS_TO_EXCLUDE="$TESTS_TO_EXCLUDE doctests test_cpp_extensions_aot_ninja test_cpp_extensions_aot_no_ninja test_autoload_enable test_autoload_disable test_ci_sanity_check_fail"
fi

# Exclude tests from run_test.py (symmetric to TESTS_TO_INCLUDE).
if [[ -n $TESTS_TO_EXCLUDE ]]; then
  echo "Setting EXCLUDE_CLAUSE"
  EXCLUDE_CLAUSE="--exclude $TESTS_TO_EXCLUDE"
fi

echo "Environment variables"
env

echo "Testing pytorch"

# Set OMP_NUM_THREADS to nproc/4 on k8s ARC runners if not already set.
#
# We use nproc (cgroup-aware) rather than os.cpu_count() because on k8s (ARC)
# pods, os.cpu_count() returns the host's CPU count (e.g., 192) rather than
# the pod's cpuset allocation (e.g., 16).
#
# We use nproc/4 rather than nproc because OpenMP spin-waits at thread barriers.
# When thread count equals cpuset size (e.g., 16 threads on 16 CPUs), spinning
# barrier threads monopolize all CPUs and the OS must context-switch to let
# actual work complete. This causes ~5000x slowdowns on small tensor ops
# (e.g., aten::copy_ on 147KB: ~34ms instead of ~7us). Using nproc/4 leaves
# headroom for the main thread and for NUM_PROCS=3 parallel test processes.
if [[ -z "${OMP_NUM_THREADS:-}" ]] && [[ -n "${USE_ARC:-}" ]]; then
  OMP_NUM_THREADS=$(( $(nproc) / 4 ))
  # Floor of 4: low OMP_NUM_THREADS (1-2) changes floating-point reduction
  # order, causing numerical mismatches in tests with tight tolerances
  # (e.g., test_batchnorm_nhwc_cpu).
  if [[ "$OMP_NUM_THREADS" -lt 4 ]]; then
    OMP_NUM_THREADS=4
  fi
  export OMP_NUM_THREADS
fi

export LANG=C.UTF-8

PR_NUMBER=${PR_NUMBER:-${CIRCLE_PR_NUMBER:-}}

if [[ -d "${HF_CACHE}" ]]; then
  export HF_HOME="${HF_CACHE}"
fi

if [[ "$TEST_CONFIG" == 'inductor' && "$BUILD_ENVIRONMENT" == *aarch64* && "$BUILD_ENVIRONMENT" == *cuda* ]]; then
  # Same cap as the aarch64 CUDA (GB300) default jobs below: the nested test container
  # sees 140 CPUs on a 16-core pod, so uncapped Inductor compile pools oversubscribe it.
  export TORCHINDUCTOR_COMPILE_THREADS=16
fi

if [[ "$TEST_CONFIG" == 'default' ]]; then
  if [[ "$BUILD_ENVIRONMENT" == *aarch64* && "$BUILD_ENVIRONMENT" == *cuda* ]]; then
    # Cap Inductor compile-worker fan-out on the aarch64 CUDA (GB300) default jobs to
    # the pod's 16-core CPU quota; the nested test container sees 140 CPUs, so the
    # autotune precompile pool would default to 140 threads. See
    # test_gb300_cutlass_backend for the measurements. The default shards have no
    # CUTLASS checkout, so this now only bounds the Triton precompile pool and was not
    # re-measured without CUTLASS. Same approach as the ROCm block above.
    export TORCHINDUCTOR_COMPILE_THREADS=16
  fi
  if [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    export HIP_VISIBLE_DEVICES=0
  else
    export CUDA_VISIBLE_DEVICES=0
  fi
fi

if [[ "$TEST_CONFIG" == 'distributed' ]] && [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
  export HIP_VISIBLE_DEVICES=0,1,2,3
fi

if [[ "$TEST_CONFIG" == 'slow' ]]; then
  export PYTORCH_TEST_WITH_SLOW=1
  export PYTORCH_TEST_SKIP_FAST=1
fi

if [[ "$TEST_CONFIG" == 'periodic' || "$TEST_CONFIG" == 'periodic_daily' ]]; then
  export PYTORCH_TEST_WITH_PERIODIC=1
  # Allows @periodic tests that are also marked slow (@slowTest or
  # slow-tests.json) to run.
  export PYTORCH_TEST_WITH_SLOW=1
fi

if [[ "$BUILD_ENVIRONMENT" == *slow-gradcheck* ]]; then
  export PYTORCH_TEST_WITH_SLOW_GRADCHECK=1
  # TODO: slow gradcheck tests run out of memory a lot recently, so setting this
  # to run them sequentially with only one process to mitigate the issue
  export PYTORCH_TEST_CUDA_MEM_LEAK_CHECK=1
fi

if [[ "$BUILD_ENVIRONMENT" == *cuda* || "$BUILD_ENVIRONMENT" == *rocm* ]]; then
  # Used so that only cuda/rocm specific versions of tests are generated
  # mainly used so that we're not spending extra cycles testing cpu
  # devices on expensive gpu machines. The nogpu_NO_AVX2 job brings back
  # inductor's RUN_CPU classes with PYTORCH_TEST_INDUCTOR_RUN_CPU (below).
  export PYTORCH_TESTING_DEVICE_ONLY_FOR="cuda"
  # GENERIC test classes don't use an accelerator, and CPU jobs run them. Keep
  # them where no CPU job runs the same mode (the nogpu configs, a CUDA build on
  # a machine without a GPU; slow gradcheck; debug builds), and when specific
  # tests were requested (TESTS_TO_INCLUDE) or disabled tests are being rerun.
  # A value set beforehand replaces the default (empty keeps GENERIC classes);
  # CI workflows don't forward it, so that's for local or direct test.sh runs.
  if [[ "$TEST_CONFIG" != *nogpu* && "$BUILD_ENVIRONMENT" != *slow-gradcheck* &&
        "$BUILD_ENVIRONMENT" != *-debug* && -z "$TESTS_TO_INCLUDE" &&
        "${PYTORCH_TEST_RERUN_DISABLED_TESTS}" != "1" ]]; then
    export PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION="${PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION-GENERIC}"
  fi
elif [[ "$BUILD_ENVIRONMENT" == *xpu* ]]; then
  export PYTORCH_TESTING_DEVICE_ONLY_FOR="xpu"
  # setting PYTHON_TEST_EXTRA_OPTION
  export PYTHON_TEST_EXTRA_OPTION="--xpu"
  # disable timeout due to shard not balance for xpu
  export NO_TEST_TIMEOUT=True
  # The XPU test container has no S3 write credentials for gha-artifacts
  export PYTORCH_TEST_NO_UPLOAD_ARTIFACTS_WHILE_RUNNING=1
elif [[ "$BUILD_ENVIRONMENT" == *pallas-tpu* ]]; then
  export PYTORCH_TESTING_DEVICE_ONLY_FOR="tpu"
fi

if [[ "$TEST_CONFIG" == *crossref* ]]; then
  export PYTORCH_TEST_WITH_CROSSREF=1
fi

if [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
  # regression in ROCm 6.0 on MI50 CI runners due to hipblaslt; remove in 6.1
  export VALGRIND=OFF
  # Print GPU info
  rocminfo
  rocminfo | grep -E 'Name:.*\sgfx|Marketing'

  # for benchmarks/dynamo/check_accuracy.py, we need to put results in a rocm specific directory to avoid clashes with cuda
  MAYBE_ROCM="rocm/"
fi

if [[ "$BUILD_ENVIRONMENT" == *xpu* ]]; then
  # Source Intel oneAPI envrioment script to enable xpu runtime related libraries
  # refer to https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpus.html
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/compiler/latest/env/vars.sh
  if [ -f /opt/intel/oneapi/umf/latest/env/vars.sh ]; then
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/umf/latest/env/vars.sh
  fi
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/tcm/latest/env/vars.sh
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/ccl/latest/env/vars.sh
  if [ -f /opt/intel/oneapi/mpi/latest/env/vars.sh ]; then
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/mpi/latest/env/vars.sh
  fi
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/pti/latest/env/vars.sh
  # Check XPU status before testing
  timeout 30 xpu-smi discovery || true
fi

# JIT C++ extensions require ninja (installed from requirements-ci.txt).
# ninja is installed in $HOME/.local/bin, e.g., /var/lib/jenkins/.local/bin for CI user jenkins
# but this script should be runnable by any user, including root
export PATH="$HOME/.local/bin:$PATH"

if [[ "$BUILD_ENVIRONMENT" == *aarch64* ]]; then
  # TODO: revisit this once the CI is stabilized on aarch64 linux
  export VALGRIND=OFF
fi

# DANGER WILL ROBINSON.  The LD_PRELOAD here could cause you problems
# if you're not careful.  Check this if you made some changes and the
# ASAN test is not working
if [[ "$BUILD_ENVIRONMENT" == *asan* ]]; then
    export ASAN_OPTIONS=detect_leaks=0:symbolize=1:detect_stack_use_after_return=true:strict_init_order=true:detect_odr_violation=1:detect_container_overflow=0:check_initialization_order=true:debug=true
    if [[ "$BUILD_ENVIRONMENT" == *cuda* ]]; then
        export ASAN_OPTIONS="${ASAN_OPTIONS}:protect_shadow_gap=0"
    fi
    export UBSAN_OPTIONS=print_stacktrace=1:suppressions=$PWD/ubsan.supp
    export PYTORCH_TEST_WITH_ASAN=1
    export PYTORCH_TEST_WITH_UBSAN=1
    # TODO: Figure out how to avoid hard-coding these paths
    export ASAN_SYMBOLIZER_PATH=/usr/lib/llvm-21/bin/llvm-symbolizer
    export TORCH_USE_RTLD_GLOBAL=1
    # NB: We load libtorch.so with RTLD_GLOBAL for UBSAN, unlike our
    # default behavior.
    #
    # The reason for this is that without RTLD_GLOBAL, if we load multiple
    # libraries that depend on libtorch (as is the case with C++ extensions), we
    # will get multiple copies of libtorch in our address space.  When UBSAN is
    # turned on, it will do a bunch of virtual pointer consistency checks which
    # won't work correctly.  When this happens, you get a violation like:
    #
    #    member call on address XXXXXX which does not point to an object of
    #    type 'std::_Sp_counted_base<__gnu_cxx::_Lock_policy::_S_atomic>'
    #    XXXXXX note: object is of type
    #    'std::_Sp_counted_ptr<torch::nn::LinearImpl*, (__gnu_cxx::_Lock_policy)2>'
    #
    # (NB: the textual types of the objects here are misleading, because
    # they actually line up; it just so happens that there's two copies
    # of the type info floating around in the address space, so they
    # don't pointer compare equal.  See also
    #   https://github.com/google/sanitizers/issues/1175
    #
    # UBSAN is kind of right here: if we relied on RTTI across C++ extension
    # modules they would indeed do the wrong thing;  but in our codebase, we
    # don't use RTTI (because it doesn't work in mobile).  To appease
    # UBSAN, however, it's better if we ensure all the copies agree!
    #
    # By the way, an earlier version of this code attempted to load
    # libtorch_python.so with LD_PRELOAD, which has a similar effect of causing
    # it to be loaded globally.  This isn't really a good idea though, because
    # it depends on a ton of dynamic libraries that most programs aren't gonna
    # have, and it applies to child processes.

    LD_PRELOAD=$(clang --print-file-name=libclang_rt.asan-x86_64.so)
    export LD_PRELOAD
    # Disable valgrind for asan
    export VALGRIND=OFF

    (cd test && python -c "import torch; print(torch.__version__, torch.version.git_version)")
    echo "The next four invocations are expected to crash; if they don't that means ASAN/UBSAN is misconfigured"
    (cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_csrc_asan(3)")
    #(cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_csrc_ubsan(0)")
    (cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_vptr_ubsan()")
    (cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_aten_asan(3)")
fi

if [[ "$BUILD_ENVIRONMENT" == *-tsan* ]]; then
    # Switch to TSan-instrumented CPython so that all subsequent python
    # invocations (including the pre-test sanity checks below) use an
    # interpreter that has the TSan runtime.
    export PATH=/opt/python/cp314-cp314t+tsan/bin:$PATH
    python -m pip install "$(echo dist/*.whl)[opt-einsum]"
    TSAN_OPTIONS="log_path=$(pwd)/test/test-reports/tsan_toprint.log"
    export TSAN_OPTIONS
    export PYTORCH_TEST_WITH_TSAN=1
fi

# The torch._C._crash_if_debug_asserts_fail() function should only fail if both of the following are true:
# 1. The build is in debug mode
# 2. The value 424242 is passed in
# This tests that the debug asserts are working correctly.
if [[ "$BUILD_ENVIRONMENT" == *-debug* ]]; then
    echo "We are in debug mode: $BUILD_ENVIRONMENT. Expect the python assertion to fail"
    (cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_debug_asserts_fail(424242)")
else
    echo "We are not in debug mode: $BUILD_ENVIRONMENT. Expect the assertion to pass"
    (cd test && python -c "import torch; torch._C._crash_if_debug_asserts_fail(424242)")
fi

if [[ $TEST_CONFIG == 'nogpu_NO_AVX2' ]]; then
  export ATEN_CPU_CAPABILITY=default
  # A CUDA build sets ONLY_FOR=cuda, which turns off inductor's RUN_CPU test
  # classes; bring them back here, the only CI config that runs them without a
  # vector ISA. nogpu_AVX512 deliberately leaves them off to save test time:
  # pull.yml's CPU build already runs them on the same AVX-512 runners.
  export PYTORCH_TEST_INDUCTOR_RUN_CPU=1
elif [[ $TEST_CONFIG == 'nogpu_AVX512' ]]; then
  export ATEN_CPU_CAPABILITY=avx512
  # valgrind cannot decode AVX-512 instructions
  export VALGRIND=OFF
fi

test_tsan() {
  # PATH, TSAN_OPTIONS, and wheel install are set up earlier in this
  # script when BUILD_ENVIRONMENT matches *-tsan*.
  local test_status=0
  python test/test_tsan.py -v || test_status=$?

  # TSan appends .<pid> to log_path. Merge all reports into a single
  # file with the _toprint.log suffix so the CI "Print remaining test
  # logs" step picks them up automatically.
  TSAN_REPORT=$(pwd)/test/test-reports/tsan_toprint.log
  if ls "${TSAN_REPORT}".* 1>/dev/null 2>&1; then
    cat "${TSAN_REPORT}".* > "${TSAN_REPORT}"
    rm -f "${TSAN_REPORT}".*
  fi

  if [ "$test_status" -ne 0 ]; then
    echo "TSan tests failed with exit code $test_status"
    exit "$test_status"
  fi

  assert_git_not_dirty
}

test_editable() {
  # Every other job tests a wheel install. This one replaces it with a redirect-mode
  # editable install (Python from the checkout, CMake artifacts from the install tree)
  # and runs the suites that resolve installed files, so a path derived from
  # __file__ instead of the import system fails here instead of on a developer's box.
  # WERROR=1 matches build.sh, so the rebuild can reuse the sccache the build job just
  # filled; the stats printed after it show the hit rate. The test job checks out
  # without submodules; the build needs them from the license scan onwards.
  python -m pip uninstall -y torch
  git submodule sync && git submodule update --init --recursive
  time WERROR=1 python -m pip install --no-build-isolation --no-deps -v -e .
  print_sccache_stats
  # From test/, where the checkout is not on sys.path: the Python sources must still come
  # from the checkout and the extension module from the install tree.
  (cd test && python -c 'import os, sys, torch; real = os.path.realpath; print(torch.__file__, torch._C.__file__); sys.exit(0 if real(torch.__file__) == real("../torch/__init__.py") and "/build/install/" in real(torch._C.__file__) else "torch is not installed editable")')
  # Suites that resolve installed files (helpers, cpp_extension, package data) plus the
  # public-API import sweep. test_fx (torchbind test library) and test_license (dist-info
  # licenses) exercise the lookups fixed for #195891 but would not fail if they regressed:
  # find_library_location falls back to build/lib and the dist-info test skips itself.
  # The list is the point of the job, so TD must not trim it.
  export NO_TD=1
  time python test/run_test.py --include \
    test_utils test_license test_testing test_public_bindings test_cpp_extensions_jit \
    test_cpp_extensions_aot_ninja test_fx test_serialization --verbose
  unset NO_TD
  assert_git_not_dirty
}

# The CUDA 13.5 image bakes the forward-compat package in at
# /usr/local/cuda-13.5/compat (.ci/docker/common/install_cuda_compat.sh), so this
# just activates it; it no longer fetches anything from the index at test time. Safe
# to call from a subshell (test_cuspy) or inline (the cuda13.5 dispatch below): it
# only ever widens CUDA_COMPAT_LIBRARY_PATH / LD_LIBRARY_PATH relative to its caller.
setup_cuda_compat_13_5() {
  CUDA_COMPAT_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  local driver_version
  driver_version=$(cd test && python -c 'from torch.cuda._utils import _get_driver_version; print(_get_driver_version())')
  echo "CUDA driver API version: ${driver_version}"
  [[ "$driver_version" -lt 13050 ]] || return 0

  local compat_dir=/usr/local/cuda-13.5/compat
  if [[ ! -d "$compat_dir" ]]; then
    echo "cuda-compat 13.5 package not found at $compat_dir; the CUDA 13.5 CI image should bake it in via .ci/docker/common/install_cuda_compat.sh" >&2
    return 1
  fi
  CUDA_COMPAT_LIBRARY_PATH="$compat_dir${CUDA_COMPAT_LIBRARY_PATH:+:$CUDA_COMPAT_LIBRARY_PATH}"
  driver_version=$(cd test && env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python -c 'from torch.cuda._utils import _get_driver_version; print(_get_driver_version())')
  echo "CUDA driver API version with cuda-compat: ${driver_version}"
  if [[ "$driver_version" -lt 13050 ]]; then
    echo "cuda-compat 13.5 did not take effect" >&2
    return 1
  fi
}

test_cuspy() {
  (
    # No CPU lane exercises this CUDA/CUPTI 13.5-only shard.
    export PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=""
    setup_cuda_compat_13_5
    (cd test && env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python - <<'PY'
from torch.cuda._utils import _ensure_supplemental_sms_supported
from torch.cuda.green_contexts import get_num_locality_domains

_ensure_supplemental_sms_supported()
if get_num_locality_domains(0) < 2:
    raise RuntimeError("B200 green-context tests require multiple locality domains")
PY
    )
    time env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python test/run_test.py --include \
      test_cuda -k "greencontext_locality or supplemental_sms_version" --verbose
    # The Cuspy tests skip below CUDA 13.5 + libcupti 13.5 (the CUDA 13.5 image preinstalls
    # libcupti 13.5); fail instead of passing vacuously.
    (cd test && env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python -c "from torch.testing._internal.common_cuda import TEST_CUPTI_V13_5; assert TEST_CUPTI_V13_5, 'Cuspy tests need a CUDA >= 13.5 build and libcupti >= 13.5'")
    time env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python test/run_test.py --include \
      profiler/test_cuspy \
      profiler/test_cuspy_decoder \
      profiler/test_cuspy_node_timer \
      profiler/test_cupti_python \
      profiler/test_cupti_pm_sampling \
      --verbose
  )
  assert_git_not_dirty
}

test_python_shard() {
  if [[ -z "$NUM_TEST_SHARDS" ]]; then
    echo "NUM_TEST_SHARDS must be defined to run a Python test shard"
    exit 1
  fi

  # Bare --include flag is not supported and quoting for lint ends up with flag not being interpreted correctly
  # shellcheck disable=SC2086

  # modify LD_LIBRARY_PATH to ensure it has the conda env.
  # This set of tests has been shown to be buggy without it for the split-build
  time python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests $EXCLUDE_CLAUSE $INCLUDE_CLAUSE --shard "$1" "$NUM_TEST_SHARDS" --verbose $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running

  assert_git_not_dirty
}

test_python() {
  # shellcheck disable=SC2086
  time python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests $EXCLUDE_CLAUSE $INCLUDE_CLAUSE --verbose $PYTHON_TEST_EXTRA_OPTION
  assert_git_not_dirty
}

test_cpuset_num_threads() {
  # Regression test for https://github.com/pytorch/pytorch/issues/193859
  # When the process is restricted to a single CPU via a cpuset/affinity mask,
  # the default intraop thread count must respect that limit rather than the
  # host's physical core count. Clear the *_NUM_THREADS env vars so the count
  # is derived from the affinity mask instead of an explicit override.
  if ! command -v taskset >/dev/null; then
    echo "taskset not available, skipping cpuset num_threads test"
    return
  fi
  (cd test && env -u OMP_NUM_THREADS -u MKL_NUM_THREADS taskset -c 0 python -c \
    'import torch; n = torch.get_num_threads(); print("num_threads =", n); assert n == 1, n')
  assert_git_not_dirty
}

# H100 needs a targeted list; B200 discovers all python_native suites below. Install
# CuTeDSL before either run. H100 reproduced all 112 B200-generated hashes.
PYTHON_NATIVE_CUTEDSL_SUITES=(
  python_native/test_cutedsl_smoketest
  python_native/test_sum_cutedsl
  python_native/test_sum_inner_tree_plan
  python_native/test_inner_tree_order
  python_native/test_inner_tree_staged_index
  python_native/test_inner_tree_combine_unroll
  python_native/test_kernel_coltile
  python_native/test_reduction_column_config
  python_native/test_kernel_xcta
  python_native/test_kernel_rowtile
  python_native/test_kernel_general
  python_native/test_reduction_config
  python_native/test_hw_caps
  python_native/test_traits
  python_native/test_instrumentation
  python_native/test_tile_datapath
  python_native/test_reductions_cutedsl
)

# PYTHON_TEST_EXTRA_OPTION is intentionally expanded as an argument list.
# shellcheck disable=SC2086
test_python_smoke() {
  # Smoke tests for H100/B200
  install_nvmath
  install_flash_attn_cute
  time python test/run_test.py --include "${PYTHON_NATIVE_CUTEDSL_SUITES[@]}" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # The CuTeDSL runtime is installed here, so the selected test_reductions and OpInfo
  # test_ops checks (selected by name, as in test_python_smoke_b200) run with the sum,
  # mean, amax, amin and prod overrides active on SM90 where their conditions accept a
  # call; declined calls stay on ATen.
  time python test/run_test.py --include test_reductions -k "$PYTHON_NATIVE_REDUCTIONS_FILTER" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include test_ops -k "$PYTHON_NATIVE_REDUCTION_OPS_FILTER" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include inductor/test_flex_attention -k test_tma_with_customer_kernel_options $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include inductor/test_triton_kernels -k test_tma_descriptor_subclass_codegen $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include test_cuda -k test_graph_capture_cublas_workspace $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include test_matmul_cuda test_scaled_matmul_cuda inductor/test_fp8 inductor/test_max_autotune inductor/test_cutedsl_grouped_mm inductor/test_cutedsl_kernels $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include test_foreach -k TestForeachMM $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include test_linalg -k polar $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  assert_git_not_dirty
}

# Call from a subshell so the compat path and cleanup trap stay scoped to this test.
setup_cuda_smoke_compat() {
  CUDA_COMPAT_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  [[ "$BUILD_ENVIRONMENT" == *cuda13.4* ]] || return 0

  pip install 'cuda-bindings>=13.4,<14'
  local driver_version
  driver_version=$(cd test && python -c 'from torch.cuda._utils import _get_driver_version; print(_get_driver_version())')
  if [[ "$driver_version" -lt 13040 ]]; then
    local compat_package compat_repo_arch compat_sha256
    CUDA_COMPAT_DIR=$(mktemp -d)
    trap_add "rm -rf \"$CUDA_COMPAT_DIR\"" EXIT
    case "$(dpkg --print-architecture)" in
      amd64)
        compat_repo_arch=x86_64
        compat_package=cuda-compat-13-4_615.71.09-2ubuntu1_amd64.deb
        compat_sha256=1b814aa705b4dfe955420c967bd545f39ef7b67f32bd0f285a005ea296b02831
        ;;
      arm64)
        compat_repo_arch=sbsa
        compat_package=cuda-compat-13-4_615.71.09-2ubuntu1_arm64.deb
        compat_sha256=83cdca90db73a36784a077693e3b48565d852158c63f604194c1f0d42c2e5458
        ;;
      *)
        echo "Unsupported architecture for CUDA 13.4 compatibility package" >&2
        return 1
        ;;
    esac
    curl -fL --retry 3 "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/$compat_repo_arch/$compat_package" -o "$CUDA_COMPAT_DIR/$compat_package"
    echo "$compat_sha256  $CUDA_COMPAT_DIR/$compat_package" | sha256sum --check
    dpkg-deb --extract "$CUDA_COMPAT_DIR/$compat_package" "$CUDA_COMPAT_DIR"
    CUDA_COMPAT_LIBRARY_PATH="$CUDA_COMPAT_DIR/usr/local/cuda-13.4/compat${CUDA_COMPAT_LIBRARY_PATH:+:$CUDA_COMPAT_LIBRARY_PATH}"
  fi
  (cd test && env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python - <<'PY'
import torch
from torch.cuda import green_contexts
from torch.cuda._utils import _get_driver_version

torch.cuda.init()
print(f"CUDA driver API version: {_get_driver_version()}")
green_contexts._ensure_locality_supported()
if not green_contexts.is_localization_supported():
    raise RuntimeError("Blackwell CUDA 13.4 smoke tests require locality-domain support")
PY
  )
}

# test_reductions and test_ops checks of the CuTeDSL sum, mean, amax, amin and prod overrides.
# test_ops keeps its dtype-less tests (test_dtypes_, test_errors_, ...). In test_reductions,
# "float16" also selects bfloat16. test_ref_ compares with NumPy and has no bfloat16 variants;
# for the base float16 sum and prod OpInfos and _refs.sum, its tests are skipped or
# pass 0-d inputs, which the overrides decline. masked.sum and masked.prod override
# only tolerances, so their float16 tests call sum/prod(dim=...) on non-0-d inputs,
# and _refs.prod's float16 test_ref_duplicate_values runs on a (4, 4) input.
# test_noncontiguous_ mostly compares an override with itself on a contiguous copy;
# only test_noncontiguous_all checks it against ATen (its strided side is unaligned, so
# declined), except for prod, whose full reduction is not overridden, and half-precision
# _refs reductions, which upcast to a contiguous copy, so both sides are served;
# _refs.prod and masked.prod are also served on contiguous intermediates.
# test_nan_policy_ checks NaN propagation. Apart from test_noncontiguous_all's ATen
# comparison, only test_ops and test_reductions_cutedsl.py check bfloat16 results
# against a reference.
PYTHON_NATIVE_REDUCTIONS_FILTER='(test_ref_ or test_noncontiguous_ or test_nan_policy_) and cuda and not large_input and (_sum_ or _mean_ or _amax_ or _amin_ or _prod_) and (float16 or float32)'
PYTHON_NATIVE_REDUCTION_OPS_FILTER='(_sum_cuda or _mean_cuda or _amax_cuda or _amin_cuda or _prod_cuda) and not scatter_reduce and not index_reduce and not cartesian and not var_mean and not std_mean and not number_mean'

# PYTHON_TEST_EXTRA_OPTION intentionally expands into multiple arguments.
# shellcheck disable=SC2086
test_python_smoke_b200() {
  # Targeted Blackwell smoke tests including FlashAttention CuTe coverage
  install_flash_attn_cute
  install_cutlass_operators
  # With CuTeDSL installed, the suites below also run the eager sum, mean, amax, amin
  # and prod(dim) calls the reduction overrides accept through them.
  (
    setup_cuda_smoke_compat
    time env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python test/run_test.py --include test_cuda -k "greencontext or LocalizedAllocator or test_graph_rewrite" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
    time env LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH" python test/run_test.py --include test_cuda_graph_utils -k "test_graph_rewrite" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  )
  time python test/run_test.py \
    --include \
      test_matmul_cuda \
      test_scaled_matmul_cuda \
      test_quantize_tensor \
      inductor/test_fp8 \
      nn/attention/test_fa4 \
      inductor/test_torchinductor \
      inductor/test_async_compile \
      inductor/test_nv_universal_gemm \
      inductor/test_fused_attention \
      inductor/test_cutedsl_grouped_mm \
      inductor/test_cutedsl_kernels \
      inductor/test_cutedsl_template \
      $PYTHON_TEST_EXTRA_OPTION \
      --upload-artifacts-while-running

  # These suites spend most of their time compiling many independent kernels.
  # Use xdist's dynamic scheduler to avoid a long tail, and bound each test
  # worker's Inductor compile pool so parallelism does not multiply to 32x32.
  time env TORCHINDUCTOR_COMPILE_THREADS=1 python test/run_test.py \
    --include test_varlen_attention \
    $PYTHON_TEST_EXTRA_OPTION \
    --upload-artifacts-while-running \
    --pytest-xdist-workers 32
  time env TORCHINDUCTOR_COMPILE_THREADS=2 python test/run_test.py \
    --include inductor/test_flex_flash \
    $PYTHON_TEST_EXTRA_OPTION \
    --upload-artifacts-while-running \
    --pytest-xdist-workers 32
  time env TORCHINDUCTOR_COMPILE_THREADS=1 python test/run_test.py \
    --include inductor/test_flex_gemm \
    $PYTHON_TEST_EXTRA_OPTION \
    --upload-artifacts-while-running \
    --pytest-xdist-workers 32

  # The CuTeDSL linear_cross_entropy and quantize_tensor OpInfo variants exist
  # only where the CuTeDSL runtime does, so they are collected nowhere else.
  time env OPINFO_RESTRICT_TO_DSL=cutedsl python test/run_test.py --include test_ops -k "linear_cross_entropy or quantize_tensor" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # The linear_cross_entropy variants' expectations live outside test_ops too:
  # two xfails in test_ops_gradients.py and nine TestOperatorsDevice entries in the
  # shared skip tuple. An expectation that never runs rots into an unexpected
  # success without anyone noticing, so collect those suites here as well -- a handful
  # of tests each once restricted to this op.
  time env OPINFO_RESTRICT_TO_DSL=cutedsl python test/run_test.py --include test_ops_gradients -k linear_cross_entropy $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # functorch selects its variants with -k instead: restricting op_db trips
  # `opsToleranceOverride`, which asserts that every op it names is present.
  time python test/run_test.py --include functorch/test_ops -k "linear_cross_entropy and cutedsl" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # The op's own accuracy harness: fp16/bf16 against an fp64 reference with
  # calibrated tolerances. It runs in every CUDA job, but only here is the DSL
  # installed, so only here does it measure the override rather than eager.
  time python test/run_test.py --include test_nn -k linear_cross_entropy $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # Unregistered overrides, or kernels that fail to import (the overrides then decline),
  # would make the two steps below compare ATen with itself. Importing the kernels
  # shows the import error; asserting _runtime_ok keeps this guard in step with it.
  (cd test && python -c "import torch; from torch._native.ops.reductions import kernel_coltile, kernel_general, kernel_xcta; from torch._native.ops.reductions import overrides; assert overrides._runtime_ok(), 'the reduction overrides decline'; assert 'sum.dim_IntList' in torch.backends.python_native.get_dsl_operations('cutedsl'), 'CuTeDSL reduction overrides are not registered'")
  # The CuTeDSL runtime is installed here, so the selected test_reductions checks run
  # with the sum, mean, amax, amin and prod overrides active where their conditions
  # accept a call; declined calls stay on ATen.
  time python test/run_test.py --include test_reductions -k "$PYTHON_NATIVE_REDUCTIONS_FILTER" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # Their OpInfo checks too. Unlike linear_cross_entropy, these overrides replace core
  # ops that have no DSL OpInfo variants (OPINFO_RESTRICT_TO_DSL=cutedsl would collect
  # none), so select the standard OpInfos by name.
  time python test/run_test.py --include test_ops -k "$PYTHON_NATIVE_REDUCTION_OPS_FILTER" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running

  time python test/run_test.py --include test_linalg -k "mm or addmv" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # Dynamically discover the DSL override tests so new ones are picked up. This
  # is the only job with CuTeDSL installed, so they skip everywhere else.
  # shellcheck disable=SC2046
  time python test/run_test.py \
    --include $(find test/python_native -name 'test_*.py' -printf '%P\n' | sed 's|\.py$||; s|^|python_native/|' | sort | tr '\n' ' ') \
    --verbose $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  assert_git_not_dirty
}

test_distributed_rdma() {
  # Single-node, multi-NIC RDMA tests for torch.distributed._transport (NIXL, Mooncake).
  # Wheels are per CUDA major; follow the built torch so a CUDA bump fails loudly.
  local cuda_major gpu_count
  cuda_major=$(cd test && python -c "import torch; print(torch.version.cuda.split('.')[0])")
  gpu_count=$(cd test && python -c "import torch; print(torch.cuda.device_count())")
  if [[ ${gpu_count} -lt 2 ]]; then
    echo "Need at least 2 GPUs, found: ${gpu_count}"
    exit 1
  fi
  # nixl-cuXX depends on torch, so install it without deps to keep the built torch.
  pip_install --no-deps nixl==1.5.2 "nixl-cu${cuda_major}==1.5.2"
  pip_install "mooncake-transfer-engine-cuda${cuda_major}==0.3.14"
  # supported() swallows import errors, which would turn a broken install into skips.
  (cd test && python -c "import nixl, mooncake.engine")

  # Tests pin each endpoint to its own NIC, round robin.
  local rdma_devices=()
  for port in /sys/class/infiniband/*/ports/1; do
    [[ -e "${port}" ]] || continue
    echo "${port}: $(cat "${port}/state" "${port}/link_layer" "${port}/rate" | tr '\n' ' ')"
    if grep -q ACTIVE "${port}/state"; then
      rdma_devices+=("$(basename "$(dirname "$(dirname "${port}")")")")
    fi
  done
  nvidia-smi topo -m || true
  if [[ ${#rdma_devices[@]} -lt 2 ]]; then
    echo "Need at least 2 active RDMA ports, found: ${rdma_devices[*]}"
    exit 1
  fi
  TORCH_TEST_RDMA_DEVICES=$(IFS=,; echo "${rdma_devices[*]}")
  export TORCH_TEST_RDMA_DEVICES

  # CUDA jobs exclude GENERIC test classes, which include the Mooncake tests.
  local run_test=(env PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION= python test/run_test.py)

  # Default UCX picks shared memory/cuda_ipc for same-host peers; UCX_TLS=rc forces RDMA.
  # NIXL rejects UCX_TLS without cuda_copy when GPUs are present.
  time env TORCH_TEST_CUDA_TRANSPORT=1 TORCH_TEST_NIXL=1 UCX_TLS=rc,self,cuda_copy "${run_test[@]}" \
    --include \
      distributed/test_transport_cuda_stream \
      distributed/test_transport_nixl_native \
    --verbose --upload-artifacts-while-running

  # MC_FORCE_HCA=1 fails instead of silently falling back to NVLink without an HCA.
  time env RUN_MOONCAKE_INTEGRATION=1 MC_FORCE_HCA=1 "${run_test[@]}" \
    --include distributed/test_transport_mooncake --verbose --upload-artifacts-while-running

  assert_git_not_dirty
}


# shellcheck disable=SC2086
test_python_smoke_xpu() {
  # Smoke tests for XPU client
  time python test/run_test.py --include test_transformers test_xpu $PYTHON_TEST_EXTRA_OPTION
  time test_xpu_sycl_tla_backend
  assert_git_not_dirty
}

# shellcheck disable=SC2086
test_dtensor() {
  # Dynamically discover all test files under test/distributed/tensor/
  # so new tests are automatically picked up.
  # shellcheck disable=SC2046
  time python test/run_test.py \
    --include $(find test/distributed/tensor -name 'test_*.py' -printf '%P\n' | sed 's|\.py$||; s|^|distributed/tensor/|' | sort | tr '\n' ' ') \
    --verbose $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  assert_git_not_dirty
}

# shellcheck disable=SC2086
test_h100_distributed() {
  # Distributed tests at H100
  # Disable NVLS: AWS H100 instances lack the IMEX channel device
  # needed for NCCL NVLS multicast
  export NCCL_NVLS_ENABLE=0
  time python test/run_test.py --include distributed/_composable/test_composability/test_pp_composability.py  $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  # This test requires multicast support
  time python test/run_test.py --include distributed/_composable/fsdp/test_fully_shard_comm.py -k TestFullyShardAllocFromPG $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  assert_git_not_dirty
}

# shellcheck disable=SC2086
_run_fabric_handle_tests() {
  # symmetric memory test
  time python test/run_test.py --include distributed/test_symmetric_memory.py  $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include distributed/test_nvshmem.py $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include distributed/test_shmem_triton.py $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include distributed/test_nccl.py -k "NCCLSymmetricMemoryTest or NCCLOneSidedOpHandleTypeTest or NCCLSymmetricMemoryRestartTest" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include inductor/test_symm_mem_registry.py $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include inductor/test_low_contention_collectives.py $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  assert_git_not_dirty
}

test_h100_symm_mem() {
  # Configure NVSHMEM to use smaller heap and work without NVSwitch
  # Default heap is 128GB which fails cuMemMap on AWS H100 instances
  export NVSHMEM_SYMMETRIC_SIZE=4G
  # Disable NVLink Switch features (not available on AWS H100 instances)
  export NVSHMEM_DISABLE_NVLS=1
  export NCCL_NVLS_ENABLE=0
  python test/run_test.py --cpp --verbose -i cpp/CUDASymmetricMemoryPeerSetupTest
  _run_fabric_handle_tests
}

# PYTHON_TEST_EXTRA_OPTION intentionally expands into multiple arguments.
# shellcheck disable=SC2086
test_h100_fabric() {
  time python test/run_test.py --include distributed/test_p2p_ipc.py $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  time python test/run_test.py --include test_multiprocessing -k test_rebuild_cuda_tensor $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  assert_git_not_dirty
}

test_b200_symm_mem() {
  # TODO: fix the op to reuse/free teams instead of raising this limit.
  export NVSHMEM_MAX_TEAMS=512
  _run_fabric_handle_tests
}

# shellcheck disable=SC2086
test_h100_cutlass_backend() {
  # cutlass backend tests for H100
  git submodule update --init --depth 1 third_party/cutlass
  TORCHINDUCTOR_CUTLASS_DIR=$(realpath "./third_party/cutlass") python test/run_test.py --include inductor/test_cutlass_backend $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  TORCHINDUCTOR_CUTLASS_DIR=$(realpath "./third_party/cutlass") python test/run_test.py --include inductor/test_cutlass_evt $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
}

# shellcheck disable=SC2086
test_gb300_cutlass_backend() {
  # CUTLASS backend tests for GB300 (aarch64 CUDA). Test jobs skip submodule checkout.
  # TODO: also run inductor/test_cutlass_evt, as test_h100_cutlass_backend does; it
  # accepts SM10x but has not been run on GB300 here.
  git submodule update --init --depth 1 third_party/cutlass
  # Cap Inductor compile-worker fan-out. The pod has a 16-core CPU quota and a 200 GB
  # memory limit, but the nested test container sees the host CPU count (nproc=140) and
  # a CPU quota is not reflected in os.sched_getaffinity(). The autotune precompile pool
  # (get_num_workers() in select_algorithm.py) therefore defaults to 140 threads, so a
  # max_autotune GEMM with the CUTLASS backend runs up to 140 concurrent nvcc compiles,
  # each with cicc/cudafe++/cc1plus helpers of 2-3 GiB. That exceeds 200 GB and killed
  # the default shards with exit 137 (on a GB300 node, one such test peaked at 328.6 GiB
  # with 140 threads and 53.5 GiB with 16). 16 matches the CPU quota.
  export TORCHINDUCTOR_COMPILE_THREADS=16
  TORCHINDUCTOR_CUTLASS_DIR=$(realpath "./third_party/cutlass") python test/run_test.py --include inductor/test_cutlass_backend $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
}

# shellcheck disable=SC2086
test_native_aot() {
  # These suites exercise the Python JIT route too, so they need the DSL runtime.
  # Installed here rather than in requirements-ci.txt, which is shared by every
  # image and would put ~190 MB of CUDA-only tooling into the CPU, ROCm and XPU
  # images as well.
  install_cutlass_dsl

  # Assert the wheel under test carries the kernels stage 2 embedded: without
  # them every routing test below passes vacuously on the JIT/aten fallbacks.
  # cd test, because from the repo root the source torch/ dir shadows the
  # installed wheel, same as the ASAN smoke checks above.
  (cd test && python -c "
from torch._native import _native_aot_embedded
assert _native_aot_embedded(), 'AOT kernels not embedded: stage 2 did not run in the build'
print('native-AOT: embedded kernels detected')
")
  local native_aot_tests=()
  for f in test/python_native/test_*.py; do
    native_aot_tests+=("${f#test/}")
  done
  time python test/run_test.py --include "${native_aot_tests[@]%.py}" $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
}

# shellcheck disable=SC2086
test_xpu_sycl_tla_backend() {
  # Inductor sycl-tla backend tests for XPU
  # shellcheck disable=SC1091
  source  /opt/intel/oneapi/mkl/latest/env/vars.sh
  sycl_tla_dir=$(realpath "./third_party/sycl-tla")
  # sycl-tla pin is the v0.9.1 tag commit
  rm -rf "${sycl_tla_dir}" && git init -q "${sycl_tla_dir}"
  git -C "${sycl_tla_dir}" fetch -q --depth 1 https://github.com/intel/sycl-tla.git "$(get_pinned_commit sycl-tla)"
  git -C "${sycl_tla_dir}" checkout -q FETCH_HEAD
  TORCHINDUCTOR_CUTLASS_DIR=$(realpath "./third_party/sycl-tla") python test/run_test.py --include inductor/test_cutlass_backend $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  TORCHINDUCTOR_CUTLASS_DIR=$(realpath "./third_party/sycl-tla") python test/run_test.py --include inductor/test_cutlass_evt $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
}

test_lazy_tensor_meta_reference_disabled() {
  export TORCH_DISABLE_FUNCTIONALIZATION_META_REFERENCE=1
  echo "Testing lazy tensor operations without meta reference"
  time python test/run_test.py --include lazy/test_ts_opinfo.py --verbose
  export -n TORCH_DISABLE_FUNCTIONALIZATION_META_REFERENCE
}

test_dynamo_core() {
  time python test/run_test.py \
    --include-dynamo-core-tests \
    --verbose \
    --upload-artifacts-while-running
  assert_git_not_dirty
}

test_dynamo_cpython() {
  # Disable TD for cpython since it's pretty cheap to run the cpython tests (< 10 min)
  # and if TD is enabled, only 25% of the tests will be executed
  export NO_TD=1
  time python test/run_test.py \
    --include-cpython-tests \
    --dynamo \
    --verbose \
    --upload-artifacts-while-running
  assert_git_not_dirty
  unset NO_TD
}

test_dynamo_wrapped_shard() {
  if [[ -z "$NUM_TEST_SHARDS" ]]; then
    echo "NUM_TEST_SHARDS must be defined to run a Python test shard"
    exit 1
  fi
  python tools/dynamo/verify_dynamo.py
  # PLEASE DO NOT ADD ADDITIONAL EXCLUDES HERE.
  # Instead, use @skipIfTorchDynamo on your tests.
  time python test/run_test.py --dynamo \
    --exclude-inductor-tests \
    --exclude-distributed-tests \
    --exclude-torch-export-tests \
    --exclude-aot-dispatch-tests \
    --exclude-quantization-tests \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose \
    --upload-artifacts-while-running
  assert_git_not_dirty
}

test_einops() {
  pip install einops==0.5.0
  time python test/run_test.py --einops --verbose --upload-artifacts-while-running
  pip install einops==0.6.1
  time python test/run_test.py --einops --verbose --upload-artifacts-while-running
  pip install einops==0.7.0
  time python test/run_test.py --einops --verbose --upload-artifacts-while-running
  pip install einops==0.8.1
  time python test/run_test.py --einops --verbose --upload-artifacts-while-running
  pip install einops==0.8.2
  time python test/run_test.py --einops --verbose --upload-artifacts-while-running
  assert_git_not_dirty
}


test_inductor_distributed() {
  # Smuggle a few multi-gpu tests here so that we don't have to request another large node
  echo "Testing dynamo/test_streams multi_gpu"
  python test/run_test.py -i dynamo/test_streams -k "test_cuda_current_stream_other_device or test_cuda_current_stream_queries_distinct_objects" --verbose
  echo "Testing multi_gpu tests in test_torchinductor"
  python test/run_test.py -i inductor/test_aot_inductor.py -k test_replicate_on_devices --verbose
  python test/run_test.py -i inductor/test_aot_inductor.py -k test_on_gpu_device1 --verbose
  python test/run_test.py -i inductor/test_aot_inductor.py -k test_non_default_gpu_device --verbose
  python test/run_test.py -i inductor/test_aot_inductor.py -k test_load_package_multiple_gpus --verbose
  python test/run_test.py -i inductor/test_aot_inductor.py -k test_aot_cudagraphs_rejects_uncapturable_models --verbose
  python test/run_test.py -i inductor/test_aot_inductor.py -k test_aot_cudagraphs_rejects_multi_device_model --verbose
  # CUDA graph capture on a second GPU: the test_shim tests whose names end in
  # MultiGpu, which skip or check only device 0 on single-GPU runners.
  /usr/bin/env LD_LIBRARY_PATH="${TORCH_LIB_DIR}" "${BUILD_BIN_DIR}/test_shim" \
    --gtest_filter='*MultiGpu' \
    --gtest_output=xml:test/test-reports/cpp/test_shim_multi_gpu.xml
  python test/run_test.py -i distributed/test_c10d_functional_native.py --verbose
  python test/run_test.py -i distributed/tensor/test_dtensor_compile.py --verbose
  python test/run_test.py -i distributed/tensor/parallel/test_micro_pipeline_tp.py --verbose
  python test/run_test.py -i distributed/_composable/test_replicate_with_compiler.py --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_comm.py --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_training.py -k test_train_parity_multi_group --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_training.py -k test_train_parity_with_activation_checkpointing --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_training.py -k test_train_parity_hsdp --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_training.py -k test_train_parity_2d_transformer_checkpoint_resume --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_training.py -k test_gradient_accumulation --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_state_dict.py -k test_dp_state_dict_save_load --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_frozen.py --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_mixed_precision.py -k test_compute_dtype --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_mixed_precision.py -k test_reduce_dtype --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_clip_grad_norm_.py -k test_clip_grad_norm_2d --verbose
  python test/run_test.py -i distributed/_composable/fsdp/test_fully_shard_compile.py --verbose
  python test/run_test.py -i distributed/fsdp/test_fsdp_tp_integration.py -k test_fsdp_tp_integration --verbose

  # this runs on both single-gpu and multi-gpu instance. It should be smart about skipping tests that aren't supported
  # with if required # gpus aren't available
  python test/run_test.py --include distributed/test_dynamo_distributed distributed/test_inductor_collectives distributed/test_aten_comm_compute_reordering distributed/test_compute_comm_reordering --verbose
  assert_git_not_dirty
}

test_inductor_core() {
  time python test/run_test.py \
    --include-inductor-core-tests \
    --exclude inductor/test_benchmark_fusion \
              inductor/test_cutlass_backend \
              inductor/test_flex_attention \
              inductor/test_max_autotune \
              inductor/test_aot_inductor_arrayref \
              inductor/test_aot_inductor_arrayref \
              inductor/test_compiled_autograd \
              inductor/test_compile_subprocess \
              inductor/test_cpu_cpp_wrapper \
              inductor/test_cpu_repro \
              inductor/test_cpu_select_algorithm \
              inductor/test_torchinductor_dynamic_shapes \
              inductor/test_torchinductor \
              inductor/test_torchinductor_avoid_modular_indexing \
              inductor/test_mkldnn_pattern_matcher \
              inductor/test_torchinductor_codegen_dynamic_shapes \
              inductor/test_max_autotune_blackwell \
              inductor/test_torchinductor_codegen_config_overrides \
              inductor/test_torchinductor_opinfo \
              inductor/test_torchinductor_opinfo_properties \
              inductor/test_torchinductor_strided_blocks \
    --verbose \
    --upload-artifacts-while-running
  assert_git_not_dirty
}

# inductor_avx2 runs a subset of the inductor CPU tests on x86 AVX2 (Inductor and
# ATen generate different code per ISA): the files whose CPU classes would
# otherwise get AVX2 only from GPU jobs, without slow tests. Fail unless both
# ATen's CPU capability and Inductor's vector ISA are AVX2, so the job can't
# silently run on AVX-512/AMX hardware or without vectorized codegen. cd test,
# because from the repo root the source torch/ dir shadows the installed wheel.
assert_avx2_host() {
  local isa
  isa=$(cd test && env -u ATEN_CPU_CAPABILITY python -c "import torch; from torch._inductor import cpu_vec_isa; print(torch.backends.cpu.get_cpu_capability(), cpu_vec_isa.pick_vec_isa())")
  if [[ "$isa" != "AVX2 avx2" ]]; then
    echo "inductor_avx2 needs ATen and Inductor to both pick AVX2, but they picked: $isa"
    exit 1
  fi
}

test_inductor_avx2_shard() {
  # This job is itself periodic, so also run @periodic tests on AVX2.
  PYTORCH_TEST_WITH_PERIODIC=1 python test/run_test.py \
    --include inductor/test_torchinductor inductor/test_cpu_select_algorithm inductor/test_torchinductor_dynamic_shapes inductor/test_torchinductor_codegen_dynamic_shapes inductor/test_cpu_repro inductor/test_aot_inductor_arrayref inductor/test_fused_attention \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose
}

test_inductor_shard() {
  if [[ -z "$NUM_TEST_SHARDS" ]]; then
    echo "NUM_TEST_SHARDS must be defined to run a Python test shard"
    exit 1
  fi

  python tools/dynamo/verify_dynamo.py
  python test/run_test.py --inductor \
    --include test_modules test_ops test_ops_gradients test_torch \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose

  # Do not add --inductor for the following inductor unit tests, otherwise we will fail because of nested dynamo state
  python test/run_test.py \
    --include inductor/test_torchinductor inductor/test_torchinductor_opinfo inductor/test_aot_inductor inductor/test_cpu_select_algorithm \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose
}

test_inductor_aoti_cpp() {
  if [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    # We need to hipify before building again
    python3 tools/amd_build/build_amd.py
  fi
  TEST_ENVS=(CPP_TESTS_DIR="${BUILD_BIN_DIR}" LD_LIBRARY_PATH="${TORCH_LIB_DIR}")

  /usr/bin/env "${TEST_ENVS[@]}" python test/run_test.py --cpp --verbose -i cpp/test_aoti_abi_check cpp/test_shim cpp/test_aoti_inference cpp/test_vec_half_AVX2 -dist=loadfile &&
    # CUDA graph capture must fail cleanly under the async allocator backend.
    /usr/bin/env "${TEST_ENVS[@]}" PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync \
      "${BUILD_BIN_DIR}/test_shim" --gtest_filter='*CudaMallocAsync*' \
      --gtest_output=xml:test/test-reports/cpp/test_shim_cuda_malloc_async.xml
}

test_inductor_aoti_fallback_shard() {
  if [[ -z "$NUM_TEST_SHARDS" ]]; then
    echo "NUM_TEST_SHARDS must be defined to run a Python test shard"
    exit 1
  fi

  # Re-run the AOTInductor suites under Inductor lite / all-fallback mode: every
  # op goes to ATen unless it sits inside a regional-inductor annotation.
  # TORCHINDUCTOR_LITE_MODE is read once when torch._inductor.config is imported,
  # so it also reaches the model-generation subprocess behind the C++ tests --
  # which is why those can be reused as-is rather than reimplemented.
  export TORCHINDUCTOR_LITE_MODE=1

  # --upload-artifacts-while-running is load bearing here, not cosmetic: this mode
  # can abort the interpreter mid-file (a proxy-executor CHECK failure), and an
  # aborted process writes no junit XML at exit. Streaming the reports out keeps
  # the failure visible on HUD instead of leaving a shard that is red with no
  # per-test record of why.
  python test/run_test.py \
    --include inductor/test_inductor_lite_mode \
              inductor/test_aot_inductor \
              inductor/test_aot_inductor_arrayref \
              inductor/test_aot_inductor_custom_ops \
              inductor/test_aot_inductor_package \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose \
    --upload-artifacts-while-running
}

test_inductor_aoti_cross_compile_for_windows() {

  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  # Set WINDOWS_CUDA_HOME environment variable
  WINDOWS_CUDA_HOME="$(pwd)/win-torch-wheel-extracted"
  export WINDOWS_CUDA_HOME

  echo "WINDOWS_CUDA_HOME is set to: $WINDOWS_CUDA_HOME"
  echo "Contents:"
  ls -lah "$(pwd)/win-torch-wheel-extracted/lib/x64/" || true

  python test/inductor/test_aoti_cross_compile_windows.py -k compile --package-dir "$TEST_REPORTS_DIR" --win-torch-lib-dir "$(pwd)/win-torch-wheel-extracted/torch/lib"
}

test_inductor_cpp_wrapper_shard() {
  if [[ -z "$NUM_TEST_SHARDS" ]]; then
    echo "NUM_TEST_SHARDS must be defined to run a Python test shard"
    exit 1
  fi

  export TORCHINDUCTOR_CPP_WRAPPER=1
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  # Run certain inductor unit tests with cpp wrapper. In the end state, we
  # should be able to run all the inductor unit tests with cpp_wrapper.
  #
  # TODO: I'm pretty sure that "TestInductorOpInfoCPU" is not a valid filter,
  # but change that in another PR to more accurately monitor the increased CI
  # usage.
  python test/run_test.py \
    --include inductor/test_torchinductor_opinfo \
    -k 'linalg or to_sparse or TestInductorOpInfoCPU' \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose
  python test/run_test.py \
    --include inductor/test_torchinductor inductor/test_max_autotune \
              inductor/test_triton_kernels inductor/test_combo_kernels \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose
  python test/run_test.py --inductor \
    --include test_torch \
    -k 'take' \
    --shard "$1" "$NUM_TEST_SHARDS" \
    --verbose

  if [[ "${BUILD_ENVIRONMENT}" == *xpu* ]]; then
    python test/run_test.py \
      --include inductor/test_mkldnn_pattern_matcher \
      -k 'xpu' \
      --shard "$1" "$NUM_TEST_SHARDS" \
      --verbose
  fi
}

# "Global" flags for inductor benchmarking controlled by TEST_CONFIG
# For example 'dynamic_aot_eager_torchbench' TEST_CONFIG means we run
# the benchmark script with '--dynamic-shapes --backend aot_eager --device cuda'
# The matrix of test options is specified in .github/workflows/inductor.yml,
# .github/workflows/inductor-periodic.yml, and
# .github/workflows/inductor-perf-test-nightly.yml
DYNAMO_BENCHMARK_FLAGS=()

# Re-enable these CPU/GPU Inductor models after https://github.com/pytorch/pytorch/issues/203757.
INDUCTOR_TORCHBENCH_MIGRATION_MODELS=(
  BERT_pytorch
  detectron2_fasterrcnn_r_101_c4
  detectron2_fasterrcnn_r_101_dc5
  detectron2_fasterrcnn_r_101_fpn
  detectron2_fasterrcnn_r_50_c4
  detectron2_fasterrcnn_r_50_dc5
  detectron2_fasterrcnn_r_50_fpn
  detectron2_fcos_r_50_fpn
  detectron2_maskrcnn_r_101_c4
  detectron2_maskrcnn_r_101_fpn
  detectron2_maskrcnn_r_50_c4
  detectron2_maskrcnn_r_50_fpn
)

pr_time_benchmarks() {

  pip_install "fbscribelogger"

  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"
  PYTHONPATH=$(pwd)/benchmarks/dynamo/pr_time_benchmarks source benchmarks/dynamo/pr_time_benchmarks/benchmark_runner.sh "$TEST_REPORTS_DIR/pr_time_benchmarks_results.csv" "benchmarks/dynamo/pr_time_benchmarks/benchmarks"
  echo "benchmark results on current PR: "
  cat  "$TEST_REPORTS_DIR/pr_time_benchmarks_results.csv"
  PYTHONPATH=$(pwd)/benchmarks/dynamo/pr_time_benchmarks python benchmarks/dynamo/pr_time_benchmarks/check_results.py "benchmarks/dynamo/pr_time_benchmarks/expected_results.csv" "$TEST_REPORTS_DIR/pr_time_benchmarks_results.csv" "$TEST_REPORTS_DIR/new_expected_results.csv"
}

if [[ "${TEST_CONFIG}" == *pr_time_benchmarks* ]]; then
  pr_time_benchmarks
  exit 0
elif [[ "${TEST_CONFIG}" == *dynamo_eager* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--backend eager)
elif [[ "${TEST_CONFIG}" == *aot_eager* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--backend aot_eager)
elif [[ "${TEST_CONFIG}" == *aot_inductor* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--export-aot-inductor)
elif [[ "${TEST_CONFIG}" == *max_autotune_inductor* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--inductor --inductor-compile-mode max-autotune)
elif [[ "${TEST_CONFIG}" == *inductor* && "${TEST_CONFIG}" != *perf* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--inductor)
fi

if [[ "${TEST_CONFIG}" == *dynamic* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--dynamic-shapes --dynamic-batch-only)
fi

if [[ "${TEST_CONFIG}" == *cpu* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--device cpu)
elif [[ "${TEST_CONFIG}" == *xpu* ]]; then
  DYNAMO_BENCHMARK_FLAGS+=(--device xpu)
else
  DYNAMO_BENCHMARK_FLAGS+=(--device cuda)
fi

test_cachebench() {
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  local BENCHMARK
  if [[ "${SHARD_NUMBER}" == 1 ]]; then
    local BENCHMARK=torchbench
  elif [[ "${SHARD_NUMBER}" == 2 ]]; then
    local BENCHMARK=huggingface
  else
    echo "invalid SHARD_NUMBER: ${SHARD_NUMBER}"
    exit 1
  fi

  local mode_options=("training" "inference")

  for mode in "${mode_options[@]}"; do
    $TASKSET python "benchmarks/dynamo/cachebench.py" \
        --mode "$mode" \
        --device cuda \
        --benchmark "$BENCHMARK" \
        --repeat 3 \
        --output "$TEST_REPORTS_DIR/cachebench_${BENCHMARK}_${mode}.json"

    $TASKSET python "benchmarks/dynamo/cachebench.py" \
        --mode "$mode" \
        --dynamic \
        --device cuda \
        --benchmark "$BENCHMARK" \
        --repeat 3 \
        --output "$TEST_REPORTS_DIR/cachebench_${BENCHMARK}_${mode}_dynamic.json"
  done
}

test_verify_cachebench() {
  TMP_TEST_REPORTS_DIR=$(mktemp -d)
  TEST_OUTPUT="$TMP_TEST_REPORTS_DIR/test.json"

  $TASKSET python "benchmarks/dynamo/cachebench.py" \
      --mode training \
      --device cpu \
      --model nanogpt \
      --benchmark torchbench \
      --output "$TEST_OUTPUT"

  # -s checks file exists and is non empty
  if [[ ! -s "$TEST_OUTPUT" ]]; then
    echo "Cachebench failed to produce an output."
    echo "Run 'python benchmarks/dynamo/cachebench.py' to make sure it works"
    exit 1
  fi
}

test_perf_for_dashboard() {
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" ]]; then
    mkdir -p "$TEST_REPORTS_DIR/profiler_traces"
  fi

  local suite="$1"
  shift

  local backend=inductor
  local effective_backend=inductor
  local benchmark_args=("$@")
  local i
  for ((i=0; i<${#benchmark_args[@]}; i++)); do
    case "${benchmark_args[i]}" in
      --backend) effective_backend="${benchmark_args[i+1]}" ;;
      --backend=*) effective_backend="${benchmark_args[i]#--backend=}" ;;
    esac
  done
  local inductor_model_args=()
  if [[ "$suite" == "torchbench" && "$effective_backend" == "inductor" &&
        " ${DYNAMO_BENCHMARK_FLAGS[*]} " != *" --export-aot-inductor "* ]]; then
    local model
    for model in "${INDUCTOR_TORCHBENCH_MIGRATION_MODELS[@]}"; do
      inductor_model_args+=(--exclude-exact "$model")
    done
  fi
  local modes=()
  if [[ "$DASHBOARD_TAG" == *training-true* ]]; then
    modes+=(training)
  fi
  if [[ "$DASHBOARD_TAG" == *inference-true* ]]; then
    modes+=(inference)
  fi
  # TODO: All the accuracy tests can be skipped once the CI accuracy checking is stable enough
  local targets=(accuracy performance)

  local device=cuda
  if [[ "${TEST_CONFIG}" == *cpu* ]]; then
    if [[ "${TEST_CONFIG}" == *cpu_x86_zen* ]]; then
      device=cpu_x86_zen
    elif [[ "${TEST_CONFIG}" == *cpu_x86* ]]; then
      device=cpu_x86
    elif [[ "${TEST_CONFIG}" == *cpu_aarch64* ]]; then
      device=cpu_aarch64
    fi
    test_inductor_set_cpu_affinity
  elif [[ "${TEST_CONFIG}" == *cuda_a10g* ]]; then
    device=cuda_a10g
  elif [[ "${TEST_CONFIG}" == *h100* ]]; then
    device=cuda_h100
  elif [[ "${TEST_CONFIG}" == *b200* ]]; then
    device=cuda_b200
  elif [[ "${TEST_CONFIG}" == *rocm* ]]; then
    device=rocm
  elif [[ "${TEST_CONFIG}" == *xpu* ]]; then
    device=xpu
  fi

  for mode in "${modes[@]}"; do
    if [[ "$mode" == "inference" ]]; then
      if [[ "$device" == "cpu_x86" ]]; then
        dtype=amp
      else
        dtype=bfloat16
      fi
    elif [[ "$mode" == "training" ]]; then
      dtype=amp
    fi
    for target in "${targets[@]}"; do
      local target_flag=("--${target}")
      if [[ "$target" == "performance" ]]; then
        target_flag+=( --cold-start-latency)
      elif [[ "$target" == "accuracy" ]]; then
        target_flag+=( --no-translation-validation)
      fi

      if [[ "$DASHBOARD_TAG" == *freezing-true* ]]; then
        target_flag+=( --freezing)
      fi

      if [[ "$DASHBOARD_TAG" == *default-true* ]]; then
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_no_cudagraphs_${suite}_${dtype}_${mode}_${device}")
        fi
        $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" --disable-cudagraphs "$@" \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_no_cudagraphs_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *cudagraphs-true* ]]; then
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_with_cudagraphs_${suite}_${dtype}_${mode}_${device}")
        fi
        $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" "$@" \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_with_cudagraphs_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *dynamic-true* ]]; then
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_dynamic_${suite}_${dtype}_${mode}_${device}")
        fi
        $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" --dynamic-shapes \
            --dynamic-batch-only "$@" \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_dynamic_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *cppwrapper-true* ]]; then
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_cpp_wrapper_${suite}_${dtype}_${mode}_${device}")
        fi
        TORCHINDUCTOR_CPP_WRAPPER=1 $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" --disable-cudagraphs "$@" \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_cpp_wrapper_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *freezing_cudagraphs-true* ]] && [[ "$mode" == "inference" ]]; then
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_with_cudagraphs_freezing_${suite}_${dtype}_${mode}_${device}")
        fi
        $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" "$@" --freezing \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_with_cudagraphs_freezing_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *freeze_autotune_cudagraphs-true* ]] && [[ "$mode" == "inference" ]]; then
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_with_cudagraphs_freezing_autotune_${suite}_${dtype}_${mode}_${device}")
        fi
        TORCHINDUCTOR_MAX_AUTOTUNE=1 $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" "$@" --freezing \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_with_cudagraphs_freezing_autotune_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *aotinductor-true* ]] && [[ "$mode" == "inference" ]]; then
          # Also collect Export pass rate and display as a separate row
          if [[ "$target" == "accuracy" ]]; then
          $TASKSET python "benchmarks/dynamo/$suite.py" \
              "${target_flag[@]}" --"$mode" --"$dtype" --export --disable-cudagraphs "$@" \
              --output "$TEST_REPORTS_DIR/${backend}_export_${suite}_${dtype}_${mode}_${device}_${target}.csv"
        fi
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_aot_inductor_${suite}_${dtype}_${mode}_${device}")
        fi
        $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --export-aot-inductor --disable-cudagraphs "$@" \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_aot_inductor_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *maxautotune-true* ]]; then
        local profiler_trace_flags=()
        if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" && "$target" == "performance" ]]; then
          profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${backend}_max_autotune_${suite}_${dtype}_${mode}_${device}")
        fi
        TORCHINDUCTOR_MAX_AUTOTUNE=1 $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" "$@" \
            "${profiler_trace_flags[@]}" \
            --output "$TEST_REPORTS_DIR/${backend}_max_autotune_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *deterministic_perf-true* ]]; then
        $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" --disable-cudagraphs --deterministic "$@" \
            --output "$TEST_REPORTS_DIR/${backend}_deterministic_perf_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
      if [[ "$DASHBOARD_TAG" == *batch_invariant_accuracy-true* ]] && [[ "$target" == "accuracy" ]]; then
        $TASKSET python "benchmarks/dynamo/$suite.py" \
            "${target_flag[@]}" --"$mode" --"$dtype" --backend "$backend" "${inductor_model_args[@]}" --disable-cudagraphs --batch-invariant "$@" \
            --output "$TEST_REPORTS_DIR/${backend}_batch_invariant_accuracy_${suite}_${dtype}_${mode}_${device}_${target}.csv"
      fi
    done
  done
}

test_single_dynamo_benchmark() {
  # Usage: test_single_dynamo_benchmark inductor_inference huggingface 0 --args-for-script

  # Use test-reports directory under test folder will allow the CI to automatically pick up
  # the test reports and upload them to S3. Need to use full path here otherwise the script
  # will bark about file not found later on
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  local name="$1"
  shift
  local suite="$1"
  shift
  # shard id is mandatory, even if it is not passed
  local shard_id="$1"
  shift

  local partition_flags=()
  if [[ -n "$NUM_TEST_SHARDS" && -n "$shard_id" ]]; then
    partition_flags=( --total-partitions "$NUM_TEST_SHARDS" --partition-id "$shard_id" )
  fi

  if [[ "${TEST_CONFIG}" == *perf_compare* ]]; then
    local profiler_trace_flags=()
    if [[ "${EXPORT_PROFILER_TRACE:-0}" == "1" ]]; then
      mkdir -p "$TEST_REPORTS_DIR/profiler_traces"
      profiler_trace_flags=(--export-profiler-trace --profiler-trace-name "$TEST_REPORTS_DIR/profiler_traces/${name}_${suite}")
    fi
    python "benchmarks/dynamo/$suite.py" \
      --ci --performance --disable-cudagraphs --inductor \
      "${DYNAMO_BENCHMARK_FLAGS[@]}" "$@" "${partition_flags[@]}" \
      "${profiler_trace_flags[@]}" \
      --output "$TEST_REPORTS_DIR/${name}_${suite}.csv"
  elif [[ "${TEST_CONFIG}" == *perf* ]]; then
    test_perf_for_dashboard "$suite" \
      "${DYNAMO_BENCHMARK_FLAGS[@]}" "$@" "${partition_flags[@]}"
  else
    if [[ "${TEST_CONFIG}" == *_avx2* ]]; then
      TEST_CONFIG=${TEST_CONFIG//_avx2/}
    fi
    if [[ "${TEST_CONFIG}" == *_avx512* ]]; then
      TEST_CONFIG=${TEST_CONFIG//_avx512/}
    fi
    python "benchmarks/dynamo/$suite.py" \
      --ci --accuracy --timing --explain --print-compilation-time \
      "${DYNAMO_BENCHMARK_FLAGS[@]}" \
      "$@" "${partition_flags[@]}" \
      --output "$TEST_REPORTS_DIR/${name}_${suite}.csv"
    local validation_status=0
    python benchmarks/dynamo/check_accuracy.py \
      --actual "$TEST_REPORTS_DIR/${name}_$suite.csv" \
      --expected "benchmarks/dynamo/ci_expected_accuracy/${MAYBE_ROCM}${TEST_CONFIG}_${name}.csv" \
      || validation_status=$?
    python benchmarks/dynamo/check_graph_breaks.py \
      --actual "$TEST_REPORTS_DIR/${name}_$suite.csv" \
      --expected "benchmarks/dynamo/ci_expected_accuracy/${MAYBE_ROCM}${TEST_CONFIG}_${name}.csv" \
      || validation_status=$?
    return "$validation_status"
  fi
}

test_inductor_micro_benchmark() {
  # torchao requires cuda 8.0 or above for bfloat16 support
  if [[ "$BUILD_ENVIRONMENT" == *cuda* ]]; then
    export TORCH_CUDA_ARCH_LIST="8.0;8.6"
  fi
  install_torchao
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  if [[ "${TEST_CONFIG}" == *cpu* ]]; then
    test_inductor_set_cpu_affinity
  fi
  python benchmarks/gpt_fast/benchmark.py --output "${TEST_REPORTS_DIR}/gpt_fast_benchmark.csv"
}

test_better_benchmark() {
  local test_reports_dir
  test_reports_dir="$(pwd)/test/test-reports"
  local debug_dir
  debug_dir="$(pwd)/test/debug/better-benchmark"
  local benchmark_dir
  benchmark_dir="$(mktemp -d "${RUNNER_TEMP:-/tmp}/better-benchmark.XXXXXX")"
  mkdir -p "${test_reports_dir}" "${debug_dir}"

  # better-benchmark pin is a main commit (untagged); bump by hand, its consumer is schedule-only
  git -C "${benchmark_dir}" init -q
  git -C "${benchmark_dir}" fetch -q --depth 1 https://github.com/eellison/better-benchmark.git "$(get_pinned_commit better-benchmark)"
  git -C "${benchmark_dir}" checkout -q FETCH_HEAD
  pushd "${benchmark_dir}"

  local gpu_indices
  gpu_indices="$(python - <<'PY'
import torch

count = torch.cuda.device_count()
if count < 1:
    raise RuntimeError("Expected at least one GPU")
print(",".join(str(index) for index in range(count)))
PY
)"

  python scripts/bench_parallel.py \
    repros/canonical \
    --all-shapes \
    --gpus "${gpu_indices}" \
    --output "${debug_dir}/current.json"
  python scripts/dashboard_export.py \
    --input "${debug_dir}/current.json" \
    --model-accounting benchmarks/model_accounting/b200 \
    --timing auto \
    --ci-json "${test_reports_dir}/inductor_kernel_benchmark.json"
  popd
}

test_inductor_halide() {
  python test/run_test.py --include inductor/test_halide.py --verbose
  assert_git_not_dirty
}

test_inductor_pallas() {
  python test/run_test.py --include inductor/test_pallas.py --verbose
  assert_git_not_dirty
}

test_inductor_flydsl() {
  install_flydsl
  (
    cd test
    python3 - <<'PY'
import importlib
import importlib.metadata

import torch
from torch._inductor.codegen.flydsl import flydsl_utils
from torch._inductor.codegen.flydsl.flydsl_scheduling import (
    _get_flydsl_device_arch,
)

importlib.import_module("flydsl")
if torch.version.hip is None or not torch.cuda.is_available():
    raise RuntimeError("FlyDSL CI requires a ROCm-enabled PyTorch build")
device_index = torch.cuda.current_device()
arch = _get_flydsl_device_arch(device_index)
if arch != "gfx950":
    raise RuntimeError(f"FlyDSL CI requires gfx950, got {arch}")
if not flydsl_utils.runtime_available():
    reason = (
        flydsl_utils._flydsl_runtime_unavailable_reason()
        or "ROCm runtime support is unavailable"
    )
    raise RuntimeError(f"FlyDSL runtime is unavailable: {reason}")
version = importlib.metadata.version("flydsl")
print(f"FlyDSL {version} runtime available on {arch}")
PY
  )
  python test/run_test.py --include \
    inductor/test_flydsl_template.py \
    inductor/test_flydsl_grouped_scheduler.py \
    inductor/test_flydsl_flex_attention.py \
    --verbose
  python test/run_test.py --include python_native/test_topk_flydsl --verbose
  env OPINFO_RESTRICT_TO_DSL=flydsl python test/run_test.py --include test_ops -k topk_flydsl_optimized --verbose
  assert_git_not_dirty
}

test_inductor_triton_cpu() {
  python test/run_test.py --include inductor/test_triton_cpu_backend.py inductor/test_torchinductor_strided_blocks.py --verbose
  assert_git_not_dirty
}

test_dynamo_benchmark() {
  # Usage: test_dynamo_benchmark huggingface 0
  TEST_REPORTS_DIR=$(pwd)/test/test-reports

  local suite="$1"
  shift
  local shard_id="$1"
  shift

  # Exclude torchrec_dlrm for CUDA 13 as FBGEMM is not compatible
  local extra_args=()
  if [[ "$BUILD_ENVIRONMENT" == *cuda13* ]]; then
    extra_args=(--exclude-exact torchrec_dlrm)
  fi

  if [[ "$suite" == "torchbench" &&
        ( "${TEST_CONFIG}" == *perf_compare* ||
          ( "${TEST_CONFIG}" != *perf* &&
            ( " ${DYNAMO_BENCHMARK_FLAGS[*]} " == *" --inductor "* ||
              " ${DYNAMO_BENCHMARK_FLAGS[*]} " == *" --export-aot-inductor "* ) ) ) ]]; then
    local model
    for model in "${INDUCTOR_TORCHBENCH_MIGRATION_MODELS[@]}"; do
      extra_args+=(--exclude-exact "$model")
    done
  fi

  if [[ "${TEST_CONFIG}" == *perf_compare* ]]; then
    test_single_dynamo_benchmark "training" "$suite" "$shard_id" --training --amp "${extra_args[@]}" "$@"
  elif [[ "${TEST_CONFIG}" == *perf* ]]; then
    # TODO (huydhn): Just smoke test some sample models
    if [[ "${TEST_CONFIG}" == *b200* ]]; then
      if [[ "${suite}" == "huggingface" ]]; then
        export TORCHBENCH_ONLY_MODELS="DistillGPT2"
      elif [[ "${suite}" == "timm_models" ]]; then
        export TORCHBENCH_ONLY_MODELS="inception_v3"
      elif [[ "${suite}" == "torchbench" ]]; then
        export TORCHBENCH_ONLY_MODELS="BERT_pytorch"
      fi
    fi
    test_single_dynamo_benchmark "dashboard" "$suite" "$shard_id" "${extra_args[@]}" "$@"
  else
    if [[ "${TEST_CONFIG}" == *cpu* ]]; then
      local dt="float32"
      if [[ "${TEST_CONFIG}" == *amp* ]]; then
        dt="amp"
      fi
      if [[ "${TEST_CONFIG}" == *freezing* ]]; then
        test_single_dynamo_benchmark "inference" "$suite" "$shard_id" --inference --"$dt" --freezing "${extra_args[@]}" "$@"
      else
        test_single_dynamo_benchmark "inference" "$suite" "$shard_id" --inference --"$dt" "${extra_args[@]}" "$@"
      fi
    elif [[ "${TEST_CONFIG}" == *aot_inductor* ]]; then
      test_single_dynamo_benchmark "inference" "$suite" "$shard_id" --inference --bfloat16 "${extra_args[@]}" "$@"
    elif [[ "${TEST_CONFIG}" == *max_autotune_inductor* ]]; then
      test_single_dynamo_benchmark "inference" "$suite" "$shard_id" --inference --bfloat16 "${extra_args[@]}" "$@"
    else
      test_single_dynamo_benchmark "inference" "$suite" "$shard_id" --inference --bfloat16 "${extra_args[@]}" "$@"
      test_single_dynamo_benchmark "training" "$suite" "$shard_id" --training --amp "${extra_args[@]}" "$@"
    fi
  fi
}

test_inductor_torchbench_smoketest_perf() {
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  # Re-enable BERT_pytorch speedup and memory checks after https://github.com/pytorch/pytorch/issues/203757.

  # Check memory compression ratio for yolov3
  python benchmarks/dynamo/torchbench.py --device cuda --performance --backend inductor --amp --training \
    --disable-cudagraphs --batch-size-file "$(realpath benchmarks/dynamo/torchbench_models_list.txt)" \
    --only yolov3 --output "$TEST_REPORTS_DIR/inductor_training_smoketest_yolov3.csv"
  cat "$TEST_REPORTS_DIR/inductor_training_smoketest_yolov3.csv"
  python benchmarks/dynamo/check_memory_compression_ratio.py --actual \
    "$TEST_REPORTS_DIR/inductor_training_smoketest_yolov3.csv" \
    --expected benchmarks/dynamo/expected_ci_perf_inductor_torchbench.csv

  # Perform some "warm-start" runs for a few huggingface models.
  for test in AllenaiLongformerBase DistilBertForMaskedLM DistillGPT2 GoogleFnet YituTechConvBert; do
    python benchmarks/dynamo/huggingface.py --accuracy --training --amp --inductor --device cuda --warm-start-latency \
      --only $test --output "$TEST_REPORTS_DIR/inductor_warm_start_smoketest_$test.csv"
    python benchmarks/dynamo/check_accuracy.py \
      --actual "$TEST_REPORTS_DIR/inductor_warm_start_smoketest_$test.csv" \
      --expected "benchmarks/dynamo/ci_expected_accuracy/${MAYBE_ROCM}inductor_huggingface_training.csv"
  done
}

test_unbacked_parity_smoketest() {
  # Check that unbacked batch-only has performance parity with backed batch-only
  # Fails if any model regresses >THRESHOLD% consistently across 3 retries
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  # 1.0% was below a100 timing noise (DistillGPT2/T5Small ~1.2-1.5% slower);
  # 3.0% still catches real, much larger parity regressions.
  local THRESHOLD=3.0
  local MAX_RETRIES=3
  local MODELS="MobileBertForMaskedLM|DistilBertForMaskedLM|DistillGPT2|T5Small"

  # Issue 6: Write per-run output files for post-failure debugging
  run_comparison() {
    local run_num=$1
    local output_file="$TEST_REPORTS_DIR/unbacked_parity_results_run${run_num}.txt"
    python benchmarks/dynamo/huggingface.py \
      --compare-backed-unbacked \
      --performance --inference --inductor --device cuda \
      --filter "$MODELS" 2>&1 | tee "$output_file"
  }

  check_regressions() {
    local run_num=$1
    local output_file="$TEST_REPORTS_DIR/unbacked_parity_results_run${run_num}.txt"
    # Parse the comparison table and check for regressions > threshold
    # Returns 0 if regressions found, 1 if no regressions
    local regressions=()
    while IFS= read -r line; do
      # Issue 3: Broadened regex to match model names with hyphens, slashes, dots
      # Match lines like: "  ModelName                      10.000      10.500    +5.0%"
      if [[ "$line" =~ ^[[:space:]]+([A-Za-z0-9_./-]+)[[:space:]]+([0-9.]+)[[:space:]]+([0-9.]+)[[:space:]]+\+([0-9.]+)% ]]; then
        local model="${BASH_REMATCH[1]}"
        local diff="${BASH_REMATCH[4]}"
        # Nit: Use awk instead of bc -l to avoid dependency on bc
        if awk "BEGIN{exit !($diff > $THRESHOLD)}"; then
          regressions+=("$model:+${diff}%")
        fi
      fi
    done < "$output_file"

    if [[ ${#regressions[@]} -gt 0 ]]; then
      echo "Regressions found: ${regressions[*]}"
      return 0
    fi
    return 1
  }

  check_failures() {
    local run_num=$1
    local output_file="$TEST_REPORTS_DIR/unbacked_parity_results_run${run_num}.txt"
    # Issue 2: Check for any model failure — not just paired failures.
    # Specifically flags when unbacked fails but backed succeeds (regression signal).
    # Returns 0 if failures found, 1 if no failures
    local current_model=""
    local backed_failed=false
    local unbacked_failed=false
    local both_failures=()
    local unbacked_only_failures=()

    # Append a sentinel header so the loop naturally evaluates the last real model
    while IFS= read -r line; do
      if [[ "$line" =~ ^---[[:space:]]+([A-Za-z0-9_./-]+)[[:space:]]+--- ]]; then
        if [[ -n "$current_model" ]]; then
          if $backed_failed && $unbacked_failed; then
            both_failures+=("$current_model")
          elif $unbacked_failed && ! $backed_failed; then
            unbacked_only_failures+=("$current_model")
          fi
        fi
        current_model="${BASH_REMATCH[1]}"
        backed_failed=false
        unbacked_failed=false
      elif [[ "$line" =~ backed.*FAILED|backed.*TIMEOUT|backed.*ERROR ]]; then
        backed_failed=true
      elif [[ "$line" =~ unbacked.*FAILED|unbacked.*TIMEOUT|unbacked.*ERROR ]]; then
        unbacked_failed=true
      fi
    done < <(cat "$output_file"; echo "--- END ---")

    local has_failures=false
    if [[ ${#both_failures[@]} -gt 0 ]]; then
      echo "❌ FAILURES DETECTED: Both backed and unbacked failed for: ${both_failures[*]}"
      has_failures=true
    fi
    if [[ ${#unbacked_only_failures[@]} -gt 0 ]]; then
      echo "❌ FAILURES DETECTED: Unbacked failed (but backed succeeded) for: ${unbacked_only_failures[*]}"
      has_failures=true
    fi

    if $has_failures; then
      return 0
    fi
    return 1
  }

  # Run initial comparison
  echo "=== Run 1/$MAX_RETRIES ==="
  run_comparison 1

  # Check for failures first
  if check_failures 1; then
    echo "❌ Test failed: Models failed to run (see above for details)"
    exit 1
  fi

  # Check for regressions
  if ! check_regressions 1; then
    echo "✅ PASSED: No regressions above ${THRESHOLD}% threshold"
    exit 0
  fi

  # Regression detected - retry to confirm
  local regression_count=1
  for ((retry=2; retry<=MAX_RETRIES; retry++)); do
    echo ""
    echo "=== Retry $retry/$MAX_RETRIES (potential regression detected) ==="
    run_comparison "$retry"

    # Issue 4: Also check for failures on retries (e.g., intermittent OOM)
    if check_failures "$retry"; then
      echo "❌ Test failed: Models failed on retry $retry (see above for details)"
      exit 1
    fi

    if check_regressions "$retry"; then
      ((regression_count++))
    fi
  done

  # Check if regression was consistent (majority of runs)
  local required=$((MAX_RETRIES / 2 + 1))
  if [[ $regression_count -ge $required ]]; then
    echo ""
    echo "❌ REGRESSION CONFIRMED: Detected in $regression_count/$MAX_RETRIES runs (threshold: ${THRESHOLD}%)"
    exit 1
  else
    echo ""
    echo "✅ PASSED: Regressions were not consistent ($regression_count/$MAX_RETRIES runs, needed $required)"
    exit 0
  fi
}

test_inductor_set_cpu_affinity(){
  # `nproc` from coreutils honors $OMP_NUM_THREADS and returns the smaller of
  # that and the real cpuset count. The USE_ARC block earlier in this script
  # sets OMP_NUM_THREADS=nproc/4 for general tests; if we leave it set, every
  # subsequent `nproc` call here returns the quartered value instead of the
  # pod's true CPU allocation. Unset it so we can re-derive OMP_NUM_THREADS
  # from the actual cgroup cpuset below.
  unset OMP_NUM_THREADS

  JEMALLOC_LIB="$(find /usr/lib -name libjemalloc.so.2)"
  export LD_PRELOAD="$JEMALLOC_LIB":"$LD_PRELOAD"
  export MALLOC_CONF="oversize_threshold:1,background_thread:true,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1"

  if [[ "$(uname -m)" != "aarch64" ]]; then
    # Use Intel OpenMP for x86
    IOMP_LIB="$(dirname "$(which python)")/../lib/libiomp5.so"
    export LD_PRELOAD="$IOMP_LIB":"$LD_PRELOAD"
    export KMP_AFFINITY=granularity=fine,compact,1,0
    export KMP_BLOCKTIME=1
  fi

  # Use nproc here instead of lscpu because it takes into account cgroups slice
  cpus=$(nproc)
  thread_per_core=$(lscpu | grep 'Thread(s) per core:' | awk '{print $4}')
  cores=$((cpus / thread_per_core))

  # Handle cgroups slice start and end CPU
  start_cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
  # Leaving one physical CPU for other tasks
  end_cpu=$(($(python -c 'import os; print(max(os.sched_getaffinity(0)))') - thread_per_core))
  export TASKSET="taskset -c $start_cpu-$end_cpu"
  if [[ "$(uname -m)" == "aarch64" ]]; then
    # Match OpenMP threads to the CPUs retained by taskset
    # https://github.com/pytorch/pytorch/issues/195629
    cores=$(taskset -c "$start_cpu-$end_cpu" nproc)
  fi
  export OMP_NUM_THREADS=$cores
}

test_inductor_torchbench_cpu_smoketest_perf(){
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  test_inductor_set_cpu_affinity
  MODELS_SPEEDUP_TARGET=benchmarks/dynamo/expected_ci_speedup_inductor_torchbench_cpu.csv

  grep -v '^ *#' < "$MODELS_SPEEDUP_TARGET" | while IFS=',' read -r -a model_cfg
  do
    local model_name=${model_cfg[0]}
    local data_type=${model_cfg[2]}
    local speedup_target=${model_cfg[5]}
    local backend=${model_cfg[1]}
    if [[ ${model_cfg[4]} == "cpp" ]]; then
      export TORCHINDUCTOR_CPP_WRAPPER=1
    else
      unset TORCHINDUCTOR_CPP_WRAPPER
    fi
    local output_name="$TEST_REPORTS_DIR/inductor_inference_${model_cfg[0]}_${model_cfg[1]}_${model_cfg[2]}_${model_cfg[3]}_cpu_smoketest.csv"

    if [[ ${model_cfg[3]} == "dynamic" ]]; then
      $TASKSET python benchmarks/dynamo/torchbench.py \
        --inference --performance --"$data_type" -dcpu -n50 --only "$model_name" --dynamic-shapes \
        --dynamic-batch-only --freezing --timeout 9000 --"$backend" --output "$output_name"
    else
      $TASKSET python benchmarks/dynamo/torchbench.py \
        --inference --performance --"$data_type" -dcpu -n50 --only "$model_name" \
        --freezing --timeout 9000 --"$backend" --output "$output_name"
    fi
    cat "$output_name"
    # The threshold value needs to be actively maintained to make this check useful.
    # Allow 1% variance for CPU perf to accommodate perf fluctuation
    python benchmarks/dynamo/check_perf_csv.py -f "$output_name" -t "$speedup_target" -s 0.99
  done
}

test_torchbench_gcp_smoketest(){
  pushd "${TORCHBENCHPATH}"
  python test.py -v
  popd
}

test_aten() {
  # Test ATen
  # The following test(s) of ATen have already been skipped by caffe2 in rocm environment:
  # scalar_tensor_test, basic, native_test
  echo "Running ATen tests with pytorch lib"

  if [[ -n "$IN_WHEEL_TEST" ]]; then
    echo "Running test with the install folder"
    # Rename the build folder when running test to ensure it
    # is not depended on the folder
    mv "$BUILD_DIR" "$BUILD_RENAMED_DIR"
    TEST_BASE_DIR="$TORCH_TEST_DIR"
  else
    echo "Running test with the build folder"
    TEST_BASE_DIR="$BUILD_BIN_DIR"
  fi

  # The test binaries' RUNPATH is build/lib under the build job's workspace,
  # which does not exist where the ROCm tests run, so the run below also puts
  # the installed libraries on the loader path.
  ${SUDO} ln -sf "$TORCH_LIB_DIR"/libc10* "$TEST_BASE_DIR"
  ${SUDO} ln -sf "$TORCH_LIB_DIR"/libcaffe2* "$TEST_BASE_DIR"
  ${SUDO} ln -sf "$TORCH_LIB_DIR"/libmkldnn* "$TEST_BASE_DIR"
  ${SUDO} ln -sf "$TORCH_LIB_DIR"/libnccl* "$TEST_BASE_DIR"
  ${SUDO} ln -sf "$TORCH_LIB_DIR"/libtorch* "$TEST_BASE_DIR"

  ls "$TEST_BASE_DIR"
  LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH}" aten/tools/run_tests.sh "$TEST_BASE_DIR"

  if [[ -n "$IN_WHEEL_TEST" ]]; then
    # Restore the build folder to avoid any impact on other tests
    mv "$BUILD_RENAMED_DIR" "$BUILD_DIR"
  fi

  assert_git_not_dirty
}

test_without_numpy() {
  pushd "$(dirname "${BASH_SOURCE[0]}")"
  python -c "import sys;sys.path.insert(0, 'fake_numpy');from unittest import TestCase;import torch;x=torch.randn(3,3);TestCase().assertRaises(RuntimeError, lambda: x.numpy())"
  # Regression test for https://github.com/pytorch/pytorch/issues/66353
  python -c "import sys;sys.path.insert(0, 'fake_numpy');import torch;print(torch.tensor([torch.tensor(0.), torch.tensor(1.)]))"
  # Regression test for https://github.com/pytorch/pytorch/issues/109387
  if [[ "${TEST_CONFIG}" == *dynamo_wrapped* ]]; then
    python -c "import sys;sys.path.insert(0, 'fake_numpy');import torch;torch.compile(lambda x:print(x))('Hello World')"
  fi
  # Regression test for https://github.com/pytorch/pytorch/pull/157734 (torch.onnx should be importable without numpy)
  python -c "import sys;sys.path.insert(0, 'fake_numpy');import torch; import torch.onnx"
  popd
}

test_rocm_packed_atomic() {
  # test_aoti_abi_check otherwise runs only in inductor_cpp_wrapper, which
  # ROCm jobs do not select. This filter is the ROCm packed-atomic case.
  # Same slow-config skip as test_libtorch, so slow shard 1 doesn't rerun it.
  if [[ "$TEST_CONFIG" != "slow" ]]; then
    mkdir -p test/test-reports/cpp
    LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH}" "${BUILD_BIN_DIR}/test_aoti_abi_check" \
      --gtest_filter='TestRocmPackedAtomic.*' \
      --gtest_output=xml:test/test-reports/cpp/test_rocm_packed_atomic.xml
  fi
}

test_libtorch() {
  local SHARD="$1"

  # The slow test config corresponds to a default test config that should run
  # the libtorch tests instead.
  if [[ "$TEST_CONFIG" != "slow" ]]; then
    echo "Testing libtorch"

    export CPP_TESTS_DIR="${TORCH_BIN_DIR}"

    if [[ -z "${SHARD}" || "${SHARD}" == "1" ]]; then
      test_libtorch_api
    fi

    if [[ -z "${SHARD}" || "${SHARD}" == "2" ]]; then
      test_libtorch_jit
    fi

    assert_git_not_dirty
  fi
}

test_libtorch_jit() {
  # Prepare the model used by test_jit, the model needs to be in the test directory
  # to get picked up by run_test
  pushd test
  python cpp/jit/tests_setup.py setup
  popd

  # Run jit and lazy tensor cpp tests together to finish them faster
  if [[ "$BUILD_ENVIRONMENT" == *cuda* && "$TEST_CONFIG" != *nogpu* ]]; then
    LTC_TS_CUDA=1 python test/run_test.py --cpp --verbose -i cpp/test_jit cpp/test_lazy
  elif [[ "${PYTORCH_TEST_WITH_ASAN}" == "1" ]]; then
    # cpp/test_jit times out under clang-21 ASAN+UBSAN; skip it for now and run
    # only cpp/test_lazy. TODO: re-enable once the timeout is root-caused.
    python test/run_test.py --cpp --verbose -i cpp/test_lazy -k "not CUDA"
  elif [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    python test/run_test.py --cpp --verbose -i cpp/test_jit cpp/test_lazy
  else
    # CUDA tests have already been skipped when CUDA is not available
    python test/run_test.py --cpp --verbose -i cpp/test_jit cpp/test_lazy -k "not CUDA"
  fi

  # Cleaning up test artifacts in the test folder
  pushd test
  python cpp/jit/tests_setup.py shutdown
  popd
}

test_libtorch_profiler() {
  echo "Testing profiler C++ tests"
  export CPP_TESTS_DIR="${TORCH_BIN_DIR}"
  export LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH}"

  # Run E2E test first (needs clean Kineto state)
  python test/run_test.py --cpp --verbose -i cpp/test_privateuse1_profiler -k "EndToEndProfiling"

  # Run all other tests
  python test/run_test.py --cpp --verbose -i cpp/test_privateuse1_profiler -k "not EndToEndProfiling"

  # Tests for torch/csrc/profiler/collection.cpp.
  python test/run_test.py --cpp --verbose -i cpp/test_profiler_collection

  # Tests for MTIA profiler activity filtering.
  python test/run_test.py --cpp --verbose -i cpp/test_mtia_activity_filter

  # Tests for XPU profiler activity filtering.
  python test/run_test.py --cpp --verbose -i cpp/test_xpu_activity_filter

  # Tests for torch/csrc/profiler/util.h GlobalStateManager.
  python test/run_test.py --cpp --verbose -i cpp/test_global_state_manager

  # Kineto's own unit tests, under torch/csrc/profiler/kineto. The binaries
  # are globbed rather than listed so a test added to Kineto runs here without
  # a matching change to this script.
  if [[ "${TEST_CONFIG}" == *nogpu* ]]; then
    # CUDA builds link Kineto's tests against CUPTI, which segfaults without
    # a driver present rather than letting the tests skip.
    echo "Skipping Kineto C++ tests on nogpu"
  else
    echo "Testing Kineto C++ tests"
    local kineto_bin_dir="${BUILD_BIN_DIR}/kineto"
    local kineto_tests=()
    local kineto_test
    local kineto_name
    for kineto_test in "${kineto_bin_dir}"/*; do
      kineto_name="${kineto_test##*/}"
      # run_test.py leaves __pycache__ in this directory, and the xpu tests'
      # SYCL kernel library sits next to them; shared libraries are executable.
      [[ -f "${kineto_test}" && -x "${kineto_test}" && "${kineto_name}" != *.so* ]] || continue
      kineto_tests+=("cpp/${kineto_name}")
    done
    if [[ ${#kineto_tests[@]} -eq 0 ]]; then
      echo "ERROR: no Kineto test binaries found in ${kineto_bin_dir}"
      return 1
    fi
    echo "Running ${#kineto_tests[@]} Kineto tests: ${kineto_tests[*]}"
    # A single -i takes the whole list. Repeating the flag keeps only the last
    # name, because run_test.py declares -i with nargs="+" and no append.
    CPP_TESTS_DIR="${kineto_bin_dir}" python test/run_test.py --cpp --verbose \
      -i "${kineto_tests[@]}"
  fi
}

test_libtorch_api() {
  # Start background download
  MNIST_DIR="${PWD}/test/cpp/api/mnist"
  python tools/download_mnist.py --quiet -d "${MNIST_DIR}"

  if [[ "$BUILD_ENVIRONMENT" == *asan* || "$BUILD_ENVIRONMENT" == *slow-gradcheck* ]]; then
    TEST_REPORTS_DIR=test/test-reports/cpp-unittest/test_libtorch
    mkdir -p $TEST_REPORTS_DIR

    OMP_NUM_THREADS=2 TORCH_CPP_TEST_MNIST_PATH="${MNIST_DIR}" "$TORCH_BIN_DIR"/test_api --gtest_filter='-IMethodTest.*' --gtest_output=xml:$TEST_REPORTS_DIR/test_api.xml
  else
    # Exclude IMethodTest that relies on torch::deploy, which will instead be ran in test_deploy
    OMP_NUM_THREADS=2 TORCH_CPP_TEST_MNIST_PATH="${MNIST_DIR}" python test/run_test.py --cpp --verbose -i cpp/test_api -k "not IMethodTest"

  fi

  # quantization is not fully supported on s390x yet
  if [[ "${BUILD_ENVIRONMENT}" != *android* && "${BUILD_ENVIRONMENT}" != *cuda* && "${BUILD_ENVIRONMENT}" != *asan* && "${BUILD_ENVIRONMENT}" != *s390x* ]]; then
    # NB: This test is not under TORCH_BIN_DIR but under BUILD_BIN_DIR
    export CPP_TESTS_DIR="${BUILD_BIN_DIR}"
    LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH}" python test/run_test.py --cpp --verbose -i cpp/static_runtime_test
  fi
}

test_xpu_bin(){
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"

  # Build binaries carry absolute RPATHs that don't exist on the test runner;
  # point LD_LIBRARY_PATH at the installed torch libs so the linker finds them.
  export LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH}"

  for xpu_case in "${BUILD_BIN_DIR}"/*{xpu,sycl}*; do
    if [[ "$xpu_case" != *"*"* && "$xpu_case" != *.so && "$xpu_case" != *.a ]]; then
      case_name=$(basename "$xpu_case")
      echo "Testing ${case_name} ..."
      "$xpu_case" --gtest_output=xml:"$TEST_REPORTS_DIR"/"$case_name".xml
    fi
  done
}

test_aot_compilation() {
  echo "Testing Ahead of Time compilation"
  ln -sf "$TORCH_LIB_DIR"/libc10* "$TORCH_BIN_DIR"
  ln -sf "$TORCH_LIB_DIR"/libtorch* "$TORCH_BIN_DIR"

  if [ -f "$TORCH_BIN_DIR"/test_mobile_nnc ]; then
    CPP_TESTS_DIR="${TORCH_BIN_DIR}" python test/run_test.py --cpp --verbose -i cpp/test_mobile_nnc
  fi
}

test_distributed() {
  # $1 (optional): multigpu filter ("multigpu" | "not-multigpu"), see the
  # `multigpu` marker in test/conftest.py. Empty runs the whole suite.
  # "not-multigpu" runs on a single-GPU runner, so it also skips the
  # multi-GPU-only C++ / mpiexec tests below.
  local multigpu_filter="${1:-}"
  local filter_arg=()
  if [[ -n "$multigpu_filter" ]]; then
    filter_arg=(--multigpu-filter "$multigpu_filter")
  fi
  echo "Testing distributed python tests (${multigpu_filter:-all})"
  # Same NVSHMEM team limit as test_b200_symm_mem; test_nvshmem.py runs here too.
  export NVSHMEM_MAX_TEAMS=512
  # rocSHMEM FlyDSL tests import the same PyPI wheel as test_inductor_flydsl.
  if [[ "$BUILD_ENVIRONMENT" == *rocm* && "$multigpu_filter" != "not-multigpu" ]]; then
    install_flydsl
  fi
  # shellcheck disable=SC2086
  time python test/run_test.py --distributed-tests "${filter_arg[@]}" --shard "$SHARD_NUMBER" "$NUM_TEST_SHARDS" $INCLUDE_CLAUSE --verbose
  assert_git_not_dirty

  # The C++ / mpiexec distributed tests below require multiple GPUs.
  if [[ "$multigpu_filter" == "not-multigpu" ]]; then
    return
  fi

  if [[ ("$BUILD_ENVIRONMENT" == *cuda* || "$BUILD_ENVIRONMENT" == *rocm*) && "$SHARD_NUMBER" == 1 ]]; then
    echo "Testing distributed C++ tests"

    export CPP_TESTS_DIR="${TORCH_BIN_DIR}"
    # These are distributed tests, so let's continue running them sequentially here to avoid
    # any surprise
    python test/run_test.py --cpp --verbose -i cpp/FileStoreTest
    python test/run_test.py --cpp --verbose -i cpp/HashStoreTest
    python test/run_test.py --cpp --verbose -i cpp/TCPStoreTest

    echo "Testing multi-GPU linalg tests"
    python test/run_test.py -i test_linalg.py -k test_matmul_offline_mgpu_tunable --verbose

    if [[ "$BUILD_ENVIRONMENT" == *cuda* ]]; then
      MPIEXEC=$(command -v mpiexec)
      if [[ -n "$MPIEXEC" ]]; then
        # NB: mpiexec only works directly with the C++ test binary here
        MPICMD="${MPIEXEC} -np 2 $TORCH_BIN_DIR/ProcessGroupMPITest"
        eval "$MPICMD"
      fi
      python test/run_test.py --cpp --verbose -i cpp/StoreExchangeTest
      python test/run_test.py --cpp --verbose -i cpp/CUDASymmetricMemoryPeerSetupTest
    fi
    python test/run_test.py --cpp --verbose -i cpp/ProcessGroupGlooTest
    python test/run_test.py --cpp --verbose -i cpp/NCCLDevCommManagerTest
  fi
}

test_distributed_single_gpu() {
  # Single-process (single-GPU) distributed tests, hived off the multi-GPU
  # `distributed` config to run on the cheaper 1-GPU `default` CUDA runner (see
  # the `multigpu` marker in test/conftest.py). Sharded with the rest of the
  # `default` config's Python tests.
  install_spmd_types
  test_distributed not-multigpu
}

test_distributed_4gpu() {
  # Distributed tests that need more GPUs than the standard 2-GPU distributed
  # runner provides (3-4 GPU tests), run on runners with 4-GPU labels (e.g. ROCm
  # mi350.dpx.4). Selection reuses the native `multigpu` marker machinery (see
  # test/conftest.py): --distributed-tests discovers every distributed test file
  # dynamically, --multigpu-filter multigpu keeps the process-spawning tests, and
  # --multigpu-min-gpus 3 keeps only those needing more than the standard 2-GPU
  # runner, so there is no per-test list to maintain.
  # Python suite only; the multi-GPU C++/mpiexec tests already run on the
  # standard `distributed` job.
  echo "Testing distributed python tests that need more than 2 GPUs"
  local count_file min_gpus=3 total_kept rc
  count_file=$(mktemp)
  export PYTORCH_MULTIGPU_SELECTION_COUNT_FILE="$count_file"
  set +e
  # shellcheck disable=SC2086
  time python test/run_test.py --distributed-tests --multigpu-filter multigpu --multigpu-min-gpus "$min_gpus" --shard "$SHARD_NUMBER" "$NUM_TEST_SHARDS" $INCLUDE_CLAUSE --verbose
  rc=$?
  set -e
  total_kept=$(awk '{s+=$1} END {print s+0}' "$count_file")
  rm -f "$count_file"
  unset PYTORCH_MULTIGPU_SELECTION_COUNT_FILE
  # Only meaningful when the run itself succeeded; on failure rc is the real
  # signal and a 0 count just means collection never finished.
  # Rerun-disabled-tests mode (PYTORCH_TEST_RERUN_DISABLED_TESTS=1, the 08:29
  # cron) narrows collection to disabled tests, so a shard can legitimately
  # select nothing. A normal run that selects 0 is still a broken filter.
  if [[ "$rc" -eq 0 && "$total_kept" -eq 0 && "${PYTORCH_TEST_RERUN_DISABLED_TESTS}" != "1" ]]; then
    echo "::error::distributed_4gpu shard selected 0 tests; min-gpus filter may have regressed"
    exit 1
  fi
  echo "distributed_4gpu shard selected $total_kept tests across files"
  assert_git_not_dirty
  return "$rc"
}

test_quantization() {
  echo "Testing quantization"

  python test/test_quantization.py
}

test_rpc() {
  echo "Testing RPC C++ tests"
  # NB: the ending test_rpc must match the current function name for the current
  # test reporting process to function as expected.

  CPP_TESTS_DIR="${TORCH_BIN_DIR}" python test/run_test.py --cpp --verbose -i cpp/test_cpp_rpc
}

test_custom_backend() {
  echo "Testing custom backends"
  CUSTOM_BACKEND_BUILD="${CUSTOM_TEST_ARTIFACT_BUILD_DIR}/custom-backend-build"
  pushd test/custom_backend
  cp -a "$CUSTOM_BACKEND_BUILD" build
  # Run tests Python-side and export a lowered module.
  python test_custom_backend.py -v
  python backend.py --export-module-to=model.pt
  # Run tests C++-side and load the exported lowered module.
  build/test_custom_backend ./model.pt
  rm -f ./model.pt
  popd
  assert_git_not_dirty
}

test_custom_script_ops() {
  echo "Testing custom script operators"

  if [[ "$BUILD_ENVIRONMENT" == *s390x* ]]; then
    echo "Skipping custom script operators until it's fixed"
    return 0
  fi

  CUSTOM_OP_BUILD="${CUSTOM_TEST_ARTIFACT_BUILD_DIR}/custom-op-build"
  pushd test/custom_operator
  cp -a "$CUSTOM_OP_BUILD" build
  # Run tests Python-side and export a script module.
  python test_custom_ops.py -v
  python model.py --export-script-module=model.pt
  # Run tests C++-side and load the exported script module.
  build/test_custom_ops ./model.pt
  popd
  assert_git_not_dirty
}

test_libtorch_agnostic_targetting() {
    echo "Testing libtorch_agnostic runs correctly on TORCH_TARGET_VERSION"

    REPO_DIR=$(pwd)
    WHEEL_DIR="${REPO_DIR}/test/cpp_extensions/.wheels"

    # Build wheel with current PyTorch (this has TORCH_TARGET_VERSION 2_9_0)
    echo "Building 2.9 extension wheel with current PyTorch..."
    pushd test/cpp_extensions/libtorch_agn_2_9_extension
    time python setup.py bdist_wheel

    # Save the wheel
    mkdir -p "$WHEEL_DIR"
    cp dist/*.whl "$WHEEL_DIR/"
    WHEEL_FILE=$(find "$WHEEL_DIR" -maxdepth 1 -name "*.whl" -type f | head -1)
    echo "Built wheel: $(basename "$WHEEL_FILE")"
    popd

    # Create venv and install PyTorch 2.9
    create_venv_over_image venv_pytorch_2_9
    # shellcheck disable=SC1091
    . venv_pytorch_2_9/bin/activate

    # Clear PYTHONPATH so it can't put the development PyTorch ahead of the venv's
    echo "Clearing PYTHONPATH..."
    unset PYTHONPATH
    python -m pip --version

    echo "Installing PyTorch 2.9..."

    # Install from release channel only
    PYTORCH_VERSION="2.9.0"

    # Extract CUDA version from BUILD_ENVIRONMENT (e.g., "cuda12.1" -> "cu121")
    if [[ "$BUILD_ENVIRONMENT" =~ cuda([0-9]+)\.([0-9]+) ]]; then
        CUDA_MAJOR="${BASH_REMATCH[1]}"
        CUDA_MINOR="${BASH_REMATCH[2]}"
        CUDA_VERSION="cu${CUDA_MAJOR}${CUDA_MINOR}"
        echo "  Detected CUDA ${CUDA_MAJOR}.${CUDA_MINOR} from BUILD_ENVIRONMENT, using ${CUDA_VERSION}"
    else
        # Default to CPU build
        CUDA_VERSION="cpu"
        echo "  No CUDA detected in BUILD_ENVIRONMENT, using CPU build"
    fi

    if python -m pip install torch=="${PYTORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}/"; then
        echo "Installed PyTorch ${PYTORCH_VERSION} from release channel (${CUDA_VERSION})"
    else
        echo "  FAILED to install PyTorch 2.9.0 from release channel"
        echo "  URL: https://download.pytorch.org/whl/${CUDA_VERSION}/"
        deactivate
        rm -rf venv_pytorch_2_9
        return 1
    fi

    assert_venv_torch
    INSTALLED_VERSION=$(cd / && python -c "import torch; print(torch.__version__)")
    echo "  Installed version: $INSTALLED_VERSION"

    # Install the pre-built wheel
    echo ""
    echo "Installing pre-built 2.9 extension wheel (built with PyTorch 2.10)..."
    python -m pip install "$WHEEL_FILE"
    echo "Installed $(basename "$WHEEL_FILE") into PyTorch 2.9 environment"

    # Run tests with PyTorch 2.9 runtime (2.10 tests will be skipped automatically)
    echo ""
    echo "Running tests with PyTorch 2.9 runtime (using wheel built on PyTorch 2.10)..."
    if time python test/cpp_extensions/test_libtorch_agnostic.py -v; then
        echo ""
        echo "  Wheel built with current torch and TORCH_TARGET_VERSION 2_9_0 works with PyTorch 2.9 runtime!"
    else
        echo "targeting test failed"
        deactivate
        rm -rf venv_pytorch_2_9 "$WHEEL_DIR"
        return 1
    fi

    deactivate
    rm -rf venv_pytorch_2_9 "$WHEEL_DIR"

    assert_git_not_dirty
}

test_jit_hooks() {
  echo "Testing jit hooks in cpp"
  HOOK_BUILD="${CUSTOM_TEST_ARTIFACT_BUILD_DIR}/jit-hook-build"
  pushd test/jit_hooks
  cp -a "$HOOK_BUILD" build
  # Run tests Python-side and export the script modules with hooks
  python model.py --export-script-module=model
  # Run tests C++-side and load the exported script modules
  build/test_jit_hooks ./model
  popd
  assert_git_not_dirty
}

test_torch_function_benchmark() {
  echo "Testing __torch_function__ benchmarks"
  pushd benchmarks/overrides_benchmark
  python bench.py -n 1 -m 2
  python pyspybench.py Tensor -n 1
  python pyspybench.py SubTensor -n 1
  python pyspybench.py WithTorchFunction -n 1
  python pyspybench.py SubWithTorchFunction -n 1
  popd
  assert_git_not_dirty
}


function check_public_api_test_fails {
    test_name=$1
    invalid_item_name=$2
    invalid_item_desc=$3

    echo "Running public API test '${test_name}'..."
    test_output=$(python test/test_public_bindings.py -k "${test_name}" 2>&1) && ret=$? || ret=$?

    # Ensure test fails correctly.
    if [ "$ret" -eq 0 ]; then
        cat << EOF
Expected the public API test '${test_name}' to fail after introducing
${invalid_item_desc}, but it succeeded! Check test/test_public_bindings.py
for any changes that may have broken the test.
EOF
        return 1
    fi

    # Ensure invalid item is in the test output.
    # Use a here-string instead of a pipe to avoid SIGPIPE when grep -q
    # exits early on large output (causes exit code 141 with pipefail).
    grep -q "${invalid_item_name}" <<< "${test_output}" && ret=$? || ret=$?

    if [ "$ret" -ne 0 ]; then
        cat << EOF
Expected the public API test '${test_name}' to identify ${invalid_item_desc}, but
it didn't! It's possible the test may not have run. Check test/test_public_bindings.py
for any changes that may have broken the test.
EOF
        return 1
    fi

    echo "Success! '${test_name}' identified ${invalid_item_desc} ${invalid_item_name}."
    return 0
}

# Do NOT run this test before any other tests, like test_python_shard, etc.
# Because this function uninstalls the torch built from branch and installs
# the torch built on its base commit.
test_forward_backward_compatibility() {
  set -x

  # First, validate public API tests in the torch built from branch.
  # Step 1. Make sure the public API test "test_correct_module_names" fails when a new file
  # introduces an invalid public API function.
  new_filename=$(mktemp XXXXXXXX.py -p "${TORCH_INSTALL_DIR}")

  BAD_PUBLIC_FUNC=$(
  cat << 'EOF'
def new_public_func():
  pass

# valid public API functions have __module__ set correctly
new_public_func.__module__ = None
EOF
  )

  echo "${BAD_PUBLIC_FUNC}" >> "${new_filename}"
  invalid_api="torch.$(basename -s '.py' "${new_filename}").new_public_func"
  echo "Created an invalid public API function ${invalid_api}..."

  check_public_api_test_fails \
      "test_correct_module_names" \
      "${invalid_api}" \
      "an invalid public API function" && ret=$? || ret=$?

  rm -v "${new_filename}"

  if [ "$ret" -ne 0 ]; then
      exit 1
  fi

  # Step 2. Make sure that the public API test "test_correct_module_names" fails when an existing
  # file is modified to introduce an invalid public API function.
  # The filepath here must not have __all__ defined in it, otherwise the test will pass.
  # If your PR introduces __all__ to torch/cuda/streams.py please point this to another file
  # that does not have __all__ defined.
  EXISTING_FILEPATH="${TORCH_INSTALL_DIR}/cuda/streams.py"
  cp -v "${EXISTING_FILEPATH}" "${EXISTING_FILEPATH}.orig"
  echo "${BAD_PUBLIC_FUNC}" >> "${EXISTING_FILEPATH}"
  invalid_api="torch.cuda.streams.new_public_func"
  echo "Appended an invalid public API function to existing file ${EXISTING_FILEPATH}..."

  check_public_api_test_fails \
      "test_correct_module_names" \
      "${invalid_api}" \
      "an invalid public API function" && ret=$? || ret=$?

  mv -v "${EXISTING_FILEPATH}.orig" "${EXISTING_FILEPATH}"

  if [ "$ret" -ne 0 ]; then
      exit 1
  fi

  # Step 3. Make sure that the public API test "test_modules_can_be_imported" fails when a module
  # cannot be imported.
  new_module_dir=$(mktemp XXXXXXXX -d -p "${TORCH_INSTALL_DIR}")
  echo "invalid syntax garbage" > "${new_module_dir}/__init__.py"
  invalid_module_name="torch.$(basename "${new_module_dir}")"

  check_public_api_test_fails \
      "test_modules_can_be_imported" \
      "${invalid_module_name}" \
      "a non-importable module" && ret=$? || ret=$?

  rm -rv "${new_module_dir}"

  if [ "$ret" -ne 0 ]; then
      exit 1
  fi

  # Next, build torch from the merge base.
  REPO_DIR=$(pwd)
  if [[ "${BASE_SHA}" == "${SHA1}" ]]; then
    echo "On trunk, we should compare schemas with torch built from the parent commit"
    SHA_TO_COMPARE=$(git rev-parse "${SHA1}"^)
  else
    echo "On pull, we should compare schemas with torch built from the merge base"
    SHA_TO_COMPARE=$(git merge-base "${SHA1}" "${BASE_SHA}")
  fi
  export SHA_TO_COMPARE

  create_venv_over_image venv
  # shellcheck disable=SC1091
  . venv/bin/activate

  # build torch at the base commit to generate a base function schema for comparison
  git reset --hard "${SHA_TO_COMPARE}"
  git submodule sync && git submodule update --init --recursive
  echo "::group::Installing Torch From Base Commit"
  python -m pip install -r requirements.txt
  # shellcheck source=./common-build.sh
  source "$(dirname "${BASH_SOURCE[0]}")/common-build.sh"
  python -m build --wheel --no-isolation --outdir "base_dist"
  python -mpip install base_dist/*.whl
  echo "::endgroup::"

  pushd test/forward_backward_compatibility
  assert_venv_torch
  python -m pip show torch
  python dump_all_function_schemas.py --filename nightly_schemas.txt

  git reset --hard "${SHA1}"
  git submodule sync && git submodule update --init --recursive
  deactivate
  rm -r "${REPO_DIR}/venv" "${REPO_DIR}/base_dist"
  pip show torch
  python check_forward_backward_compatibility.py --existing-schemas nightly_schemas.txt
  popd
  set +x
  assert_git_not_dirty
}

test_benchmarks() {
  if [[ "$BUILD_ENVIRONMENT" == *cuda* && $TEST_CONFIG != *nogpu* ]]; then
    pip_install "pytest-benchmark==3.2.3"
    pip_install "requests"
    BENCHMARK_DATA="benchmarks/.data"
    mkdir -p ${BENCHMARK_DATA}
    pytest benchmarks/fastrnns/test_bench.py --benchmark-sort=Name --benchmark-json=${BENCHMARK_DATA}/fastrnns_default.json
    # TODO: Enable these for GHA once we have credentials for forked pull requests
    if [[ -z "${GITHUB_ACTIONS}" ]]; then
      python benchmarks/upload_scribe.py --pytest_bench_json ${BENCHMARK_DATA}/fastrnns_default.json
    fi
    assert_git_not_dirty
  fi
}

test_cpp_extensions() {
  # This is to test whether cpp extension build is compatible with current env. No need to test both ninja and no-ninja build
  time python test/run_test.py --include test_cpp_extensions_aot_ninja --verbose
  assert_git_not_dirty
}

test_vec_all_types() {
  # Runs vec_test_all_types, built once per CPU capability, for each capability
  # that dispatch can pick on this CPU.
  echo "Testing vectorized types (vec_test_all_types) for the CPU capabilities that dispatch can pick"
  # The CPU's capability, not an ATEN_CPU_CAPABILITY override. Probe from test/:
  # the repo root shadows the installed torch, and on ROCm an empty
  # LD_LIBRARY_PATH entry makes build/bin's libtorch* symlinks miss libshm.
  cpu_capability=$(cd test && env -u ATEN_CPU_CAPABILITY python -c "import torch; print(torch.backends.cpu.get_cpu_capability().replace(' ', ''))")
  pushd build/bin
  vec_all_tests=$(find . -maxdepth 1 -executable -name 'vec_test_all_types_*')
  # Unlike most tests, deliberately run every binary and report their failures
  # at the end, so that one CI run shows the failures of all capabilities (few
  # contributors can run them all locally), and fail if none ran, so that these
  # tests can't silently stop running.
  ran=0
  failed=""
  for vec_all_exec in $vec_all_tests
  do
    # Only run the capabilities that dispatch can pick on this CPU: the others
    # would hit illegal instructions, or for SVE, assume another vector length.
    capability=${vec_all_exec#./vec_test_all_types_}
    if [[ "$capability" != DEFAULT && "$capability" != "$cpu_capability" &&
          ! ( "$capability" == AVX2 && "$cpu_capability" == AVX512 ) ]]; then
      echo "Skipping $vec_all_exec: PyTorch uses $cpu_capability"
      continue
    fi
    # Find libc10 in the installed torch, as the build tree's RPATH doesn't
    # point to it where jobs run from a copy of the workspace (XPU). Each
    # capability reports to its own directory, which test stats key on.
    if ! LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH:-}" $vec_all_exec --gtest_output=xml:../../test/test-reports/vec_test_all_types_"$capability"/"$vec_all_exec".xml; then
      failed="$failed $vec_all_exec"
    fi
    ran=$((ran + 1))
  done
  popd
  if [[ "$ran" == 0 ]]; then
    echo "No vec_test_all_types binary ran"
    return 1
  fi
  if [[ -n "$failed" ]]; then
    echo "Failed vec_test_all_types binaries:$failed"
    return 1
  fi
  assert_git_not_dirty
}

test_docs_test() {
  .ci/pytorch/docs-test.sh
}

test_executorch() {
  echo "Install torchvision and torchaudio"
  install_torchvision
  install_torchaudio

  INSTALL_SCRIPT="$(pwd)/.ci/docker/common/install_executorch.sh"

  pushd /executorch
  "${INSTALL_SCRIPT}" setup_executorch

  echo "Run ExecuTorch unit tests"
  pytest -v -n auto
  # shellcheck disable=SC1091
  LLVM_PROFDATA=llvm-profdata-12 LLVM_COV=llvm-cov-12 bash test/run_oss_cpp_tests.sh

  echo "Run ExecuTorch regression tests for some models"
  # TODO(huydhn): Add more coverage here using ExecuTorch's gather models script
  # shellcheck disable=SC1091
  source .ci/scripts/test_model.sh mv3 cmake xnnpack-quantization-delegation ''

  popd

  assert_git_not_dirty
}

test_torchtitan() {
  install_torchao
  # muse_glimmer and kimi_k2_7 import torchvision at model-build time. Build it
  # from the pinned commit rather than PyPI so it links the CI-built torch.
  install_torchvision

  local torchtitan_commit
  torchtitan_commit=$(get_pinned_commit torchtitan)

  if [[ ! -d ./torchtitan ]]; then
    git clone --quiet https://github.com/pytorch/torchtitan.git
    pushd torchtitan
    git checkout "${torchtitan_commit}"
    popd
  fi

  # Neither helion nor torchtitan should pull their own copies of these from
  # PyPI, that would silently run the tests against the wrong PyTorch
  local ci_built_versions
  ci_built_versions=$(get_pkg_versions torch torchao)

  pip_install helion

  pushd torchtitan
  pip_install -e . "pyarrow<26" "click>=8.4.2,<9"

  local installed_versions
  installed_versions=$(get_pkg_versions torch torchao)
  if [[ "${installed_versions}" != "${ci_built_versions}" ]]; then
    echo "ERROR: installing helion or torchtitan overwrote the CI-built packages"
    echo "Expected:"
    echo "${ci_built_versions}"
    echo "Got:"
    echo "${installed_versions}"
    exit 1
  fi

  # torchtitan loads checkpoints from a RUNNER_TEMP path but saves them to
  # OUTPUT_DIR, which defaults relative to cwd. Point both at the same directory.
  export NGPU=8
  if [[ -n "${RUNNER_TEMP:-}" ]]; then
    export OUTPUT_DIR="${RUNNER_TEMP}/artifacts-to-be-uploaded"
  fi

  if [[ "${TEST_CONFIG}" == *features* ]]; then
    scripts/ci/pytorch_ci_test_runner.sh feature_tests
  elif [[ "${TEST_CONFIG}" == *models* ]]; then
    scripts/ci/pytorch_ci_test_runner.sh model_tests
  else
    echo "Unknown torchtitan test config: ${TEST_CONFIG}"
    exit 1
  fi
  popd
}

test_operator_benchmark() {
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"
  TEST_DIR=$(pwd)
  ARCH=$(uname -m)

  test_inductor_set_cpu_affinity

  cd benchmarks/operator_benchmark/pt_extension
  python -m pip install . -v --no-build-isolation

  # On ROCm, MIOpen exhaustive kernel search can take hours per shape on cold cache.
  # Use FAST mode (heuristics only) to keep benchmark CI from timing out.
  if [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    export MIOPEN_FIND_MODE=FAST
  fi

  cd "${TEST_DIR}"/benchmarks/operator_benchmark
  $TASKSET python -m benchmark_all_test --device "$1" --tag-filter "$2" \
      --output-csv "${TEST_REPORTS_DIR}/operator_benchmark_eager_float32_cpu.csv" \
      --output-json-for-dashboard "${TEST_REPORTS_DIR}/operator_benchmark_eager_float32_cpu.json" \

  pip_install pandas
  python check_perf_csv.py \
      --actual "${TEST_REPORTS_DIR}/operator_benchmark_eager_float32_cpu.csv" \
      --expected "${ARCH}_expected_ci_operator_benchmark_eager_float32_cpu.csv"
}

test_operator_microbenchmark() {
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"
  TEST_DIR=$(pwd)

  # When running the baseline (nightly wheel), tag outputs so the compare step can distinguish them
  local suffix=""
  if [[ "${TEST_CONFIG:-}" == *_baseline ]]; then
    suffix="_baseline"
  fi

  test_inductor_set_cpu_affinity

  cd benchmarks/operator_benchmark/pt_extension
  python -m pip install . -v --no-build-isolation

  cd "${TEST_DIR}"/benchmarks/operator_benchmark

  # On ROCm, MIOpen exhaustive kernel search can take hours per shape on cold cache.
  # Use FAST mode (heuristics only) to keep benchmark CI from timing out.
  if [[ "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    export MIOPEN_FIND_MODE=FAST
  fi

  # NOTE: When adding a new test here, please update README: ../../benchmarks/operator_benchmark/README.md
  # OP_BENCHMARK_TESTS env var can override the default operator list (set via _linux-test.yml matrix)
  local op_list="${OP_BENCHMARK_TESTS:-matmul mm addmm bmm conv optimizer activation norm scaled_mm scaled_grouped_mm grouped_mm}"
  for op in $op_list; do
    $TASKSET python -m "pt.${op}_test" --tag-filter long \
      --output-json-for-dashboard "${TEST_REPORTS_DIR}/operator_microbenchmark_${op}_compile${suffix}.json" \
      --benchmark-name "PyTorch operator microbenchmark" --use-compile
    $TASKSET python -m "pt.${op}_test" --tag-filter long \
      --output-json-for-dashboard "${TEST_REPORTS_DIR}/operator_microbenchmark_${op}${suffix}.json" \
      --benchmark-name "PyTorch operator microbenchmark"
  done
}

test_attention_microbenchmark() {
  TEST_REPORTS_DIR=$(pwd)/test/test-reports
  mkdir -p "$TEST_REPORTS_DIR"
  TEST_DIR=$(pwd)

  # Install attention-gym dependency
  echo "Installing attention-gym..."
  # attention-gym pin is a main commit (untagged); bump by hand, its consumer is schedule-only
  python -m pip install "git+https://github.com/meta-pytorch/attention-gym.git@$(get_pinned_commit attention-gym)"
  pip show triton

  cd "${TEST_DIR}"/benchmarks/transformer

  $TASKSET python score_mod.py --config configs/config_basic.yaml \
    --output-json-for-dashboard "${TEST_REPORTS_DIR}/attention_microbenchmark.json"
}

test_openreg() {
  git submodule update --init --depth 1 third_party/googletest
  python test/run_test.py --openreg --verbose
  assert_git_not_dirty
}

if ! [[ "${BUILD_ENVIRONMENT}" == *libtorch* ]]; then
  (cd test && python -c "import torch; print(torch.__config__.show())")
  (cd test && python -c "import torch; print(torch.__config__.parallel_info())")
fi
if [[ "$BUILD_ENVIRONMENT" == *cuda13.5* && "$TEST_CONFIG" == 'default' ]]; then
  # test_cuda.py's green-context locality-domain tests run under this config. Give
  # them the same driver-version floor the cuspy shard gets, so the CUDA-13.5-gated
  # supplemental-SMs path actually runs here instead of silently skipping on a
  # runner whose host driver predates 13.5. The CUDA 13.5 image bakes the compat
  # package in (.ci/docker/common/install_cuda_compat.sh), so this is expected to
  # succeed; let it fail the job (set -e) if it does not, rather than quietly
  # leaving the gated tests unexercised. (distributed, the other cuda13.5 config
  # besides cuspy, doesn't run test_cuda.py and isn't covered here.)
  setup_cuda_compat_13_5
  export LD_LIBRARY_PATH="$CUDA_COMPAT_LIBRARY_PATH"
fi
if [[ "$TEST_CONFIG" == "default" && "${CPP_FAKETENSOR:-0}" == 1 ]]; then
  install_torchvision
  INCLUDE_CLAUSE="--compiler-tests" test_python_shard "${SHARD_NUMBER}"
elif [[ "${TEST_CONFIG}" == "onnx" ]]; then
  install_torchvision
  "$(dirname "${BASH_SOURCE[0]}")/../../scripts/onnx/test.sh"
elif [[ "${TEST_CONFIG}" == *numpy_2* ]]; then
  # Install numpy-2.0.2 and compatible scipy & numba versions
  # Force re-install of pandas to avoid error where pandas checks numpy version from initial install and fails upon import
  TMP_PANDAS_VERSION=$(python -c "import pandas; print(pandas.__version__)" 2>/dev/null)
  if [ -n "$TMP_PANDAS_VERSION" ]; then
    python -m pip install --pre numpy==2.0.2 scipy==1.13.1 numba==0.60.0 pandas=="$TMP_PANDAS_VERSION" --force-reinstall
  else
    python -m pip install --pre numpy==2.0.2 scipy==1.13.1 numba==0.60.0
  fi
  python test/run_test.py --include dynamo/test_functions.py dynamo/test_unspec.py test_binary_ufuncs.py test_fake_tensor.py test_linalg.py test_numpy_interop.py test_tensor_creation_ops.py test_torch.py torch_np/test_basic.py
elif [[ "${TEST_CONFIG}" == *backward* ]]; then
  test_forward_backward_compatibility
  # Do NOT add tests after bc check tests, see its comment.
elif [[ "${TEST_CONFIG}" == *libtorch_agnostic_targetting* ]]; then
  test_libtorch_agnostic_targetting
elif [[ "$TEST_CONFIG" == *torchtitan* ]]; then
  test_torchtitan
elif [[ "${TEST_CONFIG}" == *executorch* ]]; then
  test_executorch
elif [[ "$TEST_CONFIG" == 'editable' ]]; then
  test_editable
elif [[ "$TEST_CONFIG" == 'cuspy' ]]; then
  test_cuspy
elif [[ "$TEST_CONFIG" == 'quantization' ]]; then
  test_quantization
elif [[ "${BUILD_ENVIRONMENT}" == *libtorch* ]]; then
  # TODO: run some C++ tests
  echo "no-op at the moment"
elif [[ "$TEST_CONFIG" == distributed_4gpu ]]; then
  install_spmd_types
  test_distributed_4gpu
elif [[ "$TEST_CONFIG" == distributed ]]; then
  install_spmd_types
  # On CUDA and ROCm the single-process (single-GPU) distributed tests are hived
  # off to the `default` config's 1-GPU runner (see below), so this multi-GPU box
  # only runs the process-spawning ones. Elsewhere (e.g. CPU pull) there is no
  # such split, so run the whole suite.
  if [[ "$BUILD_ENVIRONMENT" == *cuda* || "$BUILD_ENVIRONMENT" == *rocm* ]]; then
    test_distributed multigpu
  else
    test_distributed
  fi
  # Only run RPC C++ tests on the first shard
  if [[ "${SHARD_NUMBER}" == 1 ]]; then
    test_rpc
  fi
elif [[ "${TEST_CONFIG}" == *operator_benchmark* ]]; then
  TEST_MODE="short"

  if [[ "${TEST_CONFIG}" == *cpu* ]]; then
    if [[ "${TEST_CONFIG}" == *long* ]]; then
      TEST_MODE="long"
    elif [[ "${TEST_CONFIG}" == *all* ]]; then
      TEST_MODE="all"
    fi

    test_operator_benchmark cpu ${TEST_MODE}

  fi
elif [[ "${TEST_CONFIG}" == *operator_microbenchmark* ]]; then
  # Support single-operator selection via config name:
  #   operator_microbenchmark_{op}_test     — run against the PR-built wheel
  #   operator_microbenchmark_{op}_baseline — install latest nightly and run against it
  if [[ "${TEST_CONFIG}" =~ operator_microbenchmark_(.+)_(test|baseline) ]] && [[ "${BASH_REMATCH[1]}" != "" ]]; then
    export OP_BENCHMARK_TESTS="${BASH_REMATCH[1]}"
  fi
  if [[ "${TEST_CONFIG}" == *_baseline ]]; then
    # Derive the nightly wheel channel from BUILD_ENVIRONMENT so baseline matches the PR
    # build's CUDA/ROCm toolchain. Override by setting BASELINE_INDEX_URL in the workflow.
    if [[ -z "${BASELINE_INDEX_URL:-}" ]]; then
      if [[ "${BUILD_ENVIRONMENT}" == *cuda13* ]]; then
        BASELINE_INDEX_URL="https://download.pytorch.org/whl/nightly/cu132"
      elif [[ "${BUILD_ENVIRONMENT}" == *rocm* ]]; then
        # Keep in sync with the ROCm version in the benchmarks docker image
        BASELINE_INDEX_URL="https://download.pytorch.org/whl/nightly/rocm7.2"
      else
        echo "ERROR: cannot infer BASELINE_INDEX_URL from BUILD_ENVIRONMENT=${BUILD_ENVIRONMENT}"
        exit 1
      fi
    fi
    echo "Installing nightly torch from ${BASELINE_INDEX_URL} for baseline comparison"
    pip install --pre --force-reinstall --index-url "${BASELINE_INDEX_URL}" torch
  fi
  test_operator_microbenchmark
elif [[ "${TEST_CONFIG}" == *attention_microbenchmark* ]]; then
  test_attention_microbenchmark
elif [[ "${TEST_CONFIG}" == *inductor_distributed* ]]; then
  setup_torch_trace
  test_inductor_distributed
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == *inductor-halide* ]]; then
  test_inductor_halide
elif [[ "${TEST_CONFIG}" == *inductor-flydsl* ]]; then
  test_inductor_flydsl
elif [[ "${TEST_CONFIG}" == *inductor-pallas* ]]; then
  test_inductor_pallas
elif [[ "${TEST_CONFIG}" == *inductor-triton-cpu* ]]; then
  test_inductor_triton_cpu
elif [[ "${TEST_CONFIG}" == *inductor-micro-benchmark* ]]; then
  test_inductor_micro_benchmark
elif [[ "${TEST_CONFIG}" == *inductor_better_benchmark* ]]; then
  test_better_benchmark
elif [[ "${TEST_CONFIG}" == *aoti_cross_compile_for_windows* ]]; then
  test_inductor_aoti_cross_compile_for_windows
elif [[ "${TEST_CONFIG}" == *huggingface* ]]; then
  install_torchvision
  id=$((SHARD_NUMBER-1))
  setup_torch_trace
  if [[ "${TEST_CONFIG}" == *unbacked_parity* ]]; then
    test_unbacked_parity_smoketest
  else
    test_dynamo_benchmark huggingface "$id"
  fi
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == *timm* ]]; then
  install_torchvision
  id=$((SHARD_NUMBER-1))
  setup_torch_trace
  test_dynamo_benchmark timm_models "$id"
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == cachebench ]]; then
  install_torchaudio
  install_torchvision
  PYTHONPATH=/torchbench test_cachebench
elif [[ "${TEST_CONFIG}" == verify_cachebench ]]; then
  install_torchaudio
  install_torchvision
  PYTHONPATH=/torchbench test_verify_cachebench
elif [[ "${TEST_CONFIG}" == *torchbench* ]]; then
  install_torchaudio
  install_torchvision
  id=$((SHARD_NUMBER-1))
  # https://github.com/opencv/opencv-python/issues/885
  pip_install opencv-python==4.8.0.74
  if [[ "${TEST_CONFIG}" == *inductor_torchbench_smoketest_perf* ]]; then
    PYTHONPATH=/torchbench test_inductor_torchbench_smoketest_perf
  elif [[ "${TEST_CONFIG}" == *inductor_torchbench_cpu_smoketest_perf* ]]; then
    PYTHONPATH=/torchbench test_inductor_torchbench_cpu_smoketest_perf
  elif [[ "${TEST_CONFIG}" == *torchbench_gcp_smoketest* ]]; then
    TORCHBENCHPATH=/torchbench test_torchbench_gcp_smoketest
  else
    # Do this after checkout_install_torchbench to ensure we clobber any
    # nightlies that torchbench may pull in
    # Skip torchrec/fbgemm for cuda13 as they're not compatible yet
    if [[ "${TEST_CONFIG}" != *cpu* && "${TEST_CONFIG}" != *xpu* && "${BUILD_ENVIRONMENT}" != *cuda13* ]]; then
      install_torchrec_and_fbgemm
      # TODO (huydhn): Newer FBGEMM has a bug in detecting libtbb when building from source
      LIBTBB_PATH="$(find "$(dirname "$(which python)")/../lib/" -name libtbb.so.12)"
      export LD_PRELOAD="$LIBTBB_PATH":"$LD_PRELOAD"
    fi
    setup_torch_trace
    PYTHONPATH=/torchbench test_dynamo_benchmark torchbench "$id"
    collect_tlparse_output
  fi
elif [[ "${TEST_CONFIG}" == inductor_cpp_wrapper_cpu ]]; then
  # All of CPUReproTests under cpp_wrapper. The default CPU jobs run only the
  # curated subset in test_cpu_cpp_wrapper.
  setup_torch_trace
  TORCHINDUCTOR_CPP_WRAPPER=1 python test/run_test.py --include inductor/test_cpu_repro --verbose
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == *inductor_cpp_wrapper* ]]; then
  install_torchvision
  setup_torch_trace
  PYTHONPATH=/torchbench test_inductor_cpp_wrapper_shard "$SHARD_NUMBER"
  if [[ "$SHARD_NUMBER" -eq "1" ]]; then
    test_inductor_aoti_cpp
  fi
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == *inductor_aoti_fallback* ]]; then
  setup_torch_trace
  # This config is expected to be red while the all-fallback bugs are triaged, and
  # test.sh runs under `set -e`. Guard each leg so a red Python shard still lets the
  # C++ leg run and still uploads tlparse, then report the first failure at the end.
  aoti_fallback_status=0
  test_inductor_aoti_fallback_shard "$SHARD_NUMBER" || aoti_fallback_status=$?
  if [[ "$SHARD_NUMBER" -eq "1" ]]; then
    TORCHINDUCTOR_LITE_MODE=1 test_inductor_aoti_cpp || aoti_fallback_status=$?
  fi
  collect_tlparse_output
  exit "$aoti_fallback_status"
elif [[ "${TEST_CONFIG}" == *inductor_core* ]]; then
  setup_torch_trace
  test_inductor_core
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == inductor_avx2 ]]; then
  assert_avx2_host
  install_torchvision
  setup_torch_trace
  test_inductor_avx2_shard "${SHARD_NUMBER}"
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == *inductor* ]]; then
  install_torchvision
  setup_torch_trace
  test_inductor_shard "${SHARD_NUMBER}"
  collect_tlparse_output
elif [[ "${TEST_CONFIG}" == *einops* ]]; then
  test_einops
elif [[ "${TEST_CONFIG}" == *dynamo_core* ]]; then
  test_dynamo_core
elif [[ "${TEST_CONFIG}" == *dynamo_cpython* ]]; then
  test_dynamo_cpython
elif [[ "${TEST_CONFIG}" == *dynamo_wrapped* ]]; then
  install_torchvision
  test_dynamo_wrapped_shard "${SHARD_NUMBER}"
  if [[ "${SHARD_NUMBER}" == 1 ]]; then
    test_aten
  fi
elif [[ "${TEST_CONFIG}" == periodic || "${TEST_CONFIG}" == periodic_daily ]]; then
  # Sweeps the default test files; run_test.py selects the @periodic tests.
  install_torchvision
  test_python_shard "$SHARD_NUMBER"
elif [[ "${BUILD_ENVIRONMENT}" == *rocm* && -n "$TESTS_TO_INCLUDE" ]]; then
  install_torchvision
  test_python_shard "$SHARD_NUMBER"
  test_aten
elif [[ "${SHARD_NUMBER}" == 1 && $NUM_TEST_SHARDS -gt 1 ]]; then
  # TODO(temporary): run distributed-single first for faster signal while we
  # validate the split; move to the end once it's proven stable.
  if [[ "${BUILD_ENVIRONMENT}" == *cuda* || "${BUILD_ENVIRONMENT}" == *rocm* ]]; then
    test_distributed_single_gpu
  fi
  test_lazy_tensor_meta_reference_disabled
  test_without_numpy
  install_torchvision
  test_python_shard 1
  test_aten
  test_vec_all_types
  test_libtorch 1
  if [[ "${BUILD_ENVIRONMENT}" == *rocm* ]]; then
    test_rocm_packed_atomic
  fi
  if [[ "${BUILD_ENVIRONMENT}" == *xpu* ]]; then
    test_xpu_bin
  fi
elif [[ "${SHARD_NUMBER}" == 2 && $NUM_TEST_SHARDS -gt 1 ]]; then
  if [[ "${BUILD_ENVIRONMENT}" == *cuda* || "${BUILD_ENVIRONMENT}" == *rocm* ]]; then
    test_distributed_single_gpu
  fi
  install_torchvision
  test_python_shard 2
  test_libtorch 2
  test_aot_compilation
  test_custom_script_ops
  test_custom_backend
  test_torch_function_benchmark
  test_libtorch_profiler
elif [[ "${SHARD_NUMBER}" -gt 2 ]]; then
  # Handle arbitrary number of shards
  if [[ "${BUILD_ENVIRONMENT}" == *cuda* || "${BUILD_ENVIRONMENT}" == *rocm* ]]; then
    test_distributed_single_gpu
  fi
  install_torchvision
  test_python_shard "$SHARD_NUMBER"
elif [[ "${BUILD_ENVIRONMENT}" == *-mobile-lightweight-dispatch* ]]; then
  test_libtorch
elif [[ "${TEST_CONFIG}" = docs_test ]]; then
  test_docs_test
elif [[ "${TEST_CONFIG}" == smoke ]]; then
  test_python_smoke
# smoke_gb300 is the GB300 name for the same Blackwell smoke suite as smoke_b200.
elif [[ "${TEST_CONFIG}" == smoke_b200 || "${TEST_CONFIG}" == smoke_gb300 ]]; then
  test_python_smoke_b200
elif [[ "${TEST_CONFIG}" == distributed_rdma ]]; then
  test_distributed_rdma
elif [[ "${TEST_CONFIG}" == smoke_xpu ]]; then
  test_python_smoke_xpu
elif [[ "${TEST_CONFIG}" == dtensor ]]; then
  install_spmd_types
  test_dtensor
elif [[ "${TEST_CONFIG}" == h100_distributed ]]; then
  test_h100_distributed
elif [[ "${TEST_CONFIG}" == "h100-symm-mem" ]]; then
  test_h100_symm_mem
elif [[ "${TEST_CONFIG}" == "h100-fabric" ]]; then
  test_h100_fabric
elif [[ "${TEST_CONFIG}" == "b200-symm-mem" ]]; then
  test_b200_symm_mem
elif [[ "${TEST_CONFIG}" == h100_cutlass_backend ]]; then
  test_h100_cutlass_backend
elif [[ "${TEST_CONFIG}" == gb300_cutlass_backend ]]; then
  test_gb300_cutlass_backend
elif [[ "${TEST_CONFIG}" == native_aot ]]; then
  test_native_aot
elif [[ "${TEST_CONFIG}" == openreg ]]; then
  test_openreg
elif [[ "${TEST_CONFIG}" == "tsan" ]]; then
  test_tsan
else
  install_torchvision
  install_monkeytype
  test_cpuset_num_threads
  test_python
  test_aten
  test_vec_all_types
  test_libtorch
  test_aot_compilation
  test_custom_script_ops
  test_custom_backend
  test_torch_function_benchmark
  test_benchmarks
fi
