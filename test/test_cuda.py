# Owner(s): ["module: cuda"]
# ruff: noqa: F841

import contextlib
import ctypes
import functools
import gc
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
import weakref
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from copy import deepcopy
from itertools import product
from random import randint
from unittest.mock import call, patch

import psutil

import torch
import torch.cuda
import torch.nn as nn
from torch import inf, nan
from torch.cuda._memory_viz import (
    _profile_to_snapshot,
    profile_plot,
    segment_plot,
    segments,
    trace_plot,
)
from torch.testing._internal.autocast_test_lists import AutocastTestLists, TestAutocast
from torch.testing._internal.common_cuda import (
    _create_scaling_case,
    _get_torch_cuda_version,
    BF16X9_API_SUPPORTED,
    blas_library_context,
    CUDA_DEVICE_IS_INTEGRATED,
    gcn_arch_matches,
    has_device_side_assert,
    PLATFORM_SUPPORTS_GREEN_CONTEXT,
    PLATFORM_SUPPORTS_SYSTEM_SCOPE_SPIN_WAIT,
    PLATFORM_SUPPORTS_WORKQUEUE_CONFIG,
    ROCM_VERSION,
    SM89OrLater,
    TEST_CUDNN,
    TEST_MULTIGPU,
    tf32_enabled,
    tf32_off,
    tf32_on,
    tf32_on_and_off,
    with_limited_cuda_memory_on_integrated_device,
)
from torch.testing._internal.common_device_type import (
    has_cusolver,
    has_hipsolver,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyCUDA,
    onlyNativeDeviceTypes,
    skipCUDAIf,
)
from torch.testing._internal.common_optimizers import (
    _get_optim_inputs_including_global_cliquey_kwargs,
    optim_db,
    optims,
    TensorTracker,
)
from torch.testing._internal.common_utils import (
    _restore_fp32_precision,
    _snapshot_fp32_precision,
    cuda_python_error_check,
    decorateIf,
    EXPANDABLE_SEGMENTS,
    freeze_rng_state,
    gcIfJetson,
    get_cycles_per_ms,
    getRocmVersion,
    instantiate_parametrized_tests,
    IS_ARM64,
    IS_FBCODE,
    IS_JETSON,
    IS_LINUX,
    IS_SANDCASTLE,
    IS_WINDOWS,
    IS_X86,
    load_tests,
    MI350_ARCH,
    parametrize,
    recover_orig_fp32_precision,
    requires_cuda_python_bindings,
    run_tests,
    serialTest,
    setBlasBackendsToDefaultFinally,
    skipCUDAMemoryLeakCheckIf,
    skipCUDANonDefaultStreamIf,
    skipIfRocm,
    skipIfRocmArch,
    skipIfRocmVersionInRange,
    skipIfRocmVersionLessThan,
    slowTest,
    subtest,
    TemporaryFileName,
    TEST_CUDA,
    TEST_CUDA_GRAPH,
    TEST_NUMPY,
    TEST_WITH_ROCM,
    TEST_WITH_SLOW,
    TestCase,
)
from torch.utils._triton import has_triton
from torch.utils.checkpoint import checkpoint_sequential
from torch.utils.viz._cycles import observe_tensor_cycles


requiresCppContext = unittest.skipUnless(
    (IS_X86 or IS_ARM64) and IS_LINUX, "cpp contexts are linux x86/aarch64 only"
)

# load_tests from common_utils is used to automatically filter tests for
# sharding on sandcastle. This line silences flake warnings
load_tests = load_tests  # noqa: PLW0127

try:
    import torchvision.models  # noqa: F401

    # from torchvision.models import resnet18

    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
skipIfNoTorchVision = unittest.skipIf(not HAS_TORCHVISION, "no torchvision")

TEST_CUDAMALLOCASYNC = TEST_CUDA and (
    torch.cuda.get_allocator_backend() == "cudaMallocAsync"
)
TEST_CUDA_NATIVE_ALLOCATOR = TEST_CUDA and (
    torch.cuda.get_allocator_backend() == "native"
)
TEST_LARGE_TENSOR = TEST_CUDA
TEST_MEDIUM_TENSOR = TEST_CUDA
TEST_BF16 = False
TEST_PYNVML = (
    torch.cuda._HAS_PYNVML and not IS_JETSON
)  # nvml not fully supported on jetson
if TEST_CUDA:
    TEST_LARGE_TENSOR = torch.cuda.get_device_properties(0).total_memory >= 12e9
    TEST_MEDIUM_TENSOR = torch.cuda.get_device_properties(0).total_memory >= 6e9
    TEST_BF16 = torch.cuda.is_bf16_supported()


def skipIfNonPrimaryRocmPartition(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if TEST_WITH_ROCM and TEST_PYNVML:
            import amdsmi

            handle = torch.cuda._get_amdsmi_handler()
            try:
                kfd_info = amdsmi.amdsmi_get_gpu_kfd_info(handle)
            except (AttributeError, amdsmi.AmdSmiException):
                kfd_info = {}
            partition = kfd_info.get("current_partition_id", 0)
            if isinstance(partition, int) and partition != 0:
                msg = f"no full-GPU amdsmi metrics on partition {partition}"
                raise unittest.SkipTest(msg)
        return fn(self, *args, **kwargs)

    return wrapper


_cycles_per_ms = None

_wait_for_cpu_kernel = None


# Windows ROCm reports a gfx version >= (8, 9) as its capability and took the
# Windows SM89+ skips before SM89OrLater became NVIDIA-only; keep that.
IS_WINDOWS_SM89_OR_ROCM = IS_WINDOWS and bool(SM89OrLater or TEST_WITH_ROCM)


def skip_background_threads_on_windows(f):
    @functools.wraps(f)
    def wrapped(self, **kwargs):
        if IS_WINDOWS_SM89_OR_ROCM and kwargs.get("use_background_threads"):
            raise unittest.SkipTest("using background threads fails on Windows")
        return f(self, **kwargs)

    return wrapped


def skip_unless_blas_library_selectable(backend):
    # Windows ignores the setter; archs without hipBLASLt fall back to hipBLAS.
    with blas_library_context(backend):
        effective = torch.backends.cuda.preferred_blas_library()
    if effective != torch.backends.cuda._BlasBackends[backend]:
        raise unittest.SkipTest(f"cannot select {backend}, BLAS runs on {effective}")


def get_wait_for_cpu_kernel():
    """Returns a compiled CUDA/HIP spin-wait kernel that blocks the GPU stream
    until the host sets a pinned int32 flag to non-zero. On NVIDIA, requires
    SM70+ for the relaxed-system-scope PTX load. On AMD, uses a relaxed
    system-scope atomic load.

    Usage::

        kernel = get_wait_for_cpu_kernel()
        flag = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()
        with torch.cuda.stream(s):
            kernel(grid=(1, 1, 1), block=(1, 1, 1), args=[flag])
        # stream s is now blocked until:
        flag[0] = 1
    """
    global _wait_for_cpu_kernel
    if _wait_for_cpu_kernel is None:
        from torch.cuda import _compile_kernel

        _wait_for_cpu_kernel = _compile_kernel(
            r"""
            __global__ void wait_for_cpu(int *pinned_cpu_flag) {
                int flag = 0;
                do {
            #ifdef __HIP_PLATFORM_AMD__
                    flag = __scoped_atomic_load_n(pinned_cpu_flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            #else
                    asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(flag) : "l"(pinned_cpu_flag) : "memory");
            #endif
                } while (flag == 0);
            }
            """,
            "wait_for_cpu",
        )
    return _wait_for_cpu_kernel


def _check_allocator_settings_on_tear_down(test_case):
    # Regression check: no test in `test_case` should leave the runtime
    # expandable_segments knob mismatched against the suite's env-derived
    # baseline. This should be called in the class's `tearDown` method.
    if TEST_CUDAMALLOCASYNC:
        # _snapshot() intentionally raises on the cudaMallocAsync backend, and
        # expandable_segments does not apply to it.
        return
    md = torch.cuda.memory._snapshot()["allocator_settings"]
    test_case.assertEqual(md["expandable_segments"], EXPANDABLE_SEGMENTS)


@unittest.skipIf(not TEST_WITH_ROCM, "ROCm only")
class TestAmdSmiImport(TestCase):
    def _run_amdsmi_import(
        self,
        amdsmi_source,
        *,
        library_name=None,
        provide_fallback=False,
        provide_requested_library=False,
        provide_loader_library=False,
        provide_sdk_library=False,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            package_dir = os.path.join(tmpdir, "amdsmi")
            os.mkdir(package_dir)
            with open(
                os.path.join(package_dir, "__init__.py"), "w", encoding="utf-8"
            ) as stub:
                stub.write(amdsmi_source)

            env_updates = {}
            env_updates["PYTHONPATH"] = os.pathsep.join(
                path
                for path in (
                    tmpdir,
                    os.path.dirname(os.path.dirname(torch.__file__)),
                    os.environ.get("PYTHONPATH"),
                )
                if path
            )

            library_source = ""
            if any(
                (
                    provide_fallback,
                    provide_requested_library,
                    provide_loader_library,
                    provide_sdk_library,
                )
            ):
                with open("/proc/self/maps", encoding="utf-8") as maps:
                    mapped_libc = (
                        fields[-1]
                        for line in maps
                        if (fields := line.split())
                        and fields[-1].startswith("/")
                        and os.path.basename(fields[-1]).startswith("libc.so")
                        and os.path.isfile(fields[-1])
                    )
                    library_source = next(mapped_libc)

            if library_name is not None:
                library_path = os.path.join(package_dir, library_name)
                env_updates["AMDSMI_TEST_LIBRARY"] = library_path
                if provide_requested_library:
                    os.symlink(library_source, library_path)
            if provide_fallback:
                rocm_home = os.path.join(tmpdir, "rocm")
                os.makedirs(os.path.join(rocm_home, "lib"))
                os.symlink(
                    library_source, os.path.join(rocm_home, "lib", "libamd_smi.so")
                )
                env_updates["ROCM_HOME"] = rocm_home
            if provide_loader_library:
                loader_dir = os.path.join(tmpdir, "loader")
                os.mkdir(loader_dir)
                os.symlink(library_source, os.path.join(loader_dir, "libamd_smi.so"))
                env_updates["LD_LIBRARY_PATH"] = os.pathsep.join(
                    path
                    for path in (loader_dir, os.environ.get("LD_LIBRARY_PATH"))
                    if path
                )
                env_updates["ROCM_HOME"] = ""
                env_updates["ROCM_PATH"] = ""
            # A real _rocm_sdk_core (TheRock wheels) already provides the SDK
            # fallback, and a stub would shadow it during torch's SDK preload.
            if (
                provide_sdk_library
                and importlib.util.find_spec("_rocm_sdk_core") is None
            ):
                sdk_lib_dir = os.path.join(tmpdir, "_rocm_sdk_core", "lib")
                os.makedirs(sdk_lib_dir)
                with open(
                    os.path.join(tmpdir, "_rocm_sdk_core", "__init__.py"),
                    "w",
                    encoding="utf-8",
                ):
                    pass
                os.symlink(
                    library_source,
                    os.path.join(sdk_lib_dir, "libamd_smi.so.99"),
                )

            with patch.dict(os.environ, env_updates):
                return subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import torch; import torch.cuda; "
                        "print(torch.cuda._HAS_AMDSMI); "
                        "print(type(torch.cuda._AMDSMI_ERR).__name__); "
                        "print(torch.cuda._AMDSMI_ERR)",
                    ],
                    capture_output=True,
                    cwd=tmpdir,
                    text=True,
                    timeout=90,
                )

    @unittest.skipIf(not IS_LINUX, "requires /proc/self/maps and ELF shared libraries")
    def test_amdsmi_versioned_library_path_is_preserved(self):
        proc = self._run_amdsmi_import(
            """\
import ctypes
import os

ctypes.CDLL(os.environ["AMDSMI_TEST_LIBRARY"])
""",
            library_name="libamd_smi.so.27",
            provide_fallback=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.splitlines()[:2], ["False", "OSError"])
        self.assertIn("libamd_smi.so.27", proc.stdout)

    @unittest.skipIf(not IS_LINUX, "requires /proc/self/maps and ELF shared libraries")
    def test_amdsmi_explicit_unversioned_path_is_redirected(self):
        proc = self._run_amdsmi_import(
            """\
import ctypes
import os
from pathlib import Path

library = ctypes.CDLL(Path(os.environ["AMDSMI_TEST_LIBRARY"]))
if os.fspath(library._name) == os.environ["AMDSMI_TEST_LIBRARY"]:
    raise RuntimeError("explicit unversioned path was not redirected")
""",
            library_name="libamd_smi.so",
            provide_fallback=True,
            provide_requested_library=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.splitlines()[:2], ["True", "NoneType"])

    @unittest.skipIf(not IS_LINUX, "requires /proc/self/maps and ELF shared libraries")
    def test_amdsmi_bare_unversioned_path_uses_loader_first(self):
        proc = self._run_amdsmi_import(
            """\
import ctypes

library = ctypes.CDLL("libamd_smi.so")
if library._name != "libamd_smi.so":
    raise RuntimeError(f"bare request redirected to {library._name}")
""",
            provide_loader_library=True,
            provide_sdk_library=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.splitlines()[:2], ["True", "NoneType"])

    def test_amdsmi_undefined_symbol_does_not_abort_torch_import(self):
        proc = self._run_amdsmi_import(
            'raise AttributeError("libamd_smi.so: undefined symbol: test_symbol")\n'
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.splitlines()[:2], ["False", "AttributeError"])
        self.assertIn("undefined symbol: test_symbol", proc.stdout)

    def test_amdsmi_unrelated_attribute_error_propagates(self):
        proc = self._run_amdsmi_import(
            'raise AttributeError("unexpected amdsmi package failure")\n'
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("unexpected amdsmi package failure", proc.stderr)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCuda(TestCase):
    _do_cuda_memory_leak_check = True
    _do_cuda_non_default_stream = True
    FIFTY_MIL_CYCLES = 50000000

    def setUp(self):
        super().setUp()

    def tearDown(self):
        super().tearDown()

    @property
    def expandable_segments(self):
        return EXPANDABLE_SEGMENTS

    def test_embedding_renorm_negative_indices(self):
        indices = torch.arange(-32, 32, dtype=torch.int32).repeat(8).reshape(32, 16)
        weight = torch.full((1000, 64), 0.01)
        weight[torch.arange(968, 1000)] = 1.0
        weight[torch.arange(0, 32)] = 1.0

        expected = torch.ops.aten.embedding_renorm_.default(
            weight.clone(), indices, 1.0, 1.0
        )
        actual = torch.ops.aten.embedding_renorm_.default(
            weight.cuda(), indices.cuda(), 1.0, 1.0
        )

        self.assertEqual(actual.cpu(), expected, rtol=1e-4, atol=1e-6)

    def test_pinned_memory_with_cudaregister(self):
        try:
            torch.cuda.memory._set_allocator_settings(
                "pinned_use_cuda_host_register:True,pinned_num_register_threads:8"
            )
            t = torch.ones(20)
            self.assertFalse(t.is_pinned())
            try:
                pinned_t = torch.ones(1 << 21).pin_memory()
                self.assertTrue(pinned_t.is_pinned())
                pinned_t = torch.ones(1 << 24).pin_memory()
                self.assertTrue(pinned_t.is_pinned())
            except RuntimeError as e:
                # Some GPUs don't support same address space on host and device side
                pass
        finally:
            torch.cuda.memory._set_allocator_settings(
                "pinned_use_cuda_host_register:False"
            )

    def test_pinned_memory_with_cudaregister_multithread(self):
        num_threads = 4
        threads = [
            threading.Thread(target=self.test_pinned_memory_with_cudaregister)
            for t in range(num_threads)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    @serialTest()
    def test_host_memory_stats(self):
        # Helper functions
        def empty_stats():
            return {
                "allocated_bytes.allocated": 0,
                "allocated_bytes.current": 0,
                "allocated_bytes.freed": 0,
                "allocated_bytes.peak": 0,
                "allocations.allocated": 0,
                "allocations.current": 0,
                "allocations.freed": 0,
                "allocations.peak": 0,
                "host_alloc_time.count": 0,
                "host_free_time.count": 0,
                "num_host_alloc": 0,
                "num_host_free": 0,
                "active_bytes.allocated": 0,
                "active_bytes.current": 0,
                "active_bytes.freed": 0,
                "active_bytes.peak": 0,
                "active_requests.allocated": 0,
                "active_requests.current": 0,
                "active_requests.freed": 0,
                "active_requests.peak": 0,
            }

        # Deltas from baseline captured after cleanup (not absolute totals), so
        # ordering against other tests cannot leave host stats in a broken state.
        baseline = {}

        def check_stats(expected):
            stats = torch.cuda.host_memory_stats()
            for k, v in expected.items():
                want = baseline[k] + v
                actual = stats[k]
                if actual != want:
                    print(
                        f"key: {k}, baseline: {baseline[k]}, delta: {v}, "
                        f"want: {want}, got: {actual}"
                    )
                self.assertEqual(actual, want)

        # Setup the test cleanly
        alloc1 = 10
        alloc1_aligned = 16
        alloc2 = 20
        alloc2_aligned = 32
        expected = empty_stats()

        gc.collect()
        torch._C._host_emptyCache()
        torch.cuda.reset_peak_host_memory_stats()
        torch.cuda.reset_accumulated_host_memory_stats()
        baseline.update(torch.cuda.host_memory_stats())

        check_stats(expected)

        # Make first allocation and check stats
        t1 = torch.ones(alloc1 * 1024, pin_memory=True)
        self.assertTrue(t1.is_pinned())
        for prefix in ["active_requests", "allocations"]:
            for suffix in ["allocated", "current", "peak"]:
                expected[prefix + "." + suffix] += 1

        allocation_size1 = alloc1_aligned * 1024 * 4
        for prefix in ["allocated_bytes", "active_bytes"]:
            for suffix in ["allocated", "current", "peak"]:
                expected[prefix + "." + suffix] += allocation_size1

        expected["num_host_alloc"] += 1
        expected["host_alloc_time.count"] += 1

        check_stats(expected)

        # Make second allocation and check stats
        t2 = torch.ones(alloc2 * 1024, pin_memory=True)
        self.assertTrue(t2.is_pinned())
        for prefix in ["active_requests", "allocations"]:
            for suffix in ["allocated", "current", "peak"]:
                expected[prefix + "." + suffix] += 1

        allocation_size2 = alloc2_aligned * 1024 * 4
        for prefix in ["allocated_bytes", "active_bytes"]:
            for suffix in ["allocated", "current", "peak"]:
                expected[prefix + "." + suffix] += allocation_size2

        expected["num_host_alloc"] += 1
        expected["host_alloc_time.count"] += 1

        check_stats(expected)

        # Empty cache and check stats
        torch._C._host_emptyCache()

        check_stats(expected)

        # Finally, check the reset of peak and accumulated stats
        torch.cuda.reset_peak_host_memory_stats()
        torch.cuda.reset_accumulated_host_memory_stats()

        expected = empty_stats()

    @serialTest()
    def test_host_memory_stats_active_after_free_no_events(self):
        """Regression test for free()'s no-events fast path.

        When a pinned tensor is freed without any CUDA stream having been
        recorded against its block (i.e. it was never used as the source of
        an async H2D copy), the allocator pushes the block back onto the
        free list directly. That path must decrement active_requests.current
        and active_bytes.current; otherwise the counters grow monotonically
        on every plain pin-and-drop cycle even though the underlying memory
        is correctly recycled.

        Two cycles exercise both alloc paths: the first triggers a new slab
        via add_allocated_block, the second reuses the cached block via
        get_free_block.
        """
        # host_memory_stats() returns an empty dict until the host caching
        # allocator has been initialized; force init so the stat keys exist
        # regardless of test ordering.
        torch.cuda.init()
        gc.collect()
        torch._C._host_emptyCache()
        torch.cuda.reset_peak_host_memory_stats()
        torch.cuda.reset_accumulated_host_memory_stats()
        baseline = torch.cuda.host_memory_stats()

        for _ in range(2):
            t = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)
            self.assertTrue(t.is_pinned())
            del t
            gc.collect()
            stats = torch.cuda.host_memory_stats()
            self.assertEqual(
                stats["active_bytes.current"],
                baseline["active_bytes.current"],
                "active_bytes.current should return to its baseline after a "
                "pin-and-drop cycle.",
            )
            self.assertEqual(
                stats["active_requests.current"],
                baseline["active_requests.current"],
                "active_requests.current should return to its baseline after a "
                "pin-and-drop cycle.",
            )

    @serialTest()
    def test_host_memory_stats_active_after_event_drain(self):
        """Regression test for the event-drain path through empty_cache.

        When a pinned block is used as the source of a non_blocking H2D copy
        and then freed, the block sits on the events queue until
        process_events_for_specific_size drains it. That function takes a
        size parameter that is -1 when invoked from process_events (the
        all-sizes case, reached via _host_emptyCache). The decrement of
        active_bytes_bucket_stats must use the block's actual size, not the
        -1 parameter, otherwise active_bytes.current is incremented by 1
        byte per drained event and active_bytes.freed goes negative.
        """
        torch.cuda.init()
        gc.collect()
        torch._C._host_emptyCache()
        torch.cuda.reset_peak_host_memory_stats()
        torch.cuda.reset_accumulated_host_memory_stats()
        baseline = torch.cuda.host_memory_stats()

        for _ in range(2):
            t = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)
            t.cuda(non_blocking=True)
            del t
            gc.collect()
            # free() records the reuse-safety event when t is destroyed.
            # Synchronize after destruction so the event is complete before draining it.
            torch.cuda.synchronize()
            # Drain via process_events_for_specific_size(-1, ...).
            torch._C._host_emptyCache()

            stats = torch.cuda.host_memory_stats()
            self.assertEqual(
                stats["active_bytes.current"],
                baseline["active_bytes.current"],
                "active_bytes.current should return to its baseline after "
                "empty_cache drains the events queue.",
            )
            self.assertEqual(
                stats["active_requests.current"],
                baseline["active_requests.current"],
                "active_requests.current should return to its baseline after drain.",
            )
            self.assertGreaterEqual(
                stats["active_bytes.freed"],
                0,
                "active_bytes.freed must be non-negative; a negative value "
                "means the drain decremented by the wrong size.",
            )
            self.assertGreaterEqual(
                stats["active_requests.freed"],
                0,
                "active_requests.freed must be non-negative.",
            )

    def test_pinned_memory_empty_cache(self):
        try:
            for alloc_settings in (True, False):
                torch.cuda.memory._set_allocator_settings(
                    f"pinned_use_cuda_host_register:{alloc_settings}"
                )
                try:
                    t = torch.ones(1024 * 1024, pin_memory=True)
                    self.assertTrue(t.is_pinned())
                    del t
                    torch._C._host_emptyCache()
                except RuntimeError as e:
                    # Some GPUs don't support same address space on host and device side
                    pass
        finally:
            torch.cuda.memory._set_allocator_settings(
                "pinned_use_cuda_host_register:False"
            )

    # Pinned allocator background thread does not shut down cleanly on Windows
    # Python process hangs
    @unittest.skipIf(IS_WINDOWS_SM89_OR_ROCM, "Fails on windows with SM89+")
    def test_pinned_memory_use_background_threads(self):
        script = """
import torch

torch.cuda.memory._set_allocator_settings(
    f"pinned_use_background_threads:True"
)
t = torch.ones(1024 * 1024, pin_memory=True)
print(t.is_pinned())
"""
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True)
        self.assertEqual(proc.returncode, 0)

    def test_cudart_register(self):
        t = torch.ones(20)
        self.assertFalse(t.is_pinned())
        cudart = torch.cuda.cudart()
        r = cudart.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
        self.assertEqual(r, 0)
        self.assertTrue(t.is_pinned())
        r = cudart.cudaHostUnregister(t.data_ptr())
        self.assertEqual(r, 0)
        self.assertFalse(t.is_pinned())

    def test_memory_allocation(self):
        gc.collect()
        torch.cuda.empty_cache()
        mem = None
        size = 1
        prev = 0
        try:
            prev = torch.cuda.memory_allocated()
            mem = torch.cuda.caching_allocator_alloc(size)
            self.assertGreater(torch.cuda.memory_allocated(), prev)
        finally:
            if mem is not None:
                torch.cuda.caching_allocator_delete(mem)
                self.assertEqual(torch.cuda.memory_allocated(), prev)

    def test_caching_allocator_alloc_negative_size(self):
        with self.assertRaisesRegex(ValueError, "Invalid memory size"):
            torch.cuda.memory.caching_allocator_alloc(-1024)

    def test_memory_metadata_supported(self):
        # The native caching allocator records user metadata; cudaMallocAsync
        # (and pluggable allocators) do not.
        self.assertEqual(
            torch._C._cuda_memoryMetadataSupported(), not TEST_CUDAMALLOCASYNC
        )

    def test_memory_metadata_unsupported_backend_is_noop(self):
        if torch._C._cuda_memoryMetadataSupported():
            self.skipTest("backend supports user metadata")
        # On backends without metadata support, set is a best-effort no-op
        # (warns once) and get always returns ""; neither raises.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.cuda.memory._set_memory_metadata("metadata test")
        self.assertEqual(torch.cuda.memory._get_memory_metadata(), "")

    def test_memory_metadata_dict(self):
        if not torch._C._cuda_memoryMetadataSupported():
            self.skipTest("backend does not support user metadata")
        try:
            # dicts are serialized to compact JSON; get returns the string form
            torch.cuda.memory._set_memory_metadata({"step": 3, "phase": "fwd"})
            got = torch.cuda.memory._get_memory_metadata()
            self.assertEqual(json.loads(got), {"step": 3, "phase": "fwd"})
            # get/set round-trips the string form unchanged
            torch.cuda.memory._set_memory_metadata(got)
            self.assertEqual(torch.cuda.memory._get_memory_metadata(), got)
            with self.assertRaises(TypeError):
                torch.cuda.memory._set_memory_metadata({"bad": object()})
        finally:
            torch.cuda.memory._set_memory_metadata("")

    def test_memory_stats(self):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        prev_allocated = torch.accelerator.memory_allocated()
        prev_reserved = torch.accelerator.memory_reserved()
        prev_max_allocated = torch.accelerator.max_memory_allocated()
        prev_max_reserved = torch.accelerator.max_memory_reserved()
        self.assertEqual(prev_allocated, prev_max_allocated)
        self.assertEqual(prev_reserved, prev_max_reserved)
        # Activate 1kB memory
        prev_active_current = torch.accelerator.memory_stats()[
            "active_bytes.all.current"
        ]
        tmp = torch.randn(256, device="cuda")
        # Detect if the current active memory is 1kB
        self.assertEqual(
            torch.accelerator.memory_stats()["active_bytes.all.current"],
            1024 + prev_active_current,
        )
        self.assertEqual(torch.accelerator.memory_stats()["active_bytes.all.freed"], 0)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        self.assertEqual(
            torch.accelerator.memory_stats()["active_bytes.all.current"],
            prev_active_current,
        )
        self.assertEqual(
            torch.accelerator.memory_stats()["active_bytes.all.freed"], 1024
        )
        torch.accelerator.reset_peak_memory_stats()
        self.assertEqual(torch.accelerator.max_memory_allocated(), prev_max_allocated)
        self.assertEqual(torch.accelerator.max_memory_reserved(), prev_max_reserved)

    def test_check_error(self):
        # Assert this call doesn't raise.
        torch.cuda.check_error(0)

        with self.assertRaisesRegex(
            torch.cuda.CudaError, "out of memory|hipErrorOutOfMemory"
        ):
            torch.cuda.check_error(2)

    def test_cuda_get_device_name(self):
        # Testing the behaviour with None as an argument
        current_device = torch.cuda.current_device()
        current_device_name = torch.cuda.get_device_name(current_device)
        device_name_None = torch.cuda.get_device_name(None)
        self.assertEqual(current_device_name, device_name_None)

        # Testing the behaviour for No argument
        device_name_no_argument = torch.cuda.get_device_name()
        self.assertEqual(current_device_name, device_name_no_argument)

    def test_cuda_get_device_capability(self):
        # Testing the behaviour with None as an argument
        current_device = torch.cuda.current_device()
        current_device_capability = torch.cuda.get_device_capability(current_device)
        device_capability_None = torch.cuda.get_device_capability(None)
        self.assertEqual(current_device_capability, device_capability_None)

        # Testing the behaviour for No argument
        device_capability_no_argument = torch.cuda.get_device_capability()
        self.assertEqual(current_device_capability, device_capability_no_argument)

    def test_cuda_get_device_properties(self):
        # Testing the behaviour with None as an argument
        current_device = torch.cuda.current_device()
        current_device_properties = torch.cuda.get_device_properties(current_device)
        device_properties_None = torch.cuda.get_device_properties(None)
        self.assertEqual(current_device_properties, device_properties_None)

        # Testing the behaviour for No argument
        device_properties_no_argument = torch.cuda.get_device_properties()
        self.assertEqual(current_device_properties, device_properties_no_argument)

    @skipIfRocmVersionLessThan((6, 0))
    def test_cuda_shared_memory_per_block_optin(self):
        props = torch.cuda.get_device_properties()
        self.assertTrue(hasattr(props, "shared_memory_per_block_optin"))
        # The opt-in limit can never be below the default one.
        self.assertGreaterEqual(
            props.shared_memory_per_block_optin, props.shared_memory_per_block
        )

    def test_cuda_xcc_count(self):
        reported = TEST_WITH_ROCM and getRocmVersion() >= (7, 0)
        for device in range(torch.cuda.device_count()):
            xcc_count = torch.cuda.get_device_properties(device).xcc_count
            if not reported:
                self.assertIsNone(xcc_count)
            else:
                self.assertIsInstance(xcc_count, int)
                self.assertGreaterEqual(xcc_count, 1)

    @unittest.skipIf(
        IS_JETSON, "oom reporting has issues on jetson igx due to partial nvml support"
    )
    @serialTest()
    @with_limited_cuda_memory_on_integrated_device(128)
    def test_out_of_memory(self):
        tensor = torch.zeros(1024, device="cuda")

        oom_regex = (
            "would exceed allowed memory"
            if TEST_CUDAMALLOCASYNC
            else f"Tried to allocate 800000000.00 GiB. GPU {tensor.device.index} has a total capacity of"
        )
        with self.assertRaisesRegex(RuntimeError, oom_regex):
            torch.empty(1024 * 1024 * 1024 * 800000000, dtype=torch.int8, device="cuda")

        with self.assertRaisesRegex(
            RuntimeError, "Tried to allocate more than 1EB memory"
        ):
            torch.empty(
                1024 * 1024 * 1024 * 8000000000, dtype=torch.int8, device="cuda"
            )

        # ensure out of memory error doesn't disturb subsequent kernel
        tensor.fill_(1)
        self.assertTrue((tensor == 1).all())

    # CUDA memory allocations on windows do not OOM on rtx even when they cross allowed memory
    # Skip test until this is investigated
    @unittest.skipIf(IS_WINDOWS_SM89_OR_ROCM, "Fails on windows with SM89+")
    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC or IS_JETSON, "Segmentation fault (core dumped)"
    )
    # On MI350 (gfx950) allocating ~1.02x of the reported free memory does not
    # raise an OOM RuntimeError, so the assertRaisesRegex below fails.
    @skipIfRocmArch(MI350_ARCH)
    @serialTest()
    @with_limited_cuda_memory_on_integrated_device(128)
    def test_out_of_memory_retry(self):
        torch.cuda.empty_cache()
        available_memory = torch.cuda.mem_get_info(0)[0]
        if CUDA_DEVICE_IS_INTEGRATED:
            available_memory = min(available_memory, 128 * 1024**2)
        oom_regex = (
            "would exceed allowed memory"
            if TEST_CUDAMALLOCASYNC
            else "Tried to allocate"
        )
        size = int(available_memory * 0.51)
        a = torch.empty(size, dtype=torch.int8, device="cuda")
        with self.assertRaisesRegex(RuntimeError, oom_regex):
            b = torch.empty(size, dtype=torch.int8, device="cuda")
        del a
        b = torch.empty(size, dtype=torch.int8, device="cuda")
        del b
        # We used a lot of memory here, clean up so we don't affect other tests too much
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC or EXPANDABLE_SEGMENTS,
        "the OOM log is specific to the native allocator's cudaMalloc path",
    )
    @unittest.skipIf(
        IS_FBCODE or IS_SANDCASTLE, "glog may route c10 logs away from stderr"
    )
    # Same platform skips as test_out_of_memory_retry above: Windows/SM89+ does
    # not reliably OOM past the free memory, Jetson segfaults on this pattern.
    @unittest.skipIf(IS_WINDOWS_SM89_OR_ROCM, "Fails on windows with SM89+")
    @unittest.skipIf(IS_JETSON, "Segmentation fault (core dumped)")
    @serialTest()
    def test_oom_retry_message_logged_at_info(self):
        # Regression test for #193195: the alloc_block OOM message fires on
        # every failed cudaMalloc attempt, including the one before the
        # release-and-retry, but at INFO level, so it is silent at the default
        # WARNING log level and visible with TORCH_CPP_LOG_LEVEL=INFO. The
        # message is written by C++ straight to stderr, so run the scenario in
        # a subprocess and inspect its stderr. Requesting twice the device's
        # memory makes cudaMalloc fail on the first attempt and on the retry
        # without filling the GPU, so the test does not depend on how much
        # memory the driver will actually hand out.
        marker = "memory allocation failed with OOM"
        retry_script = """\
import torch
total = torch.cuda.get_device_properties(0).total_memory
try:
    torch.empty(2 * total, dtype=torch.uint8, device="cuda")
except torch.OutOfMemoryError:
    pass
else:
    raise AssertionError("allocating twice the device memory did not fail")
if torch.cuda.memory_stats()["num_alloc_retries"] < 1:
    raise AssertionError("allocation did not exercise the release-and-retry path")
print("RETRIED")
"""
        for level, expect_message in (("WARNING", False), ("INFO", True)):
            proc = subprocess.run(
                [sys.executable, "-c", retry_script],
                capture_output=True,
                text=True,
                timeout=120,
                env={**os.environ, "TORCH_CPP_LOG_LEVEL": level},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("RETRIED", proc.stdout)
            if expect_message:
                # Once for the first attempt and once for the retry.
                self.assertGreaterEqual(proc.stderr.count(marker), 2, proc.stderr)
            else:
                self.assertNotIn(marker, proc.stderr)

    @serialTest()
    @unittest.skipIf(
        IS_JETSON, "oom reporting has issues on jetson igx due to partial nvml support"
    )
    def test_set_per_process_memory_fraction(self):
        torch.cuda.empty_cache()
        orig = torch.cuda.get_per_process_memory_fraction(0)
        torch.cuda.reset_peak_memory_stats(0)
        try:
            # test invalid fraction value.
            with self.assertRaisesRegex(TypeError, "Invalid type"):
                torch.cuda.set_per_process_memory_fraction(1)
            with self.assertRaisesRegex(ValueError, "Invalid fraction value"):
                torch.cuda.set_per_process_memory_fraction(-0.1)
            with self.assertRaisesRegex(ValueError, "Invalid fraction value"):
                torch.cuda.set_per_process_memory_fraction(2.0)

            tensor = torch.zeros(1024, device="cuda")
            torch.cuda.empty_cache()
            total_memory = torch.cuda.get_device_properties(0).total_memory
            # Keep the limit small so the test does not depend on how much of
            # the device other processes are holding.
            budget = 128 * 1024**2 if CUDA_DEVICE_IS_INTEGRATED else 1024**3
            fraction = (torch.cuda.memory_reserved() + budget) / total_memory
            torch.cuda.set_per_process_memory_fraction(fraction, 0)

            # Test that an allocation just below the limit is allowed.
            application = (
                int(total_memory * fraction)
                - torch.cuda.max_memory_reserved()
                - 4 * 1024**2
            )
            tmp_tensor = torch.empty(application, dtype=torch.int8, device="cuda")
            del tmp_tensor
            torch.cuda.empty_cache()

            application = int(total_memory * fraction)
            # It will OOM when trying to allocate the full limit.
            oom_regex = (
                "would exceed allowed memory"
                if TEST_CUDAMALLOCASYNC
                else "out of memory"
            )
            with self.assertRaisesRegex(RuntimeError, oom_regex):
                torch.empty(application, dtype=torch.int8, device="cuda")

            # ensure out of memory error doesn't disturb subsequent kernel
            tensor.fill_(1)
            self.assertTrue((tensor == 1).all())
        finally:
            torch.cuda.set_per_process_memory_fraction(orig, 0)

    @unittest.skipIf(
        IS_JETSON, "oom reporting has issues on jetson igx due to partial nvml support"
    )
    @serialTest()
    def test_get_per_process_memory_fraction(self):
        # get the initial memory fraction
        init_fraction = torch.cuda.get_per_process_memory_fraction()

        # set and get the limiting cases
        torch.cuda.set_per_process_memory_fraction(1.0)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), 1.0)
        torch.cuda.set_per_process_memory_fraction(0.0)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), 0.0)

        # test a few random cases
        for val in torch.rand(3):
            torch.cuda.set_per_process_memory_fraction(float(val))
            self.assertEqual(torch.cuda.get_per_process_memory_fraction(), float(val))

        # restore the initial memory fraction
        torch.cuda.set_per_process_memory_fraction(init_fraction)

    def test_uuid(self):
        uuid = torch.cuda.get_device_properties(0).uuid
        self.assertEqual(len(str(uuid)), 36)  # xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
        self.assertEqual(len(uuid.bytes), 16)

    def test_copy_non_blocking(self):
        def _test_copy_non_blocking(a, b):
            event = torch.cuda.Event()
            a.copy_(b, non_blocking=True)
            event.record()
            event.synchronize()
            self.assertEqual(a, b)

        # 10MB copies
        x = torch.ones(10000000, dtype=torch.uint8).cuda()
        y = torch.zeros(10000000, dtype=torch.uint8).pin_memory()
        _test_copy_non_blocking(x, y)

        x = torch.zeros(10000000, dtype=torch.uint8).pin_memory()
        y = torch.ones(10000000, dtype=torch.uint8).cuda()
        _test_copy_non_blocking(x, y)

        # Test the case where the pinned data_ptr is not equal to the storage data_ptr.
        x_base = torch.zeros(10000000, dtype=torch.uint8).pin_memory()
        x = x_base[1:]
        self.assertTrue(x.is_pinned())
        self.assertTrue(x_base.is_pinned())
        self.assertNotEqual(x_base.data_ptr(), x.data_ptr())
        self.assertEqual(x_base.storage().data_ptr(), x.storage().data_ptr())
        y = torch.ones(10000000 - 1, dtype=torch.uint8).cuda()
        _test_copy_non_blocking(x, y)

    def test_storage_copy_releases_gil_during_blocking_cuda_to_cpu(self):
        # UntypedStorage.copy_ should release the GIL around the native copy,
        # matching Tensor.copy_, so other Python threads can run while a
        # blocking CUDA->CPU copy waits on prior GPU work. See #200410.
        src = torch.ones(1, dtype=torch.uint8, device="cuda")
        dst = torch.empty(1, dtype=torch.uint8)
        torch.cuda.synchronize()

        def count_heartbeats(copy_fn):
            beats = []
            stop = threading.Event()

            def heartbeat():
                while not stop.is_set():
                    beats.append(time.perf_counter())
                    time.sleep(0.001)

            thread = threading.Thread(target=heartbeat)
            thread.start()
            try:
                # Long enough for 12+ heartbeats even where time.sleep rounds
                # up to the 15.6 ms Windows timer tick (Python < 3.11).
                torch.cuda._sleep(int(200 * get_cycles_per_ms()))
                start = time.perf_counter()
                copy_fn()
                end = time.perf_counter()
            finally:
                stop.set()
                thread.join()
            return sum(start < t < end for t in beats)

        storage_beats = count_heartbeats(
            lambda: dst.untyped_storage().copy_(src.untyped_storage(), False)
        )
        self.assertEqual(dst, src.cpu())
        # With the GIL held, ~1 heartbeat lands during the wait; with the GIL
        # released, Tensor.copy_ gets 40 or more. Require several heartbeats
        # so a regression to holding the GIL fails the test.
        self.assertGreaterEqual(storage_beats, 5)

    def test_copy_non_blocking_type_conversion(self):
        a = torch.ones(1, device="cuda")
        b = torch.zeros(1, device="cpu", pin_memory=True)
        c = torch.empty(1, device="cuda", dtype=torch.long)
        torch.cuda._sleep(int(100 * get_cycles_per_ms()))
        b.copy_(a, non_blocking=True)
        c.copy_(b, non_blocking=True)
        self.assertEqual(a, c, exact_dtype=False)

    @serialTest()
    def test_to_non_blocking(self):
        stream = torch.cuda.current_stream()

        def _test_to_non_blocking(a, non_blocking, dst):
            torch.cuda.synchronize()
            # Pushes an 0.1 second spin to stream so if the copy is non blocking,
            # stream will almost surely be active when we query().
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            b = a.to(device=dst, non_blocking=non_blocking)
            self.assertEqual(stream.query(), not non_blocking)
            stream.synchronize()
            self.assertEqual(a, b)
            self.assertTrue(b.is_pinned() == (non_blocking and dst == "cpu"))

        for dst, try_non_blocking in product(("cuda", "cpu"), (True, False)):
            # Creates source on the opposite device from destination.
            src = torch.randn(
                1000000,
                device="cuda" if dst == "cpu" else "cpu",
                pin_memory=dst == "cuda",
            )
            _test_to_non_blocking(src, try_non_blocking, dst)

    def test_to_cpu_blocking_by_default(self):
        src = torch.randn(1000000, device="cuda")
        torch.cuda.synchronize()
        torch.cuda._sleep(int(100 * get_cycles_per_ms()))
        dst = src.to(device="cpu")
        self.assertEqual(torch.cuda.current_stream().query(), True)
        self.assertEqual(src, dst)
        self.assertFalse(dst.is_pinned())

    def test_serialization_array_with_storage(self):
        x = torch.randn(5, 5).cuda()
        y = torch.IntTensor(2, 5).fill_(0).cuda()
        q = [x, y, x, y.storage()]
        with tempfile.NamedTemporaryFile() as f:
            torch.save(q, f)
            f.seek(0)
            q_copy = torch.load(f)
        self.assertEqual(q_copy, q, atol=0, rtol=0)
        q_copy[0].fill_(5)
        self.assertEqual(q_copy[0], q_copy[2], atol=0, rtol=0)
        self.assertTrue(isinstance(q_copy[0], torch.cuda.FloatTensor))
        self.assertTrue(isinstance(q_copy[1], torch.cuda.IntTensor))
        self.assertTrue(isinstance(q_copy[2], torch.cuda.FloatTensor))
        self.assertTrue(isinstance(q_copy[3], torch.storage.TypedStorage))
        self.assertTrue(isinstance(q_copy[3]._untyped_storage, torch.UntypedStorage))
        q_copy[1].fill_(10)
        self.assertEqual(q_copy[3], torch.cuda.IntStorage(10).fill_(10))

    @unittest.skipIf(
        IS_WINDOWS_SM89_OR_ROCM, "preferred_blas_library not supported on Windows"
    )
    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Does not work in fbcode yet")
    @setBlasBackendsToDefaultFinally
    def test_preferred_blas_library_settings(self):
        def _check_default():
            default = torch.backends.cuda.preferred_blas_library()
            if torch.version.cuda:
                # CUDA logic is easy, it's always cublas
                self.assertTrue(default == torch._C._BlasBackend.Cublas)
            else:
                # ROCm logic is less so, it's cublaslt for some Instinct, cublas for all else
                # Mirror CUDAHooks::getHipblasltPreferredArchs in CUDAHooks.cpp
                archs = ["gfx90a", "gfx942"]
                if ROCM_VERSION >= (6, 4):
                    archs.extend(["gfx1200", "gfx1201"])
                if ROCM_VERSION >= (7, 0):
                    archs.append("gfx950")
                if ROCM_VERSION >= (7, 13):
                    archs.extend(["gfx1100", "gfx1101", "gfx1151"])
                if ROCM_VERSION >= (10, 3):
                    archs.extend(["gfx1170", "gfx1171"])
                archs.extend(["gfx1250", "gfx1250-strict"])
                # blasDefaultBackend() only prefers hipblaslt when every visible
                # device matches, so device 0 alone is not enough.
                gcn_arch_names = [
                    torch.cuda.get_device_properties(i).gcnArchName
                    for i in range(torch.cuda.device_count())
                ]
                hipblaslt_preferred = all(
                    any(gcn_arch_matches(name, arch) for arch in archs)
                    for name in gcn_arch_names
                )
                if hipblaslt_preferred:
                    self.assertTrue(default == torch._C._BlasBackend.Cublaslt)
                else:
                    self.assertTrue(default == torch._C._BlasBackend.Cublas)

        _check_default()
        # "Default" can be set but is immediately reset internally to the actual default value.
        self.assertTrue(
            torch.backends.cuda.preferred_blas_library("default")
            != torch._C._BlasBackend.Default
        )
        _check_default()
        self.assertTrue(
            torch.backends.cuda.preferred_blas_library("cublas")
            == torch._C._BlasBackend.Cublas
        )
        self.assertTrue(
            torch.backends.cuda.preferred_blas_library("hipblas")
            == torch._C._BlasBackend.Cublas
        )
        # check bad strings
        with self.assertRaisesRegex(
            RuntimeError,
            "Unknown input value. Choose from: default, cublas, hipblas, cublaslt, hipblaslt, ck.",
        ):
            torch.backends.cuda.preferred_blas_library("unknown")
        # check bad input type
        with self.assertRaisesRegex(RuntimeError, "Unknown input value type."):
            torch.backends.cuda.preferred_blas_library(1.0)
        # check env var override
        custom_envs = [
            ({"TORCH_BLAS_PREFER_CUBLASLT": "1"}, "_BlasBackend.Cublaslt"),
            ({"TORCH_BLAS_PREFER_HIPBLASLT": "1"}, "_BlasBackend.Cublaslt"),
            ({"TORCH_BLAS_PREFER_CUBLASLT": "0"}, "_BlasBackend.Cublas"),
            ({"TORCH_BLAS_PREFER_HIPBLASLT": "0"}, "_BlasBackend.Cublas"),
        ]
        test_script = "import torch;print(torch.backends.cuda.preferred_blas_library())"
        for env_config, expected in custom_envs:
            env = os.environ.copy()
            for key, value in env_config.items():
                env[key] = value
            r = (
                subprocess.check_output([sys.executable, "-c", test_script], env=env)
                .decode("ascii")
                .strip()
            )
            self.assertEqual(expected, r)

        # explicitly check default when no env vars are set
        if not any(
            os.environ.get(v)
            for v in ("TORCH_BLAS_PREFER_CUBLASLT", "TORCH_BLAS_PREFER_HIPBLASLT")
        ):
            torch.backends.cuda.preferred_blas_library("default")
            _check_default()

    @unittest.skipIf(
        not has_cusolver() and (not has_hipsolver()), "cuSOLVER/hipSOLVER not available"
    )
    def test_current_solver_handle(self):
        if not has_cusolver() and not has_hipsolver():
            self.skipTest("cuSOLVER/hipSOLVER not available")
        try:
            handle = torch.cuda.current_solver_handle()
        except RuntimeError as err:
            msg = str(err)
            if (
                "CurrentCUDASolverDnHandle" in msg
                or "libtorch_cuda_linalg.so" in msg
                or "libtorch_hip_linalg.so" in msg
            ):
                self.skipTest(f"cuSOLVER handle is unavailable in this build: {err}")
            raise
        self.assertIsInstance(handle, int)
        self.assertNotEqual(handle, 0)

    @unittest.skipIf(
        IS_WINDOWS_SM89_OR_ROCM, "preferred_blas_library not supported on Windows"
    )
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled for async")
    @serialTest()
    @blas_library_context("cublas")
    def test_cublas_workspace_explicit_allocation(self):
        a = torch.randn(7, 7, device="cuda", requires_grad=False)
        if torch.version.hip:
            default_workspace_size = 1024 * 32 * 1024  # :1024:32  32MiB
            # different size (128 MiB) expected on MI300 GPU
            gcn_arch = str(
                torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
            )
            if gcn_arch in ["gfx942", "gfx950", "gfx1250", "gfx1250-strict"]:
                default_workspace_size = 1024 * 128 * 1024  # :1024:128
        else:
            default_workspace_size = (
                4096 * 2 * 1024 + 16 * 8 * 1024
            )  # :4096:2:16:8  8MiB
            # different size (32 MiB) expected on Hopper/Blackwell GPU
            if torch.cuda.get_device_capability()[0] in (9, 10, 11, 12):
                default_workspace_size = 4096 * 8 * 1024

        def check_workspace_size(inp):
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.synchronize()
            allocated_before = torch.cuda.memory_stats()["active_bytes.all.allocated"]
            torch.cuda.reset_peak_memory_stats()
            active_before = torch.cuda.memory_allocated()
            with torch.no_grad():
                torch.matmul(inp, inp)
            torch.cuda.synchronize()
            allocated = (
                torch.cuda.memory_stats()["active_bytes.all.allocated"]
                - allocated_before
            )
            peak = torch.cuda.max_memory_allocated() - active_before
            return allocated, peak

        def assert_workspace_size(inp, expected):
            for allocated in check_workspace_size(inp):
                self.assertLess(abs(allocated - expected), 524288)

        # check default
        assert_workspace_size(a, default_workspace_size)

        # check explicit size via API
        explicit_size = 3072 * 1024
        torch.backends.cuda.cublas_workspace_size(explicit_size)
        assert_workspace_size(a, explicit_size)

        # check invalid size rejected
        with self.assertRaisesRegex(
            RuntimeError, "cublas workspace size must be non-negative"
        ):
            torch.backends.cuda.cublas_workspace_size(-1)

        # restore default
        torch._C._cuda_resetCublasWorkspaceSize()
        assert_workspace_size(a, default_workspace_size)

        torch._C._cuda_clearCublasWorkspaces()

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled for async")
    @serialTest()
    @parametrize("backend", ("cublas", "cublaslt"))
    def test_cublas_workspace_cache_env(self, backend):
        test_script = f"""
import torch
torch.backends.cuda.preferred_blas_library("{backend}")
a = torch.randn(7, 7, device="cuda")
out = torch.empty_like(a)
torch._C._cuda_clearCublasWorkspaces()
torch.cuda.synchronize()
public_before = torch.cuda.memory_allocated()
torch.cuda.current_blas_handle()
public_active = torch.cuda.memory_allocated() - public_before
torch._C._cuda_clearCublasWorkspaces()
torch.cuda.synchronize()
active_before = torch.cuda.memory_allocated()
allocated_before = torch.cuda.memory_stats()["active_bytes.all.allocated"]
torch.mm(a, a, out=out)
torch.cuda.synchronize()
active = torch.cuda.memory_allocated() - active_before
allocated = torch.cuda.memory_stats()["active_bytes.all.allocated"] - allocated_before
print(public_active, active, allocated)
"""
        env = os.environ.copy()
        env.pop("TORCH_CUBLAS_WORKSPACE_CACHE", None)
        eager_public, eager_active, eager_allocated = (
            int(value)
            for value in subprocess.check_output(
                [sys.executable, "-c", test_script], env=env, text=True
            ).split()
        )
        env["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
        cached_public, cached_active, cached_allocated = (
            int(value)
            for value in subprocess.check_output(
                [sys.executable, "-c", test_script], env=env, text=True
            ).split()
        )
        if TEST_WITH_ROCM:
            # ROCm binds each public handle to a caching-allocator buffer.
            self.assertGreaterEqual(
                eager_public, torch.backends.cuda.cublas_workspace_size()
            )
        else:
            self.assertEqual(eager_public, 0)
        self.assertEqual(eager_active, 0)
        self.assertGreater(eager_allocated, 0)
        self.assertGreater(cached_public, 0)
        self.assertGreater(cached_active, 0)
        self.assertGreater(cached_allocated, 0)

    @unittest.skipIf(not TEST_WITH_ROCM, "ROCm keys ATen's rocBLAS handles by stream")
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled for async")
    @serialTest()
    def test_cublas_workspace_cache_env_handles_rocm(self):
        # With workspace caching, current_blas_handle() returns ATen's own
        # handles: one for each stream outside capture, and inside a capture the
        # thread's handle for the device, for every stream in the capture, even
        # a stream that has its own handle outside capture.
        test_script = """
import torch
torch.backends.cuda.preferred_blas_library("cublas")
a = torch.randn(64, 64, device="cuda")
expected = a @ a
first = torch.cuda.Stream()
second = torch.cuda.Stream()
with torch.cuda.stream(first):
    first_handle = torch.cuda.current_blas_handle()
with torch.cuda.stream(second):
    second_handle = torch.cuda.current_blas_handle()
assert first_handle != second_handle, "two streams share a handle"
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=first):
    captured_handle = torch.cuda.current_blas_handle()
    captured = a @ a
    second.wait_stream(first)
    with torch.cuda.stream(second):
        side_handle = torch.cuda.current_blas_handle()
        side_captured = a @ a
    first.wait_stream(second)
assert captured_handle != first_handle, "the capture uses its stream's handle"
assert side_handle == captured_handle, "a forked stream uses another handle"
assert side_handle != second_handle, "a forked stream uses its own handle"
graph.replay()
torch.cuda.synchronize()
torch.testing.assert_close(captured, expected)
torch.testing.assert_close(side_captured, expected)
"""
        env = os.environ.copy()
        env["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", test_script], env=env, capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled for async")
    @serialTest()
    @blas_library_context("cublaslt")
    def test_cublaslt_workspace_eager_resize_and_zero(self):
        skip_unless_blas_library_selectable("cublaslt")
        a = torch.randn(128, 128, device="cuda")
        out = torch.empty_like(a)

        def allocation_for_size(size):
            torch.backends.cuda.cublaslt_workspace_size(size)
            torch.cuda.synchronize()
            allocated_before = torch.cuda.memory_stats()["active_bytes.all.allocated"]
            torch.cuda.reset_peak_memory_stats()
            active_before = torch.cuda.memory_allocated()
            torch.mm(a, a, out=out)
            torch.cuda.synchronize()
            allocated = (
                torch.cuda.memory_stats()["active_bytes.all.allocated"]
                - allocated_before
            )
            peak = torch.cuda.max_memory_allocated() - active_before
            self.assertEqual(torch.cuda.memory_allocated(), active_before)
            return allocated, peak

        try:
            for size in (1024 * 1024, 4 * 1024 * 1024):
                for allocated in allocation_for_size(size):
                    self.assertLess(abs(allocated - size), 524288)

            self.assertEqual(allocation_for_size(0), (0, 0))
        finally:
            torch._C._cuda_resetCublasLtWorkspaceSize()

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled for async")
    @unittest.skipIf(IS_FBCODE, "not enabled by default on fbcode")
    @unittest.skipIf(TEST_WITH_ROCM, "not enabled by default on rocm")
    @serialTest()
    def test_cublas_unified_workspace(self):
        test_script = """
import torch
x = torch.randn(128, 128, device="cuda")
out = torch.empty_like(x)
torch.cuda.reset_peak_memory_stats()
torch.backends.cuda.preferred_blas_library("cublas")
torch.mm(x, x, out=out)
torch.cuda.synchronize()
warmed_alloc = torch.cuda.max_memory_allocated()
torch.backends.cuda.preferred_blas_library("cublaslt")
torch.mm(x, x, out=out)
torch.cuda.synchronize()
print(warmed_alloc, torch.cuda.max_memory_allocated())
"""
        env = os.environ.copy()
        env["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
        env.pop("TORCH_CUBLASLT_UNIFIED_WORKSPACE", None)
        output = subprocess.check_output(
            [sys.executable, "-c", test_script], env=env, text=True
        )
        warmed_alloc, lt_alloc = (int(value) for value in output.split())
        self.assertEqual(warmed_alloc, lt_alloc)

    @unittest.skipIf(IS_FBCODE, "not enabled by default on fbcode")
    @unittest.skipIf(TEST_WITH_ROCM, "not enabled by default on rocm")
    @serialTest()
    def test_cublas_unified_workspace_requires_cache(self):
        test_script = """
import torch
print(torch.backends.cuda.cublaslt_workspace_size())
"""
        env = os.environ.copy()
        env["CUBLAS_WORKSPACE_CONFIG"] = ":1024:1"
        env["CUBLASLT_WORKSPACE_SIZE"] = "4096"
        env.pop("TORCH_CUBLASLT_UNIFIED_WORKSPACE", None)
        env.pop("TORCH_CUBLAS_WORKSPACE_CACHE", None)
        eager_size = int(
            subprocess.check_output(
                [sys.executable, "-c", test_script], env=env, text=True
            )
        )
        env["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
        cached_size = int(
            subprocess.check_output(
                [sys.executable, "-c", test_script], env=env, text=True
            )
        )
        self.assertEqual(eager_size, 4096 * 1024)
        self.assertEqual(cached_size, 1024 * 1024)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled for async")
    @unittest.skipIf(IS_FBCODE, "not enabled by default on fbcode")
    @unittest.skipIf(TEST_WITH_ROCM, "not enabled by default on rocm")
    @serialTest()
    def test_cublas_unified_workspace_reallocation(self):
        test_script = """
import torch
torch.backends.cuda.preferred_blas_library("cublaslt")
torch.backends.cuda.cublas_workspace_size(1024 * 1024)
torch.backends.cuda.cublaslt_workspace_size(1024 * 1024)
a = torch.randn(7, 7, device="cuda")
out = torch.empty_like(a)
torch.mm(a, a, out=out)
torch.cuda.synchronize()
mem_after_first = torch.cuda.memory_allocated()
torch.backends.cuda.cublas_workspace_size(4 * 1024 * 1024)
torch.backends.cuda.cublaslt_workspace_size(4 * 1024 * 1024)
torch.mm(a, a, out=out)
torch.cuda.synchronize()
print(mem_after_first, torch.cuda.memory_allocated())
"""
        env = os.environ.copy()
        env["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
        env["TORCH_CUBLASLT_UNIFIED_WORKSPACE"] = "1"
        output = subprocess.check_output(
            [sys.executable, "-c", test_script], env=env, text=True
        )
        mem_after_first, mem_after_realloc = (int(value) for value in output.split())
        self.assertGreater(mem_after_realloc, mem_after_first)

    @setBlasBackendsToDefaultFinally
    def test_cublas_workspace_size_api(self):
        # Test getter returns a positive default
        original_size = torch.backends.cuda.cublas_workspace_size()
        self.assertGreater(original_size, 0)

        original_lt_size = torch.backends.cuda.cublaslt_workspace_size()
        self.assertGreater(original_lt_size, 0)

        # Test setter changes the value and getter reflects it
        new_size = 64 * 1024 * 1024  # 64 MiB
        result = torch.backends.cuda.cublas_workspace_size(new_size)
        self.assertEqual(result, new_size)
        self.assertEqual(torch.backends.cuda.cublas_workspace_size(), new_size)

        new_lt_size = 2 * 1024 * 1024  # 2 MiB
        result_lt = torch.backends.cuda.cublaslt_workspace_size(new_lt_size)
        self.assertEqual(result_lt, new_lt_size)
        self.assertEqual(torch.backends.cuda.cublaslt_workspace_size(), new_lt_size)

        # Test validation rejects negative values
        with self.assertRaisesRegex(
            RuntimeError, "cublas workspace size must be non-negative"
        ):
            torch.backends.cuda.cublas_workspace_size(-1)
        with self.assertRaisesRegex(
            RuntimeError, "cublaslt workspace size must be non-negative"
        ):
            torch.backends.cuda.cublaslt_workspace_size(-1)

    @setBlasBackendsToDefaultFinally
    def test_blas_workspace_size_api(self):
        # Dispatches to the correct backend based on preferred_blas_library()
        pref = torch.backends.cuda.preferred_blas_library()
        if pref == torch._C._BlasBackend.Cublaslt:
            expected = torch.backends.cuda.cublaslt_workspace_size()
        else:
            # Default and Cublas both map to cuBLAS
            expected = torch.backends.cuda.cublas_workspace_size()
        self.assertEqual(torch.backends.cuda.blas_workspace_size(), expected)

        # Explicit backend= parameter
        self.assertEqual(
            torch.backends.cuda.blas_workspace_size(backend="cublas"),
            torch.backends.cuda.cublas_workspace_size(),
        )
        self.assertEqual(
            torch.backends.cuda.blas_workspace_size(backend="cublaslt"),
            torch.backends.cuda.cublaslt_workspace_size(),
        )
        self.assertEqual(
            torch.backends.cuda.blas_workspace_size(
                backend=torch._C._BlasBackend.Cublas
            ),
            torch.backends.cuda.cublas_workspace_size(),
        )

        # Setting via the dispatcher updates the underlying function
        new_size = 16 * 1024 * 1024
        torch.backends.cuda.blas_workspace_size(new_size, backend="cublas")
        self.assertEqual(torch.backends.cuda.cublas_workspace_size(), new_size)

        torch.backends.cuda.blas_workspace_size(new_size, backend="cublaslt")
        self.assertEqual(torch.backends.cuda.cublaslt_workspace_size(), new_size)

        # CK backend has no workspace
        with self.assertRaisesRegex(
            RuntimeError, "CK backend does not use a workspace."
        ):
            torch.backends.cuda.blas_workspace_size(backend="ck")

        # Invalid string
        with self.assertRaisesRegex(
            RuntimeError,
            "Unknown backend string. Choose from: default, cublas, hipblas, cublaslt, hipblaslt, ck.",
        ):
            torch.backends.cuda.blas_workspace_size(backend="invalid")

        # Invalid type
        with self.assertRaisesRegex(RuntimeError, "Unknown backend type."):
            torch.backends.cuda.blas_workspace_size(backend=42)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled for async")
    @serialTest()
    @parametrize("backend", ("cublas", "cublaslt"))
    def test_cublas_workspace_cached_lazy_reallocation(self, backend):
        skip_unless_blas_library_selectable(backend)
        test_script = f"""
import torch
torch.backends.cuda.preferred_blas_library("{backend}")
original_size = torch.backends.cuda.blas_workspace_size(backend="{backend}")
a = torch.randn(7, 7, device="cuda")
out = torch.empty_like(a)
torch.mm(a, a, out=out)
torch.cuda.synchronize()
mem_after_first = torch.cuda.memory_allocated()
bigger_size = original_size + 32 * 1024 * 1024
torch.backends.cuda.blas_workspace_size(bigger_size, backend="{backend}")
mem_after_set = torch.cuda.memory_allocated()
torch.mm(a, a, out=out)
torch.cuda.synchronize()
print(mem_after_first, mem_after_set, torch.cuda.memory_allocated())
"""
        env = os.environ.copy()
        env["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
        env["TORCH_CUBLASLT_UNIFIED_WORKSPACE"] = "0"
        output = subprocess.check_output(
            [sys.executable, "-c", test_script], env=env, text=True
        )
        mem_after_first, mem_after_set, mem_after_realloc = (
            int(value) for value in output.split()
        )
        self.assertEqual(mem_after_first, mem_after_set)
        self.assertGreater(mem_after_realloc, mem_after_first)

    @recover_orig_fp32_precision
    def test_cublas_allow_tf32_get_set(self):
        skip_tf32_cublas = "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" in os.environ and int(
            os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]
        )
        if skip_tf32_cublas:
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            return

        orig = torch.backends.cuda.matmul.allow_tf32
        self.assertEqual(torch._C._get_cublas_allow_tf32(), orig)
        torch.backends.cuda.matmul.allow_tf32 = not orig
        self.assertEqual(torch._C._get_cublas_allow_tf32(), not orig)
        torch.backends.cuda.matmul.allow_tf32 = orig

    def test_cublaslt_prefer_grouped_gemm_get_set(self):
        orig = torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm
        self.assertEqual(torch._C._get_cublaslt_prefer_grouped_gemm(), orig)
        torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = not orig
        self.assertEqual(torch._C._get_cublaslt_prefer_grouped_gemm(), not orig)
        torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = orig

    @recover_orig_fp32_precision
    def test_float32_matmul_precision_get_set(self):
        orig = torch.get_float32_matmul_precision()
        skip_tf32_cublas = "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" in os.environ and int(
            os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]
        )
        # this is really just checking that the environment variable is respected during testing
        # and not overwritten by another function that doesn't revert it to the initial value
        if not skip_tf32_cublas:
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        else:
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)

        for p in ("medium", "high"):
            torch.set_float32_matmul_precision(p)
            self.assertEqual(torch.get_float32_matmul_precision(), p)
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        torch.set_float32_matmul_precision("highest")
        self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        torch.set_float32_matmul_precision(orig)

    def test_cublas_allow_fp16_reduced_precision_reduction_get_set(self):
        orig = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        orig_splitk = (
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction_split_k
        )
        self.assertEqual(
            torch._C._get_cublas_allow_fp16_reduced_precision_reduction(),
            (orig, orig_splitk),
        )
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not orig
        self.assertEqual(
            torch._C._get_cublas_allow_fp16_reduced_precision_reduction(),
            (not orig, True),
        )
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
            False,
            False,
        )
        self.assertEqual(
            torch._C._get_cublas_allow_fp16_reduced_precision_reduction(),
            (False, False),
        )
        with self.assertRaisesRegex(RuntimeError, "allow_splitk=False"):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                True,
                False,
            )
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
            orig,
            orig_splitk,
        )

    def test_cublas_allow_bf16_reduced_precision_reduction_get_set(self):
        orig = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        orig_splitk = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
        )
        self.assertEqual(
            torch._C._get_cublas_allow_bf16_reduced_precision_reduction(),
            (orig, orig_splitk),
        )
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not orig
        self.assertEqual(
            torch._C._get_cublas_allow_bf16_reduced_precision_reduction(),
            (not orig, True),
        )
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            False,
            False,
        )
        self.assertEqual(
            torch._C._get_cublas_allow_bf16_reduced_precision_reduction(),
            (False, False),
        )
        with self.assertRaisesRegex(RuntimeError, "allow_splitk=False"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                True,
                False,
            )
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            orig,
            orig_splitk,
        )

    def test_cublas_allow_fp16_accumulation_get_set(self):
        orig = torch.backends.cuda.matmul.allow_fp16_accumulation
        self.assertEqual(torch._C._get_cublas_allow_fp16_accumulation(), orig)
        torch.backends.cuda.matmul.allow_fp16_accumulation = not orig
        self.assertEqual(torch._C._get_cublas_allow_fp16_accumulation(), not orig)
        torch.backends.cuda.matmul.allow_fp16_accumulation = orig

    def test_cudnn_allow_tf32_get_set(self):
        with torch.backends.cudnn.flags(
            enabled=None, benchmark=None, deterministic=None, allow_tf32=False
        ):
            self.assertFalse(torch.backends.cudnn.allow_tf32)
        with torch.backends.cudnn.flags(
            enabled=None, benchmark=None, deterministic=None, allow_tf32=True
        ):
            self.assertTrue(torch.backends.cudnn.allow_tf32)

    def test_cudnn_depthwise_kernel_get_set(self):
        self.assertEqual(torch.backends.cudnn.depthwise_kernel, "auto")

        # Test all valid values via the flags() context manager
        for mode in ("auto", "cudnn", "native"):
            with torch.backends.cudnn.flags(
                enabled=None,
                benchmark=None,
                deterministic=None,
                allow_tf32=None,
                depthwise_kernel=mode,
            ):
                self.assertEqual(torch.backends.cudnn.depthwise_kernel, mode)

        # Invalid value should raise
        with self.assertRaises(RuntimeError):
            torch._C._set_cudnn_depthwise_kernel("invalid")

        # Verify the flags() context manager restores the previous value
        with torch.backends.cudnn.flags(
            enabled=None,
            benchmark=None,
            deterministic=None,
            allow_tf32=None,
            depthwise_kernel="native",
        ):
            self.assertEqual(torch.backends.cudnn.depthwise_kernel, "native")
        self.assertEqual(torch.backends.cudnn.depthwise_kernel, "auto")

    @recover_orig_fp32_precision
    def test_fp32_precision_with_tf32(self):
        with torch.backends.cudnn.flags(
            enabled=None,
            benchmark=None,
            benchmark_limit=None,
            deterministic=None,
            allow_tf32=True,
            fp32_precision="none",
        ):
            self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "tf32")
            self.assertEqual(torch.backends.cudnn.rnn.fp32_precision, "tf32")

        with torch.backends.cudnn.flags(
            enabled=None,
            benchmark=None,
            benchmark_limit=None,
            deterministic=None,
            allow_tf32=False,
            fp32_precision="none",
        ):
            self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "none")
            self.assertEqual(torch.backends.cudnn.rnn.fp32_precision, "none")

    @recover_orig_fp32_precision
    @serialTest()
    def test_fp32_precision_with_float32_matmul_precision(self):
        torch.set_float32_matmul_precision("highest")
        self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "ieee")
        torch.set_float32_matmul_precision("high")
        self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "tf32")
        torch.set_float32_matmul_precision("medium")
        self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "tf32")

    @unittest.skipUnless(BF16X9_API_SUPPORTED, "requires NVIDIA CUDA 12.9+")
    @recover_orig_fp32_precision
    @serialTest()
    def test_bfx9_fp32_precision_get_set(self):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.fp32_precision = "bfx9"
        self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "bfx9")
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertEqual(torch.get_float32_matmul_precision(), "highest")

        with torch.backends.flags(fp32_precision="tf32"):
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "bfx9")
            torch.backends.cuda.matmul.fp32_precision = "none"
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "tf32")
        torch.backends.cuda.matmul.fp32_precision = "bfx9"

        for backend, op in (
            ("generic", "all"),
            ("cuda", "all"),
            ("cuda", "conv"),
            ("cuda", "rnn"),
            ("mkldnn", "all"),
            ("mkldnn", "matmul"),
        ):
            with self.subTest(backend=backend, op=op):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "precision 'bfx9' is only supported for backend 'cuda' and op 'matmul'",
                ):
                    torch._C._set_fp32_precision_setter(backend, op, "bfx9")

        for precision in ("bf16x9", "16x9", "16x8"):
            with (
                self.subTest(precision=precision),
                self.assertRaisesRegex(RuntimeError, "Unknown precision"),
            ):
                torch.backends.cuda.matmul.fp32_precision = precision

        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.fp32_precision = "bfx9"
        with self.assertRaisesRegex(RuntimeError, "mix of the legacy and new APIs"):
            torch.get_float32_matmul_precision()
        with self.assertRaisesRegex(RuntimeError, "mix of the legacy and new APIs"):
            _ = torch.backends.cuda.matmul.allow_tf32

    @recover_orig_fp32_precision
    @serialTest()
    def test_invalid_status_for_legacy_api(self):
        torch.backends.cudnn.conv.fp32_precision = "none"
        torch.backends.cudnn.rnn.fp32_precision = "tf32"
        with self.assertRaisesRegex(RuntimeError, "mix of the legacy and new APIs"):
            print(torch.backends.cudnn.allow_tf32)

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with self.assertRaisesRegex(RuntimeError, "mix of the legacy and new APIs"):
            print(torch.get_float32_matmul_precision())

        if not TEST_WITH_ROCM:
            with self.assertRaisesRegex(RuntimeError, "mix of the legacy and new APIs"):
                print(torch.backends.cuda.matmul.allow_tf32)

    @recover_orig_fp32_precision
    @serialTest()
    def test_fp32_precision_new_api_internal_readers(self):
        # Framework-internal readers must use the per-backend getters and stay
        # usable after new-style writes put the legacy enum out of sync (the
        # state test_invalid_status_for_legacy_api asserts throws above).
        from torch._dynamo.graph_region_tracker import get_global_state_key
        from torch._inductor.kernel.flex.flex_attention import set_float32_precision
        from torch._inductor.utils import fp32_matmul_precision_key

        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.mkldnn.matmul.fp32_precision = "bf16"
        self.assertEqual(fp32_matmul_precision_key(), "cuda:tf32,mkldnn:bf16")
        expected = "'ieee'" if torch.version.hip else "'tf32'"
        kernel_options = {}
        set_float32_precision(kernel_options, torch.float32)
        self.assertEqual(kernel_options["FLOAT32_PRECISION"], expected)
        self.assertEqual(get_global_state_key()[7], "tf32")

    @recover_orig_fp32_precision
    @serialTest()
    def test_tf32_context_managers_restore_matmul_precision(self):
        # The tf32 helpers switch TF32 through the allow_tf32 setter, which
        # writes both the legacy Float32MatmulPrecision enum and the new
        # fp32_precision. Restoring only one of them leaves the two
        # disagreeing, and every later allow_tf32 read in the process raises.
        starts = (("highest", "none"), ("high", "tf32"), ("medium", "tf32"))
        ctxs = (
            ("tf32_off", tf32_off),
            ("tf32_on", lambda: tf32_on(self)),
            ("tf32_enabled", tf32_enabled),
        )
        for (legacy, cuda_precision), (name, make_ctx) in product(starts, ctxs):
            with self.subTest(legacy=legacy, cuda_precision=cuda_precision, ctx=name):
                torch.set_float32_matmul_precision(legacy)
                torch.backends.cuda.matmul.fp32_precision = cuda_precision
                before = _snapshot_fp32_precision()
                with make_ctx():
                    pass
                self.assertEqual(_snapshot_fp32_precision(), before)
                # Reading allow_tf32 raises if the two representations disagree.
                allow_tf32 = torch.backends.cuda.matmul.allow_tf32
                self.assertEqual(allow_tf32, legacy != "highest")

    @recover_orig_fp32_precision
    @serialTest()
    def test_fp32_precision_snapshot_tracks_legacy_matmul_precision(self):
        torch.set_float32_matmul_precision("highest")
        before = _snapshot_fp32_precision()
        # The leak the tf32 helpers used to leave behind: allow_tf32 moves the
        # legacy enum to "high" and only fp32_precision is put back.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        self.assertEqual(torch.get_float32_matmul_precision(), "high")
        self.assertNotEqual(_snapshot_fp32_precision(), before)
        _restore_fp32_precision(before)
        self.assertEqual(_snapshot_fp32_precision(), before)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test_type_conversions(self):
        x = torch.randn(5, 5)
        self.assertIsInstance(x.float(), torch.FloatTensor)
        self.assertIsInstance(x.cuda().double(), torch.cuda.DoubleTensor)
        self.assertIsInstance(x.cuda().float(), torch.cuda.FloatTensor)
        self.assertIsInstance(x.cuda().float().cpu(), torch.FloatTensor)
        self.assertIsInstance(x.cuda().float().cpu().int(), torch.IntTensor)

        y = x.storage()
        self.assertIsInstance(y.float(), torch.FloatStorage)
        self.assertIsInstance(y.cuda().double(), torch.cuda.DoubleStorage)
        self.assertIsInstance(y.cuda().float(), torch.cuda.FloatStorage)
        self.assertIsInstance(y.cuda().float().cpu(), torch.FloatStorage)
        self.assertIsInstance(y.cuda().float().cpu().int(), torch.IntStorage)

    @unittest.skip("was disabled due to not enough memory, but actually it always fail")
    def test_arithmetic_large_tensor(self):
        x = torch.empty(2**30, device="cuda")

        x.fill_(1)
        self.assertEqual(x.sum(), 2**30)

        x += 1
        self.assertEqual(x.sum(), 2**31)

        x.fill_(1)
        x -= 0.5
        self.assertEqual(x.sum(), 2**29)

        x.fill_(1)
        x *= 2
        self.assertEqual(x.sum(), 2**31)

        x.fill_(1)
        x /= 2
        self.assertEqual(x.sum(), 2**29)

    def test_gather_bool(self):
        t = torch.tensor([[False, True], [True, True]], device="cuda")
        self.assertEqual(
            torch.gather(t, 1, torch.tensor([[0, 0], [1, 0]], device="cuda")),
            torch.tensor([[False, False], [True, True]], device="cuda"),
        )

    def test_torch_manual_seed_seeds_cuda_devices(self):
        with freeze_rng_state():
            x = torch.zeros(4, 4).float().cuda()
            torch.manual_seed(2)
            self.assertEqual(torch.cuda.initial_seed(), 2)
            x.uniform_()
            torch.manual_seed(2)
            y = x.clone().uniform_()
            self.assertEqual(x, y)
            self.assertEqual(torch.cuda.initial_seed(), 2)

    def test_manual_seed(self):
        with freeze_rng_state():
            x = torch.zeros(4, 4).float().cuda()
            torch.cuda.manual_seed(2)
            self.assertEqual(torch.cuda.initial_seed(), 2)
            x.uniform_()
            a = torch.bernoulli(torch.full_like(x, 0.5))
            torch.cuda.manual_seed(2)
            y = x.clone().uniform_()
            b = torch.bernoulli(torch.full_like(x, 0.5))
            self.assertEqual(x, y)
            self.assertEqual(a, b)
            self.assertEqual(torch.cuda.initial_seed(), 2)

    def _check_lazy_call_reentrant_no_deadlock(self, script):
        # Separate process: a regression deadlocks the interpreter (non-reentrant lock).
        # The pass path exits quickly regardless of the limit; the timeout only
        # bounds failure detection, so keep it generous for slow CI.
        timeout_sec = 60
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired as e:
            self.fail(
                f"lazy_call reentrancy subprocess did not finish within {timeout_sec}s "
                "(likely deadlock in torch.cuda._lazy_call); "
                f"cmd={e.cmd!r}"
            )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )
        self.assertIn("done", proc.stdout)

    def test_lazy_call_reentrant_set_rng_state_does_not_deadlock(self):
        # Reentrant _lazy_call after CUDA is initialized.
        script = (
            "import torch; "
            "torch.cuda.init(); "
            "state = torch.cuda.get_rng_state(); "
            "torch.cuda._lazy_call(lambda: torch.cuda.set_rng_state(state)); "
            "print('done')"
        )
        self._check_lazy_call_reentrant_no_deadlock(script)

    def test_lazy_call_reentrant_queued_does_not_deadlock(self):
        # Reentrant _lazy_call from a queued callback while _lazy_init drains
        # _queued_calls with _initialization_lock held.
        script = (
            "import torch; "
            "torch.cuda._lazy_call(lambda: torch.cuda.manual_seed(42)); "
            "torch.cuda.init(); "
            "print('done')"
        )
        self._check_lazy_call_reentrant_no_deadlock(script)

    def test_specify_improper_device_name(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fname = os.path.join(tmpdir, "tempfile.pt")
            with self.assertRaisesRegex(RuntimeError, "Invalid device string"):
                torch.save(
                    [torch.nn.Parameter(torch.randn(10, 10))],
                    fname,
                    _use_new_zipfile_serialization=True,
                )
                torch.load(fname, "cuda0")

    def test_get_device_index(self):
        from torch.cuda._utils import _get_device_index

        cur = torch.cuda.current_device()
        with patch(
            "torch.cuda._utils._torch_get_device_index",
            side_effect=AssertionError("should bypass generic _get_device_index"),
        ):
            self.assertEqual(_get_device_index(3), 3)
            self.assertEqual(_get_device_index(torch.device("cuda", 3)), 3)
            self.assertEqual(_get_device_index("cuda:3"), 3)
            self.assertEqual(_get_device_index("cuda", optional=True), cur)
            self.assertEqual(
                _get_device_index(torch.device("cuda"), optional=True), cur
            )
            self.assertEqual(_get_device_index(None, optional=True), cur)
            self.assertEqual(_get_device_index(torch.cuda.device(3)), 3)
            self.assertEqual(_get_device_index(torch.device("cpu"), allow_cpu=True), -1)

            with patch("torch.cuda.current_device", return_value=7):
                self.assertEqual(_get_device_index(None, optional=True), 7)
                self.assertEqual(
                    _get_device_index(torch.device("cuda"), optional=True), 7
                )

        with self.assertRaisesRegex(RuntimeError, "Invalid device string"):
            _get_device_index("cuda0", optional=True)

        with self.assertRaisesRegex(ValueError, "Expected a cuda device"):
            cpu_device = torch.device("cpu")
            _get_device_index(cpu_device, optional=True)

        with self.assertRaisesRegex(
            ValueError, "Expected a torch.device with a specified index"
        ):
            _get_device_index(None, optional=False)

        with self.assertRaisesRegex(
            ValueError, "Expected a torch.device with a specified index"
        ):
            _get_device_index(torch.device("cuda"), optional=False)

        with self.assertRaisesRegex(ValueError, "Expected a cuda or cpu device"):
            _get_device_index(torch.device("meta"), allow_cpu=True)

    def test_serialization_array_with_empty(self):
        x = [torch.randn(4, 4).cuda(), torch.cuda.FloatTensor()]
        with tempfile.NamedTemporaryFile() as f:
            torch.save(x, f)
            f.seek(0)
            x_copy = torch.load(f)
        for original, copy in zip(x, x_copy):
            self.assertEqual(copy, original)
            self.assertIs(type(copy), type(original))
            self.assertEqual(copy.get_device(), original.get_device())

    def test_stream_invalid_device_index(self):
        # Regression test for #184034: constructing a CUDAStream with an
        # out-of-range device_index must not OOB-index the static stream pool.
        num_devices = torch.cuda.device_count()
        for di in (-2, -8, num_devices, num_devices + 16, 128):
            with self.assertRaisesRegex(RuntimeError, "Device index (must be|value)"):
                s = torch.cuda.Stream(stream_id=3, device_index=di, device_type=1)
                _ = s.cuda_stream

    def test_cuda_stream_protocol(self):
        stream = torch.cuda.Stream()

        self.assertTrue(hasattr(stream, "__cuda_stream__"))

        result = stream.__cuda_stream__()

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], 0)  # Protocol version
        self.assertEqual(result[1], stream.cuda_stream)  # Stream handle

        external_stream = torch.cuda.ExternalStream(stream.cuda_stream)
        external_result = external_stream.__cuda_stream__()

        self.assertEqual(external_result[0], 0)
        self.assertEqual(external_result[1], external_stream.cuda_stream)

    def test_external_stream_wraps_null_handle(self):
        # Regression for https://github.com/pytorch/pytorch/issues/182960
        # ExternalStream(0) must wrap the NULL stream (handle 0x0), not return
        # a pooled stream, and must behave identically to
        # torch.cuda.get_stream_from_external(0).
        device = torch.cuda.current_device()
        external_stream = torch.cuda.ExternalStream(0, device=device)
        from_get_stream_from_external = torch.cuda.get_stream_from_external(
            0, device=device
        )
        default = torch.cuda.default_stream(device)

        self.assertEqual(external_stream.cuda_stream, 0)
        self.assertEqual(from_get_stream_from_external.cuda_stream, 0)
        self.assertEqual(external_stream.cuda_stream, default.cuda_stream)

        self.assertEqual(external_stream.device, from_get_stream_from_external.device)
        self.assertEqual(external_stream.device, default.device)

    def test_events(self):
        stream = torch.cuda.current_stream()
        event = torch.cuda.Event(enable_timing=True)
        self.assertTrue(event.query())
        start_event = torch.cuda.Event(enable_timing=True)
        stream.record_event(start_event)
        torch.cuda._sleep(int(50 * get_cycles_per_ms()))
        stream.record_event(event)
        self.assertFalse(event.query())
        event.synchronize()
        self.assertTrue(event.query())
        self.assertGreater(start_event.elapsed_time(event), 0)

        event = torch.cuda.Event(enable_timing=True)
        self.assertEqual(event.cuda_event, 0)
        self.assertEqual(event.event_id, 0)

        event.record()
        self.assertNotEqual(event.cuda_event, 0)
        self.assertNotEqual(event.event_id, 0)
        self.assertEqual(event.cuda_event, event.event_id)

    def test_events_elapsedtime(self):
        event1 = torch.cuda.Event(enable_timing=False)
        event2 = torch.cuda.Event(enable_timing=False)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            event1.elapsed_time(event2)

        event1 = torch.cuda.Event(enable_timing=True)
        event2 = torch.cuda.Event(enable_timing=True)
        with self.assertRaisesRegex(
            ValueError, "Both events must be recorded before calculating elapsed time"
        ):
            event1.elapsed_time(event2)

        # check default value of enable_timing: False
        event1 = torch.cuda.Event()
        event2 = torch.cuda.Event()
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            event1.elapsed_time(event2)

    @skipIfRocm(msg="Does not actually block the host thread on ROCm.")
    def test_events_blocking_synchronize(self):
        # blocking=False busy-spins in synchronize() (CPU time ~= wall time);
        # blocking=True (cudaEventBlockingSync) sleeps instead (CPU time ~= 0).
        torch.cuda.synchronize()
        for event_cls in [torch.cuda.Event, torch.Event]:
            for blocking in [True, False]:
                event = event_cls(blocking=blocking)
                torch.cuda._sleep(int(500 * get_cycles_per_ms()))
                event.record()

                cpu_start = time.thread_time()
                wall_start = time.perf_counter()
                event.synchronize()
                cpu_elapsed = time.thread_time() - cpu_start
                wall_elapsed = time.perf_counter() - wall_start

                ratio = cpu_elapsed / wall_elapsed
                if blocking:
                    self.assertLess(ratio, 0.1)
                else:
                    self.assertGreater(ratio, 0.5)

    def test_generic_stream_event(self):
        stream = torch.Stream("cuda")
        self.assertEqual(stream.device_index, torch.cuda.current_device())
        cuda_stream = torch.cuda.Stream(
            stream_id=stream.stream_id,
            device_index=stream.device_index,
            device_type=stream.device_type,
        )
        self.assertIsInstance(cuda_stream, torch.Stream)
        self.assertTrue(issubclass(type(cuda_stream), torch.Stream))
        self.assertTrue(torch.Stream in type(cuda_stream).mro())
        self.assertEqual(stream.stream_id, cuda_stream.stream_id)
        self.assertNotEqual(stream.stream_id, torch.cuda.current_stream().stream_id)

        event1 = torch.Event("cuda", enable_timing=True)
        event2 = torch.Event("cuda", enable_timing=True)
        self.assertEqual(event1.event_id, 0)
        a = torch.randn(1000)
        b = torch.randn(1000)
        with torch.cuda.stream(cuda_stream):
            a_cuda = a.to("cuda", non_blocking=True)
            b_cuda = b.to("cuda", non_blocking=True)
            self.assertEqual(stream.stream_id, torch.cuda.current_stream().stream_id)
        event1.record(stream)
        event1.synchronize()
        self.assertTrue(event1.query())
        c_cuda = a_cuda + b_cuda
        event2.record()
        event2.synchronize()
        self.assertTrue(event2.query())
        self.assertNotEqual(event1.event_id, event2.event_id)
        self.assertEqual(c_cuda.cpu(), a + b)
        self.assertTrue(event1.elapsed_time(event2) > 0)
        cuda_event = torch.cuda.Event()
        self.assertIsInstance(cuda_event, torch.Event)
        self.assertTrue(issubclass(type(cuda_event), torch.Event))
        self.assertTrue(torch.Event in type(cuda_event).mro())

    @unittest.skip("Fails with Triton 3.7")
    def test_stream_event_compatibility(self):
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        torch.accelerator.set_stream(s1)
        self.assertEqual(torch.accelerator.current_stream().stream_id, s1.stream_id)
        self.assertEqual(
            torch.accelerator.current_stream().native_handle, s1.cuda_stream
        )
        self.assertEqual(
            torch.accelerator.current_stream().native_handle, s1.native_handle
        )
        torch.accelerator.set_stream(s2)
        self.assertEqual(torch.accelerator.current_stream().stream_id, s2.stream_id)
        self.assertEqual(
            torch.accelerator.current_stream().native_handle, s2.cuda_stream
        )
        self.assertEqual(
            torch.accelerator.current_stream().native_handle, s2.native_handle
        )
        with self.assertRaisesRegex(
            RuntimeError, "Device index value .* is out of index range"
        ):
            torch.accelerator.current_stream(torch.accelerator.device_count())
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e3 = torch.Event(enable_timing=True)
        s3 = torch.Stream()
        with s3:
            self.assertEqual(torch.accelerator.current_stream(), s3)
            e1.record(s3)
            a = torch.randn(1000)
            a_cuda = a.to("cuda")
            del a_cuda
            e2.record(s3)
            e2.synchronize()
            self.assertGreater(e1.elapsed_time(e2), 0)
            e3.record(s3)
        with self.assertRaisesRegex(
            RuntimeError, "expected other to be a torch.cuda.Event object"
        ):
            e1.elapsed_time(e3)
        with self.assertRaisesRegex(
            RuntimeError, "expected other to be a torch.Event object"
        ):
            e3.elapsed_time(e1)
        with self.assertRaisesRegex(
            RuntimeError, "expected event to be a torch.Event object"
        ):
            s3.record_event(e1)
        with self.assertRaisesRegex(
            RuntimeError,
            "expected stream to be a torch.Stream or torch.cuda.Stream object",
        ):
            e2.record(e2)
        with self.assertRaisesRegex(
            RuntimeError,
            "expected stream to be a torch.Stream or torch.cuda.Stream object",
        ):
            e2.wait(e2)

    def test_record_stream_on_shifted_view(self):
        # See issue #27366

        # This test detects unexpected block reallocation. For reliable test,
        # the stream to allocate tensors is isolated. The allocator will not
        # reuse free blocks which were allocated from another stream.
        stream_alloc = torch.cuda.Stream()
        with torch.cuda.stream(stream_alloc):
            base = torch.cuda.FloatTensor([10, 10])

        # Record another stream on a shifted view tensor.
        view = base[5:]
        self.assertTrue(view.storage_offset() > 0)

        stream_record = torch.cuda.Stream()
        with torch.cuda.stream(stream_record):
            torch.cuda._sleep(int(50 * get_cycles_per_ms()))

        view.record_stream(stream_record)

        # Delete those tensors to make the block free soon.
        data_ptr = base.data_ptr()
        del base, view

        # A new tensor should not be allocated to the block above.
        stream_alloc.synchronize()

        with torch.cuda.stream(stream_alloc):
            try_realloc = torch.cuda.FloatTensor([10, 10])

        self.assertNotEqual(try_realloc.data_ptr(), data_ptr)

    def test_device_context_manager(self):
        prev_device = torch.cuda.current_device()
        with torch.accelerator.device_index(None):
            self.assertEqual(torch.cuda.current_device(), prev_device)
        self.assertEqual(torch.cuda.current_device(), prev_device)
        with torch.accelerator.device_index(0):
            self.assertEqual(torch.cuda.current_device(), 0)
        self.assertEqual(torch.cuda.current_device(), prev_device)
        for arg in (None, -1):
            with torch.cuda.device(arg):
                self.assertEqual(torch.cuda.current_device(), prev_device)
            self.assertEqual(torch.cuda.current_device(), prev_device)

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_multi_device_context_manager(self):
        src_device = 0
        dst_device = 1
        torch.cuda.set_device(src_device)
        with torch.accelerator.device_index(dst_device):
            self.assertEqual(torch.cuda.current_device(), 1)
        self.assertEqual(torch.cuda.current_device(), src_device)
        for arg in (dst_device, torch.device("cuda", dst_device), f"cuda:{dst_device}"):
            with torch.cuda.device(arg):
                self.assertEqual(torch.cuda.current_device(), dst_device)
            self.assertEqual(torch.cuda.current_device(), src_device)

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_multi_device_stream_context_manager(self):
        src_device = 0
        dst_device = 1
        torch.cuda.set_device(src_device)
        src_prev_stream = torch.cuda.current_stream(src_device)
        dst_prev_stream = torch.cuda.current_stream(dst_device)
        with torch.cuda.Stream(dst_device) as dst_stream:
            self.assertEqual(dst_device, torch.cuda.current_device())
            self.assertEqual(dst_stream, torch.cuda.current_stream())
            self.assertEqual(src_prev_stream, torch.cuda.current_stream(src_device))
        self.assertEqual(src_device, torch.cuda.current_device())
        self.assertEqual(src_prev_stream, torch.cuda.current_stream())
        self.assertEqual(dst_prev_stream, torch.cuda.current_stream(dst_device))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_event_elapsed_time_restores_device_on_error(self):
        # The device-generic event path (torch.Event -> CUDAGuardImpl::elapsedTime)
        # temporarily switches to the event's device to call cudaEventElapsedTime.
        # A cross-device elapsed_time raises inside that switched region; the
        # current device must still be restored on the throwing path. Regression
        # test for the RAII restore in c10::cuda::impl::CUDAGuardImpl.
        torch.cuda.set_device(0)
        e0 = torch.Event(enable_timing=True)
        e1 = torch.Event(enable_timing=True)
        e0.record(torch.Stream(0))
        e1.record(torch.Stream(1))
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        self.assertEqual(torch.cuda.current_device(), 0)

        # device_index of elapsedTime is e1's device (1); the cross-device call
        # switches to device 1 and then raises.
        with self.assertRaises(RuntimeError):
            e1.elapsed_time(e0)
        self.assertEqual(torch.cuda.current_device(), 0)

    def test_noncontiguous_pinned_memory(self):
        # See issue #3266
        x = torch.arange(0, 10).view((2, 5))
        self.assertEqual(x.t(), x.t().pin_memory())

    def test_caching_pinned_memory(self):
        cycles_per_ms = get_cycles_per_ms()

        # check that allocations are reused after deletion
        t = torch.FloatTensor([1]).pin_memory()
        ptr = t.data_ptr()
        del t
        t = torch.FloatTensor([1]).pin_memory()
        self.assertEqual(t.data_ptr(), ptr, msg="allocation not reused")

        # check that the allocation is not reused if it's in-use by a copy
        gpu_tensor = torch.cuda.FloatTensor([0])
        torch.cuda._sleep(int(1000 * cycles_per_ms))  # delay the copy by 1s
        gpu_tensor.copy_(t, non_blocking=True)
        del t
        t = torch.FloatTensor([1]).pin_memory()
        self.assertNotEqual(t.data_ptr(), ptr, msg="allocation reused too soon")
        self.assertEqual(list(gpu_tensor), [1])

    @serialTest()
    @with_limited_cuda_memory_on_integrated_device(512)
    def test_caching_allocator_record_stream_oom(self):
        """allocations delayed by a record_stream call should still be freed on
        an out-of-memory in cuda_malloc_retry. see issue #19219"""
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            y = torch.zeros(40 * 1024 * 1024, device="cuda")

        for _ in range(100):
            x = torch.empty(40 * 1024 * 1024, device="cuda")
            with torch.cuda.stream(stream):
                y += x
            # delays reuse of `x` until after all operations in `stream`
            x.record_stream(stream)
            del x

        # we've made a mess by allocating up to the device capacity. free any
        # cached blocks in case it affects future tests.
        torch.cuda.empty_cache()

    # Tests for historic illegal memory access, see #17040.
    def test_reduction_gpu_memory_accessing(self):
        x = torch.ones(512, 8, dtype=torch.float32, device="cuda")
        torch.sum(x, 0)

    def test_sum_fp16(self):
        x = torch.zeros(10, device="cuda", dtype=torch.float16)
        self.assertEqual(x.sum(), 0)

        x = torch.ones(65504, device="cuda", dtype=torch.float16)
        self.assertEqual(x.sum(), 65504)
        self.assertEqual(x.sum(dtype=torch.float32), 65504)

        x = torch.ones(65536, device="cuda", dtype=torch.float16)
        self.assertEqual(x.sum(dtype=torch.float32), 65536)

        a = torch.zeros(1203611).bernoulli_(0.0005)
        x = a.to(device="cuda", dtype=torch.float16)
        self.assertEqual(x.sum().item(), a.sum().item())

        a = torch.zeros(100, 121, 80).bernoulli_(0.0005)
        x = a.to(device="cuda", dtype=torch.float16)
        self.assertEqual(x.sum((0, 2)).float().cpu(), a.sum((0, 2)))

    def test_mean_fp16(self):
        x = torch.ones(65536, device="cuda", dtype=torch.float16)
        self.assertEqual(x.mean(), 1)

        x = torch.ones(65536, device="cuda", dtype=torch.float16)
        self.assertEqual(x.mean(dtype=torch.float32), 1)

    def test_prod_large(self):
        # tests global reduction (should_global_reduce = true) in case of non-zero identity element
        x = torch.ones(240000, device="cuda", dtype=torch.float32)
        self.assertEqual(x.prod(), 1)

        # test for complex types. Note 240k is divisible by 4
        for dtype in [torch.cfloat, torch.cdouble]:
            x = torch.ones(240000, device="cuda", dtype=dtype) * (0 + 1j)
            self.assertEqual(x.prod(), 1)

    def test_multinomial_ext(self):
        # Test two corner cases from older PyTorch (Issue #4858)
        freqs = torch.cuda.FloatTensor(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.03178183361887932,
                0.027680952101945877,
                0.033176131546497345,
                0.046052902936935425,
                0.07742464542388916,
                0.11543981730937958,
                0.14148041605949402,
                0.15784293413162231,
                0.13180233538150787,
                0.08271478116512299,
                0.049702685326337814,
                0.027557924389839172,
                0.018125897273421288,
                0.011851548217236996,
                0.010252203792333603,
                0.007422595750540495,
                0.005372154992073774,
                0.0045109698548913,
                0.0036087757907807827,
                0.0035267581697553396,
                0.0018864056328311563,
                0.0024605290964245796,
                0.0022964938543736935,
                0.0018453967059031129,
                0.0010662291897460818,
                0.0009842115687206388,
                0.00045109697384759784,
                0.0007791675161570311,
                0.00020504408166743815,
                0.00020504408166743815,
                0.00020504408166743815,
                0.00012302644609007984,
                0.0,
                0.00012302644609007984,
                4.100881778867915e-05,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        )

        torch.cuda.manual_seed(11042)
        sample = torch.multinomial(freqs, 1000, True)
        self.assertNotEqual(freqs[sample].min(), 0)

        p = torch.zeros(3421, 2, device="cuda", dtype=torch.float)
        p[:, 1] = 1
        torch.cuda.manual_seed(5214)
        r = torch.multinomial(p, 1)
        self.assertNotEqual(r.min().item(), 0)

        # test corner case from Issue #13867
        torch.cuda.manual_seed(33)
        probs = torch.randn(1000000, device="cuda").clamp(min=0) * 3e-5
        samples = probs.multinomial(1000000, replacement=True)
        self.assertGreater(probs[samples].min().item(), 0)

    def _spawn_test_multinomial_invalid_probs_cuda(self, probs):
        import subprocess

        try:
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    f"""\
import sys
import torch
from torch import inf, nan
try:
    with torch.random.fork_rng(devices=[0]):
        torch.multinomial(torch.tensor({probs}).to('cuda'), 2, replacement=True)
        torch.cuda.synchronize()
    sys.exit(-1) # Should not be reached
except RuntimeError as e:
    sys.exit(-2)
""",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
            out, err = p.communicate(timeout=10)
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
        self.assertTrue(has_device_side_assert(out) or has_device_side_assert(err))

    @unittest.skipIf(
        not TEST_CUDAMALLOCASYNC, "requires the cudaMallocAsync allocator backend"
    )
    @unittest.skipIf(
        CUDA_DEVICE_IS_INTEGRATED,
        "requires a real device-memory OOM, which can exhaust host memory",
    )
    @serialTest()
    def test_cudamallocasync_trim_on_oom_retry(self):
        # The fix under test: when the cudaMallocAsync allocator cannot fit an
        # allocation it normally raises OutOfMemoryError; the fix first releases the
        # pool's freed-but-cached backing to the OS and tries once more. We build an
        # allocation that only succeeds if that retry runs -- it OOMs before the fix
        # and succeeds after.
        #
        # The trick is to make memory that is freed but not yet reusable at the
        # moment of the allocation:
        #   1. Fill the GPU with a "wall" we keep alive, so almost nothing is free.
        #   2. On a side stream, keep the stream busy, then allocate A and free it.
        #      A's free is queued behind the busy work and has not run, so A is
        #      released by us but not yet reusable by the allocator.
        #   3. Ask for B (larger than A). Little is free and A is unusable, so the
        #      first attempt fails; the fix then syncs the stream (running A's free),
        #      trims the pool, retries, and B fits (a recovery is logged). Without
        #      the fix the allocation raises OutOfMemoryError and the test fails.
        dev = torch.cuda.current_device()
        # Neutralize any inherited per-process memory fraction: a fractional cap
        # would raise a *preemptive* OOM before cudaMallocAsync ever fails, which is
        # a different path than the trim-and-retry this test targets.
        orig_fraction = torch.cuda.get_per_process_memory_fraction(dev)
        torch.cuda.set_per_process_memory_fraction(1.0, dev)
        torch.cuda.empty_cache()  # start from a clean, predictable amount of free memory
        torch.cuda.synchronize()
        free, _ = torch.cuda.mem_get_info(dev)
        if free < 16 * 1024**3:
            self.skipTest("insufficient free CUDA memory for the trim-on-OOM repro")

        # wall + A reserve 0.92; with A unusable only ~0.08 is free, so B (0.15)
        # fails, and reclaiming A's 0.10 lets the retry fit.
        wall_size = int(free * 0.82)
        a_size = int(free * 0.10)
        b_size = int(free * 0.15)

        wall = torch.empty(wall_size, dtype=torch.int8, device=dev)  # keep most memory
        s1 = torch.cuda.Stream()
        b = None
        try:
            with torch.cuda.stream(s1):
                a = torch.empty(a_size, dtype=torch.int8, device=dev)
                # Keep the stream busy so A's free stays queued (pending, not yet
                # reclaimable) when B is requested. The sleep must still be running
                # when the host reaches B; if it finished first, A's free would run
                # and B would simply reuse it. 1s comfortably covers the host's
                # sub-ms trip to B even on a loaded machine.
                torch.cuda._sleep(int(1000 * get_cycles_per_ms()))
                del a
                gc.collect()  # free A, but its release is queued behind the busy work
                # Pre-fix this raises OutOfMemoryError; the fix trims and retries.
                b = torch.empty(b_size, dtype=torch.int8, device=dev)
                torch.cuda.synchronize()
            # Reaching here without OutOfMemoryError means the trim-and-retry ran.
            self.assertIsNotNone(b)
        finally:
            del wall, b
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(orig_fraction, dev)

    @unittest.skipIf(
        TEST_WITH_ROCM and IS_WINDOWS,
        "Windows ROCm does not report device-side asserts to the host, so the "
        "child process hangs; see https://github.com/ROCm/TheRock/issues/5565",
    )
    @slowTest
    def test_multinomial_invalid_probs_cuda(self):
        self._spawn_test_multinomial_invalid_probs_cuda([1.0, -1.0, 1.0])
        self._spawn_test_multinomial_invalid_probs_cuda([1.0, inf, 1.0])
        self._spawn_test_multinomial_invalid_probs_cuda([1.0, -inf, 1.0])
        self._spawn_test_multinomial_invalid_probs_cuda([1.0, 1.0, nan])

    @unittest.skipIf(
        TEST_WITH_ROCM and IS_WINDOWS,
        "Windows ROCm does not report device-side asserts to the host, so the "
        "child process hangs; see https://github.com/ROCm/TheRock/issues/5565",
    )
    @slowTest
    def test_index_out_of_bounds_exception_cuda(self):
        # Test that indexing out of bounds causes assert
        stderr = TestCase.runWithPytorchAPIUsageStderr("""\
#!/usr/bin/env python3

import torch
from torch.testing._internal.common_utils import (TestCase, run_tests, slowTest)

class TestThatContainsCUDAAssertFailure(TestCase):

    @slowTest
    def test_index_bounds_cuda(self):
        x = torch.arange(10, device="cuda")
        y = x[torch.tensor([11])].cpu()

if __name__ == '__main__':
    run_tests()
""")
        self.assertTrue(
            has_device_side_assert(stderr),
            lambda msg: f"{msg}\nExpected device assert error in stderr, got: {stderr}",
        )

    @slowTest
    @unittest.skipIf(
        not TEST_WITH_ROCM
        or (
            "USE_ROCM_KERNEL_ASSERT=1" not in torch.__config__.show()
            and "USE_ROCM_KERNEL_ASSERT=ON" not in torch.__config__.show()
        ),
        "requires ROCm build with USE_ROCM_KERNEL_ASSERT enabled",
    )
    def test_rocm_kernel_assert_percent_in_condition(self):
        # Device assert with '%' in #cond; stderr must match stock HIP format and
        # the subprocess must fail (assert must not compile away silently).
        code = """\
import torch
from torch.utils.cpp_extension import load_inline

cuda_source = r'''
#include <c10/macros/Macros.h>
#include <cuda_runtime.h>

__global__ void assert_mod_kernel(const int* x) {
  CUDA_KERNEL_ASSERT(x[0] % 2 == 0);
}

void trigger_device_assert() {
  int h = 1;
  int* d = nullptr;
  cudaMalloc(&d, sizeof(int));
  cudaMemcpy(d, &h, sizeof(int), cudaMemcpyHostToDevice);
  assert_mod_kernel<<<1, 1>>>(d);
  cudaDeviceSynchronize();
}
'''
cpp_source = "void trigger_device_assert();"

mod = load_inline(
    name="rocm_kernel_assert_percent_test",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["trigger_device_assert"],
    verbose=False,
)
mod.trigger_device_assert()
raise RuntimeError("device assert did not fire")
"""
        env = os.environ.copy()
        env["PYTORCH_API_USAGE_STDERR"] = "1"
        env.pop("CI", None)
        env.pop("TEST_SHOWLOCALS", None)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            env=env,
        )
        stderr = proc.stderr.decode("ascii", errors="replace")
        self.assertNotEqual(
            proc.returncode,
            0,
            msg=(
                "expected subprocess failure after device assert, "
                f"got rc={proc.returncode}\n{stderr}"
            ),
        )
        self.assertRegex(
            stderr,
            (
                r"[^\n]+:\d+: assert_mod_kernel: "
                r"Device-side assertion `x\[0\] % 2 == 0' failed\."
            ),
            msg=f"expected full HIP-format assert line in stderr, got:\n{stderr}",
        )

    @slowTest
    @unittest.skipIf(not TEST_LARGE_TENSOR, "not enough memory")
    @serialTest()
    def test_huge_index(self):
        src = torch.empty(15000000, 45, device="cuda", dtype=torch.long).random_(
            0, 2**22
        )
        idx = torch.randperm(src.shape[0], device="cuda")
        res = src[idx]
        res_cpu = src.cpu()[idx.cpu()]
        self.assertEqual(res.cpu(), res_cpu)

    def test_randint_randomness_for_large_range(self) -> None:
        # For large ranges, randint generation is slightly different. This lead to a subtle bug where some Philox
        # offsets were not calculated correctly, resulting in reused random states.
        # See https://github.com/pytorch/pytorch/issues/125224
        size = 1_000_000
        high = 6_000_000_000  # Keep this above 2**32

        def run(dev: torch.device) -> int:
            # Measure how many unique numbers are generated in 2 consecutive calls to randint. If random states are
            # reused, this will yield fewer unique numbers.
            gen = torch.Generator(device=dev)
            gen.manual_seed(0)
            t1 = torch.randint(
                0, high, [size], device=dev, generator=gen, dtype=torch.int64
            )
            t2 = torch.randint(
                0, high, [size], device=dev, generator=gen, dtype=torch.int64
            )
            return torch.stack([t1, t2]).unique().shape[0]

        # Use CPU as reference. The results should not deviate too much.
        self.assertTrue(
            abs(run(torch.device("cuda")) - run(torch.device("cpu"))) < 10_000
        )

    @largeTensorTest("20GB", "cuda")
    @serialTest()
    def test_randint_generation_for_large_numel(self) -> None:
        numel = 2**31 + 1
        s = torch.randint(2, (numel,), device="cuda", dtype=torch.int8).sum()
        self.assertTrue(s > 0, "expected randint in [0, 1] to generate nonzero values")

    @parametrize("dtype", [torch.float32, torch.double])
    def test_random_no_reused_random_states(self, dtype: torch.dtype) -> None:
        # Test if random states do not overlap between consecutive rand/randn calls.
        # See https://github.com/pytorch/pytorch/issues/125224

        def run(func, dev: torch.device, dtype: torch.dtype) -> int:
            # Measure how many unique numbers are generated in 2 consecutive calls. If random states are
            # reused, this will yield fewer unique numbers.
            size = 1000000
            gen = torch.Generator(device=dev)
            gen.manual_seed(0)
            t1 = func((size,), device=dev, generator=gen, dtype=dtype)
            t2 = func((size,), device=dev, generator=gen, dtype=dtype)
            return torch.stack([t1, t2]).unique().shape[0]

        # Use CPU as reference. The results should not deviate too much.
        for func in [torch.rand, torch.randn]:
            deviation = abs(
                run(func, torch.device("cuda"), dtype)
                - run(func, torch.device("cpu"), dtype)
            )
            self.assertTrue(deviation < 50_000, deviation)

    def test_min_max_inits(self):
        # Testing if THC_reduceAll received the correct index initialization.
        # This affects the result of THC_reduceAll operations at extreme values
        x = torch.cuda.ByteTensor([0])
        y = torch.cuda.ByteTensor([255])
        expected = torch.cuda.LongTensor([0])[0]

        _, v = x.max(dim=0)
        self.assertEqual(v, expected)

        _, v = y.min(dim=0)
        self.assertEqual(v, expected)

    def test_nvtx(self):
        # Just making sure we can see the symbols
        torch.cuda.nvtx.range_push("foo")
        torch.cuda.nvtx.mark("bar")
        torch.cuda.nvtx.range_pop()
        range_handle = torch.cuda.nvtx.range_start("range_start")
        torch.cuda.nvtx.range_end(range_handle)

    def test_bincount_ext(self):
        # ensure CUDA code coverage
        input_size = (100000,)
        w = torch.randn(input_size, dtype=torch.double, device="cuda")
        w_cpu = w.cpu()
        # test shared memory impl
        t = torch.randint(50, input_size, dtype=torch.int8, device="cuda")
        self.assertEqual(t.cpu().bincount(), t.bincount())
        self.assertEqual(t.cpu().bincount(w_cpu), t.bincount(w))
        # test global memory impl
        #   see `CUDAHistogramMemoryType` in SummaryOps.cu
        #   50000 * sizeof(int64_t) == 390 KiB, which should exceed smem of any known GPU
        t = torch.randint(50000, input_size, dtype=torch.int64, device="cuda")
        self.assertEqual(t.cpu().bincount(), t.bincount())
        self.assertEqual(t.cpu().bincount(w_cpu), t.bincount(w))

        t = torch.zeros([10], dtype=torch.int32, device="cuda")
        # 35488 * 65536 as int32 would cause overflow to negative value
        # giving negative bin offset
        t[0] = 35488
        counted = t.bincount(minlength=65536)
        self.assertEqual(torch.sum(counted), 10)

    @largeTensorTest("18GB", "cuda")
    @serialTest()
    def test_bincount_int32_overflow(self):
        # https://github.com/pytorch/pytorch/issues/189666
        # A value above INT_MAX must not overflow the bin index inside
        # kernelHistogram1D, which produced a negative bin offset and an
        # illegal memory access.
        val = torch.iinfo(torch.int32).max + 1000  # INT_MAX + 1000
        t = torch.tensor([val, val], dtype=torch.long, device="cuda")
        counted = t.bincount()
        self.assertEqual(counted.numel(), val + 1)
        self.assertEqual(counted[val].item(), 2)

    def test_tiny_half_norm_(self):
        a = torch.arange(25).cuda().float()
        a /= 100000000
        b = a.half()
        self.assertGreater(b.norm().item(), 0)

    def test_norm_type_conversion(self):
        a = torch.ones(65536).cuda().half()
        self.assertEqual(a.norm(p=0, dtype=torch.float32), 65536)

    @unittest.skipIf(not TEST_MEDIUM_TENSOR, "not enough memory")
    @serialTest()
    def test_cuda_opaque_type(self):
        x = torch.ones(600_000_000, dtype=torch.int32, device="cuda")
        y = torch.where(x > 0, x, x)
        self.assertEqual(y, x)

    def test_cuda_memory_leak_detection_propagates_errors(self):
        with self.assertRaisesRegex(
            RuntimeError, r"The size of tensor a \(3\) must match"
        ):
            with self.assertLeaksNoCudaTensors():
                x = torch.randn(3, 1, device="cuda")
                y = torch.randn(2, 1, device="cuda")
                x + y

    def test_mixed_dtype_binary_remainder_sizes(self):
        # Sizes around the 2048 / 16384 boundaries of the remainder block of the
        # mixed-dtype vectorized kernel, alone and after full blocks.
        sizes = [1, 512, 2047, 2048, 2049, 16383, 16384, 16385]
        sizes += [16384 + 512, 16384 + 2048, 3 * 16384 + 17]
        f32 = torch.float32
        for out_dtype, a_dtype, b_dtype in [
            (f32, f32, torch.bfloat16),
            (f32, torch.bfloat16, f32),
            (torch.bfloat16, torch.bfloat16, f32),
            (f32, f32, torch.half),
            (f32, torch.half, f32),
            (torch.half, torch.half, f32),
        ]:
            for n in sizes:
                a = torch.randn(n, device="cuda").to(a_dtype)
                b = torch.randn(n, device="cuda").to(b_dtype)
                out = torch.full((n + 64,), 7, device="cuda", dtype=out_dtype)
                torch.add(a, b, out=out[:n])
                self.assertEqual(out[:n], (a.double() + b.double()).to(out_dtype))
                self.assertEqual(
                    out[n:], torch.full((64,), 7, device="cuda", dtype=out_dtype)
                )
        for n in sizes:
            # Same values through the strided kernel must give identical results.
            x = torch.randn(n, device="cuda")
            y = torch.randn(n, device="cuda").bfloat16()
            x_nc = torch.empty(2 * n, device="cuda")[::2].copy_(x)
            self.assertEqual(torch.atan2(x, y), torch.atan2(x_nc, y), atol=0, rtol=0)

    @unittest.skipIf(not TEST_MEDIUM_TENSOR, "not enough memory")
    @serialTest()
    def test_cuda_kernel_loop_overflow(self):
        # Issue #24309: In extreme cases, the loop variable could overflow and continue
        # the kernel loop with a negative index, causing a RuntimeError (invalid write):
        x = torch.randn(1, 1, 1, 2**30 + 1, dtype=torch.float16, device="cuda")
        expected = x[0, 0, 0, 2**30]
        y = torch.nn.functional.avg_pool2d(x, kernel_size=1)
        torch.cuda.synchronize()
        self.assertEqual(y[0, 0, 0, 2**30], expected)

    @unittest.skipIf(not TEST_LARGE_TENSOR, "not enough memory")
    @gcIfJetson
    @serialTest()
    def test_cuda_kernel_loop_overflow_large(self):
        # Make sure input.numel() > INT_MAX is handled:
        x = torch.randn(1, 1, 1, 2**31, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(
            RuntimeError,
            r"value cannot be converted to type int32_t without overflow",
        ):
            y = torch.nn.functional.avg_pool2d(x, kernel_size=1)

        # Issue #24309: In extreme cases, the loop variable could overflow and continue
        # the kernel loop with a negative index, causing a RuntimeError (invalid write):
        x = torch.randn(1, 1, 1, 2**31 - 1, dtype=torch.float16, device="cuda")
        expected = x[0, 0, 0, 2**31 - 2]
        y = torch.nn.functional.avg_pool2d(x, kernel_size=1)
        torch.cuda.synchronize()
        self.assertEqual(y[0, 0, 0, 2**31 - 2], expected)

    # this might create a reference cycle on self...
    def _make_multiply_in_stream(self):
        class MultiplyInStream(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, val):
                ctx.val = val
                ctx.stream = torch.cuda.current_stream()
                return x * val

            @staticmethod
            def backward(ctx, grad):
                self.assertEqual(torch.cuda.current_stream(), ctx.stream)
                # delays the operation in the background stream
                torch.cuda._sleep(1000 * 5000)
                return grad * ctx.val, None

        return MultiplyInStream

    @skipCUDANonDefaultStreamIf(True)
    def test_streaming_backwards_sync(self):
        default_stream = torch.cuda.current_stream()
        stream = torch.cuda.Stream()

        MultiplyInStream = self._make_multiply_in_stream()

        # Tests using grads outside the backward() stream context
        # See "Stream semantics of backward passes" on https://pytorch.org/docs/stable/notes/cuda.html
        x = torch.randn(5, 5, device="cuda", requires_grad=True)
        with torch.cuda.stream(stream):
            stream.wait_stream(default_stream)
            output = MultiplyInStream.apply(x, 2)
            output.sum().backward()
        # sync needed
        default_stream.wait_stream(stream)
        self.assertEqual(x.grad, torch.ones_like(x) * 2)
        self.assertEqual(torch.cuda.current_stream(), default_stream)

        # Tests that using grads in the same stream context as backward()
        # is safe regardless what streams bwd ops ran on
        bwd_ambient_stream = torch.cuda.Stream()
        x = torch.randn(5, 5, device="cuda", requires_grad=True)
        with torch.cuda.stream(stream):
            stream.wait_stream(default_stream)
            output = MultiplyInStream.apply(x, 3)
        with torch.cuda.stream(bwd_ambient_stream):
            bwd_ambient_stream.wait_stream(stream)
            output.sum().backward()
            # x was first used on "stream" so its AccumulateGrad leaf should run on "stream".
            # The end of backward() should have synced "bwd_ambient_stream" with "stream"
            # so it should be safe to use x.grad here without any syncs.
            self.assertEqual(x.grad, torch.ones_like(x) * 3)
            self.assertEqual(torch.cuda.current_stream(), bwd_ambient_stream)

    def test_streaming_backwards_multiple_streams(self):
        MultiplyInStream = self._make_multiply_in_stream()

        class StreamModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.event = torch.cuda.Event()
                self.stream0 = torch.cuda.Stream()
                self.stream1 = torch.cuda.Stream()

            def forward(self, x, x_first_use_on_ambient):
                if x_first_use_on_ambient:
                    x0 = x.clone()
                self.stream0.wait_stream(torch.cuda.current_stream())
                self.stream1.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream0):
                    if not x_first_use_on_ambient:
                        x0 = x.clone()
                    y0 = MultiplyInStream.apply(x0, 2)
                    self.event.record(stream=torch.cuda.current_stream())

                with torch.cuda.stream(self.stream1):
                    y1 = MultiplyInStream.apply(x, 3)
                    self.stream1.wait_event(self.event)
                    return y0 + y1

        stream = torch.cuda.Stream()

        for x_first_use_on_ambient in (True, False):
            # the out_of_place=False, iters=1 case stresses if proper syncs are inserted
            # when grads are initially None and stolen by backward ops.
            for out_of_place, iters in ((True, 1), (False, 1), (False, 5)):
                with torch.cuda.stream(stream):
                    x = torch.randn(5, 5, device="cuda", requires_grad=True)
                    model = StreamModel().cuda()
                    x.register_hook(
                        lambda grad: self.assertEqual(
                            torch.cuda.current_stream(),
                            stream if x_first_use_on_ambient else model.stream0,
                        )
                    )
                    for p in model.parameters():
                        self.assertTrue(p.grad is None)
                    for _ in range(iters):
                        loss = model(x, x_first_use_on_ambient).sum()
                        if out_of_place:
                            x_grad = torch.autograd.grad((loss,), (x,))[0]
                        else:
                            loss.backward()
                # See "Stream semantics of backward passes" on https://pytorch.org/docs/stable/notes/cuda.html
                torch.cuda.current_stream().wait_stream(stream)

                if out_of_place:
                    self.assertEqual(x_grad, torch.ones_like(x) * 5 * iters)
                else:
                    self.assertEqual(x.grad, torch.ones_like(x) * 5 * iters)

    def test_streaming_backwards_sync_graph_root(self):
        # This function tests if bwd ops running on a side stream properly sync with the GraphRoot.
        # The potential bug it targets is a race condition. The test uses multiple trials and
        # torch.cuda._sleep such that if the race condition exists, the test will almost certainly fail,
        # but there's a chance it may spuriously pass. Passing does not guarantee the backend is bug-free,
        # but failure does guarantee there is a bug.
        fwd_bwd_op_stream = torch.cuda.Stream()
        bwd_ambient_stream = torch.cuda.Stream()
        # We need these streams to be different otherwise the test is meaningless.
        self.assertTrue(fwd_bwd_op_stream != bwd_ambient_stream)

        size = int(1e3)

        a = torch.full((size,), 2.0, device="cuda", requires_grad=True)
        b = torch.full((size,), 3.0, device="cuda", requires_grad=True)

        # I don't think we need any manual record_streams below.
        # a and b remain in scope for the entire test.
        # c and grad remain in scope for each iteration, and there's a full sync between iterations.
        for trial in range(5):
            torch.cuda.synchronize()
            a.grad = b.grad = None
            with torch.cuda.stream(fwd_bwd_op_stream):
                c = a * b

            with torch.cuda.stream(bwd_ambient_stream):
                torch.cuda.synchronize()
                # Long-running dummy kernel on bwd_ambient_stream delays filling of grad
                torch.cuda._sleep(int(50 * get_cycles_per_ms()))
                # Fills grad on bwd_ambient_stream
                grad = torch.full((size,), float(trial + 1), device="cuda")

                # Bwd ops still run on fwd_bwd_ops_stream, so the following will likely fail if
                # bwd ops don't sync with bwd_ambient_stream before consuming grad.
                torch.autograd.backward(tensors=c, grad_tensors=grad)

                # See https://github.com/pytorch/pytorch/issues/47028
                # assertEquals below run on bwd_ambient_stream, so this test may also fail
                # if backward() fails to sync with bwd_ambient_stream at the end.
                # Synchronizing here works around the issue until a proper fix can be made.
                torch.cuda.synchronize()
                with torch.no_grad():
                    self.assertEqual(a.grad, grad * b)
                    self.assertEqual(b.grad, grad * a)

    def test_streaming_backwards_callback(self):
        # Tests if autograd callbacks sync properly with respect to leaf streams and
        # the user-facing stream surrounding backward(). If it fails, first suspect is
        # sync logic where  "final_callbacks_" are called in torch/csrc/autograd/engine.cpp
        MultiplyInStream = self._make_multiply_in_stream()

        size = int(1e3)
        a = torch.full((size,), 1, device="cuda", dtype=torch.float, requires_grad=True)
        b = torch.full((size,), 1, device="cuda", dtype=torch.float, requires_grad=True)

        s0 = torch.cuda.Stream()
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()

        stash = []

        # sets up a nontrivial structure of leaf streams
        s0.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s0):
            c = MultiplyInStream.apply(a, 2)

        s1.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s1):
            d = MultiplyInStream.apply(b, 3)
            s1.wait_stream(s0)
            e = c * d

            def clone_leaf_grads():
                stash.append(a.grad.clone())
                stash.append(b.grad.clone())

            # Use a hook on e to install the callback
            e.register_hook(
                lambda grad: torch.autograd.Variable._execution_engine.queue_callback(
                    clone_leaf_grads
                )
            )

        s2.wait_stream(s1)
        with torch.cuda.stream(s2):
            e.sum().backward()
            # The autograd engine should sync s2 with all leaf streams then run the callback clone_leaf_grads on s2.
            # If those things happened properly, checking the values of the cloned grads on s2 should be safe:
            self.assertEqual(stash[0], torch.full_like(a, 6))
            self.assertEqual(stash[1], torch.full_like(a, 6))

    @unittest.skipIf(
        TEST_WITH_ROCM and IS_WINDOWS,
        "Windows ROCm does not report device-side asserts to the host, so the "
        "child process hangs; see https://github.com/ROCm/TheRock/issues/5565",
    )
    def test_fixed_cuda_assert_async(self):
        with self.assertRaisesRegex(
            RuntimeError, "Boolean value of Tensor with no values is ambiguous"
        ):
            torch._assert_async(torch.tensor([], device="cuda"))
        with self.assertRaisesRegex(
            RuntimeError,
            "Boolean value of Tensor with more than one value is ambiguous",
        ):
            torch._assert_async(torch.tensor([0, 0], device="cuda"))

        torch._assert_async(torch.tensor(1, device="cuda"))
        torch._assert_async(torch.tensor(0.1, device="cuda"))
        torch._assert_async(torch.tensor(-0.1, device="cuda"))
        torch._assert_async(torch.tensor(True, device="cuda"))
        torch._assert_async(torch.tensor(0 + 0.1j, device="cuda"))

        fail_stmts = [
            "torch._assert_async(torch.tensor(0, device='cuda'))",
            "torch._assert_async(torch.tensor(0.0, device='cuda'))",
            "torch._assert_async(torch.tensor(False, device='cuda'))",
            "torch._assert_async(torch.tensor(0 + 0j, device='cuda'))",
        ]

        import subprocess

        for stmt in fail_stmts:
            with self.subTest(stmt=stmt):
                r = subprocess.call(
                    [
                        sys.executable,
                        "-c",
                        f"""\
import torch

{stmt}
torch.cuda.synchronize()
""",
                    ]
                )
                self.assertTrue(r != 0)

    @unittest.skipIf(
        TEST_WITH_ROCM or IS_WINDOWS,
        "ROCm and Windows kernel asserts don't print the message",
    )
    def test_fixed_cuda_assert_async_msg(self):
        for value in ["0", "0j"]:
            with self.subTest(value=value):
                r = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        f"""\
import torch

torch._assert_async(torch.tensor({value}, device='cuda'), 'assert_async custom message')
torch.cuda.synchronize()
""",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("assert_async custom message", r.stdout)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "FAIL")
    def test_cublas_multiple_threads_same_device(self):
        # Note, these parameters should be very carefully tuned
        # Too small number makes it hard for the racing condition
        # to happen, while too large number sometimes cause hang
        size = 1024
        num_threads = 2
        trials = 3
        test_iters = 100

        weight = torch.ones((size, size), device="cuda")
        results = {}
        barrier = threading.Barrier(num_threads)

        def _worker(t):
            my_stream = torch.cuda.Stream()
            # Hard sync so we don't need to worry about creating and using tensors
            # across streams or the fact that default streams are thread-local.
            # Those issues are not the target of this test.
            torch.cuda.synchronize()
            # Line up threads to increase likelihood of race conditions.
            barrier.wait()
            with torch.cuda.stream(my_stream):
                for _ in range(test_iters):
                    # If all threads are sharing the same cublas handle,
                    # the following sequence may occur:
                    # thread 0 calls cublasSetStream()
                    # thread 1 calls cublasSetStream()
                    # thread 0 launches its raw gemm, which it thinks is in
                    #          its own stream, but is actually in thread 1's stream.
                    # thread 0 enqueues its div_, which IS in its own stream,
                    #          but actually now races with its gemm.
                    results[t] = torch.mm(results[t], weight)
                    results[t].div_(float(size))
            torch.cuda.synchronize()

        for _ in range(trials):
            for t in range(num_threads):
                results[t] = torch.ones((size, size), device="cuda")

            threads = [
                threading.Thread(target=_worker, args=(t,)) for t in range(num_threads)
            ]

            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            for t in range(num_threads):
                self.assertEqual(results[t].sum().item(), size * size)

    # Test is flaky on Windows (https://github.com/pytorch/pytorch/issues/57401)
    @unittest.skipIf(IS_WINDOWS, "Test is flaky on Windows (see issue 57401)")
    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_cudnn_multiple_threads_same_device(self):
        # This function is intended to test the lazy creation and reuse of per-thread
        # cudnn handles on each device in aten/src/ATen/cudnn/Handles.cpp.
        # Failure here likely indicates something wrong with that logic.
        weight = torch.ones((1, 1, 2, 2), device="cuda")

        results = {}

        num_threads = 2
        trials = 3
        test_iters = 1000
        barrier = threading.Barrier(num_threads)

        with torch.backends.cudnn.flags(enabled=True):

            def _worker(t):
                my_stream = torch.cuda.Stream()
                # Hard sync so we don't need to worry about creating and using tensors
                # across streams or the fact that default streams are thread-local.
                # Those issues are not the target of this test.
                torch.cuda.synchronize()
                # Line up threads to increase likelihood of race conditions.
                barrier.wait()
                with torch.cuda.stream(my_stream):
                    for _ in range(test_iters):
                        # If all threads are sharing the same cudnn handle,
                        # the following sequence may occur:
                        # thread 0 calls setCuDNNStreamToCurrent()
                        # thread 1 calls setCuDNNStreamToCurrent()
                        # thread 0 launches its raw convolution, which it thinks is in
                        #          its own stream, but is actually in thread 1's stream.
                        # thread 0 enqueues its div_, which IS in its own stream,
                        #          but now races with its convolution.
                        results[t] = torch.nn.functional.conv2d(
                            results[t], weight, padding=0
                        )
                        results[t].div_(4.0)
                torch.cuda.synchronize()

            for _ in range(trials):
                for t in range(num_threads):
                    results[t] = torch.ones((1, 1, 2048, 2048), device="cuda")

                threads = [
                    threading.Thread(target=_worker, args=(t,))
                    for t in range(num_threads)
                ]

                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

                for t in range(num_threads):
                    self.assertEqual(
                        results[t].sum().item(),
                        (2048 - test_iters) * (2048 - test_iters),
                    )

    @slowTest
    @unittest.skipIf(not TEST_LARGE_TENSOR, "not enough memory")
    @serialTest()
    def test_max_large_axis(self):
        x = torch.zeros(2**32, device="cuda", dtype=torch.int8)
        x[-1] = 1
        val, idx = x.max(0)
        self.assertEqual(val, 1)
        self.assertEqual(idx, x.shape[0] - 1)

    @unittest.skipIf(not TEST_NUMPY, "Numpy not found")
    def test_to_numpy(self):
        self.assertRaises(TypeError, lambda: torch.empty(1, device="cuda").numpy())

    def test_accelerator_default_generator(self):
        torch.cuda.init()
        for index in range(torch.accelerator.device_count()):
            cuda_default_generator = torch.cuda.default_generators[index]
            acc_default_generator = torch._C._accelerator_getDefaultGenerator(index)
            self.assertEqual(
                cuda_default_generator.device, acc_default_generator.device
            )
            # Verify they share the same underlying GeneratorImpl
            self.assertEqual(
                cuda_default_generator.get_state(),
                acc_default_generator.get_state(),
            )
            cuda_default_generator.manual_seed(42)
            self.assertEqual(acc_default_generator.initial_seed(), 42)
            # Verify state stays in sync after reseeding
            cuda_default_generator.seed()
            self.assertEqual(
                cuda_default_generator.get_state(),
                acc_default_generator.get_state(),
            )

    def test_graph_is_current_stream_capturing(self):
        self.assertFalse(torch.cuda.is_current_stream_capturing())

        if TEST_CUDA and (not TEST_WITH_ROCM):
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                g = torch.cuda.CUDAGraph()
                self.assertFalse(torch.cuda.is_current_stream_capturing())
                self.assertFalse(s.is_capturing())
                g.capture_begin()
                self.assertTrue(torch.cuda.is_current_stream_capturing())
                self.assertTrue(s.is_capturing())
                g.capture_end()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @parametrize("pool_kind", ["native", "python"])
    @decorateIf(
        requires_cuda_python_bindings, lambda params: params["pool_kind"] == "python"
    )
    def test_graph_capture_oom_keeps_cached_segments(self, pool_kind):
        # https://github.com/pytorch/pytorch/issues/159594: running out of memory
        # during capture must not free the pool's oversize cached segment, because
        # cudaFree or a custom allocator's free invalidates the capture.
        # Use a subprocess, because a regression leaves an invalid capture open.
        script = """
import json
import sys
import torch

MiB = 1 << 20
state = {"capturing": False, "fail_alloc": False, "frees_during_capture": 0}
if sys.argv[1] == "python":
    from cuda.bindings import runtime

    def alloc(size, device, stream):
        if state["fail_alloc"]:
            return None
        err, ptr = runtime.cudaMalloc(size)
        return int(ptr) if err == runtime.cudaError_t.cudaSuccess else None

    def free(ptr, size, device, stream):
        state["frees_during_capture"] += state["capturing"]
        runtime.cudaFree(ptr)

    pool = torch.cuda.MemPool.from_py_allocator(alloc, free)
else:
    # Allows the 40 MiB segment, but not another 20 MiB.
    total = torch.cuda.get_device_properties(0).total_memory
    limit = torch.cuda.memory_reserved() + 50 * MiB
    torch.cuda.set_per_process_memory_fraction(limit / total)
    pool = torch.cuda.MemPool()
stream = torch.cuda.Stream()
with torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
    # Larger than max_split_size, so the 20 MiB request cannot reuse it.
    cached = torch.empty(40 * MiB, dtype=torch.uint8, device="cuda")
del cached
stream.synchronize()
graph = torch.cuda.CUDAGraph()
state["capturing"] = state["fail_alloc"] = True
try:
    with torch.cuda.graph(graph, pool=pool.id, stream=stream):
        torch.empty(20 * MiB, dtype=torch.uint8, device="cuda")
    result = "allocated"
except torch.OutOfMemoryError:
    result = "out of memory"
except Exception as error:
    result = type(error).__name__
state["capturing"] = False
segments = [s["total_size"] for s in pool.snapshot()]
print(json.dumps({**state, "result": result, "segments_kept": segments == [40 * MiB]}))
"""
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
        proc = subprocess.run(
            [sys.executable, "-c", script, pool_kind],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(result["result"], "out of memory", proc.stderr)
        self.assertEqual(result["frees_during_capture"], 0)
        self.assertTrue(result["segments_kept"])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_skips_garbage_collection(self):
        # Garbage collection frees cached default-pool segments with cudaFree,
        # which invalidates a capture. Use a subprocess, because a regression
        # leaves an invalid capture open. torch.cuda.graph calls empty_cache, so
        # the script calls capture_begin directly.
        script = """
import json
import torch

MiB = 1 << 20
total = torch.cuda.get_device_properties(0).total_memory
# Garbage collection starts above 0.1 * 256 MiB of segments.
torch.cuda.set_per_process_memory_fraction(256 * MiB / total)
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    # Cache a small segment for the allocations of capture_begin, so that they
    # do not start garbage collection before the capture.
    torch.empty(1, device="cuda")
cached = torch.empty(40 * MiB, dtype=torch.uint8, device="cuda")
del cached
torch.cuda.synchronize()

def frees():
    return torch.cuda.memory_stats()["num_device_free"]

before = frees()
graph = torch.cuda.CUDAGraph()
try:
    with torch.cuda.stream(stream):
        graph.capture_begin()
        torch.empty(20 * MiB, dtype=torch.uint8, device="cuda")
        graph.capture_end()
    result = "captured"
except Exception as error:
    result = type(error).__name__
during = frees() - before
# Outside of capture, garbage collection frees the cached segment.
torch.empty(60 * MiB, dtype=torch.uint8, device="cuda")
print(json.dumps({"result": result, "frees_during": during, "frees_after": frees() - before - during}))
"""
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.1"
        proc = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        expected = {"result": "captured", "frees_during": 0, "frees_after": 1}
        self.assertEqual(result, expected, proc.stderr)

    def _allocate_graph_temporary(self, state, value):
        temporary = torch.empty(LARGE_BUFFER // 4, device="cuda")
        temporary.fill_(value)
        state.add_(temporary[0])
        return temporary.data_ptr()

    def _replay_conditional_graph(self, graph, pred, state, value, expected):
        state.zero_()
        pred.fill_(value)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(state.item(), expected)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_simple(self):
        s = torch.cuda.Stream()

        with torch.cuda.stream(s):
            a = torch.full((1000,), 1, device="cuda")
            g = torch.cuda.CUDAGraph()
            torch.cuda.empty_cache()
            g.capture_begin()
            b = a
            for _ in range(10):
                b = b + 1
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)

        g.replay()

        self.assertEqual(b.sum().item(), 11000.0)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        not torch.cuda.get_arch_list(),
        "torch was built without CUDA kernels (GPU sections stripped)",
    )
    def test_graph_scalar_assignment(self):
        x = torch.zeros(2, 2, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x[0, 1] = 5.0

        x.zero_()  # Reset the side-effect of capture execution
        g.replay()
        self.assertEqual(x[0, 1].item(), 5.0)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_masked_fill_scalar_assignment(self):
        x = torch.zeros(2, 2, device="cuda")
        mask = torch.tensor([[True, False], [False, True]], device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x[mask] = 5.0

        x.zero_()  # Reset the side-effect of capture execution
        g.replay()
        expected = torch.tensor([[5.0, 0.0], [0.0, 5.0]], device="cuda")
        self.assertEqual(x, expected)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_advanced_index_scalar_assignment(self):
        x = torch.zeros(2, 2, device="cuda")
        indices = torch.tensor([0, 1], device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x[indices, indices] = 5.0

        x.zero_()  # Reset the side-effect of capture execution
        g.replay()
        expected = torch.tensor([[5.0, 0.0], [0.0, 5.0]], device="cuda")
        self.assertEqual(x, expected)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_stale_default_stream_error(self):
        """Default-stream warmup + side-stream capture raises a clear error
        (not an opaque CUDA crash) when override is not enabled."""
        default_stream = torch.cuda.default_stream()
        with torch.cuda.stream(default_stream):
            model = torch.nn.Linear(32, 32).cuda()
            x = torch.ones(4, 32, device="cuda")
            loss = model(x).sum()
            loss.backward()
            model.zero_grad()

        s = torch.cuda.Stream()
        static_x = torch.ones(4, 32, device="cuda")

        with torch.cuda.stream(s):
            static_loss = model(static_x).sum()
            static_loss.backward()
            model.zero_grad()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            g.capture_begin(capture_error_mode="relaxed")
            try:
                with self.assertRaisesRegex(
                    RuntimeError, "stale reference to the default stream"
                ):
                    static_loss = model(static_x).sum()
                    static_loss.backward()
            finally:
                g.capture_end()
        torch.cuda.synchronize()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_override_stale_stream_default_warmup(self):
        """override_stale_capture_stream fixes default-stream warmup +
        side-stream capture."""
        default_stream = torch.cuda.default_stream()
        with torch.cuda.stream(default_stream):
            model = torch.nn.Linear(32, 32).cuda()
            x = torch.ones(4, 32, device="cuda")
            loss = model(x).sum()
            loss.backward()
            model.zero_grad()

        s = torch.cuda.Stream()
        static_x = torch.ones(4, 32, device="cuda")

        torch.autograd.graph.set_override_stale_capture_stream(True)
        try:
            with torch.cuda.stream(s):
                static_loss = model(static_x).sum()
                static_loss.backward()
                model.zero_grad()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                g.capture_begin()
                static_loss = model(static_x).sum()
                static_loss.backward()
                g.capture_end()
            torch.cuda.current_stream().wait_stream(s)
            g.replay()
            torch.cuda.synchronize()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
        finally:
            torch.autograd.graph.set_override_stale_capture_stream(False)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_override_stale_stream_side_warmup(self):
        """override_stale_capture_stream fixes side-stream warmup +
        different side-stream capture."""
        warmup_stream = torch.cuda.Stream()
        capture_stream = torch.cuda.Stream()

        with torch.cuda.stream(warmup_stream):
            model = torch.nn.Linear(32, 32).cuda()
            x = torch.ones(4, 32, device="cuda")
            loss = model(x).sum()
            loss.backward()
            model.zero_grad()
            static_x = torch.ones(4, 32, device="cuda")

        torch.cuda.synchronize()

        torch.autograd.graph.set_override_stale_capture_stream(True)
        try:
            with torch.cuda.stream(capture_stream):
                static_loss = model(static_x).sum()
                static_loss.backward()
                model.zero_grad()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                g.capture_begin()
                static_loss = model(static_x).sum()
                static_loss.backward()
                g.capture_end()

            torch.cuda.current_stream().wait_stream(capture_stream)
            g.replay()
            torch.cuda.synchronize()

            for p in model.parameters():
                self.assertIsNotNone(p.grad)
        finally:
            torch.autograd.graph.set_override_stale_capture_stream(False)

    class _NoWgrad(torch.autograd.Function):
        """Uses the weight in forward but returns an undefined grad for it
        (delayed-wgrad pattern: the real wgrad is computed out of band)."""

        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(w)
            return x @ w.t()

        @staticmethod
        def backward(ctx, gy):
            (w,) = ctx.saved_tensors
            return gy @ w, None

    def _warmup_no_wgrad(self):
        """Warmup on the default stream so the weight's AccumulateGrad caches
        a stale (default) stream, then return (x, w, keepalive).

        AccumulateGrad nodes are cached weakly: `keepalive` retains the warmup
        graph so the stale node survives until capture (as DDP/FSDP do by
        stashing grad accumulators)."""
        w = torch.nn.Parameter(torch.randn(16, 16, device="cuda"))
        x = torch.randn(4, 16, device="cuda")
        for _ in range(3):
            y = self._NoWgrad.apply(x, w)
            y.sum().backward(retain_graph=True)
        torch.cuda.synchronize()
        return x, w, y

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_undefined_grad_stale_leaf_error(self):
        """A leaf whose incoming grads are all undefined short-circuits out
        of the input buffer before stream reconciliation, so the override
        cannot fix its stale stream; the end-of-backward leaf sync must raise
        a clear error instead of invalidating the capture."""
        x, w, keepalive = self._warmup_no_wgrad()

        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            g = torch.cuda.CUDAGraph()
            g.capture_begin(capture_error_mode="relaxed")
            try:
                with self.assertRaisesRegex(
                    RuntimeError, "across the capture boundary"
                ):
                    self._NoWgrad.apply(x, w).sum().backward()
            finally:
                g.capture_end()
        torch.cuda.synchronize()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_undefined_grad_stale_leaf_override(self):
        """With the override enabled, the meaningless sync with the stale
        undefined-grad leaf is skipped and capture + replay succeed."""
        x, w, keepalive = self._warmup_no_wgrad()

        torch.autograd.graph.set_override_stale_capture_stream(True)
        try:
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                g = torch.cuda.CUDAGraph()
                g.capture_begin()
                self._NoWgrad.apply(x, w).sum().backward()
                g.capture_end()
            torch.cuda.current_stream().wait_stream(s)
            g.replay()
            torch.cuda.synchronize()
            self.assertIsNone(w.grad)
        finally:
            torch.autograd.graph.set_override_stale_capture_stream(False)

    class _CpuComputeCudaWeight(torch.autograd.Function):
        """CPU compute that references a CUDA weight: its AccumulateGrad is
        created where apply() runs, and the weight's grad is undefined."""

        @staticmethod
        def forward(ctx, x_cpu, w_cuda):
            return x_cpu * 2

        @staticmethod
        def backward(ctx, g):
            return g * 2, None

    def _capture_reverse_leaf(self):
        """Build the reverse crossing: the weight's AccumulateGrad is created
        inside the capture (its metadata stream is the capturing stream), and
        backward() runs with the non-capturing default stream current. The
        CPU root and CPU intermediate nodes produce no other stream syncs, so
        the end-of-backward leaf sync is the only capture crossing."""
        w = torch.nn.Parameter(torch.randn(8, device="cuda"))
        x = torch.randn(8)  # CPU

        s = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            g.capture_begin(capture_error_mode="relaxed")
            torch.ones(4, device="cuda").mul_(2)  # non-empty capture
            loss = self._CpuComputeCudaWeight.apply(x, w).sum()
        return g, s, loss

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_capturing_leaf_noncapturing_caller_error(self):
        """Reverse direction of the leaf-sync guard: leaf stream capturing,
        caller stream not."""
        g, s, loss = self._capture_reverse_leaf()
        try:
            with self.assertRaisesRegex(RuntimeError, "across the capture boundary"):
                loss.backward()
        finally:
            with torch.cuda.stream(s):
                g.capture_end()
        torch.cuda.synchronize()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_capturing_leaf_noncapturing_caller_override(self):
        """Reverse direction with the override: the sync is skipped and the
        capture completes and replays."""
        torch.autograd.graph.set_override_stale_capture_stream(True)
        try:
            g, s, loss = self._capture_reverse_leaf()
            loss.backward()
            with torch.cuda.stream(s):
                g.capture_end()
            torch.cuda.current_stream().wait_stream(s)
            g.replay()
            torch.cuda.synchronize()
        finally:
            torch.autograd.graph.set_override_stale_capture_stream(False)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graphsafe_set_get_rng_state(self):
        # Define a function to create generator states, with optional graph registration
        def create_states(generator):
            """Initializes generator states and registers them with a CUDA graph if provided."""
            # Ensure the CUDA generator is initialized
            torch.rand(1, device="cuda")
            generator.manual_seed(0)

            # Save the current state of the generator
            old_state = generator.graphsafe_get_state()
            # Create and save a cloned state of the generator
            new_state = generator.clone_state()
            # Return the original generator and its two states
            return generator, old_state, new_state

        # Define a function to perform specific RNG actions using the generator's states
        def perform_random_generation_steps(generator_state):
            generator, old_state, new_state = generator_state
            random_values = []

            # Generate random numbers with the new generator state
            generator.graphsafe_set_state(new_state)
            random_values.append(torch.rand(5, device="cuda", generator=generator))

            # Generate random numbers twice with the old generator state
            generator.graphsafe_set_state(old_state)
            random_values.extend(
                [torch.rand(5, device="cuda", generator=generator) for _ in range(2)]
            )

            return random_values

        # Define a function to retrieve the final offsets of the original and new generator states
        def get_final_offsets_of_states(generator_state):
            _, old_state, new_state = generator_state
            old_state_offset = old_state.get_offset()
            new_state_offset = new_state.get_offset()
            return old_state_offset, new_state_offset

        # Set up and test a new CUDA generator
        generator = torch.Generator(device="cuda")
        generator_state = create_states(generator)

        # Set up and test the default CUDA generator with a CUDA Graph
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        default_generator = torch.cuda.default_generators[0]
        default_generator_state = create_states(default_generator)

        # Perform random number generation within a CUDA graph
        with torch.cuda.stream(s):
            g.capture_begin()
            graphed_random_values = perform_random_generation_steps(
                default_generator_state
            )
            g.capture_end()

        # Synchronize the streams and replay the graph
        torch.cuda.current_stream().wait_stream(s)
        for _ in range(3):
            random_values = perform_random_generation_steps(generator_state)
            g.replay()
            offset = get_final_offsets_of_states(generator_state)
            graph_offset = get_final_offsets_of_states(default_generator_state)

            # Compare the final offsets of states for both generators to ensure consistency
            self.assertEqual(offset, graph_offset)
            # Compare the states generated outside and inside the graph
            self.assertEqual(random_values, graphed_random_values)

    def test_philox_state_eager(self):
        g = torch.Generator(device="cuda")
        g.manual_seed(123)
        seed_t, off_t, intra_t = g.philox_state(8)
        self.assertEqual(seed_t.item(), g.initial_seed())
        self.assertEqual(off_t.item(), 0)
        self.assertEqual(intra_t.item(), 0)
        # Outside capture all three are CPU tensors (PhiloxCudaState's
        # HostState); during capture seed/offset are CUDA (DevState).
        for t in (seed_t, off_t, intra_t):
            self.assertEqual(t.dtype, torch.int64)
            self.assertEqual(t.shape, (1,))
            self.assertEqual(t.device.type, "cpu")
        self.assertEqual(g.get_offset(), 8)
        _, off_t, _ = g.philox_state(8)
        self.assertEqual(off_t.item(), 8)
        self.assertEqual(g.get_offset(), 16)

    def test_philox_state_rounds_increment_to_multiple_of_4(self):
        g = torch.Generator(device="cuda")
        g.manual_seed(0)
        g.philox_state(1)
        self.assertEqual(g.get_offset(), 4)
        g.philox_state(5)
        self.assertEqual(g.get_offset(), 12)

    def test_philox_state_large_seed_reinterpreted_as_int64(self):
        # Seeds >= 2**63 come back reinterpreted as negative int64.
        g = torch.Generator(device="cuda")
        seed = (1 << 64) - 3
        g.manual_seed(seed)
        seed_t, _, _ = g.philox_state(4)
        self.assertEqual(seed_t.item() & ((1 << 64) - 1), seed)

    def test_philox_state_offset_overflows_int64(self):
        # The C++ offset is uint64. The returned tensor carries its exact
        # bits in int64, so offsets >= 2**63 read back negative via .item()
        # and are recovered with `& (2**64 - 1)`. Advancement wraps modulo
        # 2**64 in uint64 space: from 2**64 - 4, reserving 4 lands on 0.
        g = torch.Generator(device="cuda")
        g.manual_seed(0)
        big = (1 << 64) - 4
        g.set_offset(big)
        _, off_t, _ = g.philox_state(4)
        self.assertEqual(off_t.item() & ((1 << 64) - 1), big)
        self.assertEqual(g.get_offset(), 0)

    def test_philox_state_composes_with_eager_ops(self):
        # A reservation must consume the same Philox stream positions an
        # eager kernel would, so subsequent eager ops are reproducible via
        # set_offset.
        g = torch.Generator(device="cuda")
        g.manual_seed(0)
        torch.rand(1000, device="cuda", generator=g)
        off = g.get_offset()
        g.philox_state(4)
        b = torch.rand(1000, device="cuda", generator=g)
        g.manual_seed(0)
        g.set_offset(off + 4)
        self.assertEqual(torch.rand(1000, device="cuda", generator=g), b)

    def test_philox_state_advances_default_generator(self):
        # Reserving through the default generator advances the global state
        # that generator-less ops consume, by exactly the reserved amount.
        g = torch.cuda.default_generators[0]
        g.manual_seed(0)
        ref = torch.rand(1000, device="cuda")
        g.manual_seed(0)
        _, off_t, _ = g.philox_state(4)
        self.assertEqual(off_t.item(), 0)
        shifted = torch.rand(1000, device="cuda")
        self.assertNotEqual(shifted, ref)
        g.manual_seed(0)
        g.set_offset(4)
        self.assertEqual(torch.rand(1000, device="cuda"), shifted, atol=0, rtol=0)

    def test_philox_state_errors(self):
        cpu_gen = torch.Generator()
        with self.assertRaisesRegex(NotImplementedError, "philox_state"):
            cpu_gen.philox_state(4)
        g = torch.Generator(device="cuda")
        with self.assertRaisesRegex(OverflowError, "negative"):
            g.philox_state(-1)
        with self.assertRaisesRegex(RuntimeError, "expected an int"):
            g.philox_state(1.5)

    def test_philox_state_graphsafe_shared_state(self):
        g = torch.Generator(device="cuda")
        g.manual_seed(0)
        new_state = g.clone_state()
        g.graphsafe_set_state(new_state)
        g.philox_state(8)
        self.assertEqual(new_state.get_offset(), 8)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_philox_state_graph_capture(self):
        torch.rand(1, device="cuda")
        g = torch.cuda.default_generators[0]
        g.manual_seed(0)
        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        x = torch.zeros(1, device="cuda")
        with torch.cuda.stream(s):
            graph.capture_begin()
            seed_t, off_t, intra_t0 = g.philox_state(1)
            x += 1
            _, _, intra_t1 = g.philox_state(5)
            graph.capture_end()
        torch.cuda.current_stream().wait_stream(s)

        self.assertEqual(seed_t.device.type, "cuda")
        self.assertEqual(off_t.device.type, "cuda")
        self.assertEqual(intra_t0.item(), 0)
        self.assertEqual(intra_t1.item(), 4)

        # Each replay refills the extragraph tensors with the generator's
        # current (seed, offset) and advances the offset by the whole-graph
        # increment.
        for _ in range(2):
            offset_before = g.get_offset()
            graph.replay()
            self.assertEqual(seed_t.item(), g.initial_seed())
            self.assertEqual(off_t.item(), offset_before)
            self.assertEqual(g.get_offset(), offset_before + 12)

        # The returned aliases must not allow reallocating the capture
        # state's storage out from under the captured graph.
        data_ptr = seed_t.data_ptr()
        with self.assertRaisesRegex(RuntimeError, "not resizable"):
            seed_t.resize_(64)
        self.assertEqual(seed_t.data_ptr(), data_ptr)

    @skipIfRocmVersionLessThan((7, 14))
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rng_after_failed_capture(self):
        """Test that a stream can be captured again for RNG after a failed capture."""
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_stats()["active.all.current"]

        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        x = torch.ones(1, device="cuda")

        with torch.cuda.stream(stream):
            graph.capture_begin()
            with self.assertRaises(RuntimeError):
                (x + 1).item()
            with self.assertRaises(RuntimeError):
                graph.capture_end()

        torch.cuda.current_stream().wait_stream(stream)

        result = torch.randn(4, device="cuda")
        self.assertEqual(result.shape, (4,))

        # Capture again on the same stream to verify recovery
        new_graph = torch.cuda.CUDAGraph()
        buf = torch.empty(4, device="cuda")
        with torch.cuda.stream(stream):
            new_graph.capture_begin()
            buf.copy_(torch.randn_like(buf))
            new_graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)
        buf.zero_()
        new_graph.replay()
        torch.cuda.synchronize()
        self.assertFalse(torch.allclose(buf, torch.zeros_like(buf)))

        # Cleanup: verify all allocations are freed
        del graph, new_graph, buf, x, result
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_stats()["active.all.current"]
        self.assertEqual(
            after, baseline, "Leaked CUDA/RNG allocations after failed capture test"
        )

    @skipIfRocmVersionLessThan((7, 14))
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_error_releases_reserved_segments(self):
        # A failed capture (capture_end raises) must still release the graph's
        # private mempool on reset(); otherwise its reserved segments leak for
        # the rest of the process. Unlike test_graph_rng_after_failed_capture,
        # which asserts on active.all.current (no leaked live allocations), this
        # checks memory_reserved(): a leaked pool can show zero active bytes yet
        # still hold reserved segments, so only this assertion catches the leak.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        reserved_before = torch.cuda.memory_reserved()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            g.capture_begin()
            x = torch.empty(8 * 1024 * 1024, device="cuda")
            # A synchronizing op during capture invalidates it, but we must
            # still call capture_end() so the stream's capture is ended (with an
            # error); otherwise the stream is left mid-capture and teardown fails.
            with self.assertRaises(RuntimeError):
                torch.cuda.synchronize()
            with self.assertRaises(RuntimeError):
                g.capture_end()

        del x
        g.reset()
        del g
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.assertEqual(torch.cuda.memory_reserved(), reserved_before)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rng_concurrent_replay_on_different_streams(self):
        """Concurrent replay of two graphs sharing a generator on different streams.

        With per-generator state (old code), this would race on the shared
        rng_state_offset_extragraph_ tensor. With per-(generator, capture_id)
        state, each graph has its own tensors.
        """
        seed = 1234
        shape = (64,)

        torch.manual_seed(seed)
        ref0 = torch.randn(shape, device="cuda")
        ref1 = torch.randn(shape, device="cuda")

        torch.manual_seed(seed)
        g0 = torch.cuda.CUDAGraph()
        g1 = torch.cuda.CUDAGraph()
        s_cap = torch.cuda.Stream()
        buf0 = torch.empty(shape, device="cuda")
        buf1 = torch.empty(shape, device="cuda")

        with torch.cuda.stream(s_cap):
            g0.capture_begin()
            buf0.copy_(torch.randn_like(buf0))
            g0.capture_end()

        torch.cuda.current_stream().wait_stream(s_cap)

        with torch.cuda.stream(s_cap):
            g1.capture_begin()
            buf1.copy_(torch.randn_like(buf1))
            g1.capture_end()

        torch.cuda.current_stream().wait_stream(s_cap)

        s0 = torch.cuda.Stream()
        s1 = torch.cuda.Stream()

        buf0.zero_()
        buf1.zero_()

        s0.wait_stream(torch.cuda.current_stream())
        s1.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(s0):
            g0.replay()
        with torch.cuda.stream(s1):
            g1.replay()

        torch.cuda.synchronize()

        self.assertEqual(buf0, ref0)
        self.assertEqual(buf1, ref1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM or TEST_CUDAMALLOCASYNC,
        "requires native CUDA allocator block statistics",
    )
    def test_graph_rng_preallocation(self):
        stat = "active.small_pool.current"
        allocation_stat = "allocation.small_pool.allocated"
        generator = torch.Generator(device="cuda")
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph(num_rng_states=3)
        output = torch.empty(1, device="cuda")
        output.uniform_(generator=generator)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_stats()[stat]

        with torch.cuda.stream(stream):
            graph.capture_begin(pool=torch.cuda.graph_pool_handle())
            try:
                self.assertEqual(torch.cuda.memory_stats()[stat] - baseline, 6)
                allocations = torch.cuda.memory_stats()[allocation_stat]
                output.uniform_(generator=generator)
                seed, offset, _ = generator.philox_state(0)
                output.uniform_(generator=generator)
                self.assertEqual(
                    torch.cuda.memory_stats()[allocation_stat], allocations
                )
            finally:
                graph.capture_end()

        # Only the used pair survives, outside the execution pool.
        self.assertEqual(torch.cuda.memory_stats()[stat] - baseline, 2)
        state_addresses = {seed.data_ptr(), offset.data_ptr()}
        state_blocks = {
            block["address"]: (segment["segment_pool_id"], segment["stream"])
            for segment in torch.cuda.memory_snapshot(include_traces=False)
            for block in segment["blocks"]
            if block["address"] in state_addresses
        }
        self.assertEqual(
            state_blocks,
            dict.fromkeys(state_addresses, ((0, 0), stream.cuda_stream)),
        )
        self.assertEqual(
            {buffer.data_ptr() for buffer in graph._get_rng_state_buffers()},
            state_addresses,
        )
        self.assertTrue(graph._retained.sync_before_fire)
        del seed, offset
        graph.reset()
        self.assertEqual(torch.cuda.memory_stats()[stat], baseline)

        graph = torch.cuda.CUDAGraph(num_rng_states=0)
        with torch.cuda.graph(graph, stream=stream):
            output.add_(1)
            with self.assertRaisesRegex(RuntimeError, "RNG state limit exceeded"):
                generator.philox_state(0)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(torch.cuda.memory_stats()[stat], baseline)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rng_state_identity_and_limit(self):
        with self.assertRaisesRegex(RuntimeError, "num_rng_states must be nonnegative"):
            torch.cuda.CUDAGraph(num_rng_states=-1)

        generator = torch.Generator(device="cuda")
        first = generator.graphsafe_get_state().manual_seed(123)
        first.set_offset(12)
        alias = first.graphsafe_get_state()
        second = first.clone_state().manual_seed(456)
        second.set_offset(20)
        third = first.clone_state()
        graph = torch.cuda.CUDAGraph(num_rng_states=2)
        stream = torch.cuda.Stream()
        output = torch.zeros(1, device="cuda")

        with torch.cuda.stream(stream):
            graph.capture_begin()
            try:
                # A switch without RNG use must not consume a slot.
                generator.graphsafe_set_state(third)
                generator.graphsafe_set_state(first)
                first_pair = generator.philox_state(0)[:2]
                alias_pair = alias.philox_state(0)[:2]
                second_pair = second.philox_state(0)[:2]
                with self.assertRaisesRegex(
                    RuntimeError, "RNG state limit exceeded.*Increase num_rng_states"
                ):
                    third.philox_state(0)
                same_pair = generator.philox_state(0)[:2]
                output.add_(1)
            finally:
                graph.capture_end()

        first_addresses = [tensor.data_ptr() for tensor in first_pair]
        self.assertEqual(first_addresses, [tensor.data_ptr() for tensor in alias_pair])
        self.assertEqual(first_addresses, [tensor.data_ptr() for tensor in same_pair])
        second_addresses = [tensor.data_ptr() for tensor in second_pair]
        self.assertEqual(len(set(first_addresses + second_addresses)), 4)

        # Used states still need replay initialization when their increment is zero.
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual([tensor.item() for tensor in first_pair], [123, 12])
        self.assertEqual([tensor.item() for tensor in second_pair], [456, 20])
        self.assertEqual([first.get_offset(), second.get_offset()], [12, 20])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM or TEST_CUDAMALLOCASYNC,
        "captured-event regression is specific to the native CUDA allocator",
    )
    def test_graph_rng_thread_local_capture_with_pending_event(self):
        test_script = """
import torch

capture_stream = torch.cuda.Stream()
pending = torch.empty(1, device="cuda")
graph = torch.cuda.CUDAGraph()

with torch.cuda.stream(capture_stream):
    graph.capture_begin(capture_error_mode="thread_local")
    with torch.cuda.stream(torch.cuda.default_stream()):
        pending.record_stream(capture_stream)
        pending.untyped_storage().resize_(0)
    output = torch.rand(1, device="cuda")
    graph.capture_end()

graph.replay()
torch.cuda.synchronize()
"""
        subprocess.check_call([sys.executable, "-c", test_script])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM or TEST_CUDAMALLOCASYNC,
        "requires native CUDA allocator block statistics",
    )
    @parametrize("destroy", [False, True])
    def test_graph_rng_replay_sync_before_release(self, destroy):
        stat = "active.small_pool.current"
        cycles = int(100 * get_cycles_per_ms())
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_stats()[stat]
        capture_stream = torch.cuda.Stream()
        replay_stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        buf = torch.empty(32, device="cuda")
        with torch.cuda.graph(graph, stream=capture_stream):
            buf.uniform_()
        self.assertEqual(torch.cuda.memory_stats()[stat] - baseline, 3)
        replay_stream.wait_stream(capture_stream)
        with torch.cuda.stream(replay_stream):
            graph.replay()
        replay_stream.synchronize()
        with torch.cuda.stream(replay_stream):
            torch.cuda._sleep(cycles)
            graph.replay()
        self.assertFalse(replay_stream.query())
        if destroy:
            del graph
            gc.collect()
        else:
            graph.reset()
        self.assertTrue(replay_stream.query())
        del buf
        self.assertEqual(torch.cuda.memory_stats()[stat], baseline)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_memory_stats_of_multiple_generators_and_graphs(self):
        # Function to clear CUDA cache and collect garbage
        def clear_cuda_cache():
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()

        # Executes a simple graph task which includes capturing and executing a random number generation within a CUDA graph.
        def simple_graph_task(graph, default_generator, generator_states):
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                graph.capture_begin()
                for generator_state in generator_states:
                    default_generator.graphsafe_set_state(generator_state)
                    torch.rand(1, device="cuda")
                graph.capture_end()
            torch.cuda.current_stream().wait_stream(s)
            graph.replay()

        def get_memory_stats():
            stats = torch.cuda.memory_stats()
            num_blocks = stats["active.all.current"]
            total_size = stats["active_bytes.all.current"]
            return num_blocks, total_size

        def test(num_graphs, num_generators):
            clear_cuda_cache()
            baseline = get_memory_stats()
            baseline_num_blocks, baseline_total_size = baseline

            # Allocate CUDA graphs
            graphs = [
                torch.cuda.CUDAGraph(num_rng_states=num_generators)
                for _ in range(num_graphs)
            ]

            # Allocate and manage generator states
            default_generator = torch.cuda.default_generators[0]
            generator_states = [default_generator.graphsafe_get_state()]

            for _ in range(1, num_generators):
                generator_states.append(default_generator.clone_state())

            for graph in graphs:
                simple_graph_task(graph, default_generator, generator_states)

            # Assert conditions after graph tasks
            num_blocks, total_size = get_memory_stats()
            # Each (generator, graph) pair gets 2 tensors (seed + offset)
            expected_captured_states = num_generators * num_graphs
            expected_blocks_diff = 2 * expected_captured_states
            expected_size_diff = 2 * 512 * expected_captured_states

            self.assertEqual(
                (num_blocks - baseline_num_blocks),
                expected_blocks_diff,
                "Unexpected number of active blocks.",
            )
            self.assertEqual(
                (total_size - baseline_total_size),
                expected_size_diff,
                "Unexpected total memory size.",
            )

            # Cleanup graphs and clear CUDA cache
            while graphs:
                graph = graphs.pop()
                del graph
            clear_cuda_cache()

        # Running the test function with different parameters
        test(1, 1)
        test(3, 2)
        test(10, 20)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_reset_recapture(self):
        s = torch.cuda.Stream()

        with torch.cuda.stream(s):
            a = torch.full((1000,), 1, device="cuda")
            g = torch.cuda.CUDAGraph()
            torch.cuda.empty_cache()
            g.capture_begin()
            b = a
            for _ in range(10):
                b = b + 1
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)

        g.replay()

        self.assertEqual(b.sum().item(), 11000.0)

        g.reset()

        with torch.cuda.stream(s):
            g.capture_begin()
            b.fill_(2.0)
            for _ in range(10):
                b = b + 2
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)

        g.replay()
        self.assertEqual(b.sum().item(), 22000.0)

        g.reset()
        del g

    @unittest.skipUnless(
        TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs; "
    )
    @requires_cuda_python_bindings  # required for debug_dump
    def test_graph_debugdump(self):
        torch.cuda.empty_cache()
        x = torch.randn(1024, device="cuda")
        y = torch.rand_like(x)

        def capture(g):
            s0 = torch.cuda.Stream()
            s1 = torch.cuda.Stream()
            s0.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s0):
                g.capture_begin()
                z = x + y
                with torch.cuda.stream(s1):
                    s1.wait_stream(s0)
                    z + y
                s0.wait_stream(s1)
                g.capture_end()
            s0.synchronize()
            torch.cuda.synchronize()

        with tempfile.TemporaryDirectory() as tempdir:
            # enable_debug_mode retains the template (== keep_graph), so dump works.
            g = torch.cuda.CUDAGraph()
            g.enable_debug_mode()
            capture(g)
            p = os.path.join(tempdir, "debug_mode.dot")
            g.debug_dump(p)
            self.assertGreater(os.path.getsize(p), 0)

            # keep_graph=True: template persists, dump works.
            g2 = torch.cuda.CUDAGraph(keep_graph=True)
            capture(g2)
            p2 = os.path.join(tempdir, "keep_graph.dot")
            g2.debug_dump(p2)
            self.assertGreater(os.path.getsize(p2), 0)

            # keep_graph=False: the template is destroyed at finalize, so a plain
            # debug_dump after capture raises -- but export_dot as a capture-end
            # hook runs while the template is still live.
            g3 = torch.cuda.CUDAGraph()
            p3 = os.path.join(tempdir, "hook.dot")
            g3.register_capture_end_hook(torch.cuda.graphs.export_dot(p3))
            capture(g3)
            self.assertGreater(os.path.getsize(p3), 0)
            with self.assertRaisesRegex(
                RuntimeError, r"No (cuda|hip)Graph_t is available"
            ):
                g3.debug_dump(os.path.join(tempdir, "nope.dot"))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_and_instantiate_hooks(self):
        x = torch.randn(8, device="cuda")

        # capture-end hooks fire in registration order; removable.
        order = []
        g = torch.cuda.CUDAGraph(keep_graph=True)
        g.register_capture_end_hook(lambda _g: order.append("a"))
        h = g.register_capture_end_hook(lambda _g: order.append("b"))
        h.remove()
        g.register_capture_end_hook(lambda _g: order.append("c"))
        with torch.cuda.graph(g):
            x + 1
        self.assertEqual(order, ["a", "c"])

        # post-instantiate hooks fire on each instantiate, including re-instantiate.
        instantiated = []
        g.register_post_instantiate_hook(lambda _g: instantiated.append(1))
        g.instantiate()
        g.instantiate()
        self.assertEqual(len(instantiated), 2)

    def _require_graph_rewrite_env(self, name):
        if TEST_WITH_ROCM:
            raise unittest.SkipTest(f"{name} is CUDA-only")
        if not torch.cuda._utils._HAS_CUDA_BINDINGS:
            raise unittest.SkipTest("cuda-bindings is not installed")
        from torch.cuda._utils import _ensure_cuda_version

        try:
            _ensure_cuda_version(13020, "")
        except RuntimeError:
            raise unittest.SkipTest(
                f"{name} needs a CUDA 13.2+ driver and cuda-bindings 13.2+"
            ) from None

    def _graph_node_neighbours(self, node):
        from cuda.bindings import driver as drv

        from torch.cuda._utils import _check_cuda_bindings

        _, _, n = _check_cuda_bindings(drv.cuGraphNodeGetDependencies(node, 0))
        deps, _, _ = _check_cuda_bindings(drv.cuGraphNodeGetDependencies(node, n))
        _, _, m = _check_cuda_bindings(drv.cuGraphNodeGetDependentNodes(node, 0))
        outs, _, _ = _check_cuda_bindings(drv.cuGraphNodeGetDependentNodes(node, m))
        return {int(d) for d in deps}, {int(o) for o in outs}

    def _add_graph_mem_alloc_node(self, g, device):
        from cuda.bindings import runtime as rt

        from torch.cuda._utils import _check_cuda_bindings

        params = rt.cudaMemAllocNodeParams()
        params.poolProps.allocType = (
            rt.cudaMemAllocationType.cudaMemAllocationTypePinned
        )
        params.poolProps.location.type = (
            rt.cudaMemLocationType.cudaMemLocationTypeDevice
        )
        params.poolProps.location.id = device
        params.bytesize = 4096
        _check_cuda_bindings(
            rt.cudaGraphAddMemAllocNode(g.raw_cuda_graph(), [], 0, params)
        )

    def _memset_rewrite_hook(self, max_bytes=8192):
        self._require_graph_rewrite_env("rewrite_small_memsets")
        hook = torch.cuda.graphs.rewrite_small_memsets(max_bytes=max_bytes)
        patcher = patch.dict(torch.cuda.graphs._graph_fill_kernel_cache, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        return hook

    def _capture_zeroing_graph(self, bufs, hook=None, add_one=False, **graph_kwargs):
        # zero_() on a dense tensor records a cudaMemsetAsync, i.e. a memset node.
        def body():
            for b in bufs:
                b.zero_()
                if add_one:
                    b.add_(1)

        g = torch.cuda.CUDAGraph(keep_graph=graph_kwargs.pop("keep_graph", True))
        if hook is not None:
            g.register_capture_end_hook(hook)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g, **graph_kwargs):
            body()
        return g

    def _memset_node_count(self, g):
        from cuda.bindings import driver as drv

        from torch.cuda._graph_annotations import _get_graph_nodes, _get_node_type

        return sum(
            _get_node_type(nd) == drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET
            for nd in _get_graph_nodes(g.raw_cuda_graph())
        )

    def _assert_replay_fills(self, g, bufs, expected):
        for b in bufs:
            b.fill_(7)
        g.replay()
        torch.cuda.synchronize()
        for b in bufs:
            self.assertEqual(b, torch.full_like(b, expected))

    def _replay_event_names(self, g):
        if not torch.profiler.kineto_available():
            raise unittest.SkipTest("per-node GPU events need Kineto")
        g.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            g.replay()
            torch.cuda.synchronize()
        return [e.name for e in prof.events()]

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @parametrize("keep_graph", [False, True])
    def test_graph_rewrite_small_memsets(self, keep_graph):
        # Each buffer is zeroed and then incremented, so a replayed value of 1 shows
        # the fill ran before the add; that the node kept its edges is checked on the
        # graph itself in test_graph_rewrite_small_memsets_cross_stream_dependencies.
        hook = self._memset_rewrite_hook()
        bufs = [torch.ones(152, device="cuda") for _ in range(4)]  # 608 B each
        # Cover misaligned prefix-only (nbytes <= prefix), prefix+vector+tail, and
        # multi-block slices with guard bytes on both sides.
        slices = [(3, 5), (3, 607), (5, 4099)]
        backings = [
            torch.ones(off + sz + 16, device="cuda", dtype=torch.uint8)
            for off, sz in slices
        ]
        for b, (off, sz) in zip(backings, slices):
            bufs.append(b[off : off + sz])
        large = torch.ones(1 << 16, device="cuda")  # 256 KiB, above the threshold

        g = self._capture_zeroing_graph(bufs, hook, add_one=True, keep_graph=keep_graph)
        self._assert_replay_fills(g, bufs, 1)
        # Each fill wrote only its slice: the guard bytes around it keep their value.
        for b, (off, sz) in zip(backings, slices):
            self.assertEqual(b[:off], torch.ones_like(b[:off]))
            self.assertEqual(b[off + sz :], torch.ones_like(b[off + sz :]))

        # Non-zero byte fill value (cudaMemsetAsync with 0xAB) on a misaligned slice.
        from cuda.bindings import runtime as rt

        from torch.cuda._utils import _check_cuda_bindings

        nz_back = torch.full((4128,), 0x55, device="cuda", dtype=torch.uint8)
        nz_slice = nz_back[5 : 5 + 4099]
        g_nz = torch.cuda.CUDAGraph(keep_graph=True)
        g_nz.register_capture_end_hook(hook)
        s_nz = torch.cuda.Stream()
        with torch.cuda.graph(g_nz, stream=s_nz):
            _check_cuda_bindings(
                rt.cudaMemsetAsync(nz_slice.data_ptr(), 0xAB, 4099, s_nz.cuda_stream)
            )
        self.assertEqual(self._memset_node_count(g_nz), 0)
        nz_back.fill_(0x55)
        g_nz.replay()
        torch.cuda.synchronize()
        self.assertEqual(nz_slice, torch.full_like(nz_slice, 0xAB))
        self.assertEqual(
            nz_back[:5], torch.full((5,), 0x55, device="cuda", dtype=torch.uint8)
        )
        self.assertEqual(
            nz_back[5 + 4099 :],
            torch.full((24,), 0x55, device="cuda", dtype=torch.uint8),
        )
        # A buffer above the threshold keeps its memset node.
        g_large = self._capture_zeroing_graph([large], hook, add_one=True)
        self.assertEqual(self._memset_node_count(g_large), 1)
        self._assert_replay_fills(g_large, [large], 1)

        # Opt-in: without the hook a graph is left as captured.
        g_plain = self._capture_zeroing_graph(bufs[:4])
        self.assertEqual(self._memset_node_count(g_plain), 4)
        # The hook also works on an already captured graph, and is idempotent.
        hook(g_plain)
        hook(g_plain)
        self.assertEqual(self._memset_node_count(g_plain), 0)
        self._assert_replay_fills(g_plain, bufs[:4], 0)

        # What replays, for both keep_graph modes (needs Kineto, so it comes last).
        names = self._replay_event_names(g)
        self.assertFalse(any("Memset" in n for n in names), names)
        self.assertTrue(any("fill" in n.lower() for n in names), names)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_small_memsets_cross_stream_dependencies(self):
        # producer on stream A -> zero_ on stream B -> consumer on A: the rewritten
        # node must keep both the incoming and the outgoing cross-stream edges. The
        # replayed values cannot show a dropped edge (it only makes the result
        # timing-dependent), so the topology is compared on the graph itself.
        hook = self._memset_rewrite_hook()
        from cuda.bindings import driver as drv

        from torch.cuda._graph_annotations import _get_graph_nodes, _get_node_type

        src = torch.ones(152, device="cuda")
        buf = torch.ones(152, device="cuda")
        out = torch.zeros(152, device="cuda")
        g = torch.cuda.CUDAGraph(keep_graph=True)
        s_a = torch.cuda.Stream()
        s_b = torch.cuda.Stream()
        s_a.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_a):
            with torch.cuda.graph(g, stream=s_a):
                src.mul_(2)  # producer
                s_b.wait_stream(s_a)
                with torch.cuda.stream(s_b):
                    buf.zero_()  # memset on the side stream
                s_a.wait_stream(s_b)
                out.copy_(src + buf)  # consumer: 2 * src + 0
        torch.cuda.current_stream().wait_stream(s_a)

        raw = g.raw_cuda_graph()
        before = {int(nd): nd for nd in _get_graph_nodes(raw)}
        memsets = [
            nd
            for nd in before.values()
            if _get_node_type(nd) == drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET
        ]
        self.assertEqual(len(memsets), 1)
        deps, outs = self._graph_node_neighbours(memsets[0])
        self.assertTrue(deps, "the memset node should depend on the producer")
        self.assertTrue(outs, "the consumer should depend on the memset node")

        hook(g)
        after = {int(nd): nd for nd in _get_graph_nodes(raw)}
        self.assertNotIn(int(memsets[0]), after)
        added = [nd for h, nd in after.items() if h not in before]
        self.assertEqual(len(added), 1)
        self.assertEqual(
            _get_node_type(added[0]), drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
        )
        self.assertEqual(self._graph_node_neighbours(added[0]), (deps, outs))

        src.fill_(1)
        buf.fill_(5)
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out, torch.full_like(out, 2))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_graph_rewrite_small_memsets_second_device(self):
        # The fill-kernel cache is keyed by device: each device resolves its own
        # CUfunction handle.
        hook = self._memset_rewrite_hook()

        def capture(dev):
            with torch.cuda.device(dev):
                bufs = [torch.ones(152, device=dev) for _ in range(4)]
                # torch.cuda.graph's default capture stream is a process-wide stream on the
                # device of the first capture; capture on an explicit stream of this device.
                g = self._capture_zeroing_graph(
                    bufs, hook, add_one=True, stream=torch.cuda.Stream()
                )
                return g, bufs

        g0, bufs0 = capture("cuda:0")
        g1, bufs1 = capture("cuda:1")
        self.assertEqual(sorted(torch.cuda.graphs._graph_fill_kernel_cache), [0, 1])
        self.assertEqual(self._memset_node_count(g0), 0)
        self.assertEqual(self._memset_node_count(g1), 0)
        with torch.cuda.device("cuda:1"):
            self._assert_replay_fills(g1, bufs1, 1)
        self._assert_replay_fills(g0, bufs0, 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_small_memsets_with_batch_mem_op_node(self):
        # cuStreamWriteValue32 under capture records a BATCH_MEM_OP node, whose type the
        # runtime cudaGraphNodeGetType cannot report; the hook must still run.
        hook = self._memset_rewrite_hook()
        from cuda.bindings import driver as drv

        from torch.cuda._graph_annotations import _get_graph_nodes, _get_node_type

        bufs = [torch.ones(152, device="cuda") for _ in range(4)]
        flag = torch.zeros(1, device="cuda", dtype=torch.int32)
        g = torch.cuda.CUDAGraph(keep_graph=True)
        g.register_capture_end_hook(hook)
        s = torch.cuda.Stream()
        with torch.cuda.graph(g, stream=s):
            for b in bufs:
                b.zero_()
            (err,) = drv.cuStreamWriteValue32(s.cuda_stream, flag.data_ptr(), 1, 0)
        if err != drv.CUresult.CUDA_SUCCESS:
            self.skipTest(f"cuStreamWriteValue32 not available: {err}")
        types = {_get_node_type(nd) for nd in _get_graph_nodes(g.raw_cuda_graph())}
        self.assertIn(drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_BATCH_MEM_OP, types)
        self.assertNotIn(drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET, types)
        flag.zero_()
        self._assert_replay_fills(g, bufs, 0)
        self.assertEqual(flag.item(), 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_small_memsets_raises_with_mem_alloc_node(self):
        # A graph that holds a memory-allocation node does not allow nodes to be
        # destroyed, so the memset node cannot be replaced: the hook raises.
        hook = self._memset_rewrite_hook()
        from torch.cuda._graph_annotations import _get_graph_nodes

        bufs = [torch.ones(152, device="cuda") for _ in range(2)]
        g = self._capture_zeroing_graph(bufs)
        self._add_graph_mem_alloc_node(g, bufs[0].get_device())
        nodes_before = len(_get_graph_nodes(g.raw_cuda_graph()))
        with self.assertRaisesRegex(RuntimeError, "memory allocation or free"):
            hook(g)
        self.assertEqual(self._memset_node_count(g), 2)
        self.assertEqual(len(_get_graph_nodes(g.raw_cuda_graph())), nodes_before)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_small_memsets_requirements(self):
        # Asking for the hook without cuda-bindings or with a bad threshold raises
        # instead of returning a hook that does nothing.
        if torch.version.hip is not None:
            with self.assertRaisesRegex(RuntimeError, "only supported on Nvidia CUDA"):
                torch.cuda.graphs.rewrite_small_memsets()
            return
        with patch.object(torch.cuda.graphs, "_cuda_runtime", None):
            with self.assertRaisesRegex(RuntimeError, "cuda-bindings"):
                torch.cuda.graphs.rewrite_small_memsets()
        self._memset_rewrite_hook()  # skips where the requirements are not met
        with self.assertRaisesRegex(ValueError, "max_bytes must be positive"):
            torch.cuda.graphs.rewrite_small_memsets(max_bytes=0)

    def _memcpy_rewrite_hook(self):
        if sys.platform == "win32":
            raise unittest.SkipTest("rewrite_d2d_memcpys is not supported on Windows")
        self._require_graph_rewrite_env("rewrite_d2d_memcpys")
        from cuda.bindings import driver as drv

        err, supported = drv.cuDeviceGetAttribute(
            drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, 0
        )
        if err != drv.CUresult.CUDA_SUCCESS or not supported:
            raise unittest.SkipTest("rewrite_d2d_memcpys needs DMA-BUF support")
        hook = torch.cuda.graphs.rewrite_d2d_memcpys()
        patcher = patch.dict(torch.cuda.graphs._graph_memcpy_kernels_cache, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        return hook

    def _memcpy_node_count(self, g):
        from cuda.bindings import driver as drv

        from torch.cuda._graph_annotations import _get_graph_nodes, _get_node_type

        return sum(
            _get_node_type(nd) == drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY
            for nd in _get_graph_nodes(g.raw_cuda_graph())
        )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @parametrize("keep_graph", [False, True])
    def test_graph_rewrite_d2d_memcpys(self, keep_graph):
        # Covers small (1B/4B/16B), large aligned (32B/16B + prefix/tail), and
        # large misaligned paths with guard bytes around dst.
        hook = self._memcpy_rewrite_hook()
        guard = 64
        cases = [
            (17, 0, 1),
            (605, 3, 7),
            (300_003, 5, 21),
            ((3 << 20) + 19, 0, 0),
            ((3 << 20) + 19, 16, 0),
            ((3 << 20) + 19, 3, 35),
            ((3 << 20) + 19, 1, 2),
            ((3 << 20) + 3, 7, 13),
        ]
        pairs = []
        for nbytes, dst_off, src_off in cases:
            sb = torch.randint(
                0,
                256,
                (guard + src_off + nbytes + guard,),
                dtype=torch.uint8,
                device="cuda",
            )
            db = torch.full(
                (guard + dst_off + nbytes + guard,),
                0xA5,
                dtype=torch.uint8,
                device="cuda",
            )
            pairs.append(
                (
                    db[guard + dst_off : guard + dst_off + nbytes],
                    sb[guard + src_off : guard + src_off + nbytes],
                    db,
                    guard + dst_off,
                    nbytes,
                )
            )

        g = torch.cuda.CUDAGraph(keep_graph=keep_graph)
        g.register_capture_end_hook(hook)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            for dst, src, *_ in pairs:
                dst.copy_(src)
        torch.cuda.current_stream().wait_stream(s)
        if keep_graph:
            self.assertEqual(self._memcpy_node_count(g), 0)

        for _, _, db, _, _ in pairs:
            db.fill_(0x5A)
        g.replay()
        torch.cuda.synchronize()
        for dst, src, db, start, nbytes in pairs:
            self.assertEqual(dst, src)
            self.assertEqual(
                db[:start], torch.full((start,), 0x5A, dtype=torch.uint8, device="cuda")
            )
            self.assertEqual(
                db[start + nbytes :],
                torch.full(
                    (db.numel() - start - nbytes,),
                    0x5A,
                    dtype=torch.uint8,
                    device="cuda",
                ),
            )

        # Opt-in and idempotency on an already-captured graph, plus a local
        # device-to-device copy recorded with cudaMemcpyDeviceToHost (which CUDA
        # still lowers to compute kernels based on pointer attributes).
        from cuda.bindings import runtime as rt

        from torch.cuda._utils import _check_cuda_bindings

        a = torch.randint(0, 256, (4096,), dtype=torch.uint8, device="cuda")
        b = torch.zeros(4096, dtype=torch.uint8, device="cuda")
        g_plain = torch.cuda.CUDAGraph(keep_graph=True)
        s_k = torch.cuda.Stream()
        with torch.cuda.graph(g_plain, stream=s_k):
            b.copy_(a)
            _check_cuda_bindings(
                rt.cudaMemcpyAsync(
                    b.data_ptr(),
                    a.data_ptr(),
                    4096,
                    rt.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    s_k.cuda_stream,
                )
            )
        self.assertEqual(self._memcpy_node_count(g_plain), 2)
        hook(g_plain)
        hook(g_plain)
        self.assertEqual(self._memcpy_node_count(g_plain), 0)
        b.zero_()
        g_plain.replay()
        torch.cuda.synchronize()
        self.assertEqual(b, a)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_d2d_memcpys_cross_stream_dependencies(self):
        hook = self._memcpy_rewrite_hook()
        from cuda.bindings import driver as drv

        from torch.cuda._graph_annotations import _get_graph_nodes, _get_node_type

        src, mid, out = [torch.ones(1024, device="cuda") for _ in range(3)]
        g = torch.cuda.CUDAGraph(keep_graph=True)
        s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
        s_a.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_a), torch.cuda.graph(g, stream=s_a):
            src.mul_(2)
            s_b.wait_stream(s_a)
            with torch.cuda.stream(s_b):
                mid.copy_(src)
            s_a.wait_stream(s_b)
            out.add_(mid)
        torch.cuda.current_stream().wait_stream(s_a)

        raw = g.raw_cuda_graph()
        before = {int(nd): nd for nd in _get_graph_nodes(raw)}
        memcpys = [
            nd
            for nd in before.values()
            if _get_node_type(nd) == drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY
        ]
        self.assertEqual(len(memcpys), 1)
        deps, outs = self._graph_node_neighbours(memcpys[0])
        self.assertTrue(deps and outs)

        hook(g)
        after = {int(nd): nd for nd in _get_graph_nodes(raw)}
        self.assertNotIn(int(memcpys[0]), after)
        added = [nd for h, nd in after.items() if h not in before]
        self.assertEqual(len(added), 1)
        self.assertEqual(
            _get_node_type(added[0]), drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
        )
        self.assertEqual(self._graph_node_neighbours(added[0]), (deps, outs))

        src.fill_(3)
        mid.zero_()
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out, torch.full_like(out, 6))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_d2d_memcpys_locality_and_exclusions(self):
        # Host transfers, overlapping/2-D copies, P2P, and mixed-VMM peer chunks
        # stay on memcpy nodes; self-imported FABRIC VMM is rewritten.
        hook = self._memcpy_rewrite_hook()
        from cuda.bindings import driver as drv, runtime as rt

        from torch.cuda._utils import _check_cuda_bindings

        d2d = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        loc_dev = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        pinned = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        rw = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        def set_rw_dev0(va, sz):
            acc = drv.CUmemAccessDesc()
            acc.location.type, acc.location.id, acc.flags = loc_dev, 0, rw
            _check_cuda_bindings(drv.cuMemSetAccess(va, sz, [acc], 1))

        # 1. H2D / D2H stay untouched.
        cpu_buf = torch.ones(4096, dtype=torch.uint8, pin_memory=True)
        gpu_buf = torch.zeros(4096, dtype=torch.uint8, device="cuda")
        g_host = torch.cuda.CUDAGraph(keep_graph=True)
        g_host.register_capture_end_hook(hook)
        with torch.cuda.graph(g_host):
            gpu_buf.copy_(cpu_buf, non_blocking=True)
            cpu_buf.copy_(gpu_buf, non_blocking=True)
        self.assertEqual(self._memcpy_node_count(g_host), 2)

        # 2. Overlapping src/dst and 2-D memcpy stay untouched.
        buf = torch.arange(4096, dtype=torch.uint8, device="cuda")
        g_edge = torch.cuda.CUDAGraph(keep_graph=True)
        g_edge.register_capture_end_hook(hook)
        s = torch.cuda.Stream()
        with torch.cuda.graph(g_edge, stream=s):
            _check_cuda_bindings(
                rt.cudaMemcpyAsync(
                    buf.data_ptr() + 16, buf.data_ptr(), 1024, d2d, s.cuda_stream
                )
            )
            _check_cuda_bindings(
                rt.cudaMemcpy2DAsync(
                    gpu_buf.data_ptr(),
                    64,
                    buf.data_ptr(),
                    64,
                    32,
                    4,
                    d2d,
                    s.cuda_stream,
                )
            )
        self.assertEqual(self._memcpy_node_count(g_edge), 2)

        # 3. Cross-device P2P and mixed-VMM peer chunks stay untouched.
        seg_sz = 2 << 20
        if TEST_MULTIGPU:
            peer_buf = torch.zeros(4096, dtype=torch.uint8, device="cuda:1")
            peer_buf.copy_(gpu_buf)
            torch.cuda.synchronize()
            g_p2p = torch.cuda.CUDAGraph(keep_graph=True)
            g_p2p.register_capture_end_hook(hook)
            s_p = torch.cuda.Stream()
            with torch.cuda.graph(g_p2p, stream=s_p):
                _check_cuda_bindings(
                    rt.cudaMemcpyAsync(
                        peer_buf.data_ptr(),
                        gpu_buf.data_ptr(),
                        4096,
                        d2d,
                        s_p.cuda_stream,
                    )
                )
            self.assertEqual(self._memcpy_node_count(g_p2p), 1)

            err, va = drv.cuMemAddressReserve(2 * seg_sz, 0, 0, 0)
            if err == drv.CUresult.CUDA_SUCCESS:
                hdls, mapped = [], 0
                try:
                    for idx, dev in enumerate((0, 1)):
                        prop = drv.CUmemAllocationProp()
                        prop.type, prop.location.type, prop.location.id = (
                            pinned,
                            loc_dev,
                            dev,
                        )
                        e_c, h = drv.cuMemCreate(seg_sz, prop, 0)
                        if e_c != drv.CUresult.CUDA_SUCCESS:
                            break
                        hdls.append(h)
                        if (
                            drv.cuMemMap(int(va) + idx * seg_sz, seg_sz, 0, h, 0)[0]
                            != drv.CUresult.CUDA_SUCCESS
                        ):
                            break
                        mapped += 1
                        set_rw_dev0(int(va) + idx * seg_sz, seg_sz)
                    if mapped == 2:
                        g_mix = torch.cuda.CUDAGraph(keep_graph=True)
                        g_mix.register_capture_end_hook(hook)
                        s_m = torch.cuda.Stream()
                        with torch.cuda.graph(g_mix, stream=s_m):
                            _check_cuda_bindings(
                                rt.cudaMemcpyAsync(
                                    int(va) + seg_sz,
                                    gpu_buf.data_ptr(),
                                    4096,
                                    d2d,
                                    s_m.cuda_stream,
                                )
                            )
                            _check_cuda_bindings(
                                rt.cudaMemcpyAsync(
                                    int(va) + seg_sz - 2048,
                                    gpu_buf.data_ptr(),
                                    4096,
                                    d2d,
                                    s_m.cuda_stream,
                                )
                            )
                        self.assertEqual(self._memcpy_node_count(g_mix), 2)
                finally:
                    for idx in range(mapped):
                        drv.cuMemUnmap(int(va) + idx * seg_sz, seg_sz)
                    for h in hdls:
                        drv.cuMemRelease(h)
                    drv.cuMemAddressFree(va, 2 * seg_sz)

            # Creator-side exportable multicast mapping (reports nonzero
            # ALLOWED_HANDLE_TYPES and DEVICE/0) must stay on a memcpy node.
            e_mc, mc_sup = drv.cuDeviceGetAttribute(
                drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, 0
            )
            if e_mc == drv.CUresult.CUDA_SUCCESS and mc_sup:
                fab_mc = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
                mc_prop = drv.CUmulticastObjectProp()
                mc_prop.numDevices, mc_prop.size = 2, seg_sz
                mc_prop.handleTypes, mc_prop.flags = fab_mc, 0
                e_g, gran = drv.cuMulticastGetGranularity(
                    mc_prop,
                    drv.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_MINIMUM,
                )
                if e_g == drv.CUresult.CUDA_SUCCESS:
                    mc_sz = ((seg_sz + int(gran) - 1) // int(gran)) * int(gran)
                    mc_prop.size = mc_sz
                    e_cr, mc_h = drv.cuMulticastCreate(mc_prop)
                    if e_cr == drv.CUresult.CUDA_SUCCESS:
                        mc_va, mc_mapped, mem_hs, bound = None, False, [], []
                        try:
                            for dev in (0, 1):
                                _check_cuda_bindings(
                                    drv.cuMulticastAddDevice(mc_h, dev)
                                )
                            for dev in (0, 1):
                                ap = drv.CUmemAllocationProp()
                                ap.type, ap.requestedHandleTypes = pinned, fab_mc
                                ap.location.type, ap.location.id = loc_dev, dev
                                mh = _check_cuda_bindings(drv.cuMemCreate(mc_sz, ap, 0))
                                mem_hs.append(mh)
                                _check_cuda_bindings(
                                    drv.cuMulticastBindMem(mc_h, 0, mh, 0, mc_sz, 0)
                                )
                                bound.append(dev)
                            mc_va = _check_cuda_bindings(
                                drv.cuMemAddressReserve(mc_sz, int(gran), 0, 0)
                            )
                            _check_cuda_bindings(drv.cuMemMap(mc_va, mc_sz, 0, mc_h, 0))
                            mc_mapped = True
                            set_rw_dev0(mc_va, mc_sz)
                            # Confirm this creator-side mapping actually reports nonzero
                            # ALLOWED_HANDLE_TYPES (the exact case DMA-BUF must reject).
                            raw_ptr_fn, _ = torch.cuda.graphs._get_raw_driver_attr_fns()
                            self.assertGreater(
                                torch.cuda.graphs._query_ptr_attr(
                                    raw_ptr_fn,
                                    drv.CUpointer_attribute.CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES,
                                    int(mc_va),
                                    ctypes.c_uint64,
                                )
                                or 0,
                                0,
                            )
                            g_mc = torch.cuda.CUDAGraph(keep_graph=True)
                            g_mc.register_capture_end_hook(hook)
                            s_mc = torch.cuda.Stream()
                            with torch.cuda.graph(g_mc, stream=s_mc):
                                _check_cuda_bindings(
                                    rt.cudaMemcpyAsync(
                                        int(mc_va),
                                        gpu_buf.data_ptr(),
                                        4096,
                                        d2d,
                                        s_mc.cuda_stream,
                                    )
                                )
                            self.assertEqual(self._memcpy_node_count(g_mc), 1)
                        finally:
                            if mc_mapped and mc_va is not None:
                                drv.cuMemUnmap(mc_va, mc_sz)
                            if mc_va is not None:
                                drv.cuMemAddressFree(mc_va, mc_sz)
                            for dev in bound:
                                drv.cuMulticastUnbind(mc_h, dev, 0, mc_sz)
                            for mh in mem_hs:
                                drv.cuMemRelease(mh)
                            drv.cuMemRelease(mc_h)

        # 4. Self-imported FABRIC VMM (ALLOWED_HANDLE_TYPES == 0) is rewritten.
        fab = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        prop = drv.CUmemAllocationProp()
        prop.type, prop.requestedHandleTypes = pinned, fab
        prop.location.type, prop.location.id = loc_dev, 0
        e_c, h_fab = drv.cuMemCreate(seg_sz, prop, 0)
        if e_c == drv.CUresult.CUDA_SUCCESS:
            va_self, h_imp, mapped_self = None, None, False
            try:
                e_e, fh = drv.cuMemExportToShareableHandle(h_fab, fab, 0)
                if e_e == drv.CUresult.CUDA_SUCCESS:
                    h_imp = _check_cuda_bindings(
                        drv.cuMemImportFromShareableHandle(fh.getPtr(), fab)
                    )
                    va_self = _check_cuda_bindings(
                        drv.cuMemAddressReserve(seg_sz, 0, 0, 0)
                    )
                    _check_cuda_bindings(drv.cuMemMap(va_self, seg_sz, 0, h_imp, 0))
                    mapped_self = True
                    set_rw_dev0(va_self, seg_sz)

                    src_t = torch.randint(
                        0, 256, (4096,), dtype=torch.uint8, device="cuda"
                    )
                    verify_t = torch.zeros(4096, dtype=torch.uint8, device="cuda")
                    g_self = torch.cuda.CUDAGraph(keep_graph=True)
                    g_self.register_capture_end_hook(hook)
                    s_f = torch.cuda.Stream()
                    with torch.cuda.graph(g_self, stream=s_f):
                        _check_cuda_bindings(
                            rt.cudaMemcpyAsync(
                                int(va_self),
                                src_t.data_ptr(),
                                4096,
                                d2d,
                                s_f.cuda_stream,
                            )
                        )
                        _check_cuda_bindings(
                            rt.cudaMemcpyAsync(
                                verify_t.data_ptr(),
                                int(va_self),
                                4096,
                                d2d,
                                s_f.cuda_stream,
                            )
                        )
                    self.assertEqual(self._memcpy_node_count(g_self), 0)
                    g_self.replay()
                    torch.cuda.synchronize()
                    self.assertEqual(verify_t, src_t)
            finally:
                if mapped_self and va_self is not None:
                    drv.cuMemUnmap(va_self, seg_sz)
                if h_imp is not None:
                    drv.cuMemRelease(h_imp)
                if va_self is not None:
                    drv.cuMemAddressFree(va_self, seg_sz)
                drv.cuMemRelease(h_fab)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_graph_rewrite_d2d_memcpys_second_device(self):
        hook = self._memcpy_rewrite_hook()

        def capture(dev, attach_hook=True):
            with torch.cuda.device(dev):
                src = torch.randint(0, 256, (4096,), dtype=torch.uint8, device=dev)
                dst = torch.zeros(4096, dtype=torch.uint8, device=dev)
                g = torch.cuda.CUDAGraph(keep_graph=True)
                if attach_hook:
                    g.register_capture_end_hook(hook)
                with torch.cuda.graph(g, stream=torch.cuda.Stream()):
                    dst.copy_(src)
                return g, dst, src

        g0, dst0, src0 = capture("cuda:0")
        g1, dst1, src1 = capture("cuda:1")
        self.assertEqual(sorted(torch.cuda.graphs._graph_memcpy_kernels_cache), [0, 1])
        self.assertEqual(self._memcpy_node_count(g0), 0)
        self.assertEqual(self._memcpy_node_count(g1), 0)
        for dev, g, dst, src in (
            ("cuda:1", g1, dst1, src1),
            ("cuda:0", g0, dst0, src0),
        ):
            with torch.cuda.device(dev):
                dst.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertEqual(dst, src)

        # Invoking the hook on a cuda:1 graph while cuda:0 is active.
        g1_late, dst1b, src1b = capture("cuda:1", attach_hook=False)
        self.assertEqual(torch.cuda.current_device(), 0)
        hook(g1_late)
        self.assertEqual(self._memcpy_node_count(g1_late), 0)
        with torch.cuda.device("cuda:1"):
            dst1b.zero_()
            g1_late.replay()
            torch.cuda.synchronize()
            self.assertEqual(dst1b, src1b)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_d2d_memcpys_batch(self):
        # CUDA 13.5+ captures cuMemcpyBatchAsync / cudaMemcpyWithAttributesAsync
        # as CU_GRAPH_NODE_TYPE_MEMCPY_BATCH (14). Local flags==0 entries are
        # rewritten to a chain of single-kernel copy nodes; PreferOverlapWithCompute
        # and host/P2P entries stay on the batch node (shrinking mixed batches in
        # place).
        hook = self._memcpy_rewrite_hook()
        from cuda.bindings import driver as drv

        from torch.cuda._graph_annotations import _get_graph_nodes, _get_node_type
        from torch.cuda._utils import _check_cuda_bindings

        drv_ver = _check_cuda_bindings(drv.cuDriverGetVersion())
        if drv_ver < 13050 or not hasattr(
            drv.CUgraphNodeType, "CU_GRAPH_NODE_TYPE_MEMCPY_BATCH"
        ):
            self.skipTest(
                "MEMCPY_BATCH rewrite requires CUDA 13.5+ driver and cuda-bindings >= 13.5"
            )

        batch_type = drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY_BATCH
        kern_type = drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
        overlap_flag = int(drv.CUmemcpyFlags.CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE)

        def make_attr(flags=0):
            a = drv.CUmemcpyAttributes()
            a.srcAccessOrder = (
                drv.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
            )
            a.flags = flags
            return a

        def batch_count(g):
            return sum(
                _get_node_type(nd) == batch_type
                for nd in _get_graph_nodes(g.raw_cuda_graph())
            )

        def record_batch(stream, dst_ptrs, src_ptrs, sizes, attrs, attr_idxs):
            _check_cuda_bindings(
                drv.cuMemcpyBatchAsync(
                    [drv.CUdeviceptr(p) for p in dst_ptrs],
                    [drv.CUdeviceptr(p) for p in src_ptrs],
                    sizes,
                    len(sizes),
                    attrs,
                    attr_idxs,
                    len(attrs),
                    stream.cuda_stream,
                )
            )

        # 1. Single-element batch (flags=0, same node as cudaMemcpyWithAttributesAsync).
        s = torch.cuda.Stream()
        guard = 64
        s1_buf = torch.randint(0, 256, (8192,), dtype=torch.uint8, device="cuda")
        d1_buf = torch.full((8192,), 0x5A, dtype=torch.uint8, device="cuda")
        g1 = torch.cuda.CUDAGraph(keep_graph=True)
        g1.register_capture_end_hook(hook)
        with torch.cuda.graph(g1, stream=s):
            record_batch(
                s,
                [d1_buf[guard : guard + 4099].data_ptr()],
                [s1_buf[guard + 3 : guard + 3 + 4099].data_ptr()],
                [4099],
                [make_attr(0)],
                [0],
            )
        self.assertEqual(batch_count(g1), 0)
        self.assertEqual(len(_get_graph_nodes(g1.raw_cuda_graph())), 1)
        d1_buf.fill_(0x5A)
        g1.replay()
        torch.cuda.synchronize()
        self.assertEqual(
            d1_buf[guard : guard + 4099], s1_buf[guard + 3 : guard + 3 + 4099]
        )
        self.assertTrue((d1_buf[:guard] == 0x5A).all())
        self.assertTrue((d1_buf[guard + 4099 :] == 0x5A).all())

        # 2. Multi-element local batch (flags=0) covering small/large/misaligned +
        # a disabled size=0 entry, with cross-stream producer -> batch -> consumer.
        big_sz = (3 << 20) + 17
        sb = torch.randint(0, 256, (big_sz + 128,), dtype=torch.uint8, device="cuda")
        mid = torch.ones(256, dtype=torch.float32, device="cuda")
        out = torch.zeros(256, dtype=torch.float32, device="cuda")
        # 5 active copies (1B, 4B, 16B, aligned 128B, misaligned 128B) + 1 size=0
        d_slices = [
            torch.zeros(64, dtype=torch.uint8, device="cuda"),
            torch.zeros(2048, dtype=torch.uint8, device="cuda"),
            torch.zeros(512 << 10, dtype=torch.uint8, device="cuda"),
            torch.zeros(big_sz, dtype=torch.uint8, device="cuda"),
            torch.zeros(big_sz, dtype=torch.uint8, device="cuda"),
        ]
        s_slices = [
            sb[3:20],
            sb[4:1028],
            sb[16 : 16 + (512 << 10)],
            sb[0:big_sz],
            sb[1 : 1 + big_sz],
        ]
        e_dst = [t.data_ptr() for t in d_slices] + [d_slices[0].data_ptr()]
        e_src = [t.data_ptr() for t in s_slices] + [s_slices[0].data_ptr()]
        e_sz = [t.numel() for t in s_slices] + [0]

        g_multi = torch.cuda.CUDAGraph(keep_graph=True)
        s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
        s_a.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_a), torch.cuda.graph(g_multi, stream=s_a):
            mid.mul_(2)
            s_b.wait_stream(s_a)
            with torch.cuda.stream(s_b):
                record_batch(s_b, e_dst, e_src, e_sz, [make_attr(0)], [0])
            s_a.wait_stream(s_b)
            out.add_(mid)
        torch.cuda.current_stream().wait_stream(s_a)

        raw_m = g_multi.raw_cuda_graph()
        before_m = {int(nd): nd for nd in _get_graph_nodes(raw_m)}
        bnodes = [nd for nd in before_m.values() if _get_node_type(nd) == batch_type]
        self.assertEqual(len(bnodes), 1)
        deps_m, outs_m = self._graph_node_neighbours(bnodes[0])
        self.assertTrue(deps_m and outs_m)

        hook(g_multi)
        after_m = {int(nd): nd for nd in _get_graph_nodes(raw_m)}
        self.assertNotIn(int(bnodes[0]), after_m)
        added_m = [nd for h, nd in after_m.items() if h not in before_m]
        self.assertEqual(len(added_m), 5)
        self.assertTrue(all(_get_node_type(nd) == kern_type for nd in added_m))
        use_lo = torch.cuda.get_device_capability(d_slices[0].device)[0] >= 9
        kern_ids = {int(kn) for kn in added_m}
        by_id = {int(kn): kn for kn in added_m}
        heads = [kn for kn in added_m if self._graph_node_neighbours(kn)[0] == deps_m]
        self.assertEqual(len(heads), 1)
        self.assertEqual(len(outs_m), 1)
        cur = heads[0]
        visited = {int(cur)}
        for _ in range(4):
            _, _, m = _check_cuda_bindings(drv.cuGraphNodeGetDependentNodes(cur, 0))
            c_outs, c_edges, _ = _check_cuda_bindings(
                drv.cuGraphNodeGetDependentNodes(cur, m)
            )
            if use_lo:
                # Single dependent: every kernel connects directly to outs_m, and
                # adjacent kernels link via (DEFAULT, PORT_LAUNCH_ORDER).
                out_ids = {int(o) for o in c_outs}
                self.assertTrue(outs_m.issubset(out_ids))
                nxt_pairs = [
                    (int(o), e) for o, e in zip(c_outs, c_edges) if int(o) not in outs_m
                ]
                self.assertEqual(len(nxt_pairs), 1)
                nxt_id, nxt_edge = nxt_pairs[0]
                self.assertEqual(
                    int(nxt_edge.from_port),
                    drv.CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER,
                )
                self.assertEqual(
                    nxt_edge.type,
                    drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_DEFAULT,
                )
            else:
                self.assertEqual(len(c_outs), 1)
                nxt_id = int(c_outs[0])
            self.assertIn(nxt_id, kern_ids - visited)
            self.assertEqual(self._graph_node_neighbours(by_id[nxt_id])[0], {int(cur)})
            visited.add(nxt_id)
            cur = by_id[nxt_id]
        self.assertEqual(self._graph_node_neighbours(cur)[1], outs_m)
        for t in d_slices:
            t.zero_()
        mid.fill_(3)
        out.zero_()
        g_multi.replay()
        torch.cuda.synchronize()
        self.assertEqual(out, torch.full_like(out, 6))
        for dt, st in zip(d_slices, s_slices):
            self.assertEqual(dt[: st.numel()], st)

        # 2b. Multi-consumer batch (2 independent dependents): on sm_90+, adjacent
        # kernels use (PROGRAMMATIC, PORT_LAUNCH_ORDER) so only the final kernel
        # connects to both dependents without an EMPTY join node.
        out2 = torch.zeros_like(out)
        g_mc = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(s_a), torch.cuda.graph(g_mc, stream=s_a):
            mid.mul_(2)
            record_batch(s_a, e_dst[:3], e_src[:3], e_sz[:3], [make_attr(0)], [0])
            s_b.wait_stream(s_a)
            out.add_(mid)
            with torch.cuda.stream(s_b):
                out2.add_(mid)
            s_a.wait_stream(s_b)
        torch.cuda.current_stream().wait_stream(s_a)
        raw_mc = g_mc.raw_cuda_graph()
        before_mc = {int(nd): nd for nd in _get_graph_nodes(raw_mc)}
        bnode_mc = next(
            nd for nd in before_mc.values() if _get_node_type(nd) == batch_type
        )
        deps_mc, outs_mc = self._graph_node_neighbours(bnode_mc)
        self.assertEqual(len(outs_mc), 2)
        hook(g_mc)
        after_mc = {int(nd): nd for nd in _get_graph_nodes(raw_mc)}
        added_mc = [nd for h, nd in after_mc.items() if h not in before_mc]
        self.assertEqual(len(added_mc), 3)
        self.assertTrue(all(_get_node_type(nd) == kern_type for nd in added_mc))
        by_id_mc = {int(kn): kn for kn in added_mc}
        cur = next(
            kn for kn in added_mc if self._graph_node_neighbours(kn)[0] == deps_mc
        )
        for _ in range(2):
            _, _, m = _check_cuda_bindings(drv.cuGraphNodeGetDependentNodes(cur, 0))
            c_outs, c_edges, _ = _check_cuda_bindings(
                drv.cuGraphNodeGetDependentNodes(cur, m)
            )
            self.assertEqual(len(c_outs), 1)
            if use_lo:
                self.assertEqual(
                    int(c_edges[0].from_port),
                    drv.CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER,
                )
                self.assertEqual(
                    c_edges[0].type,
                    drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC,
                )
            cur = by_id_mc[int(c_outs[0])]
        self.assertEqual(self._graph_node_neighbours(cur)[1], outs_mc)
        for t in d_slices[:3]:
            t.zero_()
        mid.fill_(3)
        out.zero_()
        out2.zero_()
        g_mc.replay()
        torch.cuda.synchronize()
        self.assertEqual(out, torch.full_like(out, 6))
        self.assertEqual(out2, torch.full_like(out2, 6))
        for dt, st in zip(d_slices[:3], s_slices[:3]):
            self.assertEqual(dt[: st.numel()], st)

        # 3. PreferOverlapWithCompute batch stays untouched on CE, and
        # rewrite_small_memsets coexists with a MEMCPY_BATCH node in the same graph.
        z_small = torch.ones(152, device="cuda")
        g_ov = torch.cuda.CUDAGraph(keep_graph=True)
        g_ov.register_capture_end_hook(self._memset_rewrite_hook())
        g_ov.register_capture_end_hook(hook)
        with torch.cuda.graph(g_ov, stream=s):
            z_small.zero_()
            record_batch(
                s,
                [d_slices[1].data_ptr()],
                [s_slices[1].data_ptr()],
                [s_slices[1].numel()],
                [make_attr(overlap_flag)],
                [0],
            )
        self.assertEqual(self._memset_node_count(g_ov), 0)
        self.assertEqual(batch_count(g_ov), 1)

        # 4. Mixed batch: 2 local flags=0 entries + 1 PreferOverlapWithCompute +
        # 1 H2D pinned-CPU entry -> 2 kernels added, batch node shrunk to 2 entries.
        cpu_src = torch.randint(0, 256, (2048,), dtype=torch.uint8, pin_memory=True)
        m_srcs = [
            torch.randint(0, 256, (1024,), dtype=torch.uint8, device="cuda"),
            torch.randint(0, 256, (2048,), dtype=torch.uint8, device="cuda"),
            torch.randint(0, 256, (1536,), dtype=torch.uint8, device="cuda"),
            cpu_src,
        ]
        m_dsts = [
            torch.zeros(t.numel(), dtype=torch.uint8, device="cuda") for t in m_srcs
        ]
        g_mix = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g_mix, stream=s):
            record_batch(
                s,
                [t.data_ptr() for t in m_dsts],
                [t.data_ptr() for t in m_srcs],
                [t.numel() for t in m_srcs],
                [make_attr(0), make_attr(overlap_flag), make_attr(0)],
                [0, 2, 3],
            )
        self.assertEqual(len(_get_graph_nodes(g_mix.raw_cuda_graph())), 1)
        hook(g_mix)
        mix_nodes = _get_graph_nodes(g_mix.raw_cuda_graph())
        self.assertEqual(len(mix_nodes), 3)
        self.assertEqual(sum(_get_node_type(nd) == kern_type for nd in mix_nodes), 2)
        shrunk_bnodes = [nd for nd in mix_nodes if _get_node_type(nd) == batch_type]
        self.assertEqual(len(shrunk_bnodes), 1)
        p_chk = _check_cuda_bindings(drv.cuGraphNodeGetParams(shrunk_bnodes[0]))
        mb_chk = p_chk.memcpyBatch
        self.assertEqual(int(mb_chk.count), 2)
        self.assertEqual(int(mb_chk.numAttrs), 2)
        self.assertEqual([int(a.flags) for a in mb_chk.attrs], [overlap_flag, 0])
        for t in m_dsts:
            t.zero_()
        g_mix.replay()
        torch.cuda.synchronize()
        for dt, st in zip(m_dsts, m_srcs):
            self.assertEqual(dt.cpu(), st.cpu())

        # 5. MEM_ALLOC node in a graph with a MEMCPY_BATCH node raises without mutation.
        g_alloc = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g_alloc, stream=s):
            record_batch(
                s,
                [m_dsts[0].data_ptr()],
                [m_srcs[0].data_ptr()],
                [m_srcs[0].numel()],
                [make_attr(0)],
                [0],
            )
        self._add_graph_mem_alloc_node(g_alloc, 0)
        n_before = len(_get_graph_nodes(g_alloc.raw_cuda_graph()))
        with self.assertRaisesRegex(RuntimeError, "memory allocation or free"):
            hook(g_alloc)
        self.assertEqual(batch_count(g_alloc), 1)
        self.assertEqual(len(_get_graph_nodes(g_alloc.raw_cuda_graph())), n_before)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_d2d_memcpys_raises_with_mem_alloc_node(self):
        hook = self._memcpy_rewrite_hook()
        from torch.cuda._graph_annotations import _get_graph_nodes

        src = torch.ones(4096, dtype=torch.uint8, device="cuda")
        dst = torch.zeros(4096, dtype=torch.uint8, device="cuda")
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            dst.copy_(src)
        self._add_graph_mem_alloc_node(g, dst.get_device())
        nodes_before = len(_get_graph_nodes(g.raw_cuda_graph()))
        with self.assertRaisesRegex(RuntimeError, "memory allocation or free"):
            hook(g)
        self.assertEqual(self._memcpy_node_count(g), 1)
        self.assertEqual(len(_get_graph_nodes(g.raw_cuda_graph())), nodes_before)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rewrite_d2d_memcpys_requirements(self):
        if torch.version.hip is not None:
            with self.assertRaisesRegex(RuntimeError, "only supported on Nvidia CUDA"):
                torch.cuda.graphs.rewrite_d2d_memcpys()
            return
        with patch.object(sys, "platform", "win32"):
            with self.assertRaisesRegex(RuntimeError, "not supported on Windows"):
                torch.cuda.graphs.rewrite_d2d_memcpys()
        if sys.platform == "win32":
            return
        with patch.object(torch.cuda.graphs, "_cuda_runtime", None):
            with self.assertRaisesRegex(RuntimeError, "cuda-bindings"):
                torch.cuda.graphs.rewrite_d2d_memcpys()

    def _capture_trivial_graph(self):
        g = torch.cuda.CUDAGraph()
        x = torch.zeros(8, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                x = x + 1
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            x + 1
        return g

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_register_destroy_callback(self):
        # Fires once on destruction; a graph-free sentinel observes it.
        g = self._capture_trivial_graph()
        calls = []
        g.register_destroy_callback(lambda: calls.append(1))
        del g
        gc.collect()
        self.assertEqual(calls, [1])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_fires_on_reset_and_rearms(self):
        g = self._capture_trivial_graph()
        calls = []
        g.register_destroy_callback(lambda: calls.append("first"))
        g.reset()
        # also-fire-on-reset: fires once, then the holder re-arms empty.
        self.assertEqual(calls, ["first"])
        # A fresh capture cycle can register on the re-armed holder.
        g = self._capture_trivial_graph()
        g.register_destroy_callback(lambda: calls.append("second"))
        del g
        gc.collect()
        self.assertEqual(calls, ["first", "second"])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_no_double_fire(self):
        g = self._capture_trivial_graph()
        calls = []
        g.register_destroy_callback(lambda: calls.append(1))
        g.reset()
        del g
        gc.collect()
        self.assertEqual(calls, [1])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_object_released_on_destroy(self):
        g = self._capture_trivial_graph()

        class _Obj:
            pass

        obj = [_Obj()]
        ref = weakref.ref(obj[0])
        g.retain_object(obj[0])
        obj.clear()
        gc.collect()
        self.assertIsNotNone(ref(), "retained object stays alive while graph is alive")
        del g
        gc.collect()
        self.assertIsNone(ref(), "retained object released when graph is destroyed")

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_callback_exception_isolated(self):
        g = self._capture_trivial_graph()
        calls = []
        g.register_destroy_callback(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        g.register_destroy_callback(lambda: calls.append("after"))
        del g
        gc.collect()  # must not raise out of finalization
        self.assertEqual(calls, ["after"])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_removable_handle(self):
        g = self._capture_trivial_graph()
        calls = []
        handle = g.register_destroy_callback(lambda: calls.append(1))
        handle.remove()
        del g
        gc.collect()
        self.assertEqual(calls, [])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_sync_before_release_records_stream(self):
        g = self._capture_trivial_graph()
        freed = []
        g.register_destroy_callback(
            lambda: freed.append(1), synchronize_before_release=True
        )
        self.assertTrue(g._retained.sync_before_fire)
        # Same-stream replays dedup to a single recorded stream.
        for _ in range(4):
            g.replay()
        self.assertEqual(len(g._retained.replay_streams), 1)
        del g
        gc.collect()
        self.assertEqual(freed, [1])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_sync_records_all_replay_streams(self):
        g = self._capture_trivial_graph()
        freed = []
        g.register_destroy_callback(
            lambda: freed.append(1), synchronize_before_release=True
        )
        # Concurrent replays on distinct streams must all be recorded so fire()
        # drains every stream that may still have work in flight.
        streams = [torch.cuda.Stream() for _ in range(3)]
        for s in streams:
            with torch.cuda.stream(s):
                g.replay()
        self.assertEqual(g._retained.replay_streams, set(streams))
        del g
        gc.collect()
        self.assertEqual(freed, [1])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_retain_graph_reference_pins_graph(self):
        # Documented footgun: a retained object reachable to the graph makes the
        # globally-held finalizer reach the graph, so it is never collected.
        g = self._capture_trivial_graph()
        g.retain_object([g])
        ref = weakref.ref(g)
        del g
        gc.collect()
        pinned = ref()
        self.assertIsNotNone(pinned, "graph reachable from a retained object is pinned")
        # Break the deliberate leak so the test does not strand a graph.
        pinned._retained_finalizer.detach()
        pinned._retained.objects.clear()
        del pinned
        gc.collect()
        self.assertIsNone(ref())

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_replay_hooks(self):
        x = torch.randn(8, device="cuda")

        # replay hooks fire start-then-end, in registration order, on every
        # replay; removable, and a no-op (hot path) once removed.
        events: list[str] = []
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x + 1
        start_handle = g.register_replay_start_hook(lambda _g: events.append("start"))
        end_handle = g.register_replay_end_hook(lambda _g: events.append("end"))
        g.replay()
        g.replay()
        self.assertEqual(events, ["start", "end", "start", "end"])
        end_handle.remove()
        events.clear()
        g.replay()
        self.assertEqual(events, ["start"])
        start_handle.remove()
        events.clear()
        g.replay()
        self.assertEqual(events, [])

        # end hook fires even if the launch raises (start balanced by end), and
        # the launch error still propagates.
        events.clear()
        g.register_replay_start_hook(lambda _g: events.append("start"))
        g.register_replay_end_hook(lambda _g: events.append("end"))
        with unittest.mock.patch.object(
            torch._C._CUDAGraph, "replay", side_effect=RuntimeError("boom")
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                g.replay()
        self.assertEqual(events, ["start", "end"])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH,
        "CUDA >= 11.0 / ROCm >= 7.0 required for external events in cuda graphs",
    )
    @skipIfRocmVersionLessThan((7, 0))
    def test_graph_timing(self):
        torch.cuda.empty_cache()
        x = torch.randn(10240000, device="cuda")
        y = torch.rand_like(x)
        g = torch.cuda.CUDAGraph()
        start_event = torch.cuda.Event(enable_timing=True, external=True)
        end_event = torch.cuda.Event(enable_timing=True, external=True)
        with torch.cuda.graph(g):
            start_event.record()
            z = x + y
            end_event.record()
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(start_event.elapsed_time(end_event) > 0)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_error(self):
        # We need to run this test in a separate thread as the error we trigger
        # puts the cuda context in a bad state
        script = """
import torch

g = torch.cuda.CUDAGraph()
try:
    g.capture_begin()
except RuntimeError as e:
    if "CUDA graphs must be captured on a non-default stream." in str(e):
        exit(0)
    else:
        exit(1)
exit(2)
"""
        try:
            subprocess.check_output(
                [sys.executable, "-c", script],
                stderr=subprocess.STDOUT,
                # On Windows, opening the subprocess with the default CWD makes `import torch`
                # fail, so just set CWD to this script's directory
                cwd=os.path.dirname(os.path.realpath(__file__)),
            )
        except subprocess.CalledProcessError as e:
            if e.returncode == 1:
                self.assertTrue(
                    False,
                    "Error raise by starting capture without a stream is not the expected one",
                )
            elif e.returncode == 2:
                self.assertTrue(
                    False,
                    "Error raised by starting capture without a stream was not caught",
                )

    @unittest.skipIf(
        (not TEST_CUDA),
        "CUDA >= 11.0 required for graphs",
    )
    def test_graph_warn_if_has_zero_nodes(self):
        with warnings.catch_warnings(record=True) as caught:
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                g.capture_begin()
                g.capture_end()
        self.assertTrue(
            any("The CUDA Graph is empty" in str(w.message) for w in caught)
        )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        IS_JETSON, "oom reporting has issues on jetson igx due to partial nvml support"
    )
    @serialTest()
    @with_limited_cuda_memory_on_integrated_device(128)
    def test_graph_capture_oom(self):
        oom_regex = (
            "would exceed allowed memory" if TEST_CUDAMALLOCASYNC else "out of memory"
        )
        with self.assertRaisesRegex(RuntimeError, oom_regex):
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                torch.zeros(2**40, device="cuda")

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @serialTest()
    @blas_library_context("cublas")
    @unittest.skipIf(
        TEST_CUDA and torch.cuda.get_device_capability()[0] != 9,
        "The regression requires an SM90 split-K cuBLAS kernel",
    )
    def test_graph_capture_cublas_workspace_separate_graphs(self):
        if torch.cuda.get_device_capability()[0] != 9:
            self.skipTest("The regression requires an SM90 split-K cuBLAS kernel")

        # With TORCH_CUBLAS_WORKSPACE_CACHE=1 the first shape faults on SM90 and
        # gfx90a, and on gfx950 corrupts the canary through the backward's weight
        # gradient (K=32768). The second shape does so in the forward on gfx950.
        # On gfx942 (MI308X) both shapes corrupt the canary.
        shapes = [(32768, 640, 640)]
        if TEST_WITH_ROCM:
            shapes.append((32, 65536, 2048))
        for rows, depth, width in shapes:
            stream = torch.cuda.Stream()
            left = torch.zeros(
                (rows, depth), device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            right = torch.zeros(
                (depth, width), device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            stream.wait_stream(torch.cuda.current_stream())

            def capture_eval():
                eval_left = torch.zeros(
                    (rows, depth), device="cuda", dtype=torch.bfloat16
                )
                eval_right = torch.zeros(
                    (depth, width), device="cuda", dtype=torch.bfloat16
                )
                eval_left @ eval_right
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    eval_left @ eval_right
                graph.replay()
                graph.reset()

            with torch.cuda.stream(stream):
                output = left @ right
                torch.autograd.grad(output, (left, right), torch.ones_like(output))

                output_grad = torch.ones_like(output)
                training_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(training_graph, stream=stream):
                    output = left @ right
                    torch.autograd.grad(output, (left, right), output_grad)

                capture_eval()
                capture_eval()
                # A replay that writes a freed workspace can land in memory that
                # was reallocated since, without faulting.
                canary = torch.full((128 << 20,), 7, device="cuda", dtype=torch.uint8)
                training_graph.replay()

            stream.synchronize()
            with self.subTest(shape=(rows, depth, width)):
                self.assertEqual((canary != 7).sum().item(), 0)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @serialTest()
    @blas_library_context("cublas")
    @unittest.skipIf(
        TEST_CUDA and torch.cuda.get_device_capability()[0] != 9,
        "The regression requires an SM90 split-K cuBLAS kernel",
    )
    def test_graph_capture_cublas_workspace_cross_thread(self):
        if torch.cuda.get_device_capability()[0] != 9:
            self.skipTest("The regression requires an SM90 split-K cuBLAS kernel")
        # On ROCm this has not been shown to catch the cached-workspace hazard:
        # it passes with TORCH_CUBLAS_WORKSPACE_CACHE=1 on gfx950 and gfx942. There
        # it checks that a worker whose handles were created before the capture
        # can run a GEMM on the capture stream while another thread captures.

        torch._C._cuda_clearCublasWorkspaces()
        x = torch.randn(32, 10944, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(2048, 10944, device="cuda", dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(x, weight)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        ready = threading.Event()
        launch = threading.Event()
        state = {}

        def worker():
            try:
                with torch.cuda.stream(stream):
                    torch.cuda.current_blas_handle()
                ready.set()
                if not launch.wait(timeout=30):
                    raise RuntimeError("capture thread did not release worker")
                with torch.cuda.stream(stream):
                    state["output"] = torch.nn.functional.linear(x, weight)
            except BaseException as error:
                state["error"] = error
                ready.set()

        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(ready.wait(timeout=30))
        if "error" in state:
            raise state["error"]

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch.set()
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())
            if "error" in state:
                raise state["error"]

        torch.cuda.empty_cache()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        self.assertEqual(state["output"], expected, rtol=1e-2, atol=2e-1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(not TEST_WITH_ROCM, "Only ROCm keeps a BLAS handle per stream")
    def test_blas_handle_new_stream_under_capture(self):
        # ROCm keeps a BLAS handle per stream, so the capture stream's first
        # request creates one unless capture_begin stocked a spare. A fresh
        # process, because handles released by exited threads would otherwise
        # satisfy the request.
        script = """
import torch

torch.cuda.current_blas_handle()
x = torch.ones(1, device="cuda")
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
    torch.cuda.current_blas_handle()
    x.add_(1)
graph.replay()
torch.cuda.synchronize()
assert x.item() == 2
"""
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(not TEST_WITH_ROCM, "Only ROCm keeps a BLAS handle per stream")
    def test_blas_handle_new_thread_under_capture(self):
        # A thread that first touches BLAS inside the capture must get the spare
        # capture handle rather than create a handle, which allocates on the
        # capturing device. A fresh process, so no released handle satisfies
        # the request.
        script = """
import threading
import torch

torch.cuda.current_blas_handle()
x = torch.ones(1, device="cuda")
stream = torch.cuda.Stream()
graph = torch.cuda.CUDAGraph()
state = {}

def worker():
    try:
        with torch.cuda.stream(stream):
            torch.cuda.current_blas_handle()
    except BaseException as error:
        state["error"] = error

with torch.cuda.graph(graph, stream=stream):
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    if "error" in state:
        raise state["error"]
    x.add_(1)
graph.replay()
torch.cuda.synchronize()
assert x.item() == 2
"""
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipIf(not TEST_WITH_ROCM, "Only ROCm binds public handles to a buffer")
    def test_blas_handle_workspace_outside_private_pools(self):
        # A new stream's public handle is created, and its permanent buffer
        # allocated, by its first request. A fresh process, because handles
        # released by exited threads would otherwise satisfy the request.
        script = """
import torch
from torch._inductor.cudagraph_trees import _use_cuda_memory_pool_manager

pool = torch.cuda.MemPool()
with torch.cuda.stream(torch.cuda.Stream()), torch.cuda.use_mem_pool(pool):
    torch.cuda.current_blas_handle()
assert pool.snapshot() == [], pool.snapshot()

device = torch.cuda.current_device()
graph_pool = torch.cuda.graph_pool_handle()
x = torch.ones(4, device="cuda")
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, pool=graph_pool):
    y = x * 2
state = torch._C._cuda_getCheckpointState(device, graph_pool)
with _use_cuda_memory_pool_manager(device, graph_pool, torch.cuda.Stream()):
    torch.cuda.current_blas_handle()
torch._C._cuda_setCheckpointPoolState(device, state, [], [])
"""
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @serialTest()
    @blas_library_context("cublas")
    def test_repeat_graph_capture_cublas_workspace_memory(self):
        (x, y, z) = 1024, 512, 64
        a = torch.rand((x, y), device="cuda")
        b = torch.rand((y, z), device="cuda")

        # warmup
        torch.mm(a, b)

        for i in range(100):
            torch_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(torch_graph):
                torch.mm(a, b)
            torch_graph.replay()
            if i == 0:
                free_bytes_before, total_bytes = torch.cuda.mem_get_info()
                used_gb_before = (total_bytes - free_bytes_before) / 1e9

        free_bytes_after, _ = torch.cuda.mem_get_info()
        used_gb_after = (total_bytes - free_bytes_after) / 1e9

        self.assertGreater(0.005 + used_gb_before, used_gb_after)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(not TEST_WITH_ROCM, "TunableOp only tunes rocBLAS gemms")
    @serialTest()
    @blas_library_context("cublas")
    def test_graph_capture_tunableop_cublas_workspace(self):
        # TunableOp issues rocBLAS gemms through its own solution-index call, so
        # it has to reach the eager workspace through the scoped accessor to stay
        # capture safe. Tuning benchmarks candidates and cannot run under
        # capture, so tune first and let the capture replay the chosen solution.
        a = torch.randn(512, 512, device="cuda")
        b = torch.randn(512, 512, device="cuda")
        was_enabled = torch.cuda.tunable.is_enabled()
        was_tuning = torch.cuda.tunable.tuning_is_enabled()
        results_filename = torch.cuda.tunable.get_filename()
        max_duration = torch.cuda.tunable.get_max_tuning_duration()
        max_iterations = torch.cuda.tunable.get_max_tuning_iterations()
        with tempfile.TemporaryDirectory() as results_dir:
            # Restore TunableOp state before results_dir is removed, so the
            # results file is closed (Windows cannot delete an open file).
            try:
                torch.cuda.tunable.set_filename(
                    os.path.join(results_dir, "tunableop_results.csv")
                )
                torch.cuda.tunable.enable(True)
                torch.cuda.tunable.tuning_enable(True)
                torch.cuda.tunable.set_max_tuning_duration(1)
                torch.cuda.tunable.set_max_tuning_iterations(1)
                expected = a @ b
                torch.cuda.synchronize()
                self.assertTrue(torch.cuda.tunable.get_results())
                if not any(
                    kernel.startswith("Gemm_Rocblas")
                    for _, _, kernel, _ in torch.cuda.tunable.get_results()
                ):
                    self.skipTest("TunableOp picked no rocBLAS solution to replay")

                torch.cuda.tunable.tuning_enable(False)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = a @ b
                graph.replay()
                stream.synchronize()
                self.assertEqual(captured, expected)
            finally:
                torch.cuda.tunable.set_max_tuning_iterations(max_iterations)
                torch.cuda.tunable.set_max_tuning_duration(max_duration)
                torch.cuda.tunable.tuning_enable(was_tuning)
                torch.cuda.tunable.enable(was_enabled)
                torch.cuda.tunable.set_filename(results_filename)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rng_functional(self):
        ops_with_kwargs = (
            (torch.nn.functional.dropout, {"p": 0.1}),
            (torch.nn.functional.rrelu, {"training": True}),
        )
        size = 10000

        def run(op, kwargs):
            a = torch.randn((size,), device="cuda", dtype=torch.float)

            # Control
            torch.cuda.manual_seed(5)
            eager_out = a
            for _ in range(6):
                eager_out = op(eager_out, **kwargs)

            graph_in = a.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch.cuda.manual_seed(5)

                g = torch.cuda.CUDAGraph()
                torch.cuda.empty_cache()
                g.capture_begin()
                graph_out = graph_in
                for _ in range(2):
                    graph_out = op(graph_out, **kwargs)
                g.capture_end()
            torch.cuda.current_stream().wait_stream(stream)

            # Runs a graphed->eager->graphed sequence of RNG ops.
            # replay() plays 2 invocations of the op, so the sequence has 6
            # invocations total, matching Control.
            # replay() reads from graph_in and writes to graph_out.
            g.replay()
            out = op(graph_out, **kwargs)
            out = op(out, **kwargs)
            graph_in.copy_(out)
            g.replay()

            # If replay() updated RNG state correctly, graph_out
            # should now hold data equal to eager_out.
            try:
                self.assertEqual(eager_out, graph_out)
            except Exception as e:
                raise RuntimeError("Failed on ", op) from e

            # Do the same operations varying seeds
            seeds = [6, 128, 9999]

            for seed in seeds:
                torch.cuda.manual_seed(seed)
                graph_in.copy_(a)
                for _ in range(3):
                    g.replay()

                # If the random seed was not updated then the graph would
                # generate the same output as in previous check.
                try:
                    self.assertNotEqual(eager_out, graph_out)
                except Exception as e:
                    raise RuntimeError("Failed on ", op) from e

                # Now repeat the same operations in non-graphed mode.
                torch.cuda.manual_seed(seed)
                for _ in range(3):
                    eager_out.copy_(a)
                    eager_out = op(eager_out, **kwargs)
                    eager_out = op(eager_out, **kwargs)

                # In the end, graph_out and eager_out must be equal
                # as they went under the same set of operations.
                try:
                    self.assertEqual(eager_out, graph_out)
                except Exception as e:
                    raise RuntimeError("Failed on ", op) from e

            # We hold references to all tensors used across streams up til this sync,
            # so no need to call record_stream on those tensors.
            torch.cuda.synchronize()

        for op, kwargs in ops_with_kwargs:
            run(op, kwargs)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_rng_distributions(self):
        size = 10000
        input = torch.rand((size,), device="cuda", dtype=torch.float)
        alloc = torch.empty((size,), device="cuda", dtype=torch.float)

        # Torch ops to test with sample args (tuple) and kwargs (dict)
        torch_with_args = (
            ("bernoulli", (input.clone(),), {}),
            # multinomial uses some uncapturable CUDA calls.
            # TODO: reenable multinomial tests if/when the implementation is capturable.
            # ("multinomial", (input.clone(), size, True), {}),
            # ("multinomial", (input.clone(), size // 2, False), {}),
            ("normal", (input.clone() + 1, input.clone()), {}),
            ("normal", (input.clone() + 1, 1.0), {}),
            ("poisson", (input.clone(),), {}),
            ("rand", (size,), {"device": "cuda", "dtype": torch.float}),
            ("randint", (0, 3, (size,)), {"device": "cuda", "dtype": torch.float}),
            ("randn", (size,), {"device": "cuda", "dtype": torch.float}),
        )

        # Tensor methods to test with sample args (tuple)
        tensor_with_args = (
            ("bernoulli_", (input.clone(),)),
            ("cauchy_", ()),
            ("exponential_", ()),
            ("geometric_", (0.3,)),
            ("log_normal_", ()),
            ("normal_", ()),
            ("random_", ()),
            ("uniform_", ()),
        )

        def run(module, op, args, kwargs):
            torch.cuda.manual_seed(5)

            # Each path runs a dummy op to increment the state a bit before creating controls.
            if module == "torch":
                dummy = getattr(torch, op)(*args, **kwargs)
                control1 = getattr(torch, op)(*args, **kwargs)
                control2 = getattr(torch, op)(*args, **kwargs)
            else:
                dummy = alloc.clone()
                control1 = alloc.clone()
                control2 = alloc.clone()
                getattr(dummy, op)(*args)
                getattr(control1, op)(*args)
                getattr(control2, op)(*args)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch.cuda.manual_seed(5)

                g = torch.cuda.CUDAGraph()
                torch.cuda.empty_cache()
                if module == "torch":
                    g.capture_begin()
                    t1 = getattr(torch, op)(*args, **kwargs)
                    t2 = getattr(torch, op)(*args, **kwargs)
                    g.capture_end()
                else:
                    t1 = alloc.clone()
                    t2 = alloc.clone()
                    g.capture_begin()
                    getattr(t1, op)(*args)
                    getattr(t2, op)(*args)
                    g.capture_end()
            torch.cuda.current_stream().wait_stream(stream)

            if not TEST_CUDAMALLOCASYNC:
                # Makes sure values haven't been populated yet
                # (in other words, makes sure capture didn't actually run ops).
                # We can only try this with the native allocator, for which captured
                # addresses are already backed by cudaMalloced memory.
                # If we try it with cudaMallocAsync, CUDA won't event consider
                # the captured addresses allocated until replay(), and if we
                # access them before replay() we get IMAs.
                try:
                    self.assertNotEqual(control1, t1)
                    self.assertNotEqual(control2, t2)
                except Exception as e:
                    raise RuntimeError("Failed on " + module + "." + op) from e

            # Set a new seed to check if graph would use it
            for seed in [6, 314, 271]:
                torch.cuda.manual_seed(seed)
                # Runs a dummy op prelude, as for controls, to make sure replay()
                # picks up the dummy op's state increment.
                if module == "torch":
                    dummy = getattr(torch, op)(*args, **kwargs)
                    control1 = getattr(torch, op)(*args, **kwargs)
                    control2 = getattr(torch, op)(*args, **kwargs)
                else:
                    getattr(dummy, op)(*args)
                    getattr(control1, op)(*args)
                    getattr(control2, op)(*args)

                torch.cuda.manual_seed(seed)
                if module == "torch":
                    dummy = getattr(torch, op)(*args, **kwargs)
                else:
                    getattr(dummy, op)(*args)

                # see above comment on TEST_CUDAMALLOCASYNC
                if not TEST_CUDAMALLOCASYNC:
                    t1.copy_(alloc)
                    t2.copy_(alloc)

                # Runs RNG ops that fill t1 and t2.
                g.replay()

                try:
                    self.assertEqual(control1, t1)
                    self.assertEqual(control2, t2)
                except Exception as e:
                    raise RuntimeError("Failed on " + module + "." + op) from e

            # We hold references to all tensors used across streams up til this sync,
            # so no need to call record_stream on those tensors.
            torch.cuda.synchronize()

        for op_with_args in torch_with_args:
            run("torch", *op_with_args)

        for meth_with_args in tensor_with_args:
            # Adds an empty dict for kwargs, which none of the Tensor methods use
            run("Tensor", *(meth_with_args + ({},)))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_two_successive(self):
        torch.cuda.empty_cache()

        size = 1000
        kSmallBuffer = 2097152

        def func_with_temps(t, val):
            x = t.clone() + val
            y = t.clone() + val
            return x + y

        s = torch.cuda.Stream()

        for share_mem in ("Don't share", "via pool()", "via graph_pool_handle()"):
            g0 = torch.cuda.CUDAGraph()
            g1 = torch.cuda.CUDAGraph()

            a = torch.ones((size,), device="cuda")

            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                g0_args = (
                    (torch.cuda.graph_pool_handle(),)
                    if share_mem == "via graph_pool_handle()"
                    else ()
                )
                g0.capture_begin(*g0_args)
                b = a.clone()
                for _ in range(5):
                    b = func_with_temps(b, 1)
                g0.capture_end()

                g1_args = (g0.pool(),) if share_mem == "via pool()" else g0_args
                g1.capture_begin(*g1_args)
                for _ in range(5):
                    b = func_with_temps(b, 1)
                g1.capture_end()
            torch.cuda.current_stream().wait_stream(s)

            # mixes unrelated eager ops with replays
            c = a.clone()
            for _ in range(2):
                c = func_with_temps(c, 3)
            g0.replay()
            for _ in range(2):
                c = func_with_temps(c, 3)
            g1.replay()
            for _ in range(2):
                c = func_with_temps(c, 3)

            self.assertEqual(b.sum().item(), size * 3070)
            self.assertEqual(c.sum().item(), size * 442)

            if not TEST_CUDAMALLOCASYNC:
                # These stat checks are specific to the native allocator.
                if share_mem != "Don't share":
                    self.assertEqual(
                        reserved_no_sharing  # noqa: F821
                        - torch.cuda.memory_stats()["reserved_bytes.all.current"],
                        kSmallBuffer,
                    )
                else:
                    reserved_no_sharing = torch.cuda.memory_stats()[
                        "reserved_bytes.all.current"
                    ]

            del a, b, c, g0, g1
            # Tensors used across streams (a and b) were held until just now, so no need to call record_stream on them.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @unittest.skipIf(
        (not TEST_CUDA_GRAPH) or IS_WINDOWS,
        "Graph bindings disallow concurrent replay; "
        + "still appears broken on Windows. See "
        + "https://github.com/pytorch/pytorch/pull/57556",
    )
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_concurrent_replay(self):
        torch.cuda.empty_cache()

        size = 1000000  # largeish to help expose race conditions

        def func_with_temps(t, val):
            x = t.clone() + val
            y = t.clone() + val
            return x + y

        s = torch.cuda.Stream()

        for share_mem in ("Don't share", "via pool()", "via graph_pool_handle()"):
            g0 = torch.cuda.CUDAGraph()
            g1 = torch.cuda.CUDAGraph()

            s0 = torch.cuda.Stream()
            s1 = torch.cuda.Stream()

            a = torch.ones((size,), device="cuda")

            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                g0_args = (
                    (torch.cuda.graph_pool_handle(),)
                    if share_mem == "via graph_pool_handle()"
                    else ()
                )
                g0.capture_begin(*g0_args)
                b = a.clone()
                for _ in range(5):
                    b = func_with_temps(b, 1)
                g0.capture_end()

                g1_args = (g0.pool(),) if share_mem == "via pool()" else g0_args
                g1.capture_begin(*g1_args)
                c = a.clone()
                for _ in range(5):
                    c = func_with_temps(c, 2)
                g1.capture_end()

            # To reproduce data corruption, I need g0 and g1's kernels to run concurrently.
            # But replay() (especially cudaGraphLaunch) can incur significant CPU overhead.
            # The following pattern helps align device-side execution of g0 and g1's kernels.
            torch.cuda.synchronize()
            with torch.cuda.stream(s0):
                torch.cuda._sleep(1000000)
                s1.wait_stream(s0)
                g0.replay()
            with torch.cuda.stream(s1):
                g1.replay()
            torch.cuda.current_stream().wait_stream(s0)
            torch.cuda.current_stream().wait_stream(s1)

            if (not TEST_CUDAMALLOCASYNC) and (share_mem != "Don't share"):
                # If we used the native allocator and shared mempools,
                # we expect the concurrent replays corrupted each other.
                self.assertNotEqual(b.sum().item(), size * 94)
                self.assertNotEqual(c.sum().item(), size * 156)
            else:
                # If we EITHER
                #   - used the native allocator without sharing mempools, OR
                #   - used cudaMallocAsync, which ignores graph pool-sharing hints and should always be safe
                # we don't expect memory corruption.
                self.assertEqual(b.sum().item(), size * 94)
                self.assertEqual(c.sum().item(), size * 156)

            del a, b, c, g0, g1
            # Tensors used across streams (a, b, c) were held until just now, so no need to call record_stream on them.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_three_successive(self):
        torch.cuda.empty_cache()

        size = 1000

        s = torch.cuda.Stream()

        for share_mem in ("Don't share", "via pool()", "via graph_pool_handle()"):
            a = torch.ones((size,), device="cuda")

            g0 = torch.cuda.CUDAGraph()
            g1 = torch.cuda.CUDAGraph()
            g2 = torch.cuda.CUDAGraph()

            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                g0_args = (
                    (torch.cuda.graph_pool_handle(),)
                    if share_mem == "via graph_pool_handle()"
                    else ()
                )
                g0.capture_begin(*g0_args)
                b = a.clone()
                c = b + 1
                d = b + 2
                g0.capture_end()

                args = (g0.pool(),) if share_mem == "via pool()" else g0_args

                g1.capture_begin(*args)
                e = c + 3
                del c
                g1.capture_end()

                g2.capture_begin(*args)
                f = d + 4
                g2.capture_end()
            torch.cuda.current_stream().wait_stream(s)

            # Tests that replaying in capture order is valid
            g0.replay()
            g1.replay()
            g2.replay()

            self.assertEqual(e.sum().item(), size * 5)
            self.assertEqual(f.sum().item(), size * 7)

            # Tests that replaying as g0, g2, g1 is only valid if they don't share a pool
            g0.replay()
            g2.replay()
            g1.replay()

            expect_corruption = (not TEST_CUDAMALLOCASYNC) and (
                share_mem != "Don't share"
            )
            # If we used the native allocator and shared mempools, g2's capture should have reused c's memory for f.
            # We replayed g2 then g1, so we expect g1's captured "e = c + 3" mistakenly filled e with "f's vals + 3".
            self.assertEqual(
                e.sum().item(), size * (7 + 3) if expect_corruption else size * 5
            )
            self.assertEqual(f.sum().item(), size * 7)

            del a, b, d, e, f, g0, g1, g2
            # Tensors used across streams (a, e, f) were held until just now, so no need to call record_stream on them.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAGraph MemPool retention is specific to the native allocator",
    )
    def test_graph_mem_pool_arg_and_nested_use_mem_pool(self):
        torch.cuda.empty_cache()

        g_default_pool = torch.cuda.MemPool()
        g_side_pool = torch.cuda.MemPool()

        x = torch.ones((4,), device="cuda")
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        with torch.cuda.graph(g, stream=stream, pool=g_default_pool):
            y = x + 1
            with torch.cuda.use_mem_pool(g_side_pool):
                tmp = y + 2
                tmp = tmp + 1
            z = tmp + 3
        torch.cuda.current_stream().wait_stream(stream)

        self.assertEqual(g.pool(), g_default_pool.id)
        self.assertEqual(set(g.pools()), {g_default_pool.id, g_side_pool.id})
        self.assertEqual(g_default_pool.use_count(), 2)
        self.assertEqual(g_side_pool.use_count(), 2)

        del g_side_pool
        gc.collect()
        g.replay()
        self.assertEqual(z, torch.full_like(z, 8))

        g.reset()
        self.assertEqual(g_default_pool.use_count(), 1)

    @unittest.skipIf(
        (not TEST_CUDA_GRAPH) or TEST_CUDAMALLOCASYNC,
        "CUDA >= 11.0 or ROCM >= 5.3 required for graphs",
    )
    def test_graph_memory_stats_and_use_result_after_destroy_graph(self):
        kSmallSize = 1048576
        kSmallBuffer = 2097152
        kLargeBuffer = 20971520
        kMinLargeAlloc = 10485760
        kRoundLarge = 2097152

        elem = 4

        # this was annoying to write but stresses the expectations pretty rigorously
        cases = (
            (512 // elem, 1, 1 * kSmallBuffer, kSmallBuffer, "small_pool"),
            (kSmallSize // elem, 2, 2 * kSmallBuffer, kSmallBuffer, "small_pool"),
            ((kSmallSize + 512) // elem, 1, kLargeBuffer, kLargeBuffer, "large_pool"),
            (
                (kMinLargeAlloc - 512) // elem,
                2,
                2 * kLargeBuffer,
                kLargeBuffer,
                "large_pool",
            ),
            (
                (kMinLargeAlloc + 512) // elem,
                3,
                3
                * (
                    kRoundLarge
                    * ((kMinLargeAlloc + 512 + kRoundLarge - 1) // kRoundLarge)
                ),
                kRoundLarge * ((kMinLargeAlloc + 512 + kRoundLarge - 1) // kRoundLarge),
                "large_pool",
            ),
        )

        stats_to_check = ("segment.", "reserved_bytes.", "active.", "active_bytes.")

        gc.collect()
        torch.cuda.empty_cache()

        s = torch.cuda.Stream()

        for (
            numel,
            delta_cudaMallocs,
            delta_cudaMalloc_bytes,
            delta_cudaMalloc_bytes_post_del_g,
            pool_string,
        ) in cases:
            if pool_string == "small_pool":
                delta_active_blocks = 1
                delta_active_bytes = numel * elem
            else:
                delta_active_blocks = 1  # We only check the large pool, which isn't affected by rng offset holder
                delta_active_bytes = numel * elem

            g = torch.cuda.CUDAGraph()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                a = torch.ones((numel,), device="cuda")

                precapture_stats = torch.cuda.memory_stats()

                g.capture_begin()
                b = a.clone()
                for _ in range(5):
                    b = b.clone() + 1
                g.capture_end()
            torch.cuda.current_stream().wait_stream(s)

            gc.collect()

            postcapture_stats = torch.cuda.memory_stats()

            expecteds = (
                delta_cudaMallocs,
                delta_cudaMalloc_bytes,
                delta_active_blocks,
                delta_active_bytes,
            )
            # Double checks replay and stats before and after a call to empty_cache
            for i in range(2):
                for stat, expected in zip(stats_to_check, expecteds):
                    stat = stat + pool_string + ".current"
                    current = postcapture_stats[stat] - precapture_stats[stat]

                    # There will only ever be one expandable segment in each of the small and large pools. The way the
                    # bookkeeping is done in the allocator means that we never increment the number of segments.
                    if self.expandable_segments and "segment" in stat:
                        expected = 0
                    # These two cases hit an edge case where the PyTorch allocator won't immediately unmap part of an
                    # expandable segment (and as a result reduce the number of reserved bytes) if the block to unmap is
                    # smaller than the page size
                    if (
                        self.expandable_segments
                        and "reserved" in stat
                        and (numel == cases[3][0] or numel == cases[4][0])
                    ):
                        expected = 2 * kLargeBuffer

                    self.assertEqual(
                        current,
                        expected,
                        "Pre to post capture delta of "
                        + stat
                        + f" = {current}, expected = {expected}, numel = {numel}",
                    )

                g.replay()
                self.assertEqual(b.sum().item(), 6 * numel)
                if i == 0:
                    torch.cuda.empty_cache()

            del g
            gc.collect()
            torch.cuda.empty_cache()
            postdel_stats = torch.cuda.memory_stats()

            # Uses graph result b after graph has been deleted
            self.assertEqual(b.sum().item(), 6 * numel)

            # b should be the only live reference remaining from the graph's private pool
            expecteds = (1, delta_cudaMalloc_bytes_post_del_g, 1, numel * elem)
            for stat, expected in zip(stats_to_check, expecteds):
                stat = stat + pool_string + ".current"
                current = postdel_stats[stat] - precapture_stats[stat]

                # There will only ever be one expandable segment in each of the small and large pools. The way the
                # bookkeeping is done in the allocator means that we never increment the number of segments.
                if self.expandable_segments and "segment" in stat:
                    expected = 0
                # These two cases hit an edge case where the PyTorch allocator won't immediately unmap part of an
                # expandable segment (and as a result reduce the number of reserved bytes) if the block to unmap is
                # smaller than the page size
                if (
                    self.expandable_segments
                    and "reserved" in stat
                    and numel == cases[3][0]
                ):
                    expected = 2 * kLargeBuffer
                if (
                    self.expandable_segments
                    and "reserved" in stat
                    and numel == cases[4][0]
                ):
                    expected = kLargeBuffer

                self.assertEqual(
                    current,
                    expected,
                    "Pre capture to post graph delete delta of "
                    + stat
                    + f" = {current}, expected = {expected}, numel = {numel}",
                )

            # del a, b before the next case is essential, otherwise overwriting a and b in the next case
            # can throw off its allocation/deallocation counts.
            del a, b
            # Tensors used across streams (a and b) were held until just now, so no need to call record_stream on them.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @unittest.skipIf(
        (not TEST_CUDA_GRAPH) or (not TEST_CUDAMALLOCASYNC),
        "graph-mem-pool stat undercount is specific to the cudaMallocAsync backend",
    )
    def test_graph_mem_counted_in_reserved_async(self):
        # cudaMallocAsync graph captures reserve backing in the per-device graph-mem
        # pool, not the default mempool; memory_reserved() must include it. That pool
        # is shared by all graphs, so a second graph must grow reserved again.
        device = torch.cuda.current_device()

        CHUNK = 256 * 1024 * 1024  # 256 MiB
        NCHUNK = 4  # 1 GiB per graph
        expected = CHUNK * NCHUNK

        def capture_and_replay():
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):  # warm up workspace allocs outside capture
                _ = torch.empty(CHUNK, dtype=torch.uint8, device=device)
            torch.cuda.current_stream().wait_stream(s)
            del _
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

            buffers = []
            with torch.cuda.graph(g):
                for _ in range(NCHUNK):
                    buffers.append(torch.empty(CHUNK, dtype=torch.uint8, device=device))
            g.replay()  # graph-mem commits at first replay, not at capture
            torch.cuda.synchronize()
            return g, buffers

        def assert_grew(before, after):
            # The NCHUNK live tensors can't be reused within the graph and reserved
            # only rounds up, so growth is exactly `expected`.
            self.assertGreaterEqual(
                after - before,
                expected,
                f"memory_reserved() undercounts the graph-mem pool: grew "
                f"{after - before}, expected >= {expected}",
            )

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        r0 = torch.cuda.memory_reserved(device)
        g1, b1 = capture_and_replay()
        r1 = torch.cuda.memory_reserved(device)
        assert_grew(r0, r1)

        g2, b2 = capture_and_replay()
        r2 = torch.cuda.memory_reserved(device)
        assert_grew(r1, r2)

        # Reset the graphs before freeing the tensors that alias their alloc nodes,
        # then clear stats so this test's ~2 GiB doesn't bleed into siblings.
        g1.reset()
        g2.reset()
        del b1, b2, g1, g2
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_record_stream(self):
        # Makes sure graph capture defers attempting to reclaim allocations used across streams. See
        # "Q. Why skip process_events if a capture might be underway?" in c10/cuda/CUDACachingAllocator.cpp
        torch.cuda.empty_cache()

        potential_problem = torch.zeros((3,), device="cuda")
        a = torch.zeros((3,), device="cuda")
        s0 = torch.cuda.Stream()
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()

        torch.cuda.synchronize()
        with torch.cuda.stream(s0):
            potential_problem.record_stream(s0)
            torch.cuda._sleep(TestCuda.FIFTY_MIL_CYCLES)
            potential_problem.fill_(1.0)
        del potential_problem

        with torch.cuda.stream(s1):
            g.capture_begin()
            # potential_problem's allocation should still be outstanding. if DeviceCachingAllocator::malloc
            # mistakenly calls process_events, it will trigger cudaEventQueries on potential_problem's end-of-life
            # event, which will cause the capture to error.
            b = a.clone()

            # Let's also see what happens if we record_stream on a tensor during capture.
            s2.wait_stream(s1)
            with torch.cuda.stream(s2):
                b.fill_(1.0)
                b.record_stream(s2)  # dummy record_stream
                del b
            s1.wait_stream(s2)
            g.capture_end()
        torch.cuda.synchronize()

        # dummy allocation triggers process_events, Hopefully successfully processes b's end-of-life event.
        torch.zeros((3,), device="cuda")

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    # If this test is the first in the process to try cudnn rnns with dropout, it'll initialize
    # DropoutState's long-lived internal buffer. Calling code perceives this (correct) behavior
    # as a memory leak unless we skip the leak check.
    @skipCUDAMemoryLeakCheckIf(True)
    @serialTest()
    def test_graph_cudnn_dropout(self):
        # Tests the interaction of cuda graph capture with DropoutState's syncs in ATen/native/cudnn/RNN.cpp.
        # In particular, if user runs a sequence of captured and noncaptured cudnn rnns, DropoutState should
        # avoid syncing noncapturing streams with captured events or vice versa.
        torch.cuda.empty_cache()

        model = torch.nn.LSTM(512, 512, 2, dropout=0.5).cuda()
        x = torch.ones(100, 192, 512, device="cuda")

        model(x)

        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            g.capture_begin()
            model(x)
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)

        g.replay()

        model(x)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @serialTest()
    def test_graph_checkpoint_preserve_rng_state(self):
        torch.cuda.manual_seed(42)

        def fn(x):
            return x * torch.sigmoid(torch.randn(1, device="cuda"))

        fn(torch.ones(1, device="cuda"))

        torch.cuda.manual_seed(42)
        eager_in = torch.ones(1, device="cuda", requires_grad=True)
        eager_out = torch.utils.checkpoint.checkpoint(
            fn, eager_in, use_reentrant=False, preserve_rng_state=True
        )
        (eager_in_grad,) = torch.autograd.grad(eager_out, eager_in)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_in = torch.ones(1, device="cuda", requires_grad=True)
            graph_out = torch.utils.checkpoint.checkpoint(
                fn, graph_in, use_reentrant=False, preserve_rng_state=True
            )
            (graph_in_grad,) = torch.autograd.grad(graph_out, graph_in)

        torch.cuda.manual_seed(42)
        g.replay()

        self.assertEqual(eager_in_grad, graph_in_grad, rtol=0.0, atol=0.0)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @serialTest()
    def test_graph_manual_seed_mismatch_raises(self):
        torch.cuda.manual_seed(0)
        g = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(
            RuntimeError,
            "CUDAGeneratorImpl::set_current_seed can be called during stream capture only if new seed is the same as the original seed.",
        ):
            with torch.cuda.graph(g):
                torch.cuda.manual_seed(1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @parametrize(
        "with_amp,cache_enabled,allow_unused_input",
        [
            subtest((True, True, True), decorators=[unittest.expectedFailure]),
            subtest((False, False, False), decorators=[unittest.expectedFailure]),
        ],
        name_fn=lambda x, y, z: "{}{}{}".format(
            {True: "with_amp", False: "without_amp"}[x],
            {True: "_cache_enabled", False: "_cache_disabled"}[y] if x else "",
            {True: "_allow_unused_input", False: "_not_allow_unused_input"}[z],
        ),
    )
    @serialTest()
    def test_graph_make_graphed_callables(
        self, with_amp, cache_enabled, allow_unused_input
    ):
        torch.manual_seed(5)
        torch.cuda.manual_seed(5)

        N, D_in, H, D_out = 640, 4096, 2048, 1024

        class MLP1(torch.nn.Module):
            def __init__(self, D_in: int, H: int, D_out: int):
                super().__init__()
                self.net_1 = torch.nn.Sequential(
                    torch.nn.Linear(D_in, H), torch.nn.Dropout(p=0.1)
                ).cuda()
                self.net_2 = torch.nn.Sequential(
                    torch.nn.Linear(H, D_out), torch.nn.Dropout(p=0.2)
                ).cuda()

            def forward(self, input_dict: dict):
                x = input_dict["x"]
                return self.net_2(self.net_1(x))

        class MLP2(torch.nn.Module):
            def __init__(self, D_in: int, H: int, D_out: int):
                super().__init__()
                self.net_1 = torch.nn.Sequential(
                    torch.nn.Linear(D_in, H), torch.nn.Dropout(p=0.1)
                ).cuda()
                self.net_2 = torch.nn.Sequential(
                    torch.nn.Linear(H, D_out), torch.nn.Dropout(p=0.2)
                ).cuda()

            def forward(self, x):
                return self.net_2(self.net_1(x))

        class ParameterlessModule(torch.nn.Module):
            def forward(self, x):
                idx = (
                    torch.arange(x.size(0), device=x.device)
                    .view(-1, 1)
                    .repeat(1, x.size(1))
                )
                return {"output": torch.gather(x, 0, idx)}

        models = []
        for _ in range(2):
            model_section1 = MLP1(D_in, H, H).cuda()
            model_section2 = MLP2(H, H, D_out).cuda()
            model_section3 = ParameterlessModule().cuda()
            models.append(
                torch.nn.Sequential(model_section1, model_section2, model_section3)
            )

        model_graphed = models[0]
        model_control = models[1]

        model_graphed.load_state_dict(model_control.state_dict())

        opt_graphed = torch.optim.SGD(model_graphed.parameters(), lr=0.1)
        opt_control = torch.optim.SGD(model_control.parameters(), lr=0.1)

        x = torch.randn(N, D_in, device="cuda")
        h = torch.randn(N, H, device="cuda", requires_grad=True)
        h2 = torch.randn(N, D_out, device="cuda", requires_grad=True)
        unused_input = torch.randn(N, H, device="cuda", requires_grad=True)
        y_pred = torch.randn(N, D_out, device="cuda", requires_grad=True)
        y = torch.randn(N, D_out, device="cuda")

        loss_fn_control = torch.nn.functional.mse_loss
        relu_control = torch.nn.functional.relu

        # This is a good stress test. It graphs four callables: two Modules and two python functions.
        with torch.amp.autocast(
            device_type="cuda", enabled=with_amp, cache_enabled=cache_enabled
        ):
            (
                model_graphed[0],
                model_graphed[1],
                model_graphed[2],
                relu_graphed,
                loss_fn_graphed,
            ) = torch.cuda.make_graphed_callables(
                (
                    model_graphed[0],
                    model_graphed[1],
                    model_graphed[2],
                    relu_control,
                    loss_fn_control,
                ),
                (
                    ({"x": x, "unused_input": unused_input},),
                    (h,),
                    (h2,),
                    (y_pred,),
                    (y_pred, y),
                ),
                allow_unused_input=allow_unused_input,
            )

        real_inputs = [torch.rand_like(x) for _ in range(10)]
        real_targets = [torch.rand_like(y) for _ in range(10)]

        for m, opt, relu, loss_fn in zip(
            (model_graphed, model_control),
            (opt_graphed, opt_control),
            (relu_graphed, relu_control),
            (loss_fn_graphed, loss_fn_control),
        ):
            # Resets RNC states before iterations for graphed and ungraphed models,
            # so dropout math should be bitwise identical for both.
            torch.manual_seed(5)
            torch.cuda.manual_seed(5)
            for data, target in zip(real_inputs, real_targets):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type="cuda", enabled=with_amp, cache_enabled=cache_enabled
                ):
                    y_pred = m({"x": data, "unused_input": unused_input})["output"]
                    y_pred = relu(y_pred)
                    loss = loss_fn(y_pred, target)
                    loss.backward()
                opt.step()

        for p, pc in zip(model_graphed.parameters(), model_control.parameters()):
            self.assertEqual(p, pc)

        # We graphed the models in training mode. Eval should still run ungraphed.
        model_graphed.eval()
        model_control.eval()
        self.assertEqual(
            model_graphed({"x": real_inputs[0]}), model_control({"x": real_inputs[0]})
        )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @parametrize(
        "with_amp,cache_enabled,allow_unused_input",
        [
            subtest((False, False, True)),
            subtest((True, False, True)),
            subtest((True, True, True), decorators=[unittest.expectedFailure]),
            subtest((False, False, False)),
        ],
        name_fn=lambda x, y, z: "{}{}{}".format(
            {True: "with_amp", False: "without_amp"}[x],
            {True: "_cache_enabled", False: "_cache_disabled"}[y] if x else "",
            {True: "_allow_unused_input", False: "_not_allow_unused_input"}[z],
        ),
    )
    @serialTest()
    def test_graph_make_graphed_callables_parameterless_nograd_module(
        self, with_amp, cache_enabled, allow_unused_input
    ):
        torch.manual_seed(5)
        torch.cuda.manual_seed(5)

        N, D_in, H, _ = 640, 4096, 2048, 1024

        class ParameterlessModule(torch.nn.Module):
            def forward(self, input_dict: dict):
                x = input_dict["x"]
                idx = (
                    torch.arange(x.size(0), device=x.device)
                    .view(-1, 1)
                    .repeat(1, x.size(1))
                )
                return {"output": torch.gather(x, 0, idx)}

        models = []
        for _ in range(2):
            model_section1 = ParameterlessModule().cuda()
            models.append(torch.nn.Sequential(model_section1))

        model_graphed = models[0]
        model_control = models[1]

        model_graphed.load_state_dict(model_control.state_dict())

        x = torch.randn(N, D_in, device="cuda", requires_grad=False)
        unused_input = torch.randn(N, H, device="cuda", requires_grad=False)
        y = torch.randn(N, D_in, device="cuda")

        # This is a good stress test. It graphs four callables: two Modules and two python functions.
        with torch.amp.autocast(
            device_type="cuda", enabled=with_amp, cache_enabled=cache_enabled
        ):
            model_graphed[0] = torch.cuda.make_graphed_callables(
                model_graphed[0],
                ({"x": x, "unused_input": unused_input},),
                allow_unused_input=allow_unused_input,
            )

        real_inputs = [torch.rand_like(x, requires_grad=True) for _ in range(10)]
        real_targets = [torch.rand_like(y) for _ in range(10)]

        for m in (model_graphed, model_control):
            # Resets RNC states before iterations for graphed and ungraphed models,
            # so dropout math should be bitwise identical for both.
            torch.manual_seed(5)
            torch.cuda.manual_seed(5)
            for data, _ in zip(real_inputs, real_targets):
                with torch.amp.autocast(
                    device_type="cuda", enabled=with_amp, cache_enabled=cache_enabled
                ):
                    m({"x": data, "unused_input": unused_input})["output"]

        # We graphed the models in training mode. Eval should still run ungraphed.
        model_graphed.eval()
        model_control.eval()
        self.assertEqual(
            model_graphed({"x": real_inputs[0]}), model_control({"x": real_inputs[0]})
        )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_make_graphed_callables_freed_by_refcount(self):
        # Dropping a graphed callable must free its CUDAGraphs right there rather than
        # leaving them for the cyclic collector: freeing one runs cudaGraphDestroy and
        # releasePool, which are illegal while some unrelated stream is capturing, and
        # the collector picks its own moment to run.
        def live_graphs():
            return sum(
                1 for o in gc.get_objects() if isinstance(o, torch.cuda.CUDAGraph)
            )

        def graph_and_drop(as_module):
            # Everything the callable owns goes out of scope when this returns.
            module = torch.nn.Linear(8, 8, device="cuda")
            x = torch.randn(4, 8, device="cuda", requires_grad=True)
            target = module if as_module else (lambda t: module(t))
            torch.cuda.make_graphed_callables(target, (x,), num_warmup_iters=3)

        for as_module in (True, False):
            gc.collect()
            before = live_graphs()
            gc.disable()
            try:
                graph_and_drop(as_module)
                self.assertEqual(
                    live_graphs() - before,
                    0,
                    f"graphed callable (as_module={as_module}) left CUDAGraphs "
                    "reachable only through a reference cycle",
                )
            finally:
                gc.enable()
                gc.collect()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_make_graphed_callables_same_pool(self):
        torch.manual_seed(5)
        torch.cuda.manual_seed(5)
        models = []
        num_models = 3
        for _ in range(num_models):
            models.append(
                torch.nn.Sequential(
                    torch.nn.Linear(32, 128),
                    torch.nn.ReLU(),
                    torch.nn.Linear(128, 128),
                ).cuda()
            )
        # we will reuse the same pool for all graph captures
        mempool = torch.cuda.graph_pool_handle()
        graphed_models = []
        for model in models:
            x = torch.randn([64, 32], device="cuda")
            graphed_model = deepcopy(model)
            graphed_model = torch.cuda.make_graphed_callables(
                graphed_model, (x,), pool=mempool
            )
            graphed_models.append(graphed_model)

        for model, graphed_model in zip(models, graphed_models):
            x = torch.randn([64, 32], device="cuda")
            y = model(x)
            yg = graphed_model(x)
            l = y.norm()
            lg = yg.norm()
            l.backward()
            lg.backward()

            self.assertEqual(y, yg)
            self.assertEqual(l, lg)
            for p, pg in zip(model.parameters(), graphed_model.parameters()):
                self.assertEqual(p, pg)
                self.assertEqual(p.grad, pg.grad)
                self.assertNotEqual(p.data_ptr(), pg.data_ptr())
                self.assertNotEqual(p.grad.data_ptr(), pg.grad.data_ptr())

    def test_cuda_graph_inference_mode(self):
        # This test is to verify that capturing a CUDAGraph in inference mode
        # doesn't create RNG State tensors as inference tensors which can't
        # be inplace modified later.

        generators = [torch.Generator(device="cuda") for _ in range(9)]

        def fn(x):
            for generator in generators:
                generator.philox_state(0)
            return x + 1

        x = torch.randn(10, 10, device="cuda")

        with torch.inference_mode():
            captured_fn = torch.cuda.make_graphed_callables(fn, (x,), num_rng_states=9)
            inp = torch.ones(10, 10, device="cuda")
            self.assertEqual(captured_fn(inp), inp + 1)

        captured_fn = torch.cuda.make_graphed_callables(fn, (x,), num_rng_states=9)
        inp = torch.ones(10, 10, device="cuda") * 10
        self.assertEqual(captured_fn(inp), inp + 1)

    def _test_graphed_optimizer(
        self, steps_warmup, steps_train, optimizer_ctor, kwargs
    ):
        for actually_do_graphs in (True, False):
            params = [torch.randn((i + 5, i + 5), device="cuda") for i in range(2)] + [
                torch.randn((), device="cuda")
            ]
            params_control = [p.clone().requires_grad_() for p in params]
            params_graphed = [p.clone().requires_grad_() for p in params]

            grads = [
                [torch.randn_like(p) for p in params]
                for _ in range(steps_warmup + steps_train)
            ]

            # Control (capturable=False)

            opt = optimizer_ctor(params_control, capturable=False, **kwargs)

            for i in range(steps_warmup + steps_train):
                for j, p in enumerate(params_control):
                    p.grad = grads[i][j]
                opt.step()

            # capturable=True

            opt = optimizer_ctor(params_graphed, capturable=True, **kwargs)

            for i in range(steps_warmup):
                for j, p in enumerate(params_graphed):
                    p.grad = grads[i][j]
                opt.step()

            if actually_do_graphs:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    opt.step()

            for i in range(steps_train):
                if actually_do_graphs:
                    for j, p in enumerate(params_graphed):
                        p.grad.copy_(grads[i + steps_warmup][j])
                    g.replay()
                else:
                    # Passing capturable=True to the constructor and running without graphs should still be
                    # numerically correct, even if it's not ideal for performance.
                    for j, p in enumerate(params_graphed):
                        p.grad = grads[i + steps_warmup][j]
                    opt.step()

            for p_control, p_graphed in zip(params_control, params_graphed):
                self.assertEqual(p_control, p_graphed)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_optims_with_explicitly_capturable_param_groups(self):
        # mimicking `_test_graphed_optimizer` maladroitly to pass two param_groups to optimizer.__init__
        n_warmup, n_replay = 3, 2
        for optimizer, second_param_group_capturable in product(
            (
                torch.optim.Adam,
                torch.optim.AdamW,
                torch.optim.ASGD,
                torch.optim.Adamax,
                torch.optim.NAdam,
                torch.optim.RAdam,
                torch.optim.Adadelta,
                torch.optim.RMSprop,
                torch.optim.Rprop,
            ),
            (True, False),
        ):
            ref_p1, param1 = (
                torch.nn.Parameter(torch.ones(1, device="cuda")) for _ in range(2)
            )
            ref_p2, param2 = (
                torch.nn.Parameter(torch.ones(1, device="cuda")) for _ in range(2)
            )
            grads1, grads2 = (
                [torch.randn_like(param1) for _ in range(n_warmup + n_replay)]
                for _ in range(2)
            )
            ref_grads1, ref_grads2 = (
                [t.clone() for t in tensors] for tensors in (grads1, grads2)
            )
            params = [
                {"params": [param1], "capturable": True},
                {"params": [param2], "capturable": second_param_group_capturable},
            ]
            opt = optimizer(params)
            opt_ = optimizer(
                [
                    {"params": [ref_p1], "capturable": False},
                    {"params": [ref_p2], "capturable": False},
                ]
            )

            for i in range(n_warmup + n_replay):
                ref_p1.grad = ref_grads1[i]
                ref_p2.grad = ref_grads2[i]
                opt_.step()

            for i in range(n_warmup):
                param1.grad = grads1[i]
                param2.grad = grads2[i]
                opt.step()

            g = torch.cuda.CUDAGraph()
            if not second_param_group_capturable:
                with self.assertRaisesRegex(RuntimeError, "Attempting CUDA graph"):
                    with torch.cuda.graph(g):
                        opt.step()
            else:
                with torch.cuda.graph(g):
                    opt.step()

                for i in range(n_replay):
                    param1.grad.copy_(grads1[n_warmup + i])
                    param2.grad.copy_(grads2[n_warmup + i])
                    g.replay()
                self.assertEqual(ref_p1, param1)
                self.assertEqual(ref_p2, param2)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_cuda_graph_error_options(self):
        def fn():
            x = torch.zeros([2000], device="cuda")
            y = x + x + x
            return y

        mem = None

        def raw_malloc():
            global mem
            mem = None
            stream = torch.cuda.Stream()
            try:
                with torch.cuda.stream(stream):
                    mem = torch.cuda.caching_allocator_alloc(1024)
            except BaseException:
                if mem is None:
                    return
            try:
                torch.cuda.caching_allocator_delete(mem)
                mem = None
                return None
            except BaseException:
                pass

        def throws_on_cuda_event(capture_error_mode):
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn()
            stream.synchronize()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            try:
                with torch.cuda.graph(
                    graph, stream=stream, capture_error_mode=capture_error_mode
                ):
                    out = fn()
                    thread = threading.Thread(target=raw_malloc)
                    thread.start()
                    thread.join()
            except Exception:
                if mem is not None:
                    torch.cuda.caching_allocator_delete(mem)
                return True

            return False

        self.assertFalse(throws_on_cuda_event("thread_local"))
        self.assertFalse(throws_on_cuda_event("relaxed"))

        # Exception would Corrupt Process and make other tests fail
        # self.assertTrue(throws_on_cuda_event("global"))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH,
        "CUDA >= 11.0 or ROCM >= 5.3 required for graphs, cuda-python must be installed",
    )
    def test_cuda_graph_raw_graph_keep_graph_false(self):
        graph = torch.cuda.CUDAGraph(keep_graph=False)
        x = torch.zeros([2000], device="cuda")
        y = torch.ones([2000], device="cuda")
        with torch.cuda.graph(graph, capture_error_mode="relaxed"):
            z = x + y

        with self.assertRaisesRegex(
            RuntimeError,
            r"instantiate\(\) is intended to be called by the user only when keep_graph=true",
        ):
            raw_pointer = graph.instantiate()

        with self.assertRaisesRegex(
            RuntimeError,
            r"No (cuda|hip)Graph_t is available",
        ):
            raw_pointer = graph.raw_cuda_graph()

    @unittest.skipUnless(
        TEST_CUDA_GRAPH,
        "CUDA >= 11.0 or ROCM >= 5.3 required for graphs",
    )
    @requires_cuda_python_bindings
    def test_cuda_graph_raw_graph(self):
        import cuda.bindings.runtime as cudart

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        x = torch.zeros([2000], device="cuda")
        y = torch.ones([2000], device="cuda")
        with torch.cuda.graph(graph, capture_error_mode="relaxed"):
            z = x + y

        raw_pointer = graph.raw_cuda_graph()

        cudart_cuda_graph = cudart.cudaGraph_t(init_value=raw_pointer)
        _, num_nodes = cuda_python_error_check(
            cudart.cudaGraphGetNodes(cudart_cuda_graph)
        )
        nodes, _ = cuda_python_error_check(
            cudart.cudaGraphGetNodes(cudart_cuda_graph, num_nodes)
        )
        for node in nodes:
            cuda_python_error_check(cudart.cudaGraphNodeGetType(node))

        graph.replay()

    @unittest.skipUnless(
        TEST_CUDA_GRAPH,
        "CUDA >= 11.0 or ROCM >= 5.3 required for graphs",
    )
    @requires_cuda_python_bindings
    @parametrize("keep_graph", [True, False])
    def test_cuda_graph_raw_graph_exec(self, keep_graph):
        import cuda.bindings.runtime as cudart

        graph = torch.cuda.CUDAGraph(keep_graph=keep_graph)
        x = torch.zeros([2000], device="cuda")
        y = torch.ones([2000], device="cuda")
        with torch.cuda.graph(graph, capture_error_mode="relaxed"):
            z = x + y

        if keep_graph:
            with self.assertRaisesRegex(
                RuntimeError,
                r"You cannot access the raw (cuda|hip)GraphExec_t instance until instantiate\(\) has been called",
            ):
                graph.raw_cuda_graph_exec()

            graph.instantiate()
        raw_pointer = graph.raw_cuda_graph_exec()

        cudart_cuda_graph_exec = cudart.cudaGraphExec_t(init_value=raw_pointer)
        cuda_python_error_check(cudart.cudaGraphExecGetFlags(cudart_cuda_graph_exec))

        graph.replay()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH or TEST_WITH_ROCM, "NVIDIA CUDA graphs required"
    )
    @requires_cuda_python_bindings
    @parametrize("hook_raises", [False, True])
    def test_cuda_graph_set_raw_graph_exec(self, hook_raises):
        import cuda.bindings.runtime as cudart

        from torch.cuda._utils import _check_cuda_bindings

        graph = torch.cuda.CUDAGraph(keep_graph=True, num_rng_states=0)
        instantiate_flags = (
            cudart.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagAutoFreeOnLaunch.value
            | cudart.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagUseNodePriority.value
        )
        x = torch.zeros(64, device="cuda")
        x.add_(0)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            x.add_(1)
        observed = []

        def hook(g):
            observed.append(g.raw_cuda_graph_exec())
            if hook_raises:
                raise RuntimeError("setter hook failure")

        hook_handle = graph.register_post_instantiate_hook(hook)
        executables = set()
        expected_execs = []
        try:
            for expected in (1, 2):
                old_exec = graph.raw_cuda_graph_exec() if graph._has_graph_exec else 0
                new_exec = int(
                    _check_cuda_bindings(
                        cudart.cudaGraphInstantiateWithFlags(
                            graph.raw_cuda_graph(), instantiate_flags
                        )
                    )
                )
                executables.add(new_exec)
                expected_execs.append(new_exec)
                if hook_raises:
                    with self.assertRaisesRegex(RuntimeError, "setter hook failure"):
                        graph.set_raw_cuda_graph_exec(graph_exec=new_exec)
                else:
                    graph.set_raw_cuda_graph_exec(graph_exec=new_exec)
                self.assertEqual(graph.raw_cuda_graph_exec(), new_exec)
                if old_exec:
                    # Installing a replacement must leave the old exec alive.
                    _check_cuda_bindings(cudart.cudaGraphExecGetFlags(old_exec))
                    _check_cuda_bindings(cudart.cudaGraphExecDestroy(old_exec))
                    executables.remove(old_exec)
                graph.replay()
                torch.cuda.synchronize()
                self.assertEqual(x, torch.full_like(x, expected))

            self.assertEqual(observed, expected_execs)
            graph.set_raw_cuda_graph_exec(0)
            self.assertFalse(graph._has_graph_exec)
            _check_cuda_bindings(cudart.cudaGraphExecGetFlags(new_exec))
            _check_cuda_bindings(cudart.cudaGraphExecDestroy(new_exec))
            executables.remove(new_exec)
            self.assertEqual(len(observed), 2)
            hook_handle.remove()
            graph.instantiate()
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(x, torch.full_like(x, 3))
        finally:
            torch.cuda.synchronize()
            installed = graph.raw_cuda_graph_exec() if graph._has_graph_exec else 0
            for graph_exec in executables - {installed}:
                _check_cuda_bindings(cudart.cudaGraphExecDestroy(graph_exec))
            graph.reset()

    @unittest.skipIf(not TEST_CUDA_GRAPH, "CUDA graphs required")
    def test_cuda_graph_set_raw_graph_exec_preconditions(self):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with self.assertRaisesRegex(RuntimeError, "capture_end"):
            graph.set_raw_cuda_graph_exec(0)
        graph = torch.cuda.CUDAGraph()
        x = torch.zeros(64, device="cuda")
        with torch.cuda.graph(graph):
            x.add_(1)
        try:
            with self.assertRaisesRegex(RuntimeError, "keep_graph=True"):
                graph.set_raw_cuda_graph_exec(0)
            graph.enable_debug_mode()
            with self.assertRaisesRegex(RuntimeError, r"retained (cuda|hip)Graph_t"):
                graph.set_raw_cuda_graph_exec(0)
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(x, torch.ones_like(x))
        finally:
            graph.reset()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_cuda_graph_raw_graph_reset_and_recapture(self):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        x = torch.zeros([2000], device="cuda")
        with torch.cuda.graph(graph, capture_error_mode="relaxed"):
            x += 1.0

        graph.instantiate()
        graph.replay()
        self.assertTrue(torch.all(x == 1.0))
        # Exercise the code path where you reinstantiate the cuda graph twice.
        graph.instantiate()
        graph.replay()
        self.assertTrue(torch.all(x == 2.0))
        graph.replay()
        self.assertTrue(torch.all(x == 3.0))

        # Check that graph capture can succeed after resetting.
        graph.reset()

        # Don't do x[:] = 0.0 because we want to capture a new address
        # in the next cuda graph, to make sure we are running a new
        # cuda graph.
        x = torch.zeros([2000], device="cuda")
        with torch.cuda.graph(graph, capture_error_mode="relaxed"):
            x += 2.0

        graph.instantiate()
        graph.replay()
        self.assertTrue(torch.all(x == 2.0))
        # Exercise the code path where you reinstantiate the cuda graph twice.
        graph.instantiate()
        graph.replay()
        self.assertTrue(torch.all(x == 4.0))
        graph.replay()
        self.assertTrue(torch.all(x == 6.0))

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_ROCM or TEST_WITH_SLOW,
        "https://github.com/pytorch/pytorch/issues/122413",
    )
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_cuda_graph_allocator_propagates_stream(self):
        segments = torch.cuda.memory_snapshot()
        existing_pools = {s["segment_pool_id"] for s in segments}
        x = torch.randn(10240000, device="cuda")
        y = torch.rand_like(x)
        g = torch.cuda.CUDAGraph()
        s0 = torch.cuda.Stream()
        s1 = torch.cuda.Stream()
        s0.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s0):
            g.capture_begin()
            z = x + y
        with torch.cuda.stream(s1):
            s1.wait_stream(s0)
            z + y
        s0.wait_stream(s1)
        with torch.cuda.stream(s0):
            g.capture_end()
        segments = torch.cuda.memory_snapshot()
        x = [
            s["segment_pool_id"]
            for s in segments
            if s["segment_pool_id"] not in existing_pools
        ]
        self.assertEqual(len(x), 2)
        self.assertEqual(x[0], x[1])

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    def test_cuda_graph_many_if_nodes_across_graphs(self):
        pred = torch.zeros((), device="cuda", dtype=torch.bool)
        x = torch.zeros((), device="cuda")
        for _ in range(40):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g.begin_capture_to_if_node(pred)
                x.add_(1.0)
                g.end_capture_to_conditional_node()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    def test_cuda_graph_many_if_nodes_in_one_graph(self):
        pred = torch.zeros((), device="cuda", dtype=torch.bool)
        x = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(40):
                g.begin_capture_to_if_node(pred)
                x.add_(1.0)
                g.end_capture_to_conditional_node()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "user-created pools are ignored with cudaMallocAsync"
    )
    @parametrize("nested", [False, True])
    def test_cuda_graph_conditional_nodes_release_pool(self, nested):
        # Every conditional node re-routes allocations to the graph's pool, which
        # used to leave two extra pool references per node behind so the pool
        # could never be freed after reset(), see #201567.
        pred = torch.zeros((), device="cuda", dtype=torch.bool)
        x = torch.zeros((), device="cuda")
        pool = torch.cuda.MemPool()
        self.assertEqual(pool.use_count(), 1)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            for _ in range(3):
                g.begin_capture_to_if_node(pred)
                x.add_(1.0)
                if nested:
                    g.begin_capture_to_if_node(pred)
                    x.add_(1.0)
                    g.end_capture_to_conditional_node()
                g.end_capture_to_conditional_node()
        self.assertEqual(pool.use_count(), 2)
        g.reset()
        self.assertEqual(pool.use_count(), 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "user-created pools are ignored with cudaMallocAsync"
    )
    def test_cuda_graph_conditional_nodes_release_pool_expandable_segments(self):
        # Conditional bodies are captured on streams that the graph destroys
        # when each body's capture ends. Expandable segments synchronize their
        # stream when they are unmapped, so freeing the pool after reset() must
        # not touch a body stream. Runs in a subprocess because a failure here
        # is an exception in ~MemPool, which terminates the process.
        script = """
import torch
pred = torch.ones((), device="cuda", dtype=torch.bool)
x = torch.zeros(1, device="cuda")
pool = torch.cuda.MemPool()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, pool=pool):
    for nested in (False, True):
        g.begin_capture_to_if_node(pred)
        if nested:
            g.begin_capture_to_if_node(pred)
        x.add_(torch.ones(1 << 24, device="cuda")[:1])
        if nested:
            g.end_capture_to_conditional_node()
        g.end_capture_to_conditional_node()
g.replay()
torch.cuda.synchronize()
pool_id = pool.id
def segments():
    return [s for s in torch.cuda.memory_snapshot() if s["segment_pool_id"] == pool_id]
expandable = sum(s["is_expandable"] for s in segments())
g.reset()
del pool
print(expandable, len(segments()))
"""
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        out = subprocess.check_output([sys.executable, "-c", script], env=env)
        expandable, remaining = map(int, out.decode().split()[-2:])
        self.assertGreater(expandable, 0)
        self.assertEqual(remaining, 0)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_reuse_parent_prefix_to_body(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        state = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            g.capture_begin()
            parent_ptr = self._allocate_graph_temporary(state, 1)

            g.begin_capture_to_if_node(pred)
            child_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()
            g.capture_end()

        self.assertEqual(parent_ptr, child_ptr)
        self._replay_conditional_graph(g, pred, state, True, 3)
        self._replay_conditional_graph(g, pred, state, False, 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_reuse_body_to_parent_suffix(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        state = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            child_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()

            suffix_ptr = self._allocate_graph_temporary(state, 4)
            g.capture_end()

        self.assertEqual(child_ptr, suffix_ptr)
        self._replay_conditional_graph(g, pred, state, True, 6)
        self._replay_conditional_graph(g, pred, state, False, 4)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_reuse_body_to_sibling(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        state = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            first_ptr = self._allocate_graph_temporary(state, 1)
            g.end_capture_to_conditional_node()

            false_pred = torch.logical_not(pred)
            g.begin_capture_to_if_node(false_pred)
            second_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()
            g.capture_end()

        self.assertEqual(first_ptr, second_ptr)
        self._replay_conditional_graph(g, pred, state, True, 1)
        self._replay_conditional_graph(g, pred, state, False, 2)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_reuse_across_nested_bodies(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        state = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            outer_prefix_ptr = self._allocate_graph_temporary(state, 1)
            g.begin_capture_to_if_node(pred)
            inner_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()
            outer_suffix_ptr = self._allocate_graph_temporary(state, 4)
            g.end_capture_to_conditional_node()
            parent_suffix_ptr = self._allocate_graph_temporary(state, 8)
            g.capture_end()

        self.assertEqual(
            len(
                {
                    outer_prefix_ptr,
                    inner_ptr,
                    outer_suffix_ptr,
                    parent_suffix_ptr,
                }
            ),
            1,
        )
        self._replay_conditional_graph(g, pred, state, True, 15)
        self._replay_conditional_graph(g, pred, state, False, 8)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_does_not_reuse_live_body_allocation(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        state = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            child = torch.empty(LARGE_BUFFER // 4, device="cuda")
            child.fill_(2)
            child.record_stream(torch.cuda.current_stream())
            state.add_(child[0])
            child_ptr = child.data_ptr()
            g.end_capture_to_conditional_node()

            suffix_ptr = self._allocate_graph_temporary(state, 4)
            g.capture_end()

        self.assertNotEqual(child_ptr, suffix_ptr)
        self._replay_conditional_graph(g, pred, state, True, 6)
        self._replay_conditional_graph(g, pred, state, False, 4)
        self.assertEqual(child[0].item(), 2)
        del child

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_uses_parent_dependency_reuse_stream(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        root_state = torch.zeros((), device="cuda")
        child_state = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        root_stream = torch.cuda.Stream()
        dependency_stream = torch.cuda.Stream()

        with torch.cuda.stream(root_stream):
            g.capture_begin()
            dependency_stream.wait_stream(root_stream)
            root_ptr = self._allocate_graph_temporary(root_state, 1)
            with torch.cuda.stream(dependency_stream):
                g.begin_capture_to_if_node(pred)
                child_ptr = self._allocate_graph_temporary(child_state, 2)
                g.end_capture_to_conditional_node()
            root_stream.wait_stream(dependency_stream)
            g.capture_end()

        self.assertNotEqual(root_ptr, child_ptr)
        for pred_value, expected_child in ((True, 2), (False, 0)):
            child_state.zero_()
            self._replay_conditional_graph(g, pred, root_state, pred_value, 1)
            self.assertEqual(child_state.item(), expected_child)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_keeps_auxiliary_reuse_stream_separate(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        primary_state = torch.zeros((), device="cuda")
        auxiliary_state = torch.zeros((), device="cuda")
        g = torch.cuda.CUDAGraph()
        root_stream = torch.cuda.Stream()
        auxiliary_stream = torch.cuda.Stream()

        with torch.cuda.stream(root_stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            child_stream = torch.cuda.current_stream()
            primary_ptr = self._allocate_graph_temporary(primary_state, 1)
            auxiliary_stream.wait_stream(child_stream)
            with torch.cuda.stream(auxiliary_stream):
                temporary = torch.empty(LARGE_BUFFER // 4, device="cuda")
                temporary.fill_(2)
                auxiliary_state.add_(temporary[0])
                auxiliary_ptr = temporary.data_ptr()
            child_stream.wait_stream(auxiliary_stream)
            primary_state.add_(temporary[0])
            temporary.record_stream(child_stream)
            del temporary
            # The auxiliary stream has not waited for the primary's use.
            with torch.cuda.stream(auxiliary_stream):
                next_auxiliary_ptr = self._allocate_graph_temporary(auxiliary_state, 4)
            child_stream.wait_stream(auxiliary_stream)
            g.end_capture_to_conditional_node()
            g.capture_end()

        self.assertNotEqual(primary_ptr, auxiliary_ptr)
        self.assertNotEqual(auxiliary_ptr, next_auxiliary_ptr)
        primary_state.zero_()
        auxiliary_state.zero_()
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(primary_state.item(), 3)
        self.assertEqual(auxiliary_state.item(), 6)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_allows_nested_body_free_in_ancestor(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        inner_pred = torch.ones((), device="cuda", dtype=torch.bool)
        state = torch.zeros(64, device="cuda")
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()

        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            g.capture_begin(pool=pool)
            g.begin_capture_to_if_node(pred)
            g.begin_capture_to_if_node(inner_pred)
            freed_in_parent = torch.ones(64, device="cuda")
            freed_in_root = torch.ones(64, device="cuda")
            state.add_(freed_in_parent)
            state.add_(freed_in_root)
            g.end_capture_to_conditional_node()
            # Both immediate and more distant ancestors may free child storage.
            self.assertEqual(live_blocks(pool), 2)
            del freed_in_parent
            self.assertEqual(live_blocks(pool), 1)
            g.end_capture_to_conditional_node()
            del freed_in_root
            self.assertEqual(live_blocks(pool), 0)
            output = state + 1
            g.capture_end()

        # Only state escapes the body; it is initialized even if the body is skipped.
        for outer, inner in product((False, True), repeat=2):
            pred.fill_(outer)
            inner_pred.fill_(inner)
            state.zero_()
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(
                output, torch.full_like(output, 3 if outer and inner else 1)
            )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_rejects_parent_free_in_body(self):
        torch.cuda.empty_cache()
        pred = torch.zeros((), device="cuda", dtype=torch.bool)
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            g.capture_begin(pool=pool)
            parent = torch.empty(1024 * 1024, device="cuda")
            g.begin_capture_to_if_node(pred)
            self.assertEqual(live_blocks(pool), 1)
            del parent
            self.assertEqual(live_blocks(pool), 0)
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.end_capture_to_conditional_node()
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.capture_end()
            with self.assertRaisesRegex(
                RuntimeError, r"capture_end\(\) must have been called"
            ):
                g.instantiate()
        g.reset()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.assertEqual(live_blocks(pool), 0)

        # A new capture on the same stream must also succeed after cleanup.
        recovery = torch.cuda.CUDAGraph()
        with torch.cuda.graph(recovery, stream=stream):
            recovered = torch.ones(1, device="cuda") + 1
        recovery.replay()
        torch.cuda.synchronize()
        self.assertEqual(recovered, torch.full_like(recovered, 2))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_cuda_graph_conditional_tracks_auxiliary_stream_allocations(self):
        torch.cuda.empty_cache()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()
        auxiliary_stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            g.capture_begin(pool=pool)
            g.begin_capture_to_if_node(pred)
            child_stream = torch.cuda.current_stream()
            auxiliary_stream.wait_stream(child_stream)
            with torch.cuda.stream(auxiliary_stream):
                parent_value = torch.ones(64, device="cuda")
                sibling_value = torch.ones(64, device="cuda")
            child_stream.wait_stream(auxiliary_stream)
            g.end_capture_to_conditional_node()

            output = parent_value + 1
            self.assertEqual(live_blocks(pool), 3)
            del parent_value
            self.assertEqual(live_blocks(pool), 2)
            g.begin_capture_to_if_node(pred)
            del sibling_value
            self.assertEqual(live_blocks(pool), 1)
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.end_capture_to_conditional_node()
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.capture_end()
        del output
        self.assertEqual(live_blocks(pool), 0)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    @parametrize("allocation_capture_ended", [False, True])
    def test_graph_allocator_free_in_unrelated_capture(self, allocation_capture_ended):
        torch.cuda.empty_cache()
        allocation_graph = torch.cuda.CUDAGraph()
        free_graph = torch.cuda.CUDAGraph()
        allocation_stream = torch.cuda.Stream()
        free_stream = torch.cuda.Stream()

        # Warm per-stream HIP BLAS handles before the captures overlap.
        if TEST_WITH_ROCM:
            for stream in (allocation_stream, free_stream):
                with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
                    torch.ones(1, device="cuda")

        torch.cuda.synchronize()
        with torch.cuda.stream(allocation_stream):
            allocation_graph.capture_begin(capture_error_mode="relaxed")
            temporary = torch.ones(64, device="cuda")
            allocation_output = temporary + 1
            if allocation_capture_ended:
                allocation_graph.capture_end()

        with torch.cuda.stream(free_stream):
            free_graph.capture_begin(capture_error_mode="relaxed")
            # Free in a different root, either while the allocation's capture
            # is still active or after its tracking metadata has been removed.
            del temporary
            free_output = torch.full((64,), 3, device="cuda")
            free_graph.capture_end()

        if not allocation_capture_ended:
            with torch.cuda.stream(allocation_stream):
                allocation_graph.capture_end()

        allocation_graph.replay()
        free_graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(allocation_output, torch.full_like(allocation_output, 2))
        self.assertEqual(free_output, torch.full_like(free_output, 3))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_graph_allocator_explicit_stream_preserves_deferred_free(self):
        torch.cuda.empty_cache()
        capture_stream = torch.cuda.Stream()
        auxiliary_stream = torch.cuda.Stream()
        allocation_stream = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()

        # Warm the unrelated stream's cache to avoid cudaMalloc during capture.
        raw_ptr = torch.cuda.caching_allocator_alloc(256, stream=allocation_stream)
        torch.cuda.caching_allocator_delete(raw_ptr)

        with torch.cuda.stream(capture_stream):
            g.capture_begin()
            temporary = torch.ones(64, device="cuda")
            temporary_ptr = temporary.data_ptr()
            auxiliary_stream.wait_stream(capture_stream)
            with torch.cuda.stream(auxiliary_stream):
                output = temporary + 1
            temporary.record_stream(auxiliary_stream)
            del temporary

            # This request must not drain frees from the ongoing capture.
            raw_ptr = torch.cuda.caching_allocator_alloc(256, stream=allocation_stream)
            self.addCleanup(torch.cuda.caching_allocator_delete, raw_ptr)
            replacement = torch.full((64,), 3, device="cuda")
            capture_stream.wait_stream(auxiliary_stream)
            g.capture_end()

        self.assertNotEqual(temporary_ptr, replacement.data_ptr())
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(output, torch.full_like(output, 2))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @skipIfRocmVersionLessThan((7, 14))
    @unittest.skipUnless(
        TEST_CUDA_NATIVE_ALLOCATOR, "requires the native CUDA caching allocator"
    )
    @serialTest()
    def test_graph_allocator_free_after_auxiliary_capture_invalidation(self):
        torch.cuda.empty_cache()
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream()
        auxiliary_stream = torch.cuda.Stream()

        torch.cuda.synchronize()
        with torch.cuda.stream(capture_stream):
            g.capture_begin(pool=pool)
            root = torch.ones((), device="cuda")
            auxiliary_stream.wait_stream(capture_stream)
            with torch.cuda.stream(auxiliary_stream):
                temporary = root + 1
                self.assertEqual(live_blocks(pool), 2)
                with self.assertRaises(RuntimeError):
                    temporary.item()
                # Destruction on an invalidated captured stream must not throw.
                del temporary
                self.assertEqual(live_blocks(pool), 1)
            # Older HIP may invalidate only the auxiliary stream, not the origin.
            with self.assertRaises(RuntimeError):
                capture_stream.synchronize()
            with self.assertRaisesRegex(RuntimeError, "previous error during capture"):
                g.capture_end()
        del root
        self.assertEqual(live_blocks(pool), 0)
        g.reset()

        # Invalidated capture metadata must not poison the next capture.
        recovery = torch.cuda.CUDAGraph()
        with torch.cuda.graph(recovery, stream=capture_stream):
            recovered = torch.ones(1, device="cuda") + 1
        recovery.replay()
        torch.cuda.synchronize()
        self.assertEqual(recovered, torch.full_like(recovered, 2))

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_cuda_graph_tensor_item_not_allowed(self):
        test_script = """\
import torch
import sys
# Tensor.item() calls a synchronize which is not allowed in a cudagraph
# Valid for CUDA and ROCm
def my_func(a: torch.Tensor, b: torch.Tensor, perm: torch.Tensor):
    idx = perm[0]
    a[0] *= b[idx]  # should raise an error during capture
    return a

a = torch.rand(500, 500, device="cuda")
b = torch.rand(500, 500, device="cuda")
perm = torch.randint(0, 500, (500,), device="cuda")

g = torch.cuda.CUDAGraph()

with torch.cuda.graph(g):
    output = my_func(a, b, perm)
"""
        with self.assertRaisesRegex(
            subprocess.CalledProcessError,
            "calls a synchronize which is not allowed in a cudagraph",
        ):
            r = (
                subprocess.check_output([sys.executable, "-c", test_script])
                .decode("ascii")
                .strip()
            )

    def test_batch_norm_gather_stats(self):
        input = torch.randn(1, 3, 3, 3, device="cuda")
        mean, invstd = torch.batch_norm_gather_stats(
            input,
            mean=torch.ones(2, 3, device="cuda"),
            invstd=torch.ones(2, 3, device="cuda"),
            running_mean=None,
            running_var=None,
            momentum=0.1,
            eps=1e-5,
            count=2,
        )
        self.assertEqual(mean, torch.ones(3, device="cuda"))
        self.assertEqual(invstd, torch.ones(3, device="cuda"))

    def test_matmul_memory_use(self):
        def get_max_used():
            torch.cuda.synchronize()
            val = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            return val

        a = torch.rand(1, 32, 32, device="cuda")
        b = torch.rand(24, 32, 1, device="cuda")

        get_max_used()

        torch.matmul(a, b)

        matmul_mem = get_max_used()

        a = a.expand(24, 32, 32)
        torch.matmul(a, b)

        matmul_expand_mem = get_max_used()

        torch.bmm(a, b)

        bmm_mem = get_max_used()

        self.assertEqual(matmul_expand_mem, matmul_mem)
        self.assertEqual(bmm_mem, matmul_mem)

    @unittest.skipIf(not TEST_WITH_ROCM, "ROCm-only test")
    def test_rocm_backward_pass_guard(self):
        # The test exercises a ROCm-specific feature.

        class MyFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, tensor, constant):
                self.assertFalse(torch._C._rocm_is_backward_pass())
                ctx.constant = constant
                return tensor * constant

            @staticmethod
            def backward(ctx, grad_output):
                self.assertTrue(torch._C._rocm_is_backward_pass())
                return grad_output * ctx.constant, None

        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = torch.nn.Parameter(torch.randn(()))

            def forward(self, x):
                return MyFunction.apply(x, self.a)

        model = MyModule()
        criterion = torch.nn.MSELoss(reduction="sum")
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)

        x = torch.randn(5, 5)
        result = model(x)
        loss = criterion(result, x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def test_matmul_device_mismatch(self):
        cpu = torch.rand((10, 10))
        cuda = cpu.cuda()
        with self.assertRaisesRegex(
            RuntimeError, "Expected all tensors to be on the same device"
        ):
            cpu @ cuda
        with self.assertRaisesRegex(
            RuntimeError, "Expected all tensors to be on the same device"
        ):
            cuda @ cpu

        for s, m1, m2 in product((cpu, cuda), repeat=3):
            if s.device == m1.device == m2.device:
                torch.addmm(s, m1, m2)
            else:
                with self.assertRaisesRegex(
                    RuntimeError, "Expected all tensors to be on the same device"
                ):
                    torch.addmm(s, m1, m2)

    @unittest.skipIf(TEST_MULTIGPU, "Testing on one GPU is sufficient")
    def test_lazy_init(self):
        """Validate that no CUDA calls are made during `import torch` call"""

        def check_output(script: str) -> str:
            return (
                subprocess.check_output([sys.executable, "-c", script])
                .decode("ascii")
                .strip()
            )

        VISIBLE_DEVICES = (
            "HIP_VISIBLE_DEVICES" if TEST_WITH_ROCM else "CUDA_VISIBLE_DEVICES"
        )
        test_script = f"import os; import torch;os.environ['{VISIBLE_DEVICES}']='1024';torch.get_device_module().device_count();print(torch.cuda.device_count())"
        rc = check_output(test_script)
        self.assertEqual(rc, "0")
        if TEST_WITH_ROCM and not IS_WINDOWS:
            # hipGetDeviceCount initializes the runtime, so it cannot report
            # hipErrorNotInitialized. hsa_system_get_info returns
            # HSA_STATUS_ERROR_NOT_INITIALIZED (0x100B) until hsa_init.
            # RTLD_NOLOAD uses the libhsa-runtime64 torch already loaded. A
            # second copy would stay uninitialized and the check would pass
            # even if import had called hsa_init.
            hsa_call = (
                "lib=ctypes.CDLL('libhsa-runtime64.so.1', mode=os.RTLD_NOLOAD);"
                "lib.hsa_system_get_info.argtypes=[ctypes.c_int, ctypes.c_void_p];"
                "lib.hsa_system_get_info.restype=ctypes.c_uint32;"
                "x=ctypes.c_uint32(0);"
                "print('HSA status after import:', hex(lib.hsa_system_get_info(0, ctypes.byref(x))));"
                "torch.cuda.init();"
                "print('HSA status after init:', hex(lib.hsa_system_get_info(0, ctypes.byref(x))))"
            )
            rc = check_output(f"import torch; import ctypes; import os;{hsa_call}")
            # Not initialized after import, initialized after torch.cuda.init().
            self.assertEqual(
                rc, "HSA status after import: 0x100b\nHSA status after init: 0x0"
            )
        elif not TEST_WITH_ROCM:
            # Check that `cuInit` was not called during the import
            # By using ctypes and calling cuDeviceCountGet() and expect CUDA_ERROR_NOT_INITIALIZED == 3
            # See https://github.com/pytorch/pytorch/issues/116276 for more details
            libcuda_name = "libcuda.so.1" if not IS_WINDOWS else "nvcuda.dll"
            cuda_driver_api_call = (
                f"ctypes.CDLL('{libcuda_name}').cuDeviceGetCount(ctypes.byref(x))"
            )
            rc = check_output(
                f"import torch; import ctypes;x=ctypes.c_int(-1);print({cuda_driver_api_call})"
            )
            self.assertEqual(rc, "3")

    @unittest.skipIf(not TEST_WITH_ROCM, "not relevant for CUDA testing")
    @skipIfRocmVersionInRange([7, 14], [10, 2], "rocprofiler-sdk visibility conflict")
    def test_hip_device_count(self):
        """Validate device_count works with both CUDA/HIP visible devices"""
        test_script = """\
import torch
import os
print(f"{torch.cuda.device_count()}")
"""
        custom_envs = [
            {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": None},
            {"CUDA_VISIBLE_DEVICES": None, "HIP_VISIBLE_DEVICES": "0"},
            {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "HIP_VISIBLE_DEVICES": "0"},
            {"ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": None},
        ]

        if torch.cuda.device_count() >= 2:
            custom_envs.extend(
                [
                    {"ROCR_VISIBLE_DEVICES": "1,2,3", "HIP_VISIBLE_DEVICES": "0"},
                ]
            )

        for env_config in custom_envs:
            env = os.environ.copy()
            for key, value in env_config.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            r = (
                subprocess.check_output([sys.executable, "-c", test_script], env=env)
                .decode("ascii")
                .strip()
            )
            self.assertEqual("1", r)

    @unittest.skipIf(not TEST_MULTIGPU, "requires multiple devices")
    def test_device_count_not_cached_pre_init(self):
        visible_devices = (
            "HIP_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"
        )
        test_script = f"""\
import torch
import os
r1 = torch.cuda.device_count()
os.environ['{visible_devices}'] = '0'
r2 = torch.cuda.device_count()
torch.empty(10, device='cuda')
print(f"{{r1}}, {{r2}}")
"""

        r = (
            subprocess.check_output([sys.executable, "-c", test_script])
            .decode("ascii")
            .strip()
        )

        x = torch.cuda.device_count()
        self.assertEqual(f"{x}, 1", r)

    @unittest.skipUnless("CI" in os.environ, "Only run on CI")
    @unittest.skipIf(
        _get_torch_cuda_version() >= (13, 1),
        "This test does not fail on CUDA 13.1 or newer",
    )
    @unittest.skipIf(
        TEST_WITH_ROCM and torch.cuda.gds.is_available(),
        "hipFile uses a POSIX compat fallback on ROCm, so GdsFile does not fail here",
    )
    def test_gds_fails_in_ci(self):
        if torch.cuda.gds.is_available():
            error_msg = "cuFileHandleRegister failed"
        else:
            error_msg = "is not supported on this platform"
        with TemporaryFileName() as f:
            with self.assertRaisesRegex(RuntimeError, error_msg):
                torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)

    @unittest.skipIf(
        IS_WINDOWS, "test relies on fork; Windows multiprocessing uses spawn"
    )
    def test_is_pinned_no_context(self):
        test_script = """\
import torch
import multiprocessing


def fork_and_check_is_pinned():
    # Explicitly use the fork context: this test relies on fork semantics
    # (a forked child inherits the parent's CUDA context state), and Python
    # 3.14 changed the default start method on non-macOS POSIX to forkserver,
    # which would try to pickle the local `worker` function below and fail.
    mp_ctx = multiprocessing.get_context("fork")
    # Create a pipe to communicate between parent and child processes
    parent_conn, child_conn = mp_ctx.Pipe()

    def worker(conn):
        try:
            x = torch.randn(10)
            x.is_pinned()
            dev = torch.accelerator.current_accelerator()
            x = torch.ones(10, device=dev)[0].item()
            conn.send(x)
        except Exception as e:
            conn.send(str(e))
        finally:
            conn.close()
    # Fork a new process
    p = mp_ctx.Process(target=worker, args=(child_conn,))
    p.start()
    # Receive the result from the child process
    result = parent_conn.recv()
    parent_conn.close()
    # Wait for the child process to finish
    p.join()
    if isinstance(result, str) and result.startswith("Error"):
        raise RuntimeError(result)
    return result

x = torch.randn(10)
# check that is_pinned won't poison future fork
x.is_pinned()
ret = fork_and_check_is_pinned()
print(ret)

"""
        r = (
            subprocess.check_output([sys.executable, "-c", test_script])
            .decode("ascii")
            .strip()
        )
        self.assertEqual(r, "1.0")

    @unittest.skipIf(not TEST_MULTIGPU, "requires multiple devices")
    def test_primary_context_devices(self):
        # _primary_context_devices() reports every device holding a primary
        # context, without itself creating one; the caller excludes the device it
        # owns. Run in a subprocess for a clean CUDA state.
        test_script = """\
import torch

# Read-only query reports nothing before any context exists.
assert torch.cuda._primary_context_devices() == [], "expected a clean start"

# A primary context on device 0 is visible; a rank owning device 1 treats it as
# stray, while a rank owning device 0 does not.
torch.zeros(1, device="cuda:0")
ctxs = torch.cuda._primary_context_devices()
assert ctxs == [0], ctxs
assert [d for d in ctxs if d != 1] == [0], ctxs
assert [d for d in ctxs if d != 0] == [], ctxs
print("OK")
"""
        r = (
            subprocess.check_output([sys.executable, "-c", test_script])
            .decode("ascii")
            .strip()
        )
        self.assertEqual(r, "OK")

    @unittest.skipIf(not TEST_MULTIGPU, "requires multiple devices")
    def test_set_device_stray_context_check(self):
        # TORCH_CUDA_CHECK_STRAY_CONTEXT=error makes set_device raise when a
        # primary context already exists on another device (created before the
        # process pinned its own).
        raise_script = """\
import os
os.environ["TORCH_CUDA_CHECK_STRAY_CONTEXT"] = "error"
import torch
torch.zeros(1, device="cuda:0")
try:
    torch.cuda.set_device(1)
    print("NO_RAISE")
except RuntimeError:
    print("RAISED")
"""
        r = (
            subprocess.check_output([sys.executable, "-c", raise_script])
            .decode("ascii")
            .strip()
        )
        self.assertEqual(r, "RAISED")

        # No stray context -> set_device does not raise even in error mode.
        clean_script = """\
import os
os.environ["TORCH_CUDA_CHECK_STRAY_CONTEXT"] = "error"
import torch
torch.cuda.set_device(1)
print("OK")
"""
        r = (
            subprocess.check_output([sys.executable, "-c", clean_script])
            .decode("ascii")
            .strip()
        )
        self.assertEqual(r, "OK")


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@unittest.skipIf(TEST_WITH_ROCM, "expandable segment bases are CUDA-only")
@unittest.skipIf(TEST_CUDAMALLOCASYNC, "not using the native caching allocator")
class TestExpandableSegmentBase(TestCase):
    """Each snapshot entry reports the base of the reservation it lives in, which
    is what a later process asks for to get the same addresses back.
    See Note [Expandable Segment Reserved Address].
    """

    def test_runs_in_one_segment_share_a_base(self):
        # Freeing the middle allocation leaves a hole, so one reservation is
        # reported as several runs -- all of them naming the same base.
        script = """
import json, torch
# The large pool maps with 20 MiB granularity, so freeing the middle 40 MiB
# allocation really unmaps and leaves a hole.
keep = [torch.empty(40 << 20, dtype=torch.uint8, device="cuda") for _ in range(3)]
del keep[1]
torch.cuda.empty_cache()
torch.cuda.synchronize()
print(json.dumps([
    {k: s[k] for k in ("address", "expandable_segment_base")}
    for s in torch.cuda.memory_snapshot()
    if s["is_expandable"] and s["segment_type"] == "large"
]))
"""
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        out = subprocess.check_output([sys.executable, "-c", script], env=env)
        runs = json.loads(out.decode().strip().splitlines()[-1])
        self.assertGreater(len(runs), 1)
        bases = {r["expandable_segment_base"] for r in runs}
        self.assertEqual(len(bases), 1)
        self.assertEqual(min(r["address"] for r in runs), bases.pop())


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@unittest.skipIf(TEST_WITH_ROCM, "restoring at a fixed address is CUDA-only")
@unittest.skipIf(TEST_CUDAMALLOCASYNC, "not using the native caching allocator")
class TestExpandableSegmentRestore(TestCase):
    """A segment's virtual address, and the tensors inside it, can be brought
    back in a fresh process. See Note [Expandable Segment Reserved Address].
    """

    # The large pool maps with 20 MiB granularity, so freeing the middle of
    # three 20 MiB tensors unmaps it, and the large segment comes back as two
    # runs around a hole. The default pool is used because empty_cache does not
    # release blocks of a live MemPool.
    _SAVE = """
import json, torch
a, hole, c = (torch.empty(5 << 20, dtype=torch.float32, device="cuda") for _ in range(3))
b = torch.empty(1 << 18, dtype=torch.float32, device="cuda")
del hole
torch.cuda.empty_cache()
torch.cuda.synchronize()
print(json.dumps({
    "segments": torch.cuda.memory_snapshot(include_traces=False),
    "tensors": [
        {"addr": t.data_ptr(), "nbytes": t.numel() * t.element_size(), "numel": t.numel()}
        for t in (a, c, b)
    ],
}))
"""

    # Restores the segments, then places tensors back at their recorded
    # addresses and round-trips a pattern through them.
    _RESTORE = """
import json, sys, torch
spec = json.load(open(sys.argv[1]))
pool = torch.cuda.MemPool()
torch.cuda.memory._restore_expandable_segments(spec["segments"], pool.id)
result = []
with torch.cuda.use_mem_pool(pool):
    for i, t in enumerate(spec["tensors"]):
        x = torch.empty(0, dtype=torch.float32, device="cuda")
        x.untyped_storage()._resize_with_addr_(t["nbytes"], t["addr"])
        x.resize_(t["numel"])
        x.fill_(i + 1)
        result.append({"addr": x.data_ptr(), "sum": x.sum().item(), "numel": x.numel()})
torch.cuda.synchronize()
print(json.dumps({
    "tensors": result,
    "segments": torch.cuda.memory_snapshot(mempool_id=pool.id, include_traces=False),
}))
"""

    def _run(self, script, *args, conf="expandable_segments:True"):
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = conf
        out = subprocess.check_output([sys.executable, "-c", script, *args], env=env)
        return json.loads(out.decode().strip().splitlines()[-1])

    def test_tensors_come_back_at_their_original_addresses(self):
        saved = self._run(self._SAVE)
        large = [s for s in saved["segments"] if s["segment_type"] == "large"]
        self.assertEqual(len(large), 2)
        self.assertEqual(len({s["expandable_segment_base"] for s in large}), 1)
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(saved, f)
            f.flush()
            restored = self._run(self._RESTORE, f.name)["tensors"]

        self.assertEqual(len(restored), len(saved["tensors"]))
        for i, (want, got) in enumerate(zip(saved["tensors"], restored)):
            self.assertEqual(got["addr"], want["addr"])
            self.assertEqual(got["numel"], want["numel"])
            # the memory is usable, not just addressable
            self.assertEqual(got["sum"], (i + 1) * want["numel"])

    def test_restore_fails_loudly_when_the_address_is_taken(self):
        # cuMemAddressReserve reports success while placing the reservation
        # somewhere else, so restoring onto an address this process already holds
        # has to raise rather than hand back the wrong memory -- and free the
        # stray reservation, which a restore at that address then gets.
        script = """
import json, re, torch
t = torch.empty(1 << 22, device="cuda")
torch.cuda.synchronize()
seg = dict(next(s for s in torch.cuda.memory_snapshot() if s["is_expandable"]))
pool = torch.cuda.MemPool()
try:
    torch.cuda.memory._restore_expandable_segments([seg], pool.id)
    print(json.dumps(["no error"]))
except RuntimeError as e:
    placed = int(re.search(r"placed the reservation at (\\d+)", str(e)).group(1))
    delta = placed - seg["expandable_segment_base"]
    moved = {**seg, "address": seg["address"] + delta, "expandable_segment_base": placed}
    torch.cuda.memory._restore_expandable_segments([moved], pool.id)
    print(json.dumps([str(e), "restored at the stray address"]))
"""
        out = self._run(script)
        self.assertIn("could not reserve", out[0])
        self.assertEqual(out[1:], ["restored at the stray address"])

    def test_restore_retries_after_running_out_of_memory(self):
        # A restore that cannot map its first range must give the address back,
        # so the same restore succeeds once the allocation can be made.
        script = """
import json, sys, torch
from torch.utils.cpp_extension import load_inline

# Inject the driver's OOM result in this subprocess, after restore reserves VA.
# This also avoids exhausting system RAM on devices that share it with the CPU.
fault = load_inline(
    name="expandable_segment_restore_oom",
    cpp_sources=r'''
#include <c10/cuda/driver_api.h>
#include <c10/util/ScopeExit.h>
#include <pybind11/pybind11.h>
#include <utility>

namespace {
decltype(c10::cuda::DriverAPI::cuMemCreate_) real_create = nullptr;
thread_local bool fail_next_create = false;

CUresult CUDAAPI create_with_oom(
    CUmemGenericAllocationHandle* handle,
    size_t size,
    const CUmemAllocationProp* prop,
    unsigned long long flags) {
  if (std::exchange(fail_next_create, false)) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  return real_create(handle, size, prop, flags);
}

void run_with_create_oom(const pybind11::function& restore) {
  auto& create = c10::cuda::DriverAPI::get()->cuMemCreate_;
  real_create = create;
  auto reset = c10::make_scope_exit([&] {
    create = real_create;
    fail_next_create = false;
  });
  fail_next_create = true;
  create = create_with_oom;
  restore();
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_with_create_oom", &run_with_create_oom);
}
''',
    no_implicit_headers=True,
    with_cuda=True,
)
spec = json.load(open(sys.argv[1]))
# Run the fabric-handle probe before injecting a failure, then free the address.
torch.empty(1, device="cuda")
torch.cuda.empty_cache()
pool = torch.cuda.MemPool()

def restore():
    torch.cuda.memory._restore_expandable_segments(spec["segments"], pool.id)

try:
    fault.run_with_create_oom(restore)
except torch.OutOfMemoryError as exc:
    first = str(exc)
else:
    raise AssertionError("restore did not report the injected allocation failure")
restore()
print(json.dumps([first, torch.cuda.memory_snapshot(include_traces=False)]))
"""
        saved = self._run(self._SAVE)
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(saved, f)
            f.flush()
            first, restored = self._run(script, f.name)
        self.assertIn("of a restored expandable segment", first)

        def runs(segments):
            return sorted((s["address"], s["total_size"]) for s in segments)

        self.assertEqual(runs(restored), runs(saved["segments"]))

    def test_restores_the_saved_reservation_settings(self):
        # Reserve settings can shrink a reservation below 1 1/8 of device memory,
        # and large_segment_size_mb changes the segment size it maps in. Restoring
        # under default settings must recreate both as saved.
        conf = "expandable_segments:True,expandable_segments_reserve:0.05,large_segment_size_mb:40"
        saved = self._run(self._SAVE, conf=conf)
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(saved, f)
            f.flush()
            restored = self._run(self._RESTORE, f.name)["segments"]

        def reservations(segments):
            return {
                (
                    s["expandable_segment_base"],
                    s["expandable_reservation_size"],
                    s["expandable_segment_size"],
                    s["expandable_segment_handle_type"],
                )
                for s in segments
            }

        full = torch.cuda.get_device_properties(0).total_memory * 9 // 8
        for s in saved["segments"]:
            self.assertLess(s["expandable_reservation_size"], full)
            # the small pool always maps 2 MB segments
            small = s["segment_type"] == "small"
            want = (2 if small else 40) * 1024 * 1024
            self.assertEqual(s["expandable_segment_size"], want)
        self.assertEqual(reservations(restored), reservations(saved["segments"]))

    def test_restore_requires_the_saved_handle_type(self):
        # Memory saved shareable must come back shareable, or a peer importing it
        # later fails far from the cause.
        saved = self._run(self._SAVE)
        if not any(s["expandable_segment_handle_type"] for s in saved["segments"]):
            self.skipTest("expandable segment IPC handles are off in this build")
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC"] = "0"
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(saved, f)
            f.flush()
            proc = subprocess.run(
                [sys.executable, "-c", self._RESTORE, f.name],
                env=env,
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("saved with shareable handles", proc.stderr)

    def test_restore_rejects_malformed_input(self):
        # Runs sharing a base must agree on the reservation's layout, and a
        # reservation with nothing mapped is refused since nothing would free it.
        script = """
import json, torch
G = 20 << 20
seg = {
    "is_expandable": True, "segment_type": "large", "address": 1 << 40, "total_size": G,
    "expandable_segment_base": 1 << 40, "expandable_reservation_size": 64 * G,
    "expandable_segment_size": G, "expandable_segment_handle_type": 0,
}
other = {**seg, "address": seg["address"] + 2 * G, "expandable_reservation_size": 32 * G}
pool = torch.cuda.MemPool()
errors = []
for call in (
    lambda: torch.cuda.memory._restore_expandable_segments([seg, other], pool.id),
    lambda: torch._C._cuda_restoreExpandableSegment(0, pool.id, False, 1 << 40, 64 * G, G, 0, []),
):
    try:
        call()
        errors.append("no error")
    except (ValueError, RuntimeError) as e:
        errors.append(str(e))
print(json.dumps(errors))
"""
        out = self._run(script)
        self.assertIn("disagree on its layout", out[0])
        self.assertIn("at least one mapped range", out[1])


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@unittest.skipIf(
    TEST_WITH_ROCM and EXPANDABLE_SEGMENTS,
    "expandable_segments mode is not supported on ROCm",
)
class TestResizeStorageWithAddr(TestCase):
    _do_cuda_memory_leak_check = True
    _do_cuda_non_default_stream = True

    def _find_pool_block(self, pool, addr):
        for segment in pool.snapshot(include_traces=False):
            for idx, block in enumerate(segment["blocks"]):
                if block["address"] == addr:
                    return segment["blocks"], idx
        self.fail(f"Could not find block at address {addr}")

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_addr_exact_allocation(self):
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            other = torch.empty(294, dtype=torch.uint8, device="cuda")
            t = torch.empty(4096, dtype=torch.uint8, device="cuda")

        original_ptr = t.untyped_storage().data_ptr()
        original_size = t.untyped_storage().nbytes()
        t.untyped_storage().resize_(0)
        other.untyped_storage().resize_(0)

        # `resize_(0)` does not record mempool information. We still need `use_mem_pool`
        # when resizing it back.
        with torch.cuda.use_mem_pool(pool):
            t.untyped_storage()._resize_with_addr_(original_size, original_ptr)
            other = torch.empty(294, dtype=torch.uint8, device="cuda")

        self.assertEqual(t.untyped_storage().nbytes(), original_size)
        self.assertEqual(t.untyped_storage().data_ptr(), original_ptr)
        self.assertNotEqual(other.untyped_storage().data_ptr(), original_ptr)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_addr_metadata_tag(self):
        # mallocWithAddress tags its trace entries via internal_metadata,
        # leaving the user-set metadata (possibly JSON) verbatim
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            other = torch.empty(294, dtype=torch.uint8, device="cuda")
            t = torch.empty(4096, dtype=torch.uint8, device="cuda")
        original_ptr = t.untyped_storage().data_ptr()
        original_size = t.untyped_storage().nbytes()
        t.untyped_storage().resize_(0)
        other.untyped_storage().resize_(0)
        try:
            torch.cuda.memory._record_memory_history(context=None)
            torch.cuda.memory._set_memory_metadata({"phase": "resize"})
            with torch.cuda.use_mem_pool(pool):
                t.untyped_storage()._resize_with_addr_(original_size, original_ptr)
            device = torch.cuda.current_device()
            trace = torch.cuda.memory._snapshot()["device_traces"][device]
            tag = "mallocWithAddress"
            tagged = [e for e in trace if e.get("internal_metadata") == tag]
            self.assertTrue(tagged)
            for e in tagged:
                self.assertEqual(json.loads(e["user_metadata"]), {"phase": "resize"})
            for e in trace:
                self.assertNotIn("mallocWithAddress", e["user_metadata"])
        finally:
            torch.cuda.memory._set_memory_metadata("")
            torch.cuda.memory._record_memory_history(None)

    def test_resize_storage_negative_size_raises(self):
        # A negative requested storage size must be rejected, not silently
        # wrapped to a huge size_t (c10::overflows strict_unsigned path).
        t = torch.empty(8, dtype=torch.uint8, device="cuda")
        with self.assertRaisesRegex(RuntimeError, "cannot be represented as a size_t"):
            t.untyped_storage().resize_(-1)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_addr_occupied_address_errors(self):
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            occupied = torch.empty(4096, dtype=torch.uint8, device="cuda")
            t = torch.empty(2048, dtype=torch.uint8, device="cuda")

        occupied_ptr = occupied.untyped_storage().data_ptr()
        occupied_size = occupied.untyped_storage().nbytes()
        t.untyped_storage().resize_(0)

        with self.assertRaisesRegex(RuntimeError, "exact address"):
            with torch.cuda.use_mem_pool(pool):
                t.untyped_storage()._resize_with_addr_(occupied_size, occupied_ptr)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_addr_middle_of_block(self):
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            prefix = torch.empty(3729, dtype=torch.uint8, device="cuda")
            t = torch.empty(4017, dtype=torch.uint8, device="cuda")
            suffix = torch.empty(2738, dtype=torch.uint8, device="cuda")

        original_ptr = t.untyped_storage().data_ptr()
        original_size = t.untyped_storage().nbytes()
        prefix.untyped_storage().resize_(0)
        t.untyped_storage().resize_(0)
        suffix.untyped_storage().resize_(0)

        with torch.cuda.use_mem_pool(pool):
            t.untyped_storage()._resize_with_addr_(original_size, original_ptr)
            self.assertEqual(t.untyped_storage().data_ptr(), original_ptr)

        # when `original_ptr` is in the middle of an empty block, `_resize_with_addr_`
        # should still allocate a tensor with exactly `original_size` at `original_ptr`.
        # It should also keep prefix and suffix blocks inactive. These assertions
        # check that the block state matches expectations.
        blocks, idx = self._find_pool_block(pool, original_ptr)
        self.assertGreater(idx, 0)
        self.assertLess(idx + 1, len(blocks))
        self.assertEqual(blocks[idx]["state"], "active_allocated")
        self.assertEqual(blocks[idx - 1]["state"], "inactive")
        self.assertEqual(
            blocks[idx - 1]["address"] + blocks[idx - 1]["size"],
            original_ptr,
        )
        self.assertEqual(blocks[idx + 1]["state"], "inactive")
        self.assertEqual(
            blocks[idx]["address"] + blocks[idx]["size"],
            blocks[idx + 1]["address"],
        )

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_addr_misaligned_address_errors(self):
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            t = torch.empty(4096, dtype=torch.uint8, device="cuda")

        original_ptr = t.untyped_storage().data_ptr()
        t.untyped_storage().resize_(0)

        with self.assertRaisesRegex(RuntimeError, "aligned to kMinBlockSize"):
            with torch.cuda.use_mem_pool(pool):
                t.untyped_storage()._resize_with_addr_(2048, original_ptr + 1)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_addr_recovers_viewed_slices(self):
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            base = torch.empty(4096, dtype=torch.uint8, device="cuda")
            view1 = base[512:1024]
            view2 = base[1024:1536]

        storage = base.untyped_storage()
        original_ptr = storage.data_ptr()
        original_size = storage.nbytes()
        storage.resize_(0)

        self.assertEqual(base.untyped_storage().nbytes(), 0)
        self.assertEqual(view1.untyped_storage().nbytes(), 0)
        self.assertEqual(view2.untyped_storage().nbytes(), 0)

        with torch.cuda.use_mem_pool(pool):
            storage._resize_with_addr_(original_size, original_ptr)

        # This test mimics a state offloading pattern where we offload a large
        # tensor and keep many small tensors as slices of the large tensor.
        self.assertEqual(base.untyped_storage().data_ptr(), original_ptr)
        self.assertEqual(view1.untyped_storage().data_ptr(), original_ptr)
        self.assertEqual(view2.untyped_storage().data_ptr(), original_ptr)
        self.assertEqual(base.untyped_storage().nbytes(), original_size)
        self.assertEqual(view1.untyped_storage().nbytes(), original_size)
        self.assertEqual(view2.untyped_storage().nbytes(), original_size)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_addr_requires_zero_sized_source(self):
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            t = torch.empty(4096, dtype=torch.uint8, device="cuda")

        original_ptr = t.untyped_storage().data_ptr()
        original_size = t.untyped_storage().nbytes()

        with self.assertRaisesRegex(RuntimeError, "zero-sized CUDA storage"):
            with torch.cuda.use_mem_pool(pool):
                t.untyped_storage()._resize_with_addr_(original_size, original_ptr)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_size_zero_ignores_addr(self):
        t = torch.empty(4096, dtype=torch.uint8, device="cuda")
        t.untyped_storage()._resize_with_addr_(0, 0)
        self.assertEqual(t.untyped_storage().nbytes(), 0)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_multiple_blocks_in_the_middle(self):
        # Test allocating multiple target tensors in the middle of an empty memory segment
        pool = torch.cuda.MemPool()

        targets = []
        dummys = []
        with torch.cuda.use_mem_pool(pool):
            for _ in range(10):
                dummy = torch.empty(3729, dtype=torch.uint8, device="cuda")
                target = torch.empty(4017, dtype=torch.uint8, device="cuda")
                targets.append(target)
                dummys.append(dummy)

        original_ptrs = [t.untyped_storage().data_ptr() for t in targets]
        original_sizes = [t.untyped_storage().nbytes() for t in targets]

        for t, d in zip(targets, dummys):
            t.untyped_storage().resize_(0)
            d.untyped_storage().resize_(0)

        with torch.cuda.use_mem_pool(pool):
            for i in range(10):
                ptr = original_ptrs[i]
                size = original_sizes[i]
                targets[i].untyped_storage()._resize_with_addr_(size, ptr)

        for i in range(10):
            ptr = original_ptrs[i]
            size = original_sizes[i]
            t = targets[i]
            self.assertEqual(t.untyped_storage().data_ptr(), ptr)
            self.assertEqual(t.untyped_storage().nbytes(), size)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC,
        "CUDAMallocAsync does not support exact-address allocation",
    )
    def test_resize_storage_with_coalesced_small_prefixes(self):
        # Suppose we have allocated many small prefix tensors and a target tensor, where
        # all tensors falls into the small block pool. When resize the target tensor later,
        # we allocate 1 large prefix tensors for all small prefix tensors, then allocate
        # the target tensor, and finally free the large prefix tensor. This large prefix
        # tensor should come from the small block pool, even if its size is beyond the threshold.
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            small_prefixes = []
            for _ in range(800):
                prefix = torch.empty(3729, dtype=torch.uint8, device="cuda")
                small_prefixes.append(prefix)
            t1 = torch.empty(4017, dtype=torch.uint8, device="cuda")
            mid = torch.empty(2738, dtype=torch.uint8, device="cuda")
            t2 = torch.empty(3897, dtype=torch.uint8, device="cuda")
            suffix = torch.empty(9124, dtype=torch.uint8, device="cuda")

        original_ptr1 = t1.untyped_storage().data_ptr()
        original_size1 = t1.untyped_storage().nbytes()
        original_ptr2 = t2.untyped_storage().data_ptr()
        original_size2 = t2.untyped_storage().nbytes()

        for prefix in small_prefixes:
            prefix.untyped_storage().resize_(0)
        mid.untyped_storage().resize_(0)
        suffix.untyped_storage().resize_(0)
        t1.untyped_storage().resize_(0)
        t2.untyped_storage().resize_(0)

        with torch.cuda.use_mem_pool(pool):
            t1.untyped_storage()._resize_with_addr_(original_size1, original_ptr1)
            t2.untyped_storage()._resize_with_addr_(original_size2, original_ptr2)

        self.assertEqual(t1.untyped_storage().data_ptr(), original_ptr1)
        self.assertEqual(t1.untyped_storage().nbytes(), original_size1)
        self.assertEqual(t2.untyped_storage().data_ptr(), original_ptr2)
        self.assertEqual(t2.untyped_storage().nbytes(), original_size2)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCudaAllocator(TestCase):
    def tearDown(self):
        super().tearDown()
        _check_allocator_settings_on_tear_down(self)

    @unittest.skipIf(
        not EXPANDABLE_SEGMENTS,
        "requires expandable_segments mode (run via test_cuda_expandable_segments.py)",
    )
    @unittest.skipIf(not TEST_MULTIGPU, "requires multiple devices")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_SYSTEM_SCOPE_SPIN_WAIT, "requires system-scope PTX loads"
    )
    @skipIfRocm(msg="expandable_segments mode is not supported on ROCm")
    def test_expandable_segments_empty_cache_wrong_device(self):
        flag_cpu = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()
        empty_cache_started = threading.Event()
        empty_cache_done = threading.Event()
        empty_cache_errors = []

        torch.cuda.synchronize(0)
        with torch.cuda.device(1):
            spin_wait_kernel = get_wait_for_cpu_kernel()
            src = torch.ones(48 * 1024 * 1024, dtype=torch.uint8, device="cuda")
            spin_wait_kernel(grid=(1, 1, 1), block=(1, 1, 1), args=[flag_cpu])
            dst = torch.empty_like(src)
            dst.copy_(src)
            del dst

        def empty_cache_from_device_zero():
            try:
                with torch.cuda.device(0):
                    empty_cache_started.set()
                    torch.cuda.empty_cache()
            except Exception as error:
                empty_cache_errors.append(error)
            finally:
                empty_cache_done.set()

        thread = threading.Thread(target=empty_cache_from_device_zero)
        thread.start()
        completed_before_release = None
        try:
            self.assertTrue(empty_cache_started.wait(timeout=10))
            completed_before_release = empty_cache_done.wait(timeout=1)
        finally:
            flag_cpu[0] = 1
            thread.join(timeout=10)

        self.assertFalse(thread.is_alive())
        if empty_cache_errors:
            raise empty_cache_errors[0]
        torch.cuda.synchronize(1)
        self.assertFalse(
            completed_before_release,
            "empty_cache() did not wait for work on the segment's device",
        )
        del src

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_memory_snapshot(self):
        try:
            torch.cuda.memory.empty_cache()
            torch.cuda.memory._record_memory_history("state", stacks="python")
            # make x the second block in a segment
            torch.rand(2 * 311, 411, device="cuda")
            unused = torch.rand(310, 410, device="cuda")
            x = torch.rand(311, 411, device="cuda")

            # create a bunch of tensors that all will tile into the
            # same segment to  exercise the history merging code
            # 512B is the minimum block size,
            # so we allocate all the tensors to this size to make sure
            # they tile evenly
            tensors = [torch.rand(128, device="cuda") for _ in range(1000)]
            while tensors:
                del tensors[randint(0, len(tensors) - 1)]

            # exercise the history trimming code
            torch.rand(128 * 5, device="cuda")

            ss = torch.cuda.memory._snapshot()
            found_it = False
            for seg in ss["segments"]:
                self.assertTrue("frames" in seg)
                for b in seg["blocks"]:
                    if b["requested_size"] == 311 * 411 * 4:
                        self.assertTrue("test_cuda" in b["frames"][0]["filename"])
                        found_it = True
                        self.assertEqual(x.untyped_storage().data_ptr(), b["address"])
            self.assertTrue(found_it)

            # Rendering downloads flamegraph.pl; the collapsed stacks it would
            # render already carry the frames checked here.
            self.assertIn("test_cuda.py", segments(ss, format_flamegraph=lambda s: s))
            del unused
            del x
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            ss = torch.cuda.memory._snapshot()
            self.assertTrue(
                ss["device_traces"][0][-1]["action"]
                in ("segment_free", "segment_unmap")
            )

        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_allocation_traceback(self):
        def this_is_a_funky_allocator():
            return torch.rand(311, 411, device="cuda")

        try:
            torch.cuda.memory.empty_cache()
            torch.cuda.memory._record_memory_history("all", stacks="python")

            x = this_is_a_funky_allocator()
            frames = torch.cuda.memory._allocation_traceback(x.data_ptr())
            self.assertIsInstance(frames, list)
            self.assertGreater(len(frames), 0)
            func_names = [f["name"] for f in frames]
            self.assertIn("this_is_a_funky_allocator", func_names)

            # freed pointer should return None
            ptr = x.data_ptr()
            del x
            torch.cuda.empty_cache()
            self.assertIsNone(torch.cuda.memory._allocation_traceback(ptr))
        finally:
            torch.cuda.memory._record_memory_history(None)

    def test_allocation_traceback_no_recording(self):
        torch.cuda.memory._record_memory_history(None)
        x = torch.rand(64, device="cuda")
        self.assertIsNone(torch.cuda.memory._allocation_traceback(x.data_ptr()))

    @unittest.skipUnless(
        (IS_X86 or IS_ARM64) and IS_LINUX, "linux x86/aarch64 only cpp unwinding"
    )
    def test_direct_traceback(self):
        from torch._C._profiler import gather_traceback, symbolize_tracebacks  # @manual

        c = gather_traceback(True, True, True)
        (r,) = symbolize_tracebacks([c])
        r = str(r)
        self.assertTrue("test_cuda.py" in r)
        self.assertTrue("unwind" in r)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_memory_snapshot_with_cpp(self):
        try:
            torch.cuda.memory.empty_cache()
            torch.cuda.memory._record_memory_history("state", stacks="all")
            x = torch.rand(311, 411, device="cuda")

            ss = torch.cuda.memory._snapshot()["segments"]
            found_it = False
            for seg in ss:
                for b in seg["blocks"]:
                    if b["requested_size"] == 311 * 411 * 4:
                        self.assertTrue("::rand" in str(b["frames"]))
                        found_it = True
            self.assertTrue(found_it)

        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_memory_snapshot_forward_trace(self):
        """Test that forward traces from anomaly mode are captured in memory snapshots."""
        try:
            torch.cuda.memory.empty_cache()
            torch.cuda.memory._record_memory_history("all", stacks="python")

            # Create a simple model with a backward pass
            # Use detect_anomaly(check_nan=False) to capture forward traces
            x = torch.randn(10, 10, device="cuda", requires_grad=True)

            with torch.autograd.detect_anomaly(check_nan=False):
                y = x * 2  # Forward pass - creates autograd node
                z = y.sum()
                z.backward()  # Backward pass - allocations here should have forward traces

            ss = torch.cuda.memory._snapshot()

            # Check that we have device traces with forward_frames
            found_forward_frames = False
            if "device_traces" in ss:
                for device_trace in ss["device_traces"]:
                    for entry in device_trace:
                        if isinstance(entry, dict) and "forward_frames" in entry:
                            # forward_frames should be a list of strings
                            self.assertIsInstance(entry["forward_frames"], list)
                            if len(entry["forward_frames"]) > 0:
                                found_forward_frames = True
                                # The forward frames should be strings
                                self.assertIsInstance(entry["forward_frames"][0], str)

            # forward_frames must be present when using detect_anomaly
            self.assertTrue(
                found_forward_frames,
                "forward_frames should be present in memory snapshot when using detect_anomaly",
            )

        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(not torch.profiler.kineto_available(), "Kineto is required")
    def test_memory_profiler_viz(self):
        with torch.profiler.profile(
            with_stack=True, profile_memory=True, record_shapes=True
        ) as prof:
            x = torch.rand(128, 128, device="cuda")
            x * x + x * x
        plot = profile_plot(prof)
        plot = json.dumps(_profile_to_snapshot(prof))
        self.assertTrue("test_cuda.py" in plot)
        self.assertTrue("test_memory_profiler_viz" in plot)
        self.assertTrue("category" in plot)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_cycles(self):
        fired = False

        def observer(html):
            nonlocal fired
            fired = True
            self.assertTrue("torch.Tensor" in html)
            self.assertTrue("test_cuda" in html)
            self.assertTrue("cell_contents" in html)

        disarm = observe_tensor_cycles(observer)

        def noop():
            pass

        try:

            def create():
                x = torch.empty(3, 4, device="cuda")

                def foo(p):
                    if p:
                        return foo(not p)
                    else:
                        return x

                return foo

            create()
            gc.collect()
            # the callback has to run outside of the collect
            # call so it doesn't actual fire until the next
            # method call after a gc.collect
            noop()
            self.assertTrue(fired)
        finally:
            disarm()

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_memory_plots(self):
        for context, stacks in (
            ("all", "all" if IS_LINUX else "python"),
            ("all", "python"),
            (None, "python"),
        ):
            try:
                torch.cuda.memory.empty_cache()
                torch.cuda.memory._record_memory_history(
                    "all", context=context, stacks=stacks
                )

                def run():
                    x = torch.rand(128, 128, device="cuda")
                    x * x + x * x

                run()
                cpp = stacks == "all"
                record_context = context is not None
                ss = torch.cuda.memory._snapshot()

                trace_plot(ss)
                trace_plot(ss, filter_freed=True)
                segment_plot(ss)
                text = json.dumps(ss)

                self.assertTrue(record_context == ("test_memory_plots" in text))
                self.assertTrue(cpp == ("::rand" in text))
                self.assertTrue(str(128 * 128 * 4) in text)

            finally:
                torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_memory_plots_free_stack(self):
        for context in ["alloc", "all", "state"]:
            try:
                torch.cuda.memory.empty_cache()
                torch.cuda.memory._record_memory_history(context=context)
                x = None

                def thealloc():
                    nonlocal x
                    x = torch.rand(3, 4, device="cuda")

                def thefree():
                    nonlocal x
                    del x

                thealloc()
                thefree()
                ss = json.dumps(torch.cuda.memory._snapshot())
                self.assertEqual(("thefree" in ss), (context == "all"))
                self.assertEqual(("thealloc" in ss), (context != "state"))
            finally:
                torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @unittest.skipIf(not has_triton(), "test needs triton")
    @requiresCppContext
    @serialTest()
    def test_memory_compile_regions(self):
        expected_allocation_sequence = [
            "Torch-Compiled Region: 0/0",
            "Torch-Compiled Region: 1/0",
            "Torch-Compiled Region: 0/0",
        ]

        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(10, 10)
                self.linear2 = nn.Linear(10, 10)

            def forward(self, x):
                x = self.linear1(x)

                if x.sum() > 0:
                    x = x + 1
                else:
                    x = x - 1

                x = self.linear2(x)

                return x

        try:
            torch.cuda.memory.empty_cache()
            # Region ids come from Dynamo's process-global frame counter, which
            # reset() zeroes; do it before compiling so the region strings are
            # deterministic.
            torch._dynamo.reset()
            input_tensor = torch.randn(1, 10, device="cuda")
            # Create an instance of the model
            model = MyModel()
            model.to("cuda")
            # Compile the model using torch.compile
            compiled_model = torch.compile(model)
            # Create a sample input tensor
            torch.cuda.memory._record_memory_history(
                context="all", compile_context=True
            )
            compiled_model(input_tensor)
            ss = torch.cuda.memory._snapshot()["device_traces"]
            device_idx = 0
            allocation_sequence = []
            while len(ss[device_idx]) == 0:
                device_idx = device_idx + 1
            for s in ss[device_idx]:
                context = s["compile_context"]
                if context == "N/A":
                    continue
                if len(allocation_sequence) > 0 and allocation_sequence[-1] == context:
                    continue
                allocation_sequence.append(context)
            self.assertEqual(allocation_sequence, expected_allocation_sequence)
        except RuntimeError as e:
            pass
        finally:
            torch.cuda.memory._record_memory_history(None)
            # Clean up the model and input tensor to fix memory leaks in other tests
            del compiled_model, model, input_tensor
            ss = None
            torch._dynamo.reset()
            # This test requires to run gc.collec() to fix other memory tests
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_memory_plots_history_context(self):
        try:
            torch.cuda.memory.empty_cache()
            x = None

            def should_capture1():
                nonlocal x
                x = torch.rand(4, 4, device="cuda")

            def should_not_capture():
                nonlocal x
                x = torch.rand(3, 4, device="cuda")

            def should_capture2():
                nonlocal x
                x = torch.rand(4, 4, device="cuda")

            # Recording with context and python call stacks should capture the call stack.
            torch.cuda.memory._record_memory_history(context="all", stacks="python")
            should_capture1()
            # Recording with context=None should not capture the call stack.
            torch.cuda.memory._record_memory_history(context=None)
            should_not_capture()
            # Recording with context and python call stacks should capture the call stack.
            torch.cuda.memory._record_memory_history(context="all", stacks="python")
            should_capture2()

            ss = json.dumps(torch.cuda.memory._snapshot())
            self.assertTrue("should_capture1" in ss)
            self.assertTrue("should_not_capture" not in ss)
            self.assertTrue("should_capture2" in ss)
        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_memory_plots_free_segment_stack(self):
        for context in ["alloc", "all", "state"]:
            try:
                torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.memory.empty_cache()
                torch.cuda.memory._record_memory_history(context=context)
                x = torch.rand(3, 4, device="cuda")
                del x
                torch.cuda.memory.empty_cache()

                ss = json.dumps(torch.cuda.memory._snapshot())
                self.assertEqual(("empty_cache" in ss), (context == "all"))
            finally:
                torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_memory_plots_metadata(self):
        for context in ["alloc", "all", "state"]:
            try:
                torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.memory.empty_cache()
                torch.cuda.memory._set_memory_metadata("metadata test")
                torch.cuda.memory._record_memory_history(context=context)
                x = torch.rand(3, 4, device="cuda")
                del x
                torch.cuda.memory.empty_cache()
                torch.cuda.memory._set_memory_metadata("")

                ss = torch.cuda.memory._snapshot()
                for event in ss["device_traces"][0]:
                    self.assertTrue(event["user_metadata"] == "metadata test")
            finally:
                torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    @requiresCppContext
    def test_memory_plots_annotate(self):
        try:
            torch.cuda.memory.empty_cache()
            torch.cuda.memory._set_memory_metadata("alloc-time metadata")
            torch.cuda.memory._record_memory_history(context="all")
            x = torch.rand(3, 4, device="cuda")
            torch.cuda.memory._set_memory_metadata("")
            ptr = x.untyped_storage().data_ptr()
            torch.cuda.memory._annotate_tensor(x, "retained by autograd")
            torch.cuda.memory._annotate_tensor(x, "second annotation")

            ss = torch.cuda.memory._snapshot()
            notes = [e for e in ss["device_traces"][0] if e["action"] == "annotate"]
            self.assertEqual(len(notes), 2)
            for e in notes:
                self.assertEqual(e["addr"], ptr)
            self.assertEqual(notes[0]["user_metadata"], "retained by autograd")
            self.assertEqual(notes[1]["user_metadata"], "second annotation")
            # views resolve to the storage base address
            view = x[1:]
            self.assertNotEqual(view.data_ptr(), ptr)
            torch.cuda.memory._annotate_tensor(view, "via view")
            ss = torch.cuda.memory._snapshot()
            notes = [e for e in ss["device_traces"][0] if e["action"] == "annotate"]
            self.assertEqual(notes[-1]["addr"], ptr)
            self.assertEqual(notes[-1]["user_metadata"], "via view")
            # allocation-time metadata is not clobbered
            alloc_events = [
                e
                for e in ss["device_traces"][0]
                if e["action"] == "alloc" and e["addr"] == ptr
            ]
            self.assertEqual(len(alloc_events), 1)
            self.assertEqual(alloc_events[0]["user_metadata"], "alloc-time metadata")
            # annotating a dead pointer raises
            del x, view
            torch.cuda.synchronize()
            with self.assertRaisesRegex(RuntimeError, "no live allocation"):
                torch._C._cuda_annotateMemory(ptr, "should fail")
        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_memory_snapshot_skip_actions(self):
        """Test that skip_actions parameter correctly filters out specified action types."""
        # Test cases: (skip_actions, description)
        test_cases = [
            (["free_requested"], "single action"),
            (["free_requested", "free_completed"], "multiple actions"),
            (["alloc"], "alloc action"),
            (["segment_alloc", "segment_free"], "segment actions"),
            ([], "empty list"),
            (None, "None default"),
        ]

        for skip_actions, description in test_cases:
            with self.subTest(skip_actions=skip_actions, description=description):
                try:
                    torch.cuda.memory.empty_cache()
                    torch.cuda.memory._record_memory_history(
                        context="all", stacks="python", skip_actions=skip_actions
                    )

                    # Perform allocations and frees to generate various actions
                    x = torch.rand(128, 128, device="cuda")
                    del x
                    torch.cuda.synchronize()

                    # Take snapshot to potentially generate snapshot event
                    ss = torch.cuda.memory._snapshot()
                    device_idx = 0
                    while len(ss["device_traces"][device_idx]) == 0:
                        device_idx = device_idx + 1
                    device_trace = ss["device_traces"][device_idx]

                    # Verify traces are not empty (other actions are still recorded)
                    self.assertGreater(
                        len(device_trace),
                        0,
                        lambda msg: f"{msg}\nTrace should not be empty for skip_actions={skip_actions}",
                    )

                    if skip_actions:
                        all_actions = {event["action"] for event in device_trace}

                        # Verify skipped actions are not in traces
                        for sa in skip_actions:
                            self.assertNotIn(
                                sa,
                                all_actions,
                                lambda msg: f"{msg}\nAction {sa} should be skipped with skip_actions={skip_actions}",
                            )
                        # Check that we have actions that are NOT in the skip list
                        non_skipped_actions = all_actions - set(skip_actions)
                        self.assertGreater(
                            len(non_skipped_actions),
                            0,
                            lambda msg: f"{msg}\nShould have non-skipped actions for skip_actions={skip_actions}",
                        )

                finally:
                    torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_host_memory_snapshot(self):
        try:
            torch._C._host_emptyCache()
            torch.cuda.memory._record_memory_history(
                "all",
                context="alloc",
                stacks="python",
                record_pinned_host_memory=True,
                clear_history=True,
            )

            def host_alloc():
                return torch.empty(311, 411, pin_memory=True)

            x = host_alloc()
            nbytes = x.untyped_storage().nbytes()
            block_size = 1 << (nbytes - 1).bit_length()
            addr = x.untyped_storage().data_ptr()

            ss = torch.cuda.memory._snapshot()

            # Find our block by size in host_segments
            found_it = False
            for seg in ss["host_segments"]:
                self.assertEqual(seg["device"], -1)
                self.assertEqual(len(seg["blocks"]), 1)
                b = seg["blocks"][0]
                if b["state"] == "active_allocated":
                    self.assertTrue("test_cuda" in b["frames"][0]["filename"])
                    self.assertEqual(b["size"], block_size)
                    self.assertEqual(b["requested_size"], nbytes)
                    self.assertEqual(seg["requested_size"], nbytes)
                    found_it = True
            self.assertTrue(found_it)

            # Verify alloc stack trace contains the named function
            text = json.dumps(ss)
            self.assertIn("host_alloc", text)

            # A smaller request in the same power-of-two bucket reuses the cached block
            del x
            y = torch.empty(300, 411, pin_memory=True)
            self.assertEqual(y.untyped_storage().data_ptr(), addr)
            reused_nbytes = y.untyped_storage().nbytes()
            del y
            torch._C._host_emptyCache()

            # Segment events carry the rounded block size; alloc and free events
            # carry the requested size.
            ss = torch.cuda.memory._snapshot()
            trace = [
                (te["action"], te["size"])
                for te in ss["host_traces"]
                if te["addr"] == addr
            ]
            expected = [
                ("segment_alloc", block_size),
                ("alloc", nbytes),
                ("free_requested", nbytes),
                ("free_completed", nbytes),
                ("alloc", reused_nbytes),
                ("free_requested", reused_nbytes),
                ("free_completed", reused_nbytes),
                ("segment_free", block_size),
            ]
            self.assertEqual(trace, expected)

        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_host_memory_snapshot_disabled(self):
        try:
            torch._C._host_emptyCache()
            torch.cuda.memory._record_memory_history("all")
            x = torch.empty(1024, pin_memory=True)
            ss = torch.cuda.memory._snapshot()
            self.assertEqual(len(ss["host_segments"]), 0)
            self.assertEqual(len(ss["host_traces"]), 0)
            del x
        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_host_memory_snapshot_max_entries(self):
        try:
            torch._C._host_emptyCache()
            max_entries = 4
            torch.cuda.memory._record_memory_history(
                "all",
                max_entries=max_entries,
                record_pinned_host_memory=True,
                clear_history=True,
            )

            # Allocate and free enough pinned tensors to overflow the ring
            # buffer many times over (each alloc/free produces multiple trace
            # entries: segment_alloc, alloc, free_requested, free_completed).
            for i in range(20):
                x = torch.empty(1024 + i, pin_memory=True)
                del x
                torch._C._host_emptyCache()

            ss = torch.cuda.memory._snapshot()
            self.assertLessEqual(len(ss["host_traces"]), max_entries)
            # We did enough work that the buffer should be full.
            self.assertEqual(len(ss["host_traces"]), max_entries)
        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_host_memory_snapshot_none_disables(self):
        try:
            torch._C._host_emptyCache()
            torch.cuda.memory._record_memory_history(
                "all",
                record_pinned_host_memory=True,
                clear_history=True,
            )
            x = torch.empty(1024, pin_memory=True)
            ss = torch.cuda.memory._snapshot()
            self.assertGreater(len(ss["host_traces"]), 0)
            del x

            # None should turn off host recording without record_pinned_host_memory=True
            torch.cuda.memory._record_memory_history(None)

            torch._C._host_emptyCache()
            y = torch.empty(2048, pin_memory=True)
            ss = torch.cuda.memory._snapshot()
            self.assertEqual(len(ss["host_segments"]), 0)
            self.assertEqual(len(ss["host_traces"]), 0)
            del y
        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_host_memory_snapshot_host_only(self):
        try:
            torch._C._host_emptyCache()
            torch.cuda.memory._record_memory_history(
                "all",
                record_pinned_host_memory=True,
                record_cuda=False,
                clear_history=True,
            )

            x = torch.empty(311, 411, pin_memory=True)
            d = torch.empty(311, 411, device="cuda")

            ss = torch.cuda.memory._snapshot()

            # Host traces should be recorded.
            self.assertGreater(len(ss["host_traces"]), 0)
            self.assertGreater(len(ss["host_segments"]), 0)

            # CUDA traces should be empty since record_cuda=False, even though
            # we allocated a CUDA tensor.
            for device_trace in ss["device_traces"]:
                self.assertEqual(len(device_trace), 0)

            del x
            del d
        finally:
            torch.cuda.memory._record_memory_history(None)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/180263"
    )
    @serialTest()
    def test_max_split_expandable(self):
        try:
            orig = torch.cuda.get_per_process_memory_fraction()
            torch.cuda.memory.empty_cache()
            mb = 1024 * 1024
            _, all_memory = torch.cuda.memory.mem_get_info()
            pre_reserved = torch.cuda.memory_reserved()
            total_allowed = 120 * mb + pre_reserved
            fraction_allowed = total_allowed / all_memory
            self.assertEqual(int(round(fraction_allowed * all_memory)), total_allowed)
            torch.cuda.memory.set_per_process_memory_fraction(fraction_allowed)

            def alloc(n):
                return torch.ones(n * mb, dtype=torch.int8, device="cuda")

            torch.cuda.memory._set_allocator_settings(
                "expandable_segments:False,max_split_size_mb:40"
            )
            a = alloc(40)
            torch.cuda.memory._set_allocator_settings(
                "expandable_segments:True,max_split_size_mb:40"
            )
            b = alloc(40)
            torch.cuda.memory._set_allocator_settings(
                "expandable_segments:False,max_split_size_mb:40"
            )
            c = alloc(40)
            with self.assertRaises(torch.OutOfMemoryError):
                alloc(40)
            del a, b, c
            # force release_cached_blocks to run with some expandable segments in the free list
            alloc(120)
        finally:
            torch.cuda.memory.set_per_process_memory_fraction(orig)
            # Test toggles expandable_segments internally; restore the
            # suite's baseline so subsequent tests see consistent state.
            torch.cuda.memory._set_allocator_settings(
                f"expandable_segments:{EXPANDABLE_SEGMENTS}"
            )

    @serialTest()
    def test_garbage_collect_expandable(self):
        try:
            orig = torch.cuda.get_per_process_memory_fraction(0)
            torch.cuda.memory.empty_cache()
            mb = 1024 * 1024
            _, all_memory = torch.cuda.memory.mem_get_info()
            pre_reserved = torch.cuda.memory_reserved()
            total_allowed = 120 * mb + pre_reserved
            fraction_allowed = total_allowed / all_memory
            self.assertEqual((fraction_allowed * all_memory), total_allowed)
            torch.cuda.memory.set_per_process_memory_fraction(fraction_allowed)

            def alloc(n):
                return torch.ones(n * mb, dtype=torch.int8, device="cuda")

            torch.cuda.memory._set_allocator_settings(
                "expandable_segments:False,garbage_collection_threshold:0.5"
            )
            a = alloc(40)
            torch.cuda.memory._set_allocator_settings(
                "expandable_segments:True,garbage_collection_threshold:0.5"
            )
            b = alloc(40)
            del a, b
            # causes GC to run. The expandable segment block will be split
            # so GC would not attempt to free it anyway, but this at least makes sure
            # expandable_segment blocks can be in the free list when this is called.
            alloc(80)
        finally:
            torch.cuda.memory.set_per_process_memory_fraction(orig)
            # Test toggles expandable_segments internally; restore the
            # suite's baseline so subsequent tests see consistent state.
            torch.cuda.memory._set_allocator_settings(
                f"expandable_segments:{EXPANDABLE_SEGMENTS}"
            )

    def test_allocator_settings(self):
        def power2_div(size, div_factor):
            pow2 = 1
            while pow2 < size:
                pow2 = pow2 * 2
            if pow2 == size:
                return pow2
            step = pow2 / 2 / div_factor
            ret = pow2 / 2
            while ret < size:
                ret = ret + step
            return ret

        torch.cuda.memory.empty_cache()
        key_allocated = (
            "active_bytes.all.allocated"
            if not TEST_CUDAMALLOCASYNC
            else "allocated_bytes.all.current"
        )
        key_requested = "requested_bytes.all.allocated"

        nelems = 21 * 1024 * 1024
        nbytes = 4 * nelems  # floats are 4 bytes

        nelems_big = 100 * 1024 * 1024
        nbytes_big = 4 * nelems_big  # floats are 4 bytes

        start_mem = torch.cuda.memory_stats()[key_allocated]
        torch.cuda.memory._set_allocator_settings("")
        x = torch.rand(nelems, device="cuda")

        # test roundup_power2_divisions single value syntax
        reg_mem = torch.cuda.memory_stats()[key_allocated]
        start_requested = torch.cuda.memory_stats()[key_requested]
        torch.cuda.memory._set_allocator_settings("roundup_power2_divisions:4")
        y = torch.rand(nelems, device="cuda")

        pow2_div4_mem = torch.cuda.memory_stats()[key_allocated]
        current_requested = torch.cuda.memory_stats()[key_requested]

        self.assertEqual(reg_mem - start_mem, nbytes)
        if not TEST_CUDAMALLOCASYNC:
            # not supported with the cudaMallocAsync backend
            self.assertEqual(pow2_div4_mem - reg_mem, power2_div(nbytes, 4))
            self.assertEqual(current_requested - start_requested, nbytes)

        torch.cuda.memory._set_allocator_settings("garbage_collection_threshold:0.5")
        torch.cuda.memory._set_allocator_settings(
            "garbage_collection_threshold:0.5,max_split_size_mb:40"
        )

        # should have reset the power2 divisions now
        torch.cuda.memory.empty_cache()
        start_mem = torch.cuda.memory_stats()[key_allocated]
        z = torch.rand(nelems, device="cuda")
        reg_mem = torch.cuda.memory_stats()[key_allocated]
        self.assertEqual(reg_mem - start_mem, nbytes)

        # roundup_power2_divisions knob array syntax
        torch.cuda.memory.empty_cache()
        torch.cuda.memory._set_allocator_settings(
            "garbage_collection_threshold:0.5,roundup_power2_divisions:[64:8,128:2,256:2,512:2,1024:1,>:1]"
        )
        start_mem = torch.cuda.memory_stats()[key_allocated]
        w = torch.rand(nelems, device="cuda")

        pow2_div8_mem = torch.cuda.memory_stats()[key_allocated]
        if not TEST_CUDAMALLOCASYNC:
            # not supported with the cudaMallocAsync backend
            self.assertEqual(pow2_div8_mem - start_mem, power2_div(nbytes, 8))

        torch.cuda.memory.empty_cache()
        start_mem = torch.cuda.memory_stats()[key_allocated]
        v = torch.rand(nelems_big, device="cuda")

        pow2_div2_mem = torch.cuda.memory_stats()[key_allocated]
        if not TEST_CUDAMALLOCASYNC:
            # not supported with the cudaMallocAsync backend
            self.assertEqual(pow2_div2_mem - start_mem, power2_div(nbytes_big, 2))

        torch.cuda.memory.empty_cache()
        torch.cuda.memory._set_allocator_settings("release_lock_on_cudamalloc:True")
        start_mem = torch.cuda.memory_stats()[key_allocated]
        w = torch.rand(nelems, device="cuda")
        reg_mem = torch.cuda.memory_stats()[key_allocated]
        self.assertEqual(reg_mem - start_mem, nbytes)

        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings("foo:1,bar:2")

        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings(
                "garbage_collection_threshold:1.2"
            )

        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings("max_split_size_mb:2")

        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings(
                "release_lock_on_cudamalloc:none"
            )

        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings(
                "pinned_use_cuda_host_register:none"
            )

        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings(
                "pinned_num_register_threads:none"
            )

        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings(
                "pinned_num_register_threads:1024"
            )

        # Test throw_on_cudamalloc_oom config parsing - valid formats
        torch.cuda.memory._set_allocator_settings("throw_on_cudamalloc_oom:True")
        torch.cuda.memory._set_allocator_settings("throw_on_cudamalloc_oom:False")

        # Test throw_on_cudamalloc_oom config parsing - invalid formats
        with self.assertRaises(ValueError):
            torch._C._accelerator_setAllocatorSettings("throw_on_cudamalloc_oom:maybe")

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "throw_on_cudamalloc_oom not supported")
    @serialTest()
    def test_throw_on_cudamalloc_oom(self):
        """Test that throw_on_cudamalloc_oom + per_process_memory_fraction works correctly."""
        torch.cuda.empty_cache()
        device = torch._C._cuda_getDevice()
        torch._C._cuda_resetAccumulatedMemoryStats(device)

        try:
            # Test 1: With rejection disabled (default), allocations should succeed
            torch._C._accelerator_setAllocatorSettings("throw_on_cudamalloc_oom:False")
            x = torch.empty(10 * 1024 * 1024, dtype=torch.int8, device="cuda")
            del x
            torch.cuda.empty_cache()

            # Test 2: With throw_on_cudamalloc_oom enabled and a tight memory
            # fraction, allocations that exceed the fraction limit should be
            # preemptively rejected with OutOfMemoryError.
            # Both settings must go through _accelerator_setAllocatorSettings so
            # they are read from CUDAAllocatorConfig.
            fraction = 0.005
            torch._C._accelerator_setAllocatorSettings(
                f"throw_on_cudamalloc_oom:True,per_process_memory_fraction:{fraction}"
            )

            total_mem = torch.cuda.get_device_properties(0).total_memory
            # Allocate the allowed threshold + 1 MiB to guarantee rejection
            alloc_bytes = int(total_mem * fraction) + 1024 * 1024
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                torch.empty(alloc_bytes, dtype=torch.int8, device="cuda")

            # Check that rejection counter was incremented
            stats = torch.cuda.memory_stats()
            self.assertGreater(stats["num_oom_rejections"], 0)

        finally:
            torch.cuda.empty_cache()
            torch._C._accelerator_setAllocatorSettings(
                "throw_on_cudamalloc_oom:False,per_process_memory_fraction:1.0"
            )

    def test_allocator_backend(self):
        def subprocess_env():
            if IS_WINDOWS:
                # An empty env breaks Windows stdlib/CUDA extension loading (no PATH).
                return {
                    k: os.environ[k]
                    for k in (
                        "SYSTEMROOT",
                        "SYSTEMDRIVE",
                        "WINDIR",
                        "COMSPEC",
                        "PATH",
                    )
                    if k in os.environ
                }
            else:
                return {
                    k: os.environ[k] for k in ("LD_LIBRARY_PATH",) if k in os.environ
                }

        def check_output(script: str) -> str:
            kwargs = {"env": subprocess_env(), "text": True}
            if IS_WINDOWS:
                kwargs["cwd"] = tempfile.gettempdir()
            return subprocess.check_output(
                [sys.executable, "-c", script], **kwargs
            ).strip()

        test_script = """\
import os
os.environ["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:20,backend:cudaMallocAsync,release_lock_on_cudamalloc:none"
import torch
torch.cuda.init()
print(torch.cuda.get_allocator_backend())
"""
        rc = check_output(test_script)
        self.assertEqual(rc, "cudaMallocAsync")

    def test_allocator_memory_fraction_setting(self):
        def make_env(fraction):
            env = os.environ.copy()
            var = "PYTORCH_CUDA_ALLOC_CONF"
            key = "per_process_memory_fraction"
            value = [
                x
                for x in env.get(var, "").split(",")
                if len(x) > 0 and not x.startswith(f"{key}:")
            ]
            value.append(f"{key}:{fraction}")
            env[var] = ",".join(value)
            return env

        def run_test(value):
            test_script = """\
import os
import torch
device = torch._C._cuda_getDevice()
value = torch.cuda.memory.get_per_process_memory_fraction(device)
print(value, end="")
            """
            return subprocess.run(
                [sys.executable, "-c", test_script],
                env=make_env(value),
                text=True,
                check=True,
                capture_output=True,
            )

        self.assertEqual(run_test(0.0).stdout, "0.0")
        self.assertEqual(run_test(0.5).stdout, "0.5")
        self.assertEqual(run_test(1.0).stdout, "1.0")

        with self.assertRaises(subprocess.CalledProcessError) as e:
            run_test(-0.1)
        if "'per_process_memory_fraction' must be in [0, 1]" not in e.exception.stderr:
            raise AssertionError(e.exception.stderr)

        with self.assertRaises(subprocess.CalledProcessError) as e:
            run_test(1.1)
        if "'per_process_memory_fraction' must be in [0, 1]" not in e.exception.stderr:
            raise AssertionError(e.exception.stderr)

    def test_cachingAllocator_raw_alloc(self):
        # Test that raw_alloc respects the setting that
        # activates/deactivates the caching allocator

        # Helper function that calls raw_alloc and returns
        # relevant field in data structure
        def requested_bytes_alloc_stats(raw_alloc_size, stream):
            start = torch.cuda.memory_stats()["requested_bytes.all.allocated"]
            mem_ptr = torch._C._cuda_cudaCachingAllocator_raw_alloc(
                raw_alloc_size, stream
            )
            finish = torch.cuda.memory_stats()["requested_bytes.all.allocated"]
            torch._C._cuda_cudaCachingAllocator_raw_delete(mem_ptr)
            return finish - start

        torch.cuda.empty_cache()
        device = torch._C._cuda_getDevice()
        stream = torch._C._cuda_getCurrentRawStream(device)
        torch._C._cuda_resetAccumulatedMemoryStats(device)

        # size of allocation
        raw_alloc_size = 1024 * 1024  # 1 MB

        try:
            # Deactivate the caching allocator
            torch.cuda.caching_allocator_enable(False)

            # For a deactivated caching allocator, result is zero
            cuda_alloc_size = requested_bytes_alloc_stats(raw_alloc_size, stream)
            self.assertEqual(cuda_alloc_size, 0)

        finally:
            # Make sure we get back to the default state that is
            # an activated caching allocator
            torch.cuda.caching_allocator_enable(True)

            # For an active caching allocator, result matches raw_alloc_size
            cuda_alloc_size = requested_bytes_alloc_stats(raw_alloc_size, stream)
            self.assertEqual(cuda_alloc_size, raw_alloc_size)

    @unittest.skipIf(
        IS_JETSON, "oom reporting has issues on jetson igx due to partial nvml support"
    )
    @parametrize("max_split_size_mb_setting", [False, True])
    @serialTest()
    @with_limited_cuda_memory_on_integrated_device(128)
    def test_raises_oom(self, max_split_size_mb_setting):
        if max_split_size_mb_setting:
            # CudaCachingAllocator does early return when searching available blocks
            # if max_split_size_mb is not set
            # Setting this triggers more parts of the code
            torch.cuda.memory._set_allocator_settings("max_split_size_mb:1024")
            torch.cuda.memory.empty_cache()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            torch.empty(1024 * 1024 * 1024 * 1024, device="cuda")

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "temporarily disabled")
    @unittest.skipIf(
        IS_JETSON, "oom reporting has issues on jetson igx due to partial nvml support"
    )
    @serialTest()
    @with_limited_cuda_memory_on_integrated_device(128)
    def test_notifies_oom(self):
        x = False

        def cb(device, alloc, device_alloc, device_free):
            nonlocal x
            x = True

        torch._C._cuda_attach_out_of_memory_observer(cb)
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            torch.empty(1024 * 1024 * 1024 * 1024, device="cuda")
        self.assertTrue(x)

    def test_allocator_fuzz(self):
        # fuzz
        state = random.getstate()
        random.seed(123)
        N = 10000
        try:
            mem = []
            total = 0
            c = 0

            def alloc():
                nonlocal total, c
                b = random.randrange(2 * 1024 * 1024 // 4, 20 * 1024 * 1024 // 4)
                mem.append((c, torch.full((b,), c, dtype=torch.int32, device="cuda")))
                c += 1
                total += b

            def free():
                nonlocal total
                idx = random.randrange(0, len(mem))
                v, x = mem.pop(idx)
                self.assertTrue(torch.all(v == x))
                total -= x.numel()

            choices = [alloc, free, torch.cuda.memory.empty_cache]
            for _ in range(N):
                while total >= 1024 * 1024 * 1024 / (4 * 10):
                    free()
                (action,) = random.choices(choices, weights=[1, 1 if mem else 0, 0.1])
                action()
        finally:
            random.setstate(state)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    def test_nvml_get_handler(self):
        if not torch.version.hip:
            self.assertTrue(torch.cuda._get_pynvml_handler() is not None)
        else:
            self.assertTrue(torch.cuda._get_amdsmi_handler() is not None)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    @skipIfNonPrimaryRocmPartition
    def test_temperature(self):
        self.assertTrue(0 <= torch.cuda.temperature() <= 150)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    def test_device_memory_used(self):
        """
        Verify used device memory in bytes.
        On Windows the NVML used value has been observed not to increase after
        a CUDA allocation (delta 0); we only assert API sanity there (non-negative,
        non-decreasing after alloc, <= total memory). Need to investigate expected behavior
        with Windows WDDM
        """
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        a = torch.cuda.device_memory_used()
        num_bytes = 512 * 1024**2
        _ = torch.empty(num_bytes, dtype=torch.int8, device="cuda")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        b = torch.cuda.device_memory_used()
        if IS_WINDOWS:
            # NVML used memory does not reflect CUDA allocations on WDDM; only check API sanity
            self.assertGreaterEqual(a, 0, "device_memory_used should be non-negative")
            self.assertGreaterEqual(b, 0, "device_memory_used should be non-negative")
            self.assertGreaterEqual(
                b, a, "used memory should not decrease after allocation"
            )
            total = torch.cuda.get_device_properties(0).total_memory
            self.assertLessEqual(a, total, "used should not exceed total device memory")
            self.assertLessEqual(b, total, "used should not exceed total device memory")
        else:
            mem_bytes = b - a
            # test the order of magnitude
            self.assertTrue(num_bytes // 32 <= mem_bytes <= num_bytes * 32)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    def test_power_draw(self):
        self.assertTrue(torch.cuda.power_draw() >= 0)

    @unittest.skipIf(not TEST_WITH_ROCM, "amdsmi specific test")
    def test_power_draw_amdsmi_milliwatts(self):
        """power_draw() converts AMD SMI socket power from watts to milliwatts."""
        cases = (
            # The average reading takes precedence over the current one.
            ({"average_socket_power": 54, "current_socket_power": 60}, 54_000),
            ({"average_socket_power": "N/A", "current_socket_power": 29}, 29_000),
            ({"average_socket_power": "N/A", "current_socket_power": "N/A"}, 0),
        )
        for power_info, expected in cases:
            with (
                self.subTest(power_info=power_info),
                patch.object(torch.cuda, "amdsmi", create=True) as amdsmi,
                patch.object(torch.cuda, "_get_amdsmi_handler"),
            ):
                amdsmi.amdsmi_get_power_info.return_value = power_info
                self.assertEqual(torch.cuda.power_draw(), expected)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    @skipIfNonPrimaryRocmPartition
    def test_clock_speed(self):
        self.assertTrue(torch.cuda.clock_rate() >= 0)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    @unittest.skipIf(not TEST_WITH_ROCM, "amdsmi specific test")
    def test_raw_amdsmi_device_count(self):
        """
        This unit test will verify if the number of GPUs shown in `amd-smi
        list` is equivalent to the count returned by `_raw_device_count_amdsmi`.
        This should be unaffected by visible device settings.
        """
        raw_device_cnt = int(
            subprocess.check_output(
                "amd-smi list | grep 'GPU' | wc -l", shell=True
            ).strip()
        )
        self.assertEqual(torch.cuda._raw_device_count_amdsmi(), raw_device_cnt)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    @unittest.skipIf(not TEST_WITH_ROCM, "amdsmi specific test")
    def test_raw_amdsmi_device_uuids(self):
        """
        This unit test will extract a list of UUIDs for each GPU using
        rocminfo information, and check whether each UUID is present in
        the output from `_raw_device_uuid_amdsmi` this allows us to test
        that the pytorch call is returning a correct list of UUIDs.
        """
        cmd = "rocminfo | grep -o 'Uuid:.*GPU-.*' | sed 's/Uuid:.*GPU-//'"
        uuids = subprocess.check_output(cmd, shell=True, text=True).strip().split("\n")
        uuids = [s.strip() for s in uuids]
        raw_uuids = torch.cuda._raw_device_uuid_amdsmi()
        matching = all(any(uuid in raw_id for raw_id in raw_uuids) for uuid in uuids)
        self.assertEqual(True, matching)

    @unittest.skipIf(not TEST_PYNVML, "pynvml/amdsmi is not available")
    @unittest.skipIf(not TEST_WITH_ROCM, "amdsmi specific test")
    def test_uuid_visible_devices(self):
        """
        This unit test will simulate an environment where a UUID is passed
        via CUDA/HIP_VISIBLE_DEVICES and ensure that the correct device count
        is returned. This allows us to test that the visible device functionality
        is operating as expected.
        """
        test_script = """\
import torch
import os
print(f"{torch.cuda.device_count()}")
        """
        cmd = "rocminfo | grep -o 'Uuid:.*GPU-.*' | sed 's/Uuid://'"
        uuids = subprocess.check_output(cmd, shell=True, text=True).strip().split("\n")
        uuids = [s.strip() for s in uuids]

        custom_envs = []
        for uuid in uuids:
            custom_envs.append(
                {"CUDA_VISIBLE_DEVICES": f"{uuid}", "HIP_VISIBLE_DEVICES": None}
            )
            custom_envs.append(
                {"HIP_VISIBLE_DEVICES": f"{uuid}", "CUDA_VISIBLE_DEVICES": None}
            )

        for env_config in custom_envs:
            env = os.environ.copy()
            for key, value in env_config.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            r = (
                subprocess.check_output([sys.executable, "-c", test_script], env=env)
                .decode("ascii")
                .strip()
            )
            self.assertEqual("1", r)


MIN_BLOCK_SIZE = 512
SMALL_SIZE = 1048576
SMALL_BUFFER = 2097152
LARGE_BUFFER = 20971520


def get_cudagraph_segments(pool_id):
    segments = torch.cuda.memory_snapshot()
    return [segment for segment in segments if segment["segment_pool_id"] == pool_id]


def get_all_cudagraph_segments():
    segments = torch.cuda.memory_snapshot()
    return [segment for segment in segments if segment["segment_pool_id"] != (0, 0)]


def cudagraphify(fn, inputs, pool=None, stream=None):
    if not TEST_CUDA_GRAPH:
        raise unittest.SkipTest("cuda graph test is skipped")

    torch.cuda.synchronize()
    if stream is None:
        stream = torch.cuda.Stream()

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(*inputs)
    stream.synchronize()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream, pool=pool):
        static_outputs = fn(*inputs)

    return graph, static_outputs


def int8_cuda(size):
    return torch.ones([size], device="cuda", dtype=torch.uint8)


def live_blocks(pool_id):
    blocks = 0
    seg = get_cudagraph_segments(pool_id)
    for segment in get_cudagraph_segments(pool_id):
        for block in segment["blocks"]:
            blocks += block["state"] == "active_allocated"
    return blocks


def tensor_metadata(x):
    return {
        "nbytes": x.untyped_storage().nbytes(),
        "data_ptr": x.untyped_storage().data_ptr(),
        "size": x.shape,
        "stride": x.stride(),
        "dtype": x.dtype,
        "device": x.device,
        "storage_offset": x.storage_offset(),
    }


def reconstruct_from_tensor_metadata(metadata):
    s = torch._C._construct_storage_from_data_pointer(
        metadata["data_ptr"], metadata["device"], metadata["nbytes"]
    )
    t = torch.empty([0], device=metadata["device"], dtype=metadata["dtype"])
    t.set_(
        source=s,
        storage_offset=metadata["storage_offset"],
        size=metadata["size"],
        stride=metadata["stride"],
    )
    return t


@unittest.skipIf(
    not TEST_CUDA or TEST_CUDAMALLOCASYNC,
    "CUDA required, not supported with CUDAMallocAsync",
)
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestBlockStateAbsorption(TestCase):
    @property
    def expandable_segments(self):
        return EXPANDABLE_SEGMENTS

    def checkCheckpointedBlock(self, before_block, after_block):
        for field in ("size", "state"):
            self.assertEqual(before_block[field], after_block[field])

    def checkCheckpointedState(self, before_segments, after_segments):
        # after may contain additional segments, but all of the segments in before
        # should be exactly equivalent to after
        after_ptr_to_segment = {
            segment["address"]: segment for segment in after_segments
        }

        for before_segment in before_segments:
            self.assertTrue(before_segment["address"] in after_ptr_to_segment)
            after_segment = after_ptr_to_segment[before_segment["address"]]

            for field in (
                "device",
                "total_size",
                "allocated_size",
                "active_size",
                "segment_type",
                "segment_pool_id",
            ):
                self.assertEqual(before_segment[field], after_segment[field])

            self.assertEqual(
                len(before_segment["blocks"]), len(after_segment["blocks"])
            )
            for before_block, after_block in zip(
                before_segment["blocks"], after_segment["blocks"]
            ):
                self.checkCheckpointedBlock(before_block, after_block)

    @staticmethod
    def setCheckpointPoolState(
        device, state, stale_storages_ptr, storages_deleters=None
    ):
        stale_storages_ptr = [t.untyped_storage()._cdata for t in stale_storages_ptr]
        storages_deleters = (
            []
            if not storages_deleters
            else [t.untyped_storage()._cdata for t in storages_deleters]
        )
        torch._C._cuda_setCheckpointPoolState(
            device, state, stale_storages_ptr, storages_deleters
        )

    def checkFunction(self, fn, inputs, pool=None):
        graph, outputs = cudagraphify(fn, inputs, pool=pool)

        pool_id = graph.pool()
        device = outputs[0].device.index

        segments_before_checkpoint = get_cudagraph_segments(pool_id)

        state = torch._C._cuda_getCheckpointState(device, pool_id)
        self.setCheckpointPoolState(device, state, [], [])

        self.checkCheckpointedState(
            segments_before_checkpoint, get_cudagraph_segments(pool_id)
        )

    def setUp(self):
        super().setUp()
        self.segment_length = len(get_all_cudagraph_segments())

    def tearDown(self):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        self.assertEqual(len(get_all_cudagraph_segments()), self.segment_length)

        super().tearDown()

    def test_simple(self):
        def foo():
            x = torch.zeros([SMALL_SIZE * 8], device="cuda", dtype=torch.uint8)
            x = x + x
            x1 = int8_cuda(SMALL_SIZE) + int8_cuda(SMALL_SIZE) + int8_cuda(SMALL_SIZE)
            y = int8_cuda(SMALL_SIZE) + x1
            z = int8_cuda(SMALL_SIZE)
            return x, y, z

        self.checkFunction(foo, [])

    def test_allocated_in_middle_of_segment(self):
        def foo():
            small_buffers = [int8_cuda(MIN_BLOCK_SIZE) for _ in range(11)]
            return small_buffers[5].add_(2)

        self.checkFunction(foo, [])

    def test_multiple_middle_allocations(self):
        def foo():
            small_buffers = [int8_cuda(MIN_BLOCK_SIZE) for _ in range(11)]
            return small_buffers[5], small_buffers[8]

        self.checkFunction(foo, [])

    def test_middle_allocations_contiguous(self):
        def foo():
            small_buffers = [int8_cuda(MIN_BLOCK_SIZE) for _ in range(11)]
            return small_buffers[5], small_buffers[6]

        self.checkFunction(foo, [])

    def test_additional_free_following_checkpoint(self):
        def foo():
            return (int8_cuda(MIN_BLOCK_SIZE),)

        def foo2():
            return (int8_cuda(MIN_BLOCK_SIZE),)

        graph, outputs = cudagraphify(foo, [])
        pool_id = graph.pool()

        segments_before_checkpoint = get_cudagraph_segments(pool_id)

        state = torch._C._cuda_getCheckpointState(outputs[0].device.index, pool_id)

        graph2, outputs2 = cudagraphify(foo2, [], pool=graph.pool())

        self.setCheckpointPoolState(outputs[0].device.index, state, outputs2, [])

        del outputs2

        self.checkCheckpointedState(
            segments_before_checkpoint, get_cudagraph_segments(pool_id)
        )

    # TODO: re-enable
    # def test_additional_free_error(self):
    #     def foo():
    #         return int8_cuda(MIN_BLOCK_SIZE),

    #     def foo2():
    #         return int8_cuda(MIN_BLOCK_SIZE),

    #     graph, outputs = cudagraphify(foo, [])
    #     pool_id = graph.pool()

    #     segments_before_checkpoint = get_cudagraph_segments(pool_id)

    #     state = torch._C._cuda_getCheckpointState(outputs[0].device.index, pool_id)

    # graph2, outputs2 = cudagraphify(foo2, [], pool=graph.pool())
    # with self.assertRaisesRegex(Exception, "being manually freed must be passed"):
    #     self.setCheckpointPoolState(outputs[0].device.index, state, [], [])

    def test_tensor_dies_after_checkpoint(self):
        def foo():
            return int8_cuda(MIN_BLOCK_SIZE), int8_cuda(MIN_BLOCK_SIZE)

        graph, outputs = cudagraphify(foo, [])
        pool_id = graph.pool()
        device = outputs[0].device.index

        segments_before_checkpoint = get_cudagraph_segments(pool_id)
        state = torch._C._cuda_getCheckpointState(outputs[0].device.index, pool_id)

        output_data_ptrs = [output.data_ptr() for output in outputs]

        del outputs

        self.setCheckpointPoolState(device, state, [], [])

        self.assertEqual(live_blocks(pool_id), 2)
        torch._C._cuda_cudaCachingAllocator_raw_delete(output_data_ptrs[0])
        self.assertEqual(live_blocks(pool_id), 1)
        torch._C._cuda_cudaCachingAllocator_raw_delete(output_data_ptrs[1])
        self.assertEqual(live_blocks(pool_id), 0)

    def test_assigning_back_deleter_fns_to_tensor(self):
        def foo(x):
            return (
                int8_cuda(SMALL_BUFFER) + x,
                int8_cuda(SMALL_BUFFER) + x,
                int8_cuda(LARGE_BUFFER) + x,
            )

        inp = torch.tensor([1], device="cuda")
        graph, outputs = cudagraphify(foo, [inp])
        pool_id = graph.pool()
        graph.replay()

        device = outputs[0].device.index

        for i in range(len(outputs)):
            self.assertEqual(outputs[i].mean(dtype=torch.float), 2)

        state = torch._C._cuda_getCheckpointState(outputs[0].device.index, pool_id)

        output_ptrs = [output.untyped_storage().data_ptr() for output in outputs]
        ten_metadata = [tensor_metadata(t) for t in outputs]

        self.assertEqual(live_blocks(pool_id), 3)

        del outputs

        self.assertEqual(live_blocks(pool_id), 0)

        reconstructed_tensors = [
            reconstruct_from_tensor_metadata(metadata) for metadata in ten_metadata
        ]

        for i in range(len(reconstructed_tensors)):
            self.assertEqual(reconstructed_tensors[i].mean(dtype=torch.float), 2)

        inp.add_(1)
        graph.replay()

        for i in range(len(reconstructed_tensors)):
            self.assertEqual(reconstructed_tensors[i].mean(dtype=torch.float), 3)

        self.setCheckpointPoolState(
            device, state, [], [reconstructed_tensors[0], reconstructed_tensors[1]]
        )

        self.assertEqual(live_blocks(pool_id), 3)

        reconstructed_tensors[0] = None
        self.assertEqual(live_blocks(pool_id), 2)

        reconstructed_tensors[1] = None
        self.assertEqual(live_blocks(pool_id), 1)

        # should not change, we did not pass it in to swap data ptrs
        reconstructed_tensors[2] = None
        self.assertEqual(live_blocks(pool_id), 1)

        torch._C._cuda_cudaCachingAllocator_raw_delete(output_ptrs[2])

        self.assertEqual(live_blocks(pool_id), 0)

    @skipIfNoTorchVision
    def test_resnet(self):
        import torchvision

        m = torchvision.models.resnet50()
        m.eval()
        m = m.cuda()

        inp = torch.rand([1, 3, 255, 255], device="cuda")
        self.checkFunction(m, [inp])

    def test_check_pool_live_allocations(self):
        def foo():
            return torch.ones([4], device="cuda")

        pool = torch.cuda.graph_pool_handle()
        graph, outputs = cudagraphify(foo, [], pool=pool)

        index = outputs[0].device.index

        def check(live_dps):
            return torch._C._cuda_checkPoolLiveAllocations(index, pool, live_dps)

        self.assertTrue(check({outputs[0].data_ptr()}))

        self.assertFalse(check({outputs[0].data_ptr(), 0}))
        self.assertFalse(check(set()))

        del outputs
        self.assertTrue(check(set()))

    def test_allocate_in_thread_to_pool(self):
        def foo():
            return torch.rand([4], device="cuda")

        pool = torch.cuda.graph_pool_handle()
        graph, outputs = cudagraphify(foo, [], pool=pool)
        device = outputs[0].device.index
        del outputs

        @contextlib.contextmanager
        def _use_cuda_memory_pool_manager(device, mem_pool):
            """
            Context manager to use cuda graph pool for new allocations. If you use this manager
            all cudagraph tensors in use should be reflected in the allocator or they will be overwritten.
            existing_graph should already have been used in a capture, and the mem_pool must already exist.
            """
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())

            with torch.cuda.stream(stream), torch.device(device):
                torch._C._cuda_beginAllocateCurrentThreadToPool(device, mem_pool)
                try:
                    yield
                finally:
                    torch._C._cuda_endAllocateToPool(device, mem_pool)
                    torch._C._cuda_releasePool(device, mem_pool)

            torch.cuda.current_stream().wait_stream(stream)

        segments = get_cudagraph_segments(pool)
        self.assertEqual(len(get_cudagraph_segments(pool)), 1)

        def use_pool():
            def alloc_three():
                a = int8_cuda(LARGE_BUFFER)
                b = int8_cuda(LARGE_BUFFER)
                c = a + b

            with _use_cuda_memory_pool_manager(device, pool):
                # three allocations
                for _ in range(10):
                    alloc_three()

            # three more allocations not in pool
            alloc_three()

        def no_pool():
            # two allocations
            for _ in range(10):
                a = int8_cuda(LARGE_BUFFER)
                b = int8_cuda(LARGE_BUFFER)
                del a, b

        graph_thread = threading.Thread(target=use_pool)
        no_graph_thread = threading.Thread(target=no_pool)
        graph_thread.start()
        no_graph_thread.start()

        graph_thread.join()
        no_graph_thread.join()

        self.assertEqual(
            len(get_cudagraph_segments(pool)), 2 if self.expandable_segments else 4
        )

        del graph

        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        self.assertEqual(len(get_cudagraph_segments(pool)), 0)

    @unittest.skipIf(not EXPANDABLE_SEGMENTS, "requires expandable_segments")
    def test_expandable_segment_checkpoint_growth(self):
        # Test restoring checkpoint when expandable segment has grown.
        # Captures graph1 (small), checkpoints, then captures graph2 (larger)
        # which grows the segment. Restoring to the smaller checkpoint should
        # handle the extra mapped memory correctly.
        pool_id = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()
        device = torch.cuda.current_device()

        def get_large_mapped_blocks():
            # memory_snapshot only includes mapped blocks
            snapshot_segments = torch.cuda.memory_snapshot()
            res = []
            for segment in snapshot_segments:
                if segment["segment_type"] != "large":
                    continue
                blocks = segment["blocks"]
                for block in blocks:
                    res.append((block["size"], block["state"]))
            return res

        with torch.cuda.stream(stream):
            g = torch.cuda.CUDAGraph()
            g.capture_begin(pool=pool_id)
            g.capture_end()
        original_state = torch._C._cuda_getCheckpointState(device, pool_id)

        # 2MB allocation
        def small_fn():
            return (torch.empty(2 * 1024 * 1024, device="cuda", dtype=torch.int8),)

        graph1, out1 = cudagraphify(small_fn, [], pool=pool_id, stream=stream)

        large_mapped_blocks = get_large_mapped_blocks()
        # small_fn allocates 2 MB, which leads to a 20 MB segment in large blocks. This becomes a 2 MB (or 2097152 bytes)
        # active allocated block and a 18 MB (or 18874368 bytes) inactive block.
        self.assertEqual(
            large_mapped_blocks, [(2097152, "active_allocated"), (18874368, "inactive")]
        )

        small_state = torch._C._cuda_getCheckpointState(device, pool_id)
        out1_metadata = [tensor_metadata(t) for t in out1]
        del out1

        self.setCheckpointPoolState(device, original_state, [], [])

        # 32MB allocation
        def large_fn():
            return (torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.int8),)

        graph2, out2 = cudagraphify(large_fn, [], pool=pool_id, stream=stream)

        large_mapped_blocks = get_large_mapped_blocks()
        # large_fn allocates 32 MB, which leads to a 40 MB segment in large blocks. This becomes a 32 MB (or 33554432 bytes)
        # active allocated block and a 8 MB (or 8388608 bytes) inactive block.
        self.assertEqual(
            large_mapped_blocks, [(33554432, "active_allocated"), (8388608, "inactive")]
        )

        self.setCheckpointPoolState(device, original_state, out2, [])

        graph1.replay()
        reconstructed = [reconstruct_from_tensor_metadata(m) for m in out1_metadata]
        out1_storage = [o.untyped_storage()._cdata for o in reconstructed]
        torch._C._cuda_setCheckpointPoolState(device, small_state, [], out1_storage)

        large_mapped_blocks = get_large_mapped_blocks()
        # private memory pool never decreases size so we still have 40 MB segment. When we set checkpoint pool state for
        # small_state, we allocate a 2 MB (or 2097152 bytes) active block and a 18 MB (or 18874368 bytes) inactive block.
        # Since the total segment size is 40 MB, we still have a 20 MB inactive block. These two inactive blocks
        # automatically merge into a single 38 MB (or 39845888 bytes) inactive block. As a result, we have a 2 MB active
        # block and a 38 MB inactive block in the memory snapshot.
        self.assertEqual(
            large_mapped_blocks, [(2097152, "active_allocated"), (39845888, "inactive")]
        )

    def test_no_triton_on_import(self):
        """Test that Triton is not imported on first GPU use"""
        script = "import sys; import torch; torch.rand(2, device='cuda'); print('triton' in sys.modules)"

        rc = (
            subprocess.check_output(
                [sys.executable, "-c", script],
                # On Windows, opening the subprocess with the default CWD makes `import torch`
                # fail, so just set CWD to this script's directory
                cwd=os.path.dirname(os.path.realpath(__file__)),
            )
            .strip()
            .decode("ascii")
        )
        self.assertEqual(rc, "False", "Triton was imported when importing torch!")


@contextlib.contextmanager
def caching_host_allocator_use_host_register(use_cuda_host_register: bool):
    if use_cuda_host_register:
        torch.cuda.memory._set_allocator_settings(
            "pinned_use_cuda_host_register:True,pinned_num_register_threads:8"
        )
    try:
        yield
    finally:
        if use_cuda_host_register:
            torch.cuda.memory._set_allocator_settings(
                "pinned_use_cuda_host_register:False"
            )


@contextlib.contextmanager
def caching_host_allocator_use_background_threads(use_background_threads: bool):
    if use_background_threads:
        torch.cuda.memory._set_allocator_settings("pinned_use_background_threads:True")
    try:
        yield
    finally:
        if use_background_threads:
            torch.cuda.memory._set_allocator_settings(
                "pinned_use_background_threads:False"
            )


@contextlib.contextmanager
def caching_host_allocator_max_round_threshold_and_max_cached_size(
    max_round_threshold_mb: int | None = None, max_cached_size_mb: int | None = None
):
    allocator_settings = torch._C._cuda_memorySnapshot(None)["allocator_settings"]
    cur_max_round_threshold_mb = (
        allocator_settings["max_round_threshold"] // 1024 // 1024
    )
    cur_max_cached_size_mb = allocator_settings["max_cached_size"] // 1024 // 1024

    parts = []
    if max_round_threshold_mb is not None:
        parts.append(f"pinned_max_round_threshold_mb:{max_round_threshold_mb}")
    if max_cached_size_mb is not None:
        parts.append(f"pinned_max_cached_size_mb:{max_cached_size_mb}")
    torch._C._accelerator_setAllocatorSettings(",".join(parts))
    try:
        yield
    finally:
        torch._C._accelerator_setAllocatorSettings(
            f"pinned_max_round_threshold_mb:{cur_max_round_threshold_mb},pinned_max_cached_size_mb:{cur_max_cached_size_mb}"
        )


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
class TestCachingHostAllocatorConfig(TestCase):
    def setUp(self):
        super().setUp()
        gc.collect()
        torch._C._host_emptyCache()

    def tearDown(self):
        torch._C._host_emptyCache()
        super().tearDown()

    def test_max_round_threshold(self):
        size_bytes = 129 * 1024 * 1024

        with caching_host_allocator_max_round_threshold_and_max_cached_size(128, None):
            t = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
            stats = torch.cuda.host_memory_stats()

            allocated = stats["allocated_bytes.current"]
            self.assertLess(allocated, 256 * 1024 * 1024)
            self.assertGreaterEqual(allocated, size_bytes)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/182111"
    )
    def test_max_cached_size(self):
        size_bytes = 64 * 1024 * 1024

        with caching_host_allocator_max_round_threshold_and_max_cached_size(None, 32):
            t = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
            del t
            gc.collect()

            stats = torch.cuda.host_memory_stats()
            self.assertEqual(stats["allocations.current"], 0)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/182087"
    )
    def test_both_thresholds(self):
        size_bytes = 150 * 1024 * 1024

        with caching_host_allocator_max_round_threshold_and_max_cached_size(128, 256):
            t = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
            stats = torch.cuda.host_memory_stats()

            self.assertLess(stats["allocated_bytes.current"], 256 * 1024 * 1024)
            del t
            gc.collect()

            stats = torch.cuda.host_memory_stats()
            self.assertEqual(stats["allocations.current"], 1)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/182261"
    )
    def test_round_threshold_larger_than_cached_size(self):
        # When round_threshold > cached_size, allocations above the cache
        # limit should be neither rounded up nor cached.
        size_bytes = 100 * 1024 * 1024

        with caching_host_allocator_max_round_threshold_and_max_cached_size(256, 64):
            t = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
            stats = torch.cuda.host_memory_stats()

            # 100 MB is within the 256 MB round threshold but above the
            # 64 MB cache limit — should NOT be rounded to 128 MB.
            allocated = stats["allocated_bytes.current"]
            self.assertGreaterEqual(allocated, size_bytes)
            self.assertLess(allocated, 128 * 1024 * 1024)

            del t
            gc.collect()

            # Block should have been freed, not cached.
            stats = torch.cuda.host_memory_stats()
            self.assertEqual(stats["allocations.current"], 0)

    def test_rounding_past_cache_limit_preserves_reuse(self):
        size_bytes = 5 * 1024 * 1024

        with caching_host_allocator_max_round_threshold_and_max_cached_size(6, 6):
            baseline_bytes = torch.cuda.host_memory_stats()["allocated_bytes.current"]
            first = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
            first_stats = torch.cuda.host_memory_stats()
            del first
            second = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
            second_allocs = torch.cuda.host_memory_stats()["num_host_alloc"]
            del second

        self.assertEqual(
            first_stats["allocated_bytes.current"] - baseline_bytes, size_bytes
        )
        self.assertEqual(second_allocs - first_stats["num_host_alloc"], 0)

    def test_unrounded_bucket_no_undersized_reuse(self):
        # Unrounded requests (above round_threshold) that are still cached
        # (below max_cached_size) share a Log2_64_Ceil bucket despite differing
        # sizes. A later, larger request in the same bucket must not be handed
        # back a smaller cached block, which would overflow the buffer.
        MB = 1024 * 1024
        # 150 MB and 200 MB both map to Log2_64_Ceil bucket 28.
        small = 150 * MB
        large = 200 * MB

        with caching_host_allocator_max_round_threshold_and_max_cached_size(128, 1024):
            a = torch.empty(small, dtype=torch.uint8, pin_memory=True)
            small_ptr = a.data_ptr()
            del a
            gc.collect()

            b = torch.empty(large, dtype=torch.uint8, pin_memory=True)
            # Must not reuse the smaller cached block.
            self.assertNotEqual(b.data_ptr(), small_ptr)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
class TestCachingHostAllocatorCudaGraph(TestCase):
    # As soon as pinned host memory allocated by a private pool is
    # used (by copy_ in this case) during stream capture, it is not
    # recycled until the pool loses its last reference.
    @parametrize("use_cuda_host_register", [True, False])
    def test_pin_memory_no_use(self, use_cuda_host_register):
        # A pinned host memory block cannot be reused if it is not deleted
        with caching_host_allocator_use_host_register(use_cuda_host_register):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                data = torch.empty(8, pin_memory=True)
                data2 = torch.empty(8, pin_memory=True)
            if data.data_ptr() == data2.data_ptr():
                raise AssertionError("data and data2 should have different data_ptr")
            del data2

    @parametrize("use_cuda_host_register", [True, False])
    def test_pin_memory_no_use2(self, use_cuda_host_register):
        # A pinned host memory block can be reused if it is deleted
        # and has never been used by copy_
        with caching_host_allocator_use_host_register(use_cuda_host_register):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                data = torch.randn(8).pin_memory()
                data_ptr = data.data_ptr()
                del data
                data2 = torch.randn(8).pin_memory()
                if data2.data_ptr() != data_ptr:
                    raise AssertionError(
                        "data2 should have same data_ptr as deleted data"
                    )

    @parametrize("use_cuda_host_register", [True, False])
    def test_pin_memory_use(self, use_cuda_host_register):
        # A pinned host memory block cannot be reused if it has been used by copy_
        with caching_host_allocator_use_host_register(use_cuda_host_register):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                data = torch.randn(8).pin_memory()
                data_gpu = torch.randn(8, device="cuda")
                data_gpu.copy_(data, non_blocking=True)
                old_data_ptr = data.data_ptr()
                del data
                data2 = torch.randn(8).pin_memory()
            if data2.data_ptr() == old_data_ptr:
                raise AssertionError(
                    "data2 should have different data_ptr than old_data_ptr"
                )

    @parametrize("use_cuda_host_register", [True, False])
    @parametrize("use_background_threads", [True, False])
    @parametrize(
        "use_memory, delete_memory",
        [(True, True), (True, False), (False, True), (False, False)],
    )
    @skip_background_threads_on_windows
    def test_two_graphs(
        self, use_background_threads, use_cuda_host_register, use_memory, delete_memory
    ):
        # Pinned host memory belongs to private pools, not to
        # graphs. Therefore, using two graphs that share a pool
        # instead of one graph does not change any of our invariants.
        with (
            caching_host_allocator_use_background_threads(use_background_threads),
            caching_host_allocator_use_host_register(use_cuda_host_register),
        ):
            shared_pool = torch.cuda.graph_pool_handle()
            graph1 = torch.cuda.CUDAGraph()
            graph2 = torch.cuda.CUDAGraph()

            with torch.cuda.graph(
                graph1, pool=shared_pool, capture_error_mode="thread_local"
            ):
                data = torch.randn(8).pin_memory()
                if use_memory:
                    data_gpu = torch.randn(8, device="cuda")
                    data_gpu.copy_(data, non_blocking=True)

                old_data_ptr = data.data_ptr()
                if delete_memory:
                    del data

            with torch.cuda.graph(
                graph2, pool=shared_pool, capture_error_mode="thread_local"
            ):
                data2 = torch.randn(8).pin_memory()
                if use_memory:
                    data_gpu = torch.randn(8, device="cuda")
                    data_gpu.copy_(data2, non_blocking=True)

                new_data_ptr = data2.data_ptr()
                if delete_memory:
                    del data2

            if delete_memory and not use_memory:
                if new_data_ptr != old_data_ptr:
                    raise AssertionError("new_data_ptr should equal old_data_ptr")
            else:
                if new_data_ptr == old_data_ptr:
                    raise AssertionError("new_data_ptr should differ from old_data_ptr")

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(
        TEST_WITH_ROCM
        or not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    @parametrize("use_cuda_host_register", [True, False])
    def test_conditional_nodes_release_host_pool(self, use_cuda_host_register):
        # The pinned host allocator keeps its own reference count for the
        # graph's pool, with the same leak as the device allocator (#201567).
        # A pinned block allocated inside a conditional node lands in that pool
        # and is only returned to CUDA once the pool has been released.
        pred = torch.zeros((), device="cuda", dtype=torch.bool)
        x = torch.zeros((), device="cuda")
        with caching_host_allocator_use_host_register(use_cuda_host_register):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g.begin_capture_to_if_node(pred)
                pinned = torch.ones(1024, pin_memory=True)
                x.add_(1.0)
                g.end_capture_to_conditional_node()
            del pinned
            # num_host_free is process-wide, so free whatever the default pool
            # still caches first; only the graph's pool can change it below.
            torch.cuda.synchronize()
            torch._C._host_emptyCache()
            num_host_free = torch.cuda.host_memory_stats()["num_host_free"]
            g.reset()
            torch._C._host_emptyCache()
            self.assertEqual(
                torch.cuda.host_memory_stats()["num_host_free"], num_host_free + 1
            )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @parametrize("use_cuda_host_register", [True, False])
    def test_free_during_global_capture_on_other_thread(self, use_cuda_host_register):
        # Another thread's empty_cache() frees a block while this thread
        # captures in global mode, which forbids unsafe calls on every thread.
        # The free runs in relaxed mode, so it neither fails nor invalidates
        # the capture.
        x = torch.zeros(1, device="cuda")
        with caching_host_allocator_use_host_register(use_cuda_host_register):
            # So that data is a new block, allocated in this mode.
            torch.cuda.synchronize()
            torch._C._host_emptyCache()
            data = torch.empty(1024, pin_memory=True)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode="global"):
                x.add_(1)
                del data
                with ThreadPoolExecutor(1) as executor:
                    executor.submit(torch._C._host_emptyCache).result()
            g.replay()
            self.assertEqual(x.item(), 1)

    def test_unpinned_memory_use(self):
        # Copying between CPU and CUDA tensors during graph capture
        # with unpinned CPU memory should raise an error.
        graph = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(
            RuntimeError,
            "Cannot copy between CPU and CUDA tensors during CUDA graph capture",
        ):
            with torch.cuda.graph(graph):
                data = torch.empty(8)
                data_gpu = torch.randn(8, device="cuda")
                data_gpu.copy_(data, non_blocking=True)

    def test_unpinned_memory_use_device_to_host(self):
        # Copying from CUDA to unpinned CPU during graph capture should also error.
        graph = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(
            RuntimeError,
            "Cannot copy between CPU and CUDA tensors during CUDA graph capture",
        ):
            with torch.cuda.graph(graph):
                data_gpu = torch.randn(8, device="cuda")
                data = torch.empty(8)
                data.copy_(data_gpu, non_blocking=True)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
class TestHostMemPool(TestCase):
    def setUp(self):
        super().setUp()
        # Let pending events complete, so that the host cache is empty.
        torch.cuda.synchronize()
        torch._C._host_emptyCache()

    def tearDown(self):
        torch._C._host_emptyCache()
        super().tearDown()

    @contextlib.contextmanager
    def _record_host_segments(self):
        torch.cuda.memory._record_memory_history(
            "state", context=None, record_pinned_host_memory=True, record_cuda=False
        )
        try:
            yield
        finally:
            torch.cuda.memory._record_memory_history(None)

    def _pool_of(self, t):
        for seg in torch.cuda.memory._snapshot()["host_segments"]:
            if seg["address"] == t.data_ptr():
                return seg["segment_pool_id"]
        self.fail(f"no host segment at {t.data_ptr():#x}")

    def _allocations(self):
        return torch.cuda.host_memory_stats()["allocations.current"]

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "MemPool and memory snapshot not supported")
    def test_id_use_count_and_nesting(self):
        hp = torch.cuda.HostMemPool()
        other = torch.cuda.HostMemPool()
        self.assertEqual(hp.id[0], 0)
        self.assertGreater(hp.id[1], 0)
        ids = {hp.id, other.id, torch.cuda.MemPool().id, torch.cuda.graph_pool_handle()}
        self.assertEqual(len(ids), 4)
        self.assertEqual(hp.use_count(), 1)

        def alloc():
            return torch.empty(1000, pin_memory=True)

        with self._record_host_segments():
            with torch.cuda.use_mem_pool(hp):
                self.assertEqual(hp.use_count(), 2)
                tensors = [alloc()]
                with torch.cuda.use_mem_pool(other):
                    tensors.append(alloc())
                    with torch.cuda.use_mem_pool(hp):
                        self.assertEqual(hp.use_count(), 3)
                        self.assertEqual(other.use_count(), 2)
                        tensors.append(alloc())
                    # Routes end in reverse order only.
                    with self.assertRaisesRegex(RuntimeError, "not the innermost"):
                        torch._C._host_endAllocateCurrentThreadToPool(hp.id)
                    tensors.append(alloc())
                self.assertEqual(hp.use_count(), 2)
                tensors.append(alloc())
            tensors.append(alloc())
            pools = [self._pool_of(t) for t in tensors]
        self.assertEqual(pools, [hp.id, other.id, hp.id, other.id, hp.id, (0, 0)])
        self.assertEqual(hp.use_count(), 1)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "memory snapshot not supported")
    def test_exit_order_is_per_context(self):
        p = torch.cuda.HostMemPool()
        q = torch.cuda.HostMemPool()
        a = torch.cuda.use_mem_pool(p)
        b = torch.cuda.use_mem_pool(q)
        c = torch.cuda.use_mem_pool(p)
        for ctx in (a, b, c):
            ctx.__enter__()
        # c, the innermost context, uses the same pool as a, yet a cannot exit.
        with self.assertRaisesRegex(RuntimeError, "reverse order"):
            a.__exit__(None, None, None)
        with self._record_host_segments():
            t = torch.empty(1000, pin_memory=True)
            self.assertEqual(self._pool_of(t), p.id)
        self.assertEqual(p.use_count(), 3)
        for ctx in (c, b, a):
            ctx.__exit__(None, None, None)
        self.assertEqual(p.use_count(), 1)
        self.assertEqual(q.use_count(), 1)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "memory snapshot not supported")
    def test_routes_current_thread_only(self):
        hp = torch.cuda.HostMemPool()
        tensors = {}

        def alloc():
            return torch.empty(1000, pin_memory=True)

        with (
            self._record_host_segments(),
            ThreadPoolExecutor(max_workers=1) as bystander,
        ):
            # Start the bystander thread before entering the pool.
            bystander.submit(lambda: None).result(timeout=60)
            with torch.cuda.use_mem_pool(hp):
                tensors["bystander"] = bystander.submit(alloc).result(timeout=60)
                tensors["routed"] = alloc()
                tensors["d2h"] = torch.ones(1000, device="cuda").to(
                    "cpu", non_blocking=True
                )
                with ThreadPoolExecutor(max_workers=1) as spawned:
                    tensors["spawned"] = spawned.submit(alloc).result(timeout=60)
            tensors["after"] = alloc()
            torch.cuda.synchronize()
            self.assertEqual(self._pool_of(tensors["routed"]), hp.id)
            self.assertEqual(self._pool_of(tensors["d2h"]), hp.id)
            for name in ("bystander", "spawned", "after"):
                self.assertEqual(self._pool_of(tensors[name]), (0, 0))

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "memory snapshot not supported")
    def test_threads_share_pool(self):
        hp = torch.cuda.HostMemPool()
        num_threads = 4
        barrier = threading.Barrier(num_threads, timeout=60)

        def worker(i):
            with torch.cuda.use_mem_pool(hp):
                t = torch.empty(1000 * (i + 1), pin_memory=True)
                barrier.wait()
                use_count = hp.use_count()
                barrier.wait()
            return t, use_count

        with (
            self._record_host_segments(),
            ThreadPoolExecutor(max_workers=num_threads) as executor,
        ):
            futures = [executor.submit(worker, i) for i in range(num_threads)]
            results = [f.result(timeout=120) for f in futures]
            for t, _ in results:
                self.assertEqual(self._pool_of(t), hp.id)
        self.assertEqual([c for _, c in results], [1 + num_threads] * num_threads)
        self.assertEqual(hp.use_count(), 1)

        # Blocks freed on this thread go back to the pool, not to the default one.
        first_ptr = results[0][0].data_ptr()
        ptrs = {t.data_ptr() for t, _ in results}
        del t, results, futures
        with torch.cuda.use_mem_pool(hp):
            again = torch.empty(1000, pin_memory=True)
        outside = torch.empty(1000, pin_memory=True)
        self.assertEqual(again.data_ptr(), first_ptr)
        self.assertNotIn(outside.data_ptr(), ptrs)

    def test_exception_ends_route(self):
        hp = torch.cuda.HostMemPool()
        with self.assertRaisesRegex(ValueError, "boom"):
            with torch.cuda.use_mem_pool(hp):
                raise ValueError("boom")
        self.assertEqual(hp.use_count(), 1)
        with self.assertRaisesRegex(RuntimeError, "not the innermost"):
            torch._C._host_endAllocateCurrentThreadToPool(hp.id)

    def test_wrong_pool_type(self):
        hp = torch.cuda.HostMemPool()
        with self.assertRaisesRegex(ValueError, "device does not apply"):
            torch.cuda.use_mem_pool(hp, device=0)
        with self.assertRaisesRegex(TypeError, "cannot be used as a graph"):
            torch.cuda.graph(torch.cuda.CUDAGraph(), pool=hp)

    @parametrize("use_background_threads", [True, False])
    @skip_background_threads_on_windows
    def test_pending_copy_delays_reuse(self, use_background_threads):
        hp = torch.cuda.HostMemPool()
        gpu = torch.zeros(1000, device="cuda")
        with (
            caching_host_allocator_use_background_threads(use_background_threads),
            torch.cuda.use_mem_pool(hp),
        ):
            buf = torch.ones(1000).pin_memory()
            ptr = buf.data_ptr()
            torch.cuda._sleep(int(1000 * get_cycles_per_ms()))  # delay the copy by 1s
            gpu.copy_(buf, non_blocking=True)
            del buf
            other = torch.empty(1000, pin_memory=True)
            self.assertNotEqual(other.data_ptr(), ptr)
            torch.cuda.synchronize()
            again = torch.empty(1000, pin_memory=True)
            self.assertEqual(again.data_ptr(), ptr)
        self.assertEqual(gpu, torch.ones(1000, device="cuda"))

    @parametrize("use_cuda_host_register", [True, False])
    def test_del_frees_cached_blocks(self, use_cuda_host_register):
        with caching_host_allocator_use_host_register(use_cuda_host_register):
            baseline = self._allocations()
            hp = torch.cuda.HostMemPool()
            gpu = torch.zeros(1000, device="cuda")
            with torch.cuda.use_mem_pool(hp):
                live = torch.empty(1000, pin_memory=True)
                copied = torch.ones(1000).pin_memory()
                cached = [
                    torch.empty(1000 * (i + 1), pin_memory=True) for i in range(3)
                ]
            del cached
            # A live pool keeps its cache.
            torch.accelerator.empty_host_cache()
            self.assertEqual(self._allocations(), baseline + 5)
            torch.cuda._sleep(int(1000 * get_cycles_per_ms()))  # delay the copy by 1s
            gpu.copy_(copied, non_blocking=True)
            del copied
            # Deleting the pool frees its cached blocks at once. The block of a
            # live tensor and the one a copy still reads stay.
            del hp
            self.assertEqual(self._allocations(), baseline + 2)
            live.fill_(7)
            self.assertEqual(live.sum().item(), 7000)
            # They wait for a later empty_host_cache().
            del live
            self.assertEqual(self._allocations(), baseline + 2)
            torch.cuda.synchronize()
            torch.accelerator.empty_host_cache()
            self.assertEqual(self._allocations(), baseline)
        self.assertEqual(gpu, torch.ones(1000, device="cuda"))

    def test_scope_outlives_thread(self):
        hp = torch.cuda.HostMemPool()

        def scope():
            with torch.cuda.use_mem_pool(hp):
                yield

        # The scope is entered on a thread that exits before the scope ends.
        gen = scope()
        thread = threading.Thread(target=next, args=(gen,))
        thread.start()
        thread.join()
        # The thread's route ends when the native thread finishes, which can be
        # just after join() returns.
        deadline = time.monotonic() + 60
        while hp.use_count() != 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(hp.use_count(), 1)
        # Ending the scope on this thread leaves this thread's own route alone.
        with torch.cuda.use_mem_pool(hp):
            with self.assertRaisesRegex(RuntimeError, "thread that entered them"):
                gen.close()
            self.assertEqual(hp.use_count(), 2)
        self.assertEqual(hp.use_count(), 1)

    def test_reserve_segment_not_used(self):
        script = """
import torch
size = 16 << 20
first = torch.empty(1000, pin_memory=True)  # the start of the reserve segment
start = first.data_ptr()
pool = torch.cuda.HostMemPool()
with torch.cuda.use_mem_pool(pool):
    in_pool = torch.empty(1000, pin_memory=True)
default = torch.empty(1000, pin_memory=True)
print(start <= default.data_ptr() < start + size, start <= in_pool.data_ptr() < start + size)
"""
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "pinned_reserve_segment_size_mb:16"
        out = subprocess.check_output([sys.executable, "-c", script], env=env)
        self.assertEqual(out.decode().strip().splitlines()[-1], "True False")

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "memory snapshot not supported")
    def test_innermost_scope_wins(self):
        # The same rule as use_mem_pool: the newest of the capture and the
        # thread's pool context takes the capturing stream.
        hp = torch.cuda.HostMemPool()
        side_stream = torch.cuda.Stream()
        with self._record_host_segments():
            with torch.cuda.use_mem_pool(hp):
                cached = torch.empty(1000, pin_memory=True)
                cached_ptr = cached.data_ptr()
                del cached
                g = torch.cuda.CUDAGraph()
                # Capture begun inside the context: the capture wins.
                with torch.cuda.graph(g, capture_error_mode="thread_local"):
                    captured = torch.empty(1000, pin_memory=True)
                    with torch.cuda.stream(side_stream):
                        side = torch.empty(1000, pin_memory=True)
            self.assertEqual(self._pool_of(captured), g.pool())
            self.assertEqual(self._pool_of(side), hp.id)
            self.assertEqual(side.data_ptr(), cached_ptr)
            del side

            # Context entered inside the capture: the context wins, and the
            # graph keeps the pool, as with use_mem_pool.
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2, capture_error_mode="thread_local"):
                with torch.cuda.use_mem_pool(hp):
                    captured2 = torch.empty(1000, pin_memory=True)
            self.assertEqual(self._pool_of(captured2), hp.id)
            self.assertEqual(captured2.data_ptr(), cached_ptr)
        self.assertEqual(hp.use_count(), 2)  # the pool object and g2
        allocations = self._allocations()
        del captured2, hp
        self.assertEqual(self._allocations(), allocations)
        g2.reset()
        torch.accelerator.empty_host_cache()
        self.assertEqual(self._allocations(), allocations - 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "memory snapshot not supported")
    @parametrize("use_cuda_host_register", [True, False])
    def test_side_stream_alloc_during_global_capture(self, use_cuda_host_register):
        # A capture begun inside the context takes only the capturing stream:
        # pinned allocations on another stream of this thread still go to the
        # pool. There, querying a block's event and allocating a new block are
        # unsafe calls under a global-mode capture, so they run relaxed.
        hp = torch.cuda.HostMemPool()
        gpu = torch.zeros(1000, device="cuda")
        x = torch.zeros(1, device="cuda")
        side_stream = torch.cuda.Stream()
        with (
            caching_host_allocator_use_host_register(use_cuda_host_register),
            self._record_host_segments(),
        ):
            with torch.cuda.use_mem_pool(hp):
                used = torch.ones(1000, pin_memory=True)
                gpu.copy_(used, non_blocking=True)  # the block gets an event
                del used
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    x.add_(1)
                    with torch.cuda.stream(side_stream):
                        queried = torch.empty(1000, pin_memory=True)
                        new = torch.empty(100000, pin_memory=True)
            self.assertEqual(self._pool_of(queried), hp.id)
            self.assertEqual(self._pool_of(new), hp.id)
        g.replay()
        self.assertEqual(x.item(), 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_del_during_capture_frees(self):
        hp = torch.cuda.HostMemPool()
        with torch.cuda.use_mem_pool(hp):
            torch.empty(1000, pin_memory=True)
        allocations = self._allocations()
        x = torch.zeros(1, device="cuda")
        g = torch.cuda.CUDAGraph()
        # The free runs in relaxed mode, so it does not break the global-mode
        # capture of this same thread.
        with torch.cuda.graph(g):
            x.add_(1)
            del hp
            self.assertEqual(self._allocations(), allocations - 1)
        g.replay()
        self.assertEqual(x.item(), 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "private device pools not supported")
    def test_not_a_graph_pool(self):
        hp = torch.cuda.HostMemPool()
        g = torch.cuda.CUDAGraph()
        x = torch.zeros(1, device="cuda")
        with torch.cuda.stream(torch.cuda.Stream()):
            with self.assertRaisesRegex(RuntimeError, "belongs to a HostMemPool"):
                g.capture_begin(pool=hp.id)
            # The rejected call left the graph as it was.
            g.capture_begin()
            x.add_(1)
            g.capture_end()
        g.replay()
        self.assertEqual(x.item(), 1)
        self.assertEqual(hp.use_count(), 1)

        # It also left no device allocator route to the pool.
        device = torch.cuda.current_device()
        torch._C._cuda_beginAllocateCurrentThreadToPool(device, hp.id)
        torch._C._cuda_endAllocateToPool(device, hp.id)
        torch._C._cuda_releasePool(device, hp.id)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_capture_used_block_freed_after_reset(self):
        gpu = torch.zeros(1000, device="cuda")
        baseline = self._allocations()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            used = torch.ones(1000).pin_memory()
            gpu.copy_(used, non_blocking=True)
        g.replay()
        torch.cuda.synchronize()
        del used
        g.reset()
        torch.accelerator.empty_host_cache()
        self.assertEqual(self._allocations(), baseline)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_shared_pool_keeps_capture_blocks_until_last_reset(self):
        handle = torch.cuda.graph_pool_handle()
        gpus = [torch.zeros(1000, device="cuda") for _ in range(3)]
        baseline = self._allocations()
        graphs = [torch.cuda.CUDAGraph() for _ in range(3)]
        for g, gpu, value in zip(graphs[:2], gpus, (1.0, 2.0)):
            with torch.cuda.graph(g, pool=handle, capture_error_mode="thread_local"):
                used = torch.full((1000,), value).pin_memory()
                gpu.copy_(used, non_blocking=True)
            del used
        graphs[0].reset()
        # A new capture into the pool must not take the block graphs[1] reads.
        g = graphs[2]
        with torch.cuda.graph(g, pool=handle, capture_error_mode="thread_local"):
            bufs = [torch.full((1000,), 9.0).pin_memory() for _ in range(2)]
            gpus[2].copy_(bufs[0], non_blocking=True)
        del bufs
        graphs[1].replay()
        torch.cuda.synchronize()
        self.assertEqual(gpus[1], torch.full_like(gpus[1], 2.0))
        graphs[1].reset()
        graphs[2].reset()
        torch.accelerator.empty_host_cache()
        self.assertEqual(self._allocations(), baseline)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_capture_does_not_retain_released_pool(self):
        # g1.reset() releases mp's host pool, which stays around while kept
        # lives. A capture that then uses mp must not take a reference on it.
        mp = torch.cuda.MemPool()
        baseline = self._allocations()
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, pool=mp.id, capture_error_mode="thread_local"):
            kept = torch.empty(1000, pin_memory=True)
        g1.reset()
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2, capture_error_mode="thread_local"):
            with torch.cuda.use_mem_pool(mp):
                torch.ones(1, device="cuda")
        g2.reset()
        del kept
        torch.accelerator.empty_host_cache()
        self.assertEqual(self._allocations(), baseline)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_loader_thread_during_global_capture(self):
        # A thread inside a pool queries events and allocates while another
        # thread captures in the default (global) mode.
        hp = torch.cuda.HostMemPool()
        gpu = torch.empty(1000, device="cuda")
        loader_stream = torch.cuda.Stream()
        started, finished = threading.Event(), threading.Event()
        errors = []

        def loader():
            started.wait()
            try:
                with torch.cuda.use_mem_pool(hp):
                    buf = torch.ones(1000).pin_memory()
                    with torch.cuda.stream(loader_stream):
                        torch.cuda._sleep(int(100 * get_cycles_per_ms()))
                        gpu.copy_(buf, non_blocking=True)
                    del buf
                    torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)
            except Exception as e:
                errors.append(e)
            finished.set()

        thread = threading.Thread(target=loader)
        thread.start()
        x = torch.zeros(1, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x.add_(1)
            started.set()
            finished.wait(timeout=60)
        thread.join()
        self.assertEqual(errors, [])
        g.replay()
        self.assertEqual(x.item(), 1)

    def _host_alloc_pool(self, alloc_calls, free_calls, free_errors):
        from cuda.bindings import runtime

        def alloc(size):
            err, ptr = runtime.cudaHostAlloc(size, runtime.cudaHostAllocDefault)
            if err != runtime.cudaError_t.cudaSuccess:
                return None
            alloc_calls.append((int(ptr), size))
            return int(ptr)

        # An exception in the free callback is only a warning.
        def free(ptr, size):
            free_calls.append((ptr, size))
            (err,) = runtime.cudaFreeHost(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                free_errors.append(err)

        return torch.cuda.HostMemPool.from_py_allocator(alloc, free)

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "memory snapshot not supported")
    @requires_cuda_python_bindings
    def test_allocator(self):
        alloc_calls, free_calls, free_errors = [], [], []
        hp = self._host_alloc_pool(alloc_calls, free_calls, free_errors)
        self.assertEqual(alloc_calls, [])
        with self._record_host_segments():
            with torch.cuda.use_mem_pool(hp):
                t = torch.empty(1000, pin_memory=True)
                # Reuses the cached block.
                del t
                t = torch.empty(1000, pin_memory=True)
            self.assertEqual(self._pool_of(t), hp.id)
        outside = torch.empty(1000, pin_memory=True)
        self.assertTrue(t.is_pinned())
        self.assertEqual(len(alloc_calls), 1)
        ptr, size = alloc_calls[0]
        self.assertEqual(t.data_ptr(), ptr)
        self.assertGreaterEqual(size, t.nbytes)
        self.assertNotEqual(outside.data_ptr(), ptr)

        gpu = torch.arange(1000, dtype=torch.float, device="cuda")
        t.copy_(gpu, non_blocking=True)
        torch.cuda.synchronize()
        self.assertEqual(t, gpu.cpu())

        del t
        torch.cuda.synchronize()
        self.assertEqual(free_calls, [])
        del hp
        self.assertEqual(free_calls, [(ptr, size)])
        self.assertEqual(free_errors, [])

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @requires_cuda_python_bindings
    def test_allocator_during_capture(self):
        # The callbacks run in relaxed mode, so they do not break the
        # global-mode capture of this same thread.
        alloc_calls, free_calls, free_errors = [], [], []
        hp = self._host_alloc_pool(alloc_calls, free_calls, free_errors)
        x = torch.zeros(1, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x.add_(1)
            with torch.cuda.use_mem_pool(hp):
                t = torch.empty(1000, pin_memory=True)
        self.assertEqual([p for p, _ in alloc_calls], [t.data_ptr()])
        del t, hp
        self.assertEqual(free_calls, [])  # g keeps the pool
        g.replay()
        self.assertEqual(x.item(), 1)
        g.reset()
        self.assertEqual(free_calls, alloc_calls)
        self.assertEqual(free_errors, [])

    @parametrize("device", ["cpu", "cuda"])
    def test_allocator_must_return_pinned_memory(self, device):
        # Pageable host memory and device memory are given back and rejected.
        live = {}

        def alloc(size):
            buf = torch.empty(size, dtype=torch.uint8, device=device)
            live[buf.data_ptr()] = buf
            return buf.data_ptr()

        def free(ptr, size):
            del live[ptr]

        hp = torch.cuda.HostMemPool.from_py_allocator(alloc, free)
        with torch.cuda.use_mem_pool(hp):
            with self.assertRaisesRegex(RuntimeError, "not pinned host memory"):
                torch.empty(1000, pin_memory=True)
        self.assertEqual(live, {})

    def test_allocator_failure(self):
        hp = torch.cuda.HostMemPool.from_py_allocator(
            lambda size: None, lambda ptr, size: None
        )
        with torch.cuda.use_mem_pool(hp):
            with self.assertRaisesRegex(RuntimeError, "failed to allocate"):
                torch.empty(1000, pin_memory=True)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
class TestMemPool(TestCase):
    def tearDown(self):
        super().tearDown()
        _check_allocator_settings_on_tear_down(self)

    def _setup_mempool_limited_memory_test(self, additional_allowed_memory_in_mb):
        device = torch.device("cuda:0")

        self.init_fraction = torch.cuda.get_per_process_memory_fraction()
        torch.cuda.memory.empty_cache()
        mb = 1024 * 1024
        _, all_memory = torch.cuda.memory.mem_get_info(device)
        pre_reserved = torch.cuda.memory_reserved(device)
        total_allowed = additional_allowed_memory_in_mb * mb + pre_reserved
        fraction_allowed = total_allowed / all_memory
        torch.cuda.memory.set_per_process_memory_fraction(fraction_allowed, device)

        dtype = torch.int8
        return device, dtype

    def _teardown_mempool_limited_memory_test(self):
        torch.cuda.memory.empty_cache()
        torch.cuda.memory.set_per_process_memory_fraction(self.init_fraction)

    def test_mempool_id(self):
        pool1 = torch.cuda.graph_pool_handle()
        pool2 = torch.cuda.MemPool().id

        # first value of id in a user created pool is always zero
        self.assertEqual(pool1[0] == 0, pool2[0] == 0)

        # each call to torch.cuda.graph_pool_handle() or torch.cuda.MemPool()
        # increments the id
        self.assertTrue(abs(pool2[1] - pool1[1]) > 0)

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    def test_use_mem_pool_device_on_entry(self):
        # With device=None, the context routes the device current on entry.
        pool = torch.cuda.MemPool()
        ctx = torch.cuda.use_mem_pool(pool)
        with torch.cuda.device(1):
            with ctx:
                x = torch.empty(1024, device="cuda")
        self.assertEqual(x.device.index, 1)
        self.assertEqual([s["device"] for s in pool.snapshot()], [1])

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    def test_use_mem_pool_reentered_on_other_device(self):
        pool = torch.cuda.MemPool()
        ctx = torch.cuda.use_mem_pool(pool)
        with torch.cuda.device(0), ctx:
            with torch.cuda.device(1), ctx:
                pass
        # Both routes ended, so these go to the default pool.
        torch.empty(1024, device="cuda:0")
        torch.empty(1024, device="cuda:1")
        self.assertEqual(pool.snapshot(), [])

    def test_memory_snapshot_preserves_argument_references(self):
        # Run in a subprocess since a refcount underflow can corrupt the interpreter.
        script = """
import sys
import torch

a, b = int("1000000"), int("1000001")
for args in ((a, b), (a, b, False)):
    before = sys.getrefcount(a), sys.getrefcount(b)
    torch._C._cuda_memorySnapshot(args)
    after = sys.getrefcount(a), sys.getrefcount(b)
    if after != before:
        sys.exit(f"{len(args)}-tuple: refcounts changed from {before} to {after}")
"""
        cmd = [sys.executable, "-c", script]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    @unittest.skipUnless(TEST_CUDAMALLOCASYNC, "requires cudaMallocAsync")
    def test_mempool_cudamallocasync(self):
        pool = torch.cuda.MemPool(use_on_oom=False, no_split=True)
        self.assertEqual(pool.use_count(), 1)
        for _ in range(2):
            with torch.cuda.use_mem_pool(pool):
                self.assertEqual(pool.use_count(), 2)
                x = torch.ones(4, device="cuda")
            self.assertEqual(pool.use_count(), 1)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            y = x + 1
        self.assertEqual(pool.use_count(), 1)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(y, torch.full((4,), 2.0, device="cuda")))
        g.reset()
        self.assertEqual(pool.use_count(), 1)

    @serialTest()
    @unittest.skipUnless(TEST_CUDAMALLOCASYNC, "requires cudaMallocAsync")
    def test_mempool_cudamallocasync_custom_allocator(self):
        allocator, dummy_allocator = self.get_dummy_allocator(check_vars=True)
        alloc_lib = ctypes.CDLL(dummy_allocator)
        called_dummy_alloc = ctypes.c_int.in_dll(alloc_lib, "called_dummy_alloc")
        called_dummy_free = ctypes.c_int.in_dll(alloc_lib, "called_dummy_free")
        called_dummy_alloc.value = 0
        called_dummy_free.value = 0
        pool = None
        x = None
        try:
            pool = torch.cuda.MemPool(
                allocator.allocator(), use_on_oom=False, no_split=True
            )
            self.assertEqual(pool.use_count(), 1)
            with torch.cuda.use_mem_pool(pool):
                self.assertEqual(pool.use_count(), 2)
                x = torch.ones(4, device="cuda")
            self.assertEqual(pool.use_count(), 1)
            self.assertEqual(x.numel(), 4)
            self.assertEqual(called_dummy_alloc.value, 0)
        finally:
            x = None
            pool = None
            torch.cuda.synchronize()
            final_dummy_alloc = called_dummy_alloc.value
            final_dummy_free = called_dummy_free.value
            called_dummy_alloc.value = 0
            called_dummy_free.value = 0
        self.assertEqual(final_dummy_alloc, 0)
        self.assertEqual(final_dummy_free, 0)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "already running under cudaMallocAsync")
    @unittest.skipIf(TEST_WITH_ROCM, "hipMallocAsync path not validated")
    def test_mempool_cudamallocasync_subprocess(self):
        env = os.environ.copy()
        env["PYTORCH_ALLOC_CONF"] = "backend:cudaMallocAsync"
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        torch_parent = os.path.dirname(os.path.dirname(torch.__file__))
        env["PYTHONPATH"] = os.pathsep.join(
            dict.fromkeys(filter(None, [torch_parent, *sys.path]))
        )
        module = os.path.splitext(os.path.basename(__file__))[0]
        tests = [
            f"{module}.TestMemPool.test_mempool_cudamallocasync",
            f"{module}.TestMemPool.test_mempool_cudamallocasync_custom_allocator",
        ]
        child_code = (
            "import sys, unittest; "
            "sys.modules['torchvision'] = None; "
            "import torch; "
            "assert torch.cuda.get_allocator_backend() == 'cudaMallocAsync'; "
            f"suite = unittest.defaultTestLoader.loadTestsFromNames({tests!r}); "
            "result = unittest.TextTestRunner(verbosity=2).run(suite); "
            "raise SystemExit(0 if result.wasSuccessful() else 1)"
        )
        subprocess.check_call(
            [sys.executable, "-S", "-c", child_code],
            env=env,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            timeout=600,
        )

    @unittest.skipIf(
        TEST_CUDAMALLOCASYNC, "setContextRecorder not supported by CUDAMallocAsync"
    )
    def test_pool_id_in_snapshot(self):
        try:
            torch.cuda.memory.empty_cache()
            torch.cuda.memory._record_memory_history("all")

            pool = torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(pool):
                x = torch.rand(64, device="cuda")

            ss = torch.cuda.memory._snapshot()

            # segment_pool_id should match the MemPool id
            found_segment = False
            for seg in ss["segments"]:
                if seg["segment_pool_id"] == pool.id:
                    found_segment = True
                    break
            self.assertTrue(found_segment)

            # trace entries for this allocation should carry pool_id
            found_trace = False
            for trace in ss["device_traces"]:
                for te in trace:
                    if "pool_id" not in te:
                        continue
                    if te["pool_id"] == pool.id and te["action"] == "alloc":
                        found_trace = True
                        break
            self.assertTrue(found_trace)

            del x
        finally:
            torch.cuda.memory._record_memory_history(None)

    def get_dummy_allocator(self, check_vars):
        dummy_allocator_source_vars = """
        #include <torch/extension.h>
        #include <ATen/cuda/Exceptions.h>
        #include <cuda_runtime_api.h>

        extern "C" {
            C10_EXPORT int called_dummy_alloc = 0;
            C10_EXPORT int called_dummy_free = 0;

            // Note that windows needs __declspec(dllexport): https://stackoverflow.com/a/24575865
            C10_EXPORT void* dummy_alloc(size_t size, int device, void* stream) {
            called_dummy_alloc = 123;
            void* ptr;
            C10_CUDA_CHECK(cudaMallocManaged(&ptr, size));
            return ptr;
            }

            C10_EXPORT void dummy_free(void* ptr, size_t size, int device, void* stream) {
            called_dummy_free = 321;
            C10_CUDA_CHECK(cudaFree(ptr));
            }
        }
        """
        dummy_allocator_source_no_vars = """
        #include <torch/extension.h>
        #include <ATen/cuda/Exceptions.h>
        #include <cuda_runtime_api.h>

        extern "C" {
          // Note that windows needs __declspec(dllexport): https://stackoverflow.com/a/24575865
          C10_EXPORT void* dummy_alloc(size_t size, int device, void* stream) {
            void* ptr;
            C10_CUDA_CHECK(cudaMallocManaged(&ptr, size));
            return ptr;
          }

          C10_EXPORT void dummy_free(void* ptr, size_t size, int device, void* stream) {
            C10_CUDA_CHECK(cudaFree(ptr));
          }
        }
        """

        from torch.utils.cpp_extension import load_inline

        dummy_allocator_libname = "dummy_allocator"
        dummy_allocator = load_inline(
            name=dummy_allocator_libname,
            cpp_sources=dummy_allocator_source_vars
            if check_vars
            else dummy_allocator_source_no_vars,
            is_python_module=False,
            keep_intermediates=False,
            verbose=True,
            with_cuda=True,
        )
        allocator = torch.cuda.memory.CUDAPluggableAllocator(
            dummy_allocator,
            "dummy_alloc",
            "dummy_free",
        )
        return allocator, dummy_allocator

    def get_throwing_free_allocator(self):
        source = r"""
        #include <torch/extension.h>
        #include <cuda_runtime_api.h>
        #include <stdexcept>

        void check_cuda(cudaError_t error) {
          if (error != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(error));
          }
        }

        extern "C" {
          C10_EXPORT void* throwing_free_alloc(
              size_t size, int device, void* stream) {
            void* ptr;
            check_cuda(cudaMalloc(&ptr, size));
            return ptr;
          }

          C10_EXPORT void throwing_free(
              void* ptr, size_t size, int device, void* stream) {
            check_cuda(cudaFree(ptr));
            throw std::runtime_error("custom free sentinel");
          }
        }
        """

        from torch.utils.cpp_extension import load_inline

        allocator_library = load_inline(
            name="throwing_free_allocator",
            cpp_sources=source,
            is_python_module=False,
            keep_intermediates=False,
            verbose=True,
            with_cuda=True,
        )
        allocator = torch.cuda.memory.CUDAPluggableAllocator(
            allocator_library,
            "throwing_free_alloc",
            "throwing_free",
        )
        return allocator

    def get_device_only_vmm_allocator(self):
        # Maps memory for the device only, like ncclMemAlloc with cuMem enabled,
        # so the host cannot dereference it even on large-BAR devices.
        source = r"""
        #include <torch/extension.h>
        #include <hip/hip_runtime.h>
        #include <mutex>
        #include <unordered_map>

        #define VMM_CHECK(expr) TORCH_CHECK((expr) == hipSuccess, #expr)

        namespace {
        std::mutex mutex;
        std::unordered_map<void*, std::pair<hipMemGenericAllocationHandle_t, size_t>> mappings;
        }

        extern "C" {
          C10_EXPORT void* vmm_alloc(size_t size, int device, void* stream) {
            hipMemAllocationProp prop{};
            prop.type = hipMemAllocationTypePinned;
            prop.location.type = hipMemLocationTypeDevice;
            prop.location.id = device;
            size_t granularity = 0;
            VMM_CHECK(hipMemGetAllocationGranularity(
                &granularity, &prop, hipMemAllocationGranularityMinimum));
            size_t padded = (size + granularity - 1) / granularity * granularity;
            hipMemGenericAllocationHandle_t handle;
            VMM_CHECK(hipMemCreate(&handle, padded, &prop, 0));
            void* ptr = nullptr;
            VMM_CHECK(hipMemAddressReserve(&ptr, padded, granularity, nullptr, 0));
            VMM_CHECK(hipMemMap(ptr, padded, 0, handle, 0));
            hipMemAccessDesc desc{};
            desc.location = prop.location;
            desc.flags = hipMemAccessFlagsProtReadWrite;
            VMM_CHECK(hipMemSetAccess(ptr, padded, &desc, 1));
            std::lock_guard<std::mutex> guard(mutex);
            mappings[ptr] = {handle, padded};
            return ptr;
          }

          C10_EXPORT void vmm_free(void* ptr, size_t size, int device, void* stream) {
            std::lock_guard<std::mutex> guard(mutex);
            auto [handle, padded] = mappings.at(ptr);
            mappings.erase(ptr);
            VMM_CHECK(hipMemUnmap(ptr, padded));
            VMM_CHECK(hipMemRelease(handle));
            VMM_CHECK(hipMemAddressFree(ptr, padded));
          }
        }
        """

        from torch.utils.cpp_extension import load_inline

        allocator_library = load_inline(
            name="device_only_vmm_allocator",
            cpp_sources=source,
            is_python_module=False,
            keep_intermediates=False,
            verbose=True,
            with_cuda=True,
        )
        return torch.cuda.memory.CUDAPluggableAllocator(
            allocator_library, "vmm_alloc", "vmm_free"
        )

    @unittest.skipIf(not TEST_WITH_ROCM, "large-BAR direct scalar read is ROCm-only")
    @serialTest()
    def test_mempool_custom_allocator_item(self):
        pool = torch.cuda.MemPool(self.get_device_only_vmm_allocator().allocator())
        with torch.cuda.use_mem_pool(pool):
            x = torch.arange(16, device="cuda", dtype=torch.float)
        self.assertEqual(x[-1].item(), 15.0)
        del x
        del pool

    def test_mempool_empty_cache(self):
        torch.cuda.empty_cache()
        pool = torch.cuda.MemPool()
        x = torch.empty(1024, 1024, device="cuda")

        with torch.cuda.use_mem_pool(pool):
            y = torch.empty(1024, 1024, device="cuda")

        del y
        del x
        del pool
        segments = torch.cuda.memory._snapshot()["segments"]
        self.assertTrue(len(segments) > 0, "expected more than one segment")

    @serialTest()
    def test_mempool_empty_cache_inactive(self):
        torch.cuda.empty_cache()
        allocator, dummy_allocator = self.get_dummy_allocator(check_vars=True)
        alloc_lib = ctypes.CDLL(dummy_allocator)
        called_dummy_alloc = ctypes.c_int.in_dll(alloc_lib, "called_dummy_alloc")
        called_dummy_free = ctypes.c_int.in_dll(alloc_lib, "called_dummy_free")
        self.assertEqual(called_dummy_alloc.value, 0)
        self.assertEqual(called_dummy_free.value, 0)

        def f():
            pool = torch.cuda.MemPool(allocator.allocator())

            # allocate memory with ncclMemAlloc
            with torch.cuda.use_mem_pool(pool):
                x = torch.arange(1024 * 1024 * 2, device="cuda")
            # Note: pool will be destroyed upon function return, but x, which
            # was allocated via the pool is still alive.
            return x

        x = f()
        self.assertEqual(called_dummy_alloc.value, 123)
        self.assertEqual(called_dummy_free.value, 0)

        del x
        torch.cuda.empty_cache()
        self.assertEqual(called_dummy_free.value, 321)

        # reset dummy allocator indicator variables because they are global
        called_dummy_free.value = 0
        called_dummy_alloc.value = 0

    @serialTest()
    def test_mempool_with_allocator(self):
        pool = torch.cuda.MemPool()

        allocator, dummy_allocator = self.get_dummy_allocator(check_vars=True)

        pool = torch.cuda.MemPool(allocator.allocator())

        # pool's use count should be 1 at this point as MemPool object
        # holds a reference
        self.assertEqual(pool.use_count(), 1)

        # no allocations happened yet, so called_dummy_alloc and
        # called_dummy_free should be 0
        alloc_lib = ctypes.CDLL(dummy_allocator)
        called_dummy_alloc = ctypes.c_int.in_dll(alloc_lib, "called_dummy_alloc")
        called_dummy_free = ctypes.c_int.in_dll(alloc_lib, "called_dummy_free")
        self.assertEqual(called_dummy_alloc.value, 0)
        self.assertEqual(called_dummy_free.value, 0)

        nelem_1mb = 1024 * 1024 // 4

        with torch.cuda.use_mem_pool(pool):
            out_0 = torch.randn(nelem_1mb, device="cuda")

            # pool's use count should be 2 at this point as use_mem_pool
            # holds a reference
            self.assertEqual(pool.use_count(), 2)

        # pool's use count should be back to 1 at this point as use_mem_pool
        # released its reference
        self.assertEqual(pool.use_count(), 1)

        # called_dummy_alloc should be 123 if dummy_alloc was used to allocate
        # out tensor
        self.assertEqual(called_dummy_alloc.value, 123)

        out_non_pool = torch.empty(nelem_1mb, device="cuda")

        with torch.cuda.use_mem_pool(pool):
            # pool should have 1 segment since we made a small allocation (1 MB)
            # above and so the CUDACachingAllocator packed it into a 2 MB buffer
            self.assertEqual(len(pool.snapshot()), 1)

            out_1 = torch.randn(nelem_1mb, device="cuda")

            # pool should still have 1 segment since we made another small allocation
            # (1 MB) that got packed into the existing 2 MB buffer
            self.assertEqual(len(pool.snapshot()), 1)

            out_2 = torch.randn(nelem_1mb, device="cuda")

            # pool now should have 2 segments since the CUDACachingAllocator had
            # to make a new 2 MB buffer to accommodate out_2
            self.assertEqual(len(pool.snapshot()), 2)

        self.assertEqual(len(pool.snapshot()), 2)

        del out_0, out_1, out_2

        # pool's destructor calls emptyCache()
        del pool

        # called_dummy_free should be 321 if dummy_free was used to deallocate
        # out tensor
        self.assertEqual(called_dummy_free.value, 321)

        # reset dummy allocator indicator variables because they are global
        called_dummy_free.value = 0
        called_dummy_alloc.value = 0

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @parametrize("limit_before_allocator", [False, True])
    @serialTest()
    def test_mempool_allocator_failure_message(self, limit_before_allocator):
        alloc_calls = 0

        @ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def alloc(size, device, stream):
            nonlocal alloc_calls
            alloc_calls += 1
            return None

        @ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def free(ptr, size, device, stream):
            pass

        allocator = torch._C._cuda_customAllocator(
            ctypes.cast(alloc, ctypes.c_void_p).value,
            ctypes.cast(free, ctypes.c_void_p).value,
        )
        pool = torch.cuda.MemPool(allocator)
        device = torch.cuda.current_device()
        initial_fraction = torch.cuda.get_per_process_memory_fraction(device)
        _, total_memory = torch.cuda.mem_get_info(device)
        try:
            fraction = 1.0 / total_memory if limit_before_allocator else 1.0
            torch.cuda.set_per_process_memory_fraction(fraction, device)
            with torch.cuda.use_mem_pool(pool, device=device):
                with self.assertRaises(torch.OutOfMemoryError) as error:
                    torch.empty(1, dtype=torch.uint8, device=device)

            message = str(error.exception)
            if limit_before_allocator:
                self.assertEqual(alloc_calls, 0)
                self.assertNotIn("custom allocator", message)
            else:
                self.assertGreater(alloc_calls, 0)
                self.assertIn(
                    "The custom allocator backing this MemPool returned nullptr.",
                    message,
                )
                self.assertIn("Check preceding allocator warnings or logs", message)
        finally:
            torch.cuda.set_per_process_memory_fraction(initial_fraction, device)

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_custom_mempool_frees_are_drained_before_oom_retry(self):
        from cuda.bindings import runtime

        mb = 1024 * 1024
        active_ptr = None
        alloc_calls = 0
        free_calls = 0
        callback_errors = []

        @ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def alloc(size, device, stream):
            nonlocal active_ptr, alloc_calls
            alloc_calls += 1
            if active_ptr is not None:
                return 0
            err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
                return 0
            active_ptr = int(ptr)
            return active_ptr

        @ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def free(ptr, size, device, stream):
            nonlocal active_ptr, free_calls
            free_calls += 1
            (err,) = runtime.cudaFree(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
            active_ptr = None

        allocator = torch._C._cuda_customAllocator(
            ctypes.cast(alloc, ctypes.c_void_p).value,
            ctypes.cast(free, ctypes.c_void_p).value,
        )
        pool = torch.cuda.MemPool(allocator)

        try:
            # Make the first segment eligible for the allocator's
            # release_available_cached_blocks OOM path.
            torch.cuda.memory._set_allocator_settings("max_split_size_mb:20")
            with torch.cuda.use_mem_pool(pool):
                first = torch.empty(21 * mb, dtype=torch.uint8, device="cuda")
                del first

                second = torch.empty(30 * mb, dtype=torch.uint8, device="cuda")

                # The first attempt failed while the original segment was
                # live. Reclamation then ran raw_delete without the allocator
                # mutex, and the retry reused the returned capacity.
                self.assertGreaterEqual(alloc_calls, 3)
                self.assertEqual(free_calls, 1)
                self.assertIsNotNone(active_ptr)
                del second
        finally:
            torch.cuda.memory._set_allocator_settings("")
            del pool
            torch.cuda.empty_cache()

        self.assertEqual(callback_errors, [])

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @serialTest()
    def test_custom_mempool_free_exception_does_not_fail_malloc(self):
        allocator = self.get_throwing_free_allocator()
        mb = 1024 * 1024
        baseline_allocated = torch.cuda.memory_allocated()

        self._setup_mempool_limited_memory_test(40)
        try:

            def allocate_from_temporary_pool():
                pool = torch.cuda.MemPool(allocator.allocator())
                with torch.cuda.use_mem_pool(pool):
                    return torch.empty(40 * mb, dtype=torch.uint8, device="cuda")

            custom = allocate_from_temporary_pool()
            del custom

            # The first default-pool allocation attempt hits the configured
            # limit. Reclaiming the dead custom pool throws after freeing its
            # segment, but malloc must log that unrelated free failure, retry,
            # and return the successful allocation to its caller.
            result = torch.empty(40 * mb, dtype=torch.uint8, device="cuda")
            self.assertEqual(
                torch.cuda.memory_allocated(), baseline_allocated + 40 * mb
            )
            del result
        finally:
            self._teardown_mempool_limited_memory_test()

        self.assertEqual(torch.cuda.memory_allocated(), baseline_allocated)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @serialTest()
    def test_custom_mempool_free_exception_propagates_from_empty_cache(self):
        allocator = self.get_throwing_free_allocator()

        def allocate_from_temporary_pool():
            pool = torch.cuda.MemPool(allocator.allocator())
            with torch.cuda.use_mem_pool(pool):
                return torch.empty(1, dtype=torch.uint8, device="cuda")

        custom = allocate_from_temporary_pool()
        del custom

        with self.assertRaisesRegex(RuntimeError, "custom free sentinel"):
            torch.cuda.empty_cache()

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_custom_mempool_alloc_callback_does_not_hold_allocator_lock(self):
        from cuda.bindings import runtime

        torch.cuda.empty_cache()
        callback_entered = threading.Event()
        peer_allocation_done = threading.Event()
        peer_completed_while_callback_waited = []
        callback_errors = []
        worker_errors = []

        @ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def alloc(size, device, stream):
            if not callback_entered.is_set():
                callback_entered.set()
                peer_completed_while_callback_waited.append(
                    peer_allocation_done.wait(timeout=10)
                )
            err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
                return 0
            return int(ptr)

        @ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def free(ptr, size, device, stream):
            (err,) = runtime.cudaFree(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)

        allocator = torch._C._cuda_customAllocator(
            ctypes.cast(alloc, ctypes.c_void_p).value,
            ctypes.cast(free, ctypes.c_void_p).value,
        )
        pool = torch.cuda.MemPool(allocator)

        def allocate_from_custom_pool(custom_pool):
            try:
                with torch.cuda.use_mem_pool(custom_pool):
                    torch.empty(1, dtype=torch.uint8, device="cuda")
            except Exception as e:
                worker_errors.append(e)

        worker = threading.Thread(target=allocate_from_custom_pool, args=(pool,))
        worker.start()
        peer = None
        try:
            self.assertTrue(
                callback_entered.wait(timeout=10),
                "custom allocation callback was not entered",
            )
            # The callback is waiting with the GIL released. This allocation
            # still needs DeviceCachingAllocator::mutex, so it can complete only
            # if the custom callback was invoked without that mutex held.
            peer = torch.empty(1, dtype=torch.uint8, device="cuda")
        finally:
            peer_allocation_done.set()
            worker.join(timeout=10)

        self.assertFalse(worker.is_alive(), "custom allocation worker hung")
        self.assertEqual(worker_errors, [])
        self.assertEqual(callback_errors, [])
        self.assertEqual(peer_completed_while_callback_waited, [True])

        del peer, pool
        torch.cuda.empty_cache()

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_custom_mempool_free_callback_does_not_hold_allocator_lock(self):
        from cuda.bindings import runtime

        torch.cuda.empty_cache()
        callback_entered = threading.Event()
        peer_allocation_done = threading.Event()
        peer_completed_while_callback_waited = []
        callback_errors = []
        worker_errors = []

        @ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def alloc(size, device, stream):
            err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
                return 0
            return int(ptr)

        @ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        def free(ptr, size, device, stream):
            if not callback_entered.is_set():
                callback_entered.set()
                peer_completed_while_callback_waited.append(
                    peer_allocation_done.wait(timeout=10)
                )
            (err,) = runtime.cudaFree(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)

        allocator = torch._C._cuda_customAllocator(
            ctypes.cast(alloc, ctypes.c_void_p).value,
            ctypes.cast(free, ctypes.c_void_p).value,
        )
        pool = torch.cuda.MemPool(allocator)
        with torch.cuda.use_mem_pool(pool):
            custom_tensor = torch.empty(1, dtype=torch.uint8, device="cuda")
        del custom_tensor

        # Transfer the final Python reference to a worker so MemPool::~MemPool
        # and its emptyCache call run there.
        pool_holder = [pool]
        del pool

        def destroy_custom_pool():
            try:
                pool_holder.clear()
            except Exception as e:
                worker_errors.append(e)

        worker = threading.Thread(target=destroy_custom_pool)
        worker.start()
        peer = None
        try:
            self.assertTrue(
                callback_entered.wait(timeout=10),
                "custom free callback was not entered",
            )
            # The callback waits with the GIL released. A default-pool allocation
            # can complete concurrently only if raw_delete runs after the outer
            # caching-allocator lock has been released.
            peer = torch.empty(1, dtype=torch.uint8, device="cuda")
        finally:
            peer_allocation_done.set()
            worker.join(timeout=10)

        self.assertFalse(worker.is_alive(), "custom free worker hung")
        self.assertEqual(worker_errors, [])
        self.assertEqual(callback_errors, [])
        self.assertEqual(peer_completed_while_callback_waited, [True])

        del peer
        torch.cuda.empty_cache()

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_callback_lifetime_and_arguments(self):
        from cuda.bindings import runtime

        torch.cuda.empty_cache()
        alloc_calls = []
        free_calls = []
        callback_errors = []

        def make_pool():
            def alloc(size, device, stream):
                alloc_calls.append((size, device, stream))
                with torch.cuda.device(device):
                    err, ptr = runtime.cudaMalloc(size)
                if err != runtime.cudaError_t.cudaSuccess:
                    callback_errors.append(err)
                    return None
                return int(ptr)

            def free(ptr, size, device, stream):
                free_calls.append((ptr, size, device, stream))
                with torch.cuda.device(device):
                    (err,) = runtime.cudaFree(ptr)
                if err != runtime.cudaError_t.cudaSuccess:
                    callback_errors.append(err)

            alloc_ref = weakref.ref(alloc)
            free_ref = weakref.ref(free)
            return (
                torch.cuda.MemPool.from_py_allocator(alloc, free),
                alloc_ref,
                free_ref,
            )

        pool, alloc_ref, free_ref = make_pool()
        gc.collect()
        self.assertIsNotNone(alloc_ref())
        self.assertIsNotNone(free_ref())

        allocation_stream = torch.cuda.Stream()
        with torch.cuda.stream(allocation_stream):
            with torch.cuda.use_mem_pool(pool):
                tensor = torch.empty(1, dtype=torch.uint8, device="cuda")

        self.assertEqual(len(alloc_calls), 1)
        size, device, stream = alloc_calls[0]
        self.assertGreater(size, 0)
        self.assertEqual(device, torch.cuda.current_device())
        self.assertEqual(stream, allocation_stream.cuda_stream)

        cleanup_stream = torch.cuda.Stream()
        with torch.cuda.stream(cleanup_stream):
            del tensor, pool
            gc.collect()

        self.assertEqual(len(free_calls), 1)
        free_ptr, free_size, free_device, free_stream = free_calls[0]
        self.assertGreater(free_ptr, 0)
        self.assertEqual((free_size, free_device, free_stream), (size, device, stream))
        self.assertEqual(callback_errors, [])
        self.assertIsNone(alloc_ref())
        self.assertIsNone(free_ref())

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_explicit_stream_is_forwarded(self):
        from cuda.bindings import runtime

        alloc_streams = []
        free_streams = []
        current_alloc_streams = []
        current_free_streams = []
        callback_errors = []

        def alloc(size, device, stream):
            alloc_streams.append(stream)
            current_alloc_streams.append(torch.cuda.current_stream().cuda_stream)
            with torch.cuda.device(device):
                err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
                return None
            return int(ptr)

        def free(ptr, size, device, stream):
            free_streams.append(stream)
            current_free_streams.append(torch.cuda.current_stream().cuda_stream)
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)

        pool = torch.cuda.MemPool.from_py_allocator(alloc, free)
        explicit_stream = torch.cuda.Stream()
        current_stream = torch.cuda.current_stream()
        with torch.cuda.use_mem_pool(pool):
            ptr = torch.cuda.caching_allocator_alloc(1, stream=explicit_stream)

        self.assertEqual(alloc_streams, [explicit_stream.cuda_stream])
        self.assertEqual(current_alloc_streams, [current_stream.cuda_stream])

        torch.cuda.caching_allocator_delete(ptr)
        del pool
        gc.collect()

        self.assertEqual(free_streams, [explicit_stream.cuda_stream])
        self.assertEqual(current_free_streams, [current_stream.cuda_stream])
        self.assertEqual(callback_errors, [])

    @unittest.skipIf(not TEST_MULTIGPU, "requires multiple GPUs")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    def test_python_mempool_on_other_device(self):
        # The allocator of a pool exists only on the device that was current when
        # the pool was created. On another device, allocations would bypass it.
        def alloc(size, device, stream):
            return None

        def free(ptr, size, device, stream):
            pass

        with torch.cuda.device(0):
            pool = torch.cuda.MemPool.from_py_allocator(alloc, free)
            plain_pool = torch.cuda.MemPool()
        with torch.cuda.device(1):
            pool_on_1 = torch.cuda.MemPool.from_py_allocator(alloc, free)
        self.assertEqual(pool.allocator_device, 0)
        self.assertEqual(pool_on_1.allocator_device, 1)
        self.assertIsNone(plain_pool.allocator_device)

        @torch.compile(backend="eager", fullgraph=True)
        def compiled_use_mem_pool(pool):
            with torch.cuda.use_mem_pool(pool, device=1):
                return torch.empty(1, device="cuda:1")

        msg = "custom allocator on device 0 and cannot route allocations on device 1"
        with self.assertRaisesRegex(RuntimeError, msg):
            with torch.cuda.use_mem_pool(pool, device=1):
                pass
        with self.assertRaisesRegex(RuntimeError, msg):
            compiled_use_mem_pool(pool)
        with torch.cuda.device(1):
            with self.assertRaisesRegex(RuntimeError, msg):
                with torch.cuda.use_mem_pool(pool):
                    pass
            g = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            # The outer context also restores the stream that torch.cuda.graph
            # leaves set when capture_begin raises.
            with torch.cuda.stream(stream):
                with self.assertRaisesRegex(RuntimeError, msg):
                    g.capture_begin(pool=pool)
                with self.assertRaisesRegex(RuntimeError, msg):
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        pass
                with self.assertRaisesRegex(RuntimeError, msg):
                    torch.cuda.make_graphed_callables(
                        torch.nn.Linear(1, 1, device="cuda:1"),
                        (torch.ones(1, 1, device="cuda:1"),),
                        pool=pool,
                    )

        # Pools on the device of their allocator, and pools without an
        # allocator, still route allocations.
        with torch.cuda.use_mem_pool(pool_on_1, device=1):
            pass
        with torch.cuda.use_mem_pool(plain_pool, device=1):
            x = torch.empty(1, device="cuda:1")
        self.assertEqual(x.device, torch.device("cuda:1"))

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_alloc_exception_and_cross_pool_allocation(self):
        from cuda.bindings import runtime

        def alloc_raises(size, device, stream):
            raise ValueError("allocation sentinel")

        def free_noop(ptr, size, device, stream):
            pass

        pool = torch.cuda.MemPool.from_py_allocator(alloc_raises, free_noop)
        with torch.cuda.use_mem_pool(pool):
            with self.assertRaisesRegex(ValueError, "allocation sentinel"):
                torch.empty(1, dtype=torch.uint8, device="cuda")
        del pool

        callback_errors = []

        def cuda_alloc(size, device, stream):
            with torch.cuda.device(device):
                err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
                return None
            return int(ptr)

        def cuda_free(ptr, size, device, stream):
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)

        inner_pools = [torch.cuda.MemPool.from_py_allocator(cuda_alloc, cuda_free)]
        inner_tensors = []

        def alloc_from_different_pool(size, device, stream):
            with torch.cuda.use_mem_pool(inner_pools[0]):
                inner_tensors.append(torch.empty(1, dtype=torch.uint8, device="cuda"))
            return cuda_alloc(size, device, stream)

        outer_pool = torch.cuda.MemPool.from_py_allocator(
            alloc_from_different_pool, cuda_free
        )
        with torch.cuda.use_mem_pool(outer_pool):
            outer_tensor = torch.empty(1, dtype=torch.uint8, device="cuda")

        self.assertEqual(len(inner_tensors), 1)
        del outer_tensor
        inner_tensors.clear()
        del outer_pool
        inner_pools.clear()
        gc.collect()
        self.assertEqual(callback_errors, [])

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_nested_free_during_alloc_is_not_skipped(self):
        from cuda.bindings import runtime

        reclaimable_free_results = []
        allocating_free_results = []
        allocation_callback_active = False

        def cuda_alloc(size, device, stream):
            with torch.cuda.device(device):
                err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                return None
            return int(ptr)

        def reclaimable_free(ptr, size, device, stream):
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            reclaimable_free_results.append((allocation_callback_active, err))

        def cuda_free(ptr, size, device, stream):
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            allocating_free_results.append(err)

        reclaimable_pool = torch.cuda.MemPool.from_py_allocator(
            cuda_alloc, reclaimable_free
        )
        with torch.cuda.use_mem_pool(reclaimable_pool):
            reclaimable = torch.empty(1, dtype=torch.uint8, device="cuda")
        # Destroying the pool marks it freeable, but its active tensor keeps
        # the segment alive through MemPool::~MemPool's immediate emptyCache.
        del reclaimable_pool
        gc.collect()
        self.assertEqual(reclaimable_free_results, [])

        # The segment becomes reclaimable, but raw_delete does not run until a
        # reclamation operation drains this dead pool.
        del reclaimable
        self.assertEqual(reclaimable_free_results, [])

        def alloc_after_reclaiming(size, device, stream):
            nonlocal allocation_callback_active
            # This drains reclaimable_pool while an allocation callback is
            # active on this thread. The free callback must still run.
            allocation_callback_active = True
            try:
                torch.cuda.empty_cache()
                return cuda_alloc(size, device, stream)
            finally:
                allocation_callback_active = False

        allocating_pool = torch.cuda.MemPool.from_py_allocator(
            alloc_after_reclaiming, cuda_free
        )
        with torch.cuda.use_mem_pool(allocating_pool):
            allocated = torch.empty(1, dtype=torch.uint8, device="cuda")

        self.assertEqual(
            reclaimable_free_results,
            [(True, runtime.cudaError_t.cudaSuccess)],
        )

        del allocated, allocating_pool
        gc.collect()
        self.assertEqual(allocating_free_results, [runtime.cudaError_t.cudaSuccess])

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_alloc_callbacks_can_run_concurrently(self):
        from cuda.bindings import runtime

        first_callback_entered = threading.Event()
        second_callback_entered = threading.Event()
        second_entered_while_first_waited = []
        callback_errors = []
        worker_errors = []
        tensors = []
        alloc_calls = 0

        def alloc(size, device, stream):
            nonlocal alloc_calls
            alloc_calls += 1
            if alloc_calls == 1:
                first_callback_entered.set()
                second_entered_while_first_waited.append(
                    second_callback_entered.wait(timeout=10)
                )
            else:
                second_callback_entered.set()

            with torch.cuda.device(device):
                err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
                return None
            return int(ptr)

        def free(ptr, size, device, stream):
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)

        pools = [
            torch.cuda.MemPool.from_py_allocator(alloc, free),
            torch.cuda.MemPool.from_py_allocator(alloc, free),
        ]

        def allocate(pool):
            try:
                with torch.cuda.use_mem_pool(pool):
                    tensors.append(torch.empty(1, dtype=torch.uint8, device="cuda"))
            except Exception as error:
                worker_errors.append(error)

        first = threading.Thread(target=allocate, args=(pools[0],))
        first.start()
        self.assertTrue(
            first_callback_entered.wait(timeout=10),
            "first Python allocation callback was not entered",
        )
        second = threading.Thread(target=allocate, args=(pools[1],))
        second.start()
        first.join(timeout=15)
        second.join(timeout=15)

        self.assertFalse(first.is_alive(), "first allocation worker hung")
        self.assertFalse(second.is_alive(), "second allocation worker hung")
        if worker_errors:
            raise worker_errors[0]
        self.assertEqual(callback_errors, [])
        self.assertEqual(second_entered_while_first_waited, [True])
        self.assertGreaterEqual(alloc_calls, 2)

        del tensors[:]
        del pools
        gc.collect()

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_graph_capture(self):
        from cuda.bindings import runtime

        alloc_calls = []
        free_calls = []
        free_results = []

        def alloc(size, device, stream):
            alloc_calls.append((size, device, stream))
            with torch.cuda.device(device):
                err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                return None
            return int(ptr)

        def free(ptr, size, device, stream):
            free_calls.append((ptr, size, device, stream))
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            free_results.append(err)

        pool = torch.cuda.MemPool.from_py_allocator(alloc, free)
        graph = torch.cuda.CUDAGraph()
        graph_input = torch.ones(4, device="cuda")

        with torch.cuda.graph(graph, pool=pool.id):
            graph_output = graph_input * 2

        calls_after_capture = len(alloc_calls)
        self.assertGreater(calls_after_capture, 0)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(graph_output.cpu(), torch.full((4,), 2.0))
        self.assertEqual(len(alloc_calls), calls_after_capture)
        self.assertEqual(free_calls, [])

        del graph_output
        graph.reset()
        del graph, pool
        gc.collect()
        torch.cuda.empty_cache()
        self.assertEqual(len(free_calls), calls_after_capture)
        self.assertEqual(
            free_results,
            [runtime.cudaError_t.cudaSuccess] * calls_after_capture,
        )

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_use_on_oom_is_forwarded(self):
        from cuda.bindings import runtime

        callback_errors = []

        def alloc(size, device, stream):
            with torch.cuda.device(device):
                err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)
                return None
            return int(ptr)

        def free(ptr, size, device, stream):
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            if err != runtime.cudaError_t.cudaSuccess:
                callback_errors.append(err)

        mb = 1024 * 1024
        pool = torch.cuda.MemPool.from_py_allocator(alloc, free, use_on_oom=True)
        self._setup_mempool_limited_memory_test(40)
        try:
            with torch.cuda.use_mem_pool(pool):
                pooled = torch.empty(40 * mb, dtype=torch.uint8, device="cuda")
            pooled_ptr = pooled.data_ptr()
            del pooled

            fallback = torch.empty(30 * mb, dtype=torch.uint8, device="cuda")
            self.assertEqual(fallback.data_ptr(), pooled_ptr)
            del fallback
        finally:
            del pool
            self._teardown_mempool_limited_memory_test()

        self.assertEqual(callback_errors, [])

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_mempool_free_exception_is_swallowed(self):
        from cuda.bindings import runtime

        free_calls = []
        free_results = []

        def alloc(size, device, stream):
            with torch.cuda.device(device):
                err, ptr = runtime.cudaMalloc(size)
            if err != runtime.cudaError_t.cudaSuccess:
                return None
            return int(ptr)

        def free(ptr, size, device, stream):
            free_calls.append(ptr)
            with torch.cuda.device(device):
                (err,) = runtime.cudaFree(ptr)
            free_results.append(err)
            raise RuntimeError("free sentinel")

        pool = torch.cuda.MemPool.from_py_allocator(alloc, free)
        with torch.cuda.use_mem_pool(pool):
            tensor = torch.empty(1, dtype=torch.uint8, device="cuda")
        del tensor, pool
        gc.collect()
        self.assertEqual(len(free_calls), 1)
        self.assertEqual(free_results, [runtime.cudaError_t.cudaSuccess])

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    def test_python_mempool_rejects_invalid_callbacks(self):
        with self.assertRaisesRegex(RuntimeError, "alloc_fn must be a Python callable"):
            torch.cuda.MemPool.from_py_allocator(
                None, lambda ptr, size, device, stream: None
            )
        with self.assertRaisesRegex(RuntimeError, "free_fn must be a Python callable"):
            torch.cuda.MemPool.from_py_allocator(
                lambda size, device, stream: None,
                None,
            )

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "graph allocators are not tested on ROCm")
    def test_python_allocator_free_keeps_pending_exception(self):
        # a free through a Python allocator while an exception propagates
        # keeps the exception (the allocator is made current by routing a
        # capture's allocations to it)
        arena = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
        top = [arena.data_ptr()]
        live = {}

        def alloc(size, device, stream):
            ptr = top[0]
            top[0] += (size + 511) // 512 * 512
            live[ptr] = size
            return ptr

        def free(ptr, size, device, stream):
            del live[ptr]

        x = torch.ones(1024, device="cuda")
        allocator = torch._C._cuda_createPythonAllocator(alloc, free)
        pool = torch.cuda.graph_pool_handle()
        with (
            torch.cuda._memory_planning._route_capture_allocations(allocator, pool),
            torch.cuda.graph(torch.cuda.CUDAGraph(), pool=pool),
        ):
            # x * 2, made by the Python allocator, is freed while the
            # exception propagates
            with self.assertRaisesRegex(RuntimeError, "must match the size"):
                (x * 2) + torch.ones(3, device="cuda")
            self.assertEqual(live, {})

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA runtime bindings")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires the native caching allocator")
    @requires_cuda_python_bindings
    @serialTest()
    def test_python_allocator_supports_process_wide_installation(self):
        # changeCurrentAllocator must run before the caching allocator is
        # initialized, so exercise this path in a fresh process. Leave one
        # tensor alive at process exit to also cover interpreter teardown.
        script = r"""
import gc
import json
import threading

import torch
from cuda.bindings import runtime


calls = []
errors = []


def alloc(size, device, stream):
    with torch.cuda.device(device):
        err, ptr = runtime.cudaMalloc(size)
    calls.append(("alloc", size, device, stream, threading.get_ident()))
    if err != runtime.cudaError_t.cudaSuccess:
        errors.append(int(err))
        return None
    return int(ptr)


def free(ptr, size, device, stream):
    with torch.cuda.device(device):
        (err,) = runtime.cudaFree(ptr)
    calls.append(("free", size, device, stream, threading.get_ident()))
    if err != runtime.cudaError_t.cudaSuccess:
        errors.append(int(err))


allocator = torch._C._cuda_createPythonAllocator(alloc, free)
torch._C._cuda_changeCurrentAllocator(allocator)

main_thread = threading.get_ident()
allocation_stream = torch.cuda.Stream()
with torch.cuda.stream(allocation_stream):
    main_tensor = torch.empty(24 << 20, dtype=torch.uint8, device="cuda")

worker_tensors = []
worker_threads = []
worker_errors = []


def allocate_from_worker():
    try:
        worker_threads.append(threading.get_ident())
        worker_tensors.append(
            torch.empty(24 << 20, dtype=torch.uint8, device="cuda")
        )
    except Exception as error:
        worker_errors.append(str(error))


worker = threading.Thread(target=allocate_from_worker)
worker.start()
worker.join(timeout=30)
assert not worker.is_alive(), "worker allocation hung"
assert not worker_errors, worker_errors

alloc_calls = [call for call in calls if call[0] == "alloc"]
assert any(
    call[4] == main_thread and call[3] == allocation_stream.cuda_stream
    for call in alloc_calls
), alloc_calls
assert len(worker_threads) == 1
assert any(call[4] == worker_threads[0] for call in alloc_calls), alloc_calls
assert all(call[2] == torch.cuda.current_device() for call in alloc_calls)

del main_tensor
worker_tensors.clear()
gc.collect()
torch.cuda.empty_cache()

free_calls = [call for call in calls if call[0] == "free"]
assert len(free_calls) == len(alloc_calls), (alloc_calls, free_calls)
assert not errors, errors

# Keep an allocation live through interpreter shutdown. The process exiting
# successfully verifies that callback ownership and finalization are safe.
teardown_tensor = torch.empty(1, dtype=torch.uint8, device="cuda")
print(json.dumps({"allocs": len(alloc_calls), "frees": len(free_calls)}))
"""
        process = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            process.returncode,
            0,
            f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}",
        )
        result = json.loads(process.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(result["allocs"], 2)
        self.assertEqual(result["frees"], result["allocs"])

    @serialTest()
    def test_tensor_delete_after_allocator_delete(self):
        allocator, dummy_allocator = self.get_dummy_allocator(check_vars=True)
        pool = torch.cuda.MemPool(allocator.allocator())

        with torch.cuda.use_mem_pool(pool):
            data = torch.empty(4, device="cuda")

        alloc_lib = ctypes.CDLL(dummy_allocator)
        called_dummy_alloc = ctypes.c_int.in_dll(alloc_lib, "called_dummy_alloc")
        called_dummy_free = ctypes.c_int.in_dll(alloc_lib, "called_dummy_free")

        self.assertEqual(called_dummy_alloc.value, 123)
        self.assertEqual(called_dummy_free.value, 0)

        # Explicitly drop the allocator before releasing the
        # tensor. CUDACachingAllocator's PrivatePool instance should
        # keep the allocator live until all tensors die.

        # N.B.: Deleting the pool doesn't actually do anything, since
        # it doesn't own the allocator object. But we do it anyway
        # because it is the situation that users are likely to face.
        del pool
        del allocator

        self.assertEqual(called_dummy_free.value, 0)

        del data
        torch.cuda.empty_cache()

        self.assertEqual(called_dummy_free.value, 321)

        # reset dummy allocator indicator variables because they are global
        called_dummy_free.value = 0
        called_dummy_alloc.value = 0

    @serialTest()
    def test_mempool_limited_memory_with_allocator(self):
        allocator, _ = self.get_dummy_allocator(check_vars=False)
        pool_do_not_use = torch.cuda.MemPool(allocator.allocator())
        pool_use = torch.cuda.MemPool(allocator.allocator(), use_on_oom=True)

        nelem_1mb = 1024 * 1024 // 4

        self._setup_mempool_limited_memory_test(80)
        try:
            # remaining free mem: 80 mb
            # mempool_use [] 0 mb
            # mempool_do_not_use [] 0 mb
            # default pool [] 0 mb
            with torch.cuda.use_mem_pool(pool_do_not_use):
                a = torch.randn(40 * nelem_1mb, device="cuda")
            with torch.cuda.use_mem_pool(pool_use):
                b = torch.randn(40 * nelem_1mb, device="cuda")
            a_dataptr = a.data_ptr()
            b_dataptr = b.data_ptr()
            # remaining free mem: 0 mb
            # mempool_do_not_use [aaaa] 40 mb
            # mempool_use [bbbb] 40 mb
            # default pool [] 0 mb
            with self.assertRaises(torch.OutOfMemoryError):
                # out of memory
                c = torch.randn(40 * nelem_1mb, device="cuda")

            del a, b
            # remaining free mem: 0 mb
            # mempool_do_not_use [____] 40 mb
            # mempool_use [____] 40 mb
            # default pool [] 0 mb

            # c should not oom and instead can use mempool_use as fallback
            c = torch.randn(30 * nelem_1mb, device="cuda")
            c_dataptr = c.data_ptr()
            # remaining free mem: 0 mb
            # mempool_do_not_use [____] 40 mb
            # mempool_use [ccc_] 40 mb
            # default pool [] 0 mb
            with self.assertRaises(torch.OutOfMemoryError):
                # out of memory since can't use mempool_do_not_use
                d = torch.randn(30 * nelem_1mb, device="cuda")

            del c
            # remaining free mem: 0 mb
            # mempool_do_not_use [____] 40 mb
            # mempool_use [____] 40 mb
            # default pool [] 0 mb

            # expect that we used same memory address for both a and c
            self.assertEqual(b_dataptr, c_dataptr)

            # make sure we can still use mempool_use as intended after c is deleted
            with torch.cuda.use_mem_pool(pool_use):
                e = torch.randn(20 * nelem_1mb, device="cuda")
            # remaining free mem: 0 mb
            # mempool_do_not_use [____] 40 mb
            # mempool_use [ee__] 40 mb
            # default pool [] 0 mb

            e_dataptr = e.data_ptr()
            del e

            self.assertEqual(e_dataptr, c_dataptr)

            # pool's destructor calls emptyCache()
            del pool_use, pool_do_not_use
        finally:
            self._teardown_mempool_limited_memory_test()

    @serialTest()
    def test_mempool_release_cached_blocks_during_diversion(self):
        # Regression test for the bug where allocations failing inside
        # `torch.cuda.use_mem_pool(...)` would skip the OOM-time
        # release_cached_blocks() retry, because the gate read
        # `captures_underway.empty()` — which is non-empty during any
        # private-pool diversion, even when no real cudaStreamBeginCapture
        # is active. The fix uses a separate `num_active_captures_` counter
        # tracked by CUDAGraph::capture_begin/end, so default-pool cached
        # blocks can still be reclaimed during plain mempool diversion.
        nelem_1mb = 1024 * 1024
        device, dtype = self._setup_mempool_limited_memory_test(80)
        try:
            # Reserve 60 MB on the default pool, then free → cached but not
            # returned to the driver. memory_reserved stays at 60 MB.
            a = torch.empty(60 * nelem_1mb, device=device, dtype=dtype)
            del a

            pool = torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(pool):
                # 60 MB into the private pool. Reservation budget remaining
                # is only 20 MB (80 cap − 60 cached), so cudaMalloc must
                # fail. The OOM retry needs to call release_cached_blocks()
                # on the default pool to free the 60 MB and retry. Pre-fix,
                # that path was gated off and this would raise.
                b = torch.empty(60 * nelem_1mb, device=device, dtype=dtype)
            self.assertEqual(b.numel(), 60 * nelem_1mb)
            del b
            del pool
        finally:
            self._teardown_mempool_limited_memory_test()

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    @unittest.skipIf(EXPANDABLE_SEGMENTS, "not supported by expandable segments")
    @serialTest()
    def test_mempool_no_split(self):
        torch.cuda.empty_cache()

        # Create two pools - one with no_split=True, one without
        pool_split = torch.cuda.MemPool()  # default: no_split=False
        pool_no_split = torch.cuda.MemPool(no_split=True)

        # 1 MB in number of float32 elements
        nelem_1mb = 1024 * 1024 // 4

        # Allocate 4 MB in each pool - this should allocate a 20 MB segment
        with torch.cuda.use_mem_pool(pool_split):
            a_split = torch.randn(4 * nelem_1mb, device="cuda")
        with torch.cuda.use_mem_pool(pool_no_split):
            a_no_split = torch.randn(4 * nelem_1mb, device="cuda")

        # Now allocate another 4 MB - this should cause splitting in the normal
        # pool but not in the no_split pool. Instead, the no_split pool should
        # have a new segment.
        with torch.cuda.use_mem_pool(pool_split):
            b_split = torch.randn(4 * nelem_1mb, device="cuda")
        with torch.cuda.use_mem_pool(pool_no_split):
            b_no_split = torch.randn(4 * nelem_1mb, device="cuda")

        # assert the number of segments in the no_split pool is larger than that
        # of the split pool
        if len(pool_no_split.snapshot()) <= len(pool_split.snapshot()):
            raise AssertionError(
                f"Expected no_split pool to have more segments, "
                f"but got {len(pool_no_split.snapshot())} vs {len(pool_split.snapshot())}"
            )

        # Specifically, the no_split pool should have exactly 1 block per segment
        for seg in pool_no_split.snapshot():
            if len(seg["blocks"]) != 1:
                raise AssertionError(
                    f"Expected 1 block in no_split segment, got {len(seg['blocks'])}"
                )

        # Count blocks in each pool
        def count_blocks(pool):
            total = 0
            for seg in pool.snapshot():
                total += len(seg["blocks"])
            return total

        blocks_split = count_blocks(pool_split)
        blocks_no_split = count_blocks(pool_no_split)

        # The pool with no_split should have fewer blocks because it doesn't
        # have a remaining block representing the remaining memory in the segment.
        self.assertLess(
            blocks_no_split,
            blocks_split,
            lambda msg: f"{msg}\nExpected no_split pool to have fewer blocks, "
            f"but got {blocks_no_split} vs {blocks_split}",
        )

    @staticmethod
    def _pool_reserved(pool):
        return sum(seg["total_size"] for seg in pool.snapshot())

    @staticmethod
    def _in_pool(t, pool):
        return any(
            seg["address"] <= t.data_ptr() < seg["address"] + seg["total_size"]
            for seg in pool.snapshot()
        )

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    def test_mempool_no_grow(self):
        # With no_grow, allocations take the pool's free blocks; one that finds
        # none is served from the default pool, and the pool doesn't grow.
        pool = torch.cuda.MemPool()
        nelem = 8 * 1024 * 1024 // 4
        with torch.cuda.use_mem_pool(pool):
            ptr = torch.empty(nelem, device="cuda").data_ptr()
        reserved = self._pool_reserved(pool)

        with torch.cuda.use_mem_pool(pool, no_grow=True):
            hit = torch.empty(nelem, device="cuda")
            big = torch.empty(4 * nelem, device="cuda")
            small = torch.empty(256, device="cuda")
        self.assertEqual(hit.data_ptr(), ptr)
        self.assertFalse(self._in_pool(big, pool))
        self.assertFalse(self._in_pool(small, pool))
        self.assertEqual(self._pool_reserved(pool), reserved)

        # A spilled allocation is the default pool's: freed, it's reused
        # outside the pool.
        big_ptr = big.data_ptr()
        del big
        self.assertEqual(torch.empty(4 * nelem, device="cuda").data_ptr(), big_ptr)

        # Splitting a larger free block keeps both pieces in the pool.
        del hit
        with torch.cuda.use_mem_pool(pool, no_grow=True):
            a = torch.empty(nelem // 2, device="cuda")
            b = torch.empty(nelem // 2, device="cuda")
        self.assertEqual(a.data_ptr(), ptr)
        self.assertTrue(self._in_pool(b, pool))
        self.assertEqual(self._pool_reserved(pool), reserved)
        del a, b

        # After the context, the pool grows again.
        with torch.cuda.use_mem_pool(pool):
            grown = torch.empty(4 * nelem, device="cuda")
        self.assertTrue(self._in_pool(grown, pool))
        self.assertGreater(self._pool_reserved(pool), reserved)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    def test_mempool_no_grow_nested(self):
        # An allocation that finds no free block in a no_grow pool goes to the
        # pool of the enclosing context, as it would without the no_grow one.
        pool, outer = torch.cuda.MemPool(), torch.cuda.MemPool()
        nelem = 8 * 1024 * 1024 // 4
        with torch.cuda.use_mem_pool(pool):
            ptr = torch.empty(nelem, device="cuda").data_ptr()
        reserved = self._pool_reserved(pool)

        with torch.cuda.use_mem_pool(outer):
            with torch.cuda.use_mem_pool(pool, no_grow=True):
                hit = torch.empty(nelem, device="cuda")
                spilled = torch.empty(16 * nelem, device="cuda")
        self.assertEqual(hit.data_ptr(), ptr)
        self.assertTrue(self._in_pool(spilled, outer))
        self.assertEqual(self._pool_reserved(pool), reserved)

        # An enclosing no_grow pool is tried the same way: its free block is
        # taken, and what it can't serve goes on to the default pool.
        del spilled
        outer_reserved = self._pool_reserved(outer)
        with torch.cuda.use_mem_pool(outer, no_grow=True):
            with torch.cuda.use_mem_pool(pool, no_grow=True):
                from_outer = torch.empty(16 * nelem, device="cuda")
                from_default = torch.empty(32 * nelem, device="cuda")
        self.assertTrue(self._in_pool(from_outer, outer))
        self.assertFalse(self._in_pool(from_default, outer))
        self.assertFalse(self._in_pool(from_default, pool))
        self.assertEqual(self._pool_reserved(pool), reserved)
        self.assertEqual(self._pool_reserved(outer), outer_reserved)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    @unittest.skipIf(EXPANDABLE_SEGMENTS, "not supported by expandable segments")
    @serialTest()
    def test_mempool_no_grow_use_on_oom(self):
        # A no_grow pool's miss that OOMs in the default pool falls back to the
        # other use_on_oom pools, skipping the no_grow pool itself.
        pool = torch.cuda.MemPool(use_on_oom=True)
        other = torch.cuda.MemPool(use_on_oom=True)
        nelem_1mb = 1024 * 1024 // 4
        self._setup_mempool_limited_memory_test(80)
        try:
            with torch.cuda.use_mem_pool(other):
                torch.empty(40 * nelem_1mb, device="cuda")
            filler = torch.empty(40 * nelem_1mb, device="cuda")
            with torch.cuda.use_mem_pool(pool, no_grow=True):
                x = torch.empty(30 * nelem_1mb, device="cuda")
            self.assertTrue(self._in_pool(x, other))
            del x, filler
        finally:
            self._teardown_mempool_limited_memory_test()

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    def test_mempool_no_grow_errors(self):
        pool = torch.cuda.MemPool()
        # A pool is routed to at most once at a time, in either nesting order.
        with torch.cuda.use_mem_pool(pool, no_grow=True):
            with self.assertRaisesRegex(RuntimeError, "already recording"):
                with torch.cuda.use_mem_pool(pool):
                    pass
        with torch.cuda.use_mem_pool(pool):
            with self.assertRaisesRegex(RuntimeError, "already recording"):
                with torch.cuda.use_mem_pool(pool, no_grow=True):
                    pass
        with self.assertRaisesRegex(ValueError, "no_grow does not apply"):
            torch.cuda.use_mem_pool(torch.cuda.HostMemPool(), no_grow=True)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    def test_mempool_no_grow_custom_allocator(self):
        allocator, _ = self.get_dummy_allocator(check_vars=False)
        pool = torch.cuda.MemPool(allocator.allocator())
        use_count = pool.use_count()
        with self.assertRaisesRegex(ValueError, "no_grow does not apply"):
            torch.cuda.use_mem_pool(pool, no_grow=True)
        with self.assertRaisesRegex(RuntimeError, "custom allocator"):
            torch._C._cuda_beginAllocateCurrentThreadToPool(
                torch.cuda.current_device(), pool.id, no_grow=True
            )
        self.assertEqual(pool.use_count(), use_count)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_mempool_no_grow_capture(self):
        pool = torch.cuda.MemPool()
        # Entering the context during a capture raises.
        x = torch.ones(16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(RuntimeError, "CUDA graph is being captured"):
            with torch.cuda.graph(g):
                with torch.cuda.use_mem_pool(pool, no_grow=True):
                    x * 2
        # A capture begun inside the context routes to the graph's pool.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.use_mem_pool(pool, no_grow=True):
            with torch.cuda.graph(g):
                y = x * 2
        self.assertFalse(self._in_pool(y, pool))
        x.fill_(3)
        g.replay()
        self.assertEqual(y, x * 2)

    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not supported by CUDAMallocAsync")
    @unittest.skipIf(EXPANDABLE_SEGMENTS, "not supported by expandable segments")
    @serialTest()
    def test_mempool_no_split_erased_on_release(self):
        # Destroying a no_split MemPool must drop its id from the allocator's
        # no_split_pools set. Otherwise a pool later registered under the same
        # id silently inherits no_split and stops sharing segments.
        gc.collect()
        torch.cuda.empty_cache()
        device = torch.cuda.current_device()
        nelem_1mb = 1024 * 1024 // 4

        pool = torch.cuda.MemPool(no_split=True)
        pool_id = pool.id
        with torch.cuda.use_mem_pool(pool):
            a = torch.randn(4 * nelem_1mb, device="cuda")
            b = torch.randn(4 * nelem_1mb, device="cuda")
        # no_split: each 4 MB allocation gets its own 20 MB segment
        self.assertEqual(len(pool.snapshot()), 2)

        del a, b, pool
        torch.cuda.empty_cache()
        # the pool is fully gone -- nothing left under its id
        self.assertEqual(torch.cuda.memory_snapshot(pool_id), [])

        # Re-register the same id without no_split. The two 4 MB allocations
        # should now share one 20 MB segment (split). Pre-fix, the stale
        # no_split_pools entry would prevent splitting, giving 2 segments.
        torch._C._cuda_beginAllocateCurrentThreadToPool(device, pool_id)
        try:
            c = torch.randn(4 * nelem_1mb, device="cuda")
            d = torch.randn(4 * nelem_1mb, device="cuda")
            self.assertEqual(len(torch.cuda.memory_snapshot(pool_id)), 1)
        finally:
            del c, d
            torch._C._cuda_endAllocateToPool(device, pool_id)
            torch._C._cuda_releasePool(device, pool_id)
            torch.cuda.empty_cache()

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/176145")
    @serialTest()
    def test_deleted_mempool_not_used_on_oom(self):
        """
        Test that a deleted mempool with use_on_oom=True is properly removed from use_on_oom_pools.
        """
        allocator, _ = self.get_dummy_allocator(check_vars=False)

        nelem_1mb = 1024 * 1024 // 4

        # set 40 mb total available memory
        self._setup_mempool_limited_memory_test(40)
        try:
            # Create many pools with use_on_oom=True, allocate memory, then delete the pools
            for _ in range(10):
                pool_use_on_oom = torch.cuda.MemPool(
                    allocator.allocator(), use_on_oom=True
                )
                with torch.cuda.use_mem_pool(pool_use_on_oom):
                    a = torch.randn(40 * nelem_1mb, device="cuda")
                del a
                del pool_use_on_oom

            # create new pool that we want to use_on_oom, all other pools should be deleted
            # all available 40mb in use by mempool
            new_pool_use_on_oom = torch.cuda.MemPool(
                allocator.allocator(), use_on_oom=True
            )
            with torch.cuda.use_mem_pool(new_pool_use_on_oom):
                a = torch.randn(40 * nelem_1mb, device="cuda")
            del a

            # allocate tensors that will fallback to use_on_oom pool since all available 40mb in use by mempool
            # tensors should only use valid pool and not deleted pools
            b = torch.randn(20 * nelem_1mb, device="cuda")
            c = torch.randn(20 * nelem_1mb, device="cuda")

            del b
            del c
            del new_pool_use_on_oom
        finally:
            self._teardown_mempool_limited_memory_test()

    def test_mempool_multithread(self):
        pool_ids = []

        def create_mempool_and_make_active():
            pool = torch.cuda.MemPool()
            pool_ids.extend([pool.id])

        num_threads = 4
        threads = [
            threading.Thread(target=create_mempool_and_make_active)
            for t in range(num_threads)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # each thread should create a unique mempool, since
        # mempool id creation is atomic
        self.assertEqual(len(set(pool_ids)), 4)

    def test_mempool_emptycache_multithread(self):
        num_threads = 4

        def my_function(pool):
            with torch.cuda.use_mem_pool(pool):
                x = torch.randn(4, device="cuda")
                del x
                torch.cuda.empty_cache()

        pools = [torch.cuda.MemPool() for _ in range(num_threads)]
        threads = [
            threading.Thread(target=my_function, args=(pools[i],))
            for i in range(num_threads)
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # empty_cache should have done nothing under mempool context
        for p in pools:
            s = p.snapshot()
            self.assertEqual(len(s), 1, "Expected to have a single segment")

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/180367")
    @serialTest()
    def test_nested_mempool(self):
        torch.cuda.empty_cache()
        pool1 = torch.cuda.MemPool()
        pool2 = torch.cuda.MemPool()
        pool3 = torch.cuda.MemPool()

        data = []
        nelem_1mb = 1024 * 1024 // 4

        def allocate_data():
            x = torch.empty(nelem_1mb * 20, device="cuda")
            data.append(x)

        with torch.cuda.use_mem_pool(pool1):
            allocate_data()
            with torch.cuda.use_mem_pool(pool2):
                allocate_data()
                with torch.cuda.use_mem_pool(pool3):
                    allocate_data()
                allocate_data()
            allocate_data()

        pool1_segments = torch.cuda.memory.memory_snapshot(pool1.id)
        pool2_segments = torch.cuda.memory.memory_snapshot(pool2.id)
        pool3_segments = torch.cuda.memory.memory_snapshot(pool3.id)

        self.assertEqual(len(pool1_segments), 2)
        self.assertEqual(len(pool2_segments), 2)
        self.assertEqual(len(pool3_segments), 1)

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_reclaim_2_streams(self):
        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:True"
        )
        torch.cuda.empty_cache()

        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        g = torch.cuda.CUDAGraph(keep_graph=True)

        torch.cuda.synchronize()

        with torch.cuda.stream(s1):
            g.capture_begin()

            # A sink node allocated up-front so it doesn't steal data1's block later.
            sink1 = torch.empty(8, device="cuda")

            # Source tensor on s1; this block is the reuse candidate.
            data1 = torch.empty(8, device="cuda")
            data1_ptr = data1.data_ptr()

            # Fork: do real work on s2 that READS data1 and writes to its own buffer.
            s2.wait_stream(s1)
            with torch.cuda.stream(s2):
                buf2 = torch.empty_like(data1)
                torch.add(data1, 2.0, out=buf2)
                data1.record_stream(s2)

            del data1

            # BEFORE JOIN: must NOT reuse
            data2 = torch.empty(8, device="cuda")
            data2_ptr = data2.data_ptr()

            # Join s2 -> s1 and add a sink node on s1.
            s1.wait_stream(s2)
            sink1.fill_(1.0)

            # AFTER JOIN: now reuse is allowed
            data3 = torch.empty(8, device="cuda")
            data3_ptr = data3.data_ptr()

            g.capture_end()

        torch.cuda.synchronize()

        # No reuse before join; reuse after join.
        self.assertNotEqual(data1_ptr, data2_ptr)
        self.assertEqual(data1_ptr, data3_ptr)

        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:False"
        )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_reclaim_4_streams(self):
        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:True"
        )

        torch.cuda.empty_cache()
        s1, s2, s3, s4 = (
            torch.cuda.Stream(),
            torch.cuda.Stream(),
            torch.cuda.Stream(),
            torch.cuda.Stream(),
        )
        g = torch.cuda.CUDAGraph(keep_graph=True)

        torch.cuda.synchronize()

        with torch.cuda.stream(s1):
            g.capture_begin()

            # Source tensor allocated on s1. This block is the candidate for reuse.
            data1 = torch.ones(8, device="cuda")
            data1_ptr = data1.data_ptr()
            sink1 = torch.empty_like(data1)
            sink3 = torch.empty_like(data1)

            s2.wait_stream(s1)
            with torch.cuda.stream(s2):
                buf2 = torch.empty_like(data1)
                torch.add(data1, 2.0, out=buf2)
                data1.record_stream(s2)

            s3.wait_stream(s1)
            with torch.cuda.stream(s3):
                buf3 = torch.empty_like(data1)
                torch.add(data1, 3.0, out=buf3)
                data1.record_stream(s3)

            s4.wait_stream(s1)
            with torch.cuda.stream(s4):
                buf4 = torch.empty_like(data1)
                torch.add(data1, 4.0, out=buf4)
                data1.record_stream(s4)

            # Free data1 inside capture; allocator may reuse later when it's safe.
            del data1

            # PARTIAL JOINS: should NOT allow reuse yet
            # Join s2 -> s1 and add a sink node on s1.
            s1.wait_stream(s2)
            sink1.fill_(1.0)

            # Join s4 -> s3 and add a sink node on s3.
            s3.wait_stream(s4)
            with torch.cuda.stream(s3):
                sink3.fill_(3.0)
                sink3.record_stream(s3)

            # At this point, s1 and s3 subgraphs are NOT yet joined together.
            # Allocating data2 here must NOT reuse data1's block.
            data2 = torch.empty(8, device="cuda")
            data2_ptr = data2.data_ptr()

            # FINAL JOIN: now reuse is allowed
            # Join s3 -> s1 and add a sink node on s1.
            s1.wait_stream(s3)
            sink1.add_(sink3)

            # Now allocator should safely reuse data1's block.
            data3 = torch.empty(8, device="cuda")
            data3_ptr = data3.data_ptr()

            g.capture_end()

        torch.cuda.synchronize()

        # No reuse before full join; reuse after full join.
        self.assertNotEqual(data1_ptr, data2_ptr)
        self.assertEqual(data1_ptr, data3_ptr)

        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:False"
        )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_graph_capture_reclaim_shared_pool(self):
        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:True"
        )
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        shared_pool = torch.cuda.graph_pool_handle()
        cap_stream = torch.cuda.Stream()
        side_stream = torch.cuda.Stream()

        g1 = torch.cuda.CUDAGraph()
        g2 = torch.cuda.CUDAGraph()

        numel = (8 * 1024 * 1024) // 4

        with torch.cuda.stream(cap_stream):
            g1.capture_begin(pool=shared_pool)
            data = torch.empty(numel, device="cuda")
            data_ptr = data.data_ptr()

            side_stream.wait_stream(cap_stream)
            with torch.cuda.stream(side_stream):
                data.add_(1.0)
                data.record_stream(side_stream)

            cap_stream.wait_stream(side_stream)

            del data
            g1.capture_end()

        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()

        with torch.cuda.stream(cap_stream):
            g2.capture_begin(pool=shared_pool)
            data2 = torch.empty(numel, device="cuda")
            data2.fill_(42.0)
            data2_ptr = data2.data_ptr()
            g2.capture_end()

        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()

        self.assertEqual(data_ptr, data2_ptr)

        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:False"
        )

    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(TEST_WITH_ROCM, "ROCM does not support nvrtc")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_SYSTEM_SCOPE_SPIN_WAIT,
        "Compute capability >= SM70 required for relaxed ptx flag",
    )
    def test_graph_capture_pre_capture_stream_use(self):
        # Tests that a block with pre-capture stream uses is correctly handled
        # when freed during a subsequent capture on the same pool.
        # Exercises the insert_events path in endAllocateToPool.
        spin_wait_kernel = get_wait_for_cpu_kernel()

        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:True"
        )
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        shared_pool = torch.cuda.graph_pool_handle()
        cap_stream = torch.cuda.Stream()
        side_stream = torch.cuda.Stream()
        flag_cpu = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()

        g1 = torch.cuda.CUDAGraph()
        g2 = torch.cuda.CUDAGraph()
        g3 = torch.cuda.CUDAGraph()
        g4 = torch.cuda.CUDAGraph()

        numel = (8 * 1024 * 1024) // 4

        # First capture: allocate data in the shared pool, keep it alive.
        with torch.cuda.stream(cap_stream):
            g1.capture_begin(pool=shared_pool)
            data = torch.empty(numel, device="cuda")
            data_ptr = data.data_ptr()
            g1.capture_end()

        torch.cuda.synchronize()

        # Between captures: block side_stream with a spin-wait kernel
        # (pre-capture stream use). The kernel holds the stream busy until
        # we explicitly set the flag from the host.
        with torch.cuda.stream(side_stream):
            spin_wait_kernel(grid=(1, 1, 1), block=(1, 1, 1), args=[flag_cpu])
            data.record_stream(side_stream)

        # Second capture: free data during capture.
        with torch.cuda.stream(cap_stream):
            g2.capture_begin(pool=shared_pool)
            del data
            g2.capture_end()

        # Trigger process_events. The spin kernel is still holding side_stream,
        # so cudaEventQuery returns cudaErrorNotReady and the block stays pending.
        torch.empty(1, device="cuda")

        # Allocate from the same pool: block must NOT be reused yet.
        with torch.cuda.stream(cap_stream):
            g3.capture_begin(pool=shared_pool)
            not_reused = torch.empty(numel, device="cuda")
            not_reused_ptr = not_reused.data_ptr()
            g3.capture_end()

        self.assertNotEqual(data_ptr, not_reused_ptr)

        # Release the spin kernel so side_stream can finish.
        flag_cpu[0] = 1
        torch.cuda.synchronize()

        # Trigger process_events to reclaim the block.
        torch.empty(1, device="cuda")

        # Fourth capture: the block should now be reusable.
        with torch.cuda.stream(cap_stream):
            g4.capture_begin(pool=shared_pool)
            reused = torch.empty(numel, device="cuda")
            reused_ptr = reused.data_ptr()
            g4.capture_end()

        self.assertEqual(data_ptr, reused_ptr)

        torch.cuda.memory._set_allocator_settings(
            "graph_capture_record_stream_reuse:False"
        )

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/177000"
    )
    @unittest.skipIf(
        not EXPANDABLE_SEGMENTS,
        "requires expandable_segments mode (run via test_cuda_expandable_segments.py)",
    )
    @skipIfRocm(msg="expandable_segments mode is not supported on ROCm")
    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Load_inline doesn't work in fbcode")
    def test_mempool_expandable(self):
        torch.cuda.empty_cache()
        allocator, _ = self.get_dummy_allocator(check_vars=False)
        pool = torch.cuda.MemPool(allocator.allocator())

        data = []
        nelem = 1024 * 1024 // 4
        with torch.cuda.use_mem_pool(pool):
            data.append(torch.empty(nelem, device="cuda"))

        # the second allocation should be in expandable segment
        data.append(torch.empty(nelem, device="cuda"))

        segments = torch.cuda.memory.memory_snapshot()

        num_expandable_segments = 0
        for segment in segments:
            if segment["is_expandable"]:
                num_expandable_segments += 1

        self.assertEqual(len(segments), 2, "Expected to have 2 segment")
        self.assertEqual(
            num_expandable_segments, 1, "Expected to have 1 expandable segment only"
        )

    @skipIfRocm(msg="expandable_segments mode is not supported on ROCm")
    @unittest.skipIf(TEST_CUDAMALLOCASYNC, "not using the native caching allocator")
    def test_mempool_snapshot_reports_runs_after_a_hole(self):
        # An expandable segment with an unmapped hole is reported as one entry
        # per mapped run; filtering the snapshot by pool must keep every run.
        script = """
import json, torch
pool = torch.cuda.MemPool()
pool_id = pool.id
with torch.cuda.use_mem_pool(pool):
    # 40 MiB is two whole 20 MiB mapping granules, so freeing the middle
    # allocation really unmaps and leaves a hole.
    keep = [torch.empty(40 << 20, dtype=torch.uint8, device="cuda") for _ in range(3)]
# empty_cache only unmaps in pools no MemPool refers to anymore; the live
# tensors keep this one around.
del pool
del keep[1]
torch.cuda.empty_cache()
def runs(snapshot):
    return sorted((s["address"], s["total_size"]) for s in snapshot if s["segment_type"] == "large")
print(json.dumps([
    runs(torch.cuda.memory_snapshot(include_traces=False)),
    runs(torch.cuda.memory_snapshot(mempool_id=pool_id, include_traces=False)),
]))
"""
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        out = subprocess.check_output([sys.executable, "-c", script], env=env)
        everything, in_pool = json.loads(out.decode().strip().splitlines()[-1])
        self.assertEqual(len(everything), 2)
        self.assertEqual(in_pool, everything)

    @serialTest()
    def test_mempool_ctx_multithread(self):
        # Collect first: a tensor leaked by a prior test that is only reachable
        # through a reference cycle keeps its segment active, so empty_cache
        # can't reclaim it and the "empty pool" assertion below flakes.
        gc.collect()
        torch._C._cudnn_clear_dropout_state()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        segments = torch.cuda.memory._snapshot()["segments"]
        # On ROCm the workspace of each public hipBLAS handle lives in a
        # per-device pool for the life of the process, so ignore pools that
        # already exist; only the default pool must be empty here.
        persistent_pools = {s["segment_pool_id"] for s in segments} - {(0, 0)}

        def snapshot_segments():
            return [
                s
                for s in torch.cuda.memory._snapshot()["segments"]
                if s["segment_pool_id"] not in persistent_pools
            ]

        segments = snapshot_segments()
        self.assertEqual(len(segments), 0, "Expected empty pool in the beginning")

        nelem = 1024 * 1024
        trigger_alloc = threading.Event()
        done_allocation = threading.Event()

        def main_thread_fn():
            pool = torch.cuda.MemPool()
            out1 = torch.empty(nelem, dtype=torch.int8, device="cuda")
            with torch.cuda.use_mem_pool(pool):
                out = torch.empty(nelem, dtype=torch.int8, device="cuda")
                del out
                trigger_alloc.set()
                done_allocation.wait()

        def side_thread_fn(segments):
            trigger_alloc.wait()
            out = torch.empty(nelem, dtype=torch.int8, device="cuda")
            segments.append(snapshot_segments())
            done_allocation.set()

        segments = []
        main_thread = threading.Thread(target=main_thread_fn)
        side_thread = threading.Thread(target=side_thread_fn, args=(segments,))

        main_thread.start()
        side_thread.start()
        main_thread.join(timeout=10)
        side_thread.join(timeout=10)

        if main_thread.is_alive() or side_thread.is_alive():
            # release threads so that they don't hang forever
            trigger_alloc.set()
            done_allocation.set()
            self.fail(
                "Test timed out - threads did not complete within the allowed time"
            )

        self.assertEqual(len(segments), 1, "Expected to have memory snapshot")
        self.assertEqual(len(segments[0]), 2, "Expected to have 2 segments allocated")
        active = defaultdict(int)
        for s in segments[0]:
            active[s["segment_pool_id"]] += s["active_size"]
        for k, v in active.items():
            if k == (0, 0):
                self.assertEqual(
                    v, 2097152, "Expected to have 2MB allocated in the default pool"
                )
            else:
                self.assertEqual(
                    v, 0, "Expected to have 0 bytes allocated in the custom pool"
                )

    def test_snapshot_include_traces(self):
        """Test that snapshot() include_traces parameter works correctly"""
        import time

        torch.cuda.empty_cache()
        torch.cuda.memory._record_memory_history()

        pool = torch.cuda.MemPool()

        # Generate trace entries
        with torch.cuda.use_mem_pool(pool):
            tensors = []
            for i in range(1000):
                tensors.append(torch.randn(1024, device="cuda"))
            del tensors

        NUM_RUNS = 10
        times_pool_full = []
        times_pool_notrace = []
        times_global_full = []
        times_global_notrace = []

        # Measure mempool snapshot without traces
        for _ in range(NUM_RUNS):
            # warmup
            snapshot = pool.snapshot(include_traces=False)
        for _ in range(NUM_RUNS):
            start = time.perf_counter()
            snapshot = pool.snapshot(include_traces=False)
            times_pool_notrace.append((time.perf_counter() - start) * 1000)

        # Measure global snapshot without traces
        for _ in range(NUM_RUNS):
            # warmup
            snapshot = torch.cuda.memory_snapshot(include_traces=False)
        for _ in range(NUM_RUNS):
            start = time.perf_counter()
            snapshot = torch.cuda.memory_snapshot(include_traces=False)
            times_global_notrace.append((time.perf_counter() - start) * 1000)

        # Measure mempool snapshot with traces
        for _ in range(NUM_RUNS):
            # warmup
            snapshot = pool.snapshot()
        for _ in range(NUM_RUNS):
            start = time.perf_counter()
            snapshot = pool.snapshot()
            times_pool_full.append((time.perf_counter() - start) * 1000)

        # Measure global snapshot with traces
        for _ in range(NUM_RUNS):
            # warmup
            snapshot = torch.cuda.memory_snapshot()
        for _ in range(NUM_RUNS):
            start = time.perf_counter()
            snapshot = torch.cuda.memory_snapshot()
            times_global_full.append((time.perf_counter() - start) * 1000)

        self.assertTrue(len(snapshot) > 0)

        print(f"Mempool with traces:    {sum(times_pool_full) / NUM_RUNS:.1f} ms")
        print(f"Mempool without traces: {sum(times_pool_notrace) / NUM_RUNS:.1f} ms")
        print(f"Global with traces:     {sum(times_global_full) / NUM_RUNS:.1f} ms")
        print(f"Global without traces:  {sum(times_global_notrace) / NUM_RUNS:.1f} ms")
        print()
        print(f"Mempool speedup: {sum(times_pool_full) / sum(times_pool_notrace):.1f}x")
        print(
            f"Global speedup: {sum(times_global_full) / sum(times_global_notrace):.1f}x"
        )

        torch.cuda.memory._record_memory_history(enabled=None)

    def test_snapshot_include_traces_correctness(self):
        """Test that snapshot with include_traces=False still returns correct memory state"""
        torch.cuda.empty_cache()

        tensor_size = 1024 * 1024
        dtype = torch.uint8
        t1 = torch.ones(tensor_size, device="cuda", dtype=dtype)
        t2 = torch.ones(tensor_size, device="cuda", dtype=dtype)
        t3 = torch.ones(tensor_size, device="cuda", dtype=dtype)

        snapshot_with_traces = torch.cuda.memory_snapshot(include_traces=True)
        snapshot_without_traces = torch.cuda.memory_snapshot(include_traces=False)

        # Both should have segment information
        self.assertTrue(
            len(snapshot_with_traces) > 0, "Snapshot with traces should have segments"
        )
        self.assertTrue(
            len(snapshot_without_traces) > 0,
            "Snapshot without traces should have segments",
        )

        # Count total allocated memory in each snapshot
        def get_total_allocated(segments):
            total = 0
            for segment in segments:
                for block in segment.get("blocks", []):
                    if block.get("state") == "active_allocated":
                        total += block.get("size", 0)
            return total

        allocated_with_traces = get_total_allocated(snapshot_with_traces)
        allocated_without_traces = get_total_allocated(snapshot_without_traces)

        # Allocated memory should match between both snapshots
        self.assertEqual(
            allocated_with_traces,
            allocated_without_traces,
            "Allocated memory should be same with or without traces",
        )

    @unittest.skipIf(TEST_WITH_ROCM, "not enabled by default on rocm")
    @serialTest()
    def test_multi_threads_alloc_in_same_order(self):
        def alloc_tensors(
            stream: torch.cuda.Stream,
            sizes: [int],
            device: str,
            alloc_results: [],
            lock,
            thread_id=0,
        ):
            while len(sizes) > 0:
                with lock:
                    if len(sizes) == 0:
                        return
                    sz = sizes.pop()
                    alloc_results.append(
                        (
                            torch.empty(sz, dtype=torch.int8, device=device),
                            thread_id,
                            sz,
                        )
                    )

        def alloc_with_threads(
            thread_count: int, stream: torch.cuda.Stream, mem_sizes: [int], device: str
        ):
            tensors_list = []
            threads = []
            mem_sizes = mem_sizes[:]
            lock = threading.Lock()
            for i in range(thread_count):
                t = threading.Thread(
                    target=alloc_tensors,
                    args=(stream, mem_sizes, "cuda", tensors_list, lock, i),
                )
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            tensors_ptrs = [
                (t.data_ptr(), thread_id, sz) for (t, thread_id, sz) in tensors_list
            ]
            return tensors_ptrs

        stream = torch.cuda.current_stream()
        thread_count = 4
        mem_sizes = [
            s * 2 * 1024 * 1024 for s in range(1, 5) for _ in range(thread_count)
        ]
        tensor_ptrs_round_1 = alloc_with_threads(
            thread_count, stream, mem_sizes, "cuda"
        )
        # Force a split-merge cycle: allocate half-sized tensors (splits the
        # freed blocks), then free them (triggers merges back). With per-block
        # counters this changes the free-set ordering; with segment-level
        # counters it stays stable.
        splitters = [
            torch.empty(s, dtype=torch.int8, device="cuda")
            for s in [s * 1024 * 1024 for s in range(1, 5) for _ in range(thread_count)]
        ]
        del splitters
        tensor_ptrs_round_2 = alloc_with_threads(
            thread_count, stream, mem_sizes, "cuda"
        )
        ptrs_round_1 = torch.tensor([ptr for ptr, _, _ in tensor_ptrs_round_1])
        ptrs_round_2 = torch.tensor([ptr for ptr, _, _ in tensor_ptrs_round_2])
        self.assertTrue((ptrs_round_1 == ptrs_round_2).all().item())

    @unittest.skipIf(TEST_WITH_ROCM, "not enabled by default on rocm")
    @requires_cuda_python_bindings
    @serialTest()
    def test_nccl_mem_alloc_addresses_in_random_order(self):
        """
        Test NCCL mem allocator with non-increasing allocation addresses.

        This test uses a custom allocator to simulate ncclMemAlloc scenario where
        allocated memory addresses may not be monotonically increasing across
        different ranks due to fragmentation, OS allocation policies, or prior
        allocations.

        The registration counter-based comparator ensures consistent block ordering
        regardless of actual memory addresses, which is critical for NCCL
        symmetric memory alignment.
        """

        from cuda.bindings import runtime

        ALLOC_FN = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )
        FREE_FN = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        )

        class AllocState:
            def __init__(self, test_instance):
                self.first_stream = None
                self.second_stream = None
                self.allocated_addrs = []
                self.buffer_size = 1 * 1024 * 1024 * 1024  # 1GB
                self.base_ptr = -1
                err, base_ptr = runtime.cudaMalloc(self.buffer_size)
                test_instance.assertEqual(
                    err,
                    runtime.cudaError_t.cudaSuccess,
                    "init allocation for test_nccl_mem_alloc_addresses_in_random_order should be successful",
                )
                self.base_ptr = base_ptr
                self.head = base_ptr
                self.tail = base_ptr + self.buffer_size

            def __del__(self):
                if self.base_ptr > 0:
                    runtime.cudaFree(self.base_ptr)

        state = AllocState(self)

        def my_alloc(size, device, stream, _runtime=runtime):
            nonlocal state
            if state.first_stream is None:
                state.first_stream = stream
            elif state.second_stream is None:
                state.second_stream = stream

            if state.first_stream == stream:
                ptr = state.head
                state.head += size
            else:
                state.tail -= size
                ptr = state.tail
            state.allocated_addrs.append(ptr)
            return ptr

        def my_free(ptr, size, device, stream, _runtime=runtime):
            pass

        # Must keep these alive for the lifetime of the allocator
        c_alloc = ALLOC_FN(my_alloc)
        c_free = FREE_FN(my_free)
        alloc_ptr = ctypes.cast(c_alloc, ctypes.c_void_p).value
        free_ptr = ctypes.cast(c_free, ctypes.c_void_p).value
        allocator = torch._C._cuda_customAllocator(alloc_ptr, free_ptr)
        pool = torch.cuda.MemPool(allocator)

        first_stream = torch.cuda.Stream()
        second_stream = torch.cuda.Stream()

        tensor_sizes = [24 * 1024 * 1024, 32 * 1024 * 1024]
        alloc_cases = []
        case_no = 0
        for idx in range(3):
            for stream_idx, stream in enumerate([first_stream, second_stream]):
                # for second stream in reverse order
                reverse_order = stream_idx % 2 == 1
                tensor_sizes.sort(reverse=reverse_order)
                for size in tensor_sizes:
                    alloc_cases.append(
                        {"stream": stream, "size": size, "case_no": case_no}
                    )
                    case_no += 1

        # Test allocation and deallocation patterns
        def alloc_tensors():
            all_tensors = []
            for case in alloc_cases:
                with torch.cuda.stream(case["stream"]):
                    all_tensors.append(
                        torch.empty(case["size"], dtype=torch.uint8, device="cuda")
                    )
            return all_tensors

        with torch.cuda.use_mem_pool(pool):
            first_round_tensors = alloc_tensors()
        tensor_ptrs = [t.data_ptr() for t in first_round_tensors]
        del first_round_tensors

        # Split-merge cycle on ONE block per stream. Each stream has
        # three 24 MB blocks with counters [c0, c1, c2]. Splitting only
        # the first (lowest-counter) block gives it a new, higher
        # counter after the merge, reversing its position among the
        # three. With per-block counters the reallocation order changes
        # (wrong); with segment-level counters it stays stable.
        with torch.cuda.use_mem_pool(pool):
            with torch.cuda.stream(first_stream):
                s1 = torch.empty(tensor_sizes[0] // 2, dtype=torch.uint8, device="cuda")
            with torch.cuda.stream(second_stream):
                s2 = torch.empty(tensor_sizes[0] // 2, dtype=torch.uint8, device="cuda")
            del s1, s2

        with torch.cuda.use_mem_pool(pool):
            second_round_tensors = alloc_tensors()
        second_round_tensor_ptrs = [t.data_ptr() for t in second_round_tensors]
        del second_round_tensors

        mem_snapshot = pool.snapshot()
        self.assertEqual(
            len(mem_snapshot),
            len(tensor_ptrs),
            lambda msg: f"{msg}\nexpected to have {len(tensor_ptrs)} segments, but actually got {len(mem_snapshot)}",
        )

        for idx, first_addr in enumerate(tensor_ptrs):
            second_addr = second_round_tensor_ptrs[idx]
            self.assertEqual(
                second_addr,
                first_addr,
                "mem addr allocated for second round should be same with first round",
            )
            self.assertEqual(
                second_addr,
                state.allocated_addrs[idx],
                lambda msg: f"{msg}\n{second_round_tensor_ptrs[idx]=} != {state.allocated_addrs[idx]=}",  # noqa: F821
            )
        del pool
        del state
        torch.cuda.empty_cache()

    def _alloc_record_free_sync(self, pool_ctx, s2, nbytes):
        """Allocate a block, record it on a second stream, free, synchronize,
        then try to reallocate.  Returns (original_ptr, new_ptr)."""
        with pool_ctx:
            a = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            original_ptr = a.data_ptr()

            with torch.cuda.stream(s2):
                a.record_stream(s2)
                _ = a + 1

            del a
            torch.cuda.synchronize()

            b = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            new_ptr = b.data_ptr()
            del b
        return original_ptr, new_ptr

    @serialTest()
    @with_limited_cuda_memory_on_integrated_device(128)
    def test_mempool_oom_recovery_releases_cached_blocks(self):
        """Test that the allocator can release default-pool cached blocks to
        satisfy a new allocation when a user mempool is active.

        We fill the default pool's free list with cached blocks (by allocating
        and freeing outside use_mem_pool), then try to allocate inside
        use_mem_pool.  Two paths:
          1. Default pool -- OOM recovery releases cached blocks, succeeds.
          2. use_mem_pool -- same recovery should work (the fix).
        """

        MB = 1024 * 1024
        device = torch.device("cuda:0")
        limited_memory = 128 * MB

        def align_down_2mb(n):
            return n & ~(2 * MB - 1)

        for label, make_ctx in [
            ("default pool", lambda: contextlib.nullcontext()),
            (
                "user mempool",
                lambda: torch.cuda.use_mem_pool(torch.cuda.MemPool()),
            ),
        ]:
            with self.subTest(label=label):
                torch.cuda.empty_cache()
                available_memory = (
                    limited_memory
                    if CUDA_DEVICE_IS_INTEGRATED
                    else torch.cuda.mem_get_info(device)[0]
                )

                fill_size = align_down_2mb(available_memory // 2)
                if fill_size < 64 * MB:
                    self.skipTest("Not enough GPU memory for this test")

                filler = torch.empty(fill_size, dtype=torch.uint8, device=device)
                del filler

                alloc_size = align_down_2mb(available_memory - available_memory // 8)
                oom = False
                try:
                    with make_ctx():
                        big = torch.empty(alloc_size, dtype=torch.uint8, device=device)
                        del big
                except torch.cuda.OutOfMemoryError:
                    oom = True

                self.assertFalse(
                    oom,
                    lambda msg: f"{msg}\n[{label}] OOM even though the default pool had "
                    f"{fill_size // MB} MiB of freeable cached blocks "
                    "-- release_cached_blocks was likely skipped",
                )

    @serialTest()
    def test_mempool_block_free_not_deferred(self):
        """Test that multi-stream block frees are NOT deferred when only a
        user mempool is active (no graph capture).

        During graph capture, block frees must be deferred (cudaEventRecord
        is illegal).  For user mempools, insert_events should be called
        immediately.  Two paths:
          1. Default pool -- block recycled (baseline).
          2. use_mem_pool -- block recycled (the fix).
        """
        torch.cuda.empty_cache()
        s2 = torch.cuda.Stream()
        nbytes = 1024 * 1024

        for label, pool_ctx in [
            ("default pool", contextlib.nullcontext()),
            ("user mempool", torch.cuda.use_mem_pool(torch.cuda.MemPool())),
        ]:
            with self.subTest(label=label):
                torch.cuda.empty_cache()
                orig, new = self._alloc_record_free_sync(pool_ctx, s2, nbytes)
                self.assertEqual(
                    new,
                    orig,
                    lambda msg: f"{msg}\n[{label}] Block not reused after multi-stream free "
                    "-- free was likely deferred as if under graph capture",
                )

    def _reserved_bytes_by_private_pool(self, pool_id):
        return torch.cuda.memory_stats_as_nested_dict()[
            "reserved_bytes_by_private_pools"
        ][pool_id]

    def _check_reserved_bytes_by_private_pools(self):
        # 5M float32 elements = 20MB per tensor, above kMinLargeAlloc (10MB)
        NELEMS = 5 * 1024 * 1024
        TENSOR_SIZE = NELEMS * 4

        torch.cuda.empty_cache()
        torch.cuda.reset_accumulated_memory_stats()
        torch.cuda.reset_peak_memory_stats()

        # Case 1: Allocating multiple tensors increases reserved bytes for one pool.
        pool = torch.cuda.MemPool()
        pool_id = pool.id
        tensors = []
        prev = 0
        with torch.cuda.use_mem_pool(pool):
            for i in range(4):
                tensors.append(torch.randn(NELEMS, device="cuda", dtype=torch.float32))
                cur = self._reserved_bytes_by_private_pool(pool_id)["all"]["current"]
                self.assertGreaterEqual(cur, (i + 1) * TENSOR_SIZE)
                self.assertGreaterEqual(cur, prev)
                prev = cur
        reserved_after_alloc = self._reserved_bytes_by_private_pool(pool_id)["all"][
            "current"
        ]
        flat_pool_id = "_".join(str(part) for part in pool_id)
        stats = torch.cuda.memory_stats()
        self.assertEqual(
            stats[f"reserved_bytes_by_private_pools.{flat_pool_id}.all.current"],
            reserved_after_alloc,
        )

        # Case 2: empty_cache does not reduce private pool reserved bytes.
        del tensors
        torch.cuda.empty_cache()
        self.assertEqual(
            self._reserved_bytes_by_private_pool(pool_id)["all"]["current"],
            reserved_after_alloc,
        )

        # Case 3: Resetting stats does not reduce private pool reserved bytes.
        torch.cuda.reset_accumulated_memory_stats()
        torch.cuda.reset_peak_memory_stats()
        reserved_bytes = self._reserved_bytes_by_private_pool(pool_id)["all"]
        self.assertEqual(reserved_bytes["current"], reserved_after_alloc)
        self.assertEqual(reserved_bytes["peak"], reserved_after_alloc)
        self.assertEqual(reserved_bytes["allocated"], 0)
        self.assertEqual(reserved_bytes["freed"], 0)

        # Case 4: Deleting the pool zeros current bytes but preserves history.
        del pool
        torch.cuda.empty_cache()
        reserved_bytes = self._reserved_bytes_by_private_pool(pool_id)["all"]
        self.assertEqual(reserved_bytes["current"], 0)
        self.assertEqual(reserved_bytes["peak"], reserved_after_alloc)
        self.assertEqual(reserved_bytes["allocated"], 0)
        self.assertEqual(reserved_bytes["freed"], reserved_after_alloc)

        # Case 5: Two private pools maintain separate entries.
        pool1 = torch.cuda.MemPool()
        pool2 = torch.cuda.MemPool()
        pool1_id = pool1.id
        pool2_id = pool2.id
        with torch.cuda.use_mem_pool(pool1):
            t1 = torch.randn(NELEMS, device="cuda", dtype=torch.float32)
        reserved1 = self._reserved_bytes_by_private_pool(pool1_id)["all"]["current"]
        self.assertEqual(reserved1, TENSOR_SIZE)

        with torch.cuda.use_mem_pool(pool2):
            t2 = torch.randn(NELEMS, device="cuda", dtype=torch.float32)
        reserved2 = self._reserved_bytes_by_private_pool(pool2_id)["all"]["current"]
        self.assertEqual(reserved2, TENSOR_SIZE)

        # Deleting one pool zeros only that pool's current bytes.
        del t1
        del pool1
        torch.cuda.empty_cache()
        self.assertEqual(
            self._reserved_bytes_by_private_pool(pool1_id)["all"]["current"], 0
        )
        self.assertEqual(
            self._reserved_bytes_by_private_pool(pool2_id)["all"]["current"],
            TENSOR_SIZE,
        )

        # Deleting the second pool also zeros it, while the entry remains.
        del t2
        del pool2
        torch.cuda.empty_cache()
        self.assertEqual(
            self._reserved_bytes_by_private_pool(pool2_id)["all"]["current"], 0
        )

    @serialTest()
    def test_reserved_bytes_by_private_pools(self):
        self._check_reserved_bytes_by_private_pools()

    @serialTest()
    def test_reserved_bytes_by_private_pools_expandable(self):
        torch.cuda.empty_cache()
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        try:
            self._check_reserved_bytes_by_private_pools()
        finally:
            torch.cuda.empty_cache()
            # Test toggles expandable_segments internally; restore the
            # suite's baseline so subsequent tests see consistent state.
            torch.cuda.memory._set_allocator_settings(
                f"expandable_segments:{EXPANDABLE_SEGMENTS}"
            )

    @requires_cuda_python_bindings
    def test_use_uvm(self):
        with torch.cuda._use_uvm():
            x = torch.randn(256, 256, device="cuda")
            y = torch.randn(256, 256, device="cuda")
            z = x @ y
        self.assertEqual(z.shape, (256, 256))
        self.assertTrue(z.is_cuda)

    @unittest.skipIf(not TEST_MULTIGPU, "requires multiple GPUs")
    @requires_cuda_python_bindings
    def test_use_uvm_on_other_device(self):
        from cuda.bindings import runtime

        from torch.cuda._utils import _check_cuda_bindings

        with torch.cuda.device(0), torch.cuda._use_uvm(device=1):
            x = torch.empty(1024, device="cuda:1")
        attrs = _check_cuda_bindings(runtime.cudaPointerGetAttributes(x.data_ptr()))
        self.assertEqual(attrs.type, runtime.cudaMemoryType.cudaMemoryTypeManaged)

    @requires_cuda_python_bindings
    def test_use_uvm_numerics(self):
        torch.manual_seed(42)
        with torch.cuda._use_uvm():
            a_uvm = torch.randn(128, 128, device="cuda")
        torch.manual_seed(42)
        a_reg = torch.randn(128, 128, device="cuda")
        self.assertEqual(a_uvm, a_reg)

    @requires_cuda_python_bindings
    def test_use_uvm_oom_uses_caching_allocator_recovery(self):
        from cuda.bindings import runtime

        oom = (runtime.cudaError_t.cudaErrorMemoryAllocation, 0)
        with patch.object(runtime, "cudaMallocManaged", return_value=oom):
            with torch.cuda._use_uvm():
                with self.assertRaises(torch.OutOfMemoryError):
                    torch.empty(1, dtype=torch.uint8, device="cuda")

    @requires_cuda_python_bindings
    def test_use_uvm_advice_error_frees_allocation(self):
        from cuda.bindings import runtime

        success = runtime.cudaError_t.cudaSuccess
        ptr = 0x1234
        with (
            patch.object(runtime, "cudaMallocManaged", return_value=(success, ptr)),
            patch.object(runtime, "cudaDeviceGetAttribute", return_value=(success, 1)),
            patch.object(
                runtime,
                "cudaMemAdvise",
                return_value=(runtime.cudaError_t.cudaErrorInvalidValue,),
            ),
            patch.object(runtime, "cudaFree", return_value=(success,)) as cuda_free,
        ):
            with torch.cuda._use_uvm():
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"cudaMemAdvise\(SetPreferredLocation\).*"
                    r"(cudaErrorInvalidValue|invalid argument)",
                ):
                    torch.empty(1, dtype=torch.uint8, device="cuda")

        cuda_free.assert_called_once_with(ptr)

    @requires_cuda_python_bindings
    def test_use_uvm_backward(self):
        with torch.cuda._use_uvm():
            with torch.autograd.set_multithreading_enabled(False):
                model = torch.nn.Linear(512, 512, device="cuda")
                out = model(torch.randn(16, 512, device="cuda"))
                out.sum().backward()
        self.assertIsNotNone(model.weight.grad)
        self.assertEqual(model.weight.grad.shape, (512, 512))

    @requires_cuda_python_bindings
    def test_use_uvm_tensor_outlives_context(self):
        # Regression test: a tensor allocated inside _use_uvm() can outlive the
        # context, leaving its block cached in the PrivatePool until a later global
        # empty_cache() frees it. Before the fix the alloc/free ctypes closures
        # were GC'd by then, so the free dangled and segfaulted. Loop twice and
        # (where available) over a second device to exercise the now-shared
        # allocator across calls/devices.
        devices = [None]
        if torch.cuda.device_count() > 1:
            devices.append(1)
        for _ in range(2):
            for device in devices:
                with torch.cuda._use_uvm(device=device):
                    x = torch.randn(256, 256, device=device or "cuda")
                self.assertTrue(x.is_cuda)
                del x
                gc.collect()
                torch.cuda.empty_cache()


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCudaOptims(TestCase):
    # These tests will be instantiate with instantiate_device_type_tests
    # to apply the new OptimizerInfo structure.

    @onlyCUDA
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >=5.3 required for graphs"
    )
    @optims(
        [optim for optim in optim_db if optim.has_capturable_arg],
        dtypes=[torch.float32],
    )
    def test_graph_optims(self, device, dtype, optim_info):
        optim_cls = optim_info.optim_cls
        all_optim_inputs = _get_optim_inputs_including_global_cliquey_kwargs(
            device, dtype, optim_info, skip=("differentiable",)
        )

        steps_warmup = 3
        steps_train = 2

        for optim_input in all_optim_inputs:
            kwargs = optim_input.kwargs

            # lr and betas as a Tensor is not supported when capturable=False and foreach=True for torch.optim.adam
            # and torch.optim.adamw
            kwargs["lr"] = 0.1
            if optim_cls in (torch.optim.Adam, torch.optim.AdamW):
                kwargs["betas"] = (0.9, 0.99)

            for actually_do_graphs in (True, False):
                params = [
                    torch.randn((i + 5, i + 5), device=device) for i in range(2)
                ] + [torch.randn((), device=device)]
                params_control = [p.clone().requires_grad_() for p in params]
                params_graphed = [p.clone().requires_grad_() for p in params]

                grads = [
                    [torch.randn_like(p) for p in params]
                    for _ in range(steps_warmup + steps_train)
                ]

                # Control (capturable=False)
                kwargs["capturable"] = False

                opt = optim_cls(params_control, **kwargs)
                for i in range(steps_warmup + steps_train):
                    for j, p in enumerate(params_control):
                        p.grad = grads[i][j]
                    opt.step()

                # capturable=True
                kwargs["capturable"] = True
                opt = optim_cls(params_graphed, **kwargs)

                for i in range(steps_warmup):
                    for j, p in enumerate(params_graphed):
                        p.grad = grads[i][j]
                    opt.step()

                if actually_do_graphs:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        opt.step()

                for i in range(steps_train):
                    if actually_do_graphs:
                        for j, p in enumerate(params_graphed):
                            p.grad.copy_(grads[i + steps_warmup][j])
                        g.replay()
                    else:
                        # Passing capturable=True to the constructor and running without graphs should still be
                        # numerically correct, even if it's not ideal for performance.
                        for j, p in enumerate(params_graphed):
                            p.grad = grads[i + steps_warmup][j]
                        opt.step()

                for p_control, p_graphed in zip(params_control, params_graphed):
                    self.assertEqual(p_control, p_graphed)

    @onlyCUDA
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @optims(
        [
            optim
            for optim in optim_db
            if "fused" in optim.supported_impls and "cuda" in optim.supports_fused_on
        ],
        dtypes=[torch.float32],
    )
    def test_graph_scaling_fused_optimizers(self, device, dtype, optim_info):
        optim_cls = optim_info.optim_cls

        steps_warmup = 3
        steps_train = 2

        optim_inputs = optim_info.optim_inputs_func(device=device)

        for optim_input in optim_inputs:
            kwargs = optim_input.kwargs
            kwargs["fused"] = True

            for actually_do_graphs in (
                (True, False) if optim_info.has_capturable_arg else (True,)
            ):
                params = [torch.randn((i + 5, i + 5), device=device) for i in range(2)]
                params_control = [p.clone().requires_grad_() for p in params]
                params_graphed = [p.clone().requires_grad_() for p in params]

                # `GradScaler` in-place updates gradients thus it's necessary to duplicate gradients.
                grads = [
                    [torch.randn_like(p) for p in params]
                    for _ in range(steps_warmup + steps_train)
                ]
                with torch.no_grad():
                    grads_control = [[g.clone() for g in gs] for gs in grads]
                    grads_graphed = [[g.clone() for g in gs] for gs in grads]

                # Gradient Scaler
                scaler_for_control = torch.cuda.amp.GradScaler(init_scale=128.0)
                with torch.no_grad():
                    scaler_for_control._lazy_init_scale_growth_tracker(device)

                scaler_for_graphed = torch.cuda.amp.GradScaler()
                scaler_for_graphed.load_state_dict(scaler_for_control.state_dict())
                with torch.no_grad():
                    scaler_for_graphed._lazy_init_scale_growth_tracker(device)

                # Control (capturable=False)
                if optim_info.has_capturable_arg:
                    kwargs["capturable"] = False
                opt = optim_cls(params_control, **kwargs)

                for i in range(steps_warmup + steps_train):
                    for j, p in enumerate(params_control):
                        p.grad = grads_control[i][j]
                    scaler_for_control.step(opt)
                    scaler_for_control.update()

                # capturable=True
                if optim_info.has_capturable_arg:
                    kwargs["capturable"] = True
                opt = optim_cls(params_graphed, **kwargs)

                for i in range(steps_warmup):
                    for j, p in enumerate(params_graphed):
                        p.grad = grads_graphed[i][j]
                    scaler_for_graphed.step(opt)
                    scaler_for_graphed.update()

                if actually_do_graphs:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        scaler_for_graphed.step(opt)
                        scaler_for_graphed.update()

                for i in range(steps_train):
                    if actually_do_graphs:
                        for j, p in enumerate(params_graphed):
                            p.grad.copy_(grads_graphed[i + steps_warmup][j])
                        g.replay()
                    else:
                        # Passing capturable=True to the constructor and running without graphs should still be
                        # numerically correct, even if it's not ideal for performance.
                        for j, p in enumerate(params_graphed):
                            p.grad = grads_graphed[i + steps_warmup][j]
                        scaler_for_graphed.step(opt)
                        scaler_for_graphed.update()

                for p_control, p_graphed in zip(params_control, params_graphed):
                    self.assertEqual(p_control, p_graphed)

    # This test cases compares autocast scaling on a fused optim vs autocast scaling
    # on a forloop optim.
    @onlyNativeDeviceTypes
    @optims(
        [optim for optim in optim_db if "fused" in optim.supported_impls],
        dtypes=[torch.float32],
    )
    @decorateIf(
        unittest.skip("Optimizer does not support fused on this device"),
        lambda p: p["device"].split(":")[0] not in p["optim_info"].supports_fused_on,
    )
    def test_grad_scaling_autocast_fused_optimizers(self, device, dtype, optim_info):
        device = device.split(":")[0]
        if device not in optim_info.supports_fused_on:
            self.skipTest(
                f"{device} is not supported for fused on {optim_info.optim_cls.__name__}"
            )
        optim_inputs = optim_info.optim_inputs_func(device=device)
        optim_cls = optim_info.optim_cls
        for optim_input in optim_inputs:
            for _separate_unscale in (True, False):
                kwargs = optim_input.kwargs
                kwargs["fused"] = True
                torch.manual_seed(20)
                (
                    mod_control,
                    mod_scaling,
                    opt_control,
                    opt_scaling,
                    data,
                    loss_fn,
                    _,
                ) = _create_scaling_case(
                    optimizer_ctor=optim_cls, optimizer_kwargs=kwargs, device=device
                )
                optimizer_kwargs = deepcopy(kwargs)
                optimizer_kwargs["fused"] = False
                if "lr" not in kwargs:
                    # _create_scaling_case will set lr = 1.0 if optimizer_kwargs do not set lr
                    optimizer_kwargs["lr"] = 1.0
                opt_control = optim_cls(mod_control.parameters(), **optimizer_kwargs)
                scaler_scaling = torch.amp.GradScaler(device, init_scale=128.0)
                scaler_control = torch.amp.GradScaler(device, init_scale=128.0)

                tracker = TensorTracker()
                # Increase the tolerance for param and (max_)exp_avg_sq when betas aren't tensors
                # cuz the discrepancy between double vs float betas becomes too big. When Tensor
                # betas are used, fused and forloop both would have float betas and the default
                # tolerances are fine.
                assert_eq_kwargs = {}
                if "betas" in opt_control.param_groups[0] and not torch.is_tensor(
                    opt_control.param_groups[0]["betas"][0]
                ):
                    assert_eq_kwargs = {"atol": 2e-5, "rtol": 2e-5}
                for input, target in data:
                    opt_control.zero_grad()
                    with torch.autocast(device_type=device, dtype=torch.half):
                        output_control = mod_control(input)
                        loss_control = loss_fn(output_control, target)
                    scaler_control.scale(loss_control).backward()
                    scaler_control.step(opt_control)
                    scaler_control.update()

                    opt_scaling.zero_grad()
                    with torch.autocast(device_type=device, dtype=torch.half):
                        output_scaling = mod_scaling(input)
                        loss_scaling = loss_fn(output_scaling, target)
                    scaler_scaling.scale(loss_scaling).backward()
                    if _separate_unscale:
                        scaler_scaling.unscale_(opt_scaling)
                    scaler_scaling.step(opt_scaling)
                    scaler_scaling.update()

                    tracker.add(loss_control)
                    tracker.pop_check_set(loss_scaling, self)
                    for param_control, param_scaling in zip(
                        mod_control.parameters(), mod_scaling.parameters()
                    ):
                        tracker.add(param_control.grad)
                        tracker.pop_check_set(param_scaling.grad, self)
                        tracker.add(param_control)
                        tracker.pop_check_set(param_scaling, self, assert_eq_kwargs)

                        state_control, state_scaling = (
                            opt_control.state[param_control],
                            opt_scaling.state[param_scaling],
                        )

                        for k in state_control:
                            actual = state_scaling[k]
                            if k == "step":
                                actual = actual.squeeze()
                            tracker.add(state_control[k])
                            tracker.pop_check_set(
                                actual,
                                self,
                                assert_eq_kwargs
                                if k == "exp_avg_sq" or k == "max_exp_avg_sq"
                                else {},
                            )

    @onlyCUDA
    @parametrize("in_place_unscale", [False, True])
    @optims(
        [optim for optim in optim_db if "cuda" in optim.supports_fused_on],
        dtypes=[torch.float32],
    )
    def test_grad_scaler_with_preset_grad_scale(
        self, device, dtype, optim_info, in_place_unscale
    ):
        weight = torch.ones((5, 5), device="cuda", requires_grad=True)
        weight.grad = torch.full_like(weight, fill_value=15)
        opt = optim_info.optim_cls([weight], lr=0.1, fused=True)
        scaler = torch.amp.GradScaler(init_scale=5)

        # simulate scaling a loss
        scaler.scale(torch.ones(5))

        if in_place_unscale:
            scaler.unscale_(opt)
            # the gradient should have been divided in-place
            self.assertEqual(weight.grad, torch.full_like(weight, fill_value=3))

        # the user sets a `grad_scale` value which should be fused with the optimizer step
        opt.grad_scale = torch.Tensor([3]).cuda()
        scaler.step(opt)

        # check that the user's grad_scale was respected (i.e. the gradient was divided by 5 * 3)
        self.assertEqual(weight.grad, torch.full_like(weight, fill_value=1))

    @onlyCUDA
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @parametrize("foreach, fused", [(False, False), (True, False), (False, True)])
    @optims(
        [
            optim
            for optim in optim_db
            if "foreach" in optim.supported_impls and "cuda" in optim.supports_fused_on
        ],
        dtypes=[torch.float32],
    )
    def test_graph_grad_scaling(self, device, dtype, optim_info, foreach, fused):
        torch.cuda.empty_cache()

        scaler = torch.amp.GradScaler(device="cuda", init_scale=4.0)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()

        weight = torch.ones((100,), device="cuda", requires_grad=True)
        opt = optim_info.optim_cls([weight], lr=0.1, foreach=foreach, fused=fused)
        static_input = torch.ones_like(weight)
        static_grad = torch.ones_like(weight)

        # warmup
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            loss = (weight.half() * static_input).sum()
            scaler.scale(loss).backward()
        torch.cuda.current_stream().wait_stream(s)

        opt.zero_grad(set_to_none=True)

        # capture
        with torch.cuda.stream(s):
            g.capture_begin()
            loss = (weight.half() * static_input).sum()
            scaler.scale(loss).backward()
            g.capture_end()

        input_vals = [5, 20000, 5, 40000]
        # If the scale gets updated properly, these are the scale, growth tracker,
        # and grad values we expect.
        expected_scales = [4, 2, 2, 1]
        expected_growth_trackers = [1, 0, 1, 0]
        expected_grad_vals = [5 * 4, float("inf"), 5 * 2, float("inf")]

        for data, scale, growth_tracker, grad_val in zip(
            input_vals, expected_scales, expected_growth_trackers, expected_grad_vals
        ):
            static_input.fill_(data)
            g.replay()
            self.assertEqual(weight.grad, torch.full_like(weight.grad, grad_val))
            scaler.step(opt)
            scaler.update()
            self.assertEqual(scaler._scale, scale)
            self.assertEqual(scaler._growth_tracker, growth_tracker)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
class TestGDS(TestCase):
    def _get_tmp_dir_fs_type(self):
        my_path = os.path.realpath(tempfile.gettempdir())
        root_type = ""
        for part in psutil.disk_partitions():
            if part.mountpoint == "/":
                root_type = part.fstype
                continue
            if part.mountpoint == my_path:
                return part.fstype
        return root_type

    def _require_gds(self):
        # GDS needs the cuFile/hipFile bindings built in. Filesystems other than
        # ext4/xfs also need compat mode, which falls back to POSIX I/O.
        if not torch.cuda.gds.is_available():
            self.skipTest("GDS (cuFile/hipFile) not built into this install")
        if self._get_tmp_dir_fs_type() in ("ext4", "xfs"):
            return
        # hipFile registers any file and only fails the I/O without compat mode.
        allow_compat = os.getenv("HIPFILE_ALLOW_COMPAT_MODE", "").lower()
        if TEST_WITH_ROCM and allow_compat == "false":
            self.skipTest("hipFile requires compat mode on this filesystem")
        # cuFile refuses to register the file without compat mode.
        with TemporaryFileName() as f:
            try:
                file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            except RuntimeError as e:
                if "HandleRegister failed" not in str(e):
                    raise
                self.skipTest(f"cuFile requires compat mode on this filesystem: {e}")
            src = torch.empty(1, device="cuda")
            self.assertEqual(file.save_storage(src.untyped_storage()), src.nbytes)

    def test_gds_is_available(self):
        # is_available() must be callable and return a bool even when GDS is off.
        self.assertIsInstance(torch.cuda.gds.is_available(), bool)

    def test_gds_read_write_tensors(self):
        # Register buffers, pack two tensors at different offsets, read them back.
        self._require_gds()
        src1 = torch.randn(1024, device="cuda")
        src2 = torch.randn(2, 1024, device="cuda")
        s1, s2 = src1.untyped_storage(), src2.untyped_storage()
        torch.cuda.gds.gds_register_buffer(s1)
        torch.cuda.gds.gds_register_buffer(s2)
        dest1 = torch.empty(1024, device="cuda")
        dest2 = torch.empty(2, 1024, device="cuda")
        d1, d2 = dest1.untyped_storage(), dest2.untyped_storage()
        try:
            with TemporaryFileName() as f:
                file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
                self.assertEqual(file.save_storage(s1, offset=0), s1.nbytes())
                self.assertEqual(file.save_storage(s2, offset=s1.nbytes()), s2.nbytes())
                self.assertEqual(file.load_storage(d1, offset=0), d1.nbytes())
                self.assertEqual(file.load_storage(d2, offset=s1.nbytes()), d2.nbytes())
            self.assertEqual(src1, dest1)
            self.assertEqual(src2, dest2)
        finally:
            torch.cuda.gds.gds_deregister_buffer(s1)
            torch.cuda.gds.gds_deregister_buffer(s2)

    def test_gds_read_write_without_register_buffer(self):
        # gds_register_buffer is a performance optimization, not required for I/O.
        self._require_gds()
        src = torch.arange(4096, device="cuda", dtype=torch.float32)
        dest = torch.empty_like(src)
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            self.assertEqual(file.save_storage(src.untyped_storage()), src.nbytes)
            self.assertEqual(file.load_storage(dest.untyped_storage()), dest.nbytes)
        self.assertEqual(src, dest)

    def test_gds_stream_ordered(self):
        # The blocking transfers wait for the kernels already enqueued on the
        # current (side) stream before transferring.
        self._require_gds()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), TemporaryFileName() as f:
            src = torch.empty(4096, device="cuda")
            dest = torch.empty_like(src)
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            # Each kernel is enqueued while the device sleeps, so a transfer
            # that does not wait for it would save stale data from src, or have
            # its loaded data overwritten by dest.zero_().
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            src.normal_()
            self.assertEqual(file.save_storage(src.untyped_storage()), src.nbytes)
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            dest.zero_()
            self.assertEqual(file.load_storage(dest.untyped_storage()), dest.nbytes)
            self.assertEqual(src, dest)

    def test_gds_graph_capture_unsupported(self):
        # Waiting for the stream would invalidate the capture, and the stream
        # APIs do not support CUDA graphs. Each call is rejected before touching
        # the stream, so the capture remains usable.
        self._require_gds()
        storage = torch.empty(1024, device="cuda").untyped_storage()
        x = torch.zeros(1, device="cuda")
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            transfers = (
                file.save_storage,
                file.load_storage,
                file.save_storage_async,
                file.load_storage_async,
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for transfer in transfers:
                    with self.assertRaisesRegex(
                        RuntimeError, "not supported during CUDA graph capture"
                    ):
                        transfer(storage)
                # Continue recording work within the CUDA graph.
                x.add_(1)
        g.replay()
        self.assertEqual(x.item(), 1)

    @parametrize("dtype", [torch.float32, torch.float64, torch.int64, torch.uint8])
    def test_gds_dtypes(self, dtype):
        # The transfer is a raw-byte copy, so it must round-trip any dtype.
        self._require_gds()
        if dtype.is_floating_point:
            src = torch.randn(4096, device="cuda", dtype=dtype)
        else:
            src = torch.randint(0, 128, (4096,), device="cuda", dtype=dtype)
        dest = torch.empty_like(src)
        torch.cuda.gds.gds_register_buffer(src.untyped_storage())
        try:
            with TemporaryFileName() as f:
                file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
                self.assertEqual(file.save_storage(src.untyped_storage()), src.nbytes)
                self.assertEqual(file.load_storage(dest.untyped_storage()), dest.nbytes)
            self.assertEqual(src, dest)
        finally:
            torch.cuda.gds.gds_deregister_buffer(src.untyped_storage())

    def test_gds_handle_register_deregister(self):
        # Explicit handle lifecycle plus the guard assertions in GdsFile.
        self._require_gds()
        storage = torch.randn(1024, device="cuda").untyped_storage()
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            # The constructor already registered the handle.
            self.assertIsNotNone(file.handle)
            with self.assertRaisesRegex(
                AssertionError, "Cannot register a handle that is already registered"
            ):
                file.register_handle()
            file.deregister_handle()
            self.assertIsNone(file.handle)
            # Operations without a registered handle are rejected.
            with self.assertRaisesRegex(
                AssertionError, "Cannot deregister a handle that is not registered"
            ):
                file.deregister_handle()
            with self.assertRaisesRegex(
                AssertionError, "Cannot save data to a file that is not registered"
            ):
                file.save_storage(storage)
            with self.assertRaisesRegex(
                AssertionError, "Cannot load data from a file that is not registered"
            ):
                file.load_storage(storage)
            with self.assertRaisesRegex(
                AssertionError, "Cannot save data to a file that is not registered"
            ):
                file.save_storage_async(storage)
            with self.assertRaisesRegex(
                AssertionError, "Cannot load data from a file that is not registered"
            ):
                file.load_storage_async(storage)
            # Re-registering restores usability.
            file.register_handle()
            self.assertIsNotNone(file.handle)
            self.assertEqual(file.save_storage(storage), storage.nbytes())

    @unittest.skipIf(not TEST_WITH_ROCM, "hipFile transfer size limit")
    @largeTensorTest("3GB", "cuda")
    def test_gds_hipfile_transfer_size_limit(self):
        # hipFile silently truncates transfers to MAX_RW_COUNT, so GdsFile
        # rejects larger storages.
        self._require_gds()
        storage = torch.UntypedStorage(2**31, device="cuda")
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            transfers = (
                file.save_storage,
                file.load_storage,
                file.save_storage_async,
                file.load_storage_async,
            )
            for transfer in transfers:
                with self.assertRaisesRegex(RuntimeError, "transfers at most"):
                    transfer(storage)

    def test_gds_async_stream_ordered(self):
        # The transfers run on the current (side) stream after the kernels that
        # produce src.
        self._require_gds()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), TemporaryFileName() as f:
            src = torch.empty(4096, device="cuda")
            dest = torch.zeros_like(src)
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            # The work to modify src will be enqueued while the device sleeps,
            # and the data will be stale until the sleep finishes.
            # If the save_storage/load_storage calls are not stream ordered,
            # they will read stale data from src.
            src.normal_()
            bytes_written = file.save_storage_async(src.untyped_storage())
            bytes_read = file.load_storage_async(dest.untyped_storage())
            stream.synchronize()
            self.assertEqual(src, dest)
        self.assertEqual(bytes_written.item(), src.nbytes)
        self.assertEqual(bytes_read.item(), src.nbytes)

    def test_gds_async_deregister_waits(self):
        # Deregistering the handle waits for pending async I/O on it, and the
        # I/O does not depend on the caller keeping the returned count alive.
        self._require_gds()
        src = torch.empty(4096, device="cuda")
        dest = torch.empty_like(src)
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            src.normal_()
            file.save_storage_async(src.untyped_storage())
            file.deregister_handle()
            # Deregistering the handle should wait for pending async I/O.
            self.assertTrue(torch.cuda.current_stream().query())
            file.register_handle()
            self.assertEqual(file.load_storage(dest.untyped_storage()), dest.nbytes)
            self.assertEqual(src, dest)
            # Deleting the file deregisters the handle, so it waits too.
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            file.save_storage_async(src.untyped_storage())
            del file
            self.assertTrue(torch.cuda.current_stream().query())

    def test_gds_async_deregister_waits_after_error(self):
        # An async call that raises may still have enqueued work on the handle,
        # so deregistering must wait for it too.
        self._require_gds()
        save_async = torch._C._gds_save_storage_async

        def failing_save(*args):
            save_async(*args)
            raise RuntimeError("injected failure")

        storage = torch.empty(4096, device="cuda").untyped_storage()
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            with patch.object(torch._C, "_gds_save_storage_async", failing_save):
                with self.assertRaisesRegex(RuntimeError, "injected failure"):
                    file.save_storage_async(storage)
            file.deregister_handle()
            self.assertTrue(torch.cuda.current_stream().query())

    def test_gds_async_deregister_buffer_waits(self):
        # Deregistering a buffer waits for pending async I/O on it. hipFile
        # rejects deregistering a buffer with operations outstanding.
        self._require_gds()
        src = torch.empty(4096, device="cuda")
        torch.cuda.gds.gds_register_buffer(src.untyped_storage())
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            src.normal_()
            file.save_storage_async(src.untyped_storage())
            torch.cuda.gds.gds_deregister_buffer(src.untyped_storage())
            self.assertTrue(torch.cuda.current_stream().query())

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_gds_async_deregister_waits_multi_gpu(self):
        # Each device's default stream has the same file handle, so the pending
        # I/O on both must still be waited for.
        self._require_gds()
        storages = [
            torch.empty(4096, device=f"cuda:{i}").untyped_storage() for i in range(2)
        ]
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_CREAT | os.O_RDWR)
            with torch.cuda.device(0):
                torch.cuda._sleep(int(100 * get_cycles_per_ms()))
            file.save_storage_async(storages[0])
            file.save_storage_async(storages[1], offset=storages[0].nbytes())
            file.deregister_handle()
            for i in range(2):
                self.assertTrue(torch.cuda.current_stream(i).query())

    def test_gds_async_failure_reported(self):
        # Writing through a read-only fd must not report success: the error
        # is raised at enqueue or reported as a negative byte count.
        self._require_gds()
        storage = torch.empty(4096, device="cuda").untyped_storage()
        with TemporaryFileName() as f:
            file = torch.cuda.gds.GdsFile(f, os.O_RDONLY)
            try:
                written = file.save_storage_async(storage)
            except RuntimeError:
                return
            torch.cuda.current_stream().synchronize()
            self.assertLess(written.item(), 0)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
class TestCudaAutocast(TestAutocast):
    def setUp(self):
        super().setUp()
        self.autocast_lists = AutocastTestLists(torch.device("cuda:0"))

    def tearDown(self):
        del self.autocast_lists
        super().tearDown()

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_torch_fp16(self):
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            for op_with_args in self.autocast_lists.torch_fp16:
                skip_test = False
                op, args = op_with_args[0], op_with_args[1]
                if len(op_with_args) == 3:
                    skip_test = op_with_args[2]  # TEST_WITH_ROCM
                if not skip_test:
                    self._run_autocast_outofplace(
                        op, args, torch.float16, device="cuda", amp_dtype=torch.float16
                    )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_torch_bf16(self):
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            for op_with_args in self.autocast_lists.torch_fp16:
                skip_test = False
                op, args = op_with_args[0], op_with_args[1]
                if len(op_with_args) == 3:
                    skip_test = op_with_args[2]  # TEST_WITH_ROCM
                should_error_from_cudnn = "cudnn" in op and (
                    "TORCH_CUDNN_V8_API_DISABLED" in os.environ
                    and int(os.environ["TORCH_CUDNN_V8_API_DISABLED"])
                    or torch.cuda.get_device_capability() < (8, 0)
                )
                should_error_from_not_implemented = should_error_from_cudnn
                if not skip_test:
                    if should_error_from_not_implemented:
                        with self.assertRaises(
                            RuntimeError,
                            msg=str(op) + " should not be supported for bfloat16!",
                        ):
                            self._run_autocast_outofplace(
                                op, args, torch.bfloat16, device="cuda"
                            )
                    else:
                        if torch.cuda.is_bf16_supported():
                            self._run_autocast_outofplace(
                                op, args, torch.bfloat16, device="cuda"
                            )
                        else:
                            with self.assertRaisesRegex(
                                RuntimeError, "Device does not support bfloat16"
                            ):
                                self._run_autocast_outofplace(
                                    op, args, torch.bfloat16, device="cuda"
                                )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_torch_fp32(self):
        for op_with_args in self.autocast_lists.torch_fp32:
            op, args, maybe_kwargs = self.args_maybe_kwargs(op_with_args)
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cuda",
                add_kwargs=maybe_kwargs,
                amp_dtype=torch.float16,
            )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_torch_need_autocast_promote(self):
        for op, args in self.autocast_lists.torch_need_autocast_promote:
            self._run_autocast_outofplace(
                op, args, torch.float32, device="cuda", amp_dtype=torch.float16
            )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_torch_expect_builtin_promote(self):
        for op, args, out_type in self.autocast_lists.torch_expect_builtin_promote:
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cuda",
                out_type=out_type,
                amp_dtype=torch.float16,
            )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_nn_fp16(self):
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            for op, args in self.autocast_lists.nn_fp16:
                self._run_autocast_outofplace(
                    op,
                    args,
                    torch.float16,
                    device="cuda",
                    module=torch._C._nn,
                    amp_dtype=torch.float16,
                )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_nn_bf16(self):
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            for op, args in self.autocast_lists.nn_fp16:
                if torch.cuda.is_bf16_supported():
                    self._run_autocast_outofplace(
                        op, args, torch.bfloat16, device="cuda", module=torch._C._nn
                    )
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "Device does not support bfloat16"
                    ):
                        self._run_autocast_outofplace(
                            op, args, torch.bfloat16, device="cuda", module=torch._C._nn
                        )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_nn_fp32(self):
        for op, args in self.autocast_lists.nn_fp32:
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cuda",
                module=torch._C._nn,
                amp_dtype=torch.float16,
            )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_linalg_fp16(self):
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            for op, args in self.autocast_lists.linalg_fp16:
                self._run_autocast_outofplace(
                    op,
                    args,
                    torch.float16,
                    device="cuda",
                    module=torch._C._linalg,
                    amp_dtype=torch.float16,
                )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_methods_fp16(self):
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            for op, args in self.autocast_lists.methods_fp16:
                self._run_autocast_outofplace(
                    op,
                    args,
                    torch.float16,
                    device="cuda",
                    module=None,
                    amp_dtype=torch.float16,
                )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_methods_fp32(self):
        for op, args in self.autocast_lists.methods_fp32:
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cuda",
                module=None,
                amp_dtype=torch.float16,
            )

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_methods_expect_builtin_promote(self):
        for op, args, out_type in self.autocast_lists.methods_expect_builtin_promote:
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cuda",
                module=None,
                out_type=out_type,
                amp_dtype=torch.float16,
            )

    def test_autocast_banned(self):
        with torch.autocast("cuda"):
            for op, args, module in self.autocast_lists.banned:
                with self.assertRaises(RuntimeError):
                    getattr(module, op)(*args)

    def test_autocast_ignored_types(self):
        with torch.autocast("cuda"):
            for ignore_type in (torch.double, torch.int32):
                a_ignore = torch.ones((8, 8), dtype=ignore_type, device="cuda:0")
                b_ignore = torch.ones((8, 8), dtype=ignore_type, device="cuda:0")
                c_16 = torch.ones((8, 8), dtype=torch.float16, device="cuda:0")

                # Tests if CastPolicy::fp16 ops ignore double and int
                # Currently, no ops belonging to this policy support integer inputs.
                if ignore_type is torch.double:
                    with self.assertRaises(RuntimeError):
                        torch.mm(a_ignore, c_16)
                    with torch.autocast("cuda", enabled=False):
                        type_no_autocast = torch.mm(a_ignore, b_ignore).dtype
                    self.assertTrue(
                        torch.mm(a_ignore, b_ignore).dtype is type_no_autocast
                    )

                # Tests if CastPolicy::fp32 ops ignore double and int
                with torch.autocast("cuda", enabled=False):
                    type_no_autocast = torch.pow(a_ignore, 2.0).dtype
                self.assertTrue(torch.pow(a_ignore, 2.0).dtype is type_no_autocast)

                # Tests if CastPolicy::fp32_set_opt_dtype ops ignore double and int
                with torch.autocast("cuda", enabled=False):
                    type_no_autocast = torch.sum(a_ignore).dtype
                self.assertTrue(torch.sum(a_ignore).dtype is type_no_autocast)

                # Tests if CastPolicy::fp32_append_dtype ops ignore double and int
                # Currently, no ops belonging to this policy support integer inputs.
                if ignore_type is torch.double:
                    with torch.autocast("cuda", enabled=False):
                        type_no_autocast = torch.norm(a_ignore).dtype
                    self.assertTrue(torch.norm(a_ignore).dtype is type_no_autocast)

    def test_autocast_custom_enabled(self):
        class MyMM(torch.autograd.Function):
            @staticmethod
            @torch.amp.custom_fwd(device_type="cuda")
            def forward(ctx, a, b):
                self.assertTrue(a.dtype is torch.float32)
                self.assertTrue(b.dtype is torch.float32)
                self.assertTrue(torch.is_autocast_enabled())
                ctx.save_for_backward(a, b)
                return a.mm(b)

            @staticmethod
            @torch.amp.custom_bwd(device_type="cuda")
            def backward(ctx, grad):
                self.assertTrue(torch.is_autocast_enabled())
                a, b = ctx.saved_tensors
                a_grad, b_grad = grad.mm(b.t()), a.t().mm(grad)
                self.assertTrue(a_grad.dtype is dtype and b_grad.dtype is dtype)
                return a_grad, b_grad

        mymm = MyMM.apply

        x = torch.randn((8, 8), device="cuda", dtype=torch.float32, requires_grad=True)
        y = torch.randn((8, 8), device="cuda", dtype=torch.float32, requires_grad=True)

        dtypes = (torch.float16, torch.bfloat16) if TEST_BF16 else (torch.float16,)
        for dtype in dtypes:
            with torch.autocast(device_type="cuda", dtype=dtype):
                output = mymm(x, y)
                self.assertTrue(output.dtype is dtype)
                loss = output.sum()
            loss.backward()

    def test_autocast_custom_cast_inputs(self):
        class MyMM(torch.autograd.Function):
            @staticmethod
            @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)
            def forward(ctx, a, container, expect_type):
                b = container[1][0]
                self.assertTrue(a.dtype is expect_type)
                self.assertTrue(b.dtype is expect_type)
                self.assertFalse(torch.is_autocast_enabled())
                ctx.save_for_backward(a, b)
                return a.mm(b)

            @staticmethod
            @torch.amp.custom_bwd(device_type="cuda")
            def backward(ctx, grad):
                self.assertFalse(torch.is_autocast_enabled())
                a, b = ctx.saved_tensors
                return grad.mm(b.t()), None, None

        mymm = MyMM.apply

        x = torch.randn((8, 8), device="cuda", dtype=torch.float16, requires_grad=True)
        # Puts one input tensor in a nested container.  y's contained Tensor won't receive a gradient,
        # because torch.autograd.Function can't hand gradients back to non-Tensor forward arguments.
        # Sets requires_grad=False explicitly so we don't lie about expecting a gradient.
        y = (
            0,
            {
                0: torch.randn(
                    (8, 8), device="cuda", dtype=torch.float16, requires_grad=False
                )
            },
        )

        with torch.autocast("cuda"):
            output = mymm(x, y, torch.float32)
            self.assertTrue(output.dtype is torch.float32)
            loss = output.sum()
        loss.backward()

        # Tests if custom_fwd becomes a no-op when mymm runs outside an autocast-enabled region.
        output = mymm(x, y, torch.float16)
        self.assertTrue(output.dtype is torch.float16)
        loss = output.sum()
        loss.backward()

    def test_autocast_custom_deprecated_warning(self):
        with warnings.catch_warnings(record=True) as w:

            class MyMM(torch.autograd.Function):
                @staticmethod
                @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
                def forward(ctx, x, y):
                    ctx.save_for_backward(x, y)
                    self.assertFalse(torch.is_autocast_enabled())
                    return x + y

                @staticmethod
                @torch.cuda.amp.custom_bwd
                def backward(ctx, grad):
                    _, _ = ctx.saved_tensors
                    self.assertFalse(torch.is_autocast_enabled())
                    return grad, grad

        self.assertRegex(
            str(w[0].message), r"`torch.cuda.amp.custom_fwd\(args...\)` is deprecated."
        )
        self.assertRegex(
            str(w[1].message), r"`torch.cuda.amp.custom_bwd\(args...\)` is deprecated."
        )

        mymm = MyMM.apply
        x = torch.randn(3, 3, requires_grad=True)
        y = torch.randn(3, 3, requires_grad=True)
        with torch.amp.autocast("cuda"):
            output = mymm(x, y)
            loss = output.sum()
        loss.backward()

    def test_autocast_boxed_cpu_cat_stack(self):
        unit = torch.jit.CompilationUnit(
            "def boxed_cat_stack(a: Tensor, b: Tensor) -> Tensor:\n"
            "    c = torch.cat([a, b], 0)\n"
            "    return torch.stack([c, c], 0)\n"
        )
        a = torch.randn(1, device="cpu")
        b = torch.randn(1, device="cpu")
        with torch.autocast("cuda", enabled=True):
            result = unit.boxed_cat_stack(a, b)
        c = torch.cat([a, b], 0)
        self.assertEqual(result, torch.stack([c, c], 0))

    # cudnn RNNs require special backend handling (weights are cast to FP16 and reflattened)
    # so they get a dedicated test.
    # Despite the large number of RNN cases it tries, the test takes < 15 seconds on a Titan V (similar to V100).
    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_autocast_rnn(self):
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            # seq, batch, features, hidden size
            clses = ("RNN", "GRU", "LSTM")
            T, B, F, H = 3, 4, 5, 6
            dtypes = (torch.float16, torch.float32)
            input_layouts = ("seq_first", "batch_first", "packed")

            for (
                cls,
                num_layers,
                bias,
                input_layout,
                bidirectional,
                try_nonpreflattened_weights,
                input_dtype,
                hidden_dtype,
                weight_dtype,
            ) in product(
                clses,
                (1, 2),
                (True, False),
                input_layouts,
                (True, False),
                (True, False),
                dtypes,
                dtypes,
                dtypes,
            ):
                if input_layout == "seq_first":
                    batch_first = False
                    x = torch.randn((T, B, F), device="cuda", dtype=input_dtype)
                elif input_layout == "batch_first":
                    batch_first = True
                    x = torch.randn((B, T, F), device="cuda", dtype=input_dtype)
                elif input_layout == "packed":
                    batch_first = False
                    x = torch.nn.utils.rnn.pack_padded_sequence(
                        torch.randn((T, B, F), device="cuda", dtype=input_dtype),
                        lengths=(3, 2, 1, 3),
                        enforce_sorted=False,
                    )

                rnn = (
                    getattr(torch.nn, cls)(
                        F,
                        H,
                        num_layers=num_layers,
                        bidirectional=bidirectional,
                        bias=bias,
                        batch_first=batch_first,
                    )
                    .cuda()
                    .to(dtype=weight_dtype)
                )

                if try_nonpreflattened_weights:
                    for p in rnn.parameters():
                        with torch.no_grad():
                            p.set_(p.clone())

                h = torch.randn(
                    (num_layers * (2 if bidirectional else 1), B, H),
                    device="cuda",
                    dtype=hidden_dtype,
                )
                if cls == "LSTM":
                    c = torch.randn(
                        (num_layers * (2 if bidirectional else 1), B, H),
                        device="cuda",
                        dtype=hidden_dtype,
                    )
                    h = (h, c)

                with torch.autocast("cuda"):
                    out, h_out = rnn(x, h)
                out = out.data if input_layout == "packed" else out
                self.assertEqual(out.dtype, torch.float16)
                # Autocast wrapper requires at::_cudnn_rnn is autograd-exposed.  This check can't guarantee
                # at::_cudnn_rnn is autograd-exposed, but if it fires, it indicates some funny business has
                # occurred and we should double check that at::_cudnn_rnn remains autograd-exposed.
                self.assertEqual(
                    out.grad_fn.name(),
                    "MiopenRnnBackward0" if torch.version.hip else "CudnnRnnBackward0",
                )
                out.sum().backward()
                grads = [p.grad.clone() for p in rnn.parameters()]

                rnn.zero_grad()

                if cls == "LSTM":
                    out_control, h_out_control = rnn.to(dtype=torch.float16)(
                        x.half(), (h[0].half(), h[1].half())
                    )
                else:
                    out_control, h_out_control = rnn.to(dtype=torch.float16)(
                        x.half(), h.half()
                    )
                out_control = (
                    out_control.data if input_layout == "packed" else out_control
                )
                out_control.sum().backward()
                grads_control = [p.grad.clone() for p in rnn.parameters()]

                # Compares with default tolerances, even for FP16 execution.  Barring nondeterminism,
                # autocast and control results should be bitwise identical.
                self.assertEqual(out, out_control)

                if cls == "LSTM":
                    self.assertTrue(
                        h_out[0].dtype is torch.float16
                        and h_out[1].dtype is torch.float16
                    )
                    self.assertEqual(h_out[0], h_out_control[0])
                    self.assertEqual(h_out[1], h_out_control[1])
                else:
                    self.assertEqual(h_out.dtype, torch.float16)
                    self.assertEqual(h_out, h_out_control)
                for grad, grad_control in zip(grads, grads_control):
                    self.assertEqual(grad.half(), grad_control)

    @unittest.skipIf(not TEST_CUDNN, "CUDNN not available")
    def test_rnn_packed_sequence_batch_sizes_must_be_cpu(self):
        # Verify that passing batch_sizes on CUDA raises an error instead of segfaulting
        data = torch.randn([18, 16], dtype=torch.float32, device="cuda")
        batch_sizes = torch.tensor([8, 6, 4], dtype=torch.int64, device="cuda")
        hx = torch.randn([1, 8, 32], dtype=torch.float32, device="cuda")
        params = [
            torch.randn([32, 16], dtype=torch.float32, device="cuda"),
            torch.randn([32, 32], dtype=torch.float32, device="cuda"),
        ]

        def run_rnn():
            torch.ops.aten.rnn_relu(
                data,
                batch_sizes=batch_sizes,
                hx=hx,
                params=params,
                has_biases=False,
                num_layers=1,
                dropout=0.5,
                train=False,
                bidirectional=False,
            )

        with self.assertRaisesRegex(
            RuntimeError, "batch_sizes tensor should be on CPU"
        ):
            run_rnn()

        with torch.backends.cudnn.flags(enabled=False):
            with self.assertRaisesRegex(
                RuntimeError, "batch_sizes tensor should be on CPU"
            ):
                run_rnn()

    @serialTest()
    def test_autocast_cache_leak(self):
        # Reported at https://github.com/pytorch/pytorch/issues/48049
        # Test is used to check, if autocast recaches the same parameters
        # when executed in a `torch.no_grad()` block.

        linear = torch.nn.Linear(10, 10).to("cuda")
        data = torch.randn(1, 10, device="cuda")

        with torch.autocast("cuda"):
            with torch.no_grad():
                out = linear(data)
                first_iter_mem = torch.cuda.memory_allocated()
                for _ in range(3):
                    out = linear(data)
                self.assertEqual(first_iter_mem, torch.cuda.memory_allocated())

    def test_autocast_checkpointing(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(8, 8), torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)
        ).cuda()
        input = torch.rand(
            (8, 8), device="cuda", dtype=torch.float16, requires_grad=True
        )
        for reentrant in (True, False):
            with torch.autocast("cuda"):
                output = checkpoint_sequential(model, 2, input, use_reentrant=reentrant)
            self.assertTrue(output.requires_grad)
            self.assertTrue(output.dtype is torch.float16)
            output.sum().backward()

    def test_cuda_autocast_deprecated_warning(self):
        with self.assertWarnsRegex(
            FutureWarning,
            r"`torch.cuda.amp.autocast\(args...\)` is deprecated. Please use `torch.amp.autocast\('cuda', args...\)` instead.",
        ):
            with torch.cuda.amp.autocast():
                _ = torch.ones(10)


class TestCompileKernel(TestCase):
    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel(self):
        # Simple vector addition kernel
        kernel_source = """
        __global__ void add_tensors(const float* a, const float* b, float* c, int n) {
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < n)
                c[i] = a[i] + b[i];
        }
        """

        # Compile the kernel
        from torch.cuda import _compile_kernel

        add_kernel = _compile_kernel(kernel_source, "add_tensors")

        # Prepare data
        N = 1024
        a = torch.rand(N, device="cuda")
        b = torch.rand(N, device="cuda")
        c = torch.empty_like(a)

        # Calculate grid and block dimensions
        threads_per_block = 256
        blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

        # Launch kernel
        add_kernel(
            grid=(blocks_per_grid, 1, 1),
            block=(threads_per_block, 1, 1),
            args=[a, b, c, N],
        )

        # Verify results
        expected = a + b
        self.assertEqual(c, expected)

        # Test with different tensor types
        a_int = torch.randint(0, 100, (N,), device="cuda", dtype=torch.int32)
        b_int = torch.randint(0, 100, (N,), device="cuda", dtype=torch.int32)
        c_int = torch.empty_like(a_int)

        # Integer addition kernel
        int_kernel_source = """
        __global__ void add_int_tensors(const int* a, const int* b, int* c, int n) {
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < n)
                c[i] = a[i] + b[i];
        }
        """
        from torch.cuda import _compile_kernel

        add_int_kernel = _compile_kernel(int_kernel_source, "add_int_tensors")

        # Launch kernel
        add_int_kernel(
            grid=(blocks_per_grid, 1, 1),
            block=(threads_per_block, 1, 1),
            args=[a_int, b_int, c_int, N],
        )

        # Verify results
        expected_int = a_int + b_int
        self.assertEqual(c_int, expected_int)

        # Test with header code
        scale_kernel_source = """
        #define SCALE_FACTOR 2.0f

        __device__ float scale_value(float val) {
            return val * SCALE_FACTOR;
        }

        __global__ void scale_tensors(const float* input, float* output, int n) {
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < n)
                output[i] = scale_value(input[i]);
        }
        """

        scale_kernel = _compile_kernel(scale_kernel_source, "scale_tensors")

        input_tensor = torch.rand(N, device="cuda")
        output_tensor = torch.empty_like(input_tensor)

        scale_kernel(
            grid=(blocks_per_grid, 1, 1),
            block=(threads_per_block, 1, 1),
            args=[input_tensor, output_tensor, N],
        )

        # Verify scaling
        expected_scaled = input_tensor * 2.0
        self.assertEqual(output_tensor, expected_scaled)

        # Test error handling with invalid kernel
        invalid_kernel_source = """
        __global__ void invalid_kernel(float* a) {
            undeclared_variable = 10; // This will cause a compilation error
        }
        """

        with self.assertRaises(RuntimeError):
            _compile_kernel(invalid_kernel_source, "invalid_kernel")

    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_large_shared_memory(self):
        kernel_source = """
        __global__ void large_shared_memory_kernel(const float* input, float* output, int n) {
            extern __shared__ float shared_data[];

            int tid = threadIdx.x;
            int idx = blockIdx.x * blockDim.x + threadIdx.x;

            // Load data into shared memory
            if (idx < n) {
                shared_data[tid] = input[idx];
            } else {
                shared_data[tid] = 0.0f;
            }
            __syncthreads();

            // Perform reduction in shared memory
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    shared_data[tid] += shared_data[tid + stride];
                }
                __syncthreads();
            }

            // Write result
            if (tid == 0) {
                output[blockIdx.x] = shared_data[0];
            }
        }
        """

        from torch.cuda import _compile_kernel, get_device_properties

        kernel = _compile_kernel(kernel_source, "large_shared_memory_kernel")

        threads_per_block = 1024  # 1024 threads * 4 bytes = 4KB, but we'll request 64KB
        shared_mem_size = 64 * 1024  # 64KB

        kernel.set_shared_memory_config(shared_mem_size)

        N = 4096
        input_data = torch.ones(N, device="cuda", dtype=torch.float32)
        output_data = torch.zeros(4, device="cuda", dtype=torch.float32)  # 4 blocks

        kernel(
            grid=(4, 1, 1),
            block=(threads_per_block, 1, 1),
            args=[input_data, output_data, N],
            shared_mem=shared_mem_size,
        )

        # Each block should sum 1024 ones = 1024
        expected = torch.full((4,), 1024.0, dtype=torch.float32)
        self.assertEqual(output_data.cpu(), expected)

        # Test error handling with more than supported shared memory size
        if torch.version.hip:
            gcn_arch = get_device_properties().gcnArchName.split(":", 1)[0]
            if gcn_arch in ("gfx1250", "gfx1250-strict"):
                max_smem = 320 * 1024
            elif gcn_arch == "gfx950":
                max_smem = 160 * 1024
            else:
                max_smem = 65536
        else:
            max_smem = get_device_properties().shared_memory_per_block_optin
        excessive_shared_mem = max_smem * 2

        with self.assertRaises(RuntimeError):
            kernel.set_shared_memory_config(excessive_shared_mem)

    # AMD CDNA3 XF32 (v_mfma_f32_*_xf32) uses round-down accumulation, which
    # produces a negative-biased error ~-5e-3 with max_abs ~8e-3 at K=32 for
    # uniform[0,1] operands — exceeding the 0.005 tolerance that NVIDIA TF32
    # comfortably meets (~2e-3). This is the documented behavior of CDNA3's
    # matrix instructions (arXiv:2511.10909 §IV-F), not a hipBLASLt bug.
    # See https://github.com/jeffdaily/tf32_analysis.
    @tf32_on_and_off(0.01 if TEST_WITH_ROCM else 0.005)
    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_advanced(self):
        # Test matrix multiplication
        matmul_kernel_source = """
        __global__ void matrix_multiply(const float* A, const float* B, float* C, int M, int N, int K) {
            int row = blockIdx.y * blockDim.y + threadIdx.y;
            int col = blockIdx.x * blockDim.x + threadIdx.x;

            if (row < M && col < N) {
                float sum = 0.0f;
                for (int i = 0; i < K; i++) {
                    sum += A[row * K + i] * B[i * N + col];
                }
                C[row * N + col] = sum;
            }
        }
        """
        from torch.cuda import _compile_kernel

        matmul_kernel = _compile_kernel(matmul_kernel_source, "matrix_multiply")

        # Matrix dimensions
        M, K, N = 64, 32, 48

        # Create matrices
        A = torch.rand((M, K), device="cuda")
        B = torch.rand((K, N), device="cuda")
        C = torch.zeros((M, N), device="cuda")

        # Calculate grid and block dimensions
        block_dim = (16, 16, 1)
        grid_dim = (
            (N + block_dim[0] - 1) // block_dim[0],
            (M + block_dim[1] - 1) // block_dim[1],
            1,
        )

        # Launch kernel
        matmul_kernel(
            grid=grid_dim,
            block=block_dim,
            args=[A.contiguous(), B.contiguous(), C, M, N, K],
        )

        # Verify results
        expected = torch.matmul(A, B)
        self.assertEqual(C, expected)

        # Test with different compute capability if specified
        device_props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if not torch.version.hip:
            compute_cap = f"{device_props.major}{device_props.minor}"
        else:
            compute_cap = f"{device_props.gcnArchName}"

        # Recompile with explicit compute capability
        matmul_kernel_explicit = _compile_kernel(
            matmul_kernel_source, "matrix_multiply", compute_capability=compute_cap
        )

        C_explicit = torch.zeros((M, N), device="cuda")

        # Launch kernel
        matmul_kernel_explicit(
            grid=grid_dim,
            block=block_dim,
            args=[A.contiguous(), B.contiguous(), C_explicit, M, N, K],
        )

        # Verify results
        self.assertEqual(C_explicit, expected)

    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_as_custom_op(self):
        # Define a simple vector addition kernel
        kernel_source = """
        __global__ void vector_add(const float* a, const float* b, float* c, int n) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < n) {
                c[idx] = a[idx] + b[idx];
            }
        }
        """

        @torch.library.custom_op("test_compile_kernel::vector_add", mutates_args=())
        def vector_add_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            from torch.cuda import _compile_kernel

            # Validate that tensors are 1-dimensional and have the same size
            torch._check(
                a.dim() == 1,
                lambda: f"Expected tensor 'a' to be 1-dimensional, but got {a.dim()} dimensions",
            )
            torch._check(
                b.dim() == 1,
                lambda: f"Expected tensor 'b' to be 1-dimensional, but got {b.dim()} dimensions",
            )
            torch._check(
                a.size() == b.size(),
                lambda: f"Expected tensors to have the same size, but got a.size()={a.size()} and b.size()={b.size()}",
            )
            compiled_kernel = _compile_kernel(kernel_source, "vector_add")

            c = torch.empty_like(a)
            n = a.numel()

            threads_per_block = 256
            blocks_per_grid = (n + threads_per_block - 1) // threads_per_block
            compiled_kernel(
                grid=(blocks_per_grid, 1, 1),
                block=(threads_per_block, 1, 1),
                args=[a, b, c, n],
            )

            return c

        @vector_add_op.register_fake
        def _(a, b):
            return torch.empty_like(a)

        device = torch.device("cuda:0")
        size = (1024,)

        a = torch.randn(size, device=device, dtype=torch.float32)
        b = torch.randn(size, device=device, dtype=torch.float32)

        result = vector_add_op(a, b)

        expected = a + b
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_custom_op_validation(self):
        kernel_source = """
        __global__ void add_scalar(const float* input, float* output, double scalar, int n) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < n) {
                output[idx] = input[idx] + scalar;
            }
        }
        """

        @torch.library.custom_op("test_compile_kernel::add_scalar", mutates_args=())
        def add_scalar_op(input_tensor: torch.Tensor, scalar: float) -> torch.Tensor:
            from torch.cuda import _compile_kernel

            compiled_kernel = _compile_kernel(kernel_source, "add_scalar")

            output = torch.empty_like(input_tensor)
            n = input_tensor.numel()

            threads_per_block = 256
            blocks_per_grid = (n + threads_per_block - 1) // threads_per_block
            compiled_kernel(
                grid=(blocks_per_grid, 1, 1),
                block=(threads_per_block, 1, 1),
                args=[input_tensor, output, scalar, n],
            )

            return output

        @add_scalar_op.register_fake
        def _(input_tensor, scalar):
            return torch.empty_like(input_tensor)

        # Test with opcheck
        device = torch.device("cuda:0")
        input_data = torch.randn((64,), device=device, dtype=torch.float32)
        scalar_val = 3.14

        # Run opcheck validation
        torch.library.opcheck(add_scalar_op, (input_data, scalar_val), {})

        # Also test the actual functionality
        result = add_scalar_op(input_data, scalar_val)
        expected = input_data + scalar_val
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_double_precision(self):
        """Test that Python floats are correctly handled as doubles in kernels."""
        kernel_source = """
        __global__ void test_double_precision(double* output, double value, int n) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < n) {
                output[idx] = value;
            }
        }
        """

        from torch.cuda import _compile_kernel

        compiled_kernel = _compile_kernel(kernel_source, "test_double_precision")

        # Test with high precision value that would lose precision if cast to float32
        # float32 has 7 digits of precision, so we use a value with 15 digits
        high_precision_value = 1.23456789012345
        n = 10

        output = torch.zeros(n, device="cuda", dtype=torch.float64)
        compiled_kernel(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[output, high_precision_value, n],
        )

        # Verify high precision is preserved (would fail with old float32 casting)
        expected = torch.full(
            (n,), high_precision_value, device="cuda", dtype=torch.float64
        )
        torch.testing.assert_close(output, expected, rtol=1e-14, atol=1e-14)

    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_cuda_headers(self):
        """Test that kernels can include and use CUDA headers like cuda_fp16.h."""
        kernel_source = """
        #ifndef __HIPCC__
        #include <cuda_fp16.h>
        #endif

        extern "C"
        __global__ void half_precision_kernel(__half* output, double input_value, int n) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < n) {
                output[idx] = __float2half((float)input_value);
            }
        }
        """

        from torch.cuda import _compile_kernel

        compiled_kernel = _compile_kernel(kernel_source, "half_precision_kernel")

        n = 100
        test_value = 3.14159
        output = torch.zeros(n, device="cuda", dtype=torch.float16)

        compiled_kernel(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[output, test_value, n],
        )

        expected = torch.full((n,), test_value, device="cuda", dtype=torch.float16)
        torch.testing.assert_close(output, expected, rtol=1e-3, atol=1e-3)

    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_template(self):
        kernel_source = """
        template<typename T>
        __global__ void add_tensors(const T* a, const T* b, T* c, int n) {
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < n)
                c[i] = a[i] + b[i];
        }
        """

        # Compile the kernel
        from torch.cuda import _compile_kernel

        add_kernel_float = _compile_kernel(kernel_source, "add_tensors<float>")

        # Prepare data
        N = 1024
        a = torch.rand(N, device="cuda")
        b = torch.rand(N, device="cuda")
        c = torch.empty_like(a)

        # Calculate grid and block dimensions
        threads_per_block = 256
        blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

        # Launch kernel
        add_kernel_float(
            grid=(blocks_per_grid, 1, 1),
            block=(threads_per_block, 1, 1),
            args=[a, b, c, N],
        )

        # Verify results
        expected = a + b
        self.assertEqual(c, expected)

        # do again with different dtype
        add_kernel_int = _compile_kernel(kernel_source, "add_tensors<int>")

        # Prepare data
        N = 1024
        a = torch.randint(-1000, 1000, size=(N,), dtype=torch.int, device="cuda")
        b = torch.randint(-1000, 1000, size=(N,), dtype=torch.int, device="cuda")
        c = torch.empty_like(a)

        # Calculate grid and block dimensions
        threads_per_block = 256
        blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

        # Launch kernel
        add_kernel_int(
            grid=(blocks_per_grid, 1, 1),
            block=(threads_per_block, 1, 1),
            args=[a, b, c, N],
        )

        # Verify results
        expected = a + b
        self.assertEqual(c, expected)

    @unittest.skipIf(not TEST_CUDA, "No CUDA")
    def test_compile_kernel_dlpack(self):
        """Test that compile_kernel works with tensors created via DLPack."""
        kernel_source = """
        __global__ void add_tensors(const float* a, const float* b, float* c, int n) {
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < n)
                c[i] = a[i] + b[i];
        }
        """

        from torch.cuda import _compile_kernel

        add_kernel = _compile_kernel(kernel_source, "add_tensors")

        N = 512
        a = torch.rand(N, device="cuda", dtype=torch.float32)
        b = torch.rand(N, device="cuda", dtype=torch.float32)

        a_dlpack = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(a))
        b_dlpack = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(b))
        c = torch.empty_like(a)

        threads_per_block = 256
        blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

        add_kernel(
            grid=(blocks_per_grid, 1, 1),
            block=(threads_per_block, 1, 1),
            args=[a_dlpack, b_dlpack, c, N],
        )

        self.assertEqual(c, a + b)
        a_dlpack[0] = 42.0
        self.assertEqual(a[0].item(), 42.0, "DLPack tensors should share memory")


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
class TestCudaDeviceParametrized(TestCase):
    @onlyCUDA
    @skipIfRocm
    @skipCUDAIf(
        not TEST_BF16 or (torch.backends.cudnn.version() or 0) < 91300,
        "BF16 RNNs require BF16 hardware support and cuDNN >= 9.13",
    )
    @parametrize("kind,proj_size", (("RNN", 0), ("GRU", 0), ("LSTM", 0), ("LSTM", 4)))
    @parametrize("layout", ("seq_first", "batch_first", "packed"))
    @parametrize("weight_dtype", (torch.float32, torch.float16, torch.bfloat16))
    @parametrize("nonpreflattened", (False, True))
    @parametrize("bias", (False, True))
    def test_autocast_rnn_bfloat16(
        self, device, kind, proj_size, layout, weight_dtype, nonpreflattened, bias
    ):
        batch_first = layout == "batch_first"
        shape = (4, 3, 5) if batch_first else (3, 4, 5)
        x = torch.randn(shape, device=device, requires_grad=True)
        kwargs = dict(
            num_layers=2, bidirectional=True, batch_first=batch_first, bias=bias
        )
        if kind == "LSTM":
            kwargs["proj_size"] = proj_size
        rnn = getattr(nn, kind)(5, 6, device=device, dtype=weight_dtype, **kwargs)
        if nonpreflattened:
            with torch.no_grad():
                for p in rnn.parameters():
                    p.set_(p.clone())
        control = deepcopy(rnn).to(dtype=torch.bfloat16)
        x_ref = x.detach().to(torch.bfloat16).requires_grad_()
        hshape = (4, 4, proj_size or 6)
        states = [torch.randn(hshape, device=device, requires_grad=True)]
        if kind == "LSTM":
            states.append(torch.randn((4, 4, 6), device=device, requires_grad=True))
        states_ref = [t.detach().to(torch.bfloat16).requires_grad_() for t in states]
        h = tuple(states) if kind == "LSTM" else states[0]
        h_ref = tuple(states_ref) if kind == "LSTM" else states_ref[0]
        if layout == "packed":
            pack = nn.utils.rnn.pack_padded_sequence
            x_input = pack(x, (3, 2, 1, 3), enforce_sorted=False)
            x_ref_input = pack(x_ref, (3, 2, 1, 3), enforce_sorted=False)
        else:
            x_input, x_ref_input = x, x_ref
        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, hidden = rnn(x_input, h)
            out_control, hidden_control = control(x_ref_input, h_ref)
            if layout == "packed":
                out, out_control = out.data, out_control.data
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertEqual(out.grad_fn.name(), "CudnnRnnBackward0")
            self.assertEqual(out, out_control, atol=0, rtol=0)
            hidden = hidden if kind == "LSTM" else (hidden,)
            hidden_control = hidden_control if kind == "LSTM" else (hidden_control,)
            for actual, expected in zip(hidden, hidden_control, strict=True):
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertEqual(actual, expected, atol=0, rtol=0)
            out.float().sum().backward()
            out_control.float().sum().backward()
        tensors = [x, *states, *rnn.parameters()]
        tensors_control = [x_ref, *states_ref, *control.parameters()]
        for actual, expected in zip(tensors, tensors_control, strict=True):
            self.assertIsNotNone(actual.grad)
            self.assertIsNotNone(expected.grad)
            grad = expected.grad.to(actual.dtype)
            self.assertEqual(actual.grad, grad, atol=0, rtol=0)

    @skipIfRocmVersionLessThan((7, 0))
    @skipCUDAIf(
        not PLATFORM_SUPPORTS_SYSTEM_SCOPE_SPIN_WAIT,
        "Compute capability >= SM70 required for relaxed ptx flag",
    )
    def test_graph_external_wait_and_record(self):
        torch.cuda.empty_cache()

        spin_wait_kernel = get_wait_for_cpu_kernel()

        x = torch.ones(4, device="cuda")
        x_cpu = torch.zeros(x.shape, device="cpu").pin_memory()
        flag_cpu = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()
        start_event = torch.cuda.Event(external=True)
        end_event = torch.cuda.Event(external=True)

        signalling_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(signalling_graph, capture_error_mode="relaxed"):
            spin_wait_kernel(grid=(1, 1, 1), block=(1, 1, 1), args=[flag_cpu])
            start_event.record()

        # This is counter-intuitive, but a cudaEventRecord() during
        # stream capture does not count as the first call to
        # cudaEventRecord(). Rather, cudaGraphLaunch() counts as the
        # first call to cudaEventRecord(). Therefore, all calls to
        # cudaEventQuery() will succeed before that happens.

        # See:
        # "Before the first call to cudaEventRecord(), an event represents an empty set of work, so for example cudaEventQuery() would return cudaSuccess."
        # https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
        self.assertTrue(start_event.query(), "Start event's work should be empty")

        work_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(work_graph, capture_error_mode="relaxed"):
            start_event.wait()
            x_cpu.copy_(x, non_blocking=True)
            end_event.record()

        self.assertTrue(
            torch.all(x_cpu == 0.0), "Copy cannot occur until start_event is recorded"
        )

        try:
            signalling_stream = torch.cuda.Stream()
            with torch.cuda.stream(signalling_stream):
                signalling_graph.replay()

            work_stream = torch.cuda.Stream()
            with torch.cuda.stream(work_stream):
                work_graph.replay()

            self.assertFalse(
                end_event.query(), "Event record node cannot run until flag_cpu[0]=1"
            )

            # Sleep for a little to make sure that work doesn't proceed until we set flag_cpu[0]=1
            time.sleep(1)
            self.assertTrue(
                torch.all(x_cpu == 0.0),
                "Copy cannot occur until start_event is recorded",
            )
        finally:
            # In case an assertion fails, we still need to empty out
            # the GPU queue of work. Therefore, we do this write
            # unconditionally, even if an exception is thrown.

            # This writes allows wait_for_cpu to proceed
            # This is an atomic store at system scope according to this rule:
            # "the scope is thread_scope_system and it is a load or store that affects a naturally-aligned object of sizes 1, 2, 4, 8, or 16 bytes on mapped memory"
            # https://github.com/NVIDIA/cccl/blob/main/docs/libcudacxx/extended_api/memory_model.rst

            # Note that every CPU store is implicitly system scope,
            # even if we don't use C++ atomics like this:
            # std::atomic_ref<int32_t>::store(1);
            flag_cpu[0] = 1

        end_event.synchronize()
        self.assertTrue(
            torch.all(x_cpu == 1.0),
            "Copy should be done once end_event is synchronized",
        )
        # On HIP graphs, the event-record node can become visible to
        # event.synchronize() a few microseconds before the host-side
        # stream state is updated; poll briefly so we exercise the
        # invariant ("after sync the stream is drained") without flaking.
        deadline = time.monotonic() + 0.1
        while not work_stream.query() and time.monotonic() < deadline:
            pass
        self.assertTrue(
            work_stream.query(),
            "end_event.synchronize() completing should imply that work_stream is done",
        )


class TestFXMemoryProfiler(TestCase):
    """Tests for memory profiler augmentation with original stack traces."""

    class MLPModule(nn.Module):
        def __init__(self, device):
            super().__init__()
            torch.manual_seed(5)
            self.net1 = nn.Linear(10, 16, bias=True, device=device)
            self.relu = nn.ReLU()
            self.net2 = nn.Linear(16, 10, bias=True, device=device)

        def forward(self, x):
            a = self.net1(x)
            b = self.relu(a)
            c = self.net2(b)
            return c

    class MLPModule2(nn.Module):
        def __init__(self, device):
            super().__init__()
            torch.manual_seed(5)
            self.net1 = nn.Linear(10, 16, bias=True, device=device)
            self.relu = nn.ReLU()
            self.net2 = nn.Linear(16, 10, bias=True, device=device)

        def forward(self, x):
            d = self.net1(x)
            e = self.relu(d)
            f = self.net2(e)
            return f

    def collect_frames(
        self, augmented_snapshot, collect_device_traces=True, collect_segments=True
    ):
        """Collects all frames that has node metadata from a memory snapshot."""
        # Collect all frames with FX metadata
        fx_frames = []

        # Check device traces for FX debug fields
        if collect_device_traces and "device_traces" in augmented_snapshot:
            for trace_list in augmented_snapshot["device_traces"]:
                for trace_entry in trace_list:
                    if isinstance(trace_entry, dict) and "frames" in trace_entry:
                        for frame in trace_entry["frames"]:
                            if isinstance(frame, dict):
                                # Check for FX debug fields
                                if "fx_node_op" in frame or "fx_node_name" in frame:
                                    fx_frames.append(frame)

        # Check segments/blocks for FX debug fields
        if collect_segments and "segments" in augmented_snapshot:
            for segment in augmented_snapshot["segments"]:
                if "blocks" in segment:
                    for block in segment["blocks"]:
                        if "frames" in block:
                            for frame in block["frames"]:
                                if isinstance(frame, dict):
                                    if "fx_node_op" in frame or "fx_node_name" in frame:
                                        fx_frames.append(frame)
        return fx_frames

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    @torch.fx.experimental._config.patch("enrich_profiler_metadata", True)
    def test_fx_memory_profiler_augmentation(self):
        """Test that memory snapshots are augmented with FX debug information."""

        device = "cuda"
        mod = self.MLPModule(device)
        # reset cache to start fresh
        torch.cuda.memory.empty_cache()
        torch.cuda.memory._record_memory_history()
        compiled = torch.compile(mod, backend="aot_eager", fullgraph=True)
        result = compiled(torch.randn(10, 10, device=device))
        augmented_snapshot = torch.cuda.memory._snapshot(augment_with_fx_traces=True)
        torch.cuda.memory._record_memory_history(enabled=None, clear_history=True)
        torch.cuda.empty_cache()

        fx_frames = self.collect_frames(augmented_snapshot)
        self.assertGreater(len(fx_frames), 2)

        for frame in fx_frames:
            # Every FX frame should have both node_op and node_name
            self.assertIn("fx_node_op", frame)
            self.assertIn("fx_node_name", frame)
            self.assertIn("fx_node_target", frame)
            self.assertIn("fx_original_trace", frame)

            self.assertIn(frame["fx_node_name"], ["addmm", "relu", "addmm_1"])
            fx_node_name = frame["fx_node_name"]
            if fx_node_name == "addmm":
                self.assertIn("a = self.net1(x)", frame["fx_original_trace"])
            elif fx_node_name == "addmm_1":
                self.assertIn("c = self.net2(b)", frame["fx_original_trace"])
            elif fx_node_name == "relu":
                self.assertIn("b = self.relu(a)", frame["fx_original_trace"])

        # Test that when we have two graphs with the same src_code, they're not hashed
        # to the same metadata
        mod = self.MLPModule2(device)
        torch.cuda.memory._record_memory_history()
        compiled = torch.compile(mod, backend="aot_eager", fullgraph=True)
        result = compiled(torch.randn(10, 10, device=device))
        augmented_snapshot = torch.cuda.memory._snapshot(augment_with_fx_traces=True)
        torch.cuda.memory._record_memory_history(enabled=None, clear_history=True)

        # avoid collecting segments from previous run for unit test purpose
        fx_frames = self.collect_frames(augmented_snapshot, collect_segments=False)
        self.assertGreater(len(fx_frames), 0)

        for frame in fx_frames:
            # Every FX frame should have both node_op and node_name
            self.assertIn("fx_node_op", frame)
            self.assertIn("fx_node_name", frame)
            self.assertIn("fx_node_target", frame)
            self.assertIn("fx_original_trace", frame)

            self.assertIn(frame["fx_node_name"], ["addmm", "relu", "addmm_1"])
            fx_node_name = frame["fx_node_name"]
            if fx_node_name == "addmm":
                self.assertIn("d = self.net1(x)", frame["fx_original_trace"])
            elif fx_node_name == "addmm_1":
                self.assertIn("f = self.net2(e)", frame["fx_original_trace"])
            elif fx_node_name == "relu":
                self.assertIn("e = self.relu(d)", frame["fx_original_trace"])


@instantiate_parametrized_tests
class TestCudaGreenContextsPlatformCheck(TestCase):
    @parametrize(
        "driver_version,bindings_version", [(13040, "13.5.0"), (13050, "13.4.2")]
    )
    def test_supplemental_sms_version(self, driver_version, bindings_version):
        from torch.cuda import _utils, green_contexts

        source = green_contexts.SMPartition(None, 0)
        with (
            patch.object(_utils, "_get_driver_version", return_value=driver_version),
            patch.object(_utils, "_cuda_bindings_version", bindings_version),
            self.assertRaisesRegex(
                RuntimeError, "Supplemental.*driver and cuda.bindings 13.5"
            ),
        ):
            source.split(locality_domain_ids=0, include_supplemental_sms=True)

    # Not gated on PLATFORM_SUPPORTS_GREEN_CONTEXT: this checks that evaluating it on
    # a machine without libcuda (the nogpu CI configs) does not raise.
    def test_missing_driver_library(self):
        from torch.cuda import _utils
        from torch.testing._internal.common_cuda import (
            evaluate_platform_supports_green_context,
        )

        _utils._get_driver_version.cache_clear()
        try:
            with (
                patch.object(_utils, "_HAS_CUDA_BINDINGS", True),
                patch.object(
                    _utils, "_get_cuda_library", side_effect=OSError("missing")
                ),
            ):
                self.assertFalse(evaluate_platform_supports_green_context())
        finally:
            _utils._get_driver_version.cache_clear()


_skip_sm_splitting_unsupported = decorateIf(
    unittest.skip("SM splitting requires CUDA driver 13.1+ and at least 32 SMs"),
    lambda p: PLATFORM_SUPPORTS_GREEN_CONTEXT
    and (
        torch.cuda._utils._get_driver_version() < 13010
        or torch.cuda.get_device_properties(p["device"]).multi_processor_count < 32
    ),
)


@unittest.skipIf(
    not PLATFORM_SUPPORTS_GREEN_CONTEXT, "Green contexts are not supported"
)
class TestCudaGreenContexts(TestCase):
    def setUp(self):
        super().setUp()

    def tearDown(self):
        super().tearDown()

    def _require_sm_splitting(self, device):
        from torch.cuda import _utils

        try:
            _utils._ensure_resource_partitioning_supported()
        except RuntimeError as error:
            self.skipTest(str(error))
        if torch.cuda.get_device_properties(device).multi_processor_count < 32:
            self.skipTest("These splits require at least 32 SMs")

    def _check_disjoint_sm_ids(self, contexts, device):
        from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv

        if _check_cuda_bindings(
            drv.cuDeviceGetAttribute(
                drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MPS_ENABLED,
                torch.device(device).index,
            )
        ):
            self.skipTest("MPS may allow green contexts to use additional SMs")
        kernel = torch.cuda._compile_kernel(
            r"""
            __global__ void record_sm_ids(int* ids) {
                unsigned int smid;
                asm volatile("mov.u32 %0, %smid;" : "=r"(smid));
                unsigned long long start = clock64();
                while (clock64() - start < 10000) {}
                if (threadIdx.x == 0) ids[blockIdx.x] = smid;
            }
            """,
            "record_sm_ids",
        )
        blocks = torch.cuda.get_device_properties(device).multi_processor_count * 4
        seen = set()
        for context in contexts:
            stream = context.Stream()
            with torch.cuda.stream(stream):
                ids = torch.full((blocks,), -1, dtype=torch.int32, device=device)
                kernel(grid=(blocks, 1, 1), block=(1024, 1, 1), args=[ids])
            stream.synchronize()
            used = set(ids.tolist())
            self.assertNotIn(-1, used)
            self.assertEqual(len(used), context.sm_count, "Incomplete SM coverage")
            self.assertTrue(seen.isdisjoint(used), f"Overlapping SMs: {seen & used}")
            seen.update(used)

    def test_greencontext_sm_count(self, device):
        from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv
        from torch.cuda.green_contexts import GreenContext, SMPartition

        device_id = torch.device(device).index
        source = SMPartition.from_device(device_id)
        self.assertEqual(
            source.sm_count,
            torch.cuda.get_device_properties(device).multi_processor_count,
        )
        context = GreenContext(num_sms=4, device_id=device_id)
        actual = _check_cuda_bindings(
            drv.cuGreenCtxGetDevResource(
                context._green_ctx, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
        )
        self.assertEqual(context.sm_count, actual.sm.smCount)
        self.assertEqual(context.sm_partition.device_id, device_id)
        self.assertEqual(context.sm_count, context.sm_partition.sm_count)

    def test_greencontext_driver_version_error(self):
        from torch.cuda import _utils, green_contexts
        from torch.cuda._utils import _cuda_bindings_driver as drv

        get_error_string = _utils._get_cuda_library().cuGetErrorString
        _utils._get_driver_version.cache_clear()
        try:
            with patch.object(_utils, "_get_cuda_library") as library:
                library.return_value.cuGetErrorString = get_error_string
                library.return_value.cuDriverGetVersion.return_value = (
                    drv.CUresult.CUDA_ERROR_UNKNOWN.value
                )
                with self.assertRaisesRegex(RuntimeError, "unknown error"):
                    _utils._get_driver_version()
                with self.assertRaisesRegex(RuntimeError, "unknown error"):
                    green_contexts.is_localization_supported()
                with self.assertRaisesRegex(RuntimeError, "unknown error"):
                    green_contexts.get_num_locality_domains()
        finally:
            _utils._get_driver_version.cache_clear()

    def test_greencontext_resource_without_context(self, device):
        code = """
import sys
import torch
from torch.cuda.green_contexts import SMPartition
from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv
resource = SMPartition.from_device(int(sys.argv[1]))
print(resource.sm_count, torch.cuda.is_initialized(), int(_check_cuda_bindings(drv.cuCtxGetCurrent())))
"""
        output = subprocess.check_output(
            [sys.executable, "-c", code, str(torch.device(device).index)], text=True
        )
        count = torch.cuda.get_device_properties(device).multi_processor_count
        self.assertEqual(output.strip(), f"{count} False 0")

    def test_greencontext_partition_lifetime(self, device):
        from torch.cuda.green_contexts import GreenContext

        context = GreenContext(num_sms=4, device_id=torch.device(device).index)
        partition = context.sm_partition
        owner = weakref.ref(context)
        del context
        gc.collect()
        self.assertIsNotNone(owner())
        child = GreenContext(sm_partition=partition)
        del partition
        gc.collect()
        self.assertIsNone(owner())
        self.assertGreater(child.sm_count, 0)
        stream = child.Stream()
        with torch.cuda.stream(stream):
            result = torch.arange(32, device=device) + 1
        stream.synchronize()
        self.assertEqual(result, torch.arange(32, device=device) + 1)

    @serialTest()
    @decorateIf(
        unittest.skip("Co-scheduled groups larger than 2 require SM90+"),
        lambda p: PLATFORM_SUPPORTS_GREEN_CONTEXT
        and torch.cuda.get_device_capability(p["device"])[0] < 9,
    )
    @_skip_sm_splitting_unsupported
    def test_greencontext_recursive_sm_partitions(self, device):
        from torch.cuda.green_contexts import GreenContext, SMPartition

        self._require_sm_splitting(device)
        if torch.cuda.get_device_capability(device)[0] < 9:
            self.skipTest("Co-scheduled groups larger than 2 require SM90+")
        source = SMPartition.from_device(torch.device(device).index)
        (first,), rest = source.split(num_sms=4, coscheduled_sm_count=2)
        rest_ctx = GreenContext(sm_partition=rest)
        (second,), rest = rest_ctx.sm_partition.split(num_sms=8, coscheduled_sm_count=4)
        self.assertEqual((first.sm_count, second.sm_count), (4, 8))
        self.assertEqual(rest.sm_count, source.sm_count - 12)
        self.assertEqual(first.coscheduled_sm_count, 2)
        self.assertEqual(second.coscheduled_sm_count, 4)
        first_ctx = GreenContext(sm_partition=first)
        (a, b), empty = first_ctx.sm_partition.split(
            num_sms=(2, 2), coscheduled_sm_count=2
        )
        self.assertIsNone(empty)
        parent = GreenContext(sm_partition=second)
        (c, d), empty = parent.sm_partition.split(
            num_sms=(4, 4), coscheduled_sm_count=2
        )
        self.assertIsNone(empty)
        self.assertEqual([p.sm_count for p in (a, b, c, d)], [2, 2, 4, 4])
        contexts = [GreenContext(sm_partition=p) for p in (a, b, c, d)]
        self._check_disjoint_sm_ids(contexts, device)

    @parametrize("workqueue_scope", [None, "balanced", "device_ctx"])
    @serialTest()
    @_skip_sm_splitting_unsupported
    def test_greencontext_split(self, device, workqueue_scope):
        from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv
        from torch.cuda.green_contexts import GreenContext

        self._require_sm_splitting(device)
        co_count = 8 if torch.cuda.get_device_capability(device)[0] >= 9 else 2
        contexts = GreenContext.split(
            num_sms=(8, 16),
            coscheduled_sm_count=(2, co_count),
            preferred_coscheduled_sm_count=co_count,
            workqueue_scope=workqueue_scope,
            workqueue_concurrency_limit=1 if workqueue_scope else None,
            device_id=torch.device(device).index,
        )
        self.assertEqual([context.sm_count for context in contexts], [8, 16])
        for context, minimum in zip(contexts, (2, co_count)):
            self.assertGreaterEqual(context.sm_partition.coscheduled_sm_count, minimum)
        if workqueue_scope:
            for context in contexts:
                resource = _check_cuda_bindings(
                    drv.cuGreenCtxGetDevResource(
                        context._green_ctx,
                        drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG,
                    )
                )
                self.assertEqual(resource.wqConfig.wqConcurrencyLimit, 1)
        self._check_disjoint_sm_ids(contexts, device)

    @parametrize("backfill", [False, True])
    @_skip_sm_splitting_unsupported
    def test_greencontext_split_discovery(self, device, backfill):
        from torch.cuda.green_contexts import SMPartition

        self._require_sm_splitting(device)
        source = SMPartition.from_device(torch.device(device).index)
        (first, rest), empty = source.split(
            num_sms=(4, 0), coscheduled_sm_count=2, backfill=backfill
        )
        self.assertEqual(first.sm_count, 4)
        self.assertEqual(rest.sm_count, source.sm_count - 4)
        self.assertIsNone(empty)

        (whole,), empty = source.split(coscheduled_sm_count=2, backfill=backfill)
        self.assertEqual(whole.sm_count, source.sm_count)
        self.assertIsNone(empty)

    @parametrize(
        "options",
        [
            {"coscheduled_sm_count": (2, 2)},
            {"coscheduled_sm_count": 2, "preferred_coscheduled_sm_count": (2, 2)},
            {"coscheduled_sm_count": 2, "backfill": (False, True)},
            {"coscheduled_sm_count": 2, "include_supplemental_sms": (False, False)},
        ],
    )
    @_skip_sm_splitting_unsupported
    def test_greencontext_split_broadcasts_scalars(self, device, options):
        from torch.cuda.green_contexts import SMPartition

        self._require_sm_splitting(device)
        source = SMPartition.from_device(torch.device(device).index)
        parts, remainder = source.split(num_sms=2, **options)
        self.assertEqual([part.sm_count for part in parts], [2, 2])
        self.assertEqual(remainder.sm_count, source.sm_count - 4)

    @decorateIf(
        unittest.skip("Co-scheduled groups larger than 2 require SM90+"),
        lambda p: PLATFORM_SUPPORTS_GREEN_CONTEXT
        and torch.cuda.get_device_capability(p["device"])[0] < 9,
    )
    @_skip_sm_splitting_unsupported
    def test_greencontext_split_backfill(self, device):
        from torch.cuda.green_contexts import SMPartition

        self._require_sm_splitting(device)
        if torch.cuda.get_device_capability(device)[0] < 9:
            self.skipTest("Co-scheduled groups larger than 2 require SM90+")
        source = SMPartition.from_device(torch.device(device).index)
        with self.assertRaises(RuntimeError):
            source.split(num_sms=10, coscheduled_sm_count=8)
        (partition,), rest = source.split(
            num_sms=10, coscheduled_sm_count=8, backfill=True
        )
        self.assertEqual(partition.sm_count, 10)
        self.assertEqual(rest.sm_count, source.sm_count - 10)

    @parametrize(
        "kwargs,message",
        [
            ({"num_sms": ()}, "at least one"),
            ({"num_sms": -1}, "nonnegative integers"),
            ({"num_sms": (4, 4), "coscheduled_sm_count": (2,)}, "same length"),
            ({"coscheduled_sm_count": ()}, "at least one"),
            ({"num_sms": True}, "nonnegative integers"),
            ({"num_sms": "4"}, "nonnegative integers"),
            ({"backfill": 1}, "bool"),
            ({"include_supplemental_sms": 1}, "bool"),
            ({"include_supplemental_sms": True}, "requires locality_domain_ids"),
            (
                {
                    "include_supplemental_sms": (False, True),
                    "locality_domain_ids": (0, None),
                },
                "requires locality_domain_ids",
            ),
            (
                {"num_sms": 0, "coscheduled_sm_count": (2, 2), "backfill": True},
                "Split group 0.*Only the last group",
            ),
            (
                {"num_sms": (4, 0, 4), "backfill": (False, True, False)},
                "Split group 1.*Only the last group",
            ),
        ],
    )
    @_skip_sm_splitting_unsupported
    def test_greencontext_split_invalid_arguments(self, device, kwargs, message):
        from torch.cuda.green_contexts import SMPartition

        self._require_sm_splitting(device)
        source = SMPartition.from_device(torch.device(device).index)
        with self.assertRaisesRegex(ValueError, message):
            source.split(**kwargs)

    def _require_locality_domains(self, device):
        from torch.cuda import green_contexts

        self._require_sm_splitting(device)
        try:
            green_contexts._ensure_locality_supported()
        except RuntimeError as error:
            self.skipTest(str(error))
        count = green_contexts.get_num_locality_domains(torch.device(device).index)
        if count < 2:
            self.skipTest("Multiple locality domains are required")
        return count

    def test_greencontext_locality_query(self, device):
        from torch.cuda import green_contexts
        from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv

        device_id = torch.device(device).index
        try:
            green_contexts._ensure_locality_supported()
        except RuntimeError:
            self.assertFalse(green_contexts.is_localization_supported(device_id))
            self.assertEqual(green_contexts.get_num_locality_domains(device_id), 1)
            with self.assertRaisesRegex(RuntimeError, "Locality domains require.*13.4"):
                green_contexts.get_num_sms_per_locality_domain(device_id)
            return
        drv_device = _check_cuda_bindings(drv.cuDeviceGet(device_id))
        count = _check_cuda_bindings(
            drv.cuDeviceGetAttribute(
                drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT,
                drv_device,
            )
        )
        self.assertEqual(green_contexts.get_num_locality_domains(device_id), count)
        self.assertEqual(green_contexts.is_localization_supported(device_id), count > 1)
        sms_per_domain = None
        if count > 1:
            sms_per_domain = _check_cuda_bindings(
                drv.cuDeviceGetAttribute(
                    drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT,
                    drv_device,
                )
            )
            self.assertEqual(
                green_contexts.get_num_sms_per_locality_domain(device_id),
                sms_per_domain,
            )
        code = """
import sys
import torch
from torch.cuda.green_contexts import get_num_locality_domains, get_num_sms_per_locality_domain, is_localization_supported
from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv
sms = get_num_sms_per_locality_domain(int(sys.argv[1])) if int(sys.argv[2]) else None
count = get_num_locality_domains(int(sys.argv[1]))
is_localization_supported()
print(count, sms, torch.cuda.is_initialized(), int(_check_cuda_bindings(drv.cuCtxGetCurrent())))
"""
        output = subprocess.check_output(
            [sys.executable, "-c", code, str(device_id), str(int(count > 1))], text=True
        )
        self.assertEqual(output.strip(), f"{count} {sms_per_domain} False 0")
        for query in (
            green_contexts.get_num_locality_domains,
            green_contexts.get_num_sms_per_locality_domain,
            green_contexts.is_localization_supported,
        ):
            with self.assertRaises(RuntimeError):
                query(torch.cuda.device_count())

    @parametrize("visibility", ["ordinal", "uuid", "partial_uuid"])
    @unittest.skipIf(
        not (
            PLATFORM_SUPPORTS_GREEN_CONTEXT
            and torch.cuda.green_contexts._is_locality_software_supported()
        ),
        "Locality domains require CUDA driver and cuda.bindings 13.4+",
    )
    def test_greencontext_locality_nvml(self, device, visibility):
        from torch.cuda import green_contexts

        try:
            green_contexts._ensure_locality_supported()
        except RuntimeError as error:
            self.skipTest(str(error))
        device_id = torch.device(device).index
        uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}"
        # MIG UUIDs cannot be used as physical GPU UUIDs in CUDA_VISIBLE_DEVICES.
        uuids = torch.cuda._raw_device_uuid_nvml()
        if uuids is None or uuid not in uuids:
            self.skipTest("Visibility tests require a full GPU with an NVML UUID")
        visible = uuid
        if visibility == "ordinal":
            # Preserve the parent's CUDA_VISIBLE_DEVICES remapping in the child.
            visible = str(torch.cuda._parse_visible_devices()[device_id])
        if visibility == "partial_uuid":
            visible = uuid[:20]
        code = """
import json
import multiprocessing
from ctypes import byref, c_int
import torch
from torch.cuda import green_contexts as g
from cuda.bindings import driver as drv
nvml = g._is_localization_supported_nvml(0)
supported = error = None
try:
    supported = g.is_localization_supported()
except RuntimeError as exc:
    if nvml is not None:
        raise
    error = str(exc)
device = c_int()
uninitialized = (
    g._get_cuda_library().cuDeviceGet(byref(device), 0)
    == drv.CUresult.CUDA_ERROR_NOT_INITIALIZED.value
)
torch_initialized = torch.cuda.is_initialized()
def worker():
    count = g.get_num_locality_domains(0)
    value = torch.ones(1, device='cuda').item()
    print(json.dumps([nvml, supported, error, uninitialized, count, torch_initialized, value]))
process = multiprocessing.get_context('fork').Process(target=worker)
process.start()
process.join(timeout=30)
if process.is_alive():
    process.kill()
    process.join()
    raise RuntimeError('Forked CUDA worker timed out')
if process.exitcode != 0:
    raise RuntimeError(f'Forked CUDA worker failed: {process.exitcode}')
"""
        output = subprocess.check_output(
            [sys.executable, "-c", code],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
            text=True,
        )
        nvml, supported, error, uninitialized, count, torch_initialized, value = (
            json.loads(output)
        )
        if nvml is None:
            self.assertRegex(error, "Cannot determine locality-domain support")
        else:
            self.assertEqual(supported, count > 1)
        self.assertTrue(uninitialized)
        self.assertFalse(torch_initialized)
        self.assertEqual(value, 1)

    @parametrize("visible", ["", "GPU-invalid"])
    @unittest.skipIf(
        not (
            PLATFORM_SUPPORTS_GREEN_CONTEXT
            and torch.cuda.green_contexts._is_locality_software_supported()
        ),
        "Locality domains require CUDA driver and cuda.bindings 13.4+",
    )
    def test_greencontext_locality_invalid_visibility(self, visible):
        from torch.cuda import green_contexts

        try:
            green_contexts._ensure_locality_supported()
        except RuntimeError as error:
            self.skipTest(str(error))
        code = """
from ctypes import byref, c_int
from torch.cuda._utils import _get_cuda_library
from torch.cuda.green_contexts import is_localization_supported
try:
    is_localization_supported(0)
finally:
    device = c_int()
    print(_get_cuda_library().cuDeviceGet(byref(device), 0))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, "Cannot determine locality-domain support")
        self.assertEqual(result.stdout.strip(), "3")

    @parametrize("include_supplemental_sms", [False, True, "mixed"])
    @serialTest()
    @_skip_sm_splitting_unsupported
    @decorateIf(
        unittest.skip("Locality domains require CUDA driver and cuda.bindings 13.4+"),
        lambda p: PLATFORM_SUPPORTS_GREEN_CONTEXT
        and not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_greencontext_locality_split(self, device, include_supplemental_sms):
        from torch.cuda import green_contexts
        from torch.cuda._utils import _cuda_bindings_driver as drv
        from torch.cuda.green_contexts import GreenContext

        count = self._require_locality_domains(device)
        if include_supplemental_sms == "mixed":
            include_supplemental_sms = [domain % 2 == 0 for domain in range(count)]
        supplemental = (
            [include_supplemental_sms] * count
            if isinstance(include_supplemental_sms, bool)
            else include_supplemental_sms
        )
        if any(supplemental):
            try:
                green_contexts._ensure_supplemental_sms_supported()
            except RuntimeError as error:
                self.skipTest(str(error))
        device_id = torch.device(device).index
        with self.assertRaisesRegex(
            ValueError, f"contains {count}.*0 through {count - 1}"
        ):
            GreenContext.split(
                num_sms=2,
                coscheduled_sm_count=2,
                locality_domain_ids=count,
                device_id=device_id,
            )
        sms_per_domain = green_contexts.get_num_sms_per_locality_domain(device_id)
        options = (
            {"include_supplemental_sms": include_supplemental_sms}
            if any(supplemental)
            else {}
        )
        with patch.object(
            drv, "cuDevSmResourceSplit", wraps=drv.cuDevSmResourceSplit
        ) as split:
            contexts = GreenContext.split(
                coscheduled_sm_count=2,
                locality_domain_ids=tuple(range(count)),
                device_id=device_id,
                **options,
            )
        self.assertEqual(
            [context.locality_domain_id for context in contexts], list(range(count))
        )
        params = split.call_args.args[3]
        self.assertLessEqual(
            sum(context.sm_count for context in contexts),
            split.call_args.args[1].sm.smCount,
        )
        locality_flag = (
            drv.CUdevSmResourceGroup_flags.CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID
        )
        for param, include in zip(params, supplemental):
            flags = locality_flag
            if include:
                flags |= drv.CUdevSmResourceGroup_flags.CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS
            self.assertEqual(param.flags, flags)
        if not any(supplemental):
            self.assertEqual(
                [context.sm_count for context in contexts], [sms_per_domain] * count
            )
            self._check_disjoint_sm_ids(contexts, device)

    @serialTest()
    @_skip_sm_splitting_unsupported
    @decorateIf(
        unittest.skip("Locality domains require CUDA driver and cuda.bindings 13.4+"),
        lambda p: PLATFORM_SUPPORTS_GREEN_CONTEXT
        and not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_greencontext_locality_recursive_split(self, device):
        from torch.cuda.green_contexts import GreenContext, SMPartition

        count = self._require_locality_domains(device)
        source = SMPartition.from_device(torch.device(device).index)
        (first,), rest = source.split(
            num_sms=4, coscheduled_sm_count=2, locality_domain_ids=0
        )
        rest_ctx = GreenContext(sm_partition=rest)
        (second, unconstrained), rest = rest_ctx.sm_partition.split(
            num_sms=(4, 4),
            coscheduled_sm_count=2,
            locality_domain_ids=(count - 1, None),
        )
        self.assertEqual(first.locality_domain_id, 0)
        self.assertEqual(second.locality_domain_id, count - 1)
        self.assertEqual(rest.sm_count, source.sm_count - 12)
        parent = GreenContext(sm_partition=first)
        (child,), rest = parent.sm_partition.split(
            num_sms=2, coscheduled_sm_count=2, locality_domain_ids=0
        )
        self.assertEqual((child.sm_count, rest.sm_count), (2, 2))
        self.assertEqual(child.locality_domain_id, 0)
        contexts = [
            GreenContext(sm_partition=p) for p in (child, second, unconstrained)
        ]
        self._check_disjoint_sm_ids(contexts, device)

    @_skip_sm_splitting_unsupported
    @decorateIf(
        unittest.skip("Locality domains require CUDA driver and cuda.bindings 13.4+"),
        lambda p: PLATFORM_SUPPORTS_GREEN_CONTEXT
        and not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_greencontext_locality_backfill(self, device):
        from torch.cuda.green_contexts import SMPartition

        count = self._require_locality_domains(device)
        source = SMPartition.from_device(torch.device(device).index)
        with self.assertRaisesRegex(
            ValueError, f"contains {count}.*0 through {count - 1}"
        ):
            source.split(
                num_sms=2,
                coscheduled_sm_count=2,
                locality_domain_ids=count,
                backfill=True,
            )
        with self.assertRaises(RuntimeError):
            source.split(
                num_sms=source.sm_count, coscheduled_sm_count=2, locality_domain_ids=0
            )
        (partition,), rest = source.split(
            num_sms=source.sm_count,
            coscheduled_sm_count=2,
            locality_domain_ids=0,
            backfill=True,
        )
        self.assertEqual(partition.sm_count, source.sm_count)
        self.assertIsNone(rest)

    def test_greencontext_set_pop_context_deprecation(self):
        # need to start on a side stream as we are comparing pointers and want to avoid
        # two NULL streams...
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            start_stream = torch.cuda.current_stream()
            ctx = torch.cuda.green_contexts.GreenContext(num_sms=1)
            with self.assertWarnsRegex(FutureWarning, "GreenContext.set_context"):
                ctx.set_context()
            context_stream = torch.cuda.current_stream()
            with self.assertWarnsRegex(FutureWarning, "GreenContext.pop_context"):
                ctx.pop_context()
            end_stream = torch.cuda.current_stream()
            self.assertEqual(start_stream.cuda_stream, end_stream.cuda_stream)
            self.assertNotEqual(start_stream.cuda_stream, context_stream.cuda_stream)

    def test_greencontext_stream_context_restores_stream(self):
        # need to start on a side stream as we are comparing pointers and
        # want to avoid the NULL stream
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            start_stream = torch.cuda.current_stream()
            ctx = torch.cuda.green_contexts.GreenContext(num_sms=1)
            ctx_stream = ctx.Stream()
            stream_context = torch.cuda.stream(ctx_stream)
            with stream_context as context_value:
                self.assertIsNone(context_value)
                context_stream = torch.cuda.current_stream()
            end_stream = torch.cuda.current_stream()
            self.assertIsInstance(stream_context, torch.cuda.StreamContext)
            self.assertEqual(ctx_stream.cuda_stream, context_stream.cuda_stream)
            self.assertEqual(start_stream.cuda_stream, end_stream.cuda_stream)
            self.assertNotEqual(start_stream.cuda_stream, context_stream.cuda_stream)

    @serialTest()
    def test_greencontext_stream_carveout(self):
        # By default, everything is performed on the current device
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        ctx = torch.cuda.green_contexts.GreenContext(num_sms=1)
        ctx_stream = ctx.Stream()
        with torch.cuda.stream(ctx_stream):
            torch.matmul(a, a)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            partial_res = torch.matmul(a, a)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        torch.matmul(a, a)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        full_res = torch.matmul(a, a)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        self.assertEqual(partial_res, full_res)
        self.assertGreater(t1 - t0, t3 - t2)

    @serialTest()
    def test_greencontext_graphs(self):
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        ctx = torch.cuda.green_contexts.GreenContext(num_sms=1)
        ctx_stream = ctx.Stream()
        with torch.cuda.stream(ctx_stream):
            partial_res = torch.matmul(a, a)
        full_res = torch.matmul(a, a)
        full_res.zero_()
        partial_res.zero_()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=ctx_stream):
            partial_res = torch.matmul(a, a)
        g.replay()
        full_res = torch.matmul(a, a)
        self.assertEqual(partial_res, full_res)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_WORKQUEUE_CONFIG, "Workqueue config is not supported"
    )
    @serialTest()
    def test_greencontext_workqueue_concurrency_limit(self):
        # By default, everything is performed on the current device
        n_streams = 4
        GreenContext = torch.cuda.green_contexts.GreenContext
        max_wq = GreenContext.max_workqueue_concurrency()
        if max_wq < n_streams:
            self.skipTest(
                f"Device has {max_wq} workqueue(s), need >{n_streams} to test concurrency limiting"
            )

        wq_events = [torch.cuda.Event(enable_timing=True) for _ in range(n_streams * 2)]

        def run_multi_stream_sleep(streams):
            for i, s in enumerate(streams):
                with torch.cuda.stream(s):
                    # note we need to record timing events to ensure that the
                    # workqueue is actually used
                    wq_events[i * 2].record(s)
                    # 100M cycles is enough on all currently supported GPUs
                    # to ensure that the test runs significantly longer than
                    # host overhead to 1) activate the different streams,
                    # 2) record timing events, and 3) synchronize with the GPU.
                    torch.cuda._sleep(100_000_000)
                    wq_events[i * 2 + 1].record(s)
            torch.cuda.synchronize()

        # Note: in case we have lazy module loading, ensure that we called the
        # sleep kernel at least once s.t. it is loaded in memory.
        torch.cuda._sleep(1_000)

        # Baseline: n_streams streams from default context, full workqueue concurrency
        baseline_streams = [torch.cuda.Stream() for _ in range(n_streams)]
        # note: torch.cuda.synchronize() will wait for all kernels on all streams
        # so we can safely use CPU based timing here.
        t0 = time.perf_counter()
        run_multi_stream_sleep(baseline_streams)
        t1 = time.perf_counter()
        baseline_time = t1 - t0

        # Green context with workqueue concurrency limited to 1
        ctx = GreenContext(
            workqueue_scope="balanced",
            workqueue_concurrency_limit=1,
        )
        green_streams = [ctx.Stream() for _ in range(n_streams)]
        t2 = time.perf_counter()
        run_multi_stream_sleep(green_streams)
        t3 = time.perf_counter()
        limited_time = t3 - t2

        self.assertGreater(limited_time, baseline_time)


class TestExecuteOnStreams(TestCase):
    def _make_streams(
        self, devices: list[int], stream_kind: str
    ) -> tuple[list[torch.cuda.GreenContext], list[torch.cuda.Stream]]:
        if stream_kind != "ordinary" and not PLATFORM_SUPPORTS_GREEN_CONTEXT:
            self.skipTest("Green contexts are not supported")
        contexts = []
        streams = []
        for index, device in enumerate(devices):
            if stream_kind == "green" or (stream_kind == "mixed" and index % 2):
                ctx = torch.cuda.GreenContext(num_sms=1, device_id=device)
                contexts.append(ctx)
                streams.append(ctx.Stream())
            else:
                streams.append(torch.cuda.Stream(device=device))
        return contexts, streams

    @parametrize("stream_kind", ["ordinary", "green", "mixed"])
    @parametrize("num_streams, fail_at", [(1, None), (2, None), (1, 0), (2, 0), (2, 1)])
    @serialTest()
    @decorateIf(
        unittest.skip("Green contexts are not supported"),
        lambda p: p["stream_kind"] != "ordinary"
        and not PLATFORM_SUPPORTS_GREEN_CONTEXT,
    )
    def test_execute_on_streams(
        self, device: str, stream_kind: str, num_streams: int, fail_at: int | None
    ) -> None:
        device_index = torch.device(device).index
        contexts, streams = self._make_streams(
            [device_index] * num_streams, stream_kind
        )
        caller = torch.cuda.Stream(device=device)
        source = torch.zeros(1024, device=device)
        outputs = [torch.zeros_like(source) for _ in streams]
        observed = [torch.zeros_like(source) for _ in streams]
        torch.cuda._sleep(1)
        torch.cuda.synchronize(device)
        visited = []
        original_stream = torch.cuda.current_stream(device)
        original_device = torch.cuda.current_device()

        def compute(output: torch.Tensor, value: int) -> torch.Tensor:
            index = len(visited)
            self.assertEqual(torch.cuda.current_stream(), streams[index])
            visited.append(index)
            torch.cuda._sleep(20_000_000)
            output.copy_(source).add_(value)
            if index == fail_at:
                raise RuntimeError("callback failed")
            return output

        with torch.cuda.stream(caller):
            torch.cuda._sleep(20_000_000)
            source.fill_(7)
            if fail_at is None:
                results = torch.cuda.execute_on_streams(
                    streams, compute, outputs, range(1, num_streams + 1)
                )
                self.assertEqual(len(results), num_streams)
                for result, output in zip(results, outputs):
                    self.assertIs(result, output)
            else:
                with self.assertRaisesRegex(RuntimeError, "callback failed"):
                    torch.cuda.execute_on_streams(
                        streams, compute, outputs, range(1, num_streams + 1)
                    )
            self.assertEqual(torch.cuda.current_stream(), caller)
            for dst, src in zip(observed, outputs):
                dst.copy_(src)

        caller.synchronize()
        count = num_streams if fail_at is None else fail_at + 1
        self.assertEqual(visited, list(range(count)))
        for index, value in enumerate(observed):
            self.assertEqual(
                value, torch.full_like(value, 8 + index if index < count else 0)
            )
        self.assertEqual(torch.cuda.current_stream(device), original_stream)
        self.assertEqual(torch.cuda.current_device(), original_device)

    @unittest.skipIf(not TEST_MULTIGPU, "requires multiple GPUs")
    @parametrize("stream_kind", ["ordinary", "green", "mixed"])
    @parametrize("fail_at", [None, 0, 1])
    @serialTest()
    @decorateIf(
        unittest.skip("Green contexts are not supported"),
        lambda p: p["stream_kind"] != "ordinary"
        and not PLATFORM_SUPPORTS_GREEN_CONTEXT,
    )
    def test_execute_on_streams_multiple_devices(
        self, device: str, stream_kind: str, fail_at: int | None
    ) -> None:
        contexts, streams = self._make_streams([0, 1], stream_kind)
        original_device = torch.cuda.current_device()
        original_streams = [torch.cuda.current_stream(index) for index in range(2)]
        caller = torch.cuda.Stream(device=device)
        completed = []

        def compute(index: int) -> torch.cuda.Event:
            self.assertEqual(torch.cuda.current_device(), index)
            self.assertEqual(torch.cuda.current_stream(), streams[index])
            torch.cuda._sleep(20_000_000)
            event = torch.cuda.Event()
            event.record()
            completed.append(event)
            if index == fail_at:
                raise RuntimeError("callback failed")
            return event

        with torch.cuda.stream(caller):
            if fail_at is None:
                results = torch.cuda.execute_on_streams(streams, compute, (0, 1))
                self.assertEqual(results, completed)
            else:
                with self.assertRaisesRegex(RuntimeError, "callback failed"):
                    torch.cuda.execute_on_streams(streams, compute, (0, 1))
            self.assertEqual(torch.cuda.current_stream(), caller)
            self.assertEqual(torch.cuda.current_device(), caller.device.index)
        caller.synchronize()
        self.assertEqual(len(completed), 2 if fail_at is None else fail_at + 1)
        self.assertTrue(all(event.query() for event in completed))
        self.assertEqual(torch.cuda.current_device(), original_device)
        for index, stream in enumerate(original_streams):
            self.assertEqual(torch.cuda.current_stream(index), stream)

    @unittest.skipIf(not TEST_CUDA_GRAPH, "requires CUDA graph support")
    @parametrize("stream_kind", ["ordinary", "green", "mixed"])
    @serialTest()
    @decorateIf(
        unittest.skip("Green contexts are not supported"),
        lambda p: p["stream_kind"] != "ordinary"
        and not PLATFORM_SUPPORTS_GREEN_CONTEXT,
    )
    def test_capture_replay(self, device: str, stream_kind: str) -> None:
        contexts, streams = self._make_streams(
            [torch.device(device).index] * 2, stream_kind
        )
        caller = torch.cuda.Stream(device=device)
        source = torch.zeros(1024, device=device)
        outputs = [torch.empty_like(source) for _ in streams]
        result = torch.empty_like(source)

        def compute(output: torch.Tensor, value: int) -> torch.Tensor:
            return torch.add(source, value, out=output)

        caller.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(caller):
            torch.cuda.execute_on_streams(streams, compute, outputs, (1, 2))
        caller.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=caller):
            mapped = torch.cuda.execute_on_streams(streams, compute, outputs, (1, 2))
            torch.add(mapped[0], mapped[1], out=result)
        for value in (2, 5):
            source.fill_(value)
            graph.replay()
            self.assertEqual(result, torch.full_like(result, 2 * value + 3))


instantiate_device_type_tests(TestExecuteOnStreams, globals(), only_for="cuda")


class TestStreamExecution(TestCase):
    def test_empty_execution_streams(self) -> None:
        with patch("torch.cuda.current_stream") as current_stream:
            with self.assertRaisesRegex(ValueError, "at least one"):
                torch.cuda.execute_on_streams([], lambda value: value, [])
            current_stream.assert_not_called()


class TestLocalizedAllocator(TestCase):
    def _require_localization(self, device: str) -> None:
        from torch.cuda.green_contexts import is_localization_supported

        torch.cuda.init()
        if not is_localization_supported(torch.device(device).index):
            self.skipTest("requires CUDA 13.4 and a multi-domain GPU")
        if torch.cuda.get_allocator_backend() != "native":
            self.skipTest("requires the native caching allocator")

    @parametrize("no_split", [False, True])
    @serialTest()
    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_localized_allocation(self, device: str, no_split: bool) -> None:
        from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv
        from torch.cuda.green_contexts import get_num_locality_domains

        self._require_localization(device)
        device_id = torch.device(device).index
        for domain in range(get_num_locality_domains(device_id)):
            allocator = torch.cuda.LocalizedAllocator(domain, device=device)
            pool = torch.cuda.MemPool(allocator.allocator(), no_split=no_split)
            self.assertEqual(allocator.device_id, device_id)
            self.assertEqual(allocator.locality_domain_id, domain)
            with torch.cuda.use_mem_pool(pool, device=device):
                value = torch.full((1024,), 7, device=device)
            self.assertEqual(value, torch.full_like(value, 7))
            ptr = value.data_ptr()
            handle = _check_cuda_bindings(drv.cuMemRetainAllocationHandle(ptr))
            try:
                prop = _check_cuda_bindings(
                    drv.cuMemGetAllocationPropertiesFromHandle(handle)
                )
                self.assertEqual(
                    prop.location.type,
                    drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN,
                )
                self.assertEqual(prop.location.localized.deviceId, device_id)
                self.assertEqual(prop.location.localized.localityDomainId, domain)
            finally:
                _check_cuda_bindings(drv.cuMemRelease(handle))
            del value
            with torch.cuda.use_mem_pool(pool, device=device):
                reused = torch.empty(1024, device=device)
            self.assertEqual(reused.data_ptr(), ptr)
            del reused
            torch.cuda.current_stream(device).synchronize()

    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_invalid_locality_domain(self, device: str) -> None:
        from torch.cuda.green_contexts import get_num_locality_domains

        self._require_localization(device)
        device_id = torch.device(device).index
        for domain in (-1, get_num_locality_domains(device_id)):
            with self.assertRaisesRegex(ValueError, "Invalid locality_domain_id"):
                torch.cuda.LocalizedAllocator(domain, device=device)

    @serialTest()
    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_shutdown_with_localized_pool_cycle(self, device: str) -> None:
        self._require_localization(device)
        code = """
import gc
import sys
import torch

device = sys.argv[1]
allocator = torch.cuda.LocalizedAllocator(0, device=device)
pool = torch.cuda.MemPool(allocator.allocator())
with torch.cuda.use_mem_pool(pool, device=device):
    value = torch.empty(1024, device=device)
torch.cuda.synchronize(device)
gc.disable()
cycle = [pool, value]
cycle.append(cycle)
torch.cuda.memory._LOCALITY_ALLOCATORS.clear()
del allocator, pool, value, cycle
raise RuntimeError("localized pool shutdown")
"""
        result = subprocess.run(
            [sys.executable, "-c", code, device],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("RuntimeError: localized pool shutdown", result.stderr)
        self.assertNotIn("Exception ignored", result.stderr)

    @serialTest()
    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_pool_destruction_without_deadlock(self, device: str) -> None:
        self._require_localization(device)
        # empty_cache() destroys the freeable pool under the allocator mutex, with
        # the GIL released, while the other thread holds the GIL and waits for the
        # mutex. The pool must not destroy the native allocator's Python callbacks.
        code = """
import sys
import threading
import torch

device = torch.device(sys.argv[1])
torch.cuda.set_device(device)
stop = False

def query_stats():
    while not stop:
        torch.cuda.memory_stats(device)

thread = threading.Thread(target=query_stats, daemon=True)
thread.start()
for _ in range(10):
    allocator = torch.cuda.LocalizedAllocator(0, device=device)
    pool = torch.cuda.MemPool(allocator.allocator())
    del allocator
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool.id):
        pass
    del pool
    graph.reset()
    torch.cuda.empty_cache()
stop = True
thread.join()
"""
        result = subprocess.run(
            [sys.executable, "-c", code, device],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @serialTest()
    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_tensor_outlives_pool_and_allocator(self, device: str) -> None:
        self._require_localization(device)
        allocator = torch.cuda.LocalizedAllocator(0, device=device)
        allocator_ref = weakref.ref(allocator)
        owner_ref = weakref.ref(allocator._localized_allocator)
        pool = torch.cuda.MemPool(allocator.allocator())
        with torch.cuda.use_mem_pool(pool, device=device):
            value = torch.full((1024,), 7, device=device)
        ptr = value.data_ptr()
        del pool, allocator
        gc.collect()
        self.assertIsNone(allocator_ref())
        self.assertIsNotNone(owner_ref())
        self.assertEqual(value, torch.full_like(value, 7))
        del value
        gc.collect()
        torch.cuda.empty_cache()
        self.assertNotIn(ptr, owner_ref()._records)

    @serialTest()
    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_reclamation_waits_for_allocation_stream(self, device: str) -> None:
        self._require_localization(device)
        allocator = torch.cuda.LocalizedAllocator(0, device=device)
        owner = allocator._localized_allocator
        pool = torch.cuda.MemPool(allocator.allocator())
        stream = torch.cuda.Stream(device=device)
        pending = torch.cuda.Event()
        settings = torch.cuda.memory._snapshot()["allocator_settings"]
        config = settings["PYTORCH_CUDA_ALLOC_CONF"]
        allocate = owner.allocate
        free = owner.free
        attempts = 0
        reclaimed = []

        def fail_once(size: int, device_id: int, raw_stream: int | None) -> int:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return 0
            return allocate(size, device_id, raw_stream)

        def check_free(ptr: int, raw_stream: int | None) -> None:
            before = pending.query()
            free(ptr, raw_stream)
            reclaimed.append((before, pending.query(), raw_stream))

        try:
            torch._C._accelerator_setAllocatorSettings(
                "expandable_segments:False,max_split_size_mb:32"
            )
            with torch.cuda.stream(stream):
                observed = torch.empty(1, dtype=torch.uint8, device=device)
                with torch.cuda.use_mem_pool(pool, device=device):
                    value = torch.empty(
                        40 * 1024 * 1024, dtype=torch.uint8, device=device
                    )
                    torch.cuda._sleep(1)
                    stream.synchronize()
                    torch.cuda._sleep(int(1000 * get_cycles_per_ms()))
                    value.fill_(7)
                    observed.copy_(value[:1])
                    pending.record(stream)
                    del value
                    # Force allocation retry to reclaim the oversized cached
                    # block while its allocation stream still has queued work.
                    with (
                        patch.object(owner, "allocate", side_effect=fail_once),
                        patch.object(owner, "free", side_effect=check_free),
                    ):
                        replacement = torch.empty(
                            20 * 1024 * 1024, dtype=torch.uint8, device=device
                        )
                    self.assertEqual(reclaimed, [(False, True, stream.cuda_stream)])
                    self.assertEqual(attempts, 2)
                    del replacement
            stream.synchronize()
            self.assertEqual(observed, torch.full_like(observed, 7))
        finally:
            stream.synchronize()
            torch._C._accelerator_setAllocatorSettings(config)

    @serialTest()
    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_concurrent_allocation(self, device: str) -> None:
        self._require_localization(device)
        allocator = torch.cuda.LocalizedAllocator(0, device=device)

        def work(index: int) -> None:
            with torch.cuda.device(allocator.device_id):
                pool = torch.cuda.MemPool(allocator.allocator())
            for size in range(1, 21):
                with torch.cuda.use_mem_pool(pool, device=device):
                    value = torch.full(((index + size) << 18,), index, device=device)
                # TestCase.assertEqual is not usable off the main thread.
                if not bool((value == index).all()):
                    raise AssertionError(f"wrong values: thread {index}, size {size}")
                del value
                torch.cuda.empty_cache()

        with ThreadPoolExecutor(max_workers=8) as executor:
            for future in [executor.submit(work, i) for i in range(8)]:
                future.result(timeout=120)

    @serialTest()
    @decorateIf(
        unittest.skip("requires CUDA 13.4 and a multi-domain GPU"),
        lambda p: not torch.cuda.green_contexts._is_locality_software_supported(),
    )
    def test_graph_capture(self, device: str) -> None:
        from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_driver as drv

        self._require_localization(device)
        allocator = torch.cuda.LocalizedAllocator(1, device=device)
        value = torch.ones(1024, device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(device):
            pool = torch.cuda.MemPool(allocator.allocator())
            with torch.cuda.graph(graph, pool=pool.id):
                result = value * 2
        value.fill_(3)
        graph.replay()
        self.assertEqual(result, torch.full_like(result, 6))
        ptr = result.data_ptr()
        handle = _check_cuda_bindings(drv.cuMemRetainAllocationHandle(ptr))
        try:
            prop = _check_cuda_bindings(
                drv.cuMemGetAllocationPropertiesFromHandle(handle)
            )
            self.assertEqual(prop.location.localized.localityDomainId, 1)
        finally:
            _check_cuda_bindings(drv.cuMemRelease(handle))
        del graph, result
        torch.cuda.synchronize(device)


class TestLocalizedAllocatorCallbacks(TestCase):
    @parametrize("domain", [False, True, 0.0, 1.5, "0", None])
    def test_noninteger_domain(self, domain: object) -> None:
        from torch.cuda import memory

        with patch.object(memory, "_lazy_init") as init:
            with self.assertRaisesRegex(ValueError, "must be an integer"):
                memory.LocalizedAllocator(domain)  # pyrefly: ignore [bad-argument-type]
            init.assert_not_called()

    def test_initialization_before_support_check(self) -> None:
        from torch.cuda import memory

        order = []
        with (
            patch.object(
                memory, "_lazy_init", side_effect=lambda: order.append("init")
            ),
            patch.object(memory, "_get_device_index", return_value=0),
            patch.object(
                memory,
                "is_localization_supported",
                side_effect=lambda device: order.append("query") or True,
            ),
            patch.object(memory, "get_num_locality_domains", return_value=2),
            patch.dict(memory._LOCALITY_ALLOCATORS, clear=True),
            patch.object(torch._C, "_cuda_createPythonAllocator", create=True),
            patch.object(memory, "_drv"),
            patch.object(memory, "_check_cuda_bindings", side_effect=lambda x: x),
        ):
            allocator = memory.LocalizedAllocator(1, device=0)
        self.assertEqual(order, ["init", "query"])
        self.assertEqual(allocator.locality_domain_id, 1)

    @parametrize(
        "fail_at",
        [None, "cuMemCreate", "cuMemAddressReserve", "cuMemMap", "cuMemSetAccess"],
    )
    def test_allocation_cleanup(self, fail_at: str | None) -> None:
        from torch.cuda import memory

        with (
            patch.object(memory, "_drv") as driver,
            patch.object(torch._C, "_cuda_createPythonAllocator", create=True),
            patch.object(memory, "is_localization_supported", return_value=True),
            patch.object(memory, "get_num_locality_domains", return_value=2),
            patch.object(
                memory, "_check_cuda_bindings", side_effect=lambda result: result
            ),
        ):
            allocator = memory._LocalizedSegmentAllocator(1, 0)
            driver.cuMemGetAllocationGranularity.return_value = 64
            driver.cuMemCreate.return_value = (driver.CUresult.CUDA_SUCCESS, 11)
            driver.cuMemAddressReserve.return_value = 1024
            if fail_at is not None:
                getattr(driver, fail_at).side_effect = RuntimeError("allocation failed")
                with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                    allocator.allocate(65, 0, None)
                self.assertEqual(allocator._records, {})
                unmap = fail_at == "cuMemSetAccess"
                address_free = fail_at in ("cuMemMap", "cuMemSetAccess")
                release = fail_at != "cuMemCreate"
            else:
                self.assertEqual(allocator.allocate(65, 0, None), 1024)
                prop = driver.cuMemCreate.call_args.args[1]
                self.assertEqual(prop.location.localized.deviceId, 0)
                self.assertEqual(prop.location.localized.localityDomainId, 1)
                self.assertEqual(allocator._records, {1024: (128, 11)})
                allocator.free(1024, 7)
                self.assertEqual(allocator._records, {})
                driver.cuStreamSynchronize.assert_called_once_with(7)
                self.assertLess(
                    driver.mock_calls.index(call.cuStreamSynchronize(7)),
                    driver.mock_calls.index(call.cuMemUnmap(1024, 128)),
                )
                unmap = address_free = release = True
            if unmap:
                driver.cuMemUnmap.assert_called_once_with(1024, 128)
            else:
                driver.cuMemUnmap.assert_not_called()
            if address_free:
                driver.cuMemAddressFree.assert_called_once_with(1024, 128)
            else:
                driver.cuMemAddressFree.assert_not_called()
            if release:
                driver.cuMemRelease.assert_called_once_with(11)
            else:
                driver.cuMemRelease.assert_not_called()

    def test_out_of_memory_and_errors(self) -> None:
        from torch.cuda import memory

        with (
            patch.object(memory, "_drv") as driver,
            patch.object(torch._C, "_cuda_createPythonAllocator", create=True),
            patch.object(memory, "is_localization_supported", return_value=True),
            patch.object(memory, "get_num_locality_domains", return_value=2),
            patch.object(
                memory, "_check_cuda_bindings", side_effect=lambda result: result
            ),
        ):
            allocator = memory._LocalizedSegmentAllocator(1, 0)
            driver.cuMemGetAllocationGranularity.return_value = 64
            oom = driver.CUresult.CUDA_ERROR_OUT_OF_MEMORY
            driver.cuMemCreate.return_value = (oom, None)
            # Out of memory fails the allocation so the caching allocator can retry.
            self.assertEqual(allocator._alloc_callback(65, 0, None), 0)
            driver.cuMemAddressReserve.assert_not_called()
            driver.cuMemRelease.assert_not_called()
            # Other errors propagate instead of being reported as out of memory.
            driver.cuMemCreate.side_effect = RuntimeError("CUDA error")
            with self.assertRaisesRegex(RuntimeError, "CUDA error"):
                allocator._alloc_callback(65, 0, None)
            self.assertEqual(allocator._records, {})

    def test_wrong_device_and_empty_allocation(self) -> None:
        from torch.cuda import memory

        allocator = object.__new__(memory._LocalizedSegmentAllocator)
        allocator.device_id = 0
        with patch.object(memory, "_drv") as driver:
            self.assertEqual(allocator.allocate(0, 0, None), 0)
            with self.assertRaisesRegex(RuntimeError, "Device mismatch"):
                allocator.allocate(64, 1, None)
            driver.cuMemCreate.assert_not_called()


instantiate_parametrized_tests(TestLocalizedAllocatorCallbacks)
instantiate_device_type_tests(TestLocalizedAllocator, globals(), only_for="cuda")


class TestGreenContextStreamPool(TestCase):
    @parametrize("fail_first", [False, True])
    def test_concurrent_stream_pool_initialization(self, fail_first: bool) -> None:
        from torch.cuda import green_contexts

        ctx = object.__new__(green_contexts.GreenContext)
        ctx._init_from_cuda_objects(0, 1, 1)
        creating = threading.Event()
        release = threading.Event()
        requesting = threading.Event()
        created = []
        pool_size = green_contexts._STREAMS_PER_GREEN_CONTEXT_POOL

        def create_stream(*args) -> int:
            handle = len(created) + 1
            created.append(handle)
            if handle == 1:
                creating.set()
                if not release.wait(10):
                    raise RuntimeError("timed out waiting to publish the first stream")
                if fail_first:
                    raise RuntimeError("creation failed")
            return handle

        def wrap_pool() -> list[torch.cuda.Stream]:
            requesting.set()
            return [ctx.Stream() for _ in range(pool_size + 1)]

        try:
            with (
                patch.object(green_contexts, "_drv") as driver,
                patch.object(
                    green_contexts, "_check_cuda_bindings", side_effect=lambda x: x
                ),
                patch(
                    "torch.cuda.ExternalStream",
                    side_effect=lambda stream, device: stream,
                ),
                ThreadPoolExecutor(max_workers=2) as executor,
            ):
                driver.cuGreenCtxStreamCreate.side_effect = create_stream
                first = executor.submit(ctx.Stream)
                try:
                    self.assertTrue(creating.wait(10))
                    rest = executor.submit(wrap_pool)
                    self.assertTrue(requesting.wait(10))
                    with self.assertRaises(FutureTimeoutError):
                        rest.result(timeout=0.1)
                finally:
                    release.set()
                if fail_first:
                    with self.assertRaisesRegex(RuntimeError, "creation failed"):
                        first.result(timeout=10)
                    expected = list(range(2, pool_size + 2)) + [2]
                else:
                    self.assertEqual(first.result(timeout=10), 1)
                    expected = list(range(2, pool_size + 1)) + [1, 2]
                self.assertEqual(rest.result(timeout=10), expected)
                self.assertEqual(created, list(range(1, pool_size + 1 + fail_first)))
                self.assertTrue(
                    all(stream is not None for stream in ctx._green_ctx_streams)
                )
        finally:
            ctx._green_ctx = None


instantiate_parametrized_tests(TestGreenContextStreamPool)


class TestCudaArchList(TestCase):
    @unittest.skipIf(torch.cuda._is_compiled(), "CUDA is compiled")
    def test_get_arch_list_empty_when_cuda_not_compiled(self):
        if torch.cuda._is_compiled():
            self.skipTest("CUDA is compiled")
        self.assertEqual(torch.cuda.get_arch_list(), [])

    @unittest.skipIf(not torch.cuda._is_compiled(), "CUDA not compiled")
    def test_get_arch_list_does_not_require_cuda_is_available(self):
        expected = (torch._C._cuda_getArchFlags() or "").split()
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(torch.cuda.get_arch_list(), expected)


_route_capture_allocations = torch.cuda._memory_planning._route_capture_allocations


@contextlib.contextmanager
def _routed_capture(graph, allocator, pool=None, **kwargs):
    # routing opens before the capture into `pool` begins and ends after it
    pool = torch.cuda.graph_pool_handle() if pool is None else pool
    with (
        _route_capture_allocations(allocator, pool),
        torch.cuda.graph(graph, pool=pool, **kwargs),
    ):
        yield


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@unittest.skipIf(not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs")
@unittest.skipIf(TEST_WITH_ROCM, "graph allocators are not tested on ROCm")
class TestGraphAllocators(TestCase):
    class Bump:
        # A bump allocator over a caching-allocator tensor. Its first
        # allocation is the tensor's own address (the start of a live caching
        # allocator block); it never reuses memory and logs every call.
        def __init__(self, nbytes=64 << 20):
            self.buffer = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            self.base = self.buffer.data_ptr()
            self.top = self.base
            self.end = self.base + nbytes
            self.live = {}
            self.events = []
            # through a weak reference: the allocator, which C++ owns, must not
            # keep the buffer alive in a cycle the garbage collector can't see
            # (a tensor that outlives the Bump frees nothing)
            ref = weakref.ref(self)
            self.allocator = torch.cuda.memory._CUDAAllocator(
                torch._C._cuda_createPythonAllocator(
                    lambda *args: ref()._alloc(*args),
                    lambda *args: (bump := ref()) is not None and bump._free(*args),
                )
            )

        def _alloc(self, size, device, stream):
            ptr = self.top
            self.top = (ptr + size + 255) // 256 * 256
            if self.top > self.end:
                return None
            self.live[ptr] = size
            self.events.append(("alloc", ptr, size))
            return ptr

        def _free(self, ptr, size, device, stream):
            self.events.append(("free", ptr, size, self.live.pop(ptr, None) == size))

        def owns(self, ptr):
            if isinstance(ptr, torch.Tensor):
                ptr = ptr.data_ptr()
            return self.base <= ptr < self.end

        def frees(self):
            return [(p, s) for e, p, s, *_ in self.events if e == "free"]

    @staticmethod
    def _python_allocator(alloc_fn, free_fn=lambda *args: None):
        return torch.cuda.memory._CUDAAllocator(
            torch._C._cuda_createPythonAllocator(alloc_fn, free_fn)
        )

    def test_capture_routes_tensors_exact_sizes_frees_in_order(self):
        bump = self.Bump()
        x = torch.randn(64, 64, device="cuda")
        w = torch.randn(64, 64, device="cuda")
        step = lambda: torch.relu(x + w).sum(0)  # noqa: E731
        eager = step()
        g = torch.cuda.CUDAGraph()
        with _routed_capture(g, bump.allocator):
            out = step()
        self.assertTrue(bump.owns(out))
        after = torch.empty(1024, device="cuda")
        self.assertFalse(bump.owns(after))

        # two temporaries (add, relu) and the output, each at its exact size,
        # the temporaries freed in order as soon as they died in the capture
        allocs = [(e[1], e[2]) for e in bump.events if e[0] == "alloc"]
        self.assertEqual([s for _, s in allocs], [64 * 64 * 4, 64 * 64 * 4, 64 * 4])
        self.assertEqual(allocs[0][0], bump.base)
        self.assertEqual(bump.frees(), allocs[:2])
        self.assertEqual(bump.live, {out.data_ptr(): out.untyped_storage().nbytes()})

        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out, eager)
        # the output is freed to the allocator when it dies, after the capture
        ptr = out.data_ptr()
        del out
        self.assertEqual(bump.events[-1], ("free", ptr, 64 * 4, True))
        self.assertEqual(bump.live, {})
        self.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")

    def test_pools_other_threads_and_devices_stay_native(self):
        bump = self.Bump()
        x = torch.ones(1024, device="cuda")
        pool_before = torch.cuda.MemPool()
        if TEST_MULTIGPU:
            # a cached block for the in-capture allocation on device 1: a
            # cudaMalloc on another device from the capturing thread is not
            # allowed during the capture
            with torch.cuda.device(1):
                warm = torch.empty(1024, device="cuda")
        allocated_before = torch.cuda.memory_allocated()
        other = {}

        def worker():
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                other["thread"] = x + 4
            stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with _routed_capture(g, bump.allocator, capture_error_mode="thread_local"):
            with torch.cuda.use_mem_pool(pool_before):
                a = x + 1
            pool_inside = torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(pool_inside):
                b = x + 2
            c = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
            c.fill_(3)
            t = threading.Thread(target=worker)
            t.start()
            t.join()
            if TEST_MULTIGPU:
                del warm
                with torch.cuda.device(1):
                    other["device"] = torch.empty(1024, device="cuda")

        def in_pool(tensor, pool):
            return any(
                s["address"] <= tensor.data_ptr() < s["address"] + s["total_size"]
                for s in torch.cuda.memory.memory_snapshot(pool.id)
            )

        self.assertTrue(in_pool(a, pool_before))
        self.assertTrue(in_pool(b, pool_inside))
        self.assertTrue(bump.owns(c))
        for tensor in other.values():
            self.assertFalse(bump.owns(tensor))
        # the allocator's memory is not in the statistics
        self.assertLess(torch.cuda.memory_allocated() - allocated_before, 16 << 20)
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(a, x + 1)
        self.assertEqual(b, x + 2)
        self.assertEqual(c, torch.full_like(c, 3))

    def test_resize_storage(self):
        # FSDP2-style: a storage created eagerly and resized inside the capture
        bump = self.Bump()
        param = torch.empty(0, device="cuda").untyped_storage()
        holding = torch.empty(16, device="cuda").untyped_storage()
        g = torch.cuda.CUDAGraph()
        with _routed_capture(g, bump.allocator):
            # a storage that holds memory keeps the caching allocator
            holding.resize_(4096)
            self.assertFalse(bump.owns(holding.data_ptr()))
            param.resize_(4096)
            self.assertTrue(bump.owns(param.data_ptr()))
            self.assertEqual(bump.events[-1], ("alloc", param.data_ptr(), 4096))
            param.resize_(0)
            self.assertEqual(bump.events[-1][:2], ("free", bump.base))
            param.resize_(2048)
            self.assertTrue(bump.owns(param.data_ptr()))
        # after the capture, the storage re-allocates from the caching
        # allocator and its old memory goes back to the allocator
        ptr = param.data_ptr()
        param.resize_(8192)
        self.assertFalse(bump.owns(param.data_ptr()))
        self.assertEqual(bump.events[-1], ("free", ptr, 2048, True))
        self.assertEqual(bump.live, {})

    def test_requires_cuda_initialized(self):
        # in a fresh process, before CUDA is initialized
        script = r"""
import torch
allocator = torch._C._cuda_createPythonAllocator(lambda *a: None, lambda *a: None)
try:
    torch._C._cuda_beginCaptureRouting(allocator, (0, 1))
    raise AssertionError("routing began")
except RuntimeError as e:
    assert "requires CUDA to be initialized" in str(e), e
assert not torch.cuda.is_initialized()
assert torch.cuda.memory.get_allocator_backend() == "native"
"""
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())

    def test_errors(self):
        bump = self.Bump()
        with self.assertRaises(torch.OutOfMemoryError):
            with _routed_capture(
                torch.cuda.CUDAGraph(), self._python_allocator(lambda *a: None)
            ):
                torch.empty(1024, device="cuda")
        # a capture that fails ends routing
        with self.assertRaises(RuntimeError):
            with _routed_capture(torch.cuda.CUDAGraph(), bump.allocator):
                torch.cuda.synchronize()  # not allowed: invalidates the capture
        self.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")
        pool = torch.cuda.graph_pool_handle()
        with self.assertRaisesRegex(ValueError, "requires an allocator"):
            torch._C._cuda_beginCaptureRouting(None, pool)
        self.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")
        with _route_capture_allocations(bump.allocator, pool):
            with self.assertRaisesRegex(RuntimeError, "one routing at a time"):
                with _route_capture_allocations(bump.allocator, pool):
                    pass
            # the router reports the caching allocator as initialized
            with self.assertRaisesRegex(RuntimeError, "already initialized"):
                torch.cuda.memory.change_current_allocator(bump.allocator)
        # routing begins outside the capture
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            with self.assertRaisesRegex(RuntimeError, "during a CUDA graph capture"):
                with _route_capture_allocations(bump.allocator, pool):
                    pass
        self.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")
        g = torch.cuda.CUDAGraph()
        with _routed_capture(g, bump.allocator, pool):
            t = torch.empty(1024, device="cuda")
        self.assertTrue(bump.owns(t))
        # after routing ends: ignored by the caching allocator
        t.record_stream(torch.cuda.Stream())
        del t
        self.assertEqual(bump.live, {})
        self.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")

    def _check_routing_works(self):
        bump = self.Bump()
        x = torch.ones(1024, device="cuda")
        g = torch.cuda.CUDAGraph()
        with _routed_capture(g, bump.allocator):
            y = x + 1
        self.assertTrue(bump.owns(y))
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(y, x + 1)

    @unittest.skipIf(
        not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    def test_conditional_node_raises(self):
        # not supported yet: routing raises when it ends, after the capture
        # ended normally
        bump = self.Bump()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        x = torch.zeros(1024, device="cuda")
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        with self.assertRaisesRegex(RuntimeError, "conditional node.*not supported"):
            with _routed_capture(g, bump.allocator, pool):
                y = x + 1
                g.begin_capture_to_if_node(pred)
                y.add_(x + 2)  # a temporary inside the body
                g.end_capture_to_conditional_node()
        self.assertFalse(torch.cuda.is_current_stream_capturing())
        self.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")
        # the pool is not left recording
        with torch.cuda.graph(torch.cuda.CUDAGraph(), pool=pool):
            x + 3
        del g, y
        self.assertEqual(bump.live, {})
        self._check_routing_works()

    @unittest.skipIf(
        not torch.version.cuda
        or tuple(int(x) for x in torch.version.cuda.split(".")) < (12, 4),
        "CUDA >= 12.4 required for conditional graph nodes",
    )
    def test_other_captures_conditional_node_is_not_ours(self):
        # a conditional node in another thread's unrouted capture (its own
        # pool) while routing is open does not make routing raise
        bump = self.Bump()
        pred = torch.ones((), device="cuda", dtype=torch.bool)
        x = torch.zeros(1024, device="cuda")
        other = torch.cuda.CUDAGraph()
        errors = []

        def worker():
            try:
                with torch.cuda.graph(other, capture_error_mode="thread_local"):
                    y = x + 1
                    other.begin_capture_to_if_node(pred)
                    y.add_(x + 2)
                    other.end_capture_to_conditional_node()
            except Exception as e:
                errors.append(e)

        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        with _route_capture_allocations(bump.allocator, pool):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
            with torch.cuda.graph(g, pool=pool):
                z = x + 3
        self.assertEqual(errors, [])
        self.assertTrue(bump.owns(z))
        g.replay()
        other.replay()
        torch.cuda.synchronize()
        self.assertEqual(z, x + 3)

    def test_record_stream_reaches_the_allocator(self):
        # record_stream on the allocator's memory while routing
        bump = self.Bump()
        seen = []
        allocator = torch.cuda.memory._CUDAAllocator(
            torch._C._cuda_createPythonAllocator(
                bump._alloc, bump._free, lambda ptr, stream: seen.append((ptr, stream))
            )
        )
        side = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with _routed_capture(g, allocator):
            t = torch.empty(1024, device="cuda")
            side.wait_stream(torch.cuda.current_stream())
            t.record_stream(side)
            torch.cuda.current_stream().wait_stream(side)
        self.assertEqual(seen, [(t.data_ptr(), side.cuda_stream)])
        del t
        self.assertEqual(bump.live, {})

    def test_pass_through(self):
        # while routing, everything but the capture's tensor allocations is
        # forwarded to the caching allocator
        bump = self.Bump()
        x = torch.ones(1024, device="cuda")
        side = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with _routed_capture(g, bump.allocator):
            self.assertEqual(torch.cuda.memory.get_allocator_backend(), "native")
            base = torch.cuda.memory_allocated()
            p = torch.cuda.caching_allocator_alloc(1024)
            self.assertEqual(torch.cuda.memory_allocated() - base, 1024)
            torch.cuda.caching_allocator_delete(p)
            made = torch.empty(0, device="cuda").untyped_storage()
            y = x + 1
        self.assertTrue(bump.owns(y))
        base = torch.cuda.memory_allocated()
        made.resize_(4096)  # after routing ends: the caching allocator
        self.assertFalse(bump.owns(made.data_ptr()))
        self.assertEqual(torch.cuda.memory_allocated() - base, 4096)
        made.resize_(0)
        with torch.cuda.stream(side):
            z = torch.empty(16, device="cuda")
        self.assertFalse(bump.owns(z))
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(y, x + 1)
        # memory stats, the memory fraction and the history flag
        fraction = torch.cuda.get_per_process_memory_fraction()
        with _route_capture_allocations(bump.allocator, torch.cuda.graph_pool_handle()):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
            torch.cuda.set_per_process_memory_fraction(0.5)
            try:
                self.assertEqual(torch.cuda.get_per_process_memory_fraction(), 0.5)
            finally:
                torch.cuda.set_per_process_memory_fraction(fraction)
            self.assertFalse(torch._C._cuda_isHistoryEnabled())
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), fraction)


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@unittest.skipIf(not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs")
@unittest.skipIf(TEST_WITH_ROCM, "memory planned graphs are not supported on ROCm")
class TestMemoryPlannedGraph(TestCase):
    @staticmethod
    def _warmup(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

    @staticmethod
    def _stream():
        # a side stream other than the capture stream (torch.cuda.Stream()
        # comes from a pool, which repeats)
        graph = torch.cuda.graph
        if graph.default_capture_stream is None:
            graph.default_capture_stream = torch.cuda.Stream()
        s = torch.cuda.Stream()
        while s == graph.default_capture_stream:
            s = torch.cuda.Stream()
        return s

    @staticmethod
    def _capture(fn, g=None, **kwargs):
        # the same step in each block (the first drops its outputs); returns
        # the graph and the outputs of the second
        if g is None:
            g = torch.cuda.MemoryPlannedGraph(**kwargs)
        with g.plan_memory():
            fn()
        with g.capture():
            out = fn()
        return g, out

    @staticmethod
    def _arena(step):
        p = step._placer
        return max((o + a.size for o, a in zip(p.offsets, p.allocations)), default=0)

    def _check_plan(self, step, outputs=()):
        # the arena is at most the sum of the sizes; the outputs lie in it
        # (plan() validates the plan itself)
        allocations = step._placer.allocations
        arena = self._arena(step)
        self.assertLessEqual(
            arena, sum((a.size + 255) // 256 * 256 for a in allocations)
        )
        self.assertGreaterEqual(step._placer._arena.nbytes, arena)
        base = step._placer.base
        for t in torch.utils._pytree.tree_leaves(outputs):
            if isinstance(t, torch.Tensor):
                self.assertTrue(base <= t.data_ptr() < base + arena)

    def test_training_step_matches_eager(self):
        def make():
            torch.manual_seed(0)
            model = nn.Sequential(
                nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU()
            ).cuda()
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, capturable=True)
            return model, opt

        x = torch.randn(64, 256, device="cuda")
        model, opt = make()

        def step():
            opt.zero_grad(set_to_none=True)
            loss = model(x).square().mean()
            loss.backward()
            opt.step()
            return loss.detach()

        self._warmup(step)
        start = (deepcopy(model.state_dict()), deepcopy(opt.state_dict()))
        ref_losses = [step().clone() for _ in range(3)]
        ref_params = [p.detach().clone() for p in model.parameters()]

        model.load_state_dict(start[0])
        opt.load_state_dict(start[1])
        planned = torch.cuda.MemoryPlannedGraph()
        with planned.plan_memory():  # runs no step
            step()
        with planned.capture():  # runs no step
            static_loss = step()
        losses = []
        for _ in range(3):
            planned.replay()  # overwrites static_loss
            losses.append(static_loss.clone())
        self.assertEqual(losses, ref_losses, atol=0, rtol=0)
        self.assertEqual(list(model.parameters()), ref_params, atol=0, rtol=0)
        self._check_plan(planned, static_loss)
        self.assertGreater(len(planned._placer.allocations), 10)

    def test_temporaries_share_memory(self):
        x = torch.ones(1 << 20, device="cuda")

        def fn():
            y = x
            for _ in range(8):
                y = y * 2 + 1
            return y

        self._warmup(fn)
        step = torch.cuda.MemoryPlannedGraph()
        with self.assertRaisesRegex(RuntimeError, "not captured"):
            step.replay()
        with self.assertRaisesRegex(RuntimeError, "not planned"):
            with step.capture():
                pass
        out = self._capture(fn, step)[1]
        step.replay()
        torch.cuda.synchronize()
        self.assertEqual(out, fn())
        self._check_plan(step, out)
        # 16 temporaries of 4 MiB, of which few are live at once
        self.assertGreater(len(step._placer.allocations), 8)
        self.assertLessEqual(self._arena(step), 4 * x.nbytes)
        # replays see new values of the static input, in the same outputs
        x.fill_(3)
        self.assertIsNone(step.replay())
        torch.cuda.synchronize()
        self.assertEqual(out, fn())
        for block in (step.plan_memory, step.capture):
            with self.assertRaisesRegex(RuntimeError, "already captured"):
                with block():
                    pass

    def test_plan_block_may_drop_outputs(self):
        # frees after the recording's last allocation are planned as live to
        # the end: the plan is the same whether the plan_memory() block keeps
        # the outputs or drops them
        x = torch.ones(1 << 20, device="cuda")
        side = self._stream()

        def fn():
            cur = torch.cuda.current_stream()
            t = x + 4
            y = t * 2
            del t  # freed before later allocations: may be reused
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                u = y + 1
            v = x * 3
            cur.wait_stream(side)
            w = (u + v) * 2  # u, v and u + v are freed after w is allocated
            return w, y

        self._warmup(fn)
        ref = [t.clone() for t in fn()]
        plans = []
        for keep in (True, False):
            g = torch.cuda.MemoryPlannedGraph()
            with g.plan_memory():
                if keep:
                    out = fn()
                else:
                    fn()
            with g.capture():
                out = fn()
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(list(out), ref)
            self._check_plan(g, out)
            p = g._placer
            plans.append(
                (
                    list(p.offsets),
                    self._arena(g),
                    [(a.free_time, a.free_nodes) for a in p.allocations],
                )
            )
            del out, p
            g.release()
        self.assertEqual(plans[0], plans[1])
        # only t's free is kept: every other allocation is freed after w's
        self.assertEqual([f is None for f, _ in plans[0][2]], [False] + [True] * 5)

    def test_cross_stream_sharing(self):
        x = torch.ones(1 << 20, device="cuda")
        side = self._stream()

        def after_join():
            cur = torch.cuda.current_stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                t = x * 2
                u = t + 1
            cur.wait_stream(side)
            del t  # freed after the join: v may reuse it
            v = u * 3
            return u, v

        def before_join():
            cur = torch.cuda.current_stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                t = x * 2
                u = t + 1
            del t
            v = x * 3  # allocated before cur waits on side: may race with t
            cur.wait_stream(side)
            return u, v

        def record_stream(extra=None):
            cur = torch.cuda.current_stream()
            t = x * 2
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                u = t + 1
            t.record_stream(side)
            if extra is not None:
                t.record_stream(extra)
            del t  # still in use on side
            v = x * 3
            cur.wait_stream(side)
            return u, v

        def record_uncaptured():
            # also recorded on a stream that is not captured: its work is not
            # in the graph, and side's use still blocks the reuse
            return record_stream(torch.cuda.default_stream())

        for fn, buffers in (
            (after_join, 2),
            (before_join, 3),
            (record_stream, 3),
            (record_uncaptured, 3),
        ):
            self._warmup(fn)
            ref = [t.clone() for t in fn()]
            step, outs = self._capture(fn)
            step.replay()
            torch.cuda.synchronize()
            self.assertEqual(list(outs), ref)
            self.assertEqual(self._arena(step), buffers * x.nbytes, fn.__name__)

    def test_recapture_and_arena_release(self):
        x = torch.ones(1 << 20, device="cuda")

        def fn():
            return (x * 2 + 1) * 3

        self._warmup(fn)
        step, out = self._capture(fn)
        step.replay()
        placer = step._placer
        self.assertIsNotNone(placer._arena)
        # capturing again re-plans; the old arena lives while out does
        step.release()
        out2 = self._capture(fn, step)[1]
        step.replay()
        self.assertIsNot(step._placer, placer)
        self.assertIsNotNone(placer._arena)
        torch.cuda.synchronize()
        self.assertEqual(out2, fn())
        self.assertEqual(out, fn())
        del out
        self.assertIsNone(placer._arena)
        # release() destroys the graph; the arena goes with its last tensor
        placer = step._placer
        step.release()
        self.assertIsNone(step._graph)
        self.assertIsNotNone(placer._arena)
        del out2
        self.assertIsNone(placer._arena)
        out3 = self._capture(fn, step)[1]
        step.replay()
        torch.cuda.synchronize()
        self.assertEqual(out3, fn())
        # a tensor kept across a re-capture keeps its arena alive
        placer = step._placer
        del step
        self.assertIsNotNone(placer._arena)
        del out3
        self.assertIsNone(placer._arena)

    def test_nondeterministic_capture_raises(self):
        x = torch.ones(1 << 20, device="cuda")
        sizes = iter([1024, 2048])

        def different_size():
            return torch.empty(next(sizes), device="cuda").fill_(1)

        with self.assertRaisesRegex(RuntimeError, "different allocation"):
            self._capture(different_size)
        keep = []
        calls = [0]

        def later_free():
            t = x * 2
            u = t + 1
            if calls[0] == 1:
                keep.append(t)  # alive longer in the second capture
            calls[0] += 1
            del t
            return u * 3  # may reuse t's memory

        with self.assertRaisesRegex(
            RuntimeError, "freed before allocation 2 when recorded"
        ):
            self._capture(later_free)
        keep.clear()

    def test_exception_in_fn(self):
        # an exception in fn, in capture 1 and in capture 2: no graph, the
        # reservation and the arena are released, and a later capture works
        import torch.cuda._memory_planning as mp

        x = torch.ones(1 << 20, device="cuda")
        calls, fail = [0], [None]

        def fn():
            y = x * 2
            calls[0] += 1
            if calls[0] == fail[0]:
                raise ValueError("boom")
            return y + 1

        self._warmup(fn)
        made = []

        class Recorder(mp._Recorder):
            def __init__(self, *args):
                super().__init__(*args)
                made.append(self)

        class Placer(mp._Placer):
            def __init__(self, *args):
                super().__init__(*args)
                made.append(self)

        with (
            patch.object(mp, "_Recorder", Recorder),
            patch.object(mp, "_Placer", Placer),
        ):
            for capture in (1, 2):
                step = torch.cuda.MemoryPlannedGraph()
                fail[0] = calls[0] + capture
                with self.assertRaisesRegex(ValueError, "boom"):
                    self._capture(fn, step)
                self.assertIsNone(step._graph)
                self.assertIsNone(step._placer)
                self.assertIsNone(step._planned)
                out = self._capture(fn, step)[1]
                step.replay()
                torch.cuda.synchronize()
                self.assertEqual(out, fn())
                del out, step
        self.assertEqual(len(made), 7)  # 4 recorders, 3 placers
        for r in made:
            if isinstance(r, mp._Recorder):
                self.assertEqual(r._reserved, [])
            else:
                self.assertIsNone(r._arena)

    def test_release_ordered_after_replays(self):
        # a graph replayed on another stream than its arena's, then destroyed
        # (release() or garbage collection) while the replay runs: the arena is
        # not handed out again before the replay ends
        x = torch.ones(1 << 22, device="cuda")

        def fn():
            torch.cuda._sleep(int(5e8))  # a long replay
            return x * 2

        s1, s2 = self._stream(), self._stream()
        for drop in ("release", "del"):
            with torch.cuda.stream(s1):
                fn()
                torch.cuda.synchronize()
                step = self._capture(fn)[0]  # the arena is allocated on s1
                nbytes = self._arena(step)
            torch.cuda.synchronize()
            with torch.cuda.stream(s2):
                step.replay()
            if drop == "release":
                step.release()
            else:
                del step
            with torch.cuda.stream(s1):
                z = torch.empty(nbytes // 4, device="cuda").fill_(7.0)
            torch.cuda.synchronize()
            self.assertEqual(z.unique().tolist(), [7.0], drop)
            del z

    def test_captures_without_kernels(self):
        for fn in (lambda: None, lambda: torch.empty(1024, device="cuda")):
            step, _ = self._capture(fn)
            step.replay()
            step.replay()
            self.assertEqual(
                len(step._placer.allocations), 1 if fn() is not None else 0
            )

    def test_allocation_streams_checked(self):
        # streams are compared by order of first use: a side stream that
        # differs between the captures (e.g. created inside fn) is the same
        # stream; allocating on another stream than when recorded raises
        x = torch.ones(1 << 16, device="cuda")
        streams, calls = [self._stream(), self._stream()], [0]

        def alternating():
            s = streams[calls[0] % 2]
            calls[0] += 1
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                y = x * 2
            torch.cuda.current_stream().wait_stream(s)
            return y + 1

        def created_inside():
            s = self._stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                y = x * 3
            torch.cuda.current_stream().wait_stream(s)
            return y + 1

        for fn, expected in ((alternating, 3), (created_inside, 4)):
            self._warmup(fn)
            g, out = self._capture(fn)
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(out, torch.full_like(x, expected))
            g.release()

        def switching():
            # the second allocation is on the side stream only when recorded
            calls[0] += 1
            y = x * 2
            s = streams[0] if calls[0] == 1 else torch.cuda.current_stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                z = y * 2
            torch.cuda.current_stream().wait_stream(s)
            return z

        calls[0] = -2
        self._warmup(switching)
        calls[0] = 0
        with self.assertRaisesRegex(RuntimeError, "different allocation.*on stream #0"):
            self._capture(switching)

    def test_dependencies_checked(self):
        # a second capture whose stream synchronization differs from the
        # recording's, with the same allocations and numbers of nodes and edges
        # (the plan reuses a's memory for b, which is safe only with the
        # recorded join): raises
        N = 1 << 20
        x = torch.full((N,), 1.0, device="cuda")
        s = self._stream()
        calls = [0]

        def fn():
            calls[0] += 1
            placed = calls[0] % 2 == 0
            m = torch.cuda.current_stream()
            out = torch.empty(N, device="cuda")
            a = x * 2
            s.wait_stream(m)
            with torch.cuda.stream(s):
                out.copy_(a)
            a.record_stream(s)
            out.record_stream(s)
            if not placed:
                m.wait_stream(s)
            del a
            b = x + 5
            if placed:
                s.wait_stream(m)
            with torch.cuda.stream(s):
                out.add_(0)
            m.wait_stream(s)
            return out, b

        calls[0] = 1  # (the warm-up runs the recording's variant)
        self._warmup(fn)
        calls[0] = 0
        with self.assertRaisesRegex(RuntimeError, "dependencies differ"):
            self._capture(fn)

    def test_recording_tensor_kept_raises(self):
        # fn stores the tensors it creates in Python state (here a list): the
        # first capture's tensor, in scratch memory, is still referenced after
        # the second; raises at capture
        x = torch.ones(1 << 20, device="cuda")
        history = []

        def fn():
            y = x * 2
            history.append(y)
            return y

        self._warmup(fn)
        history.clear()
        step = torch.cuda.MemoryPlannedGraph()
        with self.assertRaisesRegex(RuntimeError, "still referenced after the capture"):
            self._capture(fn, step)
        self.assertIsNone(step._graph)
        history.clear()

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_other_device_streams(self):
        # a replay under another current device records the graph's device's
        # stream on the arena; record_stream on a placed tensor after the
        # capture (here with another device's stream) is ignored
        x = torch.ones(1 << 20, device="cuda:0")
        g, out = self._capture(lambda: x * 2)
        g.replay()
        with torch.cuda.device(1):
            g.replay()
        self.assertEqual(g._replay_stream.device, torch.device("cuda", 0))
        s1 = torch.cuda.Stream(device=1)
        y = torch.empty(1 << 20, device="cuda:1")
        s1.wait_stream(torch.cuda.current_stream(0))
        with torch.cuda.stream(s1):
            y.copy_(out, non_blocking=True)
        out.record_stream(s1)
        del out, g
        gc.collect()
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        self.assertEqual(y.cpu(), (x * 2).cpu())

    def test_capture_error_mode_thread_local(self):
        # capture_error_mode reaches both captures
        x = torch.randn(1 << 16, device="cuda")

        def fn():
            return (x * 0.5 + 1) * 2

        self._warmup(fn)
        g, out = self._capture(fn, capture_error_mode="thread_local")
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out, fn(), atol=0, rtol=0)

    def test_recording_reservation_rounded_to_granularity(self):
        # an allocation beyond the current reservation, larger than twice it and
        # not a multiple of the VA granularity (2 MiB): the new reservation is
        # rounded up to the granularity (cuMemAddressReserve rejects it if not)
        import torch.cuda._memory_planning as mp

        x = torch.ones(1024, device="cuda")
        n = (4 << 20) + 4096

        def fn():
            z = x * 2
            y = torch.empty(n, dtype=torch.uint8, device="cuda")
            y.fill_(1)
            return z.sum(), y.sum()

        self._warmup(fn)
        with patch.object(mp._Recorder, "_CHUNK", 2 << 20):
            step, out = self._capture(fn)
        step.replay()
        self.assertEqual(out, fn(), atol=0, rtol=0)
        self.assertEqual(out[1].item(), n)

    def test_random_numbers_match_eager(self):
        # each replay draws new random numbers, the same as eager from the same
        # seed (the two captures leave the generator as one capture does)
        x = torch.ones(1 << 16, device="cuda")

        def fn():
            return torch.nn.functional.dropout(x, p=0.5) * 2

        self._warmup(fn)
        torch.cuda.manual_seed(1)
        ref = [fn().clone() for _ in range(3)]
        torch.cuda.manual_seed(1)
        step, out = self._capture(fn)
        got = []
        for _ in range(3):
            step.replay()
            got.append(out.clone())
        self.assertEqual(got, ref, atol=0, rtol=0)
        self.assertNotEqual(got[0], got[1])

    @unittest.skipIf(not has_triton(), "test needs triton")
    def test_triton_kernel(self):
        # Triton's launcher checks that every pointer argument is mapped
        # (cuPointerGetAttribute): the recording's addresses are, to scratch
        # memory
        from torch.testing._internal.triton_utils import add_kernel

        x = torch.randn(4096, device="cuda")

        def fn():
            t = x * 2  # allocated by the capture
            y = torch.empty_like(t)
            add_kernel[(4,)](t, t, y, t.numel(), BLOCK_SIZE=1024)
            return y

        self._warmup(fn)
        step, out = self._capture(fn)
        for _ in range(2):
            x.copy_(torch.randn_like(x))
            step.replay()
            self.assertEqual(out, x * 4, atol=0, rtol=0)

    def test_programmatic_dependency_does_not_order(self):
        # A kernel that depends on another programmatically (PDL) may finish
        # before it: memory the first one uses is not reused after the second.
        x = torch.ones(1 << 20, device="cuda")

        def step(pdl):
            a = x * 2
            if pdl:
                TestMemoryPlanningUtils._set_programmatic(
                    torch.cuda.current_stream().cuda_stream
                )
            x.mul_(1)  # depends on `a`'s kernel programmatically if pdl
            ptr = a.data_ptr()
            del a
            b = x + 1
            return ptr, b

        for pdl in (False, True):
            g = torch.cuda.MemoryPlannedGraph()
            with g.plan_memory():
                step(pdl)
            with g.capture():
                ptr, b = step(pdl)
            if pdl:
                self.assertGreaterEqual(abs(b.data_ptr() - ptr), b.nbytes)
            else:
                self.assertEqual(b.data_ptr(), ptr)  # shared
            del b
            g.release()


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@unittest.skipIf(not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs")
@unittest.skipIf(TEST_WITH_ROCM, "not supported on ROCm")
class TestMemoryPlanningUtils(TestCase):
    # the CUDA driver and graph helpers of torch.cuda._memory_planning

    @staticmethod
    def _tensor(ptr, nbytes):
        class Memory:
            __cuda_array_interface__ = {
                "shape": (nbytes // 4,),
                "typestr": "<i4",
                "data": (ptr, False),
                "version": 3,
            }

        return torch.as_tensor(Memory(), device="cuda")

    @staticmethod
    def _set_programmatic(stream):
        # the next work captured on `stream` depends programmatically (PDL) on
        # the stream's current frontier
        from torch.cuda import _memory_planning as M

        drv = torch.cuda._utils._cuda_bindings_driver
        frontier = [drv.CUgraphNode(h) for h in M._stream_capture_info(stream)]
        edge = drv.CUgraphEdgeData()
        edge.type = drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
        edge.from_port = 1  # CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
        update = getattr(
            drv,
            "cuStreamUpdateCaptureDependencies_v2",
            drv.cuStreamUpdateCaptureDependencies,
        )
        flag = drv.CUstreamUpdateCaptureDependencies_flags
        torch.cuda._utils._check_cuda_bindings_driver(
            update(
                stream,
                frontier,
                [edge] * len(frontier),
                len(frontier),
                flag.CU_STREAM_SET_CAPTURE_DEPENDENCIES,
            )
        )

    def test_virtual_memory(self):
        # one chunk of memory mapped at two addresses: what is written through
        # one is read through the other
        from torch.cuda import _memory_planning as M

        device = torch.cuda.current_device()
        n = M._vmm_granularity(device)
        self.assertGreater(n, 0)
        handle = M._vmm_create(n, device)
        base = M._vmm_address_reserve(2 * n)
        for ptr in (base, base + n):
            M._vmm_map(ptr, n, handle)
        M._vmm_set_access(base, 2 * n, device)
        a, b = self._tensor(base, n), self._tensor(base + n, n)
        a.fill_(7)
        self.assertTrue(b.eq(7).all().item())
        del a, b
        torch.cuda.synchronize()
        for ptr in (base, base + n):
            M._vmm_unmap(ptr, n)
        M._vmm_address_free(base, 2 * n)
        M._vmm_release(handle)

    def test_capture_info_and_topology(self):
        # the frontier read during a capture names nodes of the captured graph
        from torch.cuda import _memory_planning as M

        x = torch.ones(16, device="cuda")
        s = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=s):
            y = x + 1
            frontier = M._stream_capture_info(s.cuda_stream)
            y.mul_(2)
        self.assertEqual(M._stream_capture_info(s.cuda_stream), [])
        graph = g.raw_cuda_graph()
        nodes, edges, weak_edges = M._graph_topology(graph)
        self.assertEqual(M._graph_size(graph), (2, 1))
        self.assertEqual(len(frontier), 1)
        (mul,) = set(nodes) - set(frontier)
        self.assertEqual(edges, [(frontier[0], mul)])
        self.assertEqual(weak_edges, [])

    def test_programmatic_edges(self):
        # programmatic (PDL) dependencies are not ordering edges
        from torch.cuda import _memory_planning as M

        x = torch.ones(16, device="cuda")
        s = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=s):
            y = x + 1
            (first,) = M._stream_capture_info(s.cuda_stream)
            self._set_programmatic(s.cuda_stream)
            self.assertEqual(M._stream_capture_info(s.cuda_stream), [first])
            self.assertEqual(
                M._stream_capture_info(s.cuda_stream, ordering_only=True), []
            )
            y.mul_(2)
        graph = g.raw_cuda_graph()
        nodes, edges, weak_edges = M._graph_topology(graph)
        self.assertEqual(M._graph_size(graph), (2, 1))
        (mul,) = set(nodes) - {first}
        self.assertEqual(edges, [])
        self.assertEqual(weak_edges, [(first, mul)])


@unittest.skipIf(not TEST_CUDA, "CUDA not available, skipping tests")
@unittest.skipIf(TEST_WITH_ROCM, "memory planned graphs are not supported on ROCm")
class TestMemoryPlanner(TestCase):
    # The C++ memory planner (torch/csrc/cuda/MemoryPlanner.cpp) on synthetic
    # problems; nothing is captured.

    @staticmethod
    def _problem(allocs, num_nodes=0, edges=()):
        # allocs: (size, alloc_time, free_time or None, alloc_nodes, free_nodes)
        alloc_ptr, alloc_nodes, free_ptr, free_nodes = [0], [], [0], []
        for a in allocs:
            alloc_nodes.extend(a[3])
            alloc_ptr.append(len(alloc_nodes))
            free_nodes.extend(a[4])
            free_ptr.append(len(free_nodes))
        return torch._C._cuda_PlanningProblem(
            [a[0] for a in allocs],
            [a[1] for a in allocs],
            [-1 if a[2] is None else a[2] for a in allocs],
            alloc_ptr,
            alloc_nodes,
            free_ptr,
            free_nodes,
            num_nodes,
            [v for e in edges for v in e],
        )

    @staticmethod
    def _peak_live(allocs):
        # a lower bound on any plan: the most bytes live at once in host order
        # (allocations live at the same host time pairwise conflict)
        events = sorted(
            [(a[1], a[0]) for a in allocs]
            + [(a[2], -a[0]) for a in allocs if a[2] is not None]
        )
        live = peak = 0
        for _, delta in events:
            live += delta
            peak = max(peak, live)
        return peak

    def test_conflict_rule(self):
        # Allocation 1 may reuse the memory of allocation 0 only if 0 was freed
        # before 1 was allocated (host order) and every node of 0's free
        # frontier is an ancestor of, or equal to, a node of 1's allocation
        # frontier. Graph: 0 -> 1 -> 2 on one stream; 3 on a side stream that
        # is not joined back.
        cases = [
            # (free_time of 0, free frontier of 0, allocation frontier of 1, conflict)
            (1, [1], [2], False),  # ancestor
            (1, [1], [1], False),  # equal
            (1, [2], [1], True),  # work that uses 0 may still be running
            (1, [3], [2], True),  # used on a side stream that is not joined
            (1, [1, 3], [2], True),  # every node of the free frontier counts
            (1, [1, 3], [2, 3], False),
            (1, [], [2], False),  # freed with no nodes (stream not captured)
            (3, [1], [2], True),  # freed after 1 was allocated
            (None, [], [2], True),  # live at the end
        ]
        for free_time, free_nodes, alloc_nodes, conflict in cases:
            msg = (free_time, free_nodes, alloc_nodes)
            p = self._problem(
                [
                    (1024, 0, free_time, [0], free_nodes),
                    (1024, 2, None, alloc_nodes, []),
                ],
                num_nodes=4,
                edges=[(0, 1), (1, 2)],
            )
            _, arena, offsets = p.plan()
            self.assertEqual(arena, 2048 if conflict else 1024, msg)
            self.assertEqual(p.validate(offsets), arena)
            if conflict:
                with self.assertRaisesRegex(RuntimeError, "may be in use at the same"):
                    p.validate([0, 0])
            else:
                self.assertEqual(p.validate([0, 0]), 1024)

    def test_plan(self):
        # three allocations live together: the plan aligns each offset to 256
        # bytes
        allocs = [
            (256, 0, None, [], []),
            (512, 1, None, [], []),
            (1000, 2, None, [], []),
        ]
        p = self._problem(allocs)
        self.assertEqual(self._peak_live(allocs), 1768)
        _, arena, offsets = p.plan()
        self.assertEqual(arena, 1792)
        self.assertEqual(p.validate(offsets), arena)
        # neither strategy is best on every problem: here (host order only)
        # placing the largest allocation first ("size") fragments the arena
        # (2304 bytes), while placing by breadth reaches the lower bound
        allocs = [
            (768, 0, 6, [], []),
            (1024, 1, 2, [], []),
            (768, 3, 5, [], []),
            (512, 4, 7, [], []),
        ]
        p = self._problem(allocs)
        strategy, arena, offsets = p.plan()
        self.assertEqual((strategy, arena), ("breadth", 2048))
        self.assertEqual(self._peak_live(allocs), 2048)
        self.assertEqual(p.validate(offsets), arena)
        # no allocations
        p = self._problem([])
        self.assertEqual(p.plan(), ("size", 0, []))

    def test_strategies(self):
        names = torch._C._cuda_PlanningProblem.strategies()
        self.assertEqual(
            names, ["size", "size/best", "size_wdegree", "breadth", "breadth/best"]
        )
        p = self._problem([(256, 0, None, [], [])])
        with self.assertRaisesRegex(ValueError, "unknown memory planning order"):
            p.plan("nope/best")
        with self.assertRaisesRegex(ValueError, "unknown memory planning strategy"):
            p.plan("size/worst")
        # every strategy is valid and at least the peak live bytes; the default
        # plan is the first of the smallest
        allocs = [
            (768, 0, 6, [], []),
            (1024, 1, 2, [], []),
            (768, 3, 5, [], []),
            (512, 4, 7, [], []),
        ]
        p = self._problem(allocs)
        arenas = {}
        for name in names:
            got, arena, offsets = p.plan(name)
            self.assertEqual(got, name)
            self.assertEqual(p.validate(offsets), arena, name)
            self.assertGreaterEqual(arena, self._peak_live(allocs), name)
            arenas[name] = arena
        self.assertEqual(arenas["size"], 2304)
        self.assertEqual(arenas["breadth/best"], 2048)
        best = min(arenas.values())
        self.assertEqual(
            p.plan()[:2], (next(n for n in names if arenas[n] == best), best)
        )

    def test_invalid_problems(self):
        def check(msg, allocs, num_nodes=0, edges=()):
            with self.assertRaisesRegex(RuntimeError, msg):
                self._problem(allocs, num_nodes, edges)

        check("sizes must be positive", [(0, 0, None, [], [])])
        check("allocation order", [(256, 1, None, [], []), (256, 1, None, [], [])])
        check("freed after it is allocated", [(256, 1, 1, [], [])])
        check("frontier node out of range", [(256, 0, None, [2], [])], num_nodes=2)
        check("edge out of range", [], num_nodes=2, edges=[(0, 2)])
        check("cycle", [(256, 0, 1, [], [0])], num_nodes=2, edges=[(0, 1), (1, 0)])

    def test_planner_on_random_problems(self):
        # the C++ planner on synthetic problems: the conflict rule (each pair
        # on its own, through validate) against a direct implementation, the
        # plan valid and no smaller than the peak
        # live bytes, and invalid plans rejected

        def problem(seed, steps=80, nodes=40):
            rng = random.Random(seed)
            edges = [
                (a, b)
                for b in range(nodes)
                for a in rng.sample(range(b), min(b, 2))
                if rng.random() < 0.7
            ]
            # [size, alloc_time, free_time, alloc_nodes, free_nodes]
            allocs, live = [], []
            for t in range(steps):
                if live and rng.random() < 0.45:
                    a = live.pop(rng.randrange(len(live)))
                    a[2] = t
                    a[4] = rng.sample(range(nodes), rng.randint(0, 2))
                else:
                    a = [
                        rng.choice([256, 1000, 4096, 1 << 16, 3 << 18]),
                        t,
                        None,
                        rng.sample(range(nodes), rng.randint(0, 2)),
                        [],
                    ]
                    allocs.append(a)
                    live.append(a)
            return allocs, nodes, edges

        def reference_conflict(allocs, ancestors, i, j):  # i < j
            a, b = allocs[i], allocs[j]
            if a[2] is None or a[2] > b[1]:
                return True
            closure = set().union(*(ancestors[v] for v in b[3]))
            return any(v not in closure for v in a[4])

        for seed in range(4):
            allocs, nodes, edges = problem(seed)
            parents = [[] for _ in range(nodes)]
            for a, b in edges:
                parents[b].append(a)
            ancestors = []
            for v in range(nodes):  # edges go from lower to higher indices
                ancestors.append({v}.union(*(ancestors[p] for p in parents[v])))
            n = len(allocs)
            conflicts = []
            for i in range(n):
                for j in range(i + 1, n):
                    pair = self._problem([allocs[i], allocs[j]], nodes, edges)
                    if reference_conflict(allocs, ancestors, i, j):
                        conflicts.append((i, j))
                        with self.assertRaisesRegex(
                            RuntimeError, "may be in use at the same", msg=(seed, i, j)
                        ):
                            pair.validate([0, 0])
                    else:
                        pair.validate([0, 0])
            p = self._problem(allocs, nodes, edges)
            arenas = []
            for name in torch._C._cuda_PlanningProblem.strategies():
                _, arena, offsets = p.plan(name)
                self.assertEqual(p.validate(offsets), arena, name)
                self.assertGreaterEqual(arena, self._peak_live(allocs), name)
                arenas.append(arena)
            _, arena, offsets = p.plan()
            self.assertEqual(arena, min(arenas))
            # an overlapping conflicting pair, a misaligned offset and a plan
            # of the wrong length are rejected
            i, j = conflicts[0]
            bad = list(offsets)
            bad[j] = bad[i]
            with self.assertRaisesRegex(
                RuntimeError, "invalid memory plan: allocations"
            ):
                p.validate(bad)
            with self.assertRaisesRegex(RuntimeError, "not a multiple of 256"):
                p.validate([o + 1 for o in offsets])
            with self.assertRaisesRegex(RuntimeError, "offsets for"):
                p.validate(offsets[1:])


instantiate_parametrized_tests(TestCuda)
instantiate_parametrized_tests(TestCudaAllocator)
instantiate_parametrized_tests(TestMemPool)
instantiate_parametrized_tests(TestCompileKernel)
instantiate_parametrized_tests(TestCachingHostAllocatorCudaGraph)
instantiate_parametrized_tests(TestHostMemPool)
instantiate_parametrized_tests(TestCachingHostAllocatorConfig)
instantiate_parametrized_tests(TestGDS)
instantiate_device_type_tests(TestCudaOptims, globals())
instantiate_device_type_tests(TestCudaDeviceParametrized, globals())
instantiate_device_type_tests(TestCudaGreenContexts, globals(), except_for="cpu")


# Tests for fp32_precision flag propagation that don't require an actual CUDA
# device — they only exercise C++ context state management.
class TestFP32PrecisionFlags(TestCase):
    @recover_orig_fp32_precision
    @serialTest()
    def test_generic_fp32_precision_propagates_to_cudnn_conv_rnn(self):
        # Regression test: setting torch.backends.fp32_precision = "ieee"
        # must propagate to cudnn.conv and cudnn.rnn.
        self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "tf32")
        self.assertEqual(torch.backends.cudnn.rnn.fp32_precision, "tf32")
        with torch.backends.flags(fp32_precision="ieee"):
            self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "ieee")
            self.assertEqual(torch.backends.cudnn.rnn.fp32_precision, "ieee")
            self.assertEqual(torch.backends.cudnn.fp32_precision, "ieee")
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "ieee")

    # The initial state: every setting inherits from its parent.
    _INHERITING_FP32_PRECISION = {
        "generic.all": "none",
        "cuda.all": "none",
        "cuda.conv": "default",
        "cuda.rnn": "default",
        "cuda.matmul": "none",
        "mkldnn.all": "none",
        "mkldnn.conv": "none",
        "mkldnn.rnn": "none",
        "mkldnn.matmul": "none",
        "float32_matmul_precision": "highest",
        "cudnn_allow_tf32": True,
    }

    def _assert_all_inherit_generic(self):
        with torch.backends.flags(fp32_precision="ieee"):
            for module in (
                torch.backends.cudnn,
                torch.backends.cudnn.conv,
                torch.backends.cudnn.rnn,
                torch.backends.cuda.matmul,
                torch.backends.mkldnn.conv,
                torch.backends.mkldnn.rnn,
                torch.backends.mkldnn.matmul,
            ):
                self.assertEqual(module.fp32_precision, "ieee", msg=module)

    @recover_orig_fp32_precision
    @serialTest()
    def test_fp32_precision_restore_keeps_inheritance(self):
        # Code that saves and restores the precision settings must put back
        # what was stored, not the resolved values; writing those back pins
        # settings that were inheriting, which then ignore their parent.
        # torch.export loads _trace lazily, so import it for a standalone run.
        from torch.export._trace import _ignore_backend_decomps

        def export_linear():
            torch.export.export(nn.Linear(2, 2), (torch.randn(1, 2),))
            return contextlib.nullcontext()

        restorers = {
            "cudnn.flags": torch.backends.cudnn.flags,
            "cudnn.flags(allow_tf32=False)": lambda: torch.backends.cudnn.flags(
                allow_tf32=False
            ),
            "mkldnn.flags": torch.backends.mkldnn.flags,
            "tf32_off": tf32_off,
            "tf32_on": lambda: tf32_on(self),
            "tf32_enabled": tf32_enabled,
            "_ignore_backend_decomps": _ignore_backend_decomps,
            "torch.export.export": export_linear,
        }
        for name, make_ctx in restorers.items():
            with self.subTest(name):
                _restore_fp32_precision(self._INHERITING_FP32_PRECISION)
                with make_ctx():
                    pass
                self.assertEqual(
                    _snapshot_fp32_precision(), self._INHERITING_FP32_PRECISION
                )
                self._assert_all_inherit_generic()

    @recover_orig_fp32_precision
    @serialTest()
    def test_fp32_precision_restore_after_dynamo_compile(self):
        # Dynamo restores cuda.matmul after tracing a frame.
        _restore_fp32_precision(self._INHERITING_FP32_PRECISION)
        with torch.backends.flags(fp32_precision="ieee"):
            torch.compile(lambda x: x + 1, backend="eager")(torch.ones(1))
        self.assertEqual(_snapshot_fp32_precision(), self._INHERITING_FP32_PRECISION)
        self._assert_all_inherit_generic()

    @recover_orig_fp32_precision
    @serialTest()
    def test_fp32_precision_flags_still_pin_cudnn_tf32(self):
        _restore_fp32_precision(self._INHERITING_FP32_PRECISION)
        with torch.backends.cudnn.flags(), torch.backends.flags(fp32_precision="ieee"):
            self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "tf32")
            self.assertEqual(torch.backends.cudnn.rnn.fp32_precision, "tf32")

    def test_fp32_precision_default_is_not_public(self):
        for module in (
            torch.backends,
            torch.backends.cudnn,
            torch.backends.cudnn.conv,
            torch.backends.cudnn.rnn,
            torch.backends.cuda.matmul,
        ):
            # common_utils freezes the torch.backends and cudnn setters.
            with (
                patch.object(torch.backends.m, "flags_frozen", return_value=False),
                self.assertRaisesRegex(RuntimeError, "Unknown precision: default"),
            ):
                module.fp32_precision = "default"


class TestMemoryViz(TestCase):
    def test_format_flamegraph_download_moves_temp_file(self):
        # Regression test: format_flamegraph downloads flamegraph.pl into a temp
        # file and moves it into place. Previously the temp file was created by a
        # delete=True NamedTemporaryFile, so after os.rename moved it away the
        # context manager raised FileNotFoundError on exit (a CI flake, since the
        # download only happens when the cached script is absent).
        from torch.cuda import _memory_viz

        def fake_urlretrieve(url, filename):
            with open(filename, "wb") as f:
                f.write(b"#!/usr/bin/perl\n")
            return filename, None

        @contextlib.contextmanager
        def fake_popen(*args, **kwargs):
            proc = unittest.mock.MagicMock()
            proc.stdout.read.return_value = "FLAMEGRAPH_OUTPUT"
            proc.wait.return_value = 0
            yield proc

        with tempfile.TemporaryDirectory() as cache_dir:
            script = os.path.join(cache_dir, "flamegraph.pl")
            with (
                patch("urllib.request.urlretrieve", fake_urlretrieve),
                patch.object(_memory_viz.subprocess, "Popen", fake_popen),
            ):
                result = _memory_viz.format_flamegraph("stack 1\n", script)
            self.assertEqual(result, "FLAMEGRAPH_OUTPUT")
            self.assertTrue(os.path.exists(script))


if __name__ == "__main__":
    run_tests()
