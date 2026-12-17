# Owner(s): ["oncall: distributed"]

import copy
import gzip
import json
import logging
import os
import pickle
import random
import re
import signal
import sys
import tempfile
import threading
import time
import unittest
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta
from enum import auto, Enum
from itertools import chain, product
from unittest import mock, SkipTest

import torch
import torch.distributed as c10d
import torch.distributed._functional_collectives as _functional_collectives
from torch.distributed.distributed_c10d import (
    SHRINK_ABORT as NCCL_SHRINK_ABORT,
    SHRINK_DEFAULT as NCCL_SHRINK_DEFAULT,
)


if not c10d.is_available() or not (
    c10d.is_nccl_available() or c10d.is_xccl_available()
):
    print("c10d NCCL/XCCL not available, skipping tests", file=sys.stderr)
    sys.exit(0)

# On CUDA most tests target the legacy backend (fbcode-only); XPU uses xccl.
_acc = torch.accelerator.current_accelerator(True)
_NCCL_LEGACY_MISSING = (
    _acc is None or _acc.type == "cuda"
) and not c10d.distributed_c10d._NCCL_LEGACY_AVAILABLE


import test_c10d_common
from test_c10d_common import (
    ConvNet,
    DoubleGpuNet,
    FFTModel,
    gpus_for_rank,
    ModuleForDdpCommHook,
)

import torch.distributed as dist
import torch.distributed.algorithms.ddp_comm_hooks.default_hooks as default
import torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook as powerSGD
import torch.nn.functional as F
import torch.testing._internal.common_utils as common
from torch import nn
from torch._C._distributed_c10d import ErrorType, OpType, WorkResult
from torch.nn.parallel import DistributedDataParallel
from torch.profiler import (
    CuspyConfig,
    profile,
    ProfilerActivity,
    ProfilerActivityConfig,
)
from torch.testing._internal.common_cuda import (
    _get_torch_rocm_version,
    TEST_CUDA_GRAPH_TOOLS_ID,
    TEST_CUPTI_V13_5,
    TEST_MULTIGPU,
)
from torch.testing._internal.common_distributed import (
    at_least_x_gpu_in_world,
    core_dumps_disabled,
    get_required_world_size,
    get_timeout,
    MultiProcContinuousTest,
    MultiProcessTestCase,
    PLATFORM_SUPPORTS_SYMM_MEM,
    requires_accelerator_dist_backend,
    requires_multicast_support,
    requires_nccl,
    requires_nccl_shrink,
    requires_nccl_version,
    requires_single_node,
    requires_world_size,
    skip_if_lt_x_gpu,
    skip_if_lt_x_gpu_in_world,
    skip_if_rocm_ver_atleast_multiprocess,
    sm_is_or_higher_than,
    TEST_SKIPS,
    with_dist_debug_levels,
    with_nccl_blocking_wait,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_LINUX,
    IS_SANDCASTLE,
    isRocmArchAnyOf,
    MI200_ARCH,
    MI350_ARCH,
    parametrize,
    retry_on_connect_failures,
    run_tests,
    skip_but_pass_in_sandcastle,
    skip_but_pass_in_sandcastle_if,
    skipIfRocm,
    skipIfRocmArch,
    skipIfXpu,
    subtest,
    TemporaryFileName,
    TEST_ACCELERATOR,
    TEST_CUDA,
    TEST_WITH_DEV_DBG_ASAN,
    TEST_WITH_ROCM,
    TEST_XPU,
    TestCase,
    xfailIf,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip ASAN as torch + multiprocessing spawn have known issues", file=sys.stderr
    )
    sys.exit(0)

BFLOAT16_AVAILABLE = (
    torch.cuda.is_available()
    and (torch.version.cuda is not None or torch.version.hip is not None)
) or torch.xpu.is_available()
NCCL_BACKEND = "nccl-legacy"

device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)
device_module = torch.get_device_module(device_type)
if device_type != "cuda":
    NCCL_BACKEND = dist.get_default_backend_for_device(device_type)
BACKEND_ENV_PREFIX = ""
FR_ENV_PREFIX = ""
EVENT_CACHE_ENV = ""
if device_type == "cuda":
    BACKEND_ENV_PREFIX = "TORCH_NCCL"
    FR_ENV_PREFIX = "TORCH_NCCL"
    EVENT_CACHE_ENV = "TORCH_NCCL_CUDA_EVENT_CACHE"
elif device_type == "xpu":
    BACKEND_ENV_PREFIX = "TORCH_XCCL"
    FR_ENV_PREFIX = "TORCH_FR"
    EVENT_CACHE_ENV = "TORCH_XCCL_XPU_EVENT_CACHE"


def _pg_options():
    # is_high_priority_stream and _timeout. Only the NCCL one has .config.
    if device_type != "xpu":
        return c10d.ProcessGroupNCCL.Options()
    # TORCH_DIST_USE_XCCL2=1 routes the "xccl" backend to ProcessGroupXCCL2.
    use_xccl2 = os.environ.get("TORCH_DIST_USE_XCCL2") == "1"
    pg_cls = c10d.ProcessGroupXCCL2 if use_xccl2 else c10d.ProcessGroupXCCL
    return pg_cls.Options()


COLL_PREFIX = "xccl" if device_type == "xpu" else "nccl"
_PROFILER_ACTIVITY = {
    "cuda": torch.profiler.ProfilerActivity.CUDA,
    "xpu": torch.profiler.ProfilerActivity.XPU,
}


def _is_ncclx():
    return device_type == "cuda" and torch.cuda.nccl.version()[-1] == "x"


def _comm_lib_version():
    if device_type == "xpu":
        return torch._C._distributed_c10d.get_xccl_version()
    return ".".join(str(v) for v in torch.cuda.nccl.version())


def _dump_fr_trace(*args, **kwargs):
    _c = torch._C._distributed_c10d
    fn = _c._dump_xccl_trace if device_type == "xpu" else _c._dump_nccl_trace
    return fn(*args, **kwargs)


def _dump_fr_trace_json(*args, **kwargs):
    _c = torch._C._distributed_c10d
    fn = _c._dump_xccl_trace_json if device_type == "xpu" else _c._dump_nccl_trace_json
    return fn(*args, **kwargs)


def _reset_fr_recording():
    _c = torch._C._distributed_c10d
    fn = (
        _c._reset_fr_recording_xccl
        if device_type == "xpu"
        else _c._reset_fr_recording_nccl
    )
    fn()


_start_time = time.time()
_logger = logging.getLogger(__name__)


def _ts():
    return time.time() - _start_time


def configure(level=logging.INFO, force=False):
    try:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(name)s %(levelname)s: %(message)s",
            force=force,
        )
    except TypeError:
        logging.basicConfig(
            level=level, format="%(asctime)s %(name)s %(levelname)s: %(message)s"
        )


def log_test_info(rank, message):
    _logger.info("[%7.3fs][Rank %s] %s", _ts(), rank, message)


def log_test_success(rank, message):
    _logger.info("[%7.3fs][Rank %s] ✅ %s", _ts(), rank, message)


def log_test_validation(rank, message):
    _logger.info("[%7.3fs][Rank %s] ✓ %s", _ts(), rank, message)


def log_test_warning(rank, message):
    _logger.warning("[%7.3fs][Rank %s] ⚠️ %s", _ts(), rank, message)


def log_test_error(rank, message):
    _logger.error("[%7.3fs][Rank %s] ✗ %s", _ts(), rank, message)


_log_configure = configure


_log_configure(level=logging.INFO, force=True)


class RendezvousEnvTest(TestCase):
    hw_classification = HardwareClassification.CUDA

    @retry_on_connect_failures
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_ACCELERATOR, "No accelerator available, skipping test"
    )
    def test_common_errors(self):
        # retry_on_connect_failures re-runs this whole body on a RuntimeError,
        # so the default process group must not survive a failed attempt.
        try:
            vars = {
                "WORLD_SIZE": "1",
                "RANK": "0",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(common.find_free_port()),
            }

            class Env:
                def __init__(self, vars):
                    self.env_patcher = mock.patch.dict(os.environ, vars, clear=True)

                def __enter__(self):
                    self.env_patcher.start()

                def __exit__(self, type, value, traceback):
                    self.env_patcher.stop()

            def without(d, key):
                d = d.copy()
                d.pop(key)
                return d

            def withouts(d, keys):
                d = d.copy()
                for key in keys:
                    d.pop(key)
                return d

            with Env(without(vars, "WORLD_SIZE")):
                self.assertEqual(None, os.environ.get("WORLD_SIZE"))
                with self.assertRaisesRegex(ValueError, "WORLD_SIZE expected"):
                    gen = c10d.rendezvous("env://")
                    next(gen)
                c10d.init_process_group(backend=NCCL_BACKEND, world_size=1)
                self.assertEqual(c10d.get_rank(), 0)
                self.assertEqual(c10d.get_world_size(), 1)
                c10d.destroy_process_group()

            with Env(without(vars, "RANK")):
                self.assertEqual(None, os.environ.get("RANK"))
                with self.assertRaisesRegex(ValueError, "RANK expected"):
                    gen = c10d.rendezvous("env://")
                    next(gen)
                c10d.init_process_group(backend=NCCL_BACKEND, rank=0)
                self.assertEqual(c10d.get_rank(), 0)
                self.assertEqual(c10d.get_world_size(), 1)
                c10d.destroy_process_group()

            with Env(withouts(vars, ["RANK", "WORLD_SIZE"])):
                self.assertEqual(None, os.environ.get("RANK"))
                self.assertEqual(None, os.environ.get("WORLD_SIZE"))
                c10d.init_process_group(backend=NCCL_BACKEND, rank=0, world_size=1)
                self.assertEqual(c10d.get_rank(), 0)
                self.assertEqual(c10d.get_world_size(), 1)
                c10d.destroy_process_group()

            with Env(vars):
                c10d.init_process_group(backend=NCCL_BACKEND)
                self.assertEqual(c10d.get_rank(), 0)
                self.assertEqual(c10d.get_world_size(), 1)
                c10d.destroy_process_group()

            with Env(without(vars, "MASTER_ADDR")):
                self.assertEqual(None, os.environ.get("MASTER_ADDR"))
                with self.assertRaisesRegex(ValueError, "MASTER_ADDR expected"):
                    gen = c10d.rendezvous("env://")
                    next(gen)

            with Env(without(vars, "MASTER_PORT")):
                self.assertEqual(None, os.environ.get("MASTER_PORT"))
                with self.assertRaisesRegex(ValueError, "MASTER_PORT expected"):
                    gen = c10d.rendezvous("env://")
                    next(gen)

            with Env(without(vars, "WORLD_SIZE")):
                self.assertEqual(None, os.environ.get("WORLD_SIZE"))
                gen = c10d.rendezvous(f"env://?world_size={1}")
                _, _, size = next(gen)
                self.assertEqual(size, 1)

            with Env(without(vars, "RANK")):
                self.assertEqual(None, os.environ.get("RANK"))
                gen = c10d.rendezvous(f"env://?rank={0}")
                _, rank, _ = next(gen)
                self.assertEqual(rank, 0)

            with Env(withouts(vars, ["RANK", "WORLD_SIZE"])):
                self.assertEqual(None, os.environ.get("RANK"))
                self.assertEqual(None, os.environ.get("WORLD_SIZE"))
                gen = c10d.rendezvous(f"env://?rank={0}&world_size={1}")
                _, rank, size = next(gen)
                self.assertEqual(rank, 0)
                self.assertEqual(size, 1)
        finally:
            if c10d.is_initialized():
                c10d.destroy_process_group()


class TimeoutTest(test_c10d_common.AbstractTimeoutTest, TestCase):
    hw_classification = HardwareClassification.CUDA

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @retry_on_connect_failures
    @skip_but_pass_in_sandcastle_if(
        not TEST_ACCELERATOR, "No accelerator available, skipping test"
    )
    def test_default_store_timeout_nccl(self):
        self._test_default_store_timeout(NCCL_BACKEND)


class ProcessGroupNCCLNoGPUTest(TestCase):
    hw_classification = HardwareClassification.CUDA
    MAIN_PROCESS_RANK = 0

    def setUp(self):
        super().setUp()
        self.rank = self.MAIN_PROCESS_RANK
        self.world_size = 1
        with tempfile.NamedTemporaryFile(delete=False) as f:
            self.file = f

    def tearDown(self):
        pass

    @requires_nccl()
    @skip_but_pass_in_sandcastle_if(TEST_CUDA, "GPUs are available, skipping test")
    def test_init_no_gpus(self):
        store = c10d.FileStore(self.file.name, self.world_size)
        with self.assertRaisesRegex(
            ValueError, "ProcessGroupNCCL is only supported with GPUs, no GPUs found!"
        ):
            c10d.ProcessGroupNCCL(store, self.rank, self.world_size)


class ProcessGroupNCCLInitTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def world_size(self):
        dm = torch.get_device_module(device_type)
        return dm.device_count()

    @property
    def device(self):
        return torch.device(device_type, self.local_rank)

    # A helper with the must-needed init args for test infra.
    # kwargs can be filled in by individual init tests.
    def _init_process_group(self, **kwargs):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            rank=self.rank,
            world_size=self.world_size,
            store=store,
            **kwargs,
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    def test_init_wo_backend_str(self):
        self._init_process_group(device_id=self.device)
        x = torch.empty(1, device=self.device)
        c10d.all_reduce(x)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    def test_scalable_init(self):
        os.environ["TORCH_NCCL_RANKS_PER_ROOT"] = "1"
        self._init_process_group(backend=NCCL_BACKEND, device_id=self.device)
        x = torch.empty(1, device=self.device)
        c10d.all_reduce(x)
        os.environ["TORCH_NCCL_RANKS_PER_ROOT"] = "0"


class ProcessGroupNCCLGroupTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    def _create_process_group_nccl(self, store, opts, device_id=None):
        # create nccl processgroup with opts
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            pg_options=opts,
            device_id=device_id,
        )
        pg = c10d.distributed_c10d._get_default_group()
        return pg

    def opts(self, high_priority_stream=False):
        opts = _pg_options()
        opts.is_high_priority_stream = high_priority_stream
        return opts

    def setUp(self):
        super().setUp()

        # These tests are expected to exit with SIGABRT(6): the device-side
        # assert is surfaced as an error by the runtime, the test catches it
        # and exits 6. That holds on ROCm too, as long as the child has core
        # dumps off - see core_dumps_disabled() in test_nan_assert.
        #
        # But if we are in Sandcastle, `skip_but_pass_in_sandcastle` would return 0.
        TEST_NAN_ASSERT_RETURN = (
            0 if (IS_SANDCASTLE and not at_least_x_gpu_in_world(2)) else signal.SIGABRT
        )
        nan_assert_tests = (
            self.test_nan_assert_float16,
            self.test_nan_assert_float32,
            self.test_nan_assert_float64,
            self.test_nan_assert_bfloat16,
            self.test_nan_assert_float8_e4m3fn,
            self.test_nan_assert_float8_e5m2,
        )
        # Hidden (None) without nccl-legacy; see the end of this file.
        self.special_return_code_checks = {
            fn.__wrapped__: TEST_NAN_ASSERT_RETURN
            for fn in nan_assert_tests
            if fn is not None
        }

        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def world_size(self):
        return get_required_world_size(self, 2)

    @property
    def destroy_pg_upon_exit(self) -> bool:
        # This TestCase focuses on creation, destroy and abort of PG's. So it
        # does not need auto-destroy upon exit.
        return False

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @skip_if_lt_x_gpu(1)
    @xfailIf(TEST_XPU)  # XCCL does not raise DistBackendError: #torch-xpu-ops/5385
    def test_nccl_dist_backend_error(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        self._create_process_group_nccl(store, self.opts())

        # Both rank 0 and 1 will use the same CUDA/XPU device resulting in ncclInvalidUsage
        with self.assertRaises(dist.DistBackendError) as cm:
            dist.broadcast(torch.tensor([1, 2, 3]).to(device_type), 0)
        self.assertTrue(isinstance(cm.exception, dist.DistError))

        self.assertIsInstance(cm.exception, RuntimeError)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # constructs ProcessGroupNCCL directly: #torch-xpu-ops/3378
    def test_abort_pg(self):
        # Disable ASYNC_ERROR_HANDLING for this test to ensure we can programmatically
        # abort the process group.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

        store = c10d.FileStore(self.file_name, self.world_size)
        self._create_process_group_nccl(store, self.opts())
        device = self.local_rank

        t = torch.rand(10, 10, device=device)
        # First allreduce to initialize state.
        dist.all_reduce(t)

        def abortpg():
            c10d.distributed_c10d._get_default_group()._get_backend(
                torch.device(device)
            ).abort()

        # Initialize DDP to ensure "destroy_process_group" will not call
        # ProcessGroupNCCL destructor since DDP holds a reference to process group.
        # Run a single iteration of DDP to initialize state.
        model = DistributedDataParallel(
            torch.nn.Linear(10, 10).to(device), device_ids=[device]
        )
        model(t).sum().backward()

        # Now simulate collective getting stuck and abort gets us unstuck
        if self.rank == 0:
            dist.all_reduce(t)

            # Schedule thread before we get stuck to abort pg.
            thread = threading.Thread(target=abortpg)
            thread.start()

            # We would get stuck here due to d2h if we didn't abort.
            t.cpu()

            thread.join()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("eager_init", [True, False])
    def test_close_pg(self, eager_init: bool):
        # Disable ASYNC_ERROR_HANDLING for this test to ensure we can programmatically
        # abort the process group.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(
            f"{device_type}:{self.local_rank % device_module.device_count()}"
        )
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            device_id=device if eager_init else None,
        )

        t = torch.rand(10, 10, device=device)
        # First allreduce to initialize state.
        dist.all_reduce(t)

        # Destroy pg and validate pg is no longer valid
        dist.destroy_process_group()
        with self.assertRaises(ValueError):
            dist.all_reduce(t)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_restart_pg(self):
        # Note: restart test passes steadily only for blocking mode for now.
        # TODO: expand this test to non-blocking mode
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(
            f"{device_type}:{self.local_rank % device_module.device_count()}"
        )

        # initialize pg for the first time
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        t0 = torch.rand(10, 10, device=device)
        # First allreduce to lazy initialize default pg
        dist.all_reduce(t0)
        torch.accelerator.synchronize()
        # Destroy pg
        dist.destroy_process_group()

        # we need a new Store for the new PG, achieving it by adding prefix
        new_store = c10d.PrefixStore("2nd", store)

        # re-initialize pg
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=new_store,
        )
        t1 = torch.rand(5, 5, device=device)
        dist.all_reduce(t1)
        torch.accelerator.synchronize()
        dist.destroy_process_group()
        # validate default pg is no longer valid
        with self.assertRaises(ValueError):
            dist.all_reduce(t1)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_cuda_event_cache_mthd_race(self):
        # This unit test is to test the case when the collective is launched in
        # a side thread and the thread dies before the cache has been fully recycled.
        # More details can be found in this issue: https://github.com/pytorch/pytorch/issues/143470.

        # initiate collectives here
        def init_collective_task(t):
            dist.all_reduce(t)
            dist.all_reduce(t)
            dist.all_reduce(t)

        os.environ[EVENT_CACHE_ENV] = "1"
        store = c10d.FileStore(self.file_name, self.world_size)
        self._create_process_group_nccl(store, self.opts())

        t = torch.rand(10, 10, device=self.local_rank)
        # First allreduce to initialize state.
        dist.all_reduce(t)
        dist.all_reduce(t)
        dist.all_reduce(t)
        side_thread = threading.Thread(target=init_collective_task, args=(t,))
        side_thread.start()
        side_thread.join()
        torch.accelerator.synchronize()

        # reset ENV
        os.environ[EVENT_CACHE_ENV] = "0"

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/176975")
    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/177007")
    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/166067")
    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/177006")
    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/164426")
    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/166066")
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2),
        "Need 2+ accelerators",
    )
    @parametrize(
        "type",
        [
            torch.float16,
            torch.float32,
            torch.float64,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ],
    )
    def test_nan_assert(self, type):
        # Expecting a device-side error when NaN is detected
        os.environ[f"{BACKEND_ENV_PREFIX}_NAN_CHECK"] = "1"
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_nccl(store, self.opts())
        backend = pg._get_backend(torch.device(device_type))

        device = self.local_rank
        # Cover different buffer sizes
        if type == torch.float64:
            size = (1024,)  # 1K elements
        elif type == torch.float32:
            size = (1024, 1024)  # 1M elements
        elif type == torch.float16:
            size = (1024, 1024, 1024)  # 1G elements
        else:
            size = (1,)  # 1 element

        # Note: currently we cannot fill values into a FP8 tensor, thus we
        # create the NaN tensor in float32 type and cast it to FP8
        if type == torch.float8_e4m3fn or type == torch.float8_e5m2:
            init_type = torch.float32
        else:
            init_type = type

        nan_tensor = torch.zeros(*size, dtype=init_type, device=device)
        # randomly pick an nan element
        index = tuple([random.randrange(size[i]) for i in range(len(size))])
        nan_tensor[index] = float("nan")
        if init_type != type:
            # Now cast to the targeted dtype
            nan_tensor = nan_tensor.to(type)

        output = torch.empty(self.world_size, *size, dtype=type, device=device)

        # confirm enable/disable flag works
        backend._set_enable_nan_check(False)
        # Note: using all-gather here bc some NCCL/SM version does not support
        # FP8 reduction
        # temporarily skip due to https://github.com/pytorch/pytorch/issues/153479
        # pg.all_gather_single(output, nan_tensor)

        backend._set_enable_nan_check(True)
        with core_dumps_disabled():
            try:
                pg.all_gather_single(output, nan_tensor)
            except Exception:
                sys.exit(signal.SIGABRT)

            dist.destroy_process_group()

        # reset env
        os.environ[f"{BACKEND_ENV_PREFIX}_NAN_CHECK"] = "0"

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nan_rank_filter(self):
        # Putting NaN at recv buffer, program should not fail as NaN checker
        # should not check on receive buffer
        os.environ[f"{BACKEND_ENV_PREFIX}_NAN_CHECK"] = "1"
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        t = torch.ones(3, 4, dtype=torch.bfloat16, device=device)
        if self.rank != 0:
            # Putting NaN at recv buffer
            t[1, 1] = float("nan")
        # Against broadcast
        c10d.broadcast(t, 0)
        # Against P2P
        if self.rank == 0:
            c10d.send(t, 1)
        elif self.rank == 1:
            c10d.recv(t, 0)
        c10d.destroy_process_group()
        # reset env
        os.environ[f"{BACKEND_ENV_PREFIX}_NAN_CHECK"] = "0"

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nan_check(self):
        # Not expecting an error, NaN check should not make legit code fail
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        os.environ[f"{BACKEND_ENV_PREFIX}_NAN_CHECK"] = "1"
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        x = torch.ones((10,), device=device) * self.rank
        t = torch.ones(3, 4, device=device)
        c10d.broadcast(x, src=0)
        c10d.all_reduce(t)
        c10d.barrier()
        c10d.destroy_process_group()
        # reset env
        os.environ[f"{BACKEND_ENV_PREFIX}_NAN_CHECK"] = "0"

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # ProcessGroupXCCL has no gather_single: #torch-xpu-ops/6260
    def test_gather_single(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        device_module.set_device(device)
        world_size = self.world_size

        # Each rank contributes a distinct block; the flat output on the
        # destination rank is the concatenation of every rank's block.
        elems = 3
        for dst in range(world_size):
            tensor = torch.arange(elems, device=device).float() + self.rank * elems
            if self.rank == dst:
                gather_tensor = torch.empty(world_size * elems, device=device)
            else:
                gather_tensor = None

            dist.gather_single(tensor, gather_tensor, dst=dst)

            if self.rank == dst:
                expected = torch.arange(world_size * elems, device=device).float()
                self.assertEqual(gather_tensor, expected)
            else:
                self.assertIsNone(gather_tensor)

        # Stack form: output shaped [world_size, *tensor.shape].
        tensor = torch.ones(2, 2, device=device) * self.rank
        gather_tensor = (
            torch.empty(world_size, 2, 2, device=device) if self.rank == 0 else None
        )
        dist.gather_single(tensor, gather_tensor, dst=0)
        if self.rank == 0:
            expected = torch.stack(
                [torch.ones(2, 2, device=device) * r for r in range(world_size)]
            )
            self.assertEqual(gather_tensor, expected)

        # Async variant returns a work handle that can be waited on.
        tensor = torch.arange(elems, device=device).float() + self.rank * elems
        gather_tensor = (
            torch.empty(world_size * elems, device=device) if self.rank == 0 else None
        )
        work = dist.gather_single(tensor, gather_tensor, dst=0, async_op=True)
        work.wait()
        if self.rank == 0:
            expected = torch.arange(world_size * elems, device=device).float()
            self.assertEqual(gather_tensor, expected)

        # Negative path: the destination rank validates the output tensor
        # locally (before any NCCL op is issued), so only the root needs to
        # participate -- a wrong-sized or wrong-dtype output must raise.
        if self.rank == 0:
            good_input = torch.arange(elems, device=device).float()
            with self.assertRaises((ValueError, RuntimeError)):
                bad_size = torch.empty(world_size * elems + 1, device=device)
                dist.gather_single(good_input, bad_size, dst=0)
            with self.assertRaises((ValueError, RuntimeError)):
                bad_dtype = torch.empty(world_size * elems, device=device).double()
                dist.gather_single(good_input, bad_dtype, dst=0)
        dist.barrier()

        # NOTE: on NVIDIA (NCCL >= 2.28.3) this exercises the native ncclGather
        # path; on ROCm (RCCL, which lacks ncclGather) it exercises the < 2.28.3
        # send/recv fallback, so both code paths are covered across CI.

        c10d.destroy_process_group()

    def _helper_test_extra_cuda_context_by_nvml(self):
        """
        A helper for `test_extra_cuda_context`, if pynvml (CUDA) or amdsmi (ROCm)
        is available. They provide python bindings for NVML / AMD SMI.
        Here we are interested in: nvmlDeviceGetComputeRunningProcesses /
        amdsmi_get_gpu_process_list
        """
        if torch.version.hip:
            # Raises ModuleNotFoundError if amdsmi is not available.
            handle = torch.cuda._get_amdsmi_handler(self.local_rank)
            import amdsmi
        else:
            import pynvml

            pynvml.nvmlInit()

        device = torch.device(f"{device_type}:{self.local_rank:d}")
        x = torch.empty((1,), device=device)
        work = c10d.all_reduce(x, async_op=True)

        del work
        # Wait for every rank to delete Work without touching another CUDA/XPU context.
        store = c10d.distributed_c10d._get_default_store()
        store.barrier("work_deleted", self.world_size)
        if torch.version.hip:
            processes = amdsmi.amdsmi_get_gpu_process_list(handle)
        else:
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.local_rank)
            processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        nprocs = len(processes)

        # A barrier for non-0 ranks
        c10d.all_reduce(x)
        device_module.synchronize(device)
        c10d.destroy_process_group()
        self.assertLessEqual(
            nprocs,
            1,
            lambda msg: f"{msg}\nFound {nprocs} processes creating contexts on {device}, expecting 1 at most",
        )

    def _helper_test_extra_cuda_context_by_memory(self):
        """
        A helper for `test_extra_cuda_context`, if pynvml is NOT available.
        If extra context is created, it would manifest into device 0's memory usage.
        """
        if torch.version.hip:
            raise SkipTest(
                "Requires amdsmi on ROCm: an extra HIP context uses almost no device "
                "memory, while the first RCCL kernel launch allocates ~1 GB of scratch "
                "on the rank's own device, so memory growth cannot detect it."
            )
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        x = torch.empty((1,), device=device)
        # Rank 0 takes a snapshot before collective -- this snapshot should have
        # included rank 0's own context.
        if self.rank == 0:
            free, total = device_module.mem_get_info(device)
            used_before = float(total - free)

        work = c10d.all_reduce(x, async_op=True)

        # Wait for non-0 ranks to garbage collect Work -- this is the latest
        # point where extra CUDA/XPU context can be created
        if self.rank == 0:
            time.sleep(5)
            free, total = device_module.mem_get_info(device)
            used_after = float(total - free)
        del work

        # A barrier for non-0 ranks
        c10d.all_reduce(x)
        device_module.synchronize(device)
        c10d.destroy_process_group()
        if self.rank == 0:
            # If non-0 rank creates a context on device 0, this assert would
            # fail because one context takes about 1 GB -- much more than the
            # tensor size created in this test.
            self.assertTrue(
                # Bump the heuristic from 1.5 to 1.7 due to
                # https://github.com/pytorch/pytorch/issues/153122
                used_after < used_before * 1.7,
                lambda msg: f"{msg}\n{device} used {used_after} bytes after collective, "
                f"70% more than the status before ({used_before} bytes). "
                f"Extra CUDA context may have been created.",
            )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_extra_cuda_context(self):
        # Check if non-0 ranks would create extra CUDA/XPU context on device 0
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            device_id=device,
        )
        try:
            self._helper_test_extra_cuda_context_by_nvml()
        except ModuleNotFoundError:
            self._helper_test_extra_cuda_context_by_memory()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_extra_cuda_context_sync_ops(self):
        # Loop a bunch of sync ops and see if any of them creates extra context.
        # Requires nvml to check number of processes resident on a device.
        try:
            import pynvml

            pynvml.nvmlInit()
        except Exception:
            self.skipTest("pynvml not available")

        # Check if non-0 ranks would create extra CUDA/XPU context on device 0
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            device_id=device,
        )

        x = torch.empty((1,), device=device)
        y = torch.empty((self.world_size,), device=device)

        c10d.all_reduce(x)
        c10d.reduce(x, dst=0)
        c10d.broadcast(x, src=0)
        c10d.all_gather_single(y, x)
        c10d.reduce_scatter_single(x, y)
        c10d.barrier()

        # Wait for every rank to finish the operations without touching CUDA/XPU.
        store.barrier("sync_ops_done", self.world_size)

        handle = pynvml.nvmlDeviceGetHandleByIndex(self.local_rank)
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        nprocs = len(processes)

        # Don't exit till rank 0 is done with the nvml detection
        c10d.barrier()
        c10d.destroy_process_group()
        self.assertLessEqual(
            nprocs,
            1,
            lambda msg: f"{msg}\nFound {nprocs} processes creating contexts on {device}, expecting 1 at most",
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_destruct_before_terminate_pg(self):
        # Disable ASYNC_ERROR_HANDLING for this test to ensure we can programmatically
        # abort the process group.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_nccl(store, self.opts())

        t = torch.rand(10, 10, device=self.local_rank)
        # First allreduce to initialize state.
        pg.allreduce(t)
        # force destruction before terminating comms, destructor would terminate comms
        del pg

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not raise DistBackendError: #torch-xpu-ops/5385
    def test_abort_in_destroy_pg(self):
        # Disable ASYNC_ERROR_HANDLING for this test to ensure we can programmatically
        # abort the process group.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_nccl(store, self.opts())

        t = torch.rand(10, 10, device=self.local_rank)
        # First allreduce to initialize state.
        pg.allreduce(t)

        # Destroy pg and validate pg is NOT in working condition since
        # we have shutdown comms
        dist.destroy_process_group()
        with self.assertRaises(dist.DistBackendError):
            pg.allreduce([t])

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # ProcessGroupXCCL has no comm_split_count: #torch-xpu-ops/5385
    def test_abort_in_destroy_multi_pgs(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_nccl(store, self.opts())
        device = self.local_rank
        t = torch.rand(10, 10, device=device)
        # First allreduce to initialize default PG's communicator.
        pg.allreduce(t).wait()
        new_pg1 = c10d.new_group([0, 1])
        new_pg2 = c10d.new_group([0, 1])
        t1 = torch.rand(10, 10, device=device)
        t2 = torch.rand(10, 10, device=device)
        new_pg1.allreduce(t1).wait()
        new_pg2.allreduce(t2).wait()
        backend = pg._get_backend(torch.device(device))
        # default PG's backend should have a split count of 0 because
        # it's not eager initialized
        self.assertEqual(backend.comm_split_count(), 0)
        # shutdown all NCCL PGs in one shot
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # ProcessGroupXCCL has no comm_split_count: #torch-xpu-ops/5385
    def test_abort_in_destroy_mixed_empty_pgs(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        pg = self._create_process_group_nccl(store, self.opts())
        device = self.local_rank
        t = torch.rand(10, 10, device=device)
        # First allreduce to initialize default PG's communicator.
        pg.allreduce(t).wait()
        # PG1 is an PG without comms initialized, since we don't call collective on it
        new_pg1 = c10d.new_group([0, 1])  # noqa: F841
        new_pg2 = c10d.new_group([0, 1])
        t2 = torch.rand(10, 10, device=device)

        new_pg2.allreduce(t2).wait()
        backend = pg._get_backend(torch.device(device))
        # default PG's backend should have a split count of 0
        self.assertEqual(backend.comm_split_count(), 0)
        # shutdown all NCCL PGs in one shot
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_file_store_check(self):
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        os.environ["TORCH_NCCL_ENABLE_MONITORING"] = "0"
        # FileStore check() would be executed
        os.environ[f"{FR_ENV_PREFIX}_DUMP_ON_TIMEOUT"] = "1"
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "0"

        # self.file_name is created using "delete=False"
        # e.g., self.file_name = tempfile.NamedTemporaryFile(delete=False).name
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend=NCCL_BACKEND,
            rank=self.rank,
            world_size=self.world_size,
            store=store,
        )
        pg = dist.distributed_c10d._get_default_group()
        self.assertEqual(pg.rank(), self.rank)
        self.assertEqual(pg.size(), self.world_size)
        # give enough time for check() to be executed multiple times
        time.sleep(2)
        dist.destroy_process_group()

    def _check_nccl_timeout(self, expected_timeout):
        pg = dist.distributed_c10d._get_default_group()
        options = pg._get_backend(
            torch.device(f"{device_type}:{self.local_rank}")
        ).options
        self.assertEqual(options._timeout, expected_timeout)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_ACCELERATOR, "No GPUs available, skipping test"
    )
    @xfailIf(TEST_XPU)  # no default XCCL PG timeout constant: #torch-xpu-ops/5385
    def test_init_process_group_nccl_timeout(self):
        # nccl is handled 'specially' inside init_process_group and its options class is different from the options
        # used by the other PG's.  There are specific edge cases for nccl that need to be tested.

        store = c10d.FileStore(self.file_name, self.world_size)
        base_opts = dict(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )

        # test the default value coming from the `init_process_group` kwarg default
        dist.init_process_group(**base_opts)
        self._check_nccl_timeout(torch.distributed.constants.default_pg_nccl_timeout)
        dist.destroy_process_group()

        # test that `kwarg` timeout takes effect
        new_timeout = timedelta(seconds=123)
        dist.init_process_group(**base_opts, timeout=new_timeout)
        self._check_nccl_timeout(new_timeout)
        dist.destroy_process_group()

        # test that timeout value provided via `pg_options` kwarg is ignored and issues warning,
        # 'timeout' kwarg (or its kwdefault) taking precedence
        opts = _pg_options()
        opts._timeout = timedelta(seconds=123)
        with warnings.catch_warnings(record=True):
            dist.init_process_group(**base_opts, pg_options=opts)
            # TODO(whc) i verified that we are indeed emitting this warning, and i can't figure out why i can't catch it.
            # self.assertEqual(len(w), 1)
            # self.assertTrue("pg_options._timeout was specified" in str(w[-1].message))
        self._check_nccl_timeout(torch.distributed.constants.default_pg_nccl_timeout)
        dist.destroy_process_group()

        # test that timeout value provided via `pg_options` kwarg is ignored and issues warning,
        # 'timeout' kwarg taking precedence
        opts = _pg_options()
        opts._timeout = timedelta(seconds=123)
        dist.init_process_group(
            **base_opts, pg_options=opts, timeout=timedelta(seconds=1240)
        )
        self._check_nccl_timeout(timedelta(seconds=1240))
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("backend", [None, NCCL_BACKEND])
    def test_set_nccl_pg_timeout(self, backend):
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = dict(
            backend=backend,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=123),
        )
        dist.init_process_group(**opts)
        pg = dist.distributed_c10d._get_default_group()
        pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
        self._check_nccl_timeout(timedelta(seconds=123))
        dist.set_timeout(timedelta(seconds=23), pg)
        self._check_nccl_timeout(timedelta(seconds=23))
        pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
        dist.set_timeout(timedelta(seconds=252), pg)
        self._check_nccl_timeout(timedelta(seconds=252))
        # the deprecated `_set_pg_timeout` alias still works
        with self.assertWarnsRegex(FutureWarning, "_set_pg_timeout"):
            c10d.distributed_c10d._set_pg_timeout(timedelta(seconds=99), pg)
        self._check_nccl_timeout(timedelta(seconds=99))
        # Tear down explicitly so the nccl2 watchdog is stopped before
        # interpreter shutdown unloads CUDA (avoids a teardown race).
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("backend", [None, NCCL_BACKEND])
    @xfailIf(TEST_XPU)  # XCCL Work does not support getTimeout: #torch-xpu-ops/5385
    def test_extend_nccl_pg_timeout(self, backend):
        device_module.set_device(self.local_rank)
        store = c10d.FileStore(self.file_name, self.world_size)
        opts = dict(
            backend=backend,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=123),
        )
        dist.init_process_group(**opts)
        pg = dist.distributed_c10d._get_default_group()
        w = pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
        self.assertEqual(w.timeout, timedelta(seconds=123))
        w.wait()
        dist.set_timeout(timedelta(seconds=3), pg)
        dist.barrier()
        if self.rank == 0:
            # Ideally we want to sleep for a very long time, but this is not
            # feasible in unit test. So this is only a very tiny case.
            # Hold the first allreduce until rank 1 has issued both allreduces:
            # w1 completing earlier releases its extension before w2 exists.
            store.wait(["extend_timeout_issued"])
            time.sleep(5)
            pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
            time.sleep(5)
            pg.allreduce(torch.rand(5).to(f"{device_type}:{self.local_rank}"))
            w = pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
            self.assertEqual(w.timeout, timedelta(seconds=3))
            w.wait()
        else:
            dist.distributed_c10d._add_ephemeral_timeout_for_all_pgs(
                timedelta(seconds=10)
            )
            w1 = pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
            w2 = pg.allreduce(torch.rand(5).to(f"{device_type}:{self.local_rank}"))
            store.set("extend_timeout_issued", "1")
            self.assertEqual(w1.timeout, timedelta(seconds=13))
            self.assertEqual(w2.timeout, timedelta(seconds=13))
            w1.wait()
            dist.distributed_c10d._add_ephemeral_timeout_for_all_pgs(
                timedelta(seconds=5)
            )
            # Since we are not block wait so use a sync here to leave enough time
            # for watchdog to reset first timeout extension.
            device_module.synchronize(torch.device(f"{device_type}:{self.local_rank}"))
            w = pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
            self.assertEqual(w.timeout, timedelta(seconds=8))
            w.wait()
        # Tear down explicitly so the nccl2 watchdog is stopped before
        # interpreter shutdown unloads CUDA (avoids a teardown race).
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("eager_init", [True, False])
    def test_new_group(self, eager_init: bool):
        # Test the optimization of new groups that contain all world
        # ranks use the "transparent" `ncclCommSplit` optimization.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(
            f"{device_type}:{self.local_rank % device_module.device_count()}"
        )
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            device_id=device if eager_init else None,
        )
        ng = c10d.new_group()
        tensor = torch.tensor([self.rank], device=device)
        dist.broadcast(tensor, 0)
        dist.broadcast(tensor, 0, group=ng)
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @skip_but_pass_in_sandcastle_if(_is_ncclx(), "NCCL test not for NCCLX")
    @xfailIf(TEST_XPU)  # ProcessGroupXCCL has no comm_split_count: #torch-xpu-ops/5385
    def test_comm_split_subgroup(self):
        # Test `ncclCommSplit` for smaller subgroups of the world when
        # we've passed a specific device_id to init_process_group.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        backend = pg._get_backend(torch.device(device))

        tensor = torch.full((1,), self.rank).to(device)
        original_tensor = tensor.clone()
        ng = c10d.new_group([0])

        # comm split happens eagerly since device_id is passed to init_process_group.
        self.assertEqual(backend.comm_split_count(), 1)
        if self.rank == 0:
            dist.broadcast(tensor, 0, group=ng)

        # no additional comm split happens after a collective.
        self.assertEqual(backend.comm_split_count(), 1)
        self.assertEqual(tensor, original_tensor)
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_comm_eager_init_subgroup(self):
        # Test `ncclCommSplit` for smaller subgroups of the world when
        # we've passed a specific device_id to init_process_group.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        # default PG comm is not initialized yet
        pg = self._create_process_group_nccl(store, self.opts())
        backend = pg._get_backend(torch.device(device))
        self.assertEqual(backend._is_initialized(), False)
        # create a subgroup eagerly
        new_group = c10d.new_group([0, 1], device_id=device)
        tensor = torch.full((1,), self.rank).to(device)
        dist.broadcast(tensor, 0, group=new_group)
        # the default group should stay lazy
        self.assertEqual(backend._is_initialized(), False)
        torch.accelerator.synchronize()
        dist.destroy_process_group()

    @requires_nccl()
    @skip_but_pass_in_sandcastle_if(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")
    @parametrize("blocking", [0, 1])
    def test_backend_split_with_lazy_parent(self, blocking: int):
        # The parent has no communicator yet, so the member creates the child
        # via a fresh init and non-members have no nocolor split to join.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"cuda:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts())
        backend = pg._get_backend(device)
        opts = self.opts()
        opts.config.blocking = blocking
        child = backend.split(c10d.distributed_c10d._get_default_store(), [0], opts)
        self.assertEqual(backend._is_initialized(), False)
        if self.rank == 0:
            tensor = torch.ones(1, device=device)
            child.allreduce([tensor]).wait()
            self.assertEqual(tensor, torch.ones_like(tensor))
        else:
            self.assertIsNone(child)
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support splitting: #torch-xpu-ops/5385
    def test_comm_split_group(self):
        # Test `ncclCommSplit` for smaller subgroups of the world when
        # we've passed a specific device_id to init_process_group.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        backend = pg._get_backend(torch.device(device))

        tensor = torch.full((1,), self.rank).to(device)
        # Create subgroup between ranks 0, 1
        subg_ranks = [0, 1]
        ng1 = c10d.split_group(pg, [subg_ranks])
        backend1 = ng1._get_backend(torch.device(device))

        # check basic options are the same between parent and child
        self.assertEqual(backend.options._timeout, backend1.options._timeout)
        self.assertEqual(
            backend.options.is_high_priority_stream,
            backend1.options.is_high_priority_stream,
        )
        self.assertEqual(ng1.group_desc, "default_pg:split:0")

        # comm split happens eagerly since device_id is passed to init_process_group.
        self.assertEqual(backend.comm_split_count(), 1)
        # dist.get_process_group_ranks returns the global ranks in the subgroup.
        self.assertEqual(
            dist.get_process_group_ranks(ng1),
            subg_ranks if self.rank in subg_ranks else [],
        )

        # is part of ng1; otherwise, -1
        if dist.get_rank(ng1) >= 0:
            dist.broadcast(tensor, dist.get_global_rank(ng1, 0), group=ng1)
            self.assertEqual(tensor, torch.full((1,), 0))

        ng2 = c10d.split_group(pg, [subg_ranks])
        self.assertEqual(ng2.group_desc, "default_pg:split:1")
        self.assertEqual(backend.comm_split_count(), 2)

        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support splitting: #torch-xpu-ops/5385
    def test_comm_split_initialized_parent_with_lazy_default(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        default_pg = self._create_process_group_nccl(store, self.opts())
        default_backend = default_pg._get_backend(device)
        self.assertFalse(default_backend._is_initialized())

        ranks = list(range(self.world_size))
        parent = c10d.new_group(ranks)
        parent_backend = parent._get_backend(device)
        self.assertFalse(parent_backend._is_initialized())
        with self.assertRaisesRegex(RuntimeError, "Parent process group backend"):
            c10d.split_group(parent, [ranks])

        tensor = torch.full((1,), self.rank, device=device)
        dist.all_reduce(tensor, group=parent)
        self.assertTrue(parent_backend._is_initialized())
        self.assertFalse(default_backend._is_initialized())

        child = c10d.split_group(parent, [ranks])
        self.assertIsInstance(child, c10d.ProcessGroup)
        self.assertIsNone(child.bound_device_id)
        dist.broadcast(tensor, 0, group=child)
        self.assertEqual(tensor, torch.full_like(tensor, sum(ranks)))

        c10d.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # constructs ProcessGroupNCCL directly: #torch-xpu-ops/5385
    def test_comm_split_world_pg_created_after_another_nccl_pg(self):
        # Regression test: ProcessGroupNCCL::groupRanks() used to derive the
        # identity rank mapping only when local_id_ == 0. local_id_ is a
        # process-global counter over every ProcessGroupNCCL constructed in the
        # process, so a default pg built after any other nccl pg (e.g. a
        # stateless pg, one inherited across fork, or an earlier
        # init_process_group that was destroyed) fell through to its empty
        # global_ranks_in_group, and split() then indexed that empty vector and
        # segfaulted on a null data pointer.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        # (1) burn local_id_ == 0 on an unrelated nccl pg.
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=c10d.PrefixStore("prior", store),
        )
        dist.destroy_process_group()
        # (2) the real default pg -> global_ranks_in_group empty.
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=c10d.PrefixStore("world", store),
            pg_options=self.opts(),
            device_id=device,
        )
        pg = c10d.distributed_c10d._get_default_group()

        ranks = list(range(self.world_size))
        ng = c10d.split_group(pg, [ranks])
        self.assertIsNotNone(ng)
        self.assertEqual(dist.get_process_group_ranks(ng), ranks)
        self.assertEqual(ng._get_backend(device).options.global_ranks_in_group, ranks)

        tensor = torch.full((1,), self.rank).to(device)
        dist.broadcast(tensor, 0, group=ng)
        self.assertEqual(tensor, torch.full((1,), 0))

        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support splitting: #torch-xpu-ops/5385
    def test_comm_split_group_mixed_backend(self):
        # Test `ncclCommSplit` for smaller subgroups of the world when
        # we've passed a specific device_id to init_process_group.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        # pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        # create nccl processgroup with opts
        c10d.init_process_group(
            f"cpu:gloo,{device_type}:{NCCL_BACKEND}",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            pg_options=self.opts(),
            device_id=device,
        )
        pg = c10d.distributed_c10d._get_default_group()
        backend = pg._get_backend(torch.device(device))

        cuda_tensor = torch.full((1,), self.rank).to(device)
        cpu_tensor = torch.full((1,), self.rank)
        # Create subgroup between ranks 0, 1
        subg_ranks = [0, 1]
        ng1 = c10d.split_group(pg, [subg_ranks])
        backend1 = ng1._get_backend(torch.device(device))

        # check basic options are the same between parent and child
        self.assertEqual(backend.options._timeout, backend1.options._timeout)
        self.assertEqual(
            backend.options.is_high_priority_stream,
            backend1.options.is_high_priority_stream,
        )
        self.assertEqual(ng1.group_desc, "default_pg:split:0")

        # comm split happens eagerly since device_id is passed to init_process_group.
        self.assertEqual(backend.comm_split_count(), 1)
        # dist.get_process_group_ranks returns the global ranks in the subgroup.
        self.assertEqual(
            dist.get_process_group_ranks(ng1),
            subg_ranks if self.rank in subg_ranks else [],
        )

        # is part of ng1; otherwise, -1
        if dist.get_rank(ng1) >= 0:
            dist.broadcast(cuda_tensor, dist.get_global_rank(ng1, 0), group=ng1)
            self.assertEqual(cuda_tensor, torch.full((1,), 0))
            dist.broadcast(cpu_tensor, dist.get_global_rank(ng1, 0), group=ng1)
            self.assertEqual(cpu_tensor, torch.full((1,), 0))

        ng2 = c10d.split_group(pg, [subg_ranks])
        self.assertEqual(ng2.group_desc, "default_pg:split:1")
        self.assertEqual(backend.comm_split_count(), 2)

        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support splitting: #torch-xpu-ops/5385
    def test_comm_split_group_out_of_order_ranks(self):
        # Out-of-order ranks are preserved: position in the list determines
        # group rank, so group rank 0 is the highest parent rank.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)

        subg_ranks = list(range(self.world_size - 1, -1, -1))
        ng = c10d.split_group(pg, [subg_ranks])
        self.assertIsNotNone(ng)
        self.assertEqual(dist.get_process_group_ranks(ng), subg_ranks)
        my_group_rank = subg_ranks.index(self.rank)
        self.assertEqual(dist.get_group_rank(ng, self.rank), my_group_rank)

        # broadcast from group rank 0, which is the highest parent rank
        tensor = torch.full((1,), self.rank).to(device)
        dist.broadcast(tensor, dist.get_global_rank(ng, 0), group=ng)
        self.assertEqual(tensor, torch.full((1,), self.world_size - 1))

        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support splitting: #torch-xpu-ops/5385
    def test_comm_split_group_backend_filter(self):
        # Hybrid parent (cpu:gloo + cuda:nccl-legacy); request only cuda:nccl-legacy in the
        # child via the new `backend` arg. The child should only have the cuda
        # backend, and the gloo backend should not be split.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        c10d.init_process_group(
            f"cpu:gloo,{device_type}:{NCCL_BACKEND}",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            pg_options=self.opts(),
            device_id=device,
        )
        pg = c10d.distributed_c10d._get_default_group()
        cuda_backend = pg._get_backend(torch.device(device_type))

        subg_ranks = [0, 1]
        ng = c10d.split_group(pg, [subg_ranks], backend=f"{device_type}:{NCCL_BACKEND}")
        if self.rank in subg_ranks:
            self.assertIsNotNone(ng)
            ng_cuda = ng._get_backend(torch.device(device_type))
            self.assertEqual(cuda_backend.options._timeout, ng_cuda.options._timeout)
            # cpu backend should not be present in the child.
            with self.assertRaises(Exception):
                ng._get_backend(torch.device("cpu"))
            self.assertEqual(
                c10d.distributed_c10d._world.pg_backend_config[ng],
                f"{device_type}:{NCCL_BACKEND}",
            )

            cuda_tensor = torch.full((1,), self.rank).to(device)
            dist.broadcast(cuda_tensor, dist.get_global_rank(ng, 0), group=ng)
            self.assertEqual(cuda_tensor, torch.full((1,), 0))

        # cuda comm split happened on this rank.
        self.assertEqual(cuda_backend.comm_split_count(), 1)

        dist.destroy_process_group()

    @requires_nccl()
    @skip_if_lt_x_gpu(1)
    def test_merge_group_clones_store_for_uninitialized_child(self):
        parent_store = c10d.FileStore(self.file_name, self.world_size)
        parent = self._create_process_group_nccl(parent_store, self.opts())
        merge_store = test_c10d_common._CloneTrackingStore()

        child = parent.merge_remote_group(merge_store, 1)

        self.assertEqual(merge_store.clone_count, 1)
        self.assertEqual(child.size(), 1)
        child.shutdown()
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support splitting: #torch-xpu-ops/5385
    def test_comm_split_group_backend_validation(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        c10d.init_process_group(
            f"cpu:gloo,{device_type}:{NCCL_BACKEND}",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            pg_options=self.opts(),
            device_id=device,
        )
        pg = c10d.distributed_c10d._get_default_group()

        # Backend name mismatch (parent has cuda:nccl-legacy, request cuda:gloo).
        with self.assertRaisesRegex(ValueError, "Backend mismatch"):
            c10d.split_group(pg, [[0, 1]], backend="cuda:gloo")

        # Device type not present in parent.
        with self.assertRaisesRegex(ValueError, "is not present in the parent"):
            c10d.split_group(pg, [[0, 1]], backend="xpu:xccl")

        # Filtering out the parent's default backend (cuda) must raise from C++.
        with self.assertRaises(RuntimeError):
            c10d.split_group(pg, [[0, 1]], backend="cpu:gloo")

        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # ProcessGroupXCCL has no comm_split_count: #torch-xpu-ops/5385
    def test_non_blocking_init(self):
        # Test creating a pg using nonblocking mode but not eagerly
        os.environ["TORCH_NCCL_USE_COMM_NONBLOCKING"] = "1"
        os.environ["TORCH_NCCL_NONBLOCKING_TIMEOUT"] = "100"
        store = c10d.FileStore(self.file_name, self.world_size)
        device = self.local_rank
        pg = self._create_process_group_nccl(store, self.opts())
        backend = pg._get_backend(torch.device(device))
        self.assertEqual(backend.comm_split_count(), 0)
        reduce_tensor = torch.rand(10, 10, device=device)
        # Run an allreduce, which should trigger a comm init for pg
        pg.allreduce(reduce_tensor).wait()
        new_pg = c10d.new_group()
        # even after pg's collective call, new pg's comm is not initialized until its own collectcive calls
        self.assertEqual(backend.comm_split_count(), 0)
        broadcast_tensor = torch.tensor([self.rank]).to(device)
        new_pg.broadcast(broadcast_tensor, 0).wait()
        self.assertEqual(backend.comm_split_count(), 0)
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # ProcessGroupXCCL has no comm_split_count: #torch-xpu-ops/5385
    def test_non_blocking_with_eager_init(self):
        # Test creating a pg eagerly with nonblocking mode when
        # we've passed a specific device_id to init_process_group.
        os.environ["TORCH_NCCL_USE_COMM_NONBLOCKING"] = "1"
        os.environ["TORCH_NCCL_NONBLOCKING_TIMEOUT"] = "100"
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        # bound device to trigger eager init mode
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        backend = pg._get_backend(torch.device(device))
        self.assertEqual(backend.comm_split_count(), 0)
        reduce_tensor = torch.rand(10, 10, device=device)
        # Run an allreduce, comm should have already started initilizaing,
        # but allreduce is issued to CUDA/XPU STREAM only after the initialization is a success
        pg.allreduce(reduce_tensor).wait()
        new_pg = c10d.new_group()
        # new pg's comm is initialized eagerly
        self.assertEqual(backend.comm_split_count(), 1)
        broadcast_tensor = torch.tensor([self.rank]).to(device)
        new_pg.broadcast(broadcast_tensor, 0).wait()
        self.assertEqual(backend.comm_split_count(), 1)
        dist.destroy_process_group()

    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_non_blocking_p2p(self):
        # Test creating a pg using nonblocking mode but not eagerly
        os.environ["TORCH_NCCL_USE_COMM_NONBLOCKING"] = "1"
        os.environ["TORCH_NCCL_NONBLOCKING_TIMEOUT"] = "100"
        store = c10d.FileStore(self.file_name, self.world_size)
        device = self.local_rank
        self._create_process_group_nccl(store, self.opts())
        # Generate the same tensor
        send_tensor = torch.ones(10, 10, device=device)
        if self.rank == 0:
            dist.send(send_tensor, 1)
        if self.rank == 1:
            recv_tensor = torch.rand(10, 10, device=device)
            dist.recv(recv_tensor, 0)
            self.assertEqual(send_tensor, recv_tensor)
        dist.destroy_process_group()

    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("eager_init", [True, False])
    def test_subgroup_p2p(self, eager_init: bool):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(
            f"{device_type}:{self.local_rank % device_module.device_count()}"
        )
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            device_id=device if eager_init else None,
        )
        send_tensor = torch.ones(10, 10, device=device)
        group = dist.new_group()
        if self.rank == 0:
            dist.send(send_tensor, 1, group=group)
        if self.rank == 1:
            recv_tensor = torch.rand(10, 10, device=device)
            dist.recv(recv_tensor, 0, group=group)
            self.assertEqual(send_tensor, recv_tensor)
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # _get_process_group_uid is NCCL-only: #torch-xpu-ops/5385
    def test_get_uid(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        from torch.distributed.distributed_c10d import _get_process_group_uid

        self.assertEqual(_get_process_group_uid(pg), 0)
        pg_2 = c10d.new_group([0, 1])
        self.assertEqual(_get_process_group_uid(pg_2), 1)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_set_process_group_desc(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg_default = self._create_process_group_nccl(
            store, self.opts(), device_id=device
        )
        self.assertEqual(pg_default.group_desc, "default_pg")
        pg_1 = c10d.new_group([0, 1], group_desc="test_purpose")
        self.assertEqual(pg_1.group_desc, "test_purpose")
        pg_2 = c10d.new_group([0, 1])
        self.assertEqual(pg_2.group_desc, "undefined")

    @requires_nccl_shrink()
    @requires_world_size(2)
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_basic(self):
        """Test basic shrink_group functionality."""
        self._perform_shrink_test([1], "Basic shrink test")

    @requires_nccl_shrink()
    @requires_world_size(2)
    def test_shrink_group_validation(self):
        """Test input validation in shrink_group."""
        device, pg = self._setup_shrink_test("validation")

        def _test_invalid_input(ranks, description, expected_exception):
            """Helper to test invalid inputs."""
            try:
                c10d.shrink_group(ranks)
                self.fail(f"Expected {expected_exception.__name__} for {description}")
            except expected_exception:
                log_test_validation(self.rank, f"✓ {description}")
            except Exception:
                if expected_exception is Exception:  # Accept any exception
                    log_test_validation(self.rank, f"✓ {description}")
                else:
                    raise

        # Test cases
        _test_invalid_input([], "Empty exclusion list", ValueError)
        if self.world_size > 1:
            _test_invalid_input([0, 0, 1], "Duplicate ranks", Exception)
        _test_invalid_input([self.world_size + 1], "Out of bounds rank", Exception)

        log_test_success(self.rank, "All validation tests passed")
        dist.destroy_process_group()

    @requires_nccl_shrink()
    @requires_world_size(2)
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_backend_properties(self):
        """Test that backend properties are preserved after shrinking."""

        test_name = "Backend Properties Test"
        ranks_to_exclude = [0]

        # Reuse _setup_shrink_test for complete setup (device, environment, and process group)
        device, pg = self._setup_shrink_test("backend_properties")

        # Follow _perform_shrink_test pattern from here
        log_test_info(self.rank, f"{test_name} (world_size={self.world_size})")

        is_excluded = self.rank in ranks_to_exclude
        log_test_info(
            self.rank,
            f"Excluding ranks: {ranks_to_exclude}, am_excluded: {is_excluded}",
        )

        # Store original backend property values (not references) before shrinking
        original_timeout = None
        original_high_priority = None
        if not is_excluded:
            original_backend = pg._get_backend(device)
            original_timeout = original_backend.options._timeout
            original_high_priority = original_backend.options.is_high_priority_stream
            log_test_info(
                self.rank,
                f"Storing original backend properties: timeout={original_timeout}, high_priority={original_high_priority}",
            )

        if is_excluded:
            log_test_info(
                self.rank,
                f"Excluded rank {self.rank} - setup complete, skipping shrink operation",
            )
            dist.destroy_process_group()  # hang without it
            return

        # Only non-excluded ranks proceed with shrink (same as _perform_shrink_test)
        log_test_info(self.rank, "Non-excluded rank calling shrink_group")
        shrunk_pg = c10d.shrink_group(ranks_to_exclude)

        # Reuse _validate_shrunk_group helper (same as _perform_shrink_test)
        expected_size = self.world_size - len(ranks_to_exclude)
        _ = self._validate_shrunk_group(shrunk_pg, expected_size, test_name)

        # Add custom backend properties validation
        new_backend = shrunk_pg._get_backend(device)
        log_test_info(self.rank, "Validating backend properties are preserved")

        new_timeout = new_backend.options._timeout
        new_high_priority = new_backend.options.is_high_priority_stream

        log_test_info(
            self.rank,
            f"Timeout comparison - original: {original_timeout}, new: {new_timeout}",
        )
        self.assertEqual(
            original_timeout,
            new_timeout,
            lambda msg: f"{msg}\n{test_name}: timeout not preserved",
        )

        log_test_info(
            self.rank,
            f"High priority stream comparison - original: {original_high_priority}, new: {new_high_priority}",
        )
        self.assertEqual(
            original_high_priority,
            new_high_priority,
            lambda msg: f"{msg}\n{test_name}: high_priority_stream not preserved",
        )

        log_test_validation(
            self.rank, f"{test_name}: Backend properties preserved successfully"
        )
        log_test_success(
            self.rank, f"{test_name} successful (shrink + backend validation)"
        )

        # Cleanup (same as _perform_shrink_test)
        dist.destroy_process_group()

    @requires_nccl_shrink()
    @requires_world_size(3)
    @parametrize("shrink_flags", [NCCL_SHRINK_DEFAULT, NCCL_SHRINK_ABORT])
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_multiple_comms(self, shrink_flags):
        """Test shrink_group across a subgroup and the default group."""
        device, default_pg = self._setup_shrink_test("multiple_comms")
        ranks_to_exclude = [self.world_size - 1]

        subgroup = c10d.new_group(list(range(self.world_size)))
        self._shrink_or_destroy(
            ranks_to_exclude, subgroup, device, "subgroup", shrink_flags=shrink_flags
        )

        self._test_collective_on_shrunk_group(
            default_pg, device, [], "default after subgroup shrink"
        )

        self._shrink_or_destroy(
            ranks_to_exclude,
            default_pg,
            device,
            "default",
            shrink_flags=shrink_flags,
        )

    def _test_shrink_group_with_flag(self, shrink_flag, flag_name, rank_to_exclude):
        """Helper method to test shrink_group with a specific flag."""
        if self.world_size < 2:
            log_test_info(self.rank, f"Skipping (needs ≥2 GPUs, got {self.world_size})")
            return
        ranks_to_exclude = [rank_to_exclude]
        log_test_info(self.rank, f"Using {flag_name} flag (value: {shrink_flag})")
        if flag_name == "NCCL_SHRINK_ABORT":
            log_test_info(
                self.rank,
                "ABORT flag will terminate ongoing operations before shrinking",
            )

        self._perform_shrink_test(
            ranks_to_exclude, f"{flag_name} flag test", shrink_flags=shrink_flag
        )

    @requires_nccl_shrink()
    @requires_world_size(2)
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_flags(self):
        """Test shrink_group with different shrink flags."""
        # Test ABORT flags
        log_test_info(self.rank, "Testing NCCL_SHRINK_ABORT flag")
        self._test_shrink_group_with_flag(NCCL_SHRINK_ABORT, "NCCL_SHRINK_ABORT", 1)

    @requires_nccl_shrink()
    @requires_world_size(2)
    @xfailIf(TEST_XPU)  # XCCL Options has no comm config: #torch-xpu-ops/5385
    def test_shrink_group_nccl_config(self):
        """Verify that passing NCCL config via pg_options influences the shrunk group's backend options."""
        device, pg = self._setup_shrink_test("config")
        if self.rank == self.world_size - 1:
            # excluded rank should not call shrink_group
            dist.destroy_process_group()
            return

        # Prepare pg_options with NCCL config overrides
        # Capture parent's current backend options to ensure we can prove override vs inherit
        parent_backend = pg._get_backend(torch.device(device_type))
        parent_hp = parent_backend.options.is_high_priority_stream
        parent_blocking = parent_backend.options.config.blocking

        # Choose overrides that differ from the parent (flip where possible)
        override_hp = not parent_hp
        if parent_blocking in (0, 1):
            override_blocking = 1 - parent_blocking
        else:
            # If undefined or unexpected, set to 1 which is a concrete value
            override_blocking = 1

        opts = c10d.ProcessGroupNCCL.Options()
        opts.is_high_priority_stream = override_hp
        opts.config.blocking = override_blocking

        shrunk_pg = c10d.shrink_group([self.world_size - 1], pg_options=opts)

        # Validate backend options propagated
        backend = shrunk_pg._get_backend(torch.device(device_type))
        # is_high_priority_stream should exactly match our override and differ from parent
        self.assertEqual(backend.options.is_high_priority_stream, override_hp)
        self.assertNotEqual(backend.options.is_high_priority_stream, parent_hp)
        # config is a struct; check representative field and difference from parent when meaningful
        self.assertEqual(backend.options.config.blocking, override_blocking)
        if parent_blocking in (0, 1):
            self.assertNotEqual(backend.options.config.blocking, parent_blocking)

        dist.destroy_process_group()

    @requires_nccl_shrink()
    @requires_world_size(2)
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_performance(self):
        """Test shrink_group performance and regression detection."""
        import time

        ranks_to_exclude = self._get_default_ranks_to_exclude()
        is_excluded = self.rank in ranks_to_exclude

        if not ranks_to_exclude:
            log_test_info(self.rank, "Skipping performance test (world_size=1)")
            return

        log_test_info(self.rank, f"Performance test with {self.world_size} processes")
        device, pg = self._setup_shrink_test("performance")

        if not is_excluded:
            log_test_info(self.rank, "Measuring shrink_group performance")
            start_time = time.time()
            shrunk_pg = c10d.shrink_group(ranks_to_exclude)
            end_time = time.time()

            elapsed_time = end_time - start_time
            log_test_info(self.rank, f"shrink_group: {elapsed_time:.3f}s")

            # Regression check: should complete within reasonable time
            self.assertLess(
                elapsed_time,
                30.0,
                lambda msg: f"{msg}\nshrink_group took {elapsed_time:.3f}s, possible regression",
            )

            # Test collective performance
            expected_size = self.world_size - len(ranks_to_exclude)
            self._validate_shrunk_group(shrunk_pg, expected_size, "performance")

            collective_start = time.time()
            _ = self._test_collective_on_shrunk_group(
                shrunk_pg, device, ranks_to_exclude, "performance"
            )
            collective_time = time.time() - collective_start

            log_test_info(self.rank, f"all_reduce: {collective_time:.3f}s")
            log_test_success(self.rank, "Performance test passed")
        else:
            log_test_info(self.rank, "Excluded rank - waiting")

        dist.destroy_process_group()

    @requires_nccl_shrink()
    @requires_world_size(4)
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_multiple_exclusions(self):
        """Test shrink_group with multiple ranks excluded at once."""
        # Scale exclusions with world size
        ranks_to_exclude = list(range(2, self.world_size, 2))  # Every other rank from 2

        self._perform_shrink_test(ranks_to_exclude, "Multiple exclusions test")

    @requires_nccl_shrink()
    @requires_world_size(3)
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_multiple_iterations(self):
        """Test multiple shrink operations in sequence."""
        log_test_info(
            self.rank,
            f"Starting test_shrink_group_multiple_iterations with world_size={self.world_size}",
        )

        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        _ = self._create_process_group_nccl(store, self.opts(), device_id=device)

        # Track current effective world size throughout shrinking operations
        current_world_size = self.world_size
        log_test_info(self.rank, f"Initial world_size: {current_world_size}")

        # First shrinking: exclude the last rank(s)
        first_exclusion = [self.world_size - 1]
        if self.world_size >= 6:
            first_exclusion.append(
                self.world_size - 2
            )  # Exclude last two ranks for larger sizes

        log_test_info(self.rank, f"First shrinking: excluding ranks {first_exclusion}")

        if self.rank not in first_exclusion:
            # Only non-excluded ranks should call shrink_group
            first_pg = c10d.shrink_group(first_exclusion)
            self.assertIsNotNone(first_pg)
            # IMPORTANT: Update world size after first shrinking
            current_world_size = first_pg.size()
            expected_first_size = self.world_size - len(first_exclusion)
            log_test_info(
                self.rank,
                f"After first shrinking: world_size {self.world_size} -> {current_world_size}",
            )
            self.assertEqual(first_pg.size(), expected_first_size)

            # Second shrinking: exclude another rank from the remaining group
            # Choose a rank that's in the middle range
            if current_world_size >= 3:
                second_exclusion = [
                    current_world_size - 1
                ]  # Exclude the new "last" rank
                log_test_info(
                    self.rank,
                    f"Second shrinking from group of size {current_world_size}: excluding ranks {second_exclusion}",
                )

                if self.rank not in second_exclusion:
                    # Only non-excluded ranks should call shrink_group for second iteration
                    second_pg = c10d.shrink_group(second_exclusion, group=first_pg)
                    self.assertIsNotNone(second_pg)
                    # IMPORTANT: Update world size after second shrinking
                    final_world_size = second_pg.size()
                    expected_final_size = current_world_size - len(second_exclusion)
                    log_test_info(
                        self.rank,
                        f"After second shrinking: world_size {current_world_size} -> {final_world_size}",
                    )
                    self.assertEqual(second_pg.size(), expected_final_size)

                    # Test collective on final group
                    tensor = torch.full((1,), self.rank).to(device)
                    log_test_info(
                        self.rank,
                        f"Performing all_reduce on final group (size {final_world_size}) with tensor: {tensor.item()}",
                    )
                    c10d.all_reduce(tensor, group=second_pg)
                    log_test_info(
                        self.rank,
                        f"Final all_reduce completed, result: {tensor.item()}",
                    )

                    # Calculate expected sum of remaining ranks
                    all_excluded = set(first_exclusion + second_exclusion)
                    remaining_ranks = [
                        r for r in range(self.world_size) if r not in all_excluded
                    ]
                    expected_sum = sum(remaining_ranks)
                    log_test_info(
                        self.rank,
                        f"Remaining ranks: {remaining_ranks}, expected sum: {expected_sum}, actual: {tensor.item()}",
                    )
                    self.assertEqual(tensor.item(), expected_sum)
                    log_test_info(self.rank, "Final verification passed")
                else:
                    log_test_info(
                        self.rank,
                        "This rank excluded in second shrinking, not calling shrink_group",
                    )
            else:
                log_test_info(
                    self.rank, "Skipping second shrinking (remaining group too small)"
                )
        else:
            log_test_info(
                self.rank,
                "This rank excluded in first shrinking, not calling shrink_group",
            )

        log_test_info(self.rank, "Destroying process group")
        dist.destroy_process_group()
        log_test_info(self.rank, "test_shrink_group_multiple_iterations completed")

    # Helper methods for optimized shrink group tests
    def _setup_shrink_test(self, test_suffix, world_size=None, warmup=True):
        """Common setup for shrink group tests."""
        os.environ["TORCH_NCCL_USE_COMM_NONBLOCKING"] = "1"
        world_size = world_size or self.world_size
        store = c10d.FileStore(self.file_name + f"_{test_suffix}", world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=world_size,
            rank=self.rank,
            store=store,
            pg_options=self.opts(),
            device_id=device,
        )
        pg = c10d.distributed_c10d._get_default_group()

        if warmup:
            c10d.all_reduce(torch.ones(1).to(device), group=pg)

        return device, pg

    def _validate_shrunk_group(self, shrunk_pg, expected_size, test_name=""):
        """Validate properties of a shrunk process group."""
        self.assertIsNotNone(
            shrunk_pg, lambda msg: f"{msg}\n{test_name}: shrunk_pg should not be None"
        )
        actual_size = shrunk_pg.size()
        self.assertEqual(
            actual_size,
            expected_size,
            lambda msg: f"{msg}\n{test_name}: group size mismatch",
        )

        new_rank = shrunk_pg.rank()
        self.assertTrue(
            0 <= new_rank < expected_size,
            lambda msg: f"{msg}\n{test_name}: invalid new rank {new_rank}",
        )

        log_test_info(
            self.rank,
            f"{test_name}: world_size {self.world_size} -> {actual_size}, rank {self.rank} -> {new_rank}",
        )
        return new_rank

    def _test_collective_on_shrunk_group(
        self, shrunk_pg, device, ranks_to_exclude, test_name=""
    ):
        """Test collective communication on shrunk group and verify correctness."""
        test_tensor = torch.full((1,), self.rank, device=device, dtype=torch.float32)
        c10d.all_reduce(test_tensor, group=shrunk_pg)

        result = test_tensor.item()
        expected_sum = sum(
            r for r in range(self.world_size) if r not in ranks_to_exclude
        )

        self.assertEqual(
            result,
            expected_sum,
            lambda msg: f"{msg}\n{test_name}: collective result mismatch",
        )
        log_test_info(
            self.rank, f"{test_name}: collective passed ({result} == {expected_sum})"
        )
        return result

    def _shrink_or_destroy(
        self,
        ranks_to_exclude,
        pg,
        device,
        test_name,
        shrink_flags=0,
        with_collective=True,
    ):
        """Run one shrink phase: excluded ranks release the parent (destroy,
        or abort on ``NCCL_SHRINK_ABORT``); survivors shrink, validate,
        optionally run a collective, and destroy the result.
        """
        if self.rank in ranks_to_exclude:
            if shrink_flags & NCCL_SHRINK_ABORT:
                dist.get_backend_impl(pg, torch.device(device)).abort()
            else:
                c10d.destroy_process_group(pg)
            return
        shrunk_pg = c10d.shrink_group(
            ranks_to_exclude, group=pg, shrink_flags=shrink_flags
        )
        expected_size = self.world_size - len(ranks_to_exclude)
        self._validate_shrunk_group(shrunk_pg, expected_size, test_name)
        if with_collective:
            self._test_collective_on_shrunk_group(
                shrunk_pg, device, ranks_to_exclude, test_name
            )
        c10d.destroy_process_group(shrunk_pg)

    def _perform_shrink_test(
        self, ranks_to_exclude, test_name, shrink_flags=0, with_collective=True
    ):
        """One-shot: setup, then shrink the default group."""
        device, pg = self._setup_shrink_test(test_name.lower().replace(" ", "_"))
        self._shrink_or_destroy(
            ranks_to_exclude, pg, device, test_name, shrink_flags, with_collective
        )

    def _get_default_ranks_to_exclude(self):
        """Get default ranks to exclude based on world size."""
        if self.world_size <= 1:
            return []
        return [self.world_size - 1]  # Exclude last rank by default

    @requires_nccl_shrink()
    @requires_world_size(3)
    @xfailIf(TEST_XPU)  # XCCL does not support shrinking: #torch-xpu-ops/5385
    def test_shrink_group_vs_abort_reinit_performance(self):
        """Compare performance of shrink_group vs traditional abort+reinit (simplified for reliability)."""
        log_test_info(self.rank, "=== TEST 1: abort+reinit ===")

        device, pg1 = self._setup_shrink_test("_perf_reinit")
        device_module.synchronize(device)

        # Test 1: Traditional abort + reinit
        start_time = time.perf_counter()
        dist.destroy_process_group()

        device, new_pg = self._setup_shrink_test("perf_shrink_test1")
        reinit_time = time.perf_counter() - start_time

        # Test collective with original rank values for fair comparison (non-blocking mode)
        test_tensor = torch.full((1,), self.rank, device=device, dtype=torch.float32)
        work = c10d.all_reduce(test_tensor, group=new_pg, async_op=True)
        work.wait()

        device_module.synchronize(device)

        # Verify correctness
        expected_sum = sum(r for r in range(self.world_size))
        self.assertEqual(test_tensor.item(), expected_sum, "Reinit collective failed")

        log_test_info(self.rank, f"abort+reinit: {reinit_time:.4f}s")
        dist.destroy_process_group(new_pg)

        # Test 2: shrink_group with NCCL_SHRINK_ABORT
        log_test_info(self.rank, "=== TEST 2: shrink_group ===")

        ranks_to_exclude = [self.world_size - 1]
        is_excluded = self.rank in ranks_to_exclude
        log_test_info(
            self.rank,
            f"Excluding ranks: {ranks_to_exclude}, am_excluded: {is_excluded}",
        )

        device, pg1 = self._setup_shrink_test("perf_shrink_test2")  # Unique suffix

        shrink_time = 0
        if not is_excluded:
            device_module.synchronize(device)  # Ensure accurate timing
            start_time = time.perf_counter()
            shrunk_pg = c10d.shrink_group(
                ranks_to_exclude, shrink_flags=NCCL_SHRINK_ABORT
            )
            c10d.all_reduce(torch.ones(1).to(device), group=shrunk_pg)
            shrink_time = time.perf_counter() - start_time

            # Test collective communication on shrunk group (non-blocking mode)
            test_tensor = torch.full(
                (1,), self.rank, device=device, dtype=torch.float32
            )
            work = c10d.all_reduce(test_tensor, group=shrunk_pg, async_op=True)
            work.wait()

            # Verify correctness
            expected_sum = sum(
                r for r in range(self.world_size) if r not in ranks_to_exclude
            )
            self.assertEqual(
                test_tensor.item(),
                expected_sum,
                "shrink_test: collective result mismatch",
            )

            device_module.synchronize(device)  # Ensure operations complete
            log_test_info(self.rank, f"shrink_group: {shrink_time:.4f}s")
            dist.destroy_process_group()
        else:
            log_test_info(self.rank, "Excluded from shrink test - exiting immediately")
            # Survivors shrink with NCCL_SHRINK_ABORT and abort the parent, so
            # the excluded rank must abort too; destroy here would hang.
            dist.get_backend_impl(pg1, torch.device(device)).abort()
            return

        # Performance analysis (only for participating ranks)
        if shrink_time > 0 and reinit_time > 0:
            speedup = reinit_time / shrink_time
            time_saved = reinit_time - shrink_time

            log_test_info(self.rank, "=== PERFORMANCE RESULTS ===")
            log_test_info(self.rank, f"shrink_group:  {shrink_time:.4f}s")
            log_test_info(self.rank, f"abort+reinit:  {reinit_time:.4f}s")
            log_test_info(self.rank, f"time_saved:    {time_saved:+.4f}s")
            log_test_info(self.rank, f"speedup:       {speedup:.2f}x")

            if speedup > 1.1:
                log_test_success(self.rank, "shrink_group significantly faster")
            elif speedup > 0.9:
                log_test_info(self.rank, "≈ comparable performance")
            else:
                log_test_warning(self.rank, "abort+reinit faster")

        log_test_info(self.rank, "Performance test completed")

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_deterministic_mode_no_break(self):
        torch.use_deterministic_algorithms(True)
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        self._create_process_group_nccl(store, self.opts(), device_id=device)
        tensor = torch.empty(10, 10, device=device)
        dist.all_reduce(tensor)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_init_with_idx(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device_idx = self.local_rank
        dist.init_process_group(
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            device_id=device_idx,
        )
        dist.all_reduce(torch.empty(1, device=torch.device(device_type, device_idx)))
        # Tear down explicitly so the nccl2 watchdog is stopped before
        # interpreter shutdown unloads CUDA (avoids a teardown race).
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_block_current_stream(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)

        t = torch.rand(10, device=device)
        work = pg.allreduce(t)
        work.block_current_stream()

        device_module.current_stream().synchronize()
        work.wait()
        torch.accelerator.synchronize()

    @requires_nccl_version(
        (2, 29, 7), "Need NCCL 2.29.7+ for backend.suspend and backend.memory_stats"
    )
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support suspend/resume: #torch-xpu-ops/5385
    def test_suspend(self):
        """Test that suspend can be called on the NCCL backend."""
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)

        # Run a large collective to cause NCCL to allocate internal memory
        dist.all_reduce(torch.zeros(1024 * 1024 * 512, device=device))

        backend = pg._get_backend(device)
        backend.suspend()
        # Confirm that the memory is suspended
        stats = backend.memory_stats()
        self.assertEqual(stats["suspended"], 1)

    @requires_nccl_version(
        (2, 29, 7), "Need NCCL 2.29.7+ for backend.memory_stats / ncclCommMemStats"
    )
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support getMemoryStats: #torch-xpu-ops/5385
    def test_get_memory_stats(self):
        """Test that get_memory_stats returns a dict of memory stats."""
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)

        # Run a large collective to cause NCCL to allocate internal memory
        dist.all_reduce(torch.zeros(1024 * 1024 * 512, device=device))

        backend = pg._get_backend(device)
        stats = backend.memory_stats()
        self.assertIsInstance(stats, dict)
        for key in ("suspend", "suspended", "persist", "total"):
            self.assertIn(key, stats)
        print(stats)

    @requires_nccl_version(
        (2, 29, 7),
        "Need NCCL 2.29.7+ for backend.resume, backend.suspend and backend.memory_stats",
    )
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL does not support suspend/resume: #torch-xpu-ops/5385
    def test_resume(self):
        """Test the full suspend/resume cycle with collectives."""
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        backend = pg._get_backend(device)

        # Run a large collective to cause NCCL to allocate internal memory
        dist.all_reduce(torch.zeros(1024 * 1024 * 512, device=device))

        # Suspend (release memory)
        backend.suspend()
        # Resume
        backend.resume()
        # Confirm that the memory is resumed
        stats = backend.memory_stats()
        self.assertEqual(stats["suspended"], 0)

        # Run a collective to verify the communicator still works
        tensor = torch.ones(1024, device=device, dtype=torch.float32)
        dist.all_reduce(tensor)
        expected = torch.full(
            (1024,), self.world_size, device=device, dtype=torch.float32
        )
        self.assertEqual(tensor, expected)


class DistributedDataParallelTest(
    test_c10d_common.CommonDistributedDataParallelTest, MultiProcessTestCase
):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def _get_process_group(self):
        store = self._get_store()
        c10d.init_process_group(
            NCCL_BACKEND, store=store, rank=self.rank, world_size=self.world_size
        )
        return c10d.distributed_c10d._get_default_group()

    def _test_nccl_backend(
        self, devices, device_ids, multi_device=False, gradient_as_bucket_view=False
    ):
        process_group = self._get_process_group()
        self._test_ddp_with_process_group(
            process_group, devices, device_ids, multi_device, gradient_as_bucket_view
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_complex_params_and_grads(self):
        # test ddp with complex parameters and gradients
        process_group = self._get_process_group()
        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        device = torch.device(f"{device_type}:{device_id}")

        torch.manual_seed(42 + self.rank)
        model = nn.Sequential(
            nn.Linear(4, 8, dtype=torch.cfloat),
            nn.Linear(8, 2, dtype=torch.cfloat),
        ).to(device)

        torch.manual_seed(42 + self.rank)
        ref_model = nn.Sequential(
            nn.Linear(4, 8, dtype=torch.cfloat),
            nn.Linear(8, 2, dtype=torch.cfloat),
        ).to(device)

        # 0.001 forces tiny buckets, creating multiple buckets, stress-testing bucketing
        ddp_model = DistributedDataParallel(
            model,
            device_ids=[device_id],
            process_group=process_group,
            bucket_cap_mb=0.001,
        )

        torch.manual_seed(100)
        batch_size = 16
        input_dim = 4
        output_dim = 2

        x = torch.randn(batch_size, input_dim, dtype=torch.cfloat, device=device)
        y = torch.randn(batch_size, output_dim, dtype=torch.cfloat, device=device)

        optimizer_ddp = torch.optim.SGD(ddp_model.parameters(), lr=0.01)
        optimizer_ref = torch.optim.SGD(ref_model.parameters(), lr=0.01)

        for iteration in range(5):
            optimizer_ddp.zero_grad()
            output_ddp = ddp_model(x)
            loss_ddp = torch.mean(torch.abs(output_ddp - y) ** 2)
            loss_ddp.backward()

            optimizer_ref.zero_grad()
            with torch.no_grad():
                for p_ddp, p_ref in zip(ddp_model.parameters(), ref_model.parameters()):
                    p_ref.copy_(p_ddp)

            output_ref = ref_model(x)
            loss_ref = torch.mean(torch.abs(output_ref - y) ** 2)
            loss_ref.backward()

            for param in ref_model.parameters():
                if param.grad is not None:
                    dist.all_reduce(
                        param.grad.data, op=dist.ReduceOp.SUM, group=process_group
                    )
                    param.grad.data /= self.world_size

            for name, (p_ddp, p_ref) in enumerate(
                zip(ddp_model.parameters(), ref_model.parameters())
            ):
                self.assertIsNotNone(
                    p_ddp.grad,
                    lambda msg: f"{msg}\nDDP gradient is None at iteration {iteration}, param {name}",
                )

                self.assertIsNotNone(
                    p_ref.grad,
                    lambda msg: f"{msg}\nReference gradient is None at iteration {iteration}, param {name}",
                )

                self.assertTrue(
                    p_ddp.grad.is_complex(),
                    lambda msg: f"{msg}\nDDP gradient lost complex dtype at iteration {iteration}, param {name}",
                )

                self.assertTrue(
                    p_ref.grad.is_complex(),
                    lambda msg: f"{msg}\nReference gradient lost complex dtype at iteration {iteration}, param {name}",
                )

                self.assertFalse(
                    torch.allclose(p_ddp.grad.imag, torch.zeros_like(p_ddp.grad.imag)),
                    lambda msg: f"{msg}\nDDP imaginary gradient is all zeros at iteration {iteration}, param {name}! "
                    f"This indicates the complex gradient bug.",
                )

                self.assertTrue(
                    torch.allclose(
                        p_ddp.grad.real, p_ref.grad.real, rtol=1e-5, atol=1e-5
                    ),
                    lambda msg: f"{msg}\nReal gradient mismatch at iteration {iteration}, param {name}\n"
                    f"DDP real: {p_ddp.grad.real.mean():.6f}, "
                    f"Ref real: {p_ref.grad.real.mean():.6f}",
                )

                self.assertTrue(
                    torch.allclose(
                        p_ddp.grad.imag, p_ref.grad.imag, rtol=1e-5, atol=1e-5
                    ),
                    lambda msg: f"{msg}\nImaginary gradient mismatch at iteration {iteration}, param {name}\n"
                    f"DDP imag: {p_ddp.grad.imag.mean():.6f}, "
                    f"Ref imag: {p_ref.grad.imag.mean():.6f}",
                )

            optimizer_ddp.step()
            optimizer_ref.step()

        for p_ddp, p_ref in zip(ddp_model.parameters(), ref_model.parameters()):
            self.assertTrue(
                torch.allclose(p_ddp, p_ref, rtol=1e-4, atol=1e-4),
                "Final model parameters don't match after training",
            )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_mixed_real_and_complex_params(self):
        # test ddp with mixed real and complex parameters and gradients
        process_group = self._get_process_group()
        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        device = torch.device(f"{device_type}:{device_id}")

        class MixedModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.complex_fc = nn.Linear(4, 4, dtype=torch.cfloat)
                self.real_fc = nn.Linear(4, 4, dtype=torch.float32)
                self.final_fc = nn.Linear(4, 2, dtype=torch.cfloat)

            def forward(self, x_complex, x_real):
                complex_branch = self.complex_fc(x_complex)
                real_branch = self.real_fc(x_real)
                real_as_complex = torch.complex(
                    real_branch, torch.zeros_like(real_branch)
                )
                return self.final_fc(complex_branch + real_as_complex)

        torch.manual_seed(42 + self.rank)
        model = MixedModule().to(device)
        ref_model = MixedModule().to(device)

        # 100 forces large bucket, forcing the BucketKey mechanism to segregate buckets, testing bucket segregation by dtype
        ddp_model = DistributedDataParallel(
            model,
            device_ids=[device_id],
            process_group=process_group,
            bucket_cap_mb=100,
        )

        optimizer_ddp = torch.optim.SGD(ddp_model.parameters(), lr=0.01)
        optimizer_ref = torch.optim.SGD(ref_model.parameters(), lr=0.01)

        torch.manual_seed(100)
        x_complex = torch.randn(8, 4, dtype=torch.cfloat, device=device)
        x_real = torch.randn(8, 4, dtype=torch.float32, device=device)
        target = torch.randn(8, 2, dtype=torch.cfloat, device=device)

        for iteration in range(5):
            optimizer_ddp.zero_grad()
            loss_ddp = torch.mean(torch.abs(ddp_model(x_complex, x_real) - target) ** 2)
            loss_ddp.backward()

            optimizer_ref.zero_grad()
            with torch.no_grad():
                for p_ddp, p_ref in zip(ddp_model.parameters(), ref_model.parameters()):
                    p_ref.copy_(p_ddp)
            loss_ref = torch.mean(torch.abs(ref_model(x_complex, x_real) - target) ** 2)
            loss_ref.backward()
            for param in ref_model.parameters(5):
                if param.grad is not None and param.grad.is_floating_point():
                    dist.all_reduce(
                        param.grad.data,
                        op=dist.ReduceOp.SUM,
                        group=process_group,
                    )
                    param.grad.data /= self.world_size

            for name, (p_ddp, p_ref) in enumerate(
                zip(ddp_model.parameters(), ref_model.parameters())
            ):
                self.assertIsNotNone(
                    p_ddp.grad,
                    lambda msg: f"{msg}\nDDP gradient is None at iteration {iteration}, param {name}",
                )
                self.assertIsNotNone(
                    p_ref.grad,
                    lambda msg: f"{msg}\nReference gradient is None at iteration {iteration}, param {name}",
                )

                self.assertTrue(
                    p_ddp.grad.is_complex() == p_ref.grad.is_complex(),
                    lambda msg: f"{msg}\nGradient dtype mismatch at iteration {iteration}, param {name}",
                )

                if p_ddp.grad.is_complex():
                    self.assertFalse(
                        torch.allclose(
                            p_ddp.grad.imag, torch.zeros_like(p_ddp.grad.imag)
                        ),
                        lambda msg: f"{msg}\nDDP imaginary gradient is all zeros at iteration {iteration}, param {name}",
                    )
                    self.assertTrue(
                        torch.allclose(
                            p_ddp.grad.real, p_ref.grad.real, rtol=1e-5, atol=1e-5
                        ),
                        lambda msg: f"{msg}\nReal gradient mismatch at iteration {iteration}, param {name}",
                    )
                    self.assertTrue(
                        torch.allclose(
                            p_ddp.grad.imag, p_ref.grad.imag, rtol=1e-5, atol=1e-5
                        ),
                        lambda msg: f"{msg}\nImaginary gradient mismatch at iteration {iteration}, param {name}",
                    )
                else:
                    self.assertTrue(
                        torch.allclose(p_ddp.grad, p_ref.grad, rtol=1e-5, atol=1e-5),
                        lambda msg: f"{msg}\nReal gradient mismatch at iteration {iteration}, param {name}",
                    )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # constructs ProcessGroupNCCL directly: #torch-xpu-ops/5385
    def test_nccl_propagate_error_reason(self):
        # Need to use TORCH_NCCL_BLOCKING_WAIT and not ASYNC_ERROR_HANDLING,
        # otherwise process will be taken down and we can't check for errors.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        os.environ[f"{BACKEND_ENV_PREFIX}_BLOCKING_WAIT"] = "1"
        # Need to disable TORCH_NCCL_DUMP_ON_TIMEOUT otherwise this test times out
        os.environ[f"{FR_ENV_PREFIX}_DUMP_ON_TIMEOUT"] = "0"
        store = c10d.FileStore(self.file_name, self.world_size)
        # provide sufficient timeout to initialize NCCL comm.
        pg = c10d.ProcessGroupNCCL(
            store, self.rank, self.world_size, timeout=timedelta(seconds=15)
        )
        pg_gloo = c10d.ProcessGroupGloo(store, self.rank, self.world_size)
        pg.barrier().wait(timedelta(seconds=5))
        # Simulate stuckness in rank 0.
        if self.rank == 0:
            pg_gloo.barrier().wait()
        inp = torch.ones(1).to(f"{device_type}:{self.local_rank}")

        if self.rank != 0:
            # Time out due to rank 0 not calling into allreduce.
            with self.assertRaises(dist.DistBackendError):
                pg.allreduce([inp]).wait(timedelta(milliseconds=1))

            # Now when nonzero rank attempts to use communicator, original failure reason should be logged.
            try:
                pg.allreduce(
                    [torch.ones(2).to(f"{device_type}:{self.local_rank}")]
                ).wait()
            except dist.DistBackendError as e:
                self.assertTrue("aborted" in str(e))
            else:
                self.fail("Expected error to be raised!")

            # Unblock rank 0
            pg_gloo.barrier().wait()

        # TODO: We can also test that if rank 0 attempts to use the communicator,
        # then we should error out with the info that it was aborted due to
        # timeout on another rank. Although this would only be the case after
        # the watchdog has run on the rank, and there is no reliable way
        # to confirm it has run.

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(2)
    def test_nccl_backend_multi_device_ids_not_allowed(self):
        int_devices = list(range(torch.accelerator.device_count()))
        devices = [torch.device(device_type + ":" + str(i)) for i in int_devices]
        with self.assertRaisesRegex(
            ValueError, "device_ids can only be None or contain a single element."
        ):
            self._test_nccl_backend(devices, int_devices)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nccl_backend_single_device_module_device_ids_None(self):
        self._test_nccl_backend(None, None)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nccl_backend_single_device_module_empty_device_ids(self):
        # This tests the backward compatibility of accepting an empty list as `device_ids`,
        # although we no longer document this in favor of the default value of `None`,
        # which is consistent with multi-device modules and CPU modules.
        self._test_nccl_backend(None, [])

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(4)
    def test_nccl_backend_multi_device_module_device_ids_None(self):
        int_devices = gpus_for_rank(self.local_world_size)[self.local_rank][:2]
        devices = [torch.device(device_type + ":" + str(i)) for i in int_devices]
        self._test_nccl_backend(devices, None, multi_device=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nccl_backend_1gpu_module_device_ids_integer_list(self):
        int_devices = gpus_for_rank(self.local_world_size)[self.local_rank][:1]
        devices = [torch.device(device_type + ":" + str(i)) for i in int_devices]
        self._test_nccl_backend(devices, int_devices)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nccl_backend_1gpu_module_device_ids_torch_device_list(self):
        int_devices = gpus_for_rank(self.local_world_size)[self.local_rank][:1]
        devices = [torch.device(device_type + ":" + str(i)) for i in int_devices]
        self._test_nccl_backend(devices, devices)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(4)
    def test_nccl_backend_2gpu_module(self):
        int_devices = gpus_for_rank(self.local_world_size)[self.local_rank][:2]
        devices = [torch.device(device_type + ":" + str(i)) for i in int_devices]
        self._test_nccl_backend(devices, None, multi_device=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(8)
    def test_nccl_backend_4gpu_module(self):
        int_devices = gpus_for_rank(self.local_world_size)[self.local_rank][:4]
        devices = [torch.device(device_type + ":" + str(i)) for i in int_devices]
        self._test_nccl_backend(devices, None, multi_device=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(4)
    def test_ddp_multi_device_module_config(self):
        gpus = gpus_for_rank(self.local_world_size)[self.local_rank]

        self.assertTrue(len(gpus) >= 2, "expecting at least 2 gpus per process")

        process_group = self._get_process_group()

        gpus = gpus[:2]
        model = DoubleGpuNet(gpus)

        with self.assertRaisesRegex(
            ValueError,
            "DistributedDataParallel device_ids and output_device arguments only work with "
            "single-device/multiple-device GPU modules or CPU modules",
        ):
            DistributedDataParallel(
                model, output_device=gpus[1], process_group=process_group
            )

        with self.assertRaisesRegex(
            ValueError, "device_ids can only be None or contain a single element."
        ):
            DistributedDataParallel(model, device_ids=gpus, process_group=process_group)

        with self.assertRaisesRegex(
            ValueError, "input module must be on the same type of devices"
        ):
            model.fc1 = model.fc1.cpu()
            DistributedDataParallel(model, process_group=process_group)

        model = model.cpu()
        with self.assertRaisesRegex(
            ValueError, "device_ids can only be None or contain a single element."
        ):
            DistributedDataParallel(model, device_ids=gpus, process_group=process_group)

    def _test_fp16(self, gradient_as_bucket_view=False):
        process_group = self._get_process_group()

        gpus = gpus_for_rank(self.local_world_size)[self.local_rank]
        model = nn.Linear(1, 1, bias=False).to(f"{device_type}:{gpus[0]}").half()
        nn.init.constant_(model.weight, 1)
        ddp_model = DistributedDataParallel(
            model,
            device_ids=[gpus[0]],
            process_group=process_group,
            bucket_cap_mb=0.001,
            gradient_as_bucket_view=gradient_as_bucket_view,
        )

        # Input 2**15, so that the gradients will overflow with a
        # world_size of 2, unless we normalize the gradient by the
        # world_size before the reduction
        input = torch.tensor([[2**15]]).to(f"{device_type}:{gpus[0]}").half()

        # Step model
        ddp_model.train()
        output = ddp_model(input)
        loss = output.sum()
        loss.backward()

        self.assertFalse(any(torch.isinf(p.grad).any() for p in ddp_model.parameters()))

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_fp16(self):
        self._test_fp16()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_fp16_grad_is_view(self):
        self._test_fp16(gradient_as_bucket_view=True)

    def _test_arbitrary_forward_return_value(self, gradient_as_bucket_view=False):
        """
        Note: this test can be sped up by only running it on a CPU module
        once DistributedDataParallel supports them.
        """
        process_group = self._get_process_group()

        class ForwardReturnValueModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.fc2 = nn.Linear(10, 4, bias=False)
                self.fc3 = nn.Linear(4, 4, bias=False)
                self.relu = nn.ReLU()

            def forward(self, x, fn):
                x = self.relu(self.fc1(x))
                x = self.relu(self.fc2(x))
                # The first softmax does NOT include fc3 in its autograd graph
                # whereas the second softmax DOES. If we pass only the first
                # tensor we see in the output to the reducer, it marks the
                # gradient for fc3 as ready (because it doesn't show up). If
                # downstream uses of this return value choose to differentiate
                # against the second output tensor, it would still receive a
                # gradient and a callback for this tensor, resulting in a crash.
                return fn(
                    F.softmax(x, dim=1),
                    F.softmax(self.fc3(x), dim=1),
                )

        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        model = DistributedDataParallel(
            ForwardReturnValueModule().float().to(device_id),
            device_ids=[device_id],
            process_group=process_group,
            gradient_as_bucket_view=gradient_as_bucket_view,
        )

        batch_size = 4
        criterion = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.float)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)]).to(
            device_id
        )

        # Always run "backward" to ensure the reducer is called by autograd.
        # If we don't correctly capture the output tensors from the return value,
        # the reducer won't see a hook for the unused parameter, and throw an error.
        # The correct capture is what we're testing in this function.
        def test(box, unbox):
            output = model(input, fn=box)
            loss = criterion(unbox(output), target)
            loss.backward()

        # Test with identity return value
        test(
            box=lambda x, y: (x, y),
            unbox=lambda obj: obj[1],
        )

        # Test with list return value
        test(
            box=lambda x, y: ["foo", x, "bar", y],
            unbox=lambda obj: obj[3],
        )

        # Test with tuple return value
        test(
            box=lambda x, y: ("foo", x, "bar", y),
            unbox=lambda obj: obj[3],
        )

        # Test with dict return value
        test(
            box=lambda x, y: {"foo": "bar", "a": x, "b": y},
            unbox=lambda obj: obj["b"],
        )

        # Test with list with dict return value
        test(
            box=lambda x, y: ["foo", "bar", {"a": x, "b": y}],
            unbox=lambda obj: obj[2]["b"],
        )

        # Test with dict with list return value
        test(
            box=lambda x, y: {"foo": "bar", "list": [0, x, 1, y]},
            unbox=lambda obj: obj["list"][3],
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_arbitrary_forward_return_value(self):
        self._test_arbitrary_forward_return_value()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_arbitrary_forward_return_value_grad_is_view(self):
        self._test_arbitrary_forward_return_value(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_with_lazy_parameters(self):
        process_group = self._get_process_group()
        with self.assertRaisesRegex(
            RuntimeError, "Modules with uninitialized parameters"
        ):
            DistributedDataParallel(
                torch.nn.LazyLinear(10), process_group=process_group
            )

    def _test_find_unused_parameters_kwarg(self, gradient_as_bucket_view=False):
        """
        Note: this test can be sped up by only running it on a CPU module
        once DistributedDataParallel supports them.
        """
        device_module.set_device(self.local_rank)
        dist.init_process_group(
            backend=NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            init_method=f"file://{self.file_name}",
        )
        process_group = c10d.distributed_c10d._get_default_group()

        class FindUnusedParametersModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.fc2 = nn.Linear(10, 4, bias=False)
                self.fc3 = nn.Linear(4, 4, bias=False)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.relu(self.fc2(x))
                # Return the fc3 module so that the caller can invoke it
                # outside of the forward function. While this is bad practice,
                # we can use it to trigger a reducer error.
                return (F.softmax(x, dim=1), self.fc3)

        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        batch_size = 4
        criterion = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.float)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)]).to(
            device_id
        )

        ddp_model = None

        def test_find_unused_parameters(
            find_unused_parameters, test_default=False, gradient_as_bucket_view=False
        ):
            if test_default:
                model = DistributedDataParallel(
                    FindUnusedParametersModule().float().to(device_id),
                    device_ids=[device_id],
                    process_group=process_group,
                    gradient_as_bucket_view=gradient_as_bucket_view,
                )
            else:
                model = DistributedDataParallel(
                    FindUnusedParametersModule().float().to(device_id),
                    device_ids=[device_id],
                    process_group=process_group,
                    find_unused_parameters=find_unused_parameters,
                    gradient_as_bucket_view=gradient_as_bucket_view,
                )
            nonlocal ddp_model
            ddp_model = model

            output, fc3 = model(input)
            output = fc3(output)
            loss = criterion(output, target)
            loss.backward()

        # First test that finding unused params under these conditions is to
        # trigger an error when `backward` is called (because fc3 is an unused
        # parameter and will therefore be marked ready twice).
        try:
            test_find_unused_parameters(
                True, gradient_as_bucket_view=gradient_as_bucket_view
            )
        except Exception as ex:
            self.assertTrue(
                str(ex).startswith(
                    "Expected to mark a variable ready only once.",
                )
            )
            unused_index = 2
            unused_index_str = f"Parameter at index {unused_index}"
            model = ddp_model.module
            for module_name, module in model.named_modules():
                if module == model.fc3:
                    for parameter_name, _ in module.named_parameters(recurse=False):
                        unused_fqn = f"{module_name}.{parameter_name}"
                        # Only one such parameter in model.fc3, since bias=False
                        break

            if dist.get_debug_level() != dist.DebugLevel.OFF:
                unused_index_str += f" with name {unused_fqn}"

            self.assertTrue(unused_index_str in str(ex))
        else:
            self.fail("Expected exception")

        dist.barrier(process_group)

        # Then test that the default behavior can be overridden by setting
        # `find_unused_parameters=False`.
        try:
            test_find_unused_parameters(
                False, gradient_as_bucket_view=gradient_as_bucket_view
            )
        except Exception as ex:
            self.fail(f"Unexpected exception: {ex}")

        # Test find_unused_parameters defaults to False
        try:
            test_find_unused_parameters(
                True, test_default=True, gradient_as_bucket_view=gradient_as_bucket_view
            )
        except Exception as ex:
            self.fail(f"Unexpected exception: {ex}")

    # TODO: Combine the following tests once https://github.com/pytorch/pytorch/issues/55967
    # is resolved.
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["DETAIL"])
    def test_find_unused_parameters_kwarg_debug_detail(self):
        self._test_find_unused_parameters_kwarg()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["INFO"])
    def test_find_unused_parameters_kwarg_debug_info(self):
        self._test_find_unused_parameters_kwarg()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["OFF"])
    def test_find_unused_parameters_kwarg_debug_off(self):
        self._test_find_unused_parameters_kwarg()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["DETAIL"])
    def test_find_unused_parameters_kwarg_grad_is_view_debug_detail(self):
        self._test_find_unused_parameters_kwarg(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["INFO"])
    def test_find_unused_parameters_kwarg_grad_is_view_debug_info(self):
        self._test_find_unused_parameters_kwarg(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["OFF"])
    def test_find_unused_parameters_kwarg_grad_is_view_debug_off(self):
        self._test_find_unused_parameters_kwarg(gradient_as_bucket_view=True)

    def _test_multiple_outputs_multiple_backward(self, gradient_as_bucket_view=False):
        """
        Note: this test can be sped up by only running it on a CPU module
        once DistributedDataParallel supports them.
        """
        process_group = self._get_process_group()

        class MultipleOutputModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()

                def define_module():
                    return nn.Sequential(
                        nn.Linear(2, 10, bias=False),
                        nn.ReLU(),
                        nn.Linear(10, 4, bias=False),
                        nn.ReLU(),
                    )

                self.module0 = define_module()
                self.module1 = define_module()

            def forward(self, x):
                return (
                    F.softmax(self.module0(x), dim=1),
                    F.softmax(self.module1(x), dim=1),
                )

        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        model = DistributedDataParallel(
            MultipleOutputModule().float().to(device_id),
            device_ids=[device_id],
            process_group=process_group,
            gradient_as_bucket_view=gradient_as_bucket_view,
        )

        batch_size = 4
        criterion = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.float)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)]).to(
            device_id
        )

        # Compute loss and gradients for both outputs
        output1, output2 = model(input)
        loss1 = criterion(output1, target)
        loss1.backward()
        loss2 = criterion(output2, target)
        loss2.backward()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_multiple_outputs_multiple_backward(self):
        self._test_multiple_outputs_multiple_backward()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_multiple_outputs_multiple_backward_grad_is_view(self):
        self._test_multiple_outputs_multiple_backward(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_no_grad(self):
        """
        Note: this test can be sped up by only running it on a CPU module
        once DistributedDataParallel supports them.
        """
        process_group = self._get_process_group()

        class NoGradModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.fc2 = nn.Linear(10, 4, bias=False)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.relu(self.fc2(x))
                return F.softmax(x, dim=1)

        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        model = DistributedDataParallel(
            NoGradModule().float().to(device_id),
            device_ids=[device_id],
            process_group=process_group,
        )

        batch_size = 4
        input = torch.rand([batch_size, 2], dtype=torch.float)

        def check_no_grads():
            for p in model.parameters():
                self.assertTrue(p.requires_grad)
                self.assertIsNone(p.grad)

        # After initialization, no parameter has their gradient set.
        check_no_grads()

        # Run `forward` function with torch.no_grad()
        with torch.no_grad():
            output = model(input)
            self.assertTrue(isinstance(output, torch.Tensor))

        # No parameter should have their gradient set.
        check_no_grads()

    def _test_accumulate_gradients_module(self, gradient_as_bucket_view=False):
        # This is NOT the recommended way to implement accumulating grads, but
        # we would like to make sure DDP does not mess up with the underlying
        # module.
        int_devices = gpus_for_rank(self.local_world_size)[self.local_rank][:1]
        devices = [torch.device(device_type + ":" + str(i)) for i in int_devices]
        process_group = self._get_process_group()
        global_batch_size = self.world_size

        model, ddp_model, input, target = self._prepare_single_device_module(
            process_group, devices, devices, global_batch_size, gradient_as_bucket_view
        )

        def step_model(model, input, target):
            model.train()
            output = model(input)
            loss = F.mse_loss(output, target.to(output.device))
            loss.backward()

        # ensure accumulate grads works with no_grad
        with torch.no_grad():
            ddp_model.train()
            ddp_model.module(input)

        # Check two model parameters over 4 iterations.
        # Use 4 iterations because we alternate between reducing and
        # not reducing and want to make sure we switch both ways.
        for iteration in range(4):
            step_model(model, input, target)

            if iteration % 2 == 0:
                # Skip gradients sync without calling prepare_for_backward
                step_model(
                    ddp_model.module,
                    input[self.rank : (self.rank + 1)],
                    target[self.rank : (self.rank + 1)],
                )
                for i, j in zip(model.parameters(), ddp_model.parameters()):
                    self.assertNotEqual(i.grad, j.grad)
            else:
                step_model(
                    ddp_model,
                    input[self.rank : (self.rank + 1)],
                    target[self.rank : (self.rank + 1)],
                )
                for i, j in zip(model.parameters(), ddp_model.parameters()):
                    self.assertEqual(i.grad, j.grad, rtol=1.3e-06, atol=5e-5)

            # Shuffle the input so that DDP input is different
            torch.manual_seed(1337 + iteration)
            input = input[torch.randperm(global_batch_size)]

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_accumulate_gradients_module(self):
        self._test_accumulate_gradients_module()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_accumulate_gradients_module_with_grad_is_view(self):
        self._test_accumulate_gradients_module(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_failure_recovery(self):
        process_group = self._get_process_group()

        # need to create a separate file for the recovered FileStore, because
        # the original one will be deleted when destructing the first FileStore.
        recovery_filename = self.file_name + "_recovery"

        if self.rank == 0:
            # the file will be deleted by the recovered FileStore
            open(recovery_filename, "w").close()

        # not necessary to run barrier here, as DDP will synchronize

        class TestModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(2, 10, bias=False)
                self.fc2 = nn.Linear(10, 4, bias=False)
                self.relu = nn.ReLU()

            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.relu(self.fc2(x))
                return F.softmax(x, dim=1)

        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        model = TestModel().float().to(device_id)
        ddp = DistributedDataParallel(
            model,
            device_ids=[device_id],
            process_group=process_group,
        )

        batch_size = 4
        criterion = nn.CrossEntropyLoss()
        input = torch.rand([batch_size, 2], dtype=torch.float)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)]).to(
            device_id
        )

        for _ in range(6):
            output = ddp(input)
            loss = criterion(output, target)
            loss.backward()

        del ddp
        c10d.destroy_process_group(process_group)

        store = c10d.FileStore(recovery_filename, self.world_size)
        c10d.init_process_group(
            NCCL_BACKEND, store=store, rank=self.rank, world_size=self.world_size
        )
        process_group = c10d.distributed_c10d._get_default_group()
        ddp = DistributedDataParallel(
            model,
            device_ids=[device_id],
            process_group=process_group,
        )

        input = torch.rand([batch_size, 2], dtype=torch.float)
        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)]).to(
            device_id
        )
        for _ in range(6):
            output = ddp(input)
            loss = criterion(output, target)
            loss.backward()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_pass_default_pg(self):
        dist.init_process_group(
            NCCL_BACKEND,
            init_method=f"file://{self.file_name}",
            world_size=self.world_size,
            rank=self.rank,
        )

        default_pg = c10d.distributed_c10d._get_default_group()
        dist.destroy_process_group(default_pg)
        self.assertFalse(dist.is_initialized())

    def _test_grad_layout(self, replica_devices, layer_devs, local_batch_size):
        process_group = self._get_process_group()

        global_batch_size = local_batch_size * self.world_size

        # Carry out some trials with small buckets and some with big buckets.
        bucketsizes = (0.000001, 25)
        # Tuples of lists.  Each list describes per-layer characteristics for one trial.
        layer_formats = (
            [torch.contiguous_format] * 4,
            [torch.channels_last] * 2 + [torch.contiguous_format] * 2,
            [torch.channels_last] * 4,
        )
        layer_dtypes = (
            [torch.float] * 4,
            [torch.float] * 2 + [torch.half] * 2,
            [torch.half] * 4,
        )

        input_dev = layer_devs[0] if isinstance(layer_devs, list) else layer_devs
        target_dev = layer_devs[-1] if isinstance(layer_devs, list) else layer_devs
        input = torch.randn(
            (global_batch_size, 8, 8, 8), device=input_dev, dtype=torch.float
        )
        target = torch.randn(
            (global_batch_size, 8, 4, 4), device=target_dev, dtype=torch.float
        )
        local_batch_start = self.rank * local_batch_size
        local_batch_end = (self.rank + 1) * local_batch_size

        # Reducer.cpp sneakily creates one "initial bucket" that ignores the "bucket_cap_mb"
        # argument.  The following makes sure the initial bucket also complies.
        @contextmanager
        def first_bucket_size(ddp_bucket_mb):
            old_DEFAULT_FIRST_BUCKET_BYTES = dist._DEFAULT_FIRST_BUCKET_BYTES
            dist._DEFAULT_FIRST_BUCKET_BYTES = int(ddp_bucket_mb * 1.0e6)
            try:
                yield
            finally:
                dist._DEFAULT_FIRST_BUCKET_BYTES = old_DEFAULT_FIRST_BUCKET_BYTES

        with torch.backends.cudnn.flags(
            enabled=True, deterministic=True, benchmark=False
        ):
            for formats, dtypes, bucketsize in product(
                layer_formats, layer_dtypes, bucketsizes
            ):
                with first_bucket_size(bucketsize):
                    model_msg = f"rank = {self.rank} formats = {formats} dtypes = {dtypes} bucketsize = {bucketsize} "
                    try:
                        m = ConvNet(layer_devs, formats, dtypes)
                        m_ddp = DistributedDataParallel(
                            copy.deepcopy(m),
                            device_ids=replica_devices,
                            process_group=process_group,
                            bucket_cap_mb=bucketsize,
                        )
                        opt = torch.optim.SGD(m.parameters(), lr=0.1)
                        opt_ddp = torch.optim.SGD(m_ddp.parameters(), lr=0.1)
                        has_half = any(p.dtype is torch.half for p in m.parameters())
                        tol = 3.0e-3 if has_half else 1.0e-5
                        if has_half and TEST_WITH_ROCM and isRocmArchAnyOf(MI200_ARCH):
                            # MIOpen picks fp16 implicit-GEMM group conv solvers on
                            # gfx90a that lose intermediate precision, and the DDP vs
                            # full-batch accumulation order difference amplifies it.
                            # https://github.com/ROCm/rocm-libraries/issues/11938
                            tol = 8.0e-3
                    except BaseException:
                        # Prints case-specific debugging info to narrow down failing case.
                        print(
                            "Caught exception during model creation for " + model_msg,
                            flush=True,
                        )
                        raise
                    # 3 iters:  First iter creates grads, second iter retests after rebucketing,
                    # third iter tries zeroed grads.
                    for it in range(3):
                        iter_msg = f"iter = {it} " + model_msg
                        named_msg = iter_msg
                        try:
                            F.mse_loss(m(input).float(), target).backward()
                            F.mse_loss(
                                m_ddp(input[local_batch_start:local_batch_end]).float(),
                                target[local_batch_start:local_batch_end],
                            ).backward()
                            for i, ((layer_name, m_child), m_ddp_child) in enumerate(
                                zip(m.named_children(), m_ddp.module.children())
                            ):
                                named_msg = layer_name + ".weight" + " " + iter_msg
                                self.assertTrue(
                                    m_child.weight.grad.is_contiguous(
                                        memory_format=formats[i]
                                    ),
                                    named_msg,
                                )
                                self.assertTrue(
                                    m_ddp_child.weight.grad.is_contiguous(
                                        memory_format=formats[i]
                                    ),
                                    named_msg,
                                )
                                for (param_name, p), p_ddp in zip(
                                    m_child.named_parameters(),
                                    m_ddp_child.parameters(),
                                ):
                                    named_msg = (
                                        layer_name + "." + param_name + " " + iter_msg
                                    )
                                    self.assertEqual(
                                        p.grad, p_ddp.grad, rtol=tol, atol=tol
                                    )
                            opt.step()
                            opt_ddp.step()
                            if it == 0:
                                for p, p_ddp in zip(m.parameters(), m_ddp.parameters()):
                                    p.grad = None
                                    p_ddp.grad = None
                            else:
                                m.zero_grad()
                                m_ddp.zero_grad()
                        except BaseException:
                            # Makes sure we still get info if an error occurred somewhere other than the asserts.
                            print(
                                "Caught exception during iterations at " + named_msg,
                                flush=True,
                            )
                            raise

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_grad_layout_1devicemodule_1replicaperprocess(self):
        dev0 = torch.device(
            device_type
            + ":"
            + str(gpus_for_rank(self.local_world_size)[self.local_rank][0])
        )
        # Tells DDP to use just one device.
        replica_devices = [dev0]
        # Tells _test_grad_layout to construct ConvNet with all layers on this process's first assigned device.
        layer_devs = dev0
        local_batch_size = 16
        self._test_grad_layout(replica_devices, layer_devs, local_batch_size)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(4)
    def test_grad_layout_2devicemodule(self):
        int_devices = gpus_for_rank(self.local_world_size)[self.local_rank][:2]
        dev0 = torch.device(device_type + ":" + str(int_devices[0]))
        dev1 = torch.device(device_type + ":" + str(int_devices[1]))
        # DDP's default behavior for a multi-device module is "don't replicate."
        replica_devices = None
        # Tells _test_grad_layout to constructs this process's ConvNet on 2 devices, with 2 layers on each device.
        layer_devs = [dev0] * 2 + [dev1] * 2
        local_batch_size = 16
        self._test_grad_layout(replica_devices, layer_devs, local_batch_size)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_param_layout_mismatch_error(self):
        process_group = self._get_process_group()

        dev0 = torch.device(
            device_type
            + ":"
            + str(gpus_for_rank(self.local_world_size)[self.local_rank][0])
        )
        layer_devs = dev0
        layer_formats = (
            [torch.contiguous_format] * 4
            if self.rank == 0
            else [torch.channels_last] * 4
        )
        layer_dtypes = [torch.float] * 4

        m = ConvNet(layer_devs, layer_formats, layer_dtypes)
        if self.rank == 0:
            DistributedDataParallel(m, device_ids=[dev0], process_group=process_group)
        else:
            with self.assertRaisesRegex(
                RuntimeError,
                ".* appears not to match strides of the same param in process 0",
            ):
                DistributedDataParallel(
                    m, device_ids=[dev0], process_group=process_group
                )

    def _gpu_model_with_ddp_comm_hook(
        self,
        process_group,
        hook=None,
        gradient_as_bucket_view=False,
        state=None,
        static_graph=False,
    ):
        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        gpu_model = DistributedDataParallel(
            ModuleForDdpCommHook().to(device_id),
            device_ids=[device_id],
            process_group=process_group,
            gradient_as_bucket_view=gradient_as_bucket_view,
            static_graph=static_graph,
        )

        # Register a DDP communication hook if any.
        if hook is not None:
            gpu_model.register_comm_hook(state, hook)

        return gpu_model

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_comm_hook_future_passing_gpu_nccl(self):
        """
        This unit test verifies whether the Future object is passed properly using nccl backend.
        The hook callback function creates a Future object and sets a value to it.
        """
        process_group = self._get_process_group()

        # Get GPU model with simple_hook registered.
        gpu_model = self._gpu_model_with_ddp_comm_hook(process_group, self._simple_hook)

        # check whether the grads are equal to what simple_hook's then callback returns.
        # without the comm_hook, result would be 0.25 * torch.ones(2, 2).
        self._run_and_verify_hook(gpu_model, 8, 2 * torch.ones(2, 2))

    def _test_ddp_comm_hook_allreduce_hook_nccl(
        self, gradient_as_bucket_view=False, static_graph=False
    ):
        """
        This unit test verifies whether a DDP communication hook that just calls
        allreduce gives the same result with the case of no hook registered.
        Without the then callback, the future_value in reducer is no longer
        a PyObject, and this unit test verifies future_value is properly checked.
        """
        process_group = self._get_process_group()

        def allreduce_hook(
            state: object, bucket: dist.GradBucket
        ) -> torch.futures.Future[torch.Tensor]:
            tensors = [bucket.buffer() / self.world_size]
            return (
                process_group.allreduce(tensors)
                .get_future()
                .then(lambda fut: fut.value()[0])
            )

        # Get GPU model with allreduce_hook registered.
        gpu_model = self._gpu_model_with_ddp_comm_hook(
            process_group, allreduce_hook, gradient_as_bucket_view, static_graph
        )

        # check whether the grads are equal to what DDP without hook would return.
        self._run_and_verify_hook(gpu_model, 8, 0.25 * torch.ones(2, 2))

    def _test_default_ddp_comm_hooks_nccl(self, gradient_as_bucket_view=False):
        """
        This unit test verifies whether default Python DDP communication hooks ALLREDUCE, FP16_COMPRESS
        and BF16_COMPRESS, can give the same result with the case of no hook registered.
        """
        process_group = self._get_process_group()

        # For these default DDP comm hooks, the only state is process group.
        state = process_group
        hook_options = [default.allreduce_hook, default.fp16_compress_hook]
        if (
            not TEST_WITH_ROCM
            and BFLOAT16_AVAILABLE
            and c10d.is_nccl_available()
            and torch.cuda.nccl.version() >= (2, 10)
        ):
            hook_options.append(default.bf16_compress_hook)
        for hook in hook_options:
            # Get GPU model with the hook registered.
            # The first arg 'process_group' is used for initializing the test environment,
            # so it cannot be replaced by 'state', although they have the same value.
            gpu_model = self._gpu_model_with_ddp_comm_hook(
                process_group, hook, gradient_as_bucket_view, state
            )

            # check whether the grads are equal to what DDP without hook would return.
            self._run_and_verify_hook(gpu_model, 8, 0.25 * torch.ones(2, 2))

    def _test_fp16_compress_wrapper(self, gradient_as_bucket_view=False):
        """
        This unit test verifies whether wrapping the ALLREDUCE and POWER_SGD hooks with
        the FP16_WRAPPER can give the same result as when there is no hook registered.
        """
        process_group = self._get_process_group()
        powerSGD_state = powerSGD.PowerSGDState(process_group=process_group)

        hook_args = [
            (powerSGD.powerSGD_hook, powerSGD_state),
            (default.allreduce_hook, process_group),
        ]

        for hook, state in hook_args:
            gpu_model = self._gpu_model_with_ddp_comm_hook(
                process_group,
                default.fp16_compress_wrapper(hook),
                gradient_as_bucket_view,
                state,
            )

            # check whether the grads are equal to what DDP without hook would return.
            self._run_and_verify_hook(gpu_model, 8, 0.25 * torch.ones(2, 2))

    def _test_bf16_compress_wrapper(self, gradient_as_bucket_view=False):
        """
        This unit test verifies whether wrapping the ALLREDUCE and POWER_SGD hooks with
        the BF16_WRAPPER can give the same result as when there is no hook registered.
        """
        process_group = self._get_process_group()
        powerSGD_state = powerSGD.PowerSGDState(process_group=process_group)

        hook_args = [
            (powerSGD.powerSGD_hook, powerSGD_state),
            (default.allreduce_hook, process_group),
        ]

        for hook, state in hook_args:
            gpu_model = self._gpu_model_with_ddp_comm_hook(
                process_group,
                default.bf16_compress_wrapper(hook),
                gradient_as_bucket_view,
                state,
            )

            # check whether the grads are equal to what DDP without hook would return.
            self._run_and_verify_hook(gpu_model, 8, 0.25 * torch.ones(2, 2))

    def _test_powerSGD_ddp_comm_hook_nccl(self, gradient_as_bucket_view=False):
        """
        This unit test verifies whether Python DDP communication hook POWER_SGD
        can give the same result with the case of no hook registered.
        """
        process_group = self._get_process_group()

        # Get GPU model with the hook registered.
        # Test the hook with different algorithmic configs.
        for use_error_feedback, warm_start, batch_tensors_with_same_shape in product(
            [True, False],
            [True, False],
            [True, False],
        ):
            state = powerSGD.PowerSGDState(
                process_group=process_group,
                matrix_approximation_rank=1,
                use_error_feedback=use_error_feedback,
                warm_start=warm_start,
                batch_tensors_with_same_shape=batch_tensors_with_same_shape,
            )
            for hook in [powerSGD.powerSGD_hook, powerSGD.batched_powerSGD_hook]:
                gpu_model = self._gpu_model_with_ddp_comm_hook(
                    process_group, hook, gradient_as_bucket_view, state
                )

                # check whether the grads are equal to what DDP without hook would return.
                self._run_and_verify_hook(gpu_model, 8, 0.25 * torch.ones(2, 2))

    def _test_builtin_ddp_comm_hooks_nccl(self, gradient_as_bucket_view=False):
        """
        This unit test verifies whether built-in C++ DDP communication hooks ALLREDUCE and FP16_COMPRESS
        can give the same result with the case of no hook registered.
        """
        process_group = self._get_process_group()

        for comm_hook_type in [
            dist.BuiltinCommHookType.ALLREDUCE,
            dist.BuiltinCommHookType.FP16_COMPRESS,
        ]:
            # Get GPU model with the built-in communication hook.
            gpu_model = self._gpu_model_with_builtin_ddp_comm_hook(
                process_group, comm_hook_type, gradient_as_bucket_view
            )

            # check whether the grads are equal to what DDP without hook would return.
            self._run_and_verify_hook(gpu_model, 8, 0.25 * torch.ones(2, 2))

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_comm_hook_allreduce_hook_nccl(self):
        self._test_ddp_comm_hook_allreduce_hook_nccl()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_default_ddp_comm_hooks_nccl(self):
        self._test_default_ddp_comm_hooks_nccl()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_fp16_compress_wrapper_nccl(self):
        self._test_fp16_compress_wrapper()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for BF16_COMPRESS")
    @skip_but_pass_in_sandcastle_if(
        not BFLOAT16_AVAILABLE,
        "BFloat16 is only supported by CUDA 11+/XPU",
    )
    @skip_if_lt_x_gpu_in_world(2)
    def test_bf16_compress_wrapper_nccl(self):
        self._test_bf16_compress_wrapper()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_builtin_ddp_comm_hooks_nccl(self):
        self._test_builtin_ddp_comm_hooks_nccl()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_powerSGD_ddp_comm_hook_nccl(self):
        self._test_powerSGD_ddp_comm_hook_nccl()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_comm_hook_allreduce_hook_nccl_grad_is_view(self):
        self._test_ddp_comm_hook_allreduce_hook_nccl(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_comm_hook_allreduce_hook_nccl_static_graph(self):
        self._test_ddp_comm_hook_allreduce_hook_nccl(static_graph=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_default_ddp_comm_hooks_nccl_is_view(self):
        self._test_default_ddp_comm_hooks_nccl(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_fp16_compress_wrapper_is_view(self):
        self._test_fp16_compress_wrapper(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for BF16_COMPRESS")
    @skip_but_pass_in_sandcastle_if(
        not BFLOAT16_AVAILABLE,
        "BFloat16 is only supported by CUDA 11+/XPU",
    )
    @skip_if_lt_x_gpu_in_world(2)
    def test_bf16_compress_wrapper_is_view(self):
        self._test_bf16_compress_wrapper(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_builtin_ddp_comm_hooks_nccl_grad_is_view(self):
        self._test_builtin_ddp_comm_hooks_nccl(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_powerSGD_ddp_comm_hook_nccl_grad_is_view(self):
        self._test_powerSGD_ddp_comm_hook_nccl(gradient_as_bucket_view=True)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_comm_hook_allreduce_with_then_hook_nccl(self):
        """
        This unit test verifies whether a DDP communication hook that calls allreduce and then
        multiplies the result by ten and divides by two gives the expected result.
        """
        process_group = self._get_process_group()

        def allreduce_with_then_hook(
            state: object, bucket: dist.GradBucket
        ) -> torch.futures.Future[torch.Tensor]:
            tensors = [bucket.buffer() / self.world_size]
            fut = process_group.allreduce(tensors).get_future()

            def mult(fut):
                # Multiply the result by 10.
                return 10 * fut.value()[0]

            def div(fut):
                # Divide the result by 2.
                return 0.5 * fut.value()

            return fut.then(mult).then(div)

        # Get GPU model with allreduce_with_then_hook registered.
        gpu_model = self._gpu_model_with_ddp_comm_hook(
            process_group, allreduce_with_then_hook
        )

        # check whether the grads are equal to what allreduce returns multiplied by 5.
        # without the comm_hook, result would be still 0.25 * torch.ones(2, 2).
        self._run_and_verify_hook(gpu_model, 8, 1.25 * torch.ones(2, 2))

    class AcceptsParam(torch.nn.Module):
        def __init__(self, p, factor):
            super().__init__()
            self.a = p
            self.f = factor

        def forward(self, input):
            return input + self.a * self.f

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_weight_sharing(self):
        process_group = self._get_process_group()

        size = 2048 * 2048
        dev = self.rank
        world = self.world_size

        p = torch.nn.Parameter(torch.randn(size, requires_grad=True))

        for try_set_to_none, use_bucket_view in product((False, True), (False, True)):
            m = torch.nn.Sequential(
                self.AcceptsParam(p, dev + 1), self.AcceptsParam(p, dev + 1)
            ).to(f"{device_type}:{dev}")

            m = torch.nn.parallel.DistributedDataParallel(
                m,
                bucket_cap_mb=1,
                gradient_as_bucket_view=use_bucket_view,
                device_ids=[dev],
                process_group=process_group,
            )

            for _ in range(3):
                m.zero_grad(set_to_none=try_set_to_none)
                m(1).sum().backward()

                # Each param value is multiplied by "rank + 1" twice in forward, so the grad
                # values produced by a particular rank should be 2. * (rank + 1).
                # Summing these over ranks and dividing by world size gives the expected result:
                analytic = torch.full_like(
                    p, 2.0 * (world * (world + 1.0) / 2.0) / world, device=dev
                )
                for name, p in m.named_parameters():
                    self.assertEqual(
                        p.grad,
                        analytic,
                        "mismatch at "
                        + name
                        + ".grad for "
                        + f"set_to_none = {try_set_to_none}, use_bucket_view = {use_bucket_view}",
                    )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_packed_sequence(self):
        """
        Tests that DDP with ``device_ids`` specified can run a forward and
        backward pass with ``PackedSequence`` s with parity compared to a local
        version of the model.
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        process_group = dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        seqs = ["sequence_sequence", "seq", "sequence"]
        vocab = ["<pad>"] + sorted({ch for seq in seqs for ch in seq})
        vectorized_seqs = [[vocab.index(tok) for tok in seq] for seq in seqs]
        # Set the seed to make the embedding and LSTM deterministic (even
        # across ranks since DDP broadcasts parameters from rank 0)
        torch.manual_seed(0)
        embed = nn.Embedding(len(vocab), 4)  # keep on CPU
        lstm = nn.LSTM(input_size=4, hidden_size=2, batch_first=True).to(
            self.local_rank
        )
        lstm_ddp = DistributedDataParallel(
            copy.deepcopy(lstm),
            device_ids=[self.local_rank],
            process_group=process_group,
        )
        for p1, p2 in zip(lstm.parameters(), lstm_ddp.module.parameters()):
            self.assertEqual(p1, p2)
        seq_lengths = torch.LongTensor(list(map(len, vectorized_seqs)))
        seq_tensor = torch.Tensor(
            torch.zeros((len(vectorized_seqs), seq_lengths.max()))
        ).long()
        for i, (seq, seq_len) in enumerate(zip(vectorized_seqs, seq_lengths)):
            seq_tensor[i, :seq_len] = torch.LongTensor(seq)
        seq_lengths, permutation_idx = seq_lengths.sort(0, descending=True)
        seq_tensor = seq_tensor[permutation_idx]
        embedded_seq_tensor = embed(seq_tensor)
        packed_input = torch.nn.utils.rnn.pack_padded_sequence(
            embedded_seq_tensor,
            seq_lengths,
            batch_first=True,
        )
        packed_input_ddp = torch.nn.utils.rnn.pack_padded_sequence(
            embedded_seq_tensor.detach().clone(),
            seq_lengths,
            batch_first=True,
        )
        # Move the input to GPU explicitly for the local model
        packed_output, (ht, ct) = lstm(packed_input.to(self.local_rank))
        # Let DDP move the input to GPU internally
        packed_output_ddp, (ht_ddp, ct_ddp) = lstm_ddp(packed_input_ddp)
        self.assertEqual(packed_output.data, packed_output_ddp.data)
        self.assertEqual(ht, ht_ddp)
        self.assertEqual(ct, ct_ddp)
        packed_output.data.sum().backward()
        packed_output_ddp.data.sum().backward()
        for p1, p2 in zip(lstm.parameters(), lstm_ddp.parameters()):
            self.assertEqual(p1.grad, p2.grad)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_channels_last_contig(self):
        process_group = self._get_process_group()
        device = torch.device(f"{device_type}:{self.local_rank}")
        tensor = torch.ones((2, 16, 768, 1152), dtype=torch.float32, device=device).to(
            memory_format=torch.channels_last
        )
        process_group.broadcast([tensor]).wait()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_ddp_complex_params(self):
        process_group = self._get_process_group()
        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]
        N, C, H, W = 1, 16, 64, 64
        ddp_model = DistributedDataParallel(
            FFTModel(hin=H, win=W, n_features=C).to(device_id),
            device_ids=[device_id],
            process_group=process_group,
        )
        optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.001)

        inp = torch.ones((N, C, H, W), dtype=torch.float32)

        # train step
        out = ddp_model(inp)
        loss = torch.sum(out)
        loss.backward()
        optimizer.step()

        device_module.synchronize(device=device_id)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_bucket_cap_mb_list_initialization(self):
        """Test that bucket_cap_mb_list is properly converted to bucket_bytes_cap_list"""
        process_group = self._get_process_group()
        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]

        # Create a simple model for testing
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
        ).to(device_id)

        bucket_cap_mb_list = [10, 25, 50]

        ddp_model = DistributedDataParallel(
            model,
            device_ids=[device_id],
            process_group=process_group,
            bucket_cap_mb_list=bucket_cap_mb_list,
        )

        # Verify bucket_bytes_cap_list was set correctly
        expected_bucket_bytes_cap_list = [
            int(cap * 1024 * 1024) for cap in bucket_cap_mb_list
        ]
        self.assertEqual(
            ddp_model.bucket_bytes_cap_list,
            expected_bucket_bytes_cap_list,
            lambda msg: f"{msg}\nbucket_bytes_cap_list should be {expected_bucket_bytes_cap_list}",
        )

        # Verify bucket_bytes_cap is set to max value
        expected_bucket_bytes_cap = int(max(bucket_cap_mb_list) * 1024 * 1024)
        self.assertEqual(
            ddp_model.bucket_bytes_cap,
            expected_bucket_bytes_cap,
            lambda msg: f"{msg}\nbucket_bytes_cap should be {expected_bucket_bytes_cap}",
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_bucket_cap_mb_list_default_behavior(self):
        """Test that default bucket_cap_mb is used when neither parameter is provided"""
        process_group = self._get_process_group()
        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]

        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
        ).to(device_id)

        # Neither bucket_cap_mb nor bucket_cap_mb_list provided
        ddp_model = DistributedDataParallel(
            model,
            device_ids=[device_id],
            process_group=process_group,
        )

        # Default should be 25 MB
        expected_bucket_bytes_cap = int(25 * 1024 * 1024)
        self.assertEqual(
            ddp_model.bucket_bytes_cap,
            expected_bucket_bytes_cap,
            "Default bucket_bytes_cap should be 25 MB",
        )

        # bucket_bytes_cap_list should be empty
        self.assertEqual(
            ddp_model.bucket_bytes_cap_list,
            [],
            "bucket_bytes_cap_list should be empty when not provided",
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_bucket_cap_mb_alone(self):
        """Test that bucket_cap_mb works correctly when provided alone"""
        process_group = self._get_process_group()
        device_id = gpus_for_rank(self.local_world_size)[self.local_rank][0]

        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
        ).to(device_id)

        bucket_cap_mb = 100

        ddp_model = DistributedDataParallel(
            model,
            device_ids=[device_id],
            process_group=process_group,
            bucket_cap_mb=bucket_cap_mb,
        )

        # Verify bucket_bytes_cap is set correctly
        expected_bucket_bytes_cap = int(bucket_cap_mb * 1024 * 1024)
        self.assertEqual(
            ddp_model.bucket_bytes_cap,
            expected_bucket_bytes_cap,
            lambda msg: f"{msg}\nbucket_bytes_cap should be {expected_bucket_bytes_cap}",
        )

        # bucket_bytes_cap_list should be empty
        self.assertEqual(
            ddp_model.bucket_bytes_cap_list,
            [],
            "bucket_bytes_cap_list should be empty when bucket_cap_mb_list not provided",
        )


@xfailIf(TEST_XPU)  # XCCL lacks registerOnCompletionHook: #torch-xpu-ops/5382
class WorkHookTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        # set TORCH_NCCL_ENABLE_TIMING to enable timing for CUDAEvents
        # in ProcessGroup Work
        os.environ[f"{BACKEND_ENV_PREFIX}_ENABLE_TIMING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        del os.environ[f"{BACKEND_ENV_PREFIX}_ENABLE_TIMING"]
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _get_store(self):
        return dist.FileStore(self.file_name, self.world_size)

    def _get_process_group(self):
        store = self._get_store()
        c10d.init_process_group(
            NCCL_BACKEND, store=store, rank=self.rank, world_size=self.world_size
        )
        return c10d.distributed_c10d._get_default_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_on_completion_hook_broadcast(self):
        pg = self._get_process_group()
        num_hook_fired = 0
        durations: list[float] = []

        def hook(work_info: torch._C._distributed_c10d.WorkInfo):
            nonlocal num_hook_fired, durations
            num_hook_fired += 1
            durations.append(work_info.active_duration.total_seconds())

        pg._register_on_completion_hook(hook)
        tensor = torch.ones([2, 3]).to(f"{device_type}:{self.local_rank}") * self.rank
        pg.broadcast([tensor]).wait()
        pg.broadcast([tensor]).wait()

        # N.B.: destroy_process_group is necessary to wait for
        # all pending works to finish.
        c10d.destroy_process_group(pg)

        self.assertEqual(num_hook_fired, 2)
        self.assertEqual(len(durations), 2)
        for duration in durations:
            self.assertTrue(duration > 0)

        self.assertEqual(
            tensor, torch.zeros([2, 3]).to(f"{device_type}:{self.local_rank}")
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_on_completion_hook_mixed_ops(self):
        pg = self._get_process_group()
        num_hook_fired = 0
        durations: list[float] = []

        def hook(work_info: torch._C._distributed_c10d.WorkInfo):
            nonlocal num_hook_fired, durations
            num_hook_fired += 1
            durations.append(work_info.active_duration.total_seconds())

        pg._register_on_completion_hook(hook)
        tensor = torch.ones([2, 3]).to(f"{device_type}:{self.local_rank}")
        tensor_list = [torch.empty_like(tensor) for _ in range(self.world_size)]
        # intentionally using async ops.
        pg.allreduce(tensor)
        pg.allgather(tensor_list, tensor)
        pg.allreduce(tensor)

        # N.B.: destroy_process_group is necessary to wait for
        # all pending works to finish.
        c10d.destroy_process_group(pg)

        self.assertEqual(num_hook_fired, 3)
        self.assertEqual(len(durations), 3)
        for duration in durations:
            self.assertTrue(duration > 0)

        self.assertEqual(
            tensor,
            torch.ones([2, 3]).to(f"{device_type}:{self.local_rank}")
            * self.world_size
            * self.world_size,
        )

        self.assertEqual(
            tensor_list,
            [
                torch.ones([2, 3]).to(f"{device_type}:{self.local_rank}")
                * self.world_size
                for _ in range(self.world_size)
            ],
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_on_completion_hook_with_ddp(self):
        pg = self._get_process_group()
        num_hook_fired: dict[int, int] = {}
        durations: dict[OpType, list[float]] = {}

        def hook(work_info: torch._C._distributed_c10d.WorkInfo):
            nonlocal num_hook_fired, durations
            op_type = work_info.op_type
            if op_type not in num_hook_fired:
                num_hook_fired[op_type] = 0
                durations[op_type] = []
            num_hook_fired[op_type] += 1
            durations[op_type].append(work_info.active_duration.total_seconds())

        pg._register_on_completion_hook(hook)

        nlayers = 10
        net = nn.Sequential(
            *[nn.Linear(1000, 1000, bias=False) for _ in range(nlayers)]
        ).to(self.local_rank)

        ddp = DistributedDataParallel(
            net,
            device_ids=[self.local_rank],
            process_group=pg,
            bucket_cap_mb=1,
        )

        pg._wait_for_pending_works()

        # DDP is expected to synchronize model parameter by broadcasting
        # from rank0 to other ranks. However, this is DDP's internal implementation,
        # which is subject to change in future versions.
        self.assertTrue(num_hook_fired[OpType.BROADCAST] > 0)
        ctor_allreduce = num_hook_fired.get(OpType.ALLREDUCE, 0)

        x = torch.zeros(2, 1000).to(f"{device_type}:{self.local_rank}")
        ddp(x).sum().backward()

        c10d.destroy_process_group(pg)

        self.assertTrue(OpType.ALLREDUCE in num_hook_fired)
        # The number of allreduce ops depend on DDP internal implementation, but
        # there should be at least one allreduce.
        self.assertTrue(num_hook_fired[OpType.ALLREDUCE] - ctor_allreduce > 0)
        self.assertTrue(all(duration > 0 for duration in chain(*(durations.values()))))

    # Not testing FSDP due to https://github.com/pytorch/pytorch/issues/90848.
    # We cannot disable workCleanupLoop() as hooks are fired in that thread.

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_on_completion_hook_all_gather_object(self):
        device_module.set_device(self.local_rank)

        pg = self._get_process_group()
        num_hook_fired: dict[int, int] = {}
        durations: dict[OpType, list[float]] = {}

        def hook(work_info: torch._C._distributed_c10d.WorkInfo):
            nonlocal num_hook_fired, durations
            op_type = work_info.op_type
            if op_type not in num_hook_fired:
                num_hook_fired[op_type] = 0
                durations[op_type] = []
            num_hook_fired[op_type] += 1
            durations[op_type].append(work_info.active_duration.total_seconds())

        pg._register_on_completion_hook(hook)

        obj = {"rank": self.rank, "world_size": self.world_size}
        obj_list = [None for _ in range(self.world_size)]

        c10d.all_gather_object(obj_list, obj, group=pg)

        for r, o in enumerate(obj_list):
            self.assertTrue(isinstance(o, dict))
            self.assertTrue(set(o.keys()), {"rank", "world_size"})
            self.assertEqual(o["rank"], r)
            self.assertEqual(o["world_size"], self.world_size)

        c10d.destroy_process_group(pg)

        self.assertTrue(OpType._ALLGATHER_BASE in num_hook_fired)
        self.assertEqual(len(num_hook_fired), 1)
        # two all_gather_single, one for size and another for values
        self.assertEqual(num_hook_fired[OpType._ALLGATHER_BASE], 2)
        self.assertTrue(
            all(duration > 0 for duration in durations[OpType._ALLGATHER_BASE])
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_on_completion_hook_seq(self):
        pg = self._get_process_group()
        num_hook_fired = 0
        seq: int = -1
        work: int = 0

        def hook(work_info: torch._C._distributed_c10d.WorkInfo):
            nonlocal num_hook_fired, seq
            num_hook_fired += 1
            seq = work_info.seq

        pg._register_on_completion_hook(hook)
        tensor = torch.ones([2, 3]).to(f"{device_type}:{self.local_rank}") * self.rank
        work_count = 3
        for _ in range(work_count):
            work += 1
            pg.broadcast([tensor]).wait()

        # N.B.: destroy_process_group is necessary to wait for
        # all pending works to finish.
        c10d.destroy_process_group(pg)

        self.assertEqual(num_hook_fired, work_count)
        self.assertEqual(work, seq)


class NcclErrorHandlingTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def op_timeout_sec(self):
        return 3

    @property
    def world_size(self):
        return 3

    @property
    def blocking_wait_error_msg(self):
        return "timeout"

    def _run_all_reduce(self, pg):
        pg.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))

    def _reduce_timeout(self):
        # set heartbeat timeout to a small value so that we don't wait too long
        # for things to shutdown
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "4"
        os.environ["TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC"] = "1000"

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(3)
    def test_send_recv_non_dense_tensor(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(
            f"{device_type}:{self.local_rank % device_module.device_count()}"
        )
        dist.init_process_group(
            rank=self.rank, world_size=self.world_size, store=store, device_id=device
        )
        full = torch.empty((64, 64), device=device).fill_(self.rank)
        # Take a slice in col dimension, making it non-dense
        block = full[:, 16:32]
        if self.rank == 0:
            with self.assertRaises(ValueError):
                dist.send(block, dst=1)
        elif self.rank == 1:
            with self.assertRaises(ValueError):
                dist.recv(block, src=0)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 4, 0), "Need NCCL 2.4+ for error checking")
    @skip_if_lt_x_gpu_in_world(3)
    @skip_but_pass_in_sandcastle("Test does not pass when run locally")
    @xfailIf(TEST_XPU)  # XCCL lacks NCCL error-handling env knobs: #torch-xpu-ops/5385
    def test_nccl_errors_nonblocking(self):
        self._reduce_timeout()
        # Note: we unset and restore TORCH_NCCL_ASYNC_ERROR_HANDLING for this test
        # since test_c10d_common runs with async error handling by default, but this
        # tests behavior when it is not enabled.
        prev_nccl_async_error_handling = os.environ.get(
            "TORCH_NCCL_ASYNC_ERROR_HANDLING", None
        )
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        store = c10d.FileStore(self.file_name, self.world_size)
        process_group = c10d.ProcessGroupNCCL(store, self.rank, self.world_size)
        process_group.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
        if self.rank == 0:
            # This allreduce does not block Python thread as allreduce enqueues
            # the cuda operation, and then wait only blocks the current cuda
            # stream.
            work = process_group.allreduce(
                torch.rand(10).to(f"{device_type}:{self.local_rank}")
            )
            work.wait()

            # Now the work scheduled next should hang forever since the previous
            # allreduce will never complete.
            t = threading.Thread(target=self._run_all_reduce, args=(process_group,))
            t.daemon = True
            t.start()
            t.join(int(get_timeout(self.id()) / 5))
            self.assertTrue(t.is_alive())

        if prev_nccl_async_error_handling is not None:
            os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = (
                prev_nccl_async_error_handling
            )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(3)
    @xfailIf(TEST_XPU)  # XCCL lacks NCCL error-handling env knobs: #torch-xpu-ops/5385
    def test_nccl_errors_blocking(self):
        self._reduce_timeout()
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        store = c10d.FileStore(self.file_name, self.world_size)
        process_group = c10d.ProcessGroupNCCL(
            store,
            self.rank,
            self.world_size,
        )
        x = torch.rand(1024 * 1024).to(f"{device_type}:{self.local_rank}")
        process_group.allreduce(x)
        if self.rank == 0:
            work = process_group.allreduce(x)
            with self.assertRaisesRegex(dist.DistBackendError, ""):
                work.wait(timeout=timedelta(seconds=self.op_timeout_sec))

    def _test_barrier_error(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        process_group = c10d.ProcessGroupNCCL(
            store,
            self.rank,
            self.world_size,
            timeout=timedelta(seconds=10),
        )
        process_group.barrier().wait()
        if self.rank == 0:
            with self.assertRaisesRegex(dist.DistBackendError, ""):
                # It seems the error message would be different depending on
                # whether the test is run on CI machine and devGPU.  Skipping
                # the error message check to make both sides happy.
                process_group.barrier().wait(
                    timeout=timedelta(seconds=self.op_timeout_sec)
                )

    @with_nccl_blocking_wait
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 4, 0), "Need NCCL 2.4+ for error checking")
    @skip_if_lt_x_gpu_in_world(3)
    @xfailIf(TEST_XPU)  # XCCL lacks NCCL error-handling env knobs: #torch-xpu-ops/5385
    def test_nccl_blocking_wait_with_barrier(self):
        self._reduce_timeout()
        self._test_barrier_error()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 4, 0), "Need NCCL 2.4+ for error checking")
    @skip_if_lt_x_gpu_in_world(3)
    @xfailIf(TEST_XPU)  # XCCL lacks NCCL error-handling env knobs: #torch-xpu-ops/5385
    def test_nccl_non_blocking_wait_with_barrier(self):
        self._reduce_timeout()
        # test the barrier behavior in the non blocking wait setting
        prev_nccl_async_error_handling = os.environ.get(
            "TORCH_NCCL_ASYNC_ERROR_HANDLING", None
        )
        # avoid watchdog thread interference
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        self._test_barrier_error()
        if prev_nccl_async_error_handling is not None:
            os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = (
                prev_nccl_async_error_handling
            )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 4, 0), "Need NCCL 2.4+ for error checking")
    @skip_if_lt_x_gpu_in_world(3)
    @xfailIf(TEST_XPU)  # XCCL lacks NCCL error-handling env knobs: #torch-xpu-ops/5385
    def test_error_detection_and_propagation(self):
        def assert_fut_success(fut):
            self.assertEqual(WorkResult(fut.value()), WorkResult.SUCCESS)

        # test the barrier behavior in the non blocking wait setting
        prev_nccl_async_error_handling = os.environ.get(
            "TORCH_NCCL_ASYNC_ERROR_HANDLING", None
        )
        # avoid watchdog thread interference
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        os.environ["TORCH_NCCL_PROPAGATE_ERROR"] = "1"
        os.environ["TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC"] = "0"
        # set heartbeat timeout to a small value so that we don't wait too long for things to shutdown
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "5"
        store = c10d.FileStore(self.file_name, self.world_size)
        process_group = c10d.ProcessGroupNCCL(
            store,
            self.rank,
            self.world_size,
            timeout=timedelta(seconds=2),
        )
        self.assertEqual(process_group.get_error(), ErrorType.SUCCESS)
        barrier_work = process_group.barrier()
        barrier_work.wait()
        barrier_result = barrier_work.get_future_result().wait()
        self.assertEqual(WorkResult(barrier_result), WorkResult.SUCCESS)
        ar_work = process_group.allreduce(
            torch.rand(10).to(f"{device_type}:{self.local_rank}")
        )
        ar_work.wait()
        fut = ar_work.get_future_result()
        # test adding a callback function
        fut.then(assert_fut_success)
        if self.rank == 0:
            work = process_group.allreduce(
                torch.rand(10).to(f"{device_type}:{self.local_rank}")
            )
            work.wait()
            result = work.get_future_result().wait()
            self.assertEqual(WorkResult(result), WorkResult.TIMEOUT)
            self.assertEqual(process_group.get_error(), ErrorType.TIMEOUT)
        else:
            # other ranks not exiting before rank 0 timeout, this is to avoid
            # nccl error happening before rank 0 timeouts
            time.sleep(4)
            self.assertEqual(process_group.get_error(), ErrorType.REMOTE_ERROR)

        # Mimicking all ranks sensing the timeout, abort
        process_group.abort()

        if prev_nccl_async_error_handling is not None:
            os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = (
                prev_nccl_async_error_handling
            )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 4, 0), "Need NCCL 2.4+ for error checking")
    @skip_if_lt_x_gpu_in_world(3)
    @xfailIf(TEST_XPU)  # XCCL lacks NCCL error-handling env knobs: #torch-xpu-ops/5385
    def test_restart_pg_after_error(self):
        self._reduce_timeout()
        # test the barrier behavior in the non blocking wait setting
        prev_nccl_async_error_handling = os.environ.get(
            "TORCH_NCCL_ASYNC_ERROR_HANDLING", None
        )
        # avoid FR dumping logic during restart
        os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "0"
        # avoid watchdog thread interference
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        os.environ["TORCH_NCCL_PROPAGATE_ERROR"] = "1"
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(
            f"{device_type}:{self.local_rank % device_module.device_count()}"
        )
        # initialize pg for the first time
        c10d.init_process_group(
            NCCL_BACKEND,
            timeout=timedelta(seconds=2),
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        pg = c10d.distributed_c10d._get_default_group()
        nccl_backend = pg._get_backend(torch.device(device))
        self.assertEqual(nccl_backend.get_error(), ErrorType.SUCCESS)
        barrier_work = nccl_backend.barrier()
        barrier_work.wait()
        barrier_result = barrier_work.get_future_result().wait()
        self.assertEqual(WorkResult(barrier_result), WorkResult.SUCCESS)
        self.assertEqual(nccl_backend.get_error(), ErrorType.SUCCESS)
        if self.rank == 0:
            work = nccl_backend.allreduce(
                torch.rand(10).to(f"{device_type}:{self.local_rank}")
            )
            work.wait()
            result = work.get_future_result().wait()
            self.assertEqual(WorkResult(result), WorkResult.TIMEOUT)
            self.assertEqual(nccl_backend.get_error(), ErrorType.TIMEOUT)
            # we need a brand new fileStore for the new PG
            # the new file name is shared through the old fileStore
            with tempfile.NamedTemporaryFile(delete=False) as f:
                new_file_name = f.name
                store.set("file", new_file_name)
        else:
            # other ranks not exiting before rank 0 timeout, this is to avoid
            # nccl error happening before rank 0 timeouts
            time.sleep(4)
            self.assertEqual(nccl_backend.get_error(), ErrorType.REMOTE_ERROR)
            new_file_name = store.get("file").decode()

        # all ranks restart using a new store after detecting the timeout error
        nccl_backend.abort()
        dist.destroy_process_group()

        new_store = c10d.FileStore(new_file_name, self.world_size)
        # re-initialize pg
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=new_store,
        )

        new_pg = c10d.distributed_c10d._get_default_group()
        new_nccl_backend = new_pg._get_backend(torch.device(device))
        t = torch.rand(5, 5, device=device)
        dist.all_reduce(t)
        self.assertEqual(new_nccl_backend.get_error(), ErrorType.SUCCESS)
        torch.accelerator.synchronize()
        dist.destroy_process_group()

        # give some time for other ranks to exit first before destroying FileStore
        if self.rank == 0:
            time.sleep(4)
            os.remove(new_file_name)

        if prev_nccl_async_error_handling is not None:
            os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = (
                prev_nccl_async_error_handling
            )

    def _run_invalid_nccl_blocking_wait_env(self, val):
        os.environ[f"{BACKEND_ENV_PREFIX}_BLOCKING_WAIT"] = val
        store = c10d.FileStore(self.file_name, self.world_size)
        with self.assertRaises(RuntimeError):
            c10d.ProcessGroupNCCL(store, self.rank, self.world_size)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(3)
    @xfailIf(TEST_XPU)  # XCCL lacks NCCL error-handling env knobs: #torch-xpu-ops/5385
    def test_invalid_nccl_blocking_wait_env(self):
        self._run_invalid_nccl_blocking_wait_env("abc")
        self._run_invalid_nccl_blocking_wait_env("-1")
        self._run_invalid_nccl_blocking_wait_env("2147483647")
        self._run_invalid_nccl_blocking_wait_env("4294967295")


@skipIfXpu(
    msg="needs NCCL_ALGO/NCCL_DEBUG log scraping: "
    "https://github.com/intel/torch-xpu-ops/issues/5385"
)
class NcclUserBufferRegistrationTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        with tempfile.NamedTemporaryFile(delete=False) as nccl_debug_file:
            nccl_env = {
                # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
                # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
                "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
                "NCCL_DEBUG": "INFO",
                "NCCL_DEBUG_SUBSYS": "NVLS",
                "NCCL_DEBUG_FILE": nccl_debug_file.name,
            }
            # NCCL 2.31 uses NCCL_ALGO to exclude symmetric kernels.
            if (
                torch.cuda.nccl.version() < (2, 31)
                or self._testMethodName == "test_nccl_user_buffer_registration"
            ):
                nccl_env["NCCL_ALGO"] = "NVLS"
            if torch.cuda.nccl.version() >= (2, 24, 3):
                nccl_env["NCCL_DEBUG_SUBSYS"] = "REG,TUNING"
            self.env_patcher = mock.patch.dict(os.environ, nccl_env)
            self.env_patcher.start()
            self._spawn_processes()

    def tearDown(self):
        self.env_patcher.stop()
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 19), "Need NCCL 2.19 for user buffer registration")
    @skip_if_lt_x_gpu(4)
    @requires_multicast_support()
    def test_nccl_user_buffer_registration(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            rank=self.rank,
            world_size=self.world_size,
            store=store,
            device_id=device,
        )
        device_module.set_device(self.local_rank)
        pg = c10d.distributed_c10d._get_default_group()
        backend = pg._get_backend(torch.device(device))

        # Use NCCL memory allocator
        pool = device_module.MemPool(backend.mem_allocator)

        # allocate memory with ncclMemAlloc
        with device_module.use_mem_pool(pool):
            tensor = torch.arange(1024 * 1024 * 2, device=device)

        # register buffers to NCCL
        backend.register_mem_pool(pool)

        # allreduce now should use NVIDIA Switches
        pg.allreduce(tensor).wait()
        device_module.synchronize(device=device)

        # de-register buffers from NCCL
        backend.deregister_mem_pool(pool)

        # clean up memory
        del tensor, pool

        with open(os.environ["NCCL_DEBUG_FILE"]) as f:
            nccl_debug_file_content = f.read()
            # if buffers were registered and NVLS reduction ran, NCCL_DEBUG
            # should show successful registration in debug output
            nccl_version = device_module.nccl.version()
            if nccl_version >= (2, 32):
                self.assertRegex(nccl_debug_file_content, "NVLS UB registered")
            elif nccl_version >= (2, 24, 3):
                self.assertRegex(
                    nccl_debug_file_content, "successfully registered NVLS"
                )
            else:
                self.assertRegex(nccl_debug_file_content, "local-registered")

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 27), "Need NCCL 2.27 for window registration")
    @skip_if_lt_x_gpu(4)
    @requires_multicast_support()
    def test_nccl_window_registration(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        with device_module.device(device):
            # Eager init the nccl comm so that we don't implicitly create one during register_mem_pool
            c10d.init_process_group(
                backend=NCCL_BACKEND,
                rank=self.rank,
                world_size=self.world_size,
                store=store,
                device_id=device,
            )
            pg = c10d.distributed_c10d._get_default_group()
            backend = pg._get_backend(torch.device(device))

            # Use NCCL memory allocator
            # enable symmetric memory usage in NCCL
            pool = device_module.MemPool(backend.mem_allocator)

            # allocate memory with ncclMemAlloc
            # note: symmetric kernels are not available for dtypes like torch.int64
            with device_module.use_mem_pool(pool):
                tensor = torch.arange(
                    1024 * 1024 * 2, device=device, dtype=torch.float32
                )

            # register buffers to NCCL
            backend.register_mem_pool(pool, symm=True)

            # allreduce now should use NVIDIA Switches
            pg.allreduce(tensor).wait()
            # check that further allocations are also registered
            with device_module.use_mem_pool(pool):
                tensor = torch.arange(
                    1024 * 1024 * 2, device=device, dtype=torch.float32
                )
            pg.allreduce(tensor).wait()
            device_module.synchronize(device=device)

            # de-register buffers from NCCL
            backend.deregister_mem_pool(pool)

            # clean up memory
            del tensor, pool

        with open(os.environ["NCCL_DEBUG_FILE"]) as f:
            nccl_debug_file_content = f.read()
            # if buffers were registered and symmetric kernels ran, NCCL_DEBUG
            # should show successful registration in debug output
            self.assertRegex(nccl_debug_file_content, "Symmetric")


class CommTest(test_c10d_common.AbstractCommTest, MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    @property
    def device(self):
        return f"{device_type}:{self.local_rank}"

    def setUp(self):
        super().setUp()
        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @requires_nccl()
    @skip_if_lt_x_gpu_in_world(2)
    @parametrize("backend", ["nccl-legacy", "nccl2"])
    def test_ddp_releases_initial_bucket_after_backward(self, backend):
        from torch.multiprocessing.reductions import StorageWeakRef

        device = torch.device(self.device)
        torch.cuda.set_device(device)
        c10d.init_process_group(
            backend,
            store=c10d.FileStore(self.file_name, self.world_size),
            rank=self.rank,
            world_size=self.world_size,
            device_id=device,
        )
        ddp = DistributedDataParallel(
            nn.Linear(4, 4, device=device),
            device_ids=[device],
            # Make weight.grad share the bucket's storage so the weak reference
            # below tracks the lifetime of the all-reduce bucket.
            gradient_as_bucket_view=True,
        )
        ddp(torch.ones(1, 4, device=device)).sum().backward()
        bucket = StorageWeakRef(ddp.module.weight.grad.untyped_storage())
        ddp.zero_grad(set_to_none=True)
        # Drop the reducer without issuing another collective that could
        # release the backend's reference to the initial bucket.
        del ddp
        self.assertTrue(bucket.expired())

    def _test_broadcast_coalesced(self, process_group, device, root_rank):
        half = torch.float16

        # No support for float16 for CPU tensors
        if device == torch.device("cpu"):
            half = torch.float32

        target = torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float32, device=device).chunk(5)
        target += torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float64, device=device).chunk(5)
        target += torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float32, device=device).chunk(5)

        # The tensors to pass to broadcast are identical to the target
        # only on the process that is the root of the broadcast.
        if self.rank == root_rank:
            tensors = [tensor.clone() for tensor in target]
        else:
            tensors = [torch.zeros_like(tensor) for tensor in target]

        if self.rank != root_rank:
            self.assertNotEqual(tensors, target)

        c10d._broadcast_coalesced(
            process_group, tensors, buffer_size=256, src=root_rank
        )

        if self.rank != root_rank:
            self.assertEqual(tensors, target)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_broadcast_coalesced_nccl(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        ranks = [0, 1]
        for root_rank in ranks:
            self._test_broadcast_coalesced(process_group, device, root_rank)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_coalesced_manager_op_integrity(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        with self.assertRaisesRegex(
            RuntimeError,
            "Coalescing manager requires all collectives to be the same type",
        ):
            with torch.distributed._coalescing_manager(
                group=process_group, async_ops=True
            ):
                t = torch.ones(60, device=device) * (self.rank + 1)
                torch.distributed.all_reduce(t)
                output = torch.zeros(60 * self.world_size, device=device)
                torch.distributed.all_gather_single(output, t)

    # On the gfx950 CI distributed runners (SR-IOV virtual functions) the
    # symmetric-memory rendezvous succeeds but the first device-side atomic on
    # the peer's signal pad in one_shot_all_reduce never completes and the test
    # hangs; passes on gfx950 outside those runners and on the mi300 runners
    # with the same image. Skipped on that arch until the runner P2P path is
    # understood.
    @skipIfRocmArch(MI350_ARCH)
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "custom_group_name",
        [True, False],
    )
    @xfailIf(TEST_XPU)  # intra-node comm is NCCL-only: #torch-xpu-ops/5385
    @requires_single_node
    def test_intra_node_comm_all_reduce(self, custom_group_name):
        from torch._C._distributed_c10d import _get_intra_node_comm_usage_counter
        from torch.testing._internal.common_cuda import SM80OrLater

        if not PLATFORM_SUPPORTS_SYMM_MEM:
            raise SkipTest("Test requires SymmMem support")

        for peer in range(self.local_world_size):
            if peer == self.local_rank:
                continue
            if not torch._C._cuda_canDeviceAccessPeer(self.local_rank, peer):
                raise SkipTest("Test requires p2p access")

        if not SM80OrLater and not TEST_WITH_ROCM:
            raise SkipTest("Test requires sm>=80")

        group_name = ""
        if custom_group_name:
            group_name = "a_custom_group_name"

        store = c10d.FileStore(self.file_name, self.world_size)
        os.environ["ENABLE_INTRA_NODE_COMM"] = "1"
        os.environ["TEST_INTRA_NODE_COMM"] = "1"
        device_module.set_device(self.local_rank)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            rank=self.rank,
            world_size=self.world_size,
            store=store,
            group_name=group_name,
        )
        expect = self.world_size * (self.world_size - 1) // 2

        # IntraNodeComm currently only supports sum and bf16.
        # Verify that it is not used in the next two configurations.
        t = torch.full((4 * 1024 // 2,), self.rank).to(device_type)
        c10d.all_reduce(t, c10d.ReduceOp.SUM)
        self.assertTrue(t.eq(expect).all())
        self.assertEqual(_get_intra_node_comm_usage_counter(), 0)

        t = torch.full((4 * 1024 // 2,), self.rank, dtype=torch.bfloat16).to(
            device_type
        )
        c10d.all_reduce(t, c10d.ReduceOp.AVG)
        self.assertEqual(_get_intra_node_comm_usage_counter(), 0)

        # Verify that IntraNodeComm is used up to 10MB
        t = torch.full((4 * 1024 // 2,), self.rank, dtype=torch.bfloat16).to(
            device_type
        )
        c10d.all_reduce(t, c10d.ReduceOp.SUM)
        self.assertTrue(t.eq(expect).all())
        self.assertEqual(_get_intra_node_comm_usage_counter(), 1)

        t = torch.full((512 * 1024 // 2,), self.rank, dtype=torch.bfloat16).to(
            device_type
        )
        c10d.all_reduce(t, c10d.ReduceOp.SUM)
        self.assertTrue(t.eq(expect).all())
        self.assertEqual(_get_intra_node_comm_usage_counter(), 2)

        t = torch.full((10 * 1024**2 // 2,), self.rank, dtype=torch.bfloat16).to(
            device_type
        )
        c10d.all_reduce(t, c10d.ReduceOp.SUM)
        self.assertTrue(t.eq(expect).all())
        self.assertEqual(_get_intra_node_comm_usage_counter(), 3)

        # Verify that IntraNodeComm is not used beyond 10MB
        t = torch.full((10 * 1024**2 // 2 + 1,), self.rank, dtype=torch.bfloat16).to(
            device_type
        )
        c10d.all_reduce(t, c10d.ReduceOp.SUM)
        self.assertTrue(t.eq(expect).all())
        self.assertEqual(_get_intra_node_comm_usage_counter(), 3)

        c10d.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version(
        (2, 22), "Need NCCL 2.22+ for configuring estimate comm time"
    )
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # XCCL lacks collective time estimation: #torch-xpu-ops/5383
    def test_time_estimate_nccl(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device_module.set_device(self.local_rank)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        t = torch.full(
            (1024,),
            self.rank,
        ).to(device_type)
        with dist._time_estimator(group=process_group, device=device) as cm:
            c10d.all_reduce(t, c10d.ReduceOp.SUM)
        estimated_time = cm.estimated_time
        if estimated_time is None:
            self.fail("NCCL time estimator did not produce a result")
        self.assertGreater(estimated_time, 0)

    def _test_pass_nccl_options(self, pg_opts):
        store = c10d.FileStore(self.file_name, self.world_size)
        # Test init_process_group accepts options
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            pg_options=pg_opts,
        )

        # Test with new_group
        pg = c10d.new_group([0, 1], pg_options=pg_opts)
        # test the process group works as expected
        t = torch.tensor([self.rank + 1] * 10).to(f"{device_type}:{self.local_rank}")
        pg.allreduce(t).wait()
        expected_tensor = torch.tensor([3] * 10).to(f"{device_type}:{self.local_rank}")
        self.assertEqual(expected_tensor, t)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_pass_nccl_options_high_priority_stream(self):
        pg_opts = _pg_options()
        pg_opts.is_high_priority_stream = True
        self._test_pass_nccl_options(pg_opts)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version(
        (2, 18), "Need NCCL 2.17+ for configuring NCCL communicators"
    )
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # XCCL Options has no comm config: #torch-xpu-ops/5385
    def test_pass_nccl_options_config(self):
        pg_opts = c10d.ProcessGroupNCCL.Options()
        pg_opts.config.max_ctas = 4
        pg_opts.config.min_ctas = 2
        pg_opts.config.cga_cluster_size = 2
        pg_opts.config.net_name = "Socket"
        pg_opts.config.split_share = 1
        os.environ["NCCL_DEBUG"] = "INFO"
        with tempfile.NamedTemporaryFile() as nccl_debug_file:
            os.environ["NCCL_DEBUG_FILE"] = nccl_debug_file.name

            # Tests functionality when passing nccl config
            self._test_pass_nccl_options(pg_opts)

            # Tests if comms were configured
            nccl_debug_file_content = nccl_debug_file.read()
        max_ctas = re.search(rb"Max CTAs.*(\d+)|$", nccl_debug_file_content).group(1)
        min_ctas = re.search(rb"Min CTAs.*(\d+)|$", nccl_debug_file_content).group(1)
        split_share = re.search(
            rb"Split share.*(\d+)|$", nccl_debug_file_content
        ).group(1)
        cga_cluster_size = re.search(
            rb"CGA cluster.*(\d+)|$", nccl_debug_file_content
        ).group(1)
        net_name = re.search(
            rb"Using network.([a-zA-z]+)|$", nccl_debug_file_content
        ).group(1)
        self.assertEqual(pg_opts.config.max_ctas, int(max_ctas))
        self.assertEqual(pg_opts.config.min_ctas, int(min_ctas))
        self.assertEqual(pg_opts.config.cga_cluster_size, int(cga_cluster_size))
        self.assertEqual(pg_opts.config.net_name, net_name.decode())
        self.assertEqual(pg_opts.config.split_share, int(split_share))

        # Tests that config is inited correctly
        pg_opts = c10d.ProcessGroupNCCL.Options()
        nccl_cfg = c10d.ProcessGroupNCCL.NCCLConfig()
        self.assertEqual(pg_opts.config.min_ctas, -2147483648)
        self.assertEqual(nccl_cfg.min_ctas, -2147483648)

        # Tests that opts and config can be copied
        pg_opts_2 = copy.deepcopy(pg_opts)
        nccl_cfg_2 = copy.copy(pg_opts_2.config)
        pg_opts_2.config.min_ctas = 2
        nccl_cfg_2.min_ctas = 4
        self.assertEqual(pg_opts.config.min_ctas, -2147483648)
        self.assertEqual(pg_opts_2.config.min_ctas, 2)
        self.assertEqual(nccl_cfg_2.min_ctas, 4)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version(
        (2, 30), "Need NCCL 2.30+ for testing max_p2p_peers in ncclConfig_t"
    )
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # XCCL Options has no comm config: #torch-xpu-ops/5385
    def test_pass_nccl_options_config_max_p2p_peers(self):
        nccl_cfg = c10d.ProcessGroupNCCL.NCCLConfig()
        if not hasattr(nccl_cfg, "max_p2p_peers"):
            raise SkipTest(
                "max_p2p_peers binding absent (PyTorch might be built against NCCL < 2.30)"
            )
        pg_opts = c10d.ProcessGroupNCCL.Options()
        new_max_p2p_peers = 1
        pg_opts.config.max_p2p_peers = new_max_p2p_peers
        self.assertEqual(pg_opts.config.max_p2p_peers, new_max_p2p_peers)
        # Tests functionality when passing nccl config
        self._test_pass_nccl_options(pg_opts)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version(
        (2, 27, 3), "Need NCCL 2.27.3+ for testing comm_name in ncclConfig_t"
    )
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # XCCL Options has no comm config: #torch-xpu-ops/5385
    def test_pass_nccl_options_config_comm_name(self):
        nccl_cfg = c10d.ProcessGroupNCCL.NCCLConfig()
        if not hasattr(nccl_cfg, "comm_name"):
            raise SkipTest(
                "comm_name binding absent (PyTorch might be built against NCCL < 2.27.3)"
            )
        pg_opts = c10d.ProcessGroupNCCL.Options()
        new_comm_name = "test_comm"
        pg_opts.config.comm_name = new_comm_name
        self.assertEqual(pg_opts.config.comm_name, new_comm_name)
        os.environ["NCCL_DEBUG"] = "INFO"
        with tempfile.NamedTemporaryFile() as nccl_debug_file:
            os.environ["NCCL_DEBUG_FILE"] = nccl_debug_file.name
            # Tests functionality when passing nccl config
            self._test_pass_nccl_options(pg_opts)
            nccl_debug_file_content = nccl_debug_file.read()
        comm_name = re.search(
            rb"Comm config Comm name set to (.*)|$", nccl_debug_file_content
        ).group(1)
        self.assertEqual(pg_opts.config.comm_name, comm_name.decode())

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version(
        (2, 27, 3), "Need NCCL 2.27.3+ for testing comm_name in ncclConfig_t"
    )
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # XCCL Options has no comm config: #torch-xpu-ops/5385
    def test_comm_name_defaults_to_group_desc_and_name(self):
        # When the user does not set config.comm_name, ProcessGroupNCCL populates
        # it with "<group_desc>:<group_name>" so the NCCL profiler / Inspector can
        # recover the group semantics.
        nccl_cfg = c10d.ProcessGroupNCCL.NCCLConfig()
        if not hasattr(nccl_cfg, "comm_name"):
            raise SkipTest(
                "comm_name binding absent (PyTorch might be built against NCCL < 2.27.3)"
            )
        store = c10d.FileStore(self.file_name, self.world_size)
        os.environ["NCCL_DEBUG"] = "INFO"
        with tempfile.NamedTemporaryFile() as nccl_debug_file:
            os.environ["NCCL_DEBUG_FILE"] = nccl_debug_file.name
            dist.init_process_group(
                NCCL_BACKEND, world_size=self.world_size, rank=self.rank, store=store
            )
            pg = c10d.new_group([0, 1], group_desc="test_desc")
            t = torch.tensor([self.rank + 1] * 10).to(
                f"{device_type}:{self.local_rank}"
            )
            pg.allreduce(t).wait()
            dist.barrier()
            nccl_debug_file_content = nccl_debug_file.read()
        comm_names = [
            n.strip().decode()
            for n in re.findall(
                rb"Comm config Comm name set to (.*)", nccl_debug_file_content
            )
        ]
        self.assertIn(f"{pg.group_desc}:{pg.group_name}", comm_names)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version(
        (2, 31, 2), "Need NCCL 2.31.2+ for testing host_cft_mode in ncclConfig_t"
    )
    @skip_if_lt_x_gpu_in_world(2)
    @xfailIf(TEST_XPU)  # XCCL Options has no comm config: #torch-xpu-ops/5385
    def test_pass_nccl_options_config_host_cft_mode(self):
        pg_opts = c10d.ProcessGroupNCCL.Options()
        # The binding is gated on the same NCCL version as the decorator above.
        self.assertTrue(hasattr(pg_opts.config, "host_cft_mode"))
        # ncclHostCftFallback: create the CFT logical endpoints if possible,
        # silently disable host-side CFT if the hardware can't.
        pg_opts.config.host_cft_mode = 3
        self.assertEqual(pg_opts.config.host_cft_mode, 3)
        # Tests functionality when passing nccl config
        self._test_pass_nccl_options(pg_opts)

    @requires_nccl()
    @requires_nccl_version(
        (2, 32, 3), "Need NCCL 2.32.3+ for testing nvls_host_mode in ncclConfig_t"
    )
    @skip_if_lt_x_gpu_in_world(2)
    @parametrize("nvls_host_mode", [0, 1, 2, 3, 2147483647])
    def test_pass_nccl_options_config_nvls_host_mode(self, nvls_host_mode):
        if c10d.ProcessGroupNCCL.get_build_nccl_version() < (2, 32, 3):
            raise SkipTest("nvls_host_mode requires building with NCCL 2.32.3+")

        nccl_cfg = c10d.ProcessGroupNCCL.NCCLConfig()
        pg_opts = c10d.ProcessGroupNCCL.Options()
        self.assertEqual(nccl_cfg.nvls_host_mode, -2147483648)
        self.assertEqual(pg_opts.config.nvls_host_mode, -2147483648)

        nccl_cfg.nvls_host_mode = nvls_host_mode
        self.assertEqual(nccl_cfg.nvls_host_mode, nvls_host_mode)
        self.assertEqual(copy.copy(nccl_cfg).nvls_host_mode, nvls_host_mode)
        self.assertEqual(copy.deepcopy(nccl_cfg).nvls_host_mode, nvls_host_mode)
        pg_opts.config = nccl_cfg
        self.assertEqual(pg_opts.config.nvls_host_mode, nvls_host_mode)

        copied_opts = copy.deepcopy(pg_opts)
        pg_opts.config.nvls_host_mode = -2147483648
        self.assertEqual(copied_opts.config.nvls_host_mode, nvls_host_mode)
        self._test_pass_nccl_options(copied_opts)

    @requires_nccl()
    @skip_if_lt_x_gpu(4)
    def test_nccl_barrier(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            rank=self.rank,
            world_size=self.world_size,
            store=store,
        )

        t = torch.tensor([self.rank + 1] * 10).to(
            f"{device_type}:{2 * self.local_rank}"
        )
        c10d.all_reduce(t)
        expected_tensor = torch.tensor([3] * 10).to(
            f"{device_type}:{2 * self.local_rank}"
        )
        self.assertEqual(expected_tensor, t)

        # Test with new_group
        pg = c10d.new_group([0, 1])
        t = torch.tensor([self.rank + 1] * 10).to(
            f"{device_type}:{2 * self.local_rank}"
        )
        pg.allreduce(t).wait()
        self.assertEqual(expected_tensor, t)

        pg = c10d.new_group([0])
        if self.rank == 0:
            t = torch.tensor([self.rank + 1] * 10).to(
                f"{device_type}:{2 * self.local_rank}"
            )
            expected_tensor = torch.tensor([self.rank + 1] * 10).to(
                f"{device_type}:{2 * self.local_rank}"
            )
            pg.allreduce(t).wait()
            self.assertEqual(expected_tensor, t)

        pg = c10d.new_group([1])
        if self.rank == 1:
            t = torch.tensor([self.rank + 1] * 10).to(
                f"{device_type}:{2 * self.local_rank}"
            )
            expected_tensor = torch.tensor([self.rank + 1] * 10).to(
                f"{device_type}:{2 * self.local_rank}"
            )
            pg.allreduce(t).wait()
            self.assertEqual(expected_tensor, t)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nccl_barrier_device_ids(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            rank=self.rank,
            world_size=self.world_size,
            store=store,
        )

        c10d.barrier(device_ids=[self.local_rank])

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_unwaited(self) -> None:
        # Verify that the process can terminate gracefully
        # even with unwaited tensors
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            rank=self.rank,
            world_size=self.world_size,
            store=store,
        )

        # Case 1: Run collectives under context manager, and don't call wait on them.
        with _functional_collectives.allow_inflight_collective_as_graph_input_ctx():
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
            input = torch.full(
                (10240, 10240),
                float(self.rank),
                device=f"{device_type}:{self.local_rank}",
            )
            dist.all_reduce(input, op=dist.ReduceOp.SUM, async_op=True)
            # Non-functional collectives run under the context manager is registered in the work registry.
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)
            # Running another collective on the same tensor should still work
            dist.all_reduce(input, op=dist.ReduceOp.SUM, async_op=True)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 2)

        # Case 2: Run collectives not under context manager, and don't call wait on them.
        # NOTE: Here we intentionally test memory-stressed case.
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 2)
        for _ in range(50000):
            input = torch.full(
                (1024, 1024),
                float(self.rank),
                device=f"{device_type}:{self.local_rank}",
            )
            dist.all_reduce(input, op=dist.ReduceOp.SUM, async_op=True)
        # Work registry size is unchanged, since non-functional collectives not run under
        # the context manager is not registered in the work registry.
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 2)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_wait_tensor(self) -> None:
        # Verify that c10d_functional.wait_tensor() can be invoked on
        # output tensor of non-functional collective
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            rank=self.rank,
            world_size=self.world_size,
            store=store,
        )

        # Case 1: under context manager (i.e. work is registered in registry)
        with _functional_collectives.allow_inflight_collective_as_graph_input_ctx():
            input1 = torch.full(
                (10, 10), float(self.rank), device=f"{device_type}:{self.local_rank}"
            )
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
            dist.all_reduce(input1, op=dist.ReduceOp.SUM, async_op=True)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)
            torch.ops.c10d_functional.wait_tensor(input1)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

        # Case 2: not under context manager (i.e. work is not registered in registry)
        input1 = torch.full(
            (10, 10), float(self.rank), device=f"{device_type}:{self.local_rank}"
        )
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        dist.all_reduce(input1, op=dist.ReduceOp.SUM, async_op=True)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        # this does not take effect, since the underlying wait_tensor() logic would not
        # be able to find the corresponding work object (because it's not registered in registry)
        torch.ops.c10d_functional.wait_tensor(input1)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

        input2 = torch.full(
            (10, 10), float(self.rank), device=f"{device_type}:{self.local_rank}"
        )
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        work = dist.all_reduce(input2, op=dist.ReduceOp.SUM, async_op=True)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        work.wait()
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        self.assertEqual(input1, input2)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["DETAIL"])
    def test_nccl_warn_not_in_group_debug_detail(self):
        self._test_warn_not_in_group(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["INFO"])
    def test_nccl_warn_not_in_group_debug_info(self):
        self._test_warn_not_in_group(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @with_dist_debug_levels(levels=["OFF"])
    def test_nccl_warn_not_in_group_debug_off(self):
        self._test_warn_not_in_group(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_nncl_rank_membership(self):
        self._test_rank_membership(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_tensor_dtype_mismatch(self):
        self._test_tensor_dtype_mismatch(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_tensor_dtype_complex(self):
        self._test_tensor_dtype_complex(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_reduce_scatter_base_k(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        output_tensor = torch.zeros(2, dtype=torch.int64).to(self.local_rank)
        input_tensors = torch.arange(self.world_size * 2, dtype=torch.int64).to(
            self.local_rank
        )
        input_tensors = torch.reshape(input_tensors, (self.world_size, 2))
        dist.reduce_scatter_single(output_tensor, input_tensors)
        self.assertEqual(output_tensor, input_tensors[self.rank] * self.world_size)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_reduce_scatter_tensor_coalesced(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        output_tensors = torch.zeros(2, 2).to(self.local_rank)
        input_tensors = [
            torch.ones(2, 2).to(self.local_rank) for _ in range(self.world_size)
        ]
        with dist._coalescing_manager():
            for i in range(self.world_size):
                dist.reduce_scatter_single(output_tensors[i], input_tensors[i])
        self.assertEqual(output_tensors, input_tensors[self.rank] * self.world_size)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @skip_if_rocm_ver_atleast_multiprocess([7, 14])
    @parametrize("use_python_export", [False, True])
    def test_profiler_nccl_annotations_on_gpu_kernels(self, use_python_export):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND,
            store=store,
            rank=self.rank,
            world_size=self.world_size,
        )
        device = torch.device(f"{device_type}:{self.local_rank}")
        device_module.set_device(device)

        t = torch.ones(1024, device=device)
        # Warmup so NCCL init doesn't land inside the profiled region
        dist.all_reduce(t)
        torch.accelerator.synchronize()

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                _PROFILER_ACTIVITY[device_type],
            ],
        ) as prof:
            dist.all_reduce(t)
            torch.accelerator.synchronize()

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            trace_path = f.name
        try:
            if use_python_export:
                from torch.profiler._chrome_trace_export import (
                    export_chrome_trace as py_export,
                )

                py_export(prof.profiler.kineto_results, trace_path)
            else:
                prof.export_chrome_trace(trace_path)
            with open(trace_path) as f:
                trace = json.load(f)
        finally:
            os.unlink(trace_path)

        nccl_keys = {"Collective name", "dtype", "In msg nelems", "Out msg nelems"}
        gpu_kernels_with_nccl = []
        for ev in trace.get("traceEvents", []):
            if ev.get("cat") == "kernel":
                args = ev.get("args", {})
                if "Collective name" in args:
                    gpu_kernels_with_nccl.append(ev)

        self.assertGreater(
            len(gpu_kernels_with_nccl),
            0,
            "Expected at least one GPU kernel with NCCL annotations",
        )
        for ev in gpu_kernels_with_nccl:
            args = ev["args"]
            missing = nccl_keys - set(args.keys())
            self.assertEqual(
                missing,
                set(),
                lambda msg: f"{msg}\nGPU kernel {ev['name']} missing NCCL metadata: {missing}",
            )


instantiate_parametrized_tests(CommTest)


class SetDeviceMethod(Enum):
    TORCH_CUDA_SET = auto()  # torch.cuda.set_device
    COLLECTIVE_ARGUMENT = auto()  # broadcast_object_list(device=)


class NcclProcessGroupWithDispatchedCollectivesTests(
    test_c10d_common.ProcessGroupWithDispatchedCollectivesTests
):
    hw_classification = HardwareClassification.CUDA

    # The common helpers pick the tensor device from "nccl"/"xccl", not "nccl-legacy".
    backend = dist.get_default_backend_for_device(device_type)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    def test_collectives(self):
        self._test_collectives(backend=self.backend)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    def test_allreduce_coalesced(self):
        self._test_allreduce_coalesced(backend=self.backend)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    def test_all_to_all_single(self):
        self._test_all_to_all_single(backend=self.backend)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    def test_allgather_base(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        device = device_type
        tensor = torch.ones(10, 10, device=torch.device(device))
        output_tensor = torch.zeros(10, 10, device=torch.device(device))
        dist.all_gather_single(output_tensor, tensor)
        self.assertEqual(output_tensor, tensor)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    @parametrize("float8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    def test_allgather_float8(self, float8_dtype):
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        if not sm_is_or_higher_than(device, 9, 0):
            self.skipTest("FP8 reduction support begins with sm90 capable devices")
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        device = device_type
        tensor = torch.ones(10, 16, device=torch.device(device)).to(float8_dtype)
        output_tensor = torch.zeros(10, 16, device=torch.device(device)).to(
            float8_dtype
        )
        dist.all_gather_single(output_tensor, tensor)
        self.assertEqual(output_tensor.view(torch.float32), tensor.view(torch.float32))


instantiate_parametrized_tests(NcclProcessGroupWithDispatchedCollectivesTests)


class LargeCommTest(test_c10d_common.AbstractLargeCommTest, MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def device(self):
        return self.local_rank

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    def test_new_group_local_sync(self):
        self._test_new_group_local_sync(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    def test_new_group_local_sync_sanity_check(self):
        self._test_new_group_local_sync_sanity_check(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    def test_new_group_local_sync_duplicated_pg(self):
        self._test_new_group_local_sync_duplicate_pg(backend=NCCL_BACKEND)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    def test_new_group_ordered(self):
        self._test_new_group_ordered(backend=NCCL_BACKEND)

    def _init_two_pg2_subgroups(self, world_size: int = 4):
        if world_size != 4:
            raise NotImplementedError(
                f"need world size of 4 to get 2 subgroup PGs, but got world size of {world_size}"
            )
        store = c10d.FileStore(self.file_name, world_size)
        c10d.init_process_group(
            backend=NCCL_BACKEND, store=store, rank=self.rank, world_size=world_size
        )
        # every rank creates the same sub groups
        # including unused sub groups in the current rank
        a_group = c10d.new_group([0, 1])
        b_group = c10d.new_group([2, 3])
        return a_group if self.rank < 2 else b_group

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    def test_gather_subgroup(self, group_rank):
        world_size = 4
        if self.rank >= world_size:
            # just easier to write the test for exactly 4 gpus, even if this test class increased to 8gpu later
            return

        subgroup = self._init_two_pg2_subgroups(world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        input = torch.ones((10,), device=device) * self.rank
        if self.rank == 0 or self.rank == 2:
            gather_list = [torch.empty_like(input) for _ in range(subgroup.size())]
            if group_rank:
                # global_dst=0 group_dst=0 my_global_rank=2 gather_list is not None=True
                torch.distributed.gather(
                    input,
                    gather_list=gather_list,
                    group_dst=0,
                    group=subgroup,
                    async_op=False,
                )
            else:
                torch.distributed.gather(
                    input,
                    gather_list=gather_list,
                    dst=self.rank,
                    group=subgroup,
                    async_op=False,
                )
            for src in range(len(gather_list)):
                expected = (torch.ones_like(input) * self.rank) + src
                self.assertEqual(gather_list[src], expected)
        else:
            if group_rank:
                torch.distributed.gather(
                    input,
                    gather_list=None,
                    group_dst=0,
                    group=subgroup,
                    async_op=False,
                )
            else:
                torch.distributed.gather(
                    input,
                    gather_list=None,
                    dst=self.rank - 1,
                    group=subgroup,
                    async_op=False,
                )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    def test_gather_object_subgroup(self, group_rank):
        world_size = 4
        if self.rank >= world_size:
            # just easier to write the test for exactly 4 gpus, even if this test class increased to 8gpu later
            return

        subgroup = self._init_two_pg2_subgroups(world_size)

        # discrepancy #1
        # have to set device or else gather_object gets wrong device from 'current_device = _get_pg_default_device(group)
        device_module.set_device(self.local_rank)

        input = {"rank": self.rank}
        if self.rank == 0 or self.rank == 2:
            # discrepancy #2
            # another weird thing- what's the point of making me specify some empty objects in my list?
            # empty list should be valid imo.  (but it throws an error)
            gather_list = [{}, {}]
            if group_rank:
                torch.distributed.gather_object(
                    input, object_gather_list=gather_list, group_dst=0, group=subgroup
                )
            else:
                torch.distributed.gather_object(
                    input, object_gather_list=gather_list, dst=self.rank, group=subgroup
                )
            for src in range(len(gather_list)):
                self.assertEqual(gather_list[src]["rank"], self.rank + src)
        else:
            if group_rank:
                torch.distributed.gather_object(
                    input, object_gather_list=None, group_dst=0, group=subgroup
                )
            else:
                torch.distributed.gather_object(
                    input, object_gather_list=None, dst=self.rank - 1, group=subgroup
                )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    def test_reduce_subgroup(self, group_rank):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        x = torch.ones((10,), device=device) * self.rank
        if self.rank == 0 or self.rank == 2:
            expected = x + torch.ones((10,), device=device) * (self.rank + 1)
            if group_rank:
                c10d.reduce(x, group_dst=0, group=subgroup, async_op=False)
            else:
                c10d.reduce(x, dst=self.rank, group=subgroup, async_op=False)
            self.assertEqual(x, expected)
        else:
            if group_rank:
                c10d.reduce(x, group_dst=0, group=subgroup, async_op=False)
            else:
                c10d.reduce(x, dst=self.rank - 1, group=subgroup, async_op=False)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    @parametrize("async_op", [True, False])
    def test_send_recv_subgroup(self, async_op, group_rank):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        if self.rank == 0 or self.rank == 2:
            x = torch.empty((10,), device=device)
            if async_op:
                if group_rank:
                    c10d.irecv(x, group_src=1, group=subgroup).wait()
                else:
                    c10d.irecv(x, src=self.rank + 1, group=subgroup).wait()
            else:
                if group_rank:
                    c10d.recv(x, group_src=1, group=subgroup)
                else:
                    c10d.recv(x, src=self.rank + 1, group=subgroup)
            expected = torch.ones((10,), device=device) * (self.rank + 1)
            self.assertEqual(x, expected)
        else:
            x = torch.ones((10,), device=device) * self.rank
            if async_op:
                if group_rank:
                    c10d.isend(x, group_dst=0, group=subgroup).wait()
                else:
                    c10d.isend(x, dst=self.rank - 1, group=subgroup).wait()
            else:
                if group_rank:
                    c10d.send(x, group_dst=0, group=subgroup)
                else:
                    c10d.send(x, dst=self.rank - 1, group=subgroup)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    def test_batch_send_recv_subgroup(self, group_rank):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        ops = []
        if self.rank == 0 or self.rank == 2:
            x = torch.empty((10,), device=device)
            if group_rank:
                ops.append(c10d.P2POp(dist.irecv, x, group=subgroup, group_peer=1))
            else:
                ops.append(
                    c10d.P2POp(dist.irecv, x, peer=self.rank + 1, group=subgroup)
                )

            for work in dist.batch_isend_irecv(ops):
                work.wait()
            expected = torch.ones((10,), device=device) * (self.rank + 1)
            self.assertEqual(x, expected)
        else:
            x = torch.ones((10,), device=device) * self.rank
            if group_rank:
                ops.append(c10d.P2POp(dist.isend, x, group=subgroup, group_peer=0))
            else:
                ops.append(
                    c10d.P2POp(dist.isend, x, peer=self.rank - 1, group=subgroup)
                )
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    def test_broadcast_subgroup(self, group_rank):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        if self.rank == 0 or self.rank == 2:
            x = torch.empty((10,), device=device)
            if group_rank:
                c10d.broadcast(x, group_src=1, group=subgroup)
            else:
                c10d.broadcast(x, src=self.rank + 1, group=subgroup)
            expected = torch.ones((10,), device=device) * (self.rank + 1)
            self.assertEqual(x, expected)
        else:
            x = torch.ones((10,), device=device) * self.rank
            if group_rank:
                c10d.broadcast(x, group_src=1, group=subgroup)
            else:
                c10d.broadcast(x, src=self.rank, group=subgroup)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize(
        "set_device",
        [SetDeviceMethod.TORCH_CUDA_SET, SetDeviceMethod.COLLECTIVE_ARGUMENT],
    )
    @parametrize("group_rank", [True, False])
    def test_send_recv_object_list_subgroup(
        self, set_device: SetDeviceMethod, group_rank
    ):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        if set_device == SetDeviceMethod.TORCH_CUDA_SET:
            device_module.set_device(self.local_rank)
            device = None
        else:
            device = torch.device(f"{device_type}:{self.local_rank:d}")
        if self.rank == 0 or self.rank == 2:
            x = [{}]
            if group_rank:
                c10d.recv_object_list(x, group_src=1, group=subgroup, device=device)
            else:
                c10d.recv_object_list(
                    x, src=self.rank + 1, group=subgroup, device=device
                )
            expected = [{"rank": self.rank + 1}]
            self.assertEqual(x, expected)
        else:
            x = [{"rank": self.rank}]
            if group_rank:
                c10d.send_object_list(x, group_dst=0, group=subgroup, device=device)
            else:
                c10d.send_object_list(
                    x, dst=self.rank - 1, group=subgroup, device=device
                )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize(
        "set_device",
        [SetDeviceMethod.TORCH_CUDA_SET, SetDeviceMethod.COLLECTIVE_ARGUMENT],
    )
    @parametrize("group_rank", [True, False])
    def test_broadcast_object_list_subgroup(
        self, set_device: SetDeviceMethod, group_rank
    ):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        if set_device == SetDeviceMethod.TORCH_CUDA_SET:
            device_module.set_device(self.local_rank)
            device = None
        else:
            device = torch.device(f"{device_type}:{self.local_rank:d}")
        if self.rank == 0 or self.rank == 2:
            x = [{}]
            if group_rank:
                c10d.broadcast_object_list(
                    x, group_src=1, group=subgroup, device=device
                )
            else:
                c10d.broadcast_object_list(
                    x, src=self.rank + 1, group=subgroup, device=device
                )
            expected = [{"rank": self.rank + 1}]
            self.assertEqual(x, expected)
        else:
            x = [{"rank": self.rank}]
            if group_rank:
                c10d.broadcast_object_list(
                    x, group_src=1, group=subgroup, device=device
                )
            else:
                c10d.broadcast_object_list(
                    x, src=self.rank, group=subgroup, device=device
                )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    def test_scatter_subgroup(self, group_rank):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        device = torch.device(f"{device_type}:{self.local_rank:d}")
        x = torch.empty((10,), device=device)
        expected = torch.ones((10,), device=device) * self.rank
        if self.rank == 0 or self.rank == 2:
            if group_rank:
                c10d.scatter(x, scatter_list=None, group_src=1, group=subgroup)
            else:
                c10d.scatter(x, scatter_list=None, src=self.rank + 1, group=subgroup)
        else:
            scatter_list = [
                torch.ones((10,), device=device) * (self.rank - 1),
                torch.ones((10,), device=device) * self.rank,
            ]
            if group_rank:
                c10d.scatter(x, scatter_list=scatter_list, group_src=1, group=subgroup)
            else:
                c10d.scatter(
                    x, scatter_list=scatter_list, src=self.rank, group=subgroup
                )
        self.assertEqual(x, expected)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("group_rank", [True, False])
    def test_scatter_object_list_subgroup(self, group_rank):
        world_size = 4
        if self.rank >= world_size:
            return
        subgroup = self._init_two_pg2_subgroups(world_size)
        device_module.set_device(self.local_rank)
        scatter_object_output_list = [None]
        expected = [{"rank": self.rank}]
        if self.rank == 0 or self.rank == 2:
            if group_rank:
                c10d.scatter_object_list(
                    scatter_object_output_list=scatter_object_output_list,
                    scatter_object_input_list=None,
                    group_src=1,
                    group=subgroup,
                )
            else:
                c10d.scatter_object_list(
                    scatter_object_output_list=scatter_object_output_list,
                    scatter_object_input_list=None,
                    src=self.rank + 1,
                    group=subgroup,
                )

        else:
            scatter_object_input_list = [
                {"rank": self.rank - 1},
                {"rank": self.rank},
            ]
            if group_rank:
                c10d.scatter_object_list(
                    scatter_object_output_list=scatter_object_output_list,
                    scatter_object_input_list=scatter_object_input_list,
                    group_src=1,
                    group=subgroup,
                )
            else:
                c10d.scatter_object_list(
                    scatter_object_output_list=scatter_object_output_list,
                    scatter_object_input_list=scatter_object_input_list,
                    src=self.rank,
                    group=subgroup,
                )
        self.assertEqual(scatter_object_output_list, expected)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(4)
    @parametrize("float8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    def test_broadcast_float8(self, float8_dtype):
        device = torch.device(f"{device_type}:{self.local_rank}")
        if not sm_is_or_higher_than(device, 9, 0):
            self.skipTest("FP8 broadcast natively supported on sm90+")
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        src_rank = 0
        if self.rank == src_rank:
            tensor = torch.arange(8, device=device, dtype=torch.float32).to(
                float8_dtype
            )
        else:
            tensor = torch.empty(8, device=device, dtype=float8_dtype)

        expected = torch.arange(8, device=device, dtype=torch.float32).to(float8_dtype)

        dist.broadcast(tensor, src=src_rank)
        self.assertEqual(tensor, expected)


instantiate_parametrized_tests(LargeCommTest)


class SparseCollective(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self):
        return 1

    def setUp(self):
        super().setUp()
        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    class ToyModel(nn.Module):
        def __init__(self, rank, vocab_size, embedding_dim):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, sparse=True).to(
                rank
            )
            self.linear = nn.Linear(embedding_dim, 1).to(rank)

        def forward(self, inputs):
            embedded = self.embedding(inputs)
            # embedded shape: (batch_size, sequence_length, embedding_dim)
            flattened = torch.mean(embedded, dim=1)
            # flattened shape: (batch_size, embedding_dim)
            output = self.linear(flattened)
            # output shape: (batch_size, 1)
            return output

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    @xfailIf(TEST_XPU)  # no SparseXPU c10d::allreduce_: #torch-xpu-ops/5385
    def test_ddp_set_sparse_metadata(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )

        vocab_size = 5

        model = SparseCollective.ToyModel(
            self.rank, vocab_size=vocab_size, embedding_dim=10
        )
        ddp_model = DistributedDataParallel(model)
        inputs = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 0, 0]]).to(self.local_rank)
        # set sparse metadata on the DDP model
        indices = torch.Tensor(list(range(vocab_size)))
        ddp_model._set_sparse_metadata({"embedding.weight": indices})
        # forward pass
        try:
            output = ddp_model(inputs)
            loss = output.sum()

            # backward pass
            loss.backward()
            self.assertTrue(ddp_model.module.embedding.weight.grad.indices, indices)
        except RuntimeError as e:
            if "NCCL does not support all_reduce with sparse tensors" in str(e):
                pass
            else:
                # Rethrow the exception if it's a different error
                raise


class ProcessGroupNCCLOneRankTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self):
        return 1

    def setUp(self):
        super().setUp()
        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu(1)
    def test_reduce_scatter(self):
        """
        This is testing against a known bug in NCCL.

        TODO: remove once this is fixed upstream

        https://github.com/pytorch/pytorch/issues/168092
        https://github.com/NVIDIA/nccl/issues/1950
        """
        device = torch.device(f"{device_type}:{self.local_rank:d}")

        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            device_id=device,
        )

        size = 8192 + 1  # known bad size
        input_tensor = torch.randn(size, dtype=torch.bfloat16, device=device)

        with self.subTest("reduce_scatter"):
            output_tensor = torch.zeros(size, dtype=torch.bfloat16, device=device)
            dist.reduce_scatter(
                output=output_tensor,
                input_list=[input_tensor],
                op=dist.ReduceOp.AVG,
            )
            torch.testing.assert_close(output_tensor, input_tensor)

        with self.subTest("reduce_scatter_tensor"):
            output_tensor = torch.zeros(size, dtype=torch.bfloat16, device=device)
            dist.reduce_scatter_single(
                output=output_tensor,
                input=input_tensor,
                op=dist.ReduceOp.AVG,
            )
            torch.testing.assert_close(output_tensor, input_tensor)

        with self.subTest("reduce_scatter_tensor_coalesced"):
            output_tensor = torch.zeros(size, dtype=torch.bfloat16, device=device)
            with dist._coalescing_manager():
                dist.reduce_scatter_single(
                    output=output_tensor,
                    input=input_tensor,
                    op=dist.ReduceOp.AVG,
                )
            torch.testing.assert_close(output_tensor, input_tensor)


class NCCLTraceTestBase(MultiProcessTestCase):
    def setUp(self):
        super().setUp()
        os.environ[f"{BACKEND_ENV_PREFIX}_ENABLE_TIMING"] = (
            "0"  # see 'timing_enabled' parametrized tests
        )
        os.environ["TORCH_FR_BUFFER_SIZE"] = "1000"
        os.environ[f"{FR_ENV_PREFIX}_DUMP_ON_TIMEOUT"] = "1"
        self.tempdir = tempfile.TemporaryDirectory()
        os.environ["TORCH_FR_DUMP_TEMP_FILE"] = self._trace_basename()
        os.environ[f"{FR_ENV_PREFIX}_DEBUG_INFO_PIPE_FILE"] = self._trace_basename()
        self._spawn_processes()

    @classmethod
    def _run(
        cls,
        parent_conn,
        rank: int,
        test_name: str,
        file_name: str,
        parent_pipe,
        **kwargs,
    ) -> None:
        cls.parent = parent_conn
        super()._run(rank, test_name, file_name, parent_pipe)

    @property
    def local_device(self):
        return torch.device(device_type, self.local_rank)

    def _join_processes(self, fn):
        # We need to patch sys.exit() as skip_if will use sys.exit() and
        # the exit code from the this process will not be caught.
        with mock.patch("sys.exit"):
            fn()
        super()._join_processes(fn)

    def _spawn_processes(self) -> None:
        proc = torch.multiprocessing.get_context("spawn").Process
        self.children_pipes = []
        parent_pipes = []
        for _ in range(self.world_size):
            parent_conn, child_conn = torch.multiprocessing.Pipe()
            self.children_pipes.append(child_conn)
            parent_pipes.append(parent_conn)
        piter = iter(parent_pipes)

        def wrap(*positional, args, **kwargs):
            args = (next(piter), *args)
            return proc(*positional, args=args, **kwargs)

        self._start_processes(wrap)

    def _create_process_group_nccl(self):
        store = dist.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            NCCL_BACKEND, world_size=self.world_size, rank=self.rank, store=store
        )
        pg = c10d.distributed_c10d._get_default_group()
        return pg

    def tearDown(self):
        os.environ.pop("TORCH_FR_DUMP_TEMP_FILE", None)
        os.environ.pop(f"{FR_ENV_PREFIX}_DEBUG_INFO_PIPE_FILE", None)
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def world_size(self):
        return 2

    def _trace_basename(self):
        # we pass the base to the env, and the dump util will append rank
        return os.path.join(self.tempdir.name, "trace_")

    def _trace_name(self, rank):
        return self._trace_basename() + str(rank)

    def started_or_scheduled(self, timing_enabled):
        return "started" if timing_enabled else "scheduled"


class NCCLTraceTest(NCCLTraceTestBase):
    hw_classification = HardwareClassification.CUDA

    def _verify_trace(self, t, include_collectives, timing_enabled, is_json):
        ver = t["version"]
        self.assertEqual(ver, "2.10")
        comm_lib_version = t["comm_lib_version"]
        self.assertEqual(comm_lib_version, _comm_lib_version())
        pg_config = t["pg_config"]
        self.assertEqual(len(pg_config), 1)
        default_pg_info = pg_config["0"]
        self.assertIn("name", default_pg_info)
        self.assertIn("desc", default_pg_info)
        self.assertIn("ranks", default_pg_info)
        pg_status = t["pg_status"]
        self.assertEqual(len(pg_status), 1)
        self.assertEqual(str(pg_status["0"]["last_enqueued_collective"]), "2")
        self.assertEqual(str(pg_status["0"]["last_completed_collective"]), "2")
        self.assertEqual(
            str(pg_status["0"]["last_started_collective"]),
            "2" if timing_enabled else "-1",
        )
        global_ranks = pg_config["0"]["ranks"]
        self.assertEqual(len(json.loads(global_ranks)), self.world_size)
        if include_collectives:
            self.assertEqual(len(t["entries"]), 2)
            t = t["entries"]
            last = t[-1]
            self.assertEqual(last["thread_id"], str(threading.current_thread().ident))
            self.assertEqual(last["thread_name"], "fr_test_thread")
            self.assertEqual(last["process_group"], ("0", "default_pg"))
            self.assertEqual(last["state"], "completed")
            s = last["time_discovered_started_ns"]
            f = last["time_discovered_completed_ns"]
            self.assertEqual(last["record_id"], 1)
            self.assertIsNotNone(f)
            if timing_enabled:
                self.assertIsNotNone(s)
                self.assertTrue(s <= f)
            # we don't collect stack traces in JSON at the moment
            if not is_json:
                self.assertIn("test_c10d_nccl.py", str(last["frames"]))
            self.assertEqual(last["input_sizes"], ((3, 4),))
            self.assertEqual(last["input_dtypes"], ["Float"])
            self.assertEqual(last["output_sizes"], ((3, 4),))
            self.assertEqual(last["output_dtypes"], ["Float"])
            self.assertEqual(last["collective_seq_id"], 2)
            self.assertEqual(last["timeout_ms"], 600000)
            now = datetime.now()
            event_created_time = datetime.fromtimestamp(
                last["time_created_ns"] / 1000000000
            )
            before_test = now - timedelta(minutes=1)
            self.assertTrue(before_test < event_created_time < now)
            if timing_enabled:
                # very loose bounds, measured 0.036 ms on devgpu
                self.assertTrue(0 < last["duration_ms"] < 100)
            else:
                self.assertTrue("duration_ms" not in last)
        else:
            self.assertTrue("entries" not in t)

    def load_libpthread_or_libc(self):
        import ctypes.util

        for base in ("pthread", "c"):
            path = ctypes.util.find_library(base)
            if path:
                try:
                    return ctypes.CDLL(path)
                except OSError:
                    continue
        raise RuntimeError("Could not load pthread or libc")

    # Directly set thread name using threading.current_thread().name does not work
    # because we use pthread_getname_np to get the thread’s OS-level name in C++
    def set_thread_name(self, name):
        import ctypes

        lib = self.load_libpthread_or_libc()
        pthread_self = lib.pthread_self
        pthread_self.restype = ctypes.c_void_p
        pthread_setname_np = lib.pthread_setname_np
        pthread_setname_np.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        # Get current pthread handle
        tid = pthread_self()

        # Set name
        pthread_setname_np(tid, name.encode())

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("timing_enabled", [True, False])
    @parametrize("include_collectives", [True, False])
    @xfailIf(TEST_XPU)  # XCCL lacks waitForPendingWorks: #torch-xpu-ops/5385
    def test_short_json(self, timing_enabled, include_collectives):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(2):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()
        t = json.loads(_dump_fr_trace_json(includeCollectives=include_collectives))
        self._verify_trace(t, include_collectives, timing_enabled, True)
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("timing_enabled", [True, False])
    @parametrize("include_collectives", [True, False])
    @xfailIf(TEST_XPU)  # XCCL FR does not mark works completed: #torch-xpu-ops/5381
    def test_short_pickle(self, timing_enabled, include_collectives):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(2):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()
        t = pickle.loads(
            torch._C._distributed_c10d._dump_nccl_trace(
                includeCollectives=include_collectives
            )
        )
        self._verify_trace(
            t,
            include_collectives=include_collectives,
            timing_enabled=timing_enabled,
            is_json=True,
        )
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL lacks waitForPendingWorks: #torch-xpu-ops/5385
    @parametrize("timing_enabled", [True, False])
    def test_fr_record_reset(self, timing_enabled):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(5):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()
        torch._C._distributed_c10d._reset_fr_recording_nccl()
        for _ in range(4):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()
        t = pickle.loads(torch._C._distributed_c10d._dump_nccl_trace())
        self.assertEqual(len(t["entries"]), 4)
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_dump_pipe(self):
        def open_file_with_timeout(file_path, mode, timeout=1.0):
            start_time = time.time()
            while time.time() - start_time < timeout:
                if os.path.exists(file_path):
                    return open(file_path, mode)
                time.sleep(0.1)
            raise FileNotFoundError

        if self.rank == self.MAIN_PROCESS_RANK:
            for c in self.children_pipes:
                self.assertEqual(c.recv(), "next")

            dump_file = self._trace_name(rank=0)
            pipe_file = dump_file + ".pipe"
            with open_file_with_timeout(pipe_file, "w") as f:
                f.write("1\n")
            with open_file_with_timeout(dump_file, "rb", timeout=10.0) as f:
                self.assertTrue("all_reduce" in str(pickle.load(f)))

            for c in self.children_pipes:
                c.send("next")
            return

        pg = self._create_process_group_nccl()
        device = self.local_device
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(2):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        self.parent.send("next")
        self.parent.recv()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL FR does not mark works completed: #torch-xpu-ops/5381
    def test_long(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        device = self.local_device
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(2):
            # test some other primitives to make sure
            # their strings are valid
            xs = [torch.ones(3, 4, device=device)]
            pg.broadcast(xs).wait()
            pg.allreduce(xs).wait()
            pg.reduce(xs).wait()
            ys = [[torch.empty(3, 4, device=device) for _ in range(self.world_size)]]
            pg.allgather(ys, xs).wait()
            pg.reduce_scatter(xs, ys).wait()
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        t = pickle.loads(_dump_fr_trace())
        t = t["entries"]
        self.assertEqual(len(t), 10)
        first = t[0]
        last = t[-1]
        self.assertEqual(last["profiling_name"], f"{COLL_PREFIX}:all_reduce")
        self.assertEqual(last["state"], "completed")
        self.assertIn("test_c10d_nccl.py", str(last["frames"]))
        self.assertEqual(last["input_sizes"], ((3, 4),))
        self.assertEqual(last["input_dtypes"], ["Float"])
        self.assertEqual(last["output_sizes"], ((3, 4),))
        self.assertEqual(last["output_dtypes"], ["Float"])
        self.assertEqual(last["timeout_ms"], 600000)
        self.assertEqual(last["collective_seq_id"] - first["collective_seq_id"], 9)
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    def test_barrier_profiling(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        device = self.local_device
        a = torch.full((3, 4), float(self.rank), device=device)
        opts = c10d.BarrierOptions()
        opts.device_ids = [device.index]
        f = pg._get_backend(device).barrier(opts)
        f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        t = pickle.loads(_dump_fr_trace())
        t = t["entries"]
        self.assertEqual(len(t), 2)
        first = t[0]
        last = t[-1]
        self.assertEqual(first["profiling_name"], f"{COLL_PREFIX}:all_reduce_barrier")
        self.assertEqual(last["profiling_name"], f"{COLL_PREFIX}:all_reduce")
        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL FR does not mark works completed: #torch-xpu-ops/5381
    def test_trace_while_all_works_retired(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        device = self.local_device
        # send more works than the buffer size to overwrite the previous entry
        for _ in range(12):
            a = [torch.ones(3, 4, device=device)]
            pg.broadcast(a).wait()
        device_module.synchronize(device=device)

        # wait for all works to be retired
        pg._wait_for_pending_works()
        t = pickle.loads(_dump_fr_trace())
        t = t["entries"]
        self.assertEqual(len(t), 10)
        last = t[-1]
        self.assertEqual(last["retired"], True)
        self.assertEqual(last["state"], "completed")

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("timing_enabled", [True, False])
    @parametrize("only_active", [True, False])
    @xfailIf(TEST_XPU)  # XCCL FR does not mark works completed: #torch-xpu-ops/5381
    def test_trace_while_active(self, timing_enabled, only_active):
        if self.rank == self.MAIN_PROCESS_RANK:
            for c in self.children_pipes:
                self.assertEqual(c.recv(), "next")
            for c in self.children_pipes:
                c.send("next")
            return

        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        with device_module.device(device):
            a = torch.full((3, 4), float(self.rank), device=device)

            pg.allreduce(a).wait()
            e = device_module.Event()
            e.record()
            if self.rank != 0:
                pg.allreduce(a).wait()
            e.synchronize()
            t = pickle.loads(_dump_fr_trace(onlyActive=only_active))
            t = t["entries"]
            if only_active:
                if self.rank == 0:
                    self.assertEqual(len(t), 0)
                else:
                    self.assertEqual(len(t), 1)
            if not only_active:
                if self.rank == 0:
                    self.assertEqual(
                        t[-1]["profiling_name"], f"{COLL_PREFIX}:all_reduce"
                    )
                    self.assertEqual(t[-1]["collective_seq_id"], 1)
                    self.assertEqual(t[-1]["state"], "completed")
                else:
                    self.assertEqual(
                        t[-1]["profiling_name"], f"{COLL_PREFIX}:all_reduce"
                    )
                    self.assertEqual(t[-1]["collective_seq_id"], 2)

                    # ROCm runtime used to call uSleep(20 µs)inside the default‑signal busy-wait loop.
                    # Now, this sleep is removed which lets the host thread spin continuously
                    # Therefore, the state can either be scheduled or started before test dumps the trace.
                    if (
                        torch.version.hip
                        and _get_torch_rocm_version() >= (6, 4)
                        and timing_enabled
                    ):
                        if t[-1]["state"] not in ("scheduled", "started"):
                            raise AssertionError(
                                f"Expected state in ('scheduled', 'started'), got {t[-1]['state']}"
                            )
                    else:
                        self.assertEqual(
                            t[-1]["state"], self.started_or_scheduled(timing_enabled)
                        )

            self.parent.send("next")
            self.assertEqual("next", self.parent.recv())
            if self.rank == 0:
                pg.allreduce(a).wait()
            device_module.synchronize(device=device)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize("timing_enabled", [True, False])
    @xfailIf(TEST_XPU)  # XCCL FR does not mark works completed: #torch-xpu-ops/5381
    def test_trace_while_stuck(self, timing_enabled):
        if self.rank == self.MAIN_PROCESS_RANK:
            for c in self.children_pipes:
                self.assertEqual(c.recv(), "next")
            for c in self.children_pipes:
                c.send("next")
            return

        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        device = self.local_device
        with device_module.device(device):
            a = torch.full((3, 4), float(self.rank), device=device)

            pg.allreduce(a).wait()
            e = device_module.Event()
            e.record()

            def gather_trace():
                e.synchronize()
                # give the other thread some time to fill the cuda buffer
                time.sleep(5)
                t = pickle.loads(_dump_fr_trace())
                t = t["entries"]
                self.assertEqual(t[-1]["profiling_name"], f"{COLL_PREFIX}:all_reduce")
                if self.rank == 0:
                    self.assertEqual(t[-1]["collective_seq_id"], 1)
                    self.assertEqual(t[-1]["state"], "completed")
                else:
                    self.assertEqual(t[-1]["collective_seq_id"], 2)
                    self.assertEqual(
                        t[-1]["state"], self.started_or_scheduled(timing_enabled)
                    )
                    self.assertIsNone(t[-1]["time_discovered_completed_ns"])
                # this will eventually cause the missing rank 0
                # to continue which will unblock the non-zero ranks
                self.parent.send("next")

            if self.rank != 0:
                pg.allreduce(a).wait()
                th = threading.Thread(target=gather_trace)
                th.start()
                # fill the cuda buffer, at around 1024 events
                # this will stall
                for _ in range(2000):
                    a = a + a
                th.join()
            else:
                gather_trace()

            self.assertEqual("next", self.parent.recv())
            if self.rank == 0:
                pg.allreduce(a).wait()
            device_module.synchronize(device=device)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize(
        "op_sizes_per_coalesce",
        [
            [(2, 3)],
            [(2, 3), (5, 5), (1,)],
        ],
    )
    @parametrize("timing_enabled", [True, False])
    @xfailIf(TEST_XPU)  # XCCL FR does not mark works completed: #torch-xpu-ops/5381
    def test_batched_send_recv(self, op_sizes_per_coalesce, timing_enabled):
        """
        'WorkEnqueue' was skipped for isendirecv, leading to segfault on dump_entries when update_state tried to use
        a destructed Work obj's cuda events
        """

        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        num_coalesced_ops = 20
        ops_per_coalesce = len(op_sizes_per_coalesce)
        for _ in range(num_coalesced_ops):
            ops = []
            for input_sizes in op_sizes_per_coalesce:
                tensor = torch.zeros(input_sizes).to(self.local_device)
                if self.rank == 0:
                    ops.append(dist.P2POp(dist.irecv, tensor, 1))
                elif self.rank == 1:
                    tensor *= 2
                    ops.append(dist.P2POp(dist.isend, tensor, 0))

            dist.batch_isend_irecv(ops).pop().wait()

        device_module.synchronize(device=self.local_device)

        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            pg._wait_for_pending_works()

        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), num_coalesced_ops * (ops_per_coalesce + 1))

        expected_record_id = 0
        expected_seq = 1
        expected_op_id = 1
        for seq in range(num_coalesced_ops):
            first_op = seq * (ops_per_coalesce + 1)
            coalesced_op = first_op + ops_per_coalesce
            for p2p_op_idx, input_sizes in zip(
                range(first_op, coalesced_op, 1), op_sizes_per_coalesce
            ):
                # the individual ops inside the coalescing group the individual op metadata,
                # but not the timing info coming from the actual coalesced kernel
                profiling_name = (
                    f"{COLL_PREFIX}:recv 0<-1"
                    if self.rank == 0
                    else f"{COLL_PREFIX}:send 1->0"
                )
                self.assertEqual(
                    t["entries"][p2p_op_idx]["record_id"], expected_record_id
                )
                expected_record_id += 1
                self.assertEqual(
                    t["entries"][p2p_op_idx]["profiling_name"], profiling_name
                )
                # we don't increment collective_seq_id for p2p ops.
                self.assertEqual(t["entries"][p2p_op_idx]["collective_seq_id"], 0)
                self.assertEqual(t["entries"][p2p_op_idx]["p2p_seq_id"], expected_seq)
                self.assertEqual(t["entries"][p2p_op_idx]["op_id"], expected_op_id)
                expected_op_id += 1
                self.assertEqual(t["entries"][p2p_op_idx]["input_sizes"], [input_sizes])
                self.assertEqual(
                    t["entries"][p2p_op_idx]["output_sizes"], [input_sizes]
                )
                # duration doesn't get tagged onto individual ops yet, nor is their state updated
                self.assertEqual(t["entries"][p2p_op_idx]["state"], "scheduled")
                self.assertTrue("duration_ms" not in t["entries"][p2p_op_idx])

            # the coalesced op has no metadata but indicates that coalescing was used,
            # and accurately reflects the timing and state info for the whole group
            self.assertEqual(
                t["entries"][coalesced_op]["record_id"], expected_record_id
            )
            expected_record_id += 1
            self.assertEqual(
                t["entries"][coalesced_op]["profiling_name"], f"{COLL_PREFIX}:coalesced"
            )
            self.assertEqual(t["entries"][coalesced_op]["p2p_seq_id"], expected_seq)
            expected_seq += 1
            self.assertEqual(t["entries"][coalesced_op]["state"], "completed")
            self.assertEqual(t["entries"][coalesced_op]["input_sizes"], [])
            self.assertEqual(t["entries"][coalesced_op]["output_sizes"], [])
            if timing_enabled:
                duration = t["entries"][coalesced_op]["duration_ms"]
                self.assertTrue(0.001 < duration < 10000, duration)
            else:
                self.assertTrue("duration_ms" not in t["entries"][coalesced_op])
            self.assertEqual(t["entries"][coalesced_op]["timeout_ms"], 600000)

    # timing_enabled=True on XPU: XCCL flight recorder does not mark works completed: #torch-xpu-ops/5381
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    @parametrize(
        "op_sizes_per_coalesce",
        [
            [(2, 3)],
            [(2, 3), (5, 5), (1,)],
        ],
    )
    @parametrize(
        "timing_enabled", [subtest(True, decorators=[xfailIf(TEST_XPU)]), False]
    )
    def test_batched_send_recv_compiled(self, op_sizes_per_coalesce, timing_enabled):
        def _pattern(tensors):
            ops = list()
            for tensor in tensors:
                if self.rank == 0:
                    ops.append(dist.P2POp(dist.irecv, tensor, 1))
                elif self.rank == 1:
                    ops.append(dist.P2POp(dist.isend, tensor, 0))
                else:
                    raise NotImplementedError
            for work in dist.batch_isend_irecv(ops):
                work.wait()

        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        compiled_fn = torch.compile(_pattern)

        num_coalesced_ops = 20
        ops_per_coalesce = len(op_sizes_per_coalesce)

        for _ in range(num_coalesced_ops):
            if self.rank == 0:
                tensors = [
                    torch.zeros(input_sizes).to(self.local_device)
                    for input_sizes in op_sizes_per_coalesce
                ]
            elif self.rank == 1:
                tensors = [
                    torch.full(input_sizes, 2.0).to(self.local_device)
                    for input_sizes in op_sizes_per_coalesce
                ]
            else:
                raise NotImplementedError

            compiled_fn(tensors)
            if self.rank == 0:
                self.assertEqual(len(tensors), ops_per_coalesce)
                for tensor, input_sizes in zip(tensors, op_sizes_per_coalesce):
                    self.assertEqual(
                        tensor, torch.full(input_sizes, 2.0, device=self.local_device)
                    )

        torch.accelerator.synchronize()

        if timing_enabled:
            time.sleep(1)

        t = pickle.loads(_dump_fr_trace())
        self.assertTrue(len(t["entries"]) > 0)
        expected_total_entries = num_coalesced_ops * (ops_per_coalesce + 1)
        self.assertEqual(len(t["entries"]), expected_total_entries)

        for seq in range(num_coalesced_ops):
            coalesced_op_idx = seq * (ops_per_coalesce + 1) + ops_per_coalesce

            self.assertEqual(
                t["entries"][coalesced_op_idx]["profiling_name"],
                f"{COLL_PREFIX}:coalesced",
            )
            try:
                self.assertEqual(t["entries"][coalesced_op_idx]["state"], "completed")
            except Exception:
                self.assertEqual(t["entries"][coalesced_op_idx]["state"], "scheduled")

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    def test_compiled_fire_and_forget_isend(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device = torch.device(f"{device_type}:{self.local_rank}")

        @torch.compile(fullgraph=True)
        def fn(x):
            if self.rank == 0:
                dist.isend(x, dst=1)
            else:
                dist.irecv(x, src=0)
            return x

        if self.rank == 0:
            x = torch.ones(4, device=device) * 42
            out = fn(x)
            self.assertEqual(out, x)
        else:
            x = torch.zeros(4, device=device)
            out = fn(x)
            expected = torch.ones(4, device=device) * 42
            self.assertEqual(out, expected)
            self.assertEqual(x, expected)

        device_module.synchronize(device=device)

    def _single_isend_with_wait_pattern(self, tensor, dst_rank):
        req = dist.isend(tensor, dst_rank)
        req.wait()
        return req

    def _single_irecv_with_wait_pattern(self, tensor, src_rank):
        req = dist.irecv(tensor, src_rank)
        req.wait()
        return req

    def _paired_isend_irecv_with_waits_pattern(
        self, send_tensor, recv_tensor, peer_rank
    ):
        if self.rank == 0:
            send_req = dist.isend(send_tensor, peer_rank)
            recv_req = dist.irecv(recv_tensor, peer_rank)
        else:
            recv_req = dist.irecv(recv_tensor, peer_rank)
            send_req = dist.isend(send_tensor, peer_rank)

        send_req.wait()
        recv_req.wait()
        return send_req, recv_req

    def _multiple_isend_with_waits_pattern(self, tensors, dst_rank):
        reqs = []
        for tensor in tensors:
            req = dist.isend(tensor, dst_rank)
            reqs.append(req)

        for req in reqs:
            req.wait()
        return reqs

    def _multiple_irecv_with_waits_pattern(self, tensors, src_rank):
        reqs = []
        for tensor in tensors:
            req = dist.irecv(tensor, src_rank)
            reqs.append(req)

        for req in reqs:
            req.wait()
        return reqs

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    def test_compiled_isend_with_wait(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device = torch.device(f"{device_type}:{self.local_rank}")

        compiled_isend_wait = torch.compile(self._single_isend_with_wait_pattern)
        compiled_irecv_wait = torch.compile(self._single_irecv_with_wait_pattern)

        if self.rank == 0:
            tensor = torch.ones(10, device=device) * 42
            compiled_isend_wait(tensor, 1)
        elif self.rank == 1:
            tensor = torch.zeros(10, device=device)
            compiled_irecv_wait(tensor, 0)
            self.assertEqual(tensor, torch.ones(10, device=device) * 42)

        device_module.synchronize(device=device)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    def test_compiled_with_reduce_overhead(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device = torch.device(f"{device_type}:{self.local_rank}")
        peer = 1 - self.rank

        def f(tensor):
            recv_buf = torch.empty_like(tensor)
            work = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, tensor, peer),
                    dist.P2POp(dist.irecv, recv_buf, peer),
                ]
            )
            for w in work:
                w.wait()
            return recv_buf

        compiled_f = torch.compile(f, mode="reduce-overhead")
        tensor = torch.ones(10, device=device) * self.rank
        result = compiled_f(tensor)
        device_module.synchronize(device=device)
        expected = torch.ones(10, device=device) * peer
        self.assertEqual(result, expected)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    @parametrize("tensor_size", [(10,), (5, 5), (2, 3, 4)])
    def test_compiled_paired_isend_irecv_with_waits(self, tensor_size):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device = torch.device(f"{device_type}:{self.local_rank}")

        compiled_paired_comm = torch.compile(
            self._paired_isend_irecv_with_waits_pattern
        )

        send_tensor = torch.ones(tensor_size, device=device) * (self.rank + 1)
        recv_tensor = torch.zeros(tensor_size, device=device)

        peer_rank = 1 if self.rank == 0 else 0
        compiled_paired_comm(send_tensor, recv_tensor, peer_rank)

        expected_recv = torch.ones(tensor_size, device=device) * (peer_rank + 1)
        self.assertEqual(recv_tensor, expected_recv)

        device_module.synchronize(device=device)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    @parametrize("num_tensors", [1, 3, 5])
    def test_compiled_multiple_isend_with_waits(self, num_tensors):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device = torch.device(f"{device_type}:{self.local_rank}")

        compiled_multi_isend = torch.compile(self._multiple_isend_with_waits_pattern)
        compiled_multi_irecv = torch.compile(self._multiple_irecv_with_waits_pattern)

        if self.rank == 0:
            tensors = [torch.ones(10, device=device) * i for i in range(num_tensors)]
            compiled_multi_isend(tensors, 1)

        elif self.rank == 1:
            tensors = [torch.zeros(10, device=device) for _ in range(num_tensors)]
            compiled_multi_irecv(tensors, 0)

            for i, tensor in enumerate(tensors):
                expected = torch.ones(10, device=device) * i
                self.assertEqual(tensor, expected)

        device_module.synchronize(device=device)

    def _iterative_communication_pattern(self, tensor_size, num_iterations, peer_rank):
        device = torch.device(f"{device_type}:{self.local_rank}")
        for i in range(num_iterations):
            if self.rank == 0:
                tensor = torch.ones(tensor_size, device=device) * i
                req = dist.isend(tensor, peer_rank)
                req.wait()
            else:
                tensor = torch.zeros(tensor_size, device=device)
                req = dist.irecv(tensor, peer_rank)
                req.wait()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    @parametrize("num_iterations", [5, 10])
    def test_compiled_iterative_communication_with_waits(self, num_iterations):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device = torch.device(f"{device_type}:{self.local_rank}")

        compiled_iterative_comm = torch.compile(self._iterative_communication_pattern)

        peer_rank = 1 if self.rank == 0 else 0
        tensor_size = (100,)

        compiled_iterative_comm(tensor_size, num_iterations, peer_rank)

        device_module.synchronize(device=device)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    def test_compiled_isend_irecv_timing_stress_with_waits(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        pg._enable_collectives_timing()
        device = torch.device(f"{device_type}:{self.local_rank}")

        compiled_isend_wait = torch.compile(self._single_isend_with_wait_pattern)
        compiled_irecv_wait = torch.compile(self._single_irecv_with_wait_pattern)

        num_iterations = 50

        for i in range(num_iterations):
            if self.rank == 0:
                tensor = torch.ones(100, device=device) * i
                compiled_isend_wait(tensor, 1)
            elif self.rank == 1:
                tensor = torch.zeros(100, device=device)
                compiled_irecv_wait(tensor, 0)
                expected = torch.ones(100, device=device) * i
                self.assertEqual(tensor, expected)

        device_module.synchronize(device=device)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    def test_p2p_interleave(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device_module.set_device(self.local_rank)

        def _kernel(x0, x1, y0, y1):
            r = dist.get_rank()
            w = dist.get_world_size()
            nxt = (r + 1) % w
            prv = (r - 1) % w
            work = dist.batch_isend_irecv(
                [
                    dist.P2POp(
                        dist.isend,
                        x0,
                        nxt,
                    ),
                    dist.P2POp(
                        dist.irecv,
                        y0,
                        prv,
                    ),
                ]
            )
            t0 = x0 * 2 + 1
            for ww in work:
                ww.wait()
            a = y0 + t0
            work = dist.batch_isend_irecv(
                [
                    dist.P2POp(
                        dist.isend,
                        a,
                        nxt,
                    ),
                    dist.P2POp(
                        dist.irecv,
                        y1,
                        prv,
                    ),
                ]
            )
            t1 = a * 1.000244140625
            for ww in work:
                ww.wait()
            return y1 + t1

        r = self.rank
        M, N = 1024, 1024
        x0_e = torch.full((M, N), r + 1, device=device_type, dtype=torch.float32)
        x1_e = torch.full((M, N), r + 2, device=device_type, dtype=torch.float32)
        y0_e = torch.zeros_like(x0_e)
        y1_e = torch.zeros_like(x0_e)
        out_e = _kernel(x0_e, x1_e, y0_e, y1_e)

        x0_c = x0_e.clone()
        x1_c = x1_e.clone()
        y0_c = torch.zeros_like(x0_c)
        y1_c = torch.zeros_like(x0_c)

        kernel_compiled = torch.compile(_kernel)
        _ = kernel_compiled(x0_c, x1_c, y0_c, y1_c)
        y0_c.zero_()
        y1_c.zero_()

        out_c = kernel_compiled(x0_c, x1_c, y0_c, y1_c)
        diff = (out_e - out_c).abs()
        local_max = diff.max()
        dist.all_reduce(local_max, op=dist.ReduceOp.MAX)
        self.assertLess(float(local_max.item()), 1e-3)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @torch._dynamo.config.patch({"enable_p2p_compilation": True})
    @parametrize("num_steps", [2, 4])
    @parametrize("M", [256, 1024])
    def test_compiled_ring_attention_pattern(self, num_steps, M):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        self._create_process_group_nccl()
        device_module.set_device(self.local_rank)
        device = self.local_device
        N = M
        world = dist.get_world_size()
        rank = dist.get_rank()
        nxt = (rank + 1) % world
        prv = (rank - 1) % world

        def ring_attention_kernel(q, k):
            recv_buf = torch.empty_like(k)
            acc = torch.zeros_like(q)
            current_k = k

            for step in range(num_steps):
                work = dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, current_k, nxt),
                        dist.P2POp(dist.irecv, recv_buf, prv),
                    ]
                )
                local_score = torch.mm(q, current_k.t())
                local_out = torch.mm(local_score, current_k)
                acc = acc + local_out * (1.0 / (step + 1))

                for w in work:
                    w.wait()

                current_k = recv_buf * 0.5
                recv_buf = torch.empty_like(k)

            final_score = torch.mm(q, current_k.t())
            final_out = torch.mm(final_score, current_k)
            return acc + final_out

        q = torch.randn(M, N, device=device)
        k = torch.randn(M, N, device=device) * 0.1
        q_e, k_e = q.clone(), k.clone()
        out_e = ring_attention_kernel(q_e, k_e)

        q_c, k_c = q.clone(), k.clone()
        compiled_kernel = torch.compile(ring_attention_kernel)
        out_c = compiled_kernel(q_c, k_c)

        device_module.synchronize(device=device)
        self.assertEqual(out_e, out_c, atol=1e-3, rtol=1e-3)

    # timing_enabled=True on XPU: XCCL flight recorder does not mark works completed: #torch-xpu-ops/5381
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @parametrize(
        "op_sizes",
        [
            [(2, 3)],
            [(2, 3), (5, 5), (1,)],
        ],
    )
    @parametrize(
        "timing_enabled", [subtest(True, decorators=[xfailIf(TEST_XPU)]), False]
    )
    def test_individual_send_recv(self, op_sizes, timing_enabled):
        """
        'WorkEnqueue' was skipped for isendirecv, leading to segfault on dump_entries when update_state tried to use
        a destructed Work obj's cuda events
        """

        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        num_repeats = 10
        ops_per_repeat = len(op_sizes)
        for _ in range(num_repeats):
            for input_sizes in op_sizes:
                tensor = torch.zeros(input_sizes).to(self.local_device)
                if self.rank == 0:
                    dist.recv(tensor, 1)
                elif self.rank == 1:
                    tensor *= 2
                    dist.send(tensor, 0)

        device_module.synchronize(device=self.local_device)
        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            pg._wait_for_pending_works()

        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), num_repeats * (ops_per_repeat))
        expected_seq = 1
        expected_op_id = 1
        for seq in range(num_repeats * ops_per_repeat):
            input_sizes = op_sizes[seq % ops_per_repeat]
            profiling_name = (
                f"{COLL_PREFIX}:recv 0<-1"
                if self.rank == 0
                else f"{COLL_PREFIX}:send 1->0"
            )
            self.assertEqual(t["entries"][seq]["profiling_name"], profiling_name)
            # we don't increment collective_seq_id for p2p ops.
            self.assertEqual(t["entries"][seq]["collective_seq_id"], 0)
            self.assertEqual(t["entries"][seq]["p2p_seq_id"], expected_seq)
            expected_seq += 1
            self.assertEqual(t["entries"][seq]["op_id"], expected_op_id)
            expected_op_id += 1
            self.assertEqual(t["entries"][seq]["input_sizes"], [input_sizes])
            self.assertEqual(t["entries"][seq]["output_sizes"], [input_sizes])
            self.assertEqual(t["entries"][seq]["state"], "completed")

            if timing_enabled:
                duration = t["entries"][seq]["duration_ms"]
                self.assertTrue(0.001 < duration < 10000, duration)
            else:
                self.assertTrue("duration_ms" not in t["entries"][seq])

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @parametrize("timing_enabled", [True, False])
    def test_allgather_uneven(self, timing_enabled):
        if timing_enabled and device_type == "xpu":
            # #torch-xpu-ops/5385
            self.skipTest("XCCL does not implement waitForPendingWorks")
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        output_split_sizes = [i + 1 for i in range(self.world_size)]
        sum_len = sum(output_split_sizes)
        output_tensor = torch.zeros(sum_len, 2).to(self.local_rank)
        expected_tensor = torch.ones(sum_len, 2).to(self.local_rank)
        input_tensor = torch.ones(output_split_sizes[self.rank], 2).to(self.local_rank)

        dist.all_gather(
            list(torch.split(output_tensor, output_split_sizes)), input_tensor
        )
        device_module.synchronize(device=self.local_rank)
        self.assertEqual(output_tensor, expected_tensor)
        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            pg._wait_for_pending_works()

        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), self.world_size + 1)
        for i in range(self.world_size):
            self.assertEqual(
                t["entries"][i]["profiling_name"], f"{COLL_PREFIX}:_broadcast_oop"
            )
            # collective_seq_id should be incremented once.
            self.assertEqual(t["entries"][i]["collective_seq_id"], 1)
            self.assertEqual(t["entries"][i]["input_sizes"], [[i + 1, 2]])
            self.assertEqual(
                t["entries"][i]["output_sizes"],
                [[i + 1, 2]],
            )
            self.assertEqual(t["entries"][i]["state"], "scheduled")
            # No event is recorded for individual ops
            self.assertTrue("time_discovered_completed_ns" in t["entries"][i])
        self.assertEqual(
            t["entries"][self.world_size]["profiling_name"],
            f"{COLL_PREFIX}:ALLGATHER_coalesced",
        )

    # TODO(whc) test out other ops (And combinations of ops, if that's valid?)
    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @parametrize("timing_enabled", [True, False])
    def test_coalescing_manager_collective(self, timing_enabled):
        """
        The coalescing manager api works by accumulating operations in python via a contextmanager, and then making
        one call into c++ to an <op>_coalesced API.  It has limited support for ops and has been added recently to
        avoid overheads of making individual py-cpp calls.  This complicates flight recording..

        For now, flight recording of coalescing_manager collectives is less detailed than cpp coalesced collectives.
        """
        if timing_enabled and device_type == "xpu":
            # #torch-xpu-ops/5385
            self.skipTest("XCCL does not implement waitForPendingWorks")
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        output_tensors = torch.zeros(2, 2).to(self.local_rank)
        input_tensors = [
            torch.ones(2, 2).to(self.local_rank) for _ in range(self.world_size)
        ]

        # TODO(whc) make this work with bigger world or something
        self.assertEqual(self.world_size, 2, self.world_size)

        with dist._coalescing_manager():
            for i in range(self.world_size):
                dist.reduce_scatter_single(output_tensors[i], input_tensors[i])
        self.assertEqual(output_tensors, input_tensors[self.rank] * self.world_size)

        device_module.synchronize(device=self.local_rank)

        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            pg._wait_for_pending_works()

        t = pickle.loads(_dump_fr_trace())

        self.assertEqual(
            len(t["entries"]), 1
        )  # one for the reduce_scatter_tensor_coalesced
        self.assertEqual(
            t["entries"][0]["profiling_name"],
            f"{COLL_PREFIX}:reduce_scatter_tensor_coalesced",
        )
        # collective_seq_id should be incremented once.
        self.assertEqual(t["entries"][0]["collective_seq_id"], 1)
        self.assertEqual(t["entries"][0]["input_sizes"], [[2, 2], [2, 2]])
        self.assertEqual(
            t["entries"][0]["output_sizes"],
            [
                [
                    2,
                ],
                [
                    2,
                ],
            ],
        )
        self.assertEqual(t["entries"][0]["state"], "completed")
        if timing_enabled:
            duration = t["entries"][0]["duration_ms"]
            self.assertTrue(0.001 < duration < 10000, duration)
        else:
            self.assertTrue("duration_ms" not in t["entries"][0])

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL lacks waitForPendingWorks: #torch-xpu-ops/5385
    @parametrize("timing_enabled", [True, False])
    def test_fr_record_reset_circular_buffer_full(self, timing_enabled):
        """
        Test that when the circular buffer in entries_ is full and we call reset,
        then fill the buffer with new entries, dump_entries returns only the new
        entries and not the old ones.
        """
        if self.rank == self.MAIN_PROCESS_RANK:
            return

        # Override buffer size to 10 for faster testing
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"

        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)

        # Fill the buffer completely with 10 entries
        for _ in range(10):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Verify buffer is full with 10 entries
        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), 10)

        # Now reset the flight recorder
        _reset_fr_recording()

        # Add new entries after reset - fill the buffer completely again
        for _ in range(10):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Verify we get exactly 10 new entries, not 20
        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), 10)

        # Verify all entries have the expected properties (from after reset)
        # After reset, record IDs should start from 0 again
        for i, entry in enumerate(t["entries"]):
            self.assertIn("profiling_name", entry)
            self.assertEqual(entry["profiling_name"], f"{COLL_PREFIX}:all_reduce")
            self.assertIn("record_id", entry)
            # Record IDs should be sequential starting from 0 after reset
            self.assertEqual(entry["record_id"], i)

        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL lacks waitForPendingWorks: #torch-xpu-ops/5385
    @parametrize("timing_enabled", [True, False])
    def test_fr_record_reset_partial_overwrite(self, timing_enabled):
        """
        Test that when the circular buffer is full, we reset, and then add fewer
        entries than the buffer size, we only get the new entries.
        This tests that old entries at the end of the circular buffer are properly
        filtered out based on reset_epoch.
        """
        if self.rank == self.MAIN_PROCESS_RANK:
            return

        # Override buffer size to 10 for faster testing
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"

        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)

        # Fill the buffer completely
        for _ in range(10):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Reset the flight recorder
        _reset_fr_recording()

        # Add only 3 new entries (much less than buffer size)
        for _ in range(3):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Verify we only get the 3 new entries, not 10
        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), 3)

        # Verify record IDs start from 0 after reset
        for i, entry in enumerate(t["entries"]):
            self.assertIn("record_id", entry)
            self.assertEqual(entry["record_id"], i)

        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL lacks waitForPendingWorks: #torch-xpu-ops/5385
    @parametrize("timing_enabled", [True, False])
    def test_fr_record_reset_wraparound(self, timing_enabled):
        """
        Test that when we reset in the middle of the circular buffer and then
        wrap around, dump_entries correctly returns only entries from the current
        epoch in the correct order.
        """
        if self.rank == self.MAIN_PROCESS_RANK:
            return

        # Override buffer size to 10 for faster testing
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"

        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)

        # Fill half the buffer
        for _ in range(5):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Reset at this point (reset happens at index 5)
        _reset_fr_recording()

        # Now add 8 entries, which will wrap around
        # (5->9 fills rest of buffer, then 0->2 wraps around)
        for _ in range(8):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Should get exactly 8 entries, properly ordered
        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), 8)

        # Entries should be in chronological order
        # The dump_entries() method returns entries from next_ to end, then 0 to next_
        # After filtering old entries, we should have 8 entries in order
        # Verify record IDs start from 0 after reset (id_ is reset in reset_all())
        for i, entry in enumerate(t["entries"]):
            self.assertIn("profiling_name", entry)
            self.assertIn("record_id", entry)
            self.assertEqual(entry["record_id"], i)

        dist.destroy_process_group()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not at_least_x_gpu_in_world(2), "Need 2+ accelerators"
    )
    @xfailIf(TEST_XPU)  # XCCL lacks waitForPendingWorks: #torch-xpu-ops/5385
    @parametrize("timing_enabled", [True, False])
    def test_fr_record_multiple_resets(self, timing_enabled):
        """
        Test multiple consecutive resets to ensure each reset properly increments
        the epoch and filters out entries from previous epochs.
        """
        if self.rank == self.MAIN_PROCESS_RANK:
            return

        # Override buffer size to 10 for faster testing
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"

        pg = self._create_process_group_nccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)

        # First batch: 2 entries
        for _ in range(2):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # First reset
        _reset_fr_recording()

        # Second batch: 3 entries
        for _ in range(3):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Second reset
        _reset_fr_recording()

        # Third batch: 4 entries
        for _ in range(4):
            f = pg.allreduce(a)
        f.wait()
        device_module.synchronize(device=device)
        pg._wait_for_pending_works()

        # Should only see the last 4 entries
        t = pickle.loads(_dump_fr_trace())
        self.assertEqual(len(t["entries"]), 4)

        # Verify record IDs start from 0 after the last reset
        for i, entry in enumerate(t["entries"]):
            self.assertIn("record_id", entry)
            self.assertEqual(entry["record_id"], i)

        dist.destroy_process_group()


def check_if_test_is_skipped(fn):
    def wrapper(self, *args, **kwargs):
        for skip in TEST_SKIPS.values():
            if self.processes[0].exitcode == skip.exit_code:
                return MultiProcessTestCase._check_return_codes(self, *args, **kwargs)
        return fn(self, *args, **kwargs)

    return wrapper


class NCCLTraceTestDumpOnTimeoutBase(NCCLTraceTestBase):
    timeout_sec = 1

    def _create_process_group_nccl(self):
        store = dist.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timedelta(seconds=NCCLTraceTestDumpOnTimeoutBase.timeout_sec),
        )
        pg = c10d.distributed_c10d._get_default_group()
        return pg

    @check_if_test_is_skipped
    def _check_return_codes(self, fn, elapsed_time):
        # the base test infra assumes processes exit with matching return codes,
        # but we want rank0 to abort and rank1 to exit cleanly in this test
        self.assertEqual(self.processes[0].exitcode, -6)
        self.assertEqual(self.processes[1].exitcode, 0)

    def _wait_process(self, rank, timeout):
        try:
            self.processes[rank].join(timeout)
            return self.processes[rank].exitcode
        except TimeoutError:
            return None


@skip_but_pass_in_sandcastle
class NCCLTraceTestDumpOnTimeout(NCCLTraceTestDumpOnTimeoutBase):
    hw_classification = HardwareClassification.CUDA

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    @parametrize("timing_enabled", [True, False])
    def test_timeout_dumps(self, timing_enabled):
        # dump on heartbeatmonitor thread
        os.environ[f"{BACKEND_ENV_PREFIX}_COORD_CHECK_MILSEC"] = "1000"
        # need rank0 to crash before looking for its output file
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "1"

        if self.rank == self.MAIN_PROCESS_RANK:
            # wait for rank0 to crash before looking for its output file
            # we rely on rank0 holding off its abort long enough to dump the debug info
            self.assertEqual(self._wait_process(0, timeout=90), -6)
            with open(self._trace_name(rank=0), "rb") as f:
                t = pickle.load(f)
                t = t["entries"]
                self.assertEqual(len(t), 2)
                self.assertEqual(t[0]["collective_seq_id"], 1)
                self.assertEqual(t[0]["state"], "completed")
                self.assertEqual(t[1]["collective_seq_id"], 2)
                self.assertEqual(
                    t[1]["state"], self.started_or_scheduled(timing_enabled)
                )

            self.assertFalse(os.path.exists(self._trace_name(rank=1)))

            return

        pg = self._create_process_group_nccl()
        if timing_enabled:
            # we force disabled timing in setup, since there is no 'disable' function
            pg._enable_collectives_timing()

        device = self.local_device
        with torch.accelerator.device_index(device.index):
            a = torch.full((3, 4), float(self.rank), device=device)

            pg.allreduce(a).wait()
            if self.rank == 0:
                pg.allreduce(a).wait()

            # rank 0 will crash before it passes the sync, but rank1 will exit quickly and cleanly
            device_module.synchronize(device=device)


instantiate_parametrized_tests(ProcessGroupNCCLGroupTest)
instantiate_parametrized_tests(NCCLTraceTestDumpOnTimeout)
instantiate_parametrized_tests(NCCLTraceTest)


@skip_but_pass_in_sandcastle
class NCCLTraceTestTimeoutDumpOnStuckRanks(NCCLTraceTestDumpOnTimeoutBase):
    hw_classification = HardwareClassification.CUDA

    @check_if_test_is_skipped
    def _check_return_codes(self, fn, elapsed_time):
        # the base test infra assumes processes exit with matching return codes,
        # but we want rank0 to abort and rank1 to exit cleanly in this test
        self.assertEqual(self.processes[0].exitcode, -6)
        self.assertEqual(self.processes[1].exitcode, -6)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_if_lt_x_gpu_in_world(2)
    def test_timeout_dumps_on_stuck_ranks(self):
        # need rank0 to crash quicker after detecting timeout
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "1"
        # restore this env var to its prior default in case another test changed it
        os.environ[f"{BACKEND_ENV_PREFIX}_COORD_CHECK_MILSEC"] = "1000"

        if self.rank == self.MAIN_PROCESS_RANK:
            # wait for both rank0 and 1 to crash before looking for both ranks' output
            # file, and we rely on rank1 to sleep long enough to dump the debug info.
            self.assertEqual(self._wait_process(0, timeout=90), -6)
            self.assertEqual(self._wait_process(1, timeout=90), -6)
            self.assertTrue(os.path.exists(self._trace_name(rank=1)))
            self.assertTrue(os.path.exists(self._trace_name(rank=0)))
            with open(self._trace_name(rank=0), "rb") as f:
                t = pickle.load(f)
                t = t["entries"]
                self.assertEqual(len(t), 2)
            with open(self._trace_name(rank=1), "rb") as f:
                t = pickle.load(f)
                t = t["entries"]
                self.assertEqual(len(t), 1)
                self.assertEqual(t[0]["collective_seq_id"], 1)
                self.assertEqual(t[0]["state"], "completed")
            return

        pg = self._create_process_group_nccl()
        device = self.local_device
        with torch.accelerator.device_index(device.index):
            a = torch.full((3, 4), float(self.rank), device=device)

            pg.allreduce(a).wait()
            if self.rank == 0:
                pg.allreduce(a).wait()

            # rank 0 will get stuck, timeout and then signal a timeout to all ranks.
            device_module.synchronize(device=device)

            if self.rank == 1:
                # Force rank 1 to idle so that it will eventually timeout as well after
                # getting the global signal to dump the debugging info.
                time.sleep(600)


@skip_but_pass_in_sandcastle
@xfailIf(TEST_XPU)  # XCCL has no TORCH_XCCL_HEARTBEAT_TIMEOUT_SEC: #torch-xpu-ops/5385
class NcclErrorDumpTest(NCCLTraceTestBase):
    hw_classification = HardwareClassification.CUDA

    def _wait_process(self, rank, timeout):
        try:
            self.processes[rank].join(timeout)
            return self.processes[rank].exitcode
        except TimeoutError:
            return None

    @check_if_test_is_skipped
    def _check_return_codes(self, fn, elapsed_time):
        # the base test infra assumes processes exit with matching return codes,
        # but we want rank0 to abort with exception and rank1 to exit with exit 1
        self.assertEqual(self.processes[0].exitcode, -6)
        self.assertEqual(self.processes[1].exitcode, 1)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @requires_nccl_version((2, 4, 0), "Need NCCL 2.4+ for error checking")
    @skip_if_lt_x_gpu_in_world(2)
    def test_nccl_errors_dump(self):
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        os.environ["TORCH_FR_BUFFER_SIZE"] = "1000"
        os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "1"
        # need rank0 to dump before abort
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "5"

        if self.rank == self.MAIN_PROCESS_RANK:
            # wait for both rank0 and 1 to crash before looking for dump
            self.assertEqual(self._wait_process(0, timeout=90), -6)
            self.assertEqual(self._wait_process(1, timeout=90), 1)
            # verify that the trace file exists for rank0
            self.assertTrue(os.path.exists(self._trace_name(rank=0)))
            return

        store = c10d.FileStore(self.file_name, self.world_size)
        process_group = c10d.ProcessGroupNCCL(
            store,
            self.rank,
            self.world_size,
            timeout=timedelta(seconds=10),
        )
        process_group.allreduce(torch.rand(10).to(f"{device_type}:{self.local_rank}"))
        if self.rank == 0:
            work = process_group.allreduce(
                torch.rand(10).to(f"{device_type}:{self.local_rank}")
            )
            # expect an error to be raised
            with self.assertRaisesRegex(dist.DistBackendError, ""):
                # Block the current stream on the NCCL stream
                work.wait()
                # Run some GPU operations
                torch.rand(10).to(f"{device_type}:{self.local_rank}")
        elif self.rank == 1:
            # Clean up structures (ex: files for FileStore before going down)
            del process_group
            sys.exit(1)


# tests that needs to be run with a larger world size
@xfailIf(TEST_XPU)  # ProcessGroupXCCL has no comm_split_count: #torch-xpu-ops/5385
class ProcessGroupNCCLLargerScaleTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.CUDA

    def _create_process_group_nccl(self, store, opts, device_id=None):
        # create nccl processgroup with opts
        c10d.init_process_group(
            NCCL_BACKEND,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            pg_options=opts,
            device_id=device_id,
        )
        pg = c10d.distributed_c10d._get_default_group()
        return pg

    def opts(self, high_priority_stream=False):
        opts = _pg_options()
        opts.is_high_priority_stream = high_priority_stream
        return opts

    def setUp(self):
        super().setUp()
        # TORCH_NCCL_BLOCKING_WAIT overrides TORCH_NCCL_ASYNC_ERROR_HANDLING hence tests
        # that use TORCH_NCCL_BLOCKING_WAIT will test it as expected.
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def world_size(self):
        return 8

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_if_lt_x_gpu_in_world(8)
    def test_comm_split_group_larger_scale(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        backend = pg._get_backend(torch.device(device))

        tensor = torch.full((1,), self.rank).to(device)
        ng1 = c10d.split_group(pg, [[0, 1], [2, 3, 4, 5, 6, 7]])

        # comm split happens eagerly since device_id is passed to init_process_group.
        self.assertEqual(backend.comm_split_count(), 1)
        # dist.broadcast take Source rank on global process group
        if self.rank < 2:
            dist.broadcast(tensor, 0, group=ng1)
            self.assertEqual(tensor, torch.full((1,), 0))
        else:
            dist.broadcast(tensor, 2, group=ng1)
            self.assertEqual(tensor, torch.full((1,), 2))

        # test split with only one colored group, other ranks should be no color split.
        ng2 = c10d.split_group(pg, [[5, 6, 7]])
        self.assertEqual(backend.comm_split_count(), 2)

        if self.rank >= 5:
            tensor2 = torch.full((1,), self.rank).to(device)
            dist.broadcast(tensor2, 7, group=ng2)
            self.assertEqual(tensor2, torch.full((1,), 7))
        else:
            self.assertIs(ng2, c10d.GroupMember.NON_GROUP_MEMBER)
        # a barrier and a cuda sync before destroying all pgs.
        dist.barrier(pg)
        torch.accelerator.synchronize()
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_if_lt_x_gpu_in_world(8)
    def test_comm_recursive_split_group(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)
        backend = pg._get_backend(torch.device(device))

        # split the default PG into 2 subgroups, each subgroup (ng1) has 4 ranks.
        tensor1 = torch.full((1,), self.rank).to(device)
        ng1 = c10d.split_group(pg, [[0, 1, 2, 3], [4, 5, 6, 7]])
        backend1 = ng1._get_backend(torch.device(device))
        if self.rank < 4:
            dist.broadcast(tensor1, 0, group=ng1)
            self.assertEqual(tensor1, torch.full((1,), 0))
        else:
            dist.broadcast(tensor1, 4, group=ng1)
            self.assertEqual(tensor1, torch.full((1,), 4))

        # comm split happens eagerly since device_id is passed to init_process_group.
        self.assertEqual(backend.comm_split_count(), 1)
        self.assertEqual(backend1.comm_split_count(), 0)

        # further split ng1 into 2 subgroups, each subgroup (ng2) has 2 ranks.
        tensor2 = torch.full((1,), self.rank).to(device)
        ng2 = c10d.split_group(ng1, [[0, 1], [2, 3]])
        backend2 = ng2._get_backend(torch.device(device))
        self.assertEqual(backend.comm_split_count(), 1)
        self.assertEqual(backend1.comm_split_count(), 1)
        self.assertEqual(backend2.comm_split_count(), 0)

        # execute collective calls within each 2-rank pg
        if self.rank == 0 or self.rank == 1:
            dist.broadcast(tensor2, 1, group=ng2)
            self.assertEqual(tensor2, torch.full((1,), 1))

        if self.rank == 2 or self.rank == 3:
            dist.broadcast(tensor2, 2, group=ng2)
            self.assertEqual(tensor2, torch.full((1,), 2))

        if self.rank == 4 or self.rank == 5:
            dist.broadcast(tensor2, 5, group=ng2)
            self.assertEqual(tensor2, torch.full((1,), 5))

        if self.rank == 6 or self.rank == 7:
            dist.broadcast(tensor2, 6, group=ng2)
            self.assertEqual(tensor2, torch.full((1,), 6))

        # Test the case when the split changes the pg option of split group
        # while the parent pg option is not changed.
        new_pg = c10d.new_group([0, 1, 2, 3, 4, 5, 6, 7], device_id=device)
        backend_new_pg = new_pg._get_backend(torch.device(device))
        self.assertEqual(len(backend_new_pg.options.global_ranks_in_group), 8)
        c10d.split_group(new_pg, [[0, 2, 4, 6], [1, 3, 5, 7]])
        self.assertEqual(len(backend_new_pg.options.global_ranks_in_group), 8)
        # a barrier and a cuda sync before destroying all pgs.
        dist.barrier(pg)
        torch.accelerator.synchronize()
        dist.destroy_process_group()

    @requires_nccl_version((2, 18), "Need NCCL 2.18+ for ncclCommSplit")
    @skip_if_lt_x_gpu_in_world(8)
    def test_split_group_partial_then_2d_teardown(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/190396.
        # destroy_process_group() used to hang when collectives were run on child
        # groups created by a partial split_group followed by additional splits.
        # Root cause: _hash_ranks_to_str used len(_world.pg_names) as the
        # uniqueness suffix, which diverges across ranks when non-member ranks
        # don't register a partial split's PG. Co-participants in the same NCCL
        # communicator then computed different PG names, causing inconsistent
        # teardown ordering and circular ncclCommFinalize waits.
        store = c10d.FileStore(self.file_name, self.world_size)
        device = torch.device(f"{device_type}:{self.local_rank}")
        pg = self._create_process_group_nccl(store, self.opts(), device_id=device)

        # Partial 5-rank group: ranks 5,6,7 are non-members.
        partial = c10d.split_group(pg, [[0, 1, 2, 3, 4]])
        if partial is not None:
            dist.all_reduce(torch.ones(1, device=device), group=partial)

        # 4 rank-pairs, all 8 ranks are members of one subgroup.
        pairs = c10d.split_group(pg, [[0, 4], [1, 5], [2, 6], [3, 7]])
        if pairs is not None:
            dist.all_reduce(torch.ones(1, device=device), group=pairs)

        # 2-D split, all 8 ranks are members of one subgroup.
        half = c10d.split_group(pg, [[0, 1, 2, 3], [4, 5, 6, 7]])
        if half is not None:
            dist.all_reduce(torch.ones(1, device=device), group=half)

        dist.barrier(pg)
        torch.accelerator.synchronize()
        # This must not hang.
        dist.destroy_process_group()


@unittest.skipIf(not at_least_x_gpu_in_world(2), "2 CUDA GPUs required")
class CollectiveAnnotationTest(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CUDA
    world_size = 2

    @classmethod
    def backend_str(cls, device):
        return "nccl"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.local_rank)

    @skipIfRocm
    def test_captured_collective_is_annotated(self):
        if not TEST_CUDA_GRAPH_TOOLS_ID:
            self.skipTest("CUDA graph annotations are unavailable")
        from torch.cuda.graph_annotations import get_kernel_annotations

        torch.cuda.set_device(self.device)
        x = torch.ones(1024, device=self.device)
        dist.all_reduce(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, enable_annotations=True):
            dist.all_reduce(x)
        annotations = [
            a
            for kernel_annotations in get_kernel_annotations().values()
            for a in kernel_annotations
            if "Collective name" in a
        ]
        self.assertTrue(annotations, "no kernel carries collective metadata")
        for annotation in annotations:
            self.assertEqual(annotation["Collective name"], "all_reduce")
            self.assertEqual(annotation["In msg nelems"], 1024)

    @skipIfRocm
    def test_cuspy_collective_is_annotated(self):
        if not TEST_CUPTI_V13_5:
            self.skipTest("requires CUDA >= 13.5 + libcupti >= 13.5")
        torch.cuda.set_device(self.device)
        x = torch.ones(1024, device=self.device)
        dist.all_reduce(x)
        torch.cuda.synchronize()
        cuda_config = ProfilerActivityConfig(profiler_configs=[CuspyConfig()])
        with TemporaryFileName(mode="w+") as trace_path:
            with profile(
                activities=[ProfilerActivity.CPU, {ProfilerActivity.CUDA: cuda_config}]
            ) as prof:
                dist.all_reduce(x)
                torch.cuda.synchronize()
            prof.export_chrome_trace(trace_path)
            if os.path.exists(trace_path + ".gz"):
                with gzip.open(trace_path + ".gz", "rt") as f:
                    events = json.load(f)["traceEvents"]
            else:
                with open(trace_path) as f:
                    events = json.load(f)["traceEvents"]
        kernels = [
            e
            for e in events
            if e.get("cat") == "kernel" and "nccl" in e.get("name", "").lower()
        ]
        self.assertTrue(kernels, "no NCCL kernel in the trace")
        for kernel in kernels:
            self.assertEqual(kernel["args"]["Collective name"], "all_reduce")
            self.assertEqual(kernel["args"]["In msg nelems"], 1024)


# Without nccl-legacy only the tests using the default nccl backend run. The
# rest are hidden rather than skipped so run_test.py --subprocess does not spawn
# a process per skipped test. CollectiveAnnotationTest is excluded: its worker
# exits with 1 under nccl2.
if _NCCL_LEGACY_MISSING:
    _DEFAULT_BACKEND_TESTS = {
        "test_init_wo_backend_str",
        "test_init_with_idx",
        "test_send_recv_non_dense_tensor",
        "test_set_nccl_pg_timeout_backend0",
        "test_extend_nccl_pg_timeout_backend0",
    }
    _found = set()
    for _cls in list(globals().values()):
        if not (
            isinstance(_cls, type)
            and issubclass(_cls, unittest.TestCase)
            and _cls.__module__ == __name__
        ):
            continue
        for _name in dir(_cls):
            if not _name.startswith("test"):
                continue
            if _name in _DEFAULT_BACKEND_TESTS:
                _found.add(_name)
                continue
            setattr(_cls, _name, None)
    if _found != _DEFAULT_BACKEND_TESTS:
        raise AssertionError(f"missing tests: {_DEFAULT_BACKEND_TESTS - _found}")

if __name__ == "__main__":
    if device_type != "cpu" and device_module._initialized:
        raise AssertionError(
            "test_distributed must not have initialized CUDA/XPU context on main process"
        )

    run_tests()
