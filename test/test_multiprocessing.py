# Owner(s): ["module: multiprocessing"]
import contextlib
import copy
import errno
import gc
import importlib
import os
import struct
import sys
import time
import unittest
from sys import platform

import torch
import torch.cuda
import torch.multiprocessing as mp
import torch.utils.hooks
from torch.nn import Parameter
from torch.testing._internal.common_cuda import IS_JETSON
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    dtypes,
    instantiate_device_type_tests,
    onlyAccelerator,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    getRocmVersion,
    HardwareClassification,
    IS_LINUX,
    IS_MACOS,
    IS_WINDOWS,
    load_tests,
    parametrize,
    pidfd_getfd_errno,
    run_tests,
    set_warn_always_context,
    skipIfRocmVersionLessThan,
    slowTest,
    subtest,
    TEST_MULTIACCELERATOR,
    TEST_WITH_ASAN,
    TEST_WITH_ROCM,
    TEST_WITH_SLOW,
    TEST_WITH_TSAN,
    TestCase,
)


# load_tests from common_utils is used to automatically filter tests for
# sharding on sandcastle. This line silences flake warnings
load_tests = load_tests  # noqa: PLW0127

TEST_REPEATS = 30
HAS_SHM_FILES = os.path.isdir("/dev/shm")
MAX_WAITING_TIME_IN_SECONDS = 30

TEST_CUDA_IPC = (
    torch.cuda.is_available()
    and sys.platform != "darwin"
    and sys.platform != "win32"
    and not IS_JETSON
)


class SubProcess(mp.Process):
    def __init__(self, tensor):
        super().__init__()
        self.tensor = tensor
        self.daemon = True

    def run(self):
        self.tensor.add_(3)


def _test_device_ipc_deadlock_actor(queue, iterations):
    for _ in range(iterations):
        if not queue.empty():
            queue.get()
        time.sleep(0.01)


def _test_device_ipc_deadlock_learner(queue, iterations, device):
    net = torch.nn.LSTM(1, 1).to(device)
    for _ in range(iterations):
        if not queue.full():
            queue.put(copy.deepcopy(net.state_dict()))
        time.sleep(0.01)


def _test_device_ipc_collect_during_export(device):
    gpu_trace = importlib.import_module(f"torch.{device}._gpu_trace")

    test_case = TestCase()
    # Match IPC_REF_COUNTER_FILE_SIZE in aten/src/ATen/DeviceIPC.h.
    # This must exceed IPC_MAXIMUM_EVENTS_TO_USE to force stream synchronization.
    counter_file_size = 10000
    tensors = [
        torch.empty(1, dtype=torch.uint8, device=device)
        for _ in range(counter_file_size + 1)
    ]
    handles = []
    collections = 0

    def collect(_stream):
        nonlocal collections
        torch.accelerator.ipc_collect()
        collections += 1

    try:
        # Exhaust the first counter file and the IPC event allowance.
        for i in range(counter_file_size):
            handles.append(tensors[i].untyped_storage()._share_device_())
        torch._C._activate_gpu_trace()
        gpu_trace.register_callback_for_stream_synchronization(collect)
        # Collect during stream synchronization for the first slot in a new file.
        handles.append(tensors[-1].untyped_storage()._share_device_())
        test_case.assertEqual(collections, 1)
        test_case.assertEqual(handles[0][5], 0)
        test_case.assertEqual(handles[-2][5], counter_file_size - 1)
        test_case.assertEqual(handles[-1][5], 0)
        test_case.assertEqual(handles[-2][7], False)
        test_case.assertEqual(handles[-1][7], False)
        test_case.assertNotEqual(handles[-1][4], handles[0][4])
    finally:
        for handle in handles:
            torch.UntypedStorage._release_ipc_counter_device(handle[4], handle[5])
        tensors.clear()
        torch.accelerator.ipc_collect()


def simple_fill(queue, event):
    data = queue.get()
    data[0][:] = 4
    event.set()


def simple_pool_fill(tensor):
    tensor.fill_(4)
    return tensor.add(1)


def raise_keyboard_interrupt(i):
    raise KeyboardInterrupt


def send_tensor(queue, event, device, dtype):
    t = torch.ones(5, 5, device=device, dtype=dtype)
    queue.put(t)
    queue.put(t)
    event.wait()


def send_and_delete_tensors(queue, event, device, dtype, count, size=5):
    for i in range(count):
        t = torch.full([size], i, device=device, dtype=dtype)
        queue.put(t)
        del t
    event.wait()


def limbo_cleanup_worker(q, e, device):
    t = torch.zeros(5, 5, device=device)
    q.put(t)
    e.wait()
    del t


def send_tensor_with_untyped_storage(queue, event, expandable, peer, device_type):
    if device_type == "cuda":
        os.environ["TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC"] = "1"
    torch._C._accelerator_setAllocatorSettings(f"expandable_segments:{expandable}")
    torch.accelerator.empty_cache()
    tensors = (
        *torch.ones(2, device=device_type).chunk(2),
        torch.ones(1, device=device_type),
    )
    specs = []
    for tensor in tensors * (2 if peer else 1):
        storage = tensor.untyped_storage()
        (
            storage_device,
            storage_handle,
            storage_size_bytes,
            storage_offset_bytes,
            ref_counter_handle,
            ref_counter_offset,
            event_handle,
            event_sync_required,
        ) = storage._share_device_()
        specs.append(
            {
                "tensor_cls": type(tensor),
                "tensor_size": tensor.shape,
                "tensor_stride": tensor.stride(),
                "tensor_offset": tensor.storage_offset(),
                "dtype": tensor.dtype,
                "requires_grad": tensor.requires_grad,
                "storage_cls": type(storage),
                "storage_device": storage_device,
                "storage_handle": storage_handle,
                "storage_size_bytes": storage_size_bytes,
                "storage_offset_bytes": storage_offset_bytes,
                "ref_counter_handle": ref_counter_handle,
                "ref_counter_offset": ref_counter_offset,
                "event_handle": event_handle,
                "event_sync_required": event_sync_required,
            }
        )
    queue.put((specs, tensors[2].data_ptr() - tensors[0].data_ptr()))
    event.wait()


def receive_and_send_sum(queue, out_queue, event, device, dtype, count, size=5):
    s = torch.full([size], 0, device=device, dtype=dtype)
    for _ in range(count):
        t = queue.get()
        s += t
    out_queue.put(s)
    event.wait()


def receive_and_send(queue, out_queue, event, count):
    for _ in range(count):
        t = queue.get()
        out_queue.put(t.clone())
    event.wait()


def sum_tensors(inq, outq, device):
    with torch.accelerator.device_index(torch.device(device).index):
        tensors = inq.get()
        for tensor in tensors:
            outq.put(
                (
                    tensor.sum().item(),
                    tensor.get_device(),
                    tensor.numel(),
                    tensor.storage().size(),
                )
            )


def queue_get_exception(device, inqueue, outqueue):
    os.close(2)  # hide expected error message
    try:
        torch.zeros(5, 5).to(device)
    except Exception as e:
        outqueue.put(e)
    else:
        outqueue.put("no exception")


# Multiply by two in a separate stream
def device_multiply_two(queue, ready, done):
    ready.set()
    with torch.Stream():
        event, tensor = queue.get()
        event.wait()
        tensor.mul_(2)
        event.record()
        done.set()
        del event


def requires_grad_variable_sharing(queue, ready):
    var = queue.get()
    ready.set()
    queue.put(var.requires_grad)


def integer_parameter_serialization(queue, done, finish):
    iparam = queue.get()
    iparam + 1
    del iparam
    done.set()
    finish.wait()


def autograd_sharing(queue, ready, master_modified, device, is_parameter):
    var = queue.get()
    ready.set()
    master_modified.wait()

    expected_var = torch.arange(1.0, 26, device=device).view(5, 5)
    expected_var[0, 0] = 1000
    is_ok = var.data.equal(expected_var)
    var.data[:] = torch.ones(5, 5, device=device)

    is_ok &= var.grad is None
    is_ok &= not var._backward_hooks
    if is_parameter:
        is_ok &= type(var) is Parameter
    else:
        is_ok &= type(var) is torch.Tensor
    var._grad = torch.ones(5, 5, device=device)
    # The parent reads var after this message; wait for the writes above.
    if device != "cpu":
        torch.accelerator.synchronize()

    queue.put(is_ok)


def mixed_type_producer(queue, event, device):
    for _ in range(10):
        float_tensor = torch.ones(2, 2).float().to(device)
        byte_tensor = torch.zeros(2, 2).byte().to(device)

        queue.put(float_tensor)
        queue.put(byte_tensor)
        event.wait()
        event.clear()


def simple_autograd_function(a=1):
    torch.rand(3).requires_grad_(True).mean().backward()
    return a**2


def _event_multiprocess_child(event, p2c, c2p):
    c2p.put(0)  # notify parent child is ready
    p2c.get()  # wait for record in parent
    event.synchronize()
    c2p.put(1)  # notify parent synchronization is done


def _event_handle_importer_consumer(event_cls, handle, p2c, c2p):
    e1 = event_cls.from_ipc_handle(0, handle)
    c2p.put(0)  # notify parent child is ready
    p2c.get()  # wait for record in parent
    e1.synchronize()
    c2p.put(1)  # notify synchronization is done in child
    p2c.get()  # wait for parent to finish before destructing child event


def _event_handle_exporter_consumer(event_cls, handle, p2c, c2p, device):
    stream = torch.Stream()
    with stream:
        e1 = event_cls.from_ipc_handle(torch.accelerator.current_device_index(), handle)
        torch.get_device_module(device)._sleep(50000000)  # spin for about 50 ms
        e1.record()
        c2p.put(0)
        # wait for parent process finished synchronization before
        # destructing e1
        p2c.get()


@contextlib.contextmanager
def fs_sharing():
    prev_strategy = mp.get_sharing_strategy()
    mp.set_sharing_strategy("file_system")
    try:
        yield
    finally:
        mp.set_sharing_strategy(prev_strategy)


class leak_checker:
    def __init__(self, test_case):
        self.checked_pids = [os.getpid()]
        self.test_case = test_case

    def __enter__(self):
        self.next_fds = self._get_next_fds(10)
        return self

    def __exit__(self, *args):
        if torch.accelerator.is_available():
            torch.accelerator.ipc_collect()
        if args[0] is None:
            # Check that the 10th available file-descriptor at the end of the
            # test is no more than 4 higher than the 10th available at the
            # start. This attempts to catch file descriptor leaks, but allows
            # one-off initialization that may use up a file descriptor
            # TODO: Disabled because this check is too flaky
            # available_fds = self._get_next_fds(10)
            # self.test_case.assertLessEqual(
            #     available_fds[-1] - self.next_fds[-1], 5)
            self.test_case.assertFalse(self.has_shm_files())
        return False

    def check_pid(self, pid):
        self.checked_pids.append(pid)

    def _get_next_fds(self, n=1):
        # dup uses the lowest-numbered unused descriptor for the new descriptor
        fds = [os.dup(0) for i in range(n)]
        for fd in fds:
            os.close(fd)
        return fds

    def has_shm_files(self, wait=True):
        if not HAS_SHM_FILES:
            return False

        result = self._has_shm_files()
        if not result or mp.get_sharing_strategy() != "file_system" or not wait:
            return result

        total_waiting_time = 0
        waiting_time = 0.5

        while total_waiting_time <= MAX_WAITING_TIME_IN_SECONDS and result:
            time.sleep(waiting_time)
            total_waiting_time += waiting_time
            result = self._has_shm_files()

        return result

    def _has_shm_files(self):
        gc.collect()
        names = ["torch_" + str(pid) for pid in self.checked_pids]
        for filename in os.listdir("/dev/shm"):
            for name in names:
                if filename.startswith(name):
                    return True
        return False


class _MultiprocessingTestMixin:
    """Shared helpers used by both device-type and non-device-type test classes."""

    def _test_sharing(self, ctx=mp, device="cpu", dtype=torch.float, repeat=1):
        def test_fill():
            x = torch.zeros(5, 5).to(device, dtype)
            q = ctx.Queue()
            e = ctx.Event()

            data = [x, x[:, 1]]
            q.put(data)

            p = ctx.Process(target=simple_fill, args=(q, e))
            p.daemon = True
            lc.check_pid(p.pid)
            p.start()

            total_waiting_time = 0
            waiting_time = 0.5
            is_set = False
            while total_waiting_time <= MAX_WAITING_TIME_IN_SECONDS and not is_set:
                time.sleep(waiting_time)
                total_waiting_time += waiting_time
                is_set = e.is_set()

            self.assertTrue(is_set)
            if device != "meta":
                self.assertTrue(data[0].eq(4).all())
                self.assertTrue(data[1].eq(4).all())

            p.join(100)
            self.assertFalse(p.is_alive())

        def test_receive():
            q = ctx.Queue()
            e = ctx.Event()

            p = ctx.Process(target=send_tensor, args=(q, e, device, dtype))
            p.daemon = True
            lc.check_pid(p.pid)
            p.start()

            t1 = q.get()
            t2 = q.get()
            if device == "meta":
                self.assertEqual(t1.size(), t2.size())
            else:
                self.assertTrue(t1.eq(1).all())
            s1 = t1.storage()
            s2 = t2.storage()
            self.assertEqual(type(s1), type(s2))
            self.assertEqual(s1.data_ptr(), s1.data_ptr())
            if device == "meta":
                self.assertEqual(s1.size(), s2.size())
            else:
                self.assertEqual(s1, s2)

            del t1, t2

            e.set()
            p.join(100)
            self.assertFalse(p.is_alive())

        with leak_checker(self) as lc:
            for _ in range(repeat):
                test_fill()
                test_receive()

    def _test_autograd_sharing(self, var, ctx=mp, is_parameter=False):
        device = str(var.device).split(":")[0]

        ready = ctx.Event()
        master_modified = ctx.Event()
        queue = ctx.Queue()
        p = ctx.Process(
            target=autograd_sharing,
            args=(queue, ready, master_modified, device, is_parameter),
        )
        p.daemon = True
        p.start()

        @torch.utils.hooks.unserializable_hook
        def hook(*unused):
            pass

        if var.requires_grad:
            var.register_hook(hook)
        var._grad = torch.zeros(5, 5, device=device)
        queue.put(var)

        ready.wait()
        var.data[0, 0] = 1000
        var.grad.data[:] = torch.ones(5, 5, device=device) * 4
        # The child reads var after this event; wait for the writes above.
        if device != "cpu":
            torch.accelerator.synchronize()
        master_modified.set()

        worker_ok = queue.get()
        self.assertTrue(worker_ok)

        self.assertEqual(var.data, torch.ones(5, 5, device=device))
        self.assertEqual(var.grad.data, torch.ones(5, 5, device=device) * 4)
        p.join(100)
        self.assertFalse(p.is_alive())

    def _test_empty_tensor_sharing(self, dtype, device):
        q = mp.Queue()
        empty = torch.tensor([], dtype=dtype, device=device)
        q.put(empty)
        out = q.get(timeout=1)
        self.assertEqual(out, empty)

    def _test_integer_parameter_serialization(self, device):
        param = torch.nn.Parameter(
            torch.tensor(0, dtype=torch.int64, device=device), requires_grad=False
        )

        ctx = mp.get_context("spawn")
        done = ctx.Event()
        finish = ctx.Event()
        queue = ctx.Queue()
        p = ctx.Process(
            target=integer_parameter_serialization, args=(queue, done, finish)
        )
        p.start()
        try:
            queue.put(param)
            self.assertTrue(done.wait(MAX_WAITING_TIME_IN_SECONDS))
            del param
            if torch.accelerator.is_available():
                torch.accelerator.ipc_collect()
        finally:
            finish.set()
            p.join(100)

        self.assertEqual(
            0,
            p.exitcode,
            msg=lambda msg: f'{msg}\nFailed to serialize successfully for "{device}" device!',
        )


@unittest.skipIf(
    TEST_WITH_TSAN,
    "TSAN is not fork-safe since we're forking in a multi-threaded environment",
)
class TestMultiprocessingDevice(_MultiprocessingTestMixin, TestCase):
    """Device-generic multiprocessing tests, instantiated per available backend."""

    hw_classification = HardwareClassification.ACCELERATOR

    def tearDown(self):
        if torch.accelerator.is_available():
            torch.accelerator.ipc_collect()

    def _get_ctx(self, device):
        if torch.device(device).type == "cpu":
            return mp
        return mp.get_context("spawn")

    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/4000")
    def test_simple_sharing(self, device):
        ctx = self._get_ctx(device)
        self._test_sharing(ctx, device, torch.float)

    @skipXPUIf(IS_WINDOWS, "https://github.com/intel/torch-xpu-ops/issues/4068")
    @dtypes(torch.float32, torch.int64)
    def test_empty_tensor_sharing(self, device, dtype):
        self._test_empty_tensor_sharing(dtype, torch.device(device))

    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/4000")
    @unittest.skipIf(
        TEST_WITH_ASAN,
        "non-deterministically hangs with ASAN "
        "https://github.com/pytorch/pytorch/issues/94024",
    )
    def test_variable_sharing(self, device):
        ctx = self._get_ctx(device)
        for requires_grad in [True, False]:
            var = (
                torch.arange(1.0, 26, device=device)
                .view(5, 5)
                .requires_grad_(requires_grad)
            )
            self._test_autograd_sharing(var, ctx)

    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/4000")
    def test_parameter_sharing(self, device):
        ctx = self._get_ctx(device)
        param = Parameter(torch.arange(1.0, 26, device=device).view(5, 5))
        self._test_autograd_sharing(param, ctx, is_parameter=True)

    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/5219")
    def test_integer_parameter_serialization(self, device):
        self._test_integer_parameter_serialization(device=device)

    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/5219")
    # See https://github.com/pytorch/pytorch/issues/14997
    @unittest.skipIf(TEST_WITH_ASAN, "non-deterministically hangs with ASAN")
    def test_leaf_variable_sharing(self, device):
        ctx = self._get_ctx(device)
        for requires_grad in [True, False]:
            var = (
                torch.arange(1.0, 26, device=device)
                .view(5, 5)
                .requires_grad_(requires_grad)
            )
            self.assertTrue(var.is_leaf)
            ready = ctx.Event()
            queue = ctx.Queue()
            p = ctx.Process(target=requires_grad_variable_sharing, args=(queue, ready))
            p.daemon = True
            p.start()
            queue.put(var)
            ready.wait()
            worker_requires_grad = queue.get()
            self.assertTrue(worker_requires_grad == requires_grad)

    def test_non_leaf_variable_sharing(self, device):
        var0 = torch.arange(1.0, 26, device=device).view(5, 5).requires_grad_(True)
        var = var0 * 2
        queue = mp.SimpleQueue()
        self.assertRaisesRegex(RuntimeError, r"requires_grad", lambda: queue.put(var))

    @onlyAccelerator
    def test_is_shared_accelerator(self, device):
        t = torch.randn(5, 5, device=device)
        self.assertTrue(t.is_shared())

    @onlyAccelerator
    @unittest.skipIf(IS_WINDOWS, "not applicable to Windows (only fails with fork)")
    def test_device_bad_call(self, device):
        # Initialize device
        t = torch.zeros(5, 5).to(device).cpu()
        ctx = mp.get_context("fork")
        inq = ctx.Queue()
        outq = ctx.Queue()
        p = ctx.Process(target=queue_get_exception, args=(device, inq, outq))
        p.start()
        inq.put(t)
        p.join()
        self.assertIsInstance(outq.get(), RuntimeError)

    @onlyAccelerator
    @unittest.skipIf(IS_WINDOWS, "not applicable to Windows (only fails with fork)")
    def test_wrong_device_fork(self, device):
        stderr = TestCase.runWithPytorchAPIUsageStderr(
            f"""\
import torch
from torch.multiprocessing import get_context
def run(rank):
    torch.get_device_module("{device}").set_device(rank)
if __name__ == "__main__":
    size = 2
    processes = []
    ctx = get_context("fork")
    for rank in range(size):
        # it would work fine without the line below
        x = torch.rand(20, 2).to("{device}")
        p = ctx.Process(target=run, args=(rank,))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()
"""
        )
        device_type = torch.device(device).type.upper()
        self.assertRegex(
            stderr, f"Cannot re-initialize {device_type} in forked subprocess."
        )


instantiate_device_type_tests(TestMultiprocessingDevice, globals(), allow_xpu=True)


@unittest.skipIf(
    TEST_WITH_TSAN,
    "TSAN is not fork-safe since we're forking in a multi-threaded environment",
)
class TestMultiprocessingAutogradFork(TestCase):
    # No hw_classification: fork after autograd fails only when an accelerator is
    # present, and this checks both cases, so it isn't GENERIC. The test takes no
    # device parameter and the class doesn't use instantiate_device_type_tests,
    # so it isn't ACCELERATOR either. Unlabeled, it runs on every job.

    @unittest.skipIf(IS_WINDOWS, "Test needs to use fork multiprocessing")
    def test_autograd_errors(self):
        ctx = mp.get_context("fork")
        simple_autograd_function()
        # Autograd only uses thread when GPUs are involved
        if torch.accelerator.is_available():
            with self.assertRaisesRegex(RuntimeError, r"Unable to handle autograd"):
                with ctx.Pool(3) as pool:
                    pool.map(simple_autograd_function, [1, 2, 3])
        else:
            with ctx.Pool(3) as pool:
                pool.map(simple_autograd_function, [1, 2, 3])


@unittest.skipIf(
    TEST_WITH_TSAN,
    "TSAN is not fork-safe since we're forking in a multi-threaded environment",
)
class TestMultiprocessing(_MultiprocessingTestMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_spawn_child_keyboard_interrupt(self):
        # A child interrupted while the parent lives must be reported as a
        # failure, not exit 0 and be mistaken for success.
        with self.assertRaisesRegex(mp.ProcessRaisedException, "KeyboardInterrupt"):
            mp.spawn(raise_keyboard_interrupt, nprocs=1, join=True)

    def _test_preserve_sharing(self, ctx=mp, repeat=1):
        def do_test():
            x = torch.randn(5, 5)
            data = [x.storage(), x, x[2], x[:, 1]]
            q = ctx.Queue()
            q.put(data)
            new_data = q.get(timeout=1)
            self.assertEqual(new_data, data, atol=0, rtol=0)
            storage_cdata = data[0]._cdata
            self.assertEqual(new_data[0]._cdata, storage_cdata)
            for t in new_data[1:]:
                self.assertEqual(t.storage()._cdata, storage_cdata)

        with leak_checker(self):
            for _ in range(repeat):
                do_test()

    def _test_pool(self, ctx=mp, repeat=1):
        def do_test():
            p = ctx.Pool(2)
            for proc in p._pool:
                lc.check_pid(proc.pid)

            buffers = [torch.zeros(2, 2) for i in range(4)]
            results = p.map(simple_pool_fill, buffers, 1)
            self.assertEqual(len(results), len(buffers))
            for r in results:
                self.assertEqual(r, torch.ones(2, 2) * 5, atol=0, rtol=0)
            for b in buffers:
                self.assertEqual(b, torch.ones(2, 2) * 4, atol=0, rtol=0)

            p.close()
            p.join()

        with leak_checker(self) as lc:
            for _ in range(repeat):
                do_test()

    @unittest.skipIf(
        platform == "darwin", "file descriptor strategy is not supported on macOS"
    )
    @unittest.skipIf(
        TEST_WITH_ASAN,
        "seems to hang with ASAN, see https://github.com/pytorch/pytorch/issues/5326",
    )
    def test_fd_sharing(self):
        self._test_sharing(repeat=TEST_REPEATS)

    @unittest.skipIf(
        platform == "darwin", "file descriptor strategy is not supported on macOS"
    )
    def test_fd_preserve_sharing(self):
        self._test_preserve_sharing(repeat=TEST_REPEATS)

    @unittest.skipIf(
        platform == "darwin", "file descriptor strategy is not supported on macOS"
    )
    def test_fd_pool(self):
        self._test_pool(repeat=TEST_REPEATS)

    @unittest.skipIf(
        TEST_WITH_ASAN,
        "seems to hang with ASAN, see https://github.com/pytorch/pytorch/issues/5326",
    )
    def test_fs_sharing(self):
        with fs_sharing():
            # The test works but is very slow on MacOS, see https://github.com/pytorch/pytorch/pull/93183,
            # so run it only once there. The delay is in waiting for the child process to terminate (join)
            repeat = 1 if IS_MACOS else TEST_REPEATS
            self._test_sharing(repeat=repeat)

    def test_fs_preserve_sharing(self):
        with fs_sharing():
            self._test_preserve_sharing(repeat=TEST_REPEATS)

    def test_fs_pool(self):
        with fs_sharing():
            self._test_pool(repeat=TEST_REPEATS)

    @unittest.skipIf(not HAS_SHM_FILES, "don't not how to check if shm files exist")
    def test_fs(self):
        def queue_put():
            x = torch.DoubleStorage(4)
            q = mp.Queue()
            self.assertFalse(lc.has_shm_files())
            q.put(x)
            time.sleep(0.05)  # queue serializes asynchronously
            self.assertTrue(lc.has_shm_files(wait=False))
            q.get()

        with fs_sharing(), leak_checker(self) as lc:
            for _ in range(TEST_REPEATS):
                queue_put()

    def test_inherit_tensor(self):
        t = torch.zeros(5, 5)
        p = SubProcess(t.share_memory_())
        p.start()
        p.join(2)
        if p.exitcode is None:
            print("test_inherit_tensor: SubProcess too slow")
        else:
            self.assertEqual(t, torch.ones(5, 5) * 3, atol=0, rtol=0)

    def test_autograd_fine_with_spawn(self):
        ctx = mp.get_context("spawn")
        simple_autograd_function()
        with ctx.Pool(3) as pool:
            pool.map(simple_autograd_function, [1, 2, 3])

    def test_empty_tensor_sharing_meta(self):
        self._test_empty_tensor_sharing(torch.float32, torch.device("meta"))
        self._test_empty_tensor_sharing(torch.int64, torch.device("meta"))

    def test_tensor_sharing_meta(self):
        dtype = torch.float32
        device = torch.device("meta")
        q = mp.Queue()
        empty = torch.tensor([1], dtype=dtype, device=device)
        q.put(empty)
        out = q.get(timeout=1)
        self.assertEqual(out, empty)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/167522"
    )
    def test_meta_simple(self):
        self._test_sharing(mp.get_context("spawn"), "meta", torch.float)

    def test_empty_shared(self):
        t = torch.tensor([])
        t.share_memory_()

    def _test_shared_resize(self):
        t = torch.arange(6, dtype=torch.int8)
        t.share_memory_()
        self.assertTrue(t.is_shared())
        self.assertFalse(t.untyped_storage().resizable())
        t.resize_(3)
        self.assertEqual(t, torch.arange(3, dtype=torch.int8))
        t.resize_(6)
        self.assertEqual(t, torch.arange(6, dtype=torch.int8))
        with self.assertRaisesRegex(
            RuntimeError, "Trying to resize storage that is not resizable"
        ):
            t.resize_(7)
        for size in (0, 7):
            with self.subTest(size=size):
                with self.assertRaisesRegex(
                    RuntimeError, "Trying to resize storage that is not resizable"
                ):
                    t.untyped_storage().resize_(size)

    @unittest.skipUnless(
        "file_descriptor" in mp.get_all_sharing_strategies(),
        "file descriptor sharing strategy is not supported",
    )
    def test_fd_shared_resize(self):
        prev_strategy = mp.get_sharing_strategy()
        mp.set_sharing_strategy("file_descriptor")
        try:
            self._test_shared_resize()
        finally:
            mp.set_sharing_strategy(prev_strategy)

    def test_fs_shared_resize(self):
        with fs_sharing():
            self._test_shared_resize()

    def _test_is_shared(self):
        t = torch.randn(5, 5)
        self.assertFalse(t.is_shared())
        t.share_memory_()
        self.assertTrue(t.is_shared())

    @unittest.skipIf(
        platform == "darwin", "file descriptor strategy is not supported on macOS"
    )
    def test_is_shared(self):
        self._test_is_shared()

    def test_fs_is_shared(self):
        with fs_sharing():
            self._test_is_shared()

    @unittest.skipIf(sys.platform != "linux", "Only runs on Linux; requires prctl(2)")
    def test_set_thread_name(self):
        name = "test name"
        mp._set_thread_name(name)
        self.assertEqual(mp._get_thread_name(), name)


@unittest.skipIf(
    TEST_WITH_TSAN,
    "TSAN is not fork-safe since we're forking in a multi-threaded environment",
)
@unittest.skipIf(not TEST_CUDA_IPC, "CUDA IPC not available")
class TestMultiprocessingCUDA(_MultiprocessingTestMixin, TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_cuda_ipc_deprecated_aliases(self):
        storage = torch.ones(4, device="cuda").untyped_storage()
        with set_warn_always_context(True):
            with self.assertWarnsRegex(UserWarning, "_share_cuda_ is deprecated"):
                handle = storage._share_cuda_()
            with self.assertWarnsRegex(
                UserWarning, "_release_ipc_counter_cuda is deprecated"
            ):
                torch.UntypedStorage._release_ipc_counter_cuda(handle[4], handle[5])


@unittest.skipIf(
    TEST_WITH_TSAN,
    "TSAN is not fork-safe since we're forking in a multi-threaded environment",
)
class TestMultiprocessingAccelerator(_MultiprocessingTestMixin, TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        if self.device_type == "cuda" and not TEST_CUDA_IPC:
            self.skipTest("CUDA IPC not available")

    def tearDown(self):
        if torch.accelerator.is_available():
            torch.accelerator.ipc_collect()

    def test_device_memory_allocation(self, device):
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        e = ctx.Event()
        p = ctx.Process(
            target=send_and_delete_tensors, args=(q, e, device, torch.int, 5)
        )
        p.start()
        t = []
        for _ in range(5):
            t.append(q.get())
        self.assertEqual(t[0], torch.full([5], 0, dtype=torch.int32))
        del t
        e.set()
        p.join(1)

    def test_device_ipc_limbo_cleanup_at_exit(self, device):
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        e = ctx.Event()

        p = ctx.Process(target=limbo_cleanup_worker, args=(q, e, device))
        p.start()

        t_received = q.get()
        e.set()
        p.join(5)
        self.assertEqual(p.exitcode, 0)
        del t_received

    def test_device_ipc_deadlock(self, device):
        ctx = mp.get_context("spawn")
        queue = ctx.Queue(1)
        processes = dict(
            a=ctx.Process(target=_test_device_ipc_deadlock_actor, args=(queue, 100)),
            l=ctx.Process(
                target=_test_device_ipc_deadlock_learner, args=(queue, 100, device)
            ),
        )

        for p in processes.values():
            p.start()

        for p in processes.values():
            p.join(10)

        for p in processes.values():
            self.assertFalse(p.is_alive())

    def test_device_ipc_collect_during_export(self, device):
        ctx = mp.get_context("spawn")
        p = ctx.Process(
            target=_test_device_ipc_collect_during_export,
            args=(torch.device(device).type,),
        )
        p.start()
        try:
            p.join(60)
            self.assertFalse(
                p.is_alive(), "Accelerator IPC collection during export hung"
            )
            self.assertEqual(
                p.exitcode, 0, "Accelerator IPC export crashed during collection"
            )
        finally:
            if p.is_alive():
                p.terminate()
                p.join()

    @slowTest
    def test_device_send_many(self, device, name=None, size=5, count=100000):
        ctx = mp.get_context("spawn")
        q1 = ctx.Queue()
        q2 = ctx.Queue()
        q3 = ctx.Queue()
        e1 = ctx.Event()
        e2 = ctx.Event()
        e3 = ctx.Event()
        p1 = ctx.Process(
            target=send_and_delete_tensors,
            args=(q1, e1, device, torch.long, count, size),
        )
        p2 = ctx.Process(target=receive_and_send, args=(q1, q2, e2, count))
        p3 = ctx.Process(
            target=receive_and_send_sum,
            args=(q2, q3, e3, device, torch.long, count, size),
        )
        p1.start()
        p2.start()
        p3.start()
        result = q3.get()
        self.assertEqual(result[0], int(count * (count - 1) / 2))
        del result
        e1.set()
        e2.set()
        e3.set()
        p1.join(1)
        p2.join(1)
        p3.join(1)

    @deviceCountAtLeast(2)
    def test_device_small_tensors(self, devices):
        # Check multiple small tensors which will likely use the same
        # underlying cached allocation
        ctx = mp.get_context("spawn")
        tensors = []
        for i in range(5):
            tensors += [torch.arange(i * 5.0, (i + 1) * 5).to(devices[i % 2])]

        inq = ctx.Queue()
        outq = ctx.Queue()
        inq.put(tensors)
        p = ctx.Process(target=sum_tensors, args=(inq, outq, devices[1]))
        p.start()

        results = []
        for _ in range(5):
            results.append(outq.get())
        p.join()

        for i, _tensor in enumerate(tensors):
            v, device, tensor_size, storage_size = results[i]
            self.assertEqual(v, torch.arange(i * 5.0, (i + 1) * 5).sum())
            self.assertEqual(device, torch.device(devices[i % 2]).index)
            self.assertEqual(tensor_size, 5)

            # You might think this should be the case, but it's not!  After
            # data from the CUDA caching allocator goes through IPC, the
            # size of the storage is the size of the *cached cudaMalloc for
            # the entire memory block* of the storage, not just the storage.
            # See Note [CUDA IPC and the caching allocator] for more info
            #
            # self.assertEqual(storage_size, 5)

        # Collect current process (producer) files, make sure nothing holds
        # ref to the sent tensors
        del _tensor
        del tensors

        # We need to collect, as MP implementation holds one shared
        # memory 'file' for performance reason
        torch.accelerator.ipc_collect()

    @parametrize("expandable", [False, True])
    @parametrize("peer", [False, True])
    def test_rebuild_device_tensor(self, device, expandable, peer):
        if expandable and TEST_WITH_ROCM and getRocmVersion() < (10, 2):
            self.skipTest("expandable-segment IPC import fails before ROCm 10.2")
        device_type = torch.device(device).type
        if peer and (
            not TEST_MULTIACCELERATOR
            or not torch.get_device_module().can_device_access_peer(1, 0)
        ):
            self.skipTest(
                f"requires peer access from {device_type}:1 to {device_type}:0"
            )
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        event = ctx.Event()

        proc = ctx.Process(
            target=send_tensor_with_untyped_storage,
            args=(queue, event, expandable, peer, device_type),
        )
        proc.start()

        tensors = []
        try:
            specs, ptr_delta = queue.get(timeout=30)
            handles = [s["storage_handle"] for s in specs]
            handle = handles[0]
            self.assertEqual(handles, [handle] * len(specs))
            if expandable and device_type == "cuda":
                self.assertEqual(handle[1:2], b"e")
                self.assertEqual(handle[6:10] + handle[30:34], bytes(8))
                wrong_handle = bytearray(handle)
                handle_type = struct.unpack_from("=i", handle, 26)[0]
                if os.environ.get("TEST_CONFIG") == "h100-fabric":
                    self.assertEqual(handle_type, 2)  # FABRIC_HANDLE
                struct.pack_into("=i", wrong_handle, 26, 0)  # UNSPECIFIED
                with self.assertRaisesRegex(RuntimeError, "Unsupported.*IPC"):
                    mp.reductions._rebuild_device_tensor(
                        **dict(specs[0], storage_handle=bytes(wrong_handle))
                    )
            if expandable and IS_LINUX and handle_type != 2:
                # POSIX-fd handles are imported by duplicating the exporter's fds with
                # pidfd_getfd, which sandboxed containers (e.g. the GB300 CI pods) may
                # deny. Fabric handles never call it, and neither does the wrong-handle
                # check above, so only the real import below is guarded. Probe by errno
                # so only a denied syscall skips the test and a real import failure
                # still fails. fd 0 exists in the child; EBADF would still mean the
                # permission check passed.
                err = pidfd_getfd_errno(proc.pid, 0)
                if err in (errno.EPERM, errno.EACCES, errno.ENOSYS):
                    self.skipTest(f"pidfd_getfd is denied here: {os.strerror(err)}")
            for dev in range(2 if peer else 1):
                start = 3 * dev
                tensors.extend(
                    mp.reductions._rebuild_device_tensor(**dict(s, storage_device=dev))
                    for s in specs[start : start + 3]
                )
                self.assertEqual([t.device.index for t in tensors[start:]], [dev] * 3)
                self.assertEqual(tensors[start:], [1, 1, 1])
                self.assertEqual(
                    tensors[start + 2].data_ptr() - tensors[start].data_ptr(), ptr_delta
                )
                self.assertEqual(
                    tensors[start].untyped_storage()._cdata,
                    tensors[start + 1].untyped_storage()._cdata,
                )
            with self.assertRaisesRegex(RuntimeError, "received from another process"):
                mp.reductions.reduce_tensor(tensors[0])
            if peer:
                del tensors[:3]
                self.assertEqual(tensors, [1, 1, 1])
        finally:
            tensors.clear()
            event.set()
            proc.join(30)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self.assertEqual(proc.exitcode, 0)

    # recording an IPC-imported event hangs before ROCm 10.2
    @skipIfRocmVersionLessThan((10, 2))
    @parametrize(
        "event_cls",
        [
            subtest(torch.get_device_module().Event, name="device_event"),
            subtest(torch.Event, name="generic_event"),
        ],
    )
    def test_event(self, device, event_cls):
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        ready = ctx.Event()
        done = ctx.Event()
        p = ctx.Process(target=device_multiply_two, args=(queue, ready, done))
        p.start()

        ready.wait()
        with torch.Stream():
            tensor = torch.tensor([1, 1, 1, 1], device=device, dtype=torch.float32)
            # Use a sleep kernel to test events. Without the event, the
            # multiply happens before the add.
            event = event_cls(interprocess=True)
            torch.get_device_module()._sleep(20000000)  # about 30 ms
            tensor.add_(1)
            event.record()
            queue.put((event, tensor))
            done.wait()  # must wait until subprocess records event
            event.synchronize()
            self.assertEqual(list(tensor), [4, 4, 4, 4])
        p.join()

    @parametrize(
        "event_cls",
        [
            subtest(torch.get_device_module().Event, name="device_event"),
            subtest(torch.Event, name="generic_event"),
        ],
    )
    def test_event_multiprocess(self, device, event_cls):
        event = event_cls(enable_timing=False, interprocess=True)
        self.assertTrue(event.query())

        ctx = mp.get_context("spawn")
        p2c = ctx.SimpleQueue()
        c2p = ctx.SimpleQueue()
        p = ctx.Process(
            target=_event_multiprocess_child,
            args=(event, p2c, c2p),
        )
        p.start()
        try:
            c2p.get()  # wait for until child process is ready
            torch.get_device_module(device)._sleep(50000000)  # spin for about 50 ms
            event.record()
            p2c.put(0)  # notify child event is recorded

            self.assertFalse(event.query())
            c2p.get()  # wait for synchronization in child
            self.assertTrue(event.query())
        finally:
            p.join(30)
            if p.is_alive():
                p.kill()
                p.join()
        self.assertEqual(p.exitcode, 0)

    @deviceCountAtLeast(2)
    @parametrize(
        "event_cls",
        [
            subtest(torch.get_device_module().Event, name="device_event"),
            subtest(torch.Event, name="generic_event"),
        ],
    )
    def test_event_handle_multi_gpu(self, devices, event_cls):
        d0, d1 = (torch.device(d).index for d in devices[:2])
        with torch.accelerator.device_index(d0):
            e0 = event_cls(enable_timing=False, interprocess=True)

        with torch.accelerator.device_index(d1):
            # create handle on different device from un-recorded event
            e0.ipc_handle()

        with torch.accelerator.device_index(d0):
            e1 = event_cls(enable_timing=False, interprocess=True)
            stream = torch.Stream()
            torch.get_device_module()._sleep(50000000)  # spin for about 50 ms
            e1.record(stream)

        with torch.accelerator.device_index(d1):
            # create handle on different device from recorded event
            e1.ipc_handle()

    @parametrize(
        "event_cls",
        [
            subtest(torch.get_device_module().Event, name="device_event"),
            subtest(torch.Event, name="generic_event"),
        ],
    )
    def test_event_handle_importer(self, device, event_cls):
        e0 = event_cls(enable_timing=False, interprocess=True)
        self.assertTrue(e0.query())

        ctx = mp.get_context("spawn")
        p2c = ctx.SimpleQueue()
        c2p = ctx.SimpleQueue()
        p = ctx.Process(
            target=_event_handle_importer_consumer,
            args=(event_cls, e0.ipc_handle(), p2c, c2p),
        )
        p.start()

        c2p.get()  # wait for child to become ready
        torch.get_device_module(device)._sleep(50000000)  # spin for about 50 ms
        e0.record()
        p2c.put(0)  # notify child event is recorded

        self.assertFalse(e0.query())
        c2p.get()  # wait for synchronization in child
        self.assertTrue(e0.query())
        p2c.put(1)  # notify child that parent is done
        p.join()

    # recording an IPC-imported event hangs before ROCm 10.2
    @skipIfRocmVersionLessThan((10, 2))
    @parametrize(
        "event_cls",
        [
            subtest(torch.get_device_module().Event, name="device_event"),
            subtest(torch.Event, name="generic_event"),
        ],
    )
    def test_event_handle_exporter(self, device, event_cls):
        e0 = event_cls(enable_timing=False, interprocess=True)

        ctx = mp.get_context("spawn")
        p2c = ctx.SimpleQueue()
        c2p = ctx.SimpleQueue()
        p = ctx.Process(
            target=_event_handle_exporter_consumer,
            args=(event_cls, e0.ipc_handle(), p2c, c2p, device),
        )
        p.start()
        try:
            # wait for event in child process is recorded
            c2p.get()

            self.assertFalse(e0.query())
            e0.synchronize()
            self.assertTrue(e0.query())
        finally:
            p2c.put(0)
            p.join(30)
            if p.is_alive():
                p.kill()
                p.join()
        self.assertEqual(p.exitcode, 0)

    # Check sharing a cudaMalloc allocation with different types of storage.
    # (Issue #11422)
    def _test_mixed_types_device_sharing(self, device, ctx=mp):
        all_ones = torch.ones(2, 2).float()
        all_zeros = torch.zeros(2, 2).byte()
        queue = ctx.Queue()
        event = ctx.Event()

        p = ctx.Process(target=mixed_type_producer, args=(queue, event, device))

        p.start()

        for _ in range(10):
            float_tensor = queue.get()
            byte_tensor = queue.get()
            self.assertEqual(float_tensor, all_ones)
            self.assertEqual(byte_tensor, all_zeros)
            del float_tensor, byte_tensor
            event.set()

        time.sleep(5)
        p.join()

    def test_mixed_types_device_sharing(self, device):
        self._test_mixed_types_device_sharing(device, mp.get_context("spawn"))


instantiate_device_type_tests(
    TestMultiprocessingAccelerator, globals(), except_for="cpu"
)


if __name__ == "__main__":
    run_tests()
