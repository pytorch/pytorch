# Owner(s): ["module: cuda"]

import contextlib
import unittest

import torch
from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_runtime
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    expectedFailureXPU,
    instantiate_device_type_tests,
    skipCUDAIf,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    requires_cuda_python_bindings,
    run_tests,
    skipIfRocm,
    subtest,
    TEST_CUDA,
    TEST_CUDA_GRAPH,
    TEST_XPU,
    TestCase,
)
from torch.utils._triton import has_triton


TEST_CUDAMALLOCASYNC = TEST_CUDA and (
    torch.cuda.get_allocator_backend() == "cudaMallocAsync"
)


def _has_graph_support(device):
    dev_type = torch.device(device).type
    if dev_type == "cuda":
        return TEST_CUDA_GRAPH
    if dev_type == "xpu":
        return TEST_XPU
    return False


def _device_sleep(device, cycles=10_000_000):
    mod = torch.get_device_module(device)
    if hasattr(mod, "_sleep"):
        mod._sleep(cycles)
    elif hasattr(mod, "sleep"):
        mod.sleep(cycles)


@contextlib.contextmanager
def _streams(device, count=2):
    mod = torch.get_device_module(device)
    current = mod.current_stream(device)
    streams = [mod.Stream(device=device) for _ in range(count)]
    with mod.stream(streams[0]):
        yield streams
    current.wait_stream(streams[0])


@contextlib.contextmanager
def _capture(stream=None, enabled=True, device=None):
    if not enabled:
        yield None
        return
    dev = stream.device if stream is not None else (device or "cuda")
    dev_type = torch.device(dev).type
    mod = torch.get_device_module(dev_type)
    graph = mod.XPUGraph() if dev_type == "xpu" else mod.CUDAGraph()
    with mod.graph(graph, stream=stream):
        yield graph


def _replays(graph, captured, inp):
    for value in [3, 7] if captured else [1]:
        if captured:
            inp.fill_(value)
            graph.replay()
        yield


def _capture_ancestors(stream):
    info = _check_cuda_bindings(
        _cuda_bindings_runtime.cudaStreamGetCaptureInfo(stream.cuda_stream)
    )
    pending = [int(node) for node in info[3]]
    ancestors = set()
    while pending:
        node = pending.pop()
        if node in ancestors:
            continue
        ancestors.add(node)
        count = _check_cuda_bindings(
            _cuda_bindings_runtime.cudaGraphNodeGetDependencies(node)
        )[-1]
        if count:
            parents = _check_cuda_bindings(
                _cuda_bindings_runtime.cudaGraphNodeGetDependencies(node, count)
            )[0]
            pending.extend(int(parent) for parent in parents)
    return ancestors


class TestCOWDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @deviceCountAtLeast(2)
    def test_non_current_device(self, devices):
        mod = torch.get_device_module(devices[0])
        with mod.device(devices[0]):
            current = mod.current_device()
            x = torch.ones(8, device=devices[1])
            y = x._lazy_clone()
            ptr = y.const_data_ptr()
            x.add_(1)
            torch._C._cow_record_done(x)
            y.add_(2)
            self.assertEqual(y.const_data_ptr(), ptr)
            self.assertEqual(mod.current_device(), current)
            self.assertEqual(x, torch.full_like(x, 2))
            self.assertEqual(y, torch.full_like(y, 3))

    @skipCUDAIf(TEST_CUDAMALLOCASYNC, "requires native allocator stream metadata")
    @parametrize("captured", [False, True])
    def test_readonly_sharing(self, device, captured):
        if captured and not _has_graph_support(device):
            raise unittest.SkipTest("requires graph support")
        with _streams(device, 1) as (a,):
            existing = torch.ones(8, device=device)._lazy_clone()
            with _capture(a, captured) as graph:
                self.assertTrue(torch._C._is_cow_tensor(existing))
                x = torch.ones(1024, device=device)
                y = x._lazy_clone()
                z = y._lazy_clone()
                out = z * 2
            if captured:
                graph.replay()
            self.assertEqual(x.const_data_ptr(), y.const_data_ptr())
            self.assertEqual(x.const_data_ptr(), z.const_data_ptr())
            self.assertTrue(torch._C._is_cow_tensor(y))
            self.assertTrue(torch._C._is_cow_tensor(z))
            self.assertEqual(out, torch.full_like(out, 2))

    # COW cross-stream ordering not yet supported on XPU
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/6579")
    @parametrize("captured", [False, True])
    @parametrize("pointer", [False, True])
    def test_materialize_on_another_stream(self, device, captured, pointer):
        if captured and not _has_graph_support(device):
            raise unittest.SkipTest("requires graph support")
        mod = torch.get_device_module(device)
        with _streams(device, 2) as (a, b):
            inp = torch.ones(1024, device=device)
            with _capture(a, captured) as graph:
                x = inp + 0
                y = x._lazy_clone()
                b.wait_stream(a)
                with mod.stream(b):
                    _device_sleep(device, 10_000_000)
                    if pointer:
                        y.data_ptr()
                    else:
                        y.add_(1)
                    out = y * 2
                x.add_(2)
                a.wait_stream(b)
            self.assertNotEqual(x.const_data_ptr(), y.const_data_ptr())
            self.assertFalse(torch._C._is_cow_tensor(y))
            for _ in _replays(graph, captured, inp):
                self.assertEqual(x, inp + 2)
                self.assertEqual(y, inp + (0 if pointer else 1))
                self.assertEqual(out, (inp + (0 if pointer else 1)) * 2)

    @parametrize("resize_to_zero", [False, True])
    def test_resize_cow_storage(self, device, resize_to_zero):
        x = torch.ones(8, device=device)
        y = x._lazy_clone()
        storage = y.untyped_storage()
        if resize_to_zero:
            storage.resize_(0)
        storage.resize_(64)
        if resize_to_zero:
            y.fill_(1)
        self.assertFalse(torch._C._is_cow_tensor(y))
        self.assertNotEqual(y.const_data_ptr(), x.const_data_ptr())
        self.assertEqual(y.sum(), 8)
        storage.resize_(128)
        z = y._lazy_clone()
        y.add_(1)
        self.assertEqual(x, torch.ones_like(x))
        self.assertEqual(z, x)
        self.assertEqual(y, torch.full_like(y, 2))

    # COW cross-stream lazy clone fallback: https://github.com/intel/torch-xpu-ops/issues/6411
    # COW cross-stream ordering & synchronization: https://github.com/intel/torch-xpu-ops/issues/6579
    @skipXPUIf(
        True,
        "https://github.com/intel/torch-xpu-ops/issues/6579, "
        "https://github.com/intel/torch-xpu-ops/issues/6411",
    )
    @skipCUDAIf(TEST_CUDAMALLOCASYNC, "requires native allocator stream metadata")
    @parametrize("captured", [False, True])
    @parametrize("lazy_read", [False, True])
    def test_steal_waits_for_readers(self, device, captured, lazy_read):
        if captured and not _has_graph_support(device):
            raise unittest.SkipTest("requires graph support")
        mod = torch.get_device_module(device)
        with _streams(device, 3) as (a, b, c):
            inp = torch.ones(1024, device=device)
            with _capture(a, captured) as graph:
                x = inp + 0
                y = x._lazy_clone()
                ptr = x.const_data_ptr()
                b.wait_stream(a)
                c.wait_stream(a)
                with mod.stream(b):
                    _device_sleep(device, 10_000_000)
                    out = x._lazy_clone() if lazy_read else x * 2
                a.wait_stream(b)
                del x
                with mod.stream(c):
                    y.add_(1)
                a.wait_stream(c)
            self.assertEqual(y.const_data_ptr(), ptr)
            for _ in _replays(graph, captured, inp):
                self.assertEqual(out, inp if lazy_read else inp * 2)
                self.assertEqual(y, inp + 1)

    # COW cross-stream ordering not yet supported on XPU
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/6579")
    @skipCUDAIf(TEST_CUDAMALLOCASYNC, "requires native allocator stream metadata")
    @parametrize("captured", [False, True])
    @parametrize("read_before_clone", [False, True])
    @parametrize("complete", [False, True])
    def test_pointer_materialization_preserves_older_reads(
        self, device, captured, read_before_clone, complete
    ):
        if captured and not _has_graph_support(device):
            raise unittest.SkipTest("requires graph support")
        mod = torch.get_device_module(device)
        with _streams(device, 3) as (a, b, c):
            inp = torch.ones(1024, device=device)
            with _capture(a, captured) as graph:
                x = inp + 0
                if not read_before_clone:
                    y = x._lazy_clone()
                b.wait_stream(a)
                with mod.stream(b):
                    _device_sleep(device, 10_000_000)
                    out = x * 2
                if read_before_clone:
                    y = x._lazy_clone()
                ptr = y.const_data_ptr()
                x.data_ptr()
                if complete:
                    with mod.stream(b):
                        b.wait_stream(a)
                        torch._C._cow_record_done(x)
                c.wait_stream(a)
                with mod.stream(c):
                    y.add_(1)
                self.assertEqual(y.const_data_ptr() == ptr, complete)
                a.wait_stream(b)
                a.wait_stream(c)
            for _ in _replays(graph, captured, inp):
                self.assertEqual(out, inp * 2)
                self.assertEqual(x, inp)
                self.assertEqual(y, inp + 1)

    # COW cross-stream ordering not yet supported on XPU
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/6579")
    @parametrize("captured", [False, True])
    @parametrize("pointer", [False, True])
    def test_completed_materialization_allows_stealing(self, device, captured, pointer):
        if captured and not _has_graph_support(device):
            raise unittest.SkipTest("requires graph support")
        mod = torch.get_device_module(device)
        with _streams(device, 3) as (a, b, c):
            inp = torch.ones(1024, device=device)
            with _capture(a, captured) as graph:
                x = inp + 0
                y = x._lazy_clone()
                ptr = y.const_data_ptr()
                b.wait_stream(a)
                c.wait_stream(a)
                with mod.stream(b):
                    _device_sleep(device, 10_000_000)
                    if pointer:
                        x.data_ptr()
                    else:
                        x.add_(2)
                    torch._C._cow_record_done(x)
                    x.add_(3)
                with mod.stream(c):
                    y.add_(1)
                a.wait_stream(b)
                a.wait_stream(c)
            self.assertEqual(y.const_data_ptr(), ptr)
            self.assertNotEqual(x.const_data_ptr(), ptr)
            for _ in _replays(graph, captured, inp):
                self.assertEqual(x, inp + (3 if pointer else 5))
                self.assertEqual(y, inp + 1)

    @skipCUDAIf(TEST_CUDAMALLOCASYNC, "requires native allocator stream metadata")
    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6579
    @parametrize("captured", [False, True])
    @parametrize("steal", [False, True])
    @parametrize("op", ["const_data_ptr", "data_ptr", "neg", "zero_", "_lazy_clone"])
    def test_completion_orders_steal_and_reuse(self, device, captured, steal, op):
        if captured and not _has_graph_support(device):
            raise unittest.SkipTest("requires graph support")
        mod = torch.get_device_module(device)
        with _streams(device, 4) as (a, b, c, d):
            inp = torch.ones(1024, device=device)
            with _capture(a, captured) as graph:
                x = inp + 0
                y = x._lazy_clone()
                z = y._lazy_clone()
                alias = x.view(-1)
                ptr = y.const_data_ptr()
                for stream in [b, c, d]:
                    stream.wait_stream(a)
                with mod.stream(b):
                    _device_sleep(device, 20_000_000)
                    first = x * 2
                    torch._C._cow_record_done(x)
                    torch._C._cow_record_done(alias)
                for tensor in (x, alias):
                    with self.assertRaisesRegex(RuntimeError, "completed COW"):
                        getattr(tensor, op)()
                del tensor, alias, x
                with mod.stream(c):
                    second = z * 3
                    torch._C._cow_record_done(z)
                del z
                if steal:
                    with mod.stream(d):
                        y.add_(1)
                    a.wait_stream(d)
                else:
                    torch._C._cow_record_done(y)
                    del y
                    y = torch.empty(1024, device=device)
                    y.fill_(99)
                self.assertEqual(y.const_data_ptr(), ptr)
            for _ in _replays(graph, captured, inp):
                self.assertEqual(first, inp * 2)
                self.assertEqual(second, inp * 3)
                self.assertEqual(y, inp + 1 if steal else torch.full_like(inp, 99))

    @skipCUDAIf(TEST_CUDAMALLOCASYNC, "requires native allocator stream metadata")
    @parametrize("captured", [False, True])
    def test_completed_references_allow_chained_clones(self, device, captured):
        if captured and not _has_graph_support(device):
            raise unittest.SkipTest("requires graph support")
        with _streams(device, 1) as (a,):
            with _capture(a, captured) as graph:
                x = torch.ones(1024, device=device)
                snapshots = []
                for _ in range(3):
                    y = x._lazy_clone()
                    z = y._lazy_clone()
                    self.assertTrue(torch._C._is_cow_tensor(x))
                    ptr = x.const_data_ptr()
                    x.add_(1)
                    torch._C._cow_record_done(x.view(-1))
                    torch._C._cow_record_done(x)
                    y.add_(10)
                    # Completing x did not complete its descendants.
                    self.assertNotEqual(y.const_data_ptr(), ptr)
                    torch._C._cow_record_done(y)
                    z.add_(20)
                    self.assertEqual(z.const_data_ptr(), ptr)
                    snapshots.append((y, z))
            for _ in range(2 if captured else 1):
                if captured:
                    graph.replay()
                self.assertEqual(x, torch.full_like(x, 4))
                for i, (y, z) in enumerate(snapshots):
                    self.assertEqual(y, torch.full_like(y, i + 11))
                    self.assertEqual(z, torch.full_like(z, i + 21))

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6669
    @parametrize("captured", [False, True])
    @parametrize("reuse_on_a", [False, True])
    def test_materialized_allocation_reuse(self, device, captured, reuse_on_a):
        mod = torch.get_device_module(device)
        with _streams(device) as (a, b):
            with _capture(a, captured) as graph:
                x = torch.ones(1024, device=device)
                y = x._lazy_clone()
                b.wait_stream(a)
                with mod.stream(b):
                    _device_sleep(device, 10_000_000)
                    ptr = y.data_ptr()
                _device_sleep(device, 10_000_000)
                out = y * 2
                del y
                with mod.stream(a if reuse_on_a else b):
                    replacement = torch.empty_like(x)
                    self.assertEqual(replacement.data_ptr() == ptr, reuse_on_a)
                    replacement.fill_(99)
                a.wait_stream(b)
            if captured:
                graph.replay()
            self.assertEqual(out, torch.full_like(out, 2))
            self.assertEqual(replacement, torch.full_like(replacement, 99))
            self.assertEqual(x, torch.ones_like(x))

    # https://github.com/intel/torch-xpu-ops/issues/6669
    @parametrize(
        "complete",
        [True, subtest(False, decorators=[expectedFailureXPU])],
    )
    def test_retired_allocation_is_bounded_and_released(self, device, complete):
        mod = torch.get_device_module(device)
        initial = mod.memory_allocated(device)
        x = torch.ones(16 * 1024, device=device)
        nbytes = x.nbytes
        for _ in range(4):
            y = x._lazy_clone()
            x.add_(1)
            if complete:
                torch._C._cow_record_done(x)
            del y
            self.assertEqual(
                mod.memory_allocated(device),
                initial + (1 if complete else 2) * nbytes,
            )
        weak_storage = x.untyped_storage()._weak_ref()
        try:
            del x
            self.assertTrue(torch.UntypedStorage._expired(weak_storage))
            self.assertEqual(mod.memory_allocated(device), initial)
        finally:
            torch.UntypedStorage._free_weak_ref(weak_storage)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6669
    @parametrize("same_stream", [False, True])
    def test_lazy_clone_graph_input_uses_eager_copy(self, device, same_stream):
        mod = torch.get_device_module(device)
        a = mod.Stream(device=device)
        current = mod.current_stream(device)
        with mod.stream(a if same_stream else current):
            inp = torch.ones(1024, device=device)
        ptr = inp.data_ptr()
        a.wait_stream(current)
        with mod.stream(a):
            with _capture(a) as graph:
                out = inp._lazy_clone()
                readonly = out * 2
                out.add_(1)
            self.assertFalse(torch._C._is_cow_tensor(inp))
            self.assertFalse(torch._C._is_cow_tensor(out))
            self.assertEqual(inp.data_ptr(), ptr)
            self.assertNotEqual(out.data_ptr(), ptr)
            for value in [3, 7]:
                inp.fill_(value)
                graph.replay()
                self.assertEqual(readonly, inp * 2)
                self.assertEqual(out, inp + 1)
        current.wait_stream(a)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6669
    def test_capture_boundary_errors(self, device):
        mod = torch.get_device_module(device)
        a = mod.Stream(device=device)
        x = torch.ones(1024, device=device)
        y = x._lazy_clone()
        with _capture(a) as graph:
            with self.assertRaisesRegex(RuntimeError, "Materialize COW graph inputs"):
                y * 2
            with self.assertRaisesRegex(RuntimeError, "complete COW uses across"):
                torch._C._cow_record_done(x)
        self.assertTrue(torch._C._is_cow_tensor(y))
        del y, graph
        x.add_(1)

        with _capture(a) as graph:
            x = torch.ones(1024, device=device)
            y = x._lazy_clone()
            x.add_(1)
        for tensor in [x, y]:
            with self.assertRaisesRegex(RuntimeError, "complete COW uses across"):
                torch._C._cow_record_done(tensor)
        del tensor
        with self.assertRaisesRegex(
            RuntimeError, "across CUDA graph capture boundaries"
        ):
            y.data_ptr()
        del x
        graph.replay()
        y.add_(1)
        self.assertEqual(y, torch.full_like(y, 2))
        graph.replay()
        self.assertEqual(y, torch.ones_like(y))

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6670
    def test_graph_output_snapshot(self, device):
        with _streams(device, 1) as (a,):
            inp = torch.ones(1024, device=device)
            with _capture(a) as graph:
                out = inp * 2
            graph.replay()
            snapshot = out._lazy_clone()
            self.assertFalse(torch._C._is_cow_tensor(snapshot))
            inp.fill_(3)
            graph.replay()
            self.assertEqual(snapshot, torch.full_like(snapshot, 2))
            self.assertEqual(out, torch.full_like(out, 6))

    @unittest.skipUnless(has_triton(), "requires Triton")
    def test_compile_reduce_overhead(self, device):
        def fn(x):
            y = x + 1
            z = y._lazy_clone()
            return y.sin() + z.cos()

        compiled = torch.compile(fn, fullgraph=True, mode="reduce-overhead")
        x = torch.ones(1024, device=device)
        for value in [1, 3, 7, 11]:
            torch.compiler.cudagraph_mark_step_begin()
            x.fill_(value)
            self.assertEqual(compiled(x), fn(x))


@unittest.skipUnless(TEST_CUDA_GRAPH, "requires CUDA graph support")
@unittest.skipIf(TEST_CUDAMALLOCASYNC, "requires native allocator stream metadata")
class TestCOWCudaOnly(TestCase):
    hw_classification = HardwareClassification.CUDA

    @skipIfRocm
    @requires_cuda_python_bindings
    def test_materialization_rejects_foreign_capture_before_copy(self, device):
        with _streams(device) as (a, b):
            x = torch.ones(8, device=device)
            y = x._lazy_clone()
            b.wait_stream(a)
            with _capture(a) as graph:
                out = torch.ones(8, device=device)
                before = _capture_ancestors(a)
                with torch.cuda.stream(b):
                    with self.assertRaisesRegex(RuntimeError, "capture boundaries"):
                        y.data_ptr()
                self.assertEqual(_capture_ancestors(a), before)
            graph.replay()
            self.assertEqual(out, torch.ones_like(out))

    @skipIfRocm
    @requires_cuda_python_bindings
    def test_materialization_does_not_wait_for_operation_stream(self, device):
        with _streams(device, 2) as (a, b):
            with _capture(a) as graph:
                x = torch.ones(1024, device=device)
                y = x._lazy_clone()
                b.wait_stream(a)
                with torch.cuda.stream(b):
                    before = _capture_ancestors(b)
                    late = x + 2
                    late_nodes = _capture_ancestors(b) - before
                    y.data_ptr()
                self.assertTrue(late_nodes)
                self.assertTrue(_capture_ancestors(a).isdisjoint(late_nodes))
                a.wait_stream(b)
            graph.replay()
            self.assertEqual(x, torch.ones_like(x))
            self.assertEqual(y, x)
            self.assertEqual(late, torch.full_like(late, 3))

    @skipIfRocm
    @requires_cuda_python_bindings
    @parametrize("materialize", [False, True])
    def test_completion_does_not_wait_for_later_work(self, device, materialize):
        with _streams(device, 3) as (a, b, c):
            with _capture(a) as graph:
                x = torch.ones(1024, device=device)
                y = x._lazy_clone()
                ptr = y.const_data_ptr()
                b.wait_stream(a)
                c.wait_stream(a)
                with torch.cuda.stream(b):
                    out = x.add_(2) if materialize else x * 3
                    torch._C._cow_record_done(x)
                    self.assertEqual(torch._C._is_cow_tensor(x), not materialize)
                if not materialize:
                    for _ in range(32):
                        z = y._lazy_clone()
                        self.assertTrue(torch._C._is_cow_tensor(z))
                        torch._C._cow_record_done(z)
                        del z
                before = _capture_ancestors(a)
                late = torch.ones(1024, device=device)
                late_nodes = _capture_ancestors(a) - before
                torch._C._cow_record_done(x)
                del x
                with torch.cuda.stream(c):
                    y.add_(1)
                self.assertTrue(late_nodes)
                self.assertTrue(_capture_ancestors(c).isdisjoint(late_nodes))
                self.assertEqual(y.const_data_ptr(), ptr)
                a.wait_stream(c)
            graph.replay()
            self.assertEqual(out, torch.full_like(out, 3))
            self.assertEqual(y, torch.full_like(y, 2))
            self.assertEqual(late, torch.ones_like(late))


class TestCOWFallbackDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("name", ["_is_cow_tensor", "_cow_record_done"])
    def test_fake_tensor_unsupported(self, device, name):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            x = torch.ones(8, device=device)
            with self.assertRaisesRegex(RuntimeError, "FakeTensors"):
                getattr(torch._C, name)(x)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6411
    def test_clone_on_another_stream(self, device):
        mod = torch.get_device_module(device)
        a = mod.current_stream(device)
        b = mod.Stream(device=device)
        x = torch.ones(1024, device=device)
        b.wait_stream(a)
        with mod.stream(b):
            y = x._lazy_clone()
            self.assertFalse(torch._C._is_cow_tensor(y))
            y.add_(1)
        a.wait_stream(b)
        self.assertEqual(x, torch.ones_like(x))
        self.assertEqual(y, torch.full_like(y, 2))


class TestCOWFallbackCudaOnly(TestCase):
    hw_classification = HardwareClassification.CUDA

    @unittest.skipUnless(TEST_CUDAMALLOCASYNC, "requires an allocator without metadata")
    def test_unknown_allocator_uses_eager_copy(self, device):
        x = torch.ones(1024, device=device)
        y = x._lazy_clone()
        self.assertFalse(torch._C._is_cow_tensor(x))
        self.assertFalse(torch._C._is_cow_tensor(y))
        x.add_(1)
        self.assertEqual(y, torch.ones_like(y))


instantiate_device_type_tests(
    TestCOWDevice, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(TestCOWCudaOnly, globals(), only_for="cuda")
instantiate_device_type_tests(
    TestCOWFallbackDevice, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(TestCOWFallbackCudaOnly, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
