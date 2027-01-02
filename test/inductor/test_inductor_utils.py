# Owner(s): ["module: inductor"]

import functools
import logging
import unittest
from types import SimpleNamespace
from unittest import mock

import sympy

import torch
from torch._dynamo.source import ConstantSource
from torch._inductor import config, ir, utils
from torch._inductor.ir import get_stride_order
from torch._inductor.ops_handler import MockHandler
from torch._inductor.runtime.benchmarking import benchmarker
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import do_bench_using_profiling
from torch._inductor.virtualized import NullHandler, V
from torch.autograd import DeviceType
from torch.fx.experimental._constant_symnode import ConstantIntNode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import requires_triton
from torch.utils._ordered_set import OrderedSet


log = logging.getLogger(__name__)


class TestFallbackByDefault(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_sym_size_uses_inductor_lowering_in_lite_mode(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        sym_size = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))

        with config.patch({"fallback_by_default": True}):
            self.assertFalse(utils.should_fallback_by_default(sym_size))


class FakeKinetoEvent:
    def __init__(
        self,
        name: str,
        device_type: DeviceType,
        start_ns: int,
        end_ns: int,
        linked_correlation_id: int = 0,
        correlation_id: int = 0,
        activity_type: str = "kernel",
    ) -> None:
        self._name = name
        self._device_type = device_type
        self._start_ns = start_ns
        self._end_ns = end_ns
        self._linked_correlation_id = linked_correlation_id
        self._correlation_id = correlation_id
        self._activity_type = activity_type

    def name(self) -> str:
        return self._name

    def device_type(self) -> DeviceType:
        return self._device_type

    def start_ns(self) -> int:
        return self._start_ns

    def end_ns(self) -> int:
        return self._end_ns

    def linked_correlation_id(self) -> int:
        return self._linked_correlation_id

    def correlation_id(self) -> int:
        return self._correlation_id

    def activity_type(self) -> str:
        return self._activity_type


class FakeProfilerEvent:
    def __init__(
        self,
        name: str,
        device_type: DeviceType,
        id: int,
        cpu_children: list["FakeProfilerEvent"] | None = None,
    ) -> None:
        self.name = name
        self.device_type = device_type
        self.id = id
        self.cpu_children = cpu_children or []


class TestBench(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_do_bench_profile_result_uses_linked_device_events(self):
        profiler_events = [
            FakeProfilerEvent(
                utils._DO_BENCH_PROFILE_EVENT_NAME,
                DeviceType.CPU,
                1,
                [
                    FakeProfilerEvent("aten::first", DeviceType.CPU, 2),
                    FakeProfilerEvent("aten::second", DeviceType.CPU, 3),
                    FakeProfilerEvent("cudaGraphLaunch", DeviceType.CPU, 4),
                ],
            )
        ]
        kineto_events = [
            FakeKinetoEvent(
                utils._DO_BENCH_PROFILE_EVENT_NAME,
                DeviceType.CUDA,
                0,
                11000,
                correlation_id=1,
                activity_type="gpu_user_annotation",
            ),
            FakeKinetoEvent(
                "first_kernel",
                DeviceType.CUDA,
                0,
                1000,
                linked_correlation_id=2,
            ),
            FakeKinetoEvent(
                "second_kernel",
                DeviceType.CUDA,
                10000,
                11000,
                linked_correlation_id=3,
            ),
            FakeKinetoEvent(
                "cuda_graph_kernel",
                DeviceType.CUDA,
                20000,
                21000,
                correlation_id=4,
            ),
        ]

        self.assertAlmostEqual(
            utils._get_do_bench_profile_result(
                kineto_events, profiler_events, 1, DeviceType.CUDA
            ),
            0.003,
        )

    @staticmethod
    def _fake_node_schedule(origin_names):
        """A node schedule for get_fused_kernel_name: one node with origins of the
        given names."""

        class FakeOrigin:
            def __init__(self, name):
                self.name = name
                self.op = "call_function"

        class FakeIRNode:
            def __init__(self, origins):
                self.origins = origins

        class FakeSchedulerNode:
            def __init__(self, origins):
                self.node = FakeIRNode(origins)

        return [FakeSchedulerNode(OrderedSet(FakeOrigin(n) for n in origin_names))]

    _LONG_ORIGIN_NAMES = [
        f"some_very_long_op_name_that_exceeds_the_limit_{i}" for i in range(10)
    ]

    def test_get_fused_kernel_name_windows_truncation(self):
        node_schedule = self._fake_node_schedule(self._LONG_ORIGIN_NAMES)

        # On non-Windows the full descriptive name is kept.
        with mock.patch("torch._inductor.utils.is_windows", return_value=False):
            name = utils.get_fused_kernel_name(node_schedule, "inductor_node")
            self.assertGreater(len(name), 50)

        # On Windows the name is truncated and a hash suffix is appended.
        with mock.patch("torch._inductor.utils.is_windows", return_value=True):
            name_win = utils.get_fused_kernel_name(node_schedule, "inductor_node")
            self.assertLessEqual(len(name_win), 50)
            self.assertTrue(name_win.startswith("fused_"))
            self.assertEqual(len(name_win.rsplit("_", 1)[-1]), 8)

    def test_get_fused_kernel_name_max_len(self):
        # max_len caps the name also off Windows. The hash keeps names that share
        # the kept prefix apart.
        node_schedule = self._fake_node_schedule(self._LONG_ORIGIN_NAMES)
        longer = self._fake_node_schedule([*self._LONG_ORIGIN_NAMES, "extra"])
        with mock.patch("torch._inductor.utils.is_windows", return_value=False):
            name = utils.get_fused_kernel_name(node_schedule, "inductor_node")
            capped = utils.get_fused_kernel_name(
                node_schedule, "inductor_node", max_len=200
            )
            capped_longer = utils.get_fused_kernel_name(
                longer, "inductor_node", max_len=200
            )
        self.assertGreater(len(name), 200)
        self.assertLessEqual(len(capped), 200)
        self.assertEqual(capped[:-9], name[: len(capped) - 9])
        self.assertEqual(capped[:-9], capped_longer[:-9])
        self.assertNotEqual(capped, capped_longer)
        # max_len includes the 9-character "_<hash>" suffix.
        with self.assertRaisesRegex(ValueError, "max_len must be greater than 9"):
            utils.get_fused_kernel_name(node_schedule, "inductor_node", max_len=9)

    def test_do_bench_profile_result_requires_record_function_event(self):
        with self.assertRaisesRegex(RuntimeError, "Failed to capture"):
            utils._get_do_bench_profile_result(
                [FakeKinetoEvent("user_kernel", DeviceType.CUDA, 0, 1000)],
                [
                    FakeProfilerEvent(
                        utils._DO_BENCH_PROFILE_EVENT_NAME,
                        DeviceType.CPU,
                        1,
                    )
                ],
                1,
                DeviceType.CUDA,
            )


class TestBenchAccelerator(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _bench_fn(self, device):
        x = torch.rand(1024, 10, device=device).half()
        w = torch.rand(512, 10, device=device).half()
        return functools.partial(torch.nn.functional.linear, x, w)

    @requires_triton()
    def test_benchmarker(self, device):
        res = benchmarker.benchmark_gpu(self._bench_fn(device))
        log.warning("do_bench result: %s", res)
        self.assertGreater(res, 0)

    @unittest.skipIf(not torch.autograd.kineto_available(), "Kineto is required")
    def test_do_bench_using_profiling(self, device):
        res = do_bench_using_profiling(self._bench_fn(device))
        log.warning("do_bench_using_profiling result: %s", res)
        self.assertGreater(res, 0)


class TestStrideOrder(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_symbolic_stride_order_uses_current_graph_shape_env(self):
        shape_env = ShapeEnv()
        stride = shape_env.create_symbol(
            42,
            source=ConstantSource("stride"),
            dynamic_dim=DimDynamic.DYNAMIC,
        )
        graph = SimpleNamespace(
            sizevars=SimpleNamespace(shape_env=shape_env),
            _shape_env=shape_env,
        )

        with V.set_graph_handler(graph):
            self.assertEqual(
                get_stride_order([stride, 1, stride, stride]), [3, 0, 2, 1]
            )

    def test_constant_symint_stride_order_without_shape_env(self):
        stride = torch.SymInt(ConstantIntNode(3))
        self.assertEqual(get_stride_order([stride, 1]), [1, 0])


@instantiate_parametrized_tests
class TestReinterpretView(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "dtype,expected",
        (
            (torch.float32, "ops.load(input, 19)"),
            (
                torch.int32,
                "ops.to_dtype_bitcast(ops.load(input, 19), torch.int32, torch.float32)",
            ),
        ),
        name_fn=lambda dtype, expected: str(dtype).removeprefix("torch."),
    )
    def test_loader_without_graph(self, dtype, expected):
        device = torch.device("cpu")
        data = ir.InputBuffer(
            name="input", layout=ir.FixedLayout(device, torch.float32, [32])
        )
        view = ir.ReinterpretView(
            data=ir.StorageBox(data),
            layout=ir.FixedLayout(device, dtype, [2, 3], [1, 8], offset=2),
        )

        # Helion evaluates loaders without an active Inductor graph.
        with V.set_graph_handler(NullHandler()), V.set_ops_handler(MockHandler()):
            result = view.make_loader()([sympy.Integer(1), sympy.Integer(2)])

        self.assertEqual(str(result), expected)


instantiate_device_type_tests(
    TestBenchAccelerator, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
