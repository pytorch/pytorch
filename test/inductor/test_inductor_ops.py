# Owner(s): ["module: inductor"]

from contextlib import contextmanager
from unittest import mock

import sympy

import torch
from torch._inductor import ir
from torch._inductor.decomposition import _foreach_lerp_scalar
from torch._inductor.graph import GraphLowering
from torch._inductor.lowering import lowerings, promote_constants
from torch._inductor.ops_handler import MockHandler, OpCounterCSE
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


def _reinterpret_debug_bounds_enabled() -> bool:
    """True when _reinterpret_tensor was built without NDEBUG."""
    base = torch.arange(1, dtype=torch.int64)
    try:
        torch.ops.inductor._reinterpret_tensor(base, [1], [1], 1)
    except RuntimeError as e:
        return "_reinterpret_tensor" in str(e)
    return False


class TestInductorOps(TestCase):
    def test_reinterpret_tensor_in_bounds(self):
        base = torch.arange(8, dtype=torch.int64)
        view = torch.ops.inductor._reinterpret_tensor(base, [8], [1], 0)
        self.assertEqual(view, base)

        second = torch.ops.inductor._reinterpret_tensor(base, [1], [1], 1)
        self.assertEqual(second.item(), 1)

    def test_reinterpret_tensor_rejects_oob_offset_debug_only(self):
        if not _reinterpret_debug_bounds_enabled():
            self.skipTest("bounds checks are debug-build only")
        base = torch.arange(8, dtype=torch.int64)
        # storage_offset 0 + increment 8 starts past the last valid element.
        with self.assertRaisesRegex(RuntimeError, "_reinterpret_tensor.*out of bounds"):
            torch.ops.inductor._reinterpret_tensor(base, [1], [1], 8)

    def test_reinterpret_tensor_allows_empty_storage_before_swap(self):
        # CUDAGraph / _swap_data_ptr_: storage is resized to 0, then data is
        # swapped in. Views may be reinterpreted while empty.
        x = torch.randn(4, 4)
        y = torch.randn(4, 4)
        y_data = y.clone()
        x_storage = x.untyped_storage()
        y_storage = y.untyped_storage()
        x_storage.resize_(0)
        view = torch.ops.inductor._reinterpret_tensor(x, [2, 4], [4, 1], 4)
        x_storage._swap_data_ptr_(y_storage)
        self.assertEqual(view, y_data[1:3])

    def test_op_counter_lowp_rounding(self):
        bf16, fp16, fp32 = torch.bfloat16, torch.float16, torch.float32
        # name: ([(dtype, src_dtype, use_compute_types), ...], ops when rounding is free)
        cases = {
            "rounding_bf16": ([(bf16, None, False), (bf16, None, True)], 0),
            "rounding_fp16": ([(fp16, None, False), (fp16, None, True)], 0),
            "explicit_downcast": ([(bf16, fp32, False), (bf16, None, True)], 1),
            "explicit_upcast": ([(bf16, None, False), (bf16, fp32, True)], 1),
            "unrounded_upcast": ([(bf16, None, True)], 1),
            "fp32_cast": ([(fp32, None, True)], 1),
        }

        for name, (casts, free_rounding_ops) in cases.items():
            for count_lowp_rounding in (True, False):
                with self.subTest(case=name, count_lowp_rounding=count_lowp_rounding):
                    counter = OpCounterCSE(
                        MockHandler(), count_lowp_rounding=count_lowp_rounding
                    )
                    value = counter.load("buf0", sympy.S.Zero)
                    for dtype, src_dtype, use_compute_types in casts:
                        value = counter.to_dtype(
                            value, dtype, src_dtype, use_compute_types
                        )
                    expected = len(casts) if count_lowp_rounding else free_rounding_ops
                    # num_ops - 1: the load is one op.
                    self.assertEqual(counter.getvalue().num_ops - 1, expected)

        # Default mode preserves exact arg/kwarg spelling for MockHandler CSE keys.
        default_counter = OpCounterCSE(MockHandler(), count_lowp_rounding=True)
        loaded = default_counter.load("buf0", sympy.S.Zero)
        default_counter.to_dtype(loaded, bf16)
        default_counter.to_dtype(loaded, bf16, use_compute_types=True)
        self.assertEqual(default_counter.getvalue().num_ops - 1, 2)


_SCALAR_ROUNDING_CASES = (
    (torch.float16, 0.0999755859375),
    (torch.bfloat16, 0.10009765625),
)


@instantiate_parametrized_tests
@mock.patch("torch._subclasses.fake_tensor._avoid_device_init", new=lambda: True)
class TestScalarConstants(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @contextmanager
    def _fake_lowering(self, device_type):
        shape_env = ShapeEnv()
        graph = GraphLowering(
            torch.fx.symbolic_trace(torch.nn.Identity()), shape_env=shape_env
        )
        with (
            V.set_graph_handler(graph),
            FakeTensorMode(shape_env=shape_env),
            torch.device(device_type),
        ):
            yield

    def _assert_rounded_scalar(self, value, expected):
        self.assertIsInstance(value, float)
        self.assertEqual(value, expected, atol=0, rtol=0)

    @parametrize("device_type", ("cpu", "cuda", "mps"))
    @parametrize(
        "dtype, expected",
        _SCALAR_ROUNDING_CASES,
        name_fn=lambda dtype, expected: str(dtype).removeprefix("torch."),
    )
    def test_promote_constants(self, device_type, dtype, expected):
        with self._fake_lowering(device_type):
            input_device = torch.empty(()).device
            tensor = ir.TensorBox.create(
                ir.InputBuffer(name="x", layout=ir.FixedLayout(input_device, dtype, []))
            )
            _, expanded = promote_constants(
                (tensor, 0.1), override_return_dtype=torch.bool
            )

        self.assertIsInstance(expanded, ir.ExpandView)
        scalar = expanded.data
        self.assertIsInstance(scalar, ir.Constant)
        self._assert_rounded_scalar(scalar.value, expected)
        self.assertEqual(scalar.get_dtype(), dtype)
        self.assertEqual(scalar.get_device(), input_device)

    @parametrize("device_type", ("cpu", "cuda", "mps"))
    @parametrize(
        "dtype, expected",
        _SCALAR_ROUNDING_CASES,
        name_fn=lambda dtype, expected: str(dtype).removeprefix("torch."),
    )
    def test_scalar_tensor_lowering(self, device_type, dtype, expected):
        with self._fake_lowering(device_type):
            expected_device = torch.empty(()).device
            scalar = lowerings[torch.ops.aten.scalar_tensor.default](0.1, dtype=dtype)
            handler = mock.Mock()
            with V.set_ops_handler(handler):
                scalar.make_loader()([])

        value, lowered_dtype = handler.constant.call_args.args
        self._assert_rounded_scalar(value, expected)
        self.assertEqual(lowered_dtype, dtype)
        self.assertEqual(scalar.get_dtype(), dtype)
        self.assertEqual(scalar.get_device(), expected_device)

    @parametrize("device_type", ("cpu", "cuda", "mps"))
    def test_foreach_lerp_scalar_weight(self, device_type):
        device = torch.device(device_type)
        with FakeTensorMode(shape_env=ShapeEnv()), device:
            start = torch.empty(3, dtype=torch.float16)
            end = torch.empty_like(start)
            (output,) = _foreach_lerp_scalar([start], [end], 0.75)
        self.assertEqual(output.device, start.device)
        self.assertEqual(output.dtype, start.dtype)
        self.assertEqual(output.shape, start.shape)


if __name__ == "__main__":
    run_tests()
