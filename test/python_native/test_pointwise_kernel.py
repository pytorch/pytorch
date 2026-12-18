# Owner(s): ["module: dsl-native-ops"]

from __future__ import annotations

import re
import warnings
from contextlib import nullcontext
from typing import Annotated, Any, TYPE_CHECKING

import torch
from torch._native.cutedsl import config as _CFG
from torch._native.cutedsl.config import POINTWISE_HOST_CACHE_LIMIT
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfNoCuteDSL,
    subtest,
    TestCase,
)
from torch.testing._internal.cutedsl_utils import enable_pointwise_test_device


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch._native.cutedsl.types import MathFn, NumericType, Scalar


SCALAR_CAPTURE_CASES: tuple[tuple[str, str], ...] = (
    ("cpu", "dense"),
    ("cuda", "dense"),
    ("python", "dense"),
    ("cpu", "left"),
    ("cpu", "tail"),
    ("cpu", "rowgap"),
    ("cpu", "strided"),
    ("cpu", "scalar"),
    ("python", "scalar"),
    ("cpu", "bool"),
    ("cpu", "int16"),
    ("cpu", "int64_large"),
    ("cpu", "uint64_large"),
    ("cpu", "nonfinite"),
    ("cpu", "empty"),
    ("cpu", "resize"),
)


def _check_scalar_capture(
    check: TestCase,
    device: str,
    dtype: torch.dtype,
    op: str,
    kind: str,
    case: str = "dense",
) -> None:
    from torch.profiler import profile, ProfilerActivity

    disabled = torch.backends.python_native.cutedsl.disabled
    fn = getattr(torch, op.partition(".")[0])
    kwargs = {"alpha": 0.375} if op == "add.Tensor" else {}
    host = kind != "cuda"
    value = (
        (1 << 62) + (1 << 38) + 1
        if case == "int64_large"
        else (1 << 63) + (1 << 39) + 1
        if case == "uint64_large"
        else float("nan")
        if case == "nonfinite"
        else 1.00261
        if op == "add.Tensor"
        else 1.00196
    )
    shape = (
        ()
        if case == "scalar"
        else (0 if case == "empty" else 17 if case == "tail" else 32,)
    )
    with disabled():
        x = torch.full(
            shape, 0.0 if op == "add.Tensor" else 128.0, device=device, dtype=dtype
        )
        if case in ("rowgap", "strided"):
            x = torch.full(
                (4, 24),
                0.0 if op == "add.Tensor" else 128.0,
                device=device,
                dtype=dtype,
            )
            x = x[:, :8] if case == "rowgap" else x[:, ::3]
        scalar_dtype = (
            getattr(
                torch, "bool" if case == "bool_left" else case.removesuffix("_large")
            )
            if case in ("bool", "int16", "bool_left", "int64_large", "uint64_large")
            else dtype
            if case == "scalar"
            else torch.float64
            if host
            else dtype
        )
        scalar = torch.tensor(
            value, device="cpu" if host else device, dtype=scalar_dtype
        )
        value = scalar.item()
        other = value if kind == "python" else scalar
        target = (
            torch.empty(0, dtype=dtype, device=device)
            if case == "resize"
            else torch.empty_like(x)
        )

    def evaluate(
        other: torch.Tensor | float, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        args = (other, x) if case in ("left", "bool_left") else (x, other)
        if op == "rsub.Tensor":
            return fn(*args, **kwargs)
        return fn(*args, out=out, **kwargs)

    if case in ("bool", "bool_left") and op in ("sub.Tensor", "rsub.Tensor"):
        with disabled(), check.assertRaises(RuntimeError) as native_error:
            evaluate(other)
        with check.assertRaisesRegex(
            RuntimeError, re.escape(str(native_error.exception))
        ):
            evaluate(other, target)
        return
    with disabled():
        expected = evaluate(other)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        actual = evaluate(other, target)
        if op == "rsub.Tensor":
            target = actual
        else:
            check.assertIs(actual, target)
        torch.cuda.synchronize()
    kernels = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    if x.numel():
        check.assertTrue(
            any("Elementwise" in n or "RuntimeStrided" in n for n in kernels)
        )
    else:
        check.assertEqual(kernels, [])
    check.assertEqual(target, expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = evaluate(other, target)
    if op == "rsub.Tensor":
        target = captured
    with disabled():
        scalar.fill_(2.0)
        x.fill_(7.0)
        expected = evaluate(value if host else scalar)
    with profile(activities=[ProfilerActivity.CUDA]) as replay_prof:
        graph.replay()
        torch.cuda.synchronize()
    if x.numel():
        check.assertTrue(
            any(
                "Elementwise" in e.name or "RuntimeStrided" in e.name
                for e in replay_prof.events()
            )
        )
    check.assertEqual(target, expected, atol=0, rtol=0)
    with disabled():
        expected = evaluate(other)
    actual = evaluate(other, target)
    check.assertEqual(actual, expected, atol=0, rtol=0)


def _check_offset_rank(check: TestCase, device: str, op: str) -> None:
    shape = (2,) * 26
    x = torch.arange(14, device=device, dtype=torch.float32).as_strided(
        shape, (0, 1) * 13
    )
    # A gap between every pair of axes prevents TI from coalescing the writable output.
    strides = tuple(2 ** (26 - i) - 1 for i in range(26))
    out = (
        torch.empty(shape, device=device)
        if op in ("add.Tensor", "copy_")
        else torch.empty_strided(shape, strides, device=device)
    )
    rhs = torch.tensor(1.25)
    gen = torch.Generator(device=device)
    call = {
        "add.Tensor": lambda: torch.add(x, rhs, out=out),
        "copy_": lambda: out.copy_(x),
        "fill_.Scalar": lambda: out.fill_(1.25),
        "uniform_": lambda: out.uniform_(generator=gen),
        "normal_": lambda: out.normal_(generator=gen),
    }[op]
    gen.manual_seed(7)
    with (
        torch.backends.python_native.cutedsl.disabled(),
        check.assertRaises(RuntimeError) as native,
    ):
        call()
    offset = gen.get_offset()
    gen.manual_seed(7)
    with check.assertRaisesRegex(RuntimeError, re.escape(str(native.exception))):
        call()
    check.assertEqual(gen.get_offset(), offset)


def _check_cpu_power(
    check: TestCase,
    device: str,
    dtype: torch.dtype,
    strided: bool,
    exponent: float,
    power: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> None:
    with torch.backends.python_native.cutedsl.disabled():
        x = torch.tensor(
            [
                -float("inf"),
                -0.0,
                0.0,
                float("inf"),
                float("nan"),
                -2.0,
                2.0,
                torch.finfo(dtype).tiny / 2,
                1.017578125,
                1.1015625,
                1.0 + 2**-40,
                1.0 - 2**-40,
                0.5,
                -0.5,
                1.0,
                -1.0,
            ],
            device=device,
            dtype=dtype,
        )
        if strided:
            x = x.repeat_interleave(2)[::2]
        y = torch.tensor(exponent, dtype=torch.float64)
        expected = torch.pow(x, y)
    from torch.profiler import profile, ProfilerActivity

    actual = power(x, y)
    check.assertEqual(
        actual,
        expected,
        **({"atol": 0, "rtol": 0} if exponent in (0.5, -1, 2, 3, -2) else {}),
    )
    mask = (expected == 0) | expected.isinf()
    check.assertEqual(actual.signbit()[mask], expected.signbit()[mask])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = power(x, y)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    check.assertTrue(
        any(
            "Elementwise" in e.name or "RuntimeStrided" in e.name for e in prof.events()
        )
    )
    check.assertEqual(captured, actual, atol=0, rtol=0)
    check.assertEqual(captured.signbit()[mask], expected.signbit()[mask])


@instantiate_parametrized_tests
class TestPointwiseIndexing(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("name,allowed", (("add.Tensor", True), ("rsub.Tensor", False)))
    def test_output_dtype_policy_without_cuda(self, name: str, allowed: bool) -> None:
        from torch._native.ops.pointwise import overrides, table

        row = next(row for row in table.POINTWISE_DEF_TABLE if row.aten == name)
        inputs = [torch.ones(4, device="cpu")] * row.nin
        result = getattr(torch, name.partition(".")[0])(*inputs)
        out = torch.empty(result.shape, dtype=torch.float64, device="cpu")
        self.assertEqual(
            overrides._make_dtype_cond(row, "out")(inputs, result.dtype, out), allowed
        )

    @parametrize("extra_tiles,allowed", ((0, True), (1, False)))
    def test_row_first_grid_limit(self, extra_tiles: int, allowed: bool) -> None:
        from torch._native.cutedsl.config import TMA_STAGES, TMA_TILE
        from torch._native.ops.pointwise.layout import tma_layout

        shape = (TMA_TILE, TMA_TILE * (TMA_STAGES * 65535 + extra_tiles))
        layout = tma_layout(
            ((torch.float32, shape, (1, TMA_TILE)),), shape, torch.bool, (shape[1], 1)
        )
        self.assertEqual(layout is not None, allowed)
        if layout is not None:
            self.assertTrue(layout.rows_first)

    @parametrize(
        "shape,strides,expected",
        (
            ((2**31,), (1,), False),
            ((2**31 - 1,), (1,), True),
            ((2**31 - 2,), (1,), True),
            ((2,), (2**31 - 1,), False),
            ((2,), (2**31 - 2,), True),
            ((8, 8), (16, 1), True),
        ),
    )
    def test_index_width_checks_count_and_storage_span(
        self, shape: tuple[int, ...], strides: tuple[int, ...], expected: bool
    ) -> None:
        from torch._native.utils.tensor import can_use_32bit_indexing

        value = torch.empty_strided(shape, strides, device="meta")
        self.assertEqual(can_use_32bit_indexing(value), expected)

    @parametrize("operation", ("floor_divide", "pow.Tensor_Tensor"))
    def test_inplace_variant_mutates_its_input(self, operation: str) -> None:
        from torch._native.utils.operator import variant_aten_name

        value = torch.tensor([7, -7] if operation == "floor_divide" else [2, 3])
        other = torch.full_like(value, 2)
        expected = value // other if operation == "floor_divide" else value**other
        name = variant_aten_name(operation, "inplace")
        if name is None:
            self.fail(f"missing in-place variant for {operation}")
        packet, _, overload = name.partition(".")
        result = getattr(getattr(torch.ops.aten, packet), overload or "default")(
            value, other
        )
        self.assertIs(result, value)
        self.assertEqual(value, expected)

    @skipIfNoCuteDSL
    @parametrize("dtype", (torch.float64, torch.complex128))
    def test_transpose_word_span_uses_wide_indices(self, dtype: torch.dtype) -> None:
        from torch._native.ops.pointwise.transpose_copy import indexing_supported

        source = torch.empty((4096, 4096, 64), dtype=dtype, device="meta").transpose(
            0, 1
        )
        target = torch.empty(source.shape, dtype=dtype, device="meta")
        spec = (1, 4096, 1, 4096, 64, source.element_size())
        self.assertTrue(indexing_supported(source, target, spec))
        self.assertTrue(indexing_supported(source, None, spec))
        overflow = torch.empty((2**31,), dtype=dtype, device="meta")
        self.assertFalse(
            indexing_supported(
                overflow, None, (1, 2**31, 1, 1, 1, overflow.element_size())
            )
        )


class TestPointwiseKernel(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        super().setUp()
        enable_pointwise_test_device(self)
        if (
            torch.cuda.get_device_capability()
            not in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        ):
            self.skipTest("pointwise kernels require a supported architecture")

    def _run_kernel(
        self,
        fn: MathFn,
        compute: NumericType,
        inputs: Sequence[torch.Tensor],
        out_dtypes: tuple[torch.dtype, ...],
        *,
        consts: Sequence[Scalar] = (),
        key: tuple[Any, ...] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        from torch._native.ops.pointwise import kernel

        return kernel.run(
            fn,
            key or (self.id(),),
            len(inputs),
            len(out_dtypes),
            consts,
            compute,
            inputs,
            out_dtypes,
            **kwargs,
        )

    @onlyCUDA
    @skipIfNoCuteDSL
    @largeTensorTest("1GB")
    @parametrize("op", ("add.Tensor", "copy_", "fill_.Scalar", "uniform_", "normal_"))
    def test_native_offset_rank_error(self, device: str, op: str) -> None:
        from torch import _native

        enabled = _native.aot_enabled()
        try:
            _native.set_aot_enabled(False)
            _check_offset_rank(self, device, op)
        finally:
            _native.set_aot_enabled(enabled)

    @onlyCUDA
    @skipIfNoCuteDSL
    @largeTensorTest("20GB")
    @parametrize("strided", (False, True))
    @parametrize("variant", ("functional", "inplace", "out"))
    def test_large_chunks(self, device: str, strided: bool, variant: str) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops
        from torch._native.utils.tensor import can_use_32bit_indexing

        with torch.backends.python_native.cutedsl.disabled():
            if strided:
                source = torch.empty_strided((3, 7), (2**30 + 32, 2), device=device)
                source.copy_(torch.arange(21, device=device).reshape(3, 7))
                indices = slice(None)
            else:
                source = torch.full((2**31 + 16,), 1.25, device=device)
                indices = torch.tensor(
                    [0, 2**31 - 1, 2**31, source.numel() - 1], device=device
                )
                source[indices] = torch.tensor([2.0, 3.0, 4.0, 5.0], device=device)
            expected = -source[indices]
            target = (
                source
                if variant == "inplace"
                else torch.empty_like(source)
                if variant == "out"
                else None
            )
        self.assertFalse(can_use_32bit_indexing(source))
        (actual,) = self._run_kernel(
            ops.get_fn("_neg"),
            cutlass.Float32,
            [source],
            (source.dtype,),
            out=[target] if target is not None else None,
            load="direct",
        )
        if target is not None:
            self.assertIs(actual, target)
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual[indices], expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @largeTensorTest("12GB")
    @parametrize("transposed", (False, True))
    def test_chunk_indices_preserve_logical_order(
        self, device: str, transposed: bool
    ) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops
        from torch._native.utils.tensor import can_use_32bit_indexing

        with torch.backends.python_native.cutedsl.disabled():
            output = torch.empty_strided((3, 7), (2**30 + 32, 2), device=device)
            if transposed:
                output = output.t()
            expected = (
                torch.arange(output.numel(), device=device).reshape(output.shape) * 0.25
                + 1.5
            )
        self.assertFalse(can_use_32bit_indexing(output))
        (actual,) = self._run_kernel(
            ops.get_fn("_arange"),
            cutlass.Float32,
            [],
            (output.dtype,),
            consts=(cutlass.Float32(1.5), cutlass.Float32(0.25)),
            out=[output],
            with_index=True,
            load="direct",
        )
        self.assertIs(actual, output)
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize(
        "name,out_dtype",
        [
            (name, torch.float64)
            for name in (
                "isnan",
                "isinf",
                "rsub.Tensor",
                "add.Tensor",
                "bitwise_and.Tensor",
                "bitwise_or.Tensor",
                "bitwise_xor.Tensor",
                "logical_not",
            )
        ]
        + [("logical_not", torch.uint16), ("bitwise_and.Tensor", torch.int8)]
        + [
            ("logical_not", torch.int8),
            ("logaddexp", torch.float64),
            ("logaddexp2", torch.bfloat16),
            ("threshold", torch.bfloat16),
            ("threshold", torch.float16),
            ("threshold", torch.float32),
            ("threshold", torch.float64),
            ("bitwise_left_shift.Tensor", torch.int64),
            ("bitwise_right_shift.Tensor", torch.int8),
        ],
    )
    def test_output_dtype_admission_matches_native(
        self, device: str, name: str, out_dtype: torch.dtype
    ) -> None:
        from torch._native.ops.pointwise import overrides, table
        from torch._native.registry import _resolve_overload
        from torch._native.utils.operator import variant_aten_name

        row = next(row for row in table.POINTWISE_DEF_TABLE if row.aten == name)
        symbol = variant_aten_name(name, "out")
        op = _resolve_overload("aten", symbol) if symbol is not None else None
        if op is None:
            self.fail(f"missing out overload for {name}")
        dtype = torch.int32 if name.startswith("bitwise") else torch.float32
        inputs = [torch.full((4,), 1.0039063, device=device, dtype=dtype)] * row.nin
        if name.startswith("bitwise_") and "shift" in name:
            inputs[0] = torch.full_like(inputs[0], 255)
            inputs[1] = torch.full_like(inputs[1], 257)
        elif name == "logical_not":
            inputs[0] = torch.tensor([0.0, 0.5, 1.0, -1.0], device=device)
        kwargs = dict(zip(row.scalars, overrides._scalars(row, tuple(inputs), {})))
        if name == "threshold":
            inputs[0] = torch.tensor(
                [0.5, 0.9999, 1.0, 2.0],
                device=device,
                dtype=torch.float16 if out_dtype is torch.float32 else torch.float32,
            )
            kwargs = {"threshold": 0.9999, "value": 0.5001}
        with torch.backends.python_native.cutedsl.disabled():
            result = getattr(torch, name.partition(".")[0])(*inputs, **kwargs)
            storage = torch.int16 if out_dtype is torch.uint16 else out_dtype
            wide = torch.full(result.shape, 7, dtype=storage, device=device).view(
                out_dtype
            )
            before = wide.clone()
            try:
                reference = op(*inputs, out=torch.empty_like(wide), **kwargs)
                allowed = True
            except RuntimeError:
                allowed = False
        policy = overrides._make_dtype_cond(row, "out")
        self.assertEqual(policy(inputs, result.dtype, wide), allowed)
        self.assertTrue(policy(inputs, result.dtype, torch.empty_like(result)))
        supported = (
            torch.cuda.get_device_capability(device)
            in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        )
        self.assertEqual(
            overrides._make_cond(row, "out")(*inputs, out=wide, **kwargs),
            allowed and supported,
        )
        self.assertEqual(wide.view(torch.uint8), before.view(torch.uint8))
        if allowed:
            actual = overrides._make_impl(row, "out")(*inputs, out=wide, **kwargs)
            self.assertEqual(actual, reference, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.float32, torch.bfloat16)
    @parametrize(
        "name,scalar_index",
        (("sub.Tensor", 0), ("sub.Tensor", 1), ("addcmul", 2), ("lerp.Tensor", 2)),
    )
    def test_aot_host_scalar_positions(
        self, device: str, dtype: torch.dtype, name: str, scalar_index: int
    ) -> None:
        if (
            torch.cuda.get_device_capability(device)
            not in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        ):
            self.skipTest("pointwise kernels require a supported architecture")
        import cutlass

        from torch._native.cutedsl import launch
        from torch._native.ops.pointwise import aot_kernels, table

        row = next(row for row in table.POINTWISE_DEF_TABLE if row.aten == name)
        exported = aot_kernels.build(
            dict(
                op=name,
                dtype=str(dtype).removeprefix("torch."),
                layout="scalar",
                scalar=scalar_index,
                host=True,
                vec_bits=128,
                work_per_thread=1,
            )
        )
        with torch.backends.python_native.cutedsl.disabled():
            tensors = [
                (torch.arange(128, device=device) / 16 + k + 1).to(dtype)
                for k in range(3)
            ]
            inputs = tensors[: row.nin]
            inputs[scalar_index] = torch.tensor(1.0039063, dtype=torch.float64)
            kwargs = dict(zip(row.scalars, (0.375,)))
            expected = getattr(torch, name.partition(".")[0])(*inputs, **kwargs)
            out = torch.full_like(tensors[0], -3)
        compiled = launch.compile_kernel(exported["fn"], *exported["fake_args"])
        vector = 128 // (dtype.itemsize * 8)
        compiled(
            *[tensor.reshape(-1, vector) for tensor in (*tensors, out)],
            cutlass.Float32(0.375),
            cutlass.Int64(inputs[scalar_index].view(torch.int64).item()),
            cutlass.Int32(0),
            launch.stream(),
        )
        self.assertEqual(out, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("destination", ("cow", "conj", "neg", "real_to_conj"))
    def test_copy_preserves_backing_storage(
        self, device: str, destination: str
    ) -> None:
        from torch._native.ops.pointwise.overrides import _copy_cond, _copy_impl
        from torch.profiler import profile, ProfilerActivity

        with torch.backends.python_native.cutedsl.disabled():
            src = torch.arange(120, device=device).to(torch.complex64) * (1 + 2j)
            src = src.reshape(2, 3, 4, 5).permute(1, 0, 3, 2)
            if destination != "cow":
                src = torch.randn(64, 64, dtype=torch.complex64, device=device).t()
            if destination == "real_to_conj":
                src = src.real
            base = torch.full(src.shape, 7, dtype=torch.complex64, device=device)
            expected_base = base.clone()
            view = {
                "cow": torch.Tensor._lazy_clone,
                "conj": torch.Tensor.conj,
                "real_to_conj": torch.Tensor.conj,
                "neg": torch._neg_view,
            }[destination]
            out, expected = view(base), view(expected_base)
            expected.copy_(src)
        self.assertEqual(torch._C._is_cow_tensor(out), destination == "cow")
        self.assertTrue(_copy_cond(out, src))
        self.assertEqual(torch._C._is_cow_tensor(out), destination == "cow")
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            self.assertIs(_copy_impl(out, src), out)
            torch.cuda.synchronize()
        self.assertEqual(out, expected, atol=0, rtol=0)
        self.assertEqual(base.view(torch.uint8), expected_base.view(torch.uint8))
        if destination != "cow":
            self.assertTrue(any("Elementwise" in e.name for e in prof.events()))

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize(
        "case",
        ("empty_complex", "zero_complex", "zero_shape", "zero_overlap"),
    )
    @dtypes(torch.float32, torch.bool)
    def test_copy_special_inputs(
        self, device: str, dtype: torch.dtype, case: str
    ) -> None:
        from torch._native.ops.pointwise import overrides

        with torch.backends.python_native.cutedsl.disabled():
            size = 0 if case == "empty_complex" else 4
            out = torch.full(
                (3 if case == "zero_shape" else size,), 7, device=device, dtype=dtype
            )
            if case == "zero_overlap":
                out = torch.full((1,), 7, device=device, dtype=dtype).expand(4)
            dtype = torch.complex64 if "complex" in case else out.dtype
            src = (
                torch.empty(0, dtype=dtype, device=device)
                if not size
                else torch._efficientzerotensor((4,), dtype=dtype, device=device)
            )
        self.assertNotWarn(lambda: overrides._copy_impl(out, src))
        self.assertEqual(out, torch.zeros_like(out), atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("case", ("immutable", "neg_bool", "neg_uint16", "neg_conj_real"))
    def test_copy_declines_native_errors(self, device: str, case: str) -> None:
        from torch._native.ops.pointwise.overrides import _copy_cond

        if case == "immutable":
            out = src = torch._efficientzerotensor((4,), device=device)
        else:
            src = torch._neg_view(torch.ones(4, device=device))
            dtype = {
                "neg_bool": torch.bool,
                "neg_uint16": torch.uint16,
                "neg_conj_real": torch.complex64,
            }[case]
            out = torch.empty(4, dtype=dtype, device=device)
            if case == "neg_conj_real":
                out = out.conj()
        with (
            torch.backends.python_native.cutedsl.disabled(),
            self.assertRaises(RuntimeError) as native,
        ):
            out.copy_(src)
        self.assertFalse(_copy_cond(out, src))
        with self.assertRaisesRegex(RuntimeError, re.escape(str(native.exception))):
            out.copy_(src)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("name", ("add", "arange", "linspace"))
    @parametrize("size", (None, 0, 2))
    def test_resize_matches_native(
        self, device: str, name: str, size: int | None
    ) -> None:
        x = torch.arange(12, device=device).reshape(4, 3).t().float()
        expected = torch.empty(size or 0, device=device)
        actual = torch.empty_like(expected)
        args = (x, x) if name == "add" else (0, 12) if name == "arange" else (0, 11, 12)
        with (
            torch.backends.python_native.cutedsl.disabled(),
            warnings.catch_warnings(record=True) as native,
        ):
            warnings.simplefilter("always")
            expected = getattr(torch, name)(
                *args,
                **(
                    {"out": expected}
                    if size is not None
                    else {"device": device}
                    if name != "add"
                    else {}
                ),
            )
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            actual = getattr(torch, name)(
                *args,
                **(
                    {"out": actual}
                    if size is not None
                    else {"device": device}
                    if name != "add"
                    else {}
                ),
            )
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(actual.stride(), expected.stride())
        actual_messages = [
            str(w.message).split(" (Triggered internally at", 1)[0]
            for w in emitted
            if str(w.message).startswith(("An output", "The number of elements"))
        ]
        native_messages = [
            str(w.message).split(" (Triggered internally at", 1)[0]
            for w in native
            if str(w.message).startswith(("An output", "The number of elements"))
        ]
        self.assertEqual(actual_messages, native_messages)
        prefix = ("An output", "The number of elements")
        self.assertEqual(
            [w.filename for w in emitted if str(w.message).startswith(prefix)],
            [w.filename for w in native if str(w.message).startswith(prefix)],
        )

    @onlyCUDA
    @skipIfNoCuteDSL
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=False)
    def test_bincount_graph_break_routes(self, device: str) -> None:
        def fn(x: torch.Tensor) -> torch.Tensor:
            counts = torch.bincount(x + 1, minlength=10)
            return counts + 1

        x = torch.arange(16, device=device) % 8
        with torch.backends.python_native.cutedsl.disabled():
            expected = fn(x)
            baseline = torch._dynamo.explain(fn)(x)
        observed = torch._dynamo.explain(fn)(x)
        self.assertEqual(observed.graph_break_count, baseline.graph_break_count)
        self.assertEqual(observed.graph_break_count, 1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), expected)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("case", ("arange_zero_step", "linspace_fraction"))
    def test_factory_admission_preserves_cow_output(
        self, device: str, case: str
    ) -> None:
        from torch._native.ops.pointwise.overrides import (
            _arange_out_cond,
            _linspace_out_cond,
        )

        base = torch.full((4,), 7, dtype=torch.int32, device=device)
        out = base._lazy_clone()
        self.assertTrue(torch._C._is_cow_tensor(out))
        value = 2147483647.5
        supported = (
            torch.cuda.get_device_capability(device)
            in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        )
        admitted = (
            _arange_out_cond(0, 4, 0, out=out)
            if case == "arange_zero_step"
            else _linspace_out_cond(value, value, 4, out=out)
        )
        self.assertEqual(admitted, case == "linspace_fraction" and supported)
        self.assertTrue(torch._C._is_cow_tensor(out))
        self.assertEqual(out, base)
        if case == "linspace_fraction":
            with torch.backends.python_native.cutedsl.disabled():
                expected = torch.linspace(
                    value, value, 4, device=device, dtype=out.dtype
                )
            self.assertIs(torch.linspace(value, value, 4, out=out), out)
            self.assertEqual(out, expected)
            self.assertEqual(base, torch.full_like(base, 7))

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize(
        "operation,dtype,mode,cpu_rhs",
        [
            ("logaddexp", torch.float32, None, False),
            ("bitwise_left_shift.Tensor", torch.int32, None, True),
        ]
        + [
            ("div.Tensor_mode", dtype, mode, cpu_rhs)
            for dtype in (torch.float32, torch.int32)
            for mode in ("floor", "trunc")
            for cpu_rhs in (False, True)
        ],
    )
    def test_mixed_dtype_adapter(
        self,
        device: str,
        operation: str,
        dtype: torch.dtype,
        mode: str | None,
        cpu_rhs: bool,
    ) -> None:
        from torch._native.ops.pointwise import overrides, table

        if (
            torch.cuda.get_device_capability(device)
            not in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        ):
            self.skipTest("pointwise overrides require a supported architecture")
        row = next(r for r in table.POINTWISE_DEF_TABLE if r.aten == operation)
        kwargs = {} if mode is None else {"rounding_mode": mode}
        with torch.backends.python_native.cutedsl.disabled():
            x = torch.full(
                (32,),
                -7 if mode is not None else 1,
                device=device,
                dtype=dtype,
            )
            y = torch.full(
                () if cpu_rhs else (32,),
                3 if cpu_rhs or mode else 0,
                device="cpu" if cpu_rhs else device,
                dtype=torch.int64 if dtype is torch.int32 else torch.float64,
            )
            expected = getattr(torch.ops.aten, operation.partition(".")[0])(
                x, y, **kwargs
            )
        self.assertTrue(overrides._make_cond(row, "functional")(x, y, **kwargs))
        actual = overrides._make_impl(row, "functional")(x, y, **kwargs)
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("case", ("float64_inputs", "integer_output", "cuda_scalar_input"))
    def test_adapter_matches_native_narrowing(self, device: str, case: str) -> None:
        from torch._native.ops.pointwise import overrides, table

        row = next(r for r in table.POINTWISE_DEF_TABLE if r.aten == "add.Tensor")
        with torch.backends.python_native.cutedsl.disabled():
            dtype = torch.int32 if case == "integer_output" else torch.float64
            value = (
                2**24 + 2**16 + 1 if case == "integer_output" else 1 + 2**-11 + 2**-40
            )
            x = torch.full((32,), value, device=device, dtype=dtype)
            y = torch.zeros_like(x)
            out = torch.empty_like(
                x, dtype=torch.bfloat16 if case == "integer_output" else torch.float16
            )
            if case == "cuda_scalar_input":
                x = torch.zeros(32, device=device, dtype=torch.float16)
                y = torch.tensor(value, device=device, dtype=torch.float64)
                out = None
        variant = "functional" if out is None else "out"
        kwargs = {} if out is None else {"out": out}
        with torch.backends.python_native.cutedsl.disabled():
            expected = torch.add(x, y)
            if out is not None:
                expected = expected.to(out.dtype)
        self.assertTrue(overrides._make_cond(row, variant)(x, y, **kwargs))
        actual = overrides._make_impl(row, variant)(x, y, **kwargs)
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("api", ("copy_", "_to_copy"))
    @parametrize(
        "source_dtype,target_dtype,values",
        [
            (
                torch.float64,
                dtype,
                tuple(
                    sign * (midpoint + delta)
                    for midpoint, epsilon in (
                        (1 + 2.0**-precision, 2.0**-40),
                        (2.0**-subnormal, 2.0 ** (-subnormal - 36)),
                    )
                    for sign in (-1, 1)
                    for delta in (-epsilon, 0, epsilon)
                ),
            )
            for dtype, precision, subnormal in (
                (torch.float16, 11, 25),
                (torch.bfloat16, 8, 134),
            )
        ]
        + [
            (
                torch.float64,
                torch.float32,
                tuple(
                    sign * (1 + 2**-24 + delta)
                    for sign in (-1, 1)
                    for delta in (-(2**-50), 0, 2**-50)
                ),
            )
        ]
        + [
            (dtype, torch.bfloat16, (2**24 + 2**16 + 1,))
            for dtype in (torch.int32, torch.int64, torch.uint32, torch.uint64)
        ]
        + [
            (torch.complex64, dtype, (1 + 2j, -3 + 4j, 0j))
            for dtype in (torch.float32, torch.float64, torch.bool)
        ]
        + [
            (dtype, torch.uint16, (-1.0, 0.0, 7.5, 65504.0, 65536.0))
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ]
        + [
            subtest(
                (torch.uint8, torch.uint8, None),
                name="int32_limit",
                decorators=[largeTensorTest("6GB")],
            )
        ],
    )
    def test_conversion_matches_aten_rounding(
        self,
        device: str,
        api: str,
        source_dtype: torch.dtype,
        target_dtype: torch.dtype,
        values: tuple[float | int | complex, ...] | None,
    ) -> None:
        from torch._native.ops.pointwise import overrides

        with torch.backends.python_native.cutedsl.disabled():
            if values is None:
                source = torch.ones(2**31 + 1, device=device, dtype=source_dtype)
                indices = torch.tensor(
                    [0, source.numel() // 2, source.numel() - 1], device=device
                )
                source[indices] = torch.tensor(
                    [2, 3, 5], device=device, dtype=source_dtype
                )
            else:
                source = torch.tensor(values, device=device, dtype=source_dtype).repeat(
                    32
                )
            expected = source.to(target_dtype)
        warning = (
            self.assertWarnsOnceRegex(UserWarning, "Casting complex values to real")
            if source_dtype.is_complex and target_dtype is not torch.bool
            else nullcontext()
        )
        with warning, DeterministicGuard(True):
            actual = (
                overrides._to_copy_impl(source, dtype=target_dtype)
                if api == "_to_copy"
                else overrides._copy_impl(
                    torch.empty_like(source, dtype=target_dtype), source
                )
            )
        with torch.backends.python_native.cutedsl.disabled():
            for got, want in zip(
                actual.view(torch.uint8).split(2**24),
                expected.view(torch.uint8).split(2**24),
                strict=True,
            ):
                self.assertEqual(got, want)

    @onlyCUDA
    @skipIfNoCuteDSL
    def test_default_cast_rounds_through_common_dtype(self, device: str) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops

        with torch.backends.python_native.cutedsl.disabled():
            x = torch.full((16,), 2049, dtype=torch.int32, device=device)
            y = torch.ones(16, dtype=torch.float16, device=device)
            expected = x + y
            (actual,) = self._run_kernel(
                ops.get_fn("_add"),
                cutlass.Float32,
                [x, y],
                (torch.float16,),
                consts=(cutlass.Float32(1),),
                load="direct",
            )
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize(
        "name,dtype",
        (
            ("_bitwise_right_shift", torch.uint8),
            ("_fmod_int", torch.uint8),
            ("_remainder_int", torch.uint8),
            ("_floor_divide_int", torch.int32),
            ("_floor_divide_int", torch.int64),
        ),
    )
    def test_integer_functor_boundaries(
        self, device: str, name: str, dtype: torch.dtype
    ) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import ops

        with torch.backends.python_native.cutedsl.disabled():
            if name == "_bitwise_right_shift":
                values, divisors = (200, 128), (8, 9)
                reference = torch.bitwise_right_shift
            elif name == "_floor_divide_int":
                values, divisors = (1, -1), (0, 0)
                reference = torch.floor_divide
            else:
                values, divisors = (200, 200), (7, 0 if name == "_remainder_int" else 3)
                reference = torch.fmod if name == "_fmod_int" else torch.remainder
            inputs = [
                torch.tensor(v, device=device, dtype=dtype) for v in (values, divisors)
            ]
            expected = reference(*inputs)
            (actual,) = self._run_kernel(
                ops.get_fn(name),
                torch2cute[dtype],
                inputs,
                (dtype,),
                load="direct",
            )
            self.assertEqual(actual, expected)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("layout", ("dense", "rowgap", "strided"))
    def test_callable_without_name(self, device: str, layout: str) -> None:
        from functools import partial

        import cutlass

        from torch._native.ops.pointwise import ops

        with torch.backends.python_native.cutedsl.disabled():
            base = torch.arange(128, device=device, dtype=torch.float32).reshape(8, 16)
            x = base[:, ::2] if layout == "strided" else base[:, :8]
            if layout == "dense":
                x = x.contiguous()
            fn = partial(ops.get_fn("_mul"), y=2.0)
            (actual,) = self._run_kernel(
                fn,
                cutlass.Float32,
                [x],
                (x.dtype,),
                load="direct",
            )
            self.assertEqual(actual, x * 2)

    @onlyCUDA
    @skipIfNoCuteDSL
    def test_supplied_output_index_span(self, device: str) -> None:
        import cutlass

        from torch._native.ops.pointwise import kernel, ops
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            source = torch.empty(5, device=device)
            outputs = (
                torch.empty_like(source),
                torch.empty_strided((5,), (2**30,), device=device, dtype=torch.int32),
            )
        with self.assertRaisesRegex(ValueError, "32-bit counts and element offsets"):
            kernel._build_plan(
                ops.get_fn("_frexp"),
                "output_index_span",
                1,
                2,
                (),
                cutlass.Float32,
                [source],
                (torch.float32, torch.int32),
                None,
                None,
                None,
                load=None,
                out_refs=outputs,
            )

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("block,work_per_thread", ((256, 1), (320, 1), (256, 3)))
    def test_tuned_launch_index_boundary(
        self, device: str, block: int, work_per_thread: int
    ) -> None:
        import cutlass
        import cutlass.cute as cute

        from torch._native.cutedsl import launch
        from torch._native.ops.pointwise.kernel import _block_base

        count = 2**31 - 2
        tile = block * work_per_thread
        bid = (count - 1) // tile

        @cute.kernel
        def indices(out: Any, bid: Any) -> None:
            tid, _, _ = cute.arch.thread_idx()
            base = _block_base(bid, tid, cutlass.const_expr(tile))
            for p in cutlass.range_constexpr(work_per_thread):
                i = base + p * block
                out[tid + p * block] = cutlass.Int64(i)

        @cute.jit
        def run(out: Any, bid: Any, stream: Any) -> None:
            indices(out, bid).launch(grid=(1, 1, 1), block=(block, 1, 1), stream=stream)

        actual = torch.empty(tile, device=device, dtype=torch.int64)
        fake = launch.fake_compact(cutlass.Int64, (tile,), align=16)
        fn = launch.compile_kernel(run, fake, cutlass.Int32(1), launch.stream())
        fn(actual, cutlass.Int32(bid), launch.stream())
        with torch.backends.python_native.cutedsl.disabled():
            expected = torch.arange(
                bid * tile, (bid + 1) * tile, device=device, dtype=torch.int64
            )
        self.assertEqual(actual, expected)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("strided", (False, True))
    @parametrize("precision", ("storage", "compute", "float64", "compute_to_float64"))
    def test_signature_selected_casts(
        self, device: str, strided: bool, precision: str
    ) -> None:
        import cutlass.cute as cute

        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise.signature import specialize

        @cute.jit
        def narrow(x: Annotated[Any, "storage"]) -> Annotated[Any, "storage"]:
            return (x + x.__class__(0.0003)) - x

        @cute.jit
        def opmath(x: Annotated[Any, "compute"]) -> Annotated[Any, "compute"]:
            return (x + x.__class__(0.0003)) - x

        @cute.jit
        def wide(x: Annotated[Any, torch.float64]) -> Annotated[Any, torch.float64]:
            return (x + x.__class__(0.0003)) - x

        @cute.jit
        def opmath_wide(x: Annotated[Any, "compute"]) -> Annotated[Any, torch.float64]:
            return (x + x.__class__(0.0003)) - x

        fn = {
            "storage": narrow,
            "compute": opmath,
            "float64": wide,
            "compute_to_float64": opmath_wide,
        }[precision]
        sig = specialize(fn, torch.float16, torch.float16)
        with torch.backends.python_native.cutedsl.disabled():
            x = torch.ones(64, device=device, dtype=torch.float16)
            x = x[::2] if strided else x
            dtype = {
                "storage": torch.float16,
                "compute": torch.float32,
                "float64": torch.float64,
                "compute_to_float64": torch.float32,
            }[precision]
            result = torch.float64 if "float64" in precision else torch.float16
            work = x.to(dtype)
            expected = ((work + 0.0003) - work).to(result).to(torch.float32)
        (actual,) = self._run_kernel(
            fn,
            torch2cute[sig.compute],
            [x],
            (torch.float32,),
            input_casts=(sig.input_dtype(0, False),),
            result_dtypes=sig.results,
        )
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("host_scalar", (False, True))
    def test_indexed_tensor_preserves_fraction(
        self, device: str, host_scalar: bool
    ) -> None:
        import cutlass.cute as cute
        from cutlass import Float32

        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise.signature import specialize

        @cute.jit
        def indexed(
            i: Annotated[Any, torch.int64],
            scale: Annotated[Any, "compute"],
            x: Annotated[Any, "storage"],
        ) -> Annotated[Any, "compute"]:
            return Float32(x) + scale * Float32(i)

        sig = specialize(indexed, torch.float16, torch.float32, with_index=True)
        with torch.backends.python_native.cutedsl.disabled():
            x = torch.full((3, 2), 1.5, device=device, dtype=torch.float16).t()
            scale = torch.tensor(
                0.5, device="cpu" if host_scalar else device, dtype=torch.float32
            )
            expected = x.float() + 0.5 * torch.arange(6, device=device).reshape(2, 3)
        (actual,) = self._run_kernel(
            indexed,
            torch2cute[sig.compute],
            [scale, x],
            (torch.float32,),
            with_index=True,
            input_casts=(sig.input_dtype(0, host_scalar), sig.input_dtype(1, False)),
            result_dtypes=sig.results,
        )
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize(
        "shape,strides",
        [
            ((3, 257), (517, 2)),
            subtest(
                ((2, 3, 3), (2**31, 4, 3)),
                name="split",
                decorators=[largeTensorTest("9GB")],
            ),
        ],
    )
    def test_indexed_factory_writes_strided_output(
        self, device: str, shape: tuple[int, ...], strides: tuple[int, ...]
    ) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops

        with torch.backends.python_native.cutedsl.disabled():
            out = torch.empty_strided(shape, strides, device=device)
            expected = torch.arange(out.numel(), device=device).reshape(out.shape)
            expected = expected * 0.25 + 1.5
            (actual,) = self._run_kernel(
                ops.get_fn("_arange"),
                cutlass.Float32,
                [],
                (torch.float32,),
                consts=(cutlass.Float32(1.5), cutlass.Float32(0.25)),
                out=[out],
                with_index=True,
                work_per_thread=3,
            )
        self.assertIs(actual, out)
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("strided", (False, True))
    def test_signature_mixed_returns(self, device: str, strided: bool) -> None:
        import cutlass
        import cutlass.cute as cute

        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise.signature import specialize

        @cute.jit
        def split(
            x: Annotated[Any, "storage"],
        ) -> tuple[Annotated[Any, torch.bool], Annotated[Any, torch.int32]]:
            return x > x.__class__(0), cutlass.Int32(x)

        sig = specialize(split, torch.float16, torch.float16, 2)
        with torch.backends.python_native.cutedsl.disabled():
            x = torch.arange(-32, 32, device=device, dtype=torch.float16)
            if strided:
                x = x.reshape(8, 8)[:, ::2]
                outputs = (
                    torch.empty_strided(
                        x.shape, (13, 2), device=device, dtype=torch.bool
                    ),
                    torch.empty_strided(
                        x.shape, (1, 11), device=device, dtype=torch.int32
                    ),
                )
            else:
                outputs = tuple(
                    torch.empty(x.shape, device=device, dtype=d) for d in sig.results
                )
            expected = (x > 0, x.to(torch.int32))
        actual = self._run_kernel(
            split,
            torch2cute[sig.compute],
            [x],
            sig.results,
            out=outputs,
            input_casts=(sig.input_dtype(0, False),),
            result_dtypes=sig.results,
        )
        self.assertIs(actual[0], outputs[0])
        self.assertIs(actual[1], outputs[1])
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("strided", (False, True))
    def test_signbit_all_storage_patterns(
        self, device: str, dtype: torch.dtype, strided: bool
    ) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import ops, overrides, table

        with torch.backends.python_native.cutedsl.disabled():
            bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
            values = (
                bits.repeat_interleave(2).view(dtype)[::2]
                if strided
                else bits.view(dtype)
            )
            expected = torch.signbit(values)
        row = next(row for row in table.POINTWISE_DEF_TABLE if row.aten == "signbit")
        sig = overrides._signature(row, [values])
        (actual,) = self._run_kernel(
            ops.get_fn("_signbit"),
            torch2cute[sig.compute],
            [values],
            (torch.bool,),
            input_casts=(dtype,),
            result_dtypes=sig.results,
        )
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("strided", (False, True))
    @parametrize(
        "dtype,exponent",
        [(torch.bfloat16, None)]
        + [
            (dtype, exponent)
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            for exponent in (0.5, -0.5, -1.0, 2.0, 3.0, -2.0, 1.25)
        ],
    )
    def test_power_matches_native(
        self, device: str, strided: bool, dtype: torch.dtype, exponent: float | None
    ) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops, overrides, table

        if exponent is not None:
            row = next(
                r for r in table.POINTWISE_DEF_TABLE if r.aten == "pow.Tensor_Tensor"
            )
            _check_cpu_power(
                self,
                device,
                dtype,
                strided,
                exponent,
                overrides._make_impl(row, "functional"),
            )
            return
        with torch.backends.python_native.cutedsl.disabled():
            x = torch.tensor(
                [4.5917748078995606e-40, 7.346839692639297e-40, 1.0101904577379033e-39],
                device=device,
                dtype=torch.bfloat16,
            )
            y = torch.tensor(
                [-0.6015625, 2.1696090698242188e-05, 0.28515625],
                device=device,
                dtype=x.dtype,
            )
            x, y = [v.repeat(2) for v in (x, y)]
            if strided:
                x, y = [v.repeat_interleave(2)[::2] for v in (x, y)]
            expected = torch.pow(x, y)
        (actual,) = self._run_kernel(
            ops.get_fn("_pow"),
            cutlass.Float32,
            [x, y],
            (x.dtype,),
            input_casts=(x.dtype, y.dtype),
            load="direct",
            preset="pow",
        )
        with torch.backends.python_native.cutedsl.disabled():
            delta = (
                actual.view(torch.int16).to(torch.int32)
                - expected.view(torch.int16).to(torch.int32)
            ).abs()
            # FP32 exp2/log2 and native powf may round to adjacent BF16 values.
            self.assertLessEqual(delta.max().item(), 1)

    @onlyCUDA
    @skipIfNoCuteDSL
    def test_low_level_launcher_rejects_another_current_device(
        self, device: str
    ) -> None:
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA devices")
        with torch.cuda.device(0):
            x = torch.ones(4096, device="cuda:1")
            with self.assertRaisesRegex(
                AssertionError, "input on cuda:1, but cuda:0 is current"
            ):
                from cutlass import Float32

                from torch._native.ops.pointwise import ops

                self._run_kernel(
                    ops.get_fn("_identity"),
                    Float32,
                    [x],
                    (x.dtype,),
                )

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize(
        "storage,compute,vec_bits",
        (
            (torch.float64, torch.float32, 128),
            (torch.float16, torch.float64, 64),
            (torch.float16, torch.float64, 256),
        ),
    )
    def test_storage_and_compute_widths(
        self, device: str, storage: torch.dtype, compute: torch.dtype, vec_bits: int
    ) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import ops

        value = torch.arange(64, device=device, dtype=storage)
        with torch.backends.python_native.cutedsl.disabled():
            expected = value.to(compute)
        (actual,) = self._run_kernel(
            ops.get_fn("_identity"),
            torch2cute[compute],
            (value,),
            (compute,),
            load="direct",
            vec_bits=vec_bits,
        )
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("change", ("function", "output", "storage", "compute"))
    def test_fixed_key_preserves_specialization(self, device: str, change: str) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import ops

        for second in (False, True, False):
            wide = change in ("storage", "compute")
            storage = torch.float64 if wide else torch.float32
            compute = torch.float64 if wide else torch.float32
            dtype = compute
            name = "_neg" if change == "function" and second else "_identity"
            if change == "output" and second:
                dtype = torch.float64
            elif change == "storage" and not second:
                storage = torch.float32
            elif change == "compute" and not second:
                compute = torch.float32
            with torch.backends.python_native.cutedsl.disabled():
                x = torch.full((64,), 1.00000001, device=device, dtype=storage)
                expected = x.to(compute)
                if name == "_neg":
                    expected = -expected
                expected = expected.to(dtype)
            (actual,) = self._run_kernel(
                ops.get_fn(name),
                torch2cute[compute],
                [x],
                (dtype,),
                key=("specialization", change),
                load="direct",
            )
            self.assertEqual(actual.dtype, dtype)
            self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("work_per_thread", (1, 4))
    def test_rowgap_inputs_preserve_output_layout(
        self, device: str, work_per_thread: int
    ) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import kernel, ops

        count = None
        with torch.backends.python_native.cutedsl.disabled():
            for rows, cols, pitch in (
                (8, 8, 16),
                (12, 16, 20),
                (4, 12, 24),
                (5, 8, 9),
                (8, 8, 16),
            ):
                x = torch.arange(
                    rows * pitch, device=device, dtype=torch.float32
                ).reshape(rows, pitch)[:, :cols]
                expected = -x
                for transposed in (False, True, False):
                    out = torch.empty(
                        (cols, rows) if transposed else (rows, cols), device=device
                    )
                    if transposed:
                        out = out.t()
                    strides = out.stride()
                    (actual,) = self._run_kernel(
                        ops.get_fn("_neg"),
                        torch2cute[x.dtype],
                        [x],
                        (x.dtype,),
                        out=[out],
                        work_per_thread=work_per_thread,
                        load="direct",
                    )
                    self.assertIs(actual, out)
                    self.assertEqual(out.stride(), strides)
                    self.assertEqual(actual, expected, atol=0, rtol=0)
                if count is None:
                    count = len(kernel._KERNELS)
                self.assertEqual(len(kernel._KERNELS), count)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("kind", ("device", "host"))
    @parametrize("name", ("add.Tensor", "div.Tensor", "div.Tensor_mode"))
    def test_scalar_vector_rounding_and_provenance(
        self, device: str, kind: str, name: str
    ) -> None:
        from torch._native.ops.pointwise import overrides, table

        add = name == "add.Tensor"
        x = torch.full(
            (32,),
            -10000.0 if add else 5.0,
            device=device,
            dtype=torch.float16 if add else torch.float32,
        )
        value = 10000.25 if add else 3.0
        y = torch.tensor(value, device=device) if kind == "device" else value
        with torch.backends.python_native.cutedsl.disabled():
            expected = x + y if add else x / y
        scalar = (
            y if isinstance(y, torch.Tensor) else torch._C._wrapped_scalar_tensor(y)
        )
        row = next(row for row in table.POINTWISE_DEF_TABLE if row.aten == name)
        actual = overrides._make_impl(row, "functional")(x, scalar)
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.float16, torch.float32, torch.float64)
    @parametrize("name", ("sin", "add", "pow"))
    def test_dense_presets_reuse_changing_shapes(
        self, device: str, dtype: torch.dtype, name: str
    ) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import kernel, ops

        ct = torch2cute[torch.float64 if dtype is torch.float64 else torch.float32]
        with torch.backends.python_native.cutedsl.disabled():
            before = len(kernel._KERNELS)
            for size in (64, 256, 8 * 1024**2, 4 * 1024**2, 1024, 0, 64):
                x = torch.randn(size, device=device, dtype=dtype)
                inputs = [x, x] if name in ("add", "pow") else [x]
                expected = getattr(torch, name)(*inputs)
                (actual,) = kernel.run(
                    ops.get_fn("_" + name),
                    ("changing_shape",),
                    len(inputs),
                    1,
                    (ct(1),) if name == "add" else (),
                    ct,
                    inputs,
                    (dtype,),
                    preset=name,
                )
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual, expected)
                limit = 1 if name == "sin" and dtype is not torch.float16 else 2
                self.assertLessEqual(len(kernel._KERNELS) - before, limit)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("cols", (1024, 1028, 4096))
    def test_rowgap_wide_preset_handles_vector_tails(
        self, device: str, cols: int
    ) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops

        with torch.backends.python_native.cutedsl.disabled():
            rows = 4096 if cols == 4096 else 2048
            x, y = [
                torch.randn(rows, cols + 16, device=device, dtype=torch.float16)[
                    :, :cols
                ]
                for _ in range(2)
            ]
            expected = x + y
            (actual,) = self._run_kernel(
                ops.get_fn("_add"),
                cutlass.Float32,
                [x, y],
                (x.dtype,),
                consts=(cutlass.Float32(1),),
                preset="add",
            )
            self.assertEqual(actual, expected)

    @onlyCUDA
    @skipIfNoCuteDSL
    def test_generic_kernel_reuses_collapsed_runtime_layouts(self, device: str) -> None:
        import cutlass

        from torch._native.ops.pointwise import kernel, ops

        def view(shape: tuple[int, ...], strides: tuple[int, ...]) -> torch.Tensor:
            span = sum((n - 1) * s for n, s in zip(shape, strides)) + 1
            return torch.randn(span + 2, device=device).as_strided(shape, strides, 1)

        cases = (
            ((7,), (2,), (1,), (1,), (4,)),
            ((5, 7), (19, 2), (1, 7), (0, 3), (1, 8)),
            ((2, 3, 5), (55, 17, 2), (2, 1, 5), (23, 0, 3), (49, 1, 7)),
            ((), (), (), (), ()),
            ((1,) * 30 + (3, 5), (0,) * 30 + (13, 2), (1,), (1,), (0,) * 30 + (17, 3)),
        ) + tuple(
            ((n,), (2,), (1,), (1,), (2,))
            for n in range(1, POINTWISE_HOST_CACHE_LIMIT + 1)
        )
        count = None
        with torch.backends.python_native.cutedsl.disabled():
            for shape, strides, rhs_shape, rhs_strides, out_strides in (
                *cases,
                cases[0],
            ):
                x, y, out = (
                    view(shape, strides),
                    view(rhs_shape, rhs_strides),
                    view(shape, out_strides),
                )
                expected = x + y
                (actual,) = self._run_kernel(
                    ops.get_fn("_add"),
                    cutlass.Float32,
                    [x, y],
                    (torch.float32,),
                    consts=(cutlass.Float32(1),),
                    out=[out],
                )
                self.assertIs(actual, out)
                self.assertEqual(actual, expected)
                if count is None:
                    count = len(kernel._KERNELS)
                self.assertEqual(len(kernel._KERNELS), count)
                self.assertLessEqual(len(kernel._PLAN), POINTWISE_HOST_CACHE_LIMIT)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("name", ("maximum", "minimum", "fmax", "fmin"))
    def test_extrema_preserve_signed_zeros(self, device: str, name: str) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import ops

        with torch.backends.python_native.cutedsl.disabled():
            a = torch.tensor(
                [-0.0, -0.0, 0.0, 0.0, float("nan"), 1.0, float("nan"), float("inf")],
                device=device,
                dtype=torch.float64,
            )
            b = torch.tensor(
                [-0.0, 0.0, -0.0, 0.0, 1.0, float("nan"), float("nan"), float("inf")],
                device=device,
                dtype=torch.float64,
            )
            expected = getattr(torch, name)(a, b)
        (actual,) = self._run_kernel(
            ops.get_fn(f"_{name}"),
            torch2cute[a.dtype],
            [a, b],
            (a.dtype,),
            load="direct",
        )
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected, atol=0, rtol=0)
            zeros = expected == 0
            self.assertEqual(
                torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
            )

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("dtype", (torch.int32, torch.int64))
    @parametrize("direction", ("left", "right"))
    @parametrize("layout", ("dense", "broadcast"))
    def test_shift_count_bounds(
        self, device: str, dtype: torch.dtype, direction: str, layout: str
    ) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import ops

        counts = [-1, 0, 31, 32, 33, 63, 64, 65]
        if dtype is torch.int64:
            counts += [2**32, 2**32 + 1, -(2**32), -(2**32) + 1]
        y = torch.tensor(counts, device=device, dtype=dtype)
        x = torch.tensor([1, -1], device=device, dtype=dtype).view(2, 1)
        if layout == "dense":
            x, y = x.expand(2, len(counts)).contiguous(), y.repeat(2, 1)
        else:
            y = y.view(1, -1)
        name = f"bitwise_{direction}_shift"
        with torch.backends.python_native.cutedsl.disabled():
            # Compare full-width shift counts against the CPU integer reference.
            expected = getattr(torch, name)(x.cpu(), y.cpu()).to(device)
        (actual,) = self._run_kernel(
            ops.get_fn(f"_{name}"),
            torch2cute[dtype],
            [x, y],
            (dtype,),
            load="direct",
        )
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("empty", (False, True))
    @parametrize(
        "case",
        (
            "input_count",
            "output_count",
            "dtype_count",
            "shape",
            "dtype",
            "device",
            "cpu_rank",
            "casts",
            "results",
            "load",
        ),
    )
    def test_engine_rejects_invalid_operands_outputs(
        self, device: str, empty: bool, case: str
    ) -> None:
        import cutlass

        from torch._native.ops.pointwise import kernel, ops

        n = 0 if empty else 8
        x = torch.empty(n, device=device, dtype=torch.float32)
        target = torch.empty_like(x)
        inputs, outputs = [x], [target]
        nin, out_dtypes = 1, (torch.float32,)
        kwargs = {}
        message = "outputs must match"
        if case == "input_count":
            nin, message = 2, "input count"
        elif case == "output_count":
            outputs, message = [], "output count"
        elif case == "dtype_count":
            out_dtypes, message = (torch.float32, torch.float32), "output dtype count"
        elif case == "shape":
            outputs = [target.view(1, n)]
        elif case == "dtype":
            outputs = [target.half()]
        elif case == "device":
            outputs = [torch.empty(n, dtype=torch.float32)]
        elif case == "cpu_rank":
            inputs, nin = [x, torch.empty(n, dtype=torch.float32)], 2
            message = "CPU scalars"
        elif case == "casts":
            kwargs, message = {"input_casts": ()}, "input cast count"
        elif case == "results":
            kwargs, message = {"result_dtypes": ()}, "result dtype count"
        elif case == "load":
            kwargs, message = {"load": "TMA"}, "load mode"
        with self.assertRaisesRegex(ValueError, message):
            kernel.run(
                ops.get_fn("_identity"),
                ("engine_contract",),
                nin,
                1,
                (),
                cutlass.Float32,
                inputs,
                out_dtypes,
                out=outputs,
                **kwargs,
            )

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize(
        "case", ("neg_input", "neg_output", "conj_input", "zero_input", "zero_output")
    )
    def test_engine_rejects_unlaunchable_views(self, device: str, case: str) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops

        x = torch.ones(8, device=device, dtype=torch.float32)
        target = torch.empty_like(x)
        message = "lazy neg/conj"
        if case == "neg_input":
            x = torch._neg_view(x)
        elif case == "neg_output":
            target = torch._neg_view(target)
        elif case == "conj_input":
            x = x.to(torch.complex64).conj()
        else:
            zero = torch._efficientzerotensor(x.shape, device=device, dtype=x.dtype)
            x, target = (zero, target) if case == "zero_input" else (x, zero)
            message = "real tensor storage"
        with self.assertRaisesRegex(ValueError, message):
            self._run_kernel(
                ops.get_fn("_identity"),
                cutlass.Float32,
                [x],
                (target.dtype,),
                out=[target],
            )

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.bfloat16, torch.float32)
    @parametrize("op", ("add.Tensor", "div.Tensor"))
    @parametrize("kind,case", SCALAR_CAPTURE_CASES)
    def test_scalar_capture_snapshot(
        self, device: str, dtype: torch.dtype, op: str, kind: str, case: str
    ) -> None:
        from torch import _native

        enabled = _native.aot_enabled()
        _native.set_aot_enabled(False)
        try:
            _check_scalar_capture(self, device, dtype, op, kind, case)
        finally:
            _native.set_aot_enabled(enabled)

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("zero_input", (False, True))
    def test_cpu_scalar_inputs_use_cuda_output(
        self, device: str, zero_input: bool
    ) -> None:
        import cutlass

        from torch._native.ops.pointwise import ops

        x = (
            torch._efficientzerotensor((), dtype=torch.float32)
            if zero_input
            else torch.tensor(2.0, dtype=torch.float32)
        )
        y = torch.tensor(3.0, dtype=torch.float32)
        target = torch.full((), 7.0, device=device, dtype=torch.float32)
        result = self._run_kernel(
            ops.get_fn("_mul"),
            cutlass.Float32,
            [x, y],
            (torch.float32,),
            out=[target],
        )[0]
        self.assertIs(result, target)
        self.assertEqual(result, x.item() * y.item())

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.float16, torch.bfloat16)
    def test_copysign_preserves_storage_bits(
        self, device: str, dtype: torch.dtype
    ) -> None:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import ops, overrides, table

        with torch.backends.python_native.cutedsl.disabled():
            bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
            x, y = bits.view(dtype), bits.roll(16384).view(dtype)
            expected = torch.copysign(x, y)
        row = next(
            row for row in table.POINTWISE_DEF_TABLE if row.aten == "copysign.Tensor"
        )
        sig = overrides._signature(row, [x, y])
        (actual,) = self._run_kernel(
            ops.get_fn("_copysign"),
            torch2cute[sig.compute],
            [x, y],
            (dtype,),
            input_casts=(dtype,) * 2,
            result_dtypes=sig.results,
        )
        self.assertEqual(actual.view(torch.int16), expected.view(torch.int16))


instantiate_device_type_tests(TestPointwiseKernel, globals(), only_for=("cuda",))

if __name__ == "__main__":
    run_tests()
