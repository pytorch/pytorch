# Owner(s): ["module: dsl-native-ops"]

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._native.cutedsl import config as _CFG
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    skipIfNoCuteDSL,
    TestCase,
)
from torch.testing._internal.cutedsl_utils import enable_pointwise_test_device


if TYPE_CHECKING:
    from collections.abc import Sequence


class TestPointwiseTma(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        super().setUp()
        enable_pointwise_test_device(self)
        if (
            torch.cuda.get_device_capability()
            not in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        ):
            self.skipTest("TMA requires a supported CUDA architecture")

    def _run(
        self,
        inputs: Sequence[torch.Tensor],
        *,
        fn: str = "_add",
        dtype: torch.dtype | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise import kernel, ops

        result = inputs[0].dtype if dtype is None else dtype
        compute = (
            torch.float32
            if result in (torch.bool, torch.float16, torch.bfloat16)
            else result
        )
        ct = torch2cute[compute]
        consts = (ct(1),) if fn == "_add" else ()
        (actual,) = kernel.run(
            ops.get_fn(fn),
            (fn, result, tuple((t.dtype, tuple(t.shape), t.stride()) for t in inputs)),
            len(inputs),
            1,
            consts,
            ct,
            inputs,
            (result,),
            load="tma",
            out=[out] if out is not None else None,
        )
        self.assertEqual(
            actual.shape, torch.broadcast_shapes(*(t.shape for t in inputs))
        )
        self.assertEqual(actual.dtype, result)
        if out is not None:
            self.assertIs(actual, out)
        return actual

    @onlyCUDA
    @skipIfNoCuteDSL
    @parametrize("alias_first", (False, True))
    def test_plan_cache_distinguishes_aliasing(
        self, device: str, alias_first: bool
    ) -> None:
        from cutlass import Float32

        from torch._native.ops.pointwise import kernel, ops

        key = ("aliasing_plan", alias_first)
        with torch.backends.python_native.cutedsl.disabled():
            x = torch.arange(64 * 64, device=device, dtype=torch.float32).view(64, 64)
            y = torch.ones_like(x).t()
            for alias in (alias_first, not alias_first):
                target = x if alias else torch.empty_like(x)
                expected = x + y
                (actual,) = kernel.run(
                    ops.get_fn("_add"),
                    key,
                    2,
                    1,
                    (Float32(1),),
                    Float32,
                    [x, y],
                    (x.dtype,),
                    out=[target],
                    load="tma",
                )
                self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(sum(k[1] == key for k in kernel._PLAN), 2)

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize(
        "layout",
        (
            "dense",
            "transpose",
            "both_transposed",
            "padded",
            "mixed_pitches",
            "batch",
            "grouped",
        ),
    )
    def test_arithmetic(self, device: str, dtype: torch.dtype, layout: str) -> None:
        if layout == "grouped":
            x = torch.randn(2, 64, 3, 32, device=device, dtype=dtype).permute(
                0, 2, 3, 1
            )
            y = torch.randn(x.shape, device=device, dtype=dtype)
        elif layout == "batch":
            x = torch.randn(2, 96, 64, device=device, dtype=dtype).transpose(1, 2)
            y = torch.randn(x.shape, device=device, dtype=dtype)
        elif layout in ("transpose", "both_transposed"):
            x = torch.randn(96, 64, device=device, dtype=dtype).t()
            y = (
                torch.randn(96, 64, device=device, dtype=dtype).t()
                if layout == "both_transposed"
                else torch.randn(x.shape, device=device, dtype=dtype)
            )
        elif layout in ("padded", "mixed_pitches"):
            x = torch.randn(64, 112, device=device, dtype=dtype)[:, :96]
            pitch = 128 if layout == "mixed_pitches" else 112
            y = torch.randn(64, pitch, device=device, dtype=dtype)[:, :96]
        else:
            x = torch.randn(64, 96, device=device, dtype=dtype)
            y = torch.randn_like(x)
        with torch.backends.python_native.cutedsl.disabled():
            expected = x + y
        actual = self._run([x, y])
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected, atol=0, rtol=0)
        if dtype is torch.float32 and layout == "transpose":
            actual = self._run([x, y], fn="_gt", dtype=torch.bool)
            with torch.backends.python_native.cutedsl.disabled():
                self.assertEqual(actual, x > y)

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("zero_dim", (True, False))
    def test_cuda_scalar(self, device: str, dtype: torch.dtype, zero_dim: bool) -> None:
        x = torch.randn(96, 64, device=device, dtype=dtype).t()
        y = torch.tensor(1.003, device=device)
        if not zero_dim:
            y = y.reshape(1, 1)
        result = dtype if zero_dim else torch.float32
        with torch.backends.python_native.cutedsl.disabled():
            expected = x + y
        actual = self._run([x, y], dtype=result)
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    @dtypes(torch.float32, torch.bfloat16)
    @parametrize(
        "shape,eligible",
        (
            ((64, 96), True),
            ((64, 128), False),
            ((1024, 1024), True),
            ((4096, 4096), True),
        ),
    )
    def test_registered_padded_input_values(
        self, device: str, dtype: torch.dtype, shape: tuple[int, int], eligible: bool
    ) -> None:
        from torch._native import cutedsl_utils as cu
        from torch._native.ops.pointwise import kernel

        if cu.check_native_jit_disabled() or not cu._version_is_ok():
            self.skipTest("registered TMA tests require supported CuTeDSL JIT")
        rows, cols = shape
        x = torch.randn(rows, cols + 32, device=device, dtype=dtype)[:, :cols]
        y = torch.randn(rows, cols + 64, device=device, dtype=dtype)[:, :cols]
        self.assertEqual(
            kernel.tma_eligible([x, y], shape, dtype) is not None, eligible
        )
        with torch.backends.python_native.cutedsl.disabled():
            expected = x + y
        actual = x + y
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected, atol=0, rtol=0)

    @onlyCUDA
    @skipIfNoCuteDSL
    def test_graph_replays_changed_inputs(self, device: str) -> None:
        x = torch.randn(96, 64, device=device).t()
        y = torch.tensor(1.0, device=device)
        actual = torch.empty(x.shape, device=device)
        self._run([x, y], out=actual)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._run([x, y], out=actual)
        for a, b in ((2.0, 3.0), (-4.0, 0.5)):
            x.fill_(a)
            y.fill_(b)
            graph.replay()
            with torch.backends.python_native.cutedsl.disabled():
                self.assertEqual(actual, x + y)

    @onlyCUDA
    @skipIfNoCuteDSL
    def test_kernel_reuses_runtime_geometry(self, device: str) -> None:
        from torch._native.ops.pointwise import kernel

        with kernel._PLAN_LOCK:
            kernel._PLAN.clear()
            kernel._KERNELS.clear()
        count = None
        with torch.backends.python_native.cutedsl.disabled():
            for batch, rows, cols, pitch in (
                (1, 64, 96, 80),
                (2, 96, 128, 128),
                (3, 32, 64, 64),
                (1, 64, 96, 80),
            ):
                x = torch.randn(batch, cols, pitch, device=device)[
                    ..., :rows
                ].transpose(1, 2)
                y = torch.randn(batch, rows, cols + 16, device=device)[..., :cols]
                actual = self._run([x, y])
                self.assertEqual(actual, x + y)
                if count is None:
                    count = len(kernel._KERNELS)
                self.assertEqual(len(kernel._KERNELS), count)

    @onlyCUDA
    @skipIfNoCuteDSL
    def test_integer_scalar_float_promotion(self, device: str) -> None:
        x = torch.ones(96, 64, device=device, dtype=torch.int32).t()
        y = torch.tensor(2**32 + 1, device=device, dtype=torch.int64)
        with torch.backends.python_native.cutedsl.disabled():
            expected = torch.div(x, y)
        actual = self._run([x, y], fn="_div", dtype=torch.float32)
        with torch.backends.python_native.cutedsl.disabled():
            self.assertEqual(actual, expected, atol=0, rtol=0)


instantiate_device_type_tests(TestPointwiseTma, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
