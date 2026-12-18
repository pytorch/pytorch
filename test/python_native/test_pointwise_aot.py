# Owner(s): ["module: dsl-native-ops"]

from __future__ import annotations

import os
import sys
import unittest


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from python_native.test_pointwise_kernel import SCALAR_CAPTURE_CASES

import torch
from torch._native.cutedsl import config as _CFG
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    shell,
    skipIfNoCuteDSL,
    TestCase,
)
from torch.testing._internal.cutedsl_utils import enable_pointwise_test_device


def _probe(
    case: str, device: str, op: str = "add.Tensor", *, without_dsl: bool = False
) -> None:
    from python_native.test_pointwise_cutedsl import _storage_bytes

    from torch._native import aot_manifest

    check = TestCase()
    disabled = torch.backends.python_native.cutedsl.disabled
    if case.startswith("zero_copy_"):
        from torch.profiler import profile, ProfilerActivity

        with disabled():
            target = torch.full((3,), 7.0, device=device)
            if case == "zero_copy_overlap":
                target = torch.full((1,), 7.0, device=device).expand(4)
            source = torch._efficientzerotensor((4,), device=device)
            expected = torch.zeros_like(target)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            check.assertIs(target.copy_(source), target)
            torch.cuda.synchronize()
        check.assertEqual(target, expected, atol=0, rtol=0)
        check.assertTrue(any("RuntimeStrided" in e.name for e in prof.events()))
        return
    with disabled():
        if case.startswith(("dense", "tma_arithmetic")):
            dtype = (
                torch.bfloat16
                if case in ("tma_arithmetic_specialized", "tma_arithmetic_row_padded")
                else torch.float32
            )
            if case.startswith("dense"):
                dtype = getattr(torch, case.removesuffix("_large").rsplit("_", 1)[-1])
            if case.startswith("tma_arithmetic"):
                rows = 1024 if case == "tma_arithmetic_specialized" else 64
                cols = (
                    rows
                    if case in ("tma_arithmetic_square", "tma_arithmetic_specialized")
                    else 96
                )
                x = (
                    torch.randn(rows, cols + 32, device=device, dtype=dtype)[:, :cols]
                    if case == "tma_arithmetic_row_padded"
                    else torch.randn(cols, rows, device=device, dtype=dtype).t()
                )
                if case in ("tma_arithmetic_both", "tma_arithmetic_specialized"):
                    y = torch.randn(cols, rows + 16, device=device, dtype=dtype)[
                        :, :rows
                    ].t()
                elif case in ("tma_arithmetic_padded", "tma_arithmetic_row_padded"):
                    y = torch.randn(rows, cols + 64, device=device, dtype=dtype)[
                        :, :cols
                    ]
                else:
                    y = torch.randn(x.shape, device=device)
            else:
                size = 8 * 1024**2 if case.endswith("_large") else 4096
                x = torch.randn(size, device=device, dtype=dtype)
                rhs_dtype = dtype
                if case.startswith("dense_mixed_"):
                    rhs_dtype = (
                        torch.float32 if dtype is torch.bfloat16 else torch.bfloat16
                    )
                y = torch.randn_like(x, dtype=rhs_dtype)
            if op == "pow.Tensor_Tensor":
                x.abs_().add_(0.25)
            expected = (
                torch.pow(x, y)
                if op == "pow.Tensor_Tensor"
                else torch.add(x, y, alpha=0.375)
            )
            target = torch.full(x.shape, -127.0, device=device, dtype=expected.dtype)

            def fn() -> torch.Tensor:
                return (
                    torch.pow(x, y, out=target)
                    if op == "pow.Tensor_Tensor"
                    else torch.add(x, y, alpha=0.375, out=target)
                )

        elif case.startswith("copy"):
            if case.startswith("copy_dense_"):
                _, _, layout, dtype_name = case.split("_", 3)
                dtype = getattr(torch, dtype_name)
                x = torch.randn(4096, device=device, dtype=dtype)
                x[:4] = torch.tensor(
                    [0.0, -0.0, float("inf"), float("nan")], device=device, dtype=dtype
                )
                if layout in ("tail", "convert"):
                    x = x[:-1]
                elif layout == "offset":
                    x = x[1:]
                elif layout == "channels":
                    x = x.reshape(1, 16, 16, 16).to(memory_format=torch.channels_last)
                elif layout == "negative":
                    x = x._neg_view()
                if layout == "convert":
                    dtype = torch.float32 if dtype is torch.bfloat16 else torch.bfloat16
                target = torch.full_like(x, 7, dtype=dtype)
                expected = torch.empty_like(target).copy_(x)
            elif case == "copy_tma":
                base = torch.randn(2, 2048, 1024, device=device, dtype=torch.bfloat16)
                x = base.transpose(1, 2)
            elif case.startswith("copy_payload"):
                layout, dtype = (
                    case.removeprefix("copy_payload_").rsplit("_", 1)
                    if case != "copy_payload"
                    else ("scalar", "float32")
                )
                inner = {"scalar": 13, "vector": 64, "large": 1024, "tail": 1025}[
                    layout
                ]
                x = torch.randn(
                    2, 7, 11, inner, device=device, dtype=getattr(torch, dtype)
                ).transpose(0, 1)
            else:
                shapes = {
                    "copy_float16": (35, 31),
                    "copy_bfloat16": (35, 31),
                    "copy_complex": (35, 31),
                    "copy_bfloat16_vector_tail": (264, 520),
                    "copy_float32_vector_tail": (1032, 1032),
                }
                dtype_name = (
                    "complex128"
                    if case == "copy_complex"
                    else case[5:].removesuffix("_vector_tail")
                )
                shape = shapes[case]
                x = torch.randn(
                    *shape, device=device, dtype=getattr(torch, dtype_name)
                ).t()
            if not case.startswith("copy_dense_"):
                target = torch.full(x.shape, 7, device=device, dtype=x.dtype)
                expected = x.contiguous()

            def fn() -> torch.Tensor:
                return target.copy_(x)

        else:
            raise ValueError(case)
    copy = case.startswith("copy")
    kwargs: dict[str, object] = {} if copy else {"out": target}
    if not copy and op != "pow.Tensor_Tensor":
        kwargs["alpha"] = 0.375
    covered = aot_manifest.covers(
        "copy_" if copy else op,
        "CUDA",
        (target, x) if copy else (x, y),
        kwargs,
    )
    check.assertEqual(covered, x.dtype in (torch.float32, torch.bfloat16))
    if without_dsl:
        from importlib.abc import MetaPathFinder

        class NoCuTeRuntime(MetaPathFinder):
            def find_spec(
                self, fullname: str, path: object = None, target: object = None
            ) -> None:
                if fullname == "cutlass" or fullname.startswith("cutlass."):
                    raise ModuleNotFoundError("AOT execution must not require CuTeDSL")
                return None

        for name in tuple(sys.modules):
            if name == "cutlass" or name.startswith("cutlass."):
                del sys.modules[name]
        sys.meta_path.insert(0, NoCuTeRuntime())
    from torch.profiler import profile, ProfilerActivity

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        actual = fn()
        torch.cuda.synchronize()
    expected_kernel = (
        "ElementwiseVec"
        if case.startswith(("dense", "copy_dense_"))
        else "ElementwiseTma"
        if case.startswith("tma_arithmetic")
        else "PayloadTranspose"
        if case.startswith("copy_payload")
        else "kernel_cutlass"
    )
    check.assertTrue(any(expected_kernel in e.name for e in prof.events()))
    with disabled():
        check.assertIs(actual, target)
        check.assertEqual(actual, expected)
        # Native negation may canonicalize NaNs; ordinary copies preserve every bit.
        if case.startswith("copy") and not case.startswith("copy_dense_negative"):
            check.assertEqual(_storage_bytes(actual), _storage_bytes(expected))


def _scalar(
    device: str,
    op: str,
    dtype: str,
    kind: str,
    case: str = "dense",
    exponent: float | None = None,
) -> None:
    from python_native.test_pointwise_kernel import (
        _check_cpu_power,
        _check_scalar_capture,
    )

    if exponent is not None:
        _check_cpu_power(
            TestCase(),
            device,
            getattr(torch, dtype),
            case == "strided",
            exponent,
            torch.pow,
        )
    else:
        _check_scalar_capture(TestCase(), device, getattr(torch, dtype), op, kind, case)


def _offset_rank(device: str, op: str) -> None:
    from python_native.test_pointwise_kernel import _check_offset_rank

    _check_offset_rank(TestCase(), device, op)


def _chunk_probe(case: str, device: str, dtype_name: str, variant: str) -> None:
    from torch._native import aot_manifest
    from torch.profiler import profile, ProfilerActivity

    check = TestCase()
    disabled = torch.backends.python_native.cutedsl.disabled
    dtype = getattr(torch, dtype_name)
    with disabled():
        if case == "high_rank":
            strides = tuple(i % 2 for i in range(27)) + (0,) * 6
            source = torch.arange(
                sum(strides) + 1, device=device, dtype=dtype
            ).as_strided((2,) * 33, strides)
            rhs = torch.tensor(1.25, dtype=torch.float64)
            target = torch.full(source.shape, -127, device=device, dtype=dtype)
            positions = [
                i + j for i in range(0, source.numel(), 2**30) for j in (0, 2**30 - 1)
            ]
            indices = torch.tensor(positions, device=device)
            mask = int("".join(map(str, strides)), 2)
            expected = torch.tensor(
                [(p & mask).bit_count() + 1.25 for p in positions],
                device=device,
                dtype=dtype,
            )
        elif case in ("dense", "mixed_count"):
            count = 2**31 + (20 if case == "mixed_count" else 16)
            source = torch.full((count,), 1.25, dtype=dtype, device=device)
            boundaries = list(range(2**26, count, 2**26))
            if variant == "copy":
                chunk = (torch.iinfo(torch.int32).max // 16) * (16 // dtype.itemsize)
                boundaries.extend(range(chunk, count, chunk))
            elif case == "mixed_count":
                boundaries.append(count - 4)  # Vector tail.
            positions = {0, count - 1, *(i for b in boundaries for i in (b - 1, b))}
            indices = torch.tensor(sorted(positions), device=device)
            source[indices] = torch.arange(
                2, 2 + len(indices), dtype=dtype, device=device
            )
            check.assertGreater(source.numel(), torch.iinfo(torch.int32).max)
        else:
            rows = 131071 * 32 if case == "preflight" else 2**20
            pitch = 1024 // dtype.itemsize if case == "preflight" else 4096
            cols, inner = (3, 2) if case == "generic" else (64, 1)
            source = torch.empty_strided(
                (rows, cols), (pitch, inner), dtype=dtype, device=device
            )
            source.fill_(1.25)
            block = rows // 16
            positions = [i for b in range(block, rows, block) for i in (b - 1, b)]
            indices = torch.tensor([0, *positions, rows - 1], device=device)
            source[indices] = torch.arange(
                len(indices) * cols, dtype=dtype, device=device
            ).reshape(-1, cols)
        if case != "high_rank":
            other_dtype = torch.float32 if dtype is torch.bfloat16 else torch.bfloat16
            rhs = source
            if case == "mixed_count":
                rhs = torch.full_like(source, 1.25, dtype=other_dtype)
                rhs[indices] = 2 * torch.arange(
                    len(indices), device=device, dtype=other_dtype
                )
            expected = (
                source[indices]
                if variant == "copy"
                else (source[indices] + rhs[indices]).to(dtype)
            )
            target = (
                source
                if variant == "inplace"
                else torch.full_like(
                    source, -127, memory_format=torch.contiguous_format
                )
            )
    covered = (
        aot_manifest.covers("copy_", "CUDA", (target, source), {})
        if variant == "copy"
        else aot_manifest.covers("add.Tensor", "CUDA", (source, rhs), {"out": target})
    )
    check.assertTrue(covered)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        actual = (
            target.copy_(source)
            if variant == "copy"
            else torch.add(source, rhs, out=target)
        )
        torch.cuda.synchronize()
    kernels = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    expected_kernel = (
        "RuntimeStrided"
        if case in ("generic", "preflight", "high_rank")
        or (case == "mixed_count" and dtype is torch.bfloat16)
        else "ElementwiseVec"
        if variant == "copy" or case == "mixed_count"
        else "Elementwise"
    )
    check.assertTrue(any(expected_kernel in name for name in kernels))
    if case == "preflight":
        check.assertFalse(any("ElementwiseTma" in name for name in kernels))
    check.assertIs(actual, target)
    with disabled():
        selected = (
            actual.reshape(-1)[indices] if case == "high_rank" else actual[indices]
        )
        check.assertEqual(selected, expected, atol=0, rtol=0)


def _generic(device: str, dtype_name: str, op: str) -> None:
    from torch._native.ops.pointwise import kernel
    from torch.profiler import profile, ProfilerActivity

    check = TestCase()
    dtype = getattr(torch, dtype_name)
    other = torch.float32 if dtype is torch.bfloat16 else torch.bfloat16
    disabled = torch.backends.python_native.cutedsl.disabled
    before = len(kernel._KERNELS)
    function = getattr(torch, op.partition(".")[0])
    kwargs = (
        {"alpha": 0.375}
        if op == "add.Tensor"
        else {"value": 0.375}
        if op == "addcmul"
        else {}
    )
    for shape, step in (((17, 65), 2), ((3, 5, 7), 3), ((29,), 4), ((2, 3, 5, 7), 5)):
        with disabled():
            x = torch.randn(
                *shape[:-1], step * shape[-1] + 1, device=device, dtype=dtype
            )[..., 1::step]
            y = torch.randn_like(x, dtype=other if dtype is torch.float32 else dtype)
            storage = torch.full(
                (*shape[:-1], 2 * shape[-1] + 1), -127.0, device=device, dtype=other
            )
            target = storage[..., 1::2]
            operands = (
                (x,)
                if op == "exp"
                else (x, y, torch.tensor(1.0039063, dtype=torch.float64))
                if op == "addcmul"
                else (x, y)
            )
            expected = torch.empty_strided(
                target.shape, target.stride(), dtype=other, device=device
            )
            function(*operands, out=expected, **kwargs)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            actual = function(*operands, out=target, **kwargs)
            torch.cuda.synchronize()
        check.assertTrue(
            any(
                "RuntimeStrided" in e.name
                for e in prof.events()
                if e.device_type.name == "CUDA"
            )
        )
        with disabled():
            check.assertIs(actual, target)
            check.assertEqual(actual, expected)
            untouched = storage[..., 0::2]
            check.assertEqual(untouched, torch.full_like(untouched, -127.0))
        check.assertEqual(len(kernel._KERNELS), before)


def _rng_state(
    distribution: str,
    capture: bool,
    device: str,
    explicit: bool = False,
    layout: str = "dense",
) -> None:
    from python_native.test_rng_dsl import _DrawCase, TestCuTeDSLRngCUDA

    check = TestCuTeDSLRngCUDA()
    torch.cuda.init()
    index = torch._utils._get_device_index(device, optional=True)
    check.gen = torch.cuda.default_generators[index]
    case = _DrawCase(
        distribution.removesuffix("_"),
        seed=13 if capture else 7,
        capture=capture,
        draws=2 if capture else 1,
        view_offset=None if capture else 1,
        warmup=1,
        explicit_generator=explicit,
        entrypoint="redispatch" if explicit and layout == "negative" else "registered",
        layout=layout,
    )
    check._check_draws(device, 4096, case)


@unittest.skipUnless(TEST_CUDA, "CUDA required")
class TestPointwiseAot(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        super().setUp()
        enable_pointwise_test_device(self)

    def _require_coverage(self, op: str, device: str) -> None:
        from torch._native import _native_aot_embedded, aot_manifest

        if (
            torch.cuda.get_device_capability(device)
            not in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        ):
            self.skipTest("pointwise AOT overrides require a supported architecture")
        if not _native_aot_embedded():
            self.skipTest("this build has no embedded native AOT kernels")
        coverage = aot_manifest.get_coverage(op, "CUDA")
        self.assertTrue(
            coverage is not None and coverage.is_available(torch.device(device)),
            f"missing AOT kernels for {op} on {device}",
        )

    def _run_probe(
        self,
        name: str,
        *args: object,
        jit_enabled: bool = False,
        without_dsl: bool = False,
    ) -> None:
        call = f"{name}{args!r}"
        if without_dsl:
            call = f"{name}(*{args!r}, without_dsl=True)"
        source = f"import torch; torch.manual_seed(0); from python_native.test_pointwise_aot import {name}; {call}"
        env = dict(
            os.environ,
            TORCH_DISABLE_NATIVE_JIT="0" if jit_enabled else "1",
            TORCH_DISABLE_NATIVE_AOT="0",
        )
        code = shell(
            [sys.executable, "-c", source],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            env=env,
            timeout=300,
        )
        self.assertEqual(code, 0)

    @parametrize(
        "case,without_dsl,op",
        [
            (case, False, "copy_" if case.startswith("copy") else "add.Tensor")
            for case in (
                "dense_bfloat16",
                "dense_bfloat16_large",
                "dense_float32",
                "dense_mixed_float32",
                "dense_mixed_bfloat16",
                "tma_arithmetic",
                "tma_arithmetic_square",
                "tma_arithmetic_both",
                "tma_arithmetic_padded",
                "tma_arithmetic_row_padded",
                "tma_arithmetic_specialized",
                "copy_tma",
                "copy_payload",
                "copy_bfloat16",
                "copy_bfloat16_vector_tail",
                "copy_float32_vector_tail",
            )
        ]
        + [("copy_payload", True, "copy_")]
        + [
            (f"copy_payload_{layout}_{dtype}", False, "copy_")
            for layout in ("scalar", "vector", "large", "tail")
            for dtype in ("float32", "bfloat16")
        ]
        + [
            (f"copy_dense_{layout}_{dtype}", False, "copy_")
            for layout in (
                "aligned",
                "tail",
                "offset",
                "channels",
                "negative",
                "convert",
            )
            for dtype in ("float32", "bfloat16")
        ]
        + [(case, False, "copy_") for case in ("zero_copy_shape", "zero_copy_overlap")]
        + [
            (case, False, "pow.Tensor_Tensor")
            for case in (
                "dense_bfloat16",
                "dense_bfloat16_large",
                "tma_arithmetic_specialized",
            )
        ],
    )
    def test_values_and_aliases(
        self, device: str, case: str, without_dsl: bool, op: str
    ) -> None:
        self._require_coverage(op, device)
        self._run_probe(
            "_probe", case, device, op, jit_enabled=without_dsl, without_dsl=without_dsl
        )

    @parametrize(
        "op,kind,case,exponent",
        [
            (op, kind, case, None)
            for op in ("add.Tensor", "div.Tensor")
            for kind, case in SCALAR_CAPTURE_CASES
        ]
        + [("rsub.Tensor", "cpu", "dense", None)]
        + [
            (op, "cpu", case, None)
            for op in ("sub.Tensor", "rsub.Tensor")
            for case in ("bool", "bool_left")
        ]
        + [
            ("pow.Tensor_Tensor", "cpu", case, exponent)
            for case in ("dense", "strided")
            for exponent in (0.5, -0.5, -1.0, 2.0, 3.0, -2.0, 1.25)
        ],
    )
    @parametrize("dtype_name", ("float32", "bfloat16"))
    def test_scalar_values_and_capture(
        self,
        device: str,
        op: str,
        dtype_name: str,
        kind: str,
        case: str,
        exponent: float | None,
    ) -> None:
        self._require_coverage(op, device)
        self._run_probe("_scalar", device, op, dtype_name, kind, case, exponent)

    @skipIfNoCuteDSL
    @parametrize("dtype_name", ("float32", "bfloat16"))
    @parametrize("op", ("add.Tensor", "exp", "logaddexp", "addcmul"))
    def test_generic_no_jit_on_new_geometry(
        self, device: str, dtype_name: str, op: str
    ) -> None:
        self._require_coverage(op, device)
        self._run_probe("_generic", device, dtype_name, op, jit_enabled=True)

    @largeTensorTest("1GB")
    @parametrize("op", ("add.Tensor", "copy_", "uniform_", "normal_"))
    def test_native_offset_rank_error(self, device: str, op: str) -> None:
        self._require_coverage(op, device)
        self._run_probe("_offset_rank", device, op)

    @largeTensorTest("22GB")
    @parametrize(
        "dtype_name,case,variant",
        [
            (dtype, case, variant)
            for dtype in ("float32", "bfloat16")
            for case, variant in (
                ("dense", "out"),
                ("dense", "inplace"),
                ("dense", "copy"),
                ("strided", "out"),
                ("generic", "out"),
                ("generic", "inplace"),
                ("mixed_count", "out"),
                ("preflight", "out"),
            )
        ]
        + [("bfloat16", "high_rank", "out")],
    )
    def test_large_chunks(
        self, device: str, dtype_name: str, case: str, variant: str
    ) -> None:
        self._require_coverage("copy_" if variant == "copy" else "add.Tensor", device)
        self._run_probe("_chunk_probe", case, device, dtype_name, variant)

    @parametrize("distribution", ("uniform_", "normal_"))
    @parametrize("capture", (False, True))
    @parametrize("explicit", (False, True))
    @parametrize("layout", ("dense", "sliced", "negative", "channels_last"))
    def test_rng_state(
        self, device: str, distribution: str, capture: bool, explicit: bool, layout: str
    ) -> None:
        self._require_coverage(distribution, device)
        self._run_probe("_rng_state", distribution, capture, device, explicit, layout)


instantiate_device_type_tests(TestPointwiseAot, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
