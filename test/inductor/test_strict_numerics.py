# Owner(s): ["module: inductor"]
"""Tests for strict numerics mode."""

import functools
import itertools
import math
import os
import re
import subprocess
import sys
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple


# Native reductions register during import, so enable the rollout first.
os.environ["PYTORCH_SUM_INNER_TREE"] = "1"

import contextlib
import operator
from collections import Counter
from dataclasses import dataclass, field

import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._functorch._aot_autograd.autograd_cache import (
    should_use_local_autograd_cache,
)
from torch._higher_order_ops import foreach_map
from torch._inductor import config, inductor_prims, metrics
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code, strict_libdevice_supported
from torch._native.ops.reductions.inner_tree_plan import (
    compute_inner_tree_params,
    vec_size,
)
from torch._native.registry import native_decomp_table
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.passes.fake_tensor_prop import FakeTensorProp
from torch.testing._internal.common_cuda import IS_SM100, IS_SM89, IS_SM90, SM90OrLater
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    largeTensorTest,
    OpDTypes,
    ops,
    skipCUDAIf,
    skipCUDAIfNoCudnn,
)
from torch.testing._internal.common_dtype import all_types_and
from torch.testing._internal.common_methods_invocations import (
    foreach_binary_op_db,
    op_db,
)
from torch.testing._internal.common_utils import (
    dtype_name,
    instantiate_parametrized_tests,
    LazyVal,
    parametrize,
    run_tests,
    set_default_dtype,
    skipIfNoCuteDSL,
    subtest,
)
from torch.testing._internal.inductor_pointwise_coverage import (
    PointwiseCoverageMixin,
    write_manifest,
)
from torch.testing._internal.inductor_strict_numerics import (
    assert_strict_equal,
    diff_kind,
    strict_equal,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON
from torch.testing._internal.opinfo.core import (
    BinaryUfuncInfo,
    generate_elementwise_binary_with_scalar_samples,
    SampleInput,
    UnaryUfuncInfo,
)
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map, tree_map_only
from torch.utils._triton import has_triton_reduction_ordering


FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
HALF_DTYPES = (torch.float16, torch.bfloat16)
STRICT_MODES = ("strict_pointwise", "strict")
NUMERICS_MODES = ("default", "strict_pointwise", "strict_reduction", "strict")
INNER_TREE_CALL = "reduction_ordering=tl.constexpr(tl.ReductionOrdering.INNER_TREE)"
REQUIRES_NVIDIA_TRITON = unittest.skipUnless(
    HAS_CUDA_AND_TRITON and torch.version.hip is None,
    "requires NVIDIA CUDA and Triton",
)


# Shared input builders.

# Exhaust all 16-bit encodings and sample float32 bit patterns.
NUM_BITPATTERN_SAMPLES = 65536
_FINFO32 = torch.finfo(torch.float32)
# Include exact values that random bit sampling is unlikely to hit.
_SPECIALS = torch.tensor(
    [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        float("inf"),
        -float("inf"),
        float("nan"),
        _FINFO32.smallest_normal,
        -_FINFO32.smallest_normal,
        _FINFO32.max,
        _FINFO32.min,
        _FINFO32.eps,
        1.0 + _FINFO32.eps,
        1.0 - _FINFO32.eps / 2,
    ]
)
_BIT_VIEW = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def specials(dtype, device):
    """-inf, -1, -0, 0, 1, inf, then four NaN encodings."""
    x = torch.tensor(
        [-float("inf"), -1.0, -0.0, 0.0, 1.0, float("inf")],
        dtype=dtype,
        device=device,
    )
    int_dtype = _BIT_VIEW[dtype]
    bits = torch.tensor([float("inf"), float("nan")], dtype=dtype, device=device)
    bits = bits.view(int_dtype) | torch.tensor([1, 17], dtype=int_dtype, device=device)
    bits = torch.cat((bits, bits | torch.iinfo(int_dtype).min))
    return torch.cat((x, bits.view(dtype)))


def subnormals(dtype):
    # Construct on CPU so input generation is independent of CUDA flushing.
    zero = torch.tensor(0.0, dtype=dtype)
    tiny = torch.nextafter(zero, torch.tensor(float("inf"), dtype=dtype))
    normal = torch.tensor(torch.finfo(dtype).tiny, dtype=dtype)
    positive = torch.stack(
        (
            zero,
            tiny,
            tiny * 2,
            torch.nextafter(normal, zero),
            normal,
            torch.nextafter(normal, torch.tensor(float("inf"), dtype=dtype)),
        )
    )
    return torch.cat((positive, -positive))


def neighbors(points, dtype):
    """Each finite point with its two adjacent representable values (on CPU)."""
    centers = torch.as_tensor(points, dtype=dtype)
    centers = centers[torch.isfinite(centers)]
    return torch.cat(
        (
            torch.nextafter(centers, torch.full_like(centers, -float("inf"))),
            centers,
            torch.nextafter(centers, torch.full_like(centers, float("inf"))),
        )
    )


def boundary_values(points, dtype, device):
    return torch.cat(
        (
            neighbors(points, dtype).to(device),
            subnormals(dtype).to(device),
            specials(dtype, device),
        )
    )


def edge_values(dtype):
    if dtype == torch.bool:
        return torch.tensor([False, True])
    if dtype.is_floating_point:
        limits = torch.finfo(dtype)
        return torch.cat(
            (
                boundary_values((-2, -1, -0.5, 0, 0.5, 1, 2), dtype, "cpu"),
                torch.tensor([limits.min, limits.max], dtype=dtype),
            )
        )
    limits = torch.iinfo(dtype)
    values = {limits.min, limits.min + 1, 0, 1, 2, limits.max - 1, limits.max}
    if limits.min < 0:
        values.add(-1)
    return torch.tensor(sorted(values), dtype=dtype)


def exhaustive_16bit(dtype, device):
    # Narrowing wraps the upper half into negative int16 encodings.
    return (
        torch.arange(0, 65536, dtype=torch.int32, device=device)
        .to(torch.int16)
        .view(dtype)
    )


def sampled_fp32(n, device, seed=0):
    # Draw the sign separately because randint cannot span 2**32 in int32.
    gen = torch.Generator(device=device).manual_seed(seed)
    bits = torch.randint(
        0, 2**31, (n,), dtype=torch.int32, device=device, generator=gen
    )
    signs = torch.randint(0, 2, (n,), dtype=torch.int32, device=device, generator=gen)
    return torch.cat([(bits | (signs << 31)).view(torch.float32), _SPECIALS.to(device)])


def bit_patterns(dtype, device):
    """Every 16-bit encoding, or sampled float32 bit patterns plus exact specials."""
    if dtype in HALF_DTYPES:
        return exhaustive_16bit(dtype, device)
    if dtype == torch.float32:
        return sampled_fp32(NUM_BITPATTERN_SAMPLES, device)
    raise ValueError(f"no bit-pattern generator for {dtype}")


# Operand positions (0 = input, i = i-th positional arg) whose sign bit alone determines
# these ops' outputs. Zero and NaN signs are outside the strict contract, so their inputs
# get those sign bits cleared.
SIGN_BIT_OPERANDS = {"signbit": (0,), "angle": (0,), "copysign": (1,)}


def clear_zero_nan_signs(t):
    """Copy `t` with the sign bit of every zero and NaN cleared, keeping its layout."""
    if not isinstance(t, torch.Tensor) or not t.is_floating_point():
        return t
    requires_grad = t.requires_grad
    t = t.detach()
    storage = t.untyped_storage().clone()
    flat = t.new_empty(0).set_(storage)
    flat.copy_(torch.where((flat == 0) | flat.isnan(), flat.abs(), flat))
    cleared = t.new_empty(0).set_(storage, t.storage_offset(), t.size(), t.stride())
    return cleared.requires_grad_(requires_grad)


def clear_sign_bit_operands(op_name, inp, args):
    """Apply clear_zero_nan_signs to the SIGN_BIT_OPERANDS of one call."""
    positions = SIGN_BIT_OPERANDS.get(op_name, ())
    operands = [inp, *args]
    cleared = {}
    for i in positions:
        if i < len(operands) and isinstance(operands[i], torch.Tensor):
            t = operands[i]
            operands[i] = cleared.setdefault(id(t), clear_zero_nan_signs(t))
    return operands[0], tuple(operands[1:])


# Output geometries over two unbacked sizes m, n: label -> (m, n) -> (shape, stride).
UNBACKED_LAYOUTS = {
    "rank3_holes": lambda m, n: ((m, n, 2), (n + 1, m + 1, 2)),
    "rank3_stride_order": lambda m, n: ((m, n, 2), (2 * n + 1, 2 * m + 1, 3)),
    "rank4_holes": lambda m, n: ((2, m, 2, n), (11, 3, n + 1, m + 1)),
    "transpose": lambda m, n: ((m, n), (1, m)),
    "prefix": lambda m, n: ((2, 2, m, n), (2 * m * n, m * n, 1, m)),
    "single_prefix": lambda m, n: ((2, m, n), (m * n, 1, m)),
    "channels_last": lambda m, n: ((2, m, 2, n), (2 * m * n, 1, m * n, m)),
    "channels_singleton": lambda m, n: ((2, m, 1, n), (m * n, 1, 9 * m * n, m)),
    "holes": lambda m, n: ((m, n), (2, 3 * m + 1)),
    "dynamic_order": lambda m, n: ((m, n), (n + 1, m + 1)),
}


# Compile-and-compare harness.


class StrictNumericsTestCase(TestCase):
    def check_strict(
        self,
        fn: Callable[..., Any],
        *calls: tuple[Any, ...] | Callable[[], tuple[Any, ...]],
        numerics: str = "strict",
        upcast: bool | None = None,
        options: dict[str, Any] | None = None,
        dynamo: dict[str, Any] | None = None,
        backend: str | Callable[..., Any] = "inductor",
        dynamic: bool | None = None,
        grad_outputs: Callable[[torch.Tensor], torch.Tensor] | None = None,
        kernel: bool = False,
        fallbacks: tuple[str, ...] | None = None,
        code: tuple[str, ...] = (),
        not_code: tuple[str, ...] = (),
        graph_code: tuple[str, ...] = (),
        frames: int | None = None,
        strides: bool = False,
        compile_options: dict[str, Any] | None = None,
    ) -> list[tuple[Any, Any]]:
        """Compile `fn` once and compare every call against eager with `assert_strict_equal`.

        Each call is a tuple of arguments shared by both sides, or a zero-argument factory
        invoked (with the same seed) once per side; factory inputs are compared after the
        call, which checks input mutations. With `grad_outputs`, the gradients of every
        input tensor that requires grad are compared too, using the upstream gradient
        `grad_outputs(output)` for each differentiable output; None gradients must match.
        Generated code (forward and backward, all calls) is checked against
        `code`/`not_code`; every generated wrapper must contain each `graph_code`
        pattern. After all calls: `kernel` requires a generated kernel, `fallbacks` is
        the set of operators (any `torch.ops` namespace) called by the generated Python
        wrappers, and `frames` is the Dynamo frame count. `compile_options` is passed to
        `torch.compile(options=...)` (`numerics` and `options` are applied with
        `config.patch`). Returns (actual, expected) for each call.
        """
        cfg = {"numerics": numerics, "fx_graph_cache": False, **(options or {})}
        if upcast is not None:
            cfg["triton.codegen_upcast_to_fp32"] = upcast
        counter = CompileCounterWithBackend(backend) if frames is not None else backend
        compiled = torch.compile(
            fn,
            backend=counter,
            fullgraph=True,
            dynamic=dynamic,
            options=compile_options,
        )

        def run_calls():
            results = []
            for index, call in enumerate(calls):
                if callable(call):
                    torch.manual_seed(index)
                    eager_args = call()
                    torch.manual_seed(index)
                    args = call()
                else:
                    eager_args = args = call
                # Gradients are taken w.r.t. the inputs that required grad on entry;
                # in-place ops can make other inputs require grad.
                eager_leaves, leaves = _grad_leaves(eager_args), _grad_leaves(args)
                expected = fn(*eager_args)
                torch.compiler.cudagraph_mark_step_begin()
                actual = compiled(*args)
                assert_strict_equal(actual, expected)
                if strides:
                    self.assertEqual(
                        tree_map_only(torch.Tensor, torch.Tensor.stride, actual),
                        tree_map_only(torch.Tensor, torch.Tensor.stride, expected),
                    )
                if callable(call):
                    assert_strict_equal(args, eager_args)
                if grad_outputs is not None:
                    upstream = [
                        grad_outputs(t.detach()) for t in _grad_leaves(expected)
                    ]
                    expected_grads = _input_grads(expected, eager_leaves, upstream)
                    actual_grads = _input_grads(actual, leaves, upstream)
                    assert_strict_equal(actual_grads, expected_grads)
                results.append((actual, expected))
            return results

        metrics.reset()
        with config.patch(cfg), torch._dynamo.config.patch(dynamo or {}):
            # Captures forward and backward code; resets Dynamo once, before compiling.
            results, codes = run_and_get_code(run_calls)
        joined = "\n".join(codes)
        for pattern in code:
            self.assertIn(pattern, joined)
        for pattern in not_code:
            self.assertNotIn(pattern, joined)
        for source, pattern in itertools.product(codes, graph_code):
            self.assertIn(pattern, source)
        if kernel:
            self.assertGreater(metrics.generated_kernel_count, 0)
        if fallbacks is not None:
            called = re.findall(
                r"(?<![\w.])(?:torch\.ops\.\w+\.|aten\.)(\w+(?:\.\w+)?)\(", joined
            )
            self.assertEqual(set(called), set(fallbacks))
        if frames is not None:
            self.assertEqual(counter.frame_count, frames)
        return results


def _grad_leaves(args):
    return [
        t for t in tree_leaves(args) if isinstance(t, torch.Tensor) and t.requires_grad
    ]


def _input_grads(outputs, leaves, upstream):
    return torch.autograd.grad(
        _grad_leaves(outputs), leaves, upstream, allow_unused=True
    )


# Declarative cases consumed by StrictCaseTest.test_case.


class Case(NamedTuple):
    """One row of STRICT_CASES, expanded over `grid` x `dtypes`.

    `inputs(p)` returns one call (a tuple, or a zero-argument factory) or a list of calls
    for `check_strict`; `fn(p, *args)` is compiled once per test. `p` is a namespace with
    `device`, `dtype` and one attribute per grid axis. Axes named `numerics` and `upcast`
    are also forwarded to `check_strict`, as is `check` (a dict, or a function of `p`).
    Grid axes map to a tuple of values, or a dict of {label: value}. Test ids follow
    @parametrize naming: test_case_<name>_<axis labels>_<dtype>_cuda.
    `extra(test, results, p)` runs assertions that check_strict cannot express;
    `decorators` is a tuple.
    """

    name: str
    fn: Callable[..., Any]
    inputs: Callable[[SimpleNamespace], Any]
    dtypes: tuple[torch.dtype | None, ...] = FLOAT_DTYPES
    grid: dict[str, Any] = {}
    check: dict[str, Any] | Callable[[SimpleNamespace], dict[str, Any]] = {}
    extra: Callable[..., None] | None = None
    decorators: tuple[Any, ...] = ()


STRICT_CASES: list[Case] = []

# Reuse @parametrize's value formatting so table ids match method-style ids.
_PARAM_NAMES = parametrize("", ())


def _expand_cases(cases):
    names = set()
    for case in cases:
        axes = []
        for axis, values in case.grid.items():
            if isinstance(values, dict):
                axes.append(
                    [(axis, f"{axis}_{label}", v) for label, v in values.items()]
                )
            else:
                axes.append(
                    [
                        (axis, _PARAM_NAMES._formatted_str_repr(i, axis, v), v)
                        for i, v in enumerate(values)
                    ]
                )
        for point in itertools.product(*axes):
            for dtype in case.dtypes:
                params = {axis: value for axis, _, value in point}
                labels = [label for _, label, _ in point]
                if dtype is not None:
                    labels.append(dtype_name(dtype))
                name = "_".join((case.name, *labels))
                if name in names:
                    raise AssertionError(f"duplicate strict case id {name}")
                names.add(name)
                yield subtest(
                    (case, {**params, "dtype": dtype}),
                    name=name,
                    decorators=list(case.decorators),
                )


EFFECTIVE_NUMERICS = (
    "eager_numerics.division_rounding",
    "eager_numerics.disable_ftz",
    "emulate_precision_casts",
)


def _numerics_options(numerics, enabled):
    return {
        "numerics": numerics,
        "strict_pointwise": False,
        "strict_reduction": False,
        **dict.fromkeys(EFFECTIVE_NUMERICS, enabled),
    }


def _effective_numerics():
    return {
        "eager_numerics.division_rounding": config.eager_numerics.division_rounding,
        "eager_numerics.disable_ftz": config.eager_numerics.disable_ftz,
        "emulate_precision_casts": config.emulate_precision_casts,
    }


def _unbacked_fake_mode(cpp_fake, count):
    from torch._subclasses.fake_tensor import CppFakeTensorMode, FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    symbols = [shape_env.create_unbacked_symint() for _ in range(count)]
    mode = (CppFakeTensorMode if cpp_fake else FakeTensorMode)(shape_env=shape_env)
    return mode, symbols


class ElementwiseSymbolicLayoutTest(TestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(config.patch(numerics="strict"))

    def _check_unbacked_strides(
        self, cpp_fake, make_args, op, points, *, check_dtype=False, uncached=False
    ):
        """Compare op's fake output strides over unbacked sizes with real strides.

        make_args(*sizes) builds the arguments for unbacked SymInts or for each concrete
        size tuple in `points`; real tensor arguments are filled with ones.
        """
        mode, symbols = _unbacked_fake_mode(cpp_fake, len(points[0]))
        if uncached:
            mode.cache_enabled = False
        with mode:
            output = op(*make_args(*symbols))
        for point in points:
            replacements = {s.node.expr: v for s, v in zip(symbols, point, strict=True)}

            @functools.lru_cache(None)
            def evaluate(expr, replacements=replacements):
                if expr in replacements:
                    return replacements[expr]
                args = tuple(evaluate(arg) for arg in expr.args)
                return expr if args == expr.args else expr.func(*args)

            args = tree_map_only(torch.Tensor, lambda t: t.fill_(1), make_args(*point))
            expected = op(*args)
            actual = tuple(
                int(evaluate(s.node.expr)) if isinstance(s, torch.SymInt) else s
                for s in output.stride()
            )
            with self.subTest(sizes=point):
                self.assertEqual(actual, expected.stride())
                if check_dtype:
                    self.assertEqual(output.dtype, expected.dtype)

    @dtypes(torch.int32, torch.int64)
    @parametrize("cpp_fake", (False, True))
    @parametrize("scalar", (False, True))
    @parametrize("op", ("add", "mul", "div", "le", "eq", "ne", "bitwise_and"))
    def test_contiguous_broadcast_unbacked_strides(
        self, device, dtype, cpp_fake, scalar, op
    ):
        def make_args(n):
            x = torch.empty_strided((n, 1), (1, 8), device=device, dtype=dtype)
            if scalar:
                return x, 1
            return x, torch.empty_strided(
                (1, 1), (2, 1), device=device, dtype=torch.int64
            )

        self._check_unbacked_strides(
            cpp_fake,
            make_args,
            getattr(torch, op),
            [(n,) for n in range(4)],
            check_dtype=True,
            uncached=not cpp_fake,
        )

    @dtypes(torch.int32, torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("cpp_fake", (False, True))
    @parametrize("arguments", ("scalar_base", "scalar_exponent", "tensors"))
    @parametrize("scalar", (1.0, 2.0, 3.0))
    def test_pow_unbacked_strides(self, device, dtype, cpp_fake, arguments, scalar):
        def make_args(n):
            x = torch.empty_strided((n, 2), (1, n), device=device, dtype=dtype)
            y = torch.empty_strided((n, 2), (2, 1), device=device, dtype=dtype)
            if arguments == "scalar_base":
                return scalar, x
            return x, scalar if arguments == "scalar_exponent" else y

        self._check_unbacked_strides(
            cpp_fake, make_args, torch.pow, [(n,) for n in range(4)]
        )

    @parametrize("cpp_fake", (False, True))
    def test_unbacked_strides_contiguous_device_policy(self, device, cpp_fake):
        mode, (u,) = _unbacked_fake_mode(cpp_fake, 1)
        # Devices without noncontiguous support (HPU) make refs outputs contiguous.
        with mode:
            output = torch._refs.neg(torch.empty_strided((u, 2), (1, u), device=device))
            self.assertEqual(output.contiguous().stride(), (2, 1))

    @parametrize("cpp_fake", (False, True))
    @parametrize(
        "dtype_pair",
        (
            ("float16", "float16"),
            ("int32", "float32"),
            ("float16", "float32"),
            ("float32", "float64"),
        ),
    )
    @parametrize("pred_stride", ((0, 0, 0), (0, 3, 1), (1, 3, 0)))
    @parametrize("pred_dtype", (torch.bool, torch.uint8))
    def test_where_unbacked_strides(
        self, device, cpp_fake, dtype_pair, pred_stride, pred_dtype
    ):
        left_dtype, right_dtype = (getattr(torch, name) for name in dtype_pair)

        def make_args(n):
            return (
                torch.empty_strided(
                    (n, 2, 2), pred_stride, device=device, dtype=pred_dtype
                ),
                torch.empty_strided(
                    (n, 2, 2), (0, 3, 1), device=device, dtype=left_dtype
                ),
                torch.empty_strided(
                    (n, 2, 2), (1, 3, 0), device=device, dtype=right_dtype
                ),
            )

        self._check_unbacked_strides(
            cpp_fake, make_args, torch.where, [(n,) for n in range(3)]
        )

    @dtypes(torch.int32, torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("cpp_fake", (False, True))
    @parametrize("op", ("eq", "ne", "lt", "le", "gt", "ge"))
    def test_scalar_unbacked_strides(self, device, dtype, cpp_fake, op):
        def make_args(n):
            x = torch.empty_strided((n, 2, 2), (0, 3, 1), device=device, dtype=dtype)
            return x, 1.5

        self._check_unbacked_strides(
            cpp_fake, make_args, getattr(torch, op), [(n,) for n in range(3)]
        )

    @dtypes(torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    @parametrize("cpp_fake", (False, True))
    @parametrize("op", ("bitwise_and", "bitwise_or", "bitwise_xor"))
    def test_bitwise_unbacked_strides(self, device, dtype, cpp_fake, op):
        def make_args(n):
            return (
                torch.empty_strided((n, 2, 2), (0, 3, 1), device=device, dtype=dtype),
                torch.empty_strided(
                    (n, 2, 2), (1, 3, 0), device=device, dtype=torch.int64
                ),
            )

        self._check_unbacked_strides(
            cpp_fake, make_args, getattr(torch, op), [(n,) for n in range(3)]
        )

    @parametrize("cpp_fake", (False, True))
    @parametrize(
        "dtype_pair",
        (
            ("int32", "float32"),
            ("float16", "float32"),
            ("bfloat16", "float16"),
            ("float32", "float64"),
        ),
    )
    @parametrize("op", ("add", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge"))
    def test_mixed_dtype_unbacked_strides(self, device, cpp_fake, dtype_pair, op):
        if not cpp_fake and op in ("eq", "le") and device == "cpu":
            self.skipTest(
                "FakeTensorMode keeps eq.Tensor and le.Tensor on the C++ meta path"
            )
        left_dtype, right_dtype = (getattr(torch, name) for name in dtype_pair)
        layouts = (
            lambda n: ((0, 3, 1), (1, 3, 0)),
            lambda n: ((1, 2 * n, n), (4, 1, 2)),
            lambda n: ((n + 1, 3, 1), (1, n + 2, 3)),
        )
        for index, layout in enumerate(layouts):

            def make_args(n, layout=layout):
                left, right = layout(n)
                return (
                    torch.empty_strided(
                        (n, 2, 2), left, device=device, dtype=left_dtype
                    ),
                    torch.empty_strided(
                        (n, 2, 2), right, device=device, dtype=right_dtype
                    ),
                )

            with self.subTest(layout=index):
                self._check_unbacked_strides(
                    cpp_fake, make_args, getattr(torch, op), [(n,) for n in range(3)]
                )

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("cpp_fake", (False, True))
    def test_unbacked_output_strides(self, device, dtype, cpp_fake):
        operations = {
            "add": lambda x: torch.add(x, x),
            "mul": lambda x: torch.mul(x, x),
            "neg": torch.neg,
            "add_scalar": lambda x: torch.add(x, 1),
            "mul_scalar": lambda x: torch.mul(x, 2),
            "sub_scalar": lambda x: torch.sub(x, 1),
            "div_scalar": lambda x: torch.div(x, 2),
            "pow_scalar": lambda x: torch.pow(x, 2),
            "clamp": lambda x: torch.clamp(x, 0, 1),
            "round": torch.round,
            "exp": torch.exp,
            "sqrt": torch.sqrt,
            "max": lambda x: torch.maximum(x, x),
            "eq": lambda x: torch.eq(x, x),
            "addcmul": lambda x: torch.addcmul(x, x, x),
            "addcdiv": lambda x: torch.addcdiv(x, x, x),
            "where": lambda x: torch.where(
                torch.empty_strided(
                    x.shape, x.stride(), device=x.device, dtype=torch.bool
                ),
                x,
                x,
            ),
            "lerp": lambda x: torch.lerp(x, x, 0.5),
        }
        points = list(itertools.product((0, 1, 2), repeat=2))
        for layout, geometry in UNBACKED_LAYOUTS.items():

            def make_args(m, n, geometry=geometry):
                shape, stride = geometry(m, n)
                return (torch.empty_strided(shape, stride, device=device, dtype=dtype),)

            for name, op in operations.items():
                with self.subTest(layout=layout, op=name):
                    self._check_unbacked_strides(cpp_fake, make_args, op, points)


instantiate_device_type_tests(ElementwiseSymbolicLayoutTest, globals())


class ElementwiseStrideCodegenTest(TestCase):
    @skipCUDAIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @parametrize("rank", (1, 2, 3, 4, 5))
    @parametrize("mode", ("unary", "binary", "scalar", "cast"))
    def test_native_strides(self, device, rank, mode):
        import ctypes

        import sympy

        from torch._inductor.codecache import CppCodeCache
        from torch.utils._sympy.functions import ElementwiseOutputStride
        from torch.utils._sympy.printers import CppPrinter

        inputs = 2 if mode == "binary" else 1
        allow_fast = mode != "scalar"
        preserve_dense = mode == "cast"
        cases = []
        for m, n in itertools.product((0, 1, 2), repeat=2):
            if rank == 1:
                cases.append(((m,), (n + 1,), (n + 2,)))
            else:
                shape = (*(2,) * (rank - 2), m, n)
                prefix = tuple(m * n * 2**i for i in reversed(range(rank - 2)))
                cases.append((shape, (*prefix, n + 1, m + 1), (*prefix, n + 2, m + 2)))
                cases.append((shape, (*prefix, 1, m), (*prefix, n, 1)))
        if rank == 4:
            for m, n in itertools.product((0, 1, 2), repeat=2):
                shape = (2, m, 2, n)
                step = (2 * m * n, 1, m * n, m)
                cases.append((shape, step, step))
        shape = (1,) * rank
        step = (1 << 35, *(1,) * (rank - 1))
        cases.append((shape, step, step))
        if rank > 1:
            shape = (0, *(1,) * (rank - 2), 1 << 35)
            step = tuple(torch.empty(shape, device=device).stride())
            cases.append((shape, step, step))
        rows = []
        expected = []
        for shape, step, other_step in cases:
            x = torch.empty_strided(shape, step, device=device, dtype=torch.float32)
            if mode == "binary":
                y = torch.empty_strided(
                    shape, other_step, device=device, dtype=torch.float32
                )
                result = torch.add(x, y)
            elif mode == "scalar":
                result = torch.add(x, 1)
            elif mode == "cast":
                result = x.to(torch.float64)
            else:
                result = torch.neg(x)
            rows.append(
                [*shape, *step, *other_step, int(allow_fast), int(preserve_dense)]
                if inputs == 2
                else [*shape, *step, int(allow_fast), int(preserve_dense)]
            )
            expected.append(result.stride())
        data = torch.tensor(rows, device=device, dtype=torch.int64)
        output = torch.empty((len(rows), rank), device=device, dtype=torch.int64)
        if device.startswith("cuda"):
            import triton
            import triton.language as tl

            from torch._inductor.runtime.triton_helpers import elementwise_output_stride

            @triton.jit
            def stride_kernel(data, output, RANK: tl.constexpr, INPUTS: tl.constexpr):
                row = tl.program_id(0)
                sizes = ()
                for i in tl.static_range(RANK):
                    sizes += (tl.load(data + row * (RANK * (INPUTS + 1) + 2) + i),)
                strides = ()
                for t in tl.static_range(INPUTS):
                    entry = ()
                    for i in tl.static_range(RANK):
                        entry += (
                            tl.load(
                                data
                                + row * (RANK * (INPUTS + 1) + 2)
                                + RANK * (t + 1)
                                + i
                            ),
                        )
                    strides += (entry,)
                allow_fast = tl.load(
                    data + row * (RANK * (INPUTS + 1) + 2) + RANK * (INPUTS + 1)
                )
                preserve_dense = tl.load(
                    data + row * (RANK * (INPUTS + 1) + 2) + RANK * (INPUTS + 1) + 1
                )
                for i in tl.static_range(RANK):
                    value = elementwise_output_stride(
                        sizes, strides, i, allow_fast, preserve_dense
                    )
                    tl.store(output + row * RANK + i, value)

            stride_kernel[(len(rows),)](data, output, rank, inputs)
        else:
            width = rank * (inputs + 1) + 2
            args = tuple(
                sympy.Symbol(f"data[row * {width} + {i}]", integer=True)
                for i in range(width)
            )
            statements = []
            for dim in range(rank):
                expr = ElementwiseOutputStride(
                    dim, rank, args[-2], args[-1], *args[:-2]
                )
                statements.append(
                    f"output[row * {rank} + {dim}] = {CppPrinter().doprint(expr)};"
                )
            code = (
                '#include <cstdint>\nextern "C" void evaluate(const int64_t* data, int64_t* output, int64_t rows) { for (int64_t row=0; row<rows; ++row) {'
                + "\n".join(statements)
                + "}}"
            )
            lib = CppCodeCache.load(code)
            lib.evaluate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            lib.evaluate(data.data_ptr(), output.data_ptr(), len(rows))
        self.assertEqual(
            output, torch.tensor(expected, device=device, dtype=torch.int64)
        )


instantiate_device_type_tests(
    ElementwiseStrideCodegenTest, globals(), only_for=("cpu", "cuda")
)

COMPILED_LAYOUT_DTYPES = FLOAT_DTYPES


def check_unbacked_outputs(test, fn, device, counts, numerics):
    """Compile fn(mask1, mask2) -> (out, out + 1, out.stride()) once, with unbacked sizes
    m, n taken from the mask counts, and compare every (m, n) in `counts` with eager,
    including tensor strides. Requires one frame, a generated kernel and out.stride()
    matching the reported strides. Needs capture_dynamic_output_shape_ops=True.
    """
    arange = torch.arange(4, device=device)
    results = test.check_strict(
        fn,
        *[(arange < m, arange < n) for m, n in counts],
        numerics=numerics,
        options={"triton.cudagraphs": False},
        dynamic=True,
        strides=True,
        kernel=True,
        frames=1,
    )
    for actual, _ in results:
        test.assertEqual(actual[2], actual[0].stride())


@REQUIRES_NVIDIA_TRITON
class CompiledSymbolicLayoutTest(StrictNumericsTestCase):
    @dtypes(*COMPILED_LAYOUT_DTYPES)
    @parametrize("views", ("repeated", "distinct", "base", "input"))
    @parametrize("numerics", STRICT_MODES)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_output_aliases(self, device, dtype, views, numerics):
        def fn(x, mask):
            n = torch.nonzero(mask).shape[0]
            y = x[:n].transpose(0, 1)
            if views != "input":
                y = torch.neg(y)
            if views == "base":
                return y, y.transpose(0, 1)
            if views == "distinct":
                return y.transpose(0, 1), y[:, :1]
            return y.transpose(0, 1), y.transpose(0, 1)

        def inputs(n):
            x = torch.ones((4, 2), device=device, dtype=dtype)
            return x, torch.arange(4, device=device) < n

        counter = CompileCounterWithBackend("inductor")
        results = self.check_strict(
            fn,
            *(functools.partial(inputs, n) for n in range(4)),
            numerics=numerics,
            options={"force_disable_caches": True, "triton.cudagraphs": False},
            backend=counter,
            dynamic=True,
            strides=True,
        )
        for actual, expected in results:
            self.assertTrue(torch._C._is_alias_of(*actual))
            expected[0].fill_(7)
            actual[0].fill_(7)
            assert_strict_equal(actual[1], expected[1])
        self.assertGreater(counter.frame_count, 0)

    @dtypes(*COMPILED_LAYOUT_DTYPES)
    @parametrize("op", ("add", "mul", "neg"))
    @parametrize("numerics", STRICT_MODES)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_layouts(self, device, dtype, op, numerics):
        for layout, geometry in UNBACKED_LAYOUTS.items():

            def fn(mask1, mask2, geometry=geometry):
                m = torch.nonzero(mask1).shape[0]
                n = torch.nonzero(mask2).shape[0]
                x = torch.empty_strided(*geometry(m, n), device=device, dtype=dtype)
                x.fill_(0.5)
                out = torch.neg(x) if op == "neg" else getattr(torch, op)(x, x)
                return out, out + 1, out.stride()

            with self.subTest(layout=layout):
                counts = itertools.product(range(3), repeat=2)
                check_unbacked_outputs(self, fn, device, counts, numerics)


instantiate_device_type_tests(CompiledSymbolicLayoutTest, globals(), only_for="cuda")


@instantiate_parametrized_tests
class StrictNumericsConfigTest(TestCase):
    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA Triton backend")
    @parametrize("strict_pointwise", (False, True))
    @parametrize("device_type", ("cuda", "hip", "xpu"))
    def test_compile_options_request_libdevice_options_when_supported(
        self, strict_pointwise, device_type
    ):
        import triton

        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        tuner = SimpleNamespace(device_props=SimpleNamespace(type=device_type))
        cfg = triton.Config({})
        meta = {
            "num_warps": 4,
            "num_stages": 1,
            "debug": False,
            "strict_pointwise": strict_pointwise,
        }
        options = CachingAutotuner._create_compile_options(tuner, cfg, meta)
        expected = {}
        if device_type == "cuda" and strict_pointwise and strict_libdevice_supported():
            expected = {
                "enable_precise_libdevice": True,
                "enable_libdevice_fp64_fusion": True,
                "libdevice_fp64_fusion_roots": ("__nv_pow",),
            }
        requested = {k: v for k, v in options.items() if "libdevice" in k}
        self.assertEqual(requested, expected)

    @parametrize("numerics", NUMERICS_MODES)
    @config.patch({"triton.enable_pdl": False})
    def test_config_patch_enables_eager_numerics(self, numerics):
        from torch._inductor.codegen.triton import TritonKernel

        enabled = numerics in ("strict_pointwise", "strict")
        reduction_enabled = numerics in ("strict_reduction", "strict")
        with config.patch(_numerics_options("strict", False)):
            with config.patch(numerics=numerics):
                self.assertEqual(config.strict_pointwise, enabled)
                self.assertEqual(config.strict_reduction, reduction_enabled)
                self.assertEqual(
                    TritonKernel.triton_meta_common()["strict_pointwise"], enabled
                )
                self.assertEqual(
                    _effective_numerics(), dict.fromkeys(EFFECTIVE_NUMERICS, enabled)
                )
            self.assertTrue(config.strict_pointwise)
            self.assertTrue(config.strict_reduction)
            self.assertEqual(
                _effective_numerics(), dict.fromkeys(EFFECTIVE_NUMERICS, True)
            )
        with config.patch(_numerics_options(numerics, True)):
            self.assertEqual(config.strict_pointwise, enabled)
            self.assertEqual(config.strict_reduction, reduction_enabled)
            self.assertEqual(
                _effective_numerics(), dict.fromkeys(EFFECTIVE_NUMERICS, True)
            )

    @parametrize("enabled", (False, True))
    def test_strict_pointwise_enables_eager_numerics(self, enabled):
        with config.patch(_numerics_options("default", False)):
            with config.patch(strict_pointwise=enabled):
                self.assertEqual(config.numerics, "default")
                self.assertEqual(
                    _effective_numerics(), dict.fromkeys(EFFECTIVE_NUMERICS, enabled)
                )
            self.assertFalse(config.strict_pointwise)
            self.assertEqual(
                _effective_numerics(), dict.fromkeys(EFFECTIVE_NUMERICS, False)
            )

    @parametrize("numerics", NUMERICS_MODES)
    def test_env_enables_eager_numerics(self, numerics):
        enabled = numerics in ("strict_pointwise", "strict")
        reduction_enabled = numerics in ("strict_reduction", "strict")
        env = os.environ.copy()
        env["TORCHINDUCTOR_NUMERICS"] = numerics
        env["TORCHINDUCTOR_EMULATE_DIVISION_ROUNDING"] = "0"
        env["TORCHINDUCTOR_EMULATE_PRECISION_CASTS"] = "0"
        output = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "from torch._inductor import config; "
                    "print(config.strict_reduction, config.strict_pointwise, "
                    "config.eager_numerics.division_rounding, "
                    "config.eager_numerics.disable_ftz, "
                    "config.emulate_precision_casts)"
                ),
            ],
            env=env,
            text=True,
        )
        self.assertEqual(
            output.split(),
            [str(reduction_enabled)] + [str(enabled)] * (1 + len(EFFECTIVE_NUMERICS)),
        )


def _compile_without_decompositions(gm, inputs):
    from torch._inductor.compile_fx import compile_fx

    return compile_fx(gm, inputs, decompositions={})


class StrictNumericsFallbackTest(StrictNumericsTestCase):
    @dtypes(torch.float64)
    @parametrize("numerics", STRICT_MODES)
    def test_foreach_inplace_tensor_list(self, device, dtype, numerics):
        def inputs():
            a = torch.arange(4, device=device, dtype=dtype)
            return a, torch.ones_like(a)

        self.check_strict(
            lambda a, b: torch._foreach_add_([a, b], 1), inputs, numerics=numerics
        )

    @ops(
        [op for op in op_db if op.name == "logit"],
        allowed_dtypes=(torch.bool, torch.int64),
    )
    @parametrize("numerics", NUMERICS_MODES)
    def test_logit_integer_promotion(self, device, dtype, op, numerics):
        # Default numerics need not match eager exactly, so compare with tolerances.
        for sample in op.sample_inputs(device, dtype, requires_grad=False):

            def fn(x, sample=sample):
                return op.op(x, *sample.args, **sample.kwargs)

            actual = torch.compile(fn, fullgraph=True, options={"numerics": numerics})(
                sample.input
            )
            expected = fn(sample.input)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual, expected)

    @dtypes(torch.float32, torch.float64)
    @parametrize("numerics", NUMERICS_MODES)
    def test_log_ndtr_without_decompositions(self, device, dtype, numerics):
        x = edge_values(dtype).to(device)
        if (
            device.startswith("cuda")
            and torch.version.hip is None
            and numerics in STRICT_MODES
        ):
            self.check_strict(
                torch.special.log_ndtr,
                (x,),
                numerics=numerics,
                backend=_compile_without_decompositions,
                code=("triton_helpers.aten_log_ndtr",),
            )
            return
        # Default numerics need not match eager exactly, so compare with tolerances.
        compiled = torch.compile(
            torch.special.log_ndtr,
            backend=_compile_without_decompositions,
            fullgraph=True,
        )
        with config.patch(numerics=numerics, fx_graph_cache=False):
            actual = compiled(x)
        self.assertEqual(actual, torch.special.log_ndtr(x))

    @dtypes(*FLOAT_DTYPES)
    @parametrize("numerics", ("default", "strict_reduction"))
    @parametrize("decimals", (-3, 3, 5))
    def test_round_decimals_without_decompositions(
        self, device, dtype, numerics, decimals
    ):
        x = torch.arange(-1000, 1000, device=device, dtype=dtype) / 777
        self.check_strict(
            lambda x: torch.round(x, decimals=decimals),
            (x,),
            numerics=numerics,
            backend=_compile_without_decompositions,
            fallbacks=(),
        )


instantiate_device_type_tests(
    StrictNumericsFallbackTest, globals(), only_for=("cpu", "cuda")
)


_CAPTURE_DYNAMIC_SHAPES = {"capture_dynamic_output_shape_ops": True}
_LARGE_6GB = (largeTensorTest("6GB", inductor=True),)


def _byte_offset_split_input(shape, device, dtype):
    """Rows 1 GiB apart holding 1, large, -large, 2, 3, so an order change is visible."""
    stride = (1 << 30) // dtype.itemsize
    x = torch.empty_strided(
        shape, (stride, 1)[: len(shape)], device=device, dtype=dtype
    )
    x.fill_(0)
    large = 1e4 if dtype == torch.float16 else 1e20
    for i, value in zip(range(shape[0]), (1, large, -large, 2, 3), strict=False):
        x[i] = value
    return x


def _byte_offset_sum(p, x):
    axis = {"reduce_outer": 0, "reduce_inner": 1}.get(p.layout)
    return x.sum(dim=axis)


def _unbacked_byte_offset_sum(p, x, mask):
    count = mask.nonzero().size(0)
    return x.as_strided((count,), (x.stride(0),)).sum()


def _unbacked_byte_offset_axes_sum(p, x, mask):
    count = mask.nonzero().size(0)
    view = x.as_strided((count, 2), (x.stride(0), 1))
    return (view.t() if p.transposed else view).sum(p.axis)


def _masked_calls(x, length, counts):
    return [(x, torch.arange(length, device=x.device) < count) for count in counts]


# case: (shape, leading elements skipped for misalignment, reduced dims, widen dtype)
_CUDA_SUM_ORDER = {
    "global": ((262147,), 0, None, False),
    "global_outer": ((32771, 17), 0, (0,), False),
    "aligned_inner": ((8, 1025), 0, (1,), True),
    "unaligned_inner": ((8, 1025), 1, (1,), True),
    "unaligned_outer": ((8, 64), 1, (0,), False),
    "singleton": ((8, 1, 33), 0, (1,), False),
    "dtype_conversion": ((8, 16, 33), 0, (0, 2), True),
}


def _cuda_sum_order(p, x):
    _, _, dims, widen = _CUDA_SUM_ORDER[p.case]
    wide = torch.float64 if x.dtype != torch.float64 else torch.float32
    return x.sum(dim=dims, dtype=wide if widen else x.dtype)


def _cuda_sum_order_input(p):
    shape, shift, _, _ = _CUDA_SUM_ORDER[p.case]
    x = torch.randn(math.prod(shape) + shift, device=p.device, dtype=p.dtype)
    return (x[shift:].reshape(shape),)


def _addr_inputs(p):
    n, m = p.shape
    x = torch.randn(n * 2, m * 2, device=p.device, dtype=p.dtype)
    a = x[::2, 1::2] if p.strided else x[:n, :m].contiguous()
    a[0, :5] = torch.tensor(
        [math.nan, math.inf, -math.inf, -0.0, 0.0], device=p.device, dtype=p.dtype
    )
    b = torch.randn(n, device=p.device, dtype=p.dtype)
    c = torch.randn(m, device=p.device, dtype=p.dtype)
    return a, b, c


def _addr_unbacked_scales_calls(p):
    a = torch.randn(16, 33, device=p.device, dtype=p.dtype)
    a[0, 0] = math.nan
    b = torch.randn(16, device=p.device, dtype=p.dtype)
    c = torch.randn(33, device=p.device, dtype=p.dtype)
    scales = ((0.75, 0.3), (0.0, 0.25), (1e-50, 0.3), (1.0, 1.0))
    return [
        (a, b, c, torch.tensor(s, device=p.device, dtype=torch.float64)) for s in scales
    ]


def _vector_sum_stride_calls(p):
    x = torch.randn(1024, device=p.device, dtype=p.dtype)
    arange = torch.arange(16, device=p.device)
    return [
        (x, arange < length, arange < stride)
        for length, stride in ((0, 0), (1, 0), (3, 1), (8, 3), (16, 8), (16, 16))
    ]


def _compound_stride_input(p):
    stride = 1 << 28
    x = torch.empty((8 * stride + 2,), device=p.device, dtype=p.dtype)
    x[0], x[1] = 1, 2
    for count in (1, 3, 8):
        x[count * stride], x[count * stride + 1] = 3, 4
    return x


def _floor_capture_inputs(p):
    divisor = torch.ones((3, 11), device=p.device, dtype=p.dtype)
    if p.transposed:
        divisor = divisor.t()
    return _cpu_dividend(p.dtype), divisor


def _mvlgamma_inputs(p):
    x = torch.linspace(
        p.p / 2 + 1, p.p / 2 + 30, 257 * 3, device=p.device, dtype=p.dtype
    ).reshape(3, 257)
    return (x.t() if p.transposed else x,)


def _runtime_alignment_calls(p):
    aligned = torch.randn(8, 64, device=p.device, dtype=p.dtype)
    unaligned = torch.randn(8 * 64 + 1, device=p.device, dtype=p.dtype)[1:]
    return [(aligned,), (unaligned.reshape(8, 64),), (aligned,)]


def _cpu_dividend(dtype):
    return torch.tensor(
        1.999 if dtype == torch.bfloat16 else 1.9999, dtype=torch.float64
    )


def _addcdiv_operands(p):
    def operand(start, end):
        return torch.linspace(start, end, 1024, device=p.device, dtype=p.dtype)

    return tuple(
        t.requires_grad_() for t in (operand(-3, 3), operand(2, -2), operand(0.3, 2.9))
    )


def _addcdiv_grad(out):
    return torch.linspace(-2, 2, out.numel(), device=out.device, dtype=out.dtype)


STRICT_CASES += [
    Case(
        "cpu_scalar_floor_capture",
        lambda p, a, b: torch.div(a, b, rounding_mode="floor"),
        _floor_capture_inputs,
        grid={
            "dynamic": (False, True),
            "transposed": (False, True),
            "backend": ("aot_eager", "inductor"),
        },
        check=lambda p: {
            "backend": p.backend,
            "dynamic": p.dynamic,
            # aot_eager ignores Inductor numerics; keep the ambient setting for it.
            "numerics": "strict_pointwise"
            if p.backend == "inductor"
            else config.numerics,
            "kernel": p.backend == "inductor",
            "fallbacks": () if p.backend == "inductor" else None,
        },
        extra=lambda test, results, p: test.assertEqual(
            results[0][0].device, results[0][1].device
        ),
    ),
    Case(
        "symbolic_scalar_mul",
        lambda p, x: x * x.shape[0],
        lambda p: (
            torch.full(
                (2049 if p.dtype == torch.float16 else 257,),
                1.5,
                device=p.device,
                dtype=p.dtype,
            ),
        ),
        dtypes=HALF_DTYPES,
        grid={"upcast": (False, True)},
        check={
            "numerics": "strict_pointwise",
            "dynamic": True,
            "kernel": True,
            "fallbacks": (),
        },
    ),
    Case(
        "cube_fused_consumers",
        lambda p, x: {
            "cube": lambda c: c.pow(3),
            "negative_square": lambda c: c.pow(-2),
        }[p.consumer](x.pow(3)),
        lambda p: (torch.linspace(-1.3, 1.3, 1024, device=p.device).to(p.dtype),),
        dtypes=HALF_DTYPES,
        grid={
            "numerics": STRICT_MODES,
            "upcast": (False, True),
            "consumer": ("cube", "negative_square"),
        },
        check={"kernel": True, "fallbacks": ()},
    ),
    Case(
        "cpu_scalar_arithmetic",
        lambda p, x, c: (
            x * c,
            c * x,
            x + c,
            c + x,
            x - c,
            torch.sub(x, c, alpha=3),
            torch.add(c, x, alpha=0.3),
        ),
        lambda p: (
            bit_patterns(p.dtype, p.device),
            torch.tensor(1.1, dtype=getattr(torch, p.scalar_dtype)),
        ),
        dtypes=HALF_DTYPES,
        grid={"numerics": STRICT_MODES, "scalar_dtype": ("float32", "float64")},
        check={"kernel": True, "fallbacks": ()},
    ),
    Case(
        "scalar_power",
        # The fused square sees the power before any store rounds it.
        lambda p, x, exponent: (x.pow(exponent), x.pow(exponent).pow(2)),
        lambda p: (
            torch.linspace(-2.0, 2.0, 8192, device=p.device, dtype=p.dtype),
            (
                torch.tensor(p.exponent, dtype=torch.float64)
                if p.source == "cpu_tensor"
                else p.exponent
            ),
        ),
        grid={
            # 3.0001 and -2.0001 round to 3 and -2 in fp16/bf16, 3.0000001 also in fp32.
            "exponent": (
                0.0,
                1.0,
                2.0,
                3.0,
                -2.0,
                -1.0,
                0.5,
                -0.5,
                0.7,
                3.0001,
                -2.0001,
                3.0000001,
            ),
            "source": ("cpu_tensor", "python"),
            "upcast": (False, True),
        },
        check={"numerics": "strict_pointwise", "kernel": True, "fallbacks": ()},
    ),
    Case(
        "generated_sum_byte_offset_split",
        _byte_offset_sum,
        lambda p: (
            _byte_offset_split_input(
                (p.width,) if p.layout == "vector" else (p.width, 2), p.device, p.dtype
            ),
        ),
        grid={
            "width": (3, 5),
            "layout": ("vector", "reduce_all", "reduce_outer", "reduce_inner"),
        },
        check={"fallbacks": (), "code": ("triton_helpers.cuda_native_sum",)},
        decorators=_LARGE_6GB,
    ),
    Case(
        "generated_unbacked_sum_byte_offset_split",
        _unbacked_byte_offset_sum,
        lambda p: _masked_calls(
            _byte_offset_split_input((p.width,), p.device, p.dtype),
            p.width,
            range(p.width + 1),
        ),
        grid={"width": (3, 5)},
        check={"dynamo": _CAPTURE_DYNAMIC_SHAPES, "fallbacks": ("nonzero.default",)},
        decorators=_LARGE_6GB,
    ),
    Case(
        "generated_unbacked_sum_byte_offset_split_axes",
        _unbacked_byte_offset_axes_sum,
        lambda p: _masked_calls(
            _byte_offset_split_input((5, 2), p.device, p.dtype), 5, range(6)
        ),
        grid={"axis": (0, 1, (0, 1)), "transposed": (False, True)},
        check={"dynamo": _CAPTURE_DYNAMIC_SHAPES, "fallbacks": ("nonzero.default",)},
        # The last row's byte offset must overflow int32.
        extra=lambda test, results, p: test.assertGreater(
            4 * ((1 << 30) // p.dtype.itemsize) * p.dtype.itemsize,
            torch.iinfo(torch.int32).max,
        ),
        decorators=_LARGE_6GB,
    ),
    Case(
        "generated_unbacked_vector_sum_stride",
        lambda p, x, length_mask, stride_mask: x.as_strided(
            (length_mask.nonzero().size(0),), (stride_mask.nonzero().size(0),)
        ).sum(),
        _vector_sum_stride_calls,
        check={"dynamo": _CAPTURE_DYNAMIC_SHAPES},
    ),
    Case(
        "generated_unbacked_sum_compound_stride",
        lambda p, x, mask: x.as_strided(
            (2, 2), (mask.nonzero().size(0) * (1 << 28), 1)
        ).sum(0),
        lambda p: _masked_calls(_compound_stride_input(p), 8, (0, 1, 3, 8)),
        check={"dynamo": _CAPTURE_DYNAMIC_SHAPES},
        decorators=(largeTensorTest("20GB", inductor=True),),
    ),
    Case(
        "generated_unbacked_sum",
        lambda p, x, mask: x[mask][:: p.stride].sum(),
        lambda p: _masked_calls(
            torch.randn(p.length, device=p.device, dtype=p.dtype),
            p.length,
            dict.fromkeys(
                (0, 1, 31, 127, 128, min(p.length, 4096), p.length // 2, p.length)
            ),
        ),
        grid={"length": (1024, 262144), "stride": (1, 2)},
        check={"dynamo": _CAPTURE_DYNAMIC_SHAPES},
    ),
    Case(
        "generated_unbacked_sum_geometry",
        lambda p, x, mask: (x[mask].t() if p.transposed else x[mask]).sum(p.axis),
        lambda p: _masked_calls(
            torch.randn(4096, 33, device=p.device, dtype=p.dtype),
            4096,
            (0, 1, 3, 31, 127, 128, 4096),
        ),
        grid={"axis": (0, 1, (0, 1)), "transposed": (False, True)},
        check={"dynamo": _CAPTURE_DYNAMIC_SHAPES},
    ),
    Case(
        "generated_unbacked_sum_stride_order",
        lambda p, x, mask: x.as_strided((8, 8), (mask.nonzero().size(0), 3)).sum(),
        lambda p: _masked_calls(
            torch.randn(512, device=p.device, dtype=p.dtype), 16, (0, 1, 2, 3, 4, 8, 16)
        ),
        dtypes=(torch.float32, torch.float64),
        check={"dynamo": _CAPTURE_DYNAMIC_SHAPES},
    ),
    Case(
        "mvlgamma_scalar_t_rounding",
        lambda p, x: torch.mvlgamma(x, p.p),
        _mvlgamma_inputs,
        dtypes=HALF_DTYPES,
        grid={"numerics": STRICT_MODES, "p": (3, 9, 16), "transposed": (False, True)},
    ),
    Case(
        "generated_mvlgamma_larger_p",
        lambda p, x: torch.mvlgamma(x, p.p),
        _mvlgamma_inputs,
        grid={"p": (17, 32, 128, 257), "transposed": (False, True)},
    ),
    Case(
        "addr_native_arithmetic",
        lambda p, a, b, c: torch.addr(a, b, c, beta=p.scales[0], alpha=p.scales[1]),
        _addr_inputs,
        grid={
            "numerics": STRICT_MODES,
            "shape": ((16, 33), (32, 32), (48, 32)),
            "scales": (
                (1.0, 1.0),
                (0.0, 0.25),
                (0.75, 0.3),
                (-1.5, 2.0),
                (0.0, math.nan),
                (math.inf, 0.0),
                (1e-50, 0.3),
            ),
            "strided": (False, True),
        },
        # float32/float64 addr with a nonzero beta scales self into the product with an fma.
        check=lambda p: {
            "fallbacks": (),
            "kernel": True,
            "code": ("tl.fma",)
            if p.scales[0] != 0 and p.dtype in (torch.float32, torch.float64)
            else (),
        },
    ),
    Case(
        "addr_unbacked_scales",
        lambda p, a, b, c, scales: torch.addr(
            a, b, c, beta=scales[0].item(), alpha=scales[1].item()
        ),
        _addr_unbacked_scales_calls,
        grid={"numerics": STRICT_MODES},
        check={"dynamo": {"capture_scalar_outputs": True}},
    ),
    Case(
        "generated_cuda_sum_order",
        _cuda_sum_order,
        _cuda_sum_order_input,
        grid={"case": tuple(_CUDA_SUM_ORDER)},
        check={"fallbacks": (), "code": ("triton_helpers.cuda_native_sum",)},
    ),
    Case(
        "cuda_sum_runtime_alignment",
        lambda p, x: x.sum(0),
        _runtime_alignment_calls,
        check={"frames": 1},
    ),
]


# Batch norm, masked sums and other generated reductions.

_NO_FALLBACK = {"fallbacks": ()}
_NATIVE_SUM = {"fallbacks": (), "code": ("triton_helpers.cuda_native_sum",)}
_NATIVE_MASKED_SUM = {
    "fallbacks": (),
    "code": ("triton_helpers.cuda_masked_sum_combine",),
}
_BN_BACKWARD_FUSED = {
    "fallbacks": (),
    "code": ("triton_helpers.cuda_bn_backward_fused_statistics",),
}
_BN_CL_SHAPES = (
    (1, 3, 1, 1),
    (4, 3, 1, 1),
    (4, 16, 5, 7),
    (4, 17, 8, 9),
    (1, 65, 3, 37),
    (65, 33, 3, 37),
    (16385, 3, 1, 33),
    (16385, 64, 1, 33),
)
_CUDNN_BN_DTYPES = (torch.float16, torch.float32, torch.float64)


def _bn_stat_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def _channels_last(x):
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    return x.contiguous(memory_format=fmt)


def _bn_parameters(x, *, weight=True, bias=True, running=True, var_offset=1):
    """(weight, bias, mean, var) per channel of x; weight is True, None or a tensor."""
    stat_dtype = _bn_stat_dtype(x.dtype)
    if weight is True:
        weight = torch.randn(x.shape[1], device=x.device, dtype=stat_dtype)
    like = x.new_empty(x.shape[1], dtype=stat_dtype) if weight is None else weight
    bias = torch.randn_like(like) if bias else None
    if not running:
        return weight, bias, None, None
    return weight, bias, torch.randn_like(like), torch.rand_like(like) + var_offset


def _bn_backward_inputs(x, training, *, eps=1e-5, **parameters):
    """(grad, x, weight, mean, var, save_mean, save_invstd) from native_batch_norm."""
    weight, bias, mean, var = _bn_parameters(x, **parameters)
    _, save_mean, save_invstd = torch.ops.aten.native_batch_norm.default(
        x, weight, bias, mean, var, training, 0.0, eps
    )
    return torch.randn_like(x), x, weight, mean, var, save_mean, save_invstd


def _bn_backward(*args, training, eps=1e-5, mask=(True, True, True)):
    """native_batch_norm_backward, or batch_norm_backward when a reserve follows."""
    if len(args) == 8:
        return torch.ops.aten.batch_norm_backward.default(
            *args[:7], training, eps, mask, args[7]
        )
    return torch.ops.aten.native_batch_norm_backward.default(*args, training, eps, mask)


def _bn_fused_layout_inputs(p):
    x = torch.randn(4, 17, 8, 9, device=p.device, dtype=p.dtype)
    x = x[:, :, ::2, ::2] if p.layout == "strided" else x.transpose(2, 3)
    return _bn_backward_inputs(x, True, running=False)


def _bn_backward_wrapper_inputs(p):
    x = torch.randn(4, 17, 8, 9, device=p.device, dtype=p.dtype)
    if p.channels_last:
        x = _channels_last(x)
    reserve = torch.empty(0, device=p.device, dtype=torch.uint8)
    return *_bn_backward_inputs(x, p.training), reserve


def _bn_eval_input_inputs(p):
    x = _channels_last(torch.randn(4, 17, 8, 9, device=p.device, dtype=p.dtype))
    weight, _, mean, var = _bn_parameters(
        x, weight=True if p.has_weight else None, bias=False
    )
    save_mean = mean.new_empty(0)
    save_invstd = torch.rand_like(mean) if p.saved_invstd else save_mean
    return torch.randn_like(x), x, weight, mean, var, save_mean, save_invstd


def _bn_layout_combination_inputs(p):
    x = _channels_last(torch.randn(4, 17, 8, 9, device=p.device, dtype=p.dtype))
    if p.layout == "channels_last_3d":
        x = x.unsqueeze(2).contiguous(memory_format=torch.channels_last_3d)
    weight = True
    if p.layout == "weight_strided":
        weight = torch.randn(34, device=p.device, dtype=_bn_stat_dtype(p.dtype))[::2]
    grad, *args = _bn_backward_inputs(x, p.training, weight=weight)
    return grad.contiguous() if p.layout == "grad_contiguous" else grad, *args


def _bn_input(shape, channels_last, device, dtype):
    x = torch.randn(shape, device=device, dtype=dtype)
    return _channels_last(x) if channels_last else x


def _cudnn_bn_backward_inputs(p):
    x = _bn_input(p.shape, p.channels_last, p.device, p.dtype)
    weight, bias, mean, var = _bn_parameters(x, var_offset=0.5)
    output, save_mean, invstd, reserve = torch.ops.aten.cudnn_batch_norm.default(
        x, weight, bias, mean, var, True, 0.1, 1e-5
    )
    return torch.randn_like(output), x, weight, mean, var, save_mean, invstd, reserve


def _bn_inference_inputs(p):
    x = torch.randn(4, 16, 8, 10, device=p.device, dtype=p.dtype)
    if p.layout == "channels_last":
        x = x.contiguous(memory_format=torch.channels_last)
    elif p.layout == "strided":
        x = x[:, :, :, ::2]
    has_weight, has_bias = p.weight_bias
    weight, bias, mean, var = _bn_parameters(
        x, weight=True if has_weight else None, bias=has_bias
    )
    return x, mean, var, weight, bias


def _bn_training(x, mean, var, weight, bias, functional, momentum):
    op = (
        torch.ops.aten._native_batch_norm_legit_functional.default
        if functional
        else torch.ops.aten._native_batch_norm_legit.default
    )
    return op(x, weight, bias, mean, var, True, momentum, 1e-5), mean, var


def _bn_training_inputs(make_x):
    """Fresh (x, mean, var, weight, bias) per side: running statistics are mutated."""

    def factory():
        x = make_x()
        weight, bias, mean, var = _bn_parameters(x)
        return x, mean, var, weight, bias

    return factory


_BN_TRAINING_LAYOUTS = {
    "channels_last": lambda x: x.contiguous(memory_format=torch.channels_last),
    "channels_last_3d": lambda x: x.unsqueeze(2).contiguous(
        memory_format=torch.channels_last_3d
    ),
    "strided": lambda x: x[:, :, ::2, ::2],
    "permuted": lambda x: x.transpose(2, 3),
    "c_stride_one": lambda x: x[:, :, :1, :1].contiguous(),
}


def _bn_training_layout_inputs(p):
    def make_x():
        x = torch.randn(4, 17, 8, 9, device=p.device, dtype=p.dtype)
        return _BN_TRAINING_LAYOUTS[p.layout](x)

    return _bn_training_inputs(make_x)


def _bn_empty_spatial(p, x, weight, bias, mean, var):
    result = torch.ops.aten.native_batch_norm.default(
        x, weight, bias, mean, var, p.case != "eval_stats", 0.1, 1e-5
    )
    return result if mean is None else (*result, mean, var)


def _bn_empty_spatial_inputs(p):
    def factory():
        x = torch.empty(p.shape, device=p.device, dtype=p.dtype)
        weight = torch.ones(3, device=p.device, dtype=_bn_stat_dtype(p.dtype))
        mean = torch.randn_like(weight) if p.case != "train_no_stats" else None
        var = torch.rand_like(weight) if mean is not None else None
        return x, weight, torch.zeros_like(weight), mean, var

    return factory


def _bn_statistics(p, x):
    return torch.ops.aten.batch_norm_update_stats.default(x, None, None, 0.0)


def _outputs_not_aliased(test, results, p):
    [(actual, _)] = results
    test.assertFalse(torch._C._is_alias_of(*actual))


def _masked_sum(p, x, mask):
    return inductor_prims.masked_sum(x, mask)


def _masked_sum_inputs(p):
    x = torch.randn(p.size, device=p.device, dtype=p.dtype)
    index = torch.arange(p.size, device=p.device)
    mask = {
        "none": lambda: index < 0,
        "all": lambda: index >= 0,
        "third": lambda: index % 3 == 0,
        "random": lambda: torch.rand(p.size, device=p.device) < 0.7,
    }[p.pattern]()
    return x, mask


def _masked_sum_layout_inputs(p):
    x = torch.randn(5, 7, 33, device=p.device, dtype=p.dtype)
    mask = torch.rand(x.shape, device=p.device) < 0.6
    if p.layout == "strided":
        x, mask = x[..., ::2], mask[..., ::2]
    elif p.layout == "transposed":
        x, mask = x.transpose(0, 2), mask.transpose(0, 2)
    elif p.layout == "broadcast_input":
        x = x[0, 0, 0]
    else:
        mask = mask[:1, :, :1]
    return x, mask


def _masked_sum_runtime_inputs(p):
    x = torch.randn(1025, device=p.device, dtype=p.dtype)
    counts = (0, 1, 127, 128, 129, 1024, 1025)
    return [(x, torch.arange(1025, device=p.device) < count) for count in counts]


def _unbacked_transposed_neg(p, x, mask):
    n = torch.nonzero(mask).shape[0]
    return torch.neg(x[:n].transpose(0, 1))


STRICT_CASES += [
    Case(
        "generated_batch_norm_inference",
        lambda p, x, mean, var, weight, bias: (
            torch.ops.aten._native_batch_norm_legit_no_training.default(
                x, weight, bias, mean, var, 0.1, 1e-5
            )
        ),
        _bn_inference_inputs,
        grid={
            "layout": ("contiguous", "channels_last", "strided"),
            "weight_bias": ((False, False), (True, False), (False, True), (True, True)),
        },
        check={"fallbacks": (), "kernel": True},
    ),
    Case(
        "generated_batch_norm_empty_spatial",
        _bn_empty_spatial,
        _bn_empty_spatial_inputs,
        grid={
            "shape": ((2, 3, 0, 4), (2, 3, 4, 0)),
            "case": ("train_no_stats", "train_stats", "eval_stats"),
        },
        check=_NO_FALLBACK,
    ),
    Case(
        "pointwise_unbacked_output_strides_backward",
        _unbacked_transposed_neg,
        lambda p: [
            (
                torch.randn(4, 2, device=p.device, dtype=p.dtype, requires_grad=True),
                torch.arange(4, device=p.device) < n,
            )
            for n in (0, 1, 2)
        ],
        dtypes=FLOAT_DTYPES,
        grid={"numerics": STRICT_MODES},
        check={
            "options": {"triton.cudagraphs": False},
            "dynamo": {"capture_dynamic_output_shape_ops": True},
            "dynamic": True,
            "grad_outputs": torch.ones_like,
            "strides": True,
            "frames": 1,
        },
    ),
    Case(
        "generated_cudnn_batch_norm_backward",
        lambda p, *args: _bn_backward(*args, training=True),
        _cudnn_bn_backward_inputs,
        dtypes=_CUDNN_BN_DTYPES,
        grid={
            "shape": (
                (2, 3, 4, 4),
                (3, 17, 8, 9),
                (2, 3, 33, 17),
                (2, 3, 128, 129),
                (16, 32, 64, 64),
                (2, 3, 4, 4, 5),
                (2, 3, 1024, 1),
                (8, 17, 128, 129),
                (16, 4, 64, 65),
            ),
            "channels_last": (False, True),
        },
        check={
            "fallbacks": (),
            "code": ("triton_helpers.cuda_cudnn_bn_",),
            "not_code": ("aten.cudnn_batch_norm_backward",),
        },
        decorators=(skipCUDAIfNoCudnn,),
    ),
    Case(
        "generated_batch_norm_statistics",
        _bn_statistics,
        lambda p: (torch.randn(p.shape, device=p.device, dtype=p.dtype),),
        grid={
            "shape": ((8, 16, 33), (4, 16, 80), (1, 3, 1), (33, 3, 16), (8, 3, 1025))
        },
        check={"fallbacks": (), "code": ("triton_helpers.cuda_bn_",)},
        extra=_outputs_not_aliased,
    ),
    Case(
        "generated_channels_last_bn_statistics",
        _bn_statistics,
        lambda p: (_bn_input(p.shape, True, p.device, p.dtype),),
        grid={"shape": _BN_CL_SHAPES},
        check={
            "fallbacks": (),
            "code": ("triton_helpers.cuda_bn_channels_last_statistics",),
        },
        extra=_outputs_not_aliased,
    ),
    Case(
        "generated_batch_norm_training",
        lambda p, *args: _bn_training(*args, p.functional, p.momentum),
        lambda p: _bn_training_inputs(
            lambda: torch.randn(p.shape, device=p.device, dtype=p.dtype)
        ),
        grid={
            "shape": ((8, 16, 33), (4, 16, 80)),
            "functional": (False, True),
            "momentum": (0.0, 0.1, 1.0),
        },
        check={"fallbacks": (), "code": ("triton_helpers.cuda_bn_statistics",)},
    ),
    Case(
        "generated_sum_non_power_of_two",
        lambda p, x: x.sum(dim=1),
        lambda p: (torch.randn(5, p.width, device=p.device, dtype=p.dtype),),
        grid={"width": (3, 5, 7, 9, 17, 33, 65, 129)},
        check=_NATIVE_SUM,
    ),
    Case(
        "generated_batch_norm_training_layouts",
        lambda p, *args: _bn_training(*args, p.functional, 0.1),
        _bn_training_layout_inputs,
        grid={
            "layout": tuple(_BN_TRAINING_LAYOUTS),
            "functional": (False, True),
        },
        check={"fallbacks": (), "code": ("triton_helpers.cuda_bn_divide",)},
    ),
    Case(
        "generated_batch_norm_backward_fused",
        lambda p, *args: _bn_backward(*args, training=p.training),
        lambda p: _bn_backward_inputs(
            torch.randn(p.shape, device=p.device, dtype=p.dtype), p.training
        ),
        grid={
            "shape": ((8, 16, 33), (4, 16, 80), (33, 3, 16), (8, 3, 1025), (1, 65, 3)),
            "training": (False, True),
        },
        check=_BN_BACKWARD_FUSED,
    ),
    Case(
        "generated_mvlgamma_scalar_backward",
        lambda p, x: torch.mvlgamma(x, p.p),
        lambda p: (
            torch.tensor(3.0, device=p.device, dtype=p.dtype, requires_grad=True),
        ),
        grid={"p": (1, 3, 5)},
        check={
            "grad_outputs": torch.ones_like,
            "kernel": True,
            "fallbacks": ("digamma.default",),
        },
    ),
    Case(
        "generated_sum_fused_reciprocal",
        lambda p, x: 1.0 / x.sum(dim=(0, 2)),
        lambda p: (
            torch.randn(10, 5, 10, device=p.device, dtype=p.dtype).transpose(0, 2),
        ),
        check=_NATIVE_SUM,
    ),
    Case(
        "generated_batch_norm_backward_eval_input",
        lambda p, *args: _bn_backward(*args, training=False, mask=(True, False, False)),
        _bn_eval_input_inputs,
        grid={"has_weight": (False, True), "saved_invstd": (False, True)},
        check=_NO_FALLBACK,
    ),
    Case(
        "generated_batch_norm_backward_fused_layouts",
        lambda p, *args: _bn_backward(*args, training=True),
        _bn_fused_layout_inputs,
        grid={"layout": ("strided", "permuted")},
        check=_BN_BACKWARD_FUSED,
    ),
    Case(
        "generated_batch_norm_backward_channels_last",
        lambda p, *args: _bn_backward(*args, training=p.training),
        lambda p: _bn_backward_inputs(
            _bn_input(p.shape, True, p.device, p.dtype), p.training
        ),
        grid={"shape": _BN_CL_SHAPES, "training": (False, True)},
        check={
            "fallbacks": (),
            "code": ("triton_helpers.cuda_bn_backward_channels_last_statistics",),
        },
    ),
    Case(
        "generated_channels_last_bn_backward_masks",
        lambda p, *args: _bn_backward(
            *args, training=p.training, eps=0.137, mask=p.mask
        ),
        lambda p: _bn_backward_inputs(
            _channels_last(torch.randn(2, 8, 16, 16, device=p.device, dtype=p.dtype)),
            p.training,
            eps=0.137,
            weight=True if p.has_weight else None,
            bias=False,
        ),
        grid={
            "training": (False, True),
            "has_weight": (False, True),
            "mask": tuple(itertools.product((False, True), repeat=3)),
        },
        check=_NO_FALLBACK,
    ),
    Case(
        "generated_batch_norm_backward_masks",
        lambda p, *args: _bn_backward(*args, training=p.training, mask=p.mask),
        lambda p: _bn_backward_inputs(
            torch.randn(33, 3, 16, device=p.device, dtype=p.dtype), p.training
        ),
        grid={
            "mask": (
                (False, True, True),
                (False, True, False),
                (False, False, True),
                (True, False, False),
            ),
            "training": (False, True),
        },
        check=_NO_FALLBACK,
    ),
    Case(
        "generated_batch_norm_backward_layout_combinations",
        lambda p, *args: _bn_backward(*args, training=p.training),
        _bn_layout_combination_inputs,
        grid={
            "layout": (
                "grad_contiguous",
                "weight_strided",
                "channels_last_3d",
            ),
            "training": (False, True),
        },
        check=_NO_FALLBACK,
    ),
    Case(
        "generated_batch_norm_backward_wrapper",
        lambda p, *args: _bn_backward(*args, training=p.training),
        _bn_backward_wrapper_inputs,
        grid={"channels_last": (False, True), "training": (False, True)},
        check=_NO_FALLBACK,
        decorators=(torch.backends.cudnn.flags(enabled=False),),
    ),
    Case(
        "generated_masked_sum",
        _masked_sum,
        _masked_sum_inputs,
        grid={
            "size": (0, 1, 33, 127, 128, 1025, 131073),
            "pattern": ("none", "all", "third", "random"),
        },
        check=lambda p: _NATIVE_MASKED_SUM if p.size else _NO_FALLBACK,
    ),
    Case(
        "generated_masked_sum_layouts",
        _masked_sum,
        _masked_sum_layout_inputs,
        grid={
            "layout": (
                "strided",
                "transposed",
                "broadcast_input",
                "broadcast_mask",
            )
        },
        check=_NATIVE_MASKED_SUM,
    ),
    Case(
        "generated_masked_sum_runtime_count",
        _masked_sum,
        _masked_sum_runtime_inputs,
        check={**_NATIVE_MASKED_SUM, "frames": 1},
    ),
]


# GEMV, cast and storage-view cases.

MV_SHAPES = (
    (5, 10),
    (16, 33),
    (65, 1025),
    (1, 33),
    (33, 1),
    (5, 0),
    (16, 128),
    (32, 4096),
    (512, 128),
    (512, 4096),
    (1, 4096),
)


def _randn(p, *shape):
    return torch.randn(*shape, device=p.device, dtype=p.dtype)


def _mv_inputs(p):
    x = _randn(p, p.shape)
    if p.layout == "transposed":
        x = x.t().contiguous().t()
    elif p.layout == "strided":
        x = _randn(p, p.shape[0], p.shape[1] * 2)[:, ::2]
    elif p.layout == "expanded" and x.numel():
        x = x[:1, :1].expand(p.shape)
    return x, _randn(p, p.shape[1] * p.vector_stride)[:: p.vector_stride]


def _mv_offset_call(p, matrix_offset, vector_offset):
    rows, cols = p.shape
    matrix = _randn(p, rows * cols + matrix_offset)[matrix_offset:]
    matrix = matrix.view(cols, rows).t() if p.column else matrix.view(p.shape)
    return matrix, _randn(p, cols + vector_offset)[vector_offset:]


def _mv_alignment_inputs(p):
    # One seeded draw sequence for all offset pairs, as in the original test.
    torch.manual_seed(17)
    offsets = range(16 // p.dtype.itemsize)
    return [_mv_offset_call(p, m, v) for m, v in itertools.product(offsets, offsets)]


def _mv_split_k_inputs(p):
    # Split-K GEMV must keep cuBLAS's per-thread K partition. Misaligned bf16 (512, 4096)
    # columns (gemvNSP) differ in one element for these (matrix offset, vector offset,
    # seed) draws; (256, 65536) gemvx plans differ in nearly every element for any draw.
    calls = []
    for matrix_offset, vector_offset, seed in ((1, 0, 8), (7, 4, 60), (7, 6, 62)):
        torch.manual_seed(seed)
        calls.append(_mv_offset_call(p, matrix_offset, vector_offset))
    return calls


def _double_narrow_midpoints(p):
    values = (
        torch.arange(0, 65536, device=p.device, dtype=torch.int32)
        .to(torch.uint16)
        .view(p.target)
    )
    following = torch.nextafter(values, torch.full_like(values, float("inf")))
    finite = torch.isfinite(values) & torch.isfinite(following)
    midpoint = (values[finite].to(p.dtype) + following[finite].to(p.dtype)) / 2
    return (neighbors(midpoint, p.dtype),)


def _dtype_view_copy(p, x, values):
    result = x.clone()
    result.view(values.dtype).copy_(values)
    return result + x, result


def _dtype_view_copy_inputs(p):
    x = _randn(p, 8, 34)
    if p.strided:
        x = x[:, 1::2]
    return x, torch.randn_like(x).view(_BIT_VIEW[p.dtype])


def _general_bn_statistics_input(p):
    if p.layout == "global":
        return (_randn(p, 16385, 3, 33)[:, :, ::2],)
    if p.layout == "strided":
        return (_randn(p, 4, 16, 80)[:, :, ::2],)
    if p.layout == "vectorized":
        return (_randn(p, 1, 16, 1033)[:, :, 1:1026],)
    offset = {"permuted": 0, "unaligned1": 1, "unaligned2": 2}[p.layout]
    x = _randn(p, 4 * 33 * 16 + offset)[offset:].reshape(4, 33, 16)
    return (x.transpose(1, 2),)


def _mm_edge_inputs(p):
    smallest = torch.finfo(p.dtype).tiny * torch.finfo(p.dtype).eps
    left = torch.tensor(
        [-smallest, smallest, -1.0, 1.0], device=p.device, dtype=p.dtype
    )
    right = torch.tensor([0.125, -0.125, 1.0, -1.0], device=p.device, dtype=p.dtype)
    return left.reshape(-1, 1), right.reshape(1, -1)


INTEGRAL_DTYPES = (
    *(torch.uint8, torch.uint16, torch.uint32, torch.uint64),
    *(torch.int8, torch.int16, torch.int32, torch.int64),
)


def _integral_values(dtype, device):
    """Every value of an 8-bit integer dtype; the limits, their neighbors and small
    values for wider ones."""
    limits = torch.iinfo(dtype)
    if dtype.itemsize == 1:
        return torch.arange(limits.min, limits.max + 1, device=device).to(dtype)
    values = {limits.min, limits.min + 1, 0, 1, 5, 100, 300, limits.max - 1, limits.max}
    return torch.tensor(
        sorted(v for v in values if limits.min <= v <= limits.max),
        dtype=dtype,
        device=device,
    )


def _sliced_integral_values(p):
    x = _integral_values(p.dtype, p.device)
    return [(x,), (x[1:],)]


STRICT_CASES += [
    Case(
        "generated_mv",
        lambda p, x, vector: torch.mv(x, vector),
        _mv_inputs,
        dtypes=FLOAT_DTYPES,
        grid={
            "shape": MV_SHAPES,
            "layout": ("contiguous", "transposed", "strided", "expanded"),
            "vector_stride": (1, 2),
        },
        check=lambda p: {
            "fallbacks": (),
            "code": ("triton_helpers.cuda_native_mv",) if 0 not in p.shape else (),
        },
    ),
    Case(
        "generated_mv_input_alignment",
        lambda p, matrix, vector: torch.mv(matrix, vector),
        _mv_alignment_inputs,
        dtypes=FLOAT_DTYPES,
        grid={"shape": ((16, 256), (512, 4096)), "column": (False, True)},
        check={"frames": 1},
    ),
    Case(
        "generated_mv_split_k_misaligned",
        lambda p, matrix, vector: torch.mv(matrix, vector),
        _mv_split_k_inputs,
        dtypes=(torch.bfloat16,),
        grid={"shape": ((512, 4096),), "column": (True,)},
        check={"frames": 1},
    ),
    Case(
        "generated_mv_split_k_partition",
        lambda p, matrix, vector: torch.mv(matrix, vector),
        _mv_split_k_inputs,
        dtypes=(torch.float32,),
        grid={"shape": ((256, 65536),), "column": (False, True)},
        check={"frames": 1},
    ),
    Case(
        "generated_double_narrow_rounding",
        lambda p, x: x.to(p.target),
        _double_narrow_midpoints,
        dtypes=(torch.float64,),
        grid={"target": HALF_DTYPES},
    ),
    Case(
        "generated_sum_integer_dtype",
        lambda p, x: x.sum(dim=(0, 2), dtype=p.output_dtype),
        lambda p: (_randn(p, 0 if p.empty else 8, 16, 33) * 17,),
        grid={"output_dtype": (torch.int64, torch.bool), "empty": (False, True)},
        check={"fallbacks": ()},
    ),
    Case(
        "generated_dtype_view_copy",
        _dtype_view_copy,
        _dtype_view_copy_inputs,
        dtypes=(torch.float32, torch.float64),
        grid={"numerics": STRICT_MODES, "strided": (False, True)},
        check={"not_code": (".copy_(",)},
    ),
    Case(
        "generated_general_bn_statistics",
        _bn_statistics,
        _general_bn_statistics_input,
        grid={
            "layout": (
                "strided",
                "permuted",
                "unaligned1",
                "unaligned2",
                "global",
                "vectorized",
            )
        },
        check={"fallbacks": (), "code": ("triton_helpers.cuda_native_welford",)},
    ),
    Case(
        "mm_single_term_edges",
        lambda p, left, right: torch.mm(left, right),
        _mm_edge_inputs,
        dtypes=FLOAT_DTYPES,
        grid={"numerics": STRICT_MODES},
    ),
]


# Symbolic-stride FX pass helpers.


def _preserve_strides(gm, numerics):
    from torch._inductor.fx_passes.pre_grad import _preserve_symbolic_strides

    with config.patch(numerics=numerics):
        _preserve_symbolic_strides(gm)
    gm.graph.lint()
    gm.recompile()


def _square(graph, node):
    return graph.call_function(operator.mul, (node, node))


def _as_strided_stride_graph(stride_term, offset_term):
    """(x, k) -> x.as_strided((3, 3), (stride_term(x.stride(0)) + offset_term(k), 1)).stride(0)."""
    graph = torch.fx.Graph()
    tensor, scalar = graph.placeholder("x"), graph.placeholder("k")
    query = graph.call_method("stride", (tensor, 0))
    summed = graph.call_function(
        operator.add, (stride_term(graph, query), offset_term(graph, scalar))
    )
    view = graph.call_function(
        torch.ops.aten.as_strided.default, (tensor, (3, 3), (summed, 1))
    )
    graph.output(graph.call_method("stride", (view, 0)))
    return torch.fx.GraphModule({}, graph), tensor, scalar, view


def _mutation_stride_graph(mutation, args, *, producer):
    """x -> m(x).stride() or m(x.nonzero()).stride() for an in-place view mutation m."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    source = (
        graph.call_function(torch.ops.aten.nonzero.default, (x,)) if producer else x
    )
    mutated = graph.call_method(mutation, (source, *args))
    graph.output(graph.call_method("stride", (mutated,)))
    return torch.fx.GraphModule({}, graph), x, source, mutated


STRIDE_MUTATIONS = (("transpose_", (0, 1)), ("unsqueeze_", (0,)))
COND_STRIDE_SCENARIOS = (
    ("bare", "input"),
    ("positive", "input"),
    ("positive", "transpose"),
    ("positive", "slice"),
    ("positive", "diagonal"),
    ("negative", "unfold"),
    ("scaled_positive", "reshape"),
    ("scaled_negative", "slice"),
    ("sum", "slice"),
    ("nonlinear", "unfold"),
    ("two_sources", "diagonal"),
    ("mixed_sign", "diagonal"),
    ("shared_leading", "diagonal"),
    ("floor_composite", "diagonal"),
    ("negative", "select"),
)


# Pointwise special functions and arithmetic.


def _special_op(p, x):
    return getattr(torch.special, p.op_name)(x)


def _flipped(x):
    return x.flip(0), x


def _hypot_inputs(p):
    # libdevice.hypot differs from eager on rare float16 pairs with magnitude
    # ratios between 1 and 40, which seeded random pairs hit.
    gen = torch.Generator(device=p.device).manual_seed(0)
    a = torch.randn(1 << 20, device=p.device, generator=gen) * 50
    b = a / (torch.rand(1 << 20, device=p.device, generator=gen) * 40 + 1)
    pairs = (_flipped(exhaustive_16bit(p.dtype, p.device)), (a, b))
    return [tuple(t.to(p.dtype).requires_grad_() for t in pair) for pair in pairs]


def _special_boundary_inputs(p):
    if p.op_name == "erfcx":
        centers = (400.0 / torch.arange(1, 101, dtype=torch.float64) - 4).to(p.dtype)
        values = torch.cat((neighbors(centers, p.dtype), -centers))
    else:
        centers = torch.tensor(
            [-8.0, -5.0, -0.0, 0.0, 1e-5, 5.0, 8.0, 88.0], dtype=p.dtype
        ).view(torch.int32)
        bits = centers[:, None] + torch.arange(-8, 9, dtype=torch.int32)
        values = bits.flatten().view(p.dtype)
    return (torch.cat((values.to(p.device), specials(p.dtype, p.device))),)


def _loss_inputs(p):
    if p.dtype in HALF_DTYPES:
        x = exhaustive_16bit(p.dtype, p.device)
    else:
        if p.operation in ("binary_cross_entropy", "binary_cross_entropy_forward"):
            values = [0.0, 1e-12, 0.1, 0.5, 1.0]
        elif p.operation == "soft_margin":
            values = [-104.0, -50.0, -20.0, -1.0, -0.0, 0.0, 1.0, 20.0, 50.0, 104.0]
        else:
            values = [-10.0, -5.0, -1.0, -0.0, 0.0, 1.0, 5.0, 10.0]
        bounds = torch.tensor(values, device=p.device, dtype=p.dtype)
        x = torch.cat(
            (
                specials(p.dtype, p.device).repeat(128),
                bounds,
                torch.nextafter(bounds, torch.full_like(bounds, -float("inf"))),
                torch.nextafter(bounds, torch.full_like(bounds, float("inf"))),
                torch.linspace(
                    values[0], values[-1], 257, device=p.device, dtype=p.dtype
                ),
            )
        )
    if p.operation in ("binary_cross_entropy", "binary_cross_entropy_forward"):
        x = x[(x >= 0) & (x <= 1)]
        return x.roll(1) - 0.5, x, x.flip(0)
    if p.operation == "soft_margin":
        return x.roll(1), x, torch.ones_like(x)
    if p.operation == "mse":
        return x.roll(1), x, x.flip(0)
    return x.roll(1), x, torch.zeros_like(x)


def _loss_rounding(p, grad, x, target):
    aten = torch.ops.aten
    if p.operation == "mse":
        results = (aten.mse_loss_backward.default(grad, x, target, 0),)
    elif p.operation == "smooth_l1":
        results = tuple(
            aten.smooth_l1_loss_backward.default(grad, x, target, 0, beta)
            for beta in (5.0, 1e100)
        )
    elif p.operation == "binary_cross_entropy_forward":
        results = tuple(
            aten.binary_cross_entropy.default(x, target, weight, 0)
            for weight in (None, grad)
        )
    elif p.operation == "soft_margin":
        results = (aten.soft_margin_loss_backward.default(grad, x, target, 0),)
    else:
        results = tuple(
            aten.binary_cross_entropy_backward.default(grad, x, target, weight, 0)
            for weight in (None, target)
        )
    return tuple(t for result in results for t in (result, result.double()))


def _narrow_inputs(p):
    if p.operation != "cast":
        return (exhaustive_16bit(p.dtype, p.device),)
    midpoint = 1.0 + 2.0 ** (-(10 if p.dtype == torch.float16 else 7) - 1)
    values = [midpoint - 2**-40, midpoint, midpoint + 2**-40]
    return (
        torch.tensor(
            values + [-v for v in values], device=p.device, dtype=torch.float64
        ),
    )


def _narrow_rounding(p, x):
    aten = torch.ops.aten
    tiny = torch.finfo(p.dtype).tiny * torch.finfo(p.dtype).eps
    if p.operation == "cast":
        results = (x.to(p.dtype),)
    elif p.operation == "cube":
        results = (x.pow(3),)
    elif p.operation == "mse":
        results = (
            aten.mse_loss.default(x, x.flip(0), 0),
            aten.mse_loss_backward.default(x.roll(1), x, x.flip(0), 0),
        )
    elif p.operation == "soft_margin":
        target = torch.ones_like(x)
        results = (
            aten.soft_margin_loss.default(x, target, 0),
            aten.soft_margin_loss_backward.default(x.roll(1), x, target, 0),
        )
    elif p.operation == "binary_cross_entropy":
        # binary_cross_entropy asserts that input and target are probabilities.
        prob = x.abs().nan_to_num().clamp(max=1)
        target, weight, grad = prob.flip(0), x.roll(2), x.roll(1)
        results = tuple(
            result
            for w in (None, weight)
            for result in (
                aten.binary_cross_entropy.default(prob, target, w, 0),
                aten.binary_cross_entropy_backward.default(grad, prob, target, w, 0),
            )
        )
    elif p.operation == "binary_cross_entropy_with_logits":
        target, weight, pos_weight = x.flip(0), x.roll(1), x.roll(2)
        results = tuple(
            aten.binary_cross_entropy_with_logits.default(x, target, w, pw, 0)
            for w, pw in (
                (None, None),
                (weight, None),
                (None, pos_weight),
                (weight, pos_weight),
            )
        )
        return results, tuple(result.double() for result in results)
    elif p.operation == "smooth_l1":
        # The backward uses neighboring targets so differences fall inside beta.
        results = tuple(
            result
            for beta in (0.7, tiny, 1e100)
            for result in (
                aten.smooth_l1_loss.default(x, x.flip(0), 0, beta),
                aten.smooth_l1_loss_backward.default(x.flip(0), x, x.roll(1), 0, beta),
            )
        )
    elif p.operation == "huber":
        results = tuple(
            aten.huber_loss.default(x, x.flip(0), 0, delta)
            for delta in (0.7, tiny, 1e100)
        )
    else:
        results = tuple(
            aten.huber_loss_backward.default(x.roll(1), x, x.flip(0), 0, delta)
            for delta in (0.7, tiny, 1e100)
        )
    return tuple(t for result in results for t in (result, result.double()))


def _quotient_inputs(p):
    values = specials(p.dtype, p.device)
    other = 0.7 if p.scalar else values.repeat(values.numel())
    return values.repeat_interleave(values.numel()), other


def _quotient(p, a, b):
    result = getattr(torch, p.op_name)(a, b)
    return result, result.double()


def _arithmetic_opmath(p, x, y):
    if p.op_name in ("sub", "rsub"):
        result = getattr(torch, p.op_name)(x, y, alpha=0.7)
    elif p.op_name == "mul":
        result = x * 0.6931471805599453
    elif p.op_name == "ldexp_0d":
        # A 0-d exponent of another dtype doesn't promote x; for fp16/bf16 x, eager
        # raises a 0-d 2 of x's dtype to it.
        n_dtype = {torch.float16: torch.bfloat16, torch.bfloat16: torch.float16}
        result = torch.ldexp(x, y[1].to(n_dtype.get(x.dtype, torch.float64)))
    else:
        result = getattr(torch, p.op_name)(x, y)
    return result, result.double()


SCALAR_OPMATH_VALUES = (
    0.9189385332046727,
    0.0,
    -0.0,
    float("inf"),
    -float("inf"),
    float("nan"),
)


def _scalar_opmath(x):
    arithmetic = tuple(
        op(a, b, alpha=alpha)
        for scalar in SCALAR_OPMATH_VALUES
        for op in (torch.add, torch.sub)
        for a, b in ((x, scalar), (scalar, x))
        for alpha in (1.0, 0.25)
    )
    products = tuple(
        a * b for scalar in SCALAR_OPMATH_VALUES for a, b in ((x, scalar), (scalar, x))
    )
    return *arithmetic, *products


def _scalar_opmath_inputs(dtype, device):
    leading = torch.tensor([1.0078125, 2.599609375, 1.458984375], dtype=dtype)
    return torch.cat((leading.to(device), specials(dtype, device)))


STRICT_CASES += [
    Case(
        "mv_computed_matrix_layout",
        lambda p, a, b, v: torch.mv(b + a, v),
        lambda p: (
            torch.randn(19, 37, device=p.device, dtype=p.dtype),
            torch.randn(37, 19, device=p.device, dtype=p.dtype).t(),
            torch.randn(37, device=p.device, dtype=p.dtype),
        ),
        dtypes=(torch.float32, torch.float64),
        grid={"numerics": STRICT_MODES},
    ),
    Case(
        "special_function_boundaries",
        _special_op,
        _special_boundary_inputs,
        dtypes=(torch.float32,),
        grid={
            "numerics": STRICT_MODES,
            "op_name": (
                "erfcx",
                "i0",
                "i1",
                "modified_bessel_i0",
                "modified_bessel_i1",
                "bessel_j0",
                "bessel_j1",
                "bessel_y0",
                "bessel_y1",
            ),
        },
    ),
    Case(
        "softshrink_backward_threshold",
        lambda p, grad, x: torch.ops.aten.softshrink_backward.default(grad, x, p.lambd),
        lambda p: _flipped(specials(p.dtype, p.device)),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        grid={
            "numerics": STRICT_MODES,
            "lambd": (-0.5, 0.0, 0.3, float("inf"), float("nan")),
        },
    ),
    Case(
        "generated_bessel_denominator_order",
        _special_op,
        lambda p: (
            torch.tensor(
                [-100, -20, -10, -6, -5, -4, -2, -1, 0, 1, 2, 4, 5, 6, 10, 20, 100],
                device=p.device,
                dtype=p.dtype,
            ),
        ),
        dtypes=(torch.float32, torch.float64, torch.int16),
        grid={"op_name": ("bessel_j0", "bessel_j1", "bessel_y0", "bessel_y1")},
        check=lambda p: {
            "fallbacks": (),
            "code": (f"triton_helpers.aten_{p.op_name}",),
        },
    ),
    Case(
        "bessel_opmath",
        _special_op,
        lambda p: (exhaustive_16bit(p.dtype, p.device).requires_grad_(p.backward),),
        dtypes=HALF_DTYPES,
        grid={
            "numerics": STRICT_MODES,
            "op_name": ("i0", "i1"),
            "upcast": (False, True),
            "backward": (False, True),
        },
        # The dtype assert checks that half-precision results are cast back. The
        # backward of i1 uses reciprocal, whose half-precision codegen fails it.
        check=lambda p: {
            "fallbacks": (),
            "code": ("tl.fma",),
            "not_code": ("libdevice.cyl_bessel_i",),
            "grad_outputs": torch.ones_like if p.backward else None,
            "options": {"test_configs.runtime_triton_dtype_assert": not p.backward},
        },
    ),
    Case(
        "bessel_float64",
        _special_op,
        lambda p: (
            torch.cat(
                (
                    torch.linspace(-30, 30, 65537, dtype=p.dtype),
                    neighbors((-8, 8), p.dtype),
                    specials(p.dtype, "cpu"),
                )
            ).to(p.device),
        ),
        dtypes=(torch.float64,),
        grid={
            "numerics": STRICT_MODES,
            "op_name": ("i0", "i1", "modified_bessel_i0", "modified_bessel_i1"),
        },
        check={
            "fallbacks": (),
            "code": ("tl.fma",),
            "not_code": ("libdevice.cyl_bessel_i",),
        },
    ),
    Case(
        "hypot_opmath",
        lambda p, x, y: torch.hypot(x, y),
        _hypot_inputs,
        dtypes=HALF_DTYPES,
        grid={"numerics": STRICT_MODES, "upcast": (False, True)},
        check={
            "grad_outputs": torch.ones_like,
            "fallbacks": (),
            "code": ("triton_helpers.aten_hypot",),
        },
    ),
    Case(
        "logit_backward_bounds",
        lambda p, grad, x: torch.ops.aten.logit_backward.default(grad, x, p.eps),
        lambda p: _flipped(
            torch.tensor(
                [
                    -float("inf"),
                    -1.0,
                    -0.0,
                    0.0,
                    0.1,
                    0.5,
                    0.7,
                    0.8,
                    1.0,
                    float("inf"),
                    float("nan"),
                ],
                device=p.device,
                dtype=p.dtype,
            )
        ),
        grid={
            "numerics": STRICT_MODES,
            # In float32, 1 - eps rounds up to 0.8 for eps=0.2.
            "eps": (
                None,
                -1.0,
                -1e-100,
                -(2.0**-149),
                -(2.0**-150),
                2.0**-150,
                0.0,
                0.1,
                0.2,
                0.7,
            ),
        },
        check={"kernel": True, "fallbacks": ()},
    ),
    Case(
        "xlogy_scalar_log",
        # tl_math.log and libdevice.log round log(2.7296853065490723) differently.
        lambda p, x: torch.xlogy(x, 2.7296853065490723),
        lambda p: (torch.linspace(-10, 10, 1024, dtype=p.dtype, device=p.device),),
        dtypes=(torch.float32,),
        grid={"numerics": STRICT_MODES},
        check={"code": ("libdevice.log(",), "not_code": ("tl_math.log(",)},
    ),
    Case(
        "loss_intermediate_rounding",
        _loss_rounding,
        _loss_inputs,
        grid={
            "numerics": STRICT_MODES,
            "upcast": (False, True),
            "operation": (
                "binary_cross_entropy",
                "binary_cross_entropy_forward",
                "soft_margin",
                "smooth_l1",
                "mse",
            ),
        },
    ),
    Case(
        "narrow_intermediate_rounding",
        _narrow_rounding,
        _narrow_inputs,
        dtypes=HALF_DTYPES,
        grid={
            "numerics": STRICT_MODES,
            "upcast": (False, True),
            "operation": (
                "cast",
                "cube",
                "mse",
                "soft_margin",
                "smooth_l1",
                "huber",
                "huber_backward",
                "binary_cross_entropy",
                "binary_cross_entropy_with_logits",
            ),
        },
    ),
    Case(
        "binary_cross_entropy_fma",
        lambda p, x, y, w: tuple(
            torch.nn.functional.binary_cross_entropy(x, y, weight, reduction="none")
            for weight in (None, w)
        ),
        lambda p: (
            torch.rand(4096, device=p.device, dtype=p.dtype),
            torch.rand(4096, device=p.device, dtype=p.dtype),
            torch.randn(4096, device=p.device, dtype=p.dtype),
        ),
        dtypes=(torch.float32, torch.float64),
        grid={"numerics": STRICT_MODES},
    ),
    Case(
        "quotient_specials",
        _quotient,
        _quotient_inputs,
        grid={
            "op_name": ("floor_divide", "remainder", "true_divide"),
            "numerics": STRICT_MODES,
            "scalar": (False, True),
            "upcast": (False, True),
        },
    ),
    # Spelled-out addcdiv is three rounded ops in eager, not one addcdiv.
    Case(
        "addcdiv_spelled_out",
        lambda p, s, t1, t2: s + t1 / t2 * 0.7,
        lambda p: (
            torch.linspace(-3, 3, 1024, device=p.device, dtype=p.dtype),
            torch.linspace(2, -2, 1024, device=p.device, dtype=p.dtype),
            torch.linspace(0.3, 2.9, 1024, device=p.device, dtype=p.dtype),
        ),
        grid={"numerics": STRICT_MODES, "upcast": (False, True)},
        check={"kernel": True},
    ),
    # A tensor or symbolic value is read in the kernel, like eager's Scalar.
    Case(
        "addcdiv_tensor_value",
        lambda p, s, t1, t2, v: torch.addcdiv(s, t1, t2, value=v),
        lambda p: [
            (
                *_addcdiv_operands(p),
                torch.tensor(v, device=p.value_device, dtype=p.value_dtype),
            )
            for v in (0.7, 1.0, -0.3)
        ],
        grid={
            "value_device": ("cpu", "cuda"),
            "value_dtype": {
                "float16": torch.float16,
                "float32": torch.float32,
                "float64": torch.float64,
            },
            "numerics": STRICT_MODES,
            "cudagraphs": (False, True),
        },
        check=lambda p: {
            "grad_outputs": _addcdiv_grad,
            "compile_options": {"triton.cudagraphs": p.cudagraphs},
            # A device value is never read on the host.
            "not_code": (".item()",) if p.value_device == "cuda" else (),
        },
    ),
    Case(
        "addcdiv_symbolic_value",
        lambda p, s, t1, t2, v: torch.addcdiv(
            s, t1, t2, value=v.item() if p.source == "item" else v
        ),
        lambda p: [
            (
                *_addcdiv_operands(p),
                torch.tensor(v, dtype=torch.float64) if p.source == "item" else v,
            )
            for v in (0.7, 1.0, -0.3, 0.1)
        ],
        grid={"source": ("float", "item"), "numerics": STRICT_MODES},
        check=lambda p: {
            "grad_outputs": _addcdiv_grad,
            "dynamo": {"specialize_float": False}
            if p.source == "float"
            else {"capture_scalar_outputs": True},
            "dynamic": p.source == "float" or None,
            "frames": 1,
        },
    ),
    Case(
        "arithmetic_opmath",
        _arithmetic_opmath,
        lambda p: (
            torch.linspace(-3, 3, 128, device=p.device, dtype=p.dtype),
            torch.linspace(2, -2, 128, device=p.device, dtype=p.dtype),
        ),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        grid={
            "op_name": ("sub", "rsub", "logaddexp2", "ldexp", "ldexp_0d", "mul"),
            "numerics": STRICT_MODES,
            "upcast": (False, True),
        },
        check=lambda p: {
            "kernel": True,
            "fallbacks": (),
            # sub/rsub with alpha and logaddexp2 lower to an fma.
            "code": {
                "sub": ("tl.fma",),
                "rsub": ("tl.fma",),
                "logaddexp2": ("tl.fma",),
            }.get(p.op_name, ()),
        },
    ),
]


# Mutation, multiplication, unary, min/max and clamp rows.


def _mul_input_provenance_calls(p):
    values = specials(p.dtype, p.device)
    shared = torch.empty(2052, device=p.device, dtype=p.dtype)
    shared[:1026], shared[1026:] = values[4], values[1]
    calls = [(shared[:1025], shared[1026:2051])]
    # Read-only input aliasing and pointer alignment can change without guards.
    for left, right in ((0, 1), (0, 0), (1, 1), (0, 0), (1, 1)):
        a = values[4:5].repeat(1025 + left)[left:]
        calls.append((a, values[1:2].repeat(1025 + right)[right:]))
    return [(a.view(p.input_dtype), b.view(p.input_dtype)) for a, b in calls]


@torch.library.custom_op(
    "strict_numerics_test::pointer_alignment",
    mutates_args=(),
    tags=(torch.Tag.needs_exact_strides,),
)
def _pointer_alignment(x: torch.Tensor) -> torch.Tensor:
    return torch.full((1,), x.data_ptr() % 16, dtype=torch.int64, device=x.device)


_pointer_alignment.register_fake(
    lambda x: torch.empty((1,), dtype=torch.int64, device=x.device)
)


def _exact_stride_input_alignment(p, predicate, x):
    def branch(scale):
        return lambda x: (_pointer_alignment(x), x * scale)

    if p.mode == "cond":
        return torch.cond(predicate, branch(2), branch(3), (x,))
    return branch(2)(x)


def _exact_stride_input_alignment_calls(p):
    values = torch.arange(1, 65, device=p.device, dtype=p.dtype)
    predicate = torch.tensor(True, device=p.device)
    return [(predicate, values[offset : offset + 32]) for offset in (0, 1, 0, 2)]


def _mul_prior_reader(p, a, b, dst):
    if p.producer == "out":
        old = dst + 1
        torch.add(a, 1, out=dst)
        return old * dst * b
    old = a + 1
    a.add_(1)
    return old * a * b


def _mul_prior_reader_inputs(p):
    def make():
        a = torch.ones(1025, device=p.device, dtype=p.dtype)
        b = torch.ones_like(a, requires_grad=p.requires_grad)
        return a, b, torch.ones_like(a)

    return make


def _mul_cpu_scalar(p, x, scalar):
    if p.foreach:
        if p.scalar_left:
            return foreach_map(torch.mul, scalar, [x])[0]
        return foreach_map(torch.mul, [x], scalar)[0]
    return scalar * x if p.scalar_left else x * scalar


def _tanh_backward_scalar_cast_inputs(p):
    scalar = torch.tensor(
        1 + torch.finfo(p.dtype).eps / 2 + 2**-45, device=p.device, dtype=torch.float64
    )
    fill = 0 if p.scalar_grad else 1
    vector = torch.full((17,), fill, device=p.device, dtype=p.dtype)
    return (scalar, vector) if p.scalar_grad else (vector, scalar)


def _activation_backward_mixed_dtype(p, grad, x):
    kwargs = {"approximate": "tanh"} if p.opname == "gelu" else {}
    return getattr(torch.ops.aten, f"{p.opname}_backward").default(grad, x, **kwargs)


def _activation_backward_mixed_dtype_inputs(p):
    values = [-3.703125, -3.671875, -1.5390625, 0.0, 0.5, 1.5]
    x = torch.tensor(values, device=p.device, dtype=p.dtype)
    grad = torch.tensor(-2.7281209403305, device=p.device, dtype=torch.float64)
    return (grad.expand_as(x).clone() if p.opname == "mish" else grad), x


def _clamp_mixed_tensor_dtypes(p, x, lo, hi):
    if p.op == "clamp":
        return torch.clamp(x, lo, hi)
    return getattr(torch, p.op)(x, hi)


def _clamp_mixed_tensor_dtypes_calls(p):
    x = exhaustive_16bit(p.dtype, p.device)
    lo = torch.tensor(-1.0, dtype=torch.float32, device=p.device)
    midpoint = torch.tensor(
        1.0 + torch.finfo(p.dtype).eps / 2, dtype=torch.float64, device=p.device
    )
    above_mid = torch.nextafter(midpoint, torch.full_like(midpoint, float("inf")))
    bounds = (above_mid, torch.full_like(midpoint, float("nan")))
    if not p.zero_dim:
        lo, bounds = lo[None], tuple(hi[None] for hi in bounds)
    return [(x, lo, hi) for hi in bounds]


def _clamp_integer_to_bfloat16(p, x, lo, hi):
    return (
        torch.clamp(x, lo, hi),
        torch.clamp(lo, x, hi),
        torch.clamp(hi, lo, x),
        torch.clamp_min(x, lo),
        torch.clamp_min(lo, x),
        torch.clamp_max(x, hi),
        torch.clamp_max(hi, x),
        x.to(torch.bfloat16),
    )


def _clamp_integer_to_bfloat16_inputs(p):
    limits = torch.iinfo(p.dtype)
    values = [0, 1, limits.max]
    for exponent in range(24, limits.bits - int(p.dtype.is_signed)):
        for offset in (1, 3):
            midpoint = 2**exponent + offset * 2 ** (exponent - 8)
            values.extend(midpoint + delta for delta in (-1, 0, 1))
    if p.dtype.is_signed:
        values = [*values, *(-v for v in values), limits.min]
    lo = torch.tensor([-float("inf")], dtype=torch.bfloat16, device=p.device)
    return torch.tensor(values, dtype=p.dtype, device=p.device), lo, -lo


def _clamp_nan_fill_layout(p, x, bound):
    value = float("nan") if bound is None else bound.item()
    result = getattr(torch, p.op)(x, value)
    permutation = (1, 0) if p.layout == "transpose" else (0, 2, 3, 1)
    return result, result.permute(permutation).view(-1)


def _clamp_nan_fill_layout_calls(p):
    if p.layout == "transpose":
        x = torch.arange(6, device=p.device, dtype=p.dtype).reshape(2, 3).t()
    else:
        x = torch.arange(120, device=p.device, dtype=p.dtype).reshape(2, 3, 4, 5)
        x = x.contiguous(memory_format=torch.channels_last)
    bounds = (None, *torch.tensor([0.7, math.nan], dtype=torch.float64))
    return [(x, bound) for bound in bounds]


def _softshrink_calls(p):
    calls = []
    # The first value is specialized; later values reuse one graph (f32).
    for lambd in (0.5, 0.1, 0.3):
        # lambd is not representable, so its rounding is observable.
        bound = torch.tensor([lambd, -lambd], dtype=p.dtype, device=p.device)
        others = torch.tensor(
            [0.0, -0.0, 0.05, -0.05, float("nan")], dtype=p.dtype, device=p.device
        )
        away = torch.nextafter(bound, bound * 2)
        x = torch.cat((bound, away, torch.nextafter(bound, bound * 0), others))
        calls.append((x.requires_grad_(), lambd))
    return calls


def _softshrink_grad(t):
    grad = torch.full_like(t, -0.0)
    grad[::2] = 1.5
    return grad


def _eager_division_inputs(p):
    x = torch.full((1024,), 11.0, device=p.device)
    y = torch.full((1024,), 7.0, device=p.device)
    tiny = torch.finfo(x.dtype).tiny
    subnormal = tiny * torch.finfo(x.dtype).eps
    x[:6] = torch.tensor([1.0, tiny, subnormal, subnormal, -0.0, -subnormal])
    y[:6] = torch.tensor([tiny, subnormal, 1.0, 2.0, 1.0, 1.0])
    return x, y


def _nan_every_4th(x, *, requires_grad):
    """NaN in every 4th column of x, and y = 0.5 with the same NaN pattern."""
    x[..., ::4] = float("nan")
    y = torch.full((2048,), 0.5, device=x.device, dtype=x.dtype)
    y[::4] = float("nan")
    return x, y.requires_grad_(requires_grad)


def _mul_local_mutation(p, z, x, y):
    z.add_(3)
    return x.clone().mul_(y)


def _mul_local_mutation_calls(p):
    def make(offset):
        def inputs():
            x = torch.arange(2048 + offset, device=p.device, dtype=p.dtype)[offset:]
            z = torch.arange(8, device=p.device, dtype=p.dtype)
            return z, *_nan_every_4th(x, requires_grad=p.requires_grad)

        return inputs

    return [make(0), make(1)]


def _mul_view_mutation_backward(p, z, x, y):
    z.add_(3)
    x.add_(1)
    selected = x[p.index]
    selected.mul_(y)
    return selected


def _mul_view_mutation_backward_calls(p):
    def make(offset):
        def inputs():
            x = torch.arange(
                2 * 4097 + 2048 + offset, device=p.device, dtype=p.dtype
            ).as_strided((3, 2048), (4097, 1), offset)
            # An earlier unrelated mutation must not supply x's provenance.
            z = torch.arange(8, device=p.device, dtype=p.dtype)
            return z, *_nan_every_4th(x, requires_grad=True)

        return inputs

    return [make(1), make(0)]


def _arange_by_8(t):
    return torch.arange(t.numel(), device=t.device, dtype=t.dtype) / 8


STRICT_CASES += [
    Case(
        "mul_input_provenance",
        lambda p, a, b: a.view(p.dtype) * b.view(p.dtype),
        _mul_input_provenance_calls,
        dtypes=(torch.float64,),
        grid={
            "numerics": STRICT_MODES,
            "cudagraphs": (False, True),
            "input_dtype": (torch.float64, torch.int64, torch.float32),
        },
        check=lambda p: {
            "options": {"triton.cudagraphs": p.cudagraphs},
            "code": ("@triton.jit",),
            "frames": 1,
        },
    ),
    # An exact-stride native call sees eager's input pointer (its vectorization can
    # depend on the alignment), also inside control flow and with CUDA graphs enabled.
    Case(
        "exact_stride_input_alignment",
        _exact_stride_input_alignment,
        _exact_stride_input_alignment_calls,
        dtypes=(torch.float32,),
        grid={"numerics": STRICT_MODES, "mode": ("plain", "cond", "cudagraphs")},
        check=lambda p: {
            "options": {"triton.cudagraphs": p.mode == "cudagraphs"},
            "frames": 1,
            # Codegen must not assume the preserved input is 16-byte aligned.
            "not_code": ("'configs': [{(0,): [['tt.divisibility'",),
        },
    ),
    # A read of an operand before its in-place or out= update keeps the old value.
    Case(
        "mul_prior_reader_mutation",
        _mul_prior_reader,
        _mul_prior_reader_inputs,
        dtypes=(torch.float64,),
        grid={
            "numerics": STRICT_MODES,
            "producer": ("inplace", "out"),
            "requires_grad": (False, True),
        },
        check=lambda p: {
            "options": {"triton.cudagraphs": False},
            "grad_outputs": torch.ones_like if p.requires_grad else None,
        },
        extra=lambda test, results, p: test.assertEqual(
            results[0][0], torch.full_like(results[0][0], 4)
        ),
    ),
    Case(
        "mul_arange",
        lambda p, x: torch.arange(x.numel(), device=x.device, dtype=p.dtype)
        * torch.arange(x.numel(), device=x.device, dtype=p.dtype),
        lambda p: (torch.empty(1025, device=p.device),),
        dtypes=(torch.float64,),
        grid={"numerics": STRICT_MODES, "index_propagation": (False, True)},
        check=lambda p: {
            "options": {"constant_and_index_propagation": p.index_propagation},
            "code": ("@triton.jit",),
        },
    ),
    Case(
        "mul_cpu_scalar_specials",
        _mul_cpu_scalar,
        lambda p: [
            (specials(p.dtype, p.device), scalar)
            # Finite values, infinities and one NaN.
            for scalar in specials(p.scalar_dtype, "cpu")[:7]
        ],
        dtypes=(torch.float64,),
        grid={
            "numerics": STRICT_MODES,
            "scalar_left": (False, True),
            "scalar_dtype": (torch.float32, torch.float64),
            "foreach": (False, True),
        },
    ),
    Case(
        "tanh_backward_scalar_cast",
        lambda p, grad, output: torch.ops.aten.tanh_backward.default(grad, output),
        _tanh_backward_scalar_cast_inputs,
        dtypes=HALF_DTYPES,
        grid={"upcast": (False, True), "scalar_grad": (False, True)},
        check={"numerics": "strict_pointwise"},
    ),
    Case(
        "activation_backward_mixed_dtype",
        _activation_backward_mixed_dtype,
        _activation_backward_mixed_dtype_inputs,
        dtypes=HALF_DTYPES,
        grid={"upcast": (False, True), "opname": ("gelu", "hardswish", "mish", "silu")},
        check={"numerics": "strict_pointwise"},
    ),
    Case(
        "clamp_mixed_tensor_dtypes",
        _clamp_mixed_tensor_dtypes,
        _clamp_mixed_tensor_dtypes_calls,
        dtypes=HALF_DTYPES,
        grid={"zero_dim": (False, True), "op": ("clamp", "clamp_min", "clamp_max")},
        check={"numerics": "strict_pointwise"},
    ),
    Case(
        "clamp_integer_to_bfloat16",
        _clamp_integer_to_bfloat16,
        _clamp_integer_to_bfloat16_inputs,
        dtypes=(torch.int32, torch.int64, torch.uint32, torch.uint64),
        grid={"upcast": (False, True)},
        check={"numerics": "strict_pointwise", "code": ("2float_rn",)},
    ),
    Case(
        "computed_index_to_bfloat16",
        lambda p, x: getattr(x, p.op)(-1).to(torch.bfloat16),
        lambda p: (torch.randn((16, 16), device=p.device, dtype=p.dtype),),
        dtypes=(torch.float32,),
        grid={"op": ("argmax", "argmin"), "upcast": (False, True)},
        check={"numerics": "strict_pointwise", "code": ("ll2float_rn",)},
    ),
    Case(
        "clamp_integer_wide_bounds",
        lambda p, x: (
            x.clamp(p.lo, p.hi),
            torch.clamp_min(x, p.lo),
            torch.clamp_max(x, p.hi),
        ),
        lambda p: (_integral_values(p.dtype, p.device),),
        dtypes=INTEGRAL_DTYPES,
        grid={"numerics": STRICT_MODES, "lo": (-300, -1, 100), "hi": (1, 120, 400)},
    ),
    Case(
        "clamp_integer_symbolic_bounds",
        lambda p, x: (
            x.clamp(-x.shape[0], x.shape[0] + 44),
            torch.clamp_min(x, x.shape[0] - 257),
            torch.clamp_max(x, x.shape[0]),
        ),
        _sliced_integral_values,
        dtypes=(torch.int8, torch.uint8, torch.int64, torch.uint64),
        grid={"numerics": STRICT_MODES},
        check={"dynamic": True},
    ),
    Case(
        "threshold_integer",
        lambda p, x: torch.nn.functional.threshold(x, p.threshold, 7),
        lambda p: (_integral_values(p.dtype, p.device),),
        dtypes=(torch.int8, torch.uint8, torch.int32),
        grid={"numerics": STRICT_MODES, "threshold": (2.5, 3.7, 100)},
    ),
    Case(
        "threshold_integer_negative",
        lambda p, x, t: torch.nn.functional.threshold(
            x, t.item() if p.unbacked else -2.5, 7
        ),
        lambda p: (
            _integral_values(p.dtype, p.device),
            torch.tensor(-2.5, device=p.device),
        ),
        dtypes=(torch.int8,),
        grid={"numerics": STRICT_MODES, "unbacked": (False, True)},
        check={"dynamo": {"capture_scalar_outputs": True}},
    ),
    Case(
        "clamp_scalar_single_bound",
        lambda p, x, bound: (
            getattr(torch, f"clamp_{p.bound_kind}") if p.standalone else torch.clamp
        )(x, **{p.bound_kind: bound}),
        lambda p: [
            (
                torch.tensor(
                    [-math.inf, -1.0, -0.0, 0.0, 1.0, math.inf, math.nan],
                    device=p.device,
                    dtype=p.dtype,
                ),
                bound,
            )
            for bound in (-0.0, 0.7, 1e-42, math.nan)
        ],
        grid={"bound_kind": ("min", "max"), "standalone": (False, True)},
        check={"numerics": "strict_pointwise"},
    ),
    Case(
        "clamp_nan_fill_layout",
        _clamp_nan_fill_layout,
        _clamp_nan_fill_layout_calls,
        grid={
            "op": ("clamp_min", "clamp_max"),
            "layout": ("transpose", "channels_last"),
        },
        check={
            "numerics": "strict_pointwise",
            "dynamo": {"capture_scalar_outputs": True},
            "strides": True,
        },
    ),
    Case(
        "softshrink_strict_symbolic_lambd",
        lambda p, x, lambd: torch.nn.functional.softshrink(x, lambd),
        _softshrink_calls,
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        grid={"numerics": STRICT_MODES},
        # Half-precision inputs round lambd with scalar_tensor, which tensorify
        # cannot handle, so lambd is specialized there.
        check=lambda p: {
            "options": {"force_disable_caches": True},
            "grad_outputs": _softshrink_grad,
            "frames": 2 if p.dtype == torch.float32 else None,
        },
    ),
    Case(
        "compile_options_enable_eager_division",
        lambda p, a, b: a / b,
        _eager_division_inputs,
        dtypes=(None,),
        grid={"mode": STRICT_MODES},
        check=lambda p: {
            "numerics": "default",
            "compile_options": {"numerics": p.mode},
            "code": ("div_rn",),
        },
    ),
    Case(
        "mul_local_mutation",
        _mul_local_mutation,
        _mul_local_mutation_calls,
        dtypes=(torch.float64,),
        grid={"numerics": STRICT_MODES, "requires_grad": (False, True)},
        check=lambda p: {
            "options": {"triton.cudagraphs": False},
            "grad_outputs": _arange_by_8 if p.requires_grad else None,
        },
    ),
    Case(
        "mul_view_mutation_backward",
        _mul_view_mutation_backward,
        _mul_view_mutation_backward_calls,
        dtypes=(torch.float64,),
        grid={"numerics": STRICT_MODES, "index": (-1, 1)},
        check={"options": {"triton.cudagraphs": False}, "grad_outputs": _arange_by_8},
    ),
    Case(
        "sum_fallback_preserves_eager_input_layout",
        lambda p, a, b: (a + b).sum(p.axis),
        lambda p: (
            torch.randn(301, 64, device=p.device, dtype=p.dtype).t(),
            torch.randn(64, 301, device=p.device, dtype=p.dtype),
        ),
        dtypes=(torch.float32, torch.float64),
        grid={"axis": (None, 1)},
        check={"code": ("@triton.jit",)},
    ),
]


@REQUIRES_NVIDIA_TRITON
class StrictNumericsCompileTest(StrictNumericsTestCase):
    @parametrize("keyword", (False, True))
    @parametrize("tensor_std", (False, True))
    def test_cpu_scalar_out_preflight_rng(self, device, keyword, tensor_std):
        import torch._refs as refs

        mean = torch.zeros(())
        std = torch.ones(8, device=device) if tensor_std else 1.0
        out = torch.empty((8,) if tensor_std else (), device=device)
        generator = torch.Generator().manual_seed(0)
        before = generator.get_state()
        with self.assertRaisesRegex(RuntimeError, "cross-device copies"):
            if keyword:
                refs.normal(mean=mean, std=std, out=out, generator=generator)
            else:
                refs.normal(mean, std=std, out=out, generator=generator)
        self.assertEqual(generator.get_state(), before)

    @dtypes(*FLOAT_DTYPES)
    @parametrize("dynamic", (False, True))
    @parametrize("alias", (False, True))
    @parametrize("operation", ("div_none", "div_trunc", "div_floor", "floor_divide"))
    def test_cpu_scalar_div_out(self, device, dtype, dynamic, alias, operation):
        def fn(a, b, out):
            if operation == "floor_divide":
                return torch.floor_divide(a, b, out=out)
            rounding = (
                None if operation == "div_none" else operation.removeprefix("div_")
            )
            return torch.div(a, b, rounding_mode=rounding, out=out)

        outs = []

        def inputs():
            b = torch.linspace(0.5, 2.0, 32, device=device, dtype=dtype).reshape(8, 4)
            b[:, 0] = 1
            outs.append(b if alias else torch.empty_like(b))
            return _cpu_dividend(dtype), b, outs[-1]

        [(actual, _)] = self.check_strict(
            fn, inputs, dynamic=dynamic, kernel=True, fallbacks=()
        )
        # check_strict builds the eager inputs first, then the compiled ones.
        self.assertIs(actual, outs[1])

    @dtypes(*FLOAT_DTYPES)
    @parametrize("rounding", (None, "trunc", "floor"))
    @parametrize("alias", (False, True))
    @parametrize("keyword", (False, True))
    def test_cpu_scalar_div_out_metadata(self, device, dtype, rounding, alias, keyword):
        from torch._dispatch.python import enable_python_dispatcher
        from torch._meta_registrations import meta_div_tensor_mode
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), enable_python_dispatcher():
            a = torch.empty((), dtype=torch.float64)
            b = torch.empty((8, 4), device=device, dtype=dtype)
            out = b if alias else torch.empty_like(b)
            if keyword:
                result = meta_div_tensor_mode(a=a, b=b, rounding_mode=rounding, out=out)
            else:
                result = meta_div_tensor_mode(a, b, rounding_mode=rounding, out=out)
            self.assertIs(result, out)
            self.assertEqual(result.shape, b.shape)
            self.assertEqual(result.dtype, dtype)
            self.assertEqual(result.device, b.device)

    @parametrize("keyword", (False, True))
    @parametrize(
        "operation", ("neg", "div", "neg_vector", "take_vector", "take_scalar")
    )
    def test_cpu_scalar_out_wrapper_devices(self, device, keyword, operation):
        import torch._refs as refs
        from torch._dispatch.python import enable_python_dispatcher
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), enable_python_dispatcher():
            a = torch.empty(())
            vector = torch.empty((8,))
            out = torch.empty((), device=device)
            # A non-scalar CPU input to take fails the input device check first.
            message = "same device" if operation == "take_vector" else "cross-device"
            with self.assertRaisesRegex(RuntimeError, message):
                if operation == "neg":
                    refs.neg(a=a, out=out) if keyword else refs.neg(a, out=out)
                elif operation == "div":
                    if keyword:
                        refs.div(a=a, b=a, rounding_mode="floor", out=out)
                    else:
                        refs.div(a, a, rounding_mode="floor", out=out)
                elif operation == "neg_vector":
                    if keyword:
                        refs.neg(a=vector, out=out)
                    else:
                        refs.neg(vector, out=out)
                else:
                    from torch._meta_registrations import meta_take

                    index = torch.empty((8,), device=device, dtype=torch.int64)
                    out = torch.empty((8,), device=device)
                    if operation == "take_scalar":
                        if keyword:
                            meta_take(self=a, index=index, out=out)
                        else:
                            meta_take(a, index, out=out)
                    elif keyword:
                        torch.take(input=vector, index=index, out=out)
                    else:
                        torch.take(vector, index, out=out)

    def test_addcdiv_strict_routing(self, device):
        # Dynamo also reads strict numerics from the torch.compile options; strict
        # export keeps the default div + mul + add trace.
        class AddcDiv(torch.nn.Module):
            def forward(self, s, t1, t2, v):
                return torch.addcdiv(s, t1, t2, value=v)

        fn = AddcDiv()
        ends = ((-3, 3), (2, -2), (0.3, 2.9))
        args = tuple(torch.linspace(*e, 1024, device=device).half() for e in ends)
        args += (torch.tensor(0.7, dtype=torch.float64),)
        compiled = torch.compile(fn, fullgraph=True, options={"numerics": "strict"})
        assert_strict_equal(compiled(*args), fn(*args))
        # The prim's eager implementation does not read a device value on the host.
        aot_eager = torch.compile(fn, backend="aot_eager", fullgraph=True)
        device_args = (*args[:3], torch.tensor(0.7, device=device))
        with config.patch(numerics="strict"):
            aot_eager(*device_args)
            torch.cuda.set_sync_debug_mode("error")
            try:
                aot_eager(*device_args)
            finally:
                torch.cuda.set_sync_debug_mode(0)
            exported = torch.export.export(fn, args, strict=True)
        self.assertNotIn("prims.addcdiv", exported.graph_module.code)
        self.assertIn("aten.div", exported.graph_module.code)

    @dtypes(*FLOAT_DTYPES)
    @parametrize("kind", ("symbolic", "cpu_float", "cpu_double", "cpu_first"))
    @parametrize("mode", (None, "floor", "trunc"))
    @parametrize("upcast", (False, True))
    def test_scalar_divisor_precision(self, device, dtype, kind, mode, upcast):
        x = torch.randn((3, 10000), device=device, dtype=dtype)
        divisor = None
        if kind == "cpu_first":
            x[:, 0] = 1.0
            divisor = _cpu_dividend(dtype)
        elif kind != "symbolic":
            cpu_dtype = torch.float32 if kind == "cpu_float" else torch.float64
            divisor = torch.tensor(0.7, dtype=cpu_dtype)

        def fn(x, divisor):
            if kind == "cpu_first":
                return torch.div(divisor, x, rounding_mode=mode)
            return torch.div(
                x, x.shape[0] if divisor is None else divisor, rounding_mode=mode
            )

        self.check_strict(
            fn,
            (x, divisor),
            numerics="strict_pointwise",
            upcast=upcast,
            dynamic=True,
            kernel=True,
            fallbacks=(),
        )

    @largeTensorTest(
        lambda self, device, dtype, kind: 6 << 30 if kind == "split" else 0,
        inductor=True,
    )
    @dtypes(*FLOAT_DTYPES)
    @parametrize("kind", ("native", "split", "symbolic"))
    def test_generated_sum_strided_program_grid(self, device, dtype, kind):
        from torch._inductor.kernel import cuda_native_sum as kernels

        grids = (
            kernels.cuda_native_sum_grid,
            kernels.cuda_dynamic_sum_grid,
            kernels.cuda_symbolic_sum_grid,
        )
        meta = {"M": 1 << 31, "MAX_CTAS": 1, "FINAL": True}
        self.assertLessEqual(grids[0](meta)[0], 65535)
        self.assertLessEqual(grids[2](1 << 31, 1, 1, 1, meta)[0], 65535)
        meta["FINAL"] = False
        self.assertLessEqual(grids[1](1 << 31, 2, meta)[0], 65535)
        self.assertLessEqual(grids[2](1, 1 << 31, 2, 2, meta)[0], 65535)

        # More than 65535 outputs exceed the grid cap, so CTAs stride over outputs.
        # The unbacked 1-D (dynamic) sum cannot exceed its cap within device memory.
        outputs = 1 << 17
        if kind == "split":
            stride = (1 << 30) // dtype.itemsize
            x = torch.empty_strided(
                (3, outputs), (stride, 1), device=device, dtype=dtype
            )
            x.copy_(torch.randn(x.shape, device=device, dtype=dtype))
        else:
            # The symbolic sum splits rows across CTAs from 256 rows.
            rows = 256 if kind == "symbolic" else 3
            x = torch.randn((rows, outputs), device=device, dtype=dtype)
        mask = torch.ones(x.size(0), device=device, dtype=torch.bool)

        def fn(x, mask):
            if kind == "symbolic":
                count = mask.nonzero().size(0)
                x = x.as_strided((count, *x.shape[1:]), x.stride())
            return x.sum(0)

        self.check_strict(fn, (x, mask), dynamo=_CAPTURE_DYNAMIC_SHAPES)

    @dtypes(torch.float32, torch.float64)
    @parametrize("inner_tree", (False, True))
    def test_generated_sum_native_override_route(self, device, dtype, inner_tree):
        from torch._native.registry import (
            deregister_op_overrides,
            reenable_op_overrides,
        )

        registered = torch.ops.aten.sum.dim_IntList in native_decomp_table(
            overrides_only=True
        )
        if inner_tree and not registered:
            self.skipTest("requires active native inner-tree sum registration")
        # Without the inner-tree route, deregister the override if it is active.
        deregister = registered and not inner_tree
        if deregister:
            deregister_op_overrides(disable_op_symbols="sum.dim_IntList")
        route = (INNER_TREE_CALL,)
        try:
            self.check_strict(
                lambda x: x.sum(1),
                (torch.ones((2, 257), device=device, dtype=dtype),),
                fallbacks=(),
                code=route if inner_tree else (),
                not_code=() if inner_tree else route,
            )
        finally:
            if deregister:
                reenable_op_overrides(enable_op_symbols="sum.dim_IntList")

    @largeTensorTest("6GB", inductor=True)
    @dtypes(torch.float32)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_generated_unbacked_sum_large_output_scratch(self, device, dtype):
        x = torch.zeros((256, 1 << 22), device=device, dtype=dtype)
        x[0], x[1], x[2] = 1, 1e20, -1e20
        mask = torch.ones(256, device=device, dtype=torch.bool)

        def fn(x, mask):
            count = mask.nonzero().size(0)
            return x.as_strided((count, x.size(1)), x.stride()).sum(0)

        # Measure only the compiled call, so eager runs before the peak reset.
        expected = fn(x, mask)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        with config.patch(numerics="strict", fx_graph_cache=False):
            actual = torch.compile(fn, fullgraph=True)(x, mask)
        assert_strict_equal(actual, expected)
        self.assertLess(torch.cuda.max_memory_allocated(device) - baseline, 1 << 29)

    def _cudnn_bn_leaves(self, device, dtype, shape, channels_last):
        x = _bn_input(shape, channels_last, device, dtype)
        weight, bias, mean, var = _bn_parameters(x, var_offset=0.5)
        leaves = (x, weight, bias)
        return *(t.requires_grad_() for t in leaves), mean, var

    @skipCUDAIfNoCudnn
    @dtypes(*_CUDNN_BN_DTYPES)
    @parametrize(
        "shape",
        (
            (2, 3, 4, 4),
            (3, 17, 8, 9),
            (2, 3, 128, 129),
            (16, 32, 64, 64),
            (2, 3, 4, 4, 5),
            (2, 3, 1024, 1),
        ),
    )
    @parametrize("channels_last", (False, True))
    @parametrize("momentum", (0.1, 1.0))
    @parametrize("track_running_stats", (False, True))
    def test_generated_cudnn_batch_norm_statistics(
        self, device, dtype, shape, channels_last, momentum, track_running_stats
    ):
        from torch._inductor.inductor_prims import cudnn_batch_norm_statistics

        x = _bn_input(shape, channels_last, device, dtype)
        _, _, mean, var = _bn_parameters(x, var_offset=0.5, running=track_running_stats)
        original = (None, None) if mean is None else (mean.clone(), var.clone())

        def fn(x, mean, var):
            return cudnn_batch_norm_statistics(x, mean, var, momentum, 1e-5)

        [(actual, _)] = self.check_strict(
            fn,
            (x, mean, var),
            kernel=True,
            fallbacks=(),
            code=("triton_helpers.cuda_cudnn_bn_",),
            not_code=("aten.cudnn_batch_norm",),
        )
        assert_strict_equal((mean, var), original)
        for first, second in itertools.combinations(actual, 2):
            self.assertFalse(torch._C._is_alias_of(first, second))

    @skipCUDAIfNoCudnn
    @dtypes(*_CUDNN_BN_DTYPES)
    @parametrize(
        "shape", ((2, 3, 4, 4), (3, 17, 8, 9), (2, 3, 128, 129), (16, 32, 64, 64))
    )
    @parametrize("channels_last", (False, True))
    def test_generated_cudnn_batch_norm_pair(self, device, dtype, shape, channels_last):
        def fn(x, weight, bias, mean, var):
            mean, var = mean.clone(), var.clone()
            output, save_mean, invstd, _ = (
                torch.ops.aten._batch_norm_with_update.default(
                    x, weight, bias, mean, var, 0.1, 1e-5
                )
            )
            return output, save_mean, invstd, mean, var

        self.check_strict(
            fn,
            self._cudnn_bn_leaves(device, dtype, shape, channels_last),
            grad_outputs=torch.randn_like,
            fallbacks=(),
            graph_code=("triton_helpers.cuda_cudnn_bn_",),
            not_code=("aten.cudnn_batch_norm_backward",),
        )

    @skipCUDAIfNoCudnn
    @dtypes(*_CUDNN_BN_DTYPES)
    @parametrize(
        "shape", ((2, 3, 4, 4), (3, 17, 8, 9), (2, 3, 128, 129), (16, 32, 64, 64))
    )
    @parametrize("channels_last", (False, True))
    @parametrize("training", (False, True))
    def test_generated_cudnn_functional_batch_norm_pair(
        self, device, dtype, shape, channels_last, training
    ):
        def fn(x, weight, bias, mean, var):
            mean, var = mean.clone(), var.clone()
            output = torch.nn.functional.batch_norm(
                x, mean, var, weight, bias, training, 0.1, 1e-5
            )
            return output, mean, var

        self.check_strict(
            fn,
            self._cudnn_bn_leaves(device, dtype, shape, channels_last),
            grad_outputs=torch.randn_like,
            fallbacks=(),
            code=("triton_helpers.cuda_cudnn_bn_",) if training else (),
            not_code=("aten.cudnn_batch_norm",),
        )

    @skipCUDAIfNoCudnn
    @parametrize("training", (False, True))
    @parametrize("stat", ("running_mean", "running_var"))
    def test_generated_cudnn_batch_norm_running_stats_not_differentiable(
        self, device, training, stat
    ):
        x = torch.randn(2, 3, 4, 4, device=device, requires_grad=True)
        weight = torch.ones(3, device=device, requires_grad=True)
        bias = torch.zeros_like(weight, requires_grad=True)
        mean = torch.zeros_like(weight, requires_grad=stat == "running_mean")
        var = torch.ones_like(weight, requires_grad=stat == "running_var")

        def fn(x, weight, bias, mean, var):
            return torch.nn.functional.batch_norm(
                x, mean, var, weight, bias, training, 0.1, 1e-5
            )

        error = f"not differentiable with respect to argument '{stat}'"
        with self.assertRaisesRegex(RuntimeError, error):
            fn(x, weight, bias, mean, var)
        with config.patch(numerics="strict"):
            with self.assertRaisesRegex(RuntimeError, error):
                torch.compile(fn, fullgraph=True)(x, weight, bias, mean, var)

    @skipCUDAIfNoCudnn
    @dtypes(torch.float16, torch.float32)
    @parametrize("channels_last", (False, True))
    def test_cudnn_batch_norm_forward_backward(self, device, dtype, channels_last):
        eps = 2**-16
        x = (torch.arange(96, device=device) % 2 * 2 - 1).to(dtype).reshape(2, 3, 4, 4)
        if dtype == torch.float32:
            x *= 1 - 2**-17
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        x.requires_grad_(True)
        weight = torch.ones(3, device=device, requires_grad=True)
        bias = torch.zeros_like(weight, requires_grad=True)

        def inputs():
            # Fresh running statistics per side: training updates them in place.
            return x, weight, bias, torch.zeros_like(weight), torch.ones_like(weight)

        backend = torch._C._select_batch_norm_backend(*inputs(), True, eps)
        self.assertEqual(backend, torch._C._BatchNormBackend.Cudnn)
        self.check_strict(
            lambda x, weight, bias, mean, var: torch.nn.functional.batch_norm(
                x, mean, var, weight, bias, True, 1.0, eps
            ),
            inputs,
            grad_outputs=torch.ones_like,
            fallbacks=(),
        )

    @dtypes(torch.float64)
    def test_generated_mv_planning_workspace(self, device, dtype):
        for _ in range(32):
            torch._C._cuda_getGemvLaunchPlan(dtype, 256, 16, 256, 1, True, 0, 0)
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_reserved(device)
        for _ in range(128):
            torch._C._cuda_getGemvLaunchPlan(dtype, 256, 16, 256, 1, True, 0, 0)
        torch.cuda.synchronize(device)
        self.assertLessEqual(
            torch.cuda.memory_reserved(device) - before, 64 * 1024 * 1024
        )

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    @parametrize("op", ("aten", "prims"))
    def test_where_predicate_dtype(self, device, dtype, numerics, op):
        call = torch.where if op == "aten" else torch.ops.prims.where.default
        a = torch.tensor([1, -0.0, 3], dtype=dtype, device=device)
        b = torch.tensor([10, 0.0, 30], dtype=dtype, device=device)
        mask = torch.tensor([False, True, True], device=device)
        for predicate_dtype in (torch.bool, torch.uint8, torch.float32, torch.int64):
            predicate = (
                torch.tensor([0, 2, 255], dtype=predicate_dtype, device=device)
                if predicate_dtype == torch.uint8
                else mask.to(predicate_dtype)
            )
            if predicate_dtype in (torch.bool, torch.uint8):
                conditions = (predicate, predicate[1]) if op == "aten" else (predicate,)
                self.check_strict(
                    call, *[(c, a, b) for c in conditions], numerics=numerics
                )
            else:
                compiled = torch.compile(
                    call, fullgraph=True, options={"numerics": numerics}
                )
                for target in (call, compiled):
                    with self.assertRaisesRegex(
                        RuntimeError, "(condition|predicate).*bool"
                    ):
                        target(predicate, a, b)

    @dtypes(torch.float32)
    @parametrize(
        "case",
        (
            "masked_fill",
            "value_only",
            "where",
            "func_grad",
            "cudagraph",
            "detached",
            "subclass_input",
            "subclass_mask",
            "custom_autograd",
            "subclass_extracted_mask",
        ),
    )
    def test_masked_fill_backward_provenance(self, device, dtype, case):
        from torch.testing._internal.two_tensor import TwoTensor

        mask = torch.arange(528, device=device) % 3 == 0
        wrapped_mask = TwoTensor(mask, mask.clone())
        grad = torch.randn(528, dtype=dtype, device=device)
        x = torch.zeros_like(grad, requires_grad=case != "value_only")
        value = torch.ones((), dtype=dtype, device=device, requires_grad=True)
        subclass = case in ("subclass_input", "subclass_mask")
        if subclass:
            if case == "subclass_input":
                x = TwoTensor(x.detach(), x.detach().clone()).requires_grad_()
            else:
                mask = wrapped_mask
            grad = TwoTensor(grad, grad.clone())

        class CustomMaskedFill(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, fill):
                ctx.save_for_backward(mask)
                return inp.masked_fill(mask, fill)

            @staticmethod
            def backward(ctx, upstream):
                (saved_mask,) = ctx.saved_tensors
                zero = torch.full((), 0.0, device=device, dtype=dtype)
                return (
                    torch.where(saved_mask, zero, upstream),
                    torch.where(saved_mask, upstream, zero).sum(),
                )

        def fn(inp, fill):
            if case == "subclass_extracted_mask":
                return inp.masked_fill(wrapped_mask.clone().a, fill)
            if case == "custom_autograd":
                return CustomMaskedFill.apply(inp, fill)
            if case == "detached":
                return (
                    torch.where(mask, fill, inp),
                    inp.detach().masked_fill(mask, fill.detach()),
                )
            if case == "where":
                return torch.where(mask, fill, inp)
            return inp.masked_fill(mask, fill)

        if case == "func_grad":
            call = torch.func.grad(
                lambda inp, fill: (fn(inp, fill) * grad).sum(), argnums=(0, 1)
            )
            expected = call(x, value)
        else:
            call = fn
            inputs = (value,) if case == "value_only" else (x, value)
            eager = fn(x, value)
            expected = torch.autograd.grad(
                eager[0] if case == "detached" else eager, inputs, grad
            )
        options = {"numerics": "strict"}
        if case == "cudagraph":
            options["triton.cudagraphs"] = True
        result = torch.compile(call, fullgraph=True, options=options)(x, value)
        actual = (
            result
            if case == "func_grad"
            else torch.autograd.grad(
                result[0] if case == "detached" else result, inputs, grad
            )
        )
        if subclass:
            actual, expected = tree_map_only(
                TwoTensor, lambda t: (t.a, t.b), (actual, expected)
            )
        assert_strict_equal(actual, expected)

    @ops(
        [op for op in op_db if op.name == "_native_batch_norm_legit"],
        allowed_dtypes=FLOAT_DTYPES,
    )
    def test_batch_norm_parameter_gradients(self, device, dtype, op):
        for sample in op.sample_inputs(device, dtype, requires_grad=True):
            if len(sample.args) != 7:
                continue

            def fn(inp, *args):
                args = tuple(
                    x.clone() if isinstance(x, torch.Tensor) else x for x in args
                )
                return op.op(inp, *args)[0]

            # Request parameter gradients while keeping the input gradient disabled.
            self.check_strict(
                fn,
                (sample.input.detach(), *sample.args),
                grad_outputs=torch.ones_like,
            )

    @ops(
        [op for op in op_db if op.name == "_native_batch_norm_legit"],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("view", ("slice", "expand", "convolution"))
    def test_batch_norm_computed_view(self, device, dtype, op, view):
        for sample in op.sample_inputs(device, dtype, requires_grad=False):
            if sample.input.ndim < 3 or (
                view == "convolution" and sample.input.ndim != 4
            ):
                continue

            def fn(inp, *args):
                inp = inp + 1
                if view == "slice":
                    inp = inp[..., ::2]
                elif view == "expand":
                    inp = inp[:, :, :1].expand_as(inp)
                # Isolate native updates to running statistics between calls.
                args = tuple(
                    x.clone() if isinstance(x, torch.Tensor) else x for x in args
                )
                result = op.op(inp, *args, **sample.kwargs)
                if view == "convolution":
                    # A convolution consumer makes Inductor prefer channels last.
                    weight = inp.new_ones((inp.shape[1], 1, 1, 1))
                    result = (
                        *result,
                        torch.nn.functional.conv2d(inp, weight, groups=inp.shape[1]),
                    )
                return result

            self.check_strict(
                fn,
                (sample.input, *sample.args),
                options={
                    "force_layout_optimization": True,
                    "realize_reads_threshold": 0,
                },
            )

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    @parametrize("source", ("power", "product", "floor", "difference"))
    def test_whole_input_stride_power(self, device, dtype, numerics, source):
        env = ShapeEnv()
        u, v, k = [env.create_unbacked_symint() for _ in range(3)]
        torch._check(u >= 3)
        torch._check(v >= 3)
        torch._check(u > v)
        torch._check(k >= 0)
        stride = {
            "power": u**2,
            "product": u * v,
            "floor": u // 2,
            "difference": u - v,
        }[source]
        mode = FakeTensorMode(shape_env=env)
        with mode:
            fake = torch.empty(
                (2 * (stride**2 + k**2) + 3,), device=device, dtype=dtype
            ).as_strided((3, 3), (stride, 1))
        env.pending_fresh_unbacked_symbols.clear()
        gm, *_ = _as_strided_stride_graph(_square, _square)
        FakeTensorProp(gm, mode=mode).propagate(fake, k)
        _preserve_strides(gm, numerics)
        for stride, known in ((9, 0), (10, 3)):
            tensor = torch.empty(
                2 * (stride**2 + known**2) + 3, device=device, dtype=dtype
            ).as_strided((3, 3), (stride, 1))
            self.assertEqual(gm(tensor, known), stride**2 + known**2)

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    @parametrize("two_dimensions", (False, True))
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_addr_unbacked_strides(self, device, dtype, numerics, two_dimensions):
        def fn(mask1, mask2):
            m = torch.nonzero(mask1).shape[0]
            n = torch.nonzero(mask2).shape[0] if two_dimensions else 3
            x = torch.empty_strided((m, n), (1, m), device=device, dtype=dtype)
            x.fill_(0.5)
            a = torch.ones(m, device=device, dtype=dtype)
            b = torch.ones(n, device=device, dtype=dtype)
            out = torch.addr(x, a, b, beta=0, alpha=2.3)
            return out, out + 1, out.stride()

        counts = itertools.product((0, 1, 2), (0, 1, 2) if two_dimensions else (3,))
        check_unbacked_outputs(self, fn, device, counts, numerics)

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    def test_preserve_symbolic_strides_input_mutation(self, device, dtype, numerics):
        # Input producers must read the incoming geometry before mutations.
        for symbolic_shape, (mutation, args) in itertools.product(
            (False, True), STRIDE_MUTATIONS
        ):
            shape_env = ShapeEnv()
            u = shape_env.create_unbacked_symint()
            torch._check(u >= 3)
            mode = FakeTensorMode(shape_env=shape_env)
            with mode:
                fake = torch.empty_strided(
                    (3, u if symbolic_shape else 3), (u, 1), device=device, dtype=dtype
                )
            gm, x, _, mutated = _mutation_stride_graph(mutation, args, producer=False)
            FakeTensorProp(gm, mode=mode).propagate(fake)
            self.assertEqual(x.meta["val"].stride()[1], 1)
            _preserve_strides(gm, numerics)
            nodes = list(gm.graph.nodes)
            for node in nodes:
                if node.target in (
                    torch.ops.aten.sym_stride.int,
                    torch.ops.aten.sym_size.int,
                ):
                    self.assertLess(nodes.index(node), nodes.index(mutated))
            for count in (3, 5):
                tensor = torch.empty_strided(
                    (3, count if symbolic_shape else 3),
                    (count, 1),
                    device=device,
                    dtype=dtype,
                )
                expected = (
                    (1, count) if mutation == "transpose_" else (3 * count, count, 1)
                )
                self.assertEqual(gm(tensor), expected)
                self.assertEqual(tensor.stride(), expected)

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    def test_preserve_symbolic_strides_producer_mutation(self, device, dtype, numerics):
        for mutation, args in STRIDE_MUTATIONS:
            mode = FakeTensorMode(shape_env=ShapeEnv())
            with mode:
                fake = torch.empty((3, 4), device=device, dtype=dtype)
            gm, _, producer, mutated = _mutation_stride_graph(
                mutation, args, producer=True
            )
            FakeTensorProp(gm, mode=mode).propagate(fake)
            self.assertTrue(producer.meta["unbacked_bindings"])
            _preserve_strides(gm, numerics)
            nodes = list(gm.graph.nodes)
            for node in nodes:
                if node.target == torch.ops.aten.sym_size.int:
                    self.assertLess(nodes.index(producer), nodes.index(node))
                    self.assertLess(nodes.index(node), nodes.index(mutated))
            for count in (3, 5, 9):
                tensor = torch.zeros((3, 4), device=device, dtype=dtype)
                tensor.view(-1)[:count] = 1
                expected = getattr(tensor.nonzero(), mutation)(*args).stride()
                self.assertEqual(gm(tensor), expected)

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    def test_preserve_symbolic_strides_known_term(self, device, dtype, numerics):
        # Independently known terms belong in the reconstructed remainder.
        terms = {
            "identity": (lambda graph, k: k, lambda k: k),
            "square": (_square, lambda k: k * k),
            "floor": (
                lambda graph, k: graph.call_function(operator.floordiv, (k, 2)),
                lambda k: k // 2,
            ),
        }
        for offset_term, evaluate in terms.values():
            shape_env = ShapeEnv()
            u, k = [shape_env.create_unbacked_symint() for _ in range(2)]
            torch._check(u >= 3)
            torch._check(k >= 3)
            mode = FakeTensorMode(shape_env=shape_env)
            with mode:
                fake = torch.empty(
                    (2 * (u + k + evaluate(k)) + 3,), device=device, dtype=dtype
                ).as_strided((3, 3), (u + k, 1))
            # These symbols were bound before entering this nested graph.
            shape_env.pending_fresh_unbacked_symbols.clear()
            gm, tensor, scalar, view = _as_strided_stride_graph(
                lambda graph, stride: stride, offset_term
            )
            FakeTensorProp(gm, mode=mode).propagate(fake, k)
            _preserve_strides(gm, numerics)
            nodes = list(gm.graph.nodes)
            for node in nodes:
                if node.target == torch.ops.aten.sym_stride.int:
                    self.assertLess(nodes.index(tensor), nodes.index(node))
                    self.assertLess(nodes.index(node), nodes.index(view))
                elif node.target in (
                    operator.add,
                    operator.mul,
                    operator.floordiv,
                    operator.pow,
                ):
                    self.assertLess(nodes.index(scalar), nodes.index(node))
            for unknown, known in ((16, 4), (7, 3), (9, 5)):
                tensor = torch.empty(256, device=device, dtype=dtype).as_strided(
                    (3, 3), (unknown + known, 1)
                )
                self.assertEqual(gm(tensor, known), unknown + known + evaluate(known))

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    def test_preserve_symbolic_strides_stride_query(self, device, dtype, numerics):
        for target, dim, keyword, result_type in (
            ("stride", None, False, tuple),
            ("stride", 0, False, int),
            ("stride", 0, True, int),
            (torch.ops.aten.sym_stride.default, None, False, list),
            (torch.ops.aten.sym_stride.default, None, True, list),
            (torch.ops.aten.sym_stride.int, 0, False, int),
            (torch.ops.aten.sym_stride.int, 0, True, int),
            (torch.ops.aten.sym_stride.int, -2, False, int),
            (torch.ops.aten.sym_stride.int, -1, False, int),
        ):
            shape_env = ShapeEnv()
            mode = FakeTensorMode(shape_env=shape_env)
            u = shape_env.create_unbacked_symint()
            torch._check(u >= 0)
            with mode:
                fake = torch.empty_strided((3, 3), (u, 1), device=device, dtype=dtype)
            graph = torch.fx.Graph()
            tensor = graph.placeholder("x")
            args = (tensor,) if dim is None or keyword else (tensor, dim)
            kwargs = {"dim": dim} if dim is not None and keyword else {}
            if isinstance(target, str):
                query = graph.call_method(target, args, kwargs)
            else:
                if keyword:
                    args = ()
                    kwargs["self"] = tensor
                query = graph.call_function(target, args, kwargs)
            graph.output(query)
            gm = torch.fx.GraphModule({}, graph)
            FakeTensorProp(gm, mode=mode).propagate(fake)
            _preserve_strides(gm, numerics)
            for count in (0, 1, 5):
                x = torch.empty_strided((3, 3), (count, 1), device=device, dtype=dtype)
                expected = (
                    list(x.stride())
                    if result_type is list
                    else x.stride()
                    if dim is None
                    else x.stride(dim)
                )
                actual = gm(x)
                self.assertIs(type(actual), result_type)
                self.assertEqual(actual, expected)

    @dtypes(torch.float32)
    def test_materialize_symints(self, device, dtype):
        csr = torch.tensor([[1.0, 0.0], [0.0, 2.0]]).to_sparse_csr()
        for tensor in (csr, csr.to("meta"), FakeTensorMode().from_tensor(csr)):
            shape_env = ShapeEnv()
            symbol = shape_env.create_unbacked_symint()
            graph = torch.fx.Graph()
            graph.placeholder("s").meta["val"] = symbol
            graph.placeholder("csr").meta["val"] = tensor
            graph.output(graph.materialize_symints((symbol + 1,)))
            graph.lint()
            self.assertEqual(torch.fx.GraphModule({}, graph)(7, csr), [8])

        combinations = [
            ("shared", (0, 1)),
            ("shared", (1, 0)),
            ("floor", (0, 1)),
            ("floor", (1, 0)),
        ]
        combinations += [
            (kind, order)
            for kind in ("overcomplete", "scaled", "symbolic")
            for order in itertools.permutations(range(3))
        ]
        for kind, order in combinations:
            shape_env = ShapeEnv()
            mode = FakeTensorMode(shape_env=shape_env)
            u, v, w, scale, weight = [
                shape_env.create_unbacked_symint() for _ in range(5)
            ]
            for symbol in (u, v, w):
                torch._check(symbol >= 3)
            torch._check(u > v)
            torch._check(scale >= 0)
            torch._check(weight >= 0)
            if kind in ("shared", "floor"):
                producers = (u + v if kind == "shared" else u // 2 + v, u + w)
            elif kind == "symbolic":
                producers = (
                    scale * u + v,
                    u + scale * v,
                    (scale + 2) * u + (scale + 3) * v,
                )
            else:
                producers = (u + v, u - v, u + 2 * v)
                if kind == "scaled":
                    producers = tuple(scale * producer for producer in producers)
            producers = tuple(producers[i] for i in order)
            values = (
                sum(producers),
                producers[0] - producers[1],
                scale * producers[0] + weight * sum(producers[1:]),
            )
            with mode:
                fake = torch.empty_strided(
                    (3,) * len(producers), producers, device=device, dtype=dtype
                )
            graph = torch.fx.Graph()
            graph.placeholder("x").meta["val"] = fake
            graph.placeholder("scale").meta["val"] = scale
            graph.placeholder("weight").meta["val"] = weight
            graph.output(tuple(graph.materialize_symints(values)))
            graph.lint()
            gm = torch.fx.GraphModule({}, graph)
            self.assertTrue(
                all(
                    node.meta.get("val") is not None
                    for node in graph.nodes
                    if node.op == "call_function"
                )
            )
            for concrete in ((7, 3, 4, 2, 3), (8, 4, 5, 3, 2), (9, 5, 6, 0, 1)):
                substitutions = {
                    symbol.node.expr: value
                    for symbol, value in zip(
                        (u, v, w, scale, weight), concrete, strict=True
                    )
                }
                strides = tuple(
                    int(producer.node.expr.subs(substitutions))
                    for producer in producers
                )
                x = torch.empty_strided(
                    (3,) * len(producers), strides, device=device, dtype=dtype
                )
                expected = tuple(
                    int(value.node.expr.subs(substitutions)) for value in values
                )
                self.assertEqual(gm(x, concrete[3], concrete[4]), expected)

    @dtypes(torch.float32)
    @parametrize("numerics", STRICT_MODES)
    @parametrize("source,view", COND_STRIDE_SCENARIOS)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_cond_branch_view_strides(self, device, dtype, numerics, source, view):
        # Branch inputs can expose whole stride expressions without exposing the
        # individual symbols needed by their view strides.
        def fn(mask1, mask2, mask3, predicate):
            u = torch.nonzero(mask1).shape[0]
            torch._check(u >= 3)
            stride1 = 1
            if source in (
                "sum",
                "two_sources",
                "mixed_sign",
                "shared_leading",
                "floor_composite",
            ):
                v = torch.nonzero(mask2).shape[0]
                torch._check(v >= 3)
                stride0 = u + v
                if source != "sum":
                    w = torch.nonzero(mask3).shape[0]
                    torch._check(w >= 3)
                    if source == "mixed_sign":
                        torch._check(u > v)
                        torch._check(v > w)
                        stride0, stride1 = u - v, v - w
                    elif source in ("shared_leading", "floor_composite"):
                        stride1 = u + w
                        if source == "floor_composite":
                            stride0 = u // 2 + v
                    else:
                        stride1 = w + v
            elif source == "negative":
                stride0 = u - 1
            elif source == "scaled_positive":
                stride0 = 2 * u + 1
            elif source == "scaled_negative":
                stride0 = 3 * u - 2
            elif source == "nonlinear":
                stride0 = u * u + 1
            else:
                stride0 = u + (source == "positive")
            x = torch.empty_strided(
                (3, 3), (stride0, stride1), device=device, dtype=dtype
            )
            x.fill_(0.5)

            def view_stride(t):
                if view == "transpose":
                    return t.t().stride(1)
                if view == "slice":
                    return t[::2].stride(0)
                if view == "diagonal":
                    return t.diagonal().stride(0)
                if view == "select":
                    return t.select(1, 0).stride(0)
                if view == "unfold":
                    return t.unfold(0, 1, 2).stride(0)
                if view == "reshape":
                    return t[::2, 0].reshape(2, 1).stride(0)
                return t.stride(0)

            def true_branch(t):
                return torch.ones((view_stride(t),), device=device, dtype=dtype)

            def false_branch(t):
                return torch.ones((view_stride(t),), device=device, dtype=dtype) + 1

            return torch.cond(predicate, true_branch, false_branch, (x,))

        calls = []
        for count in (3, 4, 5):
            counts = (
                (count + 4, count + 2, count)
                if source == "mixed_sign"
                else (count, 8 - count, count)
            )
            if source in ("shared_leading", "floor_composite"):
                counts = (count, 8 - count, (5, 3, 4)[count - 3])
            masks = tuple(torch.arange(10, device=device) < n for n in counts)
            for predicate in (False, True):
                calls.append((*masks, torch.tensor(predicate, device=device)))
        self.check_strict(
            fn,
            *calls,
            numerics=numerics,
            options={"triton.cudagraphs": False},
            dynamic=True,
            frames=1,
        )

    @dtypes(*FLOAT_DTYPES)
    @parametrize("numerics", STRICT_MODES)
    def test_mvlgamma_unbacked_size(self, device, dtype, numerics):
        def fn(x):
            return torch.mvlgamma(x[x > 10], 3)

        x = torch.linspace(-30, 30, 257, device=device, dtype=dtype).requires_grad_()
        expected = fn(x)
        grad = torch.ones_like(expected)
        expected_grad = torch.autograd.grad(expected, x, grad)[0]
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            result, codes = run_and_get_code(
                torch.compile(fn, fullgraph=True, options={"numerics": numerics}), x
            )
            self.assertIn("@triton.jit", "\n".join(codes))
            actual_grad = torch.autograd.grad(result, x, grad)[0]
        compare = assert_strict_equal if numerics == "strict" else self.assertEqual
        compare((result, actual_grad), (expected, expected_grad))

    @skipIfNoCuteDSL
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("numerics", STRICT_MODES)
    @parametrize("p", (1, 3, 5, 9, 15, 16))
    @parametrize("layout", ("contiguous", "transposed", "strided"))
    def test_mvlgamma_sum_order(self, device, dtype, numerics, p, layout):
        from torch._native.registry import (
            deregister_op_overrides,
            reenable_op_overrides,
        )

        if torch.ops.aten.sum.dim_IntList not in native_decomp_table(
            overrides_only=True
        ):
            self.skipTest("requires active native inner-tree sum registration")
        if layout == "transposed":
            x = torch.linspace(10, 30, 257 * 3, device=device, dtype=dtype)
            x = x.reshape(3, 257).t()
        elif layout == "strided":
            x = torch.linspace(10, 30, 257 * 2, device=device, dtype=dtype)[::2]
        else:
            x = torch.linspace(10, 30, 257, device=device, dtype=dtype)
        x.requires_grad_()
        grad = torch.linspace(-1.3, 1.7, x.numel(), device=device, dtype=dtype)
        grad = grad.reshape(x.shape)

        def fn(x):
            return torch.mvlgamma(x, p)

        with config.patch(force_disable_caches=False, fx_graph_cache=True):
            for index, inner_tree in enumerate((True, False, True)):
                if not inner_tree:
                    deregister_op_overrides(disable_op_symbols="sum.dim_IntList")
                try:
                    expected = fn(x)
                    expected_grad = torch.autograd.grad(expected, x, grad)[0]
                    hits = counters["aot_autograd"]["autograd_cache_hit"]
                    misses = counters["aot_autograd"]["autograd_cache_miss"]
                    compiled = torch.compile(
                        fn, fullgraph=True, options={"numerics": numerics}
                    )
                    result, codes = run_and_get_code(compiled, x)
                    grads, backward_codes = run_and_get_code(
                        torch.autograd.grad, result, x, grad
                    )
                    if index == 0:
                        self.assertIn("@triton.jit", "\n".join(codes))
                        self.assertIn("@triton.jit", "\n".join(backward_codes))
                    assert_strict_equal((result, grads[0]), (expected, expected_grad))
                    if index < 2:
                        self.assertGreater(
                            counters["aot_autograd"]["autograd_cache_miss"], misses
                        )
                    else:
                        self.assertGreater(
                            counters["aot_autograd"]["autograd_cache_hit"], hits
                        )
                finally:
                    if not inner_tree:
                        reenable_op_overrides(enable_op_symbols="sum.dim_IntList")
                    torch._dynamo.reset()

    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    def test_softshrink_backward_overflow(self, device, dtype):
        x = torch.ones(4, device=device, dtype=dtype)
        lambd = torch.finfo(dtype).max * 2

        def fn(x):
            return torch.ops.aten.softshrink_backward.default(x, x, lambd)

        with self.assertRaisesRegex(RuntimeError, "overflow"):
            fn(x)
        compiled = torch.compile(
            fn, fullgraph=True, options={"numerics": "strict_pointwise"}
        )
        with self.assertRaisesRegex(RuntimeError, "overflow"):
            compiled(x)

    @dtypes(*FLOAT_DTYPES)
    @parametrize("op_name", ("addcmul", "addcdiv"))
    @parametrize("numerics", STRICT_MODES)
    @torch._dynamo.config.patch(specialize_float=False, capture_scalar_outputs=True)
    def test_addc_options_gradients(self, device, dtype, op_name, numerics):
        op = getattr(torch, op_name)

        def fn(a, b, c, value):
            if isinstance(value, torch.Tensor):
                value = value.item()
            return op(a, b, c, value=value)

        inputs = [
            torch.randn(512, device=device, dtype=dtype, requires_grad=True)
            for _ in range(3)
        ]
        grad = torch.randn_like(inputs[0])
        # Each check_strict call compiles afresh, as each run_and_get_code call did.
        for value in (0.7, 0.6, -0.7, 1.0):
            self.check_strict(
                fn,
                (*inputs, value),
                numerics=numerics,
                grad_outputs=lambda out: grad,
                code=("@triton.jit",) if value == 0.7 else (),
            )

        if dtype == torch.float64:
            values = specials(dtype, device)
            triples = torch.cartesian_prod(values, values, values).t().contiguous()
            # Put every triple in both full 1024-element CUDA blocks and the tail.
            aligned = tuple(torch.cat((t.repeat(3)[:2048], t)) for t in triples)
            misaligned = tuple(
                torch.empty(t.numel() + 1, device=device, dtype=dtype)[1:]
                for t in aligned
            )
            for out, inp in zip(misaligned, aligned, strict=True):
                out.copy_(inp)
            layouts = (
                aligned,
                tuple(t.reshape(3, -1).t() for t in aligned),
                misaligned,
                tuple(torch.stack((t, t), dim=1)[:, 0] for t in aligned),
            )
            scalars = torch.cat(
                (
                    torch.tensor(
                        [1.0, 0.0, 0.25, float("inf"), -float("inf")], dtype=dtype
                    ),
                    values[-4:].cpu(),
                )
            )
            for inputs in layouts:
                for sample, scalar in enumerate(scalars):
                    self.check_strict(
                        fn,
                        (*inputs, scalar),
                        numerics=numerics,
                        code=("@triton.jit",) if sample == 0 else (),
                    )

    @dtypes(*FLOAT_DTYPES)
    def test_gaussian_nll_variance_validation(self, device, dtype):
        x = torch.tensor([0.125, 0.25, 0.5], dtype=dtype, device=device)
        target = torch.full_like(x, 0.25)
        var = torch.tensor(
            [-0.0, torch.finfo(dtype).tiny / 2, 1.0],
            dtype=dtype,
            device=device,
            requires_grad=True,
        )

        def fn(x, target, var):
            return torch.nn.functional.gaussian_nll_loss(
                x, target, var, full=True, eps=0.125, reduction="none"
            )

        def unused_loss(x, target, var):
            fn(x, target, var)
            return x

        original_var = var.detach().clone()
        expected = fn(x, target, var)
        expected_grad = torch.autograd.grad(expected, var, torch.ones_like(expected))[0]
        bad_var = torch.full_like(var, -1, requires_grad=True)
        for partition in (False, True):
            options = {
                "numerics": "strict_pointwise",
                "triton.cudagraphs": True,
                "graph_partition": partition,
            }
            compiled = torch.compile(fn, fullgraph=True, options=options)
            actual, code = run_and_get_code(compiled, x, target, var)
            actual_grad = torch.autograd.grad(actual, var, torch.ones_like(actual))[0]
            assert_strict_equal(
                (actual, actual_grad, var.detach()),
                (expected, expected_grad, original_var),
            )
            with self.assertRaisesRegex(ValueError, "var has negative entry/entries"):
                compiled(x, target, bad_var)
            self.assertIn("@triton.jit", "\n".join(code))

            compiled_unused = torch.compile(
                unused_loss, fullgraph=True, options=options
            )
            assert_strict_equal(compiled_unused(x, target, var), x)
            with self.assertRaisesRegex(ValueError, "var has negative entry/entries"):
                compiled_unused(x, target, bad_var)

        def summed_loss(var):
            return fn(x, target, var).sum()

        grad = torch.func.grad(summed_loss)
        expected_func_grad = grad(var)
        compositions = (
            torch.compile(grad, backend="eager", fullgraph=True),
            torch.func.grad(
                torch.compile(summed_loss, backend="eager", fullgraph=True)
            ),
        )
        for compiled_grad in compositions:
            assert_strict_equal(compiled_grad(var), expected_func_grad)
            with self.assertRaisesRegex(ValueError, "var has negative entry/entries"):
                compiled_grad(bad_var)

    @dtypes(*HALF_DTYPES)
    @parametrize("numerics", STRICT_MODES)
    def test_cuda_scalar_opmath(self, device, dtype, numerics):
        x = _scalar_opmath_inputs(dtype, device)
        for upcast in (False, True):
            self.check_strict(
                _scalar_opmath,
                (x,),
                numerics=numerics,
                upcast=upcast,
                code=("@triton.jit",),
            )

    @dtypes(torch.float32)
    @parametrize("numerics", ("default", "strict_pointwise", "strict"))
    def test_dead_local_mutation(self, device, dtype, numerics):
        from torch._inductor.compile_fx import compile_fx_inner
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x):
            y = x @ x
            y.add_(1)
            return (x * 2,)

        x = torch.randn(8, 8, device=device, dtype=dtype)
        gm = make_fx(fn)(x)
        with config.patch(numerics=numerics):
            compiled, codes = run_and_get_code(compile_fx_inner, gm, [x])
        assert_strict_equal(compiled([x]), fn(x))
        self.assertNotIn("extern_kernels.mm(", "\n".join(codes))

    @dtypes(torch.float64)
    @parametrize("numerics", STRICT_MODES)
    @parametrize(
        "hop", ("cond", "nested_cond", "invoke", "while_loop", "aliased_clone")
    )
    @parametrize("partition", (False, True))
    def test_subgraph_input_alignment(self, device, dtype, numerics, hop, partition):
        values = specials(dtype, device)
        skips_before = counters["inductor"]["cudagraph_skips"]

        @torch.compiler.nested_compile_region
        def region(a, b):
            return a * b

        def run_loop(a, b):
            _, result, _ = torch.while_loop(
                lambda i, a, b: i < 1,
                lambda i, a, b: (i + 1, a * b, b + 0),
                (torch.zeros((), device=a.device, dtype=torch.int64), a, b),
            )
            return result

        def fn(p, a, b):
            if hop == "invoke":
                return region(a, b), region(b, a)
            if hop == "aliased_clone":
                computed = a + 0
                return (
                    run_loop(a.clone()[:1025], a.clone()[1025:]),
                    run_loop(computed.clone()[:1025], computed.clone()[1025:]),
                )
            if hop == "while_loop":
                return run_loop(a, b)
            if hop == "nested_cond":

                def true_fn(a, b):
                    return torch.cond(
                        p, lambda a, b: a * b, lambda a, b: a * b + 2, (a, b)
                    )
            else:

                def true_fn(a, b):
                    return a * b

            return torch.cond(p, true_fn, lambda a, b: a * b + 1, (a, b))

        p = torch.tensor(True, device=device)
        calls = []
        for offset in (0, 1, 0):
            a = values[4:5].repeat(1025 + offset)[offset:]
            b = values[1:2].repeat(1025)
            calls.append((p, torch.cat((a, b)) if hop == "aliased_clone" else a, b))
        self.check_strict(
            fn,
            *calls,
            numerics=numerics,
            options={"triton.cudagraphs": True, "graph_partition": partition},
            frames=1,
        )
        if hop in ("while_loop", "aliased_clone") and not partition:
            self.assertGreater(counters["inductor"]["cudagraph_skips"], skips_before)

    @dtypes(torch.float64)
    @parametrize("numerics", STRICT_MODES)
    def test_mul_fresh_and_mutated(self, device, dtype, numerics):
        def fn(a, b, c):
            fresh = a + 0
            a.add_(0)
            result = a * b
            a.add_(1)
            return fresh * b, result, c.sin()

        bases = []

        def inputs(offset):
            def make():
                bases.append(torch.ones(1025 + offset, device=device, dtype=dtype))
                b = torch.full((1025,), -1.0, device=device, dtype=dtype)
                c = torch.tensor(
                    [0.25, -0.5, 0.75], device=device, dtype=dtype, requires_grad=True
                )
                return bases[-1][offset:], b, c

            return make

        self.check_strict(
            fn,
            *map(inputs, (0, 1, 0, 1)),
            numerics=numerics,
            options={"triton.cudagraphs": False},
            grad_outputs=torch.ones_like,
            frames=1,
        )
        # Factories run eager first, so bases alternate eager, compiled.
        for eager_base, base in zip(bases[::2], bases[1::2], strict=True):
            assert_strict_equal(base, eager_base)

    @dtypes(torch.float64)
    @parametrize("option", ("strict_pointwise", "numerics"))
    @parametrize("mutation_first", (False, True))
    def test_mul_mutation_fx_graph_cache(self, device, dtype, option, mutation_first):
        def copied_fresh(a, b):
            result = a + 0
            a.copy_(result)
            return result * b

        def mutate(a, b):
            a.add_(0)
            return a * b

        def local(a, b):
            z = a + 0
            z.add_(0)
            return z * b, a

        def caller(a, b):
            z = a + 0
            a.add_(0)
            return a * b, z

        functions = (mutate, copied_fresh) if mutation_first else (copied_fresh, mutate)
        options = {
            option: True if option == "strict_pointwise" else "strict_pointwise",
            "triton.cudagraphs": False,
        }
        with config.patch(
            force_disable_caches=False, fx_graph_cache=True, fx_graph_remote_cache=False
        ):
            for index, fn in enumerate((*functions, functions[0])):
                torch._dynamo.reset()
                a, eager_a = (
                    torch.arange(1026, device=device, dtype=dtype)[1:] for _ in range(2)
                )
                b = torch.full((1025,), -1.5, device=device, dtype=dtype)
                expected = fn(eager_a, b)
                hits = counters["inductor"]["fxgraph_cache_hit"]
                misses = counters["inductor"]["fxgraph_cache_miss"]
                actual = torch.compile(fn, fullgraph=True, options=options)(a, b)
                assert_strict_equal((actual, a), (expected, eager_a))
                miss, hit = index < 2, index == 2
                # Pattern-matcher lazy init rebinds counters["inductor"]; re-read it.
                fx_counters = counters["inductor"]
                self.assertEqual(fx_counters["fxgraph_cache_miss"], misses + miss)
                self.assertEqual(fx_counters["fxgraph_cache_hit"], hits + hit)
            for fn in (caller, local) if mutation_first else (local, caller):
                torch._dynamo.reset()
                a = torch.arange(1, 1026, device=device, dtype=dtype)
                b = torch.full_like(a, 2).requires_grad_()
                eager_a, eager_b = a.clone(), b.detach().clone().requires_grad_()
                expected = fn(eager_a, eager_b)
                misses = counters["inductor"]["fxgraph_cache_miss"]
                actual = torch.compile(fn, fullgraph=True, options=options)(a, b)
                grad = torch.full_like(a, 3)
                expected_grad = torch.autograd.grad(expected[0], eager_b, grad)
                assert_strict_equal(
                    (actual, torch.autograd.grad(actual[0], b, grad), a),
                    (expected, expected_grad, eager_a),
                )
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], misses + 2)

    @dtypes(torch.float64)
    @parametrize("numerics", STRICT_MODES)
    @parametrize("producer", ("clone", "mutate_clone", "slice"))
    def test_mul_clone_mutation_backward(self, device, dtype, numerics, producer):
        values = torch.tensor([1.0, 2.0, 3.0], dtype=dtype, device=device)
        grad_output = values[2:3].repeat(1025)

        def fn(a, b):
            if producer == "slice":
                return a[1:].mul_(b[1:])
            if producer == "mutate_clone":
                a.add_(0)
            return a.clone().mul_(b)

        def operands(offset):
            length = 1026 if producer == "slice" else 1025
            return (
                values[0:1].repeat(length + offset)[offset:],
                values[1:2].repeat(length).requires_grad_(),
            )

        counter = CompileCounterWithBackend("inductor")
        with config.patch({"numerics": numerics, "triton.cudagraphs": False}):
            compiled = torch.compile(fn, fullgraph=True, backend=counter)
            for iteration, offset in enumerate((0, 1, 0, 1)):
                eager_args, args = operands(offset), operands(offset)
                storage = args[0].untyped_storage()
                eager = fn(*eager_args)
                expected_grad = torch.autograd.grad(eager, eager_args[1], grad_output)

                def run(args=args):
                    actual = compiled(*args)
                    before_backward = (actual.detach().clone(), args[0].clone())
                    grads = torch.autograd.grad(actual, args[1], grad_output)
                    return actual, before_backward, grads

                if iteration == 0:
                    # Forward and backward each generate one Triton wrapper.
                    (actual, before_backward, grads), codes = run_and_get_code(run)
                    self.assertEqual(len(codes), 2)
                    self.assertTrue(all("@triton.jit" in c for c in codes))
                else:
                    actual, before_backward, grads = run()
                assert_strict_equal(before_backward, (eager, eager_args[0]))
                self.assertEqual(args[0].untyped_storage(), storage)
                self.assertEqual(
                    actual.untyped_storage() == storage, producer == "slice"
                )
                assert_strict_equal(grads, expected_grad)
                self.assertEqual(
                    args[0].view(torch.int64), before_backward[1].view(torch.int64)
                )
        self.assertEqual(counter.frame_count, 1)

    @dtypes(torch.float64)
    @parametrize("numerics", STRICT_MODES)
    @parametrize("unbacked", (False, True))
    @parametrize("layout", ((2048, 1), (4096, 2), (4097, 1)))
    @parametrize("view", ("select", "slice"))
    def test_mul_unbacked_mutation(
        self, device, dtype, numerics, unbacked, layout, view
    ):
        def fn(x, idx, y, index):
            x.add_(1)
            i = idx.item() if unbacked else index
            selected = x[i] if view == "select" else x[i:]
            selected.add_(2)
            return (selected if view == "select" else x) * y

        def factory(index, offset):
            def inputs():
                size = 2 * layout[0] + 2047 * layout[1] + 1 + offset
                x = torch.arange(size, dtype=dtype, device=device)
                x = x.as_strided((3, 2048), layout, offset)
                x, y = _nan_every_4th(x, requires_grad=False)
                return x, torch.tensor(index), y, index

            return inputs

        indices = (-1, 1) if view == "select" else (-1, 1, -4, 3)
        self.check_strict(
            fn,
            *[factory(index, offset) for index in indices for offset in (1, 0)],
            numerics=numerics,
            dynamo={"capture_scalar_outputs": True},
        )

    @ops(
        [op for op in op_db if op.name in ("abs", "neg", "angle", "frexp", "signbit")],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("numerics", STRICT_MODES)
    @parametrize("upcast", (False, True))
    @parametrize("shared", (False, True))
    def test_unary_bit_patterns(self, device, dtype, op, numerics, upcast, shared):
        if dtype == torch.float64:
            finfo = torch.finfo(dtype)
            edges = [finfo.tiny * finfo.eps, finfo.tiny, finfo.max]
            edges = torch.tensor(edges, dtype=dtype, device=device)
            x = torch.cat((specials(dtype, device), edges, -edges))
        elif dtype == torch.float32:
            x = torch.cat((specials(dtype, device), bit_patterns(dtype, device)))
        else:
            x = bit_patterns(dtype, device)
        x, _ = clear_sign_bit_operands(op.name, x, ())

        def fn(x):
            result = op.op(x)
            outputs = result if op.name == "frexp" else (result,)
            return (*outputs, outputs[0].double(), x + 1) if shared else outputs

        self.check_strict(
            fn, (x,), numerics=numerics, upcast=upcast, code=("@triton.jit",)
        )

    @ops(
        [
            op
            for op in op_db
            if op.name
            in ("abs", "neg", "angle", "nn.functional.hardtanh", "special.log_ndtr")
        ],
        allowed_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8),
    )
    @parametrize("numerics", STRICT_MODES)
    def test_unary_integer(self, device, dtype, op, numerics):
        limits = torch.iinfo(dtype)
        x = torch.tensor([limits.min, 0, 1, limits.max], dtype=dtype, device=device)
        if op.name == "nn.functional.hardtanh":
            if dtype in (torch.uint8, torch.int8):
                x = torch.arange(limits.min, limits.max + 1, device=device).to(dtype)
            int64 = torch.iinfo(torch.int64)
            wide = (max(limits.min - 1, int64.min), min(limits.max + 1, int64.max))

            def fn(x):
                return op.op(x), op.op(x, -0.7, 0.7), op.op(x, *wide)
        else:
            fn = op.op
            if op.name == "special.log_ndtr":
                x = edge_values(dtype).to(device)
        self.check_strict(fn, (x,), numerics=numerics)
        if op.name == "special.log_ndtr":
            with set_default_dtype(torch.float64):
                self.check_strict(fn, (x,), numerics=numerics)

    @ops(
        [
            op
            for op in foreach_binary_op_db
            if op.name in ("_foreach_minimum", "_foreach_maximum")
        ],
        allowed_dtypes=HALF_DTYPES,
    )
    def test_foreach_min_max(self, device, dtype, op):
        x = specials(dtype, device)
        self.check_strict(
            lambda x, y: op.op([x], [y])[0],
            (x.repeat_interleave(x.numel()), x.repeat(x.numel())),
            numerics="strict_pointwise",
            fallbacks=(),
        )

    @ops(
        [op for op in op_db if op.name in ("minimum", "maximum", "fmin", "fmax")],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("numerics", STRICT_MODES)
    @parametrize("upcast", (False, True))
    def test_min_max_specials(self, device, dtype, op, numerics, upcast):
        x = specials(dtype, device)
        self.check_strict(
            op.op,
            (x[:, None], x[None, :]),
            numerics=numerics,
            upcast=upcast,
            code=("@triton.jit",),
        )

    @ops(
        [op for op in op_db if op.name in ("minimum", "maximum", "fmin", "fmax")],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("upcast", (False, True))
    @parametrize("mixed", (False, True))
    @parametrize("scalar_input", (False, True))
    def test_min_max_cpu_scalar(self, device, dtype, op, upcast, mixed, scalar_input):
        mixed_dtypes = {
            torch.float16: torch.float32,
            torch.bfloat16: torch.float32,
            torch.float32: torch.float16,
            torch.float64: torch.float32,
        }
        x = specials(dtype, device)
        if scalar_input:
            x = x[1]
        bounds = specials(mixed_dtypes[dtype] if mixed else dtype, "cpu")
        self.check_strict(
            lambda x, bound: (op.op(x, bound), op.op(bound, x)),
            *[(x, bound) for bound in (bounds[0], *bounds)],
            numerics="strict_pointwise",
            upcast=upcast,
            fallbacks=(),
            frames=1,
        )

    @ops(
        [op for op in op_db if op.name in ("fmin", "fmax")],
        allowed_dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    @parametrize("upcast", (False, True))
    @parametrize("scalar_input", (False, True))
    def test_min_max_mixed_dtype(self, device, dtype, op, upcast, scalar_input):
        midpoint = 1 + torch.finfo(dtype).eps / 2
        above = torch.tensor(midpoint, dtype=torch.float64, device=device).nextafter(
            torch.tensor(2.0, dtype=torch.float64, device=device)
        )
        b = torch.cat((specials(torch.float64, device), above[None]))
        self.check_strict(
            lambda a, b: (op.op(a, b), op.op(b, a)),
            (specials(dtype, device)[:, None], b[-1] if scalar_input else b[None, :]),
            numerics="strict_pointwise",
            upcast=upcast,
            fallbacks=(),
        )

    @ops(
        [op for op in op_db if op.name in ("minimum", "maximum", "fmin", "fmax")],
        allowed_dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    @parametrize("compute_dtype", (torch.float32, torch.float64))
    @parametrize("upcast", (False, True))
    @parametrize("shared", (False, True))
    def test_min_max_casts(self, device, dtype, op, compute_dtype, upcast, shared):
        x = specials(dtype, device)

        def fn(a, b):
            aa, bb = a.to(compute_dtype), b.to(compute_dtype)
            high = op.op(aa, bb)
            result = high.to(dtype)
            if shared:
                return result, op.op(a, b), high, aa, bb, aa + 1
            return (result,)

        if shared:
            a, b = x.repeat_interleave(x.numel()), x.repeat(x.numel())
        else:
            a, b = x[:, None], x[None, :]
        self.check_strict(
            fn, (a, b), numerics="strict_pointwise", upcast=upcast, fallbacks=()
        )
        if shared:
            self.assertEqual(metrics.generated_kernel_count, 1)

    @ops(
        [op for op in op_db if op.name in ("byte", "char", "short")],
        allowed_dtypes=(*FLOAT_DTYPES, torch.int64),
    )
    @parametrize("numerics", STRICT_MODES)
    @parametrize("upcast", (False, True))
    def test_narrow_integer_cast(self, device, dtype, op, numerics, upcast):
        if dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = bit_patterns(dtype, device)
        else:
            values: list[int | float] = [
                sign * 2**power + delta
                for power in (7, 8, 15, 16, 31, 32)
                for sign in (-1, 1)
                for delta in (-1, 0, 1)
            ]
            values += [torch.iinfo(torch.int64).min, torch.iinfo(torch.int64).max]
            if dtype == torch.float64:
                limit = torch.finfo(dtype).max
                values += [
                    sign * value
                    for value in (0.5, 257.999999999, 2.0**63, 2.0**64, limit)
                    for sign in (-1, 1)
                ]
                values += [float("nan"), float("inf"), -float("inf")]
            x = torch.tensor(values, device=device, dtype=dtype)
        intermediate = "int64" if op.name == "byte" else "int32"
        target = {"byte": "uint8", "char": "int8", "short": "int16"}[op.name]
        marker = (f".to(tl.{intermediate}).to(tl.{target})",)
        self.check_strict(
            op.op,
            (x,),
            numerics=numerics,
            upcast=upcast,
            **({"code": marker} if dtype.is_floating_point else {"not_code": marker}),
        )

    @ops(
        [op for op in op_db if op.name == "sigmoid"],
        allowed_dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    @parametrize("numerics", STRICT_MODES)
    @parametrize("upcast", (False, True))
    def test_sigmoid(self, device, dtype, op, numerics, upcast):
        self.check_strict(
            op.op,
            (bit_patterns(dtype, device),),
            numerics=numerics,
            upcast=upcast,
            code=("libdevice.exp", "libdevice.rcp_rn"),
            not_code=("tl.sigmoid",),
        )

    @ops(
        [
            op
            for op in op_db
            if op.name
            in (
                "nn.functional.gelu",
                "nn.functional.glu",
                "nn.functional.hardswish",
                "nn.functional.mish",
                "nn.functional.silu",
                "nn.functional.softplus",
                "nn.functional.tanhshrink",
                "sigmoid",
                "tanh",
            )
            and not op.variant_test_name
        ],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("numerics", STRICT_MODES)
    @parametrize("upcast", (False, True))
    def test_activation_backward(self, device, dtype, op, numerics, upcast):
        bounds = (-3.0, -0.5, -0.0, 0.0, 0.2, 0.5, 3.0, 20.0, 104.0)
        x = torch.cat(
            (
                neighbors(bounds, dtype).to(device),
                torch.linspace(-20, 20, 257, device=device, dtype=dtype),
            )
        ).requires_grad_()
        grad = torch.linspace(-1.3, 1.7, x.numel(), device=device, dtype=dtype)
        grad[:2] = torch.tensor([0.0, -0.0], device=device, dtype=dtype)
        if op.name == "nn.functional.glu":
            grad = grad[: x.numel() // 2]
        kwargs = {}
        if op.name == "nn.functional.gelu":
            kwargs = {"approximate": "tanh"}
        elif op.name == "nn.functional.softplus":
            kwargs = {"beta": 3, "threshold": 0.2}

        def fn(x):
            if op.name == "nn.functional.softplus":
                return op.op(x, **kwargs), op.op(x, beta=-1).detach()
            return op.op(x, **kwargs)

        self.check_strict(
            fn,
            (x,),
            numerics=numerics,
            upcast=upcast,
            grad_outputs=lambda _: grad,
            graph_code=("@triton.jit",),
        )
        if dtype == torch.float64 and op.name == "nn.functional.gelu":
            values = specials(dtype, device)
            x = values.repeat((1536 + values.numel() - 1) // values.numel())[:1536]
            self.check_strict(
                op.op, (x.reshape(2, 768).t(),), numerics=numerics, upcast=upcast
            )

    def test_round_decimals_integer(self, device):
        x = torch.arange(-5, 5, device=device, dtype=torch.int32)

        def fn(t):
            return torch.round(t, decimals=1)

        for call in (fn, torch.compile(fn, options={"numerics": "strict"})):
            with self.assertRaisesRegex(Exception, "not implemented for 'Int'"):
                call(x)

    @ops(
        [
            op
            for op in op_db
            if op.name
            in (
                "clamp",
                "heaviside",
                "nn.functional.relu",
                "nn.functional.relu6",
                "nn.functional.hardtanh",
                "nn.functional.threshold",
            )
        ],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("numerics", STRICT_MODES)
    @parametrize("upcast", (False, True))
    def test_clamp_shared_predicate(self, device, dtype, op, numerics, upcast):
        if dtype == torch.float64:
            bits = torch.tensor(
                [
                    0,
                    1,
                    0x0010000000000000,
                    0x3FF0000000000000,
                    0x7FEFFFFFFFFFFFFF,
                    0x7FF0000000000000,
                    0x7FF0000000000001,
                ],
                dtype=torch.int64,
                device=device,
            )
            x = torch.cat((bits, bits | torch.iinfo(torch.int64).min)).view(dtype)
        else:
            x = bit_patterns(dtype, device)
        threshold = op.name == "nn.functional.threshold"
        points = (-1.0, 0.0, 1.0, 6.0, *((0.7,) if threshold else ()))
        x = torch.cat((x, neighbors(points, dtype).to(device)))
        x.requires_grad_(op.supports_autograd)
        lower = -1 if op.name in ("clamp", "nn.functional.hardtanh") else 0

        def fn(x):
            if op.name == "heaviside":
                return op.op(x, x.flip(0)), x == 0
            if threshold:
                return op.op(x, 0.7, -0.0), x <= 0.7
            result = op.op(x, -1, 1) if op.name == "clamp" else op.op(x)
            return result, x < lower

        self.check_strict(
            fn,
            (x,),
            numerics=numerics,
            upcast=upcast,
            grad_outputs=torch.ones_like if op.supports_autograd else None,
            # Strict relu selects with the predicate; the backward always has a where.
            graph_code=("tl.where",) if op.name == "nn.functional.relu" else (),
        )
        if op.name == "heaviside":
            self.check_strict(
                op.op, (torch.zeros_like(x), x), numerics=numerics, upcast=upcast
            )
        if threshold:

            def nan_fill(x):
                return op.op(x, 0.7, float("nan")), op.op(x, float("nan"), -0.0)

            self.check_strict(nan_fill, (x,), numerics=numerics, upcast=upcast)

    @ops(
        [
            op
            for op in op_db
            if op.name in ("clamp", "nn.functional.hardtanh", "nn.functional.relu6")
        ],
        allowed_dtypes=HALF_DTYPES,
    )
    def test_clamp_materialized_opmath(self, device, dtype, op):
        def fn(x):
            return op.op(x, -1, 1) if op.name == "clamp" else op.op(x)

        self.check_strict(
            fn,
            (exhaustive_16bit(dtype, device),),
            numerics="strict_pointwise",
            options={"max_fusion_size": 1, "realize_opcount_threshold": 0},
        )

    @torch._dynamo.config.patch(capture_scalar_outputs=True, specialize_float=False)
    @config.patch(
        numerics="strict_pointwise",
        force_disable_caches=False,
    )
    @dtypes(*FLOAT_DTYPES)
    @parametrize("op", ("clamp_min", "clamp_max"))
    @parametrize("bound_source", ("python", "cpu", "cuda"))
    def test_clamp_single_nan_bound(self, device, dtype, op, bound_source):
        def fn(x, bound):
            return getattr(torch, op)(
                x, bound if bound_source == "python" else bound.item()
            )

        values = [-1.0, -0.0, 0.0, 1.0, math.nan]
        x = torch.tensor(values, device=device, dtype=dtype)
        bounds = torch.tensor(
            [0.7, -0.7, float("nan")],
            dtype=torch.float64,
            device=device if bound_source == "cuda" else "cpu",
        )
        compiled = torch.compile(fn, fullgraph=True)
        for bound in bounds:
            if bound_source == "python":
                bound = bound.item()
            assert_strict_equal(compiled(x, bound), fn(x, bound))

        # Environment variables can force the FX graph and autograd caches off.
        caches = config.fx_graph_cache and should_use_local_autograd_cache()
        if bound_source == "python" and caches:
            hits = counters["aot_autograd"]["autograd_cache_hit"]
            torch._dynamo.reset()
            assert_strict_equal(compiled(x, math.nan), fn(x, math.nan))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], hits + 1)

    @ops(
        [op for op in op_db if op.name in ("clamp", "nn.functional.hardtanh")],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("numerics", STRICT_MODES)
    @parametrize(
        "bounds",
        ((-0.7, 0.7), (-0.0, 0.0), (0.0, -0.0), (1e-42, 1.0), (-1.0, -1e-42)),
    )
    def test_clamp_bounds(self, device, dtype, op, numerics, bounds):
        edges = torch.tensor(
            [-math.inf, -1.0, -0.0, 0.0, 1.0, math.inf, math.nan], dtype=dtype
        )
        x = torch.cat((edges, neighbors(bounds, dtype))).to(device)
        self.check_strict(
            lambda x: op.op(x, *bounds),
            (x.requires_grad_(),),
            numerics=numerics,
            grad_outputs=torch.ones_like,
        )

    @torch._dynamo.config.patch(capture_scalar_outputs=True, specialize_float=False)
    @ops(
        [op for op in op_db if op.name in ("clamp", "nn.functional.hardtanh")],
        allowed_dtypes=FLOAT_DTYPES,
    )
    @parametrize("bound_source", ("python_float", "python_int", "tensor"))
    @parametrize("bound_kind", ("lower", "upper"))
    def test_clamp_symbolic_bounds(self, device, dtype, op, bound_source, bound_kind):
        from_tensor = bound_source == "tensor"
        # The functional wrapper validates bounds in Python, so it needs concrete
        # values.
        fn_op = op.op
        if from_tensor and op.name == "nn.functional.hardtanh":
            fn_op = torch.ops.aten.hardtanh.default

        def fn(x, bound):
            if from_tensor:
                bound = bound.item()
            if bound_kind == "lower":
                return fn_op(x, bound, 6)
            return fn_op(x, 0, bound)

        x = torch.tensor(
            [-math.inf, -1.0, -0.0, 0.0, 1.0, 5.0, 6.0, 7.0, math.inf],
            device=device,
            dtype=dtype,
        )
        x = torch.cat((x, specials(dtype, device)[6:7]))
        if bound_source == "python_int":
            bounds = (1, 2, 257, 2049, 16777217, 9007199254740993, 1)
            if bound_kind == "lower":
                bounds = tuple(-bound for bound in bounds)
        else:
            bounds = (-0.0, -1.0) if bound_kind == "lower" else (6.0, 5.0)
            bounds = (*bounds, 0.7, 0.1, 1e-42, bounds[0])
        if from_tensor:
            bounds = tuple(
                torch.tensor(b, dtype=torch.float64)
                for b in (*bounds, float("nan"), bounds[0])
            )
        # Python bounds generalize once; tensor bounds recompile once for NaN.
        self.check_strict(
            fn,
            *[(x, bound) for bound in bounds],
            numerics="strict_pointwise",
            frames=2,
        )

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @ops(
        [op for op in op_db if op.name in ("clamp", "nn.functional.hardtanh")],
        allowed_dtypes=(torch.float32,),
    )
    @parametrize("from_tensor", (False, True))
    @parametrize("bounds", ((float("nan"), 1e100), (-1e100, float("nan"))))
    def test_clamp_nan_bound_before_conversion(
        self, device, dtype, op, from_tensor, bounds
    ):
        fn_op = op.op
        if from_tensor and op.name == "nn.functional.hardtanh":
            fn_op = torch.ops.aten.hardtanh.default

        def fn(x, lo, hi):
            if from_tensor:
                return fn_op(x, lo.item(), hi.item())
            return fn_op(x, lo, hi)

        values = [-1.0, -0.0, 0.0, 1.0, math.nan]
        x = torch.tensor(values, device=device, dtype=dtype)
        if from_tensor:
            bounds = tuple(torch.tensor(b, dtype=torch.float64) for b in bounds)
        self.check_strict(fn, (x, *bounds), numerics="strict_pointwise")


instantiate_device_type_tests(StrictNumericsCompileTest, globals(), only_for="cuda")


# Pointwise op regressions found by the OpInfo sweep. They ran with
# POINTWISE_STRICT_CFG = strict numerics without pointwise autotuning, and seed 0 for
# the random parts of their inputs.
_NO_POINTWISE_AUTOTUNE = {"options": {"triton.autotune_pointwise": False}}
# The sweep ledger and these regressions were measured on sm_89 (CUDA 13.0/13.2), sm_90
# and sm_100.
_LEDGER_ARCH = LazyVal(lambda: bool(IS_SM89 or IS_SM90 or IS_SM100))
REQUIRES_LEDGER_ARCH = unittest.skipUnless(
    HAS_CUDA_AND_TRITON and torch.version.hip is None and _LEDGER_ARCH,
    "requires CUDA and Triton on sm_89, sm_90 or sm_100 (the ledger's measured arches)",
)


def _modified_bessel_inputs(p):
    torch.manual_seed(0)
    x = torch.empty(p.length, device=p.device, dtype=p.dtype).uniform_(-10, 10)
    x[0] = 8.905643855488954
    return (x,)


_EXPONENTS = (4, 7, -2, -3, 31)
STRICT_CASES += [
    Case(
        "scalar_power_rounds_before_widening",
        lambda p, x: torch.pow(x, -2).double(),
        lambda p: (torch.tensor([3.0, 9.0], device=p.device, dtype=p.dtype),),
        check=_NO_POINTWISE_AUTOTUNE,
        decorators=(REQUIRES_LEDGER_ARCH,),
    ),
    Case(
        "scalar_power_native_specializations",
        lambda p, x: torch.pow(x, p.exponent),
        lambda p: (
            torch.tensor(
                [-8, -2.3, -0.3, 0, 0.1, 2.3, 8], device=p.device, dtype=p.dtype
            ),
        ),
        grid={"exponent": _EXPONENTS},
        check=_NO_POINTWISE_AUTOTUNE,
        decorators=(REQUIRES_LEDGER_ARCH,),
    ),
    Case(
        "float_power_native_specializations",
        lambda p, x: torch.float_power(x, p.exponent),
        lambda p: (torch.tensor([0, 1, 2, 3, 8], device=p.device, dtype=p.dtype),),
        dtypes=(
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float64,
        ),
        grid={"exponent": _EXPONENTS},
        check=_NO_POINTWISE_AUTOTUNE,
        decorators=(REQUIRES_LEDGER_ARCH,),
    ),
    Case(
        "modified_bessel_recurrence",
        lambda p, x: getattr(torch.special, p.op_name)(x),
        _modified_bessel_inputs,
        dtypes=(torch.float64,),
        grid={
            "op_name": ("modified_bessel_i0", "modified_bessel_i1"),
            "length": (1, 128, 1024),
        },
        check=_NO_POINTWISE_AUTOTUNE,
        decorators=(REQUIRES_LEDGER_ARCH,),
    ),
]


@REQUIRES_NVIDIA_TRITON
class StrictCaseTest(StrictNumericsTestCase):
    @parametrize("case,params", list(_expand_cases(STRICT_CASES)))
    def test_case(self, device, case, params):
        p = SimpleNamespace(device=device, **params)
        check = case.check(p) if callable(case.check) else case.check
        forwarded = {k: params[k] for k in ("numerics", "upcast") if k in params}
        calls = case.inputs(p)

        def fn(*args):
            return case.fn(p, *args)

        results = self.check_strict(
            fn, *(calls if isinstance(calls, list) else [calls]), **forwarded, **check
        )
        if case.extra is not None:
            case.extra(self, results, p)


instantiate_device_type_tests(StrictCaseTest, globals(), only_for="cuda")


# Exactly rounded on every backend, so eager and compiled results must match.
def _affine(t):
    return t * 2 + 1


def _plus_one_backend(gm, example_inputs):
    def run(*args):
        return [out + 1 for out in gm(*args)]

    return run


def _detach_backend(gm, example_inputs):
    def run(*args):
        return [out.detach().requires_grad_() for out in gm(*args)]

    return run


def _materialize(gm, example_inputs):
    def run(*args):
        return [out.contiguous() for out in gm(*args)]

    return run


def _drop_mutations_backend(gm, example_inputs):
    def run(*args):
        return gm(*(a.clone() for a in args))

    return run


class StrictHarnessTest(StrictNumericsTestCase):
    def test_comparator(self, device):
        nan = torch.tensor([0x7FC00001, -0x3FFFEF], dtype=torch.int32, device=device)
        a, b = nan.view(torch.float32), nan.flip(0).view(torch.float32)
        z = torch.tensor([-0.0, 0.0], device=device)
        one = torch.ones(1, device=device)
        equal = [
            (a, b),
            (z, z.flip(0)),
            ((None, one), (None, one.clone())),
        ]
        different = [
            (a, torch.zeros_like(a)),
            (a.view(torch.int32), b.view(torch.int32)),
            (one, torch.nextafter(one, 2 * one)),
            (one * float("inf"), one * -float("inf")),
            (one, one.double()),
            (one, one.expand(2)),
            ((None, one), (one, None)),
            (one, 1.0),
            (a, torch.tensor([float("nan"), 0], device=device)),
        ]
        if torch.device(device).type != "cpu":
            different.append((one, one.cpu()))
        for actual, expected in equal:
            self.assertTrue(strict_equal(actual, expected))
        for actual, expected in different:
            self.assertFalse(strict_equal(actual, expected))
        self.assertEqual(diff_kind(one, one + 1), "value")
        self.assertEqual(diff_kind(one, one.double()), "shape")
        self.assertEqual(diff_kind((one, None), (one, one)), "shape")
        self.assertEqual(diff_kind((one, one), (one + 1, one.double())), "value")

    def test_check_strict(self, device):
        x = torch.arange(4.0, device=device)
        y = torch.ones(3, 2, device=device)
        leaf = torch.arange(4.0, device=device, requires_grad=True)

        def cdist(a, b):
            return torch.cdist(a, b, p=1)

        def scatter_amax(t, index, src):
            return t.scatter_reduce(0, index, src, "amax")

        scatter_call = (x, torch.tensor([1, 1, 3], device=device), x[:3])
        self.check_strict(
            scatter_amax, scatter_call, fallbacks=("scatter_reduce_.two",)
        )
        self.check_strict(_affine, (x,), kernel=True, fallbacks=(), code=("call",))
        self.check_strict(lambda t: t.mul_(2), lambda: (torch.randn(4, device=device),))
        self.check_strict(
            _affine,
            (leaf,),
            (leaf * 1,),
            grad_outputs=torch.ones_like,
            code=("tangents_1",),
            graph_code=("def call(",),
            frames=1,
        )
        not_equal = "Tensor-likes are not equal"
        failures = {
            "value": (_affine, (x,), {"backend": _plus_one_backend}, not_equal),
            "mutation": (
                lambda t: t.add_(1),
                lambda: (x.clone(),),
                {"backend": _drop_mutations_backend},
                not_equal,
            ),
            "grads": (
                _affine,
                (leaf,),
                {"grad_outputs": torch.ones_like, "backend": _detach_backend},
                "None mismatch",
            ),
            "strides": (
                torch.t,
                (y,),
                {"strides": True, "backend": _materialize},
                "Scalars are not equal",
            ),
            "code": (
                _affine,
                (x,),
                {"code": ("not a generated pattern",)},
                "not found",
            ),
            "not_code": (_affine, (x,), {"not_code": ("call",)}, "unexpectedly found"),
            # Only the backward wrapper takes tangents.
            "graph_code": (
                _affine,
                (leaf,),
                {"grad_outputs": torch.ones_like, "graph_code": ("tangents_1",)},
                "'tangents_1' not found",
            ),
            "kernel": (lambda t: t[1:], (x,), {"kernel": True}, "not greater than"),
            "fallbacks": (cdist, (y, y), {"fallbacks": ()}, "Set comparison failed"),
            "fallbacks_scatter": (
                scatter_amax,
                scatter_call,
                {"fallbacks": ()},
                "Set comparison failed",
            ),
            "frames": (_affine, (x,), {"frames": 2}, "Scalars are not equal"),
        }
        for name, (fn, call, kwargs, message) in failures.items():
            with self.subTest(name), self.assertRaisesRegex(AssertionError, message):
                self.check_strict(fn, call, **kwargs)


instantiate_device_type_tests(StrictHarnessTest, globals(), only_for=("cpu", "cuda"))


# Strict reductions (inner-tree order).


def _singleton_input(device):
    return torch.as_strided(torch.full((1,), -0.0, device=device), (1, 1), (1, 0))


SUM_CASES = (
    ("persistent_fp16", (64, 256), 1, torch.float16),
    ("looped_bf16", (8, 12000), 1, torch.bfloat16),
    ("split_fp32", (8, 65536), 1, torch.float32),
    ("persistent_fp64", (64, 256), 1, torch.float64),
    ("looped_fp64", (8, 12000), 1, torch.float64),
    ("split_fp64", (8, 65536), 1, torch.float64),
)
SUM_VARIANTS = (
    ("autotune", (64, 256), 1, torch.float32, False, {"max_autotune": True}),
)
PROD_CASES = (
    ("persistent_fp16", (64, 256), 1, torch.float16),
    ("looped_fp32", (8, 12000), 1, torch.float32),
    ("split_fp32", (8, 65536), 1, torch.float32),
)
DYNAMIC_CASES = (("plan_change", (512, 65537), {}),)
OUT_OF_SCOPE_CASES = (
    ("multidim", lambda z: torch.sum(z, (0, 1))),
    ("dtype", lambda z: torch.sum(z, 1, dtype=torch.float64)),
)
LAYOUT_CASES = (
    (
        "outer_strided",
        lambda d: (torch.randn(128, 300, device=d)[::2], -1),
        True,
    ),
    ("singleton_dim1", lambda d: (_singleton_input(d), 1), True),
    (
        "noncollapsible",
        lambda d: (torch.randn(16, 8, 300, device=d)[::2], -1),
        False,
    ),
)
SIGNED_ZERO_CASES = (
    ("multirow_fp32", 4, 1, True, torch.float32),
    ("persistent_fp32", 64, 128, False, torch.float32),
    ("persistent_fp64", 64, 128, False, torch.float64),
)
FUSION_CASES = ("nested", "mix", "multi_kernel", "multi_output")
_NO_CACHES = {"force_disable_caches": True}


@unittest.skipUnless(
    HAS_CUDA_AND_TRITON
    and torch.version.hip is None
    and has_triton_reduction_ordering()
    and torch.ops.aten.sum.dim_IntList in native_decomp_table(overrides_only=True),
    "requires CUDA, tl.ReductionOrdering, and the eager inner-tree implementation",
)
class StrictNumericsTest(StrictNumericsTestCase):
    def _assert_eager_equal(self, actual, expected):
        # Eager matches only with the inner-tree sum implementation; the Inductor-side
        # checks still run without it.
        if torch.ops.aten.sum.dim_IntList in native_decomp_table(overrides_only=True):
            assert_strict_equal(actual, expected)

    def _run(self, fn, *args, **cfg):
        with config.patch({"numerics": "strict", **_NO_CACHES, **cfg}):
            result, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        return result, "\n".join(codes)

    def _check_sum(self, device, shape, dim, dtype, keepdim=False, **cfg):
        x = torch.randn(*shape, device=device, dtype=dtype)

        def fn(z):
            return torch.sum(z, dim, keepdim=keepdim)

        result, code = self._run(fn, x, **cfg)
        self._assert_eager_equal(result, fn(x))
        self.assertIn(INNER_TREE_CALL, code)
        return code

    @parametrize("case", SUM_CASES, name_fn=lambda c: c[0])
    def test_sum_bitwise(self, device, case):
        name, shape, dim, dtype = case
        code = self._check_sum(device, shape, dim, dtype)
        if name.startswith("persistent"):
            self.assertIn("@triton_heuristics.persistent_reduction(", code)
        elif name.startswith("looped"):
            self.assertIn("for r0_offset in", code)
            self.assertEqual(code.count(INNER_TREE_CALL), 1)
        else:
            self.assertEqual(code.count(INNER_TREE_CALL), 2)

    def _make_prod_input(self, shape, dtype, device):
        # Perturb each element by O(1)/n so the length-n product stays finite
        # (no over/underflow) while remaining order-sensitive; prod shares the
        # sum inner-tree order, only the combiner (*) and identity (1) differ.
        m, n = shape
        cols = torch.arange(n, device=device, dtype=torch.float32).reshape(1, n)
        pattern = (cols % 2) * 2 - 1
        if m > 1:
            rows = torch.arange(m, device=device, dtype=torch.float32).reshape(m, 1)
            pattern = pattern + ((rows % 5) - 2)
        return (1.0 + pattern / n).to(dtype)

    @parametrize("case", PROD_CASES, name_fn=lambda c: c[0])
    def test_prod_bitwise(self, device, case):
        name, shape, dim, dtype = case
        x = self._make_prod_input(shape, dtype, device)

        def fn(z):
            return torch.prod(z, dim)

        result, code = self._run(fn, x)
        self._assert_eager_equal(result, fn(x))
        self.assertIn(INNER_TREE_CALL, code)
        if name.startswith("split"):
            self.assertEqual(code.count(INNER_TREE_CALL), 2)

    def test_prod_out_of_scope_uses_default_order(self, device):
        # A dtype-casting prod is out of scope -> falls back to the default order.
        x = self._make_prod_input((64, 300), torch.float32, device)
        _, code = self._run(lambda z: torch.prod(z, 1, dtype=torch.float64), x)
        self.assertNotIn(INNER_TREE_CALL, code)

    @parametrize("case", SUM_VARIANTS, name_fn=lambda c: c[0])
    def test_sum_variants(self, device, case):
        _, shape, dim, dtype, keepdim, cfg = case
        self._check_sum(device, shape, dim, dtype, keepdim, **cfg)

    @parametrize(
        "input_dtype",
        (torch.float32, torch.float64),
        name_fn=lambda dtype: str(dtype).removeprefix("torch."),
    )
    def test_special_values_match_eager(self, device, input_dtype):
        x = torch.zeros(6, 300, device=device, dtype=input_dtype)
        x[0, 0] = torch.nan
        x[1, 0] = torch.inf
        x[2, 0] = -torch.inf
        x[3, :2] = torch.tensor(
            [torch.inf, -torch.inf], device=device, dtype=input_dtype
        )
        x[4] = -0.0
        x[5] = torch.tensor(
            [1e20, 1.0, -1e20, 1.0], device=device, dtype=input_dtype
        ).repeat(75)
        result, code = self._run(lambda z: z.sum(1), x)
        self._assert_eager_equal(result, x.sum(1))
        self.assertIn(INNER_TREE_CALL, code)

    @skipIfNoCuteDSL
    @parametrize("case", DYNAMIC_CASES, name_fn=lambda c: c[0])
    def test_dynamic_sum(self, device, case):
        _, sizes, cfg = case
        self.check_strict(
            lambda z: torch.sum(z, 1),
            *[(torch.randn(8, n, device=device),) for n in sizes],
            dynamic=True,
            options={**_NO_CACHES, **cfg},
        )

    @parametrize("case", OUT_OF_SCOPE_CASES, name_fn=lambda c: c[0])
    def test_out_of_scope_uses_default_order(self, device, case):
        _, fn = case
        _, code = self._run(fn, torch.randn(64, 300, device=device))
        self.assertNotIn(INNER_TREE_CALL, code)

    @parametrize("case", LAYOUT_CASES, name_fn=lambda c: c[0])
    def test_layout_eligibility(self, device, case):
        _, make_input, eligible = case
        x, dim = make_input(device)

        def fn(z):
            return torch.sum(z, dim)

        result, code = self._run(fn, x)
        self.assertEqual(INNER_TREE_CALL in code, eligible)
        if eligible:
            self._assert_eager_equal(result, fn(x))

    def test_unbacked_reduction_size_uses_default_order(self, device):
        def fn(z):
            return z[z > 0].sum(0)

        x = torch.randn(1024, device=device)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            result, code = self._run(fn, x)
        self.assertEqual(result, fn(x))
        self.assertNotIn(INNER_TREE_CALL, code)

    # The all -0.0 inputs compare trivially under the strict comparator; this checks R0_BLOCK.
    @parametrize("case", SIGNED_ZERO_CASES, name_fn=lambda c: c[0])
    def test_signed_zero(self, device, case):
        _, rows, n, multirow, dtype = case
        x = torch.full((rows, n), -0.0, device=device, dtype=dtype)
        vector_size = vec_size(x.element_size())
        if multirow:
            num_loads = (n + vector_size - 1) // vector_size
            rblock = (1 << (num_loads - 1).bit_length()) * vector_size
        else:
            rblock = compute_inner_tree_params(n, 1, vector_size).batch_total_elements
        cfg = {"triton.persistent_reductions": False} if multirow else {}
        result, code = self._run(lambda z: torch.sum(z, 1), x, **cfg)
        self._assert_eager_equal(result, torch.sum(x, 1))
        self.assertIn(f"R0_BLOCK: tl.constexpr = {rblock}", code)

    def _make_fusion_case(self, kind, device):
        cfg = {}
        expected_metrics = {}
        kernel_count = None
        result_index = None

        if kind == "nested":
            batch, width, group = 8, 4096, 16
            args = (torch.randn(batch, width, device=device),)
            cfg = {"triton.nested_reduction": True}
            expected_metrics = {"codegen_nested_reduction": 0}

            def fn(x):
                outer = x.amax(-1, keepdim=True)
                y = torch.ops._inductor_test.realize(x + outer)
                return y.reshape(batch, width // group, group).sum(-1)

        elif kind == "mix":
            args = (torch.randn(8, 12000, device=device),)
            cfg = {
                "triton.mix_order_reduction": True,
                "triton.mix_order_reduction_non_strict_mode": True,
            }
            result_index = 0
            expected_metrics = {"codegen_mix_order_reduction": 0}

            def fn(x):
                return x.sum(-1), x.prod(0)

        elif kind == "multi_kernel":
            args = (torch.randn(8, 12000, device=device),)
            cfg = {"triton.multi_kernel": True}

            def fn(x):
                return x.sum(1)

        else:
            args = (torch.randn(8, 300, device=device),)
            cfg = {"online_softmax": True}
            result_index = 1
            kernel_count = 2

            def fn(x):
                return torch.softmax(x, -1), x.sum(-1)

        return fn, args, result_index, cfg, expected_metrics, kernel_count

    @parametrize("kind", FUSION_CASES)
    def test_fusion_preserves_strict_reduction(self, device, kind):
        fn, args, index, cfg, expected_metrics, kernel_count = self._make_fusion_case(
            kind, device
        )
        eager = fn(*args)
        metrics.reset()
        result, code = self._run(fn, *args, **cfg)
        expected = eager if index is None else eager[index]
        actual = result if index is None else result[index]
        self._assert_eager_equal(actual, expected)
        self.assertEqual(code.count(INNER_TREE_CALL), 1)
        for metric, expected_value in expected_metrics.items():
            self.assertEqual(getattr(metrics, metric), expected_value)
        if kernel_count is not None:
            self.assertEqual(metrics.generated_kernel_count, kernel_count)
        if kind == "multi_kernel":
            self.assertNotIn("async_compile.multi_kernel(", code)
            self.assertIn("for r0_offset in", code)
        elif kind == "multi_output":
            self.assertEqual(eager[0], result[0])

    def test_combo_kernel_preserves_strict_reduction_blocks(self, device):
        def fn(a, b):
            return a.sum(1), b.sum(1)

        args = (
            torch.randn(8, 12000, device=device),
            torch.randn(8, 12000, device=device),
        )
        result, code = self._run(
            fn,
            *args,
            combo_kernels=True,
            combo_kernels_autotune=0,
            combo_kernel_peak_memory_pct_threshold=None,
        )
        self._assert_eager_equal(result, fn(*args))
        self.assertIn(INNER_TREE_CALL, code)
        self.assertNotIn("combo_grid_meta", code)

    @unittest.skipIf(not SM90OrLater, "requires TMA support")
    @parametrize("kind", ("multirow", "split"))
    def test_tma_preserves_strict_reduction(self, device, kind):
        if kind == "multirow":
            x = torch.randn(64, 5, device=device)
        else:
            x = torch.zeros(1, 65536, device=device)
            params = compute_inner_tree_params(
                x.shape[1], x.shape[0], vec_size(x.element_size())
            )
            for batch, value in enumerate((1e20, 1, -1e20, 1)):
                x[0, batch * params.batch_total_elements] = value

        def fn(z):
            return torch.sum(z, 1)

        eager = fn(x)
        if kind == "split":
            self._assert_eager_equal(eager, torch.ones_like(eager))
        result, code = self._run(
            fn,
            x,
            assume_aligned_inputs=True,
            **{"triton.use_tensor_descriptor": True},
        )
        self._assert_eager_equal(result, eager)
        if kind == "split":
            self.assertEqual(code.count(INNER_TREE_CALL), 2)
        self.assertIn("tensor_descriptor" if kind == "split" else "tl.store", code)


instantiate_device_type_tests(StrictNumericsTest, globals(), only_for="cuda")


# Compare eager and compiled pointwise OpInfos on reference and raw-bit inputs.


# Pointwise ops not represented by UnaryUfuncInfo or BinaryUfuncInfo.
POINTWISE_EXTRA = frozenset(
    {
        "addcmul",
        "addcdiv",
        "clamp",
        "lerp",
        "where",
        "masked_fill",
        "logaddexp2",
        "masked.logaddexp",
        "nn.functional.gelu",
        "nn.functional.hardswish",
        "nn.functional.leaky_relu",
        "native_dropout_backward",
        "alias_copy",
        "clone",
        "contiguous",
        "to",
        "addr",
        "outer",
        "kron",
        "nn.functional.glu",
        "tril",
        "triu",
        "zero_",
        "unravel_index",
    }
)

POINTWISE_LOSSES = frozenset(
    {
        "nn.functional.binary_cross_entropy",
        "nn.functional.binary_cross_entropy_with_logits",
        "nn.functional.gaussian_nll_loss",
        "nn.functional.hinge_embedding_loss",
        "nn.functional.huber_loss",
        "nn.functional.kl_div",
        "nn.functional.l1_loss",
        "nn.functional.margin_ranking_loss",
        "nn.functional.mse_loss",
        "nn.functional.poisson_nll_loss",
        "nn.functional.smooth_l1_loss",
        "nn.functional.soft_margin_loss",
    }
)
POINTWISE_FIXED_STATS = frozenset(
    {
        "nn.functional.batch_norm",
        "native_batch_norm",
        "_native_batch_norm_legit",
        "nn.functional.instance_norm",
    }
)
POINTWISE_DROPOUT = frozenset(
    {
        "nn.functional.alpha_dropout",
        "nn.functional.dropout",
        "nn.functional.dropout2d",
        "nn.functional.dropout3d",
        "nn.functional.feature_alpha_dropout",
    }
)
POINTWISE_CONDITIONAL = (
    POINTWISE_LOSSES
    | POINTWISE_FIXED_STATS
    | POINTWISE_DROPOUT
    | {"nn.functional.rrelu", "nn.functional.one_hot", "einsum", "tensordot"}
)
POINTWISE_REPRESENTATIONS = frozenset(
    {
        "alias_copy",
        "clone",
        "contiguous",
        "conj",
        "to",
    }
)
POINTWISE_GEOMETRY = frozenset(
    {
        "addr",
        "outer",
        "kron",
        "nn.functional.glu",
        "tril",
        "triu",
        "unravel_index",
        "nn.functional.prelu",
    }
)


def _pointwise_op(op):
    # Evaluation needs no seed wrapper, which Dynamo cannot trace.
    if op.name in POINTWISE_DROPOUT | {"nn.functional.rrelu"}:
        return getattr(torch.nn.functional, op.name.rsplit(".", 1)[1])
    return op.op


def _sweep_fn(op):
    def fn(inp, args, kwargs):
        return _pointwise_op(op)(inp, *args, **kwargs)

    return fn


def _op_id(op):
    name = f"{op.name}_{op.variant_test_name}" if op.variant_test_name else op.name
    return name.replace(".", "_")


# These produce complex results from real inputs.
COMPLEX_RESULT_OPS = {"cdouble", "cfloat", "chalf", "complex", "polar"}


def _pointwise_ops():
    seen = set()
    pointwise = []
    for op in op_db:
        if not (
            isinstance(op, (UnaryUfuncInfo, BinaryUfuncInfo))
            or op.name in POINTWISE_EXTRA | POINTWISE_CONDITIONAL
        ):
            continue
        oid = _op_id(op)
        if (
            oid in seen
            or op.name in COMPLEX_RESULT_OPS
            or op.name.startswith("jiterator_")
        ):
            continue
        seen.add(oid)
        pointwise.append(op)
    return pointwise


POINTWISE_OPS = _pointwise_ops()
POINTWISE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# Strict numerics makes no parity claim for complex dtypes.
POINTWISE_SWEEP_DTYPES = all_types_and(
    torch.bool, torch.float16, torch.bfloat16, torch.uint16, torch.uint32, torch.uint64
)
# Opt in to complete OpInfo samples, reference inputs and raw-bit sweeps.
ALL_SAMPLES = os.getenv("PYTORCH_ALL_SAMPLES", "0") == "1"
# Opt-in coverage report; see torch/testing/_internal/inductor_pointwise_coverage.py.
POINTWISE_COVERAGE_DIR = os.getenv("PYTORCH_POINTWISE_COVERAGE_DIR")


def _substitute(t, y, n, parity=0):
    r"""Substitute data vectors and resize masks, preserving scalar operands."""
    if not isinstance(t, torch.Tensor):
        return t
    if t.dtype == torch.bool:
        # Alternate parity so masks select every 16-bit encoding across two calls.
        mask = torch.zeros(n, dtype=torch.bool, device=y.device)
        mask[parity::2] = True
        return mask
    if t.is_floating_point() and t.numel() != 1:
        return y.to(t.dtype)
    return t


# Native CUDA domain endpoints and piecewise formula switches.
POINTWISE_BOUNDARIES = {
    "log": (0, 1),
    "log2": (0, 1),
    "log10": (0, 1),
    "log1p": (-1, 0),
    "sqrt": (0,),
    "rsqrt": (0,),
    "asin": (-1, 0, 1),
    "acos": (-1, 0, 1),
    "atanh": (-1, 0, 1),
    "acosh": (1,),
    "sinc": (0,),
    "nn.functional.relu": (0,),
    "nn.functional.relu6": (0, 6),
    "nn.functional.hardsigmoid": (-3, 3),
    "nn.functional.hardshrink": (-0.5, 0.5),
    "nn.functional.leaky_relu": (0,),
    "nn.functional.elu": (0,),
    "nn.functional.selu": (0,),
    "nn.functional.celu": (0,),
    "erfinv": (-1, 1),
    "nn.functional.hardswish": (-3, 3),
    "nn.functional.hardtanh": (-1, 1),
    "nn.functional.softshrink": (-0.5, 0.5),
    "special.log_ndtr": (-1,),
    "special.erfcx": (-26.7, -6.1, 0, 50, 5e7),
    "special.bessel_j0": (-5, -1e-5, 0, 1e-5, 5),
    "special.bessel_j1": (-5, 0, 5),
    "special.bessel_y0": (0, 5),
    "special.bessel_y1": (0, 5),
    "special.modified_bessel_i0": (-8, 0, 8),
    "special.modified_bessel_i1": (-8, 0, 8),
    "special.spherical_bessel_j0": (-0.5, 0, 0.5),
}
POINTWISE_EDGE_DTYPES = (*POINTWISE_DTYPES, torch.float64)


def _pointwise_grad_values(dtype, device):
    return torch.cat((subnormals(dtype).to(device), specials(dtype, device)))


# Edge-call builders yield (label, input, args, kwargs) for one op and dtype.


def _boundary_edges(op, device, dtype, backward):
    x = boundary_values(POINTWISE_BOUNDARIES[op.name], dtype, device)
    yield "boundary", x, (), {}


def _scalar_arithmetic_edges(op, device, dtype, backward):
    if dtype not in HALF_DTYPES:
        return
    x = boundary_values((), dtype, device)
    for scalar in (0.0, float("inf"), -float("inf"), float("nan")):
        label = repr(scalar)
        for side, inp, args in (("right", x, (scalar,)), ("left", scalar, (x,))):
            yield f"scalar_{side}_{label}", inp, args, {}
            if op.name != "mul":
                yield f"scalar_{side}_{label}_alpha", inp, args, {"alpha": 0.25}


def _lerp_edges(op, device, dtype, backward):
    weight = boundary_values((-0.5, 0, 0.5, 1), dtype, device)
    start = torch.tensor([1, -1, 0.0], dtype=dtype, device=device)
    end = torch.tensor([-1, 1, -0.0], dtype=dtype, device=device)
    yield (
        "tensor_weight",
        start.repeat_interleave(weight.numel()),
        (end.repeat_interleave(weight.numel()), weight.repeat(start.numel())),
        {},
    )
    for value in neighbors((-0.5, 0, 0.5, 1), dtype).tolist():
        yield f"scalar_weight_{value}", start, (end, value), {}


def _logit_edges(op, device, dtype, backward):
    acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    tiny = subnormals(dtype)[1].item()
    for eps in (None, -1.0, -1e-50, 0.0, tiny, 0.2, 0.6, float("nan")):
        boundaries = [0, 1]
        if eps is not None:
            lo = torch.tensor(eps, dtype=acc_dtype)
            boundaries += [lo.item(), (1 - lo).item()]
        yield f"eps_{eps}", boundary_values(boundaries, dtype, device), (), {"eps": eps}


def _softplus_edges(op, device, dtype, backward):
    for beta, threshold in ((1, 20), (2, 1), (-2, 1)):
        x = boundary_values((0, threshold / beta), dtype, device)
        kwargs = {"beta": beta, "threshold": threshold}
        yield f"beta_{beta}_threshold_{threshold}", x, (), kwargs


def _clamp_edges(op, device, dtype, backward):
    x = boundary_values((-1, 1), dtype, device)
    for lo, hi in ((-1.0, 1.0), (-1.0, None), (None, 1.0), (1.0, -1.0)):
        yield f"scalar_bounds_{lo}_{hi}", x, (lo, hi), {}
    bounds = specials(dtype, device)
    x = x.repeat_interleave(bounds.numel())
    lo = bounds.repeat(x.numel() // bounds.numel())
    yield "tensor_min", x, (lo, None), {}
    yield "tensor_max", x, (None, lo), {}
    yield "tensor_bounds", x, (lo, lo.flip(0)), {}


# Builders for POINTWISE_EDGE_DTYPES.
POINTWISE_EDGE_CALLS = {
    **dict.fromkeys(POINTWISE_BOUNDARIES, _boundary_edges),
    "add": _scalar_arithmetic_edges,
    "sub": _scalar_arithmetic_edges,
    "mul": _scalar_arithmetic_edges,
    "lerp": _lerp_edges,
    "logit": _logit_edges,
    "nn.functional.softplus": _softplus_edges,
    "clamp": _clamp_edges,
}


def _diff_outputs(out):
    return [
        t
        for t in tree_leaves(out)
        if isinstance(t, torch.Tensor) and t.is_floating_point()
    ]


def _requires_pointwise_kernel(op):
    identity = {"positive", "real", "conj_physical"}
    return op.name not in POINTWISE_REPRESENTATIONS | POINTWISE_DROPOUT | identity


def _scalar_tensor_signature(t):
    bits = (
        t.detach()
        .cpu()
        .reshape(-1)
        .clone(memory_format=torch.contiguous_format)
        .view(torch.uint8)
        .tolist()
    )
    return t.dtype, t.device, bytes(bits)


def _representative_samples(samples):
    def signature(t):
        if not isinstance(t, torch.Tensor):
            return t
        return (
            t.dtype,
            t.device,
            t.layout,
            tuple(min(size, 2) for size in t.shape),
            t.is_contiguous(),
            tuple(sorted(range(t.ndim), key=lambda dim: t.stride(dim))),
            tuple(stride == 0 for stride in t.stride()),
            t.requires_grad,
        )

    seen = set()
    for sample in samples:
        scalar_parameters = [
            _scalar_tensor_signature(t)
            for t in tree_leaves((sample.args, sample.kwargs))
            if isinstance(t, torch.Tensor) and t.numel() == 1
        ]
        key = repr(
            (
                tree_map(signature, (sample.input, sample.args, sample.kwargs)),
                scalar_parameters,
            )
        )
        if key not in seen:
            seen.add(key)
            yield sample


BACKWARD_OPS = [op for op in POINTWISE_OPS if op.supports_autograd]


POINTWISE_STRICT_CFG = {
    "numerics": "strict",
    "triton.autotune_pointwise": False,
}

# These pairs use expanded reference inputs, which exercised past mismatches.
REFERENCE_INPUTS = frozenset(
    {
        ("addcdiv", "bfloat16"),
        ("addcdiv", "float16"),
        ("addcdiv", "float32"),
        ("double", "float16"),
        ("hypot", "float16"),
        ("nn_functional_mish", "bfloat16"),
        ("nn_functional_silu", "bfloat16"),
    }
)


# (op_id, dtype, sweep) cases that match eager only with the libdevice options of
# strict_libdevice_supported(); the sweep skips them when Triton lacks those options.
LIBDEVICE_DEPENDENT = frozenset(
    {
        ("acosh", "float32", "forward"),
        ("asinh", "float32", "forward"),
        ("float_power", "bfloat16", "forward"),
        ("float_power", "float16", "forward"),
        ("float_power", "float32", "forward"),
    }
)


# The native kernels of these ops loop once per degree, so degrees are bounded.
DEGREE_LOOP_POLYNOMIALS = frozenset(
    {"special.laguerre_polynomial_l", "special.legendre_polynomial_p"}
)
MAX_POLYNOMIAL_DEGREE = 1024


class _RngOpDetector(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.has_rng = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if torch.Tag.nondeterministic_seeded in getattr(func, "tags", ()):
            self.has_rng = True
        return func(*args, **(kwargs or {}))


@dataclass
class SweepStats:
    """Per-test sweep counters, asserted by self-tests and read by the coverage report."""

    filters: Counter = field(default_factory=Counter)  # reason -> skipped calls
    compared: Counter = field(default_factory=Counter)  # sample kind -> comparisons
    matched: int = 0
    mismatches: Counter = field(default_factory=Counter)  # diff kind -> count
    kernel_required: bool = True
    generated_kernels: int = 0


@REQUIRES_LEDGER_ARCH
class PointwiseStrictNumericsTest(PointwiseCoverageMixin, TestCase):
    all_samples = ALL_SAMPLES
    coverage_directory = POINTWISE_COVERAGE_DIR

    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        self._stats = SweepStats()
        # Release large reference-input allocations between concurrent tests.
        torch.cuda.empty_cache()

    @dtypes(torch.float32)
    @parametrize("other_kind", ("tensor", "scalar"))
    def test_scalar_input_reference_samples(self, device, dtype, other_kind):
        condition = torch.tensor([True, False], device=device)
        value, other = 2.0, 3.0
        if other_kind == "tensor":
            other = torch.full(
                (2,), other, dtype=dtype, device=device, requires_grad=True
            )
        sample = SampleInput(value, args=(condition, other))
        calls = self._build_calls([sample])
        self.assertEqual(len(calls), 1)
        op = next(op for op in op_db if op.name == "where")
        mismatches = self._sweep_backward(
            op, POINTWISE_STRICT_CFG, calls=[("ref", *calls[0])]
        )
        self.assertEqual(mismatches, [])
        self.assertGreater(sum(self._stats.compared.values()), 0)
        self.assertEqual(self._stats.filters["no_input_gradients"], 0)

    @dtypes(torch.float32)
    @parametrize("parameter_kind", ("python", "tensor"))
    def test_representative_samples_keep_parameters_and_layouts(
        self, device, dtype, parameter_kind
    ):
        x = torch.randn((2, 3), device=device, dtype=dtype)
        parameters = (0.0, -0.0) if parameter_kind == "tensor" else (0.1, 0.2)
        if parameter_kind == "tensor":
            parameters = tuple(
                torch.tensor([p, 1.0], device=device)[::2] for p in parameters
            )
        samples = [
            SampleInput(x, args=(parameters[0],)),
            SampleInput(torch.ones((4, 5), device=device), args=(parameters[0],)),
            SampleInput(x.t(), args=(parameters[0],)),
            SampleInput(x[:, ::2], args=(parameters[0],)),
            SampleInput(x.expand(2, 2, 3), args=(parameters[0],)),
            SampleInput(x, args=(parameters[1],)),
        ]
        selected = list(_representative_samples(samples))
        self.assertEqual(len(selected), 5)
        self.assertIs(selected[0], samples[0])
        self.assertIs(selected[-1], samples[-1])

        if parameter_kind == "tensor":
            parameters = (
                torch.tensor(1.0, dtype=dtype),
                torch.tensor(1.0, dtype=dtype, device=device),
                torch.tensor(2.0, dtype=dtype, device=device),
                torch.tensor(1.0, dtype=torch.float64, device=device),
                *parameters,
            )
        op = next(op for op in POINTWISE_OPS if op.name == "mul")
        for keyword in (False, True):
            samples = [
                SampleInput(x, kwargs={"other": p})
                if keyword
                else SampleInput(x, args=(p,))
                for p in parameters
            ]
            self.assertEqual(len(list(_representative_samples(samples))), len(samples))
            calls = self._bitpattern_call(op, dtype, device, samples=samples)
            self.assertEqual(len(calls), len(samples))
            for (_, args, kwargs), parameter in zip(calls, parameters, strict=True):
                self.assertIs(kwargs["other"] if keyword else args[0], parameter)

    @dtypes(torch.float32)
    @parametrize("full", (False, True))
    def test_combined_samples_preserve_seeded_edges(self, device, dtype, full):
        op = next(op for op in POINTWISE_OPS if op.name == "nn.functional.relu")
        torch.manual_seed(0)
        expected = self._edge_calls(op, device, dtype)
        self.all_samples = full
        calls = self._combined_calls(device, op, dtype)
        actual = [call for call in calls if call[0].startswith("edge_")]
        self.assertEqual(len(actual), len(expected))
        for result, reference in zip(actual, expected, strict=True):
            self.assertEqual(result[0], reference[0])
            assert_strict_equal(result[1], reference[1])
            self.assertEqual(result[2:], reference[2:])

        if not full:
            inp = next(call[1] for call in calls if call[0] == "bits")
            actual_bits = inp.view(torch.int32).tolist()
            expected_bits = sampled_fp32(256, device).view(torch.int32).tolist()
            self.assertEqual(set(actual_bits), set(expected_bits))
            self.assertEqual(len(actual_bits), len(set(expected_bits)))

    @dtypes(torch.float16, torch.bfloat16)
    def test_keyword_input_grads(self, device, dtype):
        inp = torch.tensor([-2.0], device=device, dtype=dtype)
        weight = torch.tensor([0.25], device=device, dtype=dtype)

        def fn(inp, args, kwargs):
            return torch.nn.functional.prelu(inp, *args, **kwargs)

        _, grads = self._input_grads(
            fn, inp, (), {"weight": weight}, torch.ones_like(inp)
        )
        self.assertEqual(grads, (weight, inp))

    @dtypes(torch.float32)
    def test_nested_multi_output_input_grads(self, device, dtype):
        x = torch.tensor([1.0, -3.0], device=device, dtype=dtype).requires_grad_()
        y = torch.tensor(2.0, device=device, dtype=dtype).requires_grad_()
        constant = torch.tensor(3.0, device=device, dtype=dtype)
        g1, g2 = torch.ones_like(x), torch.full_like(x, 2.0)

        def fn(inputs, args, kwargs):
            a, b = inputs
            return a * b, a * kwargs["constant"]

        _, grads = self._input_grads(
            fn, (x, y), (), {"constant": constant}, (g1, g2), respect_requires_grad=True
        )
        expected = torch.autograd.grad(
            (x * y, x * constant), (x, y), grad_outputs=(g1, g2)
        )
        assert_strict_equal(grads, expected)
        self.assertEqual(len(grads), 2)
        # The scalar's gradient must include the broadcast sum.
        self.assertEqual(grads[1], (g1 * x).sum())

    @dtypes(torch.float32)
    def test_swapped_output_gradients_are_detected(self, device, dtype):
        class Swapped(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return 2 * x, 3 * x

            @staticmethod
            def backward(ctx, g1, g2):
                return 3 * g1 + 2 * g2

        class Op:
            name, variant_test_name = "clone", ""

            @staticmethod
            def op(x):
                return 2 * x, 3 * x

        x = torch.ones(4, device=device, dtype=dtype).requires_grad_()
        mismatches = self._sweep_backward(
            Op(),
            POINTWISE_STRICT_CFG,
            calls=[("sample", x, (), {})],
            compile_fn=lambda fn, **kwargs: lambda inp, args, kw: Swapped.apply(inp),
        )
        self.assertTrue(mismatches)
        self.assertEqual(mismatches[0][-1], "value")

    @dtypes(torch.float32)
    def test_conditional_pointwise_samples(self, device, dtype):
        for name in POINTWISE_CONDITIONAL:
            for op in (o for o in POINTWISE_OPS if o.name == name):
                with self.subTest(op=_op_id(op)):
                    sample_dtype = (
                        torch.int64 if name == "nn.functional.one_hot" else dtype
                    )
                    calls = self._collect_calls(device, op, sample_dtype)
                    self.assertTrue(calls)
                    for *_, kwargs in calls:
                        if name in POINTWISE_LOSSES:
                            self.assertEqual(kwargs["reduction"], "none")
                        elif name in POINTWISE_DROPOUT | {"nn.functional.rrelu"}:
                            self.assertFalse(kwargs["training"])

    @dtypes(torch.float32)
    def test_coverage_filtered_samples(self, device, dtype):
        x = torch.ones(2, device=device, dtype=dtype)
        reduction = next(op for op in op_db if op.name == "sum")
        with self.assertRaisesRegex(AssertionError, "no usable sample"):
            self._sweep(
                reduction,
                POINTWISE_STRICT_CFG,
                calls=[("sample", x, (), {})],
            )
        self.assertEqual(self._stats.filters["output_shape_not_pointwise"], 1)
        self.assertEqual(sum(self._stats.compared.values()), 0)
        remainder = next(op for op in POINTWISE_OPS if op.name == "__rmod__")
        calls = self._collect_calls(device, remainder, dtype, backward=True)
        self.assertTrue(calls)
        self.assertTrue(
            all(isinstance(args[0], torch.Tensor) for _, _, args, _ in calls)
        )
        self.assertGreater(
            self._stats.filters["scalar_remainder_has_no_eager_backward"], 0
        )
        for name in ("positive", "real", "conj_physical", "neg"):
            op = next(op for op in POINTWISE_OPS if op.name == name)
            self.assertEqual(_requires_pointwise_kernel(op), name == "neg")
            metrics.reset()
            self._require_kernel(1, "no sample")
            self.assertFalse(self._stats.kernel_required)

    @dtypes(torch.float32)
    @parametrize("output_count", (1, 2))
    def test_small_shapes_receive_all_upstream_edges(self, device, dtype, output_count):
        seen = []

        class Observe(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                outputs = tuple(x.clone() for _ in range(output_count))
                return outputs[0] if output_count == 1 else outputs

            @staticmethod
            def backward(ctx, *grads):
                seen.append(tuple(grad[0].detach().clone() for grad in grads))
                return sum(grads)

        class Op:
            name, variant_test_name = "clone", ""
            op = Observe.apply

        x = torch.ones(5, dtype=dtype, device=device).requires_grad_()
        mismatches = self._sweep_backward(
            Op(),
            POINTWISE_STRICT_CFG,
            calls=[("edge_opinfo", x, (), {})],
            compile_fn=lambda fn, **kwargs: lambda inp, args, kw: Observe.apply(inp),
        )
        self.assertFalse(mismatches)
        values = _pointwise_grad_values(dtype, device).view(torch.int32).tolist()
        expected = [
            tuple(
                values[(index + output_index) % len(values)]
                for output_index in range(output_count)
            )
            for index in range(len(values))
        ]
        actual = [
            tuple(grad.view(torch.int32).item() for grad in grads)
            for grads in seen[::2]
        ]
        self.assertEqual(set(actual), set(expected))
        self.assertEqual(
            len(actual), len(expected) if self.all_samples else len(set(expected))
        )

    @dtypes(torch.float32)
    def test_repeated_input_grad(self, device, dtype):
        x = torch.tensor([-2.0, -0.0, 1.0], device=device, dtype=dtype)

        def fn(inp, args, kwargs):
            return inp * args[0] + kwargs["same"]

        _, grads = self._input_grads(fn, x, (x,), {"same": x}, torch.ones_like(x))
        self.assertEqual(len(grads), 1)
        self.assertEqual(grads[0], 2 * x + 1)

    @dtypes(torch.int32, torch.uint8)
    def test_integer_reverse_remainder_edges(self, device, dtype):
        op = next(o for o in POINTWISE_OPS if o.name == "__rmod__")
        calls = self._edge_calls(op, device, dtype)
        self.assertTrue(calls)
        for _, inp, args, kwargs in calls:
            self.assertTrue(bool((inp != 0).all()))
            cpu_args = tree_map(
                lambda t: t.cpu() if isinstance(t, torch.Tensor) else t, args
            )
            _pointwise_op(op)(inp.cpu(), *cpu_args, **kwargs)

    @dtypes(torch.float32)
    def test_edge_samples_keep_valid_geometry(self, device, dtype):
        for name in (
            "outer",
            "nn.functional.binary_cross_entropy",
            "nn.functional.batch_norm",
        ):
            op = next(o for o in POINTWISE_OPS if o.name == name)
            calls = self._edge_calls(op, device, dtype, backward=True)
            self.assertTrue(calls)
            for _, inp, args, kwargs in calls:
                with self.subTest(op=name):
                    _pointwise_op(op)(inp, *args, **kwargs)
                    if name == "nn.functional.binary_cross_entropy":
                        self.assertTrue(bool(((inp >= 0) & (inp <= 1)).all()))
                    elif name == "nn.functional.batch_norm":
                        self.assertFalse(args[0].requires_grad)
                        self.assertFalse(args[1].requires_grad)
        values = edge_values(dtype)
        self.assertTrue(bool((torch.abs(values) == torch.finfo(dtype).max).any()))
        self.assertTrue(
            bool(((values.abs() > 0) & (values.abs() < torch.finfo(dtype).tiny)).any())
        )
        self.assertTrue(bool(((values == 0) & torch.signbit(values)).any()))

    @ops(POINTWISE_OPS, allowed_dtypes=POINTWISE_SWEEP_DTYPES)
    def test_pointwise_bitwise(self, device, dtype, op):
        self._check_sweep(device, op, dtype, backward=False)

    @ops(
        BACKWARD_OPS,
        dtypes=OpDTypes.supported_backward,
        allowed_dtypes=POINTWISE_SWEEP_DTYPES,
    )
    def test_pointwise_backward(self, device, dtype, op):
        self._check_sweep(device, op, dtype, backward=True)

    def _check_sweep(self, device, op, dtype, *, backward):
        with self.coverage_sweep():
            self._stats.kernel_required = _requires_pointwise_kernel(op)
            calls = self._combined_calls(device, op, dtype, backward=backward)
            sweep = self._sweep_backward if backward else self._sweep
            mismatches = sweep(op, POINTWISE_STRICT_CFG, calls=calls)
            key = (_op_id(op), dtype_name(dtype))
            what = "backward" if backward else "forward"
            if (*key, what) in LIBDEVICE_DEPENDENT and not strict_libdevice_supported():
                self.skipTest("needs Triton's strict libdevice options")
            self.assertFalse(
                mismatches,
                f"{key} {what} differs from eager under strict numerics "
                f"on (source, index, shape, kwargs, kind): {mismatches}.",
            )

    # Sample construction.

    def _is_tensor_output(self, out):
        return isinstance(out, torch.Tensor) or (
            isinstance(out, (tuple, list))
            and all(isinstance(t, torch.Tensor) for t in out)
        )

    def _is_pointwise_output(self, inp, args, kwargs, out, op=None):
        if (
            op is not None
            and op.name in POINTWISE_EXTRA | POINTWISE_CONDITIONAL | POINTWISE_GEOMETRY
        ):
            return True
        shapes = [
            t.shape
            for t in tree_leaves((inp, args, kwargs))
            if isinstance(t, torch.Tensor)
        ]
        try:
            bshape = torch.broadcast_shapes(*shapes)
        except Exception:
            return False
        outs = tree_leaves(out)
        return all(isinstance(o, torch.Tensor) and o.shape == bshape for o in outs)

    def _build_calls(self, samples):
        r"""Preserve every sampled signature, including scalar first arguments."""
        return [
            (sample.input, tuple(sample.args), dict(sample.kwargs))
            for sample in samples
        ]

    def _sample_inputs(self, op, device, dtype, *, requires_grad=False):
        samples = list(op.sample_inputs(device, dtype, requires_grad=requires_grad))
        if isinstance(op, BinaryUfuncInfo) and dtype.is_floating_point:
            samples.extend(
                generate_elementwise_binary_with_scalar_samples(
                    op, device=device, dtype=dtype, requires_grad=requires_grad
                )
            )
        return samples

    def _pointwise_call(self, op, inp, args, kwargs):
        kwargs = dict(kwargs)
        if op.name in POINTWISE_LOSSES:
            kwargs.pop("size_average", None)
            kwargs.pop("reduce", None)
            kwargs["reduction"] = "none"
        elif op.name in POINTWISE_DROPOUT or op.name == "nn.functional.rrelu":
            kwargs["training"] = False
        elif op.name == "nn.functional.instance_norm":
            if kwargs.get("running_mean") is None or kwargs.get("running_var") is None:
                return None
            kwargs["use_input_stats"] = False
        elif op.name == "nn.functional.batch_norm":
            if len(args) < 2 or args[0] is None or args[1] is None:
                return None
            kwargs["training"] = False
        elif op.name in POINTWISE_FIXED_STATS:
            if len(args) < 7 or args[2] is None or args[3] is None:
                return None
            args = (*args[:4], False, *args[5:])
        elif op.name == "tensordot":
            kwargs["dims"] = 0
        elif op.name in DEGREE_LOOP_POLYNOMIALS:
            args = tuple(
                a.clamp(max=MAX_POLYNOMIAL_DEGREE) if isinstance(a, torch.Tensor) else a
                for a in args
            )
        elif op.name == "einsum":
            equation = args[0].replace(" ", "")
            if "->" not in equation:
                return None
            left, right = equation.split("->")
            if set(left.replace(",", "")) - set(right):
                return None
        elif op.name == "nn.functional.one_hot":
            classes = args[0] if args else kwargs.get("num_classes", -1)
            if classes < 1:
                classes = int(inp.max()) + 1 if inp.numel() else 1
            if args:
                args = (classes, *args[1:])
            else:
                kwargs["num_classes"] = classes
        return inp, tuple(args), kwargs

    def _bitpattern_call(self, op, dtype, device, samples=None):
        r"""Build valid raw-bit calls for each sampled signature and mask parity."""
        if op.name in POINTWISE_GEOMETRY | POINTWISE_CONDITIONAL:
            self._filter("raw_bits_require_original_geometry")
            return []
        key = (_op_id(op), dtype_name(dtype))
        expanded = (
            self.all_samples
            or key in REFERENCE_INPUTS
            or (
                op.name == "float_power"
                and dtype in (torch.bfloat16, torch.float16, torch.float32)
            )
        )
        count = NUM_BITPATTERN_SAMPLES if expanded else 256
        if dtype in (torch.float16, torch.bfloat16):
            if expanded:
                x = exhaustive_16bit(dtype, device)
            else:
                gen = torch.Generator(device=device).manual_seed(0)
                x = (
                    torch.randint(0, 65536, (count,), device=device, generator=gen)
                    .to(torch.int16)
                    .view(dtype)
                )
            y = x.flip(0)
        elif dtype == torch.float32:
            x = sampled_fp32(count, device, seed=0)
            y = sampled_fp32(count, device, seed=1)
        elif dtype == torch.float64:
            gen = torch.Generator(device=device).manual_seed(0)
            bits = torch.randint(
                0,
                256,
                (count * dtype.itemsize,),
                dtype=torch.uint8,
                device=device,
                generator=gen,
            )
            x = bits.view(dtype)
            y = x.flip(0)
        else:
            self._filter("no_raw_bit_generator_for_dtype")
            return []
        # Cross special values to cover missing pairs such as (+0, -0).
        sp = _SPECIALS.to(device=device, dtype=dtype)
        x = torch.cat([x, sp.repeat_interleave(sp.numel())])
        y = torch.cat([y, sp.repeat(sp.numel())])
        if op.name in DEGREE_LOOP_POLYNOMIALS:
            y = y.clamp(max=MAX_POLYNOMIAL_DEGREE)
        if samples is None:
            try:
                samples = self._sample_inputs(op, device, dtype)
            except Exception as error:
                self._filter(f"raw_bit_input_generation_error:{type(error).__name__}")
                return []

        def sig(v):
            if not isinstance(v, torch.Tensor):
                return repr(v)
            return (
                v.dtype,
                v.device,
                tuple(v.shape),
                _scalar_tensor_signature(v) if v.numel() == 1 else None,
            )

        calls = []
        seen = set()
        single_input = None
        for sample in samples:
            if not isinstance(sample.input, torch.Tensor):
                self._filter("non_tensor_raw_bit_input")
                continue
            operands = (*sample.args, *sample.kwargs.values())
            inp = x
            if not expanded and not any(
                isinstance(t, torch.Tensor)
                for t in tree_leaves((sample.args, sample.kwargs))
            ):
                # With one tensor input, special-value pairs repeat the same call.
                if single_input is None:
                    single_input = (
                        torch.unique(
                            x.view(torch.uint8).reshape(-1, x.element_size()), dim=0
                        )
                        .reshape(-1)
                        .view(dtype)
                    )
                inp = single_input
            masked = any(
                isinstance(t, torch.Tensor) and t.dtype == torch.bool for t in operands
            )
            for parity in (0, 1) if masked else (0,):
                args = tuple(
                    _substitute(a, y, inp.numel(), parity) for a in sample.args
                )
                kwargs = {
                    k: _substitute(v, y, inp.numel(), parity)
                    for k, v in sample.kwargs.items()
                }
                key = (
                    parity,
                    tuple(sig(a) for a in args),
                    tuple(sorted((k, sig(v)) for k, v in kwargs.items())),
                )
                if key in seen:
                    self._filter("duplicate_raw_bit_signature")
                    continue
                seen.add(key)
                try:
                    op.op(inp, *args, **kwargs)
                except Exception as error:
                    self._filter(f"invalid_raw_bit_call:{type(error).__name__}")
                    continue  # e.g. per-channel PReLU weights
                calls.append((inp, args, kwargs))
        return calls

    def _collect_calls(self, device, op, dtype, *, backward=False):
        r"""Return (source, input, args, kwargs) calls for both sweeps."""
        key = (_op_id(op), dtype_name(dtype))
        use_reference = self.all_samples or key in REFERENCE_INPUTS
        calls = []
        try:
            if use_reference:
                samples = list(
                    op.reference_inputs(device, dtype, requires_grad=backward)
                )
                calls = [("ref", *c) for c in self._build_calls(samples)]
            calls += [("bits", *c) for c in self._bitpattern_call(op, dtype, device)]
            if not use_reference:
                samples = self._sample_inputs(op, device, dtype, requires_grad=backward)
                if not self.all_samples:
                    samples = _representative_samples(samples)
                sample_calls = self._build_calls(samples)
                calls += [("sample", *c) for c in sample_calls]
        except Exception as e:
            self.fail(f"{_op_id(op)} {dtype} input generation failed: {e}")
        if not calls:
            self.skipTest("no usable sample")
        usable = []
        for tag, inp, args, kwargs in calls:
            # remainder.Scalar_Tensor has no eager derivative.
            if (
                backward
                and op.name == "__rmod__"
                and args
                and not isinstance(args[0], torch.Tensor)
            ):
                self._filter("scalar_remainder_has_no_eager_backward")
                continue
            call = self._pointwise_call(op, inp, args, kwargs)
            if call is None:
                self._filter("non_pointwise_mode")
                continue
            inp, args, kwargs = call
            detector = _RngOpDetector()
            with detector:
                _pointwise_op(op)(inp, *args, **kwargs)
            if detector.has_rng and op.name not in POINTWISE_DROPOUT | {
                "nn.functional.rrelu"
            }:
                self._filter("rng_call")
                continue
            usable.append((tag, inp, args, kwargs))
        if not usable:
            self.skipTest("no deterministic pointwise sample")
        return usable

    def _combined_calls(self, device, op, dtype, *, backward=False):
        try:
            calls = self._collect_calls(device, op, dtype, backward=backward)
        except unittest.SkipTest as error:
            self._filter(f"opinfo_samples_skipped:{error}")
            calls = []
        # Preserve the edge inputs previously generated in a separate seeded test.
        torch.manual_seed(0)
        calls += self._edge_calls(op, device, dtype, backward=backward)
        return [
            (tag, *clear_sign_bit_operands(op.name, inp, args), kwargs)
            for tag, inp, args, kwargs in calls
        ]

    def _edge_calls(self, op, device, dtype, *, backward=False):
        table = POINTWISE_EDGE_CALLS if dtype in POINTWISE_EDGE_DTYPES else {}
        builder = table.get(op.name)
        calls = [
            (f"edge_{label}", inp, args, kwargs)
            for label, inp, args, kwargs in (
                builder(op, device, dtype, backward) if builder else ()
            )
        ]
        samples = self._sample_inputs(op, device, dtype, requires_grad=backward)
        candidates = []
        for inp, args, kwargs in self._build_calls(samples):
            if call := self._pointwise_call(op, inp, args, kwargs):
                tensors = [
                    t for t in tree_leaves(call[0]) if isinstance(t, torch.Tensor)
                ]
                size = sum(t.numel() for t in tensors)
                if 0 < size <= 1024:
                    candidates.append((size, call))
        if not candidates:
            self._filter("no_nonempty_edge_shape")
            return calls
        _, (inp, args, kwargs) = max(candidates, key=lambda candidate: candidate[0])
        tensors = [t for t in tree_leaves(inp) if isinstance(t, torch.Tensor)]
        for leaf_index, tensor in enumerate(tensors):
            if tensor.dtype != dtype or tensor.numel() == 0:
                continue
            values = edge_values(dtype)
            if op.name == "nn.functional.binary_cross_entropy":
                values = values[torch.isfinite(values) & (values >= 0) & (values <= 1)]
            elif op.name == "nn.functional.one_hot":
                classes = args[0] if args else kwargs["num_classes"]
                values = torch.tensor([0, classes - 1], dtype=dtype)
            elif op.name == "unravel_index":
                maximum = min(math.prod(args[0]) - 1, torch.iinfo(dtype).max)
                values = torch.tensor([0, 1, maximum - 1, maximum], dtype=dtype)
            elif op.name == "__rmod__" and not (
                dtype.is_floating_point or dtype == torch.bool
            ):
                values = values[values != 0]
            # Preserve the original shapes and non-input parameters. In
            # particular, polynomial degrees and running variances stay valid.
            for offset in range(0, values.numel(), tensor.numel()):
                chunk = values[offset : offset + tensor.numel()]
                chunk = chunk.repeat(
                    (tensor.numel() + chunk.numel() - 1) // chunk.numel()
                )
                replacement = chunk[: tensor.numel()].reshape(tensor.shape).to(device)
                replacement.requires_grad_(tensor.requires_grad)
                edge_input = tree_map(lambda t: replacement if t is tensor else t, inp)
                edge_args = args
                if (
                    not dtype.is_floating_point
                    and dtype != torch.bool
                    and op.name in {"div", "floor_divide", "remainder", "fmod"}
                ):
                    # MIN / -1 is undefined for signed integer division.
                    edge_args = tuple(
                        torch.where(a == -1, torch.ones_like(a), a)
                        if isinstance(a, torch.Tensor)
                        else (1 if a == -1 else a)
                        for a in args
                    )
                calls.append(
                    (
                        f"edge_opinfo_{leaf_index}_{offset}",
                        edge_input,
                        edge_args,
                        kwargs,
                    )
                )
        if op.name == "to":
            x = edge_values(dtype).to(device)
            for target_dtype in sorted(op.supported_dtypes("cuda"), key=str):
                if target_dtype.is_complex:
                    continue
                calls.append(
                    (f"edge_cast_{dtype_name(target_dtype)}", x, (target_dtype,), {})
                )
        return calls

    def _upstream_grads(self, outputs, *, edge):
        values = (
            [_pointwise_grad_values(out.dtype, out.device) for out in outputs]
            if edge
            else []
        )
        count = max(v.numel() for v in values) if edge else 1
        patterns = (
            [
                v.view(torch.uint8).reshape(v.numel(), v.element_size()).cpu().tolist()
                for v in values
            ]
            if edge and not self.all_samples
            else []
        )
        seen = set()
        for index in range(count):
            if patterns:
                # Deduplicate whole tuples so multiple outputs keep their pairings.
                key = tuple(
                    bytes(rows[(index + output_index) % len(rows)])
                    for output_index, rows in enumerate(patterns)
                )
                if key in seen:
                    continue
                seen.add(key)
            upstream = []
            for output_index, output in enumerate(outputs):
                if edge:
                    v = values[output_index]
                    grad = v[(index + output_index) % v.numel()].expand(output.shape)
                else:
                    gen = torch.Generator(device=output.device).manual_seed(
                        output_index
                    )
                    grad = torch.randn(
                        output.shape,
                        generator=gen,
                        device=output.device,
                        dtype=output.dtype,
                    )
                    flat = grad.reshape(-1)
                    if flat.numel() >= 4:
                        flat[0], flat[1] = 0.0, -0.0
                upstream.append(grad)
            yield upstream

    def _input_grads(
        self, call_fn, inp, args, kwargs, grad_output, *, respect_requires_grad=False
    ):
        leaves = []
        leaf_by_id = {}

        def leafify(t):
            if (
                isinstance(t, torch.Tensor)
                and t.is_floating_point()
                and (t.requires_grad or not respect_requires_grad)
            ):
                if id(t) not in leaf_by_id:
                    leaf = t.detach().requires_grad_(True)
                    leaves.append(leaf)
                    leaf_by_id[id(t)] = leaf
                return leaf_by_id[id(t)]
            return t

        inp2, args2, kwargs2 = tree_map(leafify, (inp, args, kwargs))
        out = call_fn(inp2, args2, kwargs2)
        targets = _diff_outputs(out)
        upstream = (
            [grad_output] if isinstance(grad_output, torch.Tensor) else grad_output
        )
        if len(targets) != len(upstream):
            raise AssertionError(
                "every differentiable output needs an upstream gradient"
            )
        pairs = [
            (t, g) for t, g in zip(targets, upstream, strict=True) if t.requires_grad
        ]
        if not leaves or not pairs:
            return out, None
        targets, upstream = zip(*pairs, strict=True)
        grads = torch.autograd.grad(
            targets, leaves, grad_outputs=upstream, allow_unused=True
        )
        return out, grads

    # Sweeps. Each returns mismatching (source, index, shapes, kwargs, kind) records.

    def _filter(self, reason):
        self._stats.filters[reason] += 1

    def _record(self, mismatches, tag, idx, tensors, kwargs, equal, kind):
        stats = self._stats
        stats.compared["edges" if tag.startswith("edge_") else "opinfo"] += 1
        stats.matched += int(equal)
        stats.generated_kernels = metrics.generated_kernel_count
        if not equal:
            stats.mismatches[kind] += 1
            shapes = [
                tuple(t.shape)
                for t in tree_leaves(tensors)
                if isinstance(t, torch.Tensor)
            ]
            mismatches.append((tag, idx, shapes, kwargs, kind))

    def _require_kernel(self, tested, nothing_tested):
        self.assertGreater(tested, 0, nothing_tested)
        if metrics.generated_kernel_count == 0:
            self._stats.kernel_required = False

    @contextlib.contextmanager
    def _compiled(self, fn, cfg, compile_fn=torch.compile, backend="inductor"):
        with (
            config.patch(cfg),
            torch._dynamo.config.patch(
                recompile_limit=sys.maxsize,
                accumulated_recompile_limit=sys.maxsize,
            ),
        ):
            metrics.reset()
            torch._dynamo.reset()
            yield compile_fn(fn, backend=backend, fullgraph=True, dynamic=False)

    def _sweep(self, op, cfg, *, calls):
        fn = _sweep_fn(op)
        tested = 0
        mismatches = []
        with self._compiled(fn, cfg) as compiled:
            for idx, (tag, inp, args, kwargs) in enumerate(calls):
                eager = fn(inp, args, kwargs)
                if not self._is_tensor_output(eager):
                    self._filter("non_tensor_output")
                    continue
                if any(t.is_complex() for t in tree_leaves(eager)):
                    self._filter("complex_output")
                    continue
                if not self._is_pointwise_output(inp, args, kwargs, eager, op):
                    self._filter("output_shape_not_pointwise")
                    continue
                result = compiled(inp, args, kwargs)
                tested += 1
                equal = strict_equal(eager, result)
                kind = "" if equal else diff_kind(eager, result)
                self._record(
                    mismatches, tag, idx, (inp, args, kwargs), kwargs, equal, kind
                )
        if not mismatches:
            # A mismatch must not be turned into a no-kernel skip.
            self._require_kernel(tested, "no usable sample")
        return mismatches

    def _sweep_backward(self, op, cfg, *, calls, compile_fn=torch.compile):
        r"""Compare input gradients with identical upstream gradients."""
        fn = _sweep_fn(op)
        tested = 0
        mismatches = []
        with self._compiled(fn, cfg, compile_fn) as compiled:
            for idx, (tag, inp, args, kwargs) in enumerate(calls):
                with torch.no_grad():
                    probe = fn(inp, args, kwargs)
                if any(
                    isinstance(t, torch.Tensor) and t.is_complex()
                    for t in tree_leaves(probe)
                ):
                    self._filter("complex_output")
                    continue
                outputs = _diff_outputs(probe)
                if not outputs:
                    self._filter("no_differentiable_output_dtype")
                    continue
                if not self._is_pointwise_output(inp, args, kwargs, probe, op):
                    self._filter("output_shape_not_pointwise")
                    continue
                respect = tag in ("ref", "sample") or tag.startswith("edge_opinfo_")
                for upstream in self._upstream_grads(
                    outputs, edge=tag.startswith("edge_")
                ):
                    eager_out, eager_grads = self._input_grads(
                        fn, inp, args, kwargs, upstream, respect_requires_grad=respect
                    )
                    comp_out, comp_grads = self._input_grads(
                        compiled,
                        inp,
                        args,
                        kwargs,
                        upstream,
                        respect_requires_grad=respect,
                    )
                    tested += 1
                    if eager_grads is None:
                        equal = comp_grads is None and strict_equal(eager_out, comp_out)
                        kind = "gradient_contract"
                    elif comp_grads is None:
                        equal, kind = False, "shape"
                    else:
                        equal = strict_equal(eager_grads, comp_grads)
                        kind = "" if equal else diff_kind(eager_grads, comp_grads)
                    self._record(mismatches, tag, idx, inp, kwargs, equal, kind)
        if not mismatches:
            self._require_kernel(tested, "no differentiable sample")
        return mismatches


instantiate_device_type_tests(PointwiseStrictNumericsTest, globals(), only_for="cuda")


if directory := POINTWISE_COVERAGE_DIR:
    write_manifest(
        directory,
        globals().get("PointwiseStrictNumericsTestCUDA"),
        {
            "all_samples": ALL_SAMPLES,
            "sample_mode": "full" if ALL_SAMPLES else "compact",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_capability": torch.cuda.get_device_capability()
            if torch.cuda.is_available()
            else None,
            "strict_config": POINTWISE_STRICT_CFG,
            "selected_opinfo_ids": [_op_id(op) for op in POINTWISE_OPS],
        },
    )


if __name__ == "__main__":
    run_tests()
