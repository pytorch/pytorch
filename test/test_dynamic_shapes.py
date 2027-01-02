# Owner(s): ["oncall: jit"]
# ruff: noqa: F841
import contextlib
import copy
import functools
import itertools
import math
import operator
import unittest
import weakref
from unittest import mock

import numpy as np
import sympy

import torch
import torch.fx
import torch.nn.functional as F
from torch import sym_int, SymBool, SymFloat, SymInt
from torch._C import _disabled_torch_function_impl
from torch._dynamo.testing import (
    AotEagerAndRecordGraphs,
    CompileCounter,
    CompileCounterWithBackend,
)
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import fresh_cache
from torch.fx.experimental import sym_node
from torch.fx.experimental._size_hinting import consistent_hints, ConsistentHintState
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.sym_node import method_to_operator, SymNode, to_node
from torch.fx.experimental.symbolic_shapes import (
    _axiom_free_symbols,
    _constrain_range_for_size,
    _iterate_exprs,
    canonicalize_bool_expr,
    DimConstraints,
    DimDynamic,
    expect_true,
    free_symbols,
    guard_bool,
    guard_float,
    guard_int,
    guard_size_oblivious,
    guarding_hint_or_throw,
    GuardOnDataDependentSymNode,
    has_free_symbols,
    is_symbolic,
    rebind_unbacked,
    ShapeEnv,
    StatelessSymbolicContext,
    statically_known_false,
    statically_known_true,
    sym_or,
    SYMPY_INTERP,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_dtype import all_types_and
from torch.testing._internal.common_utils import (
    decorateIf,
    expectedIfCppFakeTensor,
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_LINUX,
    IS_MACOS,
    IS_WINDOWS,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TEST_WITH_ASAN,
    TEST_WITH_ROCM,
    TEST_WITH_SLOW,
    TestCase,
)
from torch.testing._internal.logging_utils import logs_to_string
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._sympy.functions import (
    CleanDiv,
    FloatTrueDiv,
    FloorDiv,
    IsNonOverlappingAndDenseIndicator,
    Max,
    Min,
    Mod,
    OpaqueUnaryFn_sqrt,
    PythonMod,
    ToFloat,
)
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.singleton_int import SingletonInt
from torch.utils._sympy.symbol import make_symbol, SymT
from torch.utils._sympy.value_ranges import ValueRangeError, ValueRanges


aten = torch.ops.aten

meta_funcs = {}


def register_meta(op):
    def decorator(f):
        def add_func(op):
            meta_funcs[op] = f

        pytree.tree_map_(add_func, op)
        return f

    return decorator


@register_meta([aten.add.Tensor, aten.sub.Tensor])
def binary_meta(a, b):
    return a.new_empty(a.shape)


@register_meta(aten.cat.default)
def cat_meta(tensors, dim=0):
    concat_length = 0
    shape = tensors[0].shape
    for tensor in tensors:
        for idx, (common_length, length) in enumerate(zip(shape, tensor.shape)):
            if idx == dim:
                concat_length = concat_length + length
            else:
                if length != common_length:
                    raise AssertionError(
                        f"length mismatch: {length} != {common_length}"
                    )
    new_shape = list(shape)
    new_shape[dim] = concat_length
    return tensors[0].new_empty(new_shape)


@register_meta([aten.narrow_copy.default])
def narrow_copy_symint_meta(a, dim, start, length, **kwargs):
    shape = []
    for i, x in enumerate(a.shape):
        if i == dim:
            shape.append(length)
        else:
            shape.append(x)
    return a.new_empty(tuple(shape))


@register_meta([aten.expand.default])
def expand_symint_meta(a, size, implicit=False):
    return a.new_empty(size)


def create_contiguous(shape):
    strides = [1]
    for dim in reversed(shape[:-1]):
        strides.append(dim * strides[-1])
    return list(reversed(strides))


class FakeSymbolicTensor(torch.Tensor):
    @staticmethod
    def __new__(
        cls,
        sym_shape,
        sym_strides,
        dtype,
        layout,
        requires_grad,
        device,
        storage_offset=0,
    ):
        # TODO: this is wrong in general
        sym_stride = create_contiguous(sym_shape)
        r = torch.Tensor._make_wrapper_subclass(
            cls,
            sym_shape,
            sym_stride,
            storage_offset,
            dtype=dtype,
            layout=layout,
            requires_grad=requires_grad,
            device=device,
        )
        return r

    __torch_function__ = _disabled_torch_function_impl

    def new_empty(self, shape):
        return FakeSymbolicTensor(
            shape, None, self.dtype, self.layout, self.requires_grad, self.device
        )

    @classmethod
    def __torch_dispatch__(cls, func_overload, types, args=(), kwargs=None):
        if func_overload in meta_funcs:
            return meta_funcs[func_overload](*args, **kwargs)

        if func_overload == torch.ops.aten.new_empty.default:
            self = args[0]
            shape = args[1]
            return FakeSymbolicTensor(
                shape,
                self.stride(),
                self.dtype,
                self.layout,
                self.requires_grad,
                self.device,
            )

        raise RuntimeError(f"operator {func_overload} not supported")


def create_symbolic_tensor(name, arg, shape_env, source=None, dynamic_dims=None):
    from torch._dynamo.source import ConstantSource

    if source is None:
        source = ConstantSource(name)
    constraint_dims = [None] * arg.dim()
    if dynamic_dims is None:
        dynamic_dims = [DimDynamic.DUCK] * arg.dim()
    (
        sym_shapes,
        sym_strides,
        sym_storage_offset,
    ) = shape_env.create_symbolic_sizes_strides_storage_offset(
        arg,
        source=source,
        symbolic_context=StatelessSymbolicContext(
            dynamic_sizes=dynamic_dims, constraint_sizes=constraint_dims
        ),
    )
    return FakeSymbolicTensor(
        sym_shapes,
        sym_strides,
        arg.dtype,
        arg.layout,
        arg.requires_grad,
        arg.device,
        sym_storage_offset,
    )


def create_fake_tensor_with_dynamic_size(x, shape_env, dynamic_sizes, dynamic_strides):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(shape_env=shape_env) as fake_mode:
        return fake_mode.from_tensor(
            x,
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=dynamic_sizes,
                dynamic_strides=dynamic_strides,
            ),
        )


def create_symtype(cls, pytype, shape_env, val, duck=True, **kwargs):
    from torch._dynamo.source import ConstantSource

    symbol = shape_env.create_symbol(
        val,
        source=ConstantSource(f"__testing_only{len(shape_env.backed_var_to_val)}"),
        dynamic_dim=DimDynamic.DUCK if duck else DimDynamic.DYNAMIC,
        constraint_dim=None,
        **kwargs,
    )
    return cls(SymNode(symbol, shape_env, pytype, hint=val))


# TODO: default duck to False
def create_symint(shape_env, i: int, duck=True, **kwargs) -> SymInt:
    return create_symtype(SymInt, int, shape_env, i, duck=duck, **kwargs)


def create_symbool(shape_env, b: bool) -> SymBool:
    return create_symtype(SymBool, bool, shape_env, b)


def create_symfloat(shape_env, f: float) -> SymFloat:
    return create_symtype(SymFloat, float, shape_env, f)


@skipIfTorchDynamo(
    "Creating ShapeEnv fails for confusing reasons (also we never expect dynamo to see code like this)"
)
class TestPySymInt(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_symint_array_ref_error_message(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 3, duck=False)

        with self.assertRaisesRegex(
            RuntimeError,
            "SymIntArrayRef expected to contain only concrete integers.*"
            "Found symbolic SymInt at index 0: s[0-9]+ in SymIntArrayRef "
            r"\[s[0-9]+, 5, 10\].*"
            "FakeTensorMode.*SymInt support.*Python dispatcher.*"
            "specialize or guard",
        ):
            torch.empty((s0, 5, 10))

    def test_arith_ops(self):
        shape_env = ShapeEnv()
        symints = []
        for i in range(2, 5):
            symints.append((i, create_symint(shape_env, i)))

        ops = [
            operator.add,
            operator.sub,
            operator.floordiv,
            operator.mul,
            operator.mod,
        ]

        for op in ops:
            for args in itertools.permutations(symints, 2):
                if not isinstance(args[0][1], int) and (
                    (op != operator.mod or op != operator.floordiv) and args[1][0] != 0
                ):
                    self.assertTrue(
                        op(args[0][1], args[1][1]) == op(args[0][0], args[1][0])
                    )

    def test_reverse_arith_ops(self):
        shape_env = ShapeEnv()

        a = create_symint(shape_env, 2)
        self.assertTrue(5 // a == 5 // 2)

        a = create_symint(shape_env, 2)
        self.assertTrue(5 * a == 5 * 2)

    def test_sympify_symint(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 2)
        self.assertIs(sympy.sympify(a), a.node.expr)
        b = create_symfloat(shape_env, 3.0)
        self.assertIs(sympy.sympify(b), b.node.expr)
        c = create_symbool(shape_env, True)
        self.assertIs(sympy.sympify(c), c.node.expr)

    def test_roundtrip(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5, 4, 3), shape_env)

        self.assertTrue(not isinstance(x.shape[0], SymNode))
        self.assertTrue(isinstance(x.shape[0], SymInt))

        self.assertTrue(x.shape[0] == 5)
        self.assertTrue(x.shape[1] == 4)
        self.assertTrue(x.shape[2], 3)

        self.assertTrue(x.size()[0], 5)
        self.assertTrue(x.size()[1], 4)
        # Should be simplifiable to an integer.
        # Ref: https://github.com/pytorch/pytorch/pull/107492
        self.assertTrue(isinstance(x.size()[1], SymInt))
        self.assertTrue(
            isinstance(x.size()[1].node.maybe_as_int(), int)
        )  # due to guard above
        self.assertTrue(x.size()[2] == 3)

        self.assertTrue(x.size(0) == 5)
        self.assertTrue(x.size(1) == 4)
        self.assertTrue(x.size(2) == 3)
        self.assertTrue(isinstance(x.size(2), SymInt))
        self.assertTrue(isinstance(x.size(2).node.maybe_as_int(), int))

        y = create_symbolic_tensor("y", torch.randn(5, 4, 3)[1:], shape_env)
        self.assertTrue(isinstance(y.storage_offset(), SymInt))
        self.assertTrue(y.storage_offset() == 12)

    def test_binary(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5, 4, 3), shape_env)
        y = create_symbolic_tensor("y", torch.randn(5, 4, 3), shape_env)

        z = x + y
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

        # broadcasting
        y = create_symbolic_tensor("y2", torch.randn(1, 4, 1), shape_env)
        z = x + y
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

    def test_symint_args(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5, 4, 3), shape_env)
        y = create_symbolic_tensor("y", torch.randn(5, 4, 1), shape_env)
        LAST_DIM = 2
        z = x.narrow_copy(LAST_DIM, 0, y.shape[LAST_DIM])
        self.assertTrue(z.shape[2] == y.shape[2])

        # arithmetic expr with two symints
        z = x.narrow_copy(LAST_DIM, 0, x.shape[LAST_DIM] - y.shape[LAST_DIM])
        self.assertTrue(z.shape[2] == 2)

        # arithmetic expr with a symint and python int
        z = x.narrow_copy(LAST_DIM, 0, x.shape[LAST_DIM] - 1)
        self.assertTrue(z.shape[2] == 2)

    def test_symint_vargs(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5, 4, 3), shape_env)
        y = create_symbolic_tensor("y", torch.randn(1, 4, 1), shape_env)

        # varargs
        z = y.expand(x.shape[0], y.shape[1], x.shape[2])
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

        # shape list
        z = y.expand((x.shape[0], y.shape[1], x.shape[2]))
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

        # mixed python symints and ints
        z = y.expand(x.shape[0], y.shape[1], 3)
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

        # mixed python symints and ints in a list
        z = y.expand((x.shape[0], y.shape[1], 3))
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

        # mixed python symints and ints
        z = y.expand(5, y.shape[1], x.shape[2])
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

        # mixed python ints and symints in a list
        z = y.expand((5, y.shape[1], x.shape[2]))
        self.assertTrue(z.shape[0] == 5)
        self.assertTrue(z.shape[1] == 4)
        self.assertTrue(z.shape[2] == 3)

        z = y.expand((y.shape[1],))
        z = y.expand(y.shape[1])

    def test_symint_bitwise_and(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 0b1100)
        b0 = create_symint(shape_env, 0b1010)
        res_and = a0 & b0
        self.assertEqual(res_and, 0b1000)
        self.assertIsInstance(res_and, torch.SymInt, msg=type(res_and))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]), """Eq(BitwiseFn_bitwise_and(s97, s26), 8)"""
        )

        a1 = create_symint(shape_env, 3)
        b1 = create_symbool(shape_env, True)
        self.assertEqual(a1 & b1, 1)

        a2 = create_symint(shape_env, 0b1100)
        self.assertEqual(a2 & 0b1010, 0b1000)

        a3 = create_symbool(shape_env, True)
        b3 = create_symbool(shape_env, True)
        self.assertEqual(a3 & b3, True)

    def test_symint_bitwise_or(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 0b1100)
        b0 = create_symint(shape_env, 0b1010)
        res_or = a0 | b0
        self.assertEqual(res_or, 0b1110)
        self.assertIsInstance(res_or, torch.SymInt, msg=type(res_or))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]), """Eq(BitwiseFn_bitwise_or(s97, s26), 14)"""
        )

    def test_symint_bitwise_xor(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 0b1100)
        b0 = create_symint(shape_env, 0b1010)
        res_xor = a0 ^ b0
        self.assertEqual(res_xor, 0b0110)
        self.assertIsInstance(res_xor, torch.SymInt, msg=type(res_xor))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]), """Eq(BitwiseFn_bitwise_xor(s97, s26), 6)"""
        )

    def test_stride(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5, 5), shape_env)
        self.assertIsInstance(x.stride()[0], SymInt)

    def test_size_expressions(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5), shape_env)
        expand_x = x.expand(x.shape[0], x.shape[0])
        if expand_x.shape[0] > 3:
            result = expand_x + expand_x
        else:
            result = expand_x + expand_x

        gt_op = shape_env.guards[-1].expr
        self.assertTrue(isinstance(gt_op, sympy.core.relational.StrictGreaterThan))
        self.assertTrue(str(x.shape[0]), str(gt_op.args[0]))
        self.assertTrue(str(expand_x.shape[1]), str(x.shape[0]))
        self.assertTrue(str(expand_x.shape[1]), str(result.shape[0]))
        self.assertEqual(len(shape_env.guards[-1]), 2)

    def test_floordiv_static(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 8)
        # This was extracted from
        # python test/inductor/test_cuda_cpp_wrapper.py -k
        # DynamicShapesCudaWrapperCudaTests.test_insignificant_strides_cuda_dynamic_shapes_cuda_wrapper
        bool(s0 % 2 == 0)
        bool(s0 % (s0 // 2) == 0)
        bool(2 * (s0 // 2) == s0)
        self.assertTrue(statically_known_true(s0 // (s0 // 2) == 2))

    def test_numel(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5), shape_env)
        self.assertIsInstance(x.numel(), torch.SymInt)
        self.assertIsInstance(torch.numel(x), torch.SymInt)

        x = torch.rand(3, 3)
        self.assertIsInstance(x.numel(), int)
        self.assertIsInstance(torch.numel(x), int)

    def test_int_to_float(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5), shape_env)
        r = torch.sym_float(x.shape[0])
        self.assertIsInstance(r, torch.SymFloat, msg=type(r))

    def test_aten_ops(self):
        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x", torch.randn(5), shape_env)
        torch.ops.aten.narrow_copy.default(x, 0, 0, x.shape[0])

        shape_env = ShapeEnv()
        x = create_symbolic_tensor("x2", torch.randn(5, 4, 3), shape_env)
        torch.ops.aten.expand.default(x, [x.shape[0], x.shape[1], x.shape[2]])

    def test_fx_trace_intlist(self):
        class CustomModule(torch.nn.Module):
            def forward(self, x):
                bs, c, h, w = x.shape
                return F.pad(x, (0, w % 2, 0, h % 2, 0, 0))

        m = CustomModule()
        x = torch.rand(1, 3, 4, 4)
        # should not TypeError: pad(): argument 'pad' (position 2) must be
        # tuple of ints, not tuple
        torch.fx.symbolic_trace(m)

    def test_meta_symint(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 2)
        r = torch.empty(a0, device="meta")
        self.assertIsInstance(r.shape[0], SymInt)

    def test_hash_size(self):
        # See issue #168254
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 2)
        r = torch.empty(a0, device="meta")
        self.assertRaises(TypeError, lambda: hash(r.shape))

    def test_guard_int(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 2)
        self.assertEqual(guard_int(a0), 2)
        self.assertExpectedInline(str(shape_env.guards[0][0]), """Eq(s97, 2)""")

    def test_sym_sum(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 2)
        s1 = create_symint(shape_env, 3)
        s2 = create_symint(shape_env, 4)
        self.assertEqual(
            (s0 + s1 + s2).node.expr, torch.sym_sum([s0, s1, s2]).node.expr
        )

    def test_prefer_deferred_runtime_assertions_over_guards(self):
        shape_env = ShapeEnv(prefer_deferred_runtime_asserts_over_guards=True)
        s0 = create_symint(shape_env, 2)
        self.assertEqual(guard_int(s0), 2)
        self.assertExpectedInline(str(shape_env.guards[0][0]), """Eq(s97, 2)""")

        shape_env = ShapeEnv(prefer_deferred_runtime_asserts_over_guards=True)
        s0 = create_symint(shape_env, 2)
        self.assertTrue(expect_true(s0 == 2))
        self.assertEqual(len(shape_env.guards), 0)
        self.assertExpectedInline(
            str([ra.expr for ra in shape_env.deferred_runtime_asserts[None]]),
            """[Eq(s97, 2)]""",
        )

    def test_sym_int(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 5)
        r = sym_int(a0)
        self.assertEqual(r, 5)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(str(shape_env.guards[0][0]), """Eq(s97, 5)""")

        a1 = create_symint(shape_env, 7)
        r = sym_int(a1 / 2)
        self.assertEqual(guard_int(r), 3)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[1][0]), """Eq(TruncToInt(IntTrueDiv(s26, 2)), 3)"""
        )

        a3 = create_symint(shape_env, 3)
        r = sym_int(2.0 * torch.sym_float(a3))
        self.assertEqual(guard_int(r), 6)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[2][0]), """Eq(TruncToInt(2.0*ToFloat(s57)), 6)"""
        )

    def test_sym_log2(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 4)
        r = torch._sym_log2(a0)
        self.assertEqual(r, 2.0)
        self.assertIsInstance(r, torch.SymFloat, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]), """Eq(OpaqueUnaryFn_log2(ToFloat(s97)), 2.0)"""
        )

    def test_sym_sqrt(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 4)
        r = torch._sym_sqrt(a0)
        self.assertEqual(r, 2)
        self.assertIsInstance(r, torch.SymFloat, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]), """Eq(OpaqueUnaryFn_sqrt(ToFloat(s97)), 2.0)"""
        )

    def test_evaluate_expr_float_without_hint(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 64).node.expr
        scale = FloatTrueDiv(1.0, OpaqueUnaryFn_sqrt(ToFloat(s0)))
        self.assertEqual(shape_env.guarding_hint_or_throw(scale), 0.125)
        self.assertEqual(shape_env.evaluate_expr(scale), 0.125)
        self.assertExpectedInline(
            str(shape_env.guards[0][0]),
            """Eq(FloatTrueDiv(1.0, OpaqueUnaryFn_sqrt(ToFloat(s97))), 0.125)""",
        )

    @parametrize("hint", (None, 0.125))
    def test_guarding_hint_or_throw_float(self, hint):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 64).node.expr
        expr = FloatTrueDiv(1.0, OpaqueUnaryFn_sqrt(ToFloat(s0)))
        value = SymFloat(SymNode(expr, shape_env, float, hint=hint))
        self.assertEqual(guarding_hint_or_throw(value), 0.125)
        self.assertEqual(guarding_hint_or_throw(value.node), 0.125)
        self.assertEqual(guarding_hint_or_throw(0.125), 0.125)

    @parametrize("numerator", (1.0, 64.0))
    def test_guarding_hint_or_throw_float_does_not_cache_hint(self, numerator):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 64).node.expr
        expr = FloatTrueDiv(numerator, OpaqueUnaryFn_sqrt(ToFloat(s0)))
        node = SymNode(expr, shape_env, float, hint=sym_node._NO_HINT)
        self.assertIsNone(node.hint)
        for value in (SymFloat(node), node):
            hint = guarding_hint_or_throw(value)
            self.assertEqual(hint, numerator / 8.0)
            self.assertIsInstance(hint, float)
            self.assertIsNone(node.hint)

    def test_sym_floor(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 5)
        r = math.floor(a0 / 2)
        self.assertEqual(r, 2)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]),
            """Eq(FloorToInt(IntTrueDiv(s97, 2)), 2)""",
        )
        r = math.floor(3.0 * a0)
        self.assertEqual(r, 15)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[1][0]),
            """Eq(FloorToInt(3.0*ToFloat(s97)), 15)""",
        )

    def test_sym_trunc(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 5)
        r = math.trunc(a0 / 2)
        self.assertEqual(r, 2)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]), """Eq(TruncToInt(IntTrueDiv(s97, 2)), 2)"""
        )
        r = torch.sym_int(torch.sym_sqrt(a0))
        self.assertEqual(r, 2)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[1][0]),
            """Eq(TruncToInt(OpaqueUnaryFn_sqrt(ToFloat(s97))), 2)""",
        )

        a1 = create_symint(shape_env, 7)
        r = math.trunc(a1 / 1)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertEqual(r.node.expr, a1.node.expr)

    def test_sym_ceil(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 5)
        r = math.ceil(a0 / 2)
        self.assertEqual(r, 3)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]),
            """Eq(CeilToInt(IntTrueDiv(s97, 2)), 3)""",
        )
        r1 = 3.0 * a0
        r = math.floor(r1)
        self.assertEqual(r, 15)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertExpectedInline(
            str(shape_env.guards[1][0]),
            """Eq(FloorToInt(3.0*ToFloat(s97)), 15)""",
        )

    def test_sym_int_round(self):
        # round(SymInt, ndigits) must follow int.__round__: identity for
        # ndigits None or >= 0, and half-to-even rounding to a multiple of
        # 10 ** -ndigits for negative ndigits. See #198064.
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 25)
        for ndigits in (None, 0, 3):
            r = round(a0, ndigits) if ndigits is not None else round(a0)
            self.assertIsInstance(r, torch.SymInt, msg=type(r))
            self.assertEqual(r.node.expr, a0.node.expr)

        r = round(a0, -1)
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        # Rounding is expressed with floordiv/mod only: no guards are added.
        self.assertEqual(len(shape_env.guards), 0)
        self.assertEqual(r, 20)

        # A symbolic ndigits is specialized, and non-integers are rejected.
        r = round(a0, create_symint(shape_env, -1, duck=False, positive=None))
        self.assertIsInstance(r, torch.SymInt, msg=type(r))
        self.assertEqual(r, 20)
        with self.assertRaises(TypeError):
            round(a0, 1.5)

        hints = (0, 4, 5, 6, 14, 15, 16, 25, 35, 99, 105, 1250, 1350)
        hints += (-5, -15, -25, -1250)
        for hint in hints:
            for ndigits in (-1, -2, -3):
                shape_env = ShapeEnv()
                a1 = create_symint(shape_env, hint, duck=False, positive=None)
                r = round(a1, ndigits)
                self.assertIsInstance(r, torch.SymInt, msg=type(r))
                self.assertEqual(int(r), round(hint, ndigits), msg=(hint, ndigits))

    def test_sym_ite(self):
        shape_env = ShapeEnv()
        t = create_symint(shape_env, 5)
        f = create_symint(shape_env, 4)
        b1 = True
        r1 = torch.sym_ite(b1, t, f)
        self.assertTrue(r1 is t)
        b2 = False
        r2 = torch.sym_ite(b2, t, f)
        self.assertTrue(r2 is f)
        b3 = t == 5
        r3 = torch.sym_ite(b3, t, f)
        self.assertEqual(len(shape_env.guards), 0)
        self.assertEqual(r3, 5)
        self.assertEqual(type(t), type(r3))
        self.assertExpectedInline(
            str(shape_env.guards[0][0]),
            """Eq(Piecewise((s97, Eq(s97, 5)), (s26, True)), 5)""",
        )
        b4 = f == 5
        r4 = torch.sym_ite(b4, t, f)
        self.assertEqual(len(shape_env.guards), 1)
        self.assertEqual(r4, 4)
        self.assertEqual(type(f), type(r4))
        self.assertExpectedInline(
            str(shape_env.guards[1][0]),
            """Eq(Piecewise((s97, Eq(s26, 5)), (s26, True)), 4)""",
        )

    def test_tracing_sym_ite(self):
        def f(x):
            b = x.shape[0] == 5
            ret = torch.sym_ite(b, x.shape[0], x.shape[1])
            return ret

        gm = make_fx(f, tracing_mode="symbolic")(torch.ones(4, 5))
        self.assertEqual(len(gm.shape_env.guards), 0)
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, x_1):
    sym_size_int = torch.ops.aten.sym_size.int(x_1, 0)
    eq = sym_size_int == 5
    sym_size_int_1 = torch.ops.aten.sym_size.int(x_1, 1);  x_1 = None
    sym_ite = torch.sym_ite(eq, sym_size_int, sym_size_int_1);  eq = sym_size_int = sym_size_int_1 = None
    return sym_ite""",
        )
        r1 = gm(torch.ones(4, 5))
        self.assertIsInstance(r1, int)
        self.assertEqual(r1, 5)
        r2 = gm(torch.ones(5, 4))
        self.assertIsInstance(r2, int)
        self.assertEqual(r2, 5)

    def test_int_conversion(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 2)
        int(a0)
        self.assertExpectedInline(str(shape_env.guards[0][0]), """Eq(s97, 2)""")

    def test_data_dependent_guard(self):
        shape_env = ShapeEnv()
        s0 = shape_env.create_unbacked_symint()
        self.assertRaises(GuardOnDataDependentSymNode, lambda: bool(s0 == 0))

    def test_data_dependent_guard_propagate_real_tensors(self):
        shape_env = ShapeEnv()
        s0 = shape_env.create_unbacked_symint()
        shape_env.set_real_tensor_prop_unbacked_vals(s0.node.expr, 0)
        self.assertEqual(bool(s0 == 0), True)

    def test_expect_true_basic(self):
        shape_env = ShapeEnv()
        i0 = shape_env.create_unbacked_symint()
        i0_sym = i0.node.expr
        # This doesn't error
        self.assertTrue(expect_true(i0 == 0))
        # This generates a deferred runtime assert via replacement
        self.assertEqual(shape_env.replacements[i0_sym], 0)
        # After expecting true, guards now resolve given the runtime assert
        bool(i0 == 0)

    def test_expect_true_with_s0(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 5)
        i0 = shape_env.create_unbacked_symint()
        self.assertTrue(expect_true(i0 < s0))
        self.assertExpectedInline(
            str([ra.expr for ra in shape_env.deferred_runtime_asserts[i0.node.expr]]),
            """[u0 < s97]""",
        )
        self.assertTrue(i0 < s0)
        self.assertTrue(i0 != s0)
        self.assertFalse(i0 > s0)
        self.assertFalse(i0 >= s0)

    def test_unbacked_symbool_eq_expect_true(self):
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symbool()
        b = shape_env.create_unbacked_symbool()

        expr = a == b

        self.assertIsInstance(expr, torch.SymBool)
        self.assertExpectedInline(str(expr.node.expr), """Eq(Eq(u0, 1), Eq(u1, 1))""")
        self.assertTrue(expect_true(expr))
        self.assertExpectedInline(
            str(
                {
                    symbol: [ra.expr for ra in runtime_asserts]
                    for symbol, runtime_asserts in shape_env.deferred_runtime_asserts.items()
                }
            ),
            """{u1: [Eq(Eq(u0, 1), Eq(u1, 1))]}""",
        )

        implications = [
            implication for implication, _ in shape_env.get_implications(expr.node.expr)
        ]
        self.assertExpectedInline(
            "\n".join(sorted(str(i) for i in implications)),
            """\
Eq(Eq(u0, 1), Eq(u1, 1))
Eq(Eq(u1, 1), Eq(u0, 1))
Eq(u0, 1) < Eq(u1, 1)
Eq(u0, 1) <= Eq(u1, 1)
Eq(u1, 1) < Eq(u0, 1)
Eq(u1, 1) <= Eq(u0, 1)
Ne(Eq(u0, 1), Eq(u1, 1))
Ne(Eq(u1, 1), Eq(u0, 1))""",
        )
        self.assertFalse(any(i.has(sympy.Gt, sympy.Ge) for i in implications))
        self.assertTrue(all(i == canonicalize_bool_expr(i) for i in implications))

    def test_canonicalize_bool_expr_constant_difference(self):
        # sympy leaves relations between bitwise expressions unevaluated, so
        # canonicalize_bool_expr moves everything to one side and leaves a
        # constant there. It must keep the sign and the zero of that constant.
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 5)
        x = (s0 & 3).node.expr
        cases = [
            sympy.Lt(x, x, evaluate=False),
            sympy.Gt(x, x, evaluate=False),
            sympy.Le(x, x - 1),
            sympy.Lt(x + 3, x),
            sympy.Ge(x, x + 2),
            sympy.Le(x, x, evaluate=False),
            sympy.Lt(x, x + 1),
            sympy.Eq(x, x, evaluate=False),
            sympy.Ne(x, x, evaluate=False),
        ]
        for rel in cases:
            canon = canonicalize_bool_expr(rel)
            self.assertEqual(canon.free_symbols, set())
            expected = rel.xreplace({s0.node.expr: sympy.Integer(5)})
            self.assertEqual(canon.func(*canon.args), expected, msg=str(rel))

        self.assertFalse(guard_bool((s0 & 3) < (s0 & 3)))
        self.assertFalse(guard_bool((s0 | 1) + 2 <= (s0 | 1)))
        self.assertTrue(guard_bool((s0 & 3) <= (s0 & 3)))

    def test_expect_true_prefer_later(self):
        shape_env = ShapeEnv()
        i0 = shape_env.create_unbacked_symint()
        i1 = shape_env.create_unbacked_symint()
        i1_sym = i1.node.expr
        self.assertTrue(expect_true(i0 + i1 == 10))
        # Importantly, this is put in i1, not i0!
        self.assertExpectedInline(
            str([ra.expr for ra in shape_env.deferred_runtime_asserts[i1_sym]]),
            """[Eq(u0 + u1, 10)]""",
        )
        self.assertTrue(i0 + i1 == 10)
        # NB: We currently don't support deriving that we can substitute
        # i0 + i1 with 10; maybe we should, but this means our rewriting
        # system is no longer confluent (it's probably OK though, because
        # you're unlikely to get other equalities like this on the
        # unbacked SymInts.)

    def test_unbacked_substitution(self):
        shape_env = ShapeEnv()
        i0 = shape_env.create_unbacked_symint()
        i1 = shape_env.create_unbacked_symint()
        _constrain_range_for_size(i0)
        _constrain_range_for_size(i1)
        self.assertTrue(expect_true(i0 == i1 * 4))
        self.assertExpectedInline(str(i0), """u0""")

        i2 = shape_env.create_unbacked_symint()
        i3 = shape_env.create_unbacked_symint()
        _constrain_range_for_size(i2)
        _constrain_range_for_size(i3)
        self.assertTrue(expect_true(i2 * 4 == i3))
        self.assertExpectedInline(str(i3), """u3""")

    def test_unbacked_size_range_refines_to_zero_one(self):
        shape_env = ShapeEnv()
        i0 = shape_env.create_unbacked_symint()
        symbol = i0.node.expr
        _constrain_range_for_size(i0)
        self.assertTrue(expect_true(i0 <= 1))
        self.assertEqual(shape_env.var_to_range[symbol], ValueRanges(0, 1))

    def test_unbacked_size_replaced_by_zero_one(self):
        for value in (0, 1):
            with self.subTest(value=value):
                shape_env = ShapeEnv()
                i0 = shape_env.create_unbacked_symint()
                symbol = i0.node.expr
                _constrain_range_for_size(i0)
                self.assertTrue(expect_true(i0 == value))
                self.assertEqual(shape_env.replacements[symbol], sympy.Integer(value))
                self.assertEqual(
                    shape_env.var_to_range[symbol], ValueRanges(value, value)
                )

    def test_rename_unbacked_to_unifies_unbacked_dest(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint().node.expr
        new = shape_env.create_unbacked_symint().node.expr
        dest = shape_env.create_unbacked_symint().node.expr
        shape_env._set_replacement(orig, dest, "test-setup")
        shape_env._rename_unbacked_to(orig, new)
        self.assertEqual(shape_env.replacements[orig], new)
        self.assertEqual(shape_env.replacements[new], dest)

    def test_rename_unbacked_to_raises_on_disjoint_ranges(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint()
        new = shape_env.create_unbacked_symint()
        dest = shape_env.create_unbacked_symint()
        _constrain_range_for_size(dest, min=0, max=5)
        _constrain_range_for_size(new, min=10, max=20)
        shape_env._set_replacement(orig.node.expr, dest.node.expr, "test-setup")
        with self.assertRaises(ValueRangeError):
            shape_env._rename_unbacked_to(orig.node.expr, new.node.expr)

    def test_rename_unbacked_to_preserves_existing_backed_replacement(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint().node.expr
        new = shape_env.create_unbacked_symint().node.expr
        dest = shape_env.create_unbacked_symint().node.expr
        backed = create_symint(shape_env, 4).node.expr
        shape_env._set_replacement(new, backed, "test-setup")
        shape_env._set_replacement(orig, dest, "test-setup")
        shape_env._rename_unbacked_to(orig, new)
        self.assertEqual(shape_env.replacements[orig], new)
        self.assertEqual(shape_env.replacements[new], backed)
        self.assertEqual(shape_env.replacements[dest], backed)

    def test_rename_unbacked_to_unifies_existing_unbacked(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint().node.expr
        new = shape_env.create_unbacked_symint().node.expr
        dest = shape_env.create_unbacked_symint().node.expr
        other = shape_env.create_unbacked_symint().node.expr
        shape_env._set_replacement(new, other, "test-setup")
        shape_env._set_replacement(orig, dest, "test-setup")
        shape_env._rename_unbacked_to(orig, new)
        self.assertEqual(shape_env.replacements[orig], new)
        self.assertEqual(shape_env.replacements[new], dest)
        self.assertEqual(shape_env.replacements[other], dest)

    def test_rename_unbacked_to_preserves_transitive_backed_replacement(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint().node.expr
        new = shape_env.create_unbacked_symint().node.expr
        other = shape_env.create_unbacked_symint().node.expr
        dest = shape_env.create_unbacked_symint().node.expr
        backed = create_symint(shape_env, 4).node.expr
        shape_env._set_replacement(other, backed, "test-setup")
        shape_env._set_replacement(new, other, "test-setup")
        shape_env._set_replacement(orig, dest, "test-setup")
        shape_env._rename_unbacked_to(orig, new)
        self.assertEqual(shape_env._find(new), backed)
        self.assertEqual(shape_env.replacements[other], backed)
        self.assertEqual(shape_env.replacements[dest], backed)

    def test_rename_unbacked_to_unifies_unbacked_alias_onto_backed_dest(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint().node.expr
        new = shape_env.create_unbacked_symint().node.expr
        alias = shape_env.create_unbacked_symint().node.expr
        backed_dest = create_symint(shape_env, 4).node.expr
        shape_env._set_replacement(new, alias, "test-setup")
        shape_env._set_replacement(orig, backed_dest, "test-setup")
        shape_env._rename_unbacked_to(orig, new)
        self.assertEqual(shape_env._find(orig), backed_dest)
        self.assertEqual(shape_env._find(new), backed_dest)
        self.assertEqual(shape_env._find(alias), backed_dest)

    def test_rename_unbacked_to_skips_range_widening_alias(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint()
        new = shape_env.create_unbacked_symint()
        alias = shape_env.create_unbacked_symint()
        dest = shape_env.create_unbacked_symint()
        _constrain_range_for_size(new, min=0, max=100)
        _constrain_range_for_size(alias, min=0, max=5)
        _constrain_range_for_size(dest, min=0, max=20)
        shape_env._set_replacement(new.node.expr, alias.node.expr, "test-setup")
        shape_env._set_replacement(orig.node.expr, dest.node.expr, "test-setup")
        shape_env._rename_unbacked_to(orig.node.expr, new.node.expr)
        self.assertEqual(shape_env._find(new.node.expr), dest.node.expr)
        self.assertEqual(shape_env._find(orig.node.expr), dest.node.expr)
        self.assertNotIn(alias.node.expr, shape_env.replacements)

    def test_rename_unbacked_to_unifies_two_backed_terminals(self):
        shape_env = ShapeEnv()
        orig = shape_env.create_unbacked_symint().node.expr
        new = shape_env.create_unbacked_symint().node.expr
        backed_dest = create_symint(shape_env, 4, duck=False).node.expr
        backed_new = create_symint(shape_env, 4, duck=False).node.expr
        shape_env._set_replacement(new, backed_new, "test-setup")
        shape_env._set_replacement(orig, backed_dest, "test-setup")
        shape_env._rename_unbacked_to(orig, new)
        self.assertEqual(shape_env.replacements[new], backed_dest)
        self.assertEqual(shape_env._find(orig), shape_env._find(new))

    def test_rename_unbacked_to_unifies_on_double_propagation(self):
        from torch._guards import detect_fake_mode
        from torch.fx.experimental.symbolic_shapes import PropagateUnbackedSymInts

        class M(torch.nn.Module):
            def forward(self, x):
                u = torch.unique(x)  # aten._unique2 -> unbacked count
                return u.sum() + x.new_zeros(u.shape[0]).sum()

        m = M()
        inp = (torch.tensor([1, 1, 2, 3, 3]),)
        ep = torch.export.export(m, inp)
        gm = ep.module()
        ph_vals = [
            n.meta["val"]
            for n in gm.graph.nodes
            if n.op == "placeholder" and "val" in n.meta
        ]
        fm = detect_fake_mode(ph_vals)
        self.assertIsNotNone(fm)
        with fm:
            PropagateUnbackedSymInts(gm).run(*ph_vals)
            PropagateUnbackedSymInts(gm).run(*ph_vals)
        # After the (previously-asserting) re-propagation, the exported program
        # still runs and matches eager.
        self.assertEqual(gm(*inp), m(*inp))

    def test_avoid_unbacked_substitution(self):
        shape_env = ShapeEnv()
        i0 = shape_env.create_unbacked_symint()
        _constrain_range_for_size(i0)
        i1 = shape_env.create_unbacked_symint()
        _constrain_range_for_size(i1)
        self.assertTrue(expect_true(i0 == 10 - i1))
        self.assertExpectedInline(str(i0), """u0""")

    def test_expect_true_double_digits(self):
        shape_env = ShapeEnv()
        ia = [shape_env.create_unbacked_symint() for _ in range(11)]  # allocate 10
        self.assertEqual(str(ia[-1]), "u10")
        self.assertTrue(expect_true(sum(ia) == 20))
        self.assertEqual(len(shape_env.deferred_runtime_asserts[ia[-1].node.expr]), 1)

    def test_expect_true_refine_range(self):
        shape_env = ShapeEnv()
        for i, rel in enumerate(
            [lambda x: x > 4, lambda x: 4 < x, lambda x: x >= 5, lambda x: 5 <= x]
        ):
            with self.subTest(f"i = {i}"):
                i0 = shape_env.create_unbacked_symint()
                self.assertTrue(expect_true(rel(i0)))
                self.assertTrue(statically_known_true(i0 != 3))
                self.assertTrue(statically_known_true(i0 != 4))
                self.assertFalse(statically_known_true(i0 != 5))
                self.assertFalse(statically_known_true(i0 != 6))
                self.assertTrue(statically_known_true(i0 > 4))
                self.assertTrue(statically_known_true(i0 >= 5))

        for i, rel in enumerate(
            [lambda x: x < 4, lambda x: 4 > x, lambda x: x <= 3, lambda x: 3 >= x]
        ):
            with self.subTest(f"i = {i}"):
                i0 = shape_env.create_unbacked_symint()
                self.assertTrue(expect_true(rel(i0)))
                self.assertFalse(statically_known_true(i0 != 2))
                self.assertFalse(statically_known_true(i0 != 3))
                self.assertTrue(statically_known_true(i0 != 4))
                self.assertTrue(statically_known_true(i0 != 5))
                self.assertTrue(statically_known_true(i0 < 4))
                self.assertTrue(statically_known_true(i0 <= 5))

    def test_guard_refine_range(self):
        shape_env = ShapeEnv()
        for i, rel in enumerate(
            [lambda x: x > 4, lambda x: 4 < x, lambda x: x >= 5, lambda x: 5 <= x]
        ):
            with self.subTest(f"i = {i}"):
                i0 = create_symint(shape_env, 10, duck=False)
                self.assertTrue(bool(rel(i0)))
                self.assertTrue(statically_known_true(i0 != 3))
                self.assertTrue(statically_known_true(i0 != 4))
                self.assertFalse(statically_known_true(i0 != 5))
                self.assertFalse(statically_known_true(i0 != 6))
                self.assertTrue(statically_known_true(i0 > 4))
                self.assertTrue(statically_known_true(i0 >= 5))

        for i, rel in enumerate(
            [lambda x: x > 4, lambda x: 4 < x, lambda x: x >= 5, lambda x: 5 <= x]
        ):
            with self.subTest(f"i = {i}"):
                i0 = create_symint(shape_env, 2, duck=False)
                self.assertFalse(bool(rel(i0)))
                self.assertFalse(statically_known_true(i0 != 3))
                self.assertFalse(statically_known_true(i0 != 4))
                self.assertTrue(statically_known_true(i0 != 5))
                self.assertTrue(statically_known_true(i0 != 6))
                self.assertTrue(statically_known_true(i0 <= 4))
                self.assertTrue(statically_known_true(i0 < 5))

        for i, rel in enumerate(
            [lambda x: x < 4, lambda x: 4 > x, lambda x: x <= 3, lambda x: 3 >= x]
        ):
            with self.subTest(f"i = {i}"):
                i0 = create_symint(shape_env, 2, duck=False)
                self.assertTrue(bool(rel(i0)))
                self.assertFalse(statically_known_true(i0 != 2))
                self.assertFalse(statically_known_true(i0 != 3))
                self.assertTrue(statically_known_true(i0 != 4))
                self.assertTrue(statically_known_true(i0 != 5))
                self.assertTrue(statically_known_true(i0 < 4))
                self.assertTrue(statically_known_true(i0 <= 3))

        for i, rel in enumerate(
            [lambda x: x < 4, lambda x: 4 > x, lambda x: x <= 3, lambda x: 3 >= x]
        ):
            with self.subTest(f"i = {i}"):
                i0 = create_symint(shape_env, 10, duck=False)
                self.assertFalse(bool(rel(i0)))
                self.assertTrue(statically_known_true(i0 != 2))
                self.assertTrue(statically_known_true(i0 != 3))
                self.assertFalse(statically_known_true(i0 != 4))
                self.assertFalse(statically_known_true(i0 != 5))
                self.assertTrue(statically_known_true(i0 >= 4))
                self.assertTrue(statically_known_true(i0 > 3))

    def test_guard_zero_product_does_not_refine_range(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 3, duck=False)
        s1 = create_symint(shape_env, 4, duck=False)
        a = (s0 - 3) // 2
        # True because 'a' is zero, whatever 's1' is.
        self.assertTrue(bool(a * ((s1 - 3) // 2) + a == 0))
        self.assertFalse(statically_known_true(s1 < 3))

    def test_guard_zero_factor_inequality_does_not_refine_range(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 4, duck=False)
        s1 = create_symint(shape_env, 4, duck=False)
        # Non-negative, but zero here.
        a = s0 % 4
        # True because 'a' is zero, whatever 's1' is.
        self.assertTrue(bool(a * ((s1 - 3) // 2) + a <= 0))
        self.assertFalse(statically_known_true(s1 < 3))

    def test_guard_solves_with_factor_non_zero_by_range(self):
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        u1 = shape_env.create_unbacked_symint()
        torch._check(u1 >= 1)
        # 'u1' is non-zero only by its range.
        torch._check(u0 * u1 == 2 * u1)
        self.assertTrue(statically_known_true(u0 == 2))

    def test_mul_int_oo_nan(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 5, duck=False)
        s1 = create_symint(shape_env, 6, duck=False)
        s2 = create_symint(shape_env, 5, duck=False)
        bool(s0 * (s1 // s0) == s2)

    def test_non_overlapping_and_dense_backed(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 5)
        r = torch.empty_strided((a0, 7), (1, a0), device="meta")
        self.assertTrue(torch.ops.aten.is_non_overlapping_and_dense.default(r))

    def test_non_overlapping_and_dense_unbacked(self):
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        cf = torch.ops.aten.is_non_overlapping_and_dense.default

        self.assertEqual(IsNonOverlappingAndDenseIndicator(u0.node.expr, 2, 2, 1), 1)
        self.assertEqual(IsNonOverlappingAndDenseIndicator(2, u0.node.expr, 1, 2), 1)
        self.assertTrue(cf(torch.empty_strided((u0, 2), (2, 1), device="meta")))
        self.assertTrue(cf(torch.empty_strided((2, u0), (1, 2), device="meta")))

        self.assertEqual(IsNonOverlappingAndDenseIndicator(u0.node.expr, 1), 1)
        self.assertEqual(IsNonOverlappingAndDenseIndicator(1, u0.node.expr), 1)
        self.assertTrue(cf(torch.empty_strided((u0,), (1,), device="meta")))
        self.assertTrue(cf(torch.empty_strided((1,), (u0,), device="meta")))

        Max = torch.sym_max
        # NB: This only works because we're able to determine this tensor is
        # contiguous. transpose(0, 1) makes it stop working
        self.assertTrue(
            cf(
                torch.empty_strided(
                    (2, 3, 1, u0),
                    (3 * Max(1, u0), Max(1, u0), Max(1, u0), 1),
                    device="meta",
                )
            )
        )

    def test_sympy_interp_is_non_overlapping_and_dense_flat_args(self):
        # SYMPY_INTERP is used as the eval() namespace for guard code strings.
        # Guard code prints IsNonOverlappingAndDenseIndicator(s0, s1, ..., st0, st1, ...)
        # with flat args, so the SYMPY_INTERP function must accept flat args.
        interp_fn = SYMPY_INTERP["IsNonOverlappingAndDenseIndicator"]

        # 1D contiguous: sizes=(5,), strides=(1,)
        self.assertEqual(interp_fn(5, 1), 1)
        # 1D non-contiguous: sizes=(5,), strides=(2,)
        self.assertEqual(interp_fn(5, 2), 0)
        # 1D single element: sizes=(1,), strides=(42,)
        self.assertEqual(interp_fn(1, 42), 1)

        # 2D contiguous: sizes=(3, 4), strides=(4, 1)
        self.assertEqual(interp_fn(3, 4, 4, 1), 1)
        # 2D non-contiguous: sizes=(3, 4), strides=(5, 1) -- gap in memory
        self.assertEqual(interp_fn(3, 4, 5, 1), 0)
        # 2D transposed but still dense: sizes=(4, 3), strides=(1, 4)
        self.assertEqual(interp_fn(4, 3, 1, 4), 1)

        # 4D contiguous (the exact scenario from the MAST job failure):
        # sizes=(2, 3, 4, 5), strides=(60, 20, 5, 1)
        self.assertEqual(interp_fn(2, 3, 4, 5, 60, 20, 5, 1), 1)
        # 4D non-contiguous:
        self.assertEqual(interp_fn(2, 3, 4, 5, 100, 20, 5, 1), 0)

    def test_sympy_interp_guard_eval_simulation(self):
        # Simulate the actual guard eval() path: guard code strings use
        # IsNonOverlappingAndDenseIndicator as a function name, and SYMPY_INTERP
        # provides the binding in the eval namespace.
        guard_code = "IsNonOverlappingAndDenseIndicator(2, 3, 4, 5, 60, 20, 5, 1) == 1"
        result = eval(guard_code, SYMPY_INTERP)  # noqa: P204
        self.assertTrue(result)

        guard_code_false = (
            "IsNonOverlappingAndDenseIndicator(2, 3, 4, 5, 100, 20, 5, 1) == 1"
        )
        result_false = eval(guard_code_false, SYMPY_INTERP)  # noqa: P204
        self.assertFalse(result_false)

    def test_prims_is_non_overlapping_and_dense_or_false(self):
        shape_env = ShapeEnv()
        cf = torch._prims_common.is_non_overlapping_and_dense_or_false

        # backed case
        a0 = create_symint(shape_env, 5)
        self.assertTrue(cf(torch.empty_strided((a0, 7), (1, a0), device="meta")))

        # unbacked
        u0 = shape_env.create_unbacked_symint()
        self.assertTrue(cf(torch.empty_strided((u0, 2), (2, 1), device="meta")))
        self.assertTrue(cf(torch.empty_strided((2, u0), (1, 2), device="meta")))
        self.assertTrue(cf(torch.empty_strided((u0,), (1,), device="meta")))
        self.assertTrue(cf(torch.empty_strided((1,), (u0,), device="meta")))

        Max = torch.sym_max
        self.assertTrue(
            cf(
                torch.empty_strided(
                    (2, 3, 1, u0),
                    (3 * Max(1, u0), Max(1, u0), Max(1, u0), 1),
                    device="meta",
                )
            )
        )
        self.assertFalse(
            cf(
                torch.empty_strided(
                    (2, 3, 1, u0),
                    (Max(1, u0), Max(1, u0), 1, 3 * Max(1, u0)),
                    device="meta",
                )
            )
        )

        # return False on arbitrary strides
        u1 = shape_env.create_unbacked_symint()
        self.assertFalse(
            cf(
                torch.empty_strided(
                    (2 * u0, u0, 1),
                    (u1, u0, u0 + u1),
                    device="meta",
                )
            )
        )
        self.assertFalse(
            cf(
                torch.empty_strided(
                    (2, 3, u0),
                    (u1, 3, 1),
                    device="meta",
                )
            )
        )

    def test_sympy_optimized_add_binary_search(self):
        import sympy

        from torch.fx.experimental.sym_node import _binary_search_insert_arg

        a = sympy.Symbol("a")
        b = sympy.Symbol("b")
        c = sympy.Symbol("c")

        args = []
        args = _binary_search_insert_arg([], b)
        self.assertEqual(args, [b])

        self.assertEqual(_binary_search_insert_arg(args, b), None)

        args = _binary_search_insert_arg(args, a)
        self.assertEqual(args, [a, b])

        self.assertEqual(_binary_search_insert_arg(args, b), None)
        self.assertEqual(_binary_search_insert_arg(args, a), None)

        args = _binary_search_insert_arg(args, c)
        self.assertEqual(args, [a, b, c])

        self.assertEqual(_binary_search_insert_arg(args, a), None)
        self.assertEqual(_binary_search_insert_arg(args, b), None)
        self.assertEqual(_binary_search_insert_arg(args, c), None)

        a1 = sympy.Symbol("a1")
        a2 = sympy.Symbol("a2")

        args = _binary_search_insert_arg(args, a1)
        self.assertEqual(args, [a, a1, b, c])

        args = _binary_search_insert_arg(args, a2)
        self.assertEqual(args, [a, a1, a2, b, c])

        c1 = sympy.Symbol("c1")
        args = _binary_search_insert_arg(args, c1)
        self.assertEqual(args, [a, a1, a2, b, c, c1])

        # insert to front
        _a = sympy.Symbol("_a")
        args = _binary_search_insert_arg(args, _a)
        self.assertEqual(args, [_a, a, a1, a2, b, c, c1])

    def test_floor_clean_div_axioms(self):
        # Test that if we add an axiom that have FloorDiv, after which the
        # shapeEnv changed such that it can be simplified it to CleanDiv, then
        # We still correctly replace CleanDiv with the axiom value of FloorDiv.
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint()

        shape_env.guard_or_defer_runtime_assert((a // 3 == 1).node.expr, " test")

        from sympy import Eq

        test1 = Eq(FloorDiv(a.node.expr, 3), 1)
        test2 = Eq(CleanDiv(a.node.expr, 3), 1)

        self.assertTrue(shape_env.evaluate_expr(test1))
        self.assertEqual(shape_env._maybe_evaluate_static(test2), None)

        # After this FloorDiv(a, 3) is simplified to CleanDiv(a, 3)
        shape_env.guard_or_defer_runtime_assert(Eq(Mod(a, 3), 0), " test")
        self.assertEqual(test2, shape_env.simplify(test1))

        self.assertTrue(shape_env.evaluate_expr(test1))
        self.assertTrue(shape_env.evaluate_expr(test2))

    def test_sympy_optimized_add(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 2)
        s1 = create_symint(shape_env, 3)
        s2 = create_symint(shape_env, 4)
        sum = s0 + s1

        self.assertTrue(sum.node._optimized_summation)

        def assert_optimized(sym):
            self.assertTrue(sym.node._optimized_summation)

        def assert_not_optimized(sym):
            self.assertFalse(getattr(sym.node, "_optimized_summation", False))

        assert_optimized(sum)

        # add duplicate symbol
        assert_not_optimized(sum + s0)

        # add constant.
        assert_not_optimized(sum + 1)

        # add new unique symbol, should maintain _optimized_summation property.
        assert_optimized(sum + s2)

        assert_optimized(s2 + sum)

        # add x + (a+b) with no  _optimized_summation on the rhs sum.
        a = create_symint(shape_env, 10)
        b = create_symint(shape_env, 11)
        two_sum = torch.sym_sum([a, b])
        assert_not_optimized(two_sum)
        assert_optimized(sum + two_sum)

        # adding two expressions of length >2 that are _optimized_summation.
        a = s0 + s1 + s2
        s3 = create_symint(shape_env, 10)
        s4 = create_symint(shape_env, 20)
        s5 = create_symint(shape_env, 30)
        b = s3 + s4 + s5
        assert_optimized(a)
        assert_optimized(b)
        assert_not_optimized(a + b)
        assert_not_optimized(b + a)
        assert_not_optimized(b + a + b)

    def test_max_of_unique_summation_opt(self):
        shape_env = ShapeEnv()
        s0 = shape_env.create_unbacked_symint()
        s1 = shape_env.create_unbacked_symint()
        s2 = shape_env.create_unbacked_symint()
        s3 = shape_env.create_unbacked_symint()
        s4 = shape_env.create_unbacked_symint()
        s5 = shape_env.create_unbacked_symint()
        s7 = shape_env.create_unbacked_symint()

        def assert_optimized(sym):
            self.assertTrue(sym.node.expr.unique_summations_symbols is not None)

        def assert_not_optimized(sym):
            getattr(sym.node.expr, "unique_summations_symbols", None)

        mx1 = torch.sym_max(s0, s1)
        assert_not_optimized(mx1)

        mx2 = torch.sym_max(s0 + s1, s2 + s3)
        assert_optimized(mx2)

        mx3 = torch.sym_max(mx2, s4 + s5)
        assert_optimized(mx3)
        assert_optimized(torch.sym_max(s4 + s5, mx2))

        assert_not_optimized(torch.sym_max(mx3, s7))
        assert_not_optimized(torch.sym_max(mx3, 10))
        assert_not_optimized(torch.sym_max(mx3, s3 + s7))
        assert_not_optimized(torch.sym_max(mx3, s7 * 2))

    def test_build_proxy_for_optimized_add(self):
        """
        Test that _build_proxy_for_sym_expr correctly handles flattened
        sympy.Add expressions with more than 2 arguments.

        When sympy.Add operations are optimized by _optimized_add
        (in torch/fx/experimental/sym_node.py), they can be flattened into a
        single Add node with 3 or more arguments (e.g., Add(s0, s1, s2)
        instead of Add(Add(s0, s1), s2)).

        _build_proxy_for_sym_expr must handle this by using torch.sym_sum
        (which natively supports n-ary addition) instead of operator.add
        (which is binary and would either raise TypeError or silently drop
        arguments via FX codegen's 2-placeholder format string).
        """
        import torch.fx as fx
        from torch.fx.experimental.proxy_tensor import (
            _build_proxy_for_sym_expr,
            _SympyExprTrackerValue,
            PythonKeyTracer,
            set_meta,
        )
        from torch.utils._thunk import Thunk

        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 2)
        s1 = create_symint(shape_env, 3)
        s2 = create_symint(shape_env, 4)

        # This triggers _optimized_add and produces a flattened sympy.Add
        # with 3 arguments: Add(s0_symbol, s1_symbol, s2_symbol)
        optimized_sum = s0 + s1 + s2
        self.assertTrue(optimized_sum.node._optimized_summation)
        # Confirm the underlying sympy expression has 3 args (flattened).
        self.assertEqual(len(optimized_sum.node.expr.args), 3)

        # ------------------------------------------------------------------
        # Case 1: out=None
        #
        # Previously this would call operator.add(a, b, c) and raise
        # TypeError. Now uses torch.sym_sum which handles n-ary addition.
        # ------------------------------------------------------------------
        tracer_none = PythonKeyTracer()
        for sym in [s0, s1, s2]:
            tracer_none.sympy_expr_tracker[sym.node.expr] = _SympyExprTrackerValue(
                proxy=sym, value=sym
            )

        result = _build_proxy_for_sym_expr(tracer_none, optimized_sum.node.expr)
        self.assertEqual(int(result), 9)

        # ------------------------------------------------------------------
        # Case 2: out=optimized_sum  (the typical path from get_proxy_slot)
        #
        # Previously _sym_register would record operator.add with 3 args,
        # and FX codegen's "{} + {}" format string would silently drop the
        # third argument. Now uses torch.sym_sum which correctly handles
        # all arguments.
        # ------------------------------------------------------------------
        tracer = PythonKeyTracer()
        tracer.root = torch.nn.Module()
        tracer.graph = fx.Graph(tracer_cls=PythonKeyTracer)

        for sym, name in [(s0, "s0"), (s1, "s1"), (s2, "s2")]:
            node = tracer.graph.placeholder(name)
            proxy = fx.Proxy(node, tracer)
            set_meta(proxy, sym)
            tracer.sympy_expr_tracker[sym.node.expr] = _SympyExprTrackerValue(
                proxy=proxy, value=sym
            )
            tracer.symnode_tracker[sym] = Thunk(lambda p=proxy: p)

        _build_proxy_for_sym_expr(tracer, optimized_sum.node.expr, out=optimized_sum)

        out_proxy = tracer.symnode_tracker[optimized_sum].force()
        tracer.graph.output(out_proxy.node)

        gm = fx.GraphModule(tracer.root, tracer.graph)

        result = gm(2, 3, 4)  # should be 2 + 3 + 4 = 9
        self.assertEqual(result, 9)

    def test_build_proxy_for_nary_min_max(self):
        """
        Test that _build_proxy_for_sym_expr correctly handles flattened
        sympy.Max/sympy.Min expressions with more than 2 arguments.

        sympy flattens Max(a, Max(b, c)) -> Max(a, b, c) (and likewise for
        Min). _build_proxy_for_sym_expr must rebuild these even though
        torch.sym_max/sym_min are binary; a binary handler would raise
        TypeError on a 3-arg Max/Min.
        """
        import torch.fx as fx
        from torch.fx.experimental.proxy_tensor import (
            _build_proxy_for_sym_expr,
            _SympyExprTrackerValue,
            PythonKeyTracer,
            set_meta,
        )
        from torch.utils._thunk import Thunk

        # min/max of (2, 3, 4) -> 2 for min, 4 for max
        for sym_op, expected in [(torch.sym_max, 4), (torch.sym_min, 2)]:
            with self.subTest(op=sym_op.__name__):
                shape_env = ShapeEnv()
                # Unbacked symints keep the expression symbolic (backed symints
                # would specialize away the Max/Min).
                u0 = shape_env.create_unbacked_symint()
                u1 = shape_env.create_unbacked_symint()
                u2 = shape_env.create_unbacked_symint()

                flattened = sym_op(sym_op(u0, u1), u2)
                self.assertEqual(len(flattened.node.expr.args), 3)

                # Case 1: out=None must not raise TypeError on the 3-arg expr.
                tracer_none = PythonKeyTracer()
                for sym in [u0, u1, u2]:
                    tracer_none.sympy_expr_tracker[sym.node.expr] = (
                        _SympyExprTrackerValue(proxy=sym, value=sym)
                    )
                result = _build_proxy_for_sym_expr(tracer_none, flattened.node.expr)
                self.assertEqual(result.node.expr, flattened.node.expr)

                # Case 2: out=flattened (the typical get_proxy_slot path). The
                # rebuilt node must execute correctly (a binary handler would
                # have dropped the third argument or crashed).
                tracer = PythonKeyTracer()
                tracer.root = torch.nn.Module()
                tracer.graph = fx.Graph(tracer_cls=PythonKeyTracer)
                for sym, name in [(u0, "u0"), (u1, "u1"), (u2, "u2")]:
                    node = tracer.graph.placeholder(name)
                    proxy = fx.Proxy(node, tracer)
                    set_meta(proxy, sym)
                    tracer.sympy_expr_tracker[sym.node.expr] = _SympyExprTrackerValue(
                        proxy=proxy, value=sym
                    )
                    tracer.symnode_tracker[sym] = Thunk(lambda p=proxy: p)

                _build_proxy_for_sym_expr(tracer, flattened.node.expr, out=flattened)
                out_proxy = tracer.symnode_tracker[flattened].force()
                tracer.graph.output(out_proxy.node)
                gm = fx.GraphModule(tracer.root, tracer.graph)
                self.assertEqual(gm(2, 3, 4), expected)
                # Every rebuilt node must target sym_op itself: Inductor only
                # lowers the real sym operators, so a helper wrapper as a node
                # target fails with "is not an OpOverload".
                targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
                self.assertEqual(targets, {sym_op})

    def test_build_proxy_untracked_symint_no_cycle(self):
        """
        A SymInt computed with proxy tracing disabled (as DTensor sharding
        propagation does) is untracked, so make_fx resolves it through its
        sympy symbol. A traced op computed from it that simplifies to that same
        symbol, directly (sym_max(y, 1)) or through another such op
        (sym_max(y, 1) // 1), becomes the symbol's provider, so forcing its lazy
        proxy (thunkified, as under AOTAutograd) must not resolve y back to
        itself and recurse forever. That also holds when a tensor size with the
        same symbol is tracked, and reuses that proxy, before it is forced.
        """
        from torch.fx.experimental.proxy_tensor import (
            disable_proxy_modes_tracing,
            maybe_enable_thunkify,
        )

        def make_f(size_fn, reuse_before_force):
            def f(x):
                with maybe_enable_thunkify():
                    with disable_proxy_modes_tracing():
                        y = x.shape[0] * 2 // 2
                    size = size_fn(y)
                    if reuse_before_force:
                        x = x.new_zeros(x.shape[0] + 1)[1:]
                    return x.new_zeros(size)

            return f

        for name, size_fn, reuse_before_force in [
            ("direct", lambda y: torch.sym_max(y, 1), False),
            ("indirect", lambda y: torch.sym_max(y, 1) // 1, False),
            ("reuse_before_force", lambda y: torch.sym_max(y, 1), True),
        ]:
            with self.subTest(name):
                f = make_f(size_fn, reuse_before_force)
                gm = make_fx(f, tracing_mode="symbolic")(torch.randn(4))
                self.assertEqual(gm(torch.randn(5)).shape, (5,))

    def test_build_proxy_untracked_symint_rounding(self):
        """
        A size computed with proxy tracing disabled (as DTensor sharding
        propagation does) from int / int and a rounding function, e.g. the
        efficient-attention meta padding the logsumexp to
        math.ceil(s0 / 32) * 32, is rebuilt from its sympy expression
        (CeilToInt(IntTrueDiv(s0, 32))) when it is used under tracing.
        """
        from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing

        for name, size_fn in [
            ("ceil", lambda n: math.ceil(n / 32) * 32),
            ("floor", lambda n: math.floor(n / 32) * 32 + 32),
            ("trunc", lambda n: math.trunc(n / 32) * 32 + 32),
            ("round", lambda n: round(n / 32) * 32 + 32),
        ]:
            with self.subTest(name):

                def f(x):
                    with disable_proxy_modes_tracing():
                        size = size_fn(x.shape[0])
                    return x.new_zeros(size)

                gm = make_fx(f, tracing_mode="symbolic")(torch.randn(40))
                for n in (40, 64, 65, 100):
                    self.assertEqual(gm(torch.randn(n)).shape, (size_fn(n),))

    def test_build_proxy_untracked_symint_no_cross_symbol_cycle(self):
        """
        p == s1 is computed from an untracked a == s0 and q == s0 from an
        untracked b == s1, so each becomes the provider of the symbol the other
        resolves. Forcing q (through the untracked m == s0) forces p, whose
        lookup of s0 must skip q and use x's size instead of recursing.
        """
        from torch.fx.experimental.proxy_tensor import (
            disable_proxy_modes_tracing,
            maybe_enable_thunkify,
        )

        def f(x, y):
            with maybe_enable_thunkify():
                with disable_proxy_modes_tracing():
                    a = x.shape[0] * 5 // 5
                    b = y.shape[0] * 5 // 5
                    m = x.shape[0] * 9 // 9
                p = y.shape[0] * a // a
                q = x.shape[0] * b // b
                return x.new_zeros(m) + y.sum()

        gm = make_fx(f, tracing_mode="symbolic")(torch.randn(4), torch.randn(3))
        self.assertEqual(gm(torch.randn(6), torch.randn(2)).shape, (6,))

    def test_build_proxy_untracked_symint_cycle_error(self):
        """
        half == s0 is computed from an untracked w == 2*s0 and becomes the s0
        provider, so rebuilding w binds it to 2 * half. Forcing w then forces
        half, whose operand is w: a cycle through symnode_tracker that the
        sympy_expr_tracker lookup never sees. It must raise a clear error
        instead of recursing forever.
        """
        from torch.fx.experimental.proxy_tensor import (
            disable_proxy_modes_tracing,
            maybe_enable_thunkify,
        )

        def f(x):
            with maybe_enable_thunkify():
                with disable_proxy_modes_tracing():
                    w = x.shape[0] * 2
                half = w // 2
                return x.new_zeros(w), x.new_zeros(half)

        with self.assertRaisesRegex(RuntimeError, "Cycle while computing the proxy"):
            make_fx(f, tracing_mode="symbolic")(torch.randn(4))

    def test_build_proxy_untracked_symint_no_tangent_dependency(self):
        """
        AOTAutograd tracks the tangent placeholders before the forward runs, so
        a tangent's size can become the sympy_expr_tracker entry for s0. A later
        traced op that simplifies to s0 (n below) must still replace that entry,
        so the untracked m resolves to a forward value rather than the tangent.
        That holds when n is computed from tracked sizes, and when one of its
        inputs is untracked but resolves a different symbol (s1).
        This uses aot_function because under torch.compile the SymInt graph
        input for s0 hides the tangent's size.
        """
        from functorch.compile import aot_function, nop
        from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing

        def make_f(make_n):
            def f(x, w):
                with disable_proxy_modes_tracing():
                    a = w.shape[0] * 5 // 5
                    m = x.shape[0] * 5 // 5
                n = make_n(x.shape[0], a)
                z = x.new_zeros(m) + n
                y = x.reshape(x.shape[0] * 2 // 2) * w.sum()
                return z, y

            return f

        for name, make_n in [
            ("tracked_inputs", lambda s0, s1: s0 * 3 // 3),
            ("untracked_input", lambda s0, s1: s0 * s1 // s1),
        ]:
            with self.subTest(name):
                f = make_f(make_n)
                x = torch.randn(4, requires_grad=True)
                w = torch.randn(5, requires_grad=True)
                compiled = aot_function(
                    f, fw_compiler=nop, bw_compiler=nop, dynamic=True
                )
                self.assertEqual(compiled(x, w), f(x, w))

    def test_build_proxy_for_pow(self):
        """
        Test that _build_proxy_for_sym_expr correctly handles sympy.Pow.

        sympy canonicalizes x * x into Pow(x, 2), so a reduction numel over a
        tensor whose two dims duck-share a symbol becomes a nonlinear product
        like s0 * s1**2. _build_proxy_for_sym_expr must rebuild it; without a
        Pow handler the Pow factor has no proxy and get_proxy_slot raises
        "is not tracked with proxy".
        """
        import sympy

        import torch.fx as fx
        from torch.fx.experimental.proxy_tensor import (
            _build_proxy_for_sym_expr,
            _SympyExprTrackerValue,
            PythonKeyTracer,
            set_meta,
        )
        from torch.utils._thunk import Thunk

        # Cover more than just the square: the exponent is passed straight to
        # the handler, so any natural power must rebuild (s1**2, s1**3, ...).
        for exp in (2, 3):
            with self.subTest(exp=exp):
                shape_env = ShapeEnv()
                # Unbacked symints keep the expression symbolic (backed symints
                # would specialize the power away).
                u0 = shape_env.create_unbacked_symint()
                u1 = shape_env.create_unbacked_symint()

                prod = u0 * u1**exp
                self.assertTrue(prod.node.expr.has(sympy.Pow))

                # Case 1: out=None must rebuild the Pow expr, not return None.
                tracer_none = PythonKeyTracer()
                for sym in [u0, u1]:
                    tracer_none.sympy_expr_tracker[sym.node.expr] = (
                        _SympyExprTrackerValue(proxy=sym, value=sym)
                    )
                result = _build_proxy_for_sym_expr(tracer_none, prod.node.expr)
                self.assertEqual(result.node.expr, prod.node.expr)

                # Case 2: out=prod (the typical get_proxy_slot path). The rebuilt
                # node must execute correctly: u0 * u1**exp with u0=2, u1=3.
                tracer = PythonKeyTracer()
                tracer.root = torch.nn.Module()
                tracer.graph = fx.Graph(tracer_cls=PythonKeyTracer)
                for sym, name in [(u0, "u0"), (u1, "u1")]:
                    node = tracer.graph.placeholder(name)
                    proxy = fx.Proxy(node, tracer)
                    set_meta(proxy, sym)
                    tracer.sympy_expr_tracker[sym.node.expr] = _SympyExprTrackerValue(
                        proxy=proxy, value=sym
                    )
                    tracer.symnode_tracker[sym] = Thunk(lambda p=proxy: p)

                _build_proxy_for_sym_expr(tracer, prod.node.expr, out=prod)
                out_proxy = tracer.symnode_tracker[prod].force()
                tracer.graph.output(out_proxy.node)
                gm = fx.GraphModule(tracer.root, tracer.graph)
                self.assertEqual(gm(2, 3), 2 * 3**exp)

    def test_sym_max_multi_max_simplify(self):
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        self.assertTrue(
            statically_known_true(
                torch.sym_max(1, torch.sym_max(257, u0)) == torch.sym_max(257, u0)
            )
        )

    def test_min_max_simplify_with_value_ranges(self):
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        u1 = shape_env.create_unbacked_symint()
        torch._check(u0 <= 5)
        torch._check(u1 >= 10)

        u0_expr = u0.node.expr
        u1_expr = u1.node.expr
        self.assertEqual(shape_env.simplify(Min(u0_expr, 5)), u0_expr)
        self.assertEqual(shape_env.simplify(Max(u1_expr, 10)), u1_expr)
        self.assertEqual(shape_env.simplify(Min(u0_expr, u1_expr, 20)), u0_expr)
        self.assertEqual(shape_env.simplify(Max(u1_expr, u0_expr, -1)), u1_expr)

        u2 = shape_env.create_unbacked_symint()
        u2_expr = u2.node.expr
        self.assertEqual(shape_env.simplify(Min(u2_expr, 5)), Min(5, u2_expr))
        self.assertEqual(shape_env.simplify(Max(u2_expr, 5)), Max(5, u2_expr))

    def test_numpy_sym_max(self):
        self.assertEqual(torch.sym_max(np.int64(10), 12), 12)
        self.assertEqual(torch.sym_max(np.int64(12), 10), 12)
        self.assertEqual(torch.sym_max(np.int64(10), 12.5), 12.5)
        self.assertEqual(torch.sym_max(np.int64(14), 12.5), 14.0)
        self.assertEqual(torch.sym_max(np.float64(14.0), 12), 14.0)
        self.assertEqual(torch.sym_max(np.float64(14.0), 16), 16.0)

    def test_numpy_sym_min(self):
        self.assertEqual(torch.sym_min(np.int64(10), 12), 10)
        self.assertEqual(torch.sym_min(np.int64(12), 10), 10)
        self.assertEqual(torch.sym_min(np.int64(10), 12.5), 10.0)
        self.assertEqual(torch.sym_min(np.int64(14), 12.5), 12.5)
        self.assertEqual(torch.sym_min(np.float64(14.0), 12), 12.0)
        self.assertEqual(torch.sym_min(np.float64(14.0), 16), 14.0)

    def test_debug_has_internal_overlap_unbacked(self):
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        cf = torch._debug_has_internal_overlap
        self.assertEqual(cf(torch.empty_strided((u0, 2), (2, 1), device="meta")), 0)
        self.assertEqual(cf(torch.empty_strided((2, u0), (1, 2), device="meta")), 0)
        self.assertEqual(cf(torch.empty_strided((u0,), (1,), device="meta")), 0)
        self.assertEqual(cf(torch.empty_strided((1,), (u0,), device="meta")), 2)
        Max = torch.sym_max
        self.assertEqual(
            cf(
                torch.empty_strided(
                    (2, 3, 1, u0),
                    (3 * Max(1, u0), Max(1, u0), Max(1, u0), 1),
                    device="meta",
                )
            ),
            2,
        )

        # Wobbling these to zero is OK too
        self.assertEqual(cf(torch.empty_strided((u0, 2), (3, 1), device="meta")), 2)
        self.assertEqual(cf(torch.empty_strided((2, u0), (1, 3), device="meta")), 2)

    def test_specialize_zero_one(self):
        shape_env = ShapeEnv(specialize_zero_one=True)
        a0 = create_symint(shape_env, 5)
        if a0 == 1:
            raise AssertionError("expected a0 != 1")
        self.assertEqual(len(shape_env.guards), 0)

        shape_env = ShapeEnv(specialize_zero_one=False)
        a0 = create_symint(shape_env, 5)
        if a0 == 1:
            raise AssertionError("expected a0 != 1")
        self.assertEqual(len(shape_env.guards), 1)

    def test_duck_shape(self):
        shape_env = ShapeEnv(duck_shape=True)
        a0 = create_symint(shape_env, 5)
        a1 = create_symint(shape_env, 5)
        if a0 != a1:
            raise AssertionError("expected a0 == a1")
        self.assertEqual(len(shape_env.guards), 0)

        shape_env = ShapeEnv(duck_shape=False)
        a0 = create_symint(shape_env, 5)
        a1 = create_symint(shape_env, 5)
        if a0 != a1:
            raise AssertionError("expected a0 == a1")
        self.assertEqual(len(shape_env.guards), 1)

    def test_int_bool(self):
        # See https://github.com/pytorch/pytorch/issues/95981
        shape_env = ShapeEnv(duck_shape=True)
        a0 = create_symint(shape_env, 5)
        if not a0:
            raise AssertionError("expected a0 to be truthy")
        self.assertEqual(len(shape_env.guards), 0)

    def test_symint_proxy_in_size(self):
        sym = ShapeEnv().create_unbacked_symint()
        proxy = weakref.proxy(sym)
        size = torch.Size([proxy, 3])
        self.assertIs(size[0], proxy)
        self.assertEqual(repr(size), f"torch.Size([{sym}, 3])")

    @parametrize(
        "make_sym",
        [
            ShapeEnv.create_unbacked_symint,
            ShapeEnv.create_unbacked_symfloat,
            ShapeEnv.create_unbacked_symbool,
        ],
        name_fn=lambda fn: fn.__name__,
    )
    def test_symbolic_scalar_proxy(self, make_sym):
        class CaptureAlpha(TorchDispatchMode):
            alpha: SymInt | SymFloat | SymBool

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.alpha = kwargs["alpha"]
                return args[0]

        sym = make_sym(ShapeEnv())
        x = torch.ones(1)
        with CaptureAlpha() as mode:
            torch.add(x, x, alpha=weakref.proxy(sym))
        self.assertIs(mode.alpha.node, sym.node)

    def test_symint_as_scalar(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 2)

        sym_int_encountered = False

        class TestSymInt(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func != torch.ops.aten.add.Tensor:
                    raise AssertionError(
                        f"expected torch.ops.aten.add.Tensor, got {func}"
                    )

                nonlocal sym_int_encountered
                # WARNING: do not do identity tests on the outer
                # SymInt/SymFloat, they are NOT STABLE
                sym_int_encountered = kwargs["alpha"].node is a0.node
                kwargs["alpha"] = 0
                return func(*args)

        x = torch.rand([4, 4])
        with TestSymInt():
            y = torch.add(x, x, alpha=a0)

        self.assertTrue(sym_int_encountered)

    def test_deepcopy(self):
        shape_env = ShapeEnv()
        a0 = create_symint(shape_env, 2)
        if not (a0 < 4):
            raise AssertionError(f"expected a0 < 4, got a0={a0}")
        new_shape_env = copy.deepcopy(shape_env)
        self.assertEqual(len(new_shape_env.guards), 1)

    def test_print_readable_with_symints(self):
        def f(a, b):
            dim0 = a.shape[0] + b.shape[0]
            dim1 = a.shape[1] + b.shape[1]
            d = a.new_empty(dim0, dim1)
            d = torch.ops.aten.native_dropout(d, 0.5, train=True)
            return d

        fx_g = make_fx(f, tracing_mode="symbolic")(torch.randn(5, 3), torch.randn(4, 3))
        out = fx_g.print_readable(print_output=False)

        self.assertExpectedInline(
            out.strip(),
            """\
class f(torch.nn.Module):
    def forward(self, a_1: "f32[s75, s96]", b_1: "f32[s57, s96]"):
        # No stacktrace found for following nodes
        sym_size_int: "Sym(s75)" = torch.ops.aten.sym_size.int(a_1, 0)
        sym_size_int_1: "Sym(s57)" = torch.ops.aten.sym_size.int(b_1, 0);  b_1 = None
        add: "Sym(s57 + s75)" = sym_size_int + sym_size_int_1;  sym_size_int = sym_size_int_1 = None
        sym_size_int_2: "Sym(s96)" = torch.ops.aten.sym_size.int(a_1, 1)
        add_1: "Sym(2*s96)" = sym_size_int_2 + sym_size_int_2;  sym_size_int_2 = None
        new_empty: "f32[s57 + s75, 2*s96]" = torch.ops.aten.new_empty.default(a_1, [add, add_1], pin_memory = False);  a_1 = add = add_1 = None
        native_dropout = torch.ops.aten.native_dropout.default(new_empty, 0.5, True);  new_empty = None
        getitem: "f32[s57 + s75, 2*s96]" = native_dropout[0]
        getitem_1: "b8[s57 + s75, 2*s96]" = native_dropout[1];  native_dropout = None
        return (getitem, getitem_1)""",
        )

    def test_statically_known_true(self):
        shape_env = ShapeEnv()
        s2, s3, s4 = (create_symint(shape_env, i) for i in range(2, 5))

        # Statically known true
        self.assertTrue(statically_known_true(True))
        self.assertTrue(statically_known_true(s2 == s2))
        self.assertTrue(statically_known_true(s2 * s3 > s3))
        self.assertTrue(statically_known_true(s3 * s4 > s4))
        self.assertTrue(statically_known_true((s3 + s3) % 2 == 0))

        # Statically known false
        self.assertFalse(statically_known_true(False))
        self.assertFalse(statically_known_true(s3 * s4 <= s4))
        self.assertFalse(statically_known_true((s3 + s3) % 2 == 1))

        # True for hints, but not known statically
        self.assertFalse(statically_known_true(s2 + s2 == s4))
        self.assertFalse(statically_known_true(s4 % s2 == 0))
        self.assertFalse(statically_known_true(s2 != s3))
        self.assertFalse(statically_known_true(s3 * s4 > s2))

        # False for hints, but not known statically
        self.assertFalse(statically_known_true(s2 == s3))
        self.assertFalse(statically_known_true(s2 > s3))
        self.assertFalse(statically_known_true(s3 + s3 == s4))

        # No guards should be generated
        self.assertEqual(len(shape_env.guards), 0)

    def test_statically_known_false(self):
        shape_env = ShapeEnv()
        s2, s3, s4 = (create_symint(shape_env, i) for i in range(2, 5))

        # Statically known true
        self.assertFalse(statically_known_false(True))
        self.assertFalse(statically_known_false(s2 == s2))
        self.assertFalse(statically_known_false(s2 * s3 > s3))
        self.assertFalse(statically_known_false(s3 * s4 > s4))
        self.assertFalse(statically_known_false((s3 + s3) % 2 == 0))

        # Statically known false
        self.assertTrue(statically_known_false(False))
        self.assertTrue(statically_known_false(s3 * s4 <= s4))
        self.assertTrue(statically_known_false((s3 + s3) % 2 == 1))

        # True for hints, but not known statically
        self.assertFalse(statically_known_false(s2 + s2 == s4))
        self.assertFalse(statically_known_false(s4 % s2 == 0))
        self.assertFalse(statically_known_false(s2 != s3))
        self.assertFalse(statically_known_false(s3 * s4 > s2))

        # False for hints, but not known statically
        self.assertFalse(statically_known_false(s2 == s3))
        self.assertFalse(statically_known_false(s2 > s3))
        self.assertFalse(statically_known_false(s3 + s3 == s4))

        # No guards should be generated
        self.assertEqual(len(shape_env.guards), 0)

    def test_ephemeral_source_simplification(self):
        from torch._dynamo.source import EphemeralSource

        # For full robustness, ensure the ephemeral source symbols are simplified out regardless
        # of construction order or check order.
        for construct_ephemeral_first, x_first_in_check in itertools.product(
            [False, True], [False, True]
        ):
            shape_env = ShapeEnv()
            shape = (5, 10)
            dynamic_dims = [DimDynamic.DYNAMIC for _ in shape]
            x = create_symbolic_tensor(
                "x",
                torch.randn(*shape),
                shape_env,
                source=(EphemeralSource() if construct_ephemeral_first else None),
                dynamic_dims=dynamic_dims,
            )
            y = create_symbolic_tensor(
                "y",
                torch.randn(*shape),
                shape_env,
                source=(EphemeralSource() if not construct_ephemeral_first else None),
                dynamic_dims=dynamic_dims,
            )
            t_with_ephemeral = x if construct_ephemeral_first else y

            def _get_ephemeral_source_symbols(t):
                return [
                    s.node.expr
                    for s in itertools.chain(t.shape, t.stride(), (t.storage_offset(),))
                    if isinstance(s, torch.SymInt)
                    and s.node.expr in shape_env.var_to_sources
                    and any(
                        source.is_ephemeral()
                        for source in shape_env.var_to_sources[s.node.expr]
                    )
                ]

            # these checks should simplify out the ephemeral symbols, regardless of the
            # ordering x == y or y == x
            self.assertTrue(len(_get_ephemeral_source_symbols(t_with_ephemeral)) > 0)
            if x_first_in_check:
                torch._check(x.size() == y.size())
                torch._check(x.stride() == y.stride())
                torch._check(x.storage_offset() == y.storage_offset())
            else:
                torch._check(y.size() == x.size())
                torch._check(y.stride() == x.stride())
                torch._check(y.storage_offset() == x.storage_offset())
            self.assertEqual(len(_get_ephemeral_source_symbols(t_with_ephemeral)), 0)

    def test_ephemeral_source_unified_with_non_ephemeral_source(self):
        from torch._dynamo.source import EphemeralSource

        for construct_ephemeral_first in (False, True):
            shape_env = ShapeEnv()
            shape = (5, 10)
            # use duck sizing here to ensure symbol reuse across x and y
            duck_dims = [DimDynamic.DUCK for _ in shape]
            x = create_symbolic_tensor(
                "x",
                torch.randn(*shape),
                shape_env,
                source=(EphemeralSource() if construct_ephemeral_first else None),
                dynamic_dims=duck_dims,
            )
            y = create_symbolic_tensor(
                "y",
                torch.randn(*shape),
                shape_env,
                source=(EphemeralSource() if not construct_ephemeral_first else None),
                dynamic_dims=duck_dims,
            )

            # regardless of construction order, non-ephemeral sources should be preferred
            # first in the var_to_sources list for potential guarding later on
            for source_list in shape_env.var_to_sources.values():
                self.assertFalse(source_list[0].is_ephemeral())

            self.assertEqual(x.size(), y.size())
            self.assertEqual(x.stride(), y.stride())
            self.assertEqual(x.storage_offset(), y.storage_offset())

    def test_tensor_factory_with_symint(self):
        args = list(range(3))
        expected = torch.tensor(args)

        shape_env = ShapeEnv()
        sym_args = [create_symint(shape_env, i) for i in args]

        # test tensor factories
        for dt in all_types_and(torch.half, torch.bfloat16):
            res = torch.tensor(sym_args, dtype=dt)
            self.assertEqual(res, expected, exact_dtype=False)

        # test legacy tensor factories
        legacy_ctors = [
            torch.Tensor,
            torch.LongTensor,
            torch.DoubleTensor,
            torch.FloatTensor,
            torch.IntTensor,
            torch.ShortTensor,
            torch.HalfTensor,
            torch.ByteTensor,
        ]
        for Tensor in legacy_ctors:
            res = Tensor(sym_args)
            self.assertEqual(res, expected, exact_dtype=False)

    @fresh_cache()
    def test_slice_backed_size_oblivious(self):
        @torch.compile(backend="inductor", fullgraph=True, dynamic=True)
        def f(x):
            return x[:5]

        with torch.fx.experimental._config.patch(backed_size_oblivious=True):
            f(torch.randn(10, 10))

    def test_backed_size_oblivious_negative_int_input(self):
        # backed_size_oblivious also covers backed int inputs; one that can be
        # negative must still compile.
        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def f(x, n):
            torch._check(x.size(0) == 1 - n)
            return x * n

        x = torch.randn(2)
        with torch.fx.experimental._config.patch(backed_size_oblivious=True):
            self.assertEqual(f(x, -1), x * -1)

    def test_backed_size_oblivious_nonnegative_int_input(self):
        # backed_size_oblivious keeps a backed int input refined to n >= 0 from
        # being replaced by a 0/1-only solution, without crashing.
        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def f(x, n):
            torch._check(n >= 0)
            torch._check(x.size(0) == 1 - n)
            return x * n

        x = torch.randn(1)
        with torch.fx.experimental._config.patch(backed_size_oblivious=True):
            self.assertEqual(f(x, 0), x * 0)

    def test_guard_size_oblivious_emptiness_checks(self):
        # Emptiness checks on a known non-negative value assume non-empty.
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)
        self.assertFalse(guard_size_oblivious(u0 == 0))
        self.assertTrue(guard_size_oblivious(u0 != 0))
        self.assertTrue(guard_size_oblivious(u0 > 0))
        self.assertTrue(guard_size_oblivious(u0 >= 1))
        self.assertTrue(guard_size_oblivious(0 < u0))

    def test_guard_size_oblivious_other_predicates_use_guard_bool(self):
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        # Possibly negative: not size-like, so no non-empty assumption.
        with self.assertRaises(GuardOnDataDependentSymNode):
            guard_size_oblivious(u0 > 0)
        torch._check(u0 >= 0)
        with self.assertRaises(GuardOnDataDependentSymNode):
            guard_size_oblivious(u0 == 5)
        self.assertIs(guard_size_oblivious(True), True)

    def test_guard_size_oblivious_dynamo_unbacked(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            if guard_size_oblivious(x.numel() != 0):
                return x + 1
            return x

        x = torch.ones(4)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        self.assertEqual(f(x), x + 1)

    def test_baddbmm_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)

        B, M, K, N = [shape_env.create_unbacked_symint() for _ in range(4)]

        with fake_mode:
            A = torch.empty((B, M, K), device="meta")
            Bmat = torch.empty((B, K, N), device="meta")
            bias3 = torch.empty((B, M, N), device="meta")

            _ = torch.baddbmm(bias3, A, Bmat)

    def test_lu_unpack_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        m, n = [shape_env.create_unbacked_symint() for _ in range(2)]

        with fake_mode:
            LU = torch.empty((m, n), device="meta")
            pivots = torch.empty((1,), device="meta", dtype=torch.int32)
            P, L, U = torch.lu_unpack(LU, pivots)

    def test_linalg_qr_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        m, n = [shape_env.create_unbacked_symint() for _ in range(2)]

        with fake_mode:
            A = torch.empty((m, n), device="meta")
            Q, R = torch.linalg.qr(A)

    def _make_unbacked_size(self, shape_env):
        return shape_env.create_unbacked_symint()

    def test_avg_pool2d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty((1, 3, u(shape_env), u(shape_env)), device="meta")
            torch.ops.aten.avg_pool2d(x, [2, 2], [2, 2], [0, 0])

    def test_max_pool2d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty((1, 3, u(shape_env), u(shape_env)), device="meta")
            torch.ops.aten.max_pool2d_with_indices(x, [2, 2], [2, 2])

    def test_avg_pool3d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty(
                (1, 3, u(shape_env), u(shape_env), u(shape_env)), device="meta"
            )
            torch.ops.aten.avg_pool3d(x, [2, 2, 2], [2, 2, 2])

    def test_max_pool3d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty(
                (1, 3, u(shape_env), u(shape_env), u(shape_env)), device="meta"
            )
            torch.ops.aten.max_pool3d_with_indices(x, [2, 2, 2], [2, 2, 2])

    def test_avg_pool1d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)

        with fake_mode:
            x = torch.empty((1, 3, self._make_unbacked_size(shape_env)), device="meta")
            torch.ops.aten.avg_pool1d(x, [2], [2])

    def test_pixel_shuffle_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty((1, u(shape_env), 3, 3), device="meta")
            torch.ops.aten.pixel_shuffle(x, 1)

    def test_pdist_forward_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        with fake_mode:
            x = torch.empty((self._make_unbacked_size(shape_env), 5), device="meta")
            torch.ops.aten._pdist_forward(x, 2.0)

    def test_reflection_pad2d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty((1, 3, u(shape_env), u(shape_env)), device="meta")
            torch.ops.aten.reflection_pad2d(x, [1, 1, 1, 1])

    def test_replication_pad2d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty((1, 3, u(shape_env), u(shape_env)), device="meta")
            torch.ops.aten.replication_pad2d(x, [1, 1, 1, 1])

    def test_reflection_pad1d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        with fake_mode:
            x = torch.empty((1, 3, self._make_unbacked_size(shape_env)), device="meta")
            torch.ops.aten.reflection_pad1d(x, [1, 1])

    def test_replication_pad1d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        with fake_mode:
            x = torch.empty((1, 3, self._make_unbacked_size(shape_env)), device="meta")
            torch.ops.aten.replication_pad1d(x, [1, 1])

    def test_reflection_pad3d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty(
                (1, 3, u(shape_env), u(shape_env), u(shape_env)), device="meta"
            )
            torch.ops.aten.reflection_pad3d(x, [1, 1, 1, 1, 1, 1])

    def test_replication_pad3d_unbacked_symint(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        u = self._make_unbacked_size
        with fake_mode:
            x = torch.empty(
                (1, 3, u(shape_env), u(shape_env), u(shape_env)), device="meta"
            )
            torch.ops.aten.replication_pad3d(x, [1, 1, 1, 1, 1, 1])


instantiate_parametrized_tests(TestPySymInt)


@skipIfTorchDynamo(
    "Creating ShapeEnv fails for confusing reasons (also we never expect dynamo to see code like this)"
)
class TestSymNumberMagicMethods(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _do_test(self, fn, inp1, inp2, shape_env, is_unary_fn):
        with self.subTest(fn=fn, inp1=inp1, inp2=inp2, is_unary_fn=is_unary_fn):
            return self._do_test2(fn, inp1, inp2, shape_env, is_unary_fn)

    def _do_test2(self, fn, inp1, inp2, shape_env, is_unary_fn):
        # Helper function
        # NB: don't use one as that will get specialized
        # TODO: We don't have to circuitously create the float, can just
        # create a symfloat directly
        seed_node = (create_symint(shape_env, 2) / 2.0).node
        bool_seed_node = (create_symint(shape_env, 2) == 2).node

        def get_sym_inp(inp):
            # NB: this must come before int
            if isinstance(inp, bool):
                return torch.SymBool(to_node(bool_seed_node, inp))
            elif isinstance(inp, int):
                return torch.SymInt(to_node(seed_node, inp))
            else:
                return torch.SymFloat(to_node(seed_node, inp))

        if fn == "float_pow":
            if inp1 < 0:
                return

        if fn == "pow_by_natural":
            if isinstance(inp1, float) or isinstance(inp2, float):
                return
            if inp2 < 0:
                return

        def maybe_xfail(inp1, inp2):
            if fn == "sym_sqrt" and inp1 < 0:
                # ValueError: math domain error
                return self.assertRaises((ValueError,))
            elif (
                fn in ("float_truediv", "int_truediv", "int_floordiv", "mod")
                and inp2 == 0
            ):
                # ZeroDivisionError: division by zero
                return self.assertRaises((ZeroDivisionError,))
            elif fn in ["float_pow", "pow_by_natural"] and inp1 == 0 and inp2 < 0:
                # ZeroDivisionError: 0.0 cannot be raised to a negative power
                return self.assertRaises((ZeroDivisionError,))
            elif (
                # TODO: dear catastrophe waitress,
                # this doesn't work
                fn in ["float_pow", "pow_by_natural"]
                and inp1 < 0
                and (
                    type(inp1) is (SymInt, SymFloat) or type(inp2) is (SymInt, SymFloat)
                )
                and (type(inp1) is (SymFloat, float) or type(inp2) is (SymFloat, float))
            ):
                # Complex result, which we do not support:
                # TypeError: Cannot convert complex to float
                return self.assertRaises((RuntimeError,))
            elif fn in ("lshift", "rshift") and not (
                isinstance(inp1, (SymInt, int)) and isinstance(inp2, (SymInt, int))
            ):
                # TypeError: unsupported operand type(s)
                return self.assertRaises((TypeError,))
            elif fn in ("lshift", "rshift") and inp2 < 0:
                # ValueError: math domain error
                return self.assertRaises((ValueError,))
            else:
                return contextlib.nullcontext()

        lambda_apply = method_to_operator(fn)

        def guard_fn(v):
            if type(v) in (SymBool, bool):
                return guard_bool(v)
            elif type(v) in (SymFloat, float):
                return guard_float(v)
            else:  # SymInt, int
                return guard_int(v)

        # Get reference result
        with maybe_xfail(inp1, inp2):
            if is_unary_fn:
                ref_out = lambda_apply(inp1)
            else:
                ref_out = lambda_apply(inp1, inp2)

        # Symified first arg
        sym_inp1 = get_sym_inp(inp1)
        with maybe_xfail(sym_inp1, inp2):
            if is_unary_fn:
                out = lambda_apply(sym_inp1)
            else:
                out = lambda_apply(sym_inp1, inp2)
            self.assertTrue(isinstance(out, (SymInt, SymFloat, SymBool)))
            out = guard_fn(out)
            self.assertEqual(out, ref_out)

        if is_unary_fn:
            return

        # Symified second arg
        sym_inp2 = get_sym_inp(inp2)
        with maybe_xfail(inp1, sym_inp2):
            out = lambda_apply(inp1, sym_inp2)
            self.assertTrue(isinstance(out, (SymInt, SymFloat, SymBool)))
            out = guard_fn(out)
            self.assertEqual(out, ref_out)

        # Symified both args
        with maybe_xfail(sym_inp1, sym_inp2):
            out = lambda_apply(sym_inp1, sym_inp2)
            self.assertTrue(isinstance(out, (SymInt, SymFloat, SymBool)))
            out = guard_fn(out)
            self.assertEqual(out, ref_out)

    @parametrize(
        "fn",
        [
            fn
            for fn in sym_node.magic_methods
            if fn in sym_node.bool_magic_methods and fn != "sym_ite"
        ],
    )
    def test_bool_method(self, fn):
        # sym_ite has its own tests
        if fn not in sym_node.bool_magic_methods or fn == "sym_ite":
            self.skipTest(f"{fn} is non-bool")

        is_unary_fn = fn in sym_node.unary_methods
        shape_env = ShapeEnv()
        self._do_test(fn, True, False, shape_env, is_unary_fn)

    @parametrize(
        "fn",
        [
            fn
            for fn in sym_node.magic_methods
            if fn not in sym_node.only_float_magic_methods
            and fn not in sym_node.bool_magic_methods
        ],
    )
    @parametrize("first_type", ["int"])
    @parametrize("second_type", ["int", "float"])
    @decorateIf(
        unittest.skip("Second argument is unused or only accepts integers"),
        lambda p: p["second_type"] == "float"
        and (
            p["fn"] in sym_node.bitwise_ops
            or p["fn"] in sym_node.unary_methods
            or p["fn"] in ("mod", "round")
        ),
    )
    def test_method(self, fn, first_type, second_type):
        if first_type == "float":
            # TODO: Hmm, this looks like we skip all floats
            self.skipTest(f"{fn} is not a float magic method")

        if (
            first_type == "int" or second_type == "int"
        ) and fn in sym_node.only_float_magic_methods:
            self.skipTest(f"{fn} is not an int method")

        if second_type == "float" and fn == "mod":
            self.skipTest(f"{fn} only handles int")

        if fn in sym_node.bitwise_ops and (first_type != "int" or second_type != "int"):
            self.skipTest(f"{fn} is a bitwise op, only handles int")

        is_unary_fn = fn in sym_node.unary_methods or fn == "round"
        # Second argument is ignored for unary function. So only run for one type
        if is_unary_fn and second_type == "float":
            self.skipTest(f"{fn} is unary and already tested")

        if fn in sym_node.bool_magic_methods:
            self.skipTest(f"{fn} is bool")

        # Only floats here since these will be converted to int if necessary.
        # We also ignore complex and bool.
        values = (
            0.0,
            1.0,
            0.5 if fn in ("sym_acos", "sym_asin") else 2.5,  # avoid math domain error
        )

        neg_values = tuple(-x for x in values)

        for inp1, inp2 in itertools.chain(
            itertools.product(values, values),
            itertools.product(values, neg_values),
            itertools.product(neg_values, values),
            itertools.product(neg_values, neg_values),
        ):
            if first_type == "int":
                inp1 = int(inp1)
            if second_type == "int":
                inp2 = int(inp2)

            shape_env = ShapeEnv()

            self._do_test(fn, inp1, inp2, shape_env, is_unary_fn)

    def get_constant_bool(self, val):
        return SymBool(torch._C._get_constant_bool_symnode(val))

    @unittest.expectedFailure
    def test_symint_hashing(self):
        shape_env = ShapeEnv()
        hash(create_symint(shape_env, 3))

    def test_symnode_hashing(self):
        shape_env = ShapeEnv()

        # These all trigger specialization when hashed
        hash(create_symbool(shape_env, True))
        # We should be passing in float here, but create_symbol currently
        # only supports int
        hash(create_symfloat(shape_env, 3.0))

        # NestedInt (SymInt), constant SymBool, SymNode are hashable
        j1 = torch._C._get_nested_int(1, 1)
        j1_copy = torch._C._get_nested_int(1, 1)
        j2 = torch._C._get_nested_int(2, 1)
        t = self.get_constant_bool(True)
        t_copy = self.get_constant_bool(True)
        f = self.get_constant_bool(False)
        n = create_symint(shape_env, 3).node
        m = self.get_constant_bool(True).node

        self.assertIs(j1 == j1_copy, True)
        self.assertEqual(hash(j1), hash(j1_copy))
        self.assertIs(j1 == j2, False)
        self.assertNotEqual(hash(j1), hash(j2))
        self.assertIs(t == t_copy, True)
        self.assertEqual(hash(t), hash(t_copy))
        self.assertIs(t == f, False)
        self.assertNotEqual(hash(t), hash(f))

        hash(n)
        hash(m)

    def test_symint_deepcopy(self):
        shape_env = ShapeEnv()

        symnodes = (torch._C._get_nested_int(1, 1),)
        deepcopied_symnodes = copy.deepcopy(symnodes)
        self.assertEqual(symnodes, deepcopied_symnodes)

    def test_non_symbolic_symnode(self):
        j1 = torch._C._get_nested_int(1, 1)
        j2 = torch._C._get_nested_int(1, 1)
        j3 = torch._C._get_nested_int(3, 1)

        self.assertIsInstance(j1, torch.SymInt)
        self.assertNotIsInstance(j1, int)

        with self.assertRaisesRegex(
            RuntimeError, "add not supported by NestedIntSymNode"
        ):
            j1 + 3

        self.assertFalse(j1 == 3)
        with self.assertRaisesRegex(RuntimeError, "indeterminate"):
            self.assertFalse(3 >= j2)

        self.assertIs(j1 == j1, True)
        self.assertIs(j1 == j2, True)
        self.assertIs(j1 == j3, False)
        self.assertIs(j1 != j3, True)
        self.assertIs(j1 != j2, False)

        x = self.get_constant_bool(True)
        #
        # Unary
        #
        # op(constant SymBool)
        self.assertIs(x.__sym_not__(), False)

        #
        # Binary
        #
        # op(constant SymBool, bool)
        # op(constant SymBool, constant SymBool)
        # op(bool, constant SymBool)
        self.assertIs(operator.and_(x, True), True)
        self.assertIs(operator.and_(x, x), True)
        self.assertIs(operator.and_(True, x), True)

        # op(symbolic SymBool, constant Symbool)
        # op(constant SymBool, symbolic Symbool)
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 2)
        b = create_symint(shape_env, 2)
        c = a == b  # symbolic SymBool
        d = self.get_constant_bool(True)
        e = operator.and_(c, d)
        f = operator.and_(d, c)
        self.assertTrue(is_symbolic(e))
        self.assertTrue(is_symbolic(f))
        self.assertIs(e.node.guard_bool("", 0), True)
        self.assertIs(f.node.guard_bool("", 0), True)

        # Comparing sizes
        sz1 = torch.Size([j1, j1, j1])
        sz2 = torch.Size([j1, j1, j1])
        self.assertIs(sz1 == sz2, True)

        sz1 = torch.Size([3, j1, 4])
        sz2 = torch.Size([3, j2, 4])
        self.assertIs(sz1 == sz2, True)
        self.assertIs(sz1 != sz2, False)

    def test_stride_symnode(self):
        shape_env = ShapeEnv()

        # check everything static
        t = create_fake_tensor_with_dynamic_size(
            torch.ones(3, 6),
            shape_env,
            dynamic_sizes=[
                DimDynamic.STATIC,
                DimDynamic.STATIC,
            ],
            dynamic_strides=[
                DimDynamic.INFER_STRIDE,
                DimDynamic.INFER_STRIDE,
            ],
        )
        self.assertTrue(all(isinstance(size, int) for size in t.size()))
        self.assertTrue(all(isinstance(stride, int) for stride in t.stride()))

        # check dynamic size but static dims
        t = create_fake_tensor_with_dynamic_size(
            torch.ones(3, 6),
            shape_env,
            dynamic_sizes=[
                DimDynamic.DYNAMIC,
                DimDynamic.DYNAMIC,
            ],
            dynamic_strides=[
                DimDynamic.INFER_STRIDE,
                DimDynamic.INFER_STRIDE,
            ],
        )
        # Expect stride to be inferred
        s0, s1 = t.size()
        s2, s3 = t.stride()
        self.assertTrue(isinstance(s0, torch.SymInt))
        self.assertTrue(isinstance(s1, torch.SymInt))
        self.assertTrue(isinstance(s2, torch.SymInt))
        self.assertTrue(s1 == s2)
        self.assertEqual(s3, 1)

        # Check dynamic stride but static dims
        t = create_fake_tensor_with_dynamic_size(
            torch.ones(3, 6),
            shape_env,
            dynamic_sizes=[
                DimDynamic.STATIC,
                DimDynamic.STATIC,
            ],
            dynamic_strides=[
                DimDynamic.DYNAMIC,
                DimDynamic.INFER_STRIDE,
            ],
        )
        s0, s1 = t.size()
        s2, s3 = t.stride()
        self.assertTrue(isinstance(s0, int))
        self.assertTrue(isinstance(s1, int))
        self.assertTrue(isinstance(s2, torch.SymInt))
        self.assertTrue(isinstance(s3, int))

        # Check dynamic sizes and dims, and ensure different symbol
        t = create_fake_tensor_with_dynamic_size(
            torch.ones(3, 6),
            shape_env,
            dynamic_sizes=[
                DimDynamic.DYNAMIC,
                DimDynamic.DYNAMIC,
            ],
            dynamic_strides=[
                DimDynamic.DYNAMIC,
                DimDynamic.INFER_STRIDE,
            ],
        )
        s0, s1 = t.size()
        s2, s3 = t.stride()
        self.assertTrue(isinstance(s0, torch.SymInt))
        self.assertTrue(isinstance(s1, torch.SymInt))
        self.assertTrue(isinstance(s2, torch.SymInt))
        self.assertTrue(isinstance(s3, int))
        self.assertTrue(str(s1.node.expr) != str(s2.node.expr))

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    def test_dynamic_int_basic_compile(self, backend):
        from torch.fx.experimental.sym_node import DynamicInt

        cnt = CompileCounterWithBackend(backend)

        # test scalar inputs to function
        def f(x, y, z):
            out = torch.tensor([x + y + z])
            out = out + torch.zeros(abs(x) + 2).sum()  # test out tensor construction
            return out

        fn = torch.compile(f, fullgraph=True, backend=cnt)
        x = DynamicInt(1)
        z = DynamicInt(3)
        self.assertEqual(fn(x, x, z), f(1, 1, 3))  # guard: x == y
        self.assertEqual(fn(2, 2, 0), f(2, 2, 0))
        self.assertEqual(fn(-1, -1, 2), f(-1, -1, 2))
        self.assertEqual(cnt.frame_count, 1)  # no recompiles

        self.assertEqual(fn(3, 4, 5), f(3, 4, 5))  # now we recompile
        self.assertEqual(cnt.frame_count, 2)

        # test nn module property
        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.i = DynamicInt(1)

            def forward(self, x):
                return torch.tensor([x + self.i])

        cnt.clear()
        m = Foo()
        mc = torch.compile(m, backend=cnt, fullgraph=True)

        self.assertEqual(mc(DynamicInt(0)), m(0))
        mc.i = -2  # override attribute
        self.assertEqual(mc(-1), m(-1))
        self.assertEqual(cnt.frame_count, 1)

    def test_dynamic_int_eager_usage(self):
        from torch.fx.experimental.sym_node import DynamicInt

        w = DynamicInt(-1)
        x = DynamicInt(0)
        y = DynamicInt(1)
        z = DynamicInt(2)

        def check(l, r):
            self.assertTrue(isinstance(l, DynamicInt))
            self.assertEqual(l, r)

        # test arithmetic
        check(2 * y + z, 4)
        check((10 - z) // 2, 4)
        check(1 // z, 0)
        check(-w + w**2, 2)
        check(x % z, 0)
        check(1 << z, 4)
        check(z | y, 3)
        check(min(y, z), 1)
        self.assertTrue(z > -2)
        with self.assertRaises(ZeroDivisionError):
            y % x

        # test pow operations preserve DynamicInt type
        check(w**2, 1)  # DynamicInt ** int
        check(2**z, 4)  # int ** DynamicInt
        check(y**x, 1)  # DynamicInt ** DynamicInt
        check(pow(z, 2), 4)  # pow(DynamicInt, int)
        self.assertTrue(isinstance(pow(y, 3, 5), DynamicInt))  # pow with modulo

        # math, numpy
        self.assertEqual(math.cos(x), y)
        self.assertEqual(math.prod([z, z], start=z), 8)
        self.assertEqual(np.arange(z)[y], 1)
        self.assertTrue(np.allclose(np.ones([y, z]).sum(axis=x), np.ones(z)))

        # test conversions
        self.assertTrue(isinstance(x + 2, int))
        self.assertTrue(isinstance(x + 2, DynamicInt))
        self.assertEqual(y / 2.0, 0.5)  # this could return DynamicFloat in future
        self.assertEqual(float(z), 2.0)
        self.assertFalse(bool(x))
        self.assertEqual(DynamicInt(x).real, x.real)

        # torch functions, scalar inputs
        self.assertEqual(torch.arange(z)[:w][x], 0)
        self.assertEqual(torch.add(torch.tensor(w), torch.tensor(w), alpha=z), -3)
        self.assertEqual(
            list(torch.nn.Linear(z, y)(torch.randn(z * 2, z)).shape), [4, 1]
        )
        self.assertEqual(z * torch.ones(z).sum(dim=x), 4)


instantiate_parametrized_tests(TestSymNumberMagicMethods)


class TestFloorDiv(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def python_floordiv(x, y):
        return x // y

    @staticmethod
    def torch_floordiv(x, y):
        # Note: we fully evaluate here since FloorDiv might not always do
        # that.
        shape_env = ShapeEnv()
        return shape_env.evaluate_expr(FloorDiv(x, y))

    @staticmethod
    def yield_test_cases(values, negate=True):
        for x, y in values:
            yield (x, y)
            if negate:
                yield (-x, y)
                yield (x, -y)
                yield (-x, -y)

    def test_floordiv_float_int(self):
        values = ((7, 2),)

        for x, y in TestFloorDiv.yield_test_cases(values):
            self.assertEqual(
                TestFloorDiv.python_floordiv(x, y), TestFloorDiv.torch_floordiv(x, y)
            )

    def test_floordiv_div_by_one(self):
        values = ((2, 1),)

        for x, y in TestFloorDiv.yield_test_cases(values):
            self.assertEqual(
                TestFloorDiv.python_floordiv(x, y), TestFloorDiv.torch_floordiv(x, y)
            )

    def test_floordiv_div_does_not_generate_non_int_rational(self):
        s14 = sympy.Symbol("s14", integer=True, positive=True)
        s37 = sympy.Symbol("s37", integer=True, positive=True)

        inner_expr = FloorDiv(s14, 2016)
        middle_expr = (24 * s37 + 672) * inner_expr
        numerator = middle_expr + 21
        denominator = 22
        result = FloorDiv(numerator, denominator)
        rationals = result.atoms(sympy.Rational)
        all_rationals_ints = all(r.q == 1 for r in rationals)
        self.assertTrue(all_rationals_ints)

    def test_floordiv_simplify(self):
        # Tests how we simplify or evaluate FloorDiv without free variables
        shape_env = ShapeEnv()
        result = 21
        exprs = (7 * FloorDiv(6, 2),)

        for expr in exprs:
            self.assertEqual(expr, result)
            self.assertEqual(expr.doit(deep=False), result)
            self.assertEqual(expr.doit(deep=True), result)
            self.assertEqual(sympy.simplify(expr), result)
            self.assertEqual(shape_env.simplify(expr), result)
            self.assertEqual(shape_env.evaluate_expr(expr), result)

    def test_clean_div_simplify(self):
        shape_env = ShapeEnv()
        x, y = sympy.symbols("x y", integer=True)
        divisor, other_divisor = sympy.symbols("C D", integer=True, positive=True)

        self.assertEqual(shape_env.simplify(2 * CleanDiv(x, 2)), x)
        self.assertEqual(
            shape_env.simplify(3 * CleanDiv(x, 2)),
            3 * CleanDiv(x, 2),
        )
        self.assertEqual(
            shape_env.simplify(
                divisor * CleanDiv(divisor * CleanDiv(x, divisor), divisor)
            ),
            x,
        )
        self.assertEqual(
            shape_env.simplify(
                divisor
                * CleanDiv(x, divisor)
                * other_divisor
                * CleanDiv(y, other_divisor)
            ),
            x * y,
        )

    @skipIfTorchDynamo("directly exercises ShapeEnv guard registration")
    def test_floordiv_simplify_with_divisibility_guard(self):
        shape_env = ShapeEnv()
        x = create_symint(shape_env, 4, duck=False)
        equality = x == 2 * (x // 2)

        self.assertFalse(statically_known_true(equality))
        torch._check(x % 2 == 0)
        self.assertTrue(statically_known_true(equality))
        self.assertEqual(
            shape_env.simplify((3 * (x // 2)).node.expr),
            3 * CleanDiv(x.node.expr, 2),
        )

    @skipIfTorchDynamo("directly exercises ShapeEnv runtime assertions")
    def test_floordiv_simplify_with_unbacked_runtime_assert(self):
        shape_env = ShapeEnv()
        x = shape_env.create_unbacked_symint()
        equality = x == 2 * (x // 2)

        self.assertFalse(statically_known_true(equality))
        torch._check(x % 2 == 0)
        self.assertFalse(statically_known_true(equality))

    def test_floordiv_assumptions(self):
        cases = (
            sympy.Symbol("i1", integer=True),
            sympy.Symbol("i2", integer=True),
        )

        for base, divisor in itertools.product(cases, repeat=2):

            def op():
                return FloorDiv(base, divisor)

            def is_complex(x):
                return x.is_integer is False and x.is_real is False and x.is_complex

            if is_complex(base) or is_complex(divisor):
                self.assertRaisesRegex(
                    TypeError,
                    (
                        r"unsupported operand type\(s\) for //: 'Symbol' and 'Symbol',"
                        r" expected integer or real"
                    ),
                    op,
                )
                continue

            op = op()

            # In regular Python, x//x == 1.0 if x is a float, but FloorDiv
            # always returns an integer 1 when both args are the same object.
            # This even works for Symbols with no assumptions specified.
            if base is divisor:
                self.assertTrue(op.is_integer)
                self.assertTrue(op.is_real)
            elif base.is_integer and divisor.is_integer:
                self.assertTrue(op.is_integer)
                self.assertTrue(op.is_real)
            else:
                self.assertEqual(op.is_integer, None)
                self.assertTrue(op.is_real)


class TestSympyMod(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_sympy_mod_plain_int_operands(self):
        # Regression test: when neither operand is symbolic, callers such as
        # the inductor lowering for operator.mod pass plain Python ints
        # instead of sympy objects. This used to crash with
        # AttributeError: 'int' object has no attribute 'is_nonnegative'.
        self.assertEqual(sym_node._sympy_mod(20, 8), 4)

    def test_sympy_mod_plain_int_operands_negative(self):
        # Mixed-sign operands must match Python's modulo semantics (result
        # takes the sign of the divisor), which routes through PythonMod
        # rather than sympy's Mod.
        self.assertEqual(sym_node._sympy_mod(-7, 3), -7 % 3)
        self.assertEqual(sym_node._sympy_mod(7, -3), 7 % -3)

    def test_sympy_mod_mixed_operands(self):
        # Only one operand being a plain int must still be normalized.
        self.assertEqual(sym_node._sympy_mod(20, sympy.Integer(8)), 4)
        self.assertEqual(sym_node._sympy_mod(sympy.Integer(20), 8), 4)

    def test_sympy_mod_sympy_operands(self):
        # Pre-existing behavior for actual sympy.Basic operands must be
        # unaffected by the plain-scalar normalization above.
        self.assertEqual(sym_node._sympy_mod(sympy.Integer(20), sympy.Integer(8)), 4)


class TestDimConstraints(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @skipIfTorchDynamo("mark_dynamic not supported")
    def test_simplify_max_1_0(self):
        x = torch.rand(10)
        torch._dynamo.mark_dynamic(x, 0, max=20, min=5)

        @torch.compile(fullgraph=True)
        def func(x, v):
            # test that statically_known_true
            if (v == 0 or v == 1) and not statically_known_true(
                max(v, (-1 + x.size()[0] // 2)) == (-1 + x.size()[0] // 2)
            ):
                raise AssertionError("error")

            if max(v, (-1 + x.size()[0] // 2)) == (-1 + x.size()[0] // 2):
                return x * 400
            else:
                return (x * 10) * 100

        # testing that this does not throw constraint violation error.
        self.assertEqual(func(x, 1), x * 400)
        self.assertEqual(func(x, 0), x * 400)

    def test_dim_constraints_reduce_congruences_simple(self):
        from sympy import Symbol

        s = Symbol("s", positive=True, integer=True)
        dim_constraints = DimConstraints({}, {}, set(), {})
        dim_constraints._congruences[s] = {
            (s / 2) % 2,
            (s / 2) % 8,
            (s / 2) % 4,
            s % 2,
            ((s / 16) + 2) % 4,
        }
        congruences = dim_constraints._reduce_congruences()
        self.assertEqual(congruences[s], {(s + 32) % 64})

    def test_dim_constraints_reduce_inequalities_simple(self):
        from sympy import Eq, Interval, Ne, Symbol
        from sympy.solvers.inequalities import reduce_inequalities

        s = Symbol("s", positive=True, integer=True)
        exprs = {
            s >= 2,
            Ne(8 * s, 16),
            Ne(s / 2, 1),
            Ne(16 * s, 32),
            s < 16,
            Ne(s, 2),
            s / 2 < 16,
            s / 2 > 1,
            s / 2 >= 2,
            Ne(3 * s / 2, 3),
        }
        solution = reduce_inequalities(exprs, s).as_set()
        self.assertEqual(solution, Interval.Ropen(4, 16))

        exprs.add(Eq(s / 2, 4))
        solution = reduce_inequalities(exprs, s).as_set()
        self.assertEqual(solution, {8})

    def test_dim_constraints_reduce_inequalities_error(self):
        from collections import defaultdict

        from sympy import Symbol
        from sympy.solvers.inequalities import reduce_inequalities

        from torch._dynamo.source import (
            LocalSource,
            TensorProperty,
            TensorPropertySource,
        )
        from torch.fx.experimental.symbolic_shapes import DynamicDimConstraintPrinter

        s0 = Symbol("s0", positive=True, integer=True)
        exprs = {
            4 * s0**3 - 4 * s0**2 + s0 <= 2147483647,
            s0 >= 2,
            s0**3 <= 2147483647,
            s0 <= 2147483647,
        }
        answer = reduce_inequalities(exprs, s0)

        symbol_to_source = defaultdict(list)
        symbol_to_source[s0].append(
            TensorPropertySource(
                base=LocalSource(local_name="a"), prop=TensorProperty.SIZE, idx=0
            )
        )
        dcp = DynamicDimConstraintPrinter(symbol_to_source, {})
        with self.assertRaisesRegex(
            AssertionError,
            "Unknown symbol.*created by constraints solver",
        ):
            dcp.doprint(answer)

    def test_dim_constraints_solve_full(self):
        from sympy import Eq, Integer, Ne, Symbol

        from torch._dynamo.source import (
            LocalSource,
            TensorProperty,
            TensorPropertySource,
        )

        src0 = TensorPropertySource(
            base=LocalSource(local_name="a"), prop=TensorProperty.SIZE, idx=0
        )
        src2 = TensorPropertySource(
            base=LocalSource(local_name="b"), prop=TensorProperty.SIZE, idx=0
        )
        src3 = TensorPropertySource(
            base=LocalSource(local_name="c"), prop=TensorProperty.SIZE, idx=0
        )
        src4 = TensorPropertySource(
            base=LocalSource(local_name="d"), prop=TensorProperty.SIZE, idx=0
        )

        src1 = TensorPropertySource(
            base=LocalSource(local_name="a"), prop=TensorProperty.SIZE, idx=2
        )
        src7 = TensorPropertySource(
            base=LocalSource(local_name="a"), prop=TensorProperty.SIZE, idx=3
        )

        src5 = TensorPropertySource(
            base=LocalSource(local_name="a"), prop=TensorProperty.SIZE, idx=1
        )
        src8 = TensorPropertySource(
            base=LocalSource(local_name="b"), prop=TensorProperty.SIZE, idx=1
        )

        src6 = TensorPropertySource(
            base=LocalSource(local_name="c"), prop=TensorProperty.SIZE, idx=1
        )
        src9 = TensorPropertySource(
            base=LocalSource(local_name="d"), prop=TensorProperty.SIZE, idx=1
        )
        src10 = TensorPropertySource(
            base=LocalSource(local_name="e"), prop=TensorProperty.SIZE, idx=1
        )

        src11 = TensorPropertySource(
            base=LocalSource(local_name="f"), prop=TensorProperty.SIZE, idx=1
        )
        src12 = TensorPropertySource(
            base=LocalSource(local_name="b"), prop=TensorProperty.SIZE, idx=2
        )

        s0 = Symbol("s0", positive=True, integer=True)
        s1 = Symbol("s1", positive=True, integer=True)
        s5 = Symbol("s5", positive=True, integer=True)
        s6 = Symbol("s6", positive=True, integer=True)
        symbol_to_source = {
            s0: [src0, src2, src3, src4],
            s1: [src1, src7],
            s5: [src5, src8],
            s6: [src6, src9, src10],
        }
        var_to_val = {s0: 8, s1: 96, s5: 22, s6: 21}
        marked_dynamic = {s0, s1, s5, s6}
        dim_constraints = DimConstraints(
            symbol_to_source, var_to_val, marked_dynamic, {}
        )
        dim_constraints.add_equality(src2, s0)
        dim_constraints.add_equality(src3, s0)
        dim_constraints.add_equality(src4, s0)
        dim_constraints.add_equality(src7, s1)
        dim_constraints.add_equality(src8, s5)
        dim_constraints.add_equality(src9, s6)
        dim_constraints.add_equality(src10, s6)
        dim_constraints.add_equality(src11, Integer(1))
        dim_constraints.add_equality(src12, Integer(3))

        dim_constraints.add(s1**2 <= 2147483647)
        dim_constraints.add(32 * s1**2 <= 2147483647)
        dim_constraints.add(s0 < 16)
        dim_constraints.add(Eq(Mod(s1, 2), 0))
        dim_constraints.add(Ne(FloorDiv(s1, 2), 1))
        dim_constraints.add(Ne((FloorDiv(s1, 2)) ** 2, 1))
        dim_constraints.add(32 * (FloorDiv(s1, 2)) ** 2 <= 2147483647)
        dim_constraints.add((FloorDiv(s1, 2)) ** 2 > 1)
        dim_constraints.add(Ne(FloorDiv(s1, 2), 1))
        dim_constraints.add(
            64 * (FloorDiv((FloorDiv(s1, 2) - 1), 2)) ** 2
            + 128 * (FloorDiv((FloorDiv(s1, 2) - 1), 2))
            + 64
            <= 2147483647
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 2) + 1, 1))
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 2)) ** 2
                + 2 * (FloorDiv((FloorDiv(s1, 2) - 1), 2))
                + 1,
                1,
            )
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 2) + 1, 1))
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 2)) ** 2
            + 2 * (FloorDiv((FloorDiv(s1, 2) - 1), 2))
            + 1
            > 1
        )
        dim_constraints.add(
            128 * (FloorDiv((FloorDiv(s1, 2) - 1), 4)) ** 2
            + 256 * (FloorDiv((FloorDiv(s1, 2) - 1), 4))
            + 128
            <= 2147483647
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 4) + 1, 1))
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 4)) ** 2
                + 2 * (FloorDiv((FloorDiv(s1, 2) - 1), 4))
                + 1,
                1,
            )
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 4) + 1, 1))
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 4)) ** 2
            + 2 * (FloorDiv((FloorDiv(s1, 2) - 1), 4))
            + 1
            > 1
        )
        dim_constraints.add(
            256 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            + 512 * (FloorDiv((FloorDiv(s1, 2) - 1), 8))
            + 256
            <= 2147483647
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) + 1, 1))
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                + 2 * (FloorDiv((FloorDiv(s1, 2) - 1), 8))
                + 1,
                1,
            )
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) + 1, 1))
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            + 2 * (FloorDiv((FloorDiv(s1, 2) - 1), 8))
            + 1
            > 1
        )
        dim_constraints.add(FloorDiv((FloorDiv(s1, 2) - 1), 8) + 1 >= 3)
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
            <= 2147483647
        )
        dim_constraints.add(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1 >= 0)
        dim_constraints.add(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1 >= 1)
        dim_constraints.add(
            Ne(
                60 * s0 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120 * s0 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60 * s0,
                0,
            )
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1, 1))
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 1,
                1,
            )
        )
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 1,
                0,
            )
        )
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 1
            >= 0
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1, 0))
        dim_constraints.add(
            1
            < 60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1, -1))
        dim_constraints.add(
            Ne(
                60 * s0 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120 * s0 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60 * s0,
                120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 120,
            )
        )
        dim_constraints.add(
            120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 120
            > 0
        )
        dim_constraints.add(
            Eq(
                60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2 * (Mod(s0, 2))
                - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8) * Mod(s0, 2)
                + 60 * (Mod(s0, 2)),
                0,
            )
        )
        dim_constraints.add(
            Ne(
                120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 120,
                0,
            )
        )
        dim_constraints.add(
            Ne(
                60
                * (FloorDiv(s0, 2))
                * (FloorDiv(s0, (FloorDiv(s0, 2))))
                * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120
                * FloorDiv(s0, 2)
                * FloorDiv(s0, (FloorDiv(s0, 2)))
                * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60 * (FloorDiv(s0, 2)) * (FloorDiv(s0, (FloorDiv(s0, 2)))),
                0,
            )
        )
        dim_constraints.add(Ne(FloorDiv(s0, 2), 1))
        dim_constraints.add(
            Ne(
                60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60,
                0,
            )
        )
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
            >= 0
        )
        dim_constraints.add(
            1
            < 60
            * (FloorDiv(s0, (FloorDiv(s0, 2))))
            * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv(s0, (FloorDiv(s0, 2))) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60 * (FloorDiv(s0, (FloorDiv(s0, 2))))
        )
        dim_constraints.add(Ne(16 * s0, 32))
        dim_constraints.add(Eq(16 * (Mod(s0, 2)), 0))
        dim_constraints.add(Ne(16 * s0, 32))
        dim_constraints.add(Eq(16 * (Mod(s0, 2)), 0))
        dim_constraints.add(FloorDiv(s0, 2) >= 2)
        dim_constraints.add(Ne(FloorDiv(s0, 2), 1))
        dim_constraints.add(1 < FloorDiv(s0, 2))
        dim_constraints.add(Ne(s0, 2))
        dim_constraints.add(
            60
            * (FloorDiv(s0, (FloorDiv(s0, 2))))
            * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv(s0, (FloorDiv(s0, 2))) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60 * (FloorDiv(s0, (FloorDiv(s0, 2))))
            >= 60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
        )
        dim_constraints.add(
            60
            * (FloorDiv(s0, 2))
            * (FloorDiv(s0, (FloorDiv(s0, 2))))
            * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120
            * FloorDiv(s0, 2)
            * FloorDiv(s0, (FloorDiv(s0, 2)))
            * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60 * (FloorDiv(s0, 2)) * (FloorDiv(s0, (FloorDiv(s0, 2))))
            > 0
        )
        dim_constraints.add(
            Ne(
                60
                * (FloorDiv(s0, 2))
                * (FloorDiv(s0, (FloorDiv(s0, 2))))
                * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120
                * FloorDiv(s0, 2)
                * FloorDiv(s0, (FloorDiv(s0, 2)))
                * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60 * (FloorDiv(s0, 2)) * (FloorDiv(s0, (FloorDiv(s0, 2)))),
                3 * (FloorDiv(s0, 2)) * (FloorDiv(s0, (FloorDiv(s0, 2)))),
            )
        )
        dim_constraints.add(
            Ne(
                20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 20,
                0,
            )
        )
        dim_constraints.add(
            20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 20
            >= 0
        )
        dim_constraints.add(
            Ne(
                20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 20,
                20,
            )
        )
        dim_constraints.add(
            Ne(
                20
                * (
                    Mod(
                        1,
                        (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                        - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                        + 1,
                    )
                ),
                0,
            )
        )
        dim_constraints.add(
            Ne(
                20
                * (FloorDiv((FloorDiv(s1, 2) - 1), 8))
                * (
                    Mod(
                        1,
                        (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                        / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                        - 2
                        * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                        / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                        + 1 / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1),
                    )
                )
                - 20
                * Mod(
                    1,
                    (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                    / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                    - 2
                    * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                    / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                    + 1 / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1),
                ),
                0,
            )
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1, 1))
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 1
            >= 1
        )
        dim_constraints.add(
            20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 20
            >= 0
        )
        dim_constraints.add(
            20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 20
            >= 1
        )
        dim_constraints.add(
            20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 20
            >= 2
        )
        dim_constraints.add(
            20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 20
            > 1
        )
        dim_constraints.add(
            20 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 40 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 20
            < 60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
        )
        dim_constraints.add(
            Ne(
                60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60,
                60,
            )
        )
        dim_constraints.add(
            Ne(
                FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1,
                (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 1,
            )
        )
        dim_constraints.add(
            Eq(
                (FloorDiv((FloorDiv(s1, 2) - 1), 8))
                * (
                    Mod(
                        (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                        / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                        - 2
                        * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                        / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                        + 1 / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1),
                        1,
                    )
                )
                - Mod(
                    (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                    / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                    - 2
                    * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                    / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1)
                    + 1 / (FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1),
                    1,
                ),
                0,
            )
        )
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 1,
                FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1,
            )
        )
        dim_constraints.add(Ne(8 * s0, 16))
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
            >= (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 1
        )
        dim_constraints.add(
            60
            * (FloorDiv(s0, (FloorDiv(s0, 2))))
            * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv(s0, (FloorDiv(s0, 2))) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60 * (FloorDiv(s0, (FloorDiv(s0, 2))))
            <= 2147483647
        )
        dim_constraints.add(
            90 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 180 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 90
            <= 2147483647
        )
        dim_constraints.add(FloorDiv(s0, 2) < 16)
        dim_constraints.add(FloorDiv(s0, 2) > 1)
        dim_constraints.add(
            Ne(
                90 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 180 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 90 * (FloorDiv(s0, 2)),
                0,
            )
        )
        dim_constraints.add(
            1
            < 90 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 180 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 90
        )
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 2 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 1
            > 1
        )
        dim_constraints.add(
            60
            * (FloorDiv(s0, (FloorDiv(s0, 2))))
            * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv(s0, (FloorDiv(s0, 2))) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60 * (FloorDiv(s0, (FloorDiv(s0, 2))))
            > 1
        )
        dim_constraints.add(
            Ne(
                60 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60 * (FloorDiv(s0, 2)),
                0,
            )
        )
        dim_constraints.add(
            90 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 180 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 90
            > 1
        )
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
            > 1
        )
        dim_constraints.add(
            Ne(
                60 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 120 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 60 * (FloorDiv(s0, 2)),
                3 * (FloorDiv(s0, 2)),
            )
        )
        dim_constraints.add(
            60 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60 * (FloorDiv(s0, 2))
            > 0
        )
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
            > 0
        )
        dim_constraints.add(
            Ne(
                120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 120,
                0,
            )
        )
        dim_constraints.add(
            1
            < 120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 120
        )
        dim_constraints.add(
            Ne(
                120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 120,
                6,
            )
        )
        dim_constraints.add(
            120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 120
            > 0
        )
        dim_constraints.add(
            Ne(
                120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 120,
                0,
            )
        )
        dim_constraints.add(
            120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 120
            <= 2147483647
        )
        dim_constraints.add(
            120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 120
            <= 20480
        )
        dim_constraints.add(
            Ne(
                90 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 180 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 90,
                0,
            )
        )
        dim_constraints.add(
            120 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 240 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 120
            > 1
        )
        dim_constraints.add(
            90 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 180 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 90
            <= 20480
        )
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 120 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 60
            <= 20480
        )
        dim_constraints.add(
            Ne(
                240 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 480 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 240,
                0,
            )
        )
        dim_constraints.add(Eq(6 * s5, 132))
        dim_constraints.add(Eq(4, FloorDiv(s0, 2)))
        dim_constraints.add(Eq(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1, 4))
        dim_constraints.add(
            Ne(
                64 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 128 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 64 * (FloorDiv(s0, 2)),
                0,
            )
        )
        dim_constraints.add(
            1
            < 64 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 128 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 64
        )
        dim_constraints.add(
            64 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 128 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 64
            <= 2147483647
        )
        dim_constraints.add(
            64 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 128 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 64
            > 1
        )
        dim_constraints.add(
            62 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 124 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 62
            <= 2147483647
        )
        dim_constraints.add(
            Ne(
                62 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 124 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 62 * (FloorDiv(s0, 2)),
                0,
            )
        )
        dim_constraints.add(
            1
            < 62 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 124 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 62
        )
        dim_constraints.add(Ne(3 * (FloorDiv(s0, 2)), 3))
        dim_constraints.add(Ne(3 * (FloorDiv(s0, 2)), 3))
        dim_constraints.add(Eq(FloorDiv(s0, 2), 4))
        dim_constraints.add(Eq(4, FloorDiv(s0, 2)))
        dim_constraints.add(Eq(FloorDiv(s0, 2), 4))
        dim_constraints.add(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 1 >= 3)
        dim_constraints.add(
            64 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 384 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 576
            <= 2147483647
        )
        dim_constraints.add(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 3 >= 0)
        dim_constraints.add(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 3 >= 1)
        dim_constraints.add(
            Ne(
                64 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 384 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 576 * (FloorDiv(s0, 2)),
                0,
            )
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 3, 1))
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 9,
                1,
            )
        )
        dim_constraints.add(
            Ne(
                (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 9,
                0,
            )
        )
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 9
            >= 0
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 3, 0))
        dim_constraints.add(
            1
            < 64 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 384 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 576
        )
        dim_constraints.add(Ne(FloorDiv((FloorDiv(s1, 2) - 1), 8) - 3, 1))
        dim_constraints.add(
            Ne(
                64 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 384 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 576 * (FloorDiv(s0, 2)),
                256,
            )
        )
        dim_constraints.add(
            Eq(
                64
                * (
                    Mod(
                        (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                        - 6 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                        + 9 * (FloorDiv(s0, 2)),
                        4,
                    )
                ),
                0,
            )
        )
        dim_constraints.add(
            Eq(
                FloorDiv(s0, 2),
                FloorDiv(
                    (
                        (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                        - 6 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                        + 9 * (FloorDiv(s0, 2))
                    ),
                    4,
                ),
            )
        )
        dim_constraints.add(
            Eq(
                FloorDiv(
                    (
                        (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                        - 6 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                        + 9 * (FloorDiv(s0, 2))
                    ),
                    4,
                ),
                FloorDiv(s0, 2),
            )
        )
        dim_constraints.add(
            Ne(64 * (Mod(FloorDiv((FloorDiv(s1, 2) - 1), 8) + 1, 4)), 0)
        )
        dim_constraints.add(
            Eq(
                64
                * (
                    Mod(
                        (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                        - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                        + 1,
                        4,
                    )
                ),
                0,
            )
        )
        dim_constraints.add(
            64 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 384 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 576 * (FloorDiv(s0, 2))
            > 0
        )
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 9
            >= 1
        )
        dim_constraints.add(
            Eq(
                64 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 384 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 576,
                256,
            )
        )
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 360 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 540
            <= 2147483647
        )
        dim_constraints.add(
            Ne(
                60 * (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 360 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 540 * (FloorDiv(s0, 2)),
                0,
            )
        )
        dim_constraints.add(
            1
            < 60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 360 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 540
        )
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 9
            <= 2147483647
        )
        dim_constraints.add(
            Ne(
                (FloorDiv(s0, 2)) * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
                - 6 * FloorDiv(s0, 2) * FloorDiv((FloorDiv(s1, 2) - 1), 8)
                + 9 * (FloorDiv(s0, 2)),
                0,
            )
        )
        dim_constraints.add(
            1
            < (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 9
        )
        dim_constraints.add(
            (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 6 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 9
            > 1
        )
        dim_constraints.add(
            60 * (FloorDiv((FloorDiv(s1, 2) - 1), 8)) ** 2
            - 360 * FloorDiv((FloorDiv(s1, 2) - 1), 8)
            + 540
            > 1
        )
        dim_constraints.add(s0 >= 2)
        dim_constraints.add(s1 >= 2)
        dim_constraints.add(s6 >= 2)
        dim_constraints.add(s5 >= 2)

        dim_constraints.solve()
        self.assertEqual(
            dim_constraints._static_results,
            {
                "L['c'].size()[0] == 8",
                "L['d'].size()[0] == 8",
                "L['a'].size()[2] == 96",
                "L['f'].size()[1] == 1",
                "L['a'].size()[3] == 96",
                "L['b'].size()[2] == 3",
                "L['b'].size()[1] == 22",
                "L['b'].size()[0] == 8",
                "L['a'].size()[1] == 22",
                "L['a'].size()[0] == 8",
            },
        )
        self.assertEqual(
            dim_constraints._dynamic_results,
            {
                "2 <= L['c'].size()[1]",
                "L['d'].size()[1] == L['c'].size()[1]",
                "L['e'].size()[1] == L['c'].size()[1]",
            },
        )


class TestGuardsExpressions(TestCase):
    """
    Tests the guards-related methods used by the inductor FX graph cache.
    """

    hw_classification = HardwareClassification.GENERIC

    def test_skipped_guards_are_only_formatted_for_the_log(self):
        from torch._dynamo.source import LocalSource
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        mode = FakeTensorMode(shape_env=shape_env)
        x = mode.from_tensor(torch.randn(4, 3), static_shapes=True)

        def produce():
            refs = []

            def source_ref(source):
                refs.append(source)
                return source.name

            guards = shape_env.produce_guards([x], [LocalSource("x")], source_ref)
            return guards, len(refs)

        self.assertEqual(produce(), ([], 0))
        with self.assertLogs("torch.fx.experimental.symbolic_shapes", "DEBUG") as logs:
            self.assertEqual(produce(), ([], 5))
        self.assertIn("Skipping guard L['x'].size()[0] == 4", "\n".join(logs.output))

    def test_equality_guard_of_produce_guards_points_at_its_caller(self):
        import os

        from torch._dynamo.source import (
            LocalSource,
            TensorProperty,
            TensorPropertySource,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import EqualityConstraint

        shape_env = ShapeEnv()
        mode = FakeTensorMode(shape_env=shape_env)
        context = StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC])
        sources = [LocalSource("x"), LocalSource("y")]
        x, y = (
            mode.from_tensor(torch.randn(4), symbolic_context=context, source=s)
            for s in sources
        )
        sizes = [TensorPropertySource(s, TensorProperty.SIZE, 0) for s in sources]
        equalities = EqualityConstraint(
            source_pairs=[(sizes[0], sizes[1])],
            derived_equalities=[],
            phantom_symbols=[],
            relaxed_sources=set(),
            warn_only=False,
        )
        shape_env.produce_guards([x, y], sources, equalities_inputs=equalities)
        # The guard that produce_guards adds for the equality is blamed on the
        # frame that called it, not on a frame of the ShapeEnv implementation.
        (guard,) = shape_env.guards
        self.assertIsInstance(guard.expr, sympy.Eq)
        filename = guard.sloc.framework_loc.filename
        self.assertEqual(os.path.basename(filename), os.path.basename(__file__))

    def test_bound_of_a_spec_variable_points_at_the_wiring_caller(self):
        import os

        from torch.fx.experimental.dynamic_spec import IntVar
        from torch.fx.experimental.symbolic_shapes import _wire_spec_slot

        shape_env = ShapeEnv()
        size = shape_env.create_unbacked_symint()
        _wire_spec_slot(IntVar("a", min=3), size)
        # The bound comes from a torch._check inside the spec wiring, and is
        # blamed on the frame that called it.
        slocs = shape_env.var_to_range_sloc[size.node.expr]
        self.assertEqual(shape_env.var_to_range[size.node.expr].lower, 3)
        filename = slocs.lower.framework_loc.filename
        self.assertEqual(os.path.basename(filename), os.path.basename(__file__))

    def test_guards_gt_lt(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 6)
        s1 = create_symint(shape_env, 7)
        s2 = create_symint(shape_env, 5)

        guard_int(sym_int(s0 > 5))
        guard_int(sym_int(s0 < 7))

        guards = shape_env.produce_guards_expression([s0])

        self.assertTrue(
            shape_env.evaluate_guards_expression(guards, [guarding_hint_or_throw(s0)])
        )
        self.assertFalse(
            shape_env.evaluate_guards_expression(guards, [guarding_hint_or_throw(s1)])
        )
        self.assertFalse(
            shape_env.evaluate_guards_expression(guards, [guarding_hint_or_throw(s2)])
        )

    def test_guards_or_precedence(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 120, duck=False)
        b = create_symint(shape_env, 5, duck=False)

        guard_bool(a == 120)
        guard_bool(sym_or(b == 1, b == 5))

        guards = shape_env.produce_guards_expression([a, b])
        self.assertTrue(shape_env.evaluate_guards_expression(guards, [120, 5]))
        self.assertFalse(shape_env.evaluate_guards_expression(guards, [70, 5]))
        self.assertFalse(shape_env.evaluate_guards_expression(guards, [120, 1]))

    def test_guards_trailing_or_precedence(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 10, duck=False)
        b = create_symint(shape_env, 3, duck=False)
        c = create_symint(shape_env, 4, duck=False)

        guard_bool(a == 10)
        guard_bool(sym_or(b != 5, c != 6))

        guards = shape_env.produce_guards_expression([a, b, c])
        self.assertIn("(L['t1'] != 5 or L['t2'] != 6)", guards)
        self.assertTrue(shape_env.evaluate_guards_expression(guards, [10, 3, 4]))
        self.assertFalse(shape_env.evaluate_guards_expression(guards, [99, 3, 4]))
        self.assertFalse(shape_env.evaluate_guards_expression(guards, [10, 5, 6]))
        self.assertFalse(shape_env.evaluate_guards_expression(guards, [10, 3, 1]))

    def test_guards_single_or_and_only_no_redundant_parens(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 5, duck=False)
        with mock.patch.object(
            shape_env,
            "produce_guards",
            return_value=["L['t0'] == 1 or L['t0'] == 5"],
        ):
            guards_single = shape_env.produce_guards_expression([a])
        self.assertEqual(guards_single, "L['t0'] == 1 or L['t0'] == 5")

        with mock.patch.object(
            shape_env,
            "produce_guards",
            return_value=["L['t0'] > 5", "L['t0'] < 7"],
        ):
            guards_and = shape_env.produce_guards_expression([a])
        self.assertEqual(guards_and, "L['t0'] > 5 and L['t0'] < 7")

    def test_guards_float_print(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 3)
        guard_bool(2 / s0 == 2 / 3)
        guards = shape_env.produce_guards_expression([s0])
        self.assertTrue(
            shape_env.evaluate_guards_expression(guards, [guarding_hint_or_throw(s0)])
        )

    def test_deserialize_symexpr_keeps_symbolic(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 24)
        expr = shape_env.deserialize_symexpr(f"128*{s0.node.expr}")
        # Must stay symbolic; collapsing to the hint (3072) is the bug this guards.
        self.assertIsInstance(expr, torch.SymInt)
        self.assertEqual(str(expr.node.expr), f"128*{s0.node.expr}")

    def test_deserialize_symexpr_unbacked_int_symbol(self):
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        out = shape_env.deserialize_symexpr(str(u0.node.expr))
        self.assertIsInstance(out, torch.SymInt)
        self.assertIs(out.node.pytype, int)
        # No backed_var_to_val entry, so it binds hintless.
        self.assertIsNone(out.node.hint)

    def test_deserialize_symexpr_float_symbol(self):
        shape_env = ShapeEnv()
        f0 = shape_env.create_unbacked_symfloat()
        out = shape_env.deserialize_symexpr(str(f0.node.expr))
        # A float symbol must not be rebuilt as an int.
        self.assertIsInstance(out, torch.SymFloat)
        self.assertIs(out.node.pytype, float)

    def test_deserialize_symexpr_float_hint_not_truncated(self):
        shape_env = ShapeEnv()
        f0 = make_symbol(SymT.FLOAT, 0)
        shape_env.var_to_range[f0] = ValueRanges(-sympy.oo, sympy.oo)
        shape_env.backed_var_to_val[f0] = sympy.Float(1.5)
        shape_env.name_to_symbol[f0.name] = f0  # create_symbol does this
        out = shape_env.deserialize_symexpr(str(f0))
        self.assertIsInstance(out, torch.SymFloat)
        self.assertEqual(out.node.hint, 1.5)

    def test_deserialize_symexpr_singleton_int_symbol(self):
        # Nested-tensor symbols land in backed_var_to_val but deliberately get no
        # var_to_range entry, so a namespace built from var_to_range alone raises
        # NameError. Their SingletonInt is not a scalar, so they bind hintless.
        shape_env = ShapeEnv()
        s0 = make_symbol(SymT.SIZE, 0, positive=True, integer=True)
        shape_env.backed_var_to_val[s0] = SingletonInt(1, coeff=1)
        shape_env.name_to_symbol[s0.name] = s0  # create_symbol does this
        self.assertNotIn(s0, shape_env.var_to_range)
        out = shape_env.deserialize_symexpr(str(s0))
        self.assertIsInstance(out, torch.SymInt)
        self.assertIsNone(out.node.hint)

    def test_deserialize_symexpr_add_backed_var_to_val_symbol(self):
        # add_backed_var_to_val does not populate var_to_range either.
        shape_env = ShapeEnv()
        s0 = make_symbol(SymT.SIZE, 0, positive=True, integer=True)
        shape_env.add_backed_var_to_val(s0, 7)
        self.assertNotIn(s0, shape_env.var_to_range)
        out = shape_env.deserialize_symexpr(str(s0))
        self.assertIsInstance(out, torch.SymInt)
        self.assertEqual(out.node.hint, 7)

    def test_deserialize_symexpr_resolves_sympy_interp_names(self):
        # Lazy locals must fall through to SYMPY_INTERP for non-symbol names.
        shape_env = ShapeEnv()
        self.assertEqual(shape_env.deserialize_symexpr("math.trunc(3.7)"), 3)

    def test_deserialize_symexpr_replay_under_translation_validation(self):
        # deserialize_symexpr creates an FX placeholder / z3 var per symbol, so it
        # has to be a recorded event: translation validation replays self.events
        # onto a fresh ShapeEnv, and an unrecorded placeholder makes that replay
        # fail with "Node sN not found in name_to_node". Dropping
        # @record_shapeenv_event() from deserialize_symexpr fails this test.
        from torch.fx.experimental import _config as fx_config
        from torch.fx.experimental.recording import replay_shape_env_events
        from torch.fx.experimental.validator import _HAS_Z3

        if not _HAS_Z3:
            self.skipTest("translation validation requires z3")

        with fx_config.patch(translation_validation=True):
            shape_env = ShapeEnv()
            # Recording is only on when translation validation is, which is the
            # configuration the decorator exists for.
            self.assertTrue(shape_env.should_record_events)

            a = create_symint(shape_env, 24).node.expr
            out = shape_env.deserialize_symexpr(f"{a} * 2")
            self.assertEqual(out.node.expr, a * 2)

            shape_env.check_equal(replay_shape_env_events(shape_env.events))

    def test_ignorable_fresh_unbacked_symbols_replay(self):
        # select/slice at a data-dependent index mark their fresh storage
        # offset ignorable (#207456). Like the pending list, the ignorable list
        # is per-op state that events don't record, so it must not break
        # replay, including when marked under ignore_fresh_unbacked_symbols()
        # (e.g. Dynamo's __setitem__).
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.recording import replay_shape_env_events

        shape_env = ShapeEnv(should_record_events=True)
        with FakeTensorMode(shape_env=shape_env):
            x = torch.empty(4, 5)
            u0 = shape_env.create_unbacked_symint()
            with shape_env.ignore_fresh_unbacked_symbols():
                x[u0] = 0
                x[u0:, u0:] = 0
            shape_env.check_equal(replay_shape_env_events(shape_env.events))

            y = x[u0]
            self.assertIn(
                y.storage_offset().node.expr,
                shape_env.ignorable_fresh_unbacked_symbols,
            )
            shape_env.check_equal(replay_shape_env_events(shape_env.events))

    def test_deserialize_symexpr_unregistered_symbol_is_descriptive(self):
        # name_to_symbol is a hand-maintained index across every mint site, so a
        # site that forgets to register is reachable by omission. Such a symbol
        # must not surface as a context-free NameError out of eval.
        shape_env = ShapeEnv()
        s = create_symint(shape_env, 24).node.expr
        del shape_env.name_to_symbol[s.name]

        with self.assertRaisesRegex(AssertionError, f"{s.name} is shaped like"):
            shape_env.deserialize_symexpr(f"{s.name} * 2")

        # The message has to name the expression, since eval alone would not say
        # which stride it came from.
        with self.assertRaisesRegex(AssertionError, r"Deserializing: .* \* 2"):
            shape_env.deserialize_symexpr(f"{s.name} * 2")

    def test_deserialize_symexpr_max_min_installs_no_guard(self):
        # SymExprPrinter must not render Max/Min as builtin max()/min(): those
        # pick a branch by evaluating `a > b`, which guards and collapses the
        # expression to whichever operand won. The 3-arg case covers sympy's
        # n-ary Max, which binary torch.sym_max cannot be handed directly.
        from torch.fx.experimental.symbolic_shapes import SymExprPrinter
        from torch.utils._sympy.functions import Max, Min

        shape_env = ShapeEnv()
        a = create_symint(shape_env, 24).node.expr
        b = create_symint(shape_env, 36).node.expr
        printer = SymExprPrinter()
        num_guards = len(shape_env.guards)

        # Arg order is sympy's canonical one, so only assert the callee.
        self.assertIn("torch.sym_max", printer.doprint(Max(a, b)))
        self.assertIn("torch.sym_min", printer.doprint(Min(a, b)))

        for expr in (Max(a, b), Min(a, b), Max(a, b, 128)):
            out = shape_env.deserialize_symexpr(printer.doprint(expr))
            self.assertEqual(out.node.expr, expr)
            self.assertEqual(len(shape_env.guards), num_guards)

    @skipIfTorchDynamo("Not a TorchDynamo suitable test")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_guard_or_true(self):
        from torch.fx.experimental.symbolic_shapes import guard_or_true

        def func(a, b):
            x = a.item()
            if guard_or_true(x == 1):
                return b * 10
            else:
                return b * 20

        # eager.
        self.assertEqual(func(torch.tensor([1]), torch.tensor([1])), torch.tensor([10]))
        self.assertEqual(func(torch.tensor([2]), torch.tensor([1])), torch.tensor([20]))

        # compile with unbacked.
        unbacked_func = torch.compile(func, dynamic=True, fullgraph=True)
        a = torch.tensor([1])
        b = torch.tensor([1])
        unbacked_func(a, b)

        # always return b*10
        self.assertEqual(
            unbacked_func(torch.tensor([1]), torch.tensor([1])), torch.tensor([10])
        )
        self.assertEqual(
            unbacked_func(torch.tensor([2]), torch.tensor([1])), torch.tensor([10])
        )

        # Test that statically known true works.
        def func2(a, b):
            x = a.item()
            if guard_or_true(x != x):
                return b * 10
            else:
                return b * 20

        unbacked_func2 = torch.compile(func2, dynamic=True, fullgraph=True)
        a = torch.tensor([1])
        b = torch.tensor([1])
        unbacked_func2(a, b)
        # always return b*20
        self.assertEqual(
            unbacked_func2(torch.tensor([1]), torch.tensor([1])), torch.tensor([20])
        )
        self.assertEqual(
            unbacked_func2(torch.tensor([2]), torch.tensor([1])), torch.tensor([20])
        )

        # Test backed_size_oblivious
        with torch.fx.experimental._config.patch("backed_size_oblivious", True):

            def func3(a, b):
                if guard_or_true(a.size()[0] != 9):
                    return b * 10
                else:
                    return b * 20

            compiled = torch.compile(func3, dynamic=True, fullgraph=True)
            a = torch.rand(9, 2)
            b = torch.rand(3, 4)

            self.assertEqual(func3(a, b), b * 20)
            self.assertEqual(compiled(a, b), b * 10)

    @skipIfTorchDynamo("Not a TorchDynamo suitable test")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_guard_or_false(self):
        from torch.fx.experimental.symbolic_shapes import guard_or_false

        def func(a, b):
            x = a.item()
            if guard_or_false(x == 1):
                return b * 10
            else:
                return b * 20

        # eager.
        self.assertEqual(func(torch.tensor([1]), torch.tensor([1])), torch.tensor([10]))
        self.assertEqual(func(torch.tensor([2]), torch.tensor([1])), torch.tensor([20]))

        # compile with unbacked.
        unbacked_func = torch.compile(func, dynamic=True, fullgraph=True)
        a = torch.tensor([1])
        b = torch.tensor([1])
        unbacked_func(a, b)

        # always return b*20
        self.assertEqual(
            unbacked_func(torch.tensor([1]), torch.tensor([1])), torch.tensor([20])
        )
        self.assertEqual(
            unbacked_func(torch.tensor([2]), torch.tensor([1])), torch.tensor([20])
        )

        # Test that statically known true works.
        def func2(a, b):
            x = a.item()
            if guard_or_false(x == x):
                return b * 10
            else:
                return b * 20

        unbacked_func2 = torch.compile(func2, dynamic=True, fullgraph=True)
        a = torch.tensor([1])
        b = torch.tensor([1])
        unbacked_func2(a, b)
        # always return b*10
        self.assertEqual(
            unbacked_func2(torch.tensor([1]), torch.tensor([1])), torch.tensor([10])
        )
        self.assertEqual(
            unbacked_func2(torch.tensor([2]), torch.tensor([1])), torch.tensor([10])
        )

        # Test backed_size_oblivious
        with torch.fx.experimental._config.patch("backed_size_oblivious", True):

            def func3(a, b):
                if guard_or_false(a.size()[0] == 9):
                    return b * 10
                else:
                    return b * 20

            compiled = torch.compile(func3, dynamic=True, fullgraph=True)
            a = torch.rand(9, 2)
            b = torch.rand(3, 4)

            self.assertEqual(func3(a, b), b * 10)
            self.assertEqual(compiled(a, b), b * 20)

    def test_guards_float_div(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 8)
        s1 = create_symint(shape_env, 7)

        guard_int(sym_int(s0 / 2.0))
        guards = shape_env.produce_guards_expression([s0])

        self.assertIn("math.trunc(", guards)
        self.assertIn("float(", guards)
        self.assertTrue(
            shape_env.evaluate_guards_expression(guards, [guarding_hint_or_throw(s0)])
        )
        self.assertFalse(
            shape_env.evaluate_guards_expression(guards, [guarding_hint_or_throw(s1)])
        )

    @skipIfTorchDynamo("Attempt to trace generator")
    @torch.fx.experimental._config.patch("use_duck_shape", False)
    def test_size_comparison_no_recompile(self):
        """
        Test that size comparisons don't cause recompilation.
        When comparing x.size() == b.size() with different sizes,
        the compiled function should only compile once.
        We should not guard in sizes of the inner elements.
        """
        cnt = CompileCounter()

        @torch.compile(fullgraph=True, dynamic=True, backend=cnt)
        def f(x, b):
            if x.size() == b.size():
                return x
            return x * 2

        # First call: shapes differ (1, 2) vs (2, 4, 9), so if branch is False
        f(torch.rand(10, 2), torch.rand(20, 4, 9))

        # Second call: shapes differ again (1, 2) vs (1, 4, 9), so if branch is False
        f(torch.rand(10, 2), torch.rand(10, 4, 9))

        # Should only compile once despite different input shapes
        self.assertEqual(
            cnt.frame_count,
            1,
            lambda msg: f"{msg}\nExpected 1 compilation, got {cnt.frame_count}. "
            f"Size comparison should not cause recompilation.",
        )

    @skipIfTorchDynamo("Test uses torch.compile")
    def test_python_mod_padding_no_recompile(self):
        """
        Test that padding with PythonMod and slicing back to original size
        doesn't cause guards or recompilation.
        """
        cnt = CompileCounter()

        @torch.compile(backend=cnt, dynamic=True)
        def func(x):
            # Padding to align to multiple of 4
            padding = (-x.size()[0]) % 4
            aligned_size = x.size()[0] + padding
            tensor = torch.empty(aligned_size, x.size()[1])
            # Do some work on padded tensor
            tensor = tensor * 100
            # Remove padding with slicing
            remove_padding = tensor[0 : x.size()[0], ...]
            # View should work without guards since shapes match
            return remove_padding.view(x.size())

        # First call we pass something does not need padding
        result1 = func(torch.rand(4, 10))
        self.assertEqual(result1.shape, (4, 10))

        # Second call with different size needs padding
        result1 = func(torch.rand(10, 12))
        self.assertEqual(result1.shape, (10, 12))

        # Should only compile once despite different input shapes
        self.assertEqual(
            cnt.frame_count,
            1,
            lambda msg: f"{msg}\nExpected 1 compilation, got {cnt.frame_count}. "
            f"PythonMod padding should not cause recompilation.",
        )

        # test with unbacked.
        torch._dynamo.reset()

        a = torch.rand(10, 10)
        torch._dynamo.decorators.mark_unbacked(a, 0)
        torch._dynamo.decorators.mark_unbacked(a, 1)
        result1 = func(a)
        self.assertEqual(result1.shape, (10, 10))

        result1 = func(torch.rand(4, 10))
        self.assertEqual(result1.shape, (4, 10))

        self.assertEqual(cnt.frame_count, 2)

    def test_remove_symbols_without_guarding(self):
        from torch._functorch.partitioners import _remove_symbols_without_guarding

        shape_env = ShapeEnv()

        x = create_fake_tensor_with_dynamic_size(
            torch.randn(5, 8),
            shape_env,
            dynamic_sizes=[
                DimDynamic.DYNAMIC,
                DimDynamic.DYNAMIC,
            ],
            dynamic_strides=[
                DimDynamic.INFER_STRIDE,
                DimDynamic.INFER_STRIDE,
            ],
        )

        self.assertEqual(f"{x.stride()}", "(s49, 1)")
        self.assertEqual(f"{x.shape}", "torch.Size([s26, s49])")

        x_clean = _remove_symbols_without_guarding(x, 4096)

        self.assertEqual(f"{x_clean.stride()}", "(8, 1)")
        self.assertEqual(f"{x_clean.shape}", "torch.Size([5, 8])")


def custom_pass(graph: torch.fx.Graph) -> torch.fx.Graph:
    for node in graph.nodes:
        if node.name == "arg3_1":
            if node.meta["val"].size()[0] != 2:
                raise AssertionError(
                    f"expected size()[0] == 2, got {node.meta['val'].size()[0]}"
                )
    return graph


class TestUnbacked(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_rebind_unbacked_to_symbolic_expression(self):
        shape_env = ShapeEnv()
        fake_mode = torch._subclasses.FakeTensorMode(
            allow_non_fake_inputs=True, shape_env=shape_env
        )
        graph = torch.fx.Graph()
        node = graph.call_function(operator.add, args=(1, 1))

        with fake_mode:
            old = shape_env.create_unbacked_symint()
            base = shape_env.create_unbacked_symint()
            result = (base + 1) // 2

        old_expr = old.node.expr
        result_expr = result.node.expr
        node.meta["unbacked_bindings"] = {old_expr: ()}

        rebind_unbacked(shape_env, node, result)

        self.assertEqual(shape_env.replacements[old_expr], result_expr)

    @torch._dynamo.config.patch(
        capture_scalar_outputs=True, capture_dynamic_output_shape_ops=True
    )
    def test_unbacked_eq_multiple_of_backed_near_int_max(self):
        @torch.compile(fullgraph=True, dynamic=True, backend="eager")
        def f(x, ids):
            mask = (ids == 7).unsqueeze(-1).expand_as(x)
            torch._check(x[mask].numel() == x.shape[0] * 32)
            return x.sum()

        x = torch.randn(2, 4, 8)
        self.assertEqual(f(x, torch.full((2, 4), 7)), x.sum())

    @skipIfTorchDynamo("https://github.com/pytorch/pytorch/issues/156135")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    def test_deferred_neq_assert(self, backend):
        @torch.compile(fullgraph=True, backend=backend)
        def func(a):
            torch._check(a.item() != 5)
            return a.item() * 10

        func(torch.tensor([100]))

        with self.assertRaises(RuntimeError):
            func(torch.tensor([5]))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    def test_deferred_symfloat_assert(self, backend):
        @torch.compile(fullgraph=True, backend=backend)
        def func(a, b):
            torch._check(b.item() * 2 == 11)
            return b * 10

        with fresh_cache():
            self.assertEqual(
                func(torch.tensor([100]), torch.tensor([5.5])), torch.tensor([55.0])
            )
            with self.assertRaisesRegex(RuntimeError, r"Eq\(2\.0\*zuf\d+, 11\.0\)"):
                func(torch.tensor([5]), torch.tensor([1.8]))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    def test_deferred_symfloat_eq_assert(self, backend):
        @torch.compile(fullgraph=True, backend=backend)
        def func(a, b):
            torch._check(b.item() == 5.5)
            return a * 10

        with fresh_cache():
            self.assertEqual(
                func(torch.tensor([5]), torch.tensor([5.5])), torch.tensor([50])
            )
            with self.assertRaisesRegex(RuntimeError, r"zuf\d+ >= 5\.5"):
                func(torch.tensor([100]), torch.tensor([1.5]))

    # Test a situation where we generate a runtime assert i.e: u1==s1, then we specialize s1
    # later on to a constant.
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    def test_post_specialize_runtime_assert1(self, backend):
        @torch.compile(dynamic=True, backend=backend)
        def func(x, y):
            u0 = y.item()
            s0 = x.size()[0]
            s1 = x.size()[1]
            torch._check(u0 + s0 + s1 == 102)
            if s0 != 2:
                raise AssertionError(f"expected s0 == 2, got {s0}")
            return x * 10

        func(torch.rand(2, 50), torch.tensor([50]))
        with self.assertRaises(RuntimeError):
            func(torch.rand(2, 50), torch.tensor([51]))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch(post_grad_custom_pre_pass=custom_pass)
    @parametrize("backend", ["inductor", "eager"])
    def test_post_specialize_runtime_assert2(self, backend):
        @torch.compile(dynamic=True, backend=backend)
        def func(x, y):
            u0 = y.item()
            s0 = x.size()[0]
            s1 = x.size()[1]
            torch._check(u0 + s0 + s1 == 102)
            return x * 10

        func(torch.rand(2, 50), torch.tensor([50]))
        with self.assertRaises(RuntimeError):
            func(torch.rand(2, 50), torch.tensor([51]))

    @skipIfTorchDynamo("https://github.com/pytorch/pytorch/issues/156135")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    def test_deferred_sym_or_assert(self, backend):
        @torch.compile(fullgraph=True, backend=backend)
        def func(a, b):
            torch._check(operator.or_(a.item() == 5, b.item() == 5))
            return a.item() * 10

        func(torch.tensor([5]), torch.tensor([100]))
        func(torch.tensor([100]), torch.tensor([5]))

    def test_has_free_symbols(self):
        self.assertFalse(has_free_symbols(sympy.S.true))
        self.assertFalse(has_free_symbols(sympy.Max(1, 10, evaluate=False)))

        self.assertFalse(has_free_symbols(sympy.sympify("1")))
        self.assertFalse(has_free_symbols(sympy.sympify("1.1")))
        self.assertTrue(has_free_symbols(sympy.sympify("a")))
        self.assertTrue(has_free_symbols(sympy.sympify("a*2")))
        self.assertTrue(has_free_symbols(sympy.sympify("a+b")))

    def test_iterate_exprs_dict(self):
        """Test that _iterate_exprs handles dict values (e.g. from triton_kernel_wrapper_functional)."""
        a, b = sympy.symbols("a b")

        # dict with tensor values and string keys — should not crash
        t = torch.randn(3, 4)
        result = list(_iterate_exprs({"Out": t}))
        # concrete tensor has no symbolic exprs
        self.assertEqual(len(result), 0)

        # dict with sympy keys — should iterate over both keys and values
        result = list(_iterate_exprs({a: 1, b: 2}))
        self.assertEqual(len(result), 2)
        self.assertIn(a, result)
        self.assertIn(b, result)

        # free_symbols works on dicts with sympy keys
        self.assertEqual(free_symbols({a + b: 1}), {a, b})

        # empty dict
        self.assertEqual(list(_iterate_exprs({})), [])

    def test_maybe_as_int_after_learning_the_value(self):
        shape_env = ShapeEnv()
        u0, u1 = (shape_env.create_unbacked_symint() for _ in range(2))
        total = u0 + u1
        for s in (u0, u1, total):
            self.assertIsNone(s.node.maybe_as_int())
        torch._check(u0 == 3)
        self.assertEqual(u0.node.maybe_as_int(), 3)
        self.assertIsNone(total.node.maybe_as_int())
        torch._check(u1 == 4)
        self.assertEqual(total.node.maybe_as_int(), 7)

    def test_iterate_exprs_sequence(self):
        a, b = sympy.symbols("a b")
        nested = [1, a, (2, b, True), 2.5, None, "s", torch.Size([3, 4]), [a + b, 0]]
        self.assertEqual(list(_iterate_exprs(nested)), [a, b, a + b])
        self.assertEqual(list(_iterate_exprs((3, 4))), [])
        with self.assertRaisesRegex(AssertionError, "cannot extract sympy expressions"):
            list(_iterate_exprs([1, object()]))

    @skipIfTorchDynamo("https://github.com/pytorch/pytorch/issues/156135")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    def test_deferred_sym_eq_assert(self, backend):
        @torch.compile(fullgraph=True, backend=backend)
        def func(a, b):
            torch._check(b.item() == 5)
            return a * 10

        func(torch.tensor([5]), torch.tensor([5]))
        with self.assertRaises(RuntimeError):
            func(torch.tensor([100]), torch.tensor([1]))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @parametrize("backend", ["inductor", "eager"])
    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_deferred_with_unbacked_input(self, backend):
        @torch.compile(fullgraph=True, dynamic=True, backend=backend)
        def func(a, b):
            torch._check(a.size()[0] == b.size()[0])
            return a * 10

        a = torch.rand(1, 1)
        b = torch.rand(1, 1)
        torch._dynamo.decorators.mark_unbacked(a, 0)
        torch._dynamo.decorators.mark_unbacked(b, 0)
        func(a, b)

        # inductor adds the check sometimes itself so it will be reflected
        # as AssertionError.
        with self.assertRaises((AssertionError, RuntimeError)):
            func(a, torch.rand(2, 1))

    @unittest.skipIf(
        TEST_WITH_ASAN
        or IS_LINUX
        or IS_MACOS
        or TEST_WITH_ROCM
        or TEST_WITH_SLOW
        or IS_WINDOWS,
        "https://github.com/pytorch/pytorch/issues/163953",
    )
    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_do_not_guard_unbacked_inputs(self):
        @torch.compile(fullgraph=True, dynamic=True, backend="inductor")
        def func(a, b):
            a.expand(b.shape)
            return a * 10

        a = torch.rand(1, 1)
        b = torch.rand(1, 1)

        torch._dynamo.decorators.mark_unbacked(a, 0)
        torch._dynamo.decorators.mark_unbacked(a, 1)
        torch._dynamo.decorators.mark_unbacked(b, 0)
        torch._dynamo.decorators.mark_unbacked(b, 1)

        log_stream, ctx = logs_to_string("torch._dynamo.guards", "guards")
        with ctx():
            func(a, b)
            func(torch.rand(4, 5), torch.rand(4, 5))

        guards = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertFalse("SYMBOLIC_SHAPE_GUARD" in guards)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_div_unbacked_eq_input_tensors(self):
        @torch.compile(fullgraph=True)
        def func(a, b):
            x = a.size()[0]
            y = b.size()[0]
            torch._check(x == y)
            if x // y == 1:
                a = a * 10
            if 2 * x // y == 2:
                a = a * 20
            return a

        a = torch.randn(10, 10)
        b = torch.randn(10, 20)

        torch._dynamo.decorators.mark_unbacked(a, 0)
        torch._dynamo.decorators.mark_unbacked(b, 0)
        func(a, b)

    @torch.compiler.config.patch(unbacked_sources="L['x'],L['y']")
    def test_div_unbacked_eq_input_ints(self):
        @torch.compile(fullgraph=True)
        def func(x, y):
            a = torch.rand(1)
            torch._check(x == y)
            if x // y == 1:
                a = a * 10
            if 2 * x // y == 2:
                a = a * 20
            return a

        func(10, 10)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    @torch.compiler.config.patch(unbacked_sources="L['y']")
    def test_div_unbacked_eq_globals(self):
        tensor = torch.rand(10, 44)
        y = 10

        @torch.compile(fullgraph=True, dynamic=True)
        def func():
            a = torch.rand(1)
            x = tensor.size()[0]
            torch._check(x == y)
            if x // y == 1:
                a = a * 10
            if 2 * x // y == 2:
                a = a * 20
            return a

        torch._dynamo.decorators.mark_unbacked(tensor, 0)
        func()

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_div_unbacked_eq_item(self):
        @torch.compile(fullgraph=True)
        def func(a, b):
            x = a.item()
            y = b.item()
            torch._check(x == y)
            # TODO we should not need those torch checks.
            torch._check(x // y == 1)
            torch._check(2 * x // y == 2)
            if x // y == 1:
                a = a * 10
            if 2 * x // y == 2:
                a = a * 20
            return a

        a = torch.tensor([1])
        b = torch.tensor([1])
        func(a, b)

    def test_ignorable_fresh_unbacked_symbols(self):
        # Test that symbols created during fake tensor tracing but not returned
        # can be marked as ignorable to avoid unbound symbol errors

        # Positive case: marking symbol as ignorable should work
        with torch.library._scoped_library("test_ignorable", "FRAGMENT") as lib:
            torch.library.define(
                "test_ignorable::custom_op",
                "(Tensor x, bool y) -> Tensor",
                lib=lib,
            )

            @torch.library.register_fake("test_ignorable::custom_op", lib=lib)
            def custom_op_fake(x, y):
                ctx = torch._custom_op.impl.get_ctx()
                # Create a symint during fake tensor tracing
                if y:
                    with ctx._shape_env.ignore_fresh_unbacked_symbols():
                        sz = ctx.new_dynamic_size()
                else:
                    sz = ctx.new_dynamic_size()
                # Return something else (not the symint we created)
                return x.clone()

            @torch.library.impl(
                "test_ignorable::custom_op",
                "CompositeExplicitAutograd",
                lib=lib,
            )
            def custom_op_impl(x, y):
                return x.clone()

            @torch.compile(fullgraph=True)
            def func_positive(x):
                return torch.ops.test_ignorable.custom_op(x, True)

            @torch.compile(fullgraph=True)
            def func_negative(x):
                return torch.ops.test_ignorable.custom_op(x, False)

            x = torch.randn(3, 4)

            # This should not raise an error about unbound symbols
            result = func_positive(x)
            self.assertEqual(result, x)

            # This should raise an error about unbound symbols
            with self.assertRaisesRegex(
                Exception, "Pending unbacked symbols.*not in returned outputs"
            ):
                func_negative(x)

    def test_meta_copy(self):
        """
        Test that meta_copy_ does not raise when self and src have different
        unbacked symint sizes.
        """
        from torch._meta_registrations import meta_copy_
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        with fake_mode:
            u0 = shape_env.create_unbacked_symint()
            u1 = shape_env.create_unbacked_symint()

            self_tensor = torch.empty((u0, 256))
            src_tensor = torch.empty((u1, 256))

            meta_copy_(self_tensor, src_tensor)

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_symbool_propagate_real_tensors(self):
        """
        Test that propagate_real_tensors properly handles SymBool from boolean .item() calls.

        When tracing with propagate_real_tensors=True, if a boolean .item() returns False
        during tracing, a runtime assertion should be generated that throws when the
        boolean becomes True at runtime.

        This is a regression test for a bug where int(real_t) was used instead of real_t,
        causing boolean values to be incorrectly converted to integers and losing the
        proper runtime assertion.
        """

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            if x.eq(0.1).any().item():
                return x
            return x + 1

        with torch._functorch.config.patch(fake_tensor_propagate_real_tensors=True):
            # First call with 0.2 - item() returns False, traces the x + 1 branch
            result1 = f(torch.ones(2) * 0.2)
            torch.testing.assert_close(result1, torch.ones(2) * 1.2)

            # Second call with 0.1 - item() returns True, should throw runtime assertion
            # because the traced graph assumed False
            with self.assertRaisesRegex(
                RuntimeError,
                r"Runtime assertion failed for expression Ne\(u0, 1\)",
            ):
                f(torch.ones(2) * 0.1)

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    @torch._dynamo.config.patch("suppress_errors", True)
    def test_sparse_csr_tensor_no_data_dependent_guard(self):
        """
        Test that sparse CSR tensor construction doesn't trigger
        GuardOnDataDependentSymNode errors due to str() being called
        on FakeTensors during graph break handling.
        """

        class MinimalSparseModel(torch.nn.Module):
            def forward(self, values):
                crow_indices = torch.tensor([0, 2, 4], dtype=torch.int64)
                col_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
                size = (2, 2)
                sparse = torch.ops.aten.sparse_csr_tensor(
                    crow_indices, col_indices, values, size
                )
                return sparse

        values = torch.tensor([1.0, 2.0, 3.0, 4.0])
        model = MinimalSparseModel()
        eager_out = model(values)

        compiled_model = torch.compile(model, fullgraph=False)
        compiled_out = compiled_model(values)

        self.assertEqual(eager_out.layout, compiled_out.layout)
        self.assertEqual(eager_out.shape, compiled_out.shape)
        torch.testing.assert_close(eager_out.values(), compiled_out.values())


class TestUbackedOps(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @fresh_cache()
    @skipIfTorchDynamo("not allowed to trace mark_unbacked")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_reshape1(self):
        cnt = CompileCounterWithBackend("inductor")

        # Reshape happens in place reshape (no-clone)
        # reshape u1 -> (u0*u0)
        def func(x, y):
            f = y.item()
            t1 = x.view((f, f))
            t2 = x.reshape((f, f))
            t3 = torch._ops.ops.aten.view_copy(x, (f, f))
            return t1 * 10, t2 * 10, t3

        compiled_func = torch.compile(
            fullgraph=True,
            backend=cnt,
            dynamic=True,
        )(func)

        # create a non-contiguous with data being even numbers in [0:cnt-1]
        # and reshape it into sqrt(cnt)*sqrt(cnt)
        def make_non_contiguous_tensor_and_test(cnt):
            # create a non-contiguous tensor x that is skipping odd indices.
            x = torch.arange(cnt * 2)
            x = x.as_strided((x.size()[0] // 2,), (2,))

            torch._dynamo.decorators.mark_unbacked(x, 0)
            sz = torch.tensor([int(math.sqrt(cnt))])
            compiled_result = compiled_func(x, sz)
            eager_result = func(x, sz)
            self.assertEqual(compiled_result, eager_result)

        log_stream, ctx = logs_to_string(
            "torch._functorch._aot_autograd.graph_capture", "aot_graphs"
        )
        with ctx():
            make_non_contiguous_tensor_and_test(4)
        aot_graphs = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            aot_graphs,
            expectedIfCppFakeTensor(
                """\
def forward(self, arg0_1: "i64[1][1]cpu", arg1_1: "Sym(u1)", arg2_1: "Sym(s7)", arg3_1: "i64[u1][s7]cpu"):
        ge: "Sym(u1 >= 0)" = arg1_1 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u1 >= 0 on node 'ge'");  ge = _assert_scalar = None
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(arg0_1);  arg0_1 = None
        ge_1: "Sym(u0 >= 0)" = _local_scalar_dense >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u0 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        pow_1: "Sym(u0**2)" = _local_scalar_dense ** 2
        eq: "Sym(Eq(u1, u0**2))" = arg1_1 == pow_1;  arg1_1 = pow_1 = None
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(eq, "Runtime assertion failed for expression Eq(u1, u0**2) on node 'eq'");  eq = _assert_scalar_2 = None
        view: "i64[u0, u0][s7*u0, s7]cpu" = torch.ops.aten.view.default(arg3_1, [_local_scalar_dense, _local_scalar_dense])
        view_1: "i64[u0, u0][s7*u0, s7]cpu" = torch.ops.aten.view.default(arg3_1, [_local_scalar_dense, _local_scalar_dense])
        view_2: "i64[u0, u0][s7*u0, s7]cpu" = torch.ops.aten.view.default(arg3_1, [_local_scalar_dense, _local_scalar_dense]);  arg3_1 = _local_scalar_dense = None
        clone: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.clone.default(view_2);  view_2 = None
        mul_5: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view, 10);  view = None
        mul_8: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view_1, 10);  view_1 = None
        return (mul_5, mul_8, clone)""",
                """\
def forward(self, arg0_1: "i64[1][1]cpu", arg1_1: "Sym(u1)", arg2_1: "Sym(s7)", arg3_1: "i64[u1][s7]cpu"):
        ge: "Sym(u1 >= 0)" = arg1_1 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u1 >= 0 on node 'ge'");  ge = _assert_scalar = None
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(arg0_1);  arg0_1 = None
        ge_1: "Sym(u0 >= 0)" = _local_scalar_dense >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u0 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        pow_1: "Sym(u0**2)" = _local_scalar_dense ** 2
        eq: "Sym(Eq(u1, u0**2))" = arg1_1 == pow_1;  arg1_1 = pow_1 = None
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(eq, "Runtime assertion failed for expression Eq(u1, u0**2) on node 'eq'");  eq = _assert_scalar_2 = None
        view: "i64[u0, u0][s7*u0, s7]cpu" = torch.ops.aten.view.default(arg3_1, [_local_scalar_dense, _local_scalar_dense])
        view_1: "i64[u0, u0][s7*u0, s7]cpu" = torch.ops.aten.view.default(arg3_1, [_local_scalar_dense, _local_scalar_dense])
        view_2: "i64[u0, u0][s7*u0, s7]cpu" = torch.ops.aten.view.default(arg3_1, [_local_scalar_dense, _local_scalar_dense]);  arg3_1 = _local_scalar_dense = None
        clone: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.clone.default(view_2);  view_2 = None
        mul_3: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view, 10);  view = None
        mul_4: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view_1, 10);  view_1 = None
        return (mul_3, mul_4, clone)""",
            ),
            ignore_comments=True,
            ignore_empty_lines=True,
        )

        make_non_contiguous_tensor_and_test(49)
        self.assertEqual(cnt.frame_count, 1)

        # Pass in a contiguous tensor, it will recompile due to stride being 1 (0/1 specialization).
        # marking strides unbacked would have avoided the recompilation here.
        x = torch.arange(100)
        torch._dynamo.decorators.mark_unbacked(x, 0)

        log_stream, ctx = logs_to_string(
            "torch._functorch._aot_autograd.graph_capture", "aot_graphs"
        )
        with ctx():
            compiled_result = compiled_func(x, torch.tensor([10]))
            eager_result = func(x, torch.tensor([10]))
            self.assertEqual(compiled_result, eager_result)
            self.assertEqual(cnt.frame_count, 2)

        aot_graphs = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            aot_graphs,
            expectedIfCppFakeTensor(
                """\
def forward(self, arg0_1: "i64[1][1]cpu", arg1_1: "Sym(u1)", arg2_1: "i64[u1][1]cpu"):
        ge: "Sym(u1 >= 0)" = arg1_1 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u1 >= 0 on node 'ge'");  ge = _assert_scalar = None
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(arg0_1);  arg0_1 = None
        ge_1: "Sym(u0 >= 0)" = _local_scalar_dense >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u0 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        pow_1: "Sym(u0**2)" = _local_scalar_dense ** 2
        eq: "Sym(Eq(u1, u0**2))" = arg1_1 == pow_1;  arg1_1 = pow_1 = None
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(eq, "Runtime assertion failed for expression Eq(u1, u0**2) on node 'eq'");  eq = _assert_scalar_2 = None
        view: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.view.default(arg2_1, [_local_scalar_dense, _local_scalar_dense])
        view_1: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.view.default(arg2_1, [_local_scalar_dense, _local_scalar_dense])
        view_2: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.view.default(arg2_1, [_local_scalar_dense, _local_scalar_dense]);  arg2_1 = _local_scalar_dense = None
        clone: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.clone.default(view_2);  view_2 = None
        mul_2: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view, 10);  view = None
        mul_5: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view_1, 10);  view_1 = None
        return (mul_2, mul_5, clone)""",
                """\
def forward(self, arg0_1: "i64[1][1]cpu", arg1_1: "Sym(u1)", arg2_1: "i64[u1][1]cpu"):
        ge: "Sym(u1 >= 0)" = arg1_1 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u1 >= 0 on node 'ge'");  ge = _assert_scalar = None
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(arg0_1);  arg0_1 = None
        ge_1: "Sym(u0 >= 0)" = _local_scalar_dense >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u0 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        pow_1: "Sym(u0**2)" = _local_scalar_dense ** 2
        eq: "Sym(Eq(u1, u0**2))" = arg1_1 == pow_1;  arg1_1 = pow_1 = None
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(eq, "Runtime assertion failed for expression Eq(u1, u0**2) on node 'eq'");  eq = _assert_scalar_2 = None
        view: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.view.default(arg2_1, [_local_scalar_dense, _local_scalar_dense])
        view_1: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.view.default(arg2_1, [_local_scalar_dense, _local_scalar_dense])
        view_2: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.view.default(arg2_1, [_local_scalar_dense, _local_scalar_dense]);  arg2_1 = _local_scalar_dense = None
        clone: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.clone.default(view_2);  view_2 = None
        mul: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view, 10);  view = None
        mul_1: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten.mul.Tensor(view_1, 10);  view_1 = None
        return (mul, mul_1, clone)""",
            ),
            ignore_comments=True,
            ignore_empty_lines=True,
        )

        x = torch.arange(25)
        compiled_result = compiled_func(x, torch.tensor([5]))
        eager_result = func(x, torch.tensor([5]))
        self.assertEqual(cnt.frame_count, 2)

    @skipIfTorchDynamo("not allowed to trace mark_unbacked")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_reshape2(self):
        cnt = CompileCounterWithBackend("inductor")

        # This reshape requires a clone when the input is not contiguous and we can't compute strides.
        # reshape (u2, u3) -> (u0, u1)
        def func(x, y):
            u0, u1 = y.tolist()

            result1 = torch.reshape(x, (u0, u1))
            return result1 * 10

        compiled_func = torch.compile(fullgraph=True, backend=cnt, dynamic=True)(func)

        x = torch.randn(10, 10)
        # make x not contiguous.
        x = x.t_()
        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(x, 1)

        log_stream, ctx = logs_to_string(
            "torch._functorch._aot_autograd.graph_capture", "aot_graphs"
        )
        with ctx():
            result_eager = func(x, torch.tensor([5, 20]))
            result_compiled = compiled_func(x, torch.tensor([5, 20]))
            self.assertEqual(result_compiled, result_eager)
            self.assertEqual(cnt.frame_count, 1)

        aot_graphs = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            aot_graphs,
            """\
def forward(self, arg0_1: "i64[2][1]cpu", arg1_1: "Sym(u2)", arg2_1: "Sym(u3)", arg3_1: "f32[u2, u3][1, u2]cpu"):
        ge: "Sym(u2 >= 0)" = arg1_1 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u2 >= 0 on node 'ge'");  ge = _assert_scalar = None
        ge_1: "Sym(u3 >= 0)" = arg2_1 >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u3 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        select: "i64[][]cpu" = torch.ops.aten.select.int(arg0_1, 0, 0)
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(select);  select = None
        ge_2: "Sym(u0 >= 0)" = _local_scalar_dense >= 0
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(ge_2, "Runtime assertion failed for expression u0 >= 0 on node 'ge_2'");  ge_2 = _assert_scalar_2 = None
        sym_sum: "Sym(u0 + 1)" = torch.sym_sum((1, _local_scalar_dense))
        gt: "Sym(u0 + 1 > 0)" = sym_sum > 0;  sym_sum = None
        _assert_scalar_3 = torch.ops.aten._assert_scalar.default(gt, "Runtime assertion failed for expression 0 < u0 + 1 on node 'gt'");  gt = _assert_scalar_3 = None
        select_1: "i64[][]cpu" = torch.ops.aten.select.int(arg0_1, 0, 1);  arg0_1 = None
        _local_scalar_dense_1: "Sym(u1)" = torch.ops.aten._local_scalar_dense.default(select_1);  select_1 = None
        ge_3: "Sym(u1 >= 0)" = _local_scalar_dense_1 >= 0
        _assert_scalar_4 = torch.ops.aten._assert_scalar.default(ge_3, "Runtime assertion failed for expression u1 >= 0 on node 'ge_3'");  ge_3 = _assert_scalar_4 = None
        sym_sum_1: "Sym(u1 + 1)" = torch.sym_sum((1, _local_scalar_dense_1))
        gt_1: "Sym(u1 + 1 > 0)" = sym_sum_1 > 0;  sym_sum_1 = None
        _assert_scalar_5 = torch.ops.aten._assert_scalar.default(gt_1, "Runtime assertion failed for expression 0 < u1 + 1 on node 'gt_1'");  gt_1 = _assert_scalar_5 = None
        mul: "Sym(u2*u3)" = arg1_1 * arg2_1;  arg1_1 = arg2_1 = None
        mul_1: "Sym(u0*u1)" = _local_scalar_dense * _local_scalar_dense_1
        eq: "Sym(Eq(u2*u3, u0*u1))" = mul == mul_1;  mul = mul_1 = None
        _assert_scalar_6 = torch.ops.aten._assert_scalar.default(eq, "Runtime assertion failed for expression Eq(u2*u3, u0*u1) on node 'eq'");  eq = _assert_scalar_6 = None
        clone: "f32[u2, u3][Max(1, u3), 1]cpu" = torch.ops.aten.clone.default(arg3_1, memory_format = torch.contiguous_format);  arg3_1 = None
        view: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.view.default(clone, [_local_scalar_dense, _local_scalar_dense_1]);  clone = _local_scalar_dense = _local_scalar_dense_1 = None
        mul_15: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.mul.Tensor(view, 10);  view = None
        return (mul_15,)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )

        result_eager = func(x, torch.tensor([2, 50]))
        result_compiled = compiled_func(x, torch.tensor([2, 50]))
        self.assertEqual(result_compiled, result_eager)
        self.assertEqual(cnt.frame_count, 1)

        x = torch.randn(4, 4).t_()
        result_eager = func(x, torch.tensor([2, 8]))
        result_compiled = compiled_func(x, torch.tensor([2, 8]))
        self.assertEqual(result_compiled, result_eager)
        self.assertEqual(cnt.frame_count, 1)

        # Pass a contiguous tensor. A recompilation will happen due to 0/1 specialization on stride.
        log_stream, ctx = logs_to_string(
            "torch._functorch._aot_autograd.graph_capture", "aot_graphs"
        )
        with ctx():
            # This used to hit could guard on data-dependent expression Eq(10, u3) x.stride[0]==10. and x.size()=[u2, u3].
            # but not anymore since we use  contiguous_or_false .
            # We need a way to mark strides unbacked to avoid the recompilation here.
            x = torch.randn(10, 10)
            torch._dynamo.decorators.mark_unbacked(x, 0)
            torch._dynamo.decorators.mark_unbacked(x, 1)

        aot_graphs = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            aot_graphs,
            """""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )

        result_compiled = compiled_func(x, torch.tensor([2, 50]))
        result_eager = func(x, torch.tensor([2, 50]))

        self.assertEqual(result_compiled, result_eager)
        self.assertEqual(cnt.frame_count, 2)

        x = torch.randn(4, 4)

        result_eager = func(x, torch.tensor([2, 8]))
        result_compiled = compiled_func(x, torch.tensor([2, 8]))
        self.assertEqual(result_compiled, result_eager)
        self.assertEqual(cnt.frame_count, 2)

    @fresh_cache()
    @skipIfTorchDynamo("test inspects inner torch.compile/AOT backend graph")
    def test_user_check_input_shape_bound_preserved_in_aot_graph(self):
        def f(x):
            torch._check(x.shape[0] <= 5, lambda: "custom shape check failed")
            return x + 1

        backend = AotEagerAndRecordGraphs()
        compiled_f = torch.compile(f, fullgraph=True, dynamic=True, backend=backend)
        x = torch.ones(4)
        self.assertEqual(compiled_f(x), f(x))

        self.assertEqual(len(backend.fw_graphs), 1)
        fw_graph = backend.fw_graphs[0]
        assert_nodes = [
            node
            for node in fw_graph.graph.nodes
            if node.target is torch.ops.aten._assert_scalar.default
        ]
        self.assertEqual(len(assert_nodes), 1)
        self.assertEqual(assert_nodes[0].args[1], "custom shape check failed")
        self.assertEqual(fw_graph(4, x)[0], f(x))

        with self.assertRaisesRegex(RuntimeError, "custom shape check failed"):
            fw_graph(6, torch.ones(6))

        def g(x):
            def lazy_message():
                raise RuntimeError("message should be lazy")

            torch._check(x.shape[0] <= 5, lazy_message)
            return x + 1

        backend = AotEagerAndRecordGraphs()
        compiled_g = torch.compile(g, fullgraph=True, dynamic=True, backend=backend)
        x = torch.ones(4)
        self.assertEqual(compiled_g(x), g(x))

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_slice(self):
        from torch.fx.experimental.symbolic_shapes import statically_known_true

        # standard slice
        def f1(x, xs):
            u0, u1 = xs.tolist()
            # in this test we add the torch checks not to avoid DDE but to ensure
            # that we pick specific path during compilation.
            torch._check(u0 >= 0)
            torch._check(u0 <= x.size(0))
            torch._check(u1 >= 0)
            torch._check(u1 <= x.size(0))
            torch._check(u0 <= u1)
            out = x[u0:u1]
            if not statically_known_true(out.size(0) == (u1 - u0)):
                raise AssertionError(
                    "expected statically_known_true(out.size(0) == (u1 - u0))"
                )
            return out

        x, xs = torch.randn(10), torch.tensor([3, 6])
        fn1 = torch.compile(f1, fullgraph=True, backend="inductor")
        self.assertEqual(fn1(x, xs).size(0), 3)
        self.assertTrue(torch.allclose(fn1(x, xs), f1(x, xs)))
        with self.assertRaises(RuntimeError):
            fn1(x, torch.tensor([-1, 5]))

        # known negative slice
        def f2(x, n):
            u0 = n.item()
            torch._check(u0 > 1)
            torch._check(u0 <= x.size(0))
            out = x[-u0:]
            if not statically_known_true(out.size(0) == u0):
                raise AssertionError(
                    "expected statically_known_true(out.size(0) == u0)"
                )
            return out

        x, n = torch.randn(10), torch.tensor([5])
        fn2 = torch.compile(f2, fullgraph=True, backend="inductor")
        self.assertEqual(fn2(x, n).size(0), 5)
        self.assertTrue(torch.allclose(fn2(x, n), f2(x, n)))
        with self.assertRaises(RuntimeError):
            fn2(x, torch.tensor([-5]))

        # general case: no known info
        def f3(x, xs):
            u0, u1 = xs.tolist()
            return x[u0:u1]

        log_stream, ctx = logs_to_string(
            "torch._inductor.compile_fx", "post_grad_graphs"
        )
        cnts = CompileCounterWithBackend("inductor")
        x, xs = torch.randn(10), torch.tensor([3, 6])
        with ctx():
            fn3 = torch.compile(f3, fullgraph=True, backend=cnts)
            xs = torch.tensor([-9, -1])  # negative case
            self.assertTrue(torch.allclose(fn3(x, xs), f3(x, xs)))
            xs = torch.tensor([-1000, 1000])  # out of bounds
            self.assertTrue(torch.allclose(fn3(x, xs), f3(x, xs)))
            xs = torch.tensor([2, -2])  # mixed
            self.assertTrue(torch.allclose(fn3(x, xs), f3(x, xs)))
            self.assertEqual(cnts.frame_count, 1)

        aot_graphs = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            aot_graphs,
            """\
        select: "i64[][]cpu" = torch.ops.aten.select.int(arg0_1, 0, 0)
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(select);  select = None
        select_1: "i64[][]cpu" = torch.ops.aten.select.int(arg0_1, 0, 1);  arg0_1 = None
        _local_scalar_dense_1: "Sym(u1)" = torch.ops.aten._local_scalar_dense.default(select_1);  select_1 = None
        slice_1: "f32[u2][1]cpu" = torch.ops.aten.slice.Tensor(arg1_1, 0, _local_scalar_dense, _local_scalar_dense_1);  arg1_1 = _local_scalar_dense = _local_scalar_dense_1 = None
        sym_size_int: "Sym(u2)" = torch.ops.aten.sym_size.int(slice_1, 0)
        ge_1: "Sym(u2 >= 0)" = sym_size_int >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u2 >= 0 on node 'ge'");  ge_1 = _assert_scalar = None
        le: "Sym(u2 <= 10)" = sym_size_int <= 10;  sym_size_int = None
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(le, "Runtime assertion failed for expression u2 <= 10 on node 'le'");  le = _assert_scalar_1 = None
        sym_storage_offset_default: "Sym(u3)" = torch.ops.aten.sym_storage_offset.default(slice_1)
        ge_2: "Sym(u3 >= 0)" = sym_storage_offset_default >= 0;  sym_storage_offset_default = None
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(ge_2, "Runtime assertion failed for expression u3 >= 0 on node 'ge_1'");  ge_2 = _assert_scalar_2 = None
        return (slice_1,)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_unbacked_slice_cpp_wrapper(self):
        self.test_unbacked_slice()

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_slice_with_step(self):
        def f1(x, xs):
            u0, u1 = xs.tolist()
            out = x[u0:u1:5]
            return out

        x, xs = torch.randn(10), torch.tensor([2, -2])
        fn1 = torch.compile(f1, fullgraph=True, backend="inductor")
        self.assertTrue(torch.allclose(fn1(x, xs), f1(x, xs)))

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_unbacked_slice_with_step_cpp_wrapper(self):
        self.test_unbacked_slice_with_step()

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_slice_noop_with_unbacked_bindings(self):
        # Regression test: the no-op early return in slice_ lowering
        # (start==0, size<=end, step==1) must register DynamicSliceSize
        # for unbacked bindings created at trace time.
        # torch._check after the slice adds facts to ShapeEnv that make
        # statically_known_leq(size, end) True at lowering time.
        def f(x, n):
            u0 = n.item()
            result = x[:u0]
            torch._check(u0 >= 0)
            torch._check(u0 >= x.size(0))
            return result

        x = torch.randn(10, 16)
        n = torch.tensor([10])

        eager_result = f(x, n)

        compiled_fn = torch.compile(f, fullgraph=True, backend="inductor")
        compiled_result = compiled_fn(x, n)

        self.assertEqual(eager_result, compiled_result)

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_slice_with_tensor_indices(self):
        for d in [True, False]:
            # Test slicing with tensor start/stop/step on RHS (reading)

            # Test 1: Basic slice with tensor start and stop
            def f1(x, start_t, stop_t):
                return x[start_t:stop_t]

            x = torch.randn(20)
            start_t = torch.tensor(5)
            stop_t = torch.tensor(15)
            fn1 = torch.compile(f1, fullgraph=True, dynamic=d, backend="inductor")
            self.assertTrue(
                torch.allclose(fn1(x, start_t, stop_t), f1(x, start_t, stop_t))
            )

            # Test 2: Slice with tensor step
            def f2(x, start_t, stop_t, step_t):
                return x[start_t:stop_t:step_t]

            step_t = torch.tensor(2)
            fn2 = torch.compile(f2, fullgraph=True, dynamic=d, backend="inductor")
            self.assertTrue(
                torch.allclose(
                    fn2(x, start_t, stop_t, step_t), f2(x, start_t, stop_t, step_t)
                )
            )

            # Test 3: Slice with only tensor start
            def f3(x, start_t):
                return x[start_t:]

            fn3 = torch.compile(f3, fullgraph=True, dynamic=d, backend="inductor")
            self.assertTrue(torch.allclose(fn3(x, start_t), f3(x, start_t)))

            # Test 4: Slice with only tensor stop
            def f4(x, stop_t):
                return x[:stop_t]

            fn4 = torch.compile(f4, fullgraph=True, dynamic=d, backend="inductor")
            self.assertTrue(torch.allclose(fn4(x, stop_t), f4(x, stop_t)))

            # Test 5: Negative indices with tensors
            def f5(x, start_t):
                return x[start_t:-1]

            start_t_neg = torch.tensor(-10)
            fn5 = torch.compile(f5, fullgraph=True, dynamic=d, backend="inductor")
            self.assertTrue(torch.allclose(fn5(x, start_t_neg), f5(x, start_t_neg)))

            # Test 6: Multidimensional slice with tensor indices
            def f6(x, start_t, stop_t):
                return x[:, start_t:stop_t]

            x_2d = torch.randn(10, 20)
            fn6 = torch.compile(f6, fullgraph=True, dynamic=d, backend="inductor")
            self.assertTrue(
                torch.allclose(fn6(x_2d, start_t, stop_t), f6(x_2d, start_t, stop_t))
            )

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_slice_with_tensor_indices_cpp_wrapper(self):
        self.test_slice_with_tensor_indices()

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_slice_with_multiple_tensor_indices(self):
        # https://github.com/pytorch/pytorch/issues/207456
        # Dynamo traces x[i:, j:] as a single getitem node that runs one slice
        # per dim. Each data-dependent start of unknown sign gets a fresh
        # unbacked storage offset, and the next slice replaces it, so it is
        # missing from the getitem output. This used to raise
        # PendingUnbackedSymbolNotFound.
        def reported(x):
            v = torch.nn.functional.avg_pool2d(x, 2, stride=1)
            _, idx = torch.max(v.view(1, -1), 1)
            my = (idx // 8) * 2
            mx = (idx % 8) * 2
            return x[:, :, my : (my + 7), mx : (mx + 7)]

        def make_input(r, c):
            # Pooling window (r, c) of the first plane is the max: idx = 9r + c.
            x = torch.arange(600, dtype=torch.float32).reshape(2, 3, 10, 10) * 1e-4
            x[0, 0, r : r + 2, c : c + 2] = 10
            return x

        cnt = CompileCounterWithBackend("inductor")
        fn = torch.compile(reported, fullgraph=True, backend=cnt)
        # Full 7x7 window, window clipped at the edge, start out of range.
        for (r, c), shape in [
            ((1, 0), (2, 3, 7, 7)),
            ((1, 1), (2, 3, 7, 6)),
            ((8, 8), (2, 3, 0, 7)),
        ]:
            x = make_input(r, c)
            out = fn(x)
            self.assertEqual(out.shape, shape)
            self.assertEqual(out, reported(x))
        self.assertEqual(cnt.frame_count, 1)

        def f(x, i, j):
            return x[i:, j:]

        cnt = CompileCounterWithBackend("inductor")
        fn = torch.compile(f, fullgraph=True, backend=cnt)
        x = torch.randn(4, 5)
        for i, j in [(1, 2), (-3, -2), (0, 0), (-100, 100), (2, -1)]:
            args = (x, torch.tensor([i]), torch.tensor([j]))
            self.assertEqual(fn(*args), f(*args))
        self.assertEqual(cnt.frame_count, 1)
        # The output's sizes and storage offset are still bound; only the
        # replaced intermediate storage offset is not.
        getitem = next(
            n for n in cnt.graphs[0].graph.nodes if n.target is operator.getitem
        )
        self.assertEqual(
            sorted(
                pytree.keystr(p) for p in getitem.meta["unbacked_bindings"].values()
            ),
            [".size()[0]", ".size()[1]", ".storage_offset()"],
        )

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_getitem_multiple_unbacked_indices(self):
        # https://github.com/pytorch/pytorch/issues/207456
        # Like test_slice_with_multiple_tensor_indices, with selects and with
        # any indexing step after a data-dependent slice/select in the same
        # getitem: a static index folds the fresh storage offset into e.g.
        # u1 + 1 and advanced indexing returns a new tensor, so the offset
        # cannot be bound from the getitem output either.
        idx = torch.tensor([0, 2])
        cases = {
            "select, select": lambda x, i, j: x[i.item(), j.item()],
            "slice, select": lambda x, i, j: x[i.item() :, j.item()],
            "select, slice": lambda x, i, j: x[i.item(), j.item() :],
            "select, static select": lambda x, i, j: x[i.item(), 1],
            "slice, static slice": lambda x, i, j: x[i.item() :, 1:],
            "slice, advanced index": lambda x, i, j: x[i.item() :, idx],
            # select runs before advanced indexing, whatever the source order
            "select, advanced index": lambda x, i, j: x[idx, j.item()],
        }
        x = torch.randn(4, 5)
        for name, f in cases.items():
            with self.subTest(name):
                cnt = CompileCounterWithBackend("inductor")
                fn = torch.compile(f, fullgraph=True, backend=cnt)
                # select needs in-range indices: -4 <= i < 4, -5 <= j < 5
                for i, j in [(1, 2), (-4, -5), (3, 4), (-1, 0)]:
                    args = (x, torch.tensor([i]), torch.tensor([j]))
                    self.assertEqual(fn(*args), f(*args))
                self.assertEqual(cnt.frame_count, 1)

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_tensor_split(self):
        def f1(x, xs):
            xs = torch.tensor(xs.tolist())
            return torch.tensor_split(x, xs)

        x = torch.randn(20)
        xs = torch.tensor([5, 10, 15])
        fn = torch.compile(f1, fullgraph=True, backend="inductor")

        def compare(x, xs):
            for i, j in zip(f1(x, xs), fn(x, xs)):
                self.assertTrue(torch.allclose(i, j))

        compare(x, xs)
        xs = torch.tensor([-15, 9, 10, 11])
        compare(x, xs)
        xs = torch.tensor([-15, -10, -5, -2])
        compare(x, xs)

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_tensor_split_cpp_wrapper(self):
        self.test_tensor_split()

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    def test_nonzero_slice(self):
        def f(x):
            nz = x.nonzero()
            return nz[:-1]

        x = torch.randn(3, 4)
        fn = torch.compile(f, fullgraph=True, backend="inductor")
        self.assertTrue(torch.allclose(f(x), fn(x)))
        y = torch.zeros(3, 4)
        self.assertTrue(torch.allclose(f(y), fn(y)))

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_nonzero_slice_cpp_wrapper(self):
        self.test_nonzero_slice()

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    def test_nonzero_select(self):
        def f(x):
            nz = x.nonzero()
            return nz[-1] + nz[0]

        x = torch.randn(3, 4)
        fn = torch.compile(f, fullgraph=True, backend="inductor")
        self.assertTrue(torch.allclose(f(x), fn(x)))

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_nonzero_select_cpp_wrapper(self):
        self.test_nonzero_select()

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    def test_padnd(self):
        import torch.nn.functional as F

        def f(x, xs, y):
            u0, u1 = xs.tolist()
            for u in [u0, u1]:
                torch._check(u >= 0)
            z = F.pad(x, (u0, u1, u0, u1))
            return z @ y

        x = torch.randn(8, 8)
        xs = torch.tensor([2, 2])
        y = torch.randn(12, 4)
        fn = torch.compile(f, fullgraph=True, backend="inductor")
        fn(x, xs, y)

    @unittest.skip("this test fails due to inductor/autograd issue #153041")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_non_contigious_reshape_failing(self):
        # reshape u1 -> (u0*u0)
        # this result in the tensor "i64[u0, u0][s7*u0, s7].
        # reshape happens in place reshape (no-clone)
        def func(x, y):
            f = y.item()
            t1 = x.view((f, f))
            t2 = x.reshape((f, f))
            return t1, t2

        # create a non-contiguous with data being even numbers in [0:cnt-1]
        def make_non_contiguous_tensor(cnt):
            # create a non-contiguous tensor x that is skipping odd indices.
            x = torch.arange(cnt * 2)
            x = x.as_strided((x.size()[0] // 2,), (2,))
            return x

        x = make_non_contiguous_tensor(4)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        compiled_func = torch.compile(
            fullgraph=True,
            backend="inductor",
        )(func)

        compiled_result = compiled_func(x, torch.tensor([2]))
        eager_result = func(x, torch.tensor([2]))
        self.assertEqual(compiled_result, eager_result)

    @skipIfTorchDynamo("not allowed to trace mark_unbacked")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_invalid_view_unbacked_view(self):
        cnt = CompileCounterWithBackend("inductor")

        # This view (u2, u3) -> (u0, u1) can't happen in general unless we know that input is contiguous or we have
        # hints to compute strides.
        def func(x, y):
            u0, u1 = y.tolist()
            result2 = x.view(u0, u1) * 10
            return result2

        compiled_func = torch.compile(fullgraph=True, backend=cnt, dynamic=True)(func)

        x = torch.randn(10, 10)
        # make x not contiguous.
        x = x.t_()
        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(x, 1)
        with self.assertRaises(torch._dynamo.exc.UserError):
            # throws a data dependent error.
            compiled_func(x, torch.tensor([5, 20]))

    @skipIfTorchDynamo()
    def test_unbind_not_dynamic(self):
        cnt = CompileCounter()

        @torch.compile(fullgraph=True, dynamic=True, backend=cnt)
        def func(y):
            return y.unbind(dim=2), y * 10

        func(torch.ones(5, 6, 7, 8))
        self.assertEqual(cnt.frame_count, 1)
        # it can be dynamic in all dimensions except dim=2
        func(torch.ones(4, 9, 7, 10))
        self.assertEqual(cnt.frame_count, 1)

        func(torch.ones(5, 6, 8, 8))
        func(torch.ones(5, 6, 9, 8))
        self.assertEqual(cnt.frame_count, 3)

    @skipIfTorchDynamo("not allowed to trace mark_unbacked")
    @fresh_cache()
    def test_unbacked_contiguous(self):
        cnt = CompileCounterWithBackend("inductor")

        def func(x):
            contig = x.contiguous()
            return (contig + 1) * 100

        compiled_func = torch.compile(fullgraph=True, backend=cnt, dynamic=True)(func)

        x = torch.randn(10, 10)
        # make x not contiguous.
        x = x.t_()
        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(x, 1)
        log_stream, ctx = logs_to_string(
            "torch._inductor.compile_fx", "post_grad_graphs"
        )
        with ctx():
            compiled_func(x)
            self.assertEqual(compiled_func(x), func(x))
            y = torch.rand(20, 20).t()
            self.assertEqual(compiled_func(y), func(y))
            self.assertEqual(cnt.frame_count, 1)
        output = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            output,
            expectedIfCppFakeTensor(
                """\
        ge: "Sym(u0 >= 0)" = arg0_1 >= 0;  arg0_1 = None
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u0 >= 0 on node 'ge'");  ge = _assert_scalar = None
        ge_1: "Sym(u1 >= 0)" = arg1_1 >= 0;  arg1_1 = None
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u1 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        clone: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.clone.default(arg2_1, memory_format = torch.contiguous_format);  arg2_1 = None
        add_3: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.add.Tensor(clone, 1);  clone = None
        mul_6: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.mul.Tensor(add_3, 100);  add_3 = None
        return (mul_6,)""",
                """\
        ge: "Sym(u0 >= 0)" = arg0_1 >= 0;  arg0_1 = None
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u0 >= 0 on node 'ge'");  ge = _assert_scalar = None
        ge_1: "Sym(u1 >= 0)" = arg1_1 >= 0;  arg1_1 = None
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u1 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        clone: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.clone.default(arg2_1, memory_format = torch.contiguous_format);  arg2_1 = None
        add: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.add.Tensor(clone, 1);  clone = None
        mul_2: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.mul.Tensor(add, 100);  add = None
        return (mul_2,)""",
            ),
            ignore_comments=True,
            ignore_empty_lines=True,
        )

        log_stream, ctx = logs_to_string(
            "torch._inductor.compile_fx", "post_grad_graphs"
        )
        with ctx():
            # recompilation will happen due to stride specialization.
            y = torch.rand(20, 20)
            torch._dynamo.decorators.mark_unbacked(y, 0)
            torch._dynamo.decorators.mark_unbacked(y, 1)
            self.assertEqual(compiled_func(y), func(y))
            self.assertEqual(cnt.frame_count, 2)

        output = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()

        # No clone this time since input is contiguous.
        self.assertExpectedInline(
            output,
            expectedIfCppFakeTensor(
                """\
        ge: "Sym(u0 >= 0)" = arg0_1 >= 0;  arg0_1 = None
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u0 >= 0 on node 'ge'");  ge = _assert_scalar = None
        ge_1: "Sym(u1 >= 0)" = arg1_1 >= 0;  arg1_1 = None
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u1 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        add: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.add.Tensor(arg2_1, 1);  arg2_1 = None
        mul_5: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.mul.Tensor(add, 100);  add = None
        return (mul_5,)""",
                """\
        ge: "Sym(u0 >= 0)" = arg0_1 >= 0;  arg0_1 = None
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u0 >= 0 on node 'ge'");  ge = _assert_scalar = None
        ge_1: "Sym(u1 >= 0)" = arg1_1 >= 0;  arg1_1 = None
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u1 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        add: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.add.Tensor(arg2_1, 1);  arg2_1 = None
        mul_3: "f32[u0, u1][Max(1, u1), 1]cpu" = torch.ops.aten.mul.Tensor(add, 100);  add = None
        return (mul_3,)""",
            ),
            ignore_comments=True,
            ignore_empty_lines=True,
        )

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_select_index(self):
        cnt = CompileCounterWithBackend("inductor")

        def func(x, y):
            u0 = y.item()
            return (
                torch.select(x, 0, u0),
                torch.select(x, 1, u0),
                torch.select(x, 2, u0),
            )

        compiled_func = torch.compile(fullgraph=True, backend=cnt, dynamic=True)(func)
        x = torch.rand(3, 3, 3)
        zero = torch.tensor([0])
        pos = torch.tensor([1])
        # code can handle both negative and positive indices.
        neg = torch.tensor([-1])

        log_stream, ctx = logs_to_string(
            "torch._inductor.compile_fx", "post_grad_graphs"
        )
        with ctx():
            self.assertEqual(compiled_func(x, zero), func(x, zero))
        output = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            output,
            """\
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(arg0_1);  arg0_1 = None
        select: "f32[s77, s77][s77, 1]cpu" = torch.ops.aten.select.int(arg2_1, 0, _local_scalar_dense)
        select_1: "f32[s77, s77][s77**2, 1]cpu" = torch.ops.aten.select.int(arg2_1, 1, _local_scalar_dense)
        select_2: "f32[s77, s77][s77**2, s77]cpu" = torch.ops.aten.select.int(arg2_1, 2, _local_scalar_dense);  arg2_1 = _local_scalar_dense = None
        return (select, select_1, select_2)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )
        self.assertEqual(compiled_func(x, pos), func(x, pos))
        self.assertEqual(compiled_func(x, neg), func(x, neg))
        self.assertEqual(cnt.frame_count, 1)

        def func2(x, y):
            u0, u1 = y.tolist()
            return torch.select(x, 0, u0 + u1)

        compiled_func2 = torch.compile(fullgraph=True, backend=cnt, dynamic=False)(
            func2
        )
        zero = torch.tensor([0, 0])
        pos = torch.tensor([1, 1])
        neg = torch.tensor([-1, -1])

        self.assertEqual(compiled_func2(x, pos), func2(x, pos))
        self.assertEqual(compiled_func2(x, neg), func2(x, neg))
        self.assertEqual(compiled_func2(x, zero), func2(x, zero))
        self.assertEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_select_2(self):
        class M(torch.nn.Module):
            def forward(self, x):
                nz = x.nonzero()
                return nz[-1]

        mod = M()
        x = torch.randn(4)
        self.assertEqual(torch.compile(mod)(x), mod(x))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_select_index_with_check(self):
        def func3(x, y):
            u0 = y.item()
            # Test that taking the non-unbacked path works fine also.
            torch._check(u0 >= 0)
            return (torch.select(x, 1, u0),)

        compiled_func3 = torch.compile(
            fullgraph=True, backend="inductor", dynamic=True
        )(func3)
        x = torch.rand(3, 3, 3)
        zero = torch.tensor([0])
        pos = torch.tensor([1])
        print(compiled_func3(x, pos))

        self.assertEqual(compiled_func3(x, pos), func3(x, pos))
        self.assertEqual(compiled_func3(x, zero), func3(x, zero))

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_unbacked_select_index_cpp_wrapper(self):
        self.test_unbacked_select_index()

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_select2(self):
        def f(idx, x):
            x = x.select(0, idx.item())
            return x @ x

        x = torch.randn(3, 3, 3)
        idx = torch.tensor(1, dtype=torch.int64)
        out = torch.compile(f)(idx, x)
        self.assertEqual(out, f(idx, x))

    def test_trunc_int_div_true(self):
        @torch.compile(backend="inductor", dynamic=True, fullgraph=True)
        def f(x, s13, s57, s77):
            torch._check(s13 >= 0)
            torch._check(s57 >= 0)
            torch._check(s77 >= 0)
            if int(s13 * ((s57 // s13) + (s77 // s13)) / s13) >= 1:
                return x * 2
            else:
                return x * 100

        # ensure we compile this with no errors.
        x = torch.rand(10)
        f(x, 4, 4096, 3920)

    @skipIfTorchDynamo("not allowed to trace mark_unbacked")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_reshape3(self):
        def func(x):
            x = x.as_strided([x.size()[0], 1536], [2048, 1])
            result1 = x.view(x.size()[0], -1, 128)
            return result1 * 10

        compiled = torch.compile(fullgraph=True, backend="inductor")(func)
        x = torch.randn(10, 2048)

        torch._dynamo.decorators.mark_unbacked(x, 0)
        self.assertEqual(func(x), compiled(x))

    @fresh_cache()
    @skipIfTorchDynamo("not allowed to trace mark_unbacked")
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_reshape_copy(self):
        cnt = CompileCounterWithBackend("inductor")

        # Reshape happens in place reshape (no-clone)
        # reshape u1 -> (u0*u0)
        def func(x, y):
            f = y.item()
            t3 = torch._ops.ops.aten._reshape_copy(x, (f, f))
            return t3

        compiled_func = torch.compile(
            fullgraph=True,
            backend=cnt,
            dynamic=True,
        )(func)

        # create a non-contiguous with data being even numbers in [0:cnt-1]
        # and reshape it into sqrt(cnt)*sqrt(cnt)
        def make_non_contiguous_tensor_and_test(cnt):
            # create a non-contiguous tensor x that is skipping odd indices.
            x = torch.arange(cnt * 2)
            x = x.as_strided((x.size()[0] // 2,), (2,))

            torch._dynamo.decorators.mark_unbacked(x, 0)
            sz = torch.tensor([int(math.sqrt(cnt))])
            compiled_result = compiled_func(x, sz)
            eager_result = func(x, sz)
            self.assertEqual(compiled_result, eager_result)

        log_stream, ctx = logs_to_string(
            "torch._functorch._aot_autograd.graph_capture", "aot_graphs"
        )
        with ctx():
            make_non_contiguous_tensor_and_test(4)
        aot_graphs = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            aot_graphs,
            """\
def forward(self, arg0_1: "i64[1][1]cpu", arg1_1: "Sym(u1)", arg2_1: "Sym(s7)", arg3_1: "i64[u1][s7]cpu"):
        ge: "Sym(u1 >= 0)" = arg1_1 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u1 >= 0 on node 'ge'");  ge = _assert_scalar = None
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(arg0_1);  arg0_1 = None
        ge_1: "Sym(u0 >= 0)" = _local_scalar_dense >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u0 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        pow_1: "Sym(u0**2)" = _local_scalar_dense ** 2
        eq: "Sym(Eq(u1, u0**2))" = arg1_1 == pow_1;  arg1_1 = pow_1 = None
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(eq, "Runtime assertion failed for expression Eq(u1, u0**2) on node 'eq'");  eq = _assert_scalar_2 = None
        _reshape_copy: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten._reshape_copy.default(arg3_1, [_local_scalar_dense, _local_scalar_dense]);  arg3_1 = _local_scalar_dense = None
        return (_reshape_copy,)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )

        make_non_contiguous_tensor_and_test(49)
        self.assertEqual(cnt.frame_count, 1)

        # Pass in a contiguous tensor, it will recompile due to stride being 1 (0/1 specialization).
        # marking strides unbacked would have avoided the recompilation here.
        x = torch.arange(100)
        torch._dynamo.decorators.mark_unbacked(x, 0)

        log_stream, ctx = logs_to_string(
            "torch._functorch._aot_autograd.graph_capture", "aot_graphs"
        )
        with ctx():
            compiled_result = compiled_func(x, torch.tensor([10]))
            eager_result = func(x, torch.tensor([10]))
            self.assertEqual(compiled_result, eager_result)
            self.assertEqual(cnt.frame_count, 2)

        aot_graphs = "\n".join(log_stream.getvalue().strip().split("\n")[4:]).strip()
        self.assertExpectedInline(
            aot_graphs,
            """\
def forward(self, arg0_1: "i64[1][1]cpu", arg1_1: "Sym(u1)", arg2_1: "i64[u1][1]cpu"):
        ge: "Sym(u1 >= 0)" = arg1_1 >= 0
        _assert_scalar = torch.ops.aten._assert_scalar.default(ge, "Runtime assertion failed for expression u1 >= 0 on node 'ge'");  ge = _assert_scalar = None
        _local_scalar_dense: "Sym(u0)" = torch.ops.aten._local_scalar_dense.default(arg0_1);  arg0_1 = None
        ge_1: "Sym(u0 >= 0)" = _local_scalar_dense >= 0
        _assert_scalar_1 = torch.ops.aten._assert_scalar.default(ge_1, "Runtime assertion failed for expression u0 >= 0 on node 'ge_1'");  ge_1 = _assert_scalar_1 = None
        pow_1: "Sym(u0**2)" = _local_scalar_dense ** 2
        eq: "Sym(Eq(u1, u0**2))" = arg1_1 == pow_1;  arg1_1 = pow_1 = None
        _assert_scalar_2 = torch.ops.aten._assert_scalar.default(eq, "Runtime assertion failed for expression Eq(u1, u0**2) on node 'eq'");  eq = _assert_scalar_2 = None
        _reshape_copy: "i64[u0, u0][Max(1, u0), 1]cpu" = torch.ops.aten._reshape_copy.default(arg2_1, [_local_scalar_dense, _local_scalar_dense]);  arg2_1 = _local_scalar_dense = None
        return (_reshape_copy,)""",
            ignore_comments=True,
            ignore_empty_lines=True,
        )

        x = torch.arange(25)
        compiled_result = compiled_func(x, torch.tensor([5]))
        eager_result = func(x, torch.tensor([5]))
        self.assertEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_item(self):
        def func():
            _x_ms = torch.tensor([True, False], dtype=torch.int64)
            _mask_ms = torch.zeros_like(_x_ms, dtype=torch.bool)
            _mask_ms[:1] = True
            var_node_2 = torch.masked_select(_x_ms, _mask_ms)
            var_node_0 = var_node_2.item()
            return var_node_0

        result_original = func()
        compiled_program = torch.compile(func, fullgraph=True, dynamic=True)
        result_compiled = compiled_program()
        self.assertEqual(result_original, result_compiled)

    def test_unbacked_item_set_item(self):
        def my_arithmetic(a, b):
            wrk = torch.zeros(a.size(0))
            for i in range(a.size(0)):
                idx = b[i].item()
                wrk[idx] += 1

            return wrk

        compiled = torch.compile(my_arithmetic, fullgraph=True, disable=False)
        a = torch.randn([9])
        b = torch.ones(9, dtype=torch.int32)
        compiled(a, b)
        self.assertEqual(compiled(a, b), my_arithmetic(a, b))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_item_set_item2(self):
        def accumulate(X0, start):
            start = start.item()
            N = 3
            result = X0[start]
            for i in range(N):
                result += X0[start + 1 + i]
            return result

        compiled = torch.compile(accumulate, fullgraph=True)
        X0 = torch.randn(10, 10)
        self.assertEqual(
            accumulate(X0, torch.tensor([1])), compiled(X0, torch.tensor([1]))
        )

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_unbacked_item_set_item3(self):
        def func(x, y):
            u0 = y.item()
            x[u0] = 0
            return x

        compiled = torch.compile(func, fullgraph=True, disable=False)
        b = torch.tensor([0])
        a = torch.ones(9, dtype=torch.int32)

        compiled(a, b)
        self.assertEqual(compiled(a, b), func(a, b))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_select_scatter_unbacked_index(self):
        def func(x, y):
            u0 = y.item()
            # Create a scalar tensor to scatter into the selected index
            scalar_src = torch.tensor(42, dtype=x.dtype)
            return x.select_scatter(scalar_src, 0, u0)

        compiled = torch.compile(func, fullgraph=True, dynamic=True, backend="inductor")
        b = torch.tensor([0])
        a = torch.ones(9, dtype=torch.int32)

        self.assertEqual(compiled(a, b), func(a, b))

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_narrow_unbacked_start(self):
        def func(x, start, length):
            # unbacked start
            u0 = start.item()
            return torch.narrow(x, 0, u0, length)

        compiled_func = torch.compile(func, fullgraph=True, backend="inductor")

        x = torch.tensor([1, 2, 3, 4, 5, 6])

        # Test cases: (start, length)
        test_cases = [
            # Negative starts
            (-2, 2),  # Start from second-to-last element
            (-1, 1),  # Start from last element
            (-3, 3),  # Start from third-to-last element
            (-6, 2),  # Start from beginning (negative)
            (-4, 1),  # Start from fourth-to-last element
            # Positive starts
            (0, 2),  # Start from beginning
            (1, 3),  # Start from second element
            (2, 2),  # Start from third element
            (4, 2),  # Start near end
            # Edge cases
            (0, 6),  # Full tensor
            (0, 1),  # Single element from start
            (5, 1),  # Single element from end
        ]

        for start_val, length in test_cases:
            with self.subTest(start=start_val, length=length):
                start = torch.tensor([start_val])

                # Test with compiled function
                result_compiled = compiled_func(x, start, length)

                # Test with eager function (expected behavior)
                result_eager = func(x, start, length)

                # Compare results
                self.assertEqual(result_compiled, result_eager)

    @fresh_cache()
    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    @torch._inductor.config.patch("cpp_wrapper", True)
    def test_narrow_unbacked_start_cpp_wrapper(self):
        """Test narrow with unbacked start with cpp_wrapper"""
        self.test_narrow_unbacked_start()

    @skipIfTorchDynamo("mark_unbacked not supported")
    def test_unbacked_norm_no_dde(self):
        def vector_norm(x):
            return torch.linalg.vector_norm(x)

        def dist_fn(x, y):
            return torch.dist(x, y)

        def norm_fro(x):
            return torch.norm(x, p="fro")

        x = torch.randn(4, 5)
        y = torch.randn(4, 5)
        for dim in range(x.ndim):
            torch._dynamo.decorators.mark_unbacked(x, dim)
            torch._dynamo.decorators.mark_unbacked(y, dim)

        for fn, args in [
            (vector_norm, (x,)),
            (dist_fn, (x, y)),
            (norm_fro, (x,)),
        ]:
            torch._dynamo.reset()
            compiled = torch.compile(fn, fullgraph=True, backend="eager")
            compiled(*args)

    @skipIfTorchDynamo()
    @torch.fx.experimental._config.patch("backed_size_oblivious", True)
    def test_backed_size_oblivious_expand(self):
        cnt = CompileCounterWithBackend("inductor")
        torch._dynamo.reset()

        def func(a, shape):
            return a.expand(*shape)

        compiled = torch.compile(func, fullgraph=True, backend=cnt, dynamic=True)

        def run(a, shape):
            self.assertEqual(compiled(a, shape), func(a, shape))

        # No specialization - matching dimensions
        run(torch.rand(2, 10), (2, 10))
        run(torch.rand(5, 5), (5, 5))
        self.assertEqual(cnt.frame_count, 1)  # Single compilation

        cnt.clear()
        torch._dynamo.reset()

        # Specialize input dim to 1 (broadcasting)
        # Input dim is 1, needs to expand to larger size
        run(torch.rand(1, 10), (9, 10))  # Compile with input[0] == 1
        run(torch.rand(1, 5), (7, 5))  # Reuse same compiled graph
        self.assertEqual(cnt.frame_count, 1)
        # Changing input from 1 triggers recompilation
        run(torch.rand(5, 10), (5, 10))
        self.assertEqual(cnt.frame_count, 2)

        cnt.clear()
        torch._dynamo.reset()

        # Multi-dimensional broadcasting
        # Multiple dimensions with different broadcast semantics
        run(torch.rand(1, 1, 10), (5, 7, 10))  # Broadcast first two dims
        run(torch.rand(1, 1, 5), (3, 4, 5))  # Reuse pattern
        self.assertEqual(cnt.frame_count, 1)

    @skipIfTorchDynamo()
    @torch.fx.experimental._config.patch("backed_size_oblivious", True)
    def test_backed_size_oblivious_broadcast(self):
        cnt = CompileCounterWithBackend("inductor")
        torch._dynamo.reset()

        def func(a, b):
            torch.broadcast_shapes(a.size(), b.size())
            return a + b

        compiled = torch.compile(func, fullgraph=True, backend=cnt, dynamic=True)

        def run(a, b):
            self.assertEqual(compiled(a, b), func(a, b))

        # No 0/1 specializations, no broadcasts.
        # but a[0] == b[0] and a[1] == b[1] are asserted.
        run(torch.rand(1, 10), torch.rand(1, 10))
        run(torch.rand(1, 1), torch.rand(1, 1))
        run(torch.rand(10, 10), torch.rand(10, 10))

        self.assertEqual(cnt.frame_count, 1)
        run(torch.rand(10, 10), torch.rand(1, 10))
        self.assertEqual(cnt.frame_count, 2)

        cnt.clear()
        torch._dynamo.reset()

        # specialize a[0] == 1. b[0] not specialized.
        run(torch.rand(1, 10), torch.rand(9, 10))
        run(torch.rand(1, 10), torch.rand(1, 10))
        self.assertEqual(cnt.frame_count, 1)
        # if we change a[0] we get recompilation.
        run(torch.rand(10, 10), torch.rand(10, 10))
        self.assertEqual(cnt.frame_count, 2)

        cnt.clear()
        torch._dynamo.reset()

        # TODO duck sizing shall be disabled when backed_size_oblivious
        # is on probably.
        # specialize b[0] == 1. a[0] not specialized.
        run(torch.rand(10, 11), torch.rand(1, 11))
        run(torch.rand(1, 10), torch.rand(1, 10))
        self.assertEqual(cnt.frame_count, 1)
        run(torch.rand(2, 10), torch.rand(2, 10))
        self.assertEqual(cnt.frame_count, 2)

    @skipIfTorchDynamo()
    @torch.fx.experimental._config.patch("backed_size_oblivious", True)
    def test_backed_size_oblivious_expand_outplace_hint_one(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        operations = (
            ("binary", lambda lhs, rhs: (torch.logical_and(lhs, rhs),)),
            ("tensor_list", torch.broadcast_tensors),
        )
        for name, operation in operations:
            with self.subTest(name=name):
                shape_env = ShapeEnv(specialize_zero_one=False)
                s0 = create_symint(
                    shape_env,
                    1,
                    duck=False,
                    do_not_specialize_zero_one=True,
                )
                with FakeTensorMode(shape_env=shape_env):
                    lhs = torch.empty((s0, 8), dtype=torch.bool)
                    rhs = torch.empty((1, 8), dtype=torch.bool)
                    outputs = operation(lhs, rhs)

                for output in outputs:
                    self.assertIsInstance(output.shape[0], torch.SymInt)
                    self.assertEqual(output.shape[0].node.expr, s0.node.expr)
                self.assertEqual(shape_env.guards, [])

    @torch._dynamo.config.patch("capture_dynamic_output_shape_ops", True)
    def test_unbacked_view_extra(self):
        def fn(x):
            i0 = x.nonzero().size(0)
            y = torch.zeros((i0, 192))
            return y.view([12, -1, 192])

        res1 = torch.compile(fn, fullgraph=True)(torch.ones((12,)))
        res2 = fn(torch.ones((12,)))
        self.assertEqual(res1, res2)

    @skipIfTorchDynamo("mark_dynamic not supported")
    def test_hint_override_consistent_stride1(self):
        @torch.compile(fullgraph=True, dynamic=True)
        def func(x):
            a = torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(
                x.size()[2]
            )
            b = torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(
                x.stride()[1]
            )
            torch._check(a == b)
            torch._check(a == 6)

            a = torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(
                x.size()[1] * x.size()[2]
            )
            b = torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(
                x.stride()[0]
            )
            torch._check(a == b)
            torch._check(a == 120)

            return a, b, x * 100

        x = torch.rand(10, 20, 30)

        torch._dynamo.mark_dynamic(x, 0, hint_override=2)
        torch._dynamo.mark_dynamic(x, 2, hint_override=6)

        func(x)

    @skipIfTorchDynamo("mark_dynamic not supported")
    def test_hint_override_consistent_stride2(self):
        @torch.compile(fullgraph=True, dynamic=True)
        def func(x):
            # only one of the sizes has hint overridden.
            a = torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(
                x.size()[1] * x.size()[2]
            )
            b = torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(
                x.stride()[0]
            )
            torch._check(a == b)
            torch._check(a == 24)

            return a, b, x * 100

        x = torch.rand(10, 20, 30)

        torch._dynamo.mark_dynamic(x, 0, hint_override=2)
        torch._dynamo.mark_dynamic(x, 1, hint_override=4)
        torch._dynamo.mark_dynamic(x, 2, hint_override=6)
        func(x)

    def test_optimization_hint(self):
        @torch.compile(fullgraph=True)
        def func(x):
            u0 = x.item()
            a = torch.ones([u0])
            torch._check(
                torch.fx.experimental.symbolic_shapes.optimization_hint(
                    a.size()[0], fallback=300
                )
                == 300
            )
            b = torch.ones([x.item() * 2])
            torch._check(
                torch.fx.experimental.symbolic_shapes.optimization_hint(
                    b.size()[0], fallback=300
                )
                == 600
            )

            return a * 10

        func(torch.tensor([33]))

    def test_guarding_hint_or_throw(self):
        @torch.compile(fullgraph=True)
        def func(x):
            u0 = x.item()
            a = torch.ones([u0])
            torch._check(
                torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(
                    a.size()[0]
                )
                == 300
            )

            return a * 10

        self.assertRaises(GuardOnDataDependentSymNode, lambda: func(torch.tensor([33])))

    @staticmethod
    def _make_offset_size_storage_symbols(creation_order):
        """Creates unbacked symbols "storage", "size" and "offset", in
        creation_order, with the assert offset + size <= storage. Returns
        (sizevars, name -> sympy symbol)."""
        shape_env = ShapeEnv()
        syms = {name: shape_env.create_unbacked_symint() for name in creation_order}
        for s in syms.values():
            torch._check(s >= 0)
        torch._check(syms["offset"] + syms["size"] <= syms["storage"])
        sizevars = SizeVarAllocator(shape_env)
        return sizevars, {name: s.node.expr for name, s in syms.items()}

    def test_consistent_hints_satisfy_assert_in_any_order(self):
        names = ["storage", "size", "offset"]
        # creation_order sets the symbols' indices (and so which one the assert
        # is keyed on); hint_order sets which one gets a value first. Try every
        # pair of the two.
        for creation_order, hint_order, fallback in itertools.product(
            itertools.permutations(names),
            itertools.permutations(names),
            [1, 7, 100, 8192],
        ):
            with self.subTest(
                creation_order=creation_order, hint_order=hint_order, fallback=fallback
            ):
                sizevars, s = self._make_offset_size_storage_symbols(
                    list(creation_order)
                )
                state = ConsistentHintState(sizevars.shape_env)
                with consistent_hints(state):
                    hints = {
                        name: sizevars.optimization_hint(s[name], fallback)
                        for name in hint_order
                    }
                self.assertTrue(all(v >= 0 for v in hints.values()), hints)
                self.assertLessEqual(
                    hints["offset"] + hints["size"], hints["storage"], hints
                )

    def test_consistent_hints_persist_across_contexts(self):
        fallback = torch._inductor.config.unbacked_symint_fallback
        sizevars, s = self._make_offset_size_storage_symbols(
            ["storage", "size", "offset"]
        )
        view_end = s["offset"] + s["size"]
        state = ConsistentHintState(sizevars.shape_env)
        with consistent_hints(state):
            self.assertEqual(sizevars.optimization_hint(s["storage"]), fallback)
            self.assertEqual(sizevars.optimization_hint(s["size"]), fallback)
        # Outside the context, hints are independent again.
        self.assertEqual(sizevars.optimization_hint(s["offset"]), fallback)
        with consistent_hints(state):
            # storage and size keep their values, so the view fits its storage.
            self.assertEqual(sizevars.optimization_hint(s["offset"]), 0)
            self.assertEqual(sizevars.optimization_hint(view_end), fallback)
            # Hints agree: hint(offset + size) == hint(offset) + hint(size).
            self.assertEqual(
                sizevars.optimization_hint(s["offset"])
                + sizevars.optimization_hint(s["size"]),
                sizevars.optimization_hint(view_end),
            )

    def test_consistent_hints_only_apply_to_own_shape_env(self):
        shape_env, (u0,) = self._make_unbacked_symints(1)
        other_shape_env, (other_u0, other_u1) = self._make_unbacked_symints(2)
        torch._check(other_u0 <= 10)
        other_sizevars = SizeVarAllocator(other_shape_env)
        symbol, other_symbol = u0.node.expr, other_u0.node.expr
        # Independent ShapeEnvs can create equal SymPy symbols.
        self.assertEqual(symbol, other_symbol)
        state = ConsistentHintState(shape_env)
        with consistent_hints(state):
            self.assertEqual(shape_env.optimization_hint(symbol, fallback=100), 100)
            self.assertEqual(
                other_shape_env.optimization_hint(other_symbol, fallback=100), 10
            )
            self.assertEqual(other_sizevars.optimization_hint(other_symbol, 100), 10)
            self.assertEqual(other_sizevars.optimization_hint(other_symbol, 100), 10)
            self.assertEqual(other_sizevars.optimization_hint(other_u1.node.expr, 7), 7)
            self.assertEqual(state.assignments, {symbol: 100})
            self.assertEqual(shape_env.optimization_hint(symbol, fallback=7), 100)

    def test_consistent_hints_eq_sum_of_four_any_order(self):
        names = ["u0", "u1", "u2", "u3"]
        for eq_first, hint_order, fallback in itertools.product(
            [False, True], itertools.permutations(names), [1, 30, 8192]
        ):
            with self.subTest(
                eq_first=eq_first, hint_order=hint_order, fallback=fallback
            ):
                shape_env = ShapeEnv()
                syms = {name: shape_env.create_unbacked_symint() for name in names}
                total = sum(syms.values())
                if eq_first:
                    torch._check(total == 100)
                for s in syms.values():
                    torch._check(s >= 1)
                if not eq_first:
                    torch._check(total == 100)
                sizevars = SizeVarAllocator(shape_env)
                state = ConsistentHintState(shape_env)
                with consistent_hints(state):
                    hints = {
                        name: sizevars.optimization_hint(syms[name].node.expr, fallback)
                        for name in hint_order
                    }
                self.assertTrue(all(v >= 1 for v in hints.values()), hints)
                self.assertEqual(sum(hints.values()), 100, hints)

    def test_consistent_hints_eq_product(self):
        # Per-symbol bounds skip the non-linear Eq, but the existing Eq
        # canonicalization still rewrites u0 * u1 to 100, inside the context too.
        shape_env = ShapeEnv()
        u0, u1 = (shape_env.create_unbacked_symint() for _ in range(2))
        torch._check(u0 >= 1)
        torch._check(u1 >= 1)
        torch._check(u0 * u1 == 100)
        sizevars = SizeVarAllocator(shape_env)
        product = u0.node.expr * u1.node.expr
        self.assertEqual(sizevars.optimization_hint(product), 100)
        state = ConsistentHintState(shape_env)
        with consistent_hints(state):
            sizevars.optimization_hint(u0.node.expr)
            sizevars.optimization_hint(u1.node.expr)
            self.assertEqual(sizevars.optimization_hint(product), 100)

    @staticmethod
    def _make_unbacked_symints(n, lower=0):
        shape_env = ShapeEnv()
        syms = [shape_env.create_unbacked_symint() for _ in range(n)]
        if lower is not None:
            for s in syms:
                torch._check(s >= lower)
        return shape_env, syms

    def test_consistent_hints_eq_partial_rewrite(self):
        # Eq(u0 + u1, 100) rewrites u0 + u1 inside u0 + u1 + u2, so only u2
        # gets a value.
        shape_env, (u0, u1, u2) = self._make_unbacked_symints(3)
        torch._check(u0 + u1 == 100)
        sizevars = SizeVarAllocator(shape_env)
        a, b, c = (u.node.expr for u in (u0, u1, u2))
        state = ConsistentHintState(shape_env)
        with consistent_hints(state):
            self.assertEqual(sizevars.optimization_hint(a + b + c, 30), 130)
            self.assertEqual(state.assignments, {c: 30})

    def test_consistent_hints_eq_scaled_sum(self):
        shape_env, (u0, u1) = self._make_unbacked_symints(2)
        torch._check(u0 + u1 == 100)
        sizevars = SizeVarAllocator(shape_env)
        a, b = u0.node.expr, u1.node.expr
        state = ConsistentHintState(shape_env)
        with consistent_hints(state):
            self.assertEqual(sizevars.optimization_hint(10 * a + 10 * b), 1000)
            self.assertEqual(
                sizevars.optimization_hint(a) + sizevars.optimization_hint(b), 100
            )

    def test_consistent_hints_eq_without_lower_bounds(self):
        # Without a finite lower bound on u1, satisfying the Eq can make it
        # negative; documents current behavior.
        fallback = torch._inductor.config.unbacked_symint_fallback
        shape_env, (u0, u1) = self._make_unbacked_symints(2, lower=None)
        torch._check(u0 + u1 == 100)
        sizevars = SizeVarAllocator(shape_env)
        state = ConsistentHintState(shape_env)
        with consistent_hints(state):
            h0 = sizevars.optimization_hint(u0.node.expr)
            h1 = sizevars.optimization_hint(u1.node.expr)
        self.assertEqual(h0 + h1, 100)
        self.assertEqual(h0, fallback)
        self.assertLess(h1, 0)

    def test_consistent_hints_nonlinear_eq_with_override(self):
        # Eq(a * b * c, 10) with a overridden to 100 has no integer solution.
        # b is hinted while c is unknown, so the non-linear assert gives no
        # bound and b keeps the fallback. Then the assert is linear in c,
        # 819200 * c == 10, whose range [1, 0] is empty, so c gets its upper
        # bound 0. The Eq canonicalization still hints a * b * c as 10.
        fallback = torch._inductor.config.unbacked_symint_fallback
        shape_env, (a, b, c) = self._make_unbacked_symints(3, lower=1)
        torch._check(a * b * c == 10)
        shape_env._set_unbacked_var_to_hint_override(a, 100)
        sizevars = SizeVarAllocator(shape_env)
        x, y, z = (u.node.expr for u in (a, b, c))
        state = ConsistentHintState(shape_env)
        with consistent_hints(state):
            hints = [sizevars.optimization_hint(u) for u in (x, y, z)]
            product = sizevars.optimization_hint(x * y * z)
        self.assertEqual(hints, [100, fallback, 0])
        self.assertEqual(product, 10)

    def test_optimization_hint_hint_override_in_asserts(self):
        shape_env = ShapeEnv()
        u0, u1 = (shape_env.create_unbacked_symint() for _ in range(2))
        torch._check(u0 >= 0)
        torch._check(u1 >= 0)
        torch._check(u1 <= u0)
        shape_env._set_unbacked_var_to_hint_override(u0, 16)
        sizevars = SizeVarAllocator(shape_env)
        self.assertEqual(sizevars.optimization_hint(u1.node.expr), 16)

    def test_consistent_hints_hint_override(self):
        shape_env = ShapeEnv()
        u0, u1, u2 = (shape_env.create_unbacked_symint() for _ in range(3))
        for u in (u0, u1, u2):
            torch._check(u >= 0)
        torch._check(u0 + u1 <= u2)
        shape_env._set_unbacked_var_to_hint_override(u2, 150)
        sizevars = SizeVarAllocator(shape_env)
        state = ConsistentHintState(sizevars.shape_env)
        with consistent_hints(state):
            self.assertEqual(sizevars.optimization_hint(u0.node.expr, 100), 100)
            # u2 is never hinted here; its override still bounds u1.
            self.assertEqual(sizevars.optimization_hint(u1.node.expr, 100), 50)

    def test_consistent_hints_applies_to_shape_env_optimization_hint(self):
        shape_env = ShapeEnv()
        u0, u1, u2 = (shape_env.create_unbacked_symint() for _ in range(3))
        for u in (u0, u1, u2):
            torch._check(u >= 0)
        torch._check(u0 + u1 <= u2)
        sizevars = SizeVarAllocator(shape_env)
        symbols = [u.node.expr for u in (u0, u1, u2)]
        state = ConsistentHintState(sizevars.shape_env)
        with consistent_hints(state):
            self.assertEqual(
                [shape_env.optimization_hint(u, fallback=100) for u in symbols],
                [100, 100, 200],
            )
        self.assertEqual(shape_env.optimization_hint(symbols[2], fallback=100), 100)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_shape_id_unifies_unbacked_symbols(self):
        """
        Test that shape_id parameter in mark_unbacked causes tensors to share
        the same unbacked symbol, allowing equality comparisons without DDE.
        """

        def func(x, y):
            if x.size()[0] == y.size()[0]:
                return x + y
            else:
                return x - y

        # Test 1: Without shape_id, comparing unbacked symbols raises DDE
        x1 = torch.rand(4, 3)
        y1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0)
        torch._dynamo.decorators.mark_unbacked(y1, 0)

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.UserError):
            compiled_func = torch.compile(func, fullgraph=True, backend="eager")
            compiled_func(x1, y1)

        # Test 2: With shape_id, same symbol is used - no DDE, fullgraph succeeds
        x2 = torch.rand(4, 3)
        y2 = torch.rand(4, 3)

        torch._dynamo.reset()
        compiled_func = torch.compile(func, fullgraph=True, backend="eager")
        result = compiled_func(x2, y2)
        # Since both use same symbol, x.size()[0] == y.size()[0] is always True
        self.assertTrue(torch.allclose(result, x2 + y2))

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_shape_id_runtime_assertion_on_mismatch(self):
        """
        Test that shape_id with different actual sizes at runtime
        raises an assertion error during tracing. This ensures that duck shaping
        violations are caught rather than silently producing incorrect results.
        """

        def func(x, y):
            return x + y

        torch._dynamo.reset()
        compiled_func = torch.compile(func, fullgraph=True, backend="eager")

        # First, compile with valid inputs (same batch size)
        x1 = torch.rand(4, 3)
        y1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0, shape_id="batch")
        torch._dynamo.decorators.mark_unbacked(y1, 0, shape_id="batch")
        result = compiled_func(x1, y1)
        self.assertTrue(torch.allclose(result, x1 + y1))

        # Now pass tensors with different batch sizes but same shape_id
        # This triggers recompilation, and during tracing the torch._check
        # equality assertion will fail because the sizes don't match
        x2 = torch.rand(4, 3)
        y2 = torch.rand(5, 3)  # Different batch size!
        torch._dynamo.decorators.mark_unbacked(x2, 0, shape_id="batch")
        torch._dynamo.decorators.mark_unbacked(y2, 0, shape_id="batch")

        # Should raise an AssertionError during guard building because batch sizes don't match
        with self.assertRaises(AssertionError):
            compiled_func(x2, y2)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_shape_id_recompilation(self):
        """
        Test that changing _dynamo_shape_ids triggers recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with shape_id
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0, shape_id="batch")
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same shape_id - no recompilation
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, 0, shape_id="batch")
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call without shape_id - should recompile
        x3 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x3, 0)
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_shape_id_no_recompile_without_unbacked_indices(self):
        """
        Test that passing a tensor without _dynamo_unbacked_indices after
        compiling with shape_ids does NOT trigger recompilation.
        The guard on shape_ids only applies when the runtime tensor
        also has _dynamo_unbacked_indices.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with shape_id (has _dynamo_unbacked_indices)
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0, shape_id="batch")
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with regular tensor (no _dynamo_unbacked_indices)
        # Should NOT recompile - guard passes when no _dynamo_unbacked_indices
        x2 = torch.rand(4, 3)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_shape_id_recompile_with_different_id(self):
        """
        Test that passing a tensor with same _dynamo_dynamic_indices but
        different shape_id DOES trigger recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with shape_id="batch"
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0, shape_id="batch")
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with different shape_id - should recompile
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, 0, shape_id="other")
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_bounds_partially_specified(self):
        """
        Unbacked sizes are size oblivious, an unspecified min stays 0.
        """
        ranges = []

        def backend(gm, example_inputs):
            for arg in example_inputs:
                if isinstance(arg, torch.SymInt):
                    vr = arg.node.shape_env.var_to_range[arg.node.expr]
                    ranges.append((vr.lower, vr.upper))
            return gm.forward

        for kwargs, expected in (
            ({"max": 10}, (0, 10)),
            ({"min": 3}, (3, int_oo)),
            ({"min": 3, "max": 10}, (3, 10)),
            ({}, (0, int_oo)),
        ):
            with self.subTest(kwargs=kwargs):
                torch._dynamo.reset()
                ranges.clear()
                x = torch.randn(4)
                torch._dynamo.decorators.mark_unbacked(x, 0, **kwargs)
                torch.compile(lambda t: t.cos() * t.shape[0], backend=backend)(x)
                self.assertEqual(ranges, [expected])

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_bounds_recompilation(self):
        """
        Test that changing _dynamo_unbacked_bounds triggers recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with min/max bounds
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0, min=1, max=100)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same bounds - no recompilation
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, 0, min=1, max=100)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call without bounds - should recompile
        x3 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x3, 0)
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 2)

        # Fourth call with different bounds - should recompile
        x4 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x4, 0, min=1, max=200)
        compiled_func(x4)
        self.assertEqual(counter.frame_count, 3)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_bounds_no_recompile_without_unbacked_indices(self):
        """
        Test that passing a tensor without _dynamo_unbacked_indices after
        compiling with bounds does NOT trigger recompilation.
        The guard on bounds only applies when the runtime tensor
        also has _dynamo_unbacked_indices.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with bounds (has _dynamo_unbacked_indices)
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0, min=1, max=100)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with regular tensor (no _dynamo_unbacked_indices)
        # Should NOT recompile - guard passes when no _dynamo_unbacked_indices
        x2 = torch.rand(4, 3)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_no_bounds_then_bounds(self):
        """
        Test that compiling without bounds then calling with bounds
        triggers recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with mark_unbacked but no bounds
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same (no bounds) - no recompilation
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, 0)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call with min=1, max=100 - should recompile
        # (compiled without bounds, now calling with bounds)
        x3 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x3, 0, min=1, max=100)
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_indices_recompilation(self):
        """
        Test that changing _dynamo_unbacked_indices triggers recompilation.
        Uses subset match semantics: runtime indices must be a subset of compiled indices,
        unless the runtime tensor has no attribute (unspecified = don't care).
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with unbacked indices [0, 1]
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, [0, 1])
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same unbacked indices - no recompilation
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, [0, 1])
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call with subset [0] - should NOT recompile (subset of {0, 1})
        x3 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x3, 0)
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 1)

        # Fourth call with no unbacked indices (plain tensor) - should NOT recompile
        # (no attribute = unspecified = don't care, reuse existing frame)
        x4 = torch.rand(4, 3)
        compiled_func(x4)
        self.assertEqual(counter.frame_count, 1)

        # Fifth call with superset [0, 1, 2] - should recompile (not a subset of {0, 1})
        x5 = torch.rand(4, 3, 5)
        torch._dynamo.decorators.mark_unbacked(x5, [0, 1, 2])
        compiled_func(x5)
        self.assertEqual(counter.frame_count, 2)

        # Sixth call with empty list [] - should NOT recompile
        # (empty list is a no-op, no attribute set, same as plain tensor)
        x6 = torch.rand(4, 3, 5)
        torch._dynamo.decorators.mark_unbacked(x6, [])
        self.assertFalse(hasattr(x6, "_dynamo_unbacked_indices"))
        compiled_func(x6)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_indices_no_recompile_to_unbacked(self):
        """
        Test that compiling without _dynamo_unbacked_indices and then passing
        a tensor with _dynamo_unbacked_indices DOES trigger recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call without unbacked indices
        x1 = torch.rand(4, 3)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with unbacked indices - should recompile
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, 0)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_no_shape_id_then_shape_id(self):
        """
        Test that compiling without shape_id then calling with shape_id
        triggers recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with mark_unbacked but no shape_id
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same (no shape_id) - no recompilation
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, 0)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call with shape_id="batch" - should recompile
        # (compiled without shape_id, now calling with shape_id)
        x3 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x3, 0, shape_id="batch")
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_mark_unbacked_empty_list_is_noop(self):
        """
        Test that mark_unbacked(x, []) is a no-op:
        - On a fresh tensor, no attribute is set.
        - After mark_unbacked(x, 0), calling mark_unbacked(x, []) does NOT clear dim 0.
        """
        # Empty list on fresh tensor is a no-op
        x0 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x0, [])
        self.assertFalse(hasattr(x0, "_dynamo_unbacked_indices"))

        # Empty list after marking a dim does not clear it
        x = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        self.assertEqual(x._dynamo_unbacked_indices, {0})
        torch._dynamo.decorators.mark_unbacked(x, [])
        self.assertEqual(x._dynamo_unbacked_indices, {0})

    @skipIfTorchDynamo("mark_dynamic is not traceable")
    def test_mark_dynamic_empty_list_is_noop(self):
        """
        Test that mark_dynamic(x, []) is a no-op:
        - On a fresh tensor, no attribute is set.
        - After mark_dynamic(x, 0), calling mark_dynamic(x, []) does NOT clear dim 0.
        """
        # Empty list on fresh tensor is a no-op
        x0 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_dynamic(x0, [])
        self.assertFalse(hasattr(x0, "_dynamo_dynamic_indices"))

        # Empty list after marking a dim does not clear it
        x = torch.rand(4, 3)
        torch._dynamo.decorators.mark_dynamic(x, 0)
        self.assertIn(0, x._dynamo_dynamic_indices)
        torch._dynamo.decorators.mark_dynamic(x, [])
        self.assertIn(0, x._dynamo_dynamic_indices)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_mark_unbacked_to_mark_static_recompilation(self):
        """
        Test that compiling with mark_unbacked and then calling with mark_static
        triggers recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with mark_unbacked
        x1 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x1, 0)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with mark_static - should recompile
        x2 = torch.rand(4, 3)
        torch._dynamo.mark_static(x2, 0)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_static is not traceable")
    def test_mark_static_to_mark_unbacked_recompilation(self):
        """
        Test that compiling with mark_static and then calling with mark_unbacked
        triggers recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with mark_static
        x1 = torch.rand(4, 3)
        torch._dynamo.mark_static(x1, 0)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with mark_unbacked - should recompile
        x2 = torch.rand(4, 3)
        torch._dynamo.decorators.mark_unbacked(x2, 0)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_dynamic is not traceable")
    def test_mark_dynamic_to_mark_static_recompilation(self):
        """
        Test that compiling with mark_dynamic and then calling with mark_static
        triggers recompilation.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with mark_dynamic
        x1 = torch.rand(4, 3)
        torch._dynamo.mark_dynamic(x1, 0)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with mark_static - should recompile
        x2 = torch.rand(4, 3)
        torch._dynamo.mark_static(x2, 0)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTorchDynamo("mark_dynamic is not traceable")
    def test_dynamic_indices_exact_match_recompilation(self):
        """
        Test that dynamic indices use subset match semantics.
        - Compile with mark_dynamic(x, [0, 1]) then call with mark_dynamic(x, [0]) → no recompile (subset)
        - Compile with mark_dynamic(x, [0, 1]) then call with mark_dynamic(x, [2]) → recompile (not subset)
        - Plain tensor (no attribute) = unspecified = don't care → no recompile
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with mark_dynamic on dims 0 and 1
        x1 = torch.rand(4, 3)
        torch._dynamo.mark_dynamic(x1, 0)
        torch._dynamo.mark_dynamic(x1, 1)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same dynamic indices - should NOT recompile (exact match)
        x2 = torch.rand(4, 3)
        torch._dynamo.mark_dynamic(x2, 0)
        torch._dynamo.mark_dynamic(x2, 1)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call with only dim 0 dynamic - should NOT recompile (subset of {0, 1})
        x3 = torch.rand(4, 3)
        torch._dynamo.mark_dynamic(x3, 0)
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 1)

        # Fourth call with plain tensor (no attribute) - should NOT recompile
        # (unspecified = don't care, reuse existing frame)
        x4 = torch.rand(4, 3)
        self.assertFalse(hasattr(x4, "_dynamo_dynamic_indices"))
        compiled_func(x4)
        self.assertEqual(counter.frame_count, 1)

        # Fifth call with empty list [] - should NOT recompile
        # (empty list is a no-op, no attribute set, same as plain tensor)
        x5 = torch.rand(4, 3)
        torch._dynamo.mark_dynamic(x5, [])
        self.assertFalse(hasattr(x5, "_dynamo_dynamic_indices"))
        compiled_func(x5)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTorchDynamo("maybe_mark_dynamic is not traceable")
    def test_weak_dynamic_indices_exact_match_recompilation(self):
        """
        Test that weak dynamic indices (from maybe_mark_dynamic) use subset match semantics.
        - Compile with maybe_mark_dynamic(x, [0, 1]) then call with maybe_mark_dynamic(x, [0]) → no recompile (subset)
        - Plain tensor (no attribute) = unspecified = don't care → no recompile
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with maybe_mark_dynamic on dims 0 and 1
        x1 = torch.rand(4, 3)
        torch._dynamo.maybe_mark_dynamic(x1, 0)
        torch._dynamo.maybe_mark_dynamic(x1, 1)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same weak dynamic indices - should NOT recompile (exact match)
        x2 = torch.rand(4, 3)
        torch._dynamo.maybe_mark_dynamic(x2, 0)
        torch._dynamo.maybe_mark_dynamic(x2, 1)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call with only dim 0 weak dynamic - should NOT recompile (subset of {0, 1})
        x3 = torch.rand(4, 3)
        torch._dynamo.maybe_mark_dynamic(x3, 0)
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 1)

        # Fourth call with plain tensor (no attribute) - should NOT recompile
        # (unspecified = don't care, reuse existing frame)
        x4 = torch.rand(4, 3)
        self.assertFalse(hasattr(x4, "_dynamo_weak_dynamic_indices"))
        compiled_func(x4)
        self.assertEqual(counter.frame_count, 1)

        # Fifth call with empty list [] - should NOT recompile
        # (empty list is a no-op, no attribute set, same as plain tensor)
        x5 = torch.rand(4, 3)
        torch._dynamo.maybe_mark_dynamic(x5, [])
        self.assertFalse(hasattr(x5, "_dynamo_weak_dynamic_indices"))
        compiled_func(x5)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTorchDynamo("mark_static is not traceable")
    def test_static_indices_exact_match_recompilation(self):
        """
        Test that static indices use subset match semantics.
        - Compile with mark_static(x, [0, 1]) then call with mark_static(x, [0]) → no recompile (subset)
        - If you want dim 1 NOT static, explicitly mark it dynamic.
        """
        counter = CompileCounter()

        def func(x):
            return x + 1

        compiled_func = torch.compile(func, backend=counter)

        # First call with mark_static on dims 0 and 1
        x1 = torch.rand(4, 3)
        torch._dynamo.mark_static(x1, 0)
        torch._dynamo.mark_static(x1, 1)
        compiled_func(x1)
        self.assertEqual(counter.frame_count, 1)

        # Second call with same static indices - should NOT recompile (exact match)
        x2 = torch.rand(4, 3)
        torch._dynamo.mark_static(x2, 0)
        torch._dynamo.mark_static(x2, 1)
        compiled_func(x2)
        self.assertEqual(counter.frame_count, 1)

        # Third call with only dim 0 static - should NOT recompile (subset of {0, 1})
        x3 = torch.rand(4, 3)
        torch._dynamo.mark_static(x3, 0)
        compiled_func(x3)
        self.assertEqual(counter.frame_count, 1)

        # Fourth call with plain tensor (no attribute) - should NOT recompile
        # (unspecified = don't care, reuse existing frame)
        x4 = torch.rand(4, 3)
        self.assertFalse(hasattr(x4, "_dynamo_static_indices"))
        compiled_func(x4)
        self.assertEqual(counter.frame_count, 1)

        # Fifth call with empty list [] - should NOT recompile
        # (empty list is a no-op, no attribute set, same as plain tensor)
        x5 = torch.rand(4, 3)
        torch._dynamo.mark_static(x5, [])
        self.assertFalse(hasattr(x5, "_dynamo_static_indices"))
        compiled_func(x5)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_unbacked_exec_fft_reshape_no_dde(self):
        """
        Test that view/reshape operations from with in meta python function
        on tensors with unbacked dimensions do not raise GuardOnDataDependentSymNode
        errors. This tests the unbacked handling in the view decomposition via
        _exec_fft.
        """

        def func(x):
            # FFT triggers _exec_fft which calls reshape with unbacked batch dims
            return torch.fft.fft(x)

        x = torch.rand(4, 8, dtype=torch.complex64)
        torch._dynamo.decorators.mark_unbacked(x, 0)

        torch._dynamo.reset()
        # This should not raise GuardOnDataDependentSymNode
        compiled_func = torch.compile(func, fullgraph=True, backend="eager")
        result = compiled_func(x)
        expected = torch.fft.fft(x)
        self.assertTrue(torch.allclose(result, expected))

    @torch._dynamo.config.patch("capture_scalar_outputs", True)
    def test_inductor_issue_164428(self):
        torch.manual_seed(6804)

        def fuzzed_program(arg_0, arg_1, arg_2, sentinel):
            var_node_4 = arg_0
            var_node_5 = torch.full((7, 1, 32), -1.195053522845565, dtype=torch.float64)
            var_node_3 = torch.div(var_node_4, var_node_5)
            var_node_2 = torch.flatten(var_node_3)
            var_node_8 = torch.full((2,), -0.8316502130341195, dtype=torch.float64)
            var_node_9 = arg_1
            var_node_7 = torch.matmul(
                var_node_8.to(torch.float64), var_node_9.to(torch.float64)
            )
            var_node_10 = arg_2
            var_node_6 = torch.sub(var_node_7, var_node_10)
            var_node_1 = torch.sub(var_node_2, var_node_6)
            var_node_0 = var_node_1.contiguous().view([16, 14])
            result = var_node_0 * sentinel
            if result.is_complex():
                result = result.real
            return result

        sentinel = torch.tensor(1.0, requires_grad=True)

        arg_0 = torch.as_strided(
            torch.randn(7).to(torch.float64), (7, 1, 32), (1, 1, 0)
        )
        arg_1 = torch.as_strided(torch.randn(448).to(torch.float64), (2, 224), (224, 1))
        arg_2 = torch.as_strided(torch.randn(224).to(torch.float64), (224,), (1,))

        args = (arg_0, arg_1, arg_2) + (sentinel,)
        result_original = fuzzed_program(*args)
        compiled_program = torch.compile(fuzzed_program, fullgraph=True, dynamic=True)
        result_compiled = compiled_program(*args)
        self.assertTrue(torch.allclose(result_compiled, result_original))

    def test_inductor_view_issue_172693(self):
        class MinimalBugModule(torch.nn.Module):
            def __init__(self, num_heads: int = 8):
                super().__init__()
                self.num_heads = num_heads

            def forward(self, key):
                reshaped_key = key.reshape(key.shape[0], self.num_heads, -1)
                torch._dynamo.graph_break()
                return reshaped_key + 1

        num_heads = 8

        bug_module = MinimalBugModule(num_heads=num_heads)

        key = torch.empty_strided((2, 16, 9), (288, 9, 1)).normal_()

        with torch.inference_mode():
            eager_result = bug_module(key)
            bug_module.compile(dynamic=True)
            compiled_result = bug_module(key)

        self.assertEqual(compiled_result, eager_result)

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_view_as_complex_unbacked_no_dde(self):
        """
        Test that view_as_complex does not raise GuardOnDataDependentSymNode
        when operating on tensors with unbacked dimensions.
        """

        def func(x):
            return torch.view_as_complex(x)

        # Create a tensor with shape [..., 2] where batch dim is unbacked
        x = torch.rand(4, 8, 2)
        torch._dynamo.decorators.mark_unbacked(x, 0)

        torch._dynamo.reset()
        # This should not raise GuardOnDataDependentSymNode
        compiled_func = torch.compile(func, fullgraph=True, backend="eager")
        result = compiled_func(x)
        expected = torch.view_as_complex(x)
        self.assertTrue(
            torch.allclose(torch.view_as_real(result), torch.view_as_real(expected))
        )

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_view_as_real_backward_unbacked_no_dde(self):
        """
        Test that view_as_real backward (which calls view_as_complex) does not
        raise GuardOnDataDependentSymNode when operating on tensors with
        unbacked dimensions.
        """

        def func(x):
            y = torch.view_as_real(x)
            return y.sum()

        x = torch.rand(4, 8, dtype=torch.complex64, requires_grad=True)
        torch._dynamo.decorators.mark_unbacked(x, 0)

        torch._dynamo.reset()
        # This should not raise GuardOnDataDependentSymNode during backward
        compiled_func = torch.compile(func, fullgraph=True, backend="eager")
        result = compiled_func(x)
        result.backward()

    @skipIfTorchDynamo("mark_unbacked is not traceable")
    def test_mark_unbacked_view_input(self):
        @torch.compile()
        def fn(x):
            return x * 100 + 1

        x = torch.rand(10, 10)
        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(x, 1)
        y = x[0:1, 0:1]  # y is a view, y._base is x
        result = fn(y)
        self.assertEqual(result.shape, (1, 1))


class TestUnbackedOpsDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_narrow_with_tensor_start(self, device):
        @torch.compile(backend="inductor", fullgraph=True)
        def f(x, start, end):
            return torch.narrow(x, 0, start, end)

        x = torch.tensor([False], device=device)
        start = torch.tensor(0)
        res = f(x, start, 0)
        self.assertEqual(res.shape, torch.Size([0]))


instantiate_device_type_tests(TestUnbackedOpsDevice, globals(), allow_xpu=True)


instantiate_parametrized_tests(TestUnbacked)


class TestMaybeFastEvalComparison(TestCase):
    """Tests for _maybe_fast_eval_comparison fast path optimization."""

    hw_classification = HardwareClassification.GENERIC

    def test_sum_of_nonneg_ge_zero(self):
        """Test that sum of non-negative symbols >= 0 returns True."""
        shape_env = ShapeEnv()
        # Create unbacked symbols and constrain them to be positive
        u0 = shape_env.create_unbacked_symint()
        u1 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)
        torch._check(u1 >= 0)

        # u0 + u1 >= 0 should be True (both have range [0, inf])
        expr = sympy.GreaterThan(u0.node.expr + u1.node.expr, 0)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertEqual(result, sympy.true)

    def test_single_nonneg_symbol_ge_zero(self):
        """Test that a single non-negative symbol >= 0 returns True."""
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)

        # u0 >= 0 should be True (u0 has range [0, inf])
        expr = sympy.GreaterThan(u0.node.expr, 0)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertEqual(result, sympy.true)

    def test_zero_le_sum_of_nonneg(self):
        """Test that 0 <= sum of non-negative symbols returns True."""
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        u1 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)
        torch._check(u1 >= 0)

        # 0 <= u0 + u1 should be True
        expr = sympy.Le(0, u0.node.expr + u1.node.expr)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertEqual(result, sympy.true)

    def test_nonneg_constant_in_sum(self):
        """Test that sum with non-negative constant >= 0 returns True."""
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)

        # u0 + 5 >= 0 should be True
        expr = sympy.GreaterThan(u0.node.expr + 5, 0)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertEqual(result, sympy.true)

    def test_negative_constant_returns_none(self):
        """Test that sum with negative constant returns None (undecidable)."""
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)

        # u0 - 5 >= 0 is undecidable (u0 could be 0, making it -5)
        expr = sympy.GreaterThan(u0.node.expr - 5, 0)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertIsNone(result)

    def test_sympy_interp_min_max_are_symbol_safe(self):
        from torch._dynamo.source import LocalSource
        from torch.fx.experimental.symbolic_shapes import ShapeGuardPythonPrinter
        from torch.utils._sympy.functions import Max, Min

        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        sym = u0.node.expr
        source = LocalSource("u0")
        printer = ShapeGuardPythonPrinter(
            {sym: [source]}, lambda source: source.name, {sym: [source]}
        )

        # Printer emits torch.sym_max / torch.sym_min so the printed string is
        # symbol-safe to eval on unbacked SymInts.
        max_expr = printer.doprint(sympy.Max(1, sym))
        min_expr = printer.doprint(sympy.Min(1, sym))
        self.assertEqual(max_expr, "torch.sym_max(1, L['u0'])")
        self.assertEqual(min_expr, "torch.sym_min(1, L['u0'])")

        locals_ = {"L": {"u0": u0}}
        max_result = eval(max_expr, SYMPY_INTERP, locals_).node.expr  # noqa: P204
        min_result = eval(min_expr, SYMPY_INTERP, locals_).node.expr  # noqa: P204
        self.assertEqual(max_result, Max(1, sym))
        self.assertEqual(min_result, Min(1, sym))

        # Three-arg form right-folds into nested binary calls.
        u1 = shape_env.create_unbacked_symint()
        sym1 = u1.node.expr
        printer3 = ShapeGuardPythonPrinter(
            {sym: [source], sym1: [LocalSource("u1")]},
            lambda s: s.name,
            {sym: [source], sym1: [LocalSource("u1")]},
        )
        max3 = printer3.doprint(sympy.Max(1, sym, sym1))
        self.assertIn("torch.sym_max", max3)
        locals3 = {"L": {"u0": u0, "u1": u1}}
        max3_result = eval(max3, SYMPY_INTERP, locals3).node.expr  # noqa: P204
        self.assertEqual(max3_result, Max(1, sym, sym1))

    def test_non_zero_rhs_returns_none(self):
        """Test that comparison with non-zero RHS returns None."""
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)

        # u0 >= 5 is not handled by this fast path
        expr = sympy.GreaterThan(u0.node.expr, 5)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertIsNone(result)

    def test_unhandled_expr_type_returns_none(self):
        """Test that unhandled expression types return None."""
        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)

        # Eq is not handled by the current fast path
        expr = sympy.Eq(u0.node.expr, 0)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertIsNone(result)

    def test_unbacked_symbol_with_default_range_returns_none(self):
        """Test that unbacked symbols with default range [-inf, inf] return None."""
        shape_env = ShapeEnv()
        # Default unbacked symint has range [-int_oo, int_oo]
        u0 = shape_env.create_unbacked_symint()

        # u0 >= 0 is undecidable since u0 could be negative
        expr = sympy.GreaterThan(u0.node.expr, 0)
        result = shape_env._maybe_fast_eval_comparison(expr)
        self.assertIsNone(result)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_unbacked_slice_assignment_same_bounds(self):
        # Repro from sequential_experts_gemm (MoE pattern in HuggingFace Aria).
        # output[start:end] = out should not fail with a data-dependent guard
        # because `out` was produced from token_states[start:end], so both
        # slices share the same (start, end) and thus the same size.
        def sequential_experts_gemm(token_states, expert_weights, tokens_per_expert):
            num_tokens = token_states.shape[0]
            out_features = expert_weights.shape[-1]
            output = torch.zeros(
                num_tokens,
                out_features,
                dtype=token_states.dtype,
                device=token_states.device,
            )

            cumsum_num_tokens = torch.cumsum(tokens_per_expert, dim=0)
            zero_tensor = torch.zeros(
                1, dtype=torch.long, device=cumsum_num_tokens.device
            )
            cumsum_num_tokens = torch.cat((zero_tensor, cumsum_num_tokens))

            for expert_num in range(expert_weights.shape[0]):
                start = cumsum_num_tokens[expert_num]
                end = cumsum_num_tokens[expert_num + 1]
                tokens = token_states[start:end]
                out = torch.matmul(tokens, expert_weights[expert_num])
                output[start:end] = out
            return output

        num_tokens = 10
        in_features = 16
        out_features = 32
        num_experts = 3

        token_states = torch.randn(num_tokens, in_features)
        expert_weights = torch.randn(num_experts, in_features, out_features)
        tokens_per_expert = torch.tensor([3, 2, 5])

        eager_result = sequential_experts_gemm(
            token_states, expert_weights, tokens_per_expert
        )

        compiled_fn = torch.compile(
            sequential_experts_gemm, fullgraph=True, backend="eager"
        )
        compiled_result = compiled_fn(token_states, expert_weights, tokens_per_expert)

        self.assertEqual(eager_result, compiled_result)


class ShapeEnvRangeCacheInvalidationTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_range_constraint_updates_floor_div_result(self):
        shape_env = ShapeEnv()
        s = create_symint(shape_env, 4, duck=False)
        sym = s.node.expr
        expr = FloorDiv(Min(sym, 5), 2)
        expected = CleanDiv(Min(sym, 5), 2)
        # The first call installs the exact-division guard; the second warms
        # the helper's cache with those guards already in place.
        self.assertEqual(shape_env._simplify_floor_div(expr), expected)
        self.assertEqual(shape_env._simplify_floor_div(expr), expected)
        shape_env.constrain_symbol_range(sym, compiler_min=2, compiler_max=4)
        # Previously, the helper's cache retained the old range-dependent
        # result even after this range constraint.
        self.assertEqual(shape_env._simplify_floor_div(expr), FloorDiv(sym, 2))

    def test_range_constraint_updates_cached_results(self):
        shape_env = ShapeEnv()
        s = create_symint(shape_env, 5, duck=False)
        sym = s.node.expr
        expr = Min(sym, 5)
        probe = sympy.Le(sym, 5, evaluate=False)
        self.assertEqual(shape_env.simplify(expr), expr)
        self.assertIsNone(shape_env._maybe_evaluate_static(probe))
        shape_env.constrain_symbol_range(sym, compiler_min=2, compiler_max=5)
        # Before range-version invalidation, these same calls returned stale
        # Min(5, sym) and None even after the range was narrowed.
        with self.subTest("simplified result"):
            self.assertEqual(shape_env.simplify(expr), sym)
        with self.subTest("static result"):
            self.assertEqual(shape_env._maybe_evaluate_static(probe), sympy.true)

    def test_refine_ranges_invalidates_simplify_cache(self):
        shape_env = ShapeEnv()
        s = create_symint(shape_env, 5, duck=False)
        sym = s.node.expr
        self.assertEqual(shape_env.simplify(Min(sym, 5)), Min(5, sym))
        counts = (
            len(shape_env.replacements),
            len(shape_env.divisible),
            len(shape_env.axioms),
        )
        shape_env._refine_ranges(sympy.Le(sym, 5))
        self.assertEqual(shape_env.var_to_range[sym], ValueRanges(2, 5))
        self.assertEqual(
            (
                len(shape_env.replacements),
                len(shape_env.divisible),
                len(shape_env.axioms),
            ),
            counts,
        )
        self.assertEqual(shape_env.simplify(Min(sym, 5)), sym)

    def test_update_var_to_range_change_invalidates_static_cache(self):
        shape_env = ShapeEnv()
        s = create_symint(shape_env, 10, duck=False)
        sym = s.node.expr
        probe = sympy.Le(sym, 10, evaluate=False)
        self.assertIsNone(shape_env._maybe_evaluate_static(probe))
        v0 = shape_env._version_counter
        shape_env._update_var_to_range(sym, ValueRanges(2, 10))
        with self.subTest("version"):
            self.assertGreater(shape_env._version_counter, v0)
        with self.subTest("static evaluation"):
            self.assertEqual(shape_env._maybe_evaluate_static(probe), sympy.true)

    def test_update_var_to_range_noop_preserves_version(self):
        shape_env = ShapeEnv()
        s = create_symint(shape_env, 10, duck=False)
        sym = s.node.expr
        probe = sympy.Le(sym, 10, evaluate=False)
        self.assertIsNone(shape_env._maybe_evaluate_static(probe))
        v0 = shape_env._version_counter
        hits = shape_env._maybe_evaluate_static.cache_info().hits
        shape_env._update_var_to_range(sym, ValueRanges(2, int_oo))
        self.assertEqual(shape_env._version_counter, v0)
        self.assertIsNone(shape_env._maybe_evaluate_static(probe))
        self.assertEqual(shape_env._maybe_evaluate_static.cache_info().hits, hits + 1)


class ShapeEnvReplacementCacheTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _chain_rejected_by_range(self, shape_env):
        # a -> b + 1 and b -> c + d. _find(a) can't store c + d + 1 as a's
        # replacement while c + d + 1 isn't known to fit a's range [0, 100].
        a, b, c, d = (shape_env.create_unbacked_symint().node.expr for _ in range(4))
        shape_env._set_replacement(b, c + d, "test")
        shape_env._update_var_to_range(a, ValueRanges(0, 100))
        shape_env._set_replacement(a, b + 1, "test")
        return a, b, c, d

    @parametrize("method", ["replace", "_find"])
    def test_range_change_refreshes_partial_compression(self, method):
        shape_env = ShapeEnv()
        a, b, c, d = self._chain_rejected_by_range(shape_env)
        fn = getattr(shape_env, method)
        self.assertEqual(fn(a), b + 1)
        shape_env._update_var_to_range(c, ValueRanges(0, 50))
        shape_env._update_var_to_range(d, ValueRanges(0, 49))
        # c + d + 1 now fits a's range, so a resolves fully. Guards the narrower
        # cache key: a range change must still clear it.
        self.assertEqual(fn(a), c + d + 1)

    def test_range_change_refreshes_sym_node_expr(self):
        shape_env = ShapeEnv()
        a, b, c, d = self._chain_rejected_by_range(shape_env)
        node = SymNode(a, shape_env, int, None)
        self.assertEqual(node.expr, b + 1)
        shape_env._update_var_to_range(c, ValueRanges(0, 50))
        shape_env._update_var_to_range(d, ValueRanges(0, 49))
        # Previously, SymNode kept the expr computed before the range change.
        self.assertEqual(node.expr, c + d + 1)

    def test_range_change_refreshes_mod(self):
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint()
        b = shape_env.create_unbacked_symint()
        self.assertIsInstance((a % b).node.expr, PythonMod)
        shape_env.constrain_symbol_range(a.node.expr, 0, 10)
        shape_env.constrain_symbol_range(b.node.expr, 1, 10)
        # Both operands are now known nonnegative, so mod lowers to Mod.
        # Previously, the symbolic op memo returned the PythonMod.
        self.assertIsInstance((a % b).node.expr, Mod)

    def test_mod_not_memoized(self):
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint()
        b = shape_env.create_unbacked_symint()
        _ = a % b
        _ = a % b
        self.assertFalse(any(k[0] == "mod" for k in shape_env._symop_cache))

    def test_range_change_refreshes_symop_memo(self):
        shape_env = ShapeEnv()
        a, b, c, d = self._chain_rejected_by_range(shape_env)
        node = SymNode(a, shape_env, int, None)
        one = SymNode(sympy.Integer(1), shape_env, int, 1)
        self.assertEqual(node.add(one)._expr, b + 2)
        shape_env._update_var_to_range(c, ValueRanges(0, 50))
        shape_env._update_var_to_range(d, ValueRanges(0, 49))
        # Previously, the memo was keyed on the unresolved a and returned b + 2.
        self.assertEqual(node.add(one)._expr, c + d + 2)

    def test_optimized_summation_flag_after_replacement(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 3, duck=False)
        s1 = create_symint(shape_env, 3, duck=False)
        s2 = create_symint(shape_env, 5, duck=False)
        p = s0 + s1
        self.assertTrue(p.node._optimized_summation)
        shape_env._set_replacement(s0.node.expr, s1.node.expr, "test")
        self.assertEqual(p.node.expr, 2 * s1.node.expr)
        # Previously, the stale flag spliced s2 into Mul(2, s1)'s args, giving
        # s1 + s2 + 2.
        self.assertEqual((p + s2).node.expr, 2 * s1.node.expr + s2.node.expr)

    def _count_symop_hits(self, shape_env):
        class CountingDict(dict):
            hits = 0

            def get(self, key, default=None):
                val = super().get(key, default)
                if val is not None:
                    self.hits += 1
                return val

        shape_env._symop_cache = CountingDict()
        return shape_env._symop_cache

    def test_symop_memo_hits_on_repeat(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 3, duck=False)
        b = create_symint(shape_env, 5, duck=False)
        memo = self._count_symop_hits(shape_env)
        r1 = a * b
        self.assertEqual(memo.hits, 0)
        r2 = a * b
        self.assertEqual(memo.hits, 1)
        self.assertEqual(r1.node.expr, r2.node.expr)

    def test_symop_memo_shared_by_equal_resolved_operands(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 3, duck=False)
        s1 = create_symint(shape_env, 3, duck=False)
        s2 = create_symint(shape_env, 5, duck=False)
        p = s0 + s1
        shape_env._set_replacement(s0.node.expr, s1.node.expr, "test")
        q = s1 * 2
        memo = self._count_symop_hits(shape_env)
        expected = 2 * s1.node.expr + s2.node.expr
        self.assertEqual((p + s2).node.expr, expected)
        hits = memo.hits
        # q has a different _expr but resolves to the same 2*s1, so it shares
        # p + s2's entry.
        self.assertEqual((q + s2).node.expr, expected)
        self.assertEqual(memo.hits, hits + 1)

    def test_optimized_summation_flag_survives_unrelated_replacement(self):
        shape_env = ShapeEnv()
        s0 = create_symint(shape_env, 3, duck=False)
        s1 = create_symint(shape_env, 4, duck=False)
        s2 = create_symint(shape_env, 5, duck=False)
        s3 = create_symint(shape_env, 5, duck=False)
        s4 = create_symint(shape_env, 6, duck=False)
        # Three terms: _optimized_add only re-derives the flag for two-term sums,
        # so this relies on the flag passed in.
        t = s0 + s1 + s4
        self.assertTrue(t.node._optimized_summation)
        shape_env._set_replacement(s3.node.expr, s2.node.expr, "test")
        r = t + s2
        self.assertTrue(r.node._optimized_summation)
        self.assertEqual(
            r.node.expr,
            s0.node.expr + s1.node.expr + s2.node.expr + s4.node.expr,
        )

    def test_replacement_change_clears_symop_memo(self):
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint()
        b = shape_env.create_unbacked_symint()
        _ = a + 1
        self.assertIn(("add", a.node.expr, sympy.Integer(1)), shape_env._symop_cache)
        shape_env._set_replacement(b.node.expr, a.node.expr + 1, "test")
        _ = a + 2
        # Read the dict directly: only the entry from after the change remains.
        self.assertEqual(
            list(shape_env._symop_cache), [("add", a.node.expr, sympy.Integer(2))]
        )

    @parametrize("method", ["replace", "_find"])
    def test_runtime_assert_preserves_cache_hit(self, method):
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint()
        b = shape_env.create_unbacked_symint()
        query = shape_env.create_unbacked_symint().node.expr
        fn = getattr(shape_env, method)
        self.assertEqual(fn(query), query)
        ranges = shape_env.var_to_range.copy()
        version = shape_env._version_counter
        replacements_version = shape_env._replacements_version_counter
        torch._check(a <= b)
        self.assertEqual(shape_env.num_deferred_runtime_asserts, 1)
        self.assertTrue(shape_env.axioms)
        self.assertEqual(shape_env.var_to_range, ranges)
        self.assertGreater(shape_env._version_counter, version)
        self.assertEqual(shape_env._replacements_version_counter, replacements_version)
        hits = fn.cache_info().hits
        # Previously, learning this unrelated assertion discarded the result.
        self.assertEqual(fn(query), query)
        self.assertEqual(fn.cache_info().hits, hits + 1)

    @parametrize("method", ["replace", "_find"])
    def test_replacement_change_updates_result(self, method):
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint().node.expr
        b = shape_env.create_unbacked_symint().node.expr
        fn = getattr(shape_env, method)
        self.assertEqual(fn(a), a)
        version = shape_env._replacements_version_counter
        shape_env._set_replacement(a, b + 1, "test")
        self.assertGreater(shape_env._replacements_version_counter, version)
        self.assertEqual(fn(a), b + 1)
        hits = fn.cache_info().hits
        self.assertEqual(fn(a), b + 1)
        self.assertEqual(fn.cache_info().hits, hits + 1)

    @parametrize("method", ["replace", "_find"])
    def test_transitive_replacement_and_noop(self, method):
        # replace/_find are cached until replacements or ranges change.
        # Check that a change down a chain still refreshes the result, and
        # that re-setting an existing replacement keeps the cache warm.
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint().node.expr
        b = shape_env.create_unbacked_symint().node.expr
        c = shape_env.create_unbacked_symint().node.expr
        shape_env._set_replacement(a, b + 1, "test")
        fn = getattr(shape_env, method)
        self.assertEqual(fn(a), b + 1)
        # a depends on b only through a -> b + 1; changing b must still
        # refresh the cached result for a.
        shape_env._set_replacement(b, c + 2, "test")
        self.assertEqual(fn(a), c + 3)
        self.assertEqual(shape_env.replacements[a], c + 3)
        self.assertEqual(fn(a), c + 3)
        # Setting a replacement that is already stored is a no-op: no counter
        # bump, so the next call is a cache hit.
        version = shape_env._replacements_version_counter
        shape_env._set_replacement(a, c + 3, "test")
        self.assertEqual(shape_env._replacements_version_counter, version)
        hits = fn.cache_info().hits
        self.assertEqual(fn(a), c + 3)
        self.assertEqual(fn.cache_info().hits, hits + 1)


instantiate_parametrized_tests(ShapeEnvReplacementCacheTest)


class ShapeEnvAxiomCacheInvalidationTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_explicit_axioms_free_symbols_computed_once(self):
        shape_env = ShapeEnv()
        a, b, c = (create_symint(shape_env, v, duck=False).node.expr for v in (8, 5, 9))
        axioms = (sympy.Ge(a, b), sympy.Ge(c, b))
        evaluate = functools.partial(shape_env._maybe_evaluate_static, axioms=axioms)
        _axiom_free_symbols.cache_clear()
        self.assertEqual(evaluate(sympy.Ge(a, b)), sympy.true)
        self.assertEqual(evaluate(sympy.Ge(c, b)), sympy.true)
        self.assertIsNone(evaluate(sympy.Ge(a, c)))
        info = _axiom_free_symbols.cache_info()
        self.assertEqual((info.misses, info.hits), (2, 4))

    def test_explicit_axioms_preserve_pending_floor_div_resimplification(self):
        for axioms in ((), (sympy.true,)):
            with self.subTest(axioms=axioms):
                shape_env = ShapeEnv()
                a = create_symint(shape_env, 8, duck=False).node.expr
                b = create_symint(shape_env, 5, duck=False).node.expr
                floor_probe = sympy.Le(FloorDiv(a, 2), b, evaluate=False)
                clean_probe = sympy.Le(CleanDiv(a, 2), b, evaluate=False)
                shape_env.axioms.update(dict(shape_env.get_implications(floor_probe)))
                shape_env._update_version_counter()
                shape_env._add_divisible(Mod(a, 2))
                previous_axioms = shape_env.axioms.copy()
                version = shape_env._version_counter

                self.assertIsNone(
                    shape_env._maybe_evaluate_static(clean_probe, axioms=axioms)
                )
                self.assertTrue(shape_env._resimplify_floor_div_axioms)
                self.assertEqual(shape_env._version_counter, version)
                self.assertEqual(shape_env.axioms, previous_axioms)
                self.assertEqual(
                    shape_env._maybe_evaluate_static(clean_probe), sympy.true
                )
                self.assertFalse(shape_env._resimplify_floor_div_axioms)
                self.assertGreater(shape_env._version_counter, version)
                self.assertIn(canonicalize_bool_expr(clean_probe), shape_env.axioms)

    @torch._dynamo.disable(reason="directly mutates the test's ShapeEnv")
    def _check_adds_only_axioms(self, shape_env, condition):
        state = (
            shape_env.var_to_range.copy(),
            len(shape_env.replacements),
            len(shape_env.divisible),
            shape_env.num_deferred_runtime_asserts,
        )
        n_axioms = len(shape_env.axioms)
        torch._check(condition)
        with self.subTest("axiom-only guard"):
            self.assertEqual(
                (
                    shape_env.var_to_range,
                    len(shape_env.replacements),
                    len(shape_env.divisible),
                    shape_env.num_deferred_runtime_asserts,
                ),
                state,
            )
            self.assertGreater(len(shape_env.axioms), n_axioms)

    def test_guard_updates_static_result(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 5, duck=False)
        b = create_symint(shape_env, 10, duck=False)
        probe = sympy.Le(a.node.expr, b.node.expr, evaluate=False)
        self.assertIsNone(shape_env._maybe_evaluate_static(probe))
        self._check_adds_only_axioms(shape_env, a <= b)
        # Previously, the same call retained None after the guard proved it.
        with self.subTest("static result"):
            self.assertEqual(shape_env._maybe_evaluate_static(probe), sympy.true)

    def test_guard_updates_get_axioms_result(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 5, duck=False)
        b = create_symint(shape_env, 10, duck=False)
        self.assertEqual(shape_env.get_axioms(), ())
        self._check_adds_only_axioms(shape_env, a <= b)
        # Previously, the cached tuple omitted the newly recorded guard.
        with self.subTest("axioms result"):
            self.assertIn(shape_env.guards[-1].expr, shape_env.get_axioms())

    def test_guard_updates_max_result(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 5, duck=False)
        b = create_symint(shape_env, 10, duck=False)
        difference = b.node.expr - a.node.expr
        expr = Max(0, difference)
        self.assertEqual(shape_env.simplify(expr), expr)
        self._check_adds_only_axioms(shape_env, a <= b)
        # Previously, the same call retained Max after its bound was proved.
        with self.subTest("simplified result"):
            self.assertEqual(shape_env.simplify(expr), difference)

    @skipIfTorchDynamo("directly exercises ShapeEnv caches")
    def test_guard_updates_floor_div_result(self):
        shape_env = ShapeEnv()
        a = create_symint(shape_env, 4, duck=False)
        b = create_symint(shape_env, 10, duck=False)
        difference = b.node.expr - a.node.expr
        expr = FloorDiv(Max(0, difference), 2)
        expected = CleanDiv(Max(0, difference), 2)
        # The first call installs the exact division guard; the second warms
        # the helper's cache with that guard in place.
        self.assertEqual(shape_env._simplify_floor_div(expr), expected)
        self.assertEqual(shape_env._simplify_floor_div(expr), expected)
        hits = shape_env._simplify_floor_div.cache_info().hits
        self.assertEqual(shape_env._simplify_floor_div(expr), expected)
        self.assertEqual(shape_env._simplify_floor_div.cache_info().hits, hits + 1)
        self._check_adds_only_axioms(shape_env, a <= b)
        # Previously, the helper's cache retained the old Max-dependent result.
        with self.subTest("floor division result"):
            self.assertEqual(
                shape_env._simplify_floor_div(expr), FloorDiv(difference, 2)
            )


class ShapeEnvFallbackCacheTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_range_update_refines_fallback_result(self):
        shape_env = ShapeEnv()
        s = shape_env.create_unbacked_symint().node.expr
        query = sympy.Gt(s, 0)
        # s is unknown, so this returns the fallback rather than a proved False.
        self.assertFalse(shape_env.evaluate_expr(query, fallback_value=False))
        shape_env.constrain_symbol_range(s, 1, 10)
        # Previously, the outer evaluate_expr cache retained the fallback.
        self.assertTrue(shape_env.evaluate_expr(query, fallback_value=False))

    def test_axiom_update_refines_fallback_result(self):
        shape_env = ShapeEnv()
        a = shape_env.create_unbacked_symint()
        b = shape_env.create_unbacked_symint()
        query = sympy.Lt(a.node.expr, b.node.expr)
        self.assertFalse(shape_env.evaluate_expr(query, fallback_value=False))
        ranges = shape_env.var_to_range.copy()
        torch._check(a < b)
        # The answer is learned only through axioms, not ranges.
        self.assertEqual(shape_env.var_to_range, ranges)
        self.assertTrue(shape_env.evaluate_expr(query, fallback_value=False))

    def test_proven_fallback_query_survives_version_change(self):
        shape_env = ShapeEnv()
        s = shape_env.create_unbacked_symint().node.expr
        t = shape_env.create_unbacked_symint().node.expr
        shape_env.constrain_symbol_range(s, 1, 10)
        query = sympy.Gt(s, 0)
        with mock.patch.object(
            shape_env, "_inner_evaluate_expr", wraps=shape_env._inner_evaluate_expr
        ) as inner:
            self.assertTrue(shape_env.evaluate_expr(query, fallback_value=False))
            version = shape_env._version_counter
            shape_env.constrain_symbol_range(t, 2, 5)
            self.assertGreater(shape_env._version_counter, version)
            self.assertTrue(shape_env.evaluate_expr(query, fallback_value=False))
            # A proven answer does not depend on later facts, so it is not recomputed.
            self.assertEqual(inner.call_count, 1)


class TestSingletonIntStaticEval(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_singleton_int_only_expr_can_be_statically_evaluated(self):
        from torch.utils._sympy.singleton_int import SingletonInt

        shape_env = ShapeEnv()
        s = sympy.Symbol("s", integer=True)
        shape_env.backed_var_to_val[s] = SingletonInt(1)

        cases = [
            (sympy.Ne(s, 1, evaluate=False), sympy.true),
            (sympy.Ge(s, 2, evaluate=False), sympy.true),
            (sympy.Le(2, s, evaluate=False), sympy.true),
            (sympy.Gt(2, s, evaluate=False), sympy.false),
            (sympy.Lt(s, 2, evaluate=False), sympy.false),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(shape_env._maybe_evaluate_static(expr), expected)

    def test_singleton_int_coefficient_is_statically_evaluated(self):
        from torch.utils._sympy.singleton_int import SingletonInt

        shape_env = ShapeEnv()
        s = sympy.Symbol("s", integer=True)
        t = sympy.Symbol("t", integer=True)
        shape_env.backed_var_to_val[s] = SingletonInt(1)
        shape_env.backed_var_to_val[t] = SingletonInt(1, coeff=2)

        cases = [
            (sympy.Eq(2 * s, t, evaluate=False), sympy.true),
            (sympy.Ne(2 * s, t, evaluate=False), sympy.false),
            (sympy.Eq(3 * s, t, evaluate=False), sympy.false),
            (sympy.Le(s, t, evaluate=False), sympy.true),
            (sympy.Lt(t, s, evaluate=False), sympy.false),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                self.assertEqual(shape_env._maybe_evaluate_static(expr), expected)

        # Non-multiplicative arithmetic on a SingletonInt is undefined.
        expr = sympy.Eq(s + 1, t, evaluate=False)
        self.assertIsNone(shape_env._maybe_evaluate_singleton_int(expr))
        self.assertIsNone(shape_env._maybe_evaluate_static(expr))

    def test_indeterminate_singleton_int_comparison_is_not_statically_evaluated(self):
        from torch.utils._sympy.singleton_int import SingletonInt

        shape_env = ShapeEnv()
        s = sympy.Symbol("s", integer=True)
        shape_env.backed_var_to_val[s] = SingletonInt(1)

        for expr in (
            sympy.Ge(2, s, evaluate=False),
            sympy.Gt(s, 2, evaluate=False),
        ):
            with self.subTest(expr=expr):
                self.assertIsNone(shape_env._maybe_evaluate_singleton_int(expr))
                self.assertIsNone(shape_env._maybe_evaluate_static(expr))

    def test_mixed_singleton_int_expr_is_not_statically_evaluated(self):
        from torch.utils._sympy.singleton_int import SingletonInt

        shape_env = ShapeEnv()
        s = sympy.Symbol("s", integer=True)
        u = create_symint(shape_env, 4, duck=False).node.expr
        shape_env.backed_var_to_val[s] = SingletonInt(1)

        expr = sympy.Eq(u, s, evaluate=False)
        self.assertIsNone(shape_env._maybe_evaluate_singleton_int(expr))
        self.assertIsNone(shape_env._maybe_evaluate_static(expr))

    def test_unsupported_singleton_int_expr_is_not_statically_evaluated(self):
        from torch.utils._sympy.singleton_int import SingletonInt

        shape_env = ShapeEnv()
        s = sympy.Symbol("s", integer=True)
        shape_env.backed_var_to_val[s] = SingletonInt(1)

        for fn in (sympy.Max, sympy.Min):
            with self.subTest(fn=fn):
                expr = sympy.Eq(fn(2, s), s, evaluate=False)
                self.assertIsNone(shape_env._maybe_evaluate_singleton_int(expr))
                self.assertIsNone(shape_env._maybe_evaluate_static(expr))


class TestTransferSymbolsFromForeignShapeEnv(TestCase):
    """Tests for ShapeEnv.transfer_symbols_from_foreign_shape_env."""

    hw_classification = HardwareClassification.GENERIC

    def _make_source(self, name="t"):
        from torch._dynamo.source import ConstantSource

        return ConstantSource(name)

    @staticmethod
    def _transfer_symint(env, value, source):
        """Test helper that mirrors what builder.py does when wrapping a raw
        foreign unbacked SymInt input: transfer the expression and wrap as a
        SymInt in the local env."""
        new_expr = env._transfer_foreign_expr_as_unbacked(value, source=source)
        return env.create_symintnode(new_expr, hint=None, source=source)

    def _create_backed_symbols(self, shape_env, tensor, source_name="foreign"):
        """Create backed symbolic sizes/strides/offset using _create_symbolic_sizes_strides_storage_offset."""
        src = self._make_source(source_name)
        return shape_env._create_symbolic_sizes_strides_storage_offset(
            tensor.size(),
            tensor.stride(),
            tensor.storage_offset(),
            [True] * tensor.dim(),
            src,
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DUCK] * tensor.dim(),
                dynamic_strides=[DimDynamic.INFER_STRIDE] * tensor.dim(),
            ),
        )

    def test_backed_symbols_transferred_as_duck(self):
        """Backed (guarding-hinted) symbols should become DUCK dims in the new env."""
        foreign_env = ShapeEnv()
        x = torch.randn(4, 8)
        sizes, strides, offset = self._create_backed_symbols(foreign_env, x)
        # Sanity: foreign sizes are symbolic
        self.assertTrue(is_symbolic(sizes[0]))
        self.assertTrue(is_symbolic(sizes[1]))

        local_env = ShapeEnv()
        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                offset,
                source=self._make_source("local"),
            )
        )
        # New symbols should exist in local_env, not foreign_env
        for s in new_sizes:
            self.assertTrue(is_symbolic(s))
            self.assertIs(s.node.shape_env, local_env)
        # Hints should match the original concrete values
        self.assertEqual(guarding_hint_or_throw(new_sizes[0].node), 4)
        self.assertEqual(guarding_hint_or_throw(new_sizes[1].node), 8)

    def test_static_dims_stay_static(self):
        """Non-symbolic (plain int) sizes should remain static ints."""
        local_env = ShapeEnv()

        sizes = (3, 5)
        strides = (5, 1)
        storage_offset = 0

        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                storage_offset,
                source=self._make_source("local"),
            )
        )
        # Static dims should stay as plain ints
        for s in new_sizes:
            self.assertFalse(is_symbolic(s))
        self.assertEqual(new_sizes, (3, 5))

    def test_unbacked_symbols_transferred(self):
        """Unbacked symbols should become UNBACKED dims in the new env."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()
        u1 = foreign_env.create_unbacked_symint()

        # Use plain int strides; unbacked symbols as strides would need
        # valid positive hints, and INFER_STRIDE handles stride creation.
        sizes = (u0, u1)
        strides = (1, 1)
        storage_offset = 0

        local_env = ShapeEnv()
        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                storage_offset,
                source=self._make_source("local"),
            )
        )
        # New symbols should be unbacked in local_env
        for s in new_sizes:
            self.assertTrue(is_symbolic(s))
            self.assertIs(s.node.shape_env, local_env)
            self.assertFalse(local_env.has_guarding_hint(s.node.expr))

    def test_shared_unbacked_symbol_preserved(self):
        """When two dims share the same unbacked symbol (e.g. size=[u0, u0]),
        the transfer preserves that sharing."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()

        sizes = (u0, u0)
        strides = (u0, 1)
        storage_offset = 0

        local_env = ShapeEnv()
        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                storage_offset,
                source=self._make_source("local"),
            )
        )
        # Both dims should map to the same new symbol since they were
        # the same unbacked symbol in the foreign env.
        self.assertTrue(is_symbolic(new_sizes[0]))
        self.assertTrue(is_symbolic(new_sizes[1]))
        self.assertEqual(
            new_sizes[0].node.expr,
            new_sizes[1].node.expr,
            "Shared unbacked symbol should be preserved across dims",
        )
        # Stride[0] should equal the shared size symbol (contiguous relationship)
        self.assertTrue(is_symbolic(new_strides[0]))
        self.assertEqual(
            new_strides[0].node.expr,
            new_sizes[0].node.expr,
            "Stride should preserve relationship with size via substitution",
        )

    def test_foreign_stride_symbol_not_in_sizes(self):
        """If a stride references a foreign unbacked symbol not in any size dim
        (e.g. from as_strided), a fresh unbacked symbol should be created."""
        foreign_env = ShapeEnv()
        u_size = foreign_env.create_unbacked_symint()
        u_stride = foreign_env.create_unbacked_symint()  # independent from sizes

        sizes = (u_size,)
        strides = (u_stride,)  # stride symbol not in sizes
        storage_offset = 0

        local_env = ShapeEnv()
        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                storage_offset,
                source=self._make_source("local"),
            )
        )
        # Size should be unbacked in local_env
        self.assertTrue(is_symbolic(new_sizes[0]))
        self.assertIs(new_sizes[0].node.shape_env, local_env)
        # Stride should also be unbacked in local_env (fresh symbol, not foreign)
        self.assertTrue(is_symbolic(new_strides[0]))
        self.assertIs(new_strides[0].node.shape_env, local_env)
        # Stride should be a different symbol than size
        self.assertNotEqual(new_sizes[0].node.expr, new_strides[0].node.expr)

    def test_derived_unbacked_expression_preserved(self):
        """If a size is a derived expression (e.g., u0 // 2) from a base symbol
        that appears in another dim, it should be expressed in terms of the
        new symbol rather than creating an independent fresh symbol."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()
        # Create a derived expression: u0 // 2
        u0_half = u0 // 2

        sizes = (u0, u0_half)
        strides = (1, 1)
        storage_offset = 0

        local_env = ShapeEnv()
        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                storage_offset,
                source=self._make_source("local"),
            )
        )
        # dim 0 should be a fresh unbacked symbol
        self.assertTrue(is_symbolic(new_sizes[0]))
        new_u0 = new_sizes[0].node.expr
        # dim 1 should be derived from new_u0 (e.g., floor(new_u0/2))
        self.assertTrue(is_symbolic(new_sizes[1]))
        # The derived expression should reference the new base symbol
        self.assertIn(new_u0, new_sizes[1].node.expr.free_symbols)

    def test_unbacked_hint_overrides_transferred(self):
        """Hint overrides on unbacked symbols in the foreign env should be
        transferred to the new env."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()
        # Set a hint override on u0 in the foreign env
        foreign_env.var_to_hint_override[u0.node.expr] = 42

        sizes = (u0,)
        strides = (1,)
        storage_offset = 0

        local_env = ShapeEnv()
        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                storage_offset,
                source=self._make_source("local"),
            )
        )
        # The hint override should be transferred to local_env
        new_sym = new_sizes[0]
        self.assertTrue(is_symbolic(new_sym))
        self.assertIn(new_sym.node.expr, local_env.var_to_hint_override)
        self.assertEqual(local_env.var_to_hint_override[new_sym.node.expr], 42)

    def test_mixed_static_backed_unbacked(self):
        """A mix of static, backed, and unbacked dims should all be handled correctly."""
        foreign_env = ShapeEnv()
        # Create a backed symbol
        x = torch.randn(4)
        backed_sizes, _, _ = self._create_backed_symbols(foreign_env, x)
        backed_sym = backed_sizes[0]  # backed, hint=4

        # Create an unbacked symbol
        unbacked_sym = foreign_env.create_unbacked_symint()
        foreign_env.var_to_hint_override[unbacked_sym.node.expr] = 99

        sizes = (7, backed_sym, unbacked_sym)  # static, backed, unbacked
        strides = (1, 1, 1)
        storage_offset = 0

        local_env = ShapeEnv()
        new_sizes, new_strides, new_offset = (
            local_env.transfer_symbols_from_foreign_shape_env(
                sizes,
                strides,
                storage_offset,
                source=self._make_source("local"),
            )
        )
        # dim 0: static
        self.assertFalse(is_symbolic(new_sizes[0]))
        self.assertEqual(new_sizes[0], 7)

        # dim 1: backed/duck
        self.assertTrue(is_symbolic(new_sizes[1]))
        self.assertIs(new_sizes[1].node.shape_env, local_env)
        self.assertEqual(guarding_hint_or_throw(new_sizes[1].node), 4)

        # dim 2: unbacked with hint override
        self.assertTrue(is_symbolic(new_sizes[2]))
        self.assertIs(new_sizes[2].node.shape_env, local_env)
        self.assertFalse(local_env.has_guarding_hint(new_sizes[2].node.expr))
        self.assertEqual(local_env.var_to_hint_override[new_sizes[2].node.expr], 99)

    def test_raw_unbacked_symint_transfer_shares_tensor_symbol(self):
        """Tensor dims and raw SymInts from one foreign ShapeEnv share transfer."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()
        foreign_env.var_to_hint_override[u0.node.expr] = 32

        local_env = ShapeEnv()
        new_sizes, _, _ = local_env.transfer_symbols_from_foreign_shape_env(
            (u0,),
            (1,),
            0,
            source=self._make_source("tensor"),
        )
        raw_u0 = self._transfer_symint(local_env, u0, source=self._make_source("raw"))
        raw_u0_plus_1 = self._transfer_symint(
            local_env, u0 + 1, source=self._make_source("raw_plus_1")
        )

        tensor_symbol = new_sizes[0].node.expr
        self.assertEqual(raw_u0.node.expr, tensor_symbol)
        self.assertEqual(raw_u0_plus_1.node.expr, tensor_symbol + 1)
        self.assertEqual(local_env.var_to_hint_override[tensor_symbol], 32)

    def test_raw_unbacked_symint_transfer_preserves_multi_symbol_expr(self):
        """Derived raw SymInts are rebuilt from transferred base symbols."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()
        u1 = foreign_env.create_unbacked_symint()
        foreign_env.var_to_hint_override[u0.node.expr] = 32
        foreign_env.var_to_hint_override[u1.node.expr] = 16

        local_env = ShapeEnv()
        new_sizes, _, _ = local_env.transfer_symbols_from_foreign_shape_env(
            (u0, u1, u0 + u1),
            (1, 1, 1),
            0,
            source=self._make_source("tensor"),
        )
        raw_sum = self._transfer_symint(
            local_env, u0 + u1, source=self._make_source("raw_sum")
        )

        new_u0 = new_sizes[0].node.expr
        new_u1 = new_sizes[1].node.expr
        self.assertEqual(new_sizes[2].node.expr, new_u0 + new_u1)
        self.assertEqual(raw_sum.node.expr, new_u0 + new_u1)
        self.assertEqual(local_env.var_to_hint_override[new_u0], 32)
        self.assertEqual(local_env.var_to_hint_override[new_u1], 16)

    def test_raw_unbacked_symint_transfer_falls_back_for_backed_leftover(self):
        """Mixed backed+unbacked foreign expr falls back to fresh local unbacked."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()
        # Create a backed foreign symbol that this env cannot translate.
        s0 = foreign_env.create_symbol(
            8,
            self._make_source("s0"),
            DimDynamic.DYNAMIC,
        )
        s0_symint = foreign_env.create_symintnode(s0, hint=8)
        mixed = u0 + s0_symint

        local_env = ShapeEnv()
        raw = self._transfer_symint(
            local_env, mixed, source=self._make_source("raw_mixed")
        )

        # Result is a fresh local unbacked symbol; no foreign symbols leaked.
        result_expr = raw.node.expr
        self.assertTrue(local_env.is_unbacked_symint(result_expr))
        # All free symbols are owned by local_env.
        for sym in result_expr.free_symbols:
            self.assertTrue(local_env.is_unbacked_symint(sym))

    def test_transfer_is_self_short_circuit(self):
        """When the SymInt already belongs to this ShapeEnv,
        _transfer_foreign_expr_as_unbacked is a no-op (returns the input expr
        unchanged, no new symbol minted)."""
        local_env = ShapeEnv()
        local_u0 = local_env.create_unbacked_symint()

        cache_size_before = len(local_env.foreign_unbacked_symbol_cache)
        result = local_env._transfer_foreign_expr_as_unbacked(
            local_u0, source=self._make_source("local")
        )
        self.assertEqual(result, local_u0.node.expr)
        # Nothing should have been added to the cache.
        self.assertEqual(
            len(local_env.foreign_unbacked_symbol_cache), cache_size_before
        )

    def test_transfer_constrains_size_on_cache_hit(self):
        """When is_size=True and the expression resolves to a single Symbol
        from the cache (cached via a non-size path earlier),
        _constrain_range_for_size is still applied on the cache hit."""
        foreign_env = ShapeEnv()
        u0 = foreign_env.create_unbacked_symint()

        local_env = ShapeEnv()
        # First: transfer u0 via the raw SymInt path (is_size=False).
        raw_symint = self._transfer_symint(
            local_env, u0, source=self._make_source("raw")
        )
        raw = raw_symint.node.expr
        self.assertEqual(local_env.var_to_range[raw].lower, -int_oo)

        # Now: transfer the same u0 as a tensor size dim (is_size=True via
        # transfer_symbols_from_foreign_shape_env's UNBACKED path).
        new_sizes, _, _ = local_env.transfer_symbols_from_foreign_shape_env(
            (u0,), (1,), 0, source=self._make_source("tensor")
        )
        # Same cached local symbol reused, now with the size lower bound.
        self.assertEqual(new_sizes[0].node.expr, raw)
        self.assertEqual(local_env.var_to_range[raw].lower, 0)

    def test_foreign_unbacked_transfer_preserves_derived_tensor_expr(self):
        """Derived tensor dims are minted as opaque symbols; raw SymInt with
        the same expression reuses that symbol via the (env, expr) cache."""
        foreign_env = ShapeEnv()
        global_tokens = foreign_env.create_unbacked_symint()
        hidden = foreign_env.create_unbacked_symint()
        foreign_env.var_to_hint_override[global_tokens.node.expr] = 64
        foreign_env.var_to_hint_override[hidden.node.expr] = 128

        derived_tokens = global_tokens // 2
        local_env = ShapeEnv()
        new_sizes, new_strides, _ = local_env.transfer_symbols_from_foreign_shape_env(
            (derived_tokens, hidden),
            (hidden, 1),
            0,
            source=self._make_source("derived_tensor"),
        )
        raw_derived_tokens = self._transfer_symint(
            local_env, derived_tokens, source=self._make_source("raw_derived_tokens")
        )

        self.assertEqual(raw_derived_tokens.node.expr, new_sizes[0].node.expr)
        self.assertEqual(new_strides[0].node.expr, new_sizes[1].node.expr)
        self.assertEqual(len(raw_derived_tokens.node.expr.free_symbols), 1)
        derived_token_sym = next(iter(raw_derived_tokens.node.expr.free_symbols))
        # `derived_tokens` (= global_tokens // 2) is minted as one fresh
        # opaque symbol; its hint is the foreign expression's hint (64 // 2).
        self.assertEqual(local_env.var_to_hint_override[derived_token_sym], 32)
        self.assertEqual(local_env.var_to_hint_override[new_sizes[1].node.expr], 128)

    def test_foreign_unbacked_transfer_preserves_shared_token_grid(self):
        """Separate tensor transfers preserve shared token-grid symbols."""
        foreign_env = ShapeEnv()
        batch = foreign_env.create_unbacked_symint()
        seq = foreign_env.create_unbacked_symint()
        hidden = foreign_env.create_unbacked_symint()
        foreign_env.var_to_hint_override[batch.node.expr] = 4
        foreign_env.var_to_hint_override[seq.node.expr] = 128
        foreign_env.var_to_hint_override[hidden.node.expr] = 64

        derived_seq = seq // 2
        local_env = ShapeEnv()
        token_grid_sizes, token_grid_strides, _ = (
            local_env.transfer_symbols_from_foreign_shape_env(
                (batch, seq),
                (seq, 1),
                0,
                source=self._make_source("token_grid"),
            )
        )
        label_sizes, label_strides, _ = (
            local_env.transfer_symbols_from_foreign_shape_env(
                (batch, seq),
                (seq, 1),
                0,
                source=self._make_source("labels"),
            )
        )
        derived_sizes, derived_strides, _ = (
            local_env.transfer_symbols_from_foreign_shape_env(
                (batch, derived_seq, hidden),
                (derived_seq * hidden, hidden, 1),
                0,
                source=self._make_source("derived_activation"),
            )
        )
        raw_derived_seq = self._transfer_symint(
            local_env, derived_seq, source=self._make_source("raw_derived_seq")
        )
        raw_seq_plus_hidden = self._transfer_symint(
            local_env, seq + hidden, source=self._make_source("raw_seq_plus_hidden")
        )

        self.assertEqual(token_grid_sizes[0].node.expr, label_sizes[0].node.expr)
        self.assertEqual(token_grid_sizes[0].node.expr, derived_sizes[0].node.expr)
        self.assertEqual(token_grid_sizes[1].node.expr, label_sizes[1].node.expr)
        self.assertEqual(token_grid_strides[0].node.expr, token_grid_sizes[1].node.expr)
        self.assertEqual(label_strides[0].node.expr, label_sizes[1].node.expr)
        self.assertEqual(raw_derived_seq.node.expr, derived_sizes[1].node.expr)
        self.assertEqual(
            derived_strides[0].node.expr,
            derived_sizes[1].node.expr * derived_sizes[2].node.expr,
        )
        self.assertEqual(
            raw_seq_plus_hidden.node.expr,
            token_grid_sizes[1].node.expr + derived_sizes[2].node.expr,
        )


class TestTransferSymbolsFromForeignShapeEnvDevice(TestCase):
    """Device tests for ShapeEnv.transfer_symbols_from_foreign_shape_env."""

    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    def test_flex_attention_foreign_fake_e2e(self, device):
        """E2E test: trace flex_attention with BlockMask containing unbacked dims
        through a fresh FakeTensorMode, exercising the foreign ShapeEnv transfer path."""
        from contextlib import contextmanager

        import torch.utils._pytree as pytree
        from torch._dynamo.decorators import mark_unbacked
        from torch._guards import tracing, TracingContext
        from torch._subclasses import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import (
            RelaxedUnspecConstraint,
            TrackedFake,
        )
        from torch.fx.traceback import preserve_node_meta
        from torch.nn.attention.flex_attention import (
            _MaskModWrapper,
            AuxRequest,
            BlockMask,
            flex_attention,
        )

        if BlockMask not in pytree.SUPPORTED_NODES:
            pytree.register_pytree_node(
                BlockMask,
                BlockMask._flatten,
                BlockMask._unflatten,
                flatten_with_keys_fn=BlockMask._flatten_with_keys,
                serialized_type_name="torch.nn.attention.flex_attention.BlockMask",
            )
        if _MaskModWrapper not in pytree.SUPPORTED_NODES:
            pytree.register_constant(_MaskModWrapper)

        @contextmanager
        def skip_nested_compile():
            prev = torch._dynamo.config.error_on_nested_fx_trace
            torch._dynamo.config.error_on_nested_fx_trace = False
            try:
                yield
            finally:
                torch._dynamo.config.error_on_nested_fx_trace = prev

        def copy_marks(src, dst):
            for key in (
                "_dynamo_unbacked_indices",
                "_dynamo_strict_unbacked_indices",
                "_dynamo_unbacked_bounds",
                "_dynamo_shape_ids",
                "_dynamo_hint_overrides",
                "_specialize_on",
            ):
                if hasattr(src, key):
                    setattr(dst, key, getattr(src, key))
            return dst

        def _symbolic_context(t):
            marked = getattr(t, "_dynamo_unbacked_indices", set())
            strict = getattr(t, "_dynamo_strict_unbacked_indices", set())
            if not marked and not strict:
                return None
            dynamic_sizes = [DimDynamic.STATIC] * t.dim()
            constraint_sizes = [None] * t.dim()
            for i in range(t.dim()):
                if i in marked:
                    dynamic_sizes[i] = DimDynamic.UNBACKED
                elif i in strict:
                    dynamic_sizes[i] = DimDynamic.UNBACKED
                    constraint_sizes[i] = RelaxedUnspecConstraint(warn_only=False)
            return StatelessSymbolicContext(
                dynamic_sizes=dynamic_sizes,
                constraint_sizes=constraint_sizes,
                specialize_on=[[] for _ in range(t.dim())],
                shape_ids=getattr(t, "_dynamo_shape_ids", None),
                unbacked_bounds=getattr(t, "_dynamo_unbacked_bounds", None),
            )

        def fakeify(fake_mode, x, name):
            if not isinstance(x, torch.Tensor):
                return x
            from torch._dynamo.source import LocalSource

            source = LocalSource(name, is_input=True)
            ctx = _symbolic_context(x)
            if ctx is not None:
                fake = fake_mode.from_tensor(x, source=source, symbolic_context=ctx)
                fake_mode.shape_env.tracked_fakes.append(TrackedFake(fake, source, ctx))
                return fake
            return fake_mode.from_tensor(x, static_shapes=True)

        ntoks, block_size = 8192, 128
        nblocks = (ntoks + block_size - 1) // block_size
        width = 2

        kv_indices = (
            torch.arange(width, dtype=torch.int32).expand(nblocks, width).clone()
        )
        full_kv_indices = kv_indices.clone()
        q_indices = kv_indices.clone()
        full_q_indices = kv_indices.clone()
        kv_num_blocks = torch.full((nblocks,), width, dtype=torch.int32)
        full_kv_num_blocks = kv_num_blocks.clone()
        q_num_blocks = kv_num_blocks.clone()
        full_q_num_blocks = kv_num_blocks.clone()

        mark_unbacked(kv_indices, 1)
        mark_unbacked(full_kv_indices, 1)
        mark_unbacked(q_indices, 1)
        mark_unbacked(full_q_indices, 1)

        attn_regions = torch.arange(ntoks, dtype=torch.int32, device=device)
        document_ids = torch.zeros(ntoks, dtype=torch.int32, device=device)

        def mask_mod(b, h, q_idx, kv_idx):
            return (
                (q_idx >= kv_idx)
                & (attn_regions[q_idx] == attn_regions[kv_idx])
                & (document_ids[q_idx] == document_ids[kv_idx])
            )

        block_mask = BlockMask(
            kv_num_blocks=kv_num_blocks.to(device),
            kv_indices=copy_marks(kv_indices, kv_indices.to(device)),
            full_kv_num_blocks=full_kv_num_blocks.to(device),
            full_kv_indices=copy_marks(full_kv_indices, full_kv_indices.to(device)),
            q_num_blocks=q_num_blocks.to(device),
            q_indices=copy_marks(q_indices, q_indices.to(device)),
            full_q_num_blocks=full_q_num_blocks.to(device),
            full_q_indices=copy_marks(full_q_indices, full_q_indices.to(device)),
            BLOCK_SIZE=(block_size, block_size),
            mask_mod=mask_mod,
            seq_lengths=(ntoks, ntoks),
        )

        q = torch.randn(1, 4, ntoks, 128, device=device)
        k = torch.randn(1, 4, ntoks, 128, device=device)
        v = torch.randn(1, 4, ntoks, 128, device=device)
        cflex = torch.compile(flex_attention, dynamic=False, fullgraph=True)

        flat_args, spec = pytree.tree_flatten([q, k, v, block_mask])
        fake_mode = FakeTensorMode(
            allow_non_fake_inputs=True,
            shape_env=ShapeEnv(tracked_fakes=[]),
        )
        fake_args = tuple(
            fakeify(fake_mode, x, f"inp_{i}") for i, x in enumerate(flat_args)
        )
        torch.fx.experimental.symbolic_shapes.compute_unbacked_bindings(
            fake_mode.shape_env,
            fake_args,
        )

        def wrapped(*flat):
            q1, k1, v1, mask1 = pytree.tree_unflatten(list(flat), spec)
            out, aux = cflex(
                q1,
                k1,
                v1,
                block_mask=mask1,
                return_aux=AuxRequest(max_scores=True),
            )
            return out.sum().detach(), aux.max_scores.max().detach()

        # This should not raise — the fix ensures unbacked symbols from
        # the outer FakeTensorMode are correctly transferred into the
        # inner ShapeEnv created by torch.compile.
        with (
            fake_mode,
            tracing(TracingContext(fake_mode)),
            preserve_node_meta(),
            skip_nested_compile(),
            torch.compiler._non_strict_tracing_context(),
        ):
            gm = make_fx(
                wrapped,
                record_stack_traces=True,
                record_module_stack=False,
            )(*fake_args)

        # Verify unbacked dims are preserved in the captured graph.
        # Check placeholder shapes for unbacked symbols (u0, u1, etc.)
        unbacked_count = 0
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                val = node.meta.get("val", None)
                if val is not None and hasattr(val, "size"):
                    for s in val.size():
                        if is_symbolic(s) and not s.node.has_hint():
                            unbacked_count += 1
        self.assertGreaterEqual(
            unbacked_count,
            4,
            lambda msg: f"{msg}\nExpected at least 4 unbacked dims but found {unbacked_count}",
        )


instantiate_device_type_tests(
    TestTransferSymbolsFromForeignShapeEnvDevice,
    globals(),
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
