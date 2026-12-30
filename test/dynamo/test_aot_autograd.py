# Owner(s): ["module: dynamo"]
import copy
import math
import operator
import random
import re
import unittest
from textwrap import dedent
from unittest.mock import patch

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._inductor.test_case
import torch.fx.traceback as fx_traceback
import torch.utils._pytree as pytree
from torch._C._dynamo.guards import compute_overlapping_tensors
from torch._dynamo.exc import Unsupported
from torch._dynamo.source import ConstantSource
from torch._dynamo.testing import (
    CompileCounter,
    CompileCounterWithBackend,
    expectedFailureDynamic,
    rand_strided,
)
from torch._dynamo.utils import counters, guard_failures
from torch._functorch._aot_autograd import input_output_analysis
from torch._functorch.aot_autograd import _aot_export_function, create_functional_call
from torch._functorch.partitioners import _extract_fwd_bwd_modules
from torch._guards import (
    CompileContext,
    StorageOverlap,
    StorageOverlapPartition,
    TracingContext,
)
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import (
    allow_non_fake_inputs_temporarily,
    FakeTensorMode,
)
from torch.fx.experimental import _config as fx_config
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.profiler import profile
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    preserves_device_selection,
)
from torch.testing._internal.common_utils import (
    compare_equal_outs_and_grads,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.utils._sympy.symbol import make_symbol, SymT
from torch.utils._sympy.value_ranges import ValueRanges


def maybe_dupe_op(x):
    y = x + 1
    z = x + 2
    if x.numel() < 5:
        return y, y
    else:
        return y, z


def is_dynamic_shape_test(test_name):
    return test_name.endswith("_dynamic_shapes")


aten = torch.ops.aten
lib = torch.library.Library("custom", "DEF")  # noqa: SCOPED_LIBRARY
lib.define("maybe_dupe_op(Tensor a) -> (Tensor, Tensor)")
lib.impl("maybe_dupe_op", maybe_dupe_op, "CPU")
lib.impl("maybe_dupe_op", maybe_dupe_op, "Meta")


class _AOTGuardCapture:
    """aot_eager backend that records the AOTAutograd guards of its last compile."""

    def __init__(self):
        self.counter = CompileCounterWithBackend("aot_eager")
        self.guards = []

    def __call__(self, *args, **kwargs):
        self.guards = TracingContext.get().guards_context.aotautograd_guards
        return self.counter(*args, **kwargs)

    def partition_guards(self):
        return [g for g in self.guards if isinstance(g, StorageOverlapPartition)]


@instantiate_parametrized_tests
class AotAutogradFallbackTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_LSTM(self):
        # https://github.com/pytorch/torchdynamo/issues/1147
        class Repro(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_mod_model_lstm_lstm = torch.nn.LSTM(
                    64, 64, num_layers=2, bidirectional=True
                )

            def forward(self, permute: torch.Tensor):
                self_mod_model_lstm_lstm = self.self_mod_model_lstm_lstm(permute)
                return (self_mod_model_lstm_lstm,)

        mod = Repro()

        aot_mod = torch.compile(mod, backend="aot_eager")

        args = [((92, 4, 64), (1, 5888, 92), torch.float32, "cpu", False)]
        args = [
            rand_strided(sh, st, dt, dev).requires_grad_(rg)
            for (sh, st, dt, dev, rg) in args
        ]

        eager_result = mod(*args)
        aot_result = aot_mod(*args)
        self.assertTrue(torch._dynamo.testing.same(eager_result, aot_result))

    def test_mutation(self):
        # https://github.com/pytorch/torchdynamo/issues/1301
        def fn(param, y):
            prev_grad = torch.is_grad_enabled()
            try:
                torch.set_grad_enabled(False)
                param.add_(y)
            finally:
                torch.set_grad_enabled(prev_grad)
            return y

        y = torch.randn(4)
        x = torch.nn.Parameter(torch.randn(4))
        aot_fn = torch.compile(fn, backend="aot_eager")
        # This should not error: we mutated an autograd leaf under no_grad mode.
        aot_fn(x, y)

    def test_mutation1(self):
        def fn(_stack0: torch.Tensor, diagonal_chunked_attention_scores: torch.Tensor):
            getitem = diagonal_chunked_attention_scores[
                (
                    slice(None, None, None),
                    slice(None, None, None),
                    slice(None, 256, None),
                    slice(None, 257, None),
                )
            ]
            _stack0[
                (
                    slice(None, None, None),
                    slice(None, -1, None),
                    slice(None, None, None),
                    slice(256, None, None),
                )
            ] = getitem
            view = _stack0.view(1, 12, 1024, 513)
            return (view,)

        x = torch.randn(torch.Size([12, 4, 256, 513]))
        y = torch.randn(torch.Size([12, 3, 512, 513]))
        aot_fn = torch.compile(fn, backend="aot_eager")
        aot_fn(x, y)

    def test_negative_testing_mutation(self):
        def fn(_stack0: torch.Tensor, diagonal_chunked_attention_scores: torch.Tensor):
            getitem = diagonal_chunked_attention_scores[
                (
                    slice(None, None, None),
                    slice(None, None, None),
                    slice(None, 256, None),
                    slice(None, 257, None),
                )
            ]
            _stack0 = torch.sin(_stack0)
            _stack0[
                (
                    slice(None, None, None),
                    slice(None, -1, None),
                    slice(None, None, None),
                    slice(256, None, None),
                )
            ] = getitem
            view = _stack0.view(1, 12, 1024, 513)
            return (view,)

        x = torch.randn(torch.Size([12, 4, 256, 513]))
        y = torch.randn(torch.Size([12, 3, 512, 513]))
        aot_fn = torch.compile(fn, backend="aot_eager")
        aot_fn(x, y)

    def test_negative_testing(self):
        def fn(x, y):
            return torch.sin(x).add_(y)

        y = torch.randn(4)
        x = torch.randn(4)
        aot_fn = torch.compile(fn, backend="aot_eager")
        aot_fn(x, y)

    def test_call_fn_with_non_const_inputs_aot_safe(self):
        class ModuleSpecialFwd(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    in_channels=3, out_channels=20, kernel_size=(5, 5)
                )

            def _conv_forward(self, x):
                return self.conv._conv_forward(x, self.conv.weight, self.conv.bias)

            def forward(self, x):
                return self._conv_forward(x)

        # Init mod
        mod = ModuleSpecialFwd()
        rx = torch.randn([3, 10, 10])

        # Run it for real
        real = mod(rx)

        # Run it in export
        graph, _ = torch._dynamo.export(mod)(rx)

        # Run exported graph with AOT
        self.assertTrue(torch._dynamo.testing.same(real, graph(rx)))

        aot_fn = torch.compile(graph, backend="aot_eager")
        aot_fn(rx)

    def test_call_fn_with_non_const_inputs_aot_unsafe(self):
        class ModuleSpecialFwd(torch.nn.Module):
            def _some_bad_fwd(self, param, y):
                prev_grad = torch.is_grad_enabled()
                try:
                    torch.set_grad_enabled(False)
                    param.add_(y)
                finally:
                    torch.set_grad_enabled(prev_grad)
                return y

            def forward(self, x, y):
                return self._some_bad_fwd(x, y)

        # Init mod
        mod = ModuleSpecialFwd()
        x = torch.nn.Parameter(torch.randn(4))
        y = torch.randn([4])

        # Run it for real
        real = mod(x, y)

        # Run it in export
        graph, _ = torch._dynamo.export(mod)(x, y)

        # Assert equal
        self.assertTrue(torch._dynamo.testing.same(real, graph(x, y)))

        # Run exported graph with AOT
        aot_fn = torch.compile(graph, backend="aot_eager")
        # This should not error: we mutated an autograd leaf under no_grad mode.
        aot_fn(x, y)

    def test_call_fn_with_non_const_inputs_aot_unsafe_control_flow(self):
        class ModuleSpecialFwd(torch.nn.Module):
            def _some_bad_fwd(self, param, y):
                if y[0][0] < 3:
                    return y + param
                return param * y

            def forward(self, x, y):
                a = x * y
                a = self._some_bad_fwd(a, a)
                b = x + y
                return a * b

        # Init mod
        mod = ModuleSpecialFwd()
        x = torch.nn.Parameter(torch.randn([2, 2]))
        y = torch.randn([2, 2])

        # Run it for real
        real = mod(x, y)

        # Run it through optimize, with our capturing fn

        gms = []
        counter = CompileCounter()

        def capturing_fn(gm, inputs):
            nonlocal gms
            gms.append(gm)
            return counter(gm, inputs)

        optimized_mod = torch.compile(mod, backend=capturing_fn)

        # Assert equal
        self.assertTrue(torch._dynamo.testing.same(real, optimized_mod(x, y)))

        # Uncomment to reproduce commented out graphs below.
        # for gm in gms:
        #     print("GM CODE", gm.code)

        self.assertEqual(counter.frame_count, 2)
        self.assertEqual(counter.op_count, 7)
        # Graph 1
        # def forward(self, L_x_ : torch.nn.parameter.Parameter, L_y_ : torch.Tensor):
        #     l_x_ = L_x_
        #     l_y_ = L_y_
        #     a = l_x_ * l_y_;  l_x_ = l_y_ = None
        #     getitem = a[0]
        #     getitem_1 = getitem[0];  getitem = None
        #     lt = getitem_1 < 3;  getitem_1 = None
        #     return (lt, a)
        # BREAK
        # Graph 2
        # def forward(self, L_nested_frame_values_0_1_ : torch.Tensor, L_x_ : torch.nn.parameter.Parameter, L_y_ : torch.Tensor):
        #     l_nested_frame_values_0_1_ = L_nested_frame_values_0_1_
        #     l_x_ = L_x_
        #     l_y_ = L_y_
        #     a = l_nested_frame_values_0_1_ + l_nested_frame_values_0_1_;  l_nested_frame_values_0_1_ = None
        #     b = l_x_ + l_y_;  l_x_ = l_y_ = None
        #     mul = a * b;  a = b = None
        #     return (mul,)

        # Run fn with AOT
        torch._dynamo.reset()

        aot_fn = torch.compile(optimized_mod, backend="aot_eager")
        aot_fn(x, y)

    # Note: Dynamo recompilation guarding invalid grad
    #
    # This test is a spiritual equivalent to test_invalid_requires_grad_fake in test_autodispatch.py
    # The point of this test is to invoke aot_autograd in a way that would normally trigger an assertion
    # (This is what test_invalid_requires_grad_fake) does. However, the point of this test is to prove
    # that we do not hit this assertion, as dynamo recompiles correctly and protects this condition.
    #
    # Subnote: The reason for us having test_invalid_requires_grad_fake utilizing fake tensors
    # is because dynamo sends fake tensors down to aot_autograd.
    @patch("torch._functorch.config.debug_assert", True)
    def test_requires_grad_fake_via_dynamo_recompiles(self):
        class F(torch.nn.Module):
            def forward(self, x, y):
                return (x + y,)

        x = torch.randn(3, 3, requires_grad=True)
        y = torch.randn(3, 3, requires_grad=True)
        z = torch.randn(3, 3, requires_grad=False)

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        failure_reason = None

        def guard_fail_fn(failure):
            nonlocal failure_reason
            failure_reason = failure[0]

        fxy = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        compare_equal_outs_and_grads(self, F(), fxy, (x, y))
        compare_equal_outs_and_grads(self, F(), fxy, (x, z))
        self.assertIn(
            """tensor 'y' requires_grad mismatch. expected requires_grad=1""",
            failure_reason,
        )

        # Reset failure reason
        failure_reason = None

        self.assertEqual(cc.frame_count, 2)

        torch._dynamo.reset()  # for new backend
        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        fxz = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        compare_equal_outs_and_grads(self, F(), fxz, (x, z))
        compare_equal_outs_and_grads(self, F(), fxz, (x, z))
        self.assertEqual(cc.frame_count, 1)
        self.assertTrue(failure_reason is None)

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    def test_double_backward_with_compile(self):
        # Remove this test after we get double backward to actually work
        for grad_output in (torch.tensor(1.0, requires_grad=True), None):
            x = torch.tensor(1.0, requires_grad=True)
            err = "torch.compile with aot_autograd does not currently support double backward"

            # (1) double backward entirely inside compiled function
            # Graph break happens at autograd.grad, but y = x.sin().exp() already
            # went through AOT autograd. When autograd.grad(y, x, create_graph=True)
            # runs in eager, it backwards through AOT nodes, creating gx with grad_fn
            # pointing to CompiledFunctionBackward. Second autograd.grad(gx, x) fails.
            def f1(x):
                y = x.sin().exp()
                (gx,) = torch.autograd.grad(
                    y, x, create_graph=True, grad_outputs=grad_output
                )
                torch.autograd.grad(gx, x)
                return gx

            compiled_f1 = torch.compile(backend="aot_eager")(f1)
            with self.assertRaisesRegex(RuntimeError, err):
                compiled_f1(x)

            # (2) the second half of double backward outside compiled function
            # This works because autograd.grad inside the compiled function is traced,
            # so gx.grad_fn is CompiledFunctionBackward (not BackwardBackward).
            # The second autograd.grad(gx, x) is just first-level backward.
            def f2(x):
                y = x.sin().exp()
                (gx,) = torch.autograd.grad(
                    y, x, create_graph=True, grad_outputs=grad_output
                )
                return gx

            compiled_f2 = torch.compile(backend="aot_eager")(f2)
            gx = compiled_f2(x)
            torch.autograd.grad(gx, x)

            # (3) double backward entirely outside compiled function
            # This still raises RuntimeError because autograd.grad is outside
            # the compiled function, so the graph break detection doesn't apply.
            def f3(x):
                y = x.sin().exp()
                return y

            compiled_f3 = torch.compile(backend="aot_eager")(f3)
            y = compiled_f3(x)
            (gx,) = torch.autograd.grad(
                y, x, create_graph=True, grad_outputs=grad_output
            )
            with self.assertRaisesRegex(RuntimeError, err):
                torch.autograd.grad(gx, x)

        # create_graph=False
        def f4(x):
            y = x.sin().exp()
            return y

        compiled_f4 = torch.compile(backend="aot_eager")(f4)
        x = torch.tensor(1.0, requires_grad=True)
        y = compiled_f4(x)
        (gx,) = torch.autograd.grad(y, x, create_graph=False, grad_outputs=grad_output)

    @patch("torch._functorch.config.debug_assert", True)
    def test_arg_dupe_via_dynamo_recompiles(self):
        class F(torch.nn.Module):
            def forward(self, x, y):
                x = x.trunc_()
                y = y.trunc_()
                return (x + y,)

        x = torch.randn(3, 3, requires_grad=True)
        x1, x2, x3, x4 = x.clone(), x.clone(), x.clone(), x.clone()
        y = torch.randn(3, 3, requires_grad=True)
        y1, y2, y4 = y.clone(), y.clone(), y.clone()

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        failure_reason = None

        def guard_fail_fn(failure):
            nonlocal failure_reason
            failure_reason = failure[0]

        fxy = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        # Note: to prevent a recompilation between the two calls,
        # we need to clone x and y on each use.
        # fxy mutates the input's metadata, so otherwise dynamo will end up recompiling.
        fxy(x1, y1)
        fxy(x2, y2)

        self.assertTrue(failure_reason is None)

        # Reset failure reason
        failure_reason = None

        self.assertEqual(cc.frame_count, 1)

        torch._dynamo.reset()  # for new backend
        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        fxx = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        fxx(x3, x3)
        fxx(x4, y4)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn("""x is y""", failure_reason)

    @patch("torch._functorch.config.debug_assert", True)
    def test_arg_dupe_via_dynamo_recompiles_many_args_param_non_tensor_arg(self):
        class F(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mean = torch.nn.Parameter(torch.randn(3, 3))

            def forward(self, a, b, e, f):
                a.trunc_()
                b.trunc_()
                return (a + b + self.mean) * e * f

        a = torch.randn(3, 3, requires_grad=True)
        b = torch.randn(3, 3, requires_grad=True)
        a1, a2 = a.clone(), a.clone()
        _, b2 = b.clone(), b.clone()

        failure_reason = None

        def guard_fail_fn(failure):
            nonlocal failure_reason
            failure_reason = failure[0]

        self.assertTrue(failure_reason is None)

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f(a1, a1, 2, 2)
        f(a2, b2, 2, 2)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn(
            """a is b""",
            failure_reason,
        )

        torch._dynamo.reset()

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        c = torch.randn(3, 3, requires_grad=True)
        d = torch.randn(3, 3, requires_grad=True)
        c3, c4 = c.clone(), c.clone()
        _, d4 = d.clone(), d.clone()

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f(c3, c3, 3, 3)
        f(c4, d4, 3, 3)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn("""a is b""", failure_reason)

    @patch("torch._functorch.config.debug_assert", True)
    def test_arg_dupe_via_dynamo_recompiles_many_with_global(self):
        z = None

        class F(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mean = torch.nn.Parameter(torch.randn(3, 3))

            def forward(self, a, b, e, f):
                a.trunc_()
                b.trunc_()
                return (a + b + z + self.mean) * e * f

        a = torch.randn(3, 3, requires_grad=True)
        b = torch.randn(3, 3, requires_grad=True)
        z = a
        a1, a2 = a.clone(), a.clone()
        _, b2 = b.clone(), b.clone()

        failure_reason = None

        def guard_fail_fn(failure):
            nonlocal failure_reason
            failure_reason = failure[0]

        self.assertTrue(failure_reason is None)

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f(a1, a1, 2, 2)
        f(a2, b2, 2, 2)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn(
            """a is b""",
            failure_reason,
        )

    @patch("torch._functorch.config.debug_assert", True)
    def test_arg_dupe_via_dynamo_recompiles_many_args_param_non_tensor_arg_list(self):
        class F(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mean = torch.nn.Parameter(torch.randn(3, 3))

            def forward(self, e, f, a, b):
                a.trunc_()
                b.trunc_()
                return (a + b + self.mean) * e[0] * f[0]

        a = torch.randn(3, 3, requires_grad=True)
        b = torch.randn(3, 3, requires_grad=True)
        a1, a2 = a.clone(), a.clone()
        _, b2 = b.clone(), b.clone()

        failure_reason = None

        def guard_fail_fn(failure):
            nonlocal failure_reason
            failure_reason = failure[0]

        self.assertTrue(failure_reason is None)

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f([3, 2, 1], [4, 5, 6], a1, a1)
        f([3, 2, 1], [4, 5, 6], a2, b2)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn(
            """a is b""",
            failure_reason,
        )

        torch._dynamo.reset()

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        c = torch.randn(3, 3, requires_grad=True)
        d = torch.randn(3, 3, requires_grad=True)
        c3, c4 = c.clone(), c.clone()
        _, d4 = d.clone(), d.clone()

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f([3, 2, 1], [4, 5, 6], c3, c3)
        f([3, 2, 1], [4, 5, 6], c4, d4)
        self.assertEqual(cc.frame_count, 2)

    @patch("torch._functorch.config.debug_assert", True)
    def test_arg_dupe_via_dynamo_recompiles_many_args_param(self):
        class F(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mean = torch.nn.Parameter(torch.randn(3, 3))

            def forward(self, a, b):
                a.trunc_()
                b.trunc_()
                return a + b + self.mean

        a = torch.randn(3, 3, requires_grad=True)
        b = torch.randn(3, 3, requires_grad=True)
        a1, a2 = a.clone(), a.clone()
        _, b2 = b.clone(), b.clone()

        failure_reason = None

        def guard_fail_fn(failure):
            nonlocal failure_reason
            failure_reason = failure[0]

        self.assertTrue(failure_reason is None)

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f(a1, a1)
        f(a2, b2)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn(
            """a is b""",
            failure_reason,
        )

        torch._dynamo.reset()

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        c = torch.randn(3, 3, requires_grad=True)
        d = torch.randn(3, 3, requires_grad=True)
        c3, c4 = c.clone(), c.clone()
        _, d4 = d.clone(), d.clone()

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f(c3, c3)
        f(c4, d4)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn("""a is b""", failure_reason)

    @patch("torch._functorch.config.debug_assert", True)
    def test_arg_dupe_via_dynamo_recompiles_many_args(self):
        class F(torch.nn.Module):
            def forward(self, a, b, c, d):
                a.trunc_()
                b.trunc_()
                c.trunc_()
                d.trunc_()
                return (a + b + c + d,)

        a = torch.randn(3, 3, requires_grad=True)
        b = torch.randn(3, 3, requires_grad=True)
        a1, a2, a3, a4 = a.clone(), a.clone(), a.clone(), a.clone()
        _, b2, b3, b4 = b.clone(), b.clone(), b.clone(), b.clone()

        failure_reason = None

        def guard_fail_fn(failure):
            nonlocal failure_reason
            failure_reason = failure[0]

        self.assertTrue(failure_reason is None)

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f(a1, a1, a1, a1)
        f(a2, b2, b2, b2)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn(
            """a is b""",
            failure_reason,
        )

        torch._dynamo.reset()

        cc = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        c = torch.randn(3, 3, requires_grad=True)
        d = torch.randn(3, 3, requires_grad=True)
        c3, c4 = c.clone(), c.clone()
        _, d4 = d.clone(), d.clone()

        f = torch._dynamo.optimize(cc, guard_fail_fn=guard_fail_fn)(F())
        f(a3, b3, c3, c3)
        f(a4, b4, c4, d4)
        self.assertEqual(cc.frame_count, 2)
        self.assertIn("""c is d""", failure_reason)

    def test_alias_inputs(self):
        def fn():
            a = torch.tensor([1])
            a = a[0:1]
            b = a.squeeze()
            a[0] = 0
            if a[0] < 1e5:
                pass
            a[0] = 2
            return b

        ref_output = fn()
        aot_fn = torch.compile(fn, backend="aot_eager")
        actual_output = aot_fn()
        self.assertEqual(ref_output, actual_output)

    def test_grad_inputs_alias_inputs(self):
        class Test(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.save_for_backward(x)
                return y

            @staticmethod
            def backward(ctx, grad):
                (x,) = ctx.saved_tensors
                return x, grad

        def fn(x, y):
            return Test.apply(x, y)

        x = torch.ones(1, requires_grad=True)
        y = torch.ones(1, requires_grad=True)
        compiled_fn = torch.compile(fn, backend="aot_eager")
        out = compiled_fn(x, y)
        out.sum().backward()

    def test_joint_custom_pass(self):
        is_called = False

        def joint_custom_pass(joint_gm: torch.fx.GraphModule, joint_inputs):
            nonlocal is_called
            is_called = True

            self.assertTrue(isinstance(joint_gm, torch.fx.GraphModule))

            self.assertTrue(isinstance(joint_inputs, tuple))
            # first input is list of primals
            self.assertTrue(isinstance(joint_inputs[0], list))
            # second input is list of tangents
            self.assertTrue(isinstance(joint_inputs[1], list))

            return joint_gm

        class M(torch.nn.Module):
            def forward(self, x):
                return x.sin()

        x = torch.randn(10, requires_grad=False)
        compiled_fn = torch.compile(M(), backend="aot_eager")

        with torch._functorch.config.patch("joint_custom_pass", joint_custom_pass):
            _ = compiled_fn(x)
        # x doesn't require grad, shouldn't trigger joint graph compiler
        self.assertFalse(is_called)

        y = torch.randn(10, requires_grad=True)
        with torch._functorch.config.patch("joint_custom_pass", joint_custom_pass):
            out = compiled_fn(y)
        # y requires grad, should trigger joint graph compiler
        self.assertTrue(is_called)
        out.sum().backward()

    @expectedFailureDynamic  # https://github.com/pytorch/pytorch/issues/103539
    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    @patch("torch._functorch.config.check_custom_op_aliasing", False)
    @patch("torch._functorch.config.debug_assert", True)
    def test_multiple_aot_autograd_calls_dupe_args(self):
        # this is just dealing with the fact that
        # aot_module_simplified expects submods to always return tuples/lists
        class WrapperModule(torch.nn.Module):
            def __init__(self, mod):
                super().__init__()
                self.mod = mod

            def forward(self, *args):
                out = self.mod(*args)
                if isinstance(out, (list, tuple)):
                    return out
                return (out,)

        def compile_submod(input_mod, args):
            from functorch.compile import nop
            from torch._functorch.aot_autograd import aot_module_simplified

            class WrapperModule(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.original = input_mod
                    self.submod = aot_module_simplified(input_mod, args, nop)

                def forward(self, *args):
                    return self.submod(*args)

            return WrapperModule()

        def test_compile(fx_g, example_inps):
            split_gm = torch.fx.passes.split_module.split_module(
                fx_g, None, lambda node: 1 if "mul" in str(node) else 0
            )
            submod_1_inps = split_gm.submod_0(*example_inps)
            split_gm.submod_0 = compile_submod(
                WrapperModule(split_gm.submod_0), example_inps
            )
            split_gm.submod_1 = compile_submod(
                WrapperModule(split_gm.submod_1), submod_1_inps
            )
            return split_gm

        @torch.compile(backend=test_compile)
        def f(a):
            b, c = torch.ops.custom.maybe_dupe_op(a)
            return (b.mul_(c),)

        f(torch.ones(4))
        f(torch.ones(6))

    def test_nn_parameter_construction(self):
        # https://github.com/pytorch/pytorch/issues/99569
        def fn(x):
            y = x.sin()
            z = torch.nn.Parameter(torch.ones(1))
            return y + z

        x = torch.rand((4, 4))

        opt_fn = torch.compile(fn, backend="aot_eager")
        self.assertTrue(torch._dynamo.testing.same(fn(x), opt_fn(x)))

    def test_aot_sequence_nr(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv1 = torch.nn.Conv2d(
                    in_channels=16,
                    out_channels=16,
                    kernel_size=(1, 1),
                    stride=1,
                    padding="same",
                    bias=True,
                )
                self.bn1 = torch.nn.BatchNorm2d(num_features=16)
                self.relu1 = torch.nn.ReLU()
                self.fc1 = torch.nn.Linear(in_features=1638400, out_features=1)
                self.loss_fn = torch.nn.L1Loss()

            def forward(self, x, target):
                y = x
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu1(x)
                x = x + y
                x = torch.flatten(x)
                x = self.fc1(x)
                output = self.loss_fn(x, target)

                return (output,)

        mod = Model()
        mod.train()
        x = torch.rand(100, 16, 32, 32, requires_grad=True)
        target = torch.rand(1)

        # Use dynamo export to get the fx graph module
        g_mod, _ = torch._dynamo.export(mod, x, target)

        def _prepare_model_args():
            named_parameters = dict(g_mod.named_parameters(remove_duplicate=False))
            named_buffers = dict(g_mod.named_buffers(remove_duplicate=False))
            params_and_buffers = {
                **dict(named_parameters),
                **dict(named_buffers),
            }
            params_and_buffers_flat, params_spec = pytree.tree_flatten(
                params_and_buffers
            )
            params_len = len(params_and_buffers_flat)
            functional_call = create_functional_call(g_mod, params_spec, params_len)
            return params_and_buffers_flat, functional_call

        full_args, fn_to_trace = _prepare_model_args()
        param_and_buf_len = len(full_args)
        full_args.extend([x, target])

        # aot_export requires a graph mod input of fwd graph
        # returns the full fwd/bwd graph in graph mod format
        with torch.enable_grad(), fx_traceback.preserve_node_meta():
            fx_g, _, _, _ = _aot_export_function(
                fn_to_trace,
                full_args,
                decompositions=None,
                num_params_buffers=param_and_buf_len,
                no_tangents=True,
            )

        # Walk all the nodes in fx graph.
        # Write the resulting ops to a table
        min_seq_nr = -1
        seq_table = "SeqNr|OrigAten|SrcFn|FwdSrcFn\n"
        for node in fx_g.graph.nodes:
            if "call_" in node.op and "getitem" not in str(node.target):
                seq_nr = node.meta.get("seq_nr", -1)
                if seq_nr < 0:
                    continue
                if min_seq_nr < 0:
                    min_seq_nr = seq_nr
                source_fn_stack = node.meta.get("source_fn_stack", [])
                orig_aten = node.meta.get("original_aten", "")
                mod_name = ""
                if len(source_fn_stack) > 0:
                    mod_name = source_fn_stack[-1][0]
                # Make all seq_nr relative so it starts at 0
                seq_nr = seq_nr - min_seq_nr
                # For backward nodes, also test that metadata from the corresponding
                # forward node is copied over.
                fwd_source_fn_stack = node.meta.get("fwd_source_fn_stack", [])
                fwd_mod_name = ""
                if len(fwd_source_fn_stack):
                    fwd_mod_name = fwd_source_fn_stack[-1][0]
                seq_table = (
                    seq_table + f"{seq_nr}|{orig_aten}|{mod_name}|{fwd_mod_name}\n"
                )

        self.maxDiff = None
        self.assertExpectedInline(
            seq_table,
            dedent(
                """\
SeqNr|OrigAten|SrcFn|FwdSrcFn
0|aten.convolution.default|conv2d|
0|aten.add.Tensor|add_|
1|aten._native_batch_norm_legit_functional.default|batch_norm|
2|aten.relu.default|relu|
2|aten.detach.default|relu|
3|aten.add.Tensor|add|
4|aten.view.default|flatten|
5|aten.view.default|linear|
6|aten.t.default|linear|
7|aten.addmm.default|linear|
8|aten._unsafe_view.default|linear|
9|aten.sub.Tensor|l1_loss|
10|aten.abs.default|l1_loss|
11|aten.mean.default|l1_loss|
11|aten.ones_like.default||l1_loss
11|aten.div.Scalar||l1_loss
11|aten.expand.default||l1_loss
10|aten.sgn.default||l1_loss
10|aten.mul.Tensor||l1_loss
8|aten.view.default||linear
7|aten.t.default||linear
7|aten.mm.default||linear
7|aten.t.default||linear
7|aten.mm.default||linear
7|aten.t.default||linear
7|aten.sum.dim_IntList||linear
7|aten.view.default||linear
6|aten.t.default||linear
5|aten.view.default||linear
4|aten.view.default||flatten
2|aten.detach.default||relu
2|aten.threshold_backward.default||relu
1|aten.native_batch_norm_backward.default||batch_norm
0|aten.convolution_backward.default||conv2d
11|aten.add.Tensor||
"""
            ),
        )

    def test_split_with_sizes_aot_autograd_cleans_up_traceback_meta(self):
        from torch._functorch.aot_autograd import setup_stacktrace_preservation_hooks

        def fn(result, split_sizes):
            rs = torch.ops.aten.split_with_sizes(result, split_sizes.tolist())
            return rs

        example_inputs = (
            torch.randn(32, requires_grad=True),
            torch.tensor((7, 16, 9)),
        )
        outs = fn(*example_inputs)
        setup_stacktrace_preservation_hooks([out.grad_fn for out in outs])
        with fx_traceback.preserve_node_meta():
            (outs[0].sum() + outs[1].sum() + outs[2].sum()).backward()

        self.assertNotIn("grad_fn_seq_nr", fx_traceback.current_meta)
        self.assertNotIn("in_grad_fn", fx_traceback.current_meta)

    # https://github.com/pytorch/pytorch/issues/110121
    def test_aot_export_joint_simple_repro(self):
        class Mod(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.linear = torch.nn.Linear(5, 7)

            def forward(self, x):
                return self.linear(x)

        def mini_backend(gm, sample_inputs):
            from torch._functorch.aot_autograd import aot_export_joint_simple

            fake_mode = torch._dynamo.utils.detect_fake_mode(sample_inputs)

            with allow_non_fake_inputs_temporarily(fake_mode), fake_mode:
                return aot_export_joint_simple(gm, sample_inputs, trace_joint=False)

        sample_inputs = [torch.rand((3, 4, 5))]
        model = Mod()
        m_compiled = torch.compile(model, backend=mini_backend)

        out_ref = model(*sample_inputs)
        out_test = m_compiled(*sample_inputs)
        self.assertEqual(out_ref, out_test)

    # set donated_buffer=False due to create_graph=True
    @torch._functorch.config.patch("donated_buffer", False)
    def test_eager_sequence_nr(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv1 = torch.nn.Conv2d(
                    in_channels=16,
                    out_channels=16,
                    kernel_size=(1, 1),
                    stride=1,
                    padding="same",
                    bias=True,
                )
                self.bn1 = torch.nn.BatchNorm2d(num_features=16)
                self.relu1 = torch.nn.ReLU()
                self.fc1 = torch.nn.Linear(in_features=1638400, out_features=1)
                self.loss_fn = torch.nn.L1Loss()

            def forward(self, x, target):
                y = x
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu1(x)
                x = x + y
                x = torch.flatten(x)
                x = self.fc1(x)
                output = self.loss_fn(x, target)

                return (output,)

        def grad_with_create_graph(mod, x, target):
            y = mod(x, target)
            # Set create_graph=True to ensure that the sequence_nr
            # for backward ops continues to count down.
            (gx,) = torch.autograd.grad(
                y[0], x, create_graph=True, grad_outputs=grad_output
            )
            return gx

        x = torch.rand(100, 16, 32, 32, requires_grad=True)
        target = torch.rand(1)
        mod = Model()
        args = [mod, x, target]
        grad_output = torch.tensor(1.0, requires_grad=True)
        compiled_f1 = torch.compile(backend="aot_eager")(grad_with_create_graph)
        model_instance = compiled_f1
        with profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=True,
        ) as kineto_prof:
            model_instance(*args)
        bwd_set = set()
        prof_str = "SeqNr|Thread|FwdThread|Name\n"
        for event in kineto_prof.events():
            if event.sequence_nr >= 0:
                prof_str = (
                    prof_str + f"{event.sequence_nr}|{event.thread}"
                    f"|{event.fwd_thread}|{event.name}|\n"
                )
                if re.search(r"Backward[01]", event.name):
                    bwd_set.add(event.sequence_nr)
        self.assertTrue(len(bwd_set), 13)

    def test_aot_grad_mode_mutation(self):
        for compiler in ["aot_eager", "inductor"]:

            def f(x):
                y = x * x
                torch.set_grad_enabled(False)
                return y.clone(), y

            f_compiled = torch.compile(f, backend=compiler, fullgraph=True)

            torch.set_grad_enabled(True)
            x = torch.ones(3, requires_grad=True) * 3
            y_ref = f(x)
            self.assertEqual(torch.is_grad_enabled(), False)
            torch.set_grad_enabled(True)
            y = f_compiled(x)
            self.assertEqual(torch.is_grad_enabled(), False)
            torch.set_grad_enabled(True)
            self.assertEqual(y_ref, y)

            self.assertIsNone(y_ref[0].grad_fn)
            self.assertIsNone(y[0].grad_fn)

            self.assertIsNotNone(y_ref[1].grad_fn)
            self.assertIsNotNone(y[1].grad_fn)

            # Check that the grad computed for the inputs, given the input, is the same
            # The tangent to `y[0]`, which has grad_required=False, is irrelevant
            self.assertEqual(
                sum(y_ref[1].grad_fn(torch.tensor([-1.0, 2.0, 0.0]))),
                sum(
                    x
                    for x in y[1].grad_fn.apply(None, torch.tensor([-1.0, 2.0, 0.0]))
                    if x is not None
                ),
            )

    def test_aot_autograd_raises_invalid_leaf_set(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            x.set_(torch.ones(2))

        # We still want to make sure that this raises
        x = torch.ones(2, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError, "is being used in an in-place operation"
        ):
            f(x)

    def test_aot_autograd_expand_mutation_functionalizes(self):
        def fn(x):
            y = x.expand(3, *x.shape)
            y[0, 0].add_(5)
            return y

        opt_fn = torch.compile(fn, backend="aot_eager")

        x = torch.arange(6)
        x_opt = x.detach().clone()
        self.assertEqual(fn(x), opt_fn(x_opt))
        self.assertEqual(x, x_opt)

    def test_aot_autograd_expand_mutation_backwards(self):
        def fn(x, z):
            y = x.expand(3, *x.shape)
            y[1, 1].mul_(5)
            ret = y * z
            return ret

        opt_fn = torch.compile(fn, backend="aot_eager")

        x = torch.arange(6, dtype=torch.float)
        z = x.detach().clone()
        x_opt = x.detach().clone()
        z_opt = x.detach().clone()

        z.requires_grad = True
        z_opt.requires_grad = True

        res = fn(x, z)
        opt_res = opt_fn(x_opt, z_opt)

        self.assertEqual(res, opt_res)

        res.sum().backward()
        opt_res.sum().backward()

        self.assertEqual(x, x_opt)
        self.assertEqual(z.grad, z_opt.grad)

    def test_data_ptr_access_copy(self):
        import torch._functorch.config as _config

        with _config.patch(fake_tensor_allow_unsafe_data_ptr_access=False):
            with FakeTensorMode():
                x = torch.randn(3)
                y = copy.copy(x)
        self.assertEqual(y.shape, x.shape)

    def test_data_ptr_access_fails_in_forward(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo_data_ptr_forward", "(Tensor x) -> Tensor", lib=lib
            )

            @torch.library.impl(
                "mylib::foo_data_ptr_forward", "CompositeImplicitAutograd", lib=lib
            )
            def _(x):
                x.data_ptr()
                return x.clone()

            x = torch.randn(3)

            def data_ptr_graph_input(x):
                r0 = torch.ops.mylib.foo_data_ptr_forward(x)
                return r0

            def data_ptr_graph_intermediate(x):
                y = x.clone()
                r0 = torch.ops.mylib.foo_data_ptr_forward(y)
                return r0

            tests = [data_ptr_graph_input, data_ptr_graph_intermediate]

            def ctx():
                return self.assertRaisesRegex(
                    RuntimeError, "Cannot access data pointer"
                )

            for f in tests:
                with ctx():
                    make_fx(f, tracing_mode="fake")(x)
                with ctx():
                    make_fx(f, tracing_mode="symbolic")(x)
                with ctx():
                    torch.compile(f, backend="eager", fullgraph=True)(x)

    def test_data_ptr_access_fails_in_backward(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo_data_ptr_backward", "(Tensor x) -> Tensor", lib=lib
            )

            backward_called = False

            class Foo(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    return x.clone()

                @staticmethod
                def backward(ctx, grad):
                    nonlocal backward_called
                    backward_called = True
                    grad.data_ptr()
                    return grad.clone()

            @torch.library.impl(
                "mylib::foo_data_ptr_backward", "CompositeImplicitAutograd", lib=lib
            )
            def _(x):
                return Foo.apply(x)

            def f(x):
                return torch.ops.mylib.foo_data_ptr_backward(x)

            x = torch.randn(3, requires_grad=True)
            with self.assertRaisesRegex(RuntimeError, "Cannot access data pointer"):
                torch.compile(f, backend="aot_eager", fullgraph=True)(x)
            self.assertTrue(backward_called)

    # We don't know how to catch multiple mutations to the same memory location
    @unittest.expectedFailure
    def test_aot_autograd_expand_mutation_error(self):
        def fn(x):
            y = x.expand(3, *x.shape)
            y[0:3, 0].add_(5)
            return y

        opt_fn = torch.compile(fn, backend="aot_eager")

        x = torch.arange(6)
        x_opt = x.detach().clone()
        with self.assertRaises(Exception):
            fn(x)
        with self.assertRaises(Exception):
            opt_fn(x_opt)

    @torch._functorch.config.patch(donated_buffer=True)
    def test_donated_buffer1(self):
        logger_name = "torch._functorch._aot_autograd.graph_compile"

        @torch.compile()  # noqa: UNSPECIFIED_BACKEND
        def relu(x):
            return torch.nn.functional.relu(x)

        with self.assertLogs(logger_name, level="INFO") as captured:
            relu(torch.rand([3, 3], requires_grad=True)).sum().backward()

        if is_dynamic_shape_test(self._testMethodName):
            # an extra symint exists
            expected_msg = "bw_donated_idxs=[1]"
        else:
            expected_msg = "bw_donated_idxs=[0]"

        # le is a donated buffer from relu
        FileCheck().check(expected_msg).run("\n".join(captured.output))

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer2(self):
        logger_name = "torch._functorch._aot_autograd.graph_compile"

        # we will reuse the graph for g across f1 and f2
        @torch.compile()  # noqa: UNSPECIFIED_BACKEND
        def g(activation, param2):
            return torch.matmul(activation, param2)

        def f(inp, param1, param2):
            activation = inp + param1
            return g(activation, param2)

        inp = torch.ones(4, 4)
        param1 = torch.ones(4, 4, requires_grad=True)
        param2 = torch.ones(4, 4, requires_grad=True)

        with self.assertLogs(logger_name, level="INFO") as captured:
            f(inp, param1, param2).sum().backward()

        FileCheck().check("bw_donated_idxs=[]").run("\n".join(captured.output))

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer3(self):
        logger_name = "torch._functorch._aot_autograd.graph_compile"

        # we will reuse the graph for g across f1 and f2
        @torch.compile()  # noqa: UNSPECIFIED_BACKEND
        def g(activation, param2):
            return torch.matmul(activation, param2)

        def f(inp, param1, param2):
            # exp saves it output (the activation) for bw
            activation = torch.exp(inp + param1)
            return g(activation, param2)

        inp = torch.ones(4, 4)
        param1 = torch.ones(4, 4, requires_grad=True)
        param2 = torch.ones(4, 4, requires_grad=True)

        with self.assertLogs(logger_name, level="INFO") as captured:
            f(inp, param1, param2).sum().backward()

        FileCheck().check("bw_donated_idxs=[]").run("\n".join(captured.output))

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer4(self):
        logger_name = "torch._functorch._aot_autograd.graph_compile"

        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros([2, 2]))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.relu(x) + self.param

        mod = Mod()
        mod = torch.compile(mod)  # noqa: UNSPECIFIED_BACKEND

        inp = torch.ones([2, 2], requires_grad=True)

        with self.assertLogs(logger_name, level="INFO") as captured:
            mod(inp).sum().backward()

        # Forward graph:
        #   %primals_1 : [num_users=1] = placeholder[target=primals_1]
        #   %primals_2 : [num_users=1] = placeholder[target=primals_2]
        #   %relu : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%primals_2,), kwargs = {})
        #   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu, %primals_1), kwargs = {})
        #   %le : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
        #   return [add, le]
        #
        # `le` is a donated buffer
        FileCheck().check("bw_donated_idxs=[0]").run("\n".join(captured.output))

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer5(self):
        logger_name = "torch._functorch._aot_autograd.graph_compile"

        @torch.compile()  # noqa: UNSPECIFIED_BACKEND
        def f(x, z):
            y = x.view(2, 3)
            z = torch.nn.functional.relu(z)
            return torch.mm(y, x) + z

        inp = [
            torch.rand([3, 2], requires_grad=True),
            torch.rand([2, 2], requires_grad=True),
        ]

        with self.assertLogs(logger_name, level="INFO") as captured:
            f(*inp).sum().backward()

        # Forward graph:
        #   %primals_1 : [num_users=3] = placeholder[target=primals_1]
        #   %primals_2 : [num_users=1] = placeholder[target=primals_2]
        #   %view : [num_users=1] = call_function[target=torch.ops.aten.view.default](args = (%primals_1, [2, 3]), kwargs = {})
        #   %relu : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%primals_2,), kwargs = {})
        #   %mm : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view, %primals_1), kwargs = {})
        #   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mm, %relu), kwargs = {})
        #   %le : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
        #   return [add, primals_1, le]
        #
        if is_dynamic_shape_test(self._testMethodName):
            # an extra symint exists before the saved tensors
            expected_msg = "bw_donated_idxs=[2]"
        else:
            expected_msg = "bw_donated_idxs=[1]"

        # `le` is a donated buffer but primals_1 is not.
        FileCheck().check(expected_msg).run("\n".join(captured.output))

    @torch._functorch.config.patch("donated_buffer", True)
    @torch._dynamo.config.patch("graph_break_on_nn_param_ctor", False)
    def test_donated_buffer6(self):
        if is_dynamic_shape_test(self._testMethodName):
            # parameters should not be dynamic shape
            # torch._dynamo.exc.Unsupported: Parameter not python_constant:
            #    SymNodeVariable() is not a constant
            return

        logger_name = "torch._functorch._aot_autograd.graph_compile"

        def fn(x):
            p = torch.nn.Parameter(x + 123)
            return p, p.sin()

        opt = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        x = torch.randn(16)

        with self.assertLogs(logger_name, level="INFO") as captured:
            p, r = opt(x)
            r.sum().backward()

        FileCheck().check("bw_donated_idxs=[]").run("\n".join(captured.output))

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer_with_retain_or_create_graph1(self):
        # Gives non-empty bw_donated_idxs
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros([3, 3]))

            def forward(self, x):
                return torch.nn.functional.relu(x) + self.param

        inp = torch.randn(3, 3, requires_grad=True)

        mod = torch.compile(Mod())  # noqa: UNSPECIFIED_BACKEND
        for _ in range(5):
            mod(inp).sum().backward()

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer_with_retain_or_create_graph2(self):
        # Gives non-empty bw_donated_idxs
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros([3, 3]))

            def forward(self, x):
                return torch.nn.functional.relu(x) + self.param

        inp = torch.randn(3, 3, requires_grad=True)

        mod = torch.compile(Mod())  # noqa: UNSPECIFIED_BACKEND
        out = mod(inp).sum()
        for _ in range(5):
            out.backward(retain_graph=True)
        out.backward()

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer_with_retain_or_create_graph3(self):
        # Gives non-empty bw_donated_idxs
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros([3, 3]))

            def forward(self, x):
                return torch.nn.functional.relu(x) + self.param

        inp = torch.randn(3, 3, requires_grad=True)

        mod = torch.compile(Mod())  # noqa: UNSPECIFIED_BACKEND
        mod(inp).sum().backward(create_graph=True)
        out = mod(inp).sum()
        for _ in range(5):
            out.backward(retain_graph=True)
        out.backward()

    def test_autograd_function_tangent_mutation(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone(), x.clone()

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad1.copy_(grad2)

        def f(x):
            return Foo.apply(x)

        x = torch.randn(4, requires_grad=True)
        x_ref = x.clone().detach().requires_grad_()

        out_ref = f(x_ref)
        out = torch.compile(f, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(out_ref, out)
        self.assertEqual(x_ref, x)

        (out[0] + out[1]).sum().backward()
        (out_ref[0] + out_ref[1]).sum().backward()

        self.assertEqual(x_ref.grad, x.grad)

    @torch._functorch.config.patch("donated_buffer", True)
    def test_donated_buffer_with_retain_or_create_graph4(self):
        # Gives non-empty bw_donated_idxs
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros([3, 3]))

            def forward(self, x):
                return torch.nn.functional.relu(x) + self.param

        inp = torch.randn(3, 3, requires_grad=True)

        mod = torch.compile(Mod())  # noqa: UNSPECIFIED_BACKEND
        mod(inp).sum().backward()
        out = mod(inp).sum()
        with self.assertRaisesRegex(
            RuntimeError,
            r"This backward function was compiled with non-empty donated "
            r"buffers which requires create_graph=False and retain_graph=False. "
            r"Please keep backward\(create_graph=False, retain_graph=False\) "
            r"across all backward\(\) function calls, or set "
            r"torch._functorch.config.donated_buffer=False to disable "
            r"donated buffer.",
        ):
            out.backward(retain_graph=True)

    def _get_guard_failure_on_overlapping_view_inputs(self, f, argsfn1, argsfn2):
        # Compile and run f twice, using the arguments generated by argsfn1 and argsfn2.
        #
        # This function expects that the second argument set will trigger a recompilation,
        # which shall be returned in the end.

        guard_failure = []

        def guard_fail_fn(failure):
            nonlocal guard_failure
            guard_failure.append(failure[0])

        input = torch.ones(20)
        opt_input = input.clone().detach()

        opt_f = torch._dynamo.optimize(
            "aot_eager", dynamic=True, guard_fail_fn=guard_fail_fn
        )(f)

        out0 = f(*argsfn1(input))
        opt_out0 = opt_f(*argsfn1(opt_input))
        self.assertEqual(out0, opt_out0)

        out1 = f(*argsfn2(input))
        opt_out1 = opt_f(*argsfn2(opt_input))
        self.assertEqual(out1, opt_out1)

        # Check that we only have one instance of guard failure, and that it is due to
        # the overlapping state not matching.
        self.assertEqual(len(guard_failure), 1)
        return guard_failure[0]

    def test_inputs_overlapping_with_mutation_recompile(self):
        # Check that the overlap guard actually fails when we run the second time with
        # args that have no storage overlap.

        def f(*args):
            for a in args:
                a.add_(1)
            return args[0]

        def overlapping_args(x):
            return x[:5], x[7:13], x[9:]

        def non_overlapping_args(x):
            return x[:5], x[7:13], x[13:15]

        guard_failure = self._get_guard_failure_on_overlapping_view_inputs(
            f, overlapping_args, non_overlapping_args
        )
        self.assertExpectedInline(
            guard_failure,
            """0/0: ___check_storage_overlap_partition([args[0], args[1], args[2]], ((1, 2),), ((0, 1, 2),))""",
        )

    def test_different_inputs_overlapping_set_with_mutation(self):
        # Check that the overlap guard actually fails when we run the second time with
        # arguments whose overlapping set is a superset of the set of arguments used in
        # the first time.

        def f(a, b, c, d):
            a.mul_(2)
            return a + b + c + d

        def a_b_overlapping_args(x):
            return x[:5], x[4:9], x[10:15], x[15:]

        def a_b_c_overlapping_args(x):
            return x[:5], x[4:9], x[8:13], x[15:]

        guard_failure = self._get_guard_failure_on_overlapping_view_inputs(
            f, a_b_overlapping_args, a_b_c_overlapping_args
        )
        self.assertExpectedInline(
            guard_failure,
            """0/0: ___check_storage_overlap_partition([a, b, c, d], ((0, 1),), ((0, 1, 2, 3),))""",
        )

    def test_inputs_overlapping_with_mutation_member_on_other_storage(self):
        # The compiled graph rebuilds every view of the storage, overlapping or
        # not, from one synthetic base, so moving any of them to another storage
        # must recompile, even to a range that doesn't intersect the others.
        def f(a, b, c, d):
            a.mul_(2)
            return a + b + c + d

        def args(x, y, c_on_y):
            return x[:5], x[4:9], y[10:15] if c_on_y else x[10:15], x[15:]

        failures = []
        opt_f = torch._dynamo.optimize(
            "aot_eager", dynamic=True, guard_fail_fn=lambda f: failures.append(f[0])
        )(f)
        for c_on_y in (False, True):
            x, y = torch.arange(20.0), torch.arange(20.0) + 100
            expected = f(*args(x.clone(), y.clone(), c_on_y))
            self.assertEqual(opt_f(*args(x, y, c_on_y)), expected)
        self.assertEqual(len(failures), 1)
        self.assertExpectedInline(
            failures[0],
            """0/0: ___check_storage_overlap_partition([a, b, c, d], ((0, 1),), ((0, 1, 2, 3),))""",
        )

    def test_storage_overlap_partition_guard_killswitch(self):
        # With the killswitch off, the older StorageOverlap guard still catches
        # the change in overlap.
        def f(*args):
            for a in args:
                a.add_(1)
            return args[0]

        def overlapping_args(x):
            return x[:5], x[7:13], x[9:]

        def non_overlapping_args(x):
            return x[:5], x[7:13], x[13:15]

        knob = "pytorch/compiler:aot_autograd_storage_overlap_partition_guard"
        with patch(
            "torch._utils_internal.justknobs_check",
            side_effect=lambda name, default=True: default and name != knob,
        ):
            guard_failure = self._get_guard_failure_on_overlapping_view_inputs(
                f, overlapping_args, non_overlapping_args
            )
        self.assertExpectedInline(
            guard_failure,
            """0/0: check_overlapping(overlapping=[args[1], args[2]], non_overlapping=[args[0]])""",
        )

    def _test_storage_overlap_partition_guards(
        self, f, argsfn, *, expect_partition_guard
    ):
        # Compile f with aot_eager backend, and run it with the argument set returned by
        # argsfn function. Meanwhile, keep track of the AOTAutograd guards.

        compiler = _AOTGuardCapture()

        input = torch.arange(20)
        opt_input = input.clone().detach()

        out = f(*argsfn(input))
        opt_out = torch.compile(f, backend=compiler, dynamic=True)(*argsfn(opt_input))
        self.assertEqual(out, opt_out)

        self.assertEqual(compiler.counter.frame_count, 1)

        # The original same-storage StorageOverlap guard should not be emitted.
        for g in compiler.guards:
            self.assertNotIsInstance(g, StorageOverlap)
        self.assertEqual(
            len(compiler.partition_guards()), 1 if expect_partition_guard else 0
        )

    def test_no_storage_overlap_guards_no_mutation(self):
        def f(a, b):
            return a + b

        def overlapping_args(input):
            return input[:10], input[5:15]

        self._test_storage_overlap_partition_guards(
            f, overlapping_args, expect_partition_guard=False
        )

    def test_storage_overlap_partition_guard_no_aliasing(self):
        def f(a, b):
            a.add_(1)
            b.add_(1)
            return a

        def non_overlapping_args(input):
            return input[:10], torch.arange(20)[5:15]

        self._test_storage_overlap_partition_guards(
            f, non_overlapping_args, expect_partition_guard=True
        )

    @patch(
        "torch._functorch._aot_autograd.input_output_analysis.is_fbcode",
        return_value=True,
    )
    def test_large_dynamic_aliases_fall_back_before_partition_scan(self, _):
        def f(inputs):
            torch._foreach_add_(inputs, 1)
            return inputs[0]

        inputs = list(torch.zeros(401, 4).unbind())
        compiled = torch.compile(f, backend="aot_eager", dynamic=True, fullgraph=True)
        knob = "pytorch/compiler:aliased_inputs_with_mutation_and_dyn_shapes_killswitch"
        with (
            patch(
                "torch._utils_internal.justknobs_check",
                side_effect=lambda name, default=True: name == knob or default,
            ),
            patch(
                "torch._functorch._aot_autograd.input_output_analysis._storage_overlap_partition",
                side_effect=AssertionError("partition scan ran before alias fallback"),
            ) as partition_scan,
            self.assertRaisesRegex(Unsupported, "401 dynamic, aliased/mutated inputs"),
        ):
            compiled(inputs)

        partition_scan.assert_not_called()

    @parametrize("dynamic", [False, True])
    @parametrize("first_call", ["different_storage", "same_storage_no_overlap"])
    def test_input_mutation_storage_overlap_recompiles(self, dynamic, first_call):
        def f(x, y):
            x.mul_(2)
            return x + y

        compiler = CompileCounterWithBackend("aot_eager")
        opt_f = torch.compile(f, backend=compiler, dynamic=dynamic)

        # First call compiles under the assumption that the mutated input does
        # not overlap any other input.
        if first_call == "different_storage":
            opt_f(torch.ones(4), torch.ones(4))
        else:
            base = torch.ones(8)
            opt_f(base[:4], base[4:8])

        base = torch.ones(8)
        opt_out = opt_f(base[:4], base[2:6])

        base_ref = torch.ones(8)
        ref_out = f(base_ref[:4], base_ref[2:6])

        self.assertEqual(opt_out, ref_out)
        self.assertEqual(base, base_ref)
        self.assertEqual(compiler.frame_count, 2)
        (failure,) = guard_failures[f.__code__]
        self.assertIn("___check_storage_overlap_partition", failure)

    @parametrize("tiled", [False, True])
    @torch.no_grad()
    def test_foreach_input_mutation_storage_overlap_recompiles(self, tiled):
        def step(params, buffers):
            torch._foreach_add_(params, buffers)

        def make_inputs(reverse, overlap):
            storage = torch.arange(72, dtype=torch.float64)
            if tiled:
                grid = storage.view(6, 12)
                buffers = tuple(
                    grid[row : row + 2, col : col + 2]
                    for row in range(0, 6, 2)
                    for col in range(0, 12, 4)
                )
            else:
                buffers = tuple(slot[:4].view(2, 2) for slot in storage.split(8))
            if reverse:
                buffers = buffers[::-1]
            params = [
                torch.empty_strided(
                    buffer.shape, buffer.stride(), dtype=storage.dtype
                ).zero_()
                for buffer in buffers
            ]
            columns = torch.zeros(2, 4, dtype=storage.dtype)
            params[1], params[2] = columns[:, :2], columns[:, 2:]
            if overlap:
                params[0] = buffers[0].view_as(buffers[0])
            return tuple(params), buffers, storage

        counter = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(step, backend=counter, fullgraph=True, dynamic=False)
        for reverse, overlap in ((False, False), (True, False), (True, True)):
            eager = make_inputs(reverse, overlap)
            actual = make_inputs(reverse, overlap)
            for _ in range(2):
                step(*eager[:2])
                compiled(*actual[:2])
                self.assertEqual(actual, eager)
                self.assertEqual(counter.frame_count, 2 if overlap else 1)

        failures = guard_failures[step.__code__]
        self.assertEqual(len(failures), 1)
        self.assertRegex(
            failures[0], r"___check_storage_overlap_partition\(.*\], \(\), \(.*\)\)"
        )

    @parametrize("dynamic", [False, True])
    @parametrize("first_aliased", [False, True])
    def test_input_mutation_in_bw_storage_overlap(self, dynamic, first_aliased):
        # buf is mutated only in the backward, so synthetic bases (decided
        # from forward mutations) must still account for y aliasing buf.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf, y):
                ctx.save_for_backward(buf, y)
                return x * 2

            @staticmethod
            def backward(ctx, g):
                buf, y = ctx.saved_tensors
                before = y * 1
                buf.add_(1)
                return g * 2 + (y - before), None, None

        def f(x, buf, y):
            return Fn.apply(x, buf, y)

        def run(fn, aliased):
            x = torch.ones(4, requires_grad=True)
            buf = torch.zeros(4)
            y = buf.view(-1) if aliased else torch.zeros(4)
            fn(x, buf, y).sum().backward()
            return x.grad, buf

        compiler = CompileCounterWithBackend("aot_eager")
        opt_f = torch.compile(f, backend=compiler, dynamic=dynamic)
        for aliased in (first_aliased, not first_aliased):
            self.assertEqual(run(opt_f, aliased), run(f, aliased))
        self.assertEqual(compiler.frame_count, 2)
        (failure,) = guard_failures[f.__code__]
        self.assertIn("___check_storage_overlap_partition", failure)

    @parametrize("forward_mutation", [False, True])
    def test_input_mutation_in_bw_storage_overlap_with_set_(self, forward_mutation):
        # The joint trace applies set_() to the fake inputs, making p alias q.
        # The overlap guard, whether it comes from merge_view_inputs (forward
        # mutation of a) or from buf's backward mutation, must describe the
        # inputs as they were before tracing, or it fails on its own frame.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf, y):
                ctx.save_for_backward(buf)
                return x * 2 + y.sum()

            @staticmethod
            def backward(ctx, g):
                (buf,) = ctx.saved_tensors
                buf.add_(1)
                return g * 2, None, None

        def f(x, a, buf, y, p, q):
            if forward_mutation:
                a.add_(1)
            torch.ops.aten.set_.source_Tensor(p, q)
            return Fn.apply(x, buf, y) + p.sum()

        def make_inputs():
            buf = torch.zeros(4)
            x = torch.ones(4, requires_grad=True)
            return x, torch.zeros(4), buf, buf.view(-1), torch.zeros(4), torch.ones(4)

        compiler = _AOTGuardCapture()
        opt_f = torch.compile(f, backend=compiler, fullgraph=True)
        for _ in range(2):
            ref_args, args = make_inputs(), make_inputs()
            f(*ref_args).sum().backward()
            opt_f(*args).sum().backward()
            self.assertEqual(ref_args, args)
            self.assertEqual(ref_args[0].grad, args[0].grad)
        self.assertEqual(compiler.counter.frame_count, 1)
        self.assertEqual(len(compiler.partition_guards()), 1)

    def test_input_mutation_in_bw_retrace_only_for_synthetic_base(self):
        # buf.detach() overlaps buf but can't get a synthetic base, so there is
        # no retrace and the graph matches the one for disjoint inputs, down to
        # static_input_indices (which the first trace shifts for the effect
        # token of torch.linalg.inv). buf.view(-1) gets a synthetic base, so it
        # is retraced.
        from torch._dynamo.backends.common import aot_autograd

        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf, y):
                ctx.save_for_backward(buf)
                return x * 2 + y.sum()

            @staticmethod
            def backward(ctx, g):
                (buf,) = ctx.saved_tensors
                buf.add_(1)
                return g * 2, None, None

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(4))

            def forward(self, x, buf, y, m):
                return Fn.apply(x * self.w, buf, y) + torch.linalg.inv(m).sum()

        static_input_indices = []

        def fw_compiler(gm, example_inputs):
            fw_metadata = TracingContext.get().fw_metadata
            static_input_indices.append(list(fw_metadata.static_input_indices))
            return gm

        backend = aot_autograd(fw_compiler=fw_compiler, bw_compiler=lambda gm, _: gm)
        retraces = []
        for aliasing in ("disjoint", "detach", "view"):
            torch._dynamo.reset()
            counters.clear()
            buf = torch.zeros(4)
            if aliasing == "disjoint":
                y = torch.zeros(4)
            elif aliasing == "detach":
                y = buf.detach()
            else:
                y = buf.view(-1)
            x = torch.ones(4, requires_grad=True)
            logger = "torch._functorch._aot_autograd.graph_compile"
            with self.assertLogs(logger, level="DEBUG") as logs:
                torch.compile(M(), backend=backend)(x, buf, y, torch.eye(2) * 2)
            retraces.append(counters["aot_autograd"]["backward_mutation_retrace"])
            if aliasing == "detach":
                self.assertTrue(any("stay separate" in m for m in logs.output))
            elif aliasing == "view":
                self.assertTrue(any("retracing" in m for m in logs.output))
        self.assertEqual(retraces, [0, 0, 1])
        self.assertEqual(static_input_indices[1], static_input_indices[0])

    @parametrize("bw_mutation", [False, True])
    def test_input_mutation_in_bw_unbacked_aliased_inputs(self, bw_mutation):
        # Unbacked sizes make the overlap of buf and y undecidable, which must
        # not fail the compile of a training graph: it gets no backward-mutation
        # guard and no retrace, as before backward mutations were handled.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf):
                ctx.save_for_backward(buf)
                return x * 2

            @staticmethod
            def backward(ctx, g):
                (buf,) = ctx.saved_tensors
                if bw_mutation:
                    buf.add_(1)
                return g * 2, None

        def f(x, buf, y):
            return Fn.apply(x, buf).sum() + y.sum()

        def make_inputs():
            buf = torch.zeros(10)
            y = buf[2:]
            torch._dynamo.decorators.mark_unbacked(buf, 0)
            torch._dynamo.decorators.mark_unbacked(y, 0)
            return torch.ones(4, requires_grad=True), buf, y

        ref_args, args = make_inputs(), make_inputs()
        compiler = _AOTGuardCapture()
        counters.clear()
        f(*ref_args).backward()
        torch.compile(f, backend=compiler, fullgraph=True)(*args).backward()
        self.assertEqual(ref_args, args)
        self.assertEqual(ref_args[0].grad, args[0].grad)
        self.assertEqual(compiler.partition_guards(), [])
        self.assertEqual(counters["aot_autograd"]["backward_mutation_retrace"], 0)

    def test_input_mutation_storage_overlap_full_view_recompiles(self):
        def f(field, indices, gain, workspace):
            torch.index_select(field, 0, indices, out=workspace)
            workspace.mul_(gain)
            field.index_copy_(0, indices, workspace)

        torch._dynamo.reset()
        compiler = CompileCounterWithBackend("aot_eager")
        opt_f = torch.compile(
            f,
            backend=compiler,
            fullgraph=True,
            dynamic=False,
        )

        indices = torch.tensor([0, 2, 4], dtype=torch.int64)

        field = torch.arange(1, 7, dtype=torch.float64)
        gain = torch.tensor([2, 3, 4], dtype=torch.float64)
        workspace = torch.full((3,), -1.0, dtype=torch.float64)

        ref_field = field.clone()
        ref_workspace = workspace.clone()
        f(ref_field, indices, gain, ref_workspace)
        opt_f(field, indices, gain, workspace)

        self.assertEqual(field, ref_field)
        self.assertEqual(workspace, ref_workspace)
        self.assertEqual(compiler.frame_count, 1)

        field = torch.arange(1, 7, dtype=torch.float64)
        alias_base = torch.tensor([2, 3, 4], dtype=torch.float64)
        gain = alias_base[:]
        workspace = alias_base[:]

        ref_field = field.clone()
        ref_base = alias_base.clone()
        ref_gain = ref_base[:]
        ref_workspace = ref_base[:]

        self.assertIsNot(gain, workspace)
        self.assertEqual(gain.data_ptr(), workspace.data_ptr())

        f(ref_field, indices, ref_gain, ref_workspace)
        opt_f(field, indices, gain, workspace)

        self.assertEqual(field, ref_field)
        self.assertEqual(alias_base, ref_base)
        self.assertEqual(compiler.frame_count, 2)
        (failure,) = guard_failures[f.__code__]
        self.assertIn("___check_storage_overlap_partition", failure)

    def test_input_mutation_storage_overlap_uses_single_partition_guard(self):
        # One relational guard covers all the inputs, rather than one per input.
        def f(x, *others):
            x.add_(1)
            return x + sum(others)

        compiler = _AOTGuardCapture()
        args = [torch.ones(4) for _ in range(6)]
        # Inputs on separate storages can't overlap, so the scan is skipped.
        with patch(
            "torch._functorch._aot_autograd.input_output_analysis._storage_overlap_partition"
        ) as partition_scan:
            torch.compile(f, backend=compiler)(*args)
        partition_scan.assert_not_called()

        partition_guards = compiler.partition_guards()
        self.assertEqual(len(partition_guards), 1)
        self.assertEqual(partition_guards[0].overlapping_indices, ())
        self.assertEqual(len(partition_guards[0].input_sources), len(args))

    # Under dynamic shapes, every new lr recompiles, with or without the
    # partition guard.
    @expectedFailureDynamic
    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        specialize_float=False,
    )
    def test_input_mutation_storage_overlap_allows_runtime_scalar_inputs(self):
        # With specialize_float=False, the second compile makes lr a graph input
        # with a source, and the partition guard must accept the float that L['lr']
        # holds at runtime rather than recompile on every call.
        def scaling_step(update, dummy_tensor, lr):
            dummy_tensor.mul_(0.5 * lr)

            r, c = update.size(-2), update.size(-1)
            scaling_factor = max(1, r / c) ** 0.5
            update.mul_(scaling_factor * lr)

            return update

        compiler = _AOTGuardCapture()
        compiled = torch.compile(scaling_step, backend=compiler, fullgraph=True)
        base_update = torch.randn(128, 128)
        base_dummy = torch.randn(324, 64)

        for i in range(8):
            lr = 1e-4 * (i + 1)
            self.assertEqual(
                compiled(base_update.clone(), base_dummy.clone(), lr),
                scaling_step(base_update.clone(), base_dummy.clone(), lr),
            )

        self.assertEqual(compiler.counter.frame_count, 2)
        (partition_guard,) = compiler.partition_guards()
        self.assertIn("L['lr']", {s.name for s in partition_guard.input_sources})

    def test_input_mutation_storage_overlap_with_module_buffer_recompiles(self):
        class Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buffer", torch.ones(4))

            def forward(self, x):
                x.add_(1)
                return x + self.buffer

        mod = Module()
        compiler = CompileCounterWithBackend("aot_eager")
        opt_mod = torch.compile(mod, backend=compiler)

        opt_mod(torch.zeros(4))
        opt_out = opt_mod(mod.buffer[:])

        ref_mod = Module()
        ref_mod(torch.zeros(4))
        ref_out = ref_mod(ref_mod.buffer[:])

        self.assertEqual(opt_out, ref_out)
        self.assertEqual(mod.buffer, ref_mod.buffer)
        self.assertEqual(compiler.frame_count, 2)
        (failure,) = guard_failures[Module.forward.__code__]
        self.assertIn("___check_storage_overlap_partition", failure)

    def test_input_mutation_storage_overlap_guards_assume_constant_result_tensor(self):
        # get_const()'s result reaches AOTAutograd as an input with a ConstantSource.
        @torch._dynamo.assume_constant_result
        def get_const():
            return torch.ones(4)

        def f(x, y, index, src):
            x.index_copy_(0, index, src)
            return x + y + get_const()

        compiler = _AOTGuardCapture()
        opt_f = torch.compile(f, backend=compiler, fullgraph=True)
        index, src = torch.tensor([0, 2]), torch.ones(2)

        x, x_ref, y = torch.zeros(4), torch.zeros(4), torch.ones(4)
        self.assertEqual(opt_f(x, y, index, src), f(x_ref, y, index, src))
        self.assertEqual(x, x_ref)

        partition_guards = compiler.partition_guards()
        self.assertEqual(len(partition_guards), 1)
        names = {source.name for source in partition_guards[0].input_sources}
        const_names = {name for name in names if name.startswith("G['get_const_")}
        self.assertEqual(len(const_names), 1)
        self.assertEqual(
            names - const_names, {"L['x']", "L['y']", "L['index']", "L['src']"}
        )

    def test_input_mutation_storage_overlap_skips_dynamo_created_inputs(self):
        # nn.Parameter(x) and random.random() become graph inputs whose sources
        # (SyntheticLocalSource, RandomValueSource) guards can't read.
        def f(x, y):
            p = torch.nn.Parameter(x)
            y.add_(random.random())
            return p * y + x

        compiler = _AOTGuardCapture()
        x, y, y_ref = torch.randn(4), torch.zeros(4), torch.zeros(4)
        random.seed(0)
        out = torch.compile(f, backend=compiler)(x, y)
        random.seed(0)
        self.assertEqual(out, f(x, y_ref))
        self.assertEqual(y, y_ref)

        (partition_guard,) = compiler.partition_guards()
        names = {source.name for source in partition_guard.input_sources}
        self.assertEqual(names, {"L['x']", "L['y']"})

    def test_input_mutation_storage_overlap_guards_assume_constant_result_alias(self):
        const = torch.zeros(4)

        @torch._dynamo.assume_constant_result
        def get_const():
            return const

        def f(x, y):
            x.add_(1)
            return y + get_const()

        counter = CompileCounterWithBackend("aot_eager")
        opt_f = torch.compile(f, backend=counter, fullgraph=True)
        opt_f(torch.zeros(4), torch.zeros(4))

        out = opt_f(const, torch.zeros(4))
        const_after = const.clone()
        const.zero_()
        self.assertEqual(out, f(const, torch.zeros(4)))
        self.assertEqual(const_after, const)
        self.assertEqual(counter.frame_count, 2)

    def test_synthetic_base_storage_offset_guard(self):
        def f(x, y, c):
            x.add_(1)
            return y + c

        # With dynamic shapes, nonzero offsets are symbolic, so moving between
        # nonzero offsets (or from nonzero to zero) reuses the graph.
        cases = [
            ("full_to_partial", slice(0, 4), slice(0, 4), slice(0, 4), slice(2, 6), 2),
            ("partial_to_full", slice(0, 4), slice(2, 6), slice(0, 4), slice(0, 4), 1),
            ("shifted_both", slice(1, 5), slice(3, 7), slice(2, 6), slice(4, 8), 1),
        ]
        for dynamic in (False, True):
            for name, s1x, s1c, s2x, s2c, dynamic_frames in cases:
                with self.subTest(dynamic=dynamic, case=name):
                    torch._dynamo.reset()
                    cnt = CompileCounterWithBackend("aot_eager")
                    opt_f = torch.compile(
                        f, backend=cnt, fullgraph=True, dynamic=dynamic
                    )

                    b1 = torch.arange(10.0)
                    b1_ref = b1.clone()
                    out1 = opt_f(b1[s1x], torch.zeros(4), b1[s1c])
                    ref1 = f(b1_ref[s1x], torch.zeros(4), b1_ref[s1c])
                    self.assertEqual(out1, ref1)
                    self.assertEqual(b1, b1_ref)
                    self.assertEqual(cnt.frame_count, 1)

                    # Same overlap geometry should hit the compiled cache.
                    b1_again = torch.arange(10.0)
                    b1_again_ref = b1_again.clone()
                    out1_again = opt_f(b1_again[s1x], torch.zeros(4), b1_again[s1c])
                    ref1_again = f(b1_again_ref[s1x], torch.zeros(4), b1_again_ref[s1c])
                    self.assertEqual(out1_again, ref1_again)
                    self.assertEqual(b1_again, b1_again_ref)
                    self.assertEqual(cnt.frame_count, 1)

                    # Different overlap geometry must match eager results and mutations.
                    b2 = torch.arange(10.0)
                    b2_ref = b2.clone()
                    out2 = opt_f(b2[s2x], torch.zeros(4), b2[s2c])
                    ref2 = f(b2_ref[s2x], torch.zeros(4), b2_ref[s2c])
                    self.assertEqual(out2, ref2)
                    self.assertEqual(b2, b2_ref)
                    self.assertEqual(cnt.frame_count, dynamic_frames if dynamic else 2)

    def test_synthetic_base_storage_offset_guard_with_lifted_param(self):
        w = torch.full((4,), 10.0)
        torch._dynamo.mark_static_address(w, guard=True)

        def f(x, c):
            x.add_(1)
            return c + w

        torch._dynamo.reset()
        cnt = CompileCounterWithBackend("aot_eager")
        opt_f = torch.compile(f, backend=cnt, fullgraph=True)

        b1 = torch.arange(8.0)
        b1_ref = b1.clone()
        self.assertEqual(opt_f(b1[:4], b1[0:4]), f(b1_ref[:4], b1_ref[0:4]))
        self.assertEqual(b1, b1_ref)
        self.assertEqual(cnt.frame_count, 1)

        b2 = torch.arange(8.0)
        b2_ref = b2.clone()
        self.assertEqual(opt_f(b2[:4], b2[2:6]), f(b2_ref[:4], b2_ref[2:6]))
        self.assertEqual(b2, b2_ref)
        self.assertEqual(cnt.frame_count, 2)

    def test_synthetic_base_storage_offset_guard_inductor(self):
        from torch._dynamo.utils import counters
        from torch._inductor import config as inductor_config
        from torch._inductor.utils import fresh_cache

        def f(x, y, c):
            x.add_(1)
            return y + c

        with (
            fresh_cache(),
            inductor_config.patch("fx_graph_cache", True),
            torch._functorch.config.patch(
                enable_autograd_cache=True, strict_autograd_cache=True
            ),
        ):
            counters.clear()
            torch._dynamo.reset()
            opt_f = torch.compile(f, backend="inductor", fullgraph=True)

            b1 = torch.arange(8.0)
            b1_ref = b1.clone()
            self.assertEqual(
                opt_f(b1[:4], torch.zeros(4), b1[0:4]),
                f(b1_ref[:4], torch.zeros(4), b1_ref[0:4]),
            )
            self.assertEqual(b1, b1_ref)

            b2 = torch.arange(8.0)
            b2_ref = b2.clone()
            self.assertEqual(
                opt_f(b2[:4], torch.zeros(4), b2[2:6]),
                f(b2_ref[:4], torch.zeros(4), b2_ref[2:6]),
            )
            self.assertEqual(b2, b2_ref)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            # Reset Dynamo so the next calls load from AOTAutogradCache, and
            # verify the cached entry re-installs the STORAGE_OFFSET guard.
            torch._dynamo.reset()
            opt_f = torch.compile(f, backend="inductor", fullgraph=True)
            b1_hit = torch.arange(8.0)
            b1_hit_ref = b1_hit.clone()
            self.assertEqual(
                opt_f(b1_hit[:4], torch.zeros(4), b1_hit[0:4]),
                f(b1_hit_ref[:4], torch.zeros(4), b1_hit_ref[0:4]),
            )
            self.assertEqual(b1_hit, b1_hit_ref)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            b2_after_hit = torch.arange(8.0)
            b2_after_hit_ref = b2_after_hit.clone()
            self.assertEqual(
                opt_f(b2_after_hit[:4], torch.zeros(4), b2_after_hit[2:6]),
                f(b2_after_hit_ref[:4], torch.zeros(4), b2_after_hit_ref[2:6]),
            )
            self.assertEqual(b2_after_hit, b2_after_hit_ref)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 2)

    def test_inputs_overlapping_with_mutation_stress(self):
        # Stress test for the StorageOverlapPartition guard.
        #
        # Create 100 non-overlapping tensor views, and an extra one that overlaps with
        # the first 50 of them. Then, make sure that none of the produced ShapeEnv
        # guards came from the overlapping computation.

        def f(*args):
            for a in args:
                a.add_(1)
            return args[0]

        def overlapping_args(input):
            return (
                # 100 non-overlapping tensors of size 10.
                *input.split(10),
                # A tensor that overlaps with half of the tensors above.
                input[4:44],
            )

        class Compiler:
            def __init__(self):
                self.counter = CompileCounterWithBackend("aot_eager")

            def __call__(self, *args, **kwargs):
                self.compile_context = CompileContext.get()
                return self.counter(*args, **kwargs)

        compiler = Compiler()
        opt_f = torch.compile(f, backend=compiler, dynamic=True)

        input = torch.arange(1_000)
        opt_input = input.clone().detach()

        out0 = f(*overlapping_args(input))
        opt_out0 = opt_f(*overlapping_args(opt_input))
        self.assertEqual(out0, opt_out0)

        # Check that none of the produced ShapeEnv guards came from the overlap
        # analysis.
        shape_env_guards = compiler.compile_context.shape_env_guards
        for g in shape_env_guards:
            for fn in (
                "compute_overlapping_inputs",
                "_storage_overlap_partition",
                "add_input_mutation_storage_overlap_partition_guard",
            ):
                self.assertNotIn(fn, g)
        # Check that we have no more than 500 ShapeEnv guards.
        #
        # Note: this is an arbitrary number. So, we might have to change it in the future.
        # However, at the time this change was introduced, it went down from 15154 to 403.
        self.assertLess(len(shape_env_guards), 1000)

    # See # https://github.com/pytorch/pytorch/issues/164814
    def test_aot_autograd_stride_reconstruction_on_zero_dim_dynamic_shaped_tensor(
        self,
    ) -> None:
        def repro(sentinel: torch.Tensor, skip_squeeze: bool = False) -> torch.Tensor:
            x = torch.unique(torch.ones(1))
            x = torch.reshape(x, [1])
            if not skip_squeeze:
                x = torch.squeeze(x)  # 0-d tensor
            return x * sentinel

        # Grad required to trigger the issue (need to replay stride)
        sentinel = torch.tensor(1.0, requires_grad=True)
        eager_sq = repro(sentinel)
        comp_aot_sq = torch.compile(repro, backend="aot_eager", fullgraph=True)(
            sentinel
        )
        comp_ind_sq = torch.compile(repro, backend="inductor", fullgraph=True)(sentinel)
        self.assertEqual(eager_sq, comp_aot_sq)
        self.assertEqual(eager_sq, comp_ind_sq)
        self.assertEqual(eager_sq.stride(), comp_ind_sq.stride())

        # Now check semantics preserved when skipping squeeze
        eager_no_sq = repro(sentinel, skip_squeeze=True)
        comp_aot_no_sq = torch.compile(repro, backend="aot_eager", fullgraph=True)(
            sentinel, skip_squeeze=True
        )
        comp_ind_no_sq = torch.compile(repro, backend="inductor", fullgraph=True)(
            sentinel, skip_squeeze=True
        )
        self.assertEqual(eager_no_sq, comp_aot_no_sq)
        self.assertEqual(eager_no_sq, comp_ind_no_sq)
        self.assertEqual(eager_no_sq.stride(), comp_ind_no_sq.stride())

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_unbacked_activation_specialized_in_inductor(self):
        """Test compilation with unbacked operations like nonzero."""
        torch._dynamo.reset()

        def fuzzed_program(arg_0, sentinel):
            var_node_1 = arg_0
            var_node_5 = torch.full((1, 2), -66, dtype=torch.int32)
            var_node_6 = torch.full((1, 2), 77, dtype=torch.int64)
            var_node_4 = torch.ops.aten.add(var_node_5, var_node_6)
            var_node_7 = torch.full((1, 2), -64, dtype=torch.int32)
            var_node_3 = torch.ops.aten.mul(var_node_4, var_node_7)
            var_node_9 = torch.full((3, 4), False, dtype=torch.bool)
            var_node_8 = torch.nonzero(var_node_9)
            var_node_2 = torch.ops.aten.add(var_node_3, var_node_8)
            var_node_0 = torch.ops.aten.div(var_node_1, var_node_2)
            result = var_node_0 * sentinel
            if result.is_complex():
                result = result.real
            return result

        sentinel = torch.tensor(1.0, requires_grad=True)
        arg_0 = torch.randint(0, 3, (1, 2), dtype=torch.int64)
        args = (arg_0,) + (sentinel,)

        result_original = fuzzed_program(*args)

        compiled_program = torch.compile(fuzzed_program, fullgraph=True, dynamic=True)  # noqa: UNSPECIFIED_BACKEND
        result_compiled = compiled_program(*args)

        self.assertTrue(torch.allclose(result_original, result_compiled))

    def test_layer_norm_double_backward_dynamic_shapes(self):
        """
        Test that layer_norm with create_graph=True (double backward) works
        with dynamic shapes without recompilations.

        This tests the fix for layer_norm_double_backward to use SymInt properly
        so that dynamic batch sizes don't cause specialization/recompilation.
        """

        class LayerNormGradModel(torch.nn.Module):
            def __init__(self, dim=64):
                super().__init__()
                self.layer_norm = torch.nn.LayerNorm(dim)

            def forward(self, x: torch.Tensor):
                x = x.clone().requires_grad_(True)
                y = self.layer_norm(x)
                grad_outputs = torch.ones_like(y)
                # create_graph=True triggers layer_norm_double_backward
                (grad,) = torch.autograd.grad(
                    y,
                    x,
                    grad_outputs=grad_outputs,
                    create_graph=True,
                    allow_unused=True,
                )
                return y, grad

        model = LayerNormGradModel(dim=64)

        # Trace with symbolic shapes
        example_input = torch.randn(10, 64)
        fx_model = make_fx(
            model,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )(example_input)

        # Compile with dynamic=True and a counter to track recompilations
        cnt = CompileCounterWithBackend(backend="inductor")
        compiled_model = torch.compile(
            fx_model, dynamic=True, fullgraph=True, backend=cnt
        )

        batch_sizes = [10, 20, 30, 40]
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, 64)
            y, grad = compiled_model(x)
            self.assertEqual(y.shape, (batch_size, 64))
            self.assertEqual(grad.shape, (batch_size, 64))

        # Should only compile once regardless of batch size changes
        self.assertEqual(cnt.frame_count, 1)

    @fx_config.patch(translation_validation=False)
    def test_partitioner_saves_unreplaced_input_symbols_for_bw(self):
        shape_env = ShapeEnv(should_record_events=False)
        s0 = make_symbol(SymT.SIZE, 0, integer=True)
        shape_env.var_to_range[s0] = ValueRanges(2, 10)
        shape_env.add_backed_var_to_val(s0, 3)
        s0_sym = shape_env.create_symintnode(s0, hint=3)

        u0_sym = shape_env.create_unbacked_symint()
        u0 = u0_sym.node._expr
        shape_env._set_replacement(u0, s0, "test")
        u1_sym = shape_env.create_unbacked_symint()
        u1 = u1_sym.node._expr
        shape_env._rename_unbacked_to(u0, u1)
        derived_sym = shape_env.create_symintnode(u0 + 1, hint=None)

        graph = torch.fx.Graph()
        s0_node = graph.placeholder("primals_1")
        s0_node.meta["val"] = s0_sym
        u0_node = graph.call_function(operator.add, (s0_node, 0))
        u0_node.meta["val"] = u0_sym
        u0_node.meta["unbacked_bindings"] = {u0: ()}
        derived_node = graph.call_function(operator.add, (u0_node, 1))
        derived_node.meta["val"] = derived_sym
        output = graph.output((s0_node, derived_node))
        output.meta["desc"] = [None, None]
        joint = torch.fx.GraphModule({}, graph)

        _, bw_graph = _extract_fwd_bwd_modules(
            joint, [], [derived_node], num_fwd_outputs=1
        )
        bw_placeholders = list(bw_graph.graph.find_nodes(op="placeholder"))
        # The backward binds the unreplaced symbol u0 (needed by runtime
        # assertions, which preserve raw placeholder expressions) *and* the
        # replacement target s0 (needed by sizevar codegen and FxGraphCache
        # guards, which use ShapeEnv replacements). Binding only u0 leaves s0
        # undefined in the backward, surfacing as a KeyError during backward
        # FxGraphCache guard evaluation.
        self.assertEqual(
            [node.meta["val"].node._expr for node in bw_placeholders],
            [s0, u0, u0 + 1],
        )

        graph_inputs = [node.meta["val"] for node in bw_placeholders]
        lowering = GraphLowering(
            bw_graph, graph_inputs, shape_env=shape_env, is_backward=True
        )
        with V.set_graph_handler(lowering):
            lowering.run(*graph_inputs)

        self.assertEqual(
            [lowering.graph_inputs[name] for name in lowering.graph_input_names],
            [s0, u1, u1 + 1],
        )
        self.assertEqual(
            [
                lowering.graph_inputs[name].xreplace({u1: s0})
                for name in lowering.graph_input_names
            ],
            [s0, s0, s0 + 1],
        )

    def test_batched_matmul_inference_mode(self):
        # Regression test for torch.compile crash with batched matmul in inference_mode
        x = torch.randn(2, 4, 8)
        w = torch.randn(8, 8)

        def f(x, w):
            with torch.inference_mode():
                return (x @ w).sum()

        torch._dynamo.reset()
        result = torch.compile(f)(x, w)  # noqa: UNSPECIFIED_BACKEND
        self.assertIsInstance(result, torch.Tensor)


class StorageOverlapAnalysisTests(torch._inductor.test_case.TestCase):
    # Kept out of AotAutogradFallbackTests, which test_dynamic_shapes.py clones:
    # these already compile with dynamic=True or build their own ShapeEnv.
    hw_classification = HardwareClassification.GENERIC

    def test_input_mutation_storage_overlap_analysis_uses_hints(self):
        # Overlap analysis on symbolic views of one storage must run on their
        # hinted layouts and make no ShapeEnv calls, rather than evaluate a
        # symbolic expression per pair of views.
        def f(inputs):
            torch._foreach_add_(inputs, 1)

        orig_evaluate_expr = ShapeEnv.evaluate_expr
        orig_analysis = input_output_analysis.compute_overlapping_tensors
        orig_hinted_views = input_output_analysis._hinted_views
        hinted = []
        in_analysis = False
        calls_in_analysis = 0

        def hinted_views(tensors):
            hinted.append(orig_hinted_views(tensors))
            return hinted[-1]

        def evaluate_expr(*args, **kwargs):
            nonlocal calls_in_analysis
            calls_in_analysis += in_analysis
            return orig_evaluate_expr(*args, **kwargs)

        def analysis(*args, **kwargs):
            nonlocal in_analysis
            in_analysis = True
            try:
                return orig_analysis(*args, **kwargs)
            finally:
                in_analysis = False

        inputs = list(torch.zeros(10, 4).unbind())
        with (
            patch.object(ShapeEnv, "evaluate_expr", evaluate_expr),
            patch.object(
                input_output_analysis, "compute_overlapping_tensors", analysis
            ),
            patch.object(input_output_analysis, "_hinted_views", hinted_views),
        ):
            torch.compile(f, backend="aot_eager", dynamic=True, fullgraph=True)(inputs)
        self.assertEqual(inputs, [torch.ones(4)] * 10)
        self.assertTrue(hinted)
        self.assertTrue(all(h is not None for h in hinted))
        self.assertEqual(calls_in_analysis, 0)

    def test_hinted_overlap_analysis_matches_symbolic(self):
        # With shape guards suppressed, the symbolic analysis evaluates each
        # comparison at the hints, so running the static analysis on the hinted
        # layouts must give the same answer, for the swept list and every pair.
        shape_env = ShapeEnv()
        s0, s1 = (
            shape_env.create_symintnode(
                shape_env.create_symbol(hint, ConstantSource(name)), hint=hint
            )
            for name, hint in (("s0", 6), ("s1", 12))
        )
        with FakeTensorMode(shape_env=shape_env):
            base = torch.empty(s0, s1)
            flat = base.view(-1)
            empty = flat[3:3]
            views = [
                # Column tiles, one overlapping its neighbors.
                *(base[:, 2 * k : 2 * k + 2] for k in range(4)),
                base[:, 3:5],
                # Disjoint tiles in one row band take the 2-D stride-modulo
                # branch.
                base[0:3, 8:10],
                base[1:3, 10:12],
                # Symbolic offsets, a zero stride and another dtype.
                flat[s1 : s1 + 2],
                flat[2 * s1 + 1 : 2 * s1 + 3],
                flat[5 * s1 : 5 * s1 + 1].expand(3),
                flat[4 * s1 + 8 : 4 * s1 + 10].view(torch.float16),
                # Repeated and distinct empty tensors, one with a huge stride.
                empty,
                empty,
                flat[7:7],
                flat.as_strided((0, 3), (0, 2**62)),
            ]
            guards = list(shape_env.guards)
            hinted = input_output_analysis._hinted_views(views)
            self.assertIsNotNone(hinted)

        cases = [list(range(len(views)))]
        cases += [[i, j] for i in range(len(views)) for j in range(i)]
        for case in cases:
            with shape_env.suppress_guards():
                expected = compute_overlapping_tensors(
                    [views[i] for i in case], symbolic=True
                )
            actual = compute_overlapping_tensors(
                [hinted[i] for i in case], symbolic=False
            )
            self.assertEqual(actual, expected, msg=str(case))
        self.assertEqual(shape_env.guards, guards)

    @torch._functorch.config.patch(fake_tensor_allow_meta=False)
    def test_hinted_overlap_analysis_without_meta_fake_tensors(self):
        # The hinted views are plain meta tensors, built outside the compile's
        # fake mode, so they work when FakeTensors on meta are disallowed.
        def f(a, b):
            a.add_(1)
            b.add_(1)
            return a + b

        results = []
        orig_hinted_views = input_output_analysis._hinted_views

        def hinted_views(tensors):
            results.append(orig_hinted_views(tensors))
            return results[-1]

        x, y = torch.zeros(10), torch.zeros(10)
        compiled = torch.compile(f, backend="aot_eager", dynamic=True, fullgraph=True)
        with patch.object(input_output_analysis, "_hinted_views", hinted_views):
            self.assertEqual(compiled(x[:5], x[3:8]), f(y[:5], y[3:8]))
        self.assertEqual(x, y)
        # The hint path ran and built the meta tensors.
        self.assertTrue(results)
        self.assertTrue(all(r is not None for r in results))


class AotAutogradFallbackTestsDevice(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    setUp = preserves_device_selection(torch._inductor.test_case.TestCase.setUp)
    setUpClass = classmethod(
        preserves_device_selection(
            torch._inductor.test_case.TestCase.setUpClass.__func__
        )
    )

    _version_error = "modified by an inplace operation"

    def _saved_view_inputs(self, device, x_shape=(2, 3), w_shape=(3, 3)):
        x = torch.arange(math.prod(x_shape), dtype=torch.float64, device=device)
        w = torch.arange(math.prod(w_shape), dtype=torch.float64, device=device)
        return x.reshape(x_shape) / 7, (w.reshape(w_shape) / 5).requires_grad_()

    def _check_saved_input_view(self, fn, x, weight, *, dynamic=False, compiled=None):
        dtype = torch.complex128 if x.is_complex() else torch.float64
        ref_x = x.detach().to("cpu", dtype, copy=True)
        ref_weight = weight.detach().cpu().double().requires_grad_()
        expected = fn(ref_x, ref_weight)
        (expected_grad,) = torch.autograd.grad(expected.sum(), ref_weight)

        if compiled is None:
            compiled = torch.compile(
                fn, backend="inductor", fullgraph=True, dynamic=dynamic
            )
        actual = compiled(x, weight)
        self.assertEqual(actual.dtype, weight.dtype)
        self.assertEqual(actual.cpu().double(), expected)
        (grad,) = torch.autograd.grad(actual.sum(), weight)
        self.assertEqual(grad.cpu().double(), expected_grad)

        actual = compiled(x, weight)
        x.add_(1)
        with self.assertRaisesRegex(RuntimeError, self._version_error):
            actual.sum().backward()

    def _aot_inductor(
        self,
        fn,
        *,
        fw_compiler=None,
        partition_fn=None,
        decompositions=None,
        dynamic=False,
    ):
        from functorch.compile import aot_function
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._inductor.decomposition import select_decomp_table

        return aot_function(
            fn,
            fw_compiler=fw_compiler or compile_fx_inner,
            bw_compiler=compile_fx_inner,
            partition_fn=partition_fn or min_cut_rematerialization_partition,
            decompositions=select_decomp_table()
            if decompositions is None
            else decompositions,
            dynamic=dynamic,
        )

    _saved_view_cases = {
        "mm": (lambda x, w: x @ w, (2, 3), (3, 3)),
        "bmm": (torch.bmm, (2, 2, 3), (2, 3, 3)),
        "einsum": (lambda x, w: torch.einsum("ij,jk->ik", x, w), (2, 3), (3, 3)),
        "linear": (torch.nn.functional.linear, (2, 2, 3), (3, 3)),
        "matmul": (torch.matmul, (2, 2, 3), (3, 3)),
        "addmm": (lambda x, w: torch.addmm(w.sum(0), x, w), (2, 3), (3, 3)),
        "select": (lambda x, w: x[0] * w, (2, 3), (3,)),
        "slice": (lambda x, w: x[2:4] * w, (6, 3), (2, 3)),
        "split": (lambda x, w: torch.split(x, 2)[1] * w, (6, 3), (2, 3)),
        "composite": (lambda x, w: (x @ w).softmax(-1) @ x.t()[:3].t(), (3, 4), (4, 3)),
    }

    @parametrize(
        "operation,dynamic", [(op, False) for op in _saved_view_cases] + [("mm", True)]
    )
    def test_saved_input_view_version(self, device, operation, dynamic):
        fn, x_shape, w_shape = self._saved_view_cases[operation]
        x, weight = self._saved_view_inputs(device, x_shape, w_shape)
        self._check_saved_input_view(fn, x, weight, dynamic=dynamic)

    @parametrize("dynamic", [False, True])
    @parametrize("output_order", ["hidden_base", "returned_base", "detached_first"])
    @torch._functorch.config.patch(view_replay_for_aliased_outputs=True)
    @torch._inductor.config.patch(layout_optimization=False, keep_output_stride=False)
    def test_returned_detached_alias_version(self, device, dynamic, output_order):
        def forward(conv, a, b, n):
            base = torch.cat((a, b), 1)
            result = conv(base)
            y, r = base[:, :n], base[:, n:]
            if output_order == "returned_base":
                outputs = (result, base, y, r, y.detach())
            elif output_order == "detached_first":
                outputs = (result, y.detach(), r, y)
            else:
                outputs = (result, y, r, y.detach())
            torch._dynamo.graph_break()
            return outputs

        torch.manual_seed(123)
        conv = torch.nn.Conv2d(16, 16, 3, padding=1, device=device, dtype=torch.float64)
        a = torch.randn(
            2, 8, 7, 9, device=device, dtype=torch.float64, requires_grad=True
        )
        b = torch.randn_like(a, requires_grad=False)
        ref_conv = copy.deepcopy(conv)
        ref_a = a.detach().clone().requires_grad_()
        expected = forward(ref_conv, ref_a, b, 8)
        expected_grads = torch.autograd.grad(
            expected[0].square().mean(), (ref_a, *ref_conv.parameters())
        )
        compiled = torch.compile(forward, backend="inductor", dynamic=dynamic)
        actual = compiled(conv, a, b, 8)
        self.assertEqual(actual, expected)
        self.assertEqual(
            torch.autograd.grad(actual[0].square().mean(), (a, *conv.parameters())),
            expected_grads,
        )

        result, *aliases = compiled(conv, a, b, 8)
        loss = result.square().mean()
        # Normalize to (base, y, r, y.detach()) before mutating the detached view.
        if output_order == "detached_first":
            aliases.reverse()
        if output_order != "returned_base":
            aliases.insert(0, aliases[0]._base)
        self.assertIsNotNone(aliases[0])
        expected_versions = [alias._version + 1 for alias in aliases]
        with torch.no_grad():
            aliases[-1].add_(2)
        self.assertEqual([alias._version for alias in aliases], expected_versions)
        with self.assertRaisesRegex(RuntimeError, self._version_error):
            torch.autograd.grad(loss, (a, *conv.parameters()))

    @parametrize(
        "kind,size,inference",
        [
            ("slice_clone", 9, True),
            ("clone_slice", 4, False),
            ("repeat", 9, False),
            ("add", 9, False),
        ],
    )
    def test_saved_input_view_copy(self, device, kind, size, inference):
        snapshot = {
            "slice_clone": lambda x: x[:3].clone(),
            "clone_slice": lambda x: x.clone()[:3],
            "repeat": lambda x: x[:3].repeat(1),
            "add": lambda x: x[:3] + 0,
        }[kind]

        def loss(x, w):
            return (snapshot(x) * w).sum()

        with torch.inference_mode(inference):
            x = torch.arange(1, size + 1, dtype=torch.float64, device=device)
        w = torch.arange(4, 7, dtype=x.dtype, device=device, requires_grad=True)
        expected = loss(x, w)
        actual = torch.compile(loss, backend="inductor", fullgraph=True)(x, w)
        self.assertEqual(actual, expected)
        if not inference:
            x.add_(10)
        self.assertEqual(
            torch.autograd.grad(actual, w), torch.autograd.grad(expected, w)
        )

    @parametrize("kind", ["input", "clone", "unsafe_view"])
    def test_saved_input_view_version_controls(self, device, kind):
        from functorch.compile import default_partition
        from torch._inductor.decomposition import select_decomp_table

        functions = {
            "input": lambda x, w: x * w,
            "clone": lambda x, w: x.clone().t() * w,
            "unsafe_view": lambda x, w: torch.ops.aten._unsafe_view(x, (3, 2)) * w,
        }
        x = torch.arange(6, dtype=torch.float64, device=device).reshape(2, 3) / 7
        weight_shape = (2, 3) if kind == "input" else (3, 2)
        weight = torch.ones(
            weight_shape, dtype=torch.float64, device=device, requires_grad=True
        )
        fn = functions[kind]
        expected = fn(x, weight)
        expected_grad = torch.autograd.grad(expected.sum(), weight)[0]
        decompositions = select_decomp_table().copy()
        decompositions.pop(torch.ops.aten._unsafe_view.default, None)
        # Save the actual root; min-cut instead saves x and recomputes these ops.
        compiled = self._aot_inductor(
            fn, partition_fn=default_partition, decompositions=decompositions
        )
        actual = compiled(x, weight)
        self.assertEqual(actual, expected)
        self.assertEqual(torch.autograd.grad(actual.sum(), weight)[0], expected_grad)

        actual = compiled(x, weight)
        x.add_(1)
        if kind == "input":
            with self.assertRaisesRegex(RuntimeError, self._version_error):
                actual.sum().backward()
        else:
            actual.sum().backward()
            self.assertEqual(
                weight.grad, expected_grad if kind == "clone" else x.reshape(3, 2)
            )

    def test_saved_input_view_without_version_check(self, device):
        class NoVersionCheck(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight):
                ctx.x = x.t()
                return x @ weight

            @staticmethod
            def backward(ctx, grad):
                return None, ctx.x @ grad

        x, weight = self._saved_view_inputs(device)
        compiled = torch.compile(
            NoVersionCheck.apply, backend="inductor", fullgraph=True
        )
        actual = compiled(x, weight)
        self.assertEqual(actual, x @ weight)
        x.add_(1)
        actual.sum().backward()
        self.assertEqual(weight.grad, x.t() @ torch.ones_like(actual))

    @parametrize(
        "sibling,save_data",
        [
            ("none", False),
            ("none", True),
            ("clone", False),
            ("stashed_clone", False),
            ("pointwise_clone", False),
            ("softmax", True),
            ("mm", False),
            ("mm", True),
            ("repeated", True),
            ("custom_first", True),
            ("custom_last", True),
        ],
    )
    def test_saved_input_view_shared_with_ctx(self, device, sibling, save_data):
        pointwise = sibling == "pointwise_clone"

        class Product(torch.autograd.Function):
            @staticmethod
            def forward(ctx, v, weight, checked):
                if checked:
                    ctx.save_for_backward(v)
                else:
                    ctx.v = v
                return v * weight if pointwise else v @ weight

            @staticmethod
            def backward(ctx, grad):
                (v,) = ctx.saved_tensors or (ctx.v,)
                grad_weight = v * grad if pointwise else v.t() @ grad
                return None, grad_weight, None

        def fn(x, w1, w2, w3):
            v = x[:2]
            first_checked = sibling == "custom_first"
            out = Product.apply(v, w1, first_checked).sum()
            if pointwise:
                return out + (v.clone() * w2).sum()
            if sibling == "clone":
                return out + (v.clone() @ w2).sum()
            if sibling == "stashed_clone":
                return out + Product.apply(v.clone(), w2, False).sum()
            if sibling == "mm":
                out = out + (v @ w2).sum()
            elif sibling == "repeated":
                # CSE must preserve the check on this second slice.
                out = out + (x[:2] @ w2).sum()
            elif sibling == "softmax":
                out = out + (v.softmax(-1) @ w2).sum()
            elif sibling in ("custom_first", "custom_last"):
                out = out + Product.apply(v, w2, not first_checked).sum()
            # A small slice keeps the .data save separate from the checked view.
            data = (x.data[-1:] @ w3).sum() if save_data else x.data.sum()
            return out + data

        x = torch.arange(24, dtype=torch.float64, device=device).reshape(8, 3)
        shape = (2, 3) if pointwise else (3, 4)
        w1 = torch.ones(shape, dtype=x.dtype, device=device, requires_grad=True)
        w2 = torch.ones_like(w1, requires_grad=True)
        w3 = torch.ones_like(w1, requires_grad=True)
        expected = fn(x, w1, w2, w3)
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(x, w1, w2, w3)
        self.assertEqual(actual, expected)
        x.mul_(2)
        if sibling in ("mm", "repeated", "custom_first", "custom_last"):
            with self.assertRaisesRegex(RuntimeError, self._version_error):
                actual.backward()
        else:
            weights = (w1,) if sibling == "none" else (w1, w2)
            if save_data:
                weights += (w3,)
            self.assertEqual(
                torch.autograd.grad(actual, weights),
                torch.autograd.grad(expected, weights),
            )

    @parametrize("direct", [False, True])
    @parametrize("trainable", [False, True])
    def test_saved_input_view_lifted_tensor(self, device, direct, trainable):
        class Product(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w, aux):
                v = x[:2]
                ctx.save_for_backward(v, aux if direct else aux[0])
                return v * w

            @staticmethod
            def backward(ctx, grad):
                v, aux = ctx.saved_tensors
                return None, (v * grad).reshape(aux.shape), None

        def loss(x, w, p):
            y = Product.apply(x, w, p if direct else [p])
            return y.sum() + (4 if y.requires_grad else 5) * p.sum()

        x = torch.arange(1.0, 5.0, device=device)
        w = torch.ones(2, device=device, requires_grad=trainable)
        p = torch.ones_like(w, requires_grad=True)
        expected = loss(x, w, p)
        actual = torch.compile(loss, backend="inductor", fullgraph=True)(x, w, p)
        self.assertEqual(actual, expected)
        if trainable:
            x[2:].add_(10)
        if not trainable or not direct:
            self.assertEqual(
                torch.autograd.grad(actual, p, retain_graph=True),
                torch.autograd.grad(expected, p),
            )
        if trainable:
            # A direct tensor argument counts even if backward returns None for it.
            with self.assertRaisesRegex(RuntimeError, self._version_error):
                torch.autograd.grad(actual, p if direct else w)

    @parametrize("sibling", ["stashed_clone", "same_expression"])
    def test_saved_input_view_stashed_live_and_snapshot(self, device, sibling):
        class WeightedSum(torch.autograd.Function):
            @staticmethod
            def forward(ctx, weight, v, scale):
                ctx.v = v
                ctx.scale = scale
                return scale * (weight * v).sum()

            @staticmethod
            def backward(ctx, grad):
                return (ctx.scale * ctx.v) * grad, None, None

        def loss(w, z, x):
            v = x[:3]
            live = WeightedSum.apply(w, v, 2)
            if sibling == "same_expression":
                # CSE must keep this forward read distinct from the backward.
                return live + (z * (2 * v)).sum()
            return live + WeightedSum.apply(z, v.clone(), -3)

        x = torch.arange(2, 11, dtype=torch.float64, device=device)
        w = torch.ones_like(x[:3], requires_grad=True)
        z = torch.ones_like(w, requires_grad=True)
        old = x[:3].clone()
        out = torch.compile(loss, backend="inductor", fullgraph=True)(w, z, x)
        self.assertEqual(out, loss(w, z, x))
        x.add_(10)
        dw, dz = torch.autograd.grad(out, (w, z), w.new_tensor(3.0))
        self.assertEqual(dw, 6 * x[:3])
        self.assertEqual(dz, (6 if sibling == "same_expression" else -9) * old)

    @parametrize("backend", ["inductor", "aot_eager", "aot_eager_default_partitioner"])
    def test_saved_input_view_stashed_and_data(self, device, backend):
        class Dot(torch.autograd.Function):
            @staticmethod
            def forward(ctx, w, v, scale):
                if scale < 0:
                    ctx.save_for_backward(v)
                else:
                    ctx.v = v
                ctx.scale = scale
                return scale * (w * v).sum()

            @staticmethod
            def backward(ctx, grad):
                (v,) = ctx.saved_tensors or (ctx.v,)
                return (ctx.scale * v) * grad, None, None

        def loss(x, w, z):
            return Dot.apply(w, x[:3], 2) + Dot.apply(z, x.data[:3], -3)

        x = torch.arange(1, 10, dtype=torch.float64, device=device)
        w = torch.ones_like(x[:3], requires_grad=True)
        z = torch.ones_like(w, requires_grad=True)
        expected = loss(x, w, z)
        actual = torch.compile(loss, backend=backend, fullgraph=True)(x, w, z)
        self.assertEqual(actual, expected)
        # The .data save must stay checked, but against its own counter.
        self.assertTrue(actual.grad_fn.saved_tensors)
        x.add_(10)
        self.assertEqual(
            torch.autograd.grad(actual, (w, z)), torch.autograd.grad(expected, (w, z))
        )

    @parametrize("checked", [False, True])
    @parametrize("scaled", [False, True])
    def test_saved_input_view_stashed_grad_accumulation(self, device, checked, scaled):
        class RoundSum(torch.autograd.Function):
            @staticmethod
            def forward(ctx, w, zero):
                ctx.grad = zero
                return w.round().sum()

            @staticmethod
            def backward(ctx, grad):
                return ctx.grad, None

        def fn(w, zero):
            value = 2 * w if scaled else w
            other = (zero * w).sum() if checked else w.sum()
            return 3 * RoundSum.apply(value, zero) + other

        w = torch.tensor([1.125, -2.125], dtype=torch.float64, device=device)
        w.requires_grad_()
        scratch = torch.zeros(4, dtype=w.dtype, device=device)
        zero = scratch[:2]
        expected = fn(w, zero)
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(w, zero)
        self.assertEqual(actual, expected)
        # A disjoint write bumps zero's version without changing its values.
        scratch[2:].fill_(17)
        if checked:
            with self.assertRaisesRegex(RuntimeError, self._version_error):
                actual.backward()
        else:
            expected_grad = torch.autograd.grad(expected, w)
            self.assertEqual(torch.autograd.grad(actual, w), expected_grad)

    @parametrize("backend", ["aot_eager", "inductor"])
    def test_saved_input_view_inference(self, device, backend):
        with torch.inference_mode():
            x = torch.ones(2, 3, device=device)
        weight = torch.ones(3, 4, device=device, requires_grad=True)
        compiled = torch.compile(torch.matmul, backend=backend, fullgraph=True)
        with self.assertRaisesRegex(
            RuntimeError, "Inference tensors cannot be saved for backward.*clone"
        ):
            compiled(x, weight)

    @torch._inductor.config.patch(cpp_wrapper=True)
    def test_saved_input_view_cpp_wrapper(self, device):
        self._check_saved_input_view(torch.matmul, *self._saved_view_inputs(device))

    @parametrize("offset", [0, 1])
    def test_saved_input_view_complex_offset(self, device, offset):
        def fn(x, weight):
            return torch.view_as_real(x).reshape(2, 6) @ weight

        # Small integers are exact under TF32. Keep complex64 for the unaligned offset.
        values = torch.arange(6 + offset, dtype=torch.float32, device=device)
        storage = torch.complex(values, values + 8)
        x = storage[offset:].view(2, 3)
        weight = torch.arange(18, dtype=torch.float32, device=device)
        weight = weight.view(6, 3).requires_grad_()
        self._check_saved_input_view(fn, x, weight, dynamic=None)

    def test_detach_with_input_version_counter(self, device):
        detach = torch._C._autograd._unsafe_detach_with_version_counter
        backend = torch.arange(13, dtype=torch.float64, device=device)[1:]
        backend = backend.reshape(3, 4).t().requires_grad_()
        owner = torch.zeros(1, device=device)
        owner.add_(1)
        saved = detach(backend, owner)
        self.assertNotEqual(saved._cdata, backend._cdata)
        self.assertEqual(
            saved.untyped_storage()._cdata, backend.untyped_storage()._cdata
        )
        self.assertEqual(saved, backend, exact_stride=True)
        self.assertEqual(saved.storage_offset(), backend.storage_offset())
        self.assertFalse(saved.requires_grad)
        self.assertFalse(saved._is_view())
        self.assertTrue(backend.requires_grad)
        self.assertTrue(backend._is_view())
        self.assertEqual([owner._version, saved._version, backend._version], [1, 1, 0])
        owner.add_(1)
        self.assertEqual([owner._version, saved._version, backend._version], [2, 2, 0])
        with torch.no_grad():
            backend.add_(1)
        self.assertEqual(saved, backend)
        self.assertEqual([owner._version, saved._version, backend._version], [2, 2, 1])

        with torch.inference_mode():
            disabled_owner = torch.zeros(1, device=device)
        with self.assertRaisesRegex(RuntimeError, "disabled version counter"):
            detach(backend, disabled_owner)
        self.assertEqual(backend._version, 1)

    def test_detach_with_input_version_counter_same_impl(self, device):
        class SameDetach(torch.Tensor):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.detach.default:
                    return args[0]
                return NotImplemented

        source = torch.Tensor._make_wrapper_subclass(SameDetach, (3,), device=device)
        owner = torch.ones(1, device=device)
        with self.assertRaisesRegex(RuntimeError, "same TensorImpl"):
            torch._C._autograd._unsafe_detach_with_version_counter(source, owner)
        owner.add_(1)
        self.assertEqual(source._version, 0)

    def test_saved_input_view_subclass_indices(self, device):
        from torch.testing._internal.two_tensor import TwoTensor

        dummy = TwoTensor(
            torch.ones(2, 3, device=device),
            TwoTensor(torch.ones(2, 3, device=device), torch.ones(2, 3, device=device)),
        )
        compiled = self._aot_inductor(lambda dummy, x, w: x @ w, dynamic=True)
        x, weight = self._saved_view_inputs(device)
        self._check_saved_input_view(
            torch.matmul, x, weight, compiled=lambda x, w: compiled(dummy, x, w)
        )

    @parametrize("operation", ["mm", "mul"])
    def test_saved_input_view_alignment_offset(self, device, operation):
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._inductor.utils import align_inputs_from_check_idxs, ALIGNMENT
        from torch.utils._ordered_set import OrderedSet

        def fw_compiler(gm, inputs):
            compiled = align_inputs_from_check_idxs(
                compile_fx_inner(gm, inputs), [0], OrderedSet()
            )
            compiled._boxed_call = True
            return compiled

        # Keep the original nonzero offset, which the alignment clone removes.
        w_shape = (3, 3) if operation == "mm" else (2, 3)
        backing, weight = self._saved_view_inputs(device, (7,), w_shape)
        x = backing[1:].reshape(2, 3)
        self.assertEqual(x.storage_offset(), 1)
        self.assertNotEqual(x.data_ptr() % ALIGNMENT, 0)
        fn = torch.matmul if operation == "mm" else torch.mul
        compiled = self._aot_inductor(fn, fw_compiler=fw_compiler)
        self._check_saved_input_view(fn, x, weight, compiled=compiled)

    @torch._inductor.config.patch(
        layout_optimization=True, force_layout_optimization=True
    )
    @parametrize(
        "kind,dynamic",
        [
            ("input", False),
            ("data", False),
            ("data_forward_use", False),
            ("data_forward_use", True),
            ("data_detach_prefix", False),
        ],
    )
    def test_saved_input_view_layout(self, device, kind, dynamic):
        def fn(x, weight):
            if kind == "input":
                value = x
            elif kind == "data_detach_prefix":
                value = x.detach().data
            else:
                value = x.data
            out = torch.nn.functional.conv2d(value, weight, padding=1)
            return (
                out.sum() + x.sum()
                if kind in ("data_forward_use", "data_detach_prefix")
                else out
            )

        torch.manual_seed(0)
        dtype = torch.float64
        compiled = torch.compile(
            fn, backend="inductor", fullgraph=True, dynamic=dynamic
        )

        def run(x, weight):
            out = compiled(x, weight)
            saved = next(t for t in out.grad_fn.saved_tensors if t.shape == x.shape)
            self.assertNotEqual(saved.stride(), x.stride())
            self.assertEqual(
                saved.stride(), x.contiguous(memory_format=torch.channels_last).stride()
            )
            return out, saved

        channels = 2 if kind in ("input", "data") else 16
        for batch in (2, 3) if dynamic else (2,):
            x = torch.randn(batch, channels, 8, 8, dtype=dtype, device=device) / 7
            x.requires_grad_(kind != "input")
            weight = torch.randn(3, channels, 3, 3, dtype=dtype, device=device) / 5
            weight.requires_grad_()
            ref_x = x.detach().cpu()
            ref_weight = weight.detach().cpu().requires_grad_()
            expected = fn(ref_x, ref_weight)
            expected_grad = torch.autograd.grad(expected.sum(), ref_weight)[0]
            actual, _ = run(x, weight)
            self.assertEqual(actual, expected)
            (actual_grad,) = torch.autograd.grad(actual.sum(), weight)
            self.assertEqual(actual_grad, expected_grad)

            actual, saved = run(x, weight)
            version = saved._version
            with torch.no_grad():
                x.add_(1)
            if kind != "input":
                self.assertEqual(saved._version, version)
                actual.sum().backward()
                self.assertIsNotNone(weight.grad)
            else:
                with self.assertRaisesRegex(RuntimeError, self._version_error):
                    actual.sum().backward()

    @parametrize("kind", ["data", "detach", "mixed"])
    @parametrize("direct", [False, True])
    def test_saved_input_view_data_counter(self, device, kind, direct):
        def fn(x, weight, checked_weight):
            if kind == "data":
                return (x.data @ weight).sum()
            if kind == "detach":
                return (x.detach() @ weight).sum()
            return (x.data @ weight).sum(), (x.detach() @ checked_weight).sum()

        x, weight = self._saved_view_inputs(device, (4, 4), (4, 4))
        x.requires_grad_()
        checked_weight = torch.ones_like(weight, requires_grad=True)
        args = (x, weight, checked_weight)
        weights = (weight, checked_weight) if kind == "mixed" else (weight,)
        ref_args = tuple(t.detach().cpu().requires_grad_() for t in args)
        ref_weights = ref_args[1:] if kind == "mixed" else (ref_args[1],)
        expected = fn(*ref_args)
        expected_grads = torch.autograd.grad(expected, ref_weights)

        if direct:
            compiled = self._aot_inductor(fn)
        else:
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        actual = compiled(*args)
        self.assertEqual(actual, expected)
        self.assertEqual(torch.autograd.grad(actual, weights), expected_grads)

        actual = compiled(*args)
        saved = (actual[0] if kind == "mixed" else actual).grad_fn.saved_tensors
        with torch.no_grad():
            x.add_(2)
        if kind == "data":
            self.assertEqual([tensor._version for tensor in saved], [0])
            (grad,) = torch.autograd.grad(actual, weight)
            current = x.detach().cpu()
            self.assertEqual(grad, current.t() @ torch.ones_like(current))
        else:
            if kind == "mixed":
                self.assertIn(1, [tensor._version for tensor in saved])
            with self.assertRaisesRegex(RuntimeError, self._version_error):
                torch.autograd.grad(actual, weights)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @parametrize("kind", ["flat", "direct", "mixed", "nested"])
    def test_saved_input_view_async_collective(self, device, kind):
        from torch.distributed._functional_collectives import AsyncCollectiveTensor
        from torch.testing._internal.two_tensor import TwoTensor

        op = torch.mul if kind == "direct" else torch.matmul

        def fn(a, weight, extra):
            result = op(a, weight).sum()
            return (result, extra + 1) if kind == "mixed" else result

        x, weight = self._saved_view_inputs(device, (4, 4), (4, 4))
        act = AsyncCollectiveTensor(x)
        arg = TwoTensor(act, x.clone()) if kind == "nested" else act
        extra = (
            TwoTensor(torch.ones_like(x), torch.zeros_like(x))
            if kind == "mixed"
            else None
        )

        def reference():
            ref_weight = weight.detach().cpu().requires_grad_()
            result = op(x.detach().cpu().clone(), ref_weight).sum()
            return result, torch.autograd.grad(result, ref_weight)[0]

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)

        def run():
            output = compiled(arg, weight, extra)
            self.assertTrue(act.completed)
            if kind == "mixed":
                self.assertEqual(output[1], extra + 1)
                return output[0]
            return output

        expected, expected_grad = reference()
        actual = run()
        values = (actual.a, actual.b) if kind == "nested" else (actual,)
        for value in values:
            self.assertEqual(value, expected)
        saved_tensors = actual.grad_fn.saved_tensors
        self.assertTrue(saved_tensors)
        for saved in saved_tensors:
            self.assertNotIsInstance(saved, AsyncCollectiveTensor)
        actual.backward()
        grads = (weight.grad.a, weight.grad.b) if kind == "nested" else (weight.grad,)
        for grad in grads:
            self.assertEqual(grad, expected_grad)

        weight.grad = None
        actual = run()
        saved_tensors = actual.grad_fn.saved_tensors
        with torch.no_grad():
            act.add_(1)
        if kind == "nested":
            versions = sorted(
                (torch._C._is_alias_of(t, x), t._version) for t in saved_tensors
            )
            self.assertEqual(versions, [(False, 0), (True, 1)])
        else:
            with self.assertRaisesRegex(RuntimeError, self._version_error):
                actual.backward()

        actual = run()
        with torch.no_grad():
            act.trigger_wait().add_(1)
        actual.backward()
        _, current_grad = reference()
        if kind == "nested":
            self.assertEqual(weight.grad.a, current_grad)
            self.assertEqual(weight.grad.b, expected_grad)
        else:
            self.assertEqual(weight.grad, current_grad)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @parametrize("backend", ["aot_eager", "inductor"])
    def test_saved_input_view_async_collective_stash(self, device, backend):
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        class Live(torch.autograd.Function):
            @staticmethod
            def forward(ctx, w, x):
                ctx.x = x
                return (w * x).sum()

            @staticmethod
            def backward(ctx, grad):
                return grad * ctx.x, None

        def fn(x, w, z):
            return Live.apply(w, x) + (x[1::3] * z).sum()

        x, w = self._saved_view_inputs(device, (9,), (9,))
        z = torch.ones_like(x[1::3], requires_grad=True)
        expected = fn(x, w, z)
        act = AsyncCollectiveTensor(x)
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        actual = compiled(act, w, z)
        self.assertTrue(act.completed)
        self.assertEqual(actual, expected)
        # Check the payload before backward passes it to a dense kernel.
        (stashed,) = actual.grad_fn._tensors_no_vc_check
        self.assertIs(type(stashed), torch.Tensor)
        self.assertIs(stashed, x)
        self.assertEqual(
            torch.autograd.grad(actual, (w, z)), torch.autograd.grad(expected, (w, z))
        )
        # The same graph can receive a plain tensor on the next call.
        (stashed,) = compiled(x, w, z).grad_fn._tensors_no_vc_check
        self.assertIs(stashed, x)

    @torch._functorch.config.patch(unlift_effect_tokens=False)
    def test_saved_input_view_effect_token(self, device):
        from torch._functorch._aot_autograd.descriptors import ForwardTokenAOTInput
        from torch._inductor.compile_fx import compile_fx_inner

        def fn(x, weight):
            torch.ops.aten._print("saved input view")
            return x @ weight

        def fw_compiler(gm, inputs):
            placeholders = gm.graph.find_nodes(op="placeholder")
            self.assertIsInstance(placeholders[0].meta["desc"], ForwardTokenAOTInput)
            self.assertEqual(len(placeholders), 3)
            return compile_fx_inner(gm, inputs)

        x, weight = self._saved_view_inputs(device)
        compiled = self._aot_inductor(fn, fw_compiler=fw_compiler)
        self._check_saved_input_view(fn, x, weight, compiled=compiled)

    @onlyAccelerator
    @patch.object(torch._dynamo.config, "capture_scalar_outputs", True)
    @patch.object(torch._dynamo.config, "capture_dynamic_output_shape_ops", True)
    def test_partitioner_filters_symbool_saved_for_bw(self, device):
        """When cross-rank sync injects SymBool nodes (whose only consumers are
        _assert_scalar) into saved_values, the partitioner must filter them out
        so they don't become backward graph inputs that Inductor can't lower.

        In multi-GPU MoE training, different EP ranks can produce different
        min-cut partitioner decisions due to data-dependent shapes. The
        cross-rank sync (_sync_decision_cross_ranks) picks one rank's decision
        for all, which may include SymBool assertion nodes that weren't in
        another rank's saved set. We simulate this by patching
        _sync_decision_cross_ranks to inject all SymBool nodes.

        Regression test for https://github.com/pytorch/pytorch/pull/179315
        """
        import torch._functorch.config as functorch_config
        import torch._functorch.partitioners as P

        # Simulate cross-rank sync picking a rank that saved SymBool nodes
        def inject_symbool_nodes(joint_graph, saved_values):
            for node in joint_graph.nodes:
                val = node.meta.get("val")
                if isinstance(val, torch.SymBool) and node not in saved_values:
                    saved_values = saved_values + [node]
            return saved_values

        def fn(x, splits_tensor, mask):
            splits = splits_tensor.tolist()
            indices = torch.nonzero(mask).squeeze(-1)
            y = x[indices]
            # split verifies sum(splits) == y.shape[0], creating an
            # Equality SymBool node consumed only by _assert_scalar
            chunks = torch.split(y, splits, dim=0)
            return torch.cat([c * 2.0 for c in chunks], dim=0).sum()

        x = torch.randn(20, 16, requires_grad=True, device=device)
        splits_tensor = torch.tensor([3, 5], device=device)
        mask = torch.zeros(20, dtype=torch.bool, device=device)
        mask[:8] = True

        with (
            patch.object(P, "_sync_decision_cross_ranks", inject_symbool_nodes),
            patch.object(functorch_config, "_sync_decision_cross_ranks", True),
        ):
            compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
            loss = compiled_fn(x, splits_tensor, mask)
            # Without the fix, this raises:
            # InductorError: Unsupported inductor graph input type:
            #   <class 'sympy.core.relational.GreaterThan'>
            loss.backward()
        self.assertIsNotNone(x.grad)

        captured_fw_graphs = []

        def fw_compiler(gm, inputs):
            captured_fw_graphs.append(gm)
            return gm

        from functorch.compile import aot_function, default_partition, nop

        x = torch.randn(20, 16, requires_grad=True, device=device)
        compiled_fn = aot_function(
            fn,
            fw_compiler=fw_compiler,
            bw_compiler=nop,
            partition_fn=default_partition,
            dynamic=True,
        )
        loss = compiled_fn(x, splits_tensor, mask)
        loss.backward()
        self.assertEqual(len(captured_fw_graphs), 1)
        output_node = next(
            node for node in captured_fw_graphs[0].graph.nodes if node.op == "output"
        )
        outputs = output_node.args[0]
        if not isinstance(outputs, (list, tuple)):
            outputs = (outputs,)
        self.assertFalse(
            any(
                isinstance(node, torch.fx.Node)
                and isinstance(node.meta.get("val"), torch.SymBool)
                for node in outputs
            )
        )


instantiate_device_type_tests(AotAutogradFallbackTestsDevice, globals())

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
