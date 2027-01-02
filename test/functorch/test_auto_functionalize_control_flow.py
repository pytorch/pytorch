# Owner(s): ["module: functorch"]
import torch
import torch.utils._pytree as pytree
from functorch.experimental import control_flow
from torch._dynamo.testing import AotEagerAndRecordGraphs, normalize_gm
from torch._higher_order_ops.scan import scan
from torch._higher_order_ops.switch import switch
from torch._higher_order_ops.while_loop import while_loop
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_TRITON
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipCUDAIf,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TEST_WITH_CROSSREF,
    TestCase,
)


class TestAutoFunctionalizeControlFlow(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_switch_auto_functionalize_input_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def forward(self, x, y):
                def branch_mut(x):
                    x.add_(1)
                    return x.sin()

                x = x.clone()
                idx = (x.sum() > 0).long()
                ret = switch(idx, (branch_mut, branch_mut), (x,))
                return y + ret

        x, y = (
            torch.randn(3, 4, requires_grad=False),
            torch.randn(3, 4, requires_grad=False),
        )
        fw_gm = self._check_eager_and_aot_eager_only(M, (x, y), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic:
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[3, 4]", arg1_1: "f32[3, 4]"):
        clone: "f32[3, 4]" = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None

        sum_1: "f32[]" = torch.ops.aten.sum.default(clone)
        gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
        _to_copy: "i64[]" = torch.ops.aten._to_copy.default(gt, dtype = torch.int64);  gt = None

        clamp: "i64[]" = torch.ops.aten.clamp.default(_to_copy, 0, 1);  _to_copy = None
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.switch, index = clamp, branch0_fn = auto_functionalized_subgraph_0, branch1_fn = auto_functionalized_subgraph_1, _operand0_base_index = 0, _all_bases = [clone], _op_schema = _tree_spec_constant0);  clamp = auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = clone = _tree_spec_constant0 = None
        getitem: "f32[3, 4]" = auto_functionalized_v2[0];  auto_functionalized_v2 = None

        add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg1_1, getitem);  arg1_1 = getitem = None
        return (add,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[3, 4]"):
            add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(add)

            copy_: "f32[3, 4]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = copy_ = None
            return (sin,)

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[3, 4]"):
            add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(add)

            copy_: "f32[3, 4]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = copy_ = None
            return (sin,)
""",
            )

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_switch_auto_functionalize_buffer_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.ones(8, requires_grad=False))

            def forward(self, p, x):
                def branch_mut(x):
                    x.add_(1)
                    self.buf.add_(1)
                    return x + self.buf

                x = x.clone()
                idx = p.long()
                out = switch(idx, (branch_mut, branch_mut), (x,))
                return x + self.buf + out

        p, x = torch.tensor(True), torch.randn(1, requires_grad=False)
        fw_gm = self._check_eager_and_aot_eager_only(M, (p, x), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic:
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1]", arg1_1: "b8[]", arg2_1: "f32[8]"):
        clone: "f32[1]" = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None

        _to_copy: "i64[]" = torch.ops.aten._to_copy.default(arg1_1, dtype = torch.int64);  arg1_1 = None

        clamp: "i64[]" = torch.ops.aten.clamp.default(_to_copy, 0, 1);  _to_copy = None
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.switch, index = clamp, branch0_fn = auto_functionalized_subgraph_0, branch1_fn = auto_functionalized_subgraph_1, _operand0_base_index = 0, _operand1_base_index = 1, _all_bases = [arg2_1, clone], _op_schema = _tree_spec_constant0);  clamp = auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = clone = _tree_spec_constant0 = None
        getitem: "f32[8]" = auto_functionalized_v2[0]
        getitem_1: "f32[8]" = auto_functionalized_v2[1]
        getitem_2: "f32[1]" = auto_functionalized_v2[2];  auto_functionalized_v2 = None

        add: "f32[8]" = torch.ops.aten.add.Tensor(getitem_2, getitem_1);  getitem_2 = None
        add_1: "f32[8]" = torch.ops.aten.add.Tensor(add, getitem);  add = getitem = None

        copy_: "f32[8]" = torch.ops.aten.copy_.default(arg2_1, getitem_1);  arg2_1 = getitem_1 = copy_ = None
        return (add_1,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]", arg1_1: "f32[1]"):
            add: "f32[1]" = torch.ops.aten.add.Tensor(arg1_1, 1)

            add_1: "f32[8]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            add_2: "f32[8]" = torch.ops.aten.add.Tensor(add, add_1)

            copy_: "f32[8]" = torch.ops.aten.copy_.default(arg0_1, add_1);  arg0_1 = add_1 = copy_ = None
            copy__1: "f32[1]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy__1 = None
            return (add_2,)

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]", arg1_1: "f32[1]"):
            add: "f32[1]" = torch.ops.aten.add.Tensor(arg1_1, 1)

            add_1: "f32[8]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            add_2: "f32[8]" = torch.ops.aten.add.Tensor(add, add_1)

            copy_: "f32[8]" = torch.ops.aten.copy_.default(arg0_1, add_1);  arg0_1 = add_1 = copy_ = None
            copy__1: "f32[1]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy__1 = None
            return (add_2,)
""",
            )

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_switch_auto_functionalize_union_input_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.ones(4, 3, requires_grad=False))

            def forward(self, x, y):
                def branch0(x):
                    x.add_(1)
                    return x.sin() @ self.buf

                def branch1(x):
                    self.buf.add_(1)
                    return x.sin() @ self.buf

                x = x.clone()
                idx = (x.sum() > 0).long()
                ret = switch(idx, (branch0, branch1), (x,))
                return y + ret + x.sum() + self.buf.sum()

        x, y = (
            torch.randn(3, 4, requires_grad=False),
            torch.randn(1, requires_grad=False),
        )
        fw_gm = self._check_eager_and_aot_eager_only(M, (x, y), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic:
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[3, 4]", arg1_1: "f32[4, 3]", arg2_1: "f32[1]"):
        clone: "f32[3, 4]" = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None

        sum_1: "f32[]" = torch.ops.aten.sum.default(clone)
        gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
        _to_copy: "i64[]" = torch.ops.aten._to_copy.default(gt, dtype = torch.int64);  gt = None

        clamp: "i64[]" = torch.ops.aten.clamp.default(_to_copy, 0, 1);  _to_copy = None
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.switch, index = clamp, branch0_fn = auto_functionalized_subgraph_0, branch1_fn = auto_functionalized_subgraph_1, _operand0_base_index = 0, _operand1_base_index = 1, _all_bases = [arg1_1, clone], _op_schema = _tree_spec_constant0);  clamp = auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = clone = _tree_spec_constant0 = None
        getitem: "f32[3, 3]" = auto_functionalized_v2[0]
        getitem_1: "f32[4, 3]" = auto_functionalized_v2[1]
        getitem_2: "f32[3, 4]" = auto_functionalized_v2[2];  auto_functionalized_v2 = None

        add: "f32[3, 3]" = torch.ops.aten.add.Tensor(arg2_1, getitem);  arg2_1 = getitem = None
        sum_2: "f32[]" = torch.ops.aten.sum.default(getitem_2);  getitem_2 = None
        add_1: "f32[3, 3]" = torch.ops.aten.add.Tensor(add, sum_2);  add = sum_2 = None
        sum_3: "f32[]" = torch.ops.aten.sum.default(getitem_1)
        add_2: "f32[3, 3]" = torch.ops.aten.add.Tensor(add_1, sum_3);  add_1 = sum_3 = None

        copy_: "f32[4, 3]" = torch.ops.aten.copy_.default(arg1_1, getitem_1);  arg1_1 = getitem_1 = copy_ = None
        return (add_2,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[4, 3]", arg1_1: "f32[3, 4]"):
            add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg1_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(add)
            mm: "f32[3, 3]" = torch.ops.aten.mm.default(sin, arg0_1);  sin = arg0_1 = None

            copy_: "f32[3, 4]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy_ = None
            return (mm,)

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[4, 3]", arg1_1: "f32[3, 4]"):
            add: "f32[4, 3]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(arg1_1);  arg1_1 = None
            mm: "f32[3, 3]" = torch.ops.aten.mm.default(sin, add);  sin = None

            copy_: "f32[4, 3]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = copy_ = None
            return (mm,)
""",
            )

    def _check_eager_and_aot_eager_only(self, gen_fn, args, device, dynamic):
        """Stripped-down version of self.check that runs eager + aot_eager
        but NOT inductor.

        Used by HOP input-mutation tests (scan, map, ...). These HOPs
        currently only have Steps 1-3 (gen_schema, py_functionalize_impl,
        Dynamo) wired for input mutation. Step 4 (Inductor MutationOutput
        emission) is a follow-up; until then the Inductor arm of the full
        check() helper trips on the un-tracked mutation. This helper
        exercises everything that IS in place.
        """
        args = pytree.tree_map(lambda t: t.to(device=device), args)

        def _clone(args):
            return [
                arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args
            ]

        def _new_fn():
            mod_or_fn = gen_fn()
            if isinstance(mod_or_fn, torch.nn.Module):
                mod_or_fn.to(device)
            return mod_or_fn

        cloned_args = [_clone(args) for _ in range(2)]
        with torch.no_grad():
            mod0 = _new_fn()
            exp = mod0(*cloned_args[0])
        backend = AotEagerAndRecordGraphs()
        torch._dynamo.reset()
        with torch.no_grad():
            mod1 = _new_fn()
            eager_out = torch.compile(
                mod1, backend=backend, fullgraph=True, dynamic=dynamic
            )(*cloned_args[1])

        self.assertEqual(exp, eager_out)
        self.assertEqual(cloned_args[0], cloned_args[1])
        for k in mod0._buffers:
            self.assertTrue(k in mod1._buffers)
            self.assertEqual(mod0._buffers[k], mod1._buffers[k])
        return backend.fw_graphs[0]

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_scan_auto_functionalize_buffer_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "buf", torch.ones(4, requires_grad=False, device=device)
                )

            def forward(self, init, xs):
                def combine_fn(carry, x):
                    self.buf.add_(x)
                    return carry + x, carry * x + self.buf.sum()

                return scan(combine_fn, init, xs, dim=0)

        init = torch.zeros(4, requires_grad=False)
        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        fw_gm = self._check_eager_and_aot_eager_only(M, (init, xs), device, dynamic)
        graph_str = fw_gm.print_readable(print_output=False)
        self.assertIn("auto_functionalized_v2", graph_str)
        self.assertIn("torch.ops.higher_order.scan", graph_str)

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_scan_auto_functionalize_multiple_buffer_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf1", torch.ones(4, device=device))
                self.register_buffer("buf2", torch.zeros(4, device=device))

            def forward(self, init, xs):
                def combine_fn(carry, x):
                    self.buf1.add_(x)
                    self.buf2.add_(self.buf1)
                    return carry + x, carry * x

                return scan(combine_fn, init, xs, dim=0)

        init = torch.zeros(4, requires_grad=False)
        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        fw_gm = self._check_eager_and_aot_eager_only(M, (init, xs), device, dynamic)
        graph_str = fw_gm.print_readable(print_output=False)
        self.assertIn("auto_functionalized_v2", graph_str)

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_scan_auto_functionalize_captured_tensor_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def forward(self, init, xs, y):
                def combine_fn(carry, x):
                    y.add_(-1)
                    return carry + x, carry * x + y.sum()

                out = scan(combine_fn, init, xs, dim=0)
                return out[0] + y.sum(), out[1]

        init = torch.zeros(4, requires_grad=False)
        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        y = torch.ones(4, requires_grad=False)
        fw_gm = self._check_eager_and_aot_eager_only(M, (init, xs, y), device, dynamic)
        graph_str = fw_gm.print_readable(print_output=False)
        self.assertIn("auto_functionalized_v2", graph_str)

    def test_scan_init_mutation_graph_breaks(self):
        def combine_fn(carry, x):
            carry.add_(1)  # mutating init is disallowed
            return carry + x, carry * x

        init = torch.zeros(4)
        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        def fn(init, xs):
            return scan(combine_fn, init, xs, dim=0)

        torch._dynamo.reset()
        with torch.no_grad():
            with self.assertRaisesRegex(
                torch._dynamo.exc.UncapturedHigherOrderOpError,
                r"Higher Order Operator: torch\.ops\.higher_order\.scan",
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(init, xs)

    def test_scan_xs_mutation_graph_breaks(self):
        def combine_fn(carry, x):
            x.add_(1)  # mutating xs[t] is disallowed
            return carry + x, carry * x

        init = torch.zeros(4)
        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        def fn(init, xs):
            return scan(combine_fn, init, xs, dim=0)

        torch._dynamo.reset()
        with torch.no_grad():
            with self.assertRaisesRegex(
                torch._dynamo.exc.UncapturedHigherOrderOpError,
                r"Higher Order Operator: torch\.ops\.higher_order\.scan",
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(init, xs)

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_scan_auto_functionalize_partial_buffer_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf0", torch.zeros(4, device=device))
                self.register_buffer("buf1", torch.zeros(4, device=device))
                self.register_buffer("buf2", torch.zeros(4, device=device))

            def forward(self, init, xs):
                def combine_fn(carry, x):
                    # Skip buf1 to make non-contiguous mutation set.
                    self.buf0.add_(x)
                    self.buf2.add_(x)
                    return carry + x, carry * x + self.buf1.sum()

                return scan(combine_fn, init, xs, dim=0)

        init = torch.zeros(4, requires_grad=False)
        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        fw_gm = self._check_eager_and_aot_eager_only(M, (init, xs), device, dynamic)
        graph_str = fw_gm.print_readable(print_output=False)
        self.assertIn("auto_functionalized_v2", graph_str)

    def test_scan_eager_init_mutation_raises(self):
        def combine_fn(carry, x):
            carry.add_(1)
            return carry + x, carry * x

        init = torch.zeros(4)
        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        with self.assertRaisesRegex(
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            r"Higher Order Operator: torch\.ops\.higher_order\.scan",
        ):
            scan(combine_fn, init, xs, dim=0)

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_map_auto_functionalize_xs_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def forward(self, xs):
                def body_fn(x):
                    x.add_(1)
                    return x * 2 + x.sum()

                return control_flow.map(body_fn, xs)

        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        fw_gm = self._check_eager_and_aot_eager_only(M, (xs,), device, dynamic)
        graph_str = fw_gm.print_readable(print_output=False)
        self.assertIn("auto_functionalized_v2", graph_str)
        self.assertIn("torch.ops.higher_order.map_impl", graph_str)

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_map_auto_functionalize_multiple_xs_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def forward(self, xs1, xs2):
                def body_fn(xs):
                    x1, x2 = xs
                    x1.add_(1)
                    x2.sub_(1)
                    return x1 + x2, x1 * x2

                return control_flow.map(body_fn, (xs1, xs2))

        xs1 = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        xs2 = torch.arange(20, dtype=torch.float32).reshape(5, 4) + 100
        fw_gm = self._check_eager_and_aot_eager_only(M, (xs1, xs2), device, dynamic)
        graph_str = fw_gm.print_readable(print_output=False)
        self.assertIn("auto_functionalized_v2", graph_str)

    def test_map_pos_args_mutation_graph_breaks(self):
        def body_fn(x, buf):
            buf.add_(x)  # mutating pos_args is disallowed
            return x * 2

        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        buf = torch.zeros(4)

        def fn(xs, buf):
            return control_flow.map(body_fn, xs, buf)

        torch._dynamo.reset()
        with torch.no_grad():
            with self.assertRaisesRegex(
                torch._dynamo.exc.UncapturedHigherOrderOpError,
                r"Higher Order Operator: torch\.ops\.higher_order\.map_impl",
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(xs, buf)

    def test_map_captured_tensor_mutation_graph_breaks(self):
        y = torch.ones(4)

        def body_fn(x):
            y.add_(-1)  # mutating a captured (loop-invariant) tensor is disallowed
            return x * 2 + y.sum()

        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        def fn(xs):
            return control_flow.map(body_fn, xs)

        torch._dynamo.reset()
        with torch.no_grad():
            with self.assertRaisesRegex(
                torch._dynamo.exc.UncapturedHigherOrderOpError,
                r"Higher Order Operator: torch\.ops\.higher_order\.map_impl",
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(xs)

    @skipIfTorchDynamo()
    @parametrize("dynamic", [True, False])
    def test_map_auto_functionalize_partial_xs_mutation(self, dynamic):
        device = "cpu"

        class M(torch.nn.Module):
            def forward(self, xs0, xs1, xs2):
                def body_fn(xs):
                    x0, x1, x2 = xs
                    # Skip x1 to make a non-contiguous mutation set.
                    x0.add_(1)
                    x2.add_(1)
                    return x0 * 2 + x1.sum() + x2.sum()

                return control_flow.map(body_fn, (xs0, xs1, xs2))

        xs0 = torch.zeros(5, 4)
        xs1 = torch.zeros(5, 4)
        xs2 = torch.zeros(5, 4)
        fw_gm = self._check_eager_and_aot_eager_only(
            M, (xs0, xs1, xs2), device, dynamic
        )
        graph_str = fw_gm.print_readable(print_output=False)
        self.assertIn("auto_functionalized_v2", graph_str)

    def test_map_eager_pos_args_mutation_raises(self):
        def body_fn(x, buf):
            buf.add_(x)
            return x * 2

        xs = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        buf = torch.zeros(4)

        with self.assertRaisesRegex(
            torch._dynamo.exc.UncapturedHigherOrderOpError,
            r"Higher Order Operator: torch\.ops\.higher_order\.map_impl",
        ):
            control_flow.map(body_fn, xs, buf)


class TestAutoFunctionalizeControlFlowDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def check(self, gen_fn, args, device, dynamic) -> torch.fx.GraphModule:
        args = pytree.tree_map(lambda t: t.to(device=device), args)

        def _clone(args):
            return [
                arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args
            ]

        def _new_fn():
            mod_or_fn = gen_fn()
            if isinstance(mod_or_fn, torch.nn.Module):
                mod_or_fn.to(device)
            return mod_or_fn

        # Only support input mutation in inference
        cloned_args = [_clone(args) for _ in range(3)]
        with torch.no_grad():
            mod0 = _new_fn()
            exp = mod0(*cloned_args[0])
        backend = AotEagerAndRecordGraphs()
        torch._dynamo.reset()
        with torch.no_grad():
            mod1 = _new_fn()
            eager_out = torch.compile(
                mod1, backend=backend, fullgraph=True, dynamic=dynamic
            )(*cloned_args[1])
        torch._dynamo.reset()
        with torch.no_grad():
            mod2 = _new_fn()
            inductor_out = torch.compile(
                mod2, backend="inductor", fullgraph=True, dynamic=dynamic
            )(*cloned_args[2])

        self.assertEqual(exp, eager_out)
        self.assertEqual(exp, inductor_out)
        self.assertEqual(cloned_args[0], cloned_args[1])
        self.assertEqual(cloned_args[0], cloned_args[2])

        for k in mod0._buffers:
            self.assertTrue(k in mod1._buffers and k in mod2._buffers)
            self.assertEqual(mod0._buffers[k], mod1._buffers[k])
            self.assertEqual(mod0._buffers[k], mod2._buffers[k])
        return backend.fw_graphs[0]

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_cond_auto_functionalize_input_mutation(self, device, dynamic):
        class M(torch.nn.Module):
            def forward(self, x, y):
                def true_fn(x):
                    x.add_(1)
                    return x.sin()

                x = x.clone()
                ret = torch.cond(x.sum() > 0, true_fn, true_fn, (x,))
                return y + ret

        x, y = (
            torch.randn(3, 4, requires_grad=True),
            torch.randn(3, 4, requires_grad=True),
        )
        fw_gm = self.check(M, (x, y), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic and device != "cpu":
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[3, 4]", arg1_1: "f32[3, 4]"):
        clone: "f32[3, 4]" = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None

        sum_1: "f32[]" = torch.ops.aten.sum.default(clone)
        gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.cond, pred = gt, true_fn = auto_functionalized_subgraph_0, false_fn = auto_functionalized_subgraph_1, _operand0_base_index = 0, _all_bases = [clone], _op_schema = _tree_spec_constant0);  gt = auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = clone = _tree_spec_constant0 = None
        getitem: "f32[3, 4]" = auto_functionalized_v2[0];  auto_functionalized_v2 = None

        add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg1_1, getitem);  arg1_1 = getitem = None
        return (add,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[3, 4]"):
            add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(add)

            copy_: "f32[3, 4]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = copy_ = None
            return (sin,)

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[3, 4]"):
            add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(add)

            copy_: "f32[3, 4]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = copy_ = None
            return (sin,)
""",
            )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_cond_auto_functionalize_buffer_mutation(self, device, dynamic):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "buf", torch.ones(8, requires_grad=False, device=device)
                )

            def forward(self, p, x):
                def true_fn(x):
                    x.add_(1)
                    self.buf.add_(1)
                    return x + self.buf

                x = x.clone()
                out = torch.cond(p, true_fn, true_fn, (x,))
                return x + self.buf + out

        p, x = torch.tensor(True), torch.randn(1, requires_grad=True)
        fw_gm = self.check(M, (p, x), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic and device != "cpu":
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1]", arg1_1: "b8[]", arg2_1: "f32[8]"):
        clone: "f32[1]" = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None

        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.cond, pred = arg1_1, true_fn = auto_functionalized_subgraph_0, false_fn = auto_functionalized_subgraph_1, _operand0_base_index = 0, _operand1_base_index = 1, _all_bases = [arg2_1, clone], _op_schema = _tree_spec_constant0);  arg1_1 = auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = clone = _tree_spec_constant0 = None
        getitem: "f32[8]" = auto_functionalized_v2[0]
        getitem_1: "f32[8]" = auto_functionalized_v2[1]
        getitem_2: "f32[1]" = auto_functionalized_v2[2];  auto_functionalized_v2 = None

        add: "f32[8]" = torch.ops.aten.add.Tensor(getitem_2, getitem_1);  getitem_2 = None
        add_1: "f32[8]" = torch.ops.aten.add.Tensor(add, getitem);  add = getitem = None

        copy_: "f32[8]" = torch.ops.aten.copy_.default(arg2_1, getitem_1);  arg2_1 = getitem_1 = copy_ = None
        return (add_1,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]", arg1_1: "f32[1]"):
            add: "f32[1]" = torch.ops.aten.add.Tensor(arg1_1, 1)

            add_1: "f32[8]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            add_2: "f32[8]" = torch.ops.aten.add.Tensor(add, add_1)

            copy_: "f32[8]" = torch.ops.aten.copy_.default(arg0_1, add_1);  arg0_1 = add_1 = copy_ = None
            copy__1: "f32[1]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy__1 = None
            return (add_2,)

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[8]", arg1_1: "f32[1]"):
            add: "f32[1]" = torch.ops.aten.add.Tensor(arg1_1, 1)

            add_1: "f32[8]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            add_2: "f32[8]" = torch.ops.aten.add.Tensor(add, add_1)

            copy_: "f32[8]" = torch.ops.aten.copy_.default(arg0_1, add_1);  arg0_1 = add_1 = copy_ = None
            copy__1: "f32[1]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy__1 = None
            return (add_2,)
""",
            )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/5193")
    @parametrize("dynamic", [True, False])
    def test_cond_auto_functionalize_union_input_mutation(self, device, dynamic):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.ones(4, 3, requires_grad=False))

            def forward(self, x, y):
                def true_fn(x):
                    x.add_(1)
                    return x.sin() @ self.buf

                def false_fn(x):
                    self.buf.add_(1)
                    return x.sin() @ self.buf

                x = x.clone()
                ret = torch.cond(x.sum() > 0, true_fn, false_fn, (x,))
                return y + ret + x.sum() + self.buf.sum()

        x, y = (
            torch.randn(3, 4, requires_grad=False),
            torch.randn(1, requires_grad=False),
        )
        fw_gm = self.check(M, (x, y), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic and device != "cpu":
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[3, 4]", arg1_1: "f32[4, 3]", arg2_1: "f32[1]"):
        clone: "f32[3, 4]" = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None

        sum_1: "f32[]" = torch.ops.aten.sum.default(clone)
        gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.cond, pred = gt, true_fn = auto_functionalized_subgraph_0, false_fn = auto_functionalized_subgraph_1, _operand0_base_index = 0, _operand1_base_index = 1, _all_bases = [arg1_1, clone], _op_schema = _tree_spec_constant0);  gt = auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = clone = _tree_spec_constant0 = None
        getitem: "f32[3, 3]" = auto_functionalized_v2[0]
        getitem_1: "f32[4, 3]" = auto_functionalized_v2[1]
        getitem_2: "f32[3, 4]" = auto_functionalized_v2[2];  auto_functionalized_v2 = None

        add: "f32[3, 3]" = torch.ops.aten.add.Tensor(arg2_1, getitem);  arg2_1 = getitem = None
        sum_2: "f32[]" = torch.ops.aten.sum.default(getitem_2);  getitem_2 = None
        add_1: "f32[3, 3]" = torch.ops.aten.add.Tensor(add, sum_2);  add = sum_2 = None
        sum_3: "f32[]" = torch.ops.aten.sum.default(getitem_1)
        add_2: "f32[3, 3]" = torch.ops.aten.add.Tensor(add_1, sum_3);  add_1 = sum_3 = None

        copy_: "f32[4, 3]" = torch.ops.aten.copy_.default(arg1_1, getitem_1);  arg1_1 = getitem_1 = copy_ = None
        return (add_2,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[4, 3]", arg1_1: "f32[3, 4]"):
            add: "f32[3, 4]" = torch.ops.aten.add.Tensor(arg1_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(add)
            mm: "f32[3, 3]" = torch.ops.aten.mm.default(sin, arg0_1);  sin = arg0_1 = None

            copy_: "f32[3, 4]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy_ = None
            return (mm,)

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[4, 3]", arg1_1: "f32[3, 4]"):
            add: "f32[4, 3]" = torch.ops.aten.add.Tensor(arg0_1, 1)

            sin: "f32[3, 4]" = torch.ops.aten.sin.default(arg1_1);  arg1_1 = None
            mm: "f32[3, 3]" = torch.ops.aten.mm.default(sin, add);  sin = None

            copy_: "f32[4, 3]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = copy_ = None
            return (mm,)
""",
            )

    # https://github.com/pytorch/pytorch/issues/201590
    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_cond_auto_functionalize_output_alias_input_raises(self, device, dynamic):
        # A branch that mutates an operand makes cond's schema mutable, which routes
        # cond_func through auto-functionalization.  The branch-output aliasing check
        # must still run on that path.  The exception type depends on which backend
        # wrapper surfaces it, so match on the message.
        def f(pred, x, y):
            def true_fn(x, y):
                y.copy_(x * 2.0)
                return x.view(x.shape)

            def false_fn(x, y):
                y.copy_(x + 1.0)
                return x.view(x.shape)

            return torch.cond(pred, true_fn, false_fn, (x, y))

        pred = torch.tensor(True, device=device)
        x = torch.ones(5, 5, device=device)
        y = torch.zeros(5, 5, device=device)
        with (
            torch.no_grad(),
            self.assertRaisesRegex(
                RuntimeError, "cond_true might be aliasing the input or the output"
            ),
        ):
            torch.compile(f, backend="inductor", fullgraph=True, dynamic=dynamic)(
                pred, x, y
            )

    # https://github.com/pytorch/pytorch/issues/201590
    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_cond_auto_functionalize_output_alias_output_raises(self, device, dynamic):
        # The same check also rejects output-output aliasing: a branch returning one
        # tensor twice. Covered separately because the two kinds come from different
        # maps in check_input_alias_and_mutation.
        def f(pred, x, y):
            def true_fn(x, y):
                y.copy_(x * 2.0)
                out = x + 1.0
                return out, out

            def false_fn(x, y):
                y.copy_(x + 1.0)
                out = x - 1.0
                return out, out

            return torch.cond(pred, true_fn, false_fn, (x, y))

        pred = torch.tensor(True, device=device)
        x = torch.ones(5, 5, device=device)
        y = torch.zeros(5, 5, device=device)
        with (
            torch.no_grad(),
            self.assertRaisesRegex(
                RuntimeError, "cond_true might be aliasing the input or the output"
            ),
        ):
            torch.compile(f, backend="inductor", fullgraph=True, dynamic=dynamic)(
                pred, x, y
            )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_while_loop_auto_functionalize_buffer_mutation(self, device, dynamic):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "buf", torch.ones(8, requires_grad=False, device=device)
                )

            def forward(self, x):
                def cond_fn(x):
                    return x.sum() > 0

                def body_fn(x):
                    x_new = x.add(-1)
                    self.buf.add_(-1)
                    return (x_new + self.buf.sum(),)

                x = x.clone()
                out = while_loop(cond_fn, body_fn, (x,))
                return x + self.buf.sum() + out[0]

        x = torch.tensor([2.0, 1.0], requires_grad=False)
        fw_gm = self.check(M, (x,), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic and device != "cpu":
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2]", arg1_1: "f32[8]"):
        clone: "f32[2]" = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None

        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.while_loop, cond_fn = auto_functionalized_subgraph_0, body_fn = auto_functionalized_subgraph_1, carried_input0 = clone, _additional_input0_base_index = 0, _all_bases = [arg1_1], _op_schema = _tree_spec_constant0);  auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = _tree_spec_constant0 = None
        getitem: "f32[2]" = auto_functionalized_v2[0]
        getitem_1: "f32[8]" = auto_functionalized_v2[1];  auto_functionalized_v2 = None

        sum_1: "f32[]" = torch.ops.aten.sum.default(getitem_1)
        add: "f32[2]" = torch.ops.aten.add.Tensor(clone, sum_1);  clone = sum_1 = None
        add_1: "f32[2]" = torch.ops.aten.add.Tensor(add, getitem);  add = getitem = None

        copy_: "f32[8]" = torch.ops.aten.copy_.default(arg1_1, getitem_1);  arg1_1 = getitem_1 = copy_ = None
        return (add_1,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[2]", arg1_1: "f32[8]"):
            sum_1: "f32[]" = torch.ops.aten.sum.default(arg0_1);  arg0_1 = None
            gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
            return gt

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[2]", arg1_1: "f32[8]"):
            add: "f32[2]" = torch.ops.aten.add.Tensor(arg0_1, -1);  arg0_1 = None

            add_1: "f32[8]" = torch.ops.aten.add.Tensor(arg1_1, -1)

            sum_1: "f32[]" = torch.ops.aten.sum.default(add_1)
            add_2: "f32[2]" = torch.ops.aten.add.Tensor(add, sum_1);  add = sum_1 = None

            copy_: "f32[8]" = torch.ops.aten.copy_.default(arg1_1, add_1);  arg1_1 = add_1 = copy_ = None
            return (add_2,)
""",
            )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_while_loop_auto_functionalize_multiple_buffer_mutation(
        self, device, dynamic
    ):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf1", torch.ones(4, device=device))
                self.register_buffer("buf2", torch.zeros(4, device=device))

            def forward(self, x):
                def cond_fn(x):
                    return x.sum() > 0

                def body_fn(x):
                    self.buf1.add_(x)
                    self.buf2.add_(self.buf1)
                    return (x - 1,)

                return while_loop(cond_fn, body_fn, (x,))

        x = torch.tensor([3.0, 2.0, 1.0, 1.0], requires_grad=False)
        fw_gm = self.check(M, (x,), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic and device != "cpu":
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4]", arg1_1: "f32[4]", arg2_1: "f32[4]"):
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.while_loop, cond_fn = auto_functionalized_subgraph_0, body_fn = auto_functionalized_subgraph_1, carried_input0 = arg0_1, _additional_input0_base_index = 0, _additional_input1_base_index = 1, _all_bases = [arg1_1, arg2_1], _op_schema = _tree_spec_constant0);  auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = arg0_1 = _tree_spec_constant0 = None
        getitem: "f32[4]" = auto_functionalized_v2[0]
        getitem_1: "f32[4]" = auto_functionalized_v2[1]
        getitem_2: "f32[4]" = auto_functionalized_v2[2];  auto_functionalized_v2 = None
        copy_: "f32[4]" = torch.ops.aten.copy_.default(arg1_1, getitem_1);  arg1_1 = getitem_1 = copy_ = None
        copy__1: "f32[4]" = torch.ops.aten.copy_.default(arg2_1, getitem_2);  arg2_1 = getitem_2 = copy__1 = None
        return (getitem,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[4]", arg1_1: "f32[4]", arg2_1: "f32[4]"):
            sum_1: "f32[]" = torch.ops.aten.sum.default(arg0_1);  arg0_1 = None
            gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
            return gt

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[4]", arg1_1: "f32[4]", arg2_1: "f32[4]"):
            add: "f32[4]" = torch.ops.aten.add.Tensor(arg1_1, arg0_1)

            add_1: "f32[4]" = torch.ops.aten.add.Tensor(arg2_1, add)

            sub: "f32[4]" = torch.ops.aten.sub.Tensor(arg0_1, 1);  arg0_1 = None

            copy_: "f32[4]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy_ = None
            copy__1: "f32[4]" = torch.ops.aten.copy_.default(arg2_1, add_1);  arg2_1 = add_1 = copy__1 = None
            return (sub,)
""",
            )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_while_loop_auto_functionalize_buffer_in_cond(self, device, dynamic):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.tensor(0, device=device))

            def forward(self, x):
                def cond_fn(x):
                    self.counter.add_(1)
                    return self.counter < 3

                def body_fn(x):
                    return (x + 1,)

                return while_loop(cond_fn, body_fn, (x,))

        x = torch.tensor([0.0, 0.0], requires_grad=False)
        fw_gm = self.check(M, (x,), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic and device != "cpu":
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2]", arg1_1: "i64[]"):
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.while_loop, cond_fn = auto_functionalized_subgraph_0, body_fn = auto_functionalized_subgraph_1, carried_input0 = arg0_1, _additional_input0_base_index = 0, _all_bases = [arg1_1], _op_schema = _tree_spec_constant0);  auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = arg0_1 = _tree_spec_constant0 = None
        getitem: "f32[2]" = auto_functionalized_v2[0]
        getitem_1: "i64[]" = auto_functionalized_v2[1];  auto_functionalized_v2 = None
        copy_: "i64[]" = torch.ops.aten.copy_.default(arg1_1, getitem_1);  arg1_1 = getitem_1 = copy_ = None
        return (getitem,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[2]", arg1_1: "i64[]"):
            add: "i64[]" = torch.ops.aten.add.Tensor(arg1_1, 1)

            lt: "b8[]" = torch.ops.aten.lt.Scalar(add, 3)

            copy_: "i64[]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy_ = None
            return lt

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[2]", arg1_1: "i64[]"):
            add: "f32[2]" = torch.ops.aten.add.Tensor(arg0_1, 1);  arg0_1 = None
            return (add,)
""",
            )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_while_loop_auto_functionalize_captured_tensor_mutation(
        self, device, dynamic
    ):
        class M(torch.nn.Module):
            def forward(self, x, y):
                def cond_fn(x):
                    return x.sum() > 0

                def body_fn(x):
                    y.add_(-1)
                    return (x + y.sum(),)

                out = while_loop(cond_fn, body_fn, (x,))
                return out[0] + y.sum()

        x = torch.tensor([3.0, 2.0], requires_grad=False)
        y = torch.ones(4, requires_grad=False)

        fw_gm = self.check(M, (x, y), device, dynamic)
        if not TEST_WITH_CROSSREF and not dynamic and device != "cpu":
            print(normalize_gm(fw_gm.print_readable(print_output=False)))
            self.assertExpectedInline(
                normalize_gm(fw_gm.print_readable(print_output=False)),
                """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2]", arg1_1: "f32[4]"):
        auto_functionalized_subgraph_0 = self.auto_functionalized_subgraph_0
        auto_functionalized_subgraph_1 = self.auto_functionalized_subgraph_1
        _tree_spec_constant0 = self._tree_spec_constant0
        auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(torch.ops.higher_order.while_loop, cond_fn = auto_functionalized_subgraph_0, body_fn = auto_functionalized_subgraph_1, carried_input0 = arg0_1, _additional_input0_base_index = 0, _all_bases = [arg1_1], _op_schema = _tree_spec_constant0);  auto_functionalized_subgraph_0 = auto_functionalized_subgraph_1 = arg0_1 = _tree_spec_constant0 = None
        getitem: "f32[2]" = auto_functionalized_v2[0]
        getitem_1: "f32[4]" = auto_functionalized_v2[1];  auto_functionalized_v2 = None

        sum_1: "f32[]" = torch.ops.aten.sum.default(getitem_1)
        add: "f32[2]" = torch.ops.aten.add.Tensor(getitem, sum_1);  getitem = sum_1 = None

        copy_: "f32[4]" = torch.ops.aten.copy_.default(arg1_1, getitem_1);  arg1_1 = getitem_1 = copy_ = None
        return (add,)

    class auto_functionalized_subgraph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[2]", arg1_1: "f32[4]"):
            sum_1: "f32[]" = torch.ops.aten.sum.default(arg0_1);  arg0_1 = None
            gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
            return gt

    class auto_functionalized_subgraph_1(torch.nn.Module):
        def forward(self, arg0_1: "f32[2]", arg1_1: "f32[4]"):
            add: "f32[4]" = torch.ops.aten.add.Tensor(arg1_1, -1)

            sum_1: "f32[]" = torch.ops.aten.sum.default(add)
            add_1: "f32[2]" = torch.ops.aten.add.Tensor(arg0_1, sum_1);  arg0_1 = sum_1 = None

            copy_: "f32[4]" = torch.ops.aten.copy_.default(arg1_1, add);  arg1_1 = add = copy_ = None
            return (add_1,)
""",
            )

    # https://github.com/pytorch/pytorch/issues/195327
    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    @parametrize("mutate_in", ["cond", "body", "both"])
    def test_while_loop_auto_functionalize_pre_mutated_tensor_mutation(
        self, device, dynamic, mutate_in
    ):
        class M(torch.nn.Module):
            def forward(self, y):
                y.mul_(0.8)

                def cond_fn(i, acc):
                    if mutate_in in ("cond", "both"):
                        y.mul_(0.5)
                    return i < 2

                def body_fn(i, acc):
                    if mutate_in in ("body", "both"):
                        y.add_(1.0)
                    return i + 1, acc + y

                i, acc = while_loop(
                    cond_fn,
                    body_fn,
                    (
                        torch.zeros((), dtype=torch.int64, device=y.device),
                        torch.zeros_like(y),
                    ),
                )
                return i, acc, y.clone()

        y = torch.ones(4, requires_grad=False)
        self.check(M, (y,), device, dynamic)

    # https://github.com/pytorch/pytorch/issues/195327
    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_while_loop_auto_functionalize_pre_mutated_tensor_in_cond_zero_iter(
        self, device, dynamic
    ):
        class M(torch.nn.Module):
            def forward(self, y):
                y.mul_(0.8)

                def cond_fn(i, acc):
                    y.mul_(0.5)
                    return i < 0

                def body_fn(i, acc):
                    return i + 1, acc + y

                i, acc = while_loop(
                    cond_fn,
                    body_fn,
                    (
                        torch.zeros((), dtype=torch.int64, device=y.device),
                        torch.zeros_like(y),
                    ),
                )
                return i, acc, y.clone()

        y = torch.ones(4, requires_grad=False)
        self.check(M, (y,), device, dynamic)

    # cond_fn mutating a carried input alone is rejected by
    # functionalization (auto-functionalization does not kick in because
    # no captured tensor is mutated).
    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    def test_while_loop_cond_mutates_carry_raises(self, device):
        def f(x):
            def cond_fn(i, acc):
                acc.mul_(0.99)
                return i < 2

            def body_fn(i, acc):
                return i + 1, acc + 1.0

            return while_loop(
                cond_fn,
                body_fn,
                (torch.zeros((), dtype=torch.int64, device=x.device), x.clone()),
            )

        x = torch.ones(4, device=device)
        with (
            torch.no_grad(),
            self.assertRaisesRegex(
                RuntimeError, "cond_fn might be modifying the input"
            ),
        ):
            torch.compile(f, backend="inductor", fullgraph=True)(x)

    # cond_fn mutates both a carried input and a pre-mutated captured
    # tensor: the captured-tensor mutation makes auto-functionalization
    # kick in, so the carry mutation reaches Inductor's while_loop
    # lowering instead of being rejected up front. The carry's final
    # value must come from body_fn's output, not the pre-loop buffer.
    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_while_loop_cond_mutates_carry_and_pre_mutated_tensor(
        self, device, dynamic
    ):
        class M(torch.nn.Module):
            def forward(self, y):
                y.mul_(0.8)

                def cond_fn(i, acc):
                    acc.mul_(0.99)
                    y.mul_(0.5)
                    return i < 2

                def body_fn(i, acc):
                    return i + 1, acc + y

                i, acc = while_loop(
                    cond_fn,
                    body_fn,
                    (
                        torch.zeros((), dtype=torch.int64, device=y.device),
                        torch.zeros_like(y),
                    ),
                )
                return i, acc, y.clone()

        y = torch.ones(4, requires_grad=False)
        self.check(M, (y,), device, dynamic)

    # https://github.com/pytorch/pytorch/issues/195327
    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipCUDAIf(not PLATFORM_SUPPORTS_TRITON, "triton")
    @parametrize("dynamic", [True, False])
    def test_while_loop_pre_mutated_tensor_in_cond_repeated_calls(
        self, device, dynamic
    ):
        def f(state):
            state.mul_(0.8)

            def cond_fn(i, acc):
                state.mul_(0.5)
                return i < 2

            def body_fn(i, acc):
                return i + 1, acc + state

            i, acc = while_loop(
                cond_fn,
                body_fn,
                (
                    torch.zeros((), dtype=torch.int64, device=state.device),
                    torch.zeros_like(state),
                ),
            )
            return i, acc, state.clone()

        compiled = torch.compile(f, backend="inductor", fullgraph=True, dynamic=dynamic)
        state_eager = torch.ones(4, device=device)
        state_compiled = state_eager.clone()
        with torch.no_grad():
            for _ in range(3):
                expected = f(state_eager)
                actual = compiled(state_compiled)
                self.assertEqual(expected, actual)
                self.assertEqual(state_eager, state_compiled)


instantiate_parametrized_tests(TestAutoFunctionalizeControlFlow)
instantiate_device_type_tests(
    TestAutoFunctionalizeControlFlowDevice, globals(), allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
