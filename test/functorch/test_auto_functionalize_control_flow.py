# Owner(s): ["module: functorch"]
import torch
import torch.utils._pytree as pytree
from functorch.experimental import control_flow
from torch._dynamo.testing import AotEagerAndRecordGraphs, normalize_gm
from torch._higher_order_ops.scan import scan
from torch._higher_order_ops.switch import switch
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


instantiate_parametrized_tests(TestAutoFunctionalizeControlFlow)


if __name__ == "__main__":
    run_tests()
