# Owner(s): ["module: functorch"]
import torch
from torch._dynamo.testing import EagerAndRecordGraphs
from torch._higher_order_ops.switch import switch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_quantization import skipIfNoDynamoSupport
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    run_tests,
    skipIfCrossRef,
    skipIfTorchDynamo,
    TestCase,
)


@skipIfNoDynamoSupport
class TestSwitchTraced(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        torch._dynamo.reset()
        super().setUp()

    def _check_tracing(self, fn, args, allow_non_fake_inputs=False):
        graphs = {}
        eager_res = fn(*args)
        for tracing_mode in ["symbolic", "real", "fake"]:
            graph = make_fx(
                fn,
                tracing_mode=tracing_mode,
                _allow_non_fake_inputs=allow_non_fake_inputs,
            )(*args)
            graphs[tracing_mode] = graph
            self.assertEqual(graph(*args), eager_res)
        return graphs

    def test_switch_traced_mismatched_output_structure(self):
        from torch._higher_order_ops.switch import switch_op

        def branch0(inp_x):
            return (inp_x.sin(), inp_x.cos())

        def branch1(inp_x):
            return {"a": inp_x.sin(), "b": inp_x.cos()}

        def f(idx, inp_x):
            return switch_op(idx, (branch0, branch1), (inp_x,))

        x = torch.randn(4)
        with self.assertRaisesRegex(
            RuntimeError, "Unmatched output spec from torch.switch branches"
        ):
            make_fx(f)(torch.tensor([0]), x)

    def test_switch_traced_not_nested(self):
        def branch0(inp_x):
            return inp_x.sin()

        def branch1(inp_x):
            return inp_x.cos()

        def branch2(inp_x):
            return inp_x.abs()

        def f(idx, inp_x):
            return switch(idx, (branch0, branch1, branch2), (inp_x,))

        x = torch.randn(4)
        graph = make_fx(f)(torch.tensor([0]), x)
        # The traced graph must dispatch to each branch when fed the
        # corresponding index at runtime, and each case must match eager.
        self.assertEqual(graph(torch.tensor([0]), x), branch0(x))
        self.assertEqual(graph(torch.tensor([1]), x), branch1(x))
        self.assertEqual(graph(torch.tensor([2]), x), branch2(x))
        # Clamped indices must match the first/last branch.
        self.assertEqual(graph(torch.tensor([-1]), x), branch0(x))
        self.assertEqual(graph(torch.tensor([99]), x), branch2(x))

        # And the same under symbolic tracing.
        graph = make_fx(f, tracing_mode="symbolic")(torch.tensor([0]), x)
        for i, fn in enumerate((branch0, branch1, branch2)):
            self.assertEqual(graph(torch.tensor([i]), x), fn(x))

    def test_switch_tracing_all_modes(self):
        def branch0(inp_x):
            return inp_x.sin()

        def branch1(inp_x):
            return inp_x.cos()

        def branch2(inp_x):
            return inp_x.abs()

        def f(idx, inp_x):
            return switch(idx, (branch0, branch1, branch2), (inp_x,))

        # Exercise the helper, which round-trips through symbolic / real /
        # fake and asserts graph(*args) == eager for each.
        self._check_tracing(f, (torch.tensor([1]), torch.randn(4)))

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipIfCrossRef  # Arg order changes with crossref
    def test_switch_simple_capture_check_graph(self):
        def f(idx, inp_x):
            branches = (
                lambda inp_x: inp_x.sin(),
                lambda inp_x: inp_x.cos(),
                lambda inp_x: inp_x.abs(),
            )
            return switch(idx, branches, (inp_x,))

        x = torch.randn(4)

        backend = EagerAndRecordGraphs()
        torch.compile(f, backend=backend)(torch.tensor([1]), x)
        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]

        # Pin down the outer graph: each branch is installed as a submodule
        # named switch_branch{i}_0 and the HOP is called with the full list.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, L_inp_x_ : torch.Tensor, L_idx_ : torch.Tensor):
    l_inp_x_ = L_inp_x_
    l_idx_ = L_idx_
    index = l_idx_.clamp(0, 2);  l_idx_ = None
    switch_branch0_0 = self.switch_branch0_0
    switch_branch1_0 = self.switch_branch1_0
    switch_branch2_0 = self.switch_branch2_0
    switch = torch.ops.higher_order.switch(index, [switch_branch0_0, switch_branch1_0, switch_branch2_0], (l_inp_x_,));  index = switch_branch0_0 = switch_branch1_0 = switch_branch2_0 = l_inp_x_ = None
    getitem = switch[0];  switch = None
    return (getitem,)""",
        )
        # Each branch is a single op applied to the lifted input.
        self.assertExpectedInline(
            gm.switch_branch0_0.code.strip(),
            """\
def forward(self, l_inp_x_):
    l_inp_x__1 = l_inp_x_
    sin = l_inp_x__1.sin();  l_inp_x__1 = None
    return (sin,)""",
        )
        self.assertExpectedInline(
            gm.switch_branch1_0.code.strip(),
            """\
def forward(self, l_inp_x_):
    l_inp_x__1 = l_inp_x_
    cos = l_inp_x__1.cos();  l_inp_x__1 = None
    return (cos,)""",
        )
        self.assertExpectedInline(
            gm.switch_branch2_0.code.strip(),
            """\
def forward(self, l_inp_x_):
    l_inp_x__1 = l_inp_x_
    abs_1 = l_inp_x__1.abs();  l_inp_x__1 = None
    return (abs_1,)""",
        )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipIfCrossRef  # Arg order changes with crossref
    def test_switch_lifted_args_check_graph(self):
        # When different branches close over different tensors, dynamo must
        # union the free variables across branches so every branch graph
        # shares the same placeholder signature and the HOP receives the
        # full union as operands. This pins down _merge_graph_inputs.
        a = torch.ones(2, 3)
        b = torch.ones(2, 3) + 1
        c = torch.ones(2, 3) * 2

        def branch0(inp_x):
            return inp_x + a

        def branch1(inp_x):
            return inp_x + b

        def branch2(inp_x):
            return inp_x + c

        def f(idx, inp_x):
            return switch(idx, (branch0, branch1, branch2), (inp_x,))

        backend = EagerAndRecordGraphs()
        torch.compile(f, backend=backend)(torch.tensor([1]), torch.randn(2, 3))
        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]

        # The outer graph lifts all three closure cells and passes the full
        # union as switch operands (cells first, then the explicit operand x).
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, L_inp_x_ : torch.Tensor, L_idx_ : torch.Tensor, L_branch0_closure_0_cell_contents : torch.Tensor, L_branch1_closure_0_cell_contents : torch.Tensor, L_branch2_closure_0_cell_contents : torch.Tensor):
    l_inp_x_ = L_inp_x_
    l_idx_ = L_idx_
    l_branch0_closure_0_cell_contents = L_branch0_closure_0_cell_contents
    l_branch1_closure_0_cell_contents = L_branch1_closure_0_cell_contents
    l_branch2_closure_0_cell_contents = L_branch2_closure_0_cell_contents
    index = l_idx_.clamp(0, 2);  l_idx_ = None
    switch_branch0_0 = self.switch_branch0_0
    switch_branch1_0 = self.switch_branch1_0
    switch_branch2_0 = self.switch_branch2_0
    switch = torch.ops.higher_order.switch(index, [switch_branch0_0, switch_branch1_0, switch_branch2_0], (l_inp_x_, l_branch0_closure_0_cell_contents, l_branch1_closure_0_cell_contents, l_branch2_closure_0_cell_contents));  index = switch_branch0_0 = switch_branch1_0 = switch_branch2_0 = l_inp_x_ = l_branch0_closure_0_cell_contents = l_branch1_closure_0_cell_contents = l_branch2_closure_0_cell_contents = None
    getitem = switch[0];  switch = None
    return (getitem,)""",
        )
        # Every branch submodule exposes the same placeholder signature —
        # the union of all closures plus the operand — even though each
        # branch only reads one of the closure cells.
        self.assertExpectedInline(
            gm.switch_branch0_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_branch0_closure_0_cell_contents_branch0, l_branch1_closure_0_cell_contents_branch1, l_branch2_closure_0_cell_contents_branch2):
    l_inp_x__1 = l_inp_x_
    add = l_inp_x__1 + l_branch0_closure_0_cell_contents_branch0;  l_inp_x__1 = l_branch0_closure_0_cell_contents_branch0 = None
    return (add,)""",
        )
        self.assertExpectedInline(
            gm.switch_branch1_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_branch0_closure_0_cell_contents_branch0, l_branch1_closure_0_cell_contents_branch1, l_branch2_closure_0_cell_contents_branch2):
    l_inp_x__1 = l_inp_x_
    add = l_inp_x__1 + l_branch1_closure_0_cell_contents_branch1;  l_inp_x__1 = l_branch1_closure_0_cell_contents_branch1 = None
    return (add,)""",
        )
        self.assertExpectedInline(
            gm.switch_branch2_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_branch0_closure_0_cell_contents_branch0, l_branch1_closure_0_cell_contents_branch1, l_branch2_closure_0_cell_contents_branch2):
    l_inp_x__1 = l_inp_x_
    add = l_inp_x__1 + l_branch2_closure_0_cell_contents_branch2;  l_inp_x__1 = l_branch2_closure_0_cell_contents_branch2 = None
    return (add,)""",
        )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipIfCrossRef  # Arg order changes with crossref
    def test_switch_lifted_args_dedup_check_graph(self):
        a = torch.ones(2, 3)
        b = torch.ones(2, 3) + 1
        c = torch.ones(2, 3) * 2

        # branch0 closes over {a, b}, branch1 over {a, b, c}, branch2 over {c}.
        # No leaf is in *all* three -> shared block is empty; `a` is lifted by
        # branches 0+1, `b` by branches 0+1, `c` by branches 1+2.
        def branch0(inp_x):
            return inp_x + a + b

        def branch1(inp_x):
            return inp_x + a + b + c

        def branch2(inp_x):
            return inp_x + c

        def f(idx, inp_x):
            return switch(idx, (branch0, branch1, branch2), (inp_x,))

        backend = EagerAndRecordGraphs()
        torch.compile(f, backend=backend, fullgraph=True)(
            torch.tensor([1]), torch.randn(2, 3)
        )

        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]
        # The outer operand tuple lists `a`, `b`, `c` exactly once each, with
        # no duplicates from the per-branch unique lists.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, L_inp_x_ : torch.Tensor, L_idx_ : torch.Tensor, L_branch0_closure_0_cell_contents : torch.Tensor, L_branch0_closure_1_cell_contents : torch.Tensor, L_branch1_closure_2_cell_contents : torch.Tensor):
    l_inp_x_ = L_inp_x_
    l_idx_ = L_idx_
    l_branch0_closure_0_cell_contents = L_branch0_closure_0_cell_contents
    l_branch0_closure_1_cell_contents = L_branch0_closure_1_cell_contents
    l_branch1_closure_2_cell_contents = L_branch1_closure_2_cell_contents
    index = l_idx_.clamp(0, 2);  l_idx_ = None
    switch_branch0_0 = self.switch_branch0_0
    switch_branch1_0 = self.switch_branch1_0
    switch_branch2_0 = self.switch_branch2_0
    switch = torch.ops.higher_order.switch(index, [switch_branch0_0, switch_branch1_0, switch_branch2_0], (l_inp_x_, l_branch0_closure_0_cell_contents, l_branch0_closure_1_cell_contents, l_branch1_closure_2_cell_contents));  index = switch_branch0_0 = switch_branch1_0 = switch_branch2_0 = l_inp_x_ = l_branch0_closure_0_cell_contents = l_branch0_closure_1_cell_contents = l_branch1_closure_2_cell_contents = None
    getitem = switch[0];  switch = None
    return (getitem,)""",
        )
        # Every branch submodule shares the same placeholder signature,
        # listing each of {a, b, c} once. The "_branch0" / "_branch2" suffixes
        # reflect which branch first lifted the leaf.
        self.assertExpectedInline(
            gm.switch_branch0_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_branch0_closure_0_cell_contents_branch0, l_branch0_closure_1_cell_contents_branch0, l_branch1_closure_2_cell_contents_branch1):
    l_inp_x__1 = l_inp_x_
    add = l_inp_x__1 + l_branch0_closure_0_cell_contents_branch0;  l_inp_x__1 = l_branch0_closure_0_cell_contents_branch0 = None
    add_1 = add + l_branch0_closure_1_cell_contents_branch0;  add = l_branch0_closure_1_cell_contents_branch0 = None
    return (add_1,)""",
        )
        self.assertExpectedInline(
            gm.switch_branch1_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_branch0_closure_0_cell_contents_branch0, l_branch0_closure_1_cell_contents_branch0, l_branch1_closure_2_cell_contents_branch1):
    l_inp_x__1 = l_inp_x_
    add = l_inp_x__1 + l_branch0_closure_0_cell_contents_branch0;  l_inp_x__1 = l_branch0_closure_0_cell_contents_branch0 = None
    add_1 = add + l_branch0_closure_1_cell_contents_branch0;  add = l_branch0_closure_1_cell_contents_branch0 = None
    add_2 = add_1 + l_branch1_closure_2_cell_contents_branch1;  add_1 = l_branch1_closure_2_cell_contents_branch1 = None
    return (add_2,)""",
        )
        self.assertExpectedInline(
            gm.switch_branch2_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_branch0_closure_0_cell_contents_branch0, l_branch0_closure_1_cell_contents_branch0, l_branch1_closure_2_cell_contents_branch1):
    l_inp_x__1 = l_inp_x_
    add = l_inp_x__1 + l_branch1_closure_2_cell_contents_branch1;  l_inp_x__1 = l_branch1_closure_2_cell_contents_branch1 = None
    return (add,)""",
        )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipIfCrossRef  # Arg order changes with crossref
    def test_switch_constant_index_specialization_check_graph(self):
        # When the index is a Python constant, dynamo specializes into the
        # selected branch and the switch HOP is not emitted at all. The
        # captured graph contains only the ops of branches[idx].
        def branch0(inp_x):
            return inp_x.sin()

        def branch1(inp_x):
            return inp_x.cos()

        def branch2(inp_x):
            return inp_x.abs()

        branches = (branch0, branch1, branch2)

        backend = EagerAndRecordGraphs()
        torch.compile(
            lambda inp_x: switch(1, branches, (inp_x,)),
            backend=backend,
            fullgraph=True,
        )(torch.randn(4))

        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]
        # No switch HOP in the graph — only branch1's cos op survives.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, L_inp_x_ : torch.Tensor):
    l_inp_x_ = L_inp_x_
    cos = l_inp_x_.cos();  l_inp_x_ = None
    return (cos,)""",
        )
        # And no branch submodules were installed because the HOP never ran.
        self.assertEqual(list(dict(gm.named_children()).keys()), [])

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipIfCrossRef  # Arg order changes with crossref
    def test_switch_index_type_specialization_check_graph(self):
        # Pin down dynamo's specialization behavior by index type.
        # Python int -> specialize: HOP is not emitted, only branches[idx]'s ops survive.
        # SymInt or Tensor -> no specialize: HOP is emitted with all branches as submodules.
        def branch0(inp_x):
            return inp_x.sin()

        def branch1(inp_x):
            return inp_x.cos()

        def branch2(inp_x):
            return inp_x.abs()

        branches = (branch0, branch1, branch2)

        def fn(idx, inp_x):
            return switch(idx, branches, (inp_x,))

        x = torch.randn(4)

        # 1. Python int: dynamo specializes into branch1; HOP is not emitted.
        torch._dynamo.reset()
        backend = EagerAndRecordGraphs()
        torch.compile(fn, backend=backend, fullgraph=True)(1, x)
        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]
        self.assertNotIn("higher_order.switch", gm.code)
        self.assertEqual(list(dict(gm.named_children()).keys()), [])

        # 2. SymInt: derive the index from a dynamically-shaped tensor's
        # `.shape` so it is genuinely symbolic at trace time. No specialization;
        # HOP captures all branches.
        def fn_symint(idx_carrier, inp_x):
            idx = idx_carrier.shape[0] - 1
            return switch(idx, branches, (inp_x,))

        idx_carrier = torch.zeros(2)  # shape[0]-1 == 1 -> branch1 at runtime
        torch._dynamo.mark_dynamic(idx_carrier, 0)

        torch._dynamo.reset()
        backend = EagerAndRecordGraphs()
        torch.compile(fn_symint, backend=backend, fullgraph=True)(idx_carrier, x)
        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]
        self.assertIn("higher_order.switch", gm.code)
        self.assertEqual(
            sorted(dict(gm.named_children()).keys()),
            ["switch_branch0_0", "switch_branch1_0", "switch_branch2_0"],
        )

        # 3. Tensor: no specialization; HOP captures all branches.
        torch._dynamo.reset()
        backend = EagerAndRecordGraphs()
        torch.compile(fn, backend=backend, fullgraph=True)(torch.tensor([1]), x)
        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]
        self.assertIn("higher_order.switch", gm.code)
        self.assertEqual(
            sorted(dict(gm.named_children()).keys()),
            ["switch_branch0_0", "switch_branch1_0", "switch_branch2_0"],
        )

    @skipIfTorchDynamo("Graph is not captured by backend if test with dynamo")
    @skipIfCrossRef  # Arg order changes with crossref
    def test_switch_nn_module_lifted_check_graph(self):
        # nn.Module branches: every parameter of every branch's module is
        # lifted into the HOP operand tuple, and each branch's submodule
        # signature accepts the full union. Reads of foreign parameters
        # are present in the signature but unused inside the branch body.
        linear0 = torch.nn.Linear(4, 3)
        linear1 = torch.nn.Linear(4, 3)

        backend = EagerAndRecordGraphs()
        torch.compile(
            lambda idx, inp_x: switch(idx, (linear0, linear1), (inp_x,)),
            backend=backend,
            fullgraph=True,
        )(torch.tensor([1]), torch.randn(2, 4))

        self.assertEqual(len(backend.graphs), 1)
        gm = backend.graphs[0]

        # Both modules' weights AND biases are lifted into the HOP operand
        # tuple, in sorted order of their placeholder names.
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, L_inp_x_ : torch.Tensor, L_idx_ : torch.Tensor, L_linear0_parameters_weight_ : torch.nn.parameter.Parameter, L_linear0_parameters_bias_ : torch.nn.parameter.Parameter, L_linear1_parameters_weight_ : torch.nn.parameter.Parameter, L_linear1_parameters_bias_ : torch.nn.parameter.Parameter):
    l_inp_x_ = L_inp_x_
    l_idx_ = L_idx_
    l_linear0_parameters_weight_ = L_linear0_parameters_weight_
    l_linear0_parameters_bias_ = L_linear0_parameters_bias_
    l_linear1_parameters_weight_ = L_linear1_parameters_weight_
    l_linear1_parameters_bias_ = L_linear1_parameters_bias_
    index = l_idx_.clamp(0, 1);  l_idx_ = None
    switch_branch0_0 = self.switch_branch0_0
    switch_branch1_0 = self.switch_branch1_0
    switch = torch.ops.higher_order.switch(index, [switch_branch0_0, switch_branch1_0], (l_inp_x_, l_linear0_parameters_bias_, l_linear0_parameters_weight_, l_linear1_parameters_bias_, l_linear1_parameters_weight_));  index = switch_branch0_0 = switch_branch1_0 = l_inp_x_ = l_linear0_parameters_bias_ = l_linear0_parameters_weight_ = l_linear1_parameters_bias_ = l_linear1_parameters_weight_ = None
    getitem = switch[0];  switch = None
    return (getitem,)""",
        )
        # Each branch submodule receives the full union but only reads its
        # own module's parameters.
        self.assertExpectedInline(
            gm.switch_branch0_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_linear0_parameters_bias__branch0, l_linear0_parameters_weight__branch0, l_linear1_parameters_bias__branch1, l_linear1_parameters_weight__branch1):
    l_inp_x__1 = l_inp_x_
    linear = torch._C._nn.linear(l_inp_x__1, l_linear0_parameters_weight__branch0, l_linear0_parameters_bias__branch0);  l_inp_x__1 = l_linear0_parameters_weight__branch0 = l_linear0_parameters_bias__branch0 = None
    return (linear,)""",
        )
        self.assertExpectedInline(
            gm.switch_branch1_0.code.strip(),
            """\
def forward(self, l_inp_x_, l_linear0_parameters_bias__branch0, l_linear0_parameters_weight__branch0, l_linear1_parameters_bias__branch1, l_linear1_parameters_weight__branch1):
    l_inp_x__1 = l_inp_x_
    linear = torch._C._nn.linear(l_inp_x__1, l_linear1_parameters_weight__branch1, l_linear1_parameters_bias__branch1);  l_inp_x__1 = l_linear1_parameters_weight__branch1 = l_linear1_parameters_bias__branch1 = None
    return (linear,)""",
        )


instantiate_parametrized_tests(TestSwitchTraced)


if __name__ == "__main__":
    run_tests()
