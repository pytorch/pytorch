# Owner(s): ["module: functorch"]
import functools

import torch
from torch._dynamo.testing import AotEagerAndRecordGraphs
from torch._higher_order_ops.scan import _fake_scan, scan
from torch.testing._internal.common_quantization import skipIfNoDynamoSupport
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
)


@skipIfNoDynamoSupport
class TestScanTraced(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        torch._dynamo.reset()
        super().setUp()

    def test_scan_functionalized_elem_mutation(self):
        def add1(x, y):
            x.add_(4)
            return x + y, x + y

        def f(init, xs):
            return scan(add1, init, xs, dim=1)

        example_inputs = torch.ones(5, 7, 4)
        example_init = torch.ones(5, 4)
        functional_f = torch.func.functionalize(f)
        with self.assertRaisesRegex(
            # TODO: Fix this so that the HOPs show similar errors for functionalization
            # This is the Exception with PYTORCH_TEST_WITH_DYNAMO=0
            # RuntimeError,
            # "torch.scan might be modifying the input!",
            # This is the Exception with PYTORCH_TEST_WITH_DYNAMO=1
            # torch._dynamo.exc.TorchDynamoException,
            # "Unexpected exception when running generated GraphModule.*"
            Exception,
            ".*",
        ):
            functional_f(example_init, example_inputs)

        def add2(x, y):
            y.add_(4)
            return x + y, x + y

        def f(init, xs):
            return scan(add2, init, xs, dim=1)

        functional_f = torch.func.functionalize(f)
        with self.assertRaisesRegex(
            # TODO: Fix this so that the HOPs show similar errors for functionalization
            # Should be
            # This is the Exception with PYTORCH_TEST_WITH_DYNAMO=0
            # RuntimeError,
            # "torch.scan might be modifying the input!",
            # This is the Exception with PYTORCH_TEST_WITH_DYNAMO=1
            # torch._dynamo.exc.TorchDynamoException,
            # "Unexpected exception when running generated GraphModule.*"
            Exception,
            ".*",
        ):
            functional_f(example_init, example_inputs)

    @skipIfTorchDynamo("don't test compile on compile")
    @parametrize("use_vmap", [False, True])
    def test_scan_joint_graph_keeps_node_meta(self, use_vmap):
        # Scan re-traces its body twice to build the joint graph that min-cut
        # partitions. An annotate() region set in the body must survive both.
        # Under vmap, scan's batch rule hands the joint-graph builder a wrapper
        # around the body graph, not the graph itself.
        from torch.fx.traceback import annotate

        def body(carry, x):
            with annotate({"region": "keep"}):
                y = carry.sin()
                z = x + 1
            return y * z, y.new_zeros(())

        if use_vmap:

            def f(init, xs):
                return torch.func.vmap(
                    lambda i, x: scan(body, i, x)[0], in_dims=(1, 2)
                )(init, xs)

            init = torch.randn(4, 2, requires_grad=True)
            xs = torch.randn(3, 4, 2, requires_grad=True)
        else:

            def f(init, xs):
                return scan(body, init, xs)[0]

            init = torch.randn(4, requires_grad=True)
            xs = torch.randn(3, 4, requires_grad=True)

        backend = AotEagerAndRecordGraphs()
        out = torch.compile(f, backend=backend, fullgraph=True)(init, xs)
        init_e = init.detach().clone().requires_grad_()
        xs_e = xs.detach().clone().requires_grad_()
        out_e = f(init_e, xs_e)
        self.assertEqual(out, out_e)
        out.sum().backward()
        out_e.sum().backward()
        self.assertEqual(init.grad, init_e.grad)
        self.assertEqual(xs.grad, xs_e.grad)

        # The forward and backward bodies are min-cut's output, and each holds
        # an annotated node: min-cut recomputes the add in the backward body.
        # Without vmap it recomputes the sin too; under vmap it saves the sin.
        # Every copy must keep the region.
        sin = torch.ops.aten.sin.default
        for gm in (*backend.fw_graphs, *backend.bw_graphs):
            (scan_node,) = gm.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.scan
            )
            body_gm = getattr(gm, scan_node.args[0].target)
            nodes = [
                n
                for n in body_gm.graph.nodes
                if n.target in (sin, torch.ops.aten.add.Tensor)
            ]
            self.assertGreater(len(nodes), 0)
            if not use_vmap:
                self.assertTrue(any(n.target == sin for n in nodes))
            for n in nodes:
                self.assertEqual(n.meta.get("custom"), {"region": "keep"})

    @skipIfTorchDynamo("don't test compile on compile")
    def test_scan_recompute_tag_steers_partition(self):
        # A "recompute" tag on a node in the scan body decides whether min-cut
        # saves it for the backward or recomputes it there.
        from torch.utils.checkpoint import CheckpointPolicy

        def body(carry, x):
            y = carry.sin()
            return y.cos() * x, y.new_zeros(())

        def f(init, xs):
            return scan(body, init, xs)[0]

        def saved_by_forward_body(policy):
            torch._dynamo.reset()
            record = AotEagerAndRecordGraphs()

            def backend(gm, example_inputs):
                # Tag the sin in Dynamo's body graph, before AOTAutograd runs.
                for mod in gm.modules():
                    if mod is not gm and isinstance(mod, torch.fx.GraphModule):
                        for node in mod.graph.nodes:
                            if node.target in (torch.sin, "sin"):
                                node.meta["recompute"] = policy
                return record(gm, example_inputs)

            init = torch.randn(4, requires_grad=True)
            xs = torch.randn(3, 4, requires_grad=True)
            torch.compile(f, backend=backend, fullgraph=True)(init, xs)
            (fw_gm,) = record.fw_graphs
            (scan_node,) = fw_gm.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.scan
            )
            body_gm = getattr(fw_gm, scan_node.args[0].target)
            return [n.target for n in body_gm.graph.output_node().args[0]]

        sin = torch.ops.aten.sin.default
        self.assertIn(sin, saved_by_forward_body(CheckpointPolicy.MUST_SAVE))
        self.assertNotIn(sin, saved_by_forward_body(CheckpointPolicy.PREFER_RECOMPUTE))

    @skipIfTorchDynamo("don't test compile on compile")
    def test_scan_recompute_tag_steers_partition_under_vmap(self):
        # Same as test_scan_recompute_tag_steers_partition, under vmap. The
        # batched forward body saves permuted copies, never the sin itself, so
        # check the backward body: it recomputes the sin only when allowed.
        from torch.utils.checkpoint import CheckpointPolicy

        def body(carry, x):
            y = carry.sin()
            return y.cos() * x, y.new_zeros(())

        def f(init, xs):
            return torch.func.vmap(lambda i, x: scan(body, i, x)[0], in_dims=(1, 2))(
                init, xs
            )

        def sins_in_backward_body(policy):
            torch._dynamo.reset()
            record = AotEagerAndRecordGraphs()

            def backend(gm, example_inputs):
                # Tag the sin in Dynamo's body graph, before AOTAutograd runs.
                for mod in gm.modules():
                    if mod is not gm and isinstance(mod, torch.fx.GraphModule):
                        for node in mod.graph.nodes:
                            if node.target in (torch.sin, "sin"):
                                node.meta["recompute"] = policy
                return record(gm, example_inputs)

            init = torch.randn(4, 2, requires_grad=True)
            xs = torch.randn(3, 4, 2, requires_grad=True)
            torch.compile(f, backend=backend, fullgraph=True)(init, xs).sum().backward()
            (bw_gm,) = record.bw_graphs
            (scan_node,) = bw_gm.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.scan
            )
            body_gm = getattr(bw_gm, scan_node.args[0].target)
            return body_gm.graph.find_nodes(
                op="call_function", target=torch.ops.aten.sin.default
            )

        self.assertEqual(sins_in_backward_body(CheckpointPolicy.MUST_SAVE), [])
        self.assertNotEqual(
            sins_in_backward_body(CheckpointPolicy.PREFER_RECOMPUTE), []
        )

    @skipIfTorchDynamo("don't test compile on compile")
    def test_scan_recompute_tag_on_complex_symint(self):
        # Under dynamic shapes, x.shape[0] * x.shape[1] is a complex SymInt
        # node. Scan can't save it across the forward/backward boundary, so it
        # overrides the body's tag with MUST_RECOMPUTE, and rejects MUST_SAVE.
        from torch.utils.checkpoint import CheckpointPolicy

        def body(carry, x):
            y = carry.sin() * (x.shape[0] * x.shape[1])
            return y.cos() * x, y.new_zeros(())

        def f(init, xs):
            return scan(body, init, xs)[0]

        init = torch.randn(4, 5, requires_grad=True)
        xs = torch.randn(3, 4, 5, requires_grad=True)
        expected = torch.autograd.grad(f(init, xs).sum(), (init, xs))

        def compile_with_tags(symint_policy, tensor_policy):
            torch._dynamo.reset()
            record = AotEagerAndRecordGraphs()

            def backend(gm, example_inputs):
                # Tag every node in the body, SymInt ops included.
                for mod in gm.modules():
                    if mod is not gm and isinstance(mod, torch.fx.GraphModule):
                        for node in mod.graph.nodes:
                            if node.op == "call_function":
                                val = node.meta.get("example_value")
                                node.meta["recompute"] = (
                                    symint_policy
                                    if isinstance(val, torch.SymInt)
                                    else tensor_policy
                                )
                return record(gm, example_inputs)

            out = torch.compile(f, backend=backend, fullgraph=True, dynamic=True)(
                init, xs
            )
            self.assertEqual(torch.autograd.grad(out.sum(), (init, xs)), expected)
            (fw_gm,) = record.fw_graphs
            (scan_node,) = fw_gm.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.scan
            )
            body_gm = getattr(fw_gm, scan_node.args[0].target)
            return len(body_gm.graph.output_node().args[0])

        for policy in (
            CheckpointPolicy.PREFER_SAVE,
            CheckpointPolicy.PREFER_RECOMPUTE,
            CheckpointPolicy.MUST_RECOMPUTE,
        ):
            compile_with_tags(policy, policy)

        # Tags still steer the tensor nodes: MUST_SAVE on them also saves y.
        self.assertGreater(
            compile_with_tags(
                CheckpointPolicy.PREFER_RECOMPUTE, CheckpointPolicy.MUST_SAVE
            ),
            compile_with_tags(None, None),
        )

        with self.assertRaisesRegex(
            RuntimeError,
            r"Node mul\w* computes the SymInt expression .* is tagged "
            r"CheckpointPolicy.MUST_SAVE\. .* can't be saved across the "
            r"forward/backward boundary",
        ):
            compile_with_tags(CheckpointPolicy.MUST_SAVE, CheckpointPolicy.MUST_SAVE)

    @skipIfTorchDynamo("don't test compile on compile")
    def test_scan_dropout_in_checkpointed_body(self):
        # Checkpoint tags dropout for recompute. The backward must still use
        # the forward's mask, not draw a new one.
        from torch.utils.checkpoint import (
            checkpoint,
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        def policy_fn(ctx, func, *args, **kwargs):
            if func == torch.ops.aten.sin.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.MUST_RECOMPUTE

        def region(c, w):
            return torch.nn.functional.dropout(c @ w, 0.5).sin()

        sac = functools.partial(create_selective_checkpoint_contexts, policy_fn)
        cases = [(c, b) for c in (None, sac) for b in ("aot_eager", "inductor")]
        for context_fn, backend in cases:
            kwargs = {"context_fn": context_fn} if context_fn else {}

            def body(c, w):
                y = checkpoint(region, c, w, use_reentrant=False, **kwargs)
                return y, y.clone()

            with self.subTest(sac=context_fn is not None, backend=backend):
                torch._dynamo.reset()
                init = torch.randn(2, 4, requires_grad=True)
                xs = torch.randn(3, 4, 4, requires_grad=True)
                f = torch.compile(scan, backend=backend, fullgraph=True)
                carry, ys = f(body, init, xs)
                grads = torch.autograd.grad(carry.sum() + ys.sum(), (init, xs))

                # Eager rerun with the masks read back from ys.
                c, outs = init, []
                for t in range(3):
                    c = (c @ xs[t] * (ys[t] != 0) * 2).sin()
                    outs.append(c)
                out = c.sum() + torch.stack(outs).sum()
                expected = torch.autograd.grad(out, (init, xs))
                self.assertEqual(grads, expected, atol=6e-05, rtol=6e-06)

    def test_scan_functionalized_elem_alias(self):
        def add(x, y):
            return x, x

        def f(init, xs):
            return scan(add, init, xs, dim=1)

        example_inputs = torch.ones(5, 7, 4)
        example_init = torch.ones(5, 4)
        functional_f = torch.func.functionalize(f)
        with self.assertRaisesRegex(
            # TODO: Fix this so that the HOPs show similar errors for functionalization
            # Should be
            # This is the Exception with PYTORCH_TEST_WITH_DYNAMO=0
            # torch._dynamo.exc.Unsupported,
            # "Encountered aliasing during higher order op tracing for HOP.*"
            # This is the Exception with PYTORCH_TEST_WITH_DYNAMO=1
            # torch._dynamo.exc.UncapturedHigherOrderOpError,
            # r"Higher Order Operator: torch\.ops\.higher_order\.scan",
            Exception,
            ".*",
        ):
            functional_f(example_init, example_inputs)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_scan_in_vmap_simple(self):
        x = torch.randn(3, 4, 4)
        y = torch.randn(4, 2)
        zeros = torch.zeros(2, 3)

        def combine_fn(init, xs):
            return init.clone(), xs @ y

        def fn(scan_op, x, y):
            def inner_fn(zeros, x, y):
                x = x.view(2, 2, 4)

                return scan_op(
                    combine_fn,
                    zeros,
                    x,
                )

            return torch.vmap(inner_fn, in_dims=(1, 0, None))(zeros, x, y)

        out = fn(scan, x, y)
        compile_out = torch.compile(fn)(scan, x, y)
        exp = fn(_fake_scan, x, y)
        self.assertEqual(out, exp)
        self.assertEqual(out, compile_out)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_scan_in_vmap_complex_ops(self):
        # Test with various operations requiring shape reasoning
        x = torch.randn(4, 5, 3, 2)
        init = torch.randn(4, 3, 2)
        weight = torch.randn(3, 3)

        def combine_fn(carry, xs):
            # carry: (3, 2), xs: (3, 2)
            intermediate = torch.nn.functional.relu(carry)
            xs_t = xs.transpose(0, 1)  # (2, 3)
            result = xs_t @ weight  # (2, 3)
            new_carry = intermediate + result.transpose(0, 1)  # Back to (3, 2)
            output = torch.sin(carry).sum() + torch.cos(xs).mean()
            return new_carry, output

        def fn(scan_op, x, init):
            def inner_fn(x, init):
                return scan_op(combine_fn, init, x)

            return torch.vmap(inner_fn, in_dims=(0, 0))(x, init)

        out = fn(scan, x, init)
        compile_out = torch.compile(fn)(scan, x, init)
        exp = fn(_fake_scan, x, init)

        self.assertEqual(out, exp)
        self.assertEqual(compile_out, exp)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_scan_in_vmap_unbatched_x(self):
        # Test with various operations requiring shape reasoning
        x = torch.randn(5, 3, 2)
        init = torch.randn(4, 3, 2)
        weight = torch.randn(3, 3)

        def combine_fn(carry, xs):
            # carry: (3, 2), xs: (3, 2)
            intermediate = torch.nn.functional.relu(carry)
            xs_t = xs.transpose(0, 1)  # (2, 3)
            result = xs_t @ weight  # (2, 3)
            new_carry = intermediate + result.transpose(0, 1)  # Back to (3, 2)
            output = torch.sin(carry).sum() + torch.cos(xs).mean()
            return new_carry, output

        def fn(scan_op, x, init):
            def inner_fn(x, init):
                return scan_op(combine_fn, init, x)

            return torch.vmap(inner_fn, in_dims=(None, 0))(x, init)

        out = fn(scan, x, init)
        compile_out = torch.compile(fn)(scan, x, init)
        exp = fn(_fake_scan, x, init)

        self.assertEqual(out, exp)
        self.assertEqual(compile_out, exp)

    @skipIfTorchDynamo("not a dynamo test")
    def test_scan_in_vmap_unbatched_init_error(self):
        # Test with various operations requiring shape reasoning
        x = torch.randn(4, 5, 3, 2)
        init = torch.randn(4, 3, 2)
        weight = torch.randn(3, 3)

        def combine_fn(carry, xs):
            # carry: (3, 2), xs: (3, 2)
            intermediate = torch.nn.functional.relu(carry)
            xs_t = xs.transpose(0, 1)  # (2, 3)
            result = xs_t @ weight  # (2, 3)
            new_carry = intermediate + result.transpose(0, 1)  # Back to (3, 2)
            output = torch.sin(carry).sum() + torch.cos(xs).mean()
            return new_carry, output

        def vmap_fn(x, init):
            def fn(x, init):
                return scan(combine_fn, init, x)

            return torch.vmap(fn, in_dims=(0, None))(x, init)

        with self.assertRaisesRegex(
            RuntimeError,
            """The size of tensor a \\(4\\) must match the size of tensor b \\(2\\) at non-singleton dimension 4""",
        ):
            vmap_fn(x, init)

    @skipIfTorchDynamo("a vmap test, not a dynamo test")
    def test_vmap_closure_weight_error(self):
        init_batched = torch.randn(7, 2, 3)
        xs_batched = torch.randn(7, 5, 4)
        weight = torch.randn(7, 4, 3)

        def combine_fn(carry, xs):
            # carry: (2, 3), xs: (4,), weight: (4, 3)
            new_carry = carry + xs @ weight
            output = carry.sum()
            return new_carry, output

        def expected_fn(init, xs, weight):
            def fn(init, xs, weight):
                return _fake_scan(combine_fn, init, xs)

            return torch.vmap(fn, in_dims=(0, 0, 0))(init, xs, weight)

        # Note that even though weight is vampped but combine_fn is accessing
        # the closure weight instead of the wrapped out weight thus causing
        # a shape mismatch.
        with self.assertRaisesRegex(
            RuntimeError,
            """The size of tensor a \\(2\\) must match the size of tensor b \\(7\\) at non-singleton dimension 1""",
        ):
            expected_fn(init_batched, xs_batched, weight)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_scan_in_vmap_mixed_batch_dims(self):
        init = torch.randn(8, 5, 6)
        xs_batched = torch.randn(3, 6, 5, 8)
        scale = torch.randn([])

        def combine_fn(carry, xs):
            # carry: 8, 5
            # xs: 5, 8
            # new_carry: 8, 5
            new_carry = carry + (xs * scale).sum()
            output = xs @ carry
            return new_carry, output

        def fn(scan_op, init, xs):
            def inner_fn(init, xs):
                return scan_op(combine_fn, init, xs)

            return torch.vmap(inner_fn, in_dims=(2, 1))(init, xs)

        out = fn(scan, init, xs_batched)
        compile_out = torch.compile(fn)(scan, init, xs_batched)
        exp = fn(_fake_scan, init, xs_batched)

        self.assertEqual(out, exp)
        self.assertEqual(compile_out, exp)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_vmap_scan_vmap_scan_nested(self):
        # Outer batch: 3, inner batch: 4, outer scan: 5, inner scan: 6
        init = torch.randn(3, 4, 2, 8)
        xs_outer = torch.randn(3, 5, 4, 6, 2)

        def fn(scan_op, init, xs):
            def inner_combine(carry, xs):
                # carry: (2, 8), xs: (2,)
                new_carry = carry + xs.unsqueeze(-1)
                output = carry.sum(dim=0)  # (8,)
                return new_carry, output

            def outer_combine(init, xs):
                # carry: (4, 2, 8,), xs: (4, 6, 2)
                # xs has batch dimension 4 from outer vmap

                def inner_fn(init, xs):
                    # init: (2, 8)
                    # xs: (6, 2)
                    # final_carry: (2, 8)
                    # outputs: (6, 8)
                    final_carry, outputs = scan_op(inner_combine, init, xs)
                    return (final_carry.sum(0, keepdim=True) + outputs).sum(
                        dim=0
                    )  # (8,)

                inner_results = torch.vmap(inner_fn)(init, xs)  # (4, 8)
                new_carry = init + inner_results.mean(dim=0)  # (8,)
                output = inner_results.sum(dim=0)  # (8,)
                return new_carry.expand(*init.size()), output

            def vmap_inner_fn(init, xs):
                # init: (4, 2, 8)
                # xs: (5, 4, 6, 2)
                return scan_op(outer_combine, init, xs)

            return torch.vmap(vmap_inner_fn)(init, xs)

        out = fn(scan, init, xs_outer)
        compile_out = torch.compile(fn)(scan, init, xs_outer)
        exp = fn(_fake_scan, init, xs_outer)

        self.assertEqual(out, exp)
        self.assertEqual(compile_out, exp)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_scan_vmap_scan_nested(self):
        xs_outer = torch.randn(5, 3, 4, 2)
        init_outer = torch.randn(3, 8)

        def fn(scan_op, init, xs):
            def inner_combine_fake(carry, xs):
                # carry: 8
                # xs: 2
                new_carry = carry + xs.sum()
                output = carry * 2
                return new_carry, output

            def outer_combine_fake(carry, xs):
                # carry: 3, 8
                # xs: 3, 4, 2
                def inner_fn(carry_elem, xs_elem):
                    # carry_elem: 8
                    # xs: 4, 2
                    # final_carry: 8
                    # outputs.sum(0): 8
                    final_carry, outputs = _fake_scan(
                        inner_combine_fake, carry_elem, xs_elem
                    )
                    return outputs.sum(0), final_carry

                # result: (8,)
                # next_carry, (3, 8))
                result, next_carry = torch.vmap(inner_fn, in_dims=(0, 0))(carry, xs)
                output = result.sum(dim=0)
                return next_carry, output

            return scan_op(outer_combine_fake, init, xs)

        out = fn(scan, init_outer, xs_outer)
        compile_out = torch.compile(fn)(scan, init_outer, xs_outer)
        exp = fn(_fake_scan, init_outer, xs_outer)

        self.assertEqual(out, exp)
        self.assertEqual(compile_out, exp)

    def test_direct_scan_op_compile_error(self):
        import functools

        from torch._dynamo.exc import UncapturedHigherOrderOpError

        def sum_step(carry, element):
            (total,) = carry
            return (total + element,), None

        def other_step(carry, element):
            return carry, element

        x = torch.arange(1, 5, dtype=torch.float32)

        def call_partial_raw_xs(inp):
            return torch.ops.higher_order.scan(
                functools.partial(sum_step),
                (torch.zeros((), dtype=inp.dtype, device=inp.device),),
                inp,
                (),
            )

        def call_partial_tuple_xs(inp):
            return torch.ops.higher_order.scan(
                functools.partial(sum_step),
                (torch.zeros((), dtype=inp.dtype, device=inp.device),),
                (inp,),
                (),
            )

        def call_plain_fn(inp):
            return torch.ops.higher_order.scan(
                sum_step,
                (torch.zeros((), dtype=inp.dtype, device=inp.device),),
                (inp,),
                (),
            )

        def call_partial_with_combine_fn_kwarg(inp):
            return torch.ops.higher_order.scan(
                functools.partial(sum_step, combine_fn=other_step),
                (torch.zeros((), dtype=inp.dtype, device=inp.device),),
                (inp,),
                (),
            )

        def call_wrong_arity(inp):
            return torch.ops.higher_order.scan(
                functools.partial(sum_step),
                (torch.zeros((), dtype=inp.dtype, device=inp.device),),
                (inp,),
            )

        for fn in (
            call_partial_raw_xs,
            call_partial_tuple_xs,
            call_plain_fn,
            call_partial_with_combine_fn_kwarg,
            call_wrong_arity,
        ):
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend="eager")
            with self.assertRaisesRegex(
                UncapturedHigherOrderOpError, r"torch\._higher_order_ops\.scan"
            ):
                compiled(x)

    def test_frontend_scan_accepts_partial_combine_fn(self):
        import functools

        def sum_step(carry, element):
            (total,) = carry
            new_total = total + element
            return (new_total,), new_total.clone()

        def run_scan(inp):
            return scan(
                functools.partial(sum_step),
                (torch.zeros((), dtype=inp.dtype, device=inp.device),),
                inp,
            )

        x = torch.arange(1, 5, dtype=torch.float32)
        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            eager_out = run_scan(x)
            compiled_out = torch.compile(run_scan, backend="eager")(x)
        self.assertEqual(compiled_out, eager_out)


instantiate_parametrized_tests(TestScanTraced)


if __name__ == "__main__":
    run_tests()
