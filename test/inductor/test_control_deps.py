# Owner(s): ["module: inductor"]

import contextlib
from unittest.mock import patch

import torch
from torch._higher_order_ops.map import map as hop_map
from torch._higher_order_ops.scan import scan
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase as InductorTestCase
from torch._inductor.utils import run_and_get_code
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU_AND_TRITON,
    requires_gpu,
)


@contextlib.contextmanager
def _scoped_add_one_lib(name):
    with torch.library._scoped_library(name, "FRAGMENT") as lib:
        lib.define(
            "add_one_(Tensor(a!) x) -> Tensor",
            tags=torch.Tag.pt2_compliant_tag,
        )

        def add_one_impl(x):
            x.add_(1.0)
            return x.clone()

        lib.impl("add_one_", add_one_impl, "CompositeExplicitAutograd")

        @torch.library.register_fake(f"{name}::add_one_", lib=lib)
        def add_one_fake(x):
            return x.clone()

        yield getattr(torch.ops, name).add_one_


class TestControlDeps(InductorTestCase):
    def test_control_deps_wraps_fallback_op(self):
        def fn(x):
            dependency = x + 1
            fallback = torch.neg(x)
            return dependency + fallback

        def add_control_deps(graph):
            from torch._inductor.fx_passes.control_dependencies import (
                preserve_node_ordering,
            )
            from torch.utils._ordered_set import OrderedSet

            add_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.add.Tensor
            )
            neg_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.neg.default
            )
            if len(add_nodes) != 2 or len(neg_nodes) != 1:
                raise AssertionError("Unexpected graph structure")

            fallback = neg_nodes[0]
            fallback.meta["should_fallback"] = True
            fallback.meta["custom"] = {"fallback_to_eager": True}
            preserve_node_ordering(graph, {fallback: OrderedSet([add_nodes[0]])})
            return graph

        x = torch.randn(8)
        with config.patch(post_grad_custom_post_pass=add_control_deps):
            actual = torch.compile(fn)(x)

        torch.testing.assert_close(actual, fn(x))

    @config.patch(reorder_for_locality=False)
    @requires_gpu()
    def test_control_deps_prevents_fusion(self):
        def fn(a, b):
            c = a + 1
            d = b @ b
            e = c * 2
            return d, e

        def add_control_deps(graph):
            nodes = [n for n in graph.nodes if n.op == "call_function"]
            if len(nodes) != 3:
                raise AssertionError(f"Expected 3 nodes, got {len(nodes)}")
            c_node = nodes[0]
            d_node = nodes[1]
            e_node = nodes[2]

            if d_node.target != torch.ops.aten.mm.default:
                raise AssertionError(f"Expected mm.default, got {d_node.target}")

            from torch.utils._ordered_set import OrderedSet

            deps_map = {d_node: OrderedSet([c_node]), e_node: OrderedSet([d_node])}
            torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                graph, deps_map
            )
            sub_g = graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.control_deps
            )
            if len(sub_g) != 2:
                raise AssertionError(f"Expected 2 control_deps nodes, got {len(sub_g)}")

            if list(sub_g[0].meta["val"].shape) != [256, 256]:
                raise AssertionError(
                    f"Expected shape [256, 256], got {list(sub_g[0].meta['val'].shape)}"
                )
            if list(sub_g[1].meta["val"].shape) != [256, 256]:
                raise AssertionError(
                    f"Expected shape [256, 256], got {list(sub_g[1].meta['val'].shape)}"
                )

            for attr in graph.find_nodes(op="get_attr"):
                for n in getattr(graph.owning_module, attr.target).graph.nodes:
                    if list(n.meta["val"].shape) != [256, 256]:
                        raise AssertionError(
                            f"Expected shape [256, 256], got {list(n.meta['val'].shape)}"
                        )

            return graph

        with torch._inductor.config.patch(
            post_grad_custom_post_pass=add_control_deps,
        ):
            compiled_fn = torch.compile(fn)
            a = torch.rand([256, 256], device=GPU_TYPE)
            b = torch.rand([256, 256], device=GPU_TYPE)

            _, code = run_and_get_code(torch.compile(fn), a, b)
            result = compiled_fn(a, b)

            FileCheck().check(".run(").check("extern_kernels.mm(").check(".run(").run(
                code[0]
            )

            expected = fn(a, b)
            torch.testing.assert_close(result, expected)

    @config.patch(allow_buffer_reuse=False)
    @requires_gpu()
    def test_control_deps_do_not_extend_buffer_lifetime(self):
        """
        Control deps should not extend buffer lifetimes - buf0/buf1 should be
        deleted before the 4th matmul, not kept alive by the control dependency.
        """

        def fn(a, b):
            # Chain of 4 matmuls: mm0 -> mm1 -> mm2 -> mm3
            mm0 = a @ b
            mm1 = mm0 @ b
            mm2 = mm1 @ b
            mm3 = mm2 @ b
            return mm3

        def add_control_deps(graph):
            from torch.utils._ordered_set import OrderedSet

            mm_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.mm.default
            )
            if len(mm_nodes) != 4:
                raise AssertionError(f"Expected 4 mm nodes, got {len(mm_nodes)}")

            # Add control dep: mm3 depends on mm0's output
            # This should NOT extend mm0's buffer lifetime
            deps_map = {mm_nodes[3]: OrderedSet([mm_nodes[0]])}
            torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                graph, deps_map
            )
            return graph

        with torch._inductor.config.patch(
            post_grad_custom_post_pass=add_control_deps,
        ):
            a = torch.rand([256, 256], device=GPU_TYPE)
            b = torch.rand([256, 256], device=GPU_TYPE)

            result, code = run_and_get_code(torch.compile(fn), a, b)
            torch.testing.assert_close(result, fn(a, b))

            # buf0 should be allocated, passed in out=, used once, then del
            FileCheck().check("buf0 = ").check_count(
                "extern_kernels.mm", 2, exactly=True
            ).check("del buf0").run(code[0])

    @config.patch(reorder_for_locality=False)
    @requires_gpu()
    def test_control_deps_with_nested_args(self):
        """Test control_deps with operations that have nested args (e.g., torch.cat)."""

        def fn(a, b, c):
            x = a + 1
            y = b * 2
            # torch.cat has nested args: (List[Tensor], dim)
            cat_result = torch.cat([x, y], dim=0)
            z = cat_result + c
            return z

        def add_control_deps(graph):
            from torch.utils._ordered_set import OrderedSet

            # Find the cat node which has nested args
            cat_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.cat.default
            )
            if len(cat_nodes) != 1:
                raise AssertionError(f"Expected 1 cat node, got {len(cat_nodes)}")
            cat_node = cat_nodes[0]

            # Verify it has nested args (list of tensors)
            if not isinstance(cat_node.args[0], (list, tuple)):
                raise AssertionError(
                    f"Expected nested args, got {type(cat_node.args[0])}"
                )

            # Find a node that comes before cat to use as dependency
            add_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.add.Tensor
            )
            # Use the first add node (x = a + 1)
            dep_node = add_nodes[0]

            deps_map = {cat_node: OrderedSet([dep_node])}
            torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                graph, deps_map
            )

            # Verify control_deps was created
            control_deps_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.control_deps
            )
            if len(control_deps_nodes) != 1:
                raise AssertionError(
                    f"Expected 1 control_deps node, got {len(control_deps_nodes)}"
                )
            return graph

        with torch._inductor.config.patch(
            post_grad_custom_post_pass=add_control_deps,
        ):
            a = torch.rand([128, 64], device=GPU_TYPE)
            b = torch.rand([128, 64], device=GPU_TYPE)
            c = torch.rand([256, 64], device=GPU_TYPE)

            compiled_fn = torch.compile(fn)
            result = compiled_fn(a, b, c)

            expected = fn(a, b, c)
            torch.testing.assert_close(result, expected)

    @requires_gpu()
    def test_control_deps_cat_input_mutated_after_cat(self):
        # The wrapped cat may compute an input straight into its own storage,
        # which is only valid if that input is not mutated in place afterwards.
        def fn(a, b, idx, src):
            x = a + 1
            cat_result = torch.cat([x, b * 2], dim=0)
            x.index_put_((idx,), src)
            return cat_result, x

        def add_control_deps(graph):
            from torch.utils._ordered_set import OrderedSet

            cat_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.cat.default
            )
            if len(cat_nodes) != 1:
                raise AssertionError(f"Expected 1 cat node, got {len(cat_nodes)}")
            add_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.add.Tensor
            )
            deps_map = {cat_nodes[0]: OrderedSet([add_nodes[0]])}
            torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                graph, deps_map
            )
            return graph

        with torch._inductor.config.patch(
            post_grad_custom_post_pass=add_control_deps,
        ):
            a = torch.rand([128, 64], device=GPU_TYPE)
            b = torch.rand([128, 64], device=GPU_TYPE)
            idx = torch.arange(64, device=GPU_TYPE)
            src = torch.ones([64, 64], device=GPU_TYPE)

            result = torch.compile(fn)(a, b, idx, src)
            expected = fn(a, b, idx, src)
            torch.testing.assert_close(result, expected)

    @requires_gpu()
    def test_control_deps_wraps_inplace_op_mutating_cat_input(self):
        # The bucketing passes wrap ops that are already in place. Such a
        # mutation must still stop the cat from computing its input in place.
        def fn(a, b, idx, src):
            x = a + 1
            cat_result = torch.cat([x, b * 2], dim=0)
            x.index_put_((idx,), src)
            return cat_result, x

        def add_control_deps(graph):
            from torch._inductor.fx_passes.reinplace import (
                reinplace_inplaceable_ops_core,
            )
            from torch.utils._ordered_set import OrderedSet

            reinplace_inplaceable_ops_core(graph)
            index_put_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.index_put_.default
            )
            if len(index_put_nodes) != 1:
                raise AssertionError(f"Expected 1 index_put_, got {index_put_nodes}")
            cat_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.cat.default
            )
            deps_map = {index_put_nodes[0]: OrderedSet([cat_nodes[0]])}
            torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                graph, deps_map
            )
            return graph

        with torch._inductor.config.patch(
            post_grad_custom_post_pass=add_control_deps,
        ):
            a = torch.rand([128, 64], device=GPU_TYPE)
            b = torch.rand([128, 64], device=GPU_TYPE)
            idx = torch.arange(64, device=GPU_TYPE)
            src = torch.ones([64, 64], device=GPU_TYPE)

            result = torch.compile(fn)(a, b, idx, src)
            expected = fn(a, b, idx, src)
            torch.testing.assert_close(result, expected)

    @config.patch(enable_auto_functionalized_v2=True)
    def test_control_deps_with_auto_functionalized_v2(self):
        with _scoped_add_one_lib("control_deps_auto_func") as add_one_:

            def fn(x):
                y = x * 2
                z = add_one_(x)
                return z + y

            def add_control_deps(graph):
                from torch.utils._ordered_set import OrderedSet

                auto_func_nodes = graph.find_nodes(
                    op="call_function",
                    target=torch.ops.higher_order.auto_functionalized_v2,
                )
                if len(auto_func_nodes) != 1:
                    raise AssertionError(
                        f"Expected 1 auto_functionalized_v2 node, got {len(auto_func_nodes)}"
                    )

                mul_nodes = graph.find_nodes(
                    op="call_function", target=torch.ops.aten.mul.Tensor
                )
                if len(mul_nodes) != 1:
                    raise AssertionError(f"Expected 1 mul node, got {len(mul_nodes)}")

                torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                    graph, {auto_func_nodes[0]: OrderedSet([mul_nodes[0]])}
                )
                control_deps_nodes = graph.find_nodes(
                    op="call_function", target=torch.ops.higher_order.control_deps
                )
                if len(control_deps_nodes) != 1:
                    raise AssertionError(
                        f"Expected 1 control_deps node, got {len(control_deps_nodes)}"
                    )

                subgraph_attr = control_deps_nodes[0].args[1]
                if not isinstance(subgraph_attr, torch.fx.Node):
                    raise AssertionError(
                        f"Expected get_attr node for subgraph, got {type(subgraph_attr)}"
                    )
                subgraph = getattr(graph.owning_module, subgraph_attr.target)
                nested_auto_func_nodes = subgraph.graph.find_nodes(
                    op="call_function",
                    target=torch.ops.higher_order.auto_functionalized_v2,
                )
                if len(nested_auto_func_nodes) != 1:
                    raise AssertionError(
                        "Expected control_deps subgraph to contain "
                        f"1 auto_functionalized_v2 node, got {len(nested_auto_func_nodes)}"
                    )
                return graph

            x = torch.zeros(8)
            compiled_x = x.clone()
            eager_x = x.clone()

            with torch._inductor.config.patch(
                post_grad_custom_post_pass=add_control_deps,
            ):
                result = torch.compile(fn, backend="inductor", fullgraph=True)(
                    compiled_x
                )

            expected = fn(eager_x)
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(compiled_x, eager_x)

    @config.patch(
        {"enable_auto_functionalized_v2": True, "trace.provenance_tracking_level": 1}
    )
    def test_auto_functionalized_v2_as_control_deps_dependency(self):
        from torch._inductor.fx_passes import post_grad
        from torch._inductor.fx_passes.control_dependencies import (
            preserve_node_ordering,
        )

        with _scoped_add_one_lib("control_deps_afv2_dep") as add_one_:

            def fn(x, b):
                z = add_one_(x)
                y = b * 2
                return z + y

            def add_control_deps(graph):
                from torch.utils._ordered_set import OrderedSet

                (auto_func,) = graph.find_nodes(
                    op="call_function",
                    target=torch.ops.higher_order.auto_functionalized_v2,
                )
                (mul,) = graph.find_nodes(
                    op="call_function", target=torch.ops.aten.mul.Tensor
                )
                # Make auto_functionalized_v2 an ordering-only dependency of an
                # independent op with no data edge from auto_func.
                preserve_node_ordering(graph, {mul: OrderedSet([auto_func])})
                return graph

            orig_decompose = post_grad.decompose_auto_functionalized
            checked_deps = []

            def checked_decompose(graph):
                result = orig_decompose(graph)
                control_deps_nodes = graph.find_nodes(
                    op="call_function",
                    target=torch.ops.higher_order.control_deps,
                )
                if control_deps_nodes:
                    self.assertEqual(len(control_deps_nodes), 1)
                    self.assertEqual(
                        graph.find_nodes(
                            op="call_function",
                            target=torch.ops.higher_order.auto_functionalized_v2,
                        ),
                        [],
                    )
                    additional_deps = control_deps_nodes[0].args[0]
                    self.assertIsInstance(additional_deps, tuple)
                    self.assertEqual(len(additional_deps), 1)
                    unpacked = additional_deps[0]
                    self.assertIsInstance(unpacked, tuple)
                    self.assertEqual(len(unpacked), 2)
                    self.assertTrue(all(isinstance(n, torch.fx.Node) for n in unpacked))
                    checked_deps.append(unpacked)
                return result

            x = torch.zeros(8)
            b = torch.arange(8, dtype=torch.float32)
            compiled_x = x.clone()
            eager_x = x.clone()

            with (
                config.patch(post_grad_custom_post_pass=add_control_deps),
                patch.object(
                    post_grad, "decompose_auto_functionalized", checked_decompose
                ),
            ):
                result = torch.compile(fn, backend="inductor", fullgraph=True)(
                    compiled_x, b
                )

            self.assertEqual(len(checked_deps), 1)
            expected = fn(eager_x, b)
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(compiled_x, eager_x)

    @requires_gpu()
    def test_control_deps_with_triton_kernel(self):
        """Test control_deps with triton_kernel_wrapper_mutation."""
        import triton
        import triton.language as tl

        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        def fn(x, y):
            z = x * 2
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
            add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=16)
            return output + z

        def add_control_deps(graph):
            from torch.utils._ordered_set import OrderedSet

            # Find triton_kernel_wrapper_mutation nodes
            triton_nodes = graph.find_nodes(
                op="call_function",
                target=torch.ops.higher_order.triton_kernel_wrapper_functional,
            )
            if not triton_nodes:
                raise AssertionError("Expected triton_kernel_wrapper_functional nodes")
            # Find mul node (z = x * 2) to use as dependency
            mul_nodes = graph.find_nodes(
                op="call_function", target=torch.ops.aten.mul.Tensor
            )
            if not mul_nodes:
                raise AssertionError("Expected mul.Tensor nodes")
            deps_map = {triton_nodes[0]: OrderedSet([mul_nodes[0]])}
            torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                graph, deps_map
            )
            return graph

        with torch._inductor.config.patch(
            post_grad_custom_post_pass=add_control_deps,
        ):
            x = torch.rand([256], device=GPU_TYPE)
            y = torch.rand([256], device=GPU_TYPE)

            compiled_fn = torch.compile(fn)
            result = compiled_fn(x, y)

            expected = fn(x, y)
            torch.testing.assert_close(result, expected)

    def test_wait_event_threads_record_event_passthroughs(self):
        """wait_event must thread record_event's passthroughs to consumers.

        Regression test for the backward reload pattern:
          reload [side stream] -> record_event -> ... -> wait_event [default] -> consumer

        Without threading, the consumer depends only on record_event's getitem
        (wrong stream), so the inductor scheduler can place the consumer kernel
        before wait_event fires.
        """
        import operator

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        g = gm.graph
        val = torch.randn(4)

        x = g.placeholder("x")
        x.meta["val"] = val

        # Simulated reloaded activation on side stream 19
        reload = g.call_function(torch.ops.aten.add.Tensor, args=(x, x))
        reload.meta.update(
            {
                "val": val,
                "partitioner_tag": "is_backward",
                "custom": {"stream": 19},
            }
        )

        # record_event on side stream after reload completes
        record = g.call_function(torch.ops.streams.record_event.default, args=(42, 19))
        record.meta["partitioner_tag"] = "must_be_in_backward"

        # Other backward compute on default stream (between record and wait)
        other = g.call_function(torch.ops.aten.mul.Tensor, args=(x, x))
        other.meta.update(
            {
                "val": val,
                "partitioner_tag": "is_backward",
                "custom": {"stream": 0},
            }
        )

        # wait_event on default stream
        wait = g.call_function(torch.ops.streams.wait_event.default, args=(42, 0))
        wait.meta["partitioner_tag"] = "must_be_in_backward"

        # Consumer reads reload result + other compute on default stream
        consumer = g.call_function(torch.ops.aten.add.Tensor, args=(reload, other))
        consumer.meta.update(
            {
                "val": val,
                "partitioner_tag": "is_backward",
                "custom": {"stream": 0},
            }
        )

        g.output((consumer,))
        gm.recompile()

        wrap_all_sync_nodes_with_control_deps(gm)

        # The consumer's reload arg must flow through wait_event's control_deps,
        # NOT record_event's.
        output_node = next(n for n in gm.graph.nodes if n.op == "output")
        final_consumer = output_node.args[0][0]
        reload_arg = final_consumer.args[0]

        self.assertEqual(reload_arg.target, operator.getitem)
        ctrl_node = reload_arg.args[0]
        self.assertIs(ctrl_node.target, control_deps)

        # The control_deps wraps wait_event, not record_event
        subgraph = getattr(gm, ctrl_node.args[1].target)
        subgraph_targets = {
            n.target for n in subgraph.graph.nodes if n.op == "call_function"
        }
        self.assertIn(torch.ops.streams.wait_event.default, subgraph_targets)
        self.assertNotIn(torch.ops.streams.record_event.default, subgraph_targets)

    @requires_gpu()
    def test_control_deps_orders_void_op_across_nested_calls(self):
        """record_event's void op must be named as an additional_buffer_dep
        of the subsequent wait_event's operations after Inductor lowering.

        record_event lowers to a NoneLayout (void) op and the overall
        control_deps call around it returns a tuple/None.  When a later
        control_deps call (around wait_event) lists the record's control_deps
        node as an additional dep, the lowered value fails the
        ``isinstance(dep, IRNode)`` check.  Before the fix, the void op was
        silently dropped and never referenced in the wait's
        additional_buffer_deps, so Inductor's cudagraph partitioning and
        other consumers of additional_buffer_deps could reorder the wait
        before the record.
        """
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        def fn(x):
            s1 = torch.Stream(device=GPU_TYPE)
            s2 = torch.Stream(device=GPU_TYPE)
            e = torch.Event()
            with s1:
                y = x + 1
                e.record()
            with s2:
                a = x * 3
                e.wait()
                z = y * a
            return z

        captured: list[dict] = []

        def capture(nodes):
            void_names = {
                op.get_name()
                for op in V.graph.operations
                if isinstance(op, ir.Buffer) and isinstance(op.layout, ir.NoneLayout)
            }
            referenced: set[str] = set()
            for deps in V.graph.additional_buffer_deps.values():
                referenced.update(deps)
            captured.append({"void_names": void_names, "referenced": referenced})
            return nodes

        torch._dynamo.reset()
        with config.patch(_pre_fusion_custom_pass=capture):
            x = torch.ones(2, 2, device=GPU_TYPE)
            torch.compile(fn)(x)

        self.assertTrue(captured, "expected at least one Inductor compile")

        void_names: set[str] = set()
        referenced: set[str] = set()
        for state in captured:
            void_names |= state["void_names"]
            referenced |= state["referenced"]

        self.assertGreater(
            len(void_names),
            0,
            "expected record_event/wait_event to lower to NoneLayout ops",
        )
        self.assertTrue(
            void_names & referenced,
            lambda msg: f"{msg}\n"
            + (
                "no record_event void op appears as an additional_buffer_dep; "
                f"void_names={void_names}, referenced={referenced}"
            ),
        )

    def test_reinplace_not_blocked_by_control_deps_ordering_dep(self):
        """Views in control_deps' ordering-only deps should not block reinplacing.

        When a tensor appears only in control_deps' additional_deps (args[0])
        and NOT in the pass-through args (args[2:]), it is an ordering-only
        dependency.  The reinplace pass must not treat this as a real data use.
        """
        from torch._inductor.fx_passes.control_dependencies import control_deps
        from torch._inductor.fx_passes.reinplace import (
            _is_control_deps_ordering_only_use,
        )

        g = torch.fx.Graph()
        view = g.placeholder("view")
        other = g.placeholder("other")
        subgraph = g.placeholder("subgraph")

        # view only in ordering deps (args[0]) -> ordering only, not a real use
        ctrl = g.call_function(control_deps, args=((view,), subgraph, other))
        self.assertTrue(_is_control_deps_ordering_only_use(ctrl, view))

        # view in both ordering deps AND pass-through -> real data use
        ctrl2 = g.call_function(control_deps, args=((view,), subgraph, view))
        self.assertFalse(_is_control_deps_ordering_only_use(ctrl2, view))

        # view only in pass-through, not in ordering deps -> real data use
        ctrl3 = g.call_function(control_deps, args=((other,), subgraph, view))
        self.assertFalse(_is_control_deps_ordering_only_use(ctrl3, view))

        # non-control_deps node -> not ordering only
        add = g.call_function(torch.ops.aten.add.Tensor, args=(view, other))
        self.assertFalse(_is_control_deps_ordering_only_use(add, view))

    @requires_gpu()
    def test_control_deps_passthrough_creates_ordering_barrier(self):
        """Pass-through values in control_deps create OrderingBarrier nodes.

        Verifies that OrderingBarrier:
        - is created for pass-through buffers
        - has ordering_only=True (so scheduler uses WeakDep, not StarDep)
        - does not add pass-through buffers to mutated_buffers
        """
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        captured: list[dict] = []

        def capture(nodes):
            barriers = [
                op for op in V.graph.operations if isinstance(op, ir.OrderingBarrier)
            ]
            captured.append(
                {
                    "barriers": barriers,
                    "barrier_source_names": [b.mutation_names[0] for b in barriers],
                    "ordering_only_flags": [b.ordering_only for b in barriers],
                    "mutated_buffers": set(V.graph.mutated_buffers),
                }
            )
            return nodes

        def fn(x):
            s = torch.Stream(device=GPU_TYPE)
            # x is produced on the current stream; order the side stream after it.
            s.wait_stream(torch.accelerator.current_stream())
            e = torch.Event()
            with s:
                y = x + 1
                e.record()
            e.wait()
            return y * 2

        torch._dynamo.reset()
        with config.patch(_pre_fusion_custom_pass=capture):
            x = torch.ones(4, device=GPU_TYPE)
            result = torch.compile(fn)(x)

        expected = fn(torch.ones(4, device=GPU_TYPE))
        torch.testing.assert_close(result, expected)

        self.assertTrue(captured, "expected at least one Inductor compile")
        for c in captured:
            self.assertGreater(len(c["barriers"]), 0, "expected OrderingBarrier nodes")
            self.assertTrue(
                all(c["ordering_only_flags"]),
                "all OrderingBarrier nodes must have ordering_only=True",
            )
            for source_name in c["barrier_source_names"]:
                self.assertNotIn(
                    source_name,
                    c["mutated_buffers"],
                    f"barrier source {source_name} should not be in mutated_buffers",
                )

    @requires_gpu()
    def test_ordering_barrier_is_nop(self):
        """OrderingBarrier must not allocate or generate code.

        Verifies should_allocate() and is_no_op() on the actual IR node.
        """
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        captured: list[dict] = []

        def capture(nodes):
            barriers = [
                op for op in V.graph.operations if isinstance(op, ir.OrderingBarrier)
            ]
            captured.append(
                {
                    "barriers_allocate": [b.should_allocate() for b in barriers],
                    "barriers_nop": [b.is_no_op() for b in barriers],
                }
            )
            return nodes

        def fn(x):
            s = torch.Stream(device=GPU_TYPE)
            # x is produced on the current stream; order the side stream after it.
            s.wait_stream(torch.accelerator.current_stream())
            e = torch.Event()
            with s:
                y = x + 1
                e.record()
            e.wait()
            return y * 2

        torch._dynamo.reset()
        with config.patch(_pre_fusion_custom_pass=capture):
            x = torch.ones(4, device=GPU_TYPE)
            result = torch.compile(fn)(x)

        expected = fn(torch.ones(4, device=GPU_TYPE))
        torch.testing.assert_close(result, expected)

        self.assertTrue(captured, "expected at least one compile")
        for c in captured:
            self.assertGreater(
                len(c["barriers_allocate"]),
                0,
                "expected OrderingBarrier nodes (precondition)",
            )
            self.assertTrue(
                all(not a for a in c["barriers_allocate"]),
                "OrderingBarrier should_allocate() must be False",
            )
            self.assertTrue(
                all(c["barriers_nop"]),
                "OrderingBarrier is_no_op() must be True",
            )

    @requires_gpu()
    def test_bidirectional_stream_sync_correctness(self):
        """Regression: passthrough OrderingBarrier must be ordered after all subgraph ops.

        Bidirectional stream sync exposes a bug where additional_buffer_deps was
        keyed by barrier.get_name() (buffer name) instead of
        barrier.get_operation_name() (operation name), so compute_dependencies
        silently lost the ordering dep and the scheduler could place barrier2
        before record_event1, producing wrong results.
        """
        from torch._inductor.utils import run_and_get_code

        def fn(x):
            s1 = torch.Stream()
            s2 = torch.Stream()
            event_s1 = torch.Event()
            event_s2 = torch.Event()
            s1.wait_stream(torch.accelerator.current_stream())
            with s1:
                a = x * 2
                event_s1.record(s1)
            with s2:
                event_s1.wait(s2)
                b = a + 1
                event_s2.record(s2)
            with s1:
                event_s2.wait(s1)
                c = b * 2
            s1.synchronize()
            s2.synchronize()
            return c

        x = torch.randn(1024, device=GPU_TYPE)
        expected = fn(x)
        result, _ = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(result, expected)

    @config.patch(reorder_for_locality=False)
    @requires_gpu()
    def test_subgraph_placeholders_need_not_be_contiguous(self):
        """Placeholders need not be a contiguous prefix of the subgraph.

        fx allows a placeholder to appear after other nodes, and lowering a
        subgraph can put nodes between its placeholders -- decomposing a
        host-to-device transfer of one operand does exactly that.  ``args``
        holds one entry per placeholder, so the mapping has to be by
        placeholder order rather than by node position.
        """

        def fn(a, b):
            x = a + 1
            y = b * 2
            return x - y

        def add_control_deps(graph):
            from torch.utils._ordered_set import OrderedSet

            sub_node = graph.find_nodes(
                op="call_function", target=torch.ops.aten.sub.Tensor
            )[0]
            dep_node = graph.find_nodes(
                op="call_function", target=torch.ops.aten.add.Tensor
            )[0]
            torch._inductor.fx_passes.control_dependencies.preserve_node_ordering(
                graph, {sub_node: OrderedSet([dep_node])}
            )

            cd_node = graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.control_deps
            )[0]
            subgraph = getattr(graph.owning_module, cd_node.args[1].target)
            placeholders = list(subgraph.graph.find_nodes(op="placeholder"))
            if len(placeholders) != 2:
                raise AssertionError(f"expected 2 placeholders, got {placeholders}")

            # Put a node between the two placeholders.  It reads only the
            # first, so every use stays dominated by its definition, and the
            # body reads through it so it cannot be dropped as dead.  clone
            # keeps the result identical to the un-mutated graph.
            first, second = placeholders
            with subgraph.graph.inserting_before(second):
                cloned = subgraph.graph.call_function(
                    torch.ops.aten.clone.default, (first,)
                )
            cloned.meta.update(first.meta)
            first.replace_all_uses_with(cloned)
            cloned.args = (first,)
            subgraph.graph.lint()
            subgraph.recompile()

            positions = [
                i for i, n in enumerate(subgraph.graph.nodes) if n.op == "placeholder"
            ]
            if positions == list(range(len(positions))):
                raise AssertionError(
                    f"placeholders still form a contiguous prefix: {positions}"
                )
            return graph

        with torch._inductor.config.patch(post_grad_custom_post_pass=add_control_deps):
            a = torch.rand([128, 64], device=GPU_TYPE)
            b = torch.rand([128, 64], device=GPU_TYPE)
            result = torch.compile(fn)(a, b)
            torch.testing.assert_close(result, fn(a, b))

    @requires_gpu()
    def test_host_to_device_transfer_between_sync_passthroughs(self):
        """The interleaving above, arrived at without touching the graph.

        A CPU tensor and a CUDA tensor are both live across a stream sync, so
        both are threaded through the sync's control_deps.  Lowering the CPU
        one decomposes its transfer inside the subgraph, which leaves nodes
        between the two placeholders.
        """

        def fn(x, w):
            meta = torch.tensor(x.shape[-2], dtype=torch.long)
            residual = x.sin()
            s = torch.Stream()
            s.wait_stream(torch.accelerator.current_stream())
            with s:
                out = x @ w
            s.synchronize()
            extra = meta.to(device=out.device, dtype=out.dtype)
            return torch.cat((out, extra.expand(*out.shape[:-1], 1), residual), dim=-1)

        x = torch.randn(8, 128, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(128, 128, device=GPU_TYPE, dtype=torch.bfloat16)
        expected = fn(x, w)
        with torch.no_grad():
            result = torch.compile(fn, mode="reduce-overhead")(x, w)
        torch.accelerator.synchronize()
        torch.testing.assert_close(result, expected)

    @requires_gpu()
    def test_control_deps_in_scan_with_overlap_scheduling(self):
        import torch.distributed as dist
        from torch.distributed._functional_collectives import all_reduce, wait_tensor
        from torch.testing._internal.distributed.fake_pg import FakeStore

        def fn(x, w):
            xs = torch.stack([x, x + 0.5, x + 1.0], dim=0)

            def combine(carry, item):
                a = wait_tensor(all_reduce(carry + item, "sum", dist.group.WORLD))
                out = torch.tanh(a @ w) * 0.25
                return out, out.clone()

            final, ys = scan(combine, torch.zeros_like(x), xs)
            return final.sum() + ys.sum()

        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
        self.addCleanup(dist.destroy_process_group)
        x = torch.randn(8, 8, device=GPU_TYPE)
        w = torch.randn(8, 8, device=GPU_TYPE)
        with config.patch(
            {
                "aten_distributed_optimizations.enable_overlap_scheduling": True,
                "aten_distributed_optimizations.insert_overlap_deps": True,
            }
        ):
            self.assertEqual(torch.compile(fn, fullgraph=True)(x, w), fn(x, w))


class TestControlDepsRetrace(InductorTestCase):
    @config.patch(fallback_random=True)
    @parametrize("hop", ["scan", "map"])
    def test_control_deps_in_scan_map_subgraph(self, device, hop):
        def body(item):
            r1 = torch.randn_like(item)
            r2 = torch.randn_like(item)
            return torch.tanh(item) * 0.25 + r1 - r2

        def fn_scan(x):
            def combine(carry, item):
                out = body(carry + item)
                return out, out.clone()

            final, ys = scan(combine, torch.zeros_like(x), torch.stack([x, x + 0.5]))
            return final.sum() + ys.sum()

        def fn_map(x):
            return hop_map(body, x)[0].sum()

        fn = fn_scan if hop == "scan" else fn_map
        x = torch.randn(8, 8, device=device)
        compiled = torch.compile(fn, fullgraph=True)
        torch.manual_seed(42)
        expected = fn(x)
        torch.manual_seed(42)
        self.assertEqual(compiled(x), expected)


instantiate_device_type_tests(TestControlDepsRetrace, globals())


if __name__ == "__main__":
    if HAS_GPU_AND_TRITON:
        run_tests(needs="filelock")
