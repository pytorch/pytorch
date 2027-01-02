# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo.test_case
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


@instantiate_parametrized_tests
class TestStreamsControlDepsGeneric(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_expand_multi_output_deps_triton_kernel(self) -> None:
        """Triton kernel dicts must not be passed through control_deps.

        triton_kernel_wrapper_functional returns a dict.  If the dict node is
        threaded through control_deps as a pass-through value,
        decompose_user_kernel_wrapper_functional later replaces it with a
        raw Python dict (via replace_with_graph -> replace_all_uses_with),
        corrupting the graph and causing KeyError during lowering.

        _expand_multi_output_deps should move per-key getitem nodes
        *before* the sync so that only tensor-valued nodes are passed through.
        """
        import operator

        from torch._functorch._aot_autograd.streams import _expand_multi_output_deps

        graph = torch.fx.Graph()
        # Placeholder input
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty(4, 4)

        # Simulate a triton_kernel_wrapper_functional call returning a dict
        triton_func = graph.call_function(
            torch.ops.higher_order.triton_kernel_wrapper_functional,
            kwargs={
                "kernel_idx": 0,
                "constant_args_idx": 0,
                "grid": [(1, 1, 1)],
                "tma_descriptor_metadata": {},
                "kwargs": {"Out": x},
                "tensors_to_clone": ["Out"],
            },
        )
        triton_func.meta["val"] = {"Out": torch.empty(4, 4)}

        # Simulate a sync node (record_event) between triton_func and getitem
        sync_node = graph.call_function(
            torch.ops.streams.record_event.default,
            args=(0, 0),
        )

        # getitem user AFTER the sync -- this is the problematic pattern
        getitem_out = graph.call_function(
            operator.getitem,
            args=(triton_func, "Out"),
        )
        getitem_out.meta["val"] = torch.empty(4, 4)

        # Use getitem_out so it's live
        add_node = graph.call_function(torch.ops.aten.add.Tensor, args=(getitem_out, x))
        graph.output(add_node)

        # Build visited set: everything at or before sync_node
        visited: set[torch.fx.Node] = set()
        for n in graph.nodes:
            visited.add(n)
            if n is sync_node:
                break

        # deps_with_uses_after_sync: triton_func has getitem_out as after-sync user
        deps = [triton_func]

        expanded = _expand_multi_output_deps(
            deps, visited, sync_node, lambda dep: lambda user: user not in visited
        )

        # Instead of the triton_func dict, its getitem for key "Out" is passed
        # through, moved BEFORE the sync in graph order
        self.assertEqual(expanded, [getitem_out])
        node_order = list(graph.nodes)
        self.assertLess(node_order.index(getitem_out), node_order.index(sync_node))
        # so the graph walk does not process it a second time
        self.assertIn(getitem_out, visited)
        graph.lint()

    def test_control_deps_does_not_keep_dead_nodes_alive(self) -> None:
        # E.g. the unused forward outputs of a joint backward invoke_subgraph,
        # which its partitioned backward subgraph no longer returns.
        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(1)
        dead = graph.call_function(torch.ops.aten.mul.Tensor, (inp, 2))
        dead.meta["val"] = torch.ones(1)
        live = graph.call_function(torch.ops.aten.add.Tensor, (inp, 1))
        live.meta["val"] = torch.ones(1)
        for node in (dead, live):
            set_stream(node, 1)
        graph.call_function(torch.ops.streams.record_event.default, (0, 1))
        graph.output(live)
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        (ctrl,) = graph.find_nodes(op="call_function", target=control_deps)
        self.assertEqual(ctrl.args[0], (live,))
        self.assertNotIn(dead, set(graph.nodes))
        graph.lint()

    @parametrize("multi_output", [True, False])
    @parametrize(
        "sync_name,sync_args",
        [
            ("wait_stream", (2, 1)),
            ("wait_stream", (2, 3)),
            ("synchronize_stream", (1,)),
            ("synchronize_device", ("cuda", 0)),
            ("synchronize_event", (0,)),
        ],
        name_fn=lambda sync_name, sync_args: "_".join(
            map(str, (sync_name, *sync_args))
        ),
    )
    def test_control_deps_passthrough_across_syncs(
        self, sync_name, sync_args, multi_output
    ) -> None:
        # Like the backward invoke_subgraph in a joint graph, whose output tuple
        # the partitioner later shrinks: only its tensor outputs may be passed
        # through control_deps. The record_event moves mean in front of itself
        # after the later sync's deps were collected, so mean must stay valid.
        # Either way, out must still be ordered after the later sync, including
        # a wait_stream(2, 3) that doesn't involve the record_event's stream.
        import operator

        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(2)
        if multi_output:
            producer = graph.call_function(torch.ops.aten.var_mean.correction, (inp,))
            producer.meta["val"] = (torch.ones(()), torch.ones(()))
        else:
            producer = graph.call_function(torch.ops.aten.sin.default, (inp,))
            producer.meta["val"] = torch.ones(2)
        set_stream(producer, 1)
        graph.call_function(torch.ops.streams.record_event.default, (0, 1))
        mean = producer
        if multi_output:
            mean = graph.call_function(operator.getitem, (producer, 1))
            mean.meta["val"] = torch.ones(())
            set_stream(mean, 1)
        graph.call_function(getattr(torch.ops.streams, sync_name).default, sync_args)
        out = graph.call_function(torch.ops.aten.mul.Tensor, (mean, 2))
        out.meta["val"] = mean.meta["val"]
        set_stream(out, 2)
        graph.output(out)
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        graph.lint()
        record_ctrl, later_ctrl = graph.find_nodes(
            op="call_function", target=control_deps
        )
        self.assertIn(sync_name, later_ctrl.args[1].name)
        self.assertEqual(record_ctrl.args[2:], (mean,))
        self.assertIs(out.args[0].args[0], later_ctrl)

    def test_control_deps_passthrough_after_partial_rewrite(self) -> None:
        # The unanchored wait_event rewires only p's forward consumers, so the
        # wait_stream(1, 3) threads both p, for the backward consumer, and the
        # wait_event's passthrough, for c1 and c2. c2 then reads the second
        # one's newest passthrough, which wait_stream(2, 4) has to thread.
        import operator

        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        p = graph.placeholder("p")
        p.meta["val"] = torch.ones(2)
        graph.call_function(torch.ops.streams.wait_event.default, (0, 1))
        graph.call_function(torch.ops.streams.wait_stream.default, (1, 3))
        graph.call_function(torch.ops.streams.wait_stream.default, (2, 4))
        c1 = graph.call_function(torch.ops.aten.sin.default, (p,))
        c1.meta["val"] = torch.ones(2)
        set_stream(c1, 1)
        c2 = graph.call_function(torch.ops.aten.cos.default, (p,))
        c2.meta["val"] = torch.ones(2)
        set_stream(c2, 2)
        bwd = graph.call_function(torch.ops.aten.mul.Tensor, (p, 2))
        bwd.meta["val"] = torch.ones(2)
        bwd.meta["partitioner_tag"] = "is_backward"
        graph.output((c1, c2, bwd))
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        graph.lint()
        wait_event_ctrl, first_wait_ctrl, last_wait_ctrl = graph.find_nodes(
            op="call_function", target=control_deps
        )
        self.assertEqual(wait_event_ctrl.args[2:], (p,))
        # The fork: both p and the wait_event's passthrough of it.
        (wait_event_p,) = (
            n for n in wait_event_ctrl.users if n.target is operator.getitem
        )
        self.assertEqual(set(first_wait_ctrl.args[2:]), {wait_event_p, p})
        self.assertIs(c2.args[0].target, operator.getitem)
        self.assertIs(c2.args[0].args[0], last_wait_ctrl)

    def test_control_deps_container_returned_from_graph(self) -> None:
        # The sync never rewires a forward value's output users, so returning
        # var_mean doesn't keep it as a pass-through next to its getitem.
        import operator

        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(2)
        var_mean = graph.call_function(torch.ops.aten.var_mean.correction, (inp,))
        var_mean.meta["val"] = (torch.ones(()), torch.ones(()))
        set_stream(var_mean, 1)
        graph.call_function(torch.ops.streams.record_event.default, (0, 1))
        mean = graph.call_function(operator.getitem, (var_mean, 1))
        mean.meta["val"] = torch.ones(())
        set_stream(mean, 1)
        out = graph.call_function(torch.ops.aten.mul.Tensor, (mean, 2))
        out.meta["val"] = torch.ones(())
        set_stream(out, 1)
        graph.output((out, var_mean))
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        graph.lint()
        (ctrl,) = graph.find_nodes(op="call_function", target=control_deps)
        self.assertEqual(ctrl.args[2:], (mean,))

    def test_control_deps_getitem_defined_after_later_sync(self) -> None:
        # mean is defined after the wait_stream, so the wait's forward dep is
        # var_mean. The record_event still moves mean in front of itself and
        # rewires out to its passthrough, which the wait has to thread. Stream 1
        # isn't part of wait_stream(2, 3), so nothing else orders out after it.
        # var is defined after the wait too, but it is read on stream 5, not the
        # waiting stream, so y must not be ordered after the wait.
        import operator

        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(2)
        var_mean = graph.call_function(torch.ops.aten.var_mean.correction, (inp,))
        var_mean.meta["val"] = (torch.ones(()), torch.ones(()))
        set_stream(var_mean, 1)
        graph.call_function(torch.ops.streams.record_event.default, (0, 1))
        graph.call_function(torch.ops.streams.wait_stream.default, (2, 3))
        var = graph.call_function(operator.getitem, (var_mean, 0))
        var.meta["val"] = torch.ones(())
        set_stream(var, 1)
        mean = graph.call_function(operator.getitem, (var_mean, 1))
        mean.meta["val"] = torch.ones(())
        set_stream(mean, 1)
        y = graph.call_function(torch.ops.aten.add.Tensor, (var, 1))
        y.meta["val"] = torch.ones(())
        set_stream(y, 5)
        out = graph.call_function(torch.ops.aten.mul.Tensor, (mean, 2))
        out.meta["val"] = torch.ones(())
        set_stream(out, 2)
        graph.output((y, out))
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        graph.lint()
        record_ctrl, later_ctrl = graph.find_nodes(
            op="call_function", target=control_deps
        )
        self.assertIn("wait_stream", later_ctrl.args[1].name)
        self.assertEqual(set(record_ctrl.args[2:]), {var, mean})
        self.assertIs(out.args[0].args[0], later_ctrl)
        self.assertIs(y.args[0].args[0], record_ctrl)

    def test_control_deps_nested_getitem_defined_after_later_sync(self) -> None:
        # Like test_control_deps_getitem_defined_after_later_sync, but the late
        # getitem reads a nested tuple, so the wait's forward dep is the outer
        # container and leaf has to be found through inner.
        import operator

        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        def nested(x):
            return (x, x), x

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(2)
        outer = graph.call_function(nested, (inp,))
        outer.meta["val"] = ((torch.ones(2), torch.ones(2)), torch.ones(2))
        set_stream(outer, 1)
        graph.call_function(torch.ops.streams.record_event.default, (0, 1))
        graph.call_function(torch.ops.streams.wait_stream.default, (2, 3))
        inner = graph.call_function(operator.getitem, (outer, 0))
        inner.meta["val"] = (torch.ones(2), torch.ones(2))
        set_stream(inner, 1)
        leaf = graph.call_function(operator.getitem, (inner, 0))
        leaf.meta["val"] = torch.ones(2)
        set_stream(leaf, 1)
        out = graph.call_function(torch.ops.aten.mul.Tensor, (leaf, 2))
        out.meta["val"] = torch.ones(2)
        set_stream(out, 2)
        graph.output(out)
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        graph.lint()
        record_ctrl, later_ctrl = graph.find_nodes(
            op="call_function", target=control_deps
        )
        self.assertEqual(record_ctrl.args[2:], (leaf,))
        self.assertIs(out.args[0].args[0], later_ctrl)

    def test_full_barrier_records_late_getitems(self) -> None:
        # A getitem defined after a full barrier and read in the same partition
        # is recorded for it, keyed by the container.
        import operator

        from torch._functorch._aot_autograd.streams import (
            _collect_sync_forward_deps,
            set_stream,
        )

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(2)
        var_mean = graph.call_function(torch.ops.aten.var_mean.correction, (inp,))
        var_mean.meta["val"] = (torch.ones(()), torch.ones(()))
        set_stream(var_mean, 1)
        barrier = graph.call_function(
            torch.ops.streams.synchronize_stream.default, (1,)
        )
        mean = graph.call_function(operator.getitem, (var_mean, 1))
        mean.meta["val"] = torch.ones(())
        set_stream(mean, 1)
        out = graph.call_function(torch.ops.aten.mul.Tensor, (mean, 2))
        out.meta["val"] = torch.ones(())
        set_stream(out, 2)
        graph.output(out)

        _, full_barrier_deps, late_getitems = _collect_sync_forward_deps(graph)

        self.assertIn(var_mean, full_barrier_deps[barrier])
        self.assertEqual(list(late_getitems[barrier]), [var_mean])
        self.assertEqual(list(late_getitems[barrier][var_mean]), [mean])

    def test_expand_multi_output_deps_nested_and_other_users(self) -> None:
        import operator

        from torch._functorch._aot_autograd.streams import _expand_multi_output_deps

        def nested(x):
            return (x, x), x

        def nested_user(t):
            return t[1]

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(2)
        outer = graph.call_function(nested, (inp,))
        outer.meta["val"] = ((torch.ones(2), torch.ones(2)), torch.ones(2))
        sync = graph.call_function(torch.ops.streams.record_event.default, (0, 0))
        inner = graph.call_function(operator.getitem, (outer, 0))
        inner.meta["val"] = (torch.ones(2), torch.ones(2))
        leaf = graph.call_function(operator.getitem, (inner, 0))
        leaf.meta["val"] = torch.ones(2)
        # outer itself also has an after-sync user that is not a getitem
        other = graph.call_function(nested_user, (outer,))
        graph.output((leaf, other))

        visited = {inp, outer, sync}
        expanded = _expand_multi_output_deps(
            [outer], visited, sync, lambda dep: lambda user: user not in visited
        )

        # outer stays a pass-through for its other user, and of the nested
        # getitems only the tensor-valued leaf is passed through.
        self.assertEqual(expanded, [outer, leaf])
        node_order = list(graph.nodes)
        self.assertLess(node_order.index(leaf), node_order.index(sync))
        graph.lint()

    def test_full_barrier_forward_deps_respect_partition(self) -> None:
        from torch._functorch._aot_autograd.streams import _collect_sync_forward_deps

        graph = torch.fx.Graph()
        fw_input = graph.placeholder("fw_input")
        fw_input.meta["val"] = torch.ones(1)
        bw_input = graph.placeholder("bw_input")
        bw_input.meta["val"] = torch.ones(1)
        barrier = graph.call_function(
            torch.ops.streams.synchronize_stream.default, (0,)
        )
        fw_node = graph.call_function(torch.ops.aten.add.Tensor, (fw_input, 1))
        fw_node.meta["val"] = torch.ones(1)
        bw_node = graph.call_function(torch.ops.aten.add.Tensor, (bw_input, 1))
        bw_node.meta["val"] = torch.ones(1)
        bw_node.meta["partitioner_tag"] = "is_backward"
        graph.output((fw_node, bw_node))

        _, deps, _ = _collect_sync_forward_deps(graph)
        self.assertEqual(list(deps[barrier]), [fw_input])

    def test_backward_full_barrier_filters_forward_sync_deps(self) -> None:
        from torch._functorch._aot_autograd.streams import _collect_full_barrier_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        fw_compute = graph.call_function(torch.ops.aten.add.Tensor, (inp, 1))
        fw_sync = graph.call_function(torch.ops.streams.record_event.default, (0, 0))
        bw_sync = graph.call_function(torch.ops.streams.record_event.default, (1, 0))
        bw_sync.meta["partitioner_tag"] = "is_backward"
        graph.output(fw_compute)

        deps = _collect_full_barrier_deps(
            {0: [fw_compute]}, {0: [fw_sync, bw_sync]}, bwd=True
        )
        self.assertEqual(deps, [fw_compute, bw_sync])

    def test_wait_stream_forward_deps_are_transitive(self) -> None:
        from torch._functorch._aot_autograd.streams import (
            _collect_sync_forward_deps,
            set_stream,
        )

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(1)
        wait = graph.call_function(torch.ops.streams.wait_stream.default, (1, 0))
        producer = graph.call_function(torch.ops.aten.add.Tensor, (inp, 1))
        producer.meta["val"] = torch.ones(1)
        set_stream(producer, 0)
        consumer = graph.call_function(torch.ops.aten.mul.Tensor, (producer, 2))
        consumer.meta["val"] = torch.ones(1)
        set_stream(consumer, 1)
        graph.output(consumer)

        wait_deps, _, _ = _collect_sync_forward_deps(graph)
        self.assertEqual(list(wait_deps[wait]), [inp])

    def test_wait_stream_forward_deps_respect_partition(self) -> None:
        from torch._functorch._aot_autograd.streams import (
            _collect_sync_forward_deps,
            set_stream,
        )

        graph = torch.fx.Graph()
        fw_input = graph.placeholder("fw_input")
        fw_input.meta["val"] = torch.ones(1)
        bw_input = graph.placeholder("bw_input")
        bw_input.meta["val"] = torch.ones(1)
        fw_wait = graph.call_function(torch.ops.streams.wait_stream.default, (1, 0))
        fw_node = graph.call_function(torch.ops.aten.add.Tensor, (fw_input, 1))
        fw_node.meta["val"] = torch.ones(1)
        set_stream(fw_node, 1)
        bw_wait = graph.call_function(torch.ops.streams.wait_stream.default, (1, 0))
        bw_wait.meta["partitioner_tag"] = "is_backward"
        bw_node = graph.call_function(torch.ops.aten.add.Tensor, (bw_input, 1))
        bw_node.meta["val"] = torch.ones(1)
        bw_node.meta["partitioner_tag"] = "is_backward"
        set_stream(bw_node, 1)
        graph.output((fw_node, bw_node))

        wait_deps, _, _ = _collect_sync_forward_deps(graph)
        self.assertEqual(list(wait_deps[fw_wait]), [fw_input])
        self.assertEqual(list(wait_deps[bw_wait]), [bw_input])

    def _assert_empty_sync_anchors_record(
        self, sync_target: torch._ops.OpOverload, sync_args: tuple[int, ...]
    ) -> None:
        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        sync = graph.call_function(sync_target, sync_args)
        graph.call_function(torch.ops.streams.record_event.default, (1, 1))
        graph.output(inp)
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        ctrl_nodes = graph.find_nodes(op="call_function", target=control_deps)
        self.assertEqual(len(ctrl_nodes), 1)
        self.assertIn(sync, ctrl_nodes[0].args[0])
        graph.lint()

    def test_empty_synchronize_stream_anchors_record(self) -> None:
        self._assert_empty_sync_anchors_record(
            torch.ops.streams.synchronize_stream.default, (0,)
        )

    def test_empty_synchronize_device_anchors_record(self) -> None:
        self._assert_empty_sync_anchors_record(
            torch.ops.streams.synchronize_device.default, ()
        )

    def test_empty_wait_stream_anchors_record(self) -> None:
        self._assert_empty_sync_anchors_record(
            torch.ops.streams.wait_stream.default, (1, 0)
        )

    def test_external_wait_event_anchors_record(self) -> None:
        self._assert_empty_sync_anchors_record(
            torch.ops.streams.wait_event.default, (0, 1)
        )

    def test_external_wait_event_orders_following_work(self) -> None:
        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(1)
        graph.call_function(torch.ops.streams.wait_event.default, (0, 1))
        add = graph.call_function(torch.ops.aten.add.Tensor, (inp, 1))
        add.meta["val"] = torch.ones(1)
        set_stream(add, 1)
        graph.output(add)
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        ctrl_nodes = graph.find_nodes(op="call_function", target=control_deps)
        self.assertEqual(len(ctrl_nodes), 1)
        self.assertIs(add.args[0].args[0], ctrl_nodes[0])
        graph.lint()

    def test_external_wait_event_preserves_copy_destination(self) -> None:
        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        dst = graph.placeholder("dst")
        dst.meta["val"] = torch.ones(1)
        src = graph.placeholder("src")
        src.meta["val"] = torch.ones(1)
        graph.call_function(torch.ops.streams.wait_event.default, (0, 1))
        copy = graph.call_function(torch.ops.aten.copy_.default, (dst, src))
        copy.meta["val"] = torch.ones(1)
        set_stream(copy, 1)
        graph.output(copy)
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        ctrl = graph.find_nodes(op="call_function", target=control_deps)[0]
        self.assertIs(copy.args[0], dst)
        self.assertIs(copy.args[1].args[0], ctrl)
        graph.lint()

    def test_empty_synchronize_event_anchors_record(self) -> None:
        self._assert_empty_sync_anchors_record(
            torch.ops.streams.synchronize_event.default, (0,)
        )

    def test_wait_stream_depends_on_prior_waiting_stream_work(self) -> None:
        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(1)
        prior_work = graph.call_function(torch.ops.aten.add.Tensor, (inp, 1))
        prior_work.meta["val"] = torch.ones(1)
        set_stream(prior_work, 1)
        graph.call_function(torch.ops.streams.wait_stream.default, (1, 0))
        graph.output(prior_work)
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        ctrl_nodes = graph.find_nodes(op="call_function", target=control_deps)
        self.assertEqual(len(ctrl_nodes), 1)
        self.assertIn(prior_work, ctrl_nodes[0].args[0])
        graph.lint()

    def test_wait_stream_self_wait_orders_work_once(self) -> None:
        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.ones(1)
        y = graph.placeholder("y")
        y.meta["val"] = torch.ones(1)
        prior_work = graph.call_function(torch.ops.aten.add.Tensor, (x, 1))
        prior_work.meta["val"] = torch.ones(1)
        set_stream(prior_work, 1)
        graph.call_function(torch.ops.streams.wait_stream.default, (1, 1))
        following_work = graph.call_function(torch.ops.aten.mul.Tensor, (y, 2))
        following_work.meta["val"] = torch.ones(1)
        set_stream(following_work, 1)
        graph.output((prior_work, following_work))
        gm = torch.fx.GraphModule({}, graph)

        wrap_all_sync_nodes_with_control_deps(gm)

        ctrl = graph.find_nodes(op="call_function", target=control_deps)[0]
        self.assertEqual(ctrl.args[0].count(prior_work), 1)
        self.assertIs(following_work.args[0].args[0], ctrl)
        graph.lint()


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
