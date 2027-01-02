# Owner(s): ["module: dynamo"]
from unittest.mock import patch

import torch
import torch._dynamo.test_case
from torch._dynamo.testing import extract_graph
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    requires_accelerator,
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


@requires_accelerator
class TestStreamsControlDeps(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_control_deps_wrapping_record_event(self, device) -> None:
        """Test wrapping record_event with control_deps on a two-stream graph.

        The producer stream has work before the record_event, so control_deps
        should capture those same-stream nodes as dependencies.
        """

        def fn(x) -> torch.Tensor:
            s1 = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)

            with s1:
                y = x + 1
                z = y * 2
                e.record()

            with s2:
                e.wait()
                w = z + 3

            return w

        inp = (torch.ones(2, 2, device=device),)
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        gm = fw_graphs[0]
        graph = gm.graph

        import operator

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        wrap_all_sync_nodes_with_control_deps(gm)

        # record_event has same-stream deps, and wait_event gets a
        # cross-event dependency on the record's control_deps node.
        control_deps_nodes = list(
            graph.find_nodes(op="call_function", target=control_deps)
        )
        self.assertEqual(len(control_deps_nodes), 2)
        record_ctrl_node = control_deps_nodes[0]

        # Verify getitem nodes were created for pass-through dependencies
        getitem_nodes = [
            n
            for n in graph.nodes
            if n.op == "call_function"
            and n.target == operator.getitem
            and n.args[0] is record_ctrl_node
        ]
        self.assertGreaterEqual(len(getitem_nodes), 1)

        # Verify the wait's control_deps depends on the record's control_deps
        wait_ctrl_node = control_deps_nodes[1]
        self.assertIn(record_ctrl_node, wait_ctrl_node.args[0])

    def test_control_deps_wrapping_wait_event(self, device) -> None:
        """Test wrapping wait_event with control_deps on a two-stream graph.

        The consumer stream has the wait_event, and there should be same-stream
        nodes before it that become dependencies.
        """

        def fn(x) -> torch.Tensor:
            s1 = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)

            with s1:
                y = x + 1
                e.record()

            with s2:
                a = x * 3
                e.wait()
                z = y * a

            return z

        inp = (torch.ones(2, 2, device=device),)
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        gm = fw_graphs[0]
        graph = gm.graph

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        wrap_all_sync_nodes_with_control_deps(gm)

        # Both record_event (deps: [y]) and wait_event (deps: [a]) have
        # same-stream deps, so both get wrapped.
        control_deps_nodes = list(
            graph.find_nodes(op="call_function", target=control_deps)
        )
        self.assertEqual(len(control_deps_nodes), 2)

    def test_control_deps_multiple_waiters_thread_latest_passthrough(
        self, device
    ) -> None:
        consumer1 = torch.Stream(device=device)
        consumer2 = torch.Stream(device=device)
        fork = torch.Event(device=device)
        join1 = torch.Event(device=device)
        join2 = torch.Event(device=device)

        def fn(x) -> torch.Tensor:
            default_stream = torch.accelerator.current_stream(device)
            y = x + 1
            fork.record(default_stream)

            with consumer1:
                fork.wait()
                out1 = y * 2
                join1.record()

            with consumer2:
                fork.wait()
                out2 = y * 3
                join2.record()

            default_stream.wait_event(join1)
            default_stream.wait_event(join2)
            return out1 + out2

        _, _, fw_graphs, _ = extract_graph(fn, torch.ones(2, 2, device=device))
        gm = fw_graphs[0]

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        wrap_all_sync_nodes_with_control_deps(gm)

        import operator

        wait_ctrls = []
        for ctrl in gm.graph.find_nodes(op="call_function", target=control_deps):
            subgraph = getattr(gm, ctrl.args[1].target)
            waits = subgraph.graph.find_nodes(
                op="call_function", target=torch.ops.streams.wait_event.default
            )
            if waits:
                wait_ctrls.append((waits[0].args[0], ctrl))

        event_ids = [event_id for event_id, _ in wait_ctrls]
        fork_waits = [
            ctrl for event_id, ctrl in wait_ctrls if event_ids.count(event_id) == 2
        ]
        muls = gm.graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)

        self.assertEqual(len(fork_waits), 2)
        self.assertEqual(len(muls), 2)
        self.assertIs(muls[1].args[0].target, operator.getitem)
        self.assertIs(muls[1].args[0].args[0], fork_waits[1])
        gm.graph.lint()

    @parametrize("sync_kind", ("wait_stream", "full_barrier"))
    def test_intervening_sync_updates_event_passthrough(
        self, device, sync_kind
    ) -> None:
        import operator

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        intervening_stream = torch.Stream(device=device)
        consumer_stream = torch.Stream(device=device)
        fork = torch.Event(device=device)
        intervening_event = torch.Event(device=device)

        def fn(x) -> torch.Tensor:
            default_stream = torch.accelerator.current_stream(device)
            y = x + 1
            fork.record(default_stream)

            if sync_kind == "wait_stream":
                intervening_stream.wait_stream(default_stream)
            else:
                default_stream.synchronize()
                intervening_event.record(intervening_stream)

            with consumer_stream:
                fork.wait()
                return y * 2

        _, _, fw_graphs, _ = extract_graph(fn, torch.ones(2, 2, device=device))
        gm = fw_graphs[0]
        wrap_all_sync_nodes_with_control_deps(gm)
        event_waits = []
        for ctrl in gm.graph.find_nodes(op="call_function", target=control_deps):
            subgraph = getattr(gm, ctrl.args[1].target)
            waits = subgraph.graph.find_nodes(
                op="call_function", target=torch.ops.streams.wait_event.default
            )
            if waits:
                event_waits.append(ctrl)

        consumers = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.mul.Tensor
        )
        self.assertEqual(len(event_waits), 1)
        self.assertEqual(len(consumers), 1)
        self.assertIs(consumers[0].args[0].target, operator.getitem)
        self.assertIs(consumers[0].args[0].args[0], event_waits[0])
        gm.graph.lint()

    def test_control_deps_prevents_invalid_reordering(self, device) -> None:
        """
        Test that control_deps creates proper data dependencies that prevent invalid reordering.

        This test:
        1. Creates a two-stream graph with control_deps wrapping
        2. Manually moves a node to violate the ordering
        3. Verifies graph.lint() catches the invalid ordering
        """

        def fn(x) -> torch.Tensor:
            s1 = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)

            with s1:
                y = x + 1
                z = y * 2
                e.record()

            with s2:
                e.wait()
                w = z + 3

            return w

        inp = (torch.ones(2, 2, device=device),)
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        gm = fw_graphs[0]
        graph = gm.graph

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        wrap_all_sync_nodes_with_control_deps(gm)

        control_deps_node = next(
            iter(graph.find_nodes(op="call_function", target=control_deps))
        )

        # Find add_1 (the node after the sync that uses getitem output)
        add_1_node = next(n for n in graph.nodes if n.name == "add_1")

        # Verify valid ordering: control_deps before add_1
        original_order = [n.name for n in graph.nodes if n.op == "call_function"]
        self.assertLess(
            original_order.index("control_deps"),
            original_order.index("add_1"),
            "control_deps should be before add_1 in valid ordering",
        )

        graph.lint()  # Should not raise

        # Manually move add_1 BEFORE control_deps (violates dependency)
        control_deps_node.prepend(add_1_node)

        # Verify the order is now wrong (add_1 comes before control_deps)
        violated_order = [n.name for n in graph.nodes if n.op == "call_function"]
        self.assertLess(
            violated_order.index("add_1"),
            violated_order.index("control_deps"),
            "add_1 should be before control_deps after manual move (violating order)",
        )

        # graph.lint() should catch the invalid ordering
        with self.assertRaises(RuntimeError):
            graph.lint()

    def test_cross_event_deps_multiple_events(self, device) -> None:
        """Stress test: multiple events across three streams.

        Verifies that each wait_event's control_deps node depends on exactly
        the matching record_event's control_deps node (by event index), not
        on some other event's node.

        Graph layout:
          s1: x+1 -> record(e1) -> x+5 -> record(e2)
          s2: wait(e1) -> x*3
          s3: wait(e2) -> x*7
        """

        def fn(x) -> torch.Tensor:
            s1 = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            s3 = torch.Stream(device=device)
            e1 = torch.Event(device=device)
            e2 = torch.Event(device=device)

            with s1:
                y = x + 1
                e1.record()
                z = x + 5
                e2.record()

            with s2:
                e1.wait()
                a = x * 3

            with s3:
                e2.wait()
                b = x * 7

            return a + b + y + z

        inp = (torch.ones(2, 2, device=device),)
        # Patch out wrapping so we get the raw graph to manually wrap below.
        with patch(
            "torch._functorch._aot_autograd.graph_capture.wrap_all_sync_nodes_with_control_deps"
        ):
            (
                _,
                _,
                fw_graphs,
                _,
            ) = extract_graph(fn, *inp)

        gm = fw_graphs[0]
        graph = gm.graph

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        # Capture event indices before wrapping so we can verify correspondence.
        # Each sync node has args (event_index, stream_index).
        record_event_indices = []
        wait_event_indices = []
        for node in graph.nodes:
            if node.op != "call_function":
                continue
            if node.target is torch.ops.streams.record_event.default:
                record_event_indices.append(node.args[0])
            elif node.target is torch.ops.streams.wait_event.default:
                wait_event_indices.append(node.args[0])

        self.assertEqual(len(record_event_indices), 2)
        self.assertEqual(len(wait_event_indices), 2)
        # Each wait corresponds to exactly one record by event index
        self.assertEqual(set(record_event_indices), set(wait_event_indices))

        wrap_all_sync_nodes_with_control_deps(gm)

        # 2 records + 2 waits = 4 control_deps nodes. Each record has
        # same-stream deps, and each wait gets a cross-event dep.
        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        self.assertEqual(len(ctrl_nodes), 4)

        # Graph order follows program order: both records (s1 block) before
        # both waits (s2, s3 blocks).
        record_e1_ctrl = ctrl_nodes[0]
        record_e2_ctrl = ctrl_nodes[1]
        wait_e1_ctrl = ctrl_nodes[2]
        wait_e2_ctrl = ctrl_nodes[3]

        # wait(e1) depends on record(e1), not record(e2)
        self.assertIn(record_e1_ctrl, wait_e1_ctrl.args[0])
        self.assertNotIn(record_e2_ctrl, wait_e1_ctrl.args[0])

        # wait(e2) depends on record(e2), not record(e1)
        self.assertIn(record_e2_ctrl, wait_e2_ctrl.args[0])
        self.assertNotIn(record_e1_ctrl, wait_e2_ctrl.args[0])

        graph.lint()

    def test_cross_event_deps_event_reuse(self, device) -> None:
        """Test that reusing an event updates the cross-event dependency.

        When the same event is recorded twice with work in between, the wait
        should depend on the LAST record's control_deps node (matching stream
        semantics where record() overwrites the event).
        """

        def fn(x) -> torch.Tensor:
            s1 = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)

            with s1:
                y = x + 1
                e.record()  # first record
                z = y * 2
                e.record()  # second record, reuses same event

            with s2:
                e.wait()
                w = x + 3

            return w + z

        inp = (torch.ones(2, 2, device=device),)
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        gm = fw_graphs[0]
        graph = gm.graph

        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        wrap_all_sync_nodes_with_control_deps(gm)

        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        # 2 records + 1 wait = 3 control_deps nodes
        self.assertEqual(len(ctrl_nodes), 3)

        record1_ctrl = ctrl_nodes[0]
        record2_ctrl = ctrl_nodes[1]
        wait_ctrl = ctrl_nodes[2]

        # The wait depends on the SECOND record (last write wins), not the first
        self.assertIn(record2_ctrl, wait_ctrl.args[0])
        self.assertNotIn(record1_ctrl, wait_ctrl.args[0])

        graph.lint()

    def test_control_deps_wrapping_synchronize_event(self, device) -> None:
        """Test that synchronize_event threads recorded ops' values through.

        After record_event wraps ops in control_deps and produces getitem
        pass-throughs, synchronize_event must also thread those through so
        that subsequent consumers depend on the synchronize.
        """

        def fn(x) -> torch.Tensor:
            e = torch.Event(device=device)
            y = x + 1
            e.record()
            e.synchronize()
            # z uses y which was produced before the record — its value must
            # be threaded through both record and synchronize control_deps.
            z = y * 2
            return z

        inp = (torch.ones(2, 2, device=device),)
        # Patch out wrapping so we get the raw graph to manually wrap below.
        with patch(
            "torch._functorch._aot_autograd.graph_capture.wrap_all_sync_nodes_with_control_deps"
        ):
            (
                _,
                _,
                fw_graphs,
                _,
            ) = extract_graph(fn, *inp)

        gm = fw_graphs[0]
        graph = gm.graph

        import operator

        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps

        # extract_graph doesn't annotate streams, so set stream metadata on
        # compute nodes to match the record_event's stream index.
        record_node = next(
            n
            for n in graph.nodes
            if n.op == "call_function"
            and n.target is torch.ops.streams.record_event.default
        )
        stream_idx = record_node.args[1]
        for n in graph.nodes:
            if (
                n.op == "call_function"
                and "val" in n.meta
                and n.target
                not in (
                    torch.ops.streams.record_event.default,
                    torch.ops.streams.synchronize_event.default,
                )
            ):
                set_stream(n, stream_idx)

        wrap_all_sync_nodes_with_control_deps(gm)

        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        # record_event + synchronize_event = 2 control_deps nodes
        self.assertEqual(len(ctrl_nodes), 2)
        record_ctrl = ctrl_nodes[0]
        sync_ctrl = ctrl_nodes[1]

        # synchronize_event's control_deps should depend on record's ctrl
        self.assertIn(record_ctrl, sync_ctrl.args[0])

        # The record should thread through the add (y = x + 1)
        record_getitems = [
            n
            for n in graph.nodes
            if n.op == "call_function"
            and n.target == operator.getitem
            and n.args[0] is record_ctrl
        ]
        self.assertGreaterEqual(len(record_getitems), 1)

        # Those getitems should be passed through synchronize's control_deps
        # as additional args (the passthrough deps)
        sync_passthrough_args = sync_ctrl.args[2:]  # skip (deps_tuple, subgraph)
        for getitem in record_getitems:
            self.assertIn(
                getitem,
                sync_passthrough_args,
                "record_event's getitem should be threaded through synchronize_event",
            )

        # The mul (z = y * 2) should consume a getitem from synchronize's
        # control_deps, not directly from record's.
        sync_getitems = [
            n
            for n in graph.nodes
            if n.op == "call_function"
            and n.target == operator.getitem
            and n.args[0] is sync_ctrl
        ]
        self.assertGreaterEqual(len(sync_getitems), 1)

        # Find the mul node and verify it uses a sync getitem
        mul_nodes = [
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.mul.Tensor
        ]
        self.assertEqual(len(mul_nodes), 1)
        mul_args = set(mul_nodes[0].args)
        self.assertTrue(
            mul_args & set(sync_getitems),
            "mul should depend on synchronize_event's getitem, not record_event's",
        )

    def test_external_event_synchronize_threads_inputs(self, device) -> None:
        """When the event was recorded externally, synchronize threads graph inputs through."""

        def fn(x):
            e = torch.Event(device=device)
            y = x + 1
            e.record()
            e.synchronize()
            z = y * 2
            return z

        inp = (torch.ones(2, 2, device=device),)
        # Patch out wrapping so we get the raw graph to manually wrap below.
        with patch(
            "torch._functorch._aot_autograd.graph_capture.wrap_all_sync_nodes_with_control_deps"
        ):
            (
                _,
                _,
                fw_graphs,
                _,
            ) = extract_graph(fn, *inp)

        gm = fw_graphs[0]
        graph = gm.graph

        from torch._functorch._aot_autograd.streams import (
            set_stream,
            wrap_all_sync_nodes_with_control_deps,
        )

        # Remove the record_event to simulate an externally-recorded event.
        record_node = next(
            n
            for n in graph.nodes
            if n.op == "call_function"
            and n.target is torch.ops.streams.record_event.default
        )
        stream_idx = record_node.args[1]
        graph.erase_node(record_node)

        # Set stream metadata on compute nodes.
        for n in graph.nodes:
            if (
                n.op == "call_function"
                and "val" in n.meta
                and n.target is not torch.ops.streams.synchronize_event.default
            ):
                set_stream(n, stream_idx)

        wrap_all_sync_nodes_with_control_deps(gm)
        gm.recompile()

        from torch._inductor.fx_passes.control_dependencies import control_deps

        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        self.assertEqual(len(ctrl_nodes), 1)
        ctrl = ctrl_nodes[0]
        add = graph.find_nodes(op="call_function", target=torch.ops.aten.add.Tensor)[0]
        mul = graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)[0]
        self.assertIn(add, ctrl.args[0])
        self.assertIs(mul.args[0].args[0], ctrl)

        graph.lint()

    def test_same_stream_record_ordering(self, device) -> None:
        """Two record_events on one stream must be ordered relative to each other.

        The second record's per-stream work was reset by the first, so without
        an explicit edge it is emitted bare (no control_deps) and can float above
        the compute, capturing nothing -- the same 'bare side-effectful sync
        floats' bug as an unanchored synchronize_stream. Each record must depend
        on the prior sync on its own stream, so the second record's control_deps
        depends on the first record's control_deps node.
        """

        def fn(x) -> torch.Tensor:
            s = torch.Stream(device=device)
            e1 = torch.Event(device=device)
            e2 = torch.Event(device=device)
            e3 = torch.Event(device=device)
            with s:
                a = x + 1
                e1.record()
                e2.record()  # deps reset by e1 -> would be bare without the fix
                e3.record()
            return a

        inp = (torch.ones(2, 2, device=device),)
        # extract_graph already runs wrap_all_sync_nodes_with_control_deps, so
        # assert on its output directly (re-running the pass would wrap the bare
        # e2 a second time and mask the bug).
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        graph = fw_graphs[0].graph

        from torch._inductor.fx_passes.control_dependencies import control_deps

        # All records must be wrapped -- e2/e3 must not be left bare nodes.
        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        self.assertEqual(len(ctrl_nodes), 3)
        record1_ctrl, record2_ctrl, record3_ctrl = ctrl_nodes

        # Each record depends only on its immediate predecessor, keeping the
        # per-stream sync ordering a linear chain rather than its full history.
        self.assertIn(record1_ctrl, record2_ctrl.args[0])
        self.assertIn(record2_ctrl, record3_ctrl.args[0])
        self.assertNotIn(record1_ctrl, record3_ctrl.args[0])

        graph.lint()


instantiate_device_type_tests(
    TestStreamsControlDeps, globals(), allow_xpu=True, except_for=("cpu",)
)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
