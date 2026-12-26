# Owner(s): ["module: dynamo"]
import gc
import re
import sys
import types
import unittest
import weakref
from unittest.mock import patch

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo import trace_rules
from torch._dynamo.device_interface import (
    device_interfaces,
    DeviceInterface,
    get_interface_for_device,
    register_interface_for_device,
)
from torch._dynamo.graph_bytecode_inputs import (
    CURRENT_STREAM_INDEX,
    get_external_object_by_index,
    index_to_external_object_weakref,
    reset_user_object_tracking,
    store_user_object_weakrefs,
)
from torch._dynamo.testing import extract_graph, remove_trailing_space
from torch._dynamo.variables.torch import TorchInGraphFunctionVariable
from torch._dynamo.variables.user_defined import UserDefinedClassVariable
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    IS_MACOS,
    IS_WINDOWS,
    parametrize,
    requires_accelerator,
    requires_cuda,
    requires_multigpu,
    requires_xpu,
    TEST_WITH_ROCM,
)


def remove_file_comment(gm_str: str) -> str:
    return remove_trailing_space(re.sub(r"File.*\n", "\n", gm_str))


def print_graph(graph: torch.fx.GraphModule) -> str:
    return remove_file_comment(graph.print_readable(print_output=False))


def strip_annotation_desc(gm_str: str) -> str:
    """Strip the stack-trace description off "# Annotation: {...}" lines.

    The description ("Backward of forward node:" vs "No stacktrace found for
    following nodes") is execution-order dependent for nodes synthesized by the
    streams pass, so keep only the meaningful stream annotation.
    """
    return re.sub(r"(# Annotation: \{[^}]*\}).*", r"\1", gm_str)


def compile_and_get_synchronize_device_args(sync, x):
    """Compile a fn calling ``sync()`` and return its synchronize_device args."""

    def fn(x):
        y = x + 1
        sync()
        return y * 2

    torch._dynamo.reset()
    backend = torch._dynamo.testing.EagerAndRecordGraphs()
    out = torch.compile(fn, backend=backend, fullgraph=True)(x)
    torch.testing.assert_close(out, (x + 1) * 2)
    # fullgraph=True guarantees a single graph.
    (graph,) = backend.graphs
    return [
        node.args
        for node in graph.graph.nodes
        if node.target is torch.ops.streams.synchronize_device
    ]


@instantiate_parametrized_tests
class TestStreamsGeneric(torch._dynamo.test_case.TestCase):
    @unittest.skip("Needs graph break support with annotation context")
    def test_stream_enter_exit_graph_break(self):
        pass

    @unittest.skip("Needs graph break support with annotation context")
    def test_nested_stream_enter_exit_graph_break(self):
        pass

    def test_is_marked_side_effectful(self):
        self.assertIn(
            torch.ops.streams.fork.default, torch.fx.node._side_effectful_functions
        )
        self.assertIn(
            torch.ops.streams.join.default, torch.fx.node._side_effectful_functions
        )
        self.assertIn(
            torch.ops.streams.wait_event.default,
            torch.fx.node._side_effectful_functions,
        )
        self.assertIn(
            torch.ops.streams.record_event.default,
            torch.fx.node._side_effectful_functions,
        )
        self.assertIn(
            torch.ops.streams.synchronize_event.default,
            torch.fx.node._side_effectful_functions,
        )

    def test_sync_dealloc_has_fake_impl(self):
        """Test that sync_dealloc has a registered fake impl.

        Without a fake impl, Inductor's backward compilation crashes when the
        backward graph contains cross-stream sync_dealloc ops.
        """
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            t = torch.randn(4)
            # Should not raise "no fake impl registered"
            torch.ops.streams.sync_dealloc.default(0, 1, t)

    def test_record_stream_has_fake_impl(self):
        """Test that record_stream's fake impl has the correct signature."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            t = torch.randn(4)
            # Should not raise due to signature mismatch
            torch.ops.streams.record_stream.default(t, 0)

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

    def test_registered_device_stream_event_in_graph_classes(self):
        class TestStream(torch.Stream):
            pass

        class TestEvent(torch.Event):
            pass

        class TestInterface(DeviceInterface):
            Stream = TestStream
            Event = TestEvent

        class PlaceholderInterface(DeviceInterface):
            pass

        UserDefinedClassVariable._in_graph_classes.cache_clear()
        self.addCleanup(UserDefinedClassVariable._in_graph_classes.cache_clear)
        self.assertNotIn(TestStream, UserDefinedClassVariable._in_graph_classes())

        with patch.dict(device_interfaces):
            register_interface_for_device("test", TestInterface)
            register_interface_for_device("placeholder", PlaceholderInterface)
            in_graph_classes = UserDefinedClassVariable._in_graph_classes()

            for device in ("cuda", "xpu"):
                device_interface = device_interfaces[device]
                for base, cls in (
                    (torch.Stream, device_interface.Stream),
                    (torch.Event, device_interface.Event),
                ):
                    if isinstance(cls, type) and issubclass(cls, base):
                        self.assertIn(cls, in_graph_classes)
                    else:
                        self.assertNotIn(cls, in_graph_classes)
            self.assertIn(TestStream, in_graph_classes)
            self.assertIn(TestEvent, in_graph_classes)
            self.assertNotIn(DeviceInterface.Stream, in_graph_classes)
            self.assertNotIn(DeviceInterface.Event, in_graph_classes)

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

    def test_cpu_synchronize_explicit_none(self) -> None:
        # Eager treats device=None as the current device; Dynamo used to crash
        # calling torch.device(None).
        x = torch.ones(2, 2)
        for sync in (
            lambda: torch.cpu.synchronize(None),
            lambda: torch.cpu.synchronize(device=None),
        ):
            self.assertEqual(compile_and_get_synchronize_device_args(sync, x), [])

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

    def test_event_subclass_python_type(self):
        class MyEvent(torch.Event):
            pass

        def fn(e):
            return torch.ones(2) if type(e) is MyEvent else torch.zeros(2)

        res = torch.compile(fn, backend="eager", fullgraph=True)(MyEvent(device="cpu"))
        self.assertEqual(res, torch.ones(2))

    @parametrize("holder_kind", ("list", "set", "attr"))
    def test_event_record_after_input_mutation_escapes_via_container(self, holder_kind):
        # The event is stored into caller-owned state, which is replayed at
        # subgraph exit and so is reachable from outside the region.
        class Holder:
            pass

        def fn(x, holder):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            if holder_kind == "list":
                holder.append(e)
            elif holder_kind == "set":
                holder.add(e)
            else:
                holder.evt = e
            return x + 1

        holder = {"list": [], "set": set(), "attr": Holder()}[holder_kind]
        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu"), holder
            )

    def test_event_record_after_input_mutation_escapes_via_return_set(self):
        # The event is inside a newly-built set returned from the
        # compiled region.  The set is not in id_to_variable, so the
        # event is reachable only through all_stack_values -- and only
        # if the traversal follows HashableTracker dict keys.
        def fn(x):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            return {e}

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_generator_finally(self):
        # The event is created and recorded inside a generator's finally
        # block -- close_local_generators traces the finally bytecode
        # after the first escape scan, so this exercises the second scan
        # at the end of compile_subgraph. Unlike
        # test_event_record_after_input_mutation_non_escaping_generator_finally
        # (same shape but no escape), the finally block here appends the
        # event to a pre-existing list argument, so it does escape and
        # must error.
        def gen(s, holder):
            try:
                yield
            finally:
                e = torch.Event(device="cpu")
                e.record(s)
                holder.append(e)

        def fn(x, holder):
            s = torch.Stream(device="cpu")
            with s:
                x.add_(1)
                g = gen(s, holder)
                next(g)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu"), []
            )

    def test_event_record_after_input_mutation_escapes_via_generator_finally_deferred(
        self,
    ):
        # The event is created and recorded in the main function body, so
        # it is pending but not escaping at the first escape scan (before
        # close_local_generators runs). It only escapes afterward, when
        # the generator's finally block appends it to a pre-existing list
        # -- this must be caught by the second scan, not silently dropped
        # by the first.
        def gen(holder, e):
            try:
                yield
            finally:
                holder.append(e)

        def fn(x, holder):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
                g = gen(holder, e)
                next(g)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu"), []
            )

    @torch._dynamo.config.patch(reorderable_logging_functions={print})
    def test_event_record_after_input_mutation_escapes_via_debug_locals(self):
        # Verifies the tx.debug_locals root: codegen_suffix always codegens
        # debug_locals as an actual call at subgraph exit, so the event has
        # to be reconstructed there, which the analysis conservatively
        # treats as an escape.  (can_reorder_logs only admits the event
        # wrapped in a StringFormatVariable, so print itself receives a
        # string -- the event is materialized, not handed to user code.)
        def fn(x):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            print("{}".format(e))  # noqa: UP032 (needs .format() to trace as StringFormatVariable)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_raises_when_input_stream_waits(self):
        # The event never leaves the region, but s2 waits on it and is
        # therefore ordered after the record point -- and the caller owns s2,
        # so synchronizing it outside observes the same stale input.
        # This errors while tracing rather than through the escape scan: a
        # stream the caller passed in is reachable from outside by
        # construction, so there is nothing to prove about reachability.
        def fn(x, s2):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            e.wait(s2)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu"), torch.Stream(device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_returned_waiting_stream(
        self,
    ):
        # s2 waits on the event and is then returned, so synchronizing it
        # outside observes the pre-mutation input.  Here s2 is created inside
        # the region and has no source, so only the escape scan can catch it.
        def fn(x):
            s = torch.Stream(device="cpu")
            s2 = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            return s2

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_event_on_waiting_stream(
        self,
    ):
        # Neither the original event nor the waiting stream escapes, but a
        # second event recorded on that stream does.  It is ordered after
        # e.record(), which is still before the epilogue copy updates x, so
        # synchronizing on it outside observes the stale input.
        def fn(x):
            s = torch.Stream(device="cpu")
            s2 = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            e2 = torch.Event(device="cpu")
            e2.record(s2)
            return e2

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    @parametrize("second_mutation", (False, True))
    def test_event_record_after_input_mutation_escapes_via_recording_stream(
        self, second_mutation
    ):
        # Returning the stream the event was recorded on.  Synchronizing that
        # stream from outside is ordered after x is updated only while it is
        # also the last stream to write x, because the epilogue copy is
        # scheduled onto the last writer: without the second mutation it does
        # cover the copy, and with it the copy follows s2 instead, so a sync
        # on s lands after the record but before x is updated.
        #
        # Both must raise.  Which stream ends up owning the copy is decided
        # when the backend schedules the graph, long after this check runs --
        # with an eager backend there is no epilogue copy at all -- so the
        # two cases are indistinguishable here and the first is a deliberate
        # over-approximation.  main rejects both at record time.
        def fn(x):
            s = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            if second_mutation:
                s2 = torch.Stream(device="cpu")
                with s2:
                    x.add_(1)
            return s

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def test_event_record_after_input_mutation_escapes_via_waited_on_stream(self):
        # Ordering is transitive: s2 waits on the event, s3 waits on s2, so s3
        # is ordered after the record point as well.  Only s3 is returned, so
        # synchronizing it outside observes the stale input even though neither
        # the event nor s2 ever leaves the region.
        def fn(x):
            s = torch.Stream(device="cpu")
            s2 = torch.Stream(device="cpu")
            s3 = torch.Stream(device="cpu")
            e = torch.Event(device="cpu")
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            s3.wait_stream(s2)
            return s3

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device="cpu")
            )

    def _record_reconstructed_types(self):
        """Build a (seen, record) pair where record appends the runtime type of
        each argument. record is dynamo-disabled so it runs eagerly on whatever
        the graph actually reconstructed instead of being traced."""
        seen = []

        @torch._dynamo.disable
        def record(*objs):
            seen.extend(type(obj) for obj in objs)

        return seen, record

    def _allow_in_graph_classes(self, *classes):
        original = UserDefinedClassVariable._in_graph_classes
        return patch.object(
            UserDefinedClassVariable,
            "_in_graph_classes",
            staticmethod(lambda: original() | set(classes)),
        )

    def test_stream_event_subclass_preserved_across_graph_break(self):
        # A stream/event created inside the graph is rebuilt from emitted
        # bytecode in the resumed frame. The subclass has to survive that
        # rebuild: backends downcast the result to their own stream/event type.
        class MyStream(torch.Stream):
            pass

        class MyEvent(torch.Event):
            pass

        seen, record = self._record_reconstructed_types()

        def fn(x):
            stream = MyStream()
            event = MyEvent()
            torch._dynamo.graph_break()
            record(stream, event)
            return x + 1

        with self._allow_in_graph_classes(MyStream, MyEvent):
            compiled = torch.compile(fn, backend="eager", fullgraph=False)
            x = torch.ones(2, 2)
            self.assertEqual(compiled(x), x + 1)

        self.assertEqual(seen, [MyStream, MyEvent])

    def test_stream_subclass_change_recompiles_and_reconstructs(self):
        class FirstStream(torch.Stream):
            pass

        class SecondStream(torch.Stream):
            pass

        class MyEvent(torch.Event):
            pass

        seen, record = self._record_reconstructed_types()
        stream_cls = FirstStream

        def fn(x):
            stream = stream_cls()
            event = MyEvent()
            torch._dynamo.graph_break()
            record(stream, event)
            return x + 1

        counter = torch._dynamo.testing.CompileCounter()
        with self._allow_in_graph_classes(FirstStream, SecondStream, MyEvent):
            compiled = torch.compile(fn, backend=counter, fullgraph=False)
            x = torch.ones(2, 2)
            self.assertEqual(compiled(x), x + 1)
            frame_count = counter.frame_count
            self.assertEqual(compiled(x), x + 1)
            self.assertEqual(counter.frame_count, frame_count)
            self.assertEqual(seen, [FirstStream, MyEvent] * 2)

            # Rebinding the cell must invalidate the guard, and the rebuilt
            # graph must reconstruct the new subclass rather than the old one.
            stream_cls = SecondStream
            self.assertEqual(compiled(x), x + 1)
            self.assertGreater(counter.frame_count, frame_count)

        self.assertEqual(seen[-2:], [SecondStream, MyEvent])

    def test_stream_context_python_type_explicit_and_derived(self):
        """An explicit type wins; else torch.<device type>.StreamContext is derived."""
        from torch._dynamo.variables.streams import StreamContextVariable

        class FakeStreamContext:
            pass

        stub = types.SimpleNamespace(user_object_index=0)
        var = StreamContextVariable.create(
            None, stub, stream_context_type=FakeStreamContext
        )
        self.assertIs(var.python_type(), FakeStreamContext)

        dev = types.SimpleNamespace(type="stream_ctx_fakedev")
        var = StreamContextVariable.create(
            None, types.SimpleNamespace(user_object_index=0, device=dev)
        )
        fake_module = types.SimpleNamespace(StreamContext=FakeStreamContext)
        with patch.object(torch, "stream_ctx_fakedev", fake_module, create=True):
            self.assertIs(var.python_type(), FakeStreamContext)

    def test_stream_context_python_type_cuda_fallback_logs_once(self):
        """Unknown device: falls back to torch.cuda and logs once at debug."""
        from torch._dynamo.variables.streams import (
            _log_missing_stream_context,
            StreamContextVariable,
        )

        dev = types.SimpleNamespace(type="stream_ctx_unknown_dev")
        var = StreamContextVariable.create(
            None, types.SimpleNamespace(user_object_index=0, device=dev)
        )
        _log_missing_stream_context.cache_clear()
        self.addCleanup(_log_missing_stream_context.cache_clear)
        with self.assertLogs("torch._dynamo.variables.streams", "DEBUG") as logs:
            self.assertIs(var.python_type(), torch.cuda.StreamContext)
            self.assertIs(var.python_type(), torch.cuda.StreamContext)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("exposes no StreamContext", logs.output[0])

    def test_stream_context_slot_and_fallback(self):
        """A filled slot wins; an unfilled one derives torch.<device>.StreamContext."""
        from torch._dynamo.variables.streams import interface_stream_context_type

        class FakeStreamContext:
            pass

        def fake_stream(_):
            pass

        # Filled slot: used even though torch.<dev> has no StreamContext.
        filled = type(
            "FilledInterface",
            (DeviceInterface,),
            {
                "stream": staticmethod(fake_stream),
                "StreamContext": FakeStreamContext,
            },
        )
        self.assertIs(
            interface_stream_context_type(filled, "filleddev"), FakeStreamContext
        )

        # Unfilled slot: fall back to the device module, stripping npu:0-style
        # per-index suffixes.
        unfilled = type(
            "UnfilledInterface",
            (DeviceInterface,),
            {"stream": staticmethod(fake_stream)},
        )
        fake_module = types.SimpleNamespace(StreamContext=FakeStreamContext)
        with patch.object(torch, "fallbackdev", fake_module, create=True):
            self.assertIs(
                interface_stream_context_type(unfilled, "fallbackdev:3"),
                FakeStreamContext,
            )
        # Nothing to derive from: unknown.
        self.assertIsNone(interface_stream_context_type(unfilled, "missingdev"))

    def test_stream_context_slot_contract(self):
        """The sentinel raises, in-tree slots are filled, and values are classes."""
        checked = 0
        for dev in ("cuda", "xpu", "mtia"):
            # A build without the backend may not expose torch.<dev>; skip it
            # rather than fail the whole test.
            device_mod = getattr(torch, dev, None)
            if device_mod is None or not hasattr(device_mod, "StreamContext"):
                continue
            self.assertIs(
                get_interface_for_device(dev).StreamContext,
                device_mod.StreamContext,
            )
            checked += 1
        if checked == 0:
            self.skipTest("no in-tree device module exposes a StreamContext")
        # cpu does not register a stream() and keeps the sentinel.
        self.assertIs(
            get_interface_for_device("cpu").StreamContext,
            DeviceInterface.StreamContext,
        )
        with self.assertRaisesRegex(NotImplementedError, "StreamContext slot"):
            DeviceInterface.StreamContext()

        # A non-class slot value is rejected at registration time.
        def fake_stream(_):
            pass

        bad = type(
            "BadInterface",
            (DeviceInterface,),
            {"stream": staticmethod(fake_stream), "StreamContext": "not a type"},
        )
        with patch.dict(device_interfaces):
            with self.assertRaisesRegex(TypeError, "must be a class"):
                register_interface_for_device("baddev", bad)

    def test_stream_context_builder_ignores_devices_without_stream(self):
        """torch.cpu.StreamContext is not treated as a traced stream context."""
        from torch._dynamo.variables.streams import stream_context_device_type

        cpu_mod = getattr(torch, "cpu", None)
        if cpu_mod is None or not hasattr(cpu_mod, "StreamContext"):
            self.skipTest("torch.cpu.StreamContext is unavailable")
        # __new__ only: constructing a real context touches device state.
        cpu_ctx = cpu_mod.StreamContext.__new__(cpu_mod.StreamContext)
        self.assertIsNone(stream_context_device_type(cpu_ctx))
        # Sanity check the matcher is live for a device that does register stream.
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "StreamContext"):
            cuda_ctx = torch.cuda.StreamContext.__new__(torch.cuda.StreamContext)
            self.assertEqual(stream_context_device_type(cuda_ctx), "cuda")

    def test_stream_context_handler_resolves_per_interface(self):
        """The handler resolves the type from the interface owning the stream fn."""
        from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

        handlers = TorchInGraphFunctionVariable._get_handlers()
        checked = 0
        for dev in ("cuda", "xpu", "mtia"):
            device_mod = getattr(torch, dev, None)
            stream_fn = getattr(device_mod, "stream", None)
            if stream_fn is None or not hasattr(device_mod, "StreamContext"):
                continue
            self.assertIn(stream_fn, handlers)
            stub = types.SimpleNamespace(user_object_index=0, device=torch.device(dev))
            ctx = handlers[stream_fn](
                types.SimpleNamespace(value=stream_fn), None, stub
            )
            self.assertIs(ctx.stream_context_type, device_mod.StreamContext)
            checked += 1
        if checked == 0:
            self.skipTest("no in-tree device module exposes a StreamContext")

    def test_stream_context_handler_without_stream_context(self):
        """A registered device whose module exposes no StreamContext is left unknown."""
        from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

        def fake_stream(_):
            pass

        fake_interface = type(
            "FakeInterface",
            (DeviceInterface,),
            {"stream": staticmethod(fake_stream), "is_gpu": staticmethod(bool)},
        )
        # torch.fakedev has no StreamContext, so the handler cannot derive a type.
        fake_module = types.SimpleNamespace()
        handler = TorchInGraphFunctionVariable._get_handlers()[torch.cuda.stream]
        # patch.dict rather than cache_clear: registering mutates the registry.
        with patch.dict(device_interfaces), patch.object(
            torch, "fakedev", fake_module, create=True
        ):
            register_interface_for_device("fakedev", fake_interface)
            stub = types.SimpleNamespace(
                user_object_index=0, device=torch.device("cuda")
            )
            ctx = handler(types.SimpleNamespace(value=fake_stream), None, stub)
        self.assertIsNone(ctx.stream_context_type)


@requires_accelerator
class TestStreams(torch._dynamo.test_case.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()

    def test_stream_context_python_type(self, device):
        device_mod = getattr(torch, torch.device(device).type)
        if not hasattr(device_mod, "StreamContext"):
            self.skipTest(f"{device_mod.__name__} has no StreamContext")

        def fn(s):
            ctx = device_mod.stream(s)
            return (
                torch.ones(2)
                if isinstance(ctx, device_mod.StreamContext)
                else torch.zeros(2)
            )

        s = device_mod.Stream()
        res = torch.compile(fn, backend="eager", fullgraph=True)(s)
        self.assertEqual(res, torch.ones(2))
        self.assertEqual(res, fn(s))

    def test_stream_context_handler_type_propagation(self, device):
        """The per-device stream handler forwards the device's StreamContext."""
        from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

        device_mod = getattr(torch, torch.device(device).type)
        if not hasattr(device_mod, "StreamContext"):
            self.skipTest(f"{device_mod.__name__} has no StreamContext")
        handler = TorchInGraphFunctionVariable._get_handlers().get(device_mod.stream)
        if handler is None:
            self.skipTest(f"{device_mod.__name__}.stream has no registered handler")
        if handler.__code__.co_name != "handle_device_interface_stream":
            self.skipTest(f"{device_mod.__name__} overrides the stream handler")
        stub = types.SimpleNamespace(user_object_index=0, device=torch.device(device))
        ctx = handler(types.SimpleNamespace(value=device_mod.stream), None, stub)
        self.assertIs(ctx.stream_context_type, device_mod.StreamContext)
        self.assertIs(ctx.python_type(), device_mod.StreamContext)

    def test_stream_context_handler_derivation_without_type(self, device):
        """A variable built without an explicit type derives this device's."""
        from torch._dynamo.variables.streams import StreamContextVariable

        device_mod = getattr(torch, torch.device(device).type)
        if not hasattr(device_mod, "StreamContext"):
            self.skipTest(f"{device_mod.__name__} has no StreamContext")
        stub = types.SimpleNamespace(user_object_index=0, device=torch.device(device))
        var = StreamContextVariable.create(None, stub)
        self.assertIsNone(var.stream_context_type)
        self.assertIs(var.python_type(), device_mod.StreamContext)

    def test_stream_weakref(self, device):
        s = torch.Stream(device=device)
        weakref.ref(s)

    def test_event_weakref(self, device):
        e = torch.Event(device=device)
        weakref.ref(e)

    def _assert_weakref_callback_fires(self, factory):
        """Backend Stream/Event tp_dealloc overrides must call
        PyObject_ClearWeakRefs so that weakrefs to destroyed instances
        are properly cleared.  Without it, the weakref's wr_object is
        left dangling and any later access (e.g. the dynamo external-
        object registry being cleared at interpreter finalization)
        hits a use-after-free.

        The callback firing is the only reliable Python-level signal —
        `weakref.ref(s)() is None` can return True even with the bug
        present, because other CPython paths may null wr_object
        without invoking callbacks (Objects/weakrefobject.c).
        """
        called = []
        obj = factory()
        # `_weakref_keepalive` must outlive `del obj` so the callback
        # has a chance to fire; the binding is load-bearing.
        _weakref_keepalive = weakref.ref(obj, lambda _ref: called.append(True))
        del obj
        gc.collect()
        self.assertEqual(called, [True])
        del _weakref_keepalive

    def test_backend_stream_event_weakref_callback(self, device):
        device_mod = getattr(torch, torch.device(device).type, None)
        if (
            device_mod is None
            or not hasattr(device_mod, "Stream")
            or not hasattr(device_mod, "Event")
        ):
            self.skipTest(f"No backend-specific Stream/Event for {device}")
        self._assert_weakref_callback_fires(device_mod.Stream)
        self._assert_weakref_callback_fires(device_mod.Event)

    def test_stream_enter_exit(self, device):
        def fn(x, y, s1, s2):
            with s1:
                z1 = torch.add(x, y)
            # z1 is produced on s1 and read below on s2; without this wait
            # that read is unordered.
            s2.wait_stream(s1)
            with s2:
                z = torch.add(x, y)
                y = z + 2 + z1

            return y

        inp = (
            torch.ones(2, 2, device=device) + 1,
            torch.ones(2, 2, device=device),
            torch.Stream(device=device),
            torch.Stream(device=device),
        )
        # Inputs are built on the ambient stream and first read inside a stream
        # context. torch.Stream.__enter__/__exit__ only swap the current stream
        # and insert no synchronization, so nothing orders that read.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        torch.accelerator.synchronize()
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]", arg1_1: "f32[2, 2]"):
        # Annotation: {'stream': 1}
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1)

        # No stacktrace found for following nodes
        subgraph_wait_stream = self.subgraph_wait_stream
        control_deps = torch.ops.higher_order.control_deps((add, arg0_1, arg1_1), subgraph_wait_stream, add, arg0_1, arg1_1);  add = arg0_1 = arg1_1 = subgraph_wait_stream = None
        getitem_2: "f32[2, 2]" = control_deps[3]
        getitem_1: "f32[2, 2]" = control_deps[2]

        # Annotation: {'stream': 1}
        getitem: "f32[2, 2]" = control_deps[1];  control_deps = None

        # Annotation: {'stream': 2}
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(getitem_1, getitem_2);  getitem_1 = getitem_2 = None

        # Annotation: {'stream': 2}
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(add_1, 2);  add_1 = None
        add_3: "f32[2, 2]" = torch.ops.aten.add.Tensor(add_2, getitem);  add_2 = getitem = None
        return (add_3,)

    class subgraph_wait_stream(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]", dep_2: "f32[2, 2]"):
            #
            wait_stream_default = torch.ops.streams.wait_stream.default(2, 1)
            return (wait_stream_default, dep_0, dep_1, dep_2)
""",
        )

    @unittest.skip("Needs graph break support with annotation context")
    def test_stream_context_graph_break(self, device):
        def fn(x, y):
            s2 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            with s1:
                z1 = torch.add(x, y)
            with s2:
                z = torch.add(x, y)
                y = z + 2 + z1
                torch._dynamo.graph_break()
                y = y + 1

            return y

        inp = (torch.ones(2, 2, device=device) + 1, torch.ones(2, 2, device=device))
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(expected, actual)
        self.assertEqual(len(fw_graphs), 2)
        self.assertExpectedInline(print_graph(fw_graphs[0]), """""")
        self.assertExpectedInline(print_graph(fw_graphs[1]), """""")

    def test_stream_input(self, device):
        def fn(x, y, s):
            z = torch.add(x, y)
            y = z + 2
            return y, s

        inp = (
            torch.ones(2, 2, device=device) + 1,
            torch.ones(2, 2, device=device),
            torch.Stream(device=device),
        )
        expected = fn(*inp)
        fn_opt = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        actual = fn_opt(*inp)
        self.assertEqual(expected, actual)

    def test_local_stream_return(self, device):
        def fn(x, y):
            s = torch.Stream(device=device)
            z = torch.add(x, y)
            y = z + 2
            return y, s

        inp = (torch.ones(2, 2, device=device) + 1, torch.ones(2, 2, device=device))
        fn_opt = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        _, s0 = fn_opt(*inp)
        _, s1 = fn_opt(*inp)
        # Streams will be different values for each invocation
        # so don't check for equality
        self.assertIsInstance(s0, torch.Stream)
        # Stream should be newly allocated on each call
        self.assertNotEqual(s0, s1)

    def test_nested_stream_enter_exit(self, device):
        def fn(x, y, s0, s1, s2):
            with s1:
                with s2:
                    z1 = torch.add(x, y)
            with s0:
                z0 = torch.add(x, y)
                with s2:
                    y = 2 + z1

            return z0, y

        inp = (
            torch.ones(2, 2, device=device) + 1,
            torch.ones(2, 2, device=device),
            torch.Stream(device=device),
            torch.Stream(device=device),
            torch.Stream(device=device),
        )
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]", arg1_1: "f32[2, 2]"):
        # Annotation: {'stream': 2}
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1)

        # Annotation: {'stream': 3}
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None

        # Annotation: {'stream': 2}
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(add, 2);  add = None
        return (add_1, add_2)
""",
        )

    def test_local_stream_enter_exit(self, device):
        def fn(x, y):
            s2 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            with s1:
                z1 = torch.add(x, y)
            with s2:
                z = torch.add(x, y)
                y = z + 2 + z1

            return y

        inp = (torch.ones(2, 2, device=device) + 1, torch.ones(2, 2, device=device))
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]", arg1_1: "f32[2, 2]"):
        # Annotation: {'stream': 2}
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1)

        # Annotation: {'stream': 1}
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None

        # Annotation: {'stream': 1}
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(add_1, 2);  add_1 = None
        add_3: "f32[2, 2]" = torch.ops.aten.add.Tensor(add_2, add);  add_2 = add = None
        return (add_3,)
""",
        )

    def test_local_stream_nested_enter_exit(self, device):
        def fn(x, y):
            s2 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            s0 = torch.Stream(device=device)
            with s1:
                with s2:
                    z1 = torch.add(x, y)
            with s0:
                z0 = torch.add(x, y)
                with s2:
                    y = 2 + z1

            return z0, y

        inp = (torch.ones(2, 2, device=device) + 1, torch.ones(2, 2, device=device))
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]", arg1_1: "f32[2, 2]"):
        # Annotation: {'stream': 1}
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1)

        # Annotation: {'stream': 3}
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None

        # Annotation: {'stream': 1}
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(add, 2);  add = None
        return (add_1, add_2)
""",
        )

    def test_new_stream_api(self, device) -> None:
        from torch._dynamo.graph_bytecode_inputs import get_external_object_by_index
        from torch._dynamo.variables.streams import new_stream

        def stream_generation_backend(gm, *args, **kwargs):  # type: ignore[no-untyped-def]
            s0_ind = new_stream()
            s1_ind = new_stream()
            self.assertNotEqual(s0_ind, s1_ind)
            self.assertNotEqual(
                get_external_object_by_index(s0_ind),
                get_external_object_by_index(s1_ind),
            )
            with gm.graph.inserting_after(next(iter(gm.graph.nodes))):
                gm.graph.call_function(
                    get_external_object_by_index, args=(1,), kwargs={}
                )
            return gm

        @torch.compile(backend=stream_generation_backend)
        def fn(x):
            return x + 1

        fn(torch.ones(2, 2, device=device))

    def test_current_stream_api(self, device) -> None:
        from torch._dynamo.graph_bytecode_inputs import get_external_object_by_index
        from torch._dynamo.variables.streams import get_current_stream

        cur_stream = torch.accelerator.current_stream(device)

        def stream_generation_backend(gm, *args, **kwargs):  # type: ignore[no-untyped-def]
            s0_ind = get_current_stream(torch.device(device))
            self.assertEqual(get_external_object_by_index(s0_ind), cur_stream)
            with gm.graph.inserting_after(next(iter(gm.graph.nodes))):
                gm.graph.call_function(
                    get_external_object_by_index, args=(s0_ind,), kwargs={}
                )
                gm.graph.call_function(
                    lambda x: self.assertEqual(
                        cur_stream, get_external_object_by_index(x)
                    ),
                    args=(s0_ind,),
                    kwargs={},
                )
            return gm

        @torch.compile(backend=stream_generation_backend)
        def fn(x):
            return x + 1

        fn(torch.ones(2, 2, device=device))

    def test_stream_with_mutation(self, device):
        def fn(x, y):
            s2 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            s0 = torch.Stream(device=device)
            with s1:
                with s2:
                    x.add_(y)
            with s0:
                z1 = torch.add(y, y)
                z0 = torch.add(z1, y)
                # z1 is produced on s0 and read below on s2; without this wait
                # that read is unordered.
                s2.wait_stream(s0)
                with s2:
                    y = 2 + z1

            return z0, y

        inp = (torch.ones(2, 2, device=device) + 1, torch.ones(2, 2, device=device))
        # Inputs are built on the ambient stream and first read inside a stream
        # context. torch.Stream.__enter__/__exit__ only swap the current stream
        # and insert no synchronization, so nothing orders that read.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        # fn mutates x in place and the compiled run below reuses the same inp,
        # so the two in-place adds must not overlap.
        torch.accelerator.synchronize()
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        torch.accelerator.synchronize()
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]", arg1_1: "f32[2, 2]"):
        # Annotation: {'stream': 1}
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1)

        # Annotation: {'stream': 3}
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg1_1, arg1_1)

        # Annotation: {'stream': 3}
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(add_1, arg1_1);  arg1_1 = None

        # No stacktrace found for following nodes
        subgraph_wait_stream = self.subgraph_wait_stream
        control_deps = torch.ops.higher_order.control_deps((add_1, add_2, add), subgraph_wait_stream, add_1, add);  add_1 = add = subgraph_wait_stream = None

        # Annotation: {'stream': 1}
        getitem_1: "f32[2, 2]" = control_deps[2]

        # Annotation: {'stream': 3}
        getitem: "f32[2, 2]" = control_deps[1];  control_deps = None

        # Annotation: {'stream': 1}
        add_3: "f32[2, 2]" = torch.ops.aten.add.Tensor(getitem, 2);  getitem = None

        # Annotation: {'stream': 1}
        copy_: "f32[2, 2]" = torch.ops.aten.copy_.default(arg0_1, getitem_1);  arg0_1 = getitem_1 = copy_ = None
        return (add_2, add_3)

    class subgraph_wait_stream(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # Annotation: {'stream': 3}
            wait_stream_default = torch.ops.streams.wait_stream.default(1, 3)
            return (wait_stream_default, dep_0, dep_1)
""",
        )

    def test_stream_backward_simple(self, device) -> None:
        def fn(x, y):
            s2 = torch.Stream(device=device)
            s0 = torch.Stream(device=device)
            with s0:
                y0 = 2 * x + y
            with s2:
                z = 2 * x + y

            return y0, z

        inp = (
            torch.ones(2, 2, requires_grad=True) + 1,
            torch.ones(2, 2, requires_grad=True),
        )
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            bw_graphs,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 2]", primals_2: "f32[2, 2]"):
        # Annotation: {'stream': 2}
        mul: "f32[2, 2]" = torch.ops.aten.mul.Tensor(primals_1, 2)
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(mul, primals_2);  mul = None

        # Annotation: {'stream': 1}
        mul_1: "f32[2, 2]" = torch.ops.aten.mul.Tensor(primals_1, 2);  primals_1 = None
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(mul_1, primals_2);  primals_2 = None
        return (add, add_1, mul_1, add_1)
""",
        )

        actual[1].sum().backward()
        self.assertExpectedInline(
            print_graph(bw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, mul_1: "f32[2, 2]", add_1: "f32[2, 2]", tangents_1: "f32[2, 2]", tangents_2: "f32[2, 2]"):
        # Annotation: {'stream': 1} Backward of forward node:
        mul_2: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_2, 2)

        # Backward of forward node:
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(tangents_2, tangents_1);  tangents_2 = None

        # Annotation: {'stream': 2} Backward of forward node:
        mul_3: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_1, 2);  tangents_1 = None

        # Annotation: {'stream': 1} Backward of forward node:
        add_3: "f32[2, 2]" = torch.ops.aten.add.Tensor(mul_2, mul_3)

        # No stacktrace found for following nodes
        subgraph_record_event_default = self.subgraph_record_event_default
        control_deps = torch.ops.higher_order.control_deps((mul_1, add_1, mul_2, add_3, add_2), subgraph_record_event_default, add_3, add_2);  mul_1 = add_1 = mul_2 = add_3 = add_2 = subgraph_record_event_default = None

        # Backward of forward node:
        getitem_1: "f32[2, 2]" = control_deps[2]

        # Annotation: {'stream': 1} Backward of forward node:
        getitem: "f32[2, 2]" = control_deps[1];  control_deps = None

        # No stacktrace found for following nodes
        sync_dealloc_default = torch.ops.streams.sync_dealloc.default(3, 2, mul_3);  mul_3 = sync_dealloc_default = None
        return (getitem, getitem_1)

    class subgraph_record_event_default(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(3, 1)
            return (record_event_default, dep_0, dep_1)
""",
        )

    def test_stream_backward_sync(self, device) -> None:
        def fn(x, y):
            s2 = torch.Stream(device=device)
            s0 = torch.Stream(device=device)
            with s0:
                y0 = 2 * x + y
            with s2:
                z = 2 * x + y

            return y0, z

        inp = (
            torch.ones(2, 2, device=device, requires_grad=True) + 1,
            torch.ones(2, 2, device=device, requires_grad=True),
        )
        torch.accelerator.synchronize()
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            bw_graphs,
        ) = extract_graph(fn, *inp)
        torch.accelerator.synchronize()
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 2]", primals_2: "f32[2, 2]"):
        # Annotation: {'stream': 2}
        mul: "f32[2, 2]" = torch.ops.aten.mul.Tensor(primals_1, 2)
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(mul, primals_2)

        # Annotation: {'stream': 1}
        mul_1: "f32[2, 2]" = torch.ops.aten.mul.Tensor(primals_1, 2);  primals_1 = None
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(mul_1, primals_2);  primals_2 = None
        return (add, add_1, mul, add, mul_1, add_1)
""",
        )

        actual[1].sum().backward()
        self.assertExpectedInline(
            print_graph(bw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, mul: "f32[2, 2]", add: "f32[2, 2]", mul_1: "f32[2, 2]", add_1: "f32[2, 2]", tangents_1: "f32[2, 2]", tangents_2: "f32[2, 2]"):
        # Annotation: {'stream': 1} Backward of forward node:
        mul_2: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_2, 2)

        # Backward of forward node:
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(tangents_2, tangents_1);  tangents_2 = None

        # Annotation: {'stream': 2} Backward of forward node:
        mul_3: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_1, 2);  tangents_1 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default = self.subgraph_record_event_default
        control_deps = torch.ops.higher_order.control_deps((mul, add, mul_3, add_2), subgraph_record_event_default, mul_3, add_2);  mul = add = mul_3 = add_2 = subgraph_record_event_default = None

        # Backward of forward node:
        getitem_1: "f32[2, 2]" = control_deps[2]

        # Annotation: {'stream': 2} Backward of forward node:
        getitem: "f32[2, 2]" = control_deps[1]

        # No stacktrace found for following nodes
        subgraph_wait_event_default = self.subgraph_wait_event_default
        control_deps_1 = torch.ops.higher_order.control_deps((control_deps, mul_1, add_1, mul_2, getitem, getitem_1), subgraph_wait_event_default, mul_2, getitem, getitem_1);  control_deps = mul_1 = add_1 = mul_2 = getitem = getitem_1 = subgraph_wait_event_default = None

        # Backward of forward node:
        getitem_4: "f32[2, 2]" = control_deps_1[3]

        # Annotation: {'stream': 2} Backward of forward node:
        getitem_3: "f32[2, 2]" = control_deps_1[2]

        # Annotation: {'stream': 1} Backward of forward node:
        getitem_2: "f32[2, 2]" = control_deps_1[1]

        # Annotation: {'stream': 1} Backward of forward node:
        add_3: "f32[2, 2]" = torch.ops.aten.add.Tensor(getitem_2, getitem_3)

        # No stacktrace found for following nodes
        subgraph_record_event_default_1 = self.subgraph_record_event_default_1
        control_deps_2 = torch.ops.higher_order.control_deps((add_3, control_deps_1, getitem_2, getitem_3, getitem_4), subgraph_record_event_default_1, add_3, getitem_3, getitem_4);  add_3 = control_deps_1 = getitem_2 = getitem_3 = getitem_4 = subgraph_record_event_default_1 = None

        # Backward of forward node:
        getitem_7: "f32[2, 2]" = control_deps_2[3]

        # Annotation: {'stream': 2} Backward of forward node:
        getitem_6: "f32[2, 2]" = control_deps_2[2]

        # Annotation: {'stream': 1} Backward of forward node:
        getitem_5: "f32[2, 2]" = control_deps_2[1];  control_deps_2 = None

        # No stacktrace found for following nodes
        sync_dealloc_default = torch.ops.streams.sync_dealloc.default(4, 2, getitem_6);  getitem_6 = sync_dealloc_default = None
        return (getitem_5, getitem_7)

    class subgraph_record_event_default(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(3, 2)
            return (record_event_default, dep_0, dep_1)

    class subgraph_wait_event_default(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]", dep_2: "f32[2, 2]"):
            # No stacktrace found for following nodes
            wait_event_default = torch.ops.streams.wait_event.default(3, 1)
            return (wait_event_default, dep_0, dep_1, dep_2)

    class subgraph_record_event_default_1(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]", dep_2: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(4, 1)
            return (record_event_default, dep_0, dep_1, dep_2)
""",
        )

    def test_event_tracing(self, device):
        def fn(x) -> None:
            e = torch.Event(device=device)
            e.record()
            x.add_(1)
            return x

        inp = (torch.ones(2, 2, device=device),)
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]"):
        #
        record_event = torch.ops.streams.record_event.default(1, 0);  record_event = None

        #
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, 1)
        copy_: "f32[2, 2]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = None
        return (copy_,)
""",
        )

    def test_run_opcheck_fork_join(self, device):
        from torch._dynamo.variables.streams import fork_stream, join_stream
        from torch.library import opcheck

        original_stream = torch.accelerator.current_stream(device)
        try:
            s0 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            store_user_object_weakrefs(s0, s1)

            sample_inputs = [
                (0, 1),
                (1, 0),
            ]
            for args in sample_inputs:
                opcheck(fork_stream, args)
                opcheck(join_stream, args)
        finally:
            torch.accelerator.set_stream(original_stream)
            reset_user_object_tracking()

    def test_run_opcheck_wait_record(self, device):
        from torch._dynamo.variables.streams import record_event, wait_event
        from torch.library import opcheck

        original_stream = torch.accelerator.current_stream(device)
        try:
            s0 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            e0 = torch.Event(device=device)
            e1 = torch.Event(device=device)
            store_user_object_weakrefs(s0, s1, e0, e1)

            sample_inputs = [
                (2, 0),
                (3, 1),
            ]
            for args in sample_inputs:
                opcheck(wait_event, args)
                opcheck(record_event, args)
        finally:
            torch.accelerator.set_stream(original_stream)
            reset_user_object_tracking()

    def test_run_opcheck_wait_record_stream(self, device):
        from torch._dynamo.variables.streams import wait_stream
        from torch.library import opcheck

        try:
            s0 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            store_user_object_weakrefs(s0, s1, s2)

            sample_inputs = [
                (0, 1),
                (2, 0),
            ]
            for args in sample_inputs:
                opcheck(wait_stream, args)
        finally:
            reset_user_object_tracking()

    def test_record_stream_problem_basic(self, device):
        # see https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html#torch.Tensor.record_stream
        # for what this tests/solves for
        # We expect there to be a sync_dealloc op added to the graph for y
        # synchronizing the first stream w/ the second stream after the second stream is finished
        def fn(x):
            e = torch.Event(device=device)
            with torch.Stream(device=device):
                y = torch.ones(2, 2, device=device)
                e.record()
                z = y * x

            with torch.Stream(device=device):
                e.wait()
                z0 = y * 2 * x

            return z0, z

        inp = (torch.ones(2, 2, device=device, requires_grad=True),)
        (
            actual,
            _,
            fw_graphs,
            bw_graphs,
        ) = extract_graph(fn, *inp)

        actual[1].sum().backward()

        self.assertExpectedInline(
            print_graph(bw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, mul: "f32[2, 2]", getitem_1: "f32[2, 2]", mul_1: "f32[2, 2]", mul_2: "f32[2, 2]", tangents_1: "f32[2, 2]", tangents_2: "f32[2, 2]"):
        # Annotation: {'stream': 3} Backward of forward node:
        mul_3: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_1, mul_1);  tangents_1 = None

        # Annotation: {'stream': 2} Backward of forward node:
        mul_4: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_2, getitem_1);  tangents_2 = getitem_1 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default = self.subgraph_record_event_default
        control_deps_2 = torch.ops.higher_order.control_deps((mul, mul_4), subgraph_record_event_default, mul_4);  mul = mul_4 = subgraph_record_event_default = None

        # Annotation: {'stream': 2} Backward of forward node:
        getitem_2: "f32[2, 2]" = control_deps_2[1]

        # No stacktrace found for following nodes
        subgraph_wait_event_default = self.subgraph_wait_event_default
        control_deps_3 = torch.ops.higher_order.control_deps((control_deps_2, mul_1, mul_2, mul_3, getitem_2), subgraph_wait_event_default, mul_3, getitem_2);  control_deps_2 = mul_1 = mul_2 = mul_3 = getitem_2 = subgraph_wait_event_default = None

        # Annotation: {'stream': 2} Backward of forward node:
        getitem_4: "f32[2, 2]" = control_deps_3[2]

        # Annotation: {'stream': 3} Backward of forward node:
        getitem_3: "f32[2, 2]" = control_deps_3[1]

        # Annotation: {'stream': 3} Backward of forward node:
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(getitem_3, getitem_4)

        # No stacktrace found for following nodes
        subgraph_record_event_default_1 = self.subgraph_record_event_default_1
        control_deps_4 = torch.ops.higher_order.control_deps((add, control_deps_3, getitem_3, getitem_4), subgraph_record_event_default_1, add, getitem_4);  add = control_deps_3 = getitem_3 = getitem_4 = subgraph_record_event_default_1 = None

        # Annotation: {'stream': 2} Backward of forward node:
        getitem_6: "f32[2, 2]" = control_deps_4[2]

        # Annotation: {'stream': 3} Backward of forward node:
        getitem_5: "f32[2, 2]" = control_deps_4[1];  control_deps_4 = None

        # No stacktrace found for following nodes
        sync_dealloc_default = torch.ops.streams.sync_dealloc.default(5, 2, getitem_6);  getitem_6 = sync_dealloc_default = None
        return (getitem_5,)

    class subgraph_record_event_default(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(4, 2)
            return (record_event_default, dep_0)

    class subgraph_wait_event_default(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            wait_event_default = torch.ops.streams.wait_event.default(4, 3)
            return (wait_event_default, dep_0, dep_1)

    class subgraph_record_event_default_1(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(5, 3)
            return (record_event_default, dep_0, dep_1)
""",
        )

    def test_record_stream_problem_interleaved(self, device):
        # see https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html#torch.Tensor.record_stream
        # for what this tests/solves for
        # This will have interleaved computation where y is
        # first allocated on the first stream used on the second stream
        # used on the first stream again then finally used on the last stream
        def fn(x):
            e = torch.Event(device=device)
            with torch.Stream(device=device):
                y = torch.ones(2, 2, device=device)
                z = y * x
                e.record()

            with torch.Stream(device=device):
                e.wait()
                z0 = y * 2 * z
                e.record()

            with torch.Stream(device=device):
                e.wait()
                z1 = y * x * z0
                e.record()

            with torch.Stream(device=device):
                e.wait()
                z2 = y * 4 * z1
                e.record()

            e.wait()
            return z, z1, z2

        inp = (torch.ones(2, 2, device=device, requires_grad=True),)
        (
            actual,
            _,
            fw_graphs,
            bw_graphs,
        ) = extract_graph(fn, *inp)

        actual[1].sum().backward()

        self.assertExpectedInline(
            strip_annotation_desc(print_graph(bw_graphs[0])),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, getitem_29: "f32[2, 2]", getitem_28: "f32[2, 2]", getitem_27: "f32[2, 2]", getitem_26: "f32[2, 2]", getitem_25: "f32[2, 2]", tangents_1: "f32[2, 2]", tangents_2: "f32[2, 2]", tangents_3: "f32[2, 2]"):
        # Annotation: {'stream': 5}
        mul_7: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_3, getitem_25);  tangents_3 = getitem_25 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default = self.subgraph_record_event_default
        control_deps_8 = torch.ops.higher_order.control_deps((mul_7,), subgraph_record_event_default, mul_7);  mul_7 = subgraph_record_event_default = None

        # Annotation: {'stream': 5}
        getitem_30: "f32[2, 2]" = control_deps_8[1]

        # No stacktrace found for following nodes
        subgraph_wait_event_default = self.subgraph_wait_event_default
        control_deps_9 = torch.ops.higher_order.control_deps((control_deps_8, getitem_30), subgraph_wait_event_default, getitem_30);  control_deps_8 = getitem_30 = subgraph_wait_event_default = None

        # Annotation: {'stream': 5}
        getitem_31: "f32[2, 2]" = control_deps_9[1]

        # Annotation: {'stream': 4}
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(tangents_2, getitem_31);  tangents_2 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default_4 = self.subgraph_record_event_default_4
        control_deps_10 = torch.ops.higher_order.control_deps((add, control_deps_9, getitem_31), subgraph_record_event_default_4, add, getitem_31);  add = control_deps_9 = getitem_31 = subgraph_record_event_default_4 = None

        # Annotation: {'stream': 5}
        getitem_33: "f32[2, 2]" = control_deps_10[2]

        # Annotation: {'stream': 4}
        getitem_32: "f32[2, 2]" = control_deps_10[1]

        # No stacktrace found for following nodes
        sync_dealloc_default = torch.ops.streams.sync_dealloc.default(10, 5, getitem_33);  sync_dealloc_default = None

        # Annotation: {'stream': 4}
        mul_8: "f32[2, 2]" = torch.ops.aten.mul.Tensor(getitem_32, getitem_26);  getitem_26 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default_1 = self.subgraph_record_event_default_1
        control_deps_11 = torch.ops.higher_order.control_deps((mul_8, control_deps_10, getitem_32, getitem_33), subgraph_record_event_default_1, mul_8, getitem_32);  mul_8 = control_deps_10 = getitem_32 = getitem_33 = subgraph_record_event_default_1 = None

        # Annotation: {'stream': 4}
        getitem_35: "f32[2, 2]" = control_deps_11[2]

        # Annotation: {'stream': 4}
        getitem_34: "f32[2, 2]" = control_deps_11[1]
        mul_9: "f32[2, 2]" = torch.ops.aten.mul.Tensor(getitem_35, getitem_28);  getitem_28 = None
        mul_10: "f32[2, 2]" = torch.ops.aten.mul.Tensor(mul_9, getitem_29)

        # No stacktrace found for following nodes
        subgraph_wait_event_default_1 = self.subgraph_wait_event_default_1
        control_deps_12 = torch.ops.higher_order.control_deps((control_deps_11, getitem_34, getitem_35), subgraph_wait_event_default_1, getitem_34);  subgraph_wait_event_default_1 = None

        # Annotation: {'stream': 4}
        getitem_36: "f32[2, 2]" = control_deps_12[1]

        # Annotation: {'stream': 3}
        mul_11: "f32[2, 2]" = torch.ops.aten.mul.Tensor(getitem_36, getitem_27);  getitem_27 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default_5 = self.subgraph_record_event_default_5
        control_deps_13 = torch.ops.higher_order.control_deps((mul_11, control_deps_12, getitem_36), subgraph_record_event_default_5, mul_11, getitem_36);  mul_11 = control_deps_12 = getitem_36 = subgraph_record_event_default_5 = None

        # Annotation: {'stream': 4}
        getitem_38: "f32[2, 2]" = control_deps_13[2]

        # Annotation: {'stream': 3}
        getitem_37: "f32[2, 2]" = control_deps_13[1]

        # No stacktrace found for following nodes
        sync_dealloc_default_1 = torch.ops.streams.sync_dealloc.default(11, 4, getitem_38);  sync_dealloc_default_1 = None
        subgraph_record_event_default_2 = self.subgraph_record_event_default_2
        control_deps_14 = torch.ops.higher_order.control_deps((control_deps_13, getitem_37, getitem_38), subgraph_record_event_default_2, getitem_37);  control_deps_13 = getitem_37 = getitem_38 = subgraph_record_event_default_2 = None

        # Annotation: {'stream': 3}
        getitem_39: "f32[2, 2]" = control_deps_14[1]

        # No stacktrace found for following nodes
        subgraph_wait_event_default_2 = self.subgraph_wait_event_default_2
        control_deps_15 = torch.ops.higher_order.control_deps((control_deps_14, getitem_39), subgraph_wait_event_default_2, getitem_39);  control_deps_14 = getitem_39 = subgraph_wait_event_default_2 = None

        # Annotation: {'stream': 3}
        getitem_40: "f32[2, 2]" = control_deps_15[1]

        # Annotation: {'stream': 2}
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(tangents_1, getitem_40);  tangents_1 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default_6 = self.subgraph_record_event_default_6
        control_deps_16 = torch.ops.higher_order.control_deps((add_1, control_deps_15, getitem_40), subgraph_record_event_default_6, add_1, getitem_40);  add_1 = control_deps_15 = getitem_40 = subgraph_record_event_default_6 = None

        # Annotation: {'stream': 3}
        getitem_42: "f32[2, 2]" = control_deps_16[2]

        # Annotation: {'stream': 2}
        getitem_41: "f32[2, 2]" = control_deps_16[1]

        # No stacktrace found for following nodes
        sync_dealloc_default_2 = torch.ops.streams.sync_dealloc.default(12, 3, getitem_42);  sync_dealloc_default_2 = None

        # Annotation: {'stream': 2}
        mul_12: "f32[2, 2]" = torch.ops.aten.mul.Tensor(getitem_41, getitem_29);  getitem_29 = None

        # No stacktrace found for following nodes
        subgraph_record_event_default_3 = self.subgraph_record_event_default_3
        control_deps_17 = torch.ops.higher_order.control_deps((mul_12, control_deps_16, getitem_41, getitem_42), subgraph_record_event_default_3, mul_12);  mul_12 = control_deps_16 = getitem_41 = getitem_42 = subgraph_record_event_default_3 = None

        # Annotation: {'stream': 2}
        getitem_43: "f32[2, 2]" = control_deps_17[1]

        # No stacktrace found for following nodes
        subgraph_wait_event_default_3 = self.subgraph_wait_event_default_3
        control_deps_18 = torch.ops.higher_order.control_deps((control_deps_17, mul_9, mul_10, control_deps_11, getitem_34, getitem_35, getitem_43), subgraph_wait_event_default_3, mul_10, getitem_43);  control_deps_17 = mul_9 = mul_10 = control_deps_11 = getitem_34 = getitem_35 = getitem_43 = subgraph_wait_event_default_3 = None

        # Annotation: {'stream': 2}
        getitem_45: "f32[2, 2]" = control_deps_18[2]

        # Annotation: {'stream': 4}
        getitem_44: "f32[2, 2]" = control_deps_18[1]

        # Annotation: {'stream': 4}
        add_2: "f32[2, 2]" = torch.ops.aten.add.Tensor(getitem_44, getitem_45)

        # No stacktrace found for following nodes
        subgraph_record_event_default_7 = self.subgraph_record_event_default_7
        control_deps_19 = torch.ops.higher_order.control_deps((add_2, control_deps_18, getitem_44, getitem_45), subgraph_record_event_default_7, add_2, getitem_45);  add_2 = control_deps_18 = getitem_44 = getitem_45 = subgraph_record_event_default_7 = None

        # Annotation: {'stream': 2}
        getitem_47: "f32[2, 2]" = control_deps_19[2]

        # Annotation: {'stream': 4}
        getitem_46: "f32[2, 2]" = control_deps_19[1];  control_deps_19 = None

        # No stacktrace found for following nodes
        sync_dealloc_default_3 = torch.ops.streams.sync_dealloc.default(13, 2, getitem_47);  getitem_47 = sync_dealloc_default_3 = None
        return (getitem_46,)

    class subgraph_record_event_default(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(6, 5)
            return (record_event_default, dep_0)

    class subgraph_wait_event_default(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]"):
            # No stacktrace found for following nodes
            wait_event_default = torch.ops.streams.wait_event.default(6, 4)
            return (wait_event_default, dep_0)

    class subgraph_record_event_default_4(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(10, 4)
            return (record_event_default, dep_0, dep_1)

    class subgraph_record_event_default_1(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(7, 4)
            return (record_event_default, dep_0, dep_1)

    class subgraph_wait_event_default_1(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]"):
            # No stacktrace found for following nodes
            wait_event_default = torch.ops.streams.wait_event.default(7, 3)
            return (wait_event_default, dep_0)

    class subgraph_record_event_default_5(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(11, 3)
            return (record_event_default, dep_0, dep_1)

    class subgraph_record_event_default_2(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(8, 3)
            return (record_event_default, dep_0)

    class subgraph_wait_event_default_2(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]"):
            # No stacktrace found for following nodes
            wait_event_default = torch.ops.streams.wait_event.default(8, 2)
            return (wait_event_default, dep_0)

    class subgraph_record_event_default_6(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(12, 2)
            return (record_event_default, dep_0, dep_1)

    class subgraph_record_event_default_3(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(9, 2)
            return (record_event_default, dep_0)

    class subgraph_wait_event_default_3(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            wait_event_default = torch.ops.streams.wait_event.default(9, 4)
            return (wait_event_default, dep_0, dep_1)

    class subgraph_record_event_default_7(torch.nn.Module):
        def forward(self, dep_0: "f32[2, 2]", dep_1: "f32[2, 2]"):
            # No stacktrace found for following nodes
            record_event_default = torch.ops.streams.record_event.default(13, 4)
            return (record_event_default, dep_0, dep_1)
""",
        )

    def test_epilogue_copy_streams_inference(self, device):
        def fn(x):
            with torch.Stream(device=device):
                with torch.no_grad():
                    x.add_(2)

            return x

        x = torch.ones(2, 2, requires_grad=True, device=device)

        inp = (x,)
        (
            actual,
            _,
            fw_graphs,
            bw_graphs,
        ) = extract_graph(fn, *inp)

        actual.sum().backward()
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]"):
        # Annotation: {'stream': 1}
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, 2)
        copy_: "f32[2, 2]" = torch.ops.aten.copy_.default(arg0_1, add);  arg0_1 = add = None
        return (copy_,)
""",
        )

    def test_epilogue_copy_streams_external(self, device):
        @torch.compile(backend="eager")
        def fn(x):
            with torch.Stream(device=device):
                x.mul_(3)
            return x.sin()

        x = torch.ones(2, 2, requires_grad=True, device=device)
        inp = (x.clone(),)
        with self.assertRaisesRegex(
            RuntimeError,
            "Mutations on inputs with user-specified streams are not yet supported",
        ):
            extract_graph(fn, *inp)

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

    def test_epilogue_copy_stream_tracking(self, device):
        """
        Test that epilogue copies for mutated inputs use the correct stream.
        This verifies that ViewAndMutationMeta.mutated_inp_stream_indices is
        properly populated and used at runtime.
        Uses a custom autograd.Function where the backward mutates a saved
        tensor on a specific stream.
        """

        class BwMutationWithStream(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.save_for_backward(x)
                ctx.s1 = torch.Stream(device=x.device)
                ctx.s2 = torch.Stream(device=x.device)
                # Do computation on stream s2
                with ctx.s2:
                    result = x * 2 + y
                return result

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                # Mutate saved tensor x on stream s1 in backward
                with ctx.s1:
                    x.mul_(2)
                # Compute gradients on stream s2
                with ctx.s2:
                    grad_x = grad_output * 2
                    grad_y = grad_output.clone()
                return grad_x, grad_y, None, None

        def fn(x, y):
            result = BwMutationWithStream.apply(x, y)
            return result

        x = torch.ones(2, 2, requires_grad=True, device=device)
        y = torch.ones(2, 2, requires_grad=True, device=device)
        (
            actual,
            _,
            fw_graphs,
            bw_graphs,
        ) = extract_graph(fn, x.clone(), y.clone())
        self.assertEqual(len(fw_graphs), 1)
        # Forward graph should show computation on stream 1 (s2)
        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 2]", primals_2: "f32[2, 2]"):
        # Annotation: {'stream': 2}
        mul: "f32[2, 2]" = torch.ops.aten.mul.Tensor(primals_1, 2)
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(mul, primals_2);  mul = primals_2 = None
        return (add, primals_1)
""",
        )
        # Run backward and check that the epilogue copy uses stream 0 (s1)
        actual.sum().backward()
        # The backward graph should show:
        # 1. Mutation happening on stream 0 (s1)
        # 2. Gradient computation on stream 1 (s2)
        # 3. Epilogue copy for the mutated tensor on stream 0 (s1)
        self.assertExpectedInline(
            print_graph(bw_graphs[0]),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[2, 2]", tangents_1: "f32[2, 2]"):
        # Annotation: {'stream': 2} Backward of forward node:
        mul_2: "f32[2, 2]" = torch.ops.aten.mul.Tensor(tangents_1, 2)

        # Annotation: {'stream': 2} Backward of forward node:
        clone: "f32[2, 2]" = torch.ops.aten.clone.default(tangents_1);  tangents_1 = None

        # Annotation: {'stream': 1} Backward of forward node:
        mul_1: "f32[2, 2]" = torch.ops.aten.mul.Tensor(primals_1, 2)

        # Annotation: {'stream': 1} No stacktrace found for following nodes
        copy_: "f32[2, 2]" = torch.ops.aten.copy_.default(primals_1, mul_1);  primals_1 = mul_1 = copy_ = None
        return (mul_2, clone)
""",
        )

    def test_inductor_lowering(self, device):
        with patch("torch._inductor.config.implicit_fallbacks", False):

            @torch.compile()  # noqa: UNSPECIFIED_BACKEND
            def fn(x):
                e = torch.Event(device=device)
                x += x + 1
                e.record()
                return x

            inp = (torch.ones(2, 2, device=device),)
            fn(*inp)

    def test_backward_sync_control_deps_e2e(self, device) -> None:
        """
        End-to-end test verifying that backward sync nodes are wrapped with control_deps.

        This test:
        1. Creates a function with multiple streams
        2. Compiles it and runs backward
        3. Verifies control_deps nodes are present in the backward graph
        """
        from torch._inductor.fx_passes.control_dependencies import control_deps

        def fn(x, y):
            s0 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            with s0:
                z0 = 2 * x + y
            with s1:
                z1 = 3 * x + y
            return z0, z1

        inp = (
            torch.ones(2, 2, device=device, requires_grad=True) + 1,
            torch.ones(2, 2, device=device, requires_grad=True),
        )

        (
            actual,
            _,
            fw_graphs,
            bw_graphs,
        ) = extract_graph(fn, *inp)

        # Run backward to trigger backward graph capture
        actual[0].sum().backward()

        # Check that backward graph has control_deps nodes
        self.assertGreaterEqual(len(bw_graphs), 1)
        bw_graph = bw_graphs[0]

        control_deps_nodes = list(
            bw_graph.graph.find_nodes(op="call_function", target=control_deps)
        )

        # Should have at least one control_deps node wrapping sync operations
        self.assertGreater(
            len(control_deps_nodes),
            0,
            "Expected control_deps nodes in backward graph for stream synchronization",
        )

    def test_nested_compile_region_backward_cross_stream_grad(self, device) -> None:
        # Both regions produce a gradient for x and they are summed on the side
        # stream, so the default-stream gradient needs a sync_dealloc.
        side = torch.Stream(device=device)

        @torch.compiler.nested_compile_region
        def region(x, w):
            return torch.nn.functional.silu(x @ w) + x * 0.25

        def fn(x, w1, w2):
            a = region(x, w1)
            e0 = torch.Event(device=device)
            e0.record()
            with side:
                side.wait_event(e0)
                b = region(x, w2)
                e1 = torch.Event(device=device)
                e1.record()
            torch.accelerator.current_stream(device).wait_event(e1)
            return a + b

        inps = [
            torch.randn(8, 16, device=device, requires_grad=True),
            torch.randn(16, 16, device=device, requires_grad=True),
            torch.randn(16, 16, device=device, requires_grad=True),
        ]
        ref_inps = [inp.detach().clone().requires_grad_() for inp in inps]
        fn(*ref_inps).sum().backward()
        actual, _, _, bw_graphs = extract_graph(fn, *inps)
        actual.sum().backward()
        torch.accelerator.synchronize()
        self.assertEqual([inp.grad for inp in inps], [inp.grad for inp in ref_inps])

        (bw_gm,) = bw_graphs
        record_op = torch.ops.streams.record_event.default
        record_event_streams = {
            node.args[0]: node.args[1]
            for gm in bw_gm.modules()
            if isinstance(gm, torch.fx.GraphModule)
            for node in gm.graph.find_nodes(op="call_function", target=record_op)
        }
        dealloc_op = torch.ops.streams.sync_dealloc.default
        (sync_dealloc,) = bw_gm.graph.find_nodes(op="call_function", target=dealloc_op)
        event, stream, _ = sync_dealloc.args
        # The allocating (default) stream must wait for the side stream that
        # recorded the event after the last use.
        current = torch.accelerator.current_stream(device)
        recording_stream = record_event_streams[event]
        self.assertEqual(get_external_object_by_index(stream), current)
        self.assertEqual(get_external_object_by_index(recording_stream), side)

    def test_sync_dealloc_waits_on_allocating_stream(self, device) -> None:
        # The default stream's timeline is only built after the a -> b dealloc
        # inserted its unannotated sync_dealloc, which the walk for c can stop
        # on. c's wait must still be on c's (default) stream.
        import itertools

        from torch._functorch._aot_autograd import streams

        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        inp.meta["val"] = torch.ones(4, device=device)
        big = graph.placeholder("big")
        big.meta["val"] = torch.ones(1024, 1024, device=device)

        def bwd_node(target, args, stream, shape):
            node = graph.call_function(target, args)
            node.meta["partitioner_tag"] = "is_backward"
            node.meta["val"] = torch.empty(shape, device=device)
            if stream is not None:
                streams.set_stream(node, stream)
            return node

        a = bwd_node(torch.ops.aten.mul.Tensor, (big, 2), 1, (1024, 1024))
        c = bwd_node(torch.ops.aten.mul.Tensor, (inp, 2), None, (4,))
        b = bwd_node(torch.ops.aten.add.Tensor, (a, 1), 2, (1024, 1024))
        d = bwd_node(torch.ops.aten.mm.default, (big, big), 1, (1024, 1024))
        e = bwd_node(torch.ops.aten.add.Tensor, (d, c), 1, (1024, 1024))
        graph.output((b, e))
        gm = torch.fx.GraphModule({}, graph)

        events = itertools.count(100)
        with (
            patch.object(streams, "new_event", side_effect=lambda: next(events)),
            patch.object(streams, "get_current_stream", return_value=0),
        ):
            streams.sync_deallocations(gm)

        dealloc_op = torch.ops.streams.sync_dealloc.default
        waits = {
            node.args[2]: node.args[1]
            for node in graph.find_nodes(op="call_function", target=dealloc_op)
        }
        self.assertEqual(waits, {a: 1, c: 0})

    def test_record_stream(self, device):
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def fn(x):
            s = torch.Stream(device=device)
            x.record_stream(s)
            return x

        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        compiled(torch.randn(4, device=device))

        self.assertEqual(len(backend.graphs), 1)
        found = any(
            node.target is torch.ops.streams.record_stream
            for node in backend.graphs[0].graph.nodes
        )
        self.assertTrue(found, "record_stream op not found in graph")

    def test_event_record_after_input_mutation_errors(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            return e

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    def test_event_record_after_input_mutation_stack_traces(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            return e

        try:
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )
            self.fail("Expected RuntimeError")
        except RuntimeError as e:
            msg = str(e)
            self.assertIn("Input mutation occurred here:", msg)
            self.assertIn("x.add_(1)", msg)
            self.assertIn("Event record occurred here:", msg)
            self.assertIn("e.record()", msg)

    def test_event_record_after_input_mutation_record_event(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                e = s.record_event()
            return e

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    @parametrize("record_via", ("explicit_event", "no_arg"))
    def test_event_record_after_input_mutation_escapes_via_stream_record_event(
        self, device, record_via
    ):
        # A second event recorded on the waiting stream is ordered after the
        # record point as well, so returning it observes the stale input even
        # though neither the original event nor the waiting stream ever leaves
        # the region.  Parametrized over stream.record_event(event) and the
        # no-argument form that creates the event itself, which are separate
        # implementations.
        # Accelerator-only: the no-argument form calls the real record_event()
        # while tracing, which CPU rejects before the check is ever reached.
        def fn(x):
            s = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            if record_via == "no_arg":
                return s2.record_event()
            e2 = torch.Event(device=device)
            s2.record_event(e2)
            return e2

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    def test_event_record_after_input_mutation_through_view(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            v = x.view(-1)
            with s:
                v.add_(1)
                e.record()
            return e

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device)
            )

    def test_event_record_after_input_mutation_input_event(self, device):
        def fn(x, e):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                e.record()
            return x

        with self.assertRaisesRegex(RuntimeError, "An event was recorded on a stream"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(2, 2, device=device),
                torch.Event(device=device),
            )

    @parametrize("via_stream_record_event", (False, True))
    def test_event_record_after_input_mutation_non_escaping_no_error(
        self, device, via_stream_record_event
    ):
        # The record-after-mutation hazard needs an observer outside the
        # compiled region; an event created during tracing that never
        # escapes (not returned, not stored) cannot have one, so this
        # must compile.  Parametrized over how the event is obtained --
        # torch.Event(...).record() vs. stream.record_event() -- since those
        # are separate implementations that share only the record-time check.
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def fn(x):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                if via_stream_record_event:
                    e = s.record_event()
                else:
                    e = torch.Event(device=device)
                    e.record()
                e.wait()
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        nodes = list(backend.graphs[0].graph.nodes)
        self.assertTrue(
            any(node.target is torch.ops.streams.record_event for node in nodes),
            "record_event op not found in graph",
        )
        self.assertTrue(
            any(node.target is torch.ops.streams.wait_event for node in nodes),
            "wait_event op not found in graph",
        )

    def test_event_record_after_input_mutation_non_escaping_cross_stream_wait(
        self, device
    ):
        # An in-graph wait is safe because downstream ops read the
        # functionalized buffer rather than x's real storage, so the pending
        # epilogue copy cannot make them stale.  That is only genuinely
        # exercised when the wait is issued from a stream other than the
        # recording one, hence passing s2 explicitly -- a no-argument wait()
        # would resolve to whatever stream happens to be current instead.
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def fn(x):
            s = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            e.wait(s2)
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        nodes = list(backend.graphs[0].graph.nodes)
        record_node = next(
            n for n in nodes if n.target is torch.ops.streams.record_event
        )
        wait_node = next(n for n in nodes if n.target is torch.ops.streams.wait_event)
        # args are (event_index, stream_index); same event, different
        # streams -- this is what makes the wait a genuine cross-stream
        # wait rather than the ambient-stream wait _get_stream_arg would
        # resolve a no-arg wait() to.
        self.assertEqual(record_node.args[0], wait_node.args[0])
        self.assertNotEqual(record_node.args[1], wait_node.args[1])

    @parametrize("propagate_via", ("wait_event", "wait_stream", "record_event"))
    def test_event_record_after_input_mutation_non_escaping_propagated(
        self, device, propagate_via
    ):
        # Each variant adds another object ordered after the record point: a
        # stream waiting on the event, a stream waiting on that stream, an
        # event recorded on it.  None of them leaves the region, so nothing
        # outside can observe the stale input and all three must compile.
        # This is the guard against the propagation over-firing.
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def fn(x):
            s = torch.Stream(device=device)
            s2 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            s2.wait_event(e)
            if propagate_via == "wait_stream":
                torch.Stream(device=device).wait_stream(s2)
            elif propagate_via == "record_event":
                s2.record_event(torch.Event(device=device))
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        # Compiling at all is the real assertion; comparing the full sequence
        # is what keeps the three variants distinguishable, since they share
        # the same record/wait prefix.
        stream_ops = [
            node.target
            for node in backend.graphs[0].graph.nodes
            if node.target
            in (
                torch.ops.streams.record_event,
                torch.ops.streams.wait_event,
                torch.ops.streams.wait_stream,
            )
        ]
        expected_ops = [torch.ops.streams.record_event, torch.ops.streams.wait_event]
        if propagate_via == "wait_stream":
            expected_ops.append(torch.ops.streams.wait_stream)
        elif propagate_via == "record_event":
            expected_ops.append(torch.ops.streams.record_event)
        self.assertEqual(stream_ops, expected_ops)

    def test_event_record_after_input_mutation_non_escaping_generator_finally(
        self, device
    ):
        # The event is created and recorded inside a generator's finally
        # block and never escapes -- close_local_generators traces the
        # finally bytecode after the first escape scan, so this exercises
        # the second scan at the end of compile_subgraph.
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def gen(s):
            try:
                yield
            finally:
                e = torch.Event(device=device)
                e.record(s)

        def fn(x):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                g = gen(s)
                next(g)
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        nodes = list(backend.graphs[0].graph.nodes)
        self.assertTrue(
            any(node.target is torch.ops.streams.record_event for node in nodes),
            "record_event op not found in graph",
        )

    @parametrize("container", ("set", "dict"))
    def test_event_record_after_input_mutation_non_escaping_removed_from_container(
        self, device, container
    ):
        # The event goes into a container and is taken back out again. Only the
        # current contents get reconstructed, so nothing outside can reach it;
        # the container's construction-time snapshot must not count as an
        # escape.
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                x.add_(1)
                e.record()
            if container == "set":
                holder = {e}
                holder.remove(e)
            else:
                holder = {"a": e}
                holder.pop("a")
            return holder

        # Separate inputs because fn mutates its argument.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        out = torch.compile(fn, backend="eager", fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(len(out), 0)
        self.assertEqual(out, expected)
        self.assertEqual(x_eager, x_compiled)

    def test_event_record_after_input_mutation_non_escaping_generator_local_holder(
        self, device
    ):
        # The finally block records an event on a stream, then stores it on an
        # object it also creates and drops. That object outlives pruning only
        # so the generator can be closed, so it must not be treated as a
        # surviving escape root.
        class Holder:
            pass

        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def gen(s):
            try:
                yield
            finally:
                e = torch.Event(device=device)
                e.record(s)
                h = Holder()
                h.evt = e

        def fn(x):
            s = torch.Stream(device=device)
            with s:
                x.add_(1)
                g = gen(s)
                next(g)
            return x

        # fn returns the mutated input, so comparing results checks the
        # mutation; separate inputs because fn mutates in place.
        x_eager = torch.ones(2, 2, device=device)
        x_compiled = torch.ones(2, 2, device=device)
        # The inputs are filled on the current stream and mutated on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(x_eager)
        actual = torch.compile(fn, backend=backend, fullgraph=True)(x_compiled)
        # Nothing makes the current stream wait for s before the comparison.
        torch.accelerator.synchronize()
        self.assertEqual(expected, actual)

        self.assertEqual(len(backend.graphs), 1)
        nodes = list(backend.graphs[0].graph.nodes)
        self.assertTrue(
            any(node.target is torch.ops.streams.record_event for node in nodes),
            "record_event op not found in graph",
        )

    def test_event_record_before_input_mutation_no_error(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                e.record()
                x.add_(1)
            return e

        torch.compile(fn, backend="eager", fullgraph=True)(
            torch.ones(2, 2, device=device)
        )

    def test_event_record_on_different_stream_no_error(self, device):
        def fn(x):
            s0 = torch.Stream(device=device)
            s1 = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s0:
                x.add_(1)
            with s1:
                e.record()
            return e

        torch.compile(fn, backend="eager", fullgraph=True)(
            torch.ones(2, 2, device=device)
        )

    @unittest.skipIf(
        IS_LINUX or IS_MACOS or TEST_WITH_ROCM or IS_WINDOWS,
        "https://github.com/pytorch/pytorch/issues/178155",
    )
    @unittest.skip("https://github.com/pytorch/pytorch/issues/177771")
    def test_backend_event_record_on_stream(self, device):
        """Backend Event should be accepted by torch.Stream.record_event (C++ type check)."""
        device_mod = getattr(torch, torch.device(device).type, None)
        if device_mod is None or not hasattr(device_mod, "Event"):
            self.skipTest(f"No backend-specific Event for {device}")
        s = torch.Stream(device=device)
        e = device_mod.Event()
        s.record_event(e)

    @parametrize("api", ["positional", "kwarg", "accelerator"])
    def test_synchronize_explicit_none_matches_no_arg(self, device, api):
        # Eager treats device=None as the current device, so it must trace to the
        # same graph as the no-arg call instead of crashing in torch.device(None).
        device_mod = getattr(torch, torch.device(device).type)
        if api == "positional":
            sync_default = device_mod.synchronize
            sync_none = lambda: device_mod.synchronize(None)  # noqa: E731
        elif api == "kwarg":
            sync_default = device_mod.synchronize
            sync_none = lambda: device_mod.synchronize(device=None)  # noqa: E731
        else:
            sync_default = torch.accelerator.synchronize
            sync_none = lambda: torch.accelerator.synchronize(None)  # noqa: E731

        x = torch.ones(2, 2, device=device)
        expected = compile_and_get_synchronize_device_args(sync_default, x)
        self.assertEqual(len(expected), 1)
        self.assertEqual(
            compile_and_get_synchronize_device_args(sync_none, x), expected
        )

    def test_event_synchronize_tracing(self, device):
        def fn(x):
            e = torch.Event(device=device)
            e.record()
            x = x + 1
            e.synchronize()
            return x

        inp = (torch.ones(2, 2, device=device),)
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        self.assertExpectedInline(
            print_graph(fw_graphs[0]),
            """\
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 2]"):
        #
        record_event = torch.ops.streams.record_event.default(1, 0)

        #
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(arg0_1, 1);  arg0_1 = None

        # No stacktrace found for following nodes
        subgraph_synchronize_event = self.subgraph_synchronize_event
        control_deps = torch.ops.higher_order.control_deps((record_event, add), subgraph_synchronize_event);  record_event = subgraph_synchronize_event = control_deps = None
        return (add,)

    class subgraph_synchronize_event(torch.nn.Module):
        def forward(self):
            #
            synchronize_event_default = torch.ops.streams.synchronize_event.default(1)
            return synchronize_event_default
""",
        )

    def test_event_synchronize_inductor_lowering(self, device):
        with patch("torch._inductor.config.implicit_fallbacks", False):

            @torch.compile()  # noqa: UNSPECIFIED_BACKEND
            def fn(x):
                e = torch.Event(device=device)
                x = x + 1
                e.record()
                e.synchronize()
                return x

            inp = (torch.ones(2, 2, device=device),)
            fn(*inp)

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

    def test_event_synchronize_control_deps_e2e(self, device):
        """E2E: compute → record → synchronize → use result through torch.compile."""

        def f(x):
            e = torch.Event(device=device)
            y = x + 1
            e.record()
            e.synchronize()
            z = y * 2
            return z

        inp = torch.ones(2, 2, device=device)
        eager_result = f(inp)
        compiled_result = torch.compile(f)(inp)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(eager_result, compiled_result)

    def test_event_synchronize_e2e(self, device):
        def f(a_list):
            a_cpu_list = []
            a_to_cpu_event_list = []
            for a in a_list:
                a_cpu = a.to(device="cpu", non_blocking=True)
                e = torch.Event(device=device)
                e.record()
                a_cpu_list.append(a_cpu)
                a_to_cpu_event_list.append(e)

            for e in a_to_cpu_event_list:
                e.synchronize()

            return torch.cat(a_cpu_list)

        f_compiled = torch.compile(f)  # noqa: UNSPECIFIED_BACKEND
        inputs = [
            torch.rand(100, dtype=torch.float16, device=device) for _ in range(10)
        ]
        eager_result = f(inputs)
        compiled_result = f_compiled(inputs)
        self.assertEqual(eager_result, compiled_result)

    def test_event_record_wait_on_default_stream(self, device):
        device_mod = getattr(torch, torch.device(device).type, None)
        if device_mod is None or not hasattr(device_mod, "Event"):
            self.skipTest(f"No backend-specific Event for {device}")
        e = device_mod.Event()

        def f(x):
            y = x + 1
            e.record()
            e.wait()
            return y + 1

        f_compiled = torch.compile(f)  # noqa: UNSPECIFIED_BACKEND
        x = torch.randn(10, device=device)
        eager_result = f(x)
        compiled_result = f_compiled(x)
        self.assertEqual(eager_result, compiled_result)

    def test_record_stream_inductor_output_code(self, device) -> None:
        """Verify record_stream is ordered between the producing kernel and the
        consuming kernel in inductor-generated wrapper code."""
        from torch._inductor.utils import run_and_get_code
        from torch.testing import FileCheck

        def fn(x):
            s = torch.Stream(device=device)
            y = x + 1
            y.record_stream(s)
            z = y * 2
            return z

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        x = torch.randn(1024, device=device)
        result, (code,) = run_and_get_code(compiled, x)
        self.assertEqual(result, (x + 1) * 2)

        # record_stream must appear after the kernel that produces the tensor
        # and before the return.
        FileCheck().check(".run(").check(
            "torch.ops.streams.record_stream.default("
        ).check("return").run(code)

    def test_del_multi_stream_sync_dealloc(self, device):
        def fn(x, y):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            z0 = x + 1
            with s:
                z = torch.add(x, y)
                e.record()
            e.wait()
            del x
            return z0, z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        # The inputs are filled on the current stream and first read on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        graph_str = print_graph(fw_graphs[0])
        self.assertIn("sync_dealloc", graph_str)
        self.assertIn("record_event", graph_str)

    def test_del_same_stream_no_sync_dealloc(self, device):
        def fn(x, y):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                z = torch.add(x, y)
                del x
                e.record()
            e.wait()
            return z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        # The inputs are filled on the current stream and first read on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        graph_str = print_graph(fw_graphs[0])
        self.assertNotIn("sync_dealloc", graph_str)

    def test_del_single_stream_no_sync_dealloc(self, device):
        def fn(x, y):
            z = torch.add(x, y)
            del x
            return z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        graph_str = print_graph(fw_graphs[0])
        self.assertNotIn("sync_dealloc", graph_str)

    def test_del_attr_multi_stream_sync_dealloc(self, device):
        class Holder:
            pass

        def fn(x, y):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            h = Holder()
            h.tensor = x
            z0 = x + 1
            with s:
                z = torch.add(h.tensor, y)
                e.record()
            e.wait()
            del h.tensor
            return z0, z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        # The inputs are filled on the current stream and first read on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        graph_str = print_graph(fw_graphs[0])
        self.assertIn("sync_dealloc", graph_str)
        self.assertIn("record_event", graph_str)

    @parametrize("preexisting", (True, False))
    def test_del_global_multi_stream_sync_dealloc(self, device, preexisting):
        def fn(x, y):
            global _stream_del_global_sync_dealloc
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            _stream_del_global_sync_dealloc = x
            if preexisting:
                z0 = _stream_del_global_sync_dealloc + 1
            else:
                z0 = x + 1
            with s:
                z = torch.add(x, y)
                e.record()
            e.wait()
            del _stream_del_global_sync_dealloc
            return z0, z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        torch.accelerator.synchronize()
        expected = fn(*inp)
        _name = "_stream_del_global_sync_dealloc"
        with patch.dict(globals(), {_name: inp[0]} if preexisting else {}):
            self.assertEqual(_name in globals(), preexisting)
            (
                actual,
                _,
                fw_graphs,
                _,
            ) = extract_graph(fn, *inp)
            self.assertEqual(len(fw_graphs), 1)
            self.assertEqual(expected, actual)
            graph_str = print_graph(fw_graphs[0])
            self.assertIn("sync_dealloc", graph_str)
            self.assertIn("record_event", graph_str)
            self.assertNotIn(_name, globals())

    # The deleted pre-existing tensor's dealloc is not synced: tracking its
    # identity would need a guard on the tensor, which globals do not carry.
    @unittest.expectedFailure
    def test_del_global_preexisting_tensor_sync_dealloc(self, device):
        def fn(x, y):
            global _stream_del_global_preexisting
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            z0 = _stream_del_global_preexisting + 1
            with s:
                z = torch.add(_stream_del_global_preexisting, y)
                e.record()
            e.wait()
            del _stream_del_global_preexisting
            return z0, z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        # The inputs are filled on the current stream and first read on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        with patch.dict(globals(), {"_stream_del_global_preexisting": inp[0]}):
            expected = fn(*inp)
            self.assertNotIn("_stream_del_global_preexisting", globals())
            globals()["_stream_del_global_preexisting"] = inp[0]

            (
                actual,
                _,
                fw_graphs,
                _,
            ) = extract_graph(fn, *inp)
            self.assertEqual(len(fw_graphs), 1)
            self.assertEqual(expected, actual)
            graph_str = print_graph(fw_graphs[0])
            self.assertIn("sync_dealloc", graph_str)
            self.assertNotIn("_stream_del_global_preexisting", globals())

    def test_del_global_same_stream_no_sync_dealloc(self, device):
        def fn(x, y):
            global _stream_del_global
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            with s:
                _stream_del_global = x
                z = torch.add(_stream_del_global, y)
                del _stream_del_global
                e.record()
            e.wait()
            return z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        # The inputs are filled on the current stream and first read on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        with patch.dict(globals(), {"_stream_del_global": inp[0]}):
            (
                actual,
                _,
                fw_graphs,
                _,
            ) = extract_graph(fn, *inp)
            self.assertEqual(len(fw_graphs), 1)
            self.assertEqual(expected, actual)
            graph_str = print_graph(fw_graphs[0])
            self.assertNotIn("sync_dealloc", graph_str)

    def test_del_global_crossfile_multi_stream_sync_dealloc(self, device):
        try:
            from . import mock_store_global_crossfile_inline as mod
        except ImportError:
            import mock_store_global_crossfile_inline as mod

        def fn(x, y):
            return mod.store_then_delete_multi_stream_tensor_fn(x, y, device)

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        # The inputs are filled on the current stream and first read on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        with patch.dict(
            mod.__dict__, {"store_then_delete_multi_stream_tensor_value": inp[0]}
        ):
            (
                actual,
                _,
                fw_graphs,
                _,
            ) = extract_graph(fn, *inp)
            self.assertEqual(len(fw_graphs), 1)
            self.assertEqual(expected, actual)
            graph_str = print_graph(fw_graphs[0])
            self.assertIn("sync_dealloc", graph_str)
            self.assertIn("record_event", graph_str)

    def test_del_subscr_multi_stream_sync_dealloc(self, device):
        def fn(x, y):
            s = torch.Stream(device=device)
            e = torch.Event(device=device)
            d = {"t": x}
            z0 = x + 1
            with s:
                z = torch.add(d["t"], y)
                e.record()
            e.wait()
            del d["t"]
            return z0, z

        inp = (torch.ones(2, 2, device=device), torch.ones(2, 2, device=device))
        # The inputs are filled on the current stream and first read on s,
        # which does not wait for it.
        torch.accelerator.synchronize()
        expected = fn(*inp)
        (
            actual,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)
        self.assertEqual(len(fw_graphs), 1)
        self.assertEqual(expected, actual)
        graph_str = print_graph(fw_graphs[0])
        self.assertIn("sync_dealloc", graph_str)
        self.assertIn("record_event", graph_str)

    def test_current_stream_with_entered_stream(self, device):
        """Verify that torch.accelerator.current_stream().stream_id returns the
        correct value when inside a stream context for a user-created stream."""

        def fn(x, s):
            with s:
                return torch.accelerator.current_stream(device).stream_id

        s = torch.Stream(device=device)
        x = torch.zeros(1, device=device)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, s), fn(x, s))

    def test_nested_compile_in_backend_preserves_user_objects(self, device):
        """A compile run from inside another compile's backend must not clobber
        the outer compile's external object registry before the outer pre-graph
        bytecode is generated, and the inner call's runtime object table must
        not leak into AOTAutograd tracing of the outer graph."""
        from functorch.compile import nop
        from torch._dynamo.backends.common import aot_autograd

        inner = torch.compile(
            lambda t: t * torch.accelerator.current_stream(device).stream_id,
            backend="eager",
        )
        aot_eager = aot_autograd(fw_compiler=nop)

        def backend(gm, example_inputs):
            inner(torch.ones(2, device=device))
            return aot_eager(gm, example_inputs)

        def fn(x, s):
            with torch.accelerator.current_stream(device):
                cur_id = torch.accelerator.current_stream(device).stream_id
                y = x + 1
            with s:
                return y * 2, cur_id

        x = torch.ones(2, device=device)
        s = torch.Stream(device=device)
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        self.assertEqual(compiled(x, s), fn(x, s))
        with torch.Stream(device=device) as other:
            self.assertEqual(compiled(x, s), fn(x, s))
            self.assertEqual(compiled(x, s)[1], other.stream_id)

    def test_recorded_events_append_runtime_objects(self, device):
        events = []

        def fn(x):
            start_event = torch.Event(device=device, enable_timing=True)
            end_event = torch.Event(device=device, enable_timing=True)

            start_event.record()
            out = torch.matmul(x, x)
            end_event.record()

            events.append(start_event)
            events.append(end_event)
            return out

        x = torch.randn(16, 16, device=device)
        expected = fn(x)
        torch.accelerator.synchronize()
        try:
            events[0].elapsed_time(events[1])
        except RuntimeError as e:
            if "doesn't support elapsedTime" not in str(e):
                raise
            self.skipTest(f"{device} does not support Event timing")
        events.clear()

        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        torch.accelerator.synchronize()

        self.assertEqual(expected, actual)
        self.assertEqual(len(events), 2)
        self.assertIsInstance(events[0], torch.Event)
        self.assertIsInstance(events[1], torch.Event)
        self.assertGreaterEqual(events[0].elapsed_time(events[1]), 0.0)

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
    TestStreams, globals(), allow_xpu=True, except_for=("cpu",)
)


@requires_cuda
class TestStreamsCUDASpecific(torch._dynamo.test_case.TestCase):
    def test_synchronize_indexless_device_resolves_current_device(self) -> None:
        # Single-GPU counterpart to the 2-GPU test in test_compile_on_one_rank.py,
        # since the dynamo shards are single-GPU. Patching current_device_index
        # drives both the trace-time resolution and the guard that checks it, so a
        # second current device must produce a second graph carrying the new index.
        def f():
            torch.cuda.synchronize(torch.device("cuda"))
            return 1

        def emitted():
            return [
                n.args
                for g in backend.graphs
                for n in g.graph.nodes
                if "synchronize_device" in str(n.target)
            ]

        torch._dynamo.reset()
        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        compiled = torch.compile(f, backend=backend, fullgraph=True)
        # Devices 3 and 5 needn't exist, so keep Dynamo's current-stream setup and the
        # synchronize itself off the hardware.
        stream = torch.accelerator.current_stream()
        synced = []
        for index in (3, 5):
            with (
                patch.object(
                    torch.accelerator, "current_device_index", return_value=index
                ),
                patch.object(torch.accelerator, "current_stream", return_value=stream),
                patch.object(
                    torch.accelerator, "synchronize", side_effect=synced.append
                ),
            ):
                compiled()

        self.assertEqual(emitted(), [("cuda", 3), ("cuda", 5)])
        self.assertEqual(synced, [torch.device("cuda", 3), torch.device("cuda", 5)])

    @torch.compiler.config.patch(compile_on_one_rank=True)
    def test_synchronize_preserves_indexless_device_under_coor(self) -> None:
        def f(x):
            torch.cuda.synchronize(torch.device("cuda"))
            return x + 1

        torch._dynamo.reset()
        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        compiled = torch.compile(f, backend=backend, fullgraph=True)
        x = torch.zeros(1, device="cuda:0")
        # Cycling the current device must not recompile: a guard pinning the index
        # is what would stop one artifact from serving every rank. Asserting only
        # one graph under a single current device cannot tell "no guard" from
        # "guard satisfied", so vary the device and pin the unresolved index too.
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index):
                # CooR requires an input to be on the current accelerator, so build
                # one per iteration instead of reusing a cuda:0 tensor throughout.
                compiled(torch.zeros(1, device="cuda"))

        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(
            [
                node.args
                for node in backend.graphs[0].graph.nodes
                if "synchronize_device" in str(node.target)
            ],
            [("cuda", None)],
        )

        with torch.cuda.device(0):
            with patch.object(torch.accelerator, "synchronize") as synchronize:
                compiled(x)
        self.assertEqual(synchronize.call_args.args, (torch.device("cuda"),))

    def test_wait_stream_anchors_following_record(self) -> None:
        """A record_event on the WAITING stream after a wait_stream must chain to
        the wait_stream (which runs on that stream), not float above it as a bare
        node. Regression: wait_stream's control_deps was keyed under the waited-on
        stream, so a later record on the waiting stream never found it.
        """

        def fn(x) -> torch.Tensor:
            default = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            ready = torch.cuda.Event()
            e = torch.cuda.Event()
            a = x @ x
            ready.record(default)
            with torch.cuda.stream(side):
                side.wait_stream(default)
                e.record()  # bare on the waiting stream without the fix
            e.wait()
            return a

        inp = (torch.ones(4, 4, device="cuda"),)
        (
            _,
            _,
            fw_graphs,
            _,
        ) = extract_graph(fn, *inp)

        graph = fw_graphs[0].graph

        from torch._inductor.fx_passes.control_dependencies import control_deps

        # The record must be wrapped, not left as a bare (floatable) node in the
        # main graph -- wrapped record_events live inside control_deps subgraphs.
        bare_records = graph.find_nodes(
            op="call_function", target=torch.ops.streams.record_event.default
        )
        self.assertEqual(
            list(bare_records), [], "record_event on the waiting stream floated bare"
        )

        # The wait must depend on the waited-on stream's retained record dependency,
        # and the following record must depend on the wait on its own stream.
        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        record_ctrl = [n for n in ctrl_nodes if "record_event" in n.args[1].name]
        wait_ctrl = [n for n in ctrl_nodes if "wait_stream" in n.args[1].name]
        self.assertEqual(len(record_ctrl), 2)
        self.assertEqual(len(wait_ctrl), 1)
        self.assertIn(record_ctrl[0], wait_ctrl[0].args[0])
        self.assertIn(wait_ctrl[0], record_ctrl[1].args[0])

        graph.lint()

    def test_cross_stream_event_rerecord_without_work(self) -> None:
        def fn(x) -> torch.Tensor:
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            s3 = torch.cuda.Stream()
            e = torch.cuda.Event()
            with torch.cuda.stream(s1):
                y = x + 1
                e.record()
            with torch.cuda.stream(s2):
                e.record()
            with torch.cuda.stream(s3):
                e.wait()
                z = x + 2
            return y + z

        inp = (torch.ones(2, 2, device="cuda"),)
        _, _, fw_graphs, _ = extract_graph(fn, *inp)
        graph = fw_graphs[0].graph

        from torch._inductor.fx_passes.control_dependencies import control_deps

        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        record_ctrl = [n for n in ctrl_nodes if "record_event" in n.args[1].name]
        wait_ctrl = [n for n in ctrl_nodes if "wait_event" in n.args[1].name]
        self.assertEqual(len(record_ctrl), 2)
        self.assertEqual(len(wait_ctrl), 1)
        self.assertIn(record_ctrl[0], record_ctrl[1].args[0])
        self.assertIn(record_ctrl[1], wait_ctrl[0].args[0])
        self.assertNotIn(record_ctrl[0], wait_ctrl[0].args[0])

        graph.lint()

    def test_wait_stream_preserves_waited_on_work(self) -> None:
        def fn(x) -> torch.Tensor:
            default = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            a = x @ x
            side.wait_stream(default)
            torch.cuda.Event().record(default)
            return a

        inp = (torch.ones(4, 4, device="cuda"),)
        _, _, fw_graphs, _ = extract_graph(fn, *inp)
        graph = fw_graphs[0].graph

        from torch._inductor.fx_passes.control_dependencies import control_deps

        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        record_ctrl = [n for n in ctrl_nodes if "record_event" in n.args[1].name]
        self.assertEqual(len(record_ctrl), 1)
        self.assertTrue(record_ctrl[0].args[0])

        graph.lint()

    def test_leading_synchronize_stream_orders_following_work(self) -> None:
        def fn(x) -> torch.Tensor:
            torch.cuda.current_stream().synchronize()
            return x + 1

        inp = (torch.ones(4, 4, device="cuda"),)
        _, _, fw_graphs, _ = extract_graph(fn, *inp)
        graph = fw_graphs[0].graph

        from torch._inductor.fx_passes.control_dependencies import control_deps

        ctrl_nodes = list(graph.find_nodes(op="call_function", target=control_deps))
        sync_ctrl = [n for n in ctrl_nodes if "synchronize_stream" in n.args[1].name]
        self.assertEqual(len(sync_ctrl), 1)
        adds = list(
            graph.find_nodes(op="call_function", target=torch.ops.aten.add.Tensor)
        )
        self.assertEqual(len(adds), 1)
        self.assertIs(adds[0].args[0].args[0], sync_ctrl[0])

        graph.lint()

    def test_captured_external_wait_event_orders_following_work(self) -> None:
        event = torch.cuda.Event()
        stream = torch.cuda.Stream()
        event.record()

        def fn(x: torch.Tensor) -> torch.Tensor:
            with torch.cuda.stream(stream):
                event.wait()
                return x + 1

        _, _, fw_graphs, _ = extract_graph(fn, torch.ones(2, device="cuda"))
        graph = fw_graphs[0].graph

        from torch._inductor.fx_passes.control_dependencies import control_deps

        ctrl_nodes = graph.find_nodes(op="call_function", target=control_deps)
        wait_ctrl = [n for n in ctrl_nodes if "wait_event" in n.args[1].name]
        self.assertEqual(len(wait_ctrl), 1)
        add = graph.find_nodes(op="call_function", target=torch.ops.aten.add.Tensor)[0]
        self.assertIs(add.args[0].args[0], wait_ctrl[0])
        graph.lint()

    def test_dynamo_registry_no_dangling_weakref(self):
        """Natural repro of the original UAF pattern.

        `torch.compile(fn, backend="eager")` with `fn` referencing
        `torch.cuda.current_stream()` causes dynamo to register a
        weakref to the captured stream in
        `index_to_external_object_weakref` (via
        `store_user_object_weakrefs`, which does NOT pin via
        `keep_alive`).  As soon as `fn` returns, the captured wrapper
        has no strong references and is freed via tp_dealloc.

        At that point the patched tp_dealloc must call
        `PyObject_ClearWeakRefs`, otherwise the registry now holds a
        weakref whose `wr_object` is a dangling pointer to freed
        memory.  Later, when `_PyModule_ClearDict` tears down the
        registry at interpreter finalization, dereferencing that
        dangling pointer to clear the weakref hits a use-after-free.
        """
        reset_user_object_tracking()

        def fn(x):
            return torch.cuda.current_stream().cuda_stream

        x = torch.zeros(1, device="cuda")
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        compiled(x)
        del compiled
        gc.collect()

        self.assertGreaterEqual(
            len(index_to_external_object_weakref),
            CURRENT_STREAM_INDEX,
            "torch.compile of a function referencing current_stream() must "
            "register a weakref under CURRENT_STREAM_INDEX",
        )

        self.assertIsNone(
            index_to_external_object_weakref[CURRENT_STREAM_INDEX](),
            "dynamo registry holds a weakref to a Stream wrapper that has "
            "been freed; tp_dealloc must call PyObject_ClearWeakRefs to "
            "clear it, otherwise the registry retains a dangling pointer",
        )

    def test_get_current_stream_return(self):
        def fn(x, s):
            with s:
                s0 = torch.cuda.current_stream()
            return x, s0

        s_inp = torch.Stream(device="cuda")
        inp = (torch.ones(2, 2, device="cuda") + 1, s_inp)
        fn_opt = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        _, s0 = fn_opt(*inp)
        _, s1 = fn_opt(*inp)
        self.assertEqual(s_inp, s0)
        self.assertEqual(s0, s1)

    def test_cuda_current_stream_attrs(self):
        """Verify that torch.cuda.current_stream() attributes are accessible
        under torch.compile and match eager behavior."""

        def fn_cuda_stream(x):
            return torch.cuda.current_stream().cuda_stream

        x = torch.zeros(1, device="cuda")
        compiled = torch.compile(fn_cuda_stream, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn_cuda_stream(x))

    @requires_multigpu
    def test_cuda_current_stream_other_device(self):
        def fn(x):
            return torch.cuda.current_stream(1)

        def key(s):
            return s.device_index, s.stream_id

        x = torch.zeros(1, device="cuda:0")
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(key(compiled(x)), key(fn(x)))
        s = torch.cuda.Stream(device=1)
        with torch.cuda.stream(s):
            self.assertEqual(key(compiled(x)), key(s))
        self.assertEqual(counter.frame_count, 1, "stream switch must not recompile")

        # In-graph uses must reference the minted registry slot, not slot 0
        # (a returned stream is rebuilt from its source and never reads it).
        idxs = []

        def backend(gm, *args):
            for n in gm.graph.nodes:
                if n.op == "call_function" and "synchronize_stream" in str(n.target):
                    idxs.append(n.args[0])
            return gm.forward

        def fn_sync(x):
            torch.cuda.current_stream(1).synchronize()
            torch.cuda.current_stream().synchronize()
            return x + 1

        torch.compile(fn_sync, backend=backend, fullgraph=True)(x)
        self.assertEqual(len(idxs), 2)
        self.assertNotEqual(idxs[0], CURRENT_STREAM_INDEX)
        self.assertEqual(idxs[1], CURRENT_STREAM_INDEX)

    @requires_multigpu
    def test_cuda_current_stream_queries_distinct_objects(self):
        """Separate current_stream(1) queries return distinct objects, as in eager."""

        def fn(x, side):
            a = torch.cuda.current_stream(1)
            with torch.cuda.stream(side):
                b = torch.cuda.current_stream(1)
            return x + 1, a is b, a == b, a, b

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        with torch.cuda.device(0):
            side = torch.cuda.Stream(device=0)
            x = torch.zeros(1, device="cuda:0")
            result = compiled(x, side)
        eager = fn(x, side)
        self.assertEqual(result[0], eager[0])
        self.assertFalse(result[1])
        self.assertTrue(result[2])
        self.assertIsNot(result[3], result[4])
        # Compare by (device_index, stream_id): the compiled side rebuilds
        # streams as plain torch.Stream, which torch.cuda.Stream == rejects.
        for got, exp in zip(result[3:], eager[3:]):
            self.assertEqual(
                (got.device_index, got.stream_id), (exp.device_index, exp.stream_id)
            )

    def test_cuda_current_stream_no_index_inside_stream_context(self):
        """An indexless device argument means the current stream of the
        tracked device: inside a stream context entered in the compiled
        function, that is the context's stream."""

        def fn(x, s, arg):
            with torch.cuda.stream(s):
                return torch.cuda.current_stream(arg), x + 1

        s = torch.cuda.Stream()
        x = torch.zeros(2, device="cuda")
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for name, arg in (("str", "cuda"), ("torch.device", torch.device("cuda"))):
            with self.subTest(form=name):
                got = compiled(x, s, arg)[0]
                self.assertEqual(
                    (got.device_index, got.stream_id),
                    (s.device_index, s.stream_id),
                )

    def test_cuda_current_stream_with_entered_stream(self):
        """Verify that torch.cuda.current_stream().cuda_stream returns the
        correct value when inside a stream context for a user-created stream."""

        def fn(x, s):
            with s:
                return torch.cuda.current_stream().cuda_stream

        s = torch.cuda.Stream()
        x = torch.zeros(1, device="cuda")
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, s), fn(x, s))

    def test_stream_pointer_extraction_edge_cases(self):
        def get_ptrs(stream_a, stream_b, default_stream):
            return (
                stream_a.cuda_stream,
                stream_b.cuda_stream,
                default_stream.cuda_stream,
            )

        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        default_s = torch.cuda.default_stream()
        expected_s1, expected_s2 = s1.cuda_stream, s2.cuda_stream

        self.assertNotEqual(expected_s1, expected_s2)
        self.assertGreater(expected_s1, 1000)

        opt_get_ptrs = torch.compile(get_ptrs, backend="inductor")

        s3 = torch.cuda.Stream()
        with torch.cuda.stream(s3):
            actual_s1, actual_s2, actual_default = opt_get_ptrs(s1, s2, default_s)

        self.assertEqual(actual_s1, expected_s1)
        self.assertEqual(actual_s2, expected_s2)
        self.assertEqual(actual_default, default_s.cuda_stream)


@requires_xpu
class TestStreamsXPUSpecific(torch._dynamo.test_case.TestCase):
    def test_dynamo_registry_no_dangling_weakref(self):
        reset_user_object_tracking()

        def fn(x):
            return torch.xpu.current_stream().sycl_queue

        x = torch.zeros(1, device="xpu")
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        compiled(x)
        del compiled
        gc.collect()

        self.assertGreaterEqual(
            len(index_to_external_object_weakref),
            CURRENT_STREAM_INDEX,
            "torch.compile of a function referencing current_stream() must "
            "register a weakref under CURRENT_STREAM_INDEX",
        )

        self.assertIsNone(
            index_to_external_object_weakref[CURRENT_STREAM_INDEX](),
            "dynamo registry holds a weakref to a Stream wrapper that has "
            "been freed; tp_dealloc must call PyObject_ClearWeakRefs to "
            "clear it, otherwise the registry retains a dangling pointer",
        )

    def test_get_current_stream_return(self):
        def fn(x, s):
            with s:
                s0 = torch.xpu.current_stream()
            return x, s0

        s_inp = torch.Stream(device="xpu")
        inp = (torch.ones(2, 2, device="xpu") + 1, s_inp)
        fn_opt = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        _, s0 = fn_opt(*inp)
        _, s1 = fn_opt(*inp)
        self.assertEqual(s_inp, s0)
        self.assertEqual(s0, s1)

    def test_xpu_current_stream_attrs(self):
        """Verify that torch.xpu.current_stream() attributes are accessible
        under torch.compile and match eager behavior."""

        def fn_xpu_stream(x):
            return torch.xpu.current_stream().sycl_queue

        x = torch.zeros(1, device="xpu")
        compiled = torch.compile(fn_xpu_stream, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn_xpu_stream(x))

    def test_xpu_current_stream_with_entered_stream(self):
        """Verify that torch.xpu.current_stream().sycl_queue returns the
        correct value when inside a stream context for a user-created stream."""

        def fn(x, s):
            with s:
                return torch.xpu.current_stream().sycl_queue

        s = torch.xpu.Stream()
        x = torch.zeros(1, device="xpu")
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, s), fn(x, s))

    def test_stream_pointer_extraction_edge_cases(self):
        def get_ptrs(stream_a, stream_b, default_stream):
            return (
                stream_a.sycl_queue,
                stream_b.sycl_queue,
                default_stream.sycl_queue,
            )

        s1, s2 = torch.xpu.Stream(), torch.xpu.Stream()
        default_s = torch.xpu.current_stream()
        expected_s1, expected_s2 = s1.sycl_queue, s2.sycl_queue

        self.assertNotEqual(expected_s1, expected_s2)

        opt_get_ptrs = torch.compile(get_ptrs, backend="inductor")

        s3 = torch.xpu.Stream()
        with torch.xpu.stream(s3):
            actual_s1, actual_s2, actual_default = opt_get_ptrs(s1, s2, default_s)

        self.assertEqual(actual_s1, expected_s1)
        self.assertEqual(actual_s2, expected_s2)
        self.assertEqual(actual_default, default_s.sycl_queue)


def _accelerator_has_stream_api() -> bool:
    """Whether the default accelerator provides the stream APIs the traced
    tests need and routes current_stream into the handler table (torch.mps
    has the APIs but its current_stream is in Dynamo's MOD_SKIPLIST)."""
    if not torch.accelerator.is_available():
        return False
    module = torch.get_device_module(torch.accelerator.current_accelerator().type)
    if not (hasattr(module, "Stream") and hasattr(module, "current_stream")):
        return False
    return module.current_stream in TorchInGraphFunctionVariable._get_handlers()


class TestPrivateUse1StreamHandler(torch._dynamo.test_case.TestCase):
    """
    Regression test for https://github.com/pytorch/pytorch/pull/192970
    Issue: https://github.com/pytorch/pytorch/issues/192969

    Verifies that out-of-tree PrivateUse1 backends registered via DeviceInterface
    get correct stream handling in Dynamo tracing:

    - `current_stream` of the default accelerator's device module (e.g.
      `torch.npu` for torch_npu) is intercepted by the handler, so `wait_stream`
      receives valid stream indices and not `None`.
    - `current_stream` of any other registered backend or device type fails
      loudly with a device mismatch graph break instead of silently returning
      the tracked stream of the wrong device.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # Class cleanups run in LIFO order and, unlike tearDownClass, also run
        # when setUpClass itself fails midway.  Registered first so it runs
        # last: the handler table must be rebuilt only after the fake backend
        # is gone from the interface registry and the trace rules.
        cls.addClassCleanup(TorchInGraphFunctionVariable._get_handlers.cache_clear)

        class FakeDeviceInterface(DeviceInterface):
            @staticmethod
            def current_stream():
                # Stand-in for an out-of-tree backend's current_stream, on a
                # device other than the default accelerator so that silently
                # substituting the tracked stream would be observable.  When
                # the handler is correctly registered, Dynamo intercepts the
                # call during tracing and never runs this function.
                return torch.Stream(device="cpu")

            # Override the base stubs: has_triton() walks all registered
            # interfaces and would otherwise raise NotImplementedError from
            # them (noise in compilation-metrics logging).
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                return False

        # Patch __module__/__qualname__ so that trace_rules string matching
        # can resolve "torch.fake_device.current_stream" correctly.
        fn = FakeDeviceInterface.current_stream
        original_module = fn.__module__
        fn.__module__ = "torch.fake_device"
        fn.__qualname__ = "current_stream"
        cls.addClassCleanup(setattr, fn, "__module__", original_module)

        fake_device_module = types.ModuleType("fake_device")
        fake_device_module.current_stream = fn
        torch.fake_device = fake_device_module
        cls.addClassCleanup(lambda: delattr(torch, "fake_device"))
        sys.modules["torch.fake_device"] = fake_device_module
        cls.addClassCleanup(sys.modules.pop, "torch.fake_device", None)
        register_interface_for_device("fake_device", FakeDeviceInterface)
        cls.addClassCleanup(device_interfaces.pop, "fake_device", None)

        rule = dict.fromkeys(
            ["torch.fake_device.current_stream"],
            TorchInGraphFunctionVariable,
        )
        trace_rules.torch_name_rule_map.append(rule)
        cls.addClassCleanup(trace_rules.torch_name_rule_map.remove, rule)
        trace_rules.clear_lru_cache()
        cls.addClassCleanup(trace_rules.clear_lru_cache)

        # Rebuild the handler table so it includes the fake backend.
        TorchInGraphFunctionVariable._get_handlers.cache_clear()

    def test_handler_table_contains_fake_backend(self):
        """
        CPU-runnable smoke test for the registration loop (the traced tests
        below all require an accelerator): the fake backend's current_stream
        must map to the same handler as torch.accelerator.current_stream, and
        the abstract DeviceInterface.current_stream stub must not leak in as a
        handler key (regression: the stub was once installed, which made
        current_stream() of non-overriding interfaces silently return the
        tracked stream instead of raising NotImplementedError).
        """
        handlers = TorchInGraphFunctionVariable._get_handlers()
        self.assertIn(torch.fake_device.current_stream, handlers)
        self.assertIs(
            handlers[torch.fake_device.current_stream],
            handlers[torch.accelerator.current_stream],
        )
        self.assertNotIn(DeviceInterface.current_stream, handlers)

    @unittest.skipUnless(
        _accelerator_has_stream_api(),
        "Requires an accelerator with Stream/current_stream device APIs "
        "(skips on MPS) to populate cur_stream_stack in SymbolicStreamState",
    )
    def test_wait_stream_graph_has_valid_index(self):
        """
        A newly created stream waits on `current_stream()` of the default
        accelerator's device module; the handler must resolve it to a
        StreamVariable with a valid stream index instead of None.

        Which registration path this exercises depends on the machine: on
        cuda/xpu it goes through the explicit @register entry (guarding that
        the no-arg reverse lookup does not false-positive), while on
        PrivateUse1 accelerator hardware (e.g. NPU) it is the literal
        #192969 reproducer - without the registration loop,
        `wait_stream(<stream>, None)` raises a RuntimeError from the C++
        streams layer. The loop's success path has its own CI-runnable test
        below (test_registration_loop_wait_stream_success).
        """
        device_type = torch.accelerator.current_accelerator().type
        device_module = torch.get_device_module(device_type)

        def fn(x):
            s = device_module.Stream()
            s.wait_stream(device_module.current_stream())
            return x + 1

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)

        # Execute the compiled function.
        # Without the fix, this raises:
        #   RuntimeError: streams::wait_stream() Expected a value of type 'int'
        #   for argument 'waiting_stream_index' but instead found type 'NoneType'.
        compiled_fn(torch.tensor(1.0))

        # Compilation and execution succeeded: verify the graph structure.
        self.assertEqual(len(backend.graphs), 1, "Should compile in a single frame")
        graph = backend.graphs[0].graph

        wait_stream_nodes = [
            n
            for n in graph.nodes
            if n.op == "call_function" and "wait_stream" in str(n.target)
        ]

        self.assertTrue(
            len(wait_stream_nodes) > 0,
            "No wait_stream node found in the compiled graph",
        )

        for node in wait_stream_nodes:
            self.assertIsInstance(node.args[0], int)
            self.assertEqual(
                node.args[1],
                CURRENT_STREAM_INDEX,
                "wait_stream should reference the ambient current stream "
                "(regression from #192969!)",
            )

    @unittest.skipUnless(
        _accelerator_has_stream_api(),
        "Requires an accelerator with Stream/current_stream device APIs "
        "(skips on MPS) to populate cur_stream_stack in SymbolicStreamState",
    )
    def test_registration_loop_wait_stream_success(self):
        """
        Regression test for the registration loop's success path (the #192969
        fix itself): a backend whose current_stream is reachable ONLY through
        the get_registered_device_interfaces() loop - not the explicit
        @register list - must trace to a valid stream index. The fake backend
        is registered under "<accelerator>:fake"; the reverse lookup strips
        the ":fake" suffix, so the mismatch check passes and the handler
        returns the tracked current stream. Without the loop, wait_stream
        receives None (the #192969 error). The sibling test above cannot
        cover this on CI: cuda/xpu current_stream already had an explicit
        @register before this PR.
        """
        # Registered first so it runs last, after this test's registrations
        # are undone (same ordering rationale as setUpClass).
        self.addCleanup(TorchInGraphFunctionVariable._get_handlers.cache_clear)

        device_type = torch.accelerator.current_accelerator().type

        class FakeAccInterface(DeviceInterface):
            @staticmethod
            def current_stream():
                # Never executed under compile: the handler intercepts.
                return torch.Stream(device="cpu")

            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def is_triton_capable(device=None) -> bool:
                return False

        fn = FakeAccInterface.current_stream
        original_module = fn.__module__
        fn.__module__ = "torch.fake_acc"
        fn.__qualname__ = "current_stream"
        self.addCleanup(setattr, fn, "__module__", original_module)

        fake_acc_module = types.ModuleType("fake_acc")
        fake_acc_module.current_stream = fn
        torch.fake_acc = fake_acc_module
        self.addCleanup(lambda: delattr(torch, "fake_acc"))
        sys.modules["torch.fake_acc"] = fake_acc_module
        self.addCleanup(sys.modules.pop, "torch.fake_acc", None)
        register_interface_for_device(f"{device_type}:fake", FakeAccInterface)
        self.addCleanup(device_interfaces.pop, f"{device_type}:fake", None)

        rule = dict.fromkeys(
            ["torch.fake_acc.current_stream"],
            TorchInGraphFunctionVariable,
        )
        trace_rules.torch_name_rule_map.append(rule)
        self.addCleanup(trace_rules.torch_name_rule_map.remove, rule)
        trace_rules.clear_lru_cache()
        self.addCleanup(trace_rules.clear_lru_cache)

        # Rebuild the handler table so it includes the fake accelerator
        # backend registered above.
        TorchInGraphFunctionVariable._get_handlers.cache_clear()

        device_module = torch.get_device_module(device_type)

        def fn_under_test(x):
            s = device_module.Stream()
            s.wait_stream(torch.fake_acc.current_stream())
            return x + 1

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        torch.compile(fn_under_test, backend=backend, fullgraph=True)(torch.tensor(1.0))

        self.assertEqual(len(backend.graphs), 1, "Should compile in a single frame")
        graph = backend.graphs[0].graph

        wait_stream_nodes = [
            n
            for n in graph.nodes
            if n.op == "call_function" and "wait_stream" in str(n.target)
        ]

        self.assertTrue(
            len(wait_stream_nodes) > 0,
            "No wait_stream node found in the compiled graph",
        )

        for node in wait_stream_nodes:
            self.assertIsInstance(node.args[0], int)
            self.assertEqual(
                node.args[1],
                CURRENT_STREAM_INDEX,
                "wait_stream should reference the ambient current stream",
            )

    @unittest.skipUnless(
        _accelerator_has_stream_api(),
        "Requires an accelerator with Stream/current_stream device APIs "
        "(skips on MPS) to populate cur_stream_stack in SymbolicStreamState",
    )
    def test_mixed_backend_current_stream_graph_breaks(self):
        """
        Mixing device types must fail loudly instead of silently returning the
        tracked stream of the wrong device:
        - a registered backend that is not the default accelerator (here
          `torch.fake_device`)
        - the default accelerator's module queried for a foreign device type
          (the other GPU backend) or for 'cpu'
        An int device index is not a mismatch: it is an index into the called
        module's own device.
        """
        device_type = torch.accelerator.current_accelerator().type
        device_module = torch.get_device_module(device_type)
        other_type = "cuda" if device_type != "cuda" else "xpu"

        def int_arg_fn(x):
            device_module.current_stream(0)
            return x + 1

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        torch.compile(int_arg_fn, backend=backend, fullgraph=True)(torch.tensor(1.0))
        self.assertEqual(len(backend.graphs), 1)
        torch._dynamo.reset()

        def fake_backend_fn(x):
            torch.fake_device.current_stream()
            return x + 1

        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fake_backend_fn, backend="eager", fullgraph=True)(
                torch.tensor(1.0)
            )
        msg = str(ctx.exception)
        self.assertIn("Dynamo stream mismatch", msg)
        self.assertIn("fake_device", msg)
        torch._dynamo.reset()

        for foreign_type in (other_type, "cpu"):

            def foreign_fn(x):
                device_module.current_stream(foreign_type)
                return x + 1

            with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
                torch.compile(foreign_fn, backend="eager", fullgraph=True)(
                    torch.tensor(1.0)
                )
            msg = str(ctx.exception)
            self.assertIn("Dynamo stream mismatch", msg)
            self.assertIn(foreign_type, msg)
            self.assertIn(device_type, msg)
            torch._dynamo.reset()

    @unittest.skipUnless(
        _accelerator_has_stream_api(),
        "Requires an accelerator with Stream/current_stream device APIs "
        "(skips on MPS) to populate cur_stream_stack in SymbolicStreamState",
    )
    def test_foreign_backend_stream_not_silently_substituted(self):
        """
        Variant of the scenario in
        https://gist.github.com/guilhermeleobas/138d6e71069e00efecf7b6294dc989d1:
        a registered backend whose current_stream() returns a stream on a
        foreign device, with the stream returned out of the compiled region.
        Dynamo's stream state cannot represent that stream, so tracing must
        fail loudly; silently returning the tracked accelerator stream would
        make compiled diverge from eager (different device and stream_id).
        """

        def fn(x):
            return torch.fake_device.current_stream(), x + 1

        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))
        msg = str(ctx.exception)
        self.assertIn("Dynamo stream mismatch", msg)
        self.assertIn("fake_device", msg)

    @unittest.skipUnless(
        _accelerator_has_stream_api(),
        "Requires an accelerator with Stream/current_stream device APIs "
        "(skips on MPS) to populate cur_stream_stack in SymbolicStreamState",
    )
    def test_bad_device_arg_is_clean_graph_break(self):
        """
        A bogus device argument must surface as the structured "bad device
        argument" graph break, not escape the handler as an internal error
        (regression: the device mismatch check once raised ValueError from
        torch.device() outside its try block).
        """
        device_type = torch.accelerator.current_accelerator().type
        device_module = torch.get_device_module(device_type)

        def fn(x):
            device_module.current_stream("bogus_device")
            return x + 1

        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(1.0))
        self.assertIn("bad device argument", str(ctx.exception))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
