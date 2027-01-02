# Owner(s): ["module: dynamo"]
import re
import unittest
from unittest.mock import patch

import torch
import torch._dynamo.test_case
from torch._dynamo.testing import extract_graph, remove_trailing_space
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    requires_accelerator,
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


@requires_accelerator
class TestStreamsSyncDealloc(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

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


instantiate_device_type_tests(
    TestStreamsSyncDealloc, globals(), allow_xpu=True, except_for=("cpu",)
)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
