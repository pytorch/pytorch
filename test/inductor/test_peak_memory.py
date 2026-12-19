# Owner(s): ["module: inductor"]
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch._inductor import config, ir, memory
from torch._inductor.dependencies import StarDep, WeakDep
from torch._inductor.memory import _reshape_aliases_input, reorder_for_peak_memory
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils._ordered_set import OrderedSet


class Buffer:
    def __init__(self, node, aliases=()):
        self.node = node
        self.aliases = aliases
        self.users = []

    def get_name(self):
        return self.node.get_name()

    def get_aliases(self):
        return self.aliases


class Node:
    def __init__(self, name, outputs, reads=(), ordering=()):
        self.name = name
        self.outputs = outputs
        self.read_writes = SimpleNamespace(
            reads=OrderedSet(StarDep(name) for name in reads)
        )
        self.unmet_dependencies = self.read_writes.reads | OrderedSet(ordering)

    def get_name(self):
        return self.name

    def get_outputs(self):
        return self.outputs

    def get_buffer_names(self):
        return OrderedSet(buf.get_name() for buf in self.outputs)

    def get_device(self):
        return torch.device("cuda")


def layout(size):
    return ir.FixedLayout(torch.device("cuda"), torch.float32, [size], [1])


def buffer(name, size, aliases=()):
    return Buffer(ir.Buffer(name=name, layout=layout(size)), aliases)


def tuple_buffer(name, source=None):
    node = object.__new__(ir.FallbackKernel)
    node.name = name
    node.layout = ir.MultiOutputLayout(device=torch.device("cuda"))
    node.op_overload = torch.ops.aten.view.default
    node.inputs = [] if source is None else [source.node]
    return Buffer(node, () if source is None else [source.get_name()])


def extraction(name, parent, size, aliases=()):
    node = object.__new__(ir.MultiOutput)
    node.name = name
    node.layout = layout(size)
    node.inputs = [parent.node]
    return Buffer(node, aliases)


class TestPeakMemoryStorage(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def graph(self, mutation=None):
        return V.set_graph_handler(
            SimpleNamespace(
                name="",
                scheduler=SimpleNamespace(mutation_real_name=mutation or {}),
                sizevars=SizeVarAllocator(),
                removed_buffers=set(),
                get_dep_size_hint=lambda dep: 400,
            )
        )

    def prepare(self, nodes, outputs=(), inputs=()):
        buffers = {buf.get_name(): buf for node in nodes for buf in node.get_outputs()}
        outputs = OrderedSet(outputs)
        _, free = memory.prepare_planning_info(
            nodes, buffers, {}, OrderedSet(inputs), outputs
        )
        return buffers, free, outputs

    def test_fallback_view_chain_counts_one_storage(self):
        owner = buffer("owner", 1000)
        packed = tuple_buffer("packed", owner)
        view = extraction("view", packed, 1000, ["packed"])
        nested = extraction("nested", view, 1000)
        small = buffer("slice", 100, ["nested"])
        nodes = [
            Node("allocate", [owner]),
            Node("reshape", [packed], ["owner"]),
            Node("unpack", [view], ["packed"]),
            Node("unpack_nested", [nested], ["view"]),
            Node("slice", [small], ["nested"]),
            Node("consume", [], ["slice"]),
        ]
        with self.graph():
            _, free, outputs = self.prepare(nodes)
            peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(peak, 4000)
        self.assertEqual(timeline[-1], 0)
        self.assertEqual(owner.mpi_buffer.size_alloc, 4000)
        self.assertEqual(packed.mpi_buffer.size_alloc, 0)
        self.assertEqual(view.mpi_buffer.size_free, 0)
        self.assertIn(nodes[-1], owner.mpi_buffer.succ_nodes)
        # Storage liveness transfer mirrors the mutation-rename transfer: the
        # extra allocate->consume ordering edge is transitively implied.
        self.assertEqual(nodes[-1].mpi_node.pred_nodes, {nodes[0], nodes[-2]})

    def test_fixed_layout_fallback_reshape_view_and_copy(self):
        # expected sizes follow the spanned storage extent (padding included)
        for shape, stride, result_shape, copies, source_bytes, result_bytes in (
            ([2, 3, 4], [24, 4, 1], [2, 12], False, 144, 96),
            ([2, 3], [1, 2], [6], True, 24, 24),
            ([1], [1], [1], False, 4, 4),
            ([0], [1], [0], False, 0, 0),
            ([], [], [], False, 4, 4),
        ):
            with self.subTest(shape=shape, copies=copies):
                owner = Buffer(
                    ir.Buffer(
                        name="owner",
                        layout=ir.FixedLayout(
                            torch.device("cuda"), torch.float32, shape, stride
                        ),
                    )
                )
                node = object.__new__(ir.FallbackKernel)
                node.name = "reshape"
                node.layout = ir.FixedLayout(
                    torch.device("cuda"), torch.float32, result_shape
                )
                node.inputs = [owner.node]
                node.outputs = [node]
                node.op_overload = torch.ops.aten.reshape.default
                result = Buffer(node, ["owner"])
                nodes = [
                    Node("alloc", [owner]),
                    Node("reshape", [result], ["owner"]),
                    Node("use", [], ["reshape"]),
                ]
                with self.graph():
                    _, free, outputs = self.prepare(nodes)
                    peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
                self.assertEqual(
                    result.mpi_buffer.size_alloc, result_bytes if copies else 0
                )
                self.assertEqual(peak, source_bytes + (result_bytes if copies else 0))
                self.assertEqual(timeline[-1], 0)

    def test_symbolic_reshape_storage(self):
        sizevars = SizeVarAllocator()
        env = sizevars.shape_env
        n, m, k = (env.create_unbacked_symint().node.expr for _ in range(3))
        for symbol in (n, m, k):
            env.constrain_symbol_range(symbol, 2, 128)

        for strides, aliases in (([2 * m, 2], True), ([1, n], False), ([k, 1], None)):
            with (
                self.subTest(strides=strides),
                V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            ):
                source = ir.Buffer(
                    name="source",
                    layout=ir.FixedLayout(
                        torch.device("cuda"), torch.float32, [n, m], strides
                    ),
                )
                result = SimpleNamespace(
                    inputs=[source], outputs=[], get_size=lambda: [n * m]
                )
                self.assertIs(_reshape_aliases_input(result), aliases)

    def test_freeable_input_view_retains_storage_until_last_alias_use(self):
        view = buffer("view", 100, ["input0"])
        nodes = [Node("view", [view], ["input0"]), Node("use", [], ["view"])]
        with self.graph():
            _, free, outputs = self.prepare(nodes, inputs=["input0"])
            peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(view.mpi_buffer.size_alloc, 0)
        self.assertEqual(peak, 400)
        self.assertEqual(timeline[-1], 0)
        self.assertIn(nodes[-1], free["input0"].mpi_buffer.succ_nodes)
        self.assertLessEqual(
            free["input0"].mpi_buffer.succ_nodes,
            free["input0"].mpi_buffer.succ_nodes_for_ordering,
        )
        self.assertIn(free["input0"], nodes[-1].mpi_node.pred_buffers)

    def test_noncontiguous_reshape_view_and_copy(self):
        # expected sizes follow the spanned storage extent (padding included)
        for shape, strides, result_shape, copies, owner_size, result_size in (
            ([2, 3, 4], [24, 4, 1], [2, 12], False, 144, 96),
            ([2, 3], [1, 2], [6], True, 24, 24),
            ([1], [1], [1], False, 4, 4),
            ([0], [1], [0], False, 0, 0),
            ([], [], [], False, 4, 4),
        ):
            with self.subTest(copies=copies):
                owner = Buffer(
                    ir.Buffer(
                        name="owner",
                        layout=ir.FixedLayout(
                            torch.device("cuda"), torch.float32, shape, strides
                        ),
                    )
                )
                packed = tuple_buffer("reshape", owner)
                packed.node.op_overload = torch.ops.aten.reshape.default
                result = extraction("result", packed, 1, ["reshape"])
                result.node.layout = ir.FixedLayout(
                    torch.device("cuda"), torch.float32, result_shape
                )
                packed.node.outputs = [result.node]
                nodes = [
                    Node("alloc", [owner]),
                    Node("reshape", [packed], ["owner"]),
                    Node("result", [result], ["reshape"]),
                    Node("use", [], ["result"]),
                ]
                # the MultiOutputLayout call sums its extraction users' sizes
                packed.users = [SimpleNamespace(node=nodes[2])]
                with self.graph():
                    _, free, outputs = self.prepare(nodes)
                    peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
                self.assertEqual(
                    packed.mpi_buffer.size_alloc, result_size if copies else 0
                )
                self.assertEqual(peak, owner_size + (result_size if copies else 0))
                self.assertEqual(timeline[-1], 0)

    def test_mutable_fallback_fresh_result_is_not_an_input_alias(self):
        schema_op = SimpleNamespace(
            _schema=SimpleNamespace(returns=[SimpleNamespace(alias_info=None)])
        )
        owner = buffer("owner", 100)
        packed = tuple_buffer("fallback", owner)
        packed.node.op_overload = schema_op
        result = extraction("result", packed, 200, ["fallback"])
        nodes = [
            Node("alloc", [owner]),
            Node("fallback", [packed], ["owner"]),
            Node("result", [result], ["fallback"]),
            Node("use", [], ["result"]),
        ]
        # the MultiOutputLayout call sums its extraction users' sizes
        packed.users = [SimpleNamespace(node=nodes[2])]
        with self.graph():
            _, free, outputs = self.prepare(nodes)
            peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(packed.mpi_buffer.size_alloc, 800)
        self.assertEqual(peak, 1200)
        self.assertEqual(timeline[-1], 0)

    def test_tuple_allocates_all_outputs_at_call(self):
        packed = tuple_buffer("packed")
        first = extraction("first", packed, 100)
        second = extraction("second", packed, 200)
        nodes = [
            Node("call", [packed]),
            Node("first", [first], ["packed"]),
            Node("second", [second], ["packed"]),
            Node("use", [], ["first", "second"]),
        ]
        # the MultiOutputLayout call sums its extraction users' sizes
        packed.users = [SimpleNamespace(node=nodes[1]), SimpleNamespace(node=nodes[2])]
        with self.graph():
            _, free, outputs = self.prepare(nodes)
            peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(packed.mpi_buffer.size_alloc, 1200)
        self.assertEqual(first.mpi_buffer.size_alloc, 0)
        self.assertEqual(second.mpi_buffer.size_alloc, 0)
        self.assertEqual(peak, 1200)
        self.assertEqual(timeline[-1], 0)

    def test_returned_alias_retains_owner(self):
        owner, view, later = (
            buffer("owner", 100),
            buffer("view", 10, ["owner"]),
            buffer("later", 200),
        )
        nodes = [
            Node("alloc", [owner]),
            Node("view", [view], ["owner"]),
            Node("later", [later]),
        ]
        with self.graph():
            _, free, outputs = self.prepare(nodes, ["view"])
            peak, _ = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertIn("owner", outputs)
        self.assertEqual(peak, 1200)

    def test_graph_input_alias_does_not_allocate(self):
        view = buffer("view", 100, ["primals_1"])
        nodes = [Node("view", [view], ["primals_1"]), Node("use", [], ["view"])]
        with self.graph():
            _, free, outputs = self.prepare(nodes, ["view"], ["primals_1"])
            peak, _ = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(peak, 0)

    def test_mutation_names_share_original_storage(self):
        owner, mutation = buffer("owner", 100), buffer("mutated", 100)
        nodes = [
            Node("alloc", [owner]),
            Node("mutate", [mutation], ["owner"]),
            Node("use", [], ["mutated"]),
        ]
        with self.graph({"mutated": "owner"}):
            _, free, outputs = self.prepare(nodes)
            peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(peak, 400)
        self.assertEqual(timeline[-1], 0)

    def test_weak_dependency_orders_without_retaining_storage(self):
        owner, after = buffer("owner", 100), buffer("after", 200)
        nodes = [
            Node("alloc", [owner]),
            Node("consume", [], ["owner"]),
            Node(
                "after",
                [after],
                ordering=[WeakDep(name="owner", mutating_buf="after", is_fake=True)],
            ),
        ]
        with self.graph():
            _, free, outputs = self.prepare(nodes)
            peak, _ = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(peak, 800)
        self.assertIn(nodes[0], nodes[-1].mpi_node.pred_nodes)
        self.assertNotIn(nodes[-1], owner.mpi_buffer.succ_nodes)

    def test_fake_and_real_weak_reads_have_distinct_lifetimes(self):
        for is_fake in (False, True):
            with self.subTest(is_fake=is_fake):
                owner = buffer("owner", 100)
                dependency = WeakDep("owner", "mutation", is_fake=is_fake)
                consumer = Node("mutate", [], ordering=[dependency])
                consumer.read_writes.reads.add(dependency)
                nodes = [Node("alloc", [owner]), consumer]
                with self.graph():
                    self.prepare(nodes)
                self.assertIn(nodes[0], consumer.mpi_node.pred_nodes)
                self.assertIn(consumer, owner.mpi_buffer.succ_nodes_for_ordering)
                self.assertEqual(consumer in owner.mpi_buffer.succ_nodes, not is_fake)
                self.assertEqual(owner in consumer.mpi_node.pred_buffers, not is_fake)

    def test_unprovable_alias_keeps_per_buffer_accounting(self):
        # A buffer with more than one candidate owner cannot be resolved; it
        # keeps today's whole-buffer accounting, without affecting other
        # buffers whose ownership is provable in the same graph.
        first, second = buffer("first", 100), buffer("second", 100)
        alias = buffer("alias", 100, ["first", "second"])
        owner = buffer("owner", 100)
        view = buffer("view", 100, ["owner"])
        nodes = [
            Node("first", [first]),
            Node("second", [second]),
            Node("alias", [alias], ["first", "second"]),
            Node("alloc", [owner]),
            Node("view", [view], ["owner"]),
            Node("use", [], ["view"]),
        ]
        with self.graph():
            _, free, outputs = self.prepare(nodes)
            peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(alias.mpi_buffer.size_alloc, 400)
        self.assertEqual(view.mpi_buffer.size_alloc, 0)
        self.assertEqual(peak, 1200)
        self.assertEqual(timeline[-1], 0)

    def test_cyclic_alias_resolves_to_a_single_owner(self):
        # Mutually aliasing buffers share one storage: the first buffer
        # resolved becomes the owner and the other resolves to it, so the
        # storage is counted exactly once.
        first = buffer("cycle_a", 100, ["cycle_b"])
        second = buffer("cycle_b", 100, ["cycle_a"])
        nodes = [
            Node("a", [first], ["cycle_b"]),
            Node("b", [second], ["cycle_a"]),
            Node("use", [], ["cycle_a", "cycle_b"]),
        ]
        with self.graph():
            _, free, outputs = self.prepare(nodes)
            peak, timeline = memory.estimate_peak_memory(nodes, free, outputs)
        self.assertEqual(first.mpi_buffer.size_alloc, 400)
        self.assertEqual(second.mpi_buffer.size_alloc, 0)
        self.assertIn(nodes[-1], first.mpi_buffer.succ_nodes)
        self.assertEqual(peak, 400)
        self.assertEqual(timeline[-1], 0)

    def test_lpmf_uses_storage_costs_and_preserves_dependencies(self):
        first, second = buffer("first", 100), buffer("second", 100)
        view = buffer("view", 100, ["first"])
        nodes = [
            Node("first", [first]),
            Node("second", [second]),
            Node("view", [view], ["first"]),
            Node("use", [], ["view"]),
            Node("use_second", [], ["second"]),
        ]
        buffers = {b.get_name(): b for n in nodes for b in n.get_outputs()}
        with self.graph():
            actual = reorder_for_peak_memory(
                nodes, buffers, {}, OrderedSet(), OrderedSet()
            )
            baseline, _ = memory.estimate_peak_memory(nodes, {}, OrderedSet())
            peak, _ = memory.estimate_peak_memory(actual, {}, OrderedSet())
        self.assertLessEqual(peak, baseline)
        self.assertEqual(peak, 400)
        positions = {n: i for i, n in enumerate(actual)}
        for n in actual:
            for p in n.mpi_node.pred_nodes:
                self.assertLess(positions[p], positions[n])


class TestPeakMemoryCompile(TestCase):
    hw_classification = HardwareClassification.CUDA

    def _devices(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        return devices

    def test_compile_forward_backward(self):
        for device in self._devices():
            with self.subTest(device=device):
                self._check_compile_forward_backward(device)

    def _check_compile_forward_backward(self, device):
        torch._dynamo.reset()

        def fn(x, y):
            value = x.sin()
            view = value.view(-1)
            value.add_(y)
            ordered, _ = torch.sort(value, dim=-1)
            return ordered + view.cos().reshape_as(value), value.t().reshape(-1)

        x = torch.linspace(-0.7, 0.8, 32).reshape(4, 8).requires_grad_()
        y = torch.linspace(1.1, -0.3, 32).reshape(4, 8).requires_grad_()
        expected = fn(x, y)
        expected_grads = torch.autograd.grad(sum(out.sum() for out in expected), (x, y))
        device_x = x.detach().to(device).requires_grad_()
        device_y = y.detach().to(device).requires_grad_()
        with config.patch(reorder_for_peak_memory=True, fx_graph_cache=False):
            actual = torch.compile(fn, fullgraph=True)(device_x, device_y)
            actual_grads = torch.autograd.grad(
                sum(out.sum() for out in actual), (device_x, device_y)
            )
        for result, reference in zip(actual + actual_grads, expected + expected_grads):
            torch.testing.assert_close(result.cpu(), reference, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_view_as_complex_shared_storage_accounting(self):
        # view_as_complex lowers to a fallback kernel whose output aliases its
        # input's storage (schema Tensor(a) -> Tensor(a)): the estimator must
        # count the view as a zero allocation and extend the owner's storage
        # liveness to the view's late consumers.
        torch._dynamo.reset()
        n = 32 * 1024 * 1024  # fp32 elements = 128 MiB

        def fn(x):
            y = x.sin()  # parent buffer, 128 MiB
            v = torch.view_as_complex(y.view(n // 2, 2))  # fallback VIEW of y
            s1 = y.sum()  # last DIRECT read of y
            w = x.cos()  # another large kernel output
            s2 = w.sum()
            return s1 + s2 + v.sum()  # LATE read of the view

        x = torch.randn(n, device="cuda", dtype=torch.float32)
        expected = fn(x)
        records = {}
        orig_est = memory.estimate_peak_memory

        def est_wrap(nodes, freeable, graph_outputs):
            for node in nodes:
                for buf in node.get_outputs():
                    b = buf.mpi_buffer
                    records[buf.get_name()] = {
                        "aliases": list(buf.get_aliases()),
                        "size_alloc": b.size_alloc,
                        "succ": {n_.get_name() for n_ in b.succ_nodes},
                    }
            return orig_est(nodes, freeable, graph_outputs)

        # Reset dynamo's frame cache so this test does not replay a compiled
        # artifact from a previous test (in which case the hook never fires).
        torch._dynamo.reset()
        records.clear()
        with (
            config.patch(fx_graph_cache=False),
            mock.patch.object(memory, "estimate_peak_memory", est_wrap),
        ):
            out = torch.compile(fn)(x)
        torch.testing.assert_close(out, expected, atol=2.0, rtol=1e-3)
        aliased = {name: rec for name, rec in records.items() if rec["aliases"]}
        self.assertEqual(len(aliased), 1)
        view_name, view_rec = next(iter(aliased.items()))
        owner_name = view_rec["aliases"][0]

        # The view allocates nothing, keeps its own consumers, and every one
        # of those consumers also extends the owner's storage liveness.
        self.assertEqual(view_rec["size_alloc"], 0)
        self.assertGreater(len(view_rec["succ"]), 0)
        self.assertTrue(
            view_rec["succ"].issubset(records[owner_name]["succ"]),
            f"{view_rec['succ']} not within {records[owner_name]['succ']}",
        )
        # sanity: the parent is not itself treated as an alias
        self.assertEqual(records[owner_name]["aliases"], [])

    def test_strided_output_storage_accounting(self):
        for device in self._devices():
            with self.subTest(device=device):
                self._check_strided_output_storage_accounting(device)

    def _check_strided_output_storage_accounting(self, device):
        # A padded output layout allocates its spanned storage extent, not its
        # logical numel: the estimate must match the real allocation.
        torch._dynamo.reset()

        def make_views(src):
            x = torch.empty_strided(
                (2, 3, 4), (24, 4, 1), device=src.device, dtype=src.dtype
            )
            x.copy_(src)
            return x, x.reshape(2, 12)

        src = torch.arange(24, device=device, dtype=torch.float32).reshape(2, 3, 4)
        allocations = {}
        prepare = memory.prepare_planning_info

        def observe(
            nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs
        ):
            result = prepare(
                nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs
            )
            for name in graph_outputs:
                buf = name_to_buf.get(name)
                if buf is None or buf.get_aliases():
                    continue
                size = tuple(buf.node.get_size())
                stride = tuple(buf.node.get_stride())
                if size == (2, 3, 4) and stride == (24, 4, 1):
                    allocations[name] = buf.mpi_buffer.size_alloc
            return result

        with (
            config.patch(reorder_for_peak_memory=True, fx_graph_cache=False),
            mock.patch.object(memory, "prepare_planning_info", observe),
        ):
            x, view = torch.compile(make_views, fullgraph=True)(src)

        torch.testing.assert_close(x, src)
        torch.testing.assert_close(view, src.reshape(2, 12))
        self.assertEqual(x.stride(), (24, 4, 1))
        self.assertTrue(torch._C._is_alias_of(x, view))
        self.assertEqual(
            len(allocations),
            1,
            f"Expected one strided output owner, found {allocations}",
        )
        (estimate,) = allocations.values()
        actual = x.untyped_storage().nbytes()
        self.assertEqual(actual, 144)
        self.assertEqual(
            estimate, actual, f"Planner estimated {estimate} B for a {actual} B storage"
        )


if __name__ == "__main__":
    run_tests()
