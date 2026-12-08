# Owner(s): ["module: inductor"]

import operator
import unittest
from unittest import mock

import torch
import torch._inductor.config as inductor_config
import torch.distributed as dist
import torch.func._random as random
from functorch import make_fx
from torch import Tensor
from torch._dynamo.utils import counters, ReinplaceCounters
from torch._guards import detect_fake_mode
from torch._higher_order_ops.auto_functionalize import (
    auto_functionalized,
    auto_functionalized_v2,
)
from torch._inductor import comm_lowering, inductor_prims, ir, lowering
from torch._inductor.compile_fx import compile_fx_inner
from torch._inductor.fx_passes.control_dependencies import preserve_node_ordering
from torch._inductor.fx_passes.post_grad import decompose_auto_functionalized
from torch._inductor.fx_passes.reinplace import (
    _generalized_scatter,
    _inplace_generalized_scatter,
    annotate_scatter_chain_lengths,
    inplaceable_foreach_ops,
    reinplace_inplaceable_ops,
    reinplace_inplaceable_ops_core,
    ViewOp,
)
from torch._inductor.fx_utils import FakeTensorUpdater, get_node_storage
from torch._inductor.graph import GraphLowering
from torch._inductor.test_case import run_tests, TestCase as InductorTestCase
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import is_fake_tensor
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    subtest,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU
from torch.testing._internal.logging_utils import logs_to_string
from torch.utils._ordered_set import OrderedSet


aten = torch.ops.aten

if dist.is_available():
    import torch.distributed._functional_collectives as funcol


const = torch.tensor(0.0)
device = GPU_TYPE


def num_reinplacing_failures():
    return ReinplaceCounters.get_total_missed()


def miss_inplaced_bytes():
    return ReinplaceCounters.get_total_missed_bytes()


@torch.library.custom_op("_reinplacing::sin", mutates_args={"result"})
def sin(x: torch.Tensor, result: torch.Tensor) -> None:
    result.copy_(x.sin())


@torch.library.custom_op("_reinplacing::sin_and_return_cos", mutates_args={"out"})
def sin_and_return_cos(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    out.copy_(x.sin())
    return x.cos()


@sin_and_return_cos.register_fake
def _(x, out):
    return torch.empty_like(x)


@torch.library.custom_op("_reinplacing::write3_views", mutates_args={"b", "c", "d"})
def write3_views(x: Tensor, b: Tensor, c: Tensor, d: Tensor) -> None:
    b.copy_(x)
    c.copy_(x + 1)
    d.copy_(x + 2)


@write3_views.register_fake
def _(x, b, c, d) -> None:
    return None


def mutated_base_scatter(x, weight):
    w = x.shape[1]
    buf = torch.empty((x.shape[0], 4 * w), dtype=x.dtype, device=x.device)
    a, b, c, d = [buf[:, i * w : (i + 1) * w] for i in range(4)]
    write3_views(x, b, c, d)
    a.copy_(x * 0.5)
    return buf @ weight


def mutated_base_scatter_with_copy_back(x, weight):
    w = x.shape[1]
    buf = torch.empty((x.shape[0], 4 * w), dtype=x.dtype, device=x.device)
    a, b, c, d = [buf[:, i * w : (i + 1) * w] for i in range(4)]
    write3_views(x, b, c, d)
    # Copying the op's results onto themselves (v.copy_(v)) is functionalized
    # into slice_scatter(buf, buf[:, i:j], 1, i, j).
    b.copy_(b)
    c.copy_(c)
    d.copy_(d)
    a.copy_(x * 0.5)
    return buf @ weight


@torch.library.custom_op("_reinplacing::sin_cos", mutates_args={"out_sin", "out_cos"})
def sin_cos(x: torch.Tensor, out_sin: torch.Tensor, out_cos: torch.Tensor) -> None:
    out_sin.copy_(x.sin())
    out_cos.copy_(x.cos())


@torch.library.custom_op("_reinplacing::list_sin", mutates_args=())
def list_sin(tensors: list[Tensor]) -> list[Tensor]:
    return [tensor.sin() for tensor in tensors]


@list_sin.register_fake
def _(tensors: list[Tensor]) -> list[Tensor]:
    return [torch.empty_like(tensor) for tensor in tensors]


@torch.library.custom_op("_reinplacing::list_sin_", mutates_args={"tensors"})
def list_sin_(tensors: list[Tensor]) -> None:
    for tensor in tensors:
        tensor.sin_()


@list_sin_.register_fake
def _(tensors: list[Tensor]) -> None:
    pass


if HAS_GPU:
    import triton  # @manual
    import triton.language as tl  # @manual

    @triton.jit
    def sin_kernel(
        in_ptr0,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        output = tl.sin(x)
        tl.store(out_ptr + offsets, output, mask=mask)

    def sin_triton(x, out):
        n_elements = x.numel()
        sin_kernel[(n_elements,)](x, out, n_elements, BLOCK_SIZE=4)

else:

    def sin_triton(x, out):
        return


@torch.library.custom_op("test_view::boo", mutates_args={"x"})
def boo(x: torch.Tensor) -> None:
    x.sin_()


@torch.library.custom_op("test_view::storage_size_sensitive", mutates_args=())
def storage_size_sensitive(x: Tensor) -> Tensor:
    return torch.full_like(x, x.untyped_storage().nbytes())


@storage_size_sensitive.register_fake
def _(x: Tensor) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("test_view::offset_sensitive", mutates_args=())
def offset_sensitive(x: Tensor) -> Tensor:
    return torch.full_like(x, x.storage_offset())


@offset_sensitive.register_fake
def _(x: Tensor) -> Tensor:
    return torch.empty_like(x)


class TestReinplacingPassCorrectness(InductorTestCase):
    def setUp(self):
        ReinplaceCounters.clear()
        return super().setUp()

    def _assert_graph_matches(self, gm, f, inputs):
        gm.graph.lint()
        gm.recompile()
        expected_inputs = tuple(value.clone() for value in inputs)
        actual_inputs = tuple(value.clone() for value in inputs)
        expected = f(*expected_inputs)
        actual = gm(*actual_inputs)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_inputs, expected_inputs)

    @parametrize("overlapping", [False, True])
    def test_reinplace_input_view_requires_disjoint_elements(self, overlapping):
        def f(x, replacement):
            view = x[:5].unfold(0, 4, 1) if overlapping else x.view(2, 5)[:, :4]
            updated = aten.index_put.default(
                view, [torch.tensor([0])], torch.full((1, 4), 0.5)
            )
            answer = updated.sum()
            x.copy_(replacement)
            return answer

        inputs = (torch.arange(10, dtype=torch.float32), torch.full((10,), 10.0))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        (candidate,) = gm.graph.find_nodes(
            op="call_function", target=aten.index_put.default
        )
        fake_mode = detect_fake_mode([node.meta.get("val") for node in gm.graph.nodes])
        with V.set_fake_mode(fake_mode):
            reinplace_inplaceable_ops_core(
                gm.graph, fake_tensor_updater=FakeTensorUpdater(gm)
            )
        self.assertIs(
            candidate.target,
            aten.index_put.default if overlapping else aten.index_put_.default,
        )
        self._assert_graph_matches(gm, f, inputs)

    def _check_input_view_result_reader(
        self, read, *, view=None, prepare_graph=None, expect_inplace=False
    ):
        def f(x, indices, values, replacement):
            input_view = x[2:] if view is None else view(x)
            updated = aten.index_put.default(input_view, [indices], values)
            result = read(updated, replacement)
            x.copy_(replacement)
            return result

        inputs = (
            torch.arange(8, dtype=torch.float32),
            torch.tensor([0]),
            torch.tensor([10.0]),
            torch.full((8,), -1.0),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        if prepare_graph is not None:
            prepare_graph(gm)
        (candidate,) = gm.graph.find_nodes(
            op="call_function", target=aten.index_put.default
        )
        reinplace_inplaceable_ops_core(gm.graph)
        expected = aten.index_put_.default if expect_inplace else aten.index_put.default
        self.assertIs(candidate.target, expected)
        self._assert_graph_matches(gm, f, inputs)

    @parametrize("copy", [False, True])
    def test_input_view_result_preserves_storage_relative_reader(self, copy):
        op = aten.as_strided_copy.default if copy else aten.as_strided.default
        self._check_input_view_result_reader(
            lambda updated, _: op(updated, [1], [1], 0).clone()
        )

    def test_input_view_result_allows_logical_reader(self):
        self._check_input_view_result_reader(
            lambda updated, _: updated.view(-1).clone(), expect_inplace=True
        )

    def _return_whole_split(self, gm):
        (parts,) = gm.graph.find_nodes(op="call_function", target=aten.split.Tensor)
        gm.graph.output_node().update_arg(0, parts)
        gm.graph.eliminate_dead_code()
        return parts

    def test_input_view_result_preserves_returned_split(self):
        self._check_input_view_result_reader(
            lambda updated, _: aten.split.Tensor(updated, 1, 0),
            prepare_graph=self._return_whole_split,
        )

    def test_input_view_result_preserves_forwarded_split(self):
        def prepare(gm):
            parts = self._return_whole_split(gm)
            with gm.graph.inserting_after(parts):
                kept = gm.graph.call_function(operator.getitem, ((parts,), 0))
                kept.meta = parts.meta.copy()
            gm.graph.output_node().update_arg(0, kept)
            preserve_node_ordering(gm.graph, {kept: OrderedSet()})
            self.assertTrue(
                gm.graph.find_nodes(
                    op="call_function", target=torch.ops.higher_order.control_deps
                )
            )

        self._check_input_view_result_reader(
            lambda updated, _: aten.split.Tensor(updated, 1, 0),
            view=lambda x: x.view_as(x),
            prepare_graph=prepare,
        )

    def test_input_view_result_preserves_subgraph_reader(self):
        def read(updated, _):
            inner = make_fx(
                lambda value: aten.as_strided.default(value, [1], [1], 0).clone(),
                tracing_mode="fake",
            )(torch.arange(6, dtype=torch.float32))
            return torch.ops.higher_order.control_deps((), inner, updated)

        def prepare(gm):
            (view,) = gm.graph.find_nodes(
                op="call_function", target=aten.as_strided.default
            )
            preserve_node_ordering(gm.graph, {view: OrderedSet()})
            self.assertFalse(
                gm.graph.find_nodes(op="call_function", target=aten.as_strided.default)
            )
            self.assertTrue(
                gm.graph.find_nodes(
                    op="call_function", target=torch.ops.higher_order.control_deps
                )
            )

        self._check_input_view_result_reader(read, prepare_graph=prepare)

    def test_input_view_result_ignores_ordering_only_reader(self):
        def read(updated, replacement):
            result = updated.view(-1).clone()
            replacement.neg()
            return result

        def prepare(gm):
            (updated,) = gm.graph.find_nodes(
                op="call_function", target=aten.index_put.default
            )
            (independent,) = gm.graph.find_nodes(
                op="call_function", target=aten.neg.default
            )
            preserve_node_ordering(gm.graph, {independent: OrderedSet([updated])})
            self.assertTrue(
                gm.graph.find_nodes(
                    op="call_function", target=torch.ops.higher_order.control_deps
                )
            )

        self._check_input_view_result_reader(
            read, prepare_graph=prepare, expect_inplace=True
        )

    @parametrize("strict", [False, True])
    def test_input_view_result_respects_explicit_layout_constraint(self, strict):
        tags = (torch.Tag.flexible_layout,)
        if strict:
            tags += (torch.Tag.needs_exact_strides,)

        name = f"test_view::layout_tagged_{strict}"

        @torch.library.custom_op(name, mutates_args=(), tags=tags)
        def reader(x: Tensor) -> Tensor:
            return torch.full_like(x, x.storage_offset()) if strict else x.clone()

        reader.register_fake(torch.empty_like)
        self._check_input_view_result_reader(
            lambda updated, _: reader(updated), expect_inplace=not strict
        )

    def test_input_view_result_preserves_opaque_reader(self):
        self._check_input_view_result_reader(
            lambda updated, _: offset_sensitive(updated)
        )

    def test_input_view_result_preserves_storage_extent_reader(self):
        self._check_input_view_result_reader(
            lambda updated, _: storage_size_sensitive(updated), view=lambda x: x[:6]
        )

    @parametrize("whole_container", [False, True])
    def test_input_view_result_container_reader(self, whole_container):
        def f(x, y, replacement):
            updated = x.view(2, 4).index_put((torch.tensor([0]),), torch.ones(1, 4))
            answer = updated.square()
            x.copy_(replacement)
            return answer, (updated, y) if whole_container else y.square()

        inputs = (torch.arange(8.0), torch.arange(4.0), torch.full((8,), 9.0))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        (candidate,) = gm.graph.find_nodes(
            op="call_function", target=aten.index_put.default
        )
        (overwrite,) = gm.graph.find_nodes(
            op="call_function", target=aten.copy_.default
        )
        _, y, _ = gm.graph.find_nodes(op="placeholder")
        with gm.graph.inserting_before(overwrite):
            packed = gm.graph.call_function(operator.getitem, (((candidate, y),), 0))
            packed.meta["val"] = (candidate.meta["val"], y.meta["val"])
        output = gm.graph.output_node()
        answer, other = output.args[0]
        if whole_container:
            output.update_arg(0, (answer, packed))
        else:
            with gm.graph.inserting_before(other):
                selected = gm.graph.call_function(operator.getitem, (packed, 1))
                selected.meta["val"] = y.meta["val"]
            other.update_arg(0, selected)
        self._assert_graph_matches(gm, f, inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        self.assertIs(
            candidate.target,
            aten.index_put.default if whole_container else aten.index_put_.default,
        )
        self._assert_graph_matches(gm, f, inputs)

    @parametrize(
        "live_leaf",
        [
            subtest(0, name="updated"),
            subtest(1, name="unchanged"),
            subtest(None, name="whole"),
        ],
    )
    def test_reinplace_refreshes_mixed_container_storage(self, live_leaf):
        def f(x, y, indices, values):
            other = y.cos()
            first = x.sin().index_put((indices,), values)
            updated_first = first.index_put((indices,), values + 10)
            updated_other = other.index_put((indices,), values + 20)
            packed = (first, other)
            live = packed if live_leaf is None else packed[live_leaf]
            return updated_first, updated_other, live

        inputs = (
            torch.arange(4.0),
            torch.arange(4.0) + 10,
            torch.tensor([0, 2]),
            torch.tensor([1.0, 2.0]),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        first, later_first, later_other = gm.graph.find_nodes(
            op="call_function", target=aten.index_put.default
        )
        first_dst = first.args[0]
        other = later_other.args[0]
        old_storage = get_node_storage(first)
        first_storage = get_node_storage(first_dst)
        other_storage = get_node_storage(other)
        self.assertEqual(
            len(OrderedSet([old_storage, first_storage, other_storage])), 3
        )

        with gm.graph.inserting_before(later_first):
            packed = gm.graph.call_function(operator.getitem, (((first, other),), 0))
            packed.meta["val"] = (first.meta["val"], other.meta["val"])
        output = gm.graph.output_node()
        live = packed
        if live_leaf is not None:
            with gm.graph.inserting_before(output):
                live = gm.graph.call_function(operator.getitem, (packed, live_leaf))
                live.meta["val"] = packed.meta["val"][live_leaf]
        output.update_arg(0, (*output.args[0][:2], live))

        self._assert_graph_matches(gm, f, inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        self.assertIs(first.target, aten.index_put_.default)
        self.assertEqual(
            tuple(t.untyped_storage()._cdata for t in packed.meta["val"]),
            (first_storage, other_storage),
        )
        self.assertIs(
            later_first.target,
            aten.index_put_.default if live_leaf == 1 else aten.index_put.default,
        )
        self.assertIs(
            later_other.target,
            aten.index_put_.default if live_leaf == 0 else aten.index_put.default,
        )
        self._assert_graph_matches(gm, f, inputs)

    def _test(self, f):
        nf = torch.compile(f)
        inp = (
            torch.randn(4, device=device),
            torch.ones(2, device=device, dtype=torch.int),
        )
        inp2 = (inp[0].clone(), inp[1].clone())
        self.assertEqual(f(*inp), nf(*inp2))
        self.assertEqual(inp, inp2)

    @inductor_config.patch(reinplace_whenever_possible=True)
    def test_chained_input_view_add_permission(self):
        def f(x, a, b):
            v = x.view(2, 4)
            v[0].add_(a)
            v[1].add_(b)

        inputs = (
            torch.arange(8, dtype=torch.float32),
            torch.ones(4),
            torch.full((4,), 2.0),
        )
        gm = make_fx(torch.func.functionalize(f), tracing_mode="fake")(*inputs)
        gm.graph.eliminate_dead_code()
        updater = FakeTensorUpdater(gm)
        fake_mode = detect_fake_mode([n.meta.get("val") for n in gm.graph.nodes])
        with V.set_fake_mode(fake_mode):
            reinplace_inplaceable_ops(updater, gm.graph)

        input_node, *_ = gm.graph.find_nodes(op="placeholder")
        rows_written_to_input = [
            n.args[0].args[2]
            for n in gm.graph.find_nodes(op="call_function", target=aten.copy_.default)
            if n.args[0].target is aten.select.int
            and get_node_storage(n.args[0]) == get_node_storage(input_node)
        ]
        self.assertIn(0, rows_written_to_input)

        self._assert_graph_matches(gm, f, inputs)
        expected_input = inputs[0].clone()
        f(expected_input, *inputs[1:])
        compiled_input = inputs[0].clone()
        torch.compile(f, fullgraph=True)(compiled_input, *inputs[1:])
        self.assertEqual(compiled_input, expected_input)

    def test_input_view_copyback_after_earlier_input_copy(self):
        def f(x, indices, values, initial):
            x.copy_(initial)
            view = x.view_as(x)
            updated = view.index_put((indices,), values)
            x.copy_(updated.view_as(x))
            return x

        inputs = (
            torch.arange(8, dtype=torch.float32).reshape(2, 4),
            torch.tensor([0]),
            torch.full((4,), 10.0),
            torch.ones(2, 4),
        )
        expected = f(*(value.clone() for value in inputs))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        first_copy = next(n for n in gm.graph.nodes if n.target is aten.copy_.default)
        first_copy.replace_all_uses_with(first_copy.args[0])
        reinplace_inplaceable_ops_core(gm.graph)
        gm.recompile()
        self.assertEqual(gm(*(value.clone() for value in inputs)), expected)
        self.assertTrue(
            any(n.target is aten.index_put_.default for n in gm.graph.nodes)
        )
        self.assertEqual(sum(n.target is aten.copy_.default for n in gm.graph.nodes), 1)

    def test_chained_copybacks_use_current_view_base(self):
        def f(x, indices, first_values, second_values):
            first = x.index_put((indices,), first_values)
            second = first.view_as(x).index_put((indices,), second_values)
            x.copy_(second.view_as(x))
            return x

        inputs = (
            torch.arange(8, dtype=torch.float32).reshape(2, 4),
            torch.tensor([0]),
            torch.full((4,), 10.0),
            torch.full((4,), 20.0),
        )
        expected = f(*(value.clone() for value in inputs))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.recompile()
        self.assertEqual(gm(*(value.clone() for value in inputs)), expected)
        self.assertEqual(
            sum(n.target is aten.index_put_.default for n in gm.graph.nodes), 2
        )
        self.assertFalse(any(n.target is aten.copy_.default for n in gm.graph.nodes))

    @parametrize("restore_dtype", [False, True])
    def test_input_view_copyback_dtype(self, restore_dtype):
        def f(x, indices, values):
            updated = x.view(torch.int32).index_put((indices,), values)
            if restore_dtype:
                updated = updated.view(x.dtype)
            x.copy_(updated)
            return x

        inputs = (
            torch.zeros(4, dtype=torch.float32),
            torch.tensor([0]),
            torch.ones(1, dtype=torch.float32).view(torch.int32),
        )
        expected = f(*(value.clone() for value in inputs))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(*(value.clone() for value in inputs)), expected)
        self.assertEqual(
            sum(n.target is aten.index_put_.default for n in gm.graph.nodes),
            int(restore_dtype),
        )
        self.assertEqual(
            sum(n.target is aten.copy_.default for n in gm.graph.nodes),
            int(not restore_dtype),
        )

    @inductor_config.patch(reinplace_whenever_possible=True)
    def test_input_overwrite_precedes_view_copyback(self):
        def f(x, initial, replacement, final):
            x.copy_(initial)
            view = x.view(4)
            _, updated = auto_functionalized(
                torch.ops._reinplacing.sin.default, x=initial, result=view
            )
            x.copy_(replacement)
            answer = updated.sum()
            view.copy_(final)
            return answer

        inputs = (
            torch.zeros(4),
            torch.ones(4),
            torch.full((4,), 5.0),
            torch.full((4,), 9.0),
        )
        expected = f(*(value.clone() for value in inputs))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        first_copy = next(n for n in gm.graph.nodes if n.target is aten.copy_.default)
        first_copy.replace_all_uses_with(first_copy.args[0])
        updater = FakeTensorUpdater(gm)
        reinplace_inplaceable_ops(
            updater, gm.graph, rewire_auto_functionalized_outputs=True
        )
        decompose_auto_functionalized(gm.graph)
        gm.recompile()
        self.assertEqual(gm(*(value.clone() for value in inputs)), expected)

    def test_input_copyback_preserves_earlier_result(self):
        def f(x, indices, value, replacement):
            updated = aten.index_put.default(x, [indices], value)
            x.copy_(replacement)
            return updated[1]

        x = torch.arange(8, dtype=torch.float32).reshape(2, 4).clone()
        indices = torch.tensor([0])
        value = torch.full((4,), 10.0)
        replacement = torch.full_like(x, -1.0)
        expected_input = x.clone()
        expected = f(expected_input, indices, value, replacement)
        gm = make_fx(f, tracing_mode="fake")(x, indices, value, replacement)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()
        actual_input = x.clone()
        self.assertEqual(gm(actual_input, indices, value, replacement), expected)
        self.assertEqual(actual_input, expected_input)

    def test_input_copyback_preserves_earlier_result_e2e(self):
        class Model(torch.nn.Module):
            def forward(self, x, indices, values, replacement):
                updated = x.index_put((indices,), values)
                x.copy_(replacement)
                return updated[1]

        model = Model()
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4).clone()
        indices = torch.tensor([0])
        values = torch.full((4,), 10.0)
        replacement = torch.full_like(x, -1.0)
        expected_input = x.clone()
        actual_input = x.clone()
        expected = model(expected_input, indices, values, replacement)
        actual = torch.compile(model, fullgraph=True)(
            actual_input, indices, values, replacement
        )
        self.assertEqual(actual, expected)
        self.assertEqual(actual_input, expected_input)

    @parametrize("destination", ["input", "view", "temporary"])
    @parametrize("overwrite", ["copy", "add"])
    def test_existing_mutation_preserves_functional_result(
        self, destination, overwrite
    ):
        def f(x, indices, values, replacement):
            base = x.cos() if destination == "temporary" else x
            target = base.view_as(base) if destination == "view" else base
            updated = target.index_put((indices,), values)
            base.copy_(updated.view_as(base))
            if overwrite == "copy":
                base.copy_(replacement)
            else:
                base.add_(100)
            return updated[1]

        x = torch.arange(8, dtype=torch.float32).reshape(2, 4).clone()
        indices = torch.tensor([0])
        values = torch.full((4,), 10.0)
        replacement = torch.full_like(x, -1.0)
        expected_input = x.clone()
        expected = f(expected_input, indices, values, replacement)
        gm = make_fx(f, tracing_mode="fake")(x, indices, values, replacement)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.recompile()
        actual_input = x.clone()
        self.assertEqual(gm(actual_input, indices, values, replacement), expected)
        self.assertEqual(actual_input, expected_input)
        self.assertTrue(any(n.target is aten.index_put.default for n in gm.graph.nodes))

    @parametrize("operation", ["copy", "add", "read"])
    @parametrize("use_view", [False, True])
    def test_control_deps_preserves_functional_result(self, operation, use_view):
        def f(x, indices, values, replacement):
            updated = x.index_put((indices,), values)
            x.copy_(updated)
            target = x.view_as(x) if use_view else x
            if operation == "copy":
                target.copy_(replacement)
            elif operation == "add":
                target.add_(100)
            else:
                target.clone()
            return updated.square()

        inputs = (
            torch.arange(4, dtype=torch.float32),
            torch.tensor([1]),
            torch.tensor([20.0]),
            torch.full((4,), -1.0),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        copyback = next(n for n in gm.graph.nodes if n.target is aten.copy_.default)
        target = {
            "copy": aten.copy_.default,
            "add": aten.add_.Tensor,
            "read": aten.clone.default,
        }[operation]
        ordered = list(gm.graph.find_nodes(op="call_function", target=target))[-1]
        preserve_node_ordering(gm.graph, {ordered: OrderedSet([copyback])})
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()

        expected_inputs = tuple(value.clone() for value in inputs)
        expected = f(*expected_inputs)
        actual_inputs = tuple(value.clone() for value in inputs)
        self.assertEqual(gm(*actual_inputs), expected)
        self.assertEqual(actual_inputs, expected_inputs)
        targets = [n.target for n in gm.graph.nodes]
        self.assertIn(
            aten.index_put_.default if operation == "read" else aten.index_put.default,
            targets,
        )

    def test_two_input_updates_preserve_first_result_e2e(self):
        class Model(torch.nn.Module):
            def forward(self, x, indices, first_values, second_values):
                first = x.index_put((indices,), first_values)
                second = first.index_put((indices,), second_values)
                x.copy_(second)
                return first

        model = Model()
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4).clone()
        indices = torch.tensor([0])
        first_values = torch.full((4,), 10.0)
        second_values = torch.full((4,), 20.0)
        expected_input = x.clone()
        actual_input = x.clone()
        expected = model(expected_input, indices, first_values, second_values)
        compiled = torch.compile(model, fullgraph=True)
        actual = compiled(actual_input, indices, first_values, second_values)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_input, expected_input)

    @parametrize("transpose", [False, True])
    def test_result_copy_preserves_functional_result(self, transpose):
        def f(x, indices, values):
            base = x.cos()
            updated = base.index_put((indices,), values)
            base.copy_(updated.t() if transpose else updated)
            return updated

        x = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        indices = torch.tensor([0])
        values = torch.full((2,), 10.0)
        expected = f(x, indices, values)
        gm = make_fx(f, tracing_mode="fake")(x, indices, values)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.recompile()
        self.assertEqual(gm(x, indices, values), expected)
        self.assertTrue(any(n.target is aten.index_put.default for n in gm.graph.nodes))

    @parametrize("keep_earlier_result", [False, True])
    def test_sequential_reinplacement_preserves_live_result(self, keep_earlier_result):
        def f(x, indices, values):
            base = x.cos()
            updated = base.index_put((indices,), values)
            next_value = updated.index_put((indices,), values + 1)
            return (updated, next_value) if keep_earlier_result else next_value

        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        indices = torch.tensor([0])
        values = torch.full((4,), 10.0)
        expected = f(x, indices, values)
        gm = make_fx(f, tracing_mode="fake")(x, indices, values)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.recompile()
        self.assertEqual(gm(x, indices, values), expected)
        targets = [
            n.target
            for n in gm.graph.nodes
            if n.target in (aten.index_put.default, aten.index_put_.default)
        ]
        self.assertEqual(
            targets,
            [
                aten.index_put_.default,
                (
                    aten.index_put.default
                    if keep_earlier_result
                    else aten.index_put_.default
                ),
            ],
        )

    def test_dont_modify_live(self):
        def f(x, y):
            x = x.cos()
            x2 = x.index_put((y,), const)
            return x2, x

        self._test(f)

    def test_dont_modify_view_of_live(self):
        def f(x, y):
            x = x.cos()
            x2 = aten.alias(x)
            x2 = x2.index_put((y,), const)
            y = x2 + x.cos()
            return y

        self._test(f)

    def test_dont_modify_input(self):
        def f(x, y):
            return x.index_put((y,), const)

        self._test(f)

    @staticmethod
    def _chained_reinplacement_case(use_view):
        class Model(torch.nn.Module):
            def forward(self, x, indices, first_values, second_values, replacement):
                first = x.index_put((indices,), first_values)
                view = first.view_as(first) if use_view else first
                second = view.index_put((indices,), second_values)
                x.copy_(replacement)
                return second

        model = Model()
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4).clone()
        inputs = (
            torch.tensor([0]),
            torch.full((4,), 10.0),
            torch.full((4,), 20.0),
            torch.full_like(x, -1.0),
        )
        expected_input = x.clone()
        expected = model(expected_input, *inputs)
        return model, x, inputs, expected_input, expected

    @parametrize("use_view", [False, True])
    def test_chained_reinplacement_preserves_last_result_graph(self, use_view):
        model, x, inputs, expected_input, expected = self._chained_reinplacement_case(
            use_view
        )
        gm = make_fx(model, tracing_mode="fake")(x, *inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()
        actual_input = x.clone()
        actual = gm(actual_input, *inputs)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_input, expected_input)
        first = next(n for n in gm.graph.nodes if n.target is aten.index_put_.default)
        second = next(n for n in gm.graph.nodes if n.target is aten.index_put.default)
        self.assertEqual(get_node_storage(first), get_node_storage(first.args[0]))
        self.assertNotEqual(get_node_storage(second), get_node_storage(first))

    @parametrize("use_view", [False, True])
    def test_chained_reinplacement_preserves_last_result_torch_compile(self, use_view):
        model, x, inputs, expected_input, expected = self._chained_reinplacement_case(
            use_view
        )
        actual_input = x.clone()
        actual = torch.compile(model, fullgraph=True)(actual_input, *inputs)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_input, expected_input)

    def test_reinplacement_refreshes_sparse_output(self):
        def f(values, sparse_indices, indices, updates):
            values = values + 1
            values = values.index_put((indices,), updates)
            return aten._sparse_coo_tensor_with_dims_and_tensors.default(
                1, 1, [4, 2], sparse_indices, values, layout=torch.sparse_coo
            )

        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(3, 2),
            torch.tensor([[0, 1, 3]]),
            torch.tensor([1]),
            torch.full((1, 2), 10.0),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertIn(aten.index_put_.default, [n.target for n in gm.graph.nodes])
        self.assertEqual(gm(*inputs).to_dense(), f(*inputs).to_dense())

    def test_reinplacement_drains_repeated_copy_replacements(self):
        def f(x, y, z, indices, updates):
            outputs = []
            for target in (x, y, z):
                result = target.index_put((indices,), updates)
                target.copy_(result)
                outputs.append(target.view(-1))
            return tuple(outputs)

        inputs = (
            torch.randn(8),
            torch.randn(8),
            torch.randn(8),
            torch.tensor([0]),
            torch.tensor([2.0]),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        expected_inputs = tuple(x.clone() for x in inputs)
        expected = f(*expected_inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()
        actual_inputs = tuple(x.clone() for x in inputs)
        self.assertEqual(gm(*actual_inputs), expected)
        self.assertEqual(actual_inputs, expected_inputs)
        targets = [n.target for n in gm.graph.nodes]
        self.assertEqual(targets.count(aten.index_put_.default), 3)
        self.assertNotIn(aten.copy_.default, targets)

    @parametrize("unsafe", [False, True])
    def test_reinplacement_canonicalizes_chained_results(self, unsafe):
        op = aten._unsafe_index_put.default if unsafe else aten.index_put.default
        inplace_op = (
            inductor_prims._unsafe_index_put_ if unsafe else aten.index_put_.default
        )

        def f(x, indices, first_values, second_values):
            first = op(x, [indices], first_values)
            second = op(first, [indices], second_values)
            x.copy_(second)
            return (x,)

        inputs = (
            torch.arange(8, device=device, dtype=torch.float32),
            torch.tensor([0, 3], device=device),
            torch.tensor([10.0, 20.0], device=device),
            torch.tensor([30.0, 40.0], device=device),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        mutations = list(gm.graph.find_nodes(op="call_function", target=op))
        updater = FakeTensorUpdater(gm)
        reinplace_inplaceable_ops_core(gm.graph, fake_tensor_updater=updater)
        self.assertEqual(len(mutations), 2)
        for mutation in mutations:
            self.assertFalse(mutation._erased)
            self.assertIs(mutation.target, inplace_op)
            self.assertIs(mutation.args[0], mutations[0].args[0])
            self.assertEqual(
                get_node_storage(mutation), get_node_storage(mutation.args[0])
            )
        self.assertFalse(
            gm.graph.find_nodes(op="call_function", target=aten.copy_.default)
        )
        gm.graph.lint()
        gm.recompile()
        with V.set_fake_mode(
            detect_fake_mode([n.meta.get("val") for n in gm.graph.nodes])
        ):
            self.assertEqual(updater.incremental_update(), 0)
        expected_inputs = tuple(value.clone() for value in inputs)
        expected = f(*expected_inputs)
        actual_inputs = tuple(value.clone() for value in inputs)
        actual = compile_fx_inner(gm, list(actual_inputs))(list(actual_inputs))
        self.assertEqual(actual, expected)
        self.assertEqual(actual_inputs, expected_inputs)
        self.assertTrue(torch._C._is_alias_of(actual[0], actual_inputs[0]))

    def test_reinplacement_canonicalizes_chained_scatter_results(self):
        def f(x, first_values, second_values):
            x.diagonal().copy_(first_values)
            x.diagonal(1).copy_(second_values)
            return x

        inputs = (
            torch.randn(3, 4, device=device),
            torch.randn(3, device=device),
            torch.randn(3, device=device),
        )
        gm = make_fx(torch.func.functionalize(f), tracing_mode="fake")(*inputs)
        # The original function returns its input.
        gm.graph.output_node().args = (gm.graph.find_nodes(op="placeholder")[0],)
        updater = FakeTensorUpdater(gm)
        fake_mode = detect_fake_mode([n.meta.get("val") for n in gm.graph.nodes])
        with V.set_fake_mode(fake_mode):
            reinplace_inplaceable_ops(updater, gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertFalse(
            gm.graph.find_nodes(op="call_function", target=aten.clone.default)
        )
        self.assertEqual(
            len(gm.graph.find_nodes(op="call_function", target=aten.copy_.default)), 2
        )
        expected_inputs = tuple(value.clone() for value in inputs)
        expected = f(*expected_inputs)
        actual_inputs = tuple(value.clone() for value in inputs)
        actual = gm(*actual_inputs)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_inputs, expected_inputs)
        self.assertTrue(torch._C._is_alias_of(actual, actual_inputs[0]))

    def test_reinplacement_canonicalizes_philox_result(self):
        def f(key):
            return random.uniform(key, (8,))

        key = random.key(42, device=device)
        gm = make_fx(torch.func.functionalize(f), tracing_mode="fake")(key)
        generator = next(
            n for n in gm.graph.nodes if n.target is aten._philox_uniform.default
        )
        updater = FakeTensorUpdater(gm)
        reinplace_inplaceable_ops_core(gm.graph, fake_tensor_updater=updater)
        self.assertIs(generator.target, aten._philox_uniform_.default)
        self.assertFalse(generator._erased)
        self.assertEqual(
            get_node_storage(generator), get_node_storage(generator.args[0])
        )
        self.assertIs(gm.graph.output_node().args[0], generator.args[0])
        gm.graph.lint()
        gm.recompile()
        expected = f(key)
        self.assertEqual(gm(key), expected)
        self.assertEqual(torch.compile(f, fullgraph=True)(key), expected)

    @parametrize("ordering_only", [False, True])
    def test_reinplacement_preserves_control_dependency(self, ordering_only):
        def f(x, indices, values, other):
            result = x.clone().index_put((indices,), values)
            return (other if ordering_only else result).sin()

        inputs = (
            torch.randn(8, device=device),
            torch.tensor([0], device=device),
            torch.tensor([2.0], device=device),
            torch.randn(8, device=device),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        mutation = next(n for n in gm.graph.nodes if n.target is aten.index_put.default)
        buffer = mutation.args[0]
        reader = next(n for n in gm.graph.nodes if n.target is aten.sin.default)
        data_input = reader.args[0]
        preserve_node_ordering(gm.graph, {reader: OrderedSet([mutation])})
        updater = FakeTensorUpdater(gm)
        reinplace_inplaceable_ops_core(gm.graph, fake_tensor_updater=updater)
        ordered = next(
            n for n in gm.graph.nodes if n.target is torch.ops.higher_order.control_deps
        )
        self.assertIs(mutation.target, aten.index_put_.default)
        self.assertFalse(mutation._erased)
        self.assertEqual(ordered.args[0], (mutation,))
        self.assertIs(ordered.args[2], data_input if ordering_only else buffer)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(*inputs), f(*inputs))

    def test_reinplacement_without_owning_module_is_skipped(self):
        def f(x, indices, values):
            return x.cos().index_put((indices,), values)

        inputs = (torch.randn(8), torch.tensor([0]), torch.tensor([2.0]))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        graph = torch.fx.Graph()
        values = {}
        for node in gm.graph.nodes:
            values[node] = graph.node_copy(node, values.__getitem__)
        before = str(graph)
        reinplace_inplaceable_ops_core(graph)
        self.assertIsNone(graph.owning_module)
        self.assertEqual(str(graph), before)
        graph.lint()

    def test_reinplacement_rejects_updater_for_different_graph(self):
        inputs = (torch.randn(8),)
        first = make_fx(torch.cos, tracing_mode="fake")(*inputs)
        second = make_fx(torch.sin, tracing_mode="fake")(*inputs)
        with self.assertRaisesRegex(ValueError, "updater must own the supplied graph"):
            reinplace_inplaceable_ops_core(
                first.graph, fake_tensor_updater=FakeTensorUpdater(second)
            )

    @parametrize("non_dense", [False, True])
    def test_reinplacement_handles_transitive_unsupported_lowering(self, non_dense):
        def f(x, weight, indices, values):
            base = x @ weight
            if non_dense:
                base = base[:, :2]
            return aten.alias.default(base.index_put((indices,), values))

        def unsupported_lowering(x):
            return x

        unsupported_lowering._inductor_lowering_function = True  # type: ignore[attr-defined]
        unsupported_lowering._inductor_lowering_output_metadata_ignores_input_storage = True  # type: ignore[attr-defined]

        width = 2 if non_dense else 4
        inputs = (
            torch.randn(4, 4, device=device),
            torch.randn(4, 4, device=device),
            torch.tensor([0], device=device),
            torch.full((1, width), 10.0, device=device),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        result = next(n for n in gm.graph.nodes if n.target is aten.index_put.default)
        forwarded = next(n for n in result.users if n.target is aten.alias.default)
        self.assertEqual(
            result.meta["val"].stride() == result.args[0].meta["val"].stride(),
            not non_dense,
        )
        output = gm.graph.output_node()
        with gm.graph.inserting_before(output):
            lowered = gm.graph.call_function(unsupported_lowering, (forwarded,))
        lowered.meta["val"] = forwarded.meta["val"]
        output.args = (lowered,)

        reinplace_inplaceable_ops_core(gm.graph)

        self.assertIs(
            result.target,
            aten.index_put.default if non_dense else aten.index_put_.default,
        )
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(*inputs), f(*inputs))

    def test_foreach_reinplacement_rewires_results_before_refresh(self):
        def f(x, y):
            torch._foreach_add_([x], [y])
            return x.sin()

        inputs = (
            torch.randn(8, device=device),
            torch.randn(8, device=device),
        )
        gm = make_fx(torch.func.functionalize(f), tracing_mode="fake")(*inputs)
        foreach = next(n for n in gm.graph.nodes if n.target in inplaceable_foreach_ops)
        inplace_target = inplaceable_foreach_ops[foreach.target].inplace_op
        getitems = [
            n
            for n in foreach.users
            if n.target is operator.getitem and isinstance(n.args[1], int)
        ]
        self.assertTrue(getitems)

        reinplace_inplaceable_ops_core(gm.graph)

        self.assertIs(foreach.target, inplace_target)
        self.assertTrue(all(node._erased for node in getitems))
        self.assertFalse(
            any(
                node.target is operator.getitem and node.args[0] is foreach
                for node in gm.graph.nodes
            )
        )
        gm.graph.lint()
        gm.recompile()
        expected_x = inputs[0].clone()
        expected = f(expected_x, inputs[1])
        actual_x = inputs[0].clone()
        actual = gm(actual_x, inputs[1])
        self.assertEqual(actual, expected)
        self.assertEqual(actual_x, expected_x)

    def test_reinplacement_rewired_lowering_survives_full_refresh(self):
        def f(x, y):
            torch._foreach_add_([x], [y])
            return x

        def unsupported_lowering(x):
            return x.sin()

        def supported_lowering(x):
            return x

        unsupported_lowering._inductor_lowering_function = True  # type: ignore[attr-defined]
        unsupported_lowering._inductor_lowering_output_metadata_ignores_input_storage = True  # type: ignore[attr-defined]
        supported_lowering._inductor_lowering_function = True  # type: ignore[attr-defined]
        supported_lowering._inductor_lowering_output_metadata_is_input = 0  # type: ignore[attr-defined]
        inputs = (torch.randn(8, device=device), torch.randn(8, device=device))
        gm = make_fx(torch.func.functionalize(f), tracing_mode="fake")(*inputs)
        foreach = next(n for n in gm.graph.nodes if n.target in inplaceable_foreach_ops)
        inplace_target = inplaceable_foreach_ops[foreach.target].inplace_op
        result = next(iter(foreach.users))
        output = gm.graph.output_node()
        with gm.graph.inserting_before(output):
            unsupported = gm.graph.call_function(unsupported_lowering, (result,))
            supported = gm.graph.call_function(supported_lowering, (result,))
        with detect_fake_mode([result.meta["val"]]):
            unsupported.meta["val"] = result.meta["val"].sin()
        supported.meta["val"] = result.meta["val"]
        output.args = ((unsupported, supported),)

        updater = FakeTensorUpdater(gm)
        reinplace_inplaceable_ops_core(gm.graph, fake_tensor_updater=updater)

        self.assertIs(foreach.target, inplace_target)
        self.assertTrue(result._erased)
        self.assertIs(unsupported.args[0], foreach.args[0][0])
        gm.graph.lint()
        gm.recompile()
        expected = inputs[0] + inputs[1]
        self.assertEqual(gm(inputs[0].clone(), inputs[1]), (expected.sin(), expected))
        with V.set_fake_mode(
            detect_fake_mode([n.meta.get("val") for n in gm.graph.nodes])
        ):
            self.assertEqual(updater.incremental_update(), 0)

    @unittest.skipIf(not dist.is_available(), "distributed is not available")
    @inductor_config.patch({"_collective.auto_select": False})
    @parametrize("non_contiguous", [False, True])
    @parametrize("wrapped", [False, True])
    def test_all_reduce_reinplacement_preserves_result_reference(
        self, non_contiguous, wrapped
    ):
        from torch._higher_order_ops.effects import with_effects

        def f(a, b):
            result = a @ b
            if non_contiguous:
                result = result.t()
            if wrapped:
                token = aten._make_dep_token.default()
                result = with_effects(
                    token,
                    torch.ops._c10d_functional.all_reduce.default,
                    result,
                    "sum",
                    "0",
                )[1]
                return torch.ops._c10d_functional.wait_tensor.default(result) + 1
            return funcol.all_reduce(result, "sum", "0") + 1

        inputs = (torch.randn(4, 4, device=device), torch.randn(4, 4, device=device))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        target = (
            with_effects if wrapped else torch.ops._c10d_functional.all_reduce.default
        )
        collective = next(n for n in gm.graph.nodes if n.target is target)
        result = (
            next(
                n
                for n in collective.users
                if n.target is operator.getitem and n.args[1] == 1
            )
            if wrapped
            else collective
        )
        wait = next(
            n
            for n in result.users
            if n.target is torch.ops._c10d_functional.wait_tensor.default
        )
        reinplace_inplaceable_ops_core(gm.graph)
        expected = (
            torch.ops._c10d_functional.all_reduce.default
            if non_contiguous
            else torch.ops._c10d_functional.all_reduce_.default
        )
        self.assertIs(collective.args[1] if wrapped else collective.target, expected)
        self.assertFalse(collective._erased)
        self.assertIs(wait.args[0], result)
        self.assertEqual(
            collective.args[2 if wrapped else 0].meta["val"].is_contiguous(),
            not non_contiguous,
        )
        gm.graph.lint()

    @unittest.skipIf(not dist.is_available(), "distributed is not available")
    @parametrize("y_size", [8, 16])
    @parametrize("overwrite_input", [False, True])
    def test_all_reduce_coalesced_reinplacement_preserves_list_aliases(
        self, y_size, overwrite_input
    ):
        def f(x, y, replacement):
            collective = torch.ops._c10d_functional
            outputs = collective.all_reduce_coalesced.default(
                [x if overwrite_input else x.cos(), y.sin()], "sum", "0"
            )
            result = [collective.wait_tensor.default(output) for output in outputs]
            if overwrite_input:
                x.copy_(replacement)
            return result

        inputs = (
            torch.randn(8, device=device),
            torch.randn(y_size, device=device),
            torch.zeros(8, device=device),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        collective = next(
            n
            for n in gm.graph.nodes
            if n.target is torch.ops._c10d_functional.all_reduce_coalesced.default
        )
        reinplace_inplaceable_ops_core(gm.graph)

        if overwrite_input:
            self.assertIs(
                collective.target,
                torch.ops._c10d_functional.all_reduce_coalesced.default,
            )
            gm.graph.lint()
            return
        self.assertIs(
            collective.target,
            torch.ops._c10d_functional.all_reduce_coalesced_.default,
        )
        for result, arg in zip(collective.meta["val"], collective.args[0], strict=True):
            self.assertEqual(result.untyped_storage()._cdata, get_node_storage(arg))
        projections = list(collective.users)
        self.assertEqual(len(projections), 2)
        for projection, argument in zip(projections, collective.args[0], strict=True):
            self.assertIs(projection.target, operator.getitem)
            self.assertIs(projection.args[0], collective)
            self.assertEqual(get_node_storage(projection), get_node_storage(argument))
        gm.graph.lint()

    @unittest.skipIf(not dist.is_available(), "distributed is not available")
    @parametrize("waited_value", ["result", "input", "input_without_metadata"])
    def test_auto_functionalized_wait_preserves_values(self, waited_value):
        wait_input = waited_value != "result"
        name = f"test_view::write_and_return_{waited_value}"

        @torch.library.custom_op(name, mutates_args=("x",))
        def write_and_return(x: Tensor) -> Tensor:
            x.fill_(7)
            return torch.ones_like(x)

        write_and_return.register_fake(torch.empty_like)
        wait = torch.ops._c10d_functional.wait_tensor.default

        def f(x, replacement):
            base = wait(aten.alias.default(x)) if wait_input else x
            _, updated = auto_functionalized(
                write_and_return._opoverload, x=base.view(1, 1)
            )
            if wait_input:
                return updated.clone()
            observed = wait(updated)
            x.copy_(replacement)
            return observed

        inputs = (torch.tensor([[2.0]]), torch.tensor([[9.0]]))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        if waited_value == "input_without_metadata":
            (x, *_) = gm.graph.find_nodes(op="placeholder")
            del x.meta["val"]
        reinplace_inplaceable_ops_core(gm.graph)
        decompose_auto_functionalized(gm.graph)
        self._assert_graph_matches(gm, f, inputs)

    def test_reinplacement_handles_shared_mutation_inputs(self):
        def f(x, indices, updates):
            return tuple(
                x.cos().index_put((indices,), updates).view(-1) for _ in range(4)
            )

        inputs = (torch.randn(8), torch.tensor([0]), torch.tensor([2.0]))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        roots = [n for n in gm.graph.nodes if n.target is aten.index_put.default]
        reinplace_inplaceable_ops_core(gm.graph)
        for root in roots:
            self.assertEqual(root.target, aten.index_put_.default)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(*inputs), f(*inputs))

    @parametrize("e2e", [False, True])
    def test_transpose_copy_preserves_functional_source(self, e2e):
        class Model(torch.nn.Module):
            def forward(self, x, indices, values):
                updated = x.index_put((indices,), values)
                x.copy_(updated.t())
                return x

        model = Model()
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        inputs = (torch.tensor([0]), torch.tensor([10.0, 20.0]))
        expected_input = x.clone()
        expected = model(expected_input, *inputs)
        actual_input = x.clone()
        if e2e:
            compiled = torch.compile(model, fullgraph=True)
        else:
            compiled = make_fx(model, tracing_mode="fake")(x, *inputs)
            reinplace_inplaceable_ops_core(compiled.graph)
            compiled.graph.lint()
            compiled.recompile()
        actual = compiled(actual_input, *inputs)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_input, expected_input)

    def test_should_modify_inner(self):
        def f(x, y):
            x = x.cos()
            x = x.index_put((y,), const)
            return x

        self._test(f)

    def test_should_modify_input(self):
        def f(x, y):
            x = x.index_put_((y,), const)
            return x

        self._test(f)

    def test_dont_reinplace_scatter_from_overlapping_view(self):
        # https://github.com/pytorch/pytorch/issues/197829
        def f(x):
            x[1:] = x[:-1].clone()
            return x

        # On CPU the overlapping copy is wrong at any size. On a GPU it only
        # shows with many blocks, and not on every run.
        x = torch.randn(64, 8)
        x2 = x.clone()
        self.assertEqual(f(x), torch.compile(f)(x2))
        self.assertEqual(x, x2)

    def test_dont_reinplace_index_put_that_reads_its_input(self):
        # https://github.com/pytorch/pytorch/issues/198567
        def f(x):
            r = x + 1
            return torch.put(r, r, r, accumulate=True)

        # r[i] = n - 1 - i, so every element is scattered to the other end: an
        # index_put_ reinplaced onto r would read indices and values it has
        # already written.
        n = 256
        x = torch.arange(n - 2, -2, -1, device=device)
        self.assertEqual(f(x), torch.compile(f)(x))

    @parametrize(
        "op",
        [
            subtest(aten.index_put.default, name="index_put"),
            subtest(aten._unsafe_index_put.default, name="unsafe_index_put"),
        ],
    )
    @parametrize("aliased", ["indices", "values_view", "none"])
    def test_index_put_reinplace_with_aliased_operand(self, op, aliased):
        inplace_op = {
            aten.index_put.default: aten.index_put_.default,
            aten._unsafe_index_put.default: inductor_prims._unsafe_index_put_,
        }[op]

        def f(x, idx, val):
            x = x + 1
            if aliased == "indices":
                idx = x
            elif aliased == "values_view":
                # a different node, but the same storage as x
                idx, val = idx[:4], x[4:]
            return op(x, [idx], val, True)

        inputs = (
            torch.tensor([6, 4, 2, 0, 5, 3, 1, -1]),
            torch.tensor([0, 2, 4, 6, 1, 3, 5, 7]),
            torch.ones(8, dtype=torch.int64),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()

        targets = [node.target for node in gm.graph.nodes]
        if aliased == "none":
            self.assertIn(inplace_op, targets)
            self.assertNotIn(op, targets)
        else:
            self.assertIn(op, targets)
            self.assertNotIn(inplace_op, targets)
            # Only run the graph when it is still functional:
            # prims._unsafe_index_put_ can't be run outside of Inductor.
            self.assertEqual(gm(*inputs), f(*inputs))

    @parametrize("enable_v2", [False, True])
    @parametrize("keep_original", [False, True])
    def test_auto_functionalized_mutated_output_rewiring(
        self, enable_v2, keep_original
    ):
        hop = auto_functionalized_v2 if enable_v2 else auto_functionalized

        def f(x):
            first, second = torch.ones_like(x), torch.zeros_like(x)
            kwargs = (
                dict(
                    _out_sin_base_index=0,
                    _out_cos_base_index=1,
                    _all_bases=[first, second],
                )
                if enable_v2
                else dict(out_sin=first, out_cos=second)
            )
            _, updated_first, updated_second = hop(sin_cos._opoverload, x=x, **kwargs)
            values = updated_first, updated_second
            return (*values, first) if keep_original else values

        x = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x)
        first = next(n for n in gm.graph.nodes if n.target is aten.ones_like.default)
        second = next(n for n in gm.graph.nodes if n.target is aten.zeros_like.default)
        wrapper = next(n for n in gm.graph.nodes if n.target is hop)
        with V.set_fake_mode(detect_fake_mode([first.meta["val"]])):
            reinplace_inplaceable_ops(
                FakeTensorUpdater(gm),
                gm.graph,
                rewire_auto_functionalized_outputs=True,
            )
            expected_clones = (
                ([0] if enable_v2 else ["out_sin"]) if keep_original else []
            )
            self.assertEqual(wrapper.meta["only_clone_these_tensors"], expected_clones)
            updated_first, updated_second, *_ = gm.graph.output_node().args[0]
            if keep_original:
                self.assertIs(updated_first.target, operator.getitem)
            else:
                self.assertIs(updated_first, first)
            self.assertIs(updated_second, second)
            decompose_auto_functionalized(gm.graph)
        gm.graph.lint()
        gm.recompile()
        values = x.sin(), x.cos()
        expected = (*values, torch.ones_like(x)) if keep_original else values
        self.assertEqual(gm(x), expected)

    def test_reinplace_reshape_preserves_result_aliasing(self):
        def f(x, replacement):
            view = x.view(2, 4)[:, :2]
            updated = aten.index_put.default(
                view, [torch.tensor([0])], torch.tensor([[1.0, 2.0]])
            )
            flat = updated.reshape(4)
            flat.add_(100.0)
            answer = updated.square()
            x.copy_(replacement)
            return answer

        inputs = (torch.arange(8, dtype=torch.float32), torch.full((8,), 9.0))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        (candidate,) = gm.graph.find_nodes(
            op="call_function", target=aten.index_put.default
        )
        mutated_input = candidate.args[0]
        self.assertEqual(mutated_input.meta["val"].stride(), (4, 1))
        self.assertEqual(candidate.meta["val"].stride(), (2, 1))
        flat = next(
            node
            for node in gm.graph.nodes
            if node.target is aten.view.default and node.args[0] is candidate
        )
        # Keep explicit reshape, whose alias/copy behavior depends on strides.
        flat.target = aten.reshape.default
        self.assertEqual(get_node_storage(flat), get_node_storage(candidate))
        self._assert_graph_matches(gm, f, inputs)
        fake_mode = detect_fake_mode([node.meta.get("val") for node in gm.graph.nodes])
        with V.set_fake_mode(fake_mode):
            reinplace_inplaceable_ops_core(
                gm.graph, fake_tensor_updater=FakeTensorUpdater(gm)
            )
        self.assertIs(candidate.target, aten.index_put.default)
        self._assert_graph_matches(gm, f, inputs)

    @parametrize("missing_input", [False, True])
    def test_reinplace_missing_alias_metadata_preserves_result(self, missing_input):
        def f(x, replacement):
            target = aten.alias.default(x) if missing_input else x
            updated = aten.index_put.default(
                target, [torch.tensor([0])], torch.tensor([2.5])
            )
            if missing_input:
                return updated
            saved = aten.alias.default(updated)
            x.copy_(replacement)
            return saved

        inputs = (torch.tensor([2.0]), torch.tensor([9.0]))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        if missing_input:
            hidden, *_ = gm.graph.find_nodes(op="placeholder")
        else:
            (hidden,) = gm.graph.find_nodes(
                op="call_function", target=aten.alias.default
            )
        del hidden.meta["val"]
        reinplace_inplaceable_ops_core(gm.graph)
        self._assert_graph_matches(gm, f, inputs)

    @parametrize("enable_v2", [False, True])
    def test_auto_functionalized_optional_multiple_outputs(self, enable_v2):
        @torch.library.custom_op(
            "_reinplacing::auto_output_rewiring", mutates_args={"optional", "result"}
        )
        def op(
            x: Tensor, optional: Tensor | None, result: Tensor
        ) -> tuple[Tensor, Tensor]:
            if optional is not None:
                optional.zero_()
            result.copy_(x.sin())
            return x.cos(), x.neg()

        @op.register_fake
        def _(x, optional, result):
            return torch.empty_like(x), torch.empty_like(x)

        def f(x):
            out = torch.empty_like(x)
            if enable_v2:
                first, second, updated = auto_functionalized_v2(
                    op._opoverload,
                    x=x,
                    _optional_base_index=None,
                    _result_base_index=0,
                    _all_bases=[out],
                )
            else:
                first, second, _, updated = auto_functionalized(
                    op._opoverload, x=x, optional=None, result=out
                )
            return first, second, updated

        x = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x)
        out = next(n for n in gm.graph.nodes if n.target is aten.empty_like.default)
        hop = auto_functionalized_v2 if enable_v2 else auto_functionalized
        wrapper = next(n for n in gm.graph.nodes if n.target is hop)
        with V.set_fake_mode(detect_fake_mode([out.meta["val"]])):
            reinplace_inplaceable_ops(
                FakeTensorUpdater(gm),
                gm.graph,
                rewire_auto_functionalized_outputs=True,
            )
            self.assertEqual(wrapper.meta["only_clone_these_tensors"], [])
            first, second, updated = gm.graph.output_node().args[0]
            self.assertIs(updated, out)
            self.assertEqual((first.args[1], second.args[1]), (0, 1))
            decompose_auto_functionalized(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(x), (x.cos(), x.neg(), x.sin()))

    @parametrize("enable_v2", [False, True])
    @parametrize("whole_container", [False, True])
    @parametrize("nested_list", [False, True])
    def test_auto_functionalized_container_input_preserves_result(
        self, enable_v2, whole_container, nested_list
    ):
        with torch.library._scoped_library("_reinplacing", "FRAGMENT") as lib:
            if nested_list:
                lib.define("nested_saved_list_(Tensor(a!)[] tensors) -> ()")

                def mutate_list(tensors):
                    for tensor in tensors:
                        tensor.sin_()

                lib.impl("nested_saved_list_", mutate_list, "CompositeExplicitAutograd")
                op = torch.ops._reinplacing.nested_saved_list_.default
            else:
                name = "saved_tuple_alias_"
                lib.define(
                    f"{name}(Tensor(a!) x) -> Tensor(a!)", tags=(torch.Tag.inplace,)
                )
                lib.impl(name, lambda x: x.sin_(), "CompositeExplicitAutograd")
                op = getattr(torch.ops._reinplacing, name).default

            def f(x):
                if nested_list:
                    saved = auto_functionalized(op, tensors=[x])
                    leaf = saved[1][0]
                else:
                    saved = (
                        auto_functionalized_v2(op, _x_base_index=0, _all_bases=[x])
                        if enable_v2
                        else auto_functionalized(op, x=x)
                    )
                    leaf = saved[1]
                later = (
                    auto_functionalized_v2(
                        boo._opoverload, _x_base_index=0, _all_bases=[leaf]
                    )
                    if enable_v2
                    else auto_functionalized(boo._opoverload, x=leaf)
                )
                return saved, later[1]

            inputs = (torch.tensor([1.25]),)
            gm = make_fx(f, tracing_mode="fake")(*inputs)
            saved, later = [
                n
                for n in gm.graph.nodes
                if n.target in (auto_functionalized, auto_functionalized_v2)
            ]
            if nested_list:
                leaf = later.kwargs["_all_bases"][0] if enable_v2 else later.kwargs["x"]
                self.assertIs(leaf.target, operator.getitem)
                self.assertIs(leaf.args[0].target, operator.getitem)
                self.assertIs(leaf.args[0].args[0], saved)
                self.assertIsInstance(leaf.args[0].meta["val"], list)
            if whole_container:
                output = gm.graph.output_node()
                output.update_arg(0, (saved, output.args[0][1]))
                gm.graph.eliminate_dead_code()
            reinplace_inplaceable_ops_core(
                gm.graph, rewire_auto_functionalized_outputs=True
            )
            self.assertEqual(
                later.meta["only_clone_these_tensors"], [0] if enable_v2 else ["x"]
            )
            decompose_auto_functionalized(gm.graph)
            self._assert_graph_matches(gm, f, inputs)

    @parametrize("enable_v2", [False, True])
    def test_auto_functionalized_aliased_original_output(self, enable_v2):
        with torch.library._scoped_library("_reinplacing", "FRAGMENT") as lib:
            lib.define(
                "output_alias_(Tensor(a!) x) -> Tensor(a!)", tags=(torch.Tag.inplace,)
            )
            lib.impl("output_alias_", lambda x: x.sin_(), "CompositeExplicitAutograd")
            op = torch.ops._reinplacing.output_alias_.default

            def f(x):
                out = x.clone()
                if enable_v2:
                    return auto_functionalized_v2(op, _x_base_index=0, _all_bases=[out])
                return auto_functionalized(op, x=out)

            x = torch.randn(3)
            gm = make_fx(f, tracing_mode="fake")(x)
            out = next(n for n in gm.graph.nodes if n.target is aten.clone.default)
            with V.set_fake_mode(detect_fake_mode([out.meta["val"]])):
                reinplace_inplaceable_ops(
                    FakeTensorUpdater(gm),
                    gm.graph,
                    rewire_auto_functionalized_outputs=True,
                )
                first, second = gm.graph.output_node().args[0]
                self.assertEqual(get_node_storage(first), get_node_storage(second))
                decompose_auto_functionalized(gm.graph)
            gm.graph.lint()
            gm.recompile()
            first, second = gm(x)
            self.assertEqual((first, second), (x.sin(), x.sin()))
            self.assertTrue(torch._C._is_alias_of(first, second))

    def test_auto_functionalized_unextracted_list_keeps_clone_elimination(self):
        @torch.library.custom_op(
            "_reinplacing::list_output_rewiring", mutates_args={"results"}
        )
        def op(x: Tensor, results: list[Tensor]) -> None:
            for result in results:
                result.copy_(x.sin())

        @op.register_fake
        def _(x, results):
            return None

        def f(x):
            results = [x.clone(), x.clone()]
            return auto_functionalized(op._opoverload, x=x, results=results)[1]

        x = torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(x)
        wrapper = next(n for n in gm.graph.nodes if n.target is auto_functionalized)
        result = next(
            n for n in wrapper.users if n.target is operator.getitem and n.args[1] == 1
        )
        # Keep the list container instead of its traced tensor extractions.
        gm.graph.output_node().args = (result,)
        gm.graph.eliminate_dead_code()
        with V.set_fake_mode(detect_fake_mode(result.meta["val"])):
            reinplace_inplaceable_ops(
                FakeTensorUpdater(gm),
                gm.graph,
                rewire_auto_functionalized_outputs=True,
            )
            self.assertEqual(wrapper.meta["only_clone_these_tensors"], [])
            decompose_auto_functionalized(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(x), [x.sin(), x.sin()])

    @parametrize("enable_v2", [False, True])
    def test_auto_functionalized_output_rewiring_e2e(self, enable_v2):
        def f(x):
            first = torch.empty_like(x)
            second = torch.empty_like(x)
            sin_cos(x, first, second)
            sin(first, first)
            return first, second

        x = torch.randn(3)
        with inductor_config.patch({"enable_auto_functionalized_v2": enable_v2}):
            compiled = torch.compile(f, fullgraph=True)
            self.assertEqual(compiled(x), (x.sin().sin(), x.cos()))

    @parametrize("disable_decomposition", [False, True])
    def test_auto_functionalized_decomposition_disabled(self, disable_decomposition):
        def f(x):
            out = torch.ones_like(x)
            sin(x, out)
            return out.cos()

        x = torch.tensor([0.1, 0.5, 1.0])
        with inductor_config.patch(
            enable_auto_functionalized_v2=False,
            disabled_passes=(
                "decompose_auto_functionalized" if disable_decomposition else ""
            ),
        ):
            self.assertEqual(torch.compile(f, fullgraph=True)(x), x.sin().cos())

    @parametrize("cutoff_after_gate", [1, 2, 3])
    def test_auto_functionalized_decomposition_bisection(self, cutoff_after_gate):
        calls = 0
        cutoff = None
        decomposition_checks = 0

        def disable_subsystem(backend, subsystem, debug_info=None):
            nonlocal calls, cutoff, decomposition_checks
            if backend != "inductor" or subsystem != "post_grad_passes":
                return False
            calls += 1
            if debug_info() == "decompose_auto_functionalized":
                decomposition_checks += 1
                if cutoff is None:
                    cutoff = calls + cutoff_after_gate
            return cutoff is not None and calls > cutoff

        def f(x):
            out = torch.ones_like(x)
            sin(x, out)
            return out.cos()

        x = torch.tensor([0.1, 0.5, 1.0])
        with (
            inductor_config.patch(enable_auto_functionalized_v2=False),
            mock.patch(
                "torch._inductor.compiler_bisector.CompilerBisector.disable_subsystem",
                side_effect=disable_subsystem,
            ),
        ):
            self.assertEqual(torch.compile(f, fullgraph=True)(x), x.sin().cos())
        self.assertEqual(decomposition_checks, 1)

    @parametrize("post_grad", [False, True])
    @parametrize("enable_v2", [False, True])
    def test_auto_functionalized_without_decomposition(self, enable_v2, post_grad):
        def f(x):
            out = torch.ones_like(x)
            if enable_v2:
                _, updated = auto_functionalized_v2(
                    sin._opoverload, x=x, _result_base_index=0, _all_bases=[out]
                )
            else:
                _, updated = auto_functionalized(sin._opoverload, x=x, result=out)
            return updated.cos()

        x = torch.tensor([0.1, 0.5, 1.0])
        gm = make_fx(f, tracing_mode="fake")(x)
        out = next(n for n in gm.graph.nodes if n.target is aten.ones_like.default)
        with (
            inductor_config.patch(use_post_grad_passes=post_grad),
            V.set_fake_mode(detect_fake_mode([out.meta["val"]])),
        ):
            reinplace_inplaceable_ops(FakeTensorUpdater(gm), gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(gm(x), x.sin().cos())

    def test_view_index_put_should_reinplace_copy_to_base(self):
        def f(input_pos, val, cache):
            cache_view = aten.reshape.default(cache, [4, -1])
            val_view = aten.reshape.default(val, [-1])
            updated = aten.index_put.default(cache_view, [input_pos], val_view)
            updated_base = aten.reshape.default(updated, [4, 3, 4])
            return aten.copy_.default(cache, updated_base)

        input_pos = torch.tensor([1], device=device)
        val = torch.randn(3, 4, device=device)
        cache = torch.randn(4, 3, 4, device=device)

        expected_cache = cache.clone()
        expected = f(input_pos, val, expected_cache)

        gm = make_fx(f, tracing_mode="fake")(input_pos, val, cache)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()

        targets = [node.target for node in gm.graph.nodes]
        self.assertIn(aten.index_put_.default, targets)
        self.assertNotIn(aten.index_put.default, targets)
        self.assertNotIn(aten.copy_.default, targets)

        actual_cache = cache.clone()
        actual = gm(input_pos, val, actual_cache)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_cache, expected_cache)

    def test_view_index_put_keeps_copy_when_later_view_is_live(self):
        def f(input_pos, val, cache):
            cache_view = aten.reshape.default(cache, [4, -1])
            live_view = aten.select.int(cache, 0, 0)
            val_view = aten.reshape.default(val, [-1])
            updated = aten.index_put.default(cache_view, [input_pos], val_view)
            live_use = aten.sin.default(live_view)
            updated_base = aten.reshape.default(updated, [4, 3, 4])
            copied = aten.copy_.default(cache, updated_base)
            return live_use, copied

        input_pos = torch.tensor([1], device=device)
        val = torch.randn(3, 4, device=device)
        cache = torch.randn(4, 3, 4, device=device)

        gm = make_fx(f, tracing_mode="fake")(input_pos, val, cache)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()

        targets = [node.target for node in gm.graph.nodes]
        self.assertIn(aten.index_put.default, targets)
        self.assertIn(aten.copy_.default, targets)
        self.assertNotIn(aten.index_put_.default, targets)

    def test_view_index_put_rejects_non_inverse_copy_back_view(self):
        def f(input_pos, val, cache):
            cache_view = aten.transpose.int(cache, 0, 1)
            updated = aten.index_put.default(cache_view, [input_pos], val)
            copied_view = aten.as_strided.default(updated, [2, 3], [1, 2])
            return aten.copy_.default(cache, copied_view)

        input_pos = torch.tensor([1], device=device)
        val = torch.tensor([[10.0, 20.0]], device=device)
        cache = torch.arange(6, device=device, dtype=torch.float32).reshape(2, 3)

        expected_cache = cache.clone()
        expected = f(input_pos, val, expected_cache)

        gm = make_fx(f, tracing_mode="fake")(input_pos, val, cache)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()

        targets = [node.target for node in gm.graph.nodes]
        self.assertIn(aten.index_put.default, targets)
        self.assertIn(aten.copy_.default, targets)
        self.assertNotIn(aten.index_put_.default, targets)

        actual_cache = cache.clone()
        actual = gm(input_pos, val, actual_cache)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_cache, expected_cache)

    def test_chained_reinplacement_tracks_moved_writer(self):
        class Model(torch.nn.Module):
            def forward(self, x, indices, first_values, second_values, replacement):
                base = x.cos()
                first = base.index_put((indices,), first_values)
                second = first.index_put((indices,), second_values)
                first.copy_(replacement)
                return second

        inputs = (
            torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4),
            torch.tensor([0], device=device),
            torch.full((1, 4), 10.0, device=device),
            torch.full((1, 4), 20.0, device=device),
            torch.full((2, 4), -1.0, device=device),
        )
        model = Model()
        expected_inputs = tuple(value.clone() for value in inputs)
        expected = model(*expected_inputs)
        gm = make_fx(model, tracing_mode="fake")(*inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        gm.recompile()
        targets = [node.target for node in gm.graph.nodes]
        self.assertIn(aten.index_put_.default, targets)
        self.assertIn(aten.index_put.default, targets)
        actual_inputs = tuple(value.clone() for value in inputs)
        self.assertEqual(gm(*actual_inputs), expected)
        self.assertEqual(actual_inputs, expected_inputs)

    def test_input_view_copyback_permission_without_producer_association(self):
        class Model(torch.nn.Module):
            def forward(self, x, indices, values, replacement):
                view = x.view(2, 4)
                updated = view.index_put((indices,), values)
                result = updated.square()
                x.copy_(replacement)
                return result

        model = Model()
        x = torch.arange(8, dtype=torch.float32)
        indices = torch.tensor([0])
        values = torch.full((4,), 10.0)
        replacement = torch.full_like(x, -1.0)
        gm = make_fx(model, tracing_mode="fake")(x, indices, values, replacement)
        reinplace_inplaceable_ops_core(gm.graph)
        targets = [node.target for node in gm.graph.nodes]
        self.assertIn(aten.index_put_.default, targets)
        self.assertNotIn(aten.index_put.default, targets)
        self.assertIn(aten.copy_.default, targets)
        self._assert_graph_matches(gm, model, (x, indices, values, replacement))

    @inductor_config.patch(reinplace_whenever_possible=True)
    @parametrize("removable", [False, True])
    def test_input_view_copyback_preserves_returned_input_view(self, removable):
        def f(x, indices, values):
            updated = x.view(2, 4).index_put((indices,), values)
            source = updated if removable else updated.split(2)[0]
            x.copy_(source.view(8))
            return x.view(2, 4)[0]

        eager_x = torch.arange(8, dtype=torch.float32)
        compiled_x = eager_x.clone()
        indices = torch.tensor([0])
        values = torch.ones(1, 4)
        expected = f(eager_x, indices, values)
        actual = torch.compile(f, fullgraph=True)(compiled_x, indices, values)
        self.assertEqual(compiled_x, eager_x)
        self.assertEqual(actual, expected)
        eager_x.zero_()
        compiled_x.zero_()
        self.assertEqual(actual, expected)

    @parametrize("enable_v2", [False, True])
    def test_input_view_copyback_preserves_mixed_dtype_reader(self, enable_v2):
        def f(x, replacement, values):
            bytes_to_read = x.view(torch.uint8)[8:12]
            view = x[2:3]
            if enable_v2:
                _, updated = auto_functionalized_v2(
                    sin._opoverload,
                    x=values,
                    _result_base_index=0,
                    _all_bases=[view],
                )
            else:
                _, updated = auto_functionalized(sin._opoverload, x=values, result=view)
            old_bytes = bytes_to_read + 1
            snapshot = updated.square()
            x.copy_(replacement)
            return old_bytes, snapshot

        x = torch.arange(8, dtype=torch.int32)
        inputs = (x, torch.full_like(x, 9), torch.zeros(1))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        with V.set_fake_mode(
            detect_fake_mode([n.meta.get("val") for n in gm.graph.nodes])
        ):
            reinplace_inplaceable_ops_core(
                gm.graph, rewire_auto_functionalized_outputs=True
            )
            decompose_auto_functionalized(gm.graph)
        self._assert_graph_matches(gm, f, inputs)

    @parametrize("copyback", ["independent", "retained", "removable"])
    def test_input_view_copyback_preserves_later_result_write(self, copyback):
        def f(x, indices, values, replacement):
            updated = x.view(2, 4).index_put((indices,), values)
            copy_source = replacement
            if copyback == "retained":
                copy_source = updated.split(2)[0].view(8)
            elif copyback == "removable":
                copy_source = updated.view(8)
            x.copy_(copy_source)
            updated.copy_(values.expand_as(updated))
            return x.square()

        inputs = (
            torch.arange(8, dtype=torch.float32),
            torch.tensor([0]),
            torch.ones(1, 4),
            torch.full((8,), 9.0),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        reinplace_inplaceable_ops_core(gm.graph)
        self._assert_graph_matches(gm, f, inputs)

    @parametrize("kind", ["v1", "v2", "removable"])
    def test_input_view_copyback_preserves_retained_result(self, kind):
        from torch._higher_order_ops.effects import (
            _EffectType,
            _register_effectful_op,
            with_effects,
        )

        saved: list[torch.Tensor] = []

        name = f"_reinplacing::retain_view_result_{kind}"

        @torch.library.custom_op(name, mutates_args=())
        def retain(tensor: Tensor) -> None:
            saved.append(tensor)

        @retain.register_fake
        def _(tensor: Tensor) -> None:
            return None

        def f(x, replacement):
            view = x.view(2, 4)
            if kind == "removable":
                updated = view.index_put((torch.tensor([0]),), torch.ones(1, 4))
            elif kind == "v2":
                _, updated = auto_functionalized_v2(
                    boo._opoverload, _all_bases=[view], _x_base_index=0
                )
            else:
                _, updated = auto_functionalized(boo._opoverload, x=view)
            token = aten._make_dep_token.default()
            token, _ = with_effects(token, retain._opoverload, updated)
            torch.ops.prims._sink_tokens.default([token])
            if kind == "removable":
                x.copy_(updated.view(8))
            x.copy_(replacement)
            return x.square()

        handle = _register_effectful_op(retain._opoverload, _EffectType.ORDERED)
        try:
            x = torch.arange(8, dtype=torch.float32)
            inputs = (x, torch.full_like(x, 9))
            gm = make_fx(f, tracing_mode="fake")(*inputs)
            with V.set_fake_mode(
                detect_fake_mode([n.meta.get("val") for n in gm.graph.nodes])
            ):
                reinplace_inplaceable_ops_core(
                    gm.graph, rewire_auto_functionalized_outputs=True
                )
                decompose_auto_functionalized(gm.graph)
            self._assert_graph_matches(gm, f, inputs)
            expected, actual = saved
            self.assertEqual(actual, expected)
        finally:
            handle.destroy()

    @parametrize("alias_source", [False, True])
    def test_input_view_aliased_copyback_keeps_functional(self, alias_source):
        def f(x, indices, values):
            source = x.view_as(x) if alias_source else x
            updated = x.view(2, 4).index_put((indices,), values)
            result = updated.square()
            x.copy_(source)
            return result

        x = torch.arange(8, dtype=torch.float32)
        indices = torch.tensor([0])
        values = torch.full((4,), 10.0)
        gm = make_fx(f, tracing_mode="fake")(x, indices, values)
        reinplace_inplaceable_ops_core(gm.graph)
        targets = [node.target for node in gm.graph.nodes]
        self.assertIn(aten.index_put.default, targets)
        self.assertNotIn(aten.index_put_.default, targets)
        self._assert_graph_matches(gm, f, (x, indices, values))

    # Dynamo canonicalization currently reorders mutating cond ahead of reads.
    # Use its production default to test Inductor's mutation permissions.
    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=False)
    @inductor_config.patch(reinplace_whenever_possible=True)
    @parametrize("predicate", [False, True])
    def test_input_view_conditional_overwrite(self, predicate):
        def f(pred, x, indices, values, replacement):
            updated = x.view(2, 4).index_put((indices,), values)
            result = updated.square()

            def true_fn(t, r):
                t.copy_(r)
                return r.sum()

            def false_fn(t, r):
                return r.sum()

            branch_result = torch.cond(pred, true_fn, false_fn, (x, replacement))
            return result + branch_result

        original = torch.arange(8, dtype=torch.float32)
        indices = torch.tensor([0])
        values = torch.full((4,), 10.0)
        replacement = torch.full_like(original, -1.0)
        # A tensor predicate keeps both branches in the compiled graph.
        pred = torch.tensor(predicate)
        eager_x = original.clone()
        compiled_x = original.clone()
        with torch.no_grad():
            expected = f(pred, eager_x, indices, values, replacement)
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                pred, compiled_x, indices, values, replacement
            )
        self.assertEqual(actual, expected)
        self.assertEqual(compiled_x, eager_x)
        self.assertEqual(compiled_x, replacement if predicate else original)

    @parametrize("rewire_outputs", [False, True])
    @parametrize("live_result", [False, True])
    @parametrize("copy_result_first", [False, True])
    def test_input_view_copyback_preserves_structured_result(
        self, rewire_outputs, live_result, copy_result_first
    ):
        def f(x, replacement):
            _, updated = auto_functionalized(boo._opoverload, x=x.view(2, 4))
            result = updated if live_result else updated.square()
            if copy_result_first:
                x.copy_(updated.view_as(x))
            x.copy_(replacement)
            return result

        x = torch.arange(8, dtype=torch.float32)
        replacement = torch.full_like(x, 9.0)
        gm = make_fx(f, tracing_mode="fake")(x, replacement)
        wrapper = next(n for n in gm.graph.nodes if n.target is auto_functionalized)
        with V.set_fake_mode(
            detect_fake_mode([node.meta.get("val") for node in gm.graph.nodes])
        ):
            reinplace_inplaceable_ops_core(
                gm.graph,
                fake_tensor_updater=FakeTensorUpdater(gm),
                rewire_auto_functionalized_outputs=rewire_outputs,
            )
            # An independent copy may reuse the input only after the updated
            # result's last read. A result returned after that copy needs a clone.
            self.assertEqual(
                wrapper.meta["only_clone_these_tensors"], ["x"] if live_result else []
            )
            decompose_auto_functionalized(gm.graph)
        self._assert_graph_matches(gm, f, (x, replacement))

    @parametrize("rewire_outputs", [False, True])
    def test_input_view_copyback_preserves_live_container(self, rewire_outputs):
        def f(x, replacement):
            result = auto_functionalized(boo._opoverload, x=x.view(2, 4))
            squared = result[1].square()
            x.copy_(replacement)
            return result, squared

        x = torch.arange(8, dtype=torch.float32)
        replacement = torch.full_like(x, 9.0)
        gm = make_fx(f, tracing_mode="fake")(x, replacement)
        (wrapper,) = gm.graph.find_nodes(op="call_function", target=auto_functionalized)
        (squared,) = gm.graph.find_nodes(
            op="call_function", target=aten.pow.Tensor_Scalar
        )
        output = gm.graph.output_node()
        # Preserve a direct tuple use instead of make_fx's flattened getitems.
        output.args = ((wrapper, squared),)
        with V.set_fake_mode(
            detect_fake_mode([node.meta.get("val") for node in gm.graph.nodes])
        ):
            reinplace_inplaceable_ops_core(
                gm.graph,
                fake_tensor_updater=FakeTensorUpdater(gm),
                rewire_auto_functionalized_outputs=rewire_outputs,
            )
            self.assertEqual(wrapper.meta["only_clone_these_tensors"], ["x"])
            decompose_auto_functionalized(gm.graph)
        self._assert_graph_matches(gm, f, (x, replacement))

    @parametrize("stride", [4, 6])
    def test_input_view_copyback_unbacked_stride(self, stride):
        def f(x, indices, values, replacement):
            view = aten.alias.default(x)
            result = aten.index_put.default(view, [indices], values).square()
            x.copy_(replacement)
            return result

        def make_input():
            return torch.empty_strided((2, 4), (stride, 1)).copy_(
                torch.arange(8, dtype=torch.float32).reshape(2, 4)
            )

        inputs = (torch.tensor([0]), torch.full((1, 4), 10.0), torch.full((2, 4), -1.0))
        gm = make_fx(f, tracing_mode="fake")(make_input(), *inputs)
        x, *_ = gm.graph.find_nodes(op="placeholder")
        mode = x.meta["val"].fake_mode
        with mode:
            stride_var = mode.shape_env.create_unbacked_symint()
            x_val = torch.empty_strided((2, 4), (stride_var, 1))
        for target in (aten.alias.default, aten.copy_.default):
            (alias,) = gm.graph.find_nodes(op="call_function", target=target)
            alias.meta["val"] = x_val
        x.meta["val"] = x_val

        # The unbacked stride cannot prove this input is contiguous.
        (candidate,) = gm.graph.find_nodes(
            op="call_function", target=aten.index_put.default
        )
        reinplace_inplaceable_ops_core(gm.graph)
        self.assertIs(candidate.target, aten.index_put.default)
        gm.graph.lint()
        gm.recompile()
        expected_x, actual_x = make_input(), make_input()
        self.assertEqual(gm(actual_x, *inputs), f(expected_x, *inputs))
        self.assertEqual(actual_x, expected_x)

    def test_counters_functionalize_old(self):
        ReinplaceCounters.clear()

        def f(x):
            out = torch.empty_like(x)
            _, new_out = auto_functionalized(sin._opoverload, x=x, result=out)
            y = out * new_out
            return new_out, y

        x = torch.randn(3, device=device)
        gm = make_fx(f, tracing_mode="fake")(x)
        reinplace_inplaceable_ops_core(gm.graph)

        # We shouldn't have been able to reinplace `out` because it was used after
        # auto_functionalized. Note that this usually doesn't happen in practice;
        # we're artificially creating this example to test the counter.
        # IF THIS NUMBER GOES TO ZERO, PLEASE FIND ANOTHER EXAMPLE
        self.assertEqual(num_reinplacing_failures(), 1)
        self.assertEqual(miss_inplaced_bytes(), 12)

    def test_counters_functionalize_v2(self):
        ReinplaceCounters.clear()

        def f(x):
            out = torch.empty_like(x)
            _, new_out = auto_functionalized_v2(
                sin._opoverload,
                x=x,
                _result_base_index=0,
                _result_size=(3,),
                _result_stride=(1,),
                _result_storage_offset=0,
                _all_bases=[out],
            )
            y = out * new_out
            return new_out, y

        x = torch.randn(3, device=device)
        gm = make_fx(f, tracing_mode="fake")(x)
        reinplace_inplaceable_ops_core(gm.graph)

        # We shouldn't have been able to reinplace `out` because it was used after
        # auto_functionalized. Note that this usually doesn't happen in practice;
        # we're artificially creating this example to test the counter.
        # IF THIS NUMBER GOES TO ZERO, PLEASE FIND ANOTHER EXAMPLE
        self.assertEqual(num_reinplacing_failures(), 1)

    def get_not_inplaced_count(self, graph):
        counter = 0
        auto_functionalized_found = False
        for node in graph.nodes:
            if (node.target == torch.ops.higher_order.auto_functionalized) or (
                node.target == torch.ops.higher_order.auto_functionalized_v2
            ):
                auto_functionalized_found = True
                counter += len(node.meta["only_clone_these_tensors"])
        if not auto_functionalized_found:
            raise AssertionError
        return counter

    def test_view_inplaced_functionalize_v2(self):
        def f(arg0_1):
            torch.ops.aten.select.int(arg0_1, 0, 0)
            auto_functionalized = auto_functionalized_v2(
                torch.ops.test_view.boo.default,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            getitem_1 = auto_functionalized[1]
            torch.ops.aten.copy_.default(arg0_1, getitem_1)
            return ()

        x1 = torch.randn(3, device=device)
        gm = make_fx(f, tracing_mode="fake")(x1)
        reinplace_inplaceable_ops_core(gm.graph)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 0)

    # introduce a view another_view that is used `after` the copy
    def test_view_inplaced2_functionalize_v2(self):
        def f(arg0_1):
            _select = torch.ops.aten.select.int(arg0_1, 0, 0)
            another_view = arg0_1[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.test_view.boo.default,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            getitem_1 = auto_functionalized[1]
            _copy = torch.ops.aten.copy_.default(arg0_1, getitem_1)
            return another_view

        x1 = torch.randn(3, device=device)
        gm = make_fx(f, tracing_mode="fake")(x1)
        reinplace_inplaceable_ops_core(gm.graph)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 0)

    # introduce a view another_view that is used `before` the copy
    def test_views_not_inplaced_functionalize_v2(self):
        def f(arg0_1):
            _select = torch.ops.aten.select.int(arg0_1, 0, 0)
            another_view = arg0_1[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.test_view.boo.default,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            getitem_1 = auto_functionalized[1]
            use_another_view = another_view * 10
            _copy = torch.ops.aten.copy_.default(arg0_1, getitem_1)
            return use_another_view

        x1 = torch.randn(3, device=device)
        gm = make_fx(f, tracing_mode="fake")(x1)
        reinplace_inplaceable_ops_core(gm.graph)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 1)

    # a view over input without copy node, inplace not allowed
    def test_views_not_inplaced2_functionalize_v2(self):
        def f(arg0_1):
            _select = torch.ops.aten.select.int(arg0_1, 0, 0)
            _another_view = arg0_1[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.test_view.boo.default,
                _x_base_index=0,
                _x_size=(3,),
                _x_stride=(1,),
                _x_storage_offset=0,
                _all_bases=[arg0_1],
            )
            _getitem_1 = auto_functionalized[1]
            return

        x1 = torch.randn(3, device=device)
        gm = make_fx(f, tracing_mode="fake")(x1)
        reinplace_inplaceable_ops_core(gm.graph)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 1)

    # no copy nodes, view over local, with a use for another view
    def test_views_not_inplaced3_functionalize_v2(self):
        def f(arg0_1):
            a = torch.ones(10)
            another_view = a[2]
            auto_functionalized = auto_functionalized_v2(
                torch.ops.test_view.boo.default,
                _x_base_index=0,
                _x_size=(),
                _x_stride=(),
                _x_storage_offset=0,
                _all_bases=[a],
            )
            _getitem_1 = auto_functionalized[1]
            return another_view

        x1 = torch.randn(3, device=device)
        gm = make_fx(f, tracing_mode="fake")(x1)
        reinplace_inplaceable_ops_core(gm.graph)

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 1)

    def _count_copies(self, graph):
        return sum(node.target is aten.copy_.default for node in graph.nodes)

    @parametrize("enable_v2", [False, True])
    @parametrize("decompose", [False, True])
    def test_copy_back_after_reinplace(self, enable_v2, decompose):
        def f(x):
            if enable_v2:
                af = auto_functionalized_v2(
                    torch.ops.test_view.boo.default, _x_base_index=0, _all_bases=[x]
                )
            else:
                af = auto_functionalized(torch.ops.test_view.boo.default, x=x)
            aten.copy_.default(x, af[1])
            return ()

        x = torch.tensor([0.0, 0.5, 1.0])
        gm = make_fx(f, tracing_mode="fake")(x)
        self.assertEqual(self._count_copies(gm.graph), 1)
        reinplace_inplaceable_ops_core(
            gm.graph, rewire_auto_functionalized_outputs=decompose
        )
        self.assertEqual(self.get_not_inplaced_count(gm.graph), 0)
        self.assertEqual(self._count_copies(gm.graph), 0 if decompose else 1)
        if decompose:
            with V.set_fake_mode(
                detect_fake_mode(next(iter(gm.graph.nodes)).meta["val"])
            ):
                decompose_auto_functionalized(gm.graph)
        gm.graph.lint()
        gm.recompile()
        actual = x.clone()
        gm(actual)
        self.assertEqual(actual, x.sin())

    @parametrize("enable_v2", [False, True])
    def test_copy_back_after_earlier_reinplace(self, enable_v2):
        def f(x, indices, values):
            updated = aten.index_put.default(x, [indices], values)
            x.copy_(updated)
            op = torch.ops.test_view.boo.default
            if enable_v2:
                af = auto_functionalized_v2(op, _x_base_index=0, _all_bases=[updated])
            else:
                af = auto_functionalized(op, x=updated)
            x.copy_(af[1])
            return ()

        x = torch.tensor([0.0, 0.5, 1.0])
        indices, values = torch.tensor([1]), torch.tensor([2.0])
        gm = make_fx(f, tracing_mode="fake")(x, indices, values)
        first_copy = next(n for n in gm.graph.nodes if n.target is aten.copy_.default)
        first_copy.replace_all_uses_with(first_copy.args[0])
        reinplace_inplaceable_ops_core(
            gm.graph, rewire_auto_functionalized_outputs=True
        )
        self.assertEqual(self.get_not_inplaced_count(gm.graph), 0)
        self.assertEqual(self._count_copies(gm.graph), 0)
        with V.set_fake_mode(detect_fake_mode(next(iter(gm.graph.nodes)).meta["val"])):
            decompose_auto_functionalized(gm.graph)
        gm.graph.lint()
        gm.recompile()
        expected = x.clone()
        f(expected, indices, values)
        gm(x, indices, values)
        self.assertEqual(x, expected)

    def test_copy_back_removed_for_each_base_functionalize_v2(self):
        def f(x, y):
            af = auto_functionalized_v2(
                torch.ops._reinplacing.sin_cos.default,
                x=x.clone(),
                _out_sin_base_index=0,
                _out_cos_base_index=1,
                _all_bases=[x, y],
            )
            aten.copy_.default(x, af[1])
            aten.copy_.default(y, af[2])
            return ()

        x, y = (torch.randn(3) for _ in range(2))
        gm = make_fx(f, tracing_mode="fake")(x, y)
        reinplace_inplaceable_ops_core(
            gm.graph, rewire_auto_functionalized_outputs=True
        )
        gm.graph.lint()

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 0)
        self.assertEqual(self._count_copies(gm.graph), 0)

    @parametrize("enable_v2", [False, True])
    def test_copy_back_of_repeated_input(self, enable_v2):
        def f(inp, x):
            op = torch.ops._reinplacing.sin_cos.default
            if enable_v2:
                af = auto_functionalized_v2(
                    op,
                    x=inp,
                    _out_sin_base_index=0,
                    _out_cos_base_index=1,
                    _all_bases=[x, x],
                )
            else:
                af = auto_functionalized(op, x=inp, out_sin=x, out_cos=x)
            aten.copy_.default(x, af[2])
            return ()

        inp, x = torch.randn(3), torch.randn(3)
        gm = make_fx(f, tracing_mode="fake")(inp, x)
        reinplace_inplaceable_ops_core(
            gm.graph, rewire_auto_functionalized_outputs=True
        )
        not_inplaced = self.get_not_inplaced_count(gm.graph)
        copies = self._count_copies(gm.graph)
        with V.set_fake_mode(detect_fake_mode(next(iter(gm.graph.nodes)).meta["val"])):
            decompose_auto_functionalized(gm.graph)
        gm.graph.lint()
        gm.recompile()
        gm(inp, x)
        self.assertEqual(x, inp.cos())
        # v1 writes out_cos into x, so copying its result back is a self-copy.
        # v2 clones both bases because x appears twice in _all_bases.
        self.assertEqual(not_inplaced, 2 if enable_v2 else 1)
        self.assertEqual(copies, 1 if enable_v2 else 0)

    def test_copy_back_of_other_base_kept_functionalize_v2(self):
        # x is reinplaced, but this copy_ writes y's updated value into it,
        # so it must stay.
        def f(x, y):
            af = auto_functionalized_v2(
                torch.ops._reinplacing.sin_cos.default,
                x=x.clone(),
                _out_sin_base_index=0,
                _out_cos_base_index=1,
                _all_bases=[x, y],
            )
            aten.copy_.default(x, af[2])
            return ()

        x, y = (torch.randn(3) for _ in range(2))
        gm = make_fx(f, tracing_mode="fake")(x, y)
        reinplace_inplaceable_ops_core(
            gm.graph, rewire_auto_functionalized_outputs=True
        )
        gm.graph.lint()

        self.assertEqual(self.get_not_inplaced_count(gm.graph), 1)
        self.assertEqual(self._count_copies(gm.graph), 1)

    def test_multi_output_intermediate(self):
        for requires_grad in [False, True]:
            for enable_v2 in [False, True]:
                with inductor_config.patch(
                    {"enable_auto_functionalized_v2": enable_v2}
                ):
                    ReinplaceCounters.clear()

                    def f(x):
                        out1 = torch.empty_like(x)
                        out2 = torch.empty_like(x)
                        sin_cos(x, out1, out2)
                        return out1, out2, x**2

                    x = torch.randn(3, device=device, requires_grad=requires_grad)
                    res1, res2, _ = torch.compile(f)(x)
                    self.assertEqual(res1, x.sin())
                    self.assertEqual(res2, x.cos())
                    self.assertEqual(num_reinplacing_failures(), 0)

    def test_multiple_mutations(self):
        ReinplaceCounters.clear()

        def f(x, out):
            sin(x, out)
            sin(out, out)
            sin(out, out)
            return out

        x = torch.randn(3, device=device)
        out = torch.randn(3, device=device)
        result = torch.compile(f)(x, out)
        self.assertEqual(result, x.sin().sin().sin())
        self.assertEqual(result, out)
        self.assertEqual(num_reinplacing_failures(), 0)

    def test_multiple_intermediate(self):
        ReinplaceCounters.clear()

        def f(x):
            out = torch.empty_like(x)
            sin(x, out)
            sin(out, out)
            sin(out, out)
            return out

        x = torch.randn(3, device=device)
        result = torch.compile(f)(x)
        self.assertEqual(result, x.sin().sin().sin())
        self.assertEqual(num_reinplacing_failures(), 0)

    def test_lists_functionalize_v2(self):
        with inductor_config.patch({"enable_auto_functionalized_v2": True}):

            @torch.library.custom_op("mylib::mutate_op", mutates_args={"y"})
            def mutate_op(y: list[Tensor]) -> None:
                y[0].add_(2)
                y[1].add_(3)

            @torch.compile(fullgraph=True, dynamic=False, backend="inductor")
            def f(b):
                mutate_op([b[0], b[1]])

            x1 = torch.tensor([0.3, 0.4], device=device)
            log_stream, ctx = logs_to_string(
                "torch._inductor.compile_fx", "post_grad_graphs"
            )
            with ctx():
                torch.compile(f, backend="inductor", fullgraph=True)(x1)
            post_grad_graphs = "\n".join(
                log_stream.getvalue().strip().split("\n")[3:]
            ).strip()

            # We can inplace the base y. no clones emitted.
            self.assertEqual(num_reinplacing_failures(), 0)
            self.assertEqual(miss_inplaced_bytes(), 0)
            self.assertEqual(post_grad_graphs.count("aten.clone"), 0)

    def test_lists_old_functionalize(self):
        with inductor_config.patch({"enable_auto_functionalized_v2": False}):

            @torch.library.custom_op("mylib::mutate_op", mutates_args={"y"})
            def mutate_op(y: list[Tensor]) -> None:
                y[0].add_(2)
                y[1].add_(3)

            @torch.compile(fullgraph=True, dynamic=False, backend="inductor")
            def f(b):
                mutate_op([b[0], b[1]])

            x1 = torch.tensor([0.3, 0.4], device=device)
            log_stream, ctx = logs_to_string(
                "torch._inductor.compile_fx", "post_grad_graphs"
            )
            with ctx():
                torch.compile(f, backend="inductor", fullgraph=True)(x1)
            post_grad_graphs = "\n".join(
                log_stream.getvalue().strip().split("\n")[3:]
            ).strip()

            # Can't reinplace on views yet (1 for the "entire list" failing to reinplace)
            self.assertEqual(num_reinplacing_failures(), 1)
            self.assertEqual(miss_inplaced_bytes(), 8)

            # Both list inputs failed to reinplace. So we should have emitted clones for them.
            self.assertEqual(post_grad_graphs.count("aten.clone"), 2)

    @parametrize("reinplace_whenever_possible", [False, True])
    def test_scatter_reinplace_whenever_possible(self, reinplace_whenever_possible):
        def f(x, value):
            base = x.sin()
            updated = aten.select_scatter.default(base, value, 0, 1)
            return updated.cos()

        inputs = (torch.randn(2, 4), torch.randn(4))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        fake_mode = detect_fake_mode([node.meta.get("val") for node in gm.graph.nodes])
        with (
            inductor_config.patch(
                reinplace_whenever_possible=reinplace_whenever_possible
            ),
            V.set_fake_mode(fake_mode),
        ):
            reinplace_inplaceable_ops(FakeTensorUpdater(gm), gm.graph)
        gm.graph.lint()
        gm.recompile()

        targets = [node.target for node in gm.graph.nodes]
        if reinplace_whenever_possible:
            self.assertIn(aten.copy_.default, targets)
            self.assertNotIn(aten.select_scatter.default, targets)
        else:
            self.assertIn(aten.select_scatter.default, targets)
            self.assertNotIn(aten.copy_.default, targets)
        self.assertEqual(gm(*inputs), f(*inputs))

    @parametrize("enabled", [False, True])
    @parametrize("e2e", [False, True])
    @parametrize("return_view", [False, True])
    def test_chained_scatter_preserves_last_result(self, enabled, e2e, return_view):
        class Model(torch.nn.Module):
            def forward(self, x, first_value, second_value, replacement):
                first = x.select_scatter(first_value, 0, 0)
                second = first.select_scatter(second_value, 0, 1)
                x.copy_(replacement)
                return second[:, 1:] if return_view else second

        model = Model()
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4).clone()
        inputs = (
            torch.full((4,), 10.0),
            torch.full((4,), 20.0),
            torch.full_like(x, -1.0),
        )
        expected_input = x.clone()
        expected = model(expected_input, *inputs)
        actual_input = x.clone()
        with inductor_config.patch(reinplace_whenever_possible=enabled):
            if e2e:
                compiled = torch.compile(model, fullgraph=True)
            else:
                compiled = make_fx(model, tracing_mode="fake")(x, *inputs)
                fake_mode = detect_fake_mode(
                    [node.meta.get("val") for node in compiled.graph.nodes]
                )
                with V.set_fake_mode(fake_mode):
                    reinplace_inplaceable_ops(
                        FakeTensorUpdater(compiled), compiled.graph
                    )
                compiled.graph.lint()
                compiled.recompile()
                targets = [node.target for node in compiled.graph.nodes]
                self.assertEqual(
                    targets.count(aten.select_scatter.default), 1 if enabled else 2
                )
            actual = compiled(actual_input, *inputs)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_input, expected_input)

    @unittest.skipIf(
        not torch.distributed.is_available(), "distributed support required"
    )
    @parametrize("enabled", [False, True])
    @parametrize("auto_select", [False, True])
    @parametrize("keep_input_live", [False, True])
    @parametrize("symmetric_memory", [False, True])
    def test_all_reduce_reinplace_whenever_possible(
        self, enabled, auto_select, keep_input_live, symmetric_memory
    ):
        def f(x):
            base = x.sin()
            updated = torch.ops._c10d_functional.all_reduce.default(
                base, "sum", "test_group"
            )
            return (updated, base) if keep_input_live else updated

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4))
        with (
            inductor_config.patch(
                reinplace_whenever_possible=enabled,
                **{"_collective.auto_select": auto_select},
            ),
            torch.distributed._symmetric_memory._test_mode(
                group_names={"test_group"} if symmetric_memory else set(),
            ),
        ):
            reinplace_inplaceable_ops_core(gm.graph)
        gm.graph.lint()
        targets = [node.target for node in gm.graph.nodes]
        should_mutate = not keep_input_live and (
            not auto_select or not symmetric_memory
        )
        self.assertEqual(
            torch.ops._c10d_functional.all_reduce_.default in targets, should_mutate
        )
        self.assertEqual(
            torch.ops._c10d_functional.all_reduce.default in targets, not should_mutate
        )

    @unittest.skipIf(not dist.is_available(), "distributed is not available")
    @parametrize("second_collective", [("sum", "dp"), ("max", "tp")])
    def test_aggressive_all_reduce_preserves_wait(self, second_collective):
        reduce_op, group_name = second_collective

        def f(x):
            first = torch.ops._c10d_functional.all_reduce(x.sin(), "sum", "tp")
            first = torch.ops._c10d_functional.wait_tensor(first)
            second = torch.ops._c10d_functional.all_reduce(first, reduce_op, group_name)
            return torch.ops._c10d_functional.wait_tensor(second)

        x = torch.randn(4)
        gm = make_fx(f, tracing_mode="fake")(x)
        fake_mode = detect_fake_mode([n.meta.get("val") for n in gm.graph.nodes])
        with (
            inductor_config.patch(
                reinplace_whenever_possible=True,
                **{"_collective.auto_select": True},
            ),
            torch.distributed._symmetric_memory._test_mode(group_names={"tp"}),
            V.set_fake_mode(fake_mode),
        ):
            reinplace_inplaceable_ops_core(gm.graph)
            gm.graph.lint()
            graph = GraphLowering(gm, example_inputs=[x])
            with (
                V.set_graph_handler(graph),
                mock.patch.object(
                    comm_lowering,
                    "_one_shot_all_reduce",
                    side_effect=lambda inp, *args: lowering.clone(inp),
                ),
            ):
                graph.run(x)
            waits = [op for op in graph.operations if isinstance(op, ir._WaitKernel)]
            self.assertEqual(len(waits), 2)

    def test_generalized_scatter(self):
        # This is an integration test for the reinplacing pass.
        def fn(x_1):
            a = torch.ones([2, 3])
            c = torch.ones(2)
            a[:, 0].copy_(c)

            d = a.clone()
            e = torch.ops.aten.as_strided.default(d, [2], [3], 0)
            f = e.clone()

            g = torch.zeros(2)
            e.copy_(g)

            h = torch.zeros(2, 3)
            h[:, 0].copy_(f)

            add_1 = d + h
            return add_1

        x = torch.randn(2, 3)
        expected = fn(x)
        result = torch.compile(fn, fullgraph=True, backend="inductor")(x)
        self.assertEqual(result, expected)

    def _compile_and_count_scatters(self, fn, *args):
        log_stream, ctx = logs_to_string(
            "torch._inductor.compile_fx", "post_grad_graphs"
        )
        with inductor_config.patch(enable_auto_functionalized_v2=True), ctx():
            torch._dynamo.reset()
            actual = torch.compile(fn)(*args)
        self.assertEqual(actual, fn(*args))
        graphs = log_stream.getvalue()
        self.assertIn("AFTER POST GRAD", graphs)
        return graphs.count("aten.slice_scatter")

    def test_reinplace_mutated_base_scatter(self):
        # A custom op writes three disjoint views of a fresh buffer, a separate
        # write fills the fourth, and a GEMM consumes the whole buffer. The head
        # write must become an in-place copy_ into the op's updated base, not a
        # functional slice_scatter that copies the whole buffer.
        x = torch.randn(16, 8, device=device)
        weight = torch.randn(32, 8, device=device)
        self.assertEqual(
            self._compile_and_count_scatters(mutated_base_scatter, x, weight), 0
        )
        self.assertEqual(counters["inductor"]["reinplace_mutated_base_scatter"], 1)

    def test_reinplace_mutated_base_scatter_after_copy_back(self):
        # The same pattern with the op's results copied onto themselves.
        # remove_noop_ops drops the identity scatters, then the head write is
        # reinplaced.
        x = torch.randn(16, 8, device=device)
        weight = torch.randn(32, 8, device=device)
        self.assertEqual(
            self._compile_and_count_scatters(
                mutated_base_scatter_with_copy_back, x, weight
            ),
            0,
        )
        self.assertEqual(counters["inductor"]["reinplace_mutated_base_scatter"], 1)

    @parametrize("writes", ["one_op", "two_ops", "index_put_then_op"])
    def test_no_reinplace_into_mutated_graph_input(self, writes):
        # The graph input is written in place before the op, by the op itself,
        # by a chain of two op calls, or by index_put_. Once those writes are
        # reinplaced, the op's updated base is the input itself, and the later
        # x.copy_(y) overwrites it, so writing the scatter into that base would
        # make the returned s alias x and read back y.
        def f(x, a, src, y):
            if writes == "index_put_then_op":
                x.index_put_((torch.tensor([0], device=x.device),), a[:1])
            sin(a, x)
            if writes == "two_ops":
                sin(a, x)
            s = x.clone()
            s[:, :8] = src
            x.copy_(y)
            return s

        args = [torch.randn(4, 16, device=device) for _ in range(2)]
        args += [torch.randn(4, 8, device=device), torch.randn(4, 16, device=device)]
        x_ref, x_compiled = args[0].clone(), args[0].clone()
        expected = f(x_ref, *args[1:])
        log_stream, ctx = logs_to_string(
            "torch._inductor.compile_fx", "post_grad_graphs"
        )
        with inductor_config.patch(enable_auto_functionalized_v2=True), ctx():
            torch._dynamo.reset()
            actual = torch.compile(f)(x_compiled, *args[1:])
        self.assertEqual(actual, expected)
        self.assertEqual(x_compiled, x_ref)
        # The scatter is kept functional.
        graphs = log_stream.getvalue()
        self.assertIn("AFTER POST GRAD", graphs)
        self.assertEqual(graphs.count("aten.slice_scatter"), 1)
        self.assertNotEqual(
            actual.untyped_storage().data_ptr(),
            x_compiled.untyped_storage().data_ptr(),
        )
        self.assertEqual(counters["inductor"]["reinplace_mutated_base_scatter"], 0)

    def test_is_auto_functionalized_v2_base(self):
        from torch._inductor.fx_passes.reinplace import _is_auto_functionalized_v2_base

        def f(x):
            out = torch.empty(3)
            ret, new_out = auto_functionalized_v2(
                sin_and_return_cos._opoverload,
                x=x,
                _out_base_index=0,
                _out_size=(3,),
                _out_stride=(1,),
                _out_storage_offset=0,
                _all_bases=[out],
            )
            _, v1_out = auto_functionalized(sin._opoverload, x=x, result=out)
            return ret * 2, new_out * 3, v1_out * 4

        gm = make_fx(f, tracing_mode="fake")(torch.randn(3))
        muls = [n for n in gm.graph.nodes if n.target is aten.mul.Tensor]
        ret, new_out, v1_out = (mul.args[0] for mul in muls)
        # Only the updated base qualifies: not the op's own return value, not a
        # v1 output, and not a consumer of the base.
        self.assertTrue(_is_auto_functionalized_v2_base(new_out))
        self.assertFalse(_is_auto_functionalized_v2_base(ret))
        self.assertFalse(_is_auto_functionalized_v2_base(v1_out))
        self.assertFalse(_is_auto_functionalized_v2_base(muls[1]))
        # Once the op's outputs are rewired, the scatter sees the fresh buffer
        # itself. It qualifies only after the op is reinplaced into it.
        (empty,) = [n for n in gm.graph.nodes if n.target is aten.empty.memory_format]
        (af,) = [
            n
            for n in gm.graph.nodes
            if n.target is torch.ops.higher_order.auto_functionalized_v2
        ]
        self.assertFalse(_is_auto_functionalized_v2_base(empty))
        af.meta["only_clone_these_tensors"] = [0]
        self.assertFalse(_is_auto_functionalized_v2_base(empty))
        af.meta["only_clone_these_tensors"] = []
        self.assertTrue(_is_auto_functionalized_v2_base(empty))

        # A base that is a graph input does not qualify either.
        def g(x, out):
            _, new_out = auto_functionalized_v2(
                sin._opoverload,
                x=x,
                _result_base_index=0,
                _result_size=(3,),
                _result_stride=(1,),
                _result_storage_offset=0,
                _all_bases=[out],
            )
            return new_out * 2

        gm = make_fx(g, tracing_mode="fake")(torch.randn(3), torch.randn(3))
        (mul,) = [n for n in gm.graph.nodes if n.target is aten.mul.Tensor]
        self.assertFalse(_is_auto_functionalized_v2_base(mul.args[0]))
        (af,) = [
            n
            for n in gm.graph.nodes
            if n.target is torch.ops.higher_order.auto_functionalized_v2
        ]
        af.meta["only_clone_these_tensors"] = []
        out = af.kwargs["_all_bases"][0]
        self.assertFalse(_is_auto_functionalized_v2_base(out))

        # Nor does the updated base of a second op whose base is the updated
        # base of a first op on a graph input; a fresh buffer at the end of the
        # same chain does.
        def chain(x, out):
            for _ in range(2):
                _, out = auto_functionalized_v2(
                    sin._opoverload,
                    x=x,
                    _result_base_index=0,
                    _result_size=(3,),
                    _result_stride=(1,),
                    _result_storage_offset=0,
                    _all_bases=[out],
                )
            return out * 2

        def chain_from_input(x, out):
            return chain(x, out)

        def chain_from_fresh(x):
            return chain(x, torch.empty(3))

        for fn, args, expected in (
            (chain_from_input, (torch.randn(3), torch.randn(3)), False),
            (chain_from_fresh, (torch.randn(3),), True),
        ):
            gm = make_fx(fn, tracing_mode="fake")(*args)
            (mul,) = [n for n in gm.graph.nodes if n.target is aten.mul.Tensor]
            self.assertEqual(_is_auto_functionalized_v2_base(mul.args[0]), expected)

    def test_training_grad_through_mutating_custom_op(self):
        # The same pattern in a custom backward: the reinplace fires and the
        # gradients are bit-identical to eager.
        w = 8

        class Ragged(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q):
                ctx.ww = q.shape[1]
                return q * 2

            @staticmethod
            def backward(ctx, grad):
                ww = ctx.ww
                weight = (
                    torch.arange(
                        4 * ww * ww, dtype=grad.dtype, device=grad.device
                    ).reshape(4 * ww, ww)
                    * 0.01
                )
                return mutated_base_scatter(grad, weight)

        r = torch.randn(16, w, device=device)

        def step(q):
            return (Ragged.apply(q) * r).sum()

        seed = torch.randn(16, w, device=device)
        q_ref = seed.clone().detach().requires_grad_(True)
        step(q_ref).backward()

        with inductor_config.patch(enable_auto_functionalized_v2=True):
            torch._dynamo.reset()
            q = seed.clone().detach().requires_grad_(True)
            torch.compile(step)(q).backward()
        self.assertEqual(q.grad, q_ref.grad, atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["reinplace_mutated_base_scatter"], 1)

    @parametrize(
        "factory_op",
        [
            subtest(torch.ones_like, name="ones_like"),
            subtest(torch.empty_like, name="empty_like"),
        ],
    )
    @parametrize(
        "sin_op",
        [
            subtest(sin, name="sin_op"),
            subtest(sin_triton, name="sin_triton"),
        ],
    )
    def test_partitioner_recomputes_factory(self, factory_op, sin_op):
        class MySin(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                out = factory_op(x)
                sin_op(x, out)
                ctx.save_for_backward(out)
                return out

            @staticmethod
            def backward(ctx, grad):
                (saved,) = ctx.saved_tensors
                out = factory_op(grad)
                sin_op(saved, out)
                return out

        @torch.compile(backend="inductor")
        def f(x):
            return MySin.apply(x)

        x = torch.randn(3, requires_grad=True, device=device)
        f(x)
        self.assertEqual(num_reinplacing_failures(), 0)

    def test_with_effects_metadata_refresh_unbacked_symbols(self):
        from torch._higher_order_ops.effects import with_effects

        def f(x, y):
            token = torch.ops.aten._make_dep_token()
            return with_effects(token, aten.nonzero.default, x)[1]

        gm = make_fx(f, tracing_mode="symbolic")(
            torch.ones(3, device=device), torch.ones(4, device=device)
        )
        updater = FakeTensorUpdater(gm)
        wrapped = next(
            node
            for node in gm.graph.nodes
            if node.target is torch.ops.higher_order.with_effects
        )
        original_bindings = wrapped.meta.get("unbacked_bindings")
        other_input = list(gm.graph.find_nodes(op="placeholder"))[1]
        wrapped.update_arg(2, other_input)
        fake_mode = detect_fake_mode([node.meta.get("val") for node in gm.graph.nodes])
        with V.set_fake_mode(fake_mode):
            updater.incremental_update()
            self.assertEqual(updater.incremental_update(), 0)
        self.assertEqual(wrapped.meta.get("unbacked_bindings"), original_bindings)
        self.assertEqual(fake_mode.shape_env.pending_fresh_unbacked_symbols, [])
        gm.graph.lint()

    @parametrize("refresh", ["full", "reinplace"])
    def test_with_effects_index_put_alias_metadata(self, refresh):
        from torch._higher_order_ops.effects import with_effects

        def f(x, indices, values):
            base = x.cos()
            token = aten._make_dep_token.default()
            token, result = with_effects(
                token, aten.index_put.default, base, [indices], values
            )
            return (result.view(-1),)

        inputs = (
            torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4),
            torch.tensor([0], device=device),
            torch.full((1, 4), 10.0, device=device),
        )
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        wrapped = next(n for n in gm.graph.nodes if n.target is with_effects)
        base = wrapped.args[2]
        view = next(n for n in gm.graph.nodes if n.target is aten.view.default)
        token = next(
            n for n in wrapped.users if n.target is operator.getitem and n.args[1] == 0
        )
        self.assertNotEqual(
            wrapped.meta["val"][1].untyped_storage()._cdata, get_node_storage(base)
        )
        updater = FakeTensorUpdater(gm)
        if refresh == "reinplace":
            reinplace_inplaceable_ops_core(gm.graph)
            self.assertIs(view.args[0], base)
        else:
            wrapped.update_arg(1, aten.index_put_.default)
        with V.set_fake_mode(detect_fake_mode([base.meta["val"]])):
            updater.incremental_update()
        self.assertIs(wrapped.args[1], aten.index_put_.default)
        self.assertTrue(is_fake_tensor(wrapped.meta["val"][0]))
        self.assertTrue(is_fake_tensor(wrapped.meta["val"][1]))
        self.assertEqual(
            wrapped.meta["val"][1].untyped_storage()._cdata, get_node_storage(base)
        )
        self.assertEqual(get_node_storage(view), get_node_storage(base))
        self.assertEqual(token.meta["val"].shape, wrapped.meta["val"][0].shape)
        with V.set_fake_mode(detect_fake_mode([base.meta["val"]])):
            self.assertEqual(updater.incremental_update(), 0)
        gm.graph.lint()

    def test_with_effects_index_put_compilation(self):
        from torch._higher_order_ops.effects import with_effects

        def f(x, indices, values):
            base = x.cos()
            token = aten._make_dep_token.default()
            token, result = with_effects(
                token, aten.index_put.default, base, [indices], values
            )
            return (result.view(-1),)

        inputs = (
            torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4),
            torch.tensor([1], device=device),
            torch.full((1, 4), 10.0, device=device),
        )
        original_inputs = tuple(x.clone() for x in inputs)
        expected = f(*inputs)
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        wrapped = next(n for n in gm.graph.nodes if n.target is with_effects)
        compiled = compile_fx_inner(gm, inputs)
        self.assertIs(wrapped.args[1], aten.index_put_.default)
        self.assertEqual(compiled(list(inputs)), expected)
        self.assertEqual(inputs, original_inputs)

    @parametrize("num_tensors", [1, 2])
    def test_with_effects_reinplacement_preserves_unextracted_list(self, num_tensors):
        from torch._higher_order_ops.effects import with_effects
        from torch._inductor.fx_passes.reinplace import inplaceable_ops, InplaceableOp

        def f(*inputs):
            token = aten._make_dep_token.default()
            return with_effects(
                token, list_sin._opoverload, [x.clone() for x in inputs]
            )[1]

        inputs = tuple(torch.randn(8, device=device) for _ in range(num_tensors))
        gm = make_fx(f, tracing_mode="fake")(*inputs)
        wrapped = next(n for n in gm.graph.nodes if n.target is with_effects)
        result = next(
            n for n in wrapped.users if n.target is operator.getitem and n.args[1] == 1
        )
        gm.graph.output_node().args = (result,)
        for user in tuple(result.users):
            if user.target is operator.getitem:
                gm.graph.erase_node(user)
        inplaceable_ops[list_sin._opoverload] = InplaceableOp(list_sin_._opoverload, 0)
        try:
            reinplace_inplaceable_ops_core(gm.graph)
        finally:
            del inplaceable_ops[list_sin._opoverload]
        self.assertIs(wrapped.args[1], list_sin._opoverload)
        gm.graph.lint()
        gm.recompile()
        actual = gm(*inputs)
        self.assertIsInstance(actual, list)
        self.assertEqual(actual, [tensor.sin() for tensor in inputs])

    def test_with_effects_reinplace(self):
        """Test that the reinplace pass correctly handles with_effects wrapped ops.

        When an effectful op is wrapped with with_effects, the reinplace pass should:
        1. Find the inner op in the inplaceable_ops registry
        2. Correctly compute the mutated arg indices (offset by 2 for token and op)
        3. Convert functional -> inplace when safe
        4. Replace getitem nodes that extract results with input tensors
        """
        from torch._higher_order_ops.effects import with_effects
        from torch._inductor.fx_passes.reinplace import inplaceable_ops, InplaceableOp

        # Define a simple effectful op pair (functional and inplace)
        @torch.library.custom_op("_test_effects::my_add", mutates_args=())
        def my_add_functional(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

        @my_add_functional.register_fake
        def _(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        @torch.library.custom_op("_test_effects::my_add_", mutates_args={"x"})
        def my_add_inplace(x: torch.Tensor, y: torch.Tensor) -> None:
            x.add_(y)

        @my_add_inplace.register_fake
        def _(x: torch.Tensor, y: torch.Tensor) -> None:
            pass

        # Register the functional -> inplace mapping
        inplaceable_ops[my_add_functional._opoverload] = InplaceableOp(
            my_add_inplace._opoverload,
            0,  # First tensor arg (x) is mutated
        )

        try:

            def f(a, b):
                # Create tensors from ops (not placeholders) so can_inplace works
                x = a.clone()
                y = b.clone()
                token = torch.ops.aten._make_dep_token()
                result = with_effects(token, my_add_functional._opoverload, x, y)
                # with_effects returns (new_token, result_tensor)
                return result[0], result[1]

            a = torch.randn(3, device=device)
            b = torch.randn(3, device=device)

            gm = make_fx(f, tracing_mode="fake")(a, b)

            # Find the with_effects node before reinplace
            with_effects_nodes_before = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.higher_order.with_effects
            ]
            self.assertEqual(len(with_effects_nodes_before), 1)

            # The inner op should be the functional version
            inner_op_before = with_effects_nodes_before[0].args[1]
            self.assertEqual(inner_op_before, my_add_functional._opoverload)

            # Count getitem nodes before reinplace
            getitem_nodes_before = [
                n for n in gm.graph.nodes if n.target is operator.getitem
            ]
            self.assertGreater(len(getitem_nodes_before), 0)

            # Run reinplace pass
            updater = FakeTensorUpdater(gm)
            fake_mode = detect_fake_mode(
                [node.meta.get("val") for node in gm.graph.nodes]
            )
            reinplace_inplaceable_ops_core(gm.graph)
            with V.set_fake_mode(fake_mode):
                updater.incremental_update()
                self.assertEqual(updater.incremental_update(), 0)

            # Find the with_effects node after reinplace
            with_effects_nodes_after = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.higher_order.with_effects
            ]
            self.assertEqual(len(with_effects_nodes_after), 1)

            # The inner op should now be the inplace version
            inner_op_after = with_effects_nodes_after[0].args[1]
            self.assertIsNone(with_effects_nodes_after[0].meta["val"][1])
            self.assertEqual(inner_op_after, my_add_inplace._opoverload)
            token_node = next(
                node
                for node in gm.graph.nodes
                if node.target is operator.getitem
                and node.args == (with_effects_nodes_after[0], 0)
            )
            self.assertIsInstance(token_node.meta["val"], torch.Tensor)
            self.assertEqual(
                token_node.meta["val"].shape,
                with_effects_nodes_after[0].meta["val"][0].shape,
            )

            # Verify getitem nodes for result extraction are cleaned up
            # (getitem[i] for i >= 1 on with_effects should be removed or replaced)
            getitem_nodes_after = [
                n
                for n in gm.graph.nodes
                if n.target is operator.getitem
                and n.args[0] is with_effects_nodes_after[0]
                and n.args[1] >= 1
            ]
            self.assertEqual(
                len(getitem_nodes_after),
                0,
                "getitem nodes extracting result should be cleaned up",
            )

        finally:
            if my_add_functional._opoverload in inplaceable_ops:
                del inplaceable_ops[my_add_functional._opoverload]

    def test_with_effects_reinplace_multiple_mutated_args(self):
        """Test reinplace pass with multiple mutated args in with_effects wrapped ops.

        This tests the case where an effectful op mutates multiple tensors,
        such as collective operations that update multiple output buffers.
        """
        from torch._higher_order_ops.effects import with_effects
        from torch._inductor.fx_passes.reinplace import inplaceable_ops, InplaceableOp

        # Define an op that returns two tensors (functional version)
        @torch.library.custom_op("_test_effects::my_swap", mutates_args=())
        def my_swap_functional(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Swap values between x and y
            return y.clone(), x.clone()

        @my_swap_functional.register_fake
        def _(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), torch.empty_like(y)

        # Define inplace version that mutates both x and y
        @torch.library.custom_op("_test_effects::my_swap_", mutates_args={"x", "y"})
        def my_swap_inplace(x: torch.Tensor, y: torch.Tensor) -> None:
            tmp = x.clone()
            x.copy_(y)
            y.copy_(tmp)

        @my_swap_inplace.register_fake
        def _(x: torch.Tensor, y: torch.Tensor) -> None:
            pass

        # Register the functional -> inplace mapping with multiple mutated args
        inplaceable_ops[my_swap_functional._opoverload] = InplaceableOp(
            my_swap_inplace._opoverload,
            (0, 1),  # Both x (arg 0) and y (arg 1) are mutated
        )

        try:

            def f(a, b):
                # Create tensors from ops (not placeholders) so can_inplace works
                x = a.clone()
                y = b.clone()
                token = torch.ops.aten._make_dep_token()
                result = with_effects(token, my_swap_functional._opoverload, x, y)
                # with_effects returns (new_token, (tensor1, tensor2))
                # Access both results
                out = result[1]
                return out[0], out[1]

            a = torch.randn(3, device=device)
            b = torch.randn(3, device=device)

            gm = make_fx(f, tracing_mode="fake")(a, b)

            # Find the with_effects node before reinplace
            with_effects_nodes_before = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.higher_order.with_effects
            ]
            self.assertEqual(len(with_effects_nodes_before), 1)

            # The inner op should be the functional version
            inner_op_before = with_effects_nodes_before[0].args[1]
            self.assertEqual(inner_op_before, my_swap_functional._opoverload)

            # Run reinplace pass
            updater = FakeTensorUpdater(gm)
            fake_mode = detect_fake_mode(
                [node.meta.get("val") for node in gm.graph.nodes]
            )
            reinplace_inplaceable_ops_core(gm.graph)
            with V.set_fake_mode(fake_mode):
                updater.incremental_update()
                self.assertEqual(updater.incremental_update(), 0)

            # Find the with_effects node after reinplace
            with_effects_nodes_after = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.higher_order.with_effects
            ]
            self.assertEqual(len(with_effects_nodes_after), 1)

            # The inner op should now be the inplace version
            inner_op_after = with_effects_nodes_after[0].args[1]
            self.assertIsNone(with_effects_nodes_after[0].meta["val"][1])
            self.assertEqual(inner_op_after, my_swap_inplace._opoverload)

            # Verify getitem nodes for result extraction are cleaned up
            # (getitem[i] for i >= 1 on with_effects should be removed or replaced)
            getitem_nodes_after = [
                n
                for n in gm.graph.nodes
                if n.target is operator.getitem
                and n.args[0] is with_effects_nodes_after[0]
                and n.args[1] >= 1
            ]
            self.assertEqual(
                len(getitem_nodes_after),
                0,
                "getitem nodes extracting result tuple should be cleaned up",
            )

        finally:
            if my_swap_functional._opoverload in inplaceable_ops:
                del inplaceable_ops[my_swap_functional._opoverload]

    def test_with_effects_reinplace_list_arg(self):
        """Test reinplace pass with list arguments in with_effects wrapped ops.

        This tests the case where the mutated argument is a list of tensors,
        similar to wait_tensors operations that take a list of tensors to wait on.
        """
        from torch._higher_order_ops.effects import with_effects
        from torch._inductor.fx_passes.reinplace import inplaceable_ops, InplaceableOp

        # Define an op that takes a list of tensors (functional version)
        @torch.library.custom_op("_test_effects::my_wait", mutates_args=())
        def my_wait_functional(
            tensors: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            return [t.clone() for t in tensors]

        @my_wait_functional.register_fake
        def _(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
            return [torch.empty_like(t) for t in tensors]

        # Define inplace version that mutates the list of tensors
        @torch.library.custom_op("_test_effects::my_wait_", mutates_args={"tensors"})
        def my_wait_inplace(tensors: list[torch.Tensor]) -> None:
            pass  # In reality would wait on async ops

        @my_wait_inplace.register_fake
        def _(tensors: list[torch.Tensor]) -> None:
            pass

        # Register the functional -> inplace mapping
        inplaceable_ops[my_wait_functional._opoverload] = InplaceableOp(
            my_wait_inplace._opoverload,
            0,  # First arg (tensors list) is mutated
        )

        try:

            def f(a, b, c):
                # Create tensors from ops (not placeholders) so can_inplace works
                x = a.clone()
                y = b.clone()
                z = c.clone()
                token = torch.ops.aten._make_dep_token()
                result = with_effects(token, my_wait_functional._opoverload, [x, y, z])
                # Access individual results from the list
                out = result[1]
                return out[0], out[1], out[2]

            a = torch.randn(3, device=device)
            b = torch.randn(3, device=device)
            c = torch.randn(3, device=device)

            gm = make_fx(f, tracing_mode="fake")(a, b, c)

            # Find the with_effects node before reinplace
            with_effects_nodes_before = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.higher_order.with_effects
            ]
            self.assertEqual(len(with_effects_nodes_before), 1)

            # The inner op should be the functional version
            inner_op_before = with_effects_nodes_before[0].args[1]
            self.assertEqual(inner_op_before, my_wait_functional._opoverload)

            # Run reinplace pass
            updater = FakeTensorUpdater(gm)
            fake_mode = detect_fake_mode(
                [node.meta.get("val") for node in gm.graph.nodes]
            )
            reinplace_inplaceable_ops_core(gm.graph)
            with V.set_fake_mode(fake_mode):
                updater.incremental_update()
                self.assertEqual(updater.incremental_update(), 0)

            # Find the with_effects node after reinplace
            with_effects_nodes_after = [
                n
                for n in gm.graph.nodes
                if n.target is torch.ops.higher_order.with_effects
            ]
            self.assertEqual(len(with_effects_nodes_after), 1)

            # The inner op should now be the inplace version
            inner_op_after = with_effects_nodes_after[0].args[1]
            self.assertIsNone(with_effects_nodes_after[0].meta["val"][1])
            self.assertEqual(inner_op_after, my_wait_inplace._opoverload)

            # Verify getitem nodes for result extraction are cleaned up
            # (getitem[i] for i >= 1 on with_effects should be removed or replaced)
            getitem_nodes_after = [
                n
                for n in gm.graph.nodes
                if n.target is operator.getitem
                and n.args[0] is with_effects_nodes_after[0]
                and n.args[1] >= 1
            ]
            self.assertEqual(
                len(getitem_nodes_after),
                0,
                "getitem nodes extracting result list should be cleaned up",
            )

        finally:
            if my_wait_functional._opoverload in inplaceable_ops:
                del inplaceable_ops[my_wait_functional._opoverload]


def scatter(graph, inp, src, slot):
    """One _generalized_scatter writing `src` into `inp[slot]`."""
    view = ViewOp(aten.select.int, args=(0, slot), kwargs={})
    return graph.call_function(_generalized_scatter, (inp, src, [view]))


def make_scatter_chain(length):
    """A graph holding one chain of `length` scatters into a single buffer.

    Node i writes src{i} into slot i of the running buffer, giving the
    gs(gs(gs(base, src0), src1), src2) shape that canonicalize_view_scatter_ops
    produces for `for i in range(n): out[i] = src[i]`. Returns (graph, chain);
    the caller adds the output node so it can splice in extra users first.
    """
    graph = torch.fx.Graph()
    inp = graph.placeholder("base")
    srcs = [graph.placeholder(f"src{i}") for i in range(length)]
    chain = []
    for slot, src in enumerate(srcs):
        inp = scatter(graph, inp, src, slot)
        chain.append(inp)
    return graph, chain


def recorded_lengths(graph):
    """The chain length recorded on every _generalized_scatter, in graph order."""
    return [
        node.meta["scatter_chain_length"]
        for node in graph.find_nodes(op="call_function", target=_generalized_scatter)
    ]


class TestScatterChainReinplacing(InductorTestCase):
    def test_single_scatter_has_length_one(self):
        graph, chain = make_scatter_chain(1)
        graph.output(chain[-1])

        annotate_scatter_chain_lengths(graph)

        self.assertEqual(recorded_lengths(graph), [1])

    def test_every_node_in_a_chain_reports_the_full_length(self):
        graph, chain = make_scatter_chain(5)
        graph.output(chain[-1])

        annotate_scatter_chain_lengths(graph)

        # All five must agree. A count that shrinks along the chain reinplaces
        # the head and leaves the tail functional, which costs both lowerings.
        self.assertEqual(recorded_lengths(graph), [5, 5, 5, 5, 5])

    def test_chain_breaks_at_a_multi_user_intermediate(self):
        graph, chain = make_scatter_chain(5)
        # A second consumer materializes chain[2], so the scatters before and
        # after it are two independent chains of 3 and 2.
        graph.call_function(aten.mul.Tensor, (chain[2], 2))
        graph.output(chain[-1])

        annotate_scatter_chain_lengths(graph)

        self.assertEqual(recorded_lengths(graph), [3, 3, 3, 2, 2])

    def test_independent_chains_are_measured_separately(self):
        graph = torch.fx.Graph()
        base_a = graph.placeholder("base_a")
        base_b = graph.placeholder("base_b")
        srcs = [graph.placeholder(f"src{i}") for i in range(6)]
        tail_a = base_a
        for slot, src in enumerate(srcs[:2]):
            tail_a = scatter(graph, tail_a, src, slot)
        tail_b = base_b
        for slot, src in enumerate(srcs[2:]):
            tail_b = scatter(graph, tail_b, src, slot)
        graph.output((tail_a, tail_b))

        annotate_scatter_chain_lengths(graph)

        self.assertEqual(recorded_lengths(graph), [2, 2, 4, 4, 4, 4])

    def test_scatter_consumed_as_src_does_not_extend_the_chain(self):
        graph = torch.fx.Graph()
        base_a = graph.placeholder("base_a")
        base_b = graph.placeholder("base_b")
        src = graph.placeholder("src")
        produced = scatter(graph, base_a, src, 0)
        # `produced` is the source of the second scatter, not its base, so the
        # two are separate chains of 1 rather than one chain of 2.
        graph.output(scatter(graph, base_b, produced, 0))

        annotate_scatter_chain_lengths(graph)

        self.assertEqual(recorded_lengths(graph), [1, 1])

    def test_lengths_survive_the_target_rewrite(self):
        graph, chain = make_scatter_chain(5)
        graph.output(chain[-1])
        annotate_scatter_chain_lengths(graph)

        # reinplace_inplaceable_ops_core walks forward and rewrites each target
        # as it fires. Annotating up front is what stops the later nodes from
        # measuring a chain truncated at the last rewritten node.
        for node in chain[:3]:
            node.target = _inplace_generalized_scatter

        lengths = [node.meta["scatter_chain_length"] for node in chain]
        self.assertEqual(lengths, [5, 5, 5, 5, 5])

    @parametrize(
        "threshold",
        [
            subtest(4, name="reinplaced"),
            subtest(1000, name="functional"),
        ],
    )
    def test_scatter_chain_matches_eager(self, threshold):
        # A chain of 6 sits either side of these thresholds, so both the
        # mutating and the functional lowering have to produce the same answer.
        def fn(x):
            out = torch.zeros(6, 4)
            for i in range(6):
                out[i] = x[i] * 2
            return out

        x = torch.randn(6, 4)
        expected = fn(x)
        torch._dynamo.reset()
        with inductor_config.patch(reinplace_scatter_chain_threshold=threshold):
            result = torch.compile(fn, fullgraph=True, backend="inductor")(x)
        self.assertEqual(result, expected)


class TestCopyBackNumerics(InductorTestCase):
    def test_foreach_copy_back_of_other_input(self, device):
        def f(x, y):
            torch._foreach_add_([x, y], 1)
            x.copy_(y)

        x = torch.tensor([1.0, 2.0], device=device)
        y = torch.tensor([3.0, 4.0], device=device)
        compiled_x, compiled_y = x.clone(), y.clone()
        f(x, y)
        torch.compile(f, fullgraph=True)(compiled_x, compiled_y)
        self.assertEqual(compiled_x, x)
        self.assertEqual(compiled_y, y)

    @parametrize("enable_v2", [False, True])
    def test_copy_back_of_other_base_numerics(self, device, enable_v2):
        def f(inp, x, y):
            sin_cos(inp, x, y)
            x.copy_(y)

        with inductor_config.patch({"enable_auto_functionalized_v2": enable_v2}):
            inp = torch.tensor([0.0, 0.5, 1.0], device=device)
            x, y = (torch.randn(3, device=device) for _ in range(2))
            x2, y2 = x.clone(), y.clone()
            f(inp, x, y)
            log, capture = logs_to_string(
                "torch._inductor.compile_fx", "post_grad_graphs"
            )
            with capture():
                torch.compile(f, fullgraph=True)(inp, x2, y2)
            self.assertEqual(x2, x)
            self.assertEqual(y2, y)
            self.assertEqual(log.getvalue().count("torch.ops.aten.copy_.default("), 1)


instantiate_device_type_tests(TestCopyBackNumerics, globals(), allow_xpu=True)
instantiate_parametrized_tests(TestReinplacingPassCorrectness)
instantiate_parametrized_tests(TestScatterChainReinplacing)

if __name__ == "__main__":
    if IS_LINUX and HAS_GPU:
        run_tests(needs="filelock")
