# Owner(s): ["module: dynamo"]
import datetime
import functools
import time
import unittest
from collections import Counter
from unittest import mock
from unittest.mock import patch

import torch
import torch._dynamo
import torch._dynamo.logging
import torch._dynamo.test_case
import torch._inductor.comms as comms
import torch.distributed as c10d

# for some reason importing functional collectives after dynamo breaks collectives handling!
import torch.distributed._functional_collectives as _functional_collectives
from torch import nn
from torch._C import FileCheck
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import same
from torch._inductor.comms import (
    _reorder_communication_preserving_peak_memory_internal,
    ReorderInfo,
    sink_waits_iterative,
)
from torch._inductor.compile_fx import (
    compile_fx as inductor_compile_fx,
    compile_fx_inner,
)
from torch._inductor.dependencies import WeakDep
from torch._inductor.fx_passes.bucketing import (
    _ALL_DTYPES,
    _compute_foreach_groups,
    _insert_fn_trace_before_node,
    _match_dim0_padded_cat,
    _pre_bucket_all_gather,
    _pre_bucket_reduce_scatter,
    _trace as bucketing_trace,
    _unpack_bucketed_all_gather_output,
    all_gather_merge_fn_to_trace_custom_ops,
    is_all_gather_into_tensor,
    is_all_reduce_tensor,
    is_all_to_all_tensor,
    is_reduce_scatter_tensor,
    merge_reduce_scatter_bucket,
    reduce_scatter_merge_fn_to_trace_custom_ops,
)
from torch._inductor.memory import SNodeMemory
from torch._inductor.scheduler import (
    _get_benchmarkable_extern_fn,
    BaseSchedulerNode,
    get_estimate_runtime_cache,
    get_estimate_runtime_cache_key_from_snode,
)
from torch._inductor.utils import fresh_inductor_cache, run_and_get_triton_code
from torch._subclasses import FakeTensorMode
from torch.distributed.distributed_c10d import GroupMember
from torch.distributed.tensor.placement_types import Shard
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_cuda import SM80OrLater
from torch.testing._internal.common_distributed import (
    _dynamo_dist_per_rank_init,
    DynamoDistributedMultiProcTestCase,
    DynamoDistributedSingleProcTestCase,
    MultiProcessTestCase,
    requires_accelerator_dist_backend,
    requires_gloo,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    skipIfXpu,
    TEST_XPU,
    xfailIf,
)
from torch.testing._internal.inductor_utils import HAS_GPU
from torch.utils._python_dispatch import TorchDispatchMode


# Opaque custom op so torch.compile traces the coalescing manager into the graph
# (Dynamo otherwise graph-breaks on it) and reduce-overhead captures the
# coalesced collective into a cudagraph. Used by
# TestCollectivesMultiProc.test_coalescing_manager_reduce_overhead.
@torch.library.custom_op(
    "test_inductor_collectives::coalesced_all_gather", mutates_args=()
)
def _coalesced_all_gather(
    inp: torch.Tensor, world_size: int, group_name: str
) -> torch.Tensor:
    group = c10d.distributed_c10d._resolve_process_group(group_name)
    out = inp.new_empty(inp.numel() * world_size)
    with c10d._coalescing_manager(group=group, device=inp.device, async_ops=True) as cm:
        c10d.all_gather_single(out, inp)
    cm.wait()
    return out


@_coalesced_all_gather.register_fake
def _(inp, world_size, group_name):
    return inp.new_empty(inp.numel() * world_size)


class TestBucketingTrace(torch._dynamo.test_case.TestCase):
    def _make_hinted_unbacked_chunked_fake_inputs(self, *, hint=None):
        fake_mode = FakeTensorMode(
            allow_non_fake_inputs=True,
            shape_env=ShapeEnv(),
        )
        with fake_mode:
            u = fake_mode.shape_env.create_unbacked_symint()
            if hint is not None:
                torch._dynamo.override_optimization_hint(u, hint)
            return torch.empty(u // 2, 4), torch.empty(u // 2, 4)

    def test_trace_ignores_ambient_pending_unbacked_symbols(self):
        fake_mode = FakeTensorMode(
            allow_non_fake_inputs=True,
            shape_env=ShapeEnv(),
        )
        x = fake_mode.from_tensor(torch.randn(2, 2), static_shapes=True)
        ambient = fake_mode.shape_env.create_unbacked_symint().node.expr
        self.assertIn(ambient, fake_mode.shape_env.pending_fresh_unbacked_symbols)

        gm = bucketing_trace(lambda x: x + 1, (x,))

        self.assertIn(ambient, fake_mode.shape_env.pending_fresh_unbacked_symbols)
        FileCheck().check("aten.add").run(gm.code)

    def test_all_gather_bucket_trace_accepts_hinted_unbacked_chunk_numel(self):
        x, y = self._make_hinted_unbacked_chunked_fake_inputs(hint=8)

        gm = bucketing_trace(
            lambda a, b: all_gather_merge_fn_to_trace_custom_ops(
                [a, b],
                "0",
                2,
                torch.float32,
                [torch.float32, torch.float32],
                0,
            ),
            (x, y),
        )

        FileCheck().check("sym_numel").check("_pre_bucket_all_gather").run(gm.code)
        symbolic_shapes = [
            str(node.meta["val"].shape)
            for node in gm.graph.nodes
            if "val" in node.meta and isinstance(node.meta["val"], torch.Tensor)
        ]
        self.assertTrue(any("u0" in shape for shape in symbolic_shapes))
        self.assertTrue(any("16*((u0//2))" in shape for shape in symbolic_shapes))
        self.assertFalse(
            any(
                node.target == torch.ops.aten.split_with_sizes_copy.out
                for node in gm.graph.nodes
            )
        )

    def test_all_gather_bucket_trace_uses_fused_unpack_for_static_shapes(self):
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        with fake_mode:
            x = torch.empty(3, 4)
            y = torch.empty(5, 2)

        gm = bucketing_trace(
            lambda a, b: all_gather_merge_fn_to_trace_custom_ops(
                [a, b],
                "0",
                2,
                torch.float32,
                [torch.float32, torch.float32],
                0,
            ),
            (x, y),
        )

        targets = [node.target for node in gm.graph.nodes]
        self.assertEqual(
            targets.count(torch.ops.aten.split_with_sizes_copy.out),
            1,
        )
        self.assertNotIn(torch.ops.aten.split_with_sizes.default, targets)

    def test_all_gather_singleton_bucket_does_not_copy_unpack(self):
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        with fake_mode:
            x = torch.empty(3, 4)

        gm = bucketing_trace(
            lambda value: all_gather_merge_fn_to_trace_custom_ops(
                [value],
                "0",
                2,
                torch.float32,
                [torch.float32],
                0,
            ),
            (x,),
        )

        self.assertFalse(
            any(
                node.target == torch.ops.aten.split_with_sizes_copy.out
                for node in gm.graph.nodes
            )
        )

    def test_all_gather_group_size_one_does_not_copy_unpack(self):
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        with fake_mode:
            x = torch.empty(3, 4)
            y = torch.empty(5, 2)

        gm = bucketing_trace(
            lambda a, b: all_gather_merge_fn_to_trace_custom_ops(
                [a, b],
                "0",
                1,
                torch.float32,
                [torch.float32, torch.float32],
                0,
            ),
            (x, y),
        )

        self.assertFalse(
            any(
                node.target == torch.ops.aten.split_with_sizes_copy.out
                for node in gm.graph.nodes
            )
        )

    @unittest.skipUnless(HAS_GPU, "CUDA required")
    def test_fused_all_gather_unpack_handles_mixed_dtypes(self):
        group_size = 2
        expected_bfloat16 = torch.arange(
            6,
            device="cuda",
            dtype=torch.bfloat16,
        ).reshape(group_size, 3)
        expected_float32 = torch.arange(
            8,
            device="cuda",
            dtype=torch.float32,
        ).reshape(group_size, 4)
        expected_empty = torch.empty(
            group_size,
            0,
            device="cuda",
            dtype=torch.bfloat16,
        )
        rank_major_bytes = torch.cat(
            [
                torch.cat(
                    [
                        expected_bfloat16[rank].view(torch.uint8),
                        expected_float32[rank].view(torch.uint8),
                        expected_empty[rank].view(torch.uint8),
                    ]
                )
                for rank in range(group_size)
            ]
        )

        unpack = functools.partial(
            _unpack_bucketed_all_gather_output,
            ins_sizes=[torch.Size((3,)), torch.Size((2, 2)), torch.Size((0,))],
            ins_split_sizes=[6, 16, 0],
            out_dtypes=[torch.bfloat16, torch.float32, torch.bfloat16],
            group_size=group_size,
            bucket_dtype=torch.uint8,
        )
        gm = make_fx(unpack)(rank_major_bytes)
        compiled = compile_fx_inner(gm, [rank_major_bytes])

        FileCheck().check_count(
            "torch.ops.aten.split_with_sizes_copy.out(", count=1, exactly=True
        ).run(compiled.source_code)
        actual = compiled([rank_major_bytes])

        self.assertEqual(actual[0], expected_bfloat16.flatten())
        self.assertEqual(actual[1], expected_float32.reshape(4, 2))
        self.assertEqual(actual[2].numel(), 0)
        self.assertTrue(all(output.is_contiguous() for output in actual))

    @unittest.skipUnless(HAS_GPU, "CUDA required")
    def test_all_gather_unpack_handles_all_empty_outputs(self):
        actual = _unpack_bucketed_all_gather_output(
            torch.empty(2, 0, device="cuda", dtype=torch.uint8),
            [torch.Size((0,)), torch.Size((0, 3))],
            [0, 0],
            [torch.float32, torch.bfloat16],
            2,
            torch.uint8,
        )

        self.assertEqual(actual[0].shape, (0,))
        self.assertEqual(actual[1].shape, (0, 3))
        self.assertTrue(all(output.is_contiguous() for output in actual))

    def test_all_gather_bucket_trace_accepts_unhinted_unbacked_chunk_numel(self):
        x, y = self._make_hinted_unbacked_chunked_fake_inputs()

        gm = bucketing_trace(
            lambda a, b: all_gather_merge_fn_to_trace_custom_ops(
                [a, b],
                "0",
                2,
                torch.float32,
                [torch.float32, torch.float32],
                0,
            ),
            (x, y),
        )

        FileCheck().check("sym_numel").check("_pre_bucket_all_gather").run(gm.code)
        symbolic_shapes = [
            str(node.meta["val"].shape)
            for node in gm.graph.nodes
            if "val" in node.meta and isinstance(node.meta["val"], torch.Tensor)
        ]
        self.assertTrue(any("u0" in shape for shape in symbolic_shapes))
        self.assertFalse(
            any(
                node.target == torch.ops.aten.split_with_sizes_copy.out
                for node in gm.graph.nodes
            )
        )

    def test_all_gather_foreach_groups_ignore_tensor_shape(self):
        inputs = [torch.empty(3), torch.empty(2, 4), torch.empty(0)]

        self.assertIsNone(
            _compute_foreach_groups(inputs, [torch.float32] * len(inputs))
        )

    def test_all_gather_foreach_groups_preserve_dtype_pairs(self):
        inputs = [
            torch.empty(3, dtype=torch.bfloat16),
            torch.empty(4, dtype=torch.bfloat16),
            torch.empty(5, dtype=torch.float32),
            torch.empty(6, dtype=torch.bfloat16),
        ]

        self.assertEqual(
            _compute_foreach_groups(
                inputs,
                [
                    torch.bfloat16,
                    torch.float32,
                    torch.float32,
                    torch.bfloat16,
                ],
            ),
            [0, 3, -1, 1, -1, 2],
        )

    def test_all_gather_foreach_groups_isolate_noncontiguous_inputs(self):
        inputs = [
            torch.empty(3),
            torch.empty(8)[::2],
            torch.empty(5),
        ]

        self.assertEqual(
            _compute_foreach_groups(inputs, [torch.float32] * len(inputs)),
            [0, 2, -1, 1],
        )

    @unittest.skipUnless(HAS_GPU, "CUDA required")
    def test_pre_bucket_all_gather_foreach_handles_different_lengths(self):
        inputs = [
            torch.arange(3, device="cuda", dtype=torch.bfloat16),
            torch.arange(8, device="cuda", dtype=torch.bfloat16).reshape(2, 4).T,
            torch.empty(0, device="cuda", dtype=torch.bfloat16),
            torch.arange(5, device="cuda", dtype=torch.bfloat16),
        ]
        out_dtypes = [torch.bfloat16] * len(inputs)

        actual = _pre_bucket_all_gather(
            inputs,
            1,
            torch.bfloat16,
            [_ALL_DTYPES.index(dtype) for dtype in out_dtypes],
            0,
            _compute_foreach_groups(inputs, out_dtypes),
        )

        expected = torch.cat([value.reshape(-1) for value in inputs])
        self.assertEqual(actual, expected)

    def test_reduce_scatter_bucket_trace_preserves_hinted_unbacked_chunk_shapes(self):
        x, y = self._make_hinted_unbacked_chunked_fake_inputs(hint=8)

        gm = bucketing_trace(
            lambda a, b: reduce_scatter_merge_fn_to_trace_custom_ops(
                [a, b],
                "0",
                2,
                "sum",
                torch.float32,
                torch.device("cuda"),
            ),
            (x, y),
        )

        FileCheck().check("sym_numel").check("_pre_bucket_reduce_scatter").run(gm.code)
        symbolic_shapes = [
            str(node.meta["val"].shape)
            for node in gm.graph.nodes
            if "val" in node.meta and isinstance(node.meta["val"], torch.Tensor)
        ]
        self.assertTrue(any("u0" in shape for shape in symbolic_shapes))
        self.assertTrue(any("(u0//4)" in shape for shape in symbolic_shapes))

    def test_pre_bucket_reduce_scatter_chunk_cat_handles_uneven_and_empty(self):
        group_size = 4
        inputs = [
            torch.arange(20, dtype=torch.float32).reshape(5, 4),
            torch.arange(12, dtype=torch.float32).reshape(6, 2),
            torch.empty(0, 3),
        ]

        rank_chunks = []
        for rank in range(group_size):
            chunks = []
            for value in inputs:
                if value.numel() == 0:
                    continue
                chunk_size = (value.shape[0] + group_size - 1) // group_size
                chunk = value.narrow(
                    0,
                    min(rank * chunk_size, value.shape[0]),
                    max(
                        0,
                        min(chunk_size, value.shape[0] - rank * chunk_size),
                    ),
                ).flatten()
                chunks.append(
                    torch.nn.functional.pad(
                        chunk,
                        (0, chunk_size * value[0].numel() - chunk.numel()),
                    )
                )
            rank_chunks.append(torch.cat(chunks))
        expected = torch.cat(rank_chunks)

        actual = _pre_bucket_reduce_scatter(
            inputs,
            group_size,
            list(range(len(inputs))),
        )

        self.assertEqual(actual, expected)
        packed_second_input = torch.nn.functional.pad(inputs[1], (0, 0, 0, 2))
        self.assertEqual(
            _pre_bucket_reduce_scatter(
                [inputs[0], packed_second_input, inputs[2]],
                group_size,
                [0],
            ),
            expected,
        )
        self.assertEqual(
            _pre_bucket_reduce_scatter(
                [torch.empty(0, 3), torch.empty(4, 0)],
                group_size,
                [0, 1],
            ).numel(),
            0,
        )

    def test_pre_bucket_reduce_scatter_preserves_packed_symbolic_numel(self):
        fake_mode = FakeTensorMode(
            allow_non_fake_inputs=True,
            shape_env=ShapeEnv(),
        )
        with fake_mode:
            symbolic_size = fake_mode.shape_env.create_unbacked_symint()
            logical_input = torch.empty(5, 4)
            packed_input = torch.empty(symbolic_size, 3)
            output = _pre_bucket_reduce_scatter(
                [logical_input, packed_input],
                2,
                [0],
            )

        self.assertEqual(
            output.shape[0].node.expr,
            24 + 3 * symbolic_size.node.expr,
        )

    def test_match_dim0_padded_cat(self):
        def padded_input(value):
            chunks, _ = Shard(0)._split_tensor(
                value,
                4,
                with_padding=True,
                contiguous=True,
            )
            return torch.cat(chunks, dim=-2)

        def add_reduce_scatter_consumer(gm, cat):
            output = next(node for node in gm.graph.nodes if node.op == "output")
            with gm.graph.inserting_before(output):
                reduce_scatter = gm.graph.call_function(
                    torch.ops._c10d_functional.reduce_scatter_tensor.default,
                    args=(cat, "sum", 4, "0"),
                )
            output.args = (reduce_scatter,)
            return reduce_scatter

        gm = make_fx(padded_input)(torch.empty(5, 4, device="meta"))
        cat = next(
            node for node in gm.graph.nodes if node.target == torch.ops.aten.cat.default
        )
        reduce_scatter = add_reduce_scatter_consumer(gm, cat)

        match = _match_dim0_padded_cat(cat, 4)

        self.assertIsNotNone(match)
        src, packing_nodes = match
        self.assertEqual(src.op, "placeholder")
        self.assertIn(cat, packing_nodes)

        split = next(
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.split.Tensor
        )
        split.args = (*split.args, -2)
        self.assertIsNotNone(_match_dim0_padded_cat(cat, 4))

        cat.args = (cat.args[0], -4)
        self.assertIsNone(_match_dim0_padded_cat(cat, 4))
        cat.args = (cat.args[0], -2)

        pad = next(
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.constant_pad_nd.default
        )
        original_args = pad.args
        original_kwargs = pad.kwargs
        pad.args = pad.args[:2]
        pad.kwargs = {"value": 1}
        self.assertIsNone(_match_dim0_padded_cat(cat, 4))
        pad.args = original_args
        pad.kwargs = original_kwargs

        with gm.graph.inserting_before(reduce_scatter):
            source_fanout = gm.graph.call_function(
                torch.ops.aten.neg.default,
                args=(src,),
            )
        self.assertIsNone(_match_dim0_padded_cat(cat, 4))
        gm.graph.erase_node(source_fanout)

        with gm.graph.inserting_before(reduce_scatter):
            cat_fanout = gm.graph.call_function(
                torch.ops.aten.neg.default,
                args=(cat,),
            )
        self.assertIsNone(_match_dim0_padded_cat(cat, 4))
        gm.graph.erase_node(cat_fanout)

        cat_inputs = list(cat.args[0])
        cat_inputs[0], cat_inputs[1] = cat_inputs[1], cat_inputs[0]
        cat.args = (cat_inputs,)
        self.assertIsNone(_match_dim0_padded_cat(cat, 4))

    def test_match_dim0_padded_cat_rejects_symbolic_shapes(self):
        def padded_input(value):
            chunks, _ = Shard(0)._split_tensor(
                value,
                4,
                with_padding=True,
                contiguous=True,
            )
            return torch.cat(chunks, dim=0)

        fake_mode = FakeTensorMode(
            allow_non_fake_inputs=True,
            shape_env=ShapeEnv(),
        )
        with fake_mode:
            symbolic_size = fake_mode.shape_env.create_unbacked_symint()
            value = torch.empty(symbolic_size, 4)

        gm = make_fx(padded_input)(value)
        cat = next(
            node
            for node in reversed(tuple(gm.graph.nodes))
            if node.target == torch.ops.aten.cat.default
        )

        self.assertIsNone(_match_dim0_padded_cat(cat, 4))

    def test_reduce_scatter_bucket_fuses_dim0_padded_cat(self):
        def padded_input(value):
            chunks, _ = Shard(0)._split_tensor(
                value,
                4,
                with_padding=True,
                contiguous=True,
            )
            return torch.cat(chunks, dim=0)

        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        with fake_mode:
            x = torch.empty(5, 4)
            y = torch.empty(7, 2)
            z = torch.empty(8, 3)
        gm = make_fx(lambda x, y, z: (padded_input(x), padded_input(y), z))(x, y, z)
        graph = gm.graph
        output = next(node for node in graph.nodes if node.op == "output")
        packed_inputs = output.args[0]
        waits = []
        reduce_scatters = []
        with graph.inserting_before(output):
            for packed_input in packed_inputs:
                reduce_scatter = graph.call_function(
                    torch.ops._c10d_functional.reduce_scatter_tensor.default,
                    args=(packed_input, "sum", 4, "0"),
                )
                output_shape = (packed_input.meta["val"].shape[0] // 4,) + tuple(
                    packed_input.meta["val"].shape[1:]
                )
                reduce_scatter.meta["val"] = packed_input.meta["val"].new_empty(
                    output_shape
                )
                wait = graph.call_function(
                    torch.ops._c10d_functional.wait_tensor.default,
                    args=(reduce_scatter,),
                )
                wait.meta["val"] = reduce_scatter.meta["val"]
                reduce_scatters.append(reduce_scatter)
                waits.append(wait)
        output.args = (tuple(waits),)

        _, replacements = merge_reduce_scatter_bucket(
            graph,
            reduce_scatters,
            mode="custom_ops",
        )
        graph.lint()

        pre_bucket = next(
            node
            for node in graph.nodes
            if node.target == torch.ops.bucketing._pre_bucket_reduce_scatter.default
        )
        self.assertEqual(
            [node.op for node in pre_bucket.args[0]],
            ["placeholder", "placeholder", "placeholder"],
        )
        targets = {node.target for node in graph.nodes}
        self.assertNotIn(torch.ops.aten.split.Tensor, targets)
        self.assertNotIn(torch.ops.aten.constant_pad_nd.default, targets)
        self.assertNotIn(torch.ops.aten.new_zeros.default, targets)
        self.assertNotIn(torch.ops.aten.cat.default, targets)
        self.assertEqual(
            [replacements[wait].meta["val"].shape for wait in waits],
            [torch.Size((2, 4)), torch.Size((2, 2)), torch.Size((2, 3))],
        )

    def test_replacement_updates_layout_dependent_user_metadata(self):
        graph = torch.fx.Graph()
        base = graph.placeholder("base")
        original = graph.call_function(
            torch.ops.aten.as_strided.default,
            args=(base, [2, 4], [4, 1], 0),
        )
        transposed = graph.call_function(
            torch.ops.aten.transpose.int,
            args=(original, 0, 1),
        )
        graph.output(transposed)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        with fake_mode:
            base_val = torch.empty(32)
            original_val = torch.as_strided(base_val, (2, 4), (4, 1), 0)
            transposed_val = original_val.transpose(0, 1)
        base.meta["val"] = base_val
        original.meta["val"] = original_val
        transposed.meta["val"] = transposed_val

        def replacement_fn(x):
            return [torch.as_strided(x, (2, 4), (8, 1), 0)]

        _insert_fn_trace_before_node(
            gm.graph,
            replacement_fn,
            (base_val,),
            original,
            [base],
            [original],
        )

        self.assertEqual(transposed.meta["val"].stride(), (1, 8))


class TestSimpleOverlap(torch._dynamo.test_case.TestCase):
    def test_preserves_fake_dep_ordering(self):
        class FakeBuffer:
            def __init__(self, name):
                self.name = name

            def get_name(self):
                return self.name

        class FakeSNode:
            def __init__(self, name, kind, outputs, deps=()):
                self.name = name
                self.kind = kind
                self.outputs = [FakeBuffer(output) for output in outputs]
                self.unmet_dependencies = deps

            def get_outputs(self):
                return self.outputs

            def get_name(self):
                return self.name

        sync_coll = FakeSNode("sync_coll", "sync_collective", ["sync_out"])
        compute = FakeSNode("compute", "compute", ["compute_out"])
        async_coll = FakeSNode(
            "async_coll",
            "async_collective",
            ["async_out"],
            [WeakDep("sync_out", mutating_buf="async_out", is_fake=True)],
        )

        def memory_tracking(snodes):
            return (
                0,
                dict.fromkeys(snodes, (0, 0)),
                {snode: SNodeMemory(0, 0) for snode in snodes},
                {},
                {},
                {},
            )

        with (
            mock.patch.object(comms, "_initialize_memory_tracking", memory_tracking),
            mock.patch.object(
                comms,
                "contains_async_collective",
                lambda snode: snode.kind == "async_collective",
            ),
            mock.patch.object(comms, "contains_wait", lambda snode: False),
        ):
            self.assertEqual(
                comms.simple_overlap([sync_coll, compute, async_coll]),
                [sync_coll, async_coll, compute],
            )


@requires_accelerator_dist_backend(["nccl", "xccl"])
@instantiate_parametrized_tests
class TestCollectivesMultiProc(DynamoDistributedMultiProcTestCase):
    """
    Run correctness checks in multi-proc runner, mark with minimum # GPUs to run under
    """

    device = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"

    def get_world_trs(self):
        return {
            "tag": "",
            "ranks": list(range(self.world_size)),
            "group_size": self.world_size,
        }

    @property
    def world_size(self) -> int:
        # hack: no matter whether we have 2 or 3 or 4 gpus, just run on 2
        # works around issue with skipif<2 and workers with unpredictable #s gpu
        return 2

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_broadcast_inductor(self):
        """
        Testing if broadcast works correctly when using inductor
        """

        def example(tensor, src, *, tag, ranks, group_size):
            res = torch.ops.c10d_functional.broadcast(
                tensor, src, tag, ranks, group_size
            )
            res = torch.ops.c10d_functional.wait_tensor(res)
            return res

        def compile(func, example_inputs):
            graph = make_fx(func)(*example_inputs)
            return inductor_compile_fx(graph, example_inputs)

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            example = functools.partial(
                example,
                **self.get_world_trs(),
            )
            t = torch.randn(4, 4, device=self.device)
            inputs = (
                t if self.rank == 0 else torch.zeros(4, 4, device=self.device),
                0,
            )
            eager_out = example(*inputs)
            self.assertTrue(same(t, eager_out))

            compiled_func = compile(example, inputs)
            compiled_out = compiled_func(*inputs)
            self.assertTrue(same(eager_out, compiled_out))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    @parametrize("source", ["mm", "shared"])
    @parametrize("p2p", ["irecv", "batch_p2p_ops"])
    @parametrize("into", ["copy", "source"])
    # reorder_for_locality would move add_t, whose result only the output uses, after
    # the receive.
    @torch._inductor.config.patch(reorder_for_locality=False, force_disable_caches=True)
    def test_receive_keeps_a_copy_apart(self, source, p2p, into):
        # The receive writes buf in place although its schema is functional, and buf
        # is either w, a copy of z, or z itself, which w must keep a copy of. With
        # source="shared", add_t reads z twice, so z is realized before the receive
        # (Note [Constrain shared storage inputs first]).
        with (
            _dynamo_dist_per_rank_init(
                self.rank, self.world_size, rdvz_file=self.file_name
            ),
            torch.library._scoped_library("mylib", "FRAGMENT") as lib,
        ):
            lib.define(
                "add_t(Tensor a, Tensor b) -> Tensor",
                tags=(torch.Tag.needs_fixed_stride_order,),
            )
            lib.impl("add_t", lambda a, b: a + b.T, "CompositeExplicitAutograd")
            group = c10d.group.WORLD.group_name
            peer = 1 - self.rank
            funcol = torch.ops._c10d_functional

            def f(x, y):
                z = torch.mm(x, y) if source == "mm" else (x * 2).relu()
                a = torch.ops.mylib.add_t(z, z.T)
                w = z.clone()
                buf, kept = (w, z) if into == "copy" else (z, w)
                send = torch.full_like(z, 100.0 + self.rank)
                if p2p == "batch_p2p_ops":
                    out = funcol.batch_p2p_ops(
                        ["isend", "irecv"], [peer] * 2, [0, 0], [send, buf], group
                    )
                    received = funcol.wait_tensor(out[1])
                elif self.rank == 0:
                    funcol.wait_tensor(funcol.isend(send, peer, 0, group))
                    received = send
                else:
                    received = funcol.wait_tensor(funcol.irecv(buf, peer, 0, group))
                return a, received + kept

            x = torch.randn(8, 8, device=self.device)
            y = torch.randn(8, 8, device=self.device)
            expected = f(x, y)
            self.assertEqual(torch.compile(f, fullgraph=True)(x, y), expected)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_allreduce_inductor(self):
        """
        This is matmul/cat/allreduce is a pattern we aim to optimize.
        """

        def matmul_cat_col(a, b, c, d, e, f, *, tag, ranks, group_size):
            x = torch.matmul(a, b)
            y = torch.matmul(c, d)
            z = torch.cat((x, y))
            ar = torch.ops.c10d_functional.all_reduce(z, "sum", tag, ranks, group_size)
            g = torch.matmul(e, f)
            ar = torch.ops.c10d_functional.wait_tensor(ar)
            out = torch.add(ar, g.repeat(2, 1))
            return (out,)

        def compile(func, example_inputs):
            graph = make_fx(func)(*example_inputs)
            return inductor_compile_fx(graph, example_inputs)

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            matmul_cat_col = functools.partial(
                matmul_cat_col,
                **self.get_world_trs(),
            )
            inputs = (torch.ones(4, 4, device=self.device) + self.rank,) * 6

            eager_out = matmul_cat_col(*inputs)
            compiled_matmul_cat_col = compile(matmul_cat_col, inputs)
            inductor_out = compiled_matmul_cat_col(*inputs)
            self.assertTrue(same(eager_out, inductor_out, tol=0.001))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_allreduce_inductor_cudagraph_trees(self):
        """
        Tests whether cudagraph trees support all_reduce from nccl
        """
        import torch.distributed as dist

        # dist.all_reduce is an inplace op in eager mode but a functionanlized op in compiled mode.
        # so we define eager_func and func separately for the same semantic.
        def eager_func(x):
            y = x * x
            dist.all_reduce(y, op=dist.ReduceOp.SUM)
            x = torch.nn.functional.silu(x)
            return x * y

        def func(x):
            y = x * x
            dist.all_reduce(y, op=dist.ReduceOp.SUM)
            x = torch.nn.functional.silu(x)
            return x * y

        options = {
            "triton.cudagraphs": True,
            "triton.cudagraph_trees": True,
        }

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            compiled_func = torch.compile(
                func, backend="inductor", fullgraph=True, options=options, dynamic=None
            )

            for nelem in [1024, 2048, 4096]:
                # CI (Tesla T4) does not support bfloat16 compilation natively,
                # using float
                x = torch.randn(nelem, device=self.device, dtype=torch.float)
                golden_out = eager_func(x)

                for _ in range(3):
                    compiled_out = compiled_func(x)
                    self.assertEqual(golden_out, compiled_out)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_coalescing_manager_reduce_overhead(self):
        # An async coalescing manager around a fast-path collective used to
        # stash the gathered tensors on the discarded per-call Work, so
        # cm.wait() never freed them and reduce-overhead cudagraph capture
        # failed its "not tracked as outputs" pool check. The gathered buffer is
        # an intermediate here (consumed by + 1), so the leak is not masked by
        # being a graph output.
        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )

            def f(inp):
                gathered = torch.ops.test_inductor_collectives.coalesced_all_gather(
                    inp, self.world_size, group_name
                )
                return gathered + 1

            compiled = torch.compile(f, mode="reduce-overhead")
            inp = torch.full((16,), self.rank + 1.0, device=self.device)
            expected = (
                torch.cat(
                    [
                        torch.full((16,), r + 1.0, device=self.device)
                        for r in range(self.world_size)
                    ]
                )
                + 1
            )
            for _ in range(3):  # warmup iters before cudagraph capture kicks in
                self.assertEqual(compiled(inp), expected)
            torch.cuda.synchronize(device=self.device)

    def test_c10d_functional_tagged_pt2_compliant(self):
        op = torch.ops._c10d_functional.all_reduce.default
        self.assertIn(torch.Tag.pt2_compliant_tag, op.tags)
        op = torch.ops.c10d_functional.all_reduce.default
        self.assertIn(torch.Tag.pt2_compliant_tag, op.tags)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_eager_allreduce_inductor_wait(self):
        def eager_func(a, b, c, d, *, tag, ranks, group_size):
            x = torch.matmul(a, b)
            y = torch.matmul(c, d)
            z = torch.cat((x, y))
            ar = torch.ops.c10d_functional.all_reduce(z, "sum", tag, ranks, group_size)
            return ar

        def inductor_func(ar, e, f):
            g = torch.matmul(e, f)
            ar = torch.ops.c10d_functional.wait_tensor(ar)
            out = torch.add(ar, g.repeat(2, 1))
            return (out,)

        def compile(func, example_inputs):
            graph = make_fx(func)(*example_inputs)
            return inductor_compile_fx(graph, example_inputs)

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            eager_func = functools.partial(
                eager_func,
                **self.get_world_trs(),
            )
            eager_inputs = (torch.ones(4, 4, device=self.device) + self.rank,) * 4
            inductor_inputs = (torch.ones(4, 4, device=self.device) + self.rank,) * 2

            eager_out = inductor_func(eager_func(*eager_inputs), *inductor_inputs)
            compiled_inductor_func = compile(
                inductor_func, [eager_func(*eager_inputs)] + list(inductor_inputs)
            )
            inductor_out = compiled_inductor_func(
                eager_func(*eager_inputs), *inductor_inputs
            )
            print(f"eager_out, {eager_out}")
            print(f"inductor_out, {inductor_out}")
            self.assertTrue(same(eager_out, inductor_out, tol=0.001))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_inductor_allreduce_eager_wait(self):
        def inductor_func(a, b, c, d, *, tag, ranks, group_size):
            x = torch.matmul(a, b)
            y = torch.matmul(c, d)
            z = torch.cat((x, y))
            ar = torch.ops.c10d_functional.all_reduce(z, "sum", tag, ranks, group_size)
            return ar

        def eager_func(ar, e, f):
            g = torch.matmul(e, f)
            ar = torch.ops.c10d_functional.wait_tensor(ar)
            out = torch.add(ar, g.repeat(2, 1))
            return (out,)

        def compile(func, example_inputs):
            graph = make_fx(func)(*example_inputs)
            return inductor_compile_fx(graph, example_inputs)

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            inductor_func = functools.partial(
                inductor_func,
                **self.get_world_trs(),
            )
            inductor_inputs = (torch.ones(4, 4, device=self.device) + self.rank,) * 4
            eager_inputs = (torch.ones(4, 4, device=self.device) + self.rank,) * 2

            eager_out = eager_func(inductor_func(*inductor_inputs), *eager_inputs)
            compiled_inductor_func = compile(inductor_func, inductor_inputs)
            inductor_out = eager_func(
                compiled_inductor_func(*inductor_inputs), *eager_inputs
            )
            self.assertTrue(same(eager_out, inductor_out, tol=0.001))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    @xfailIf(TEST_XPU)  # https://github.com/intel/torch-xpu-ops/issues/1728
    def test_eager_async_allreduce_inductor_wait(self):
        import torch.distributed as dist
        from torch._inductor.utils import run_and_get_code

        def all_reduce_non_functional_eager(x):
            y = x * x
            work = dist.all_reduce(y, op=dist.ReduceOp.SUM, async_op=True)
            if not isinstance(work, torch.distributed.Work):
                raise AssertionError(
                    f"Expected torch.distributed.Work, got {type(work)}"
                )
            return work, y

        def all_reduce_wait(work, y):  # potentially compiled
            if torch.compiler.is_dynamo_compiling():
                torch.ops.c10d_functional.wait_tensor(y)
            else:
                work.wait(datetime.timedelta(seconds=10))
            # Under compile, if `wait_tensor(y)` above is correctly executed,
            # `y`'s data is in its final form and the output of this function will match eager;
            # otherwise, `y * y` will run in parallel with `all_reduce(y)` and the output of this function
            # will not match eager.
            return y * y

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            x = torch.ones(12800, 12800, device=self.device) + self.rank
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

            # NOTE: The cases that use _run_loop_collective_wait run 10 iterations each, so that GPU execution
            # falls well behind the CPU: if `wait_tensor()` did not wait, `y * y` would run in parallel with
            # `all_reduce(y)` and the result would not match eager. The failure case at the end orders the ranks
            # through the store instead and does not depend on this timing.

            def _run_loop_collective_wait(x, wait_fn, expected_registry_size):
                for _ in range(10):
                    self.assertEqual(
                        torch._C._distributed_c10d._get_work_registry_size(), 0
                    )
                    work, y = all_reduce_non_functional_eager(x)
                    self.assertEqual(
                        torch._C._distributed_c10d._get_work_registry_size(),
                        expected_registry_size,
                    )
                    out = wait_fn(work, y)
                    self.assertEqual(
                        torch._C._distributed_c10d._get_work_registry_size(), 0
                    )
                return work, y, out

            # Test: Pure-eager
            all_reduce_wait_eager = all_reduce_wait
            work, y, out_ref = _run_loop_collective_wait(
                x,
                wait_fn=all_reduce_wait_eager,
                expected_registry_size=0,
            )

            all_reduce_wait_compiled = torch.compile(
                all_reduce_wait,
                backend="inductor",
                fullgraph=True,
            )

            # Test: Issue comm in eager -> wait for comm in compile. Use the context manager.
            with _functional_collectives.allow_inflight_collective_as_graph_input_ctx():
                work, y, out_compiled = _run_loop_collective_wait(
                    x, wait_fn=all_reduce_wait_compiled, expected_registry_size=1
                )
            self.assertEqual(out_ref, out_compiled)

            # Check that `wait_tensor()` is in the Inductor generated code
            _, triton_codes = run_and_get_code(all_reduce_wait_compiled, work, y)
            FileCheck().check("torch.ops._c10d_functional.wait_tensor.default(").run(
                triton_codes[0]
            )

            # Failure Case: Issue comm in eager -> wait for comm in compile. Doesn't use the context manager.
            # In this case `.wait_tensor(y)` in compiled region will not be able to find the corresponding work object
            # to invoke the wait, thus the result will not match eager.
            # The other ranks join the all_reduce only after rank 0's `y * y` has executed, so rank 0 reads the
            # unreduced `y` regardless of CPU/GPU timing.
            store = dist.distributed_c10d._get_default_store()
            if self.rank != 0:
                store.wait(["y_squared"])
            work, y = all_reduce_non_functional_eager(x)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
            out_compiled = all_reduce_wait_compiled(work, y)
            if self.rank == 0:
                y_squared = torch.Event(device=self.device)
                y_squared.record()
                # Bounded so that a wait_tensor() that does wait fails the assert below instead of deadlocking.
                deadline = time.monotonic() + 30
                while not y_squared.query() and time.monotonic() < deadline:
                    time.sleep(0.01)
                store.set("y_squared", "1")
            work.wait()
            if self.rank == 0:
                self.assertNotEqual(out_ref, out_compiled)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    @patch.object(torch._inductor.config, "allow_buffer_reuse", True)
    def test_allreduce_input_buffer_reuse(self):
        def func(a, *, tag, ranks, group_size):
            ar = _functional_collectives.all_reduce(a, "sum", ranks, tag)
            c = torch.relu(a)
            d = torch.matmul(c, c)
            e = d + ar
            return (e,)

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            inputs = torch.ones(4, 4, device=self.device) + self.rank
            compiled = torch.compile(func)
            out = compiled(inputs, **self.get_world_trs())
            correct = func(inputs, **self.get_world_trs())
            self.assertTrue(same(out, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_permute_tensor(self):
        def func(tensor, src_dst_pairs, *, tag, ranks, group_size):
            return _functional_collectives.permute_tensor(
                tensor, src_dst_pairs, ranks, tag
            )

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            inputs = (
                # rank0: [0., 1.], rank1: [2., 3.]
                torch.arange(2, dtype=torch.float32, device=self.device)
                + 2 * self.rank,
                [1, 0],
            )
            compiled = torch.compile(func)
            out = compiled(*inputs, **self.get_world_trs())
            correct = func(*inputs, **self.get_world_trs())
            self.assertTrue(same(out, correct))

            # rank0: [2., 3.], rank1: [0., 1.]
            expected = torch.arange(2, dtype=torch.float32, device=self.device) + 2 * (
                (self.rank - 1 + self.world_size) % self.world_size
            )
            self.assertEqual(out, expected)
            self.assertEqual(correct, expected)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    @patch.object(torch._inductor.config, "allow_buffer_reuse", True)
    def test_allgather_output_buffer_reuse(self):
        class Model(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.emb = torch.nn.Embedding(4, 4)

            def forward(self, x, world_size, tag, ranks, group_size):
                y = self.emb(x)
                last_dim = y.dim() - 1
                res = _functional_collectives.all_gather_single(y, 0, ranks, tag)
                out = torch.cat(torch.chunk(res, world_size, dim=0), dim=last_dim)
                return out

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            model = Model().to(self.device)
            model_compiled = torch.compile(model)
            inp = torch.tensor([[2, 1, 3, 0]], dtype=torch.long, device=self.device)
            out = model_compiled(inp, self.world_size, **self.get_world_trs())
            correct = model(inp, self.world_size, **self.get_world_trs())
            self.assertTrue(same(out, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_allgather_scalar_tensor_input(self):
        def func(tensor, world_size):
            tensor_list = [torch.empty_like(tensor) for _ in range(world_size)]
            torch.distributed.all_gather(tensor_list, tensor)
            return tensor_list

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            func_compiled = torch.compile(func)
            inp = torch.tensor(self.rank, dtype=torch.long, device=self.device)
            out = func_compiled(inp, self.world_size)
            correct = func(inp, self.world_size)
            self.assertTrue(same(out, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_list_input(self):
        def func(output, inputs):
            torch.distributed.reduce_scatter(output, inputs)
            return output

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            inputs = [
                torch.ones(4, 4, device=self.device) * (self.rank + i)
                for i in range(self.world_size)
            ]
            output = torch.empty(4, 4, device=self.device)
            correct = torch.empty(4, 4, device=self.device)
            func_compiled = torch.compile(func, fullgraph=True)
            func_compiled(output, inputs)
            func(correct, inputs)
            self.assertTrue(same(output, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_allgather_contiguous_input(self):
        class Model(torch.nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.emb = torch.nn.Embedding(4, 4)

            def forward(self, x, world_size, tag, ranks, group_size):
                y = self.emb(x)
                last_dim = y.dim() - 1
                y = y.transpose_(0, last_dim).contiguous()
                _functional_collectives.all_gather_single(y, 0, ranks, tag)
                out = y.transpose_(0, last_dim).contiguous()
                return out

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            model = Model().to(self.device)
            model_compiled = torch.compile(model)
            inp = torch.tensor([[2, 1, 3, 0]], dtype=torch.long, device=self.device)
            out = model_compiled(inp, self.world_size, **self.get_world_trs())
            correct = model(inp, self.world_size, **self.get_world_trs())
            self.assertTrue(same(out, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_allgather_into_tensor_inductor(self):
        """
        This is matmul/cat/allreduce is a pattern we aim to optimize.
        """

        def example(a, b, *, tag, ranks, group_size):
            c = torch.matmul(a, b)
            ag = torch.ops.c10d_functional.all_gather_into_tensor(
                c, tag, ranks, group_size
            )
            ag = torch.ops.c10d_functional.wait_tensor(ag)
            return (ag,)

        def compile(func, example_inputs):
            graph = make_fx(func)(*example_inputs)
            return inductor_compile_fx(graph, example_inputs)

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            example = functools.partial(
                example,
                **self.get_world_trs(),
            )
            inputs = (torch.ones(4, 4, device=self.device) + self.rank,) * 2

            eager_out = example(*inputs)
            compiled_matmul_cat_col = compile(example, inputs)
            inductor_out = compiled_matmul_cat_col(*inputs)
            self.assertTrue(same(eager_out, inductor_out, tol=0.001))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_tensor_inductor(self):
        def example(a, b, *, tag, ranks, group_size):
            c = torch.matmul(a, b)
            ag = torch.ops.c10d_functional.reduce_scatter_tensor(
                c, "sum", tag, ranks, group_size
            )
            ag = torch.ops.c10d_functional.wait_tensor(ag)
            return (ag,)

        def compile(func, example_inputs):
            graph = make_fx(func)(*example_inputs)
            return inductor_compile_fx(graph, example_inputs)

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            example = functools.partial(
                example,
                **self.get_world_trs(),
            )
            inputs = (torch.ones(4, 4, device=self.device) + self.rank,) * 2

            eager_out = example(*inputs)
            compiled_fn = compile(example, inputs)
            inductor_out = compiled_fn(*inputs)
            self.assertTrue(same(eager_out, inductor_out, tol=0.001))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    @patch.object(torch._dynamo.config, "capture_scalar_outputs", True)
    def test_all_to_all_single_inductor(self):
        def example(
            inp,
            input_split_sizes_tensor,
            output_split_sizes_tensor,
            *,
            tag,
            ranks,
            group_size,
        ):
            input_split_sizes = input_split_sizes_tensor.tolist()
            output_split_sizes = output_split_sizes_tensor.tolist()
            a2a = torch.ops.c10d_functional.all_to_all_single(
                inp,
                output_split_sizes,
                input_split_sizes,
                tag,
                ranks,
                group_size,
            )
            a2a = torch.ops.c10d_functional.wait_tensor(a2a)
            out = a2a / a2a.sum(dim=0)
            return out

        with (
            _dynamo_dist_per_rank_init(
                self.rank, self.world_size, rdvz_file=self.file_name
            ),
            torch._dynamo.config.patch(
                dynamic_shapes=True,
                capture_dynamic_output_shape_ops=True,
                capture_scalar_outputs=True,
            ),
        ):
            row = self.world_size * (self.rank + 1) * (self.world_size + 1) / 2
            input_split_sizes_tensor = torch.tensor(
                [(i + 1) * (self.rank + 1) for i in range(self.world_size)],
                dtype=torch.int64,
            )
            output_split_sizes_tensor = torch.tensor(
                [(i + 1) * (self.rank + 1) for i in range(self.world_size)],
                dtype=torch.int64,
            )
            inputs = (
                torch.ones(int(row), 5, device=self.device) * (self.rank + 1),
                input_split_sizes_tensor,
                output_split_sizes_tensor,
            )
            trs = self.get_world_trs()

            compiled_fn = torch.compile(example, fullgraph=True, dynamic=True)
            code = run_and_get_triton_code(compiled_fn, *inputs, **trs)
            (
                FileCheck()
                .check_regex(
                    "torch.ops._c10d_functional.all_to_all_single.default\\("
                    "arg\\d+_\\d+, "
                    "\\[u\\d+, u\\d+\\], "
                    "\\[u\\d+, u\\d+\\]"
                )
                .run(code)
            )

            eager_out = example(*inputs, **trs)
            inductor_out = compiled_fn(*inputs, **trs)
            self.assertTrue(same(eager_out, inductor_out, tol=0.001))

    # The goal of this test is that when `unsafe_allow_recompute_of_collectives=False`,
    # The partitioner will *never* recompute collectives in the backward, even
    # if the activation_memory_budget partitioner is being used,
    # unless there is a manual user checkpoint() region (which we know makes it safe
    # to recompute the collective, since we assume that the user applied the AC
    # region consistently across all ranks)
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    @patch.object(torch._dynamo.config, "capture_scalar_outputs", True)
    @patch.object(torch._functorch.config, "activation_memory_budget", 0.01)
    @parametrize("override_with_ac", [False, True])
    def test_all_to_all_recompute_is_always_banned(self, override_with_ac):
        @torch.library.custom_op("custom_ns::foo", mutates_args=())
        def foo(x: torch.Tensor) -> torch.Tensor:
            return x + 1

        @foo.register_fake
        def _(x):
            return torch.empty_like(x)

        def setup_context(ctx, inputs, output):
            ctx.save_for_backward(inputs[0])
            return

        def backward(ctx, grad):
            (x,) = ctx.saved_tensors
            return grad * x

        foo.register_autograd(backward, setup_context=setup_context)

        class AllToAllSingle(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx,
                input: torch.Tensor,
                output_split_sizes,
                input_split_sizes,
                tag,
                ranks,
                group_size: int,
            ) -> torch.Tensor:
                ctx.output_split_sizes = input_split_sizes
                ctx.input_split_sizes = output_split_sizes
                ctx.group_size = group_size
                a2a = torch.ops._c10d_functional.all_to_all_single.default(
                    input,
                    output_split_sizes,
                    input_split_sizes,
                    "0",
                )
                a2a = torch.ops.c10d_functional.wait_tensor(a2a)
                return a2a

            @staticmethod
            def backward(ctx, grad):
                grad = torch.ops._c10d_functional.all_to_all_single.default(
                    grad,
                    ctx.output_split_sizes,
                    ctx.input_split_sizes,
                    "0",
                )

                return (
                    torch.ops.c10d_functional.wait_tensor(grad),
                    None,
                    None,
                    None,
                    None,
                    None,
                )

        def alltoall_autograd(
            inp,
            output_split_sizes,
            input_split_sizes,
            tag,
            ranks,
            group_size,
        ):
            out = AllToAllSingle.apply(
                inp, output_split_sizes, input_split_sizes, tag, ranks, group_size
            )
            return out

        # simple mode to track how many collective ops we saw in the backward
        class TrackingMode(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.ops_counter = Counter()

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}
                rs = func(*args, **kwargs)
                self.ops_counter[func] += 1
                return rs

        def example(
            inp,
            input_split_sizes_tensor,
            output_split_sizes_tensor,
            *,
            tag,
            ranks,
            group_size,
        ):
            input_split_sizes = input_split_sizes_tensor.tolist()
            output_split_sizes = output_split_sizes_tensor.tolist()
            a2a = torch.ops.custom_ns.alltoall_autograd.default(
                inp,
                output_split_sizes,
                input_split_sizes,
                tag,
                ranks,
                group_size,
            )

            return torch.ops.custom_ns.foo(a2a)

        with (
            _dynamo_dist_per_rank_init(
                self.rank, self.world_size, rdvz_file=self.file_name
            ),
            torch._dynamo.config.patch(
                dynamic_shapes=True,
                capture_dynamic_output_shape_ops=True,
                capture_scalar_outputs=True,
            ),
            torch.library._scoped_library("custom_ns", "FRAGMENT") as lib,
        ):
            lib.define(
                "alltoall_autograd(Tensor input, SymInt[]? output_split_sizes, SymInt[]? input_split_sizes, str tag, int[] ranks, int group_size) -> Tensor"
            )
            lib.impl("alltoall_autograd", alltoall_autograd, "Autograd")
            lib.impl("alltoall_autograd", alltoall_autograd, "Meta")

            row = self.world_size * (self.rank + 1) * (self.world_size + 1) / 2
            input_split_sizes_tensor = torch.tensor(
                [(i + 1) * (self.rank + 1) for i in range(self.world_size)],
                dtype=torch.int64,
            )
            output_split_sizes_tensor = torch.tensor(
                [(i + 1) * (self.rank + 1) for i in range(self.world_size)],
                dtype=torch.int64,
            )
            inputs = (
                torch.ones(int(row), 5, device=self.device, requires_grad=True)
                * (self.rank + 1),
                input_split_sizes_tensor,
                output_split_sizes_tensor,
            )
            trs = self.get_world_trs()

            compiled_fn = torch.compile(
                example,
                fullgraph=True,
                dynamic=True,
                backend="aot_eager_decomp_partition",
            )

            if override_with_ac:

                def compiled_fn_wrapper(*args):
                    return example(*inputs, **trs)

                out = torch.utils.checkpoint.checkpoint(
                    compiled_fn_wrapper, *inputs, use_reentrant=False
                )
            else:
                out = compiled_fn(*inputs, **trs)

            # track how many all_to_alls we saw in the backward
            with TrackingMode() as m:
                out.sum().backward()
            if override_with_ac:
                # We wrapped our test in AC, which overrides the partitioner decision
                # of never recomputing collectives.
                # So we should properly see the all2all be recomputed in the backward
                self.assertEqual(
                    m.ops_counter[torch.ops._c10d_functional.all_to_all_single.default],
                    2,
                )
            else:
                # there is 1 all2all in the fw, and 1 all2all in the backward.
                # notably: even though activation_memory_budget == 0 ("recompute_everything"),
                # we are still choosing *not* to recompute the all2all from the fw
                self.assertEqual(
                    m.ops_counter[torch.ops._c10d_functional.all_to_all_single.default],
                    1,
                )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_all_to_all_single_inductor_split_sizes_none(self):
        def example(inp, *, tag, ranks, group_size):
            a2a = torch.ops.c10d_functional.all_to_all_single(
                inp,
                None,
                None,
                tag,
                ranks,
                group_size,
            )
            a2a = torch.ops.c10d_functional.wait_tensor(a2a)
            out = a2a / a2a.sum(dim=0)
            return out

        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            inputs = (
                torch.ones(self.world_size, self.world_size, device=self.device)
                * (self.rank + 1),
            )
            trs = self.get_world_trs()

            compiled_fn = torch.compile(example, fullgraph=True, dynamic=True)
            code = run_and_get_triton_code(compiled_fn, *inputs, **trs)
            (
                FileCheck()
                .check_regex(
                    "torch.ops._c10d_functional.all_to_all_single.default\\("
                    "arg\\d+_\\d+, "
                    "\\[s\\d+ // \\d, s\\d+ // \\d\\], "
                    "\\[s\\d+ // \\d, s\\d+ // \\d\\]"
                )
                .run(code)
            )

            eager_out = example(*inputs, **trs)
            inductor_out = compiled_fn(*inputs, **trs)
            self.assertTrue(same(eager_out, inductor_out, tol=0.001))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_async_collective_tensor_input_polymorphism(self):
        # A compiled region whose input alternates between an AsyncCollectiveTensor
        # (the native all-gather output) and the resolved plain Tensor must not
        # recompile on the tensor-class guard: the two produce an equivalent
        # graph (the runtime wrapper unwraps ACT). See
        # VariableBuilder.wrap_tensor / UnwrapCollectiveTensorSource.
        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            torch._dynamo.reset()
            cnt = CompileCounter()

            @torch.compile(backend=cnt, fullgraph=True)
            def step(x, w):
                return (x @ w).sum()

            torch.manual_seed(1234)
            x = torch.randn(8, 8, device=self.device)
            w_shard = torch.randn(4, 8, device=self.device)
            for i in range(6):
                w = _functional_collectives.all_gather_tensor(
                    w_shard, gather_dim=0, group=list(range(self.world_size))
                )
                # Step 0 traces with the ACT; odd steps resolve to a plain
                # Tensor before the compiled region.
                if i % 2 == 1:
                    w = torch.ops._c10d_functional.wait_tensor(w)
                eager = (
                    x
                    @ torch.ops._c10d_functional.wait_tensor(
                        _functional_collectives.all_gather_tensor(
                            w_shard, gather_dim=0, group=list(range(self.world_size))
                        )
                    )
                ).sum()
                self.assertEqual(step(x, w), eager)
            # ACT and Tensor share one compiled graph -- no class-guard recompile.
            self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @skip_if_lt_x_gpu(2)
    def test_async_collective_tensor_input_polymorphism_backward(self):
        # Backward through an ACT input (a real all-gather output) must match eager
        # across the ACT/Tensor alternation and not recompile on the class change.
        # Uses a real collective because grad flows through the all-gather autograd,
        # not through a directly-constructed ACT wrapper.
        with _dynamo_dist_per_rank_init(
            self.rank, self.world_size, rdvz_file=self.file_name
        ):
            torch._dynamo.reset()
            cnt = CompileCounter()

            @torch.compile(backend=cnt, fullgraph=True)
            def step(x, w):
                return (x @ w).sum()

            for i in range(6):
                torch.manual_seed(1234)
                x = torch.randn(8, 8, device=self.device)
                w_shard = torch.randn(4, 8, device=self.device, requires_grad=True)
                w = _functional_collectives.all_gather_tensor(
                    w_shard, gather_dim=0, group=list(range(self.world_size))
                )
                if i % 2 == 1:
                    w = torch.ops._c10d_functional.wait_tensor(w)
                step(x, w).backward()

                w_shard_ref = w_shard.detach().clone().requires_grad_(True)
                w_ref = torch.ops._c10d_functional.wait_tensor(
                    _functional_collectives.all_gather_tensor(
                        w_shard_ref, gather_dim=0, group=list(range(self.world_size))
                    )
                )
                (x @ w_ref).sum().backward()
                self.assertEqual(w_shard.grad, w_shard_ref.grad)
            self.assertEqual(cnt.frame_count, 1)


@instantiate_parametrized_tests
@requires_accelerator_dist_backend(["nccl", "xccl"])
@unittest.skipIf(
    not torch.accelerator.is_available(),
    "No accelerator is available",
)
class TestCollectivesInductor(DynamoDistributedSingleProcTestCase):
    """
    Prefer single-proc test runner for basic tests as it is easier to work with.
    """

    def get_world_trs(self, world_size=1):
        return {
            "tag": "",
            "ranks": list(range(world_size)),
            "group_size": world_size,
        }

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @torch._inductor.config.patch(debug=True)
    def test_inductor_single_op(self):
        def func(inp, *, tag, ranks, group_size):
            ar = torch.ops.c10d_functional.all_reduce(
                inp, "sum", tag, ranks, group_size
            )
            ar = torch.ops.c10d_functional.wait_tensor(ar)
            return ar

        inputs = torch.ones(4, 4, device=self.device)

        compiled = torch.compile(func)
        out = compiled(inputs, **self.get_world_trs())
        code = run_and_get_triton_code(compiled, inputs, **self.get_world_trs())
        # NOTE: Make sure we are not unnecessarily copying the outputs of
        # wait_tensors before they are returned from the graph.
        (
            FileCheck()
            .check("buf0 = empty_strided")
            .check(".run(arg0_1, buf0, 16")
            .check("torch.ops._c10d_functional.all_reduce_.default(buf0")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf0")
            .check("return (buf0")
            .run(code)
        )
        correct = func(inputs, **self.get_world_trs())
        self.assertTrue(same(out, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @torch._inductor.config.patch(
        {
            "debug": True,
            "aten_distributed_optimizations.enable_simple_overlap": False,
        }
    )
    def test_inductor_steal_buffer(self):
        """
        it's ok and optimal if inductor allreduce mutates the buffer of an intermediate
        that isn't going to be used again
        """

        def func(inp, *, tag, ranks, group_size):
            x = inp + 1
            ar = torch.ops.c10d_functional.all_reduce(x, "sum", tag, ranks, group_size)
            ar = torch.ops.c10d_functional.wait_tensor(ar)
            # ensure other is not incorrectly aliasing ar's buffer
            other = torch.ones_like(inp) + 22
            return ar, other

        inputs = torch.ones(4, 4, device=self.device)

        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, inputs, **self.get_world_trs())
        (
            FileCheck()
            .check("buf0 = empty_strided")
            .check(".run(arg0_1, buf0")
            .check("torch.ops._c10d_functional.all_reduce_.default(buf0")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf0")
            .check("buf5 = empty_strided")
            .check(".run(buf5, 16")
            .check("return (buf0, buf5")
            .run(code)
        )
        out = compiled(inputs, **self.get_world_trs())
        correct = func(inputs, **self.get_world_trs())
        self.assertTrue(same(out, correct))

    @torch._inductor.config.patch(
        {"aten_distributed_optimizations.enable_simple_overlap": False}
    )
    def _test_inductor_doesnt_mutate_shared(self):
        """
        make sure that an intermediate that's going to be reuse isn't mutated unless copied
        """

        def func(inp, *, tag, ranks, group_size):
            x = inp + 1
            ar = torch.ops.c10d_functional.all_reduce(x, "sum", tag, ranks, group_size)
            y = x + 2
            ar = torch.ops.c10d_functional.wait_tensor(ar)
            # ensure other is not incorrectly aliasing ar's buffer
            other = torch.ones_like(inp) + 22
            return ar, y, other

        inputs = torch.ones(4, 4, device=self.device)

        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, inputs, **self.get_world_trs())
        # NOTE: Make sure we are not unnecessarily copying the outputs of
        # wait_tensors before they are returned from the graph.
        (
            FileCheck()
            .check("buf0 = empty_strided")
            .check("buf1 = buf0")
            .check("buf6 = empty_strided")
            .check(".run(buf1, arg0_1, buf6, 16")
            .check("torch.ops._c10d_functional.all_reduce_.default(buf1")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf1")
            .check("buf7 = empty_strided")
            .check(".run(buf7, 16")
            .check("return (buf1, buf6, buf7")
            .run(code)
        )
        out = compiled(inputs, **self.get_world_trs())
        correct = func(inputs, **self.get_world_trs())
        self.assertTrue(same(out, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @torch._inductor.config.patch({"debug": True, "triton.descriptive_names": False})
    def test_inductor_doesnt_mutate_shared(self):
        self._test_inductor_doesnt_mutate_shared()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @torch._inductor.config.patch({"debug": True, "triton.descriptive_names": False})
    @torch._inductor.config.patch("graph_partition", True)
    def test_inductor_doesnt_mutate_shared_graph_partition(self):
        # checks graph partition reorder does not change relative order of ops
        # when all ops are on cuda
        self._test_inductor_doesnt_mutate_shared()

    def test_dynamo_trace_allreduce(self):
        def func(inp):
            ar = _functional_collectives.all_reduce(inp, "sum", "0")
            return ar

        inputs = torch.ones(4, 4, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter)
        out = compiled(inputs)
        correct = func(inputs)
        self.assertEqual(counter.frame_count, 1)

        # should test more precisely, but the 2 is supposed to be (all_reduce, wait)
        self.assertEqual(counter.op_count, 2)
        self.assertTrue(same(out, correct))

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_trace_all_gather_tensor(self):
        def func(inp):
            ar = _functional_collectives.all_gather_single(inp, 0, "0")
            return ar

        inputs = torch.ones(4, 4, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter)
        out = compiled(inputs)
        correct = func(inputs)
        self.assertEqual(counter.frame_count, 1)

        # should test more precisely, but the 2 is supposed to be (all_gather, wait)
        self.assertEqual(counter.op_count, 2)
        self.assertTrue(same(out, correct))

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_trace_all_gather_tensor_pg(self):
        def func(inp, *, pg):
            ar = _functional_collectives.all_gather_single(inp, 0, pg)
            return ar

        inputs = torch.ones(4, 4, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        out = compiled(inputs, pg=GroupMember.WORLD)
        correct = func(inputs, pg=GroupMember.WORLD)
        self.assertEqual(counter.frame_count, 1)

        # should test more precisely, but the 2 is supposed to be (all_gather, wait)
        self.assertEqual(counter.op_count, 2)
        self.assertTrue(same(out, correct))

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_rewrite_dist_all_gather(self):
        def func(inp, out, *, pg):
            torch.distributed.all_gather_single(
                out,
                inp,
                pg,
            )

        local_size = [4, 4]
        # single-proc test
        global_size = local_size

        inputs = torch.ones(local_size, device=self.device)
        outputs = torch.empty(global_size, device=self.device)
        correct_outputs = torch.empty(global_size, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        compiled(inputs, outputs, pg=GroupMember.WORLD)
        func(inputs, correct_outputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )

        # should test more precisely, but the 3 is supposed to be (all_gather, wait, copy_)
        if counter.op_count != 3:
            raise AssertionError(f"Expected op_count == 3, got {counter.op_count}")
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_rewrite_dist_all_gather_list(self):
        def func(inp, out, *, pg):
            torch.distributed.all_gather(
                out,
                inp,
                pg,
            )

        local_size = [4, 4]
        # single-proc test
        global_size = local_size

        inputs = torch.ones(local_size, device=self.device)
        outputs = [torch.empty(global_size, device=self.device)]
        correct_outputs = [torch.empty(global_size, device=self.device)]
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        compiled(inputs, outputs, pg=GroupMember.WORLD)
        func(inputs, correct_outputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_rewrite_dist_all_gather_args_match(self):
        # Duplicated most of the structure from test_dynamo_rewrite_dist_all_gather
        # except uses kwargs to ensure rewrite has matching arg names
        def func(inp, out, *, pg):
            torch.distributed.all_gather_single(
                output_tensor=out,
                input_tensor=inp,
                group=pg,
                async_op=False,
            )

        local_size = [4, 4]
        # single-proc test
        global_size = local_size

        inputs = torch.ones(local_size, device=self.device)
        outputs = torch.empty(global_size, device=self.device)
        correct_outputs = torch.empty(global_size, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        compiled(inputs, outputs, pg=GroupMember.WORLD)
        func(inputs, correct_outputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )

        # should test more precisely, but the 3 is supposed to be (all_gather, wait, copy_)
        if counter.op_count != 3:
            raise AssertionError(f"Expected op_count == 3, got {counter.op_count}")
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_rewrite_dist_reduce_scatter(self):
        def func(inp, out, *, pg):
            torch.distributed.reduce_scatter_single(
                out,
                inp,
                group=pg,
            )

        local_size = [4, 4]
        # single-proc test
        global_size = local_size

        inputs = torch.ones(local_size, device=self.device)
        outputs = torch.empty(global_size, device=self.device)
        correct_outputs = torch.empty(global_size, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        compiled(inputs, outputs, pg=GroupMember.WORLD)
        func(inputs, correct_outputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )

        # should test more precisely, but the 3 is supposed to be (reduce_scatter, wait, copy_)
        if counter.op_count != 3:
            raise AssertionError(f"Expected op_count == 3, got {counter.op_count}")
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_rewrite_dist_reduce_scatter_list(self):
        def func(out, inp_list, *, pg):
            torch.distributed.reduce_scatter(
                out,
                inp_list,
                group=pg,
            )

        local_size = [4, 4]
        # single-proc test
        inputs = [torch.ones(local_size, device=self.device)]
        outputs = torch.empty(local_size, device=self.device)
        correct_outputs = torch.empty(local_size, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        compiled(outputs, inputs, pg=GroupMember.WORLD)
        func(correct_outputs, inputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_rewrite_dist_reduce_scatter_list_size_mismatch(self):
        def func(out, inp_list, *, pg):
            torch.distributed.reduce_scatter(
                out,
                inp_list,
                group=pg,
            )

        inputs = [torch.ones([8, 4], device=self.device)]
        outputs = torch.empty([4, 4], device=self.device)
        compiled = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            Exception,
            "reduce_scatter requires every input_list element to have the same size as output",
        ):
            compiled(outputs, inputs, pg=GroupMember.WORLD)

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_rewrite_dist_reduce_scatter_list_scalar(self):
        def func(out, inp_list, *, pg):
            torch.distributed.reduce_scatter(
                out,
                inp_list,
                group=pg,
            )

        inputs = [torch.ones([], device=self.device)]
        outputs = torch.empty([], device=self.device)
        correct_outputs = torch.empty([], device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        compiled(outputs, inputs, pg=GroupMember.WORLD)
        func(correct_outputs, inputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    @parametrize(
        "pg_mode",
        [
            "positional",
            "positional_none",
            "kwargs",
            "kwargs_none",
            "unspecified",
        ],
    )
    def test_dynamo_rewrite_dist_allreduce(self, pg_mode):
        def func(tensor, *args, **kwargs):
            torch.distributed.all_reduce(
                tensor,
                *args,
                **kwargs,
            )

        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)

        args = []
        kwargs = {}

        if pg_mode == "positional":
            args.append(torch.distributed.ReduceOp.MAX)
            args.append(GroupMember.WORLD)
        elif pg_mode == "positional_none":
            args.append(torch.distributed.ReduceOp.MAX)
            args.append(None)
        elif pg_mode == "kwargs":
            kwargs["group"] = GroupMember.WORLD
        elif pg_mode == "kwargs_none":
            kwargs["group"] = None
        else:
            if pg_mode != "unspecified":
                raise AssertionError(f"Unexpected pg_mode: {pg_mode}")

        inputs_compiled = torch.ones(2, device=self.device)
        inputs_eager = torch.ones(2, device=self.device)

        compiled(inputs_compiled, *args, **kwargs)
        func(inputs_eager, *args, **kwargs)

        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        # should test more precisely, but the 3 is supposed to be (all_reduce, wait, copy_)
        if counter.op_count != 3:
            raise AssertionError(f"Expected op_count == 3, got {counter.op_count}")
        if not same(inputs_compiled, inputs_eager):
            raise AssertionError("Expected inputs_compiled to match inputs_eager")

    def test_dynamo_rewrite_dist_all_to_all_single(self):
        def func(output, input, pg):
            torch.distributed.all_to_all_single(output, input, group=pg)

        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)

        input_compiled = torch.ones(2, device=self.device)
        input_eager = torch.ones(2, device=self.device)
        output_compiled = torch.empty(2, device=self.device)
        output_eager = torch.empty(2, device=self.device)

        compiled(output_compiled, input_compiled, GroupMember.WORLD)
        func(output_eager, input_eager, GroupMember.WORLD)

        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        if not same(output_compiled, output_eager):
            raise AssertionError("Expected output_compiled to match output_eager")

    @parametrize(
        "reduce_op",
        [
            torch.distributed.ReduceOp.SUM,
            torch.distributed.ReduceOp.AVG,
            torch.distributed.ReduceOp.PRODUCT,
            torch.distributed.ReduceOp.MIN,
            torch.distributed.ReduceOp.MAX,
        ],
    )
    def test_dynamo_rewrite_dist_allreduce_reduce_op(self, reduce_op):
        from torch.distributed._functional_collectives import REDUCE_OP_TO_STR

        def verify_rewrite(gm, _):
            ar_nodes = []
            for node in gm.graph.nodes:
                if node.target in [
                    torch.ops.c10d_functional.all_reduce,
                    torch.ops._c10d_functional.all_reduce,
                ]:
                    ar_nodes.append(node)
            self.assertEqual(len(ar_nodes), 1)
            reduce_op_str = ar_nodes[0].args[1]
            self.assertEqual(REDUCE_OP_TO_STR[reduce_op], reduce_op_str)
            return gm

        compiled = torch.compile(
            torch.distributed.all_reduce,
            backend=verify_rewrite,
            fullgraph=True,
        )
        inputs = (
            torch.ones(2, device=self.device),
            reduce_op,
            GroupMember.WORLD,
        )
        compiled(*inputs)

    @parametrize(
        "source",
        [
            "GroupMember.WORLD",
            "group.WORLD",
            "_get_default_group",
        ],
    )
    def test_dynamo_get_world_group(self, source):
        def func(tensor):
            if source == "GroupMember.WORLD":
                group = torch.distributed.GroupMember.WORLD
            elif source == "group.WORLD":
                group = torch.distributed.group.WORLD
            else:
                if source != "_get_default_group":
                    raise AssertionError(f"Unexpected source: {source}")
                group = torch.distributed.distributed_c10d._get_default_group()

            torch.distributed.all_reduce(
                tensor,
                group=group,
            )

        def verify(gm, _):
            ar_nodes = []
            for node in gm.graph.nodes:
                if node.target in [
                    torch.ops.c10d_functional.all_reduce,
                    torch.ops._c10d_functional.all_reduce,
                ]:
                    ar_nodes.append(node)
            self.assertEqual(len(ar_nodes), 1)
            return gm

        compiled = torch.compile(func, backend=verify, fullgraph=True)
        input = torch.ones(2, device=self.device)
        compiled(input)

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_support_collective_op_with_async_op_False(self):
        def func(inp, out, *, pg):
            # user explicitly set the attribute `async_op` to False,
            # there should be no graph break
            torch.distributed.reduce_scatter_single(out, inp, group=pg, async_op=False)

        local_size = [4, 4]
        # single-proc test
        global_size = local_size

        inputs = torch.ones(local_size, device=self.device)
        outputs = torch.empty(global_size, device=self.device)
        correct_outputs = torch.empty(global_size, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter)
        compiled(inputs, outputs, pg=GroupMember.WORLD)
        func(inputs, correct_outputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        if counter.op_count != 3:
            raise AssertionError(f"Expected op_count == 3, got {counter.op_count}")
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    def test_dynamo_graphbreaks_unsupported_async_op(self):
        def func(inp, out, *, pg):
            work = torch.distributed.reduce_scatter_single(
                out, inp, group=pg, async_op=True
            )
            work.wait()

        local_size = [4, 4]
        # single-proc test
        global_size = local_size

        inputs = torch.ones(local_size, device=self.device)
        outputs = torch.empty(global_size, device=self.device)
        correct_outputs = torch.empty(global_size, device=self.device)
        counter = CompileCounter()

        fullgraph_compiled = torch.compile(
            func, backend=CompileCounter(), fullgraph=True
        )
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            fullgraph_compiled(inputs, outputs, pg=GroupMember.WORLD)
        message = str(cm.exception)
        self.assertIn(
            "Dynamo can only remap synchronous torch.distributed collectives",
            message,
        )
        self.assertIn("set async_op=False", message)
        self.assertIn("torch.distributed.functional_collectives", message)
        self.assertIn("https://github.com/pytorch/pytorch/issues/119890", message)

        compiled = torch.compile(func, backend=counter)
        compiled(inputs, outputs, pg=GroupMember.WORLD)
        func(inputs, correct_outputs, pg=GroupMember.WORLD)
        if counter.frame_count != 0:
            raise AssertionError(
                f"Expected frame_count == 0, got {counter.frame_count}"
            )
        if counter.op_count != 0:
            raise AssertionError(f"Expected op_count == 0, got {counter.op_count}")
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    def test_dynamo_pg_var(self):
        def func(inp, *, pg):
            x = pg.rank() + 1 % pg.size()
            return inp + x

        local_size = [4, 4]
        inputs = torch.ones(local_size, device=self.device)
        correct_outputs = torch.empty(local_size, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter, fullgraph=True)
        outputs = compiled(inputs, pg=GroupMember.WORLD)
        correct_outputs = func(inputs, pg=GroupMember.WORLD)
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        if counter.op_count != 1:
            raise AssertionError(f"Expected op_count == 1, got {counter.op_count}")
        if not same(outputs, correct_outputs):
            raise AssertionError("Expected outputs to match correct_outputs")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_trace_reduce_scatter_tensor(self):
        def func(inp):
            ar = _functional_collectives.reduce_scatter_single(inp, "sum", 0, "0")
            return ar

        inputs = torch.ones(4, 4, device=self.device)
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter)
        out = compiled(inputs)
        correct = func(inputs)
        self.assertEqual(counter.frame_count, 1)

        # should test more precisely, but the 2 is supposed to be (reduce_scatter, wait)
        self.assertEqual(counter.op_count, 2)
        self.assertTrue(same(out, correct))

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    def test_dynamo_trace_allgather_coalesced(self):
        def func(inp, *, tag, ranks, group_size):
            ar = torch.ops.c10d_functional.all_gather_into_tensor_coalesced(
                inp, tag, ranks, group_size
            )
            return ar

        inputs = [
            torch.ones(4, 4, device=self.device),
            torch.ones(6, 6, device=self.device),
        ]
        counter = CompileCounter()
        compiled = torch.compile(func, backend=counter)
        out = compiled(inputs, **self.get_world_trs())
        correct = func(inputs, **self.get_world_trs())
        # The collective runs on the process group's stream; wait before comparing.
        out = [torch.ops.c10d_functional.wait_tensor(t) for t in out]
        correct = [torch.ops.c10d_functional.wait_tensor(t) for t in correct]
        if counter.frame_count != 1:
            raise AssertionError(
                f"Expected frame_count == 1, got {counter.frame_count}"
            )
        if counter.op_count != 3:  # It generates 2 getattr to unpack the array
            raise AssertionError(f"Expected op_count == 3, got {counter.op_count}")
        if not same(out, correct):
            raise AssertionError("Expected out to match correct")

    def test_backwards(self):
        """
        It's probably not that common to need backwards support for collectives.

        However, I wanted to at least see if it was possible to support it as a design goal.
        """

        def func(inp):
            ar = _functional_collectives.all_reduce(inp, "sum", "0")
            return ar

        input = torch.ones(4, 4, device=self.device, requires_grad=True)
        compiled = torch.compile(
            func, backend="aot_eager"
        )  # inductor bug with single-op allreduce graph
        out = compiled(input)
        out.sum().backward()

        correct_input = input.detach().clone().requires_grad_()
        correct = func(correct_input)
        correct.sum().backward()
        self.assertTrue(same(out, correct))
        self.assertTrue(same(input.grad, correct_input.grad))

    def test_meta(self):
        x = torch.rand((2, 3, 4), device="meta")
        out = torch.ops.c10d_functional.all_reduce(x, "sum", **self.get_world_trs())
        self.assertEqual(x.size(), out.size())

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @torch._inductor.config.patch({"debug": True, "triton.descriptive_names": False})
    def test_inductor_all_gather_coalesced(self):
        """
        make sure that an intermediate that's going to be reuse isn't mutated unless copied
        """

        def func(inp, *, tag, ranks, group_size):
            x = inp + 1
            tensor_list = torch.ops.c10d_functional.all_gather_into_tensor_coalesced(
                [x, inp], tag, ranks, group_size
            )
            y = x + 2
            ar0 = torch.ops.c10d_functional.wait_tensor(tensor_list[0])
            ar1 = torch.ops.c10d_functional.wait_tensor(tensor_list[1])
            # ensure other is not incorrectly aliasing ar's buffer
            other = torch.ones_like(inp) + 22
            return ar0, y, other, ar1

        inputs = torch.ones(4, 4, device=self.device)

        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, inputs, **self.get_world_trs())
        # NOTE: Make sure we are not unnecessarily copying the outputs of
        # wait_tensors before they are returned from the graph.
        (
            FileCheck()
            .check("buf0 = empty_strided")
            .check("buf6 = empty_strided")
            .check(".run(arg0_1, buf0, buf6, 16")
            .check(
                "buf1 = torch.ops._c10d_functional.all_gather_into_tensor_coalesced.default([buf0, arg0_1]"
            )
            .check("buf2 = buf1[0]")
            .check("buf3 = buf1[1]")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf2")
            .check("buf7 = buf0; del buf0  # reuse")
            .check(".run(buf7, 16")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf3")
            .check("return (buf2, buf6, buf7, buf3")
            .run(code)
        )
        out = compiled(inputs, **self.get_world_trs())
        correct = func(inputs, **self.get_world_trs())
        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @torch._inductor.config.patch({"debug": True, "triton.descriptive_names": False})
    def test_inductor_reduce_scatter_coalesced(self):
        """
        make sure that an intermediate that's going to be reuse isn't mutated unless copied
        """

        def func(inp, *, tag, ranks, group_size):
            x = inp + 1
            tensor_list = torch.ops.c10d_functional.reduce_scatter_tensor_coalesced(
                [x, inp], "sum", tag, ranks, group_size
            )
            y = x + 2
            ar0 = torch.ops.c10d_functional.wait_tensor(tensor_list[0])
            ar1 = torch.ops.c10d_functional.wait_tensor(tensor_list[1])
            # ensure other is not incorrectly aliasing ar's buffer
            other = torch.ones_like(inp) + 22
            return ar0, y, other, ar1

        inputs = torch.ones(4, 4, device=self.device)

        compiled = torch.compile(func)
        code = run_and_get_triton_code(compiled, inputs, **self.get_world_trs())
        # NOTE: The first return value should be the output of the first wait_tensor.
        # We want to make sure no unnecessary copy is made.
        (
            FileCheck()
            .check("buf0 = empty_strided")
            .check("buf6 = empty_strided")
            .check(".run(arg0_1, buf0, buf6, 16")
            .check(
                "buf1 = torch.ops._c10d_functional.reduce_scatter_tensor_coalesced.default([buf0, arg0_1]"
            )
            .check("buf2 = buf1[0]")
            .check("buf3 = buf1[1]")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf2")
            .check("buf7 = buf0; del buf0  # reuse")
            .check(".run(buf7, 16")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf3")
            .check("return (buf2, buf6, buf7, buf3")
            .run(code)
        )
        out = compiled(inputs, **self.get_world_trs())
        correct = func(inputs, **self.get_world_trs())
        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_reorder_peak_memory(self):
        """
        TODO(whc)
        - check each of the `limiting_factor` cases
        - confirm peak memory is respected in some adversarial case
        - check whether it is expected / correct that the "buf7 = buf0; del buf0  # reuse" statement materially changes
        """

        def func(inp, *, tag, ranks, group_size):
            x = inp + 1
            tensor_list = torch.ops.c10d_functional.reduce_scatter_tensor_coalesced(
                [x, inp], "sum", tag, ranks, group_size
            )
            y = x + 2
            ar0 = torch.ops.c10d_functional.wait_tensor(tensor_list[0])
            ar1 = torch.ops.c10d_functional.wait_tensor(tensor_list[1])
            # ensure other is not incorrectly aliasing ar's buffer
            other = torch.ones_like(inp) + 22
            return ar0, y, other, ar1

        inputs = torch.ones(4, 4, device=self.device)

        # get stats directly from the internal helper without affecting the real pass's signature
        node_stats: dict[BaseSchedulerNode, ReorderInfo] | None = None

        def _reorder_communication_preserving_peak_memory(
            snodes: list[BaseSchedulerNode],
        ) -> list[BaseSchedulerNode]:
            nonlocal node_stats
            (
                reordered_snodes,
                node_stats,
            ) = _reorder_communication_preserving_peak_memory_internal(snodes)
            return reordered_snodes

        with torch._inductor.config.patch(
            {
                "reorder_for_compute_comm_overlap": True,
                "reorder_for_compute_comm_overlap_passes": [
                    "sink_waits",
                    # same as reorder_communication_preserving_peak_memory but returns debug info structures directly
                    _reorder_communication_preserving_peak_memory,
                ],
            }
        ):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, inputs, **self.get_world_trs())
        # NOTE: The first return value should be the output of the first wait_tensor.
        # We want to make sure no unnecessary copy is made.
        (
            FileCheck()
            .check("buf0 = empty_strided")
            .check("buf6 = empty_strided")
            .check(".run(arg0_1, buf0, buf6, 16")
            .check(
                "buf1 = torch.ops._c10d_functional.reduce_scatter_tensor_coalesced.default([buf0, arg0_1]"
            )
            # .check("buf2 = buf1[0]")
            # .check("buf3 = buf1[1]")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf2")
            # .check("buf7 = buf0; del buf0  # reuse")
            # .check(".run(buf7, 16")
            .check("torch.ops._c10d_functional.wait_tensor.default(buf3")
            .check("return (buf2, buf6, buf7, buf3")
            .run(code)
        )
        out = compiled(inputs, **self.get_world_trs())
        correct = func(inputs, **self.get_world_trs())
        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")

        # TODO make the test case more interesting and validate the actual desired behavior
        if node_stats is None:
            raise AssertionError("Expected node_stats to not be None")
        self.assertTrue(isinstance(node_stats, dict))
        self.assertEqual(len(node_stats), 1)
        for stats in node_stats.values():
            self.assertEqual(stats.initial_exposed, 0)
            self.assertEqual(stats.limiting_factor, "None")
            self.assertEqual(stats.moves, 0)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not SM80OrLater, "bfloat16")
    @parametrize("bucket_mode", ["default", "custom_ops"])
    def test_all_gather_bucket(self, bucket_mode):
        def func(x, w, ag_0, ag_1, ag_2, ag_3, *, tag, ranks, group_size):
            # do some unrelated matmuls
            y = torch.mm(x, w)

            ag_1_cast = ag_1.to(torch.bfloat16)

            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            ag_2_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_2, group_size, group_name
            )
            ag_2_out = torch.ops.c10d_functional.wait_tensor(ag_2_out)

            ag_0 = ag_2_out + ag_0
            ag_0_cast = ag_0.to(torch.bfloat16)

            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0_cast, group_size, group_name
            )
            ag_0_out = torch.ops.c10d_functional.wait_tensor(ag_0_out)
            ag_0_out = ag_0_out * 2

            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_1_cast, group_size, group_name
            )

            ag_1_out = torch.ops.c10d_functional.wait_tensor(ag_1_out)

            ag_3_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_3, group_size, group_name
            )
            ag_3_out = torch.ops.c10d_functional.wait_tensor(ag_3_out)
            return y, ag_0_out, ag_1_out, ag_2_out, ag_3_out

        x = torch.ones(4, 384, device="cuda", dtype=torch.float32)
        w = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        ag_0 = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        ag_1 = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        ag_2 = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        ag_3 = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        inputs = [x, w, ag_0, ag_1, ag_2, ag_3]
        correct = func(*inputs, **self.get_world_trs())

        with (
            torch._inductor.config.patch(
                {
                    "bucket_all_gathers_bucket_mode": bucket_mode,
                    "reorder_for_compute_comm_overlap": False,
                    "runtime_estimations_mms_benchmark": True,
                }
            ),
            torch._inductor.config_comms.patch(
                {
                    "runtime_estimations_align_across_all_distributed_ranks": True,
                }
            ),
            # Clearing cache to cover runtime_estimations_mms_benchmark that use LocalCache
            fresh_inductor_cache(),
        ):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, *inputs, **self.get_world_trs())
        # NOTE: The first return value should be the output of the first wait_tensor.
        # We want to make sure no unnecessary copy is made.
        (
            FileCheck()
            .check("= torch.ops._c10d_functional.all_gather_into_tensor")
            .check_not("torch.ops._c10d_functional.all_gather_into_tensor_out.default(")
            .check("= torch.ops._c10d_functional.all_gather_into_tensor")
            .run(code)
        )
        out = compiled(*inputs, **self.get_world_trs())
        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_all_gather_bucket_copy_cat_fusion(self):
        """Bucketed all_gather merge uses copy_(cat(...)) which inductor fuses
        into 1 Triton kernel instead of N kernels from _foreach_copy_."""

        def func(ag_0, ag_1, ag_2, *, tag, ranks, group_size):
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0, group_size, group_name
            )
            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_1, group_size, group_name
            )
            ag_2_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_2, group_size, group_name
            )
            return (
                torch.ops.c10d_functional.wait_tensor(ag_0_out),
                torch.ops.c10d_functional.wait_tensor(ag_1_out),
                torch.ops.c10d_functional.wait_tensor(ag_2_out),
            )

        inputs = [torch.ones(64, device="cuda") for _ in range(3)]
        with torch._inductor.config.patch(
            {
                "bucket_all_gathers_fx": "all",
                "reorder_for_compute_comm_overlap": False,
            }
        ):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, *inputs, **self.get_world_trs())
        # Bucketed merge should produce 1 copy kernel (fused copy_(cat(...))),
        # not 3 separate kernels from _foreach_copy_.
        num_triton_kernels = code.count("def triton_")
        self.assertEqual(
            num_triton_kernels,
            1,
            lambda msg: f"{msg}\nExpected 1 Triton kernel for fused copy_(cat(...)), got {num_triton_kernels}",
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not SM80OrLater, "bfloat16")
    def test_all_gather_bucket_path(self):
        def func(x, w, ag_0, ag_1, *, tag, ranks, group_size):
            # do some unrelated matmuls
            y = torch.mm(x, w)

            # cast the inputs
            ag_0_cast = ag_0.to(torch.bfloat16)
            ag_1_cast = ag_1.to(torch.bfloat16)

            # first allgather
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0_cast, group_size, group_name
            )
            ag_0_out = torch.ops.c10d_functional.wait_tensor(ag_0_out)
            ag_0_out = ag_0_out * 2

            # Create dependency: second allgather input depends on first allgather output
            # This prevents fusion of the two allgather operations
            ag_1_modified = (
                ag_1_cast + ag_0_out[: ag_1_cast.shape[0]]
            )  # Use part of ag_0_out

            # second allgather (now depends on the first one)
            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_1_modified, group_size, group_name
            )
            ag_1_out = torch.ops.c10d_functional.wait_tensor(ag_1_out)

            return y, ag_0_out, ag_1_out

        x = torch.ones(4, 384, device=self.device, dtype=torch.float32)
        w = torch.ones(384, 512, device=self.device, dtype=torch.float32)
        ag_0 = torch.ones(384, 512, device=self.device, dtype=torch.float32)
        ag_1 = torch.ones(384, 512, device=self.device, dtype=torch.float32)
        inputs = [x, w, ag_0, ag_1]

        with torch._inductor.config.patch(
            {
                "bucket_all_gathers_fx": "all",
                "reorder_for_compute_comm_overlap": False,
            }
        ):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, *inputs, **self.get_world_trs())

        # shouldn't have bucketed
        FileCheck().check_count("wait_tensor.default(", 2, exactly=True).run(code)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not SM80OrLater, "bfloat16")
    @parametrize("bucket_mode", ["default", "custom_ops"])
    def test_reduce_scatter_bucket(self, bucket_mode):
        def func(x, w, rs_0, rs_1, tag, ranks, group_size):
            # do some unrelated matmuls
            y = torch.mm(x, w)

            # cast the inputs
            rs_0_cast = rs_0.to(torch.bfloat16)
            rs_1_cast = rs_1.to(torch.bfloat16)

            # reduce_scatter
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            rs_0_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                rs_0_cast, "sum", group_size, group_name
            )
            rs_1_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                rs_1_cast, "sum", group_size, group_name
            )

            # wait op
            rs_0_out = torch.ops.c10d_functional.wait_tensor(rs_0_out)
            rs_1_out = torch.ops.c10d_functional.wait_tensor(rs_1_out)

            return y, rs_0_out, rs_1_out

        # test "fsdp" mode to allow convert_element_type after wait
        def func2(x, w, rs_0, rs_1, tag, ranks, group_size):
            y, rs_0_out, rs_1_out = func(x, w, rs_0, rs_1, tag, ranks, group_size)
            return y, rs_0_out.to(torch.float32), rs_1_out.to(torch.float32)

        for f in [func, func2]:
            x = torch.ones(4, 384, device="cuda", dtype=torch.float32)
            w = torch.ones(384, 512, device="cuda", dtype=torch.float32)
            rs_0 = torch.ones(384, 512, device="cuda", dtype=torch.float32)
            rs_1 = torch.ones(384, 256, device="cuda", dtype=torch.float32)
            inputs = [x, w, rs_0, rs_1]
            f(*inputs, **self.get_world_trs())

            with torch._inductor.config.patch(
                {
                    "bucket_reduce_scatters_fx": "all",
                    "bucket_reduce_scatters_bucket_mode": bucket_mode,
                    "reorder_for_compute_comm_overlap": False,
                }
            ):
                compiled = torch.compile(f)
                compiled(*inputs, **self.get_world_trs())
                code = run_and_get_triton_code(
                    compiled, *inputs, **self.get_world_trs()
                )
            # NOTE: The first return value should be the output of the first wait_tensor.
            # We want to make sure no unnecessary copy is made.
            (
                FileCheck()
                .check_count(
                    "torch.ops._c10d_functional.reduce_scatter_tensor.default(",
                    count=1,
                    exactly=True,
                )
                .run(code)
            )
            out = compiled(*inputs, **self.get_world_trs())
            correct = f(*inputs, **self.get_world_trs())
            if not same(out, correct):
                raise AssertionError(
                    f"Expected out to match correct: {out} vs {correct}"
                )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_dedup_reduce_scatter(self):
        def func(rs_0, rs_1, tag, ranks, group_size):
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            rs_0_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                rs_0, "avg", group_size, group_name
            )
            rs_1_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                rs_1, "avg", group_size, group_name
            )
            rs_0_out = torch.ops._c10d_functional.wait_tensor(rs_0_out)
            rs_1_out = torch.ops._c10d_functional.wait_tensor(rs_1_out)
            return rs_0_out + rs_1_out

        rs_0 = torch.ones(4, 128, device="cuda")
        rs_1 = torch.ones(4, 128, device="cuda")
        inputs = [rs_0, rs_1]

        with torch._inductor.config.patch(
            {
                "dedup_reduce_scatters": True,
                "reorder_for_compute_comm_overlap": False,
            }
        ):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, *inputs, **self.get_world_trs())

        FileCheck().check_count(
            "torch.ops._c10d_functional.reduce_scatter_tensor.default(",
            count=1,
            exactly=True,
        ).run(code)

        out = compiled(*inputs, **self.get_world_trs())
        correct = func(*inputs, **self.get_world_trs())
        self.assertTrue(same(out, correct))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not SM80OrLater, "bfloat16")
    @parametrize(
        "bucket_mode", ["all"]
    )  # "all" is just a placeholder, there is only one bucketmode
    def test_all_reduce_bucket(self, bucket_mode):
        def func(x, w, ar_0, ar_1, tag, ranks, group_size):
            y = torch.mm(x, w)

            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            ar_0_out = torch.ops._c10d_functional.all_reduce.default(
                ar_0, "sum", group_name
            )
            ar_1_out = torch.ops._c10d_functional.all_reduce.default(
                ar_1, "sum", group_name
            )

            ar_0_w = torch.ops.c10d_functional.wait_tensor(ar_0_out)
            ar_1_w = torch.ops.c10d_functional.wait_tensor(ar_1_out)

            return y, ar_0_w, ar_1_w

        f = func

        x = torch.ones(4, 384, device="cuda", dtype=torch.float32)
        w = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        ar_0 = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        ar_1 = torch.ones(384, 256, device="cuda", dtype=torch.float32)
        inputs = [x, w, ar_0, ar_1]
        f(*inputs, **self.get_world_trs())

        with torch._inductor.config.patch(
            {
                "reorder_for_compute_comm_overlap": False,
                "bucket_all_reduces_fx": bucket_mode,
            }
        ):
            compiled = torch.compile(f)
            compiled(*inputs, **self.get_world_trs())
            code = run_and_get_triton_code(compiled, *inputs, **self.get_world_trs())
        # NOTE: The first return value should be the output of the first wait_tensor.
        # We want to make sure no unnecessary copy is made.
        (
            FileCheck()
            .check_count(
                "torch.ops._c10d_functional.all_reduce_.default(",
                count=1,
                exactly=True,
            )
            .run(code)
        )
        out = compiled(*inputs, **self.get_world_trs())
        correct = f(*inputs, **self.get_world_trs())
        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not SM80OrLater, "bfloat16")
    @parametrize("bucket_mode", ["custom_ops_multidtype"])
    def test_all_gather_bucket_multidtype(self, bucket_mode):
        def func(x, w, ag_0, ag_1, *, tag, ranks, group_size):
            # do some unrelated matmuls
            y = torch.mm(x, w)

            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )

            ag_0_w = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0, group_size, group_name
            )
            ag_0_out = torch.ops.c10d_functional.wait_tensor(ag_0_w)
            ag_0_out = ag_0_out * 2

            ag_1_w = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_1, group_size, group_name
            )

            ag_1_out = torch.ops.c10d_functional.wait_tensor(ag_1_w)

            return y, ag_0_out, ag_1_out

        x = torch.ones(4, 384, device="cuda", dtype=torch.float32)
        w = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        ag_0 = torch.ones(384, 512, device="cuda", dtype=torch.bfloat16)
        ag_1 = torch.ones(384, 512, device="cuda", dtype=torch.float32)
        inputs = [x, w, ag_0, ag_1]
        correct = func(*inputs, **self.get_world_trs())

        with torch._inductor.config.patch(
            {
                "bucket_all_gathers_fx": "all",
                "bucket_all_gathers_bucket_mode": bucket_mode,
                "reorder_for_compute_comm_overlap": False,
            }
        ):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, *inputs, **self.get_world_trs())
            (
                FileCheck()
                .check_count(
                    "torch.ops._c10d_functional.all_gather_into_tensor_out.default(",
                    count=1,
                    exactly=True,
                )
                .run(code)
            )
        out = compiled(*inputs, **self.get_world_trs())
        _, y_ag0, y_ag1 = out
        if y_ag0.dtype != ag_0.dtype:
            raise AssertionError(
                f"Expected y_ag0.dtype == {ag_0.dtype}, got {y_ag0.dtype}"
            )
        if y_ag1.dtype != ag_1.dtype:
            raise AssertionError(
                f"Expected y_ag1.dtype == {ag_1.dtype}, got {y_ag1.dtype}"
            )

        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not SM80OrLater, "bfloat16")
    @parametrize("bucket_mode", ["default", "custom_ops"])
    def test_reorder_peak_memory_bucketed(self, bucket_mode):
        """
        Simulate the case where a bucketing pass ran and grouped several inputs into one bucketed allgather.
        Ensure the whole bucketed group including copy-ops get moved together rather than the copy ops preventing the
        comm from moving due to data dependency.
        """

        def func(x, w, ag_0, ag_1, ag_2, ag_3, *, tag, ranks, group_size):
            # do some unrelated matmuls
            y = torch.mm(x, w)

            # cast the inputs
            ag_0_cast = ag_0.to(torch.bfloat16)
            ag_1_cast = ag_1.to(torch.bfloat16)

            # allgather
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0_cast, group_size, group_name
            )
            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_1_cast, group_size, group_name
            )

            # wait op
            ag_0_out = torch.ops.c10d_functional.wait_tensor(ag_0_out)
            ag_1_out = torch.ops.c10d_functional.wait_tensor(ag_1_out)

            rs_0_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_0_cast, "sum", group_size, group_name
            )
            rs_1_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_1_cast, "sum", group_size, group_name
            )

            # wait op
            rs_0_out = torch.ops.c10d_functional.wait_tensor(rs_0_out)
            rs_1_out = torch.ops.c10d_functional.wait_tensor(rs_1_out)
            y += torch.mm(2 * x, 2 * w)

            # cast the inputs
            ag_2_cast = ag_2.to(torch.bfloat16)
            ag_3_cast = ag_3.to(torch.bfloat16)
            ag_2_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_2_cast, group_size, group_name
            )
            ag_3_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_3_cast, group_size, group_name
            )

            # wait op
            ag_2_out = torch.ops.c10d_functional.wait_tensor(ag_2_out)
            ag_3_out = torch.ops.c10d_functional.wait_tensor(ag_3_out)

            #
            rs_2_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_2_cast, "sum", group_size, group_name
            )
            rs_3_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_3_cast, "sum", group_size, group_name
            )

            # wait op
            rs_2_out = torch.ops.c10d_functional.wait_tensor(rs_2_out)
            rs_3_out = torch.ops.c10d_functional.wait_tensor(rs_3_out)
            return (
                y,
                ag_0_out,
                ag_1_out,
                ag_2_out,
                ag_3_out,
                rs_0_out,
                rs_1_out,
                rs_2_out,
                rs_3_out,
            )

        x = torch.ones(4, 384, device=self.device, dtype=torch.float32)
        w = torch.ones(384, 512, device=self.device, dtype=torch.float32)
        ag_0 = torch.ones(1024, 512, device=self.device, dtype=torch.float32)
        ag_1 = torch.ones(512, 1024, device=self.device, dtype=torch.float32)
        ag_2 = torch.ones(1024, 512, device=self.device, dtype=torch.float32)
        ag_3 = torch.ones(512, 1024, device=self.device, dtype=torch.float32)
        inputs = [x, w, ag_0, ag_1, ag_2, ag_3]

        # get stats directly from the internal helper without affecting the real pass's signature
        node_stats: dict[BaseSchedulerNode, ReorderInfo] | None = None

        def _reorder_communication_preserving_peak_memory(
            snodes: list[BaseSchedulerNode],
        ) -> list[BaseSchedulerNode]:
            if torch._inductor.config.runtime_estimations_mms_benchmark:
                cache = get_estimate_runtime_cache()
                for snode in snodes:
                    if _get_benchmarkable_extern_fn(snode) is None:
                        continue
                    cache_key = get_estimate_runtime_cache_key_from_snode(snode)
                    if cache.lookup(cache_key) is None:
                        raise AssertionError(
                            f"Expected cache.lookup({cache_key}) to not be None"
                        )

            if torch._inductor.config_comms.runtime_estimations_align_across_all_distributed_ranks:
                for snode in snodes:
                    if snode.override_estimated_runtime is None:
                        raise AssertionError(
                            "Expected snode.override_estimated_runtime to not be None"
                        )
            nonlocal node_stats
            (
                reordered_snodes,
                node_stats,
            ) = _reorder_communication_preserving_peak_memory_internal(snodes)
            return reordered_snodes

        with (
            torch._inductor.config.patch(
                {
                    "bucket_all_gathers_fx": "all",
                    "bucket_all_gathers_bucket_mode": bucket_mode,
                    "bucket_all_gathers_fx_bucket_size_determinator": lambda _: 2,
                    "bucket_reduce_scatters_fx": "all",
                    "bucket_reduce_scatters_bucket_mode": bucket_mode,
                    "bucket_reduce_scatters_fx_bucket_size_determinator": lambda _: 2,
                    "reorder_for_compute_comm_overlap": True,
                    "reorder_for_compute_comm_overlap_passes": [
                        _reorder_communication_preserving_peak_memory,
                        sink_waits_iterative,
                        _reorder_communication_preserving_peak_memory,
                    ],
                    "allow_buffer_reuse": False,
                    "test_configs.track_memory_lifecycle": "error",
                    "runtime_estimations_mms_benchmark": True,
                }
            ),
            torch._inductor.config_comms.patch(
                {
                    "runtime_estimations_align_across_all_distributed_ranks": True,
                }
            ),
            # Clearing cache to cover runtime_estimations_mms_benchmark that use LocalCache
            fresh_inductor_cache(),
        ):
            compiled = torch.compile(func, fullgraph=True)
            code = run_and_get_triton_code(compiled, *inputs, **self.get_world_trs())

        # make sure memory tracking is codegen. the ops will then do runtime checking with assertion.
        FileCheck().check("check_memory_step").check("tracked_empty_strided").run(code)

        # NOTE: The first return value should be the output of the first wait_tensor.
        # We want to make sure no unnecessary copy is made.
        if not torch._inductor.config.triton.native_matmul:
            (
                FileCheck()
                .check_count(
                    "torch.ops._c10d_functional.all_gather_into_tensor_out.default(",
                    count=2,
                    exactly=True,
                )
                .check(
                    "extern_kernels.mm",
                )
                .check(
                    "extern_kernels.addmm",
                )
                .run(code)
            )
            (
                FileCheck()
                .check_count(
                    "torch.ops._c10d_functional.reduce_scatter_tensor.default(",
                    count=2,
                    exactly=True,
                )
                .check(
                    "extern_kernels.mm",
                )
                .check(
                    "extern_kernels.addmm",
                )
                .run(code)
            )
        out = compiled(*inputs, **self.get_world_trs())
        correct = func(*inputs, **self.get_world_trs())
        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")
        if node_stats is None:
            raise AssertionError("Expected node_stats to not be None")
        self.assertTrue(isinstance(node_stats, dict))
        self.assertEqual(len(node_stats), 4)

    @skipIfXpu  # https://github.com/intel/torch-xpu-ops/issues/1581
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_reorder_respects_wait_dep(self):
        """
        Covers the case where the output of one collective feeds the input of another collective.
        e.g. TP + FSDP - all_gather(tp+dp sharded param on TP dim) -> allgather dp_sharded buffer on DP dim
        """

        def func(inp, *, tag, ranks, group_size):
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                inp, group_size, group_name
            )
            ag_0_wait = torch.ops.c10d_functional.wait_tensor(ag_0_out)
            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0_wait, group_size, group_name
            )
            ag_1_wait = torch.ops.c10d_functional.wait_tensor(ag_1_out)
            # ensure other is not incorrectly aliasing ar's buffer
            return ag_1_wait

        inputs = torch.ones(4, 4, device=self.device)

        # get stats directly from the internal helper without affecting the real pass's signature
        node_stats: dict[BaseSchedulerNode, ReorderInfo] | None = None

        def _reorder_communication_preserving_peak_memory(
            snodes: list[BaseSchedulerNode],
        ) -> list[BaseSchedulerNode]:
            nonlocal node_stats
            (
                reordered_snodes,
                node_stats,
            ) = _reorder_communication_preserving_peak_memory_internal(snodes)
            return reordered_snodes

        with torch._inductor.config.patch(
            {
                "reorder_for_compute_comm_overlap": True,
                "reorder_for_compute_comm_overlap_passes": [
                    "sink_waits",
                    # same as reorder_communication_preserving_peak_memory but returns debug info structures directly
                    _reorder_communication_preserving_peak_memory,
                ],
            }
        ):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, inputs, **self.get_world_trs())
        # NOTE: The first return value should be the output of the first wait_tensor.
        # We want to make sure no unnecessary copy is made.
        (
            FileCheck()
            .check("all_gather")
            .check("wait")
            .check("all_gather")
            .check("wait")
            .run(code)
        )
        out = compiled(inputs, **self.get_world_trs())
        correct = func(inputs, **self.get_world_trs())
        if not same(out, correct):
            raise AssertionError(f"Expected out to match correct: {out} vs {correct}")

        # TODO make the test case more interesting and validate the actual desired behavior
        if node_stats is None:
            raise AssertionError("Expected node_stats to not be None")
        self.assertTrue(isinstance(node_stats, dict))
        self.assertEqual(len(node_stats), 2)
        for stats in node_stats.values():
            self.assertEqual(stats.moves, 0)


@requires_accelerator_dist_backend(["nccl", "xccl"])
class TestSyncDecisionCrossRanks(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return 2

    @property
    def ranks(self) -> list[int]:
        return list(range(self.world_size))

    @property
    def device(self) -> torch.device:
        device_type = torch.accelerator.current_accelerator().type
        return torch.device(f"{device_type}:{self.rank}")

    def _init_process_group(self) -> None:
        torch._inductor.config.triton.store_cubin = True
        torch._inductor.config.debug = True

        torch.get_device_module(self.device).set_device(self.device)
        store = torch.distributed.FileStore(self.file_name, self.world_size)
        backend = c10d.get_default_backend_for_device(
            torch.accelerator.current_accelerator().type
        )

        torch.distributed.init_process_group(
            backend=backend,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        torch._C._distributed_c10d._register_process_group(
            "default", torch.distributed.group.WORLD
        )

    @skip_if_lt_x_gpu(2)
    def test_sync_decision_cross_ranks(self):
        from torch._functorch.partitioners import _sync_decision_cross_ranks

        test_graph = torch.fx.Graph()
        node1 = test_graph.placeholder("x")

        ag1 = test_graph.create_node(
            "call_function",
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            (node1,),
        )
        wt1 = test_graph.create_node(
            "call_function", torch.ops._c10d_functional.wait_tensor.default, (ag1,)
        )
        wt1.meta["val"] = torch.randn(10, 10)

        ag2 = test_graph.create_node(
            "call_function",
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            (node1,),
        )
        wt2 = test_graph.create_node(
            "call_function", torch.ops._c10d_functional.wait_tensor.default, (ag2,)
        )
        wt2.meta["val"] = torch.randn(10, 20)
        if self.rank == 0:
            saved_values = [wt1]
        else:
            saved_values = [wt2]
        test_graph.output((wt1, wt2))

        self._init_process_group()
        saved_values = _sync_decision_cross_ranks(test_graph, saved_values)
        self.assertEqual(saved_values, [wt1])

    @skip_if_lt_x_gpu(2)
    def test_reversed_dict_compile_has_identical_joint_graph(self):
        from torch._dynamo.backends.common import aot_autograd
        from torch._dynamo.backends.debugging import boxed_nop
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch.fx.passes.canonicalize import (
            _is_safe_to_reorder,
            _stable_arg_key,
            _stable_kwarg_key,
            _stable_target_str,
        )

        self._init_process_group()

        class Model(torch.nn.Module):
            def forward(self, values):
                results = {}
                for key, value in values.items():
                    if key == "a":
                        local = value.sin().cos()
                        reduced = _functional_collectives.all_reduce(
                            local.detach(), "sum", "default"
                        )
                        results[key] = (local, reduced)
                    else:
                        results[key] = value.neg()
                return (
                    results["a"][1].sum() + results["a"][0].sum() + results["b"].sum()
                )

        joint_signatures = []

        def partition_fn(gm, joint_inputs, **kwargs):
            def node_key(input_node):
                return ("node", input_node.name)

            # Model a downstream joint pass that assigns names in physical
            # order after AOTAutograd's initial canonicalization.
            for ordinal, node in enumerate(gm.graph.nodes):
                if node.op != "placeholder":
                    node.name = f"late_joint_pass_{ordinal}"
            gm.recompile()

            result = min_cut_rematerialization_partition(gm, joint_inputs, **kwargs)
            joint_signatures.append(
                (
                    tuple(
                        (
                            node.name,
                            node.op,
                            _stable_target_str(node.target),
                            _stable_arg_key(node.args, node_key),
                            _stable_kwarg_key(node.kwargs, node_key),
                        )
                        for node in sorted(gm.graph.nodes, key=lambda node: node.name)
                    ),
                    tuple(
                        node.name
                        for node in gm.graph.nodes
                        if node.op not in {"placeholder", "get_attr", "output"}
                        and not _is_safe_to_reorder(node)
                    ),
                )
            )
            return result

        backend = aot_autograd(
            fw_compiler=boxed_nop,
            bw_compiler=boxed_nop,
            partition_fn=partition_fn,
            keep_inference_input_mutations=True,
        )
        a = torch.randn(4, 4, device=self.device, requires_grad=True)
        b = torch.randn(4, 4, device=self.device, requires_grad=True)
        values = {"a": a, "b": b} if self.rank == 0 else {"b": b, "a": a}

        with (
            torch._dynamo.config.patch(canonicalize_output_graph_node_order=True),
            torch._functorch.config.patch(_sync_decision_cross_ranks=True),
        ):
            loss = torch.compile(Model(), backend=backend, fullgraph=True)(values)
            loss.backward()

        self.assertIsNotNone(a.grad)
        self.assertIsNotNone(b.grad)
        self.assertEqual(len(joint_signatures), 1)
        signatures = [None for _ in range(self.world_size)]
        torch.distributed.all_gather_object(signatures, joint_signatures[0])
        self.assertEqual(signatures[0], signatures[1])

    @skip_if_lt_x_gpu(2)
    def test_sync_decision_cross_ranks_different_inputs_skips_sync(self):
        from torch._functorch.partitioners import _sync_decision_cross_ranks

        self._init_process_group()

        graph = torch.fx.Graph()
        primal = graph.placeholder("primal")
        gathered = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            (primal,),
        )
        waited = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, (gathered,)
        )
        waited.meta["val"] = torch.randn(10, 8)
        if self.rank == 0:
            saved = graph.call_function(torch.ops.aten.relu.default, (waited,))
        else:
            value = graph.call_function(torch.ops.aten.neg.default, (waited,))
            value.meta["val"] = torch.randn(10, 8)
            saved = graph.call_function(torch.ops.aten.sigmoid.default, (value,))
        saved.meta["val"] = torch.randn(10, 8)
        graph.output((saved,))

        result = _sync_decision_cross_ranks(graph, [saved])
        self.assertEqual(result, [saved])

        graph = torch.fx.Graph()
        p1 = graph.placeholder("primals_1")
        p2 = graph.placeholder("primals_2")

        # Both ranks have the same names and targets, but the inputs differ.
        if self.rank == 0:
            relu_a = graph.call_function(torch.ops.aten.relu.default, (p1,))
            relu_b = graph.call_function(torch.ops.aten.relu.default, (p2,))
        else:
            relu_a = graph.call_function(torch.ops.aten.relu.default, (p2,))
            relu_b = graph.call_function(torch.ops.aten.relu.default, (p1,))
        relu_a.meta["val"] = torch.randn(10, 8)
        relu_b.meta["val"] = torch.randn(10, 8)

        gathered = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default, (relu_a,)
        )
        waited = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, (gathered,)
        )
        waited.meta["val"] = torch.randn(10, 8)
        graph.output((waited, relu_a, relu_b))

        saved_values = [relu_a] if self.rank == 0 else [relu_b]
        result = _sync_decision_cross_ranks(graph, saved_values)
        self.assertEqual(result, saved_values)

    @skip_if_lt_x_gpu(2)
    def test_sync_decision_cross_ranks_requires_all_ranks_eligible(self):
        from torch._functorch.partitioners import _sync_decision_cross_ranks

        self._init_process_group()

        graph = torch.fx.Graph()
        primal = graph.placeholder("primal")
        if self.rank == 0:
            gathered = graph.call_function(
                torch.ops._c10d_functional.all_gather_into_tensor.default,
                (primal,),
            )
            saved = graph.call_function(
                torch.ops._c10d_functional.wait_tensor.default, (gathered,)
            )
        else:
            saved = graph.call_function(torch.ops.aten.relu.default, (primal,))
        saved.meta["val"] = torch.randn(10, 8)
        graph.output((saved,))

        with mock.patch.object(
            torch.distributed,
            "all_gather_object",
            side_effect=AssertionError("ineligible graph must not be hashed"),
        ):
            result = _sync_decision_cross_ranks(graph, [saved])
        self.assertEqual(result, [saved])

        graph = torch.fx.Graph()
        primal = graph.placeholder("primal")
        if self.rank == 0:

            def local_op(value):
                return value

            value = graph.call_function(local_op, (primal,))
        else:
            value = graph.call_function(torch.ops.aten.relu.default, (primal,))
        value.meta["val"] = torch.randn(10, 8)
        gathered = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            (value,),
        )
        waited = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, (gathered,)
        )
        waited.meta["val"] = torch.randn(10, 8)
        graph.output((waited,))

        saved_values = [value] if self.rank == 0 else [waited]
        with mock.patch.object(
            torch.distributed,
            "all_gather_object",
            side_effect=AssertionError("unstable graph signature must not be hashed"),
        ):
            result = _sync_decision_cross_ranks(graph, saved_values)
        self.assertEqual(result, saved_values)

    @skip_if_lt_x_gpu(2)
    def test_sync_decision_cross_ranks_barrier_order_mismatch_skips(self):
        from torch._functorch._aot_autograd.graph_compile import (
            _canonicalize_joint_graph,
        )
        from torch._functorch.partitioners import _sync_decision_cross_ranks
        from torch.fx.passes.canonicalize import _is_safe_to_reorder

        graph = torch.fx.Graph()
        p1 = graph.placeholder("primals_1")
        p2 = graph.placeholder("primals_2")

        def make_collective(primal):
            node = graph.call_function(
                torch.ops._c10d_functional.all_gather_into_tensor.default,
                (primal,),
            )
            node.meta["val"] = torch.randn(10, 8)
            return node

        if self.rank == 0:
            collective1 = make_collective(p1)
            collective2 = make_collective(p2)
        else:
            collective2 = make_collective(p2)
            collective1 = make_collective(p1)
        graph.output((collective1, collective2))
        gm = torch.fx.GraphModule({}, graph)
        _canonicalize_joint_graph(gm)

        barrier_order = tuple(
            node.name
            for node in graph.nodes
            if node.op == "call_function" and not _is_safe_to_reorder(node)
        )
        self._init_process_group()
        barrier_orders = [None for _ in range(self.world_size)]
        torch.distributed.all_gather_object(barrier_orders, barrier_order)
        self.assertNotEqual(barrier_orders[0], barrier_orders[1])

        saved_values = [collective1] if self.rank == 0 else [collective2]
        result = _sync_decision_cross_ranks(graph, saved_values)
        self.assertEqual(result, saved_values)

    @skip_if_lt_x_gpu(2)
    def test_sync_decision_cross_ranks_different_node_order(self):
        # Reproduces the cross-rank sync bug: when ranks have topologically
        # identical graphs but different node creation orders (from different
        # dict iteration orders in Dynamo tracing), the old name-based hash in
        # has_same_nodes returns False → sync skipped → divergent min-cut.
        #
        # Both ranks have the same topology:
        #   p1 → all_gather → wait → relu → output[0]
        #   p2 → neg → output[1]
        # But the computation nodes are created in different orders across
        # ranks, producing different graph.nodes iteration orders.
        import hashlib

        from torch._functorch._aot_autograd.graph_compile import (
            _canonicalize_joint_graph,
        )
        from torch._functorch.partitioners import _sync_decision_cross_ranks

        test_graph = torch.fx.Graph()
        p1 = test_graph.placeholder("primals_1")
        p1.meta["val"] = torch.randn(10, 8)
        p2 = test_graph.placeholder("primals_2")
        p2.meta["val"] = torch.randn(10, 8)

        if self.rank == 0:
            # Rank 0: deep path created first during tracing
            ag = test_graph.create_node(
                "call_function",
                torch.ops._c10d_functional.all_gather_into_tensor.default,
                (p1,),
            )
            wt = test_graph.create_node(
                "call_function",
                torch.ops._c10d_functional.wait_tensor.default,
                (ag,),
            )
            wt.meta["val"] = torch.randn(10, 8)
            relu_node = test_graph.create_node(
                "call_function", torch.ops.aten.relu.default, (wt,)
            )
            relu_node.meta["val"] = torch.randn(10, 8)
            neg_node = test_graph.create_node(
                "call_function", torch.ops.aten.neg.default, (p2,)
            )
            neg_node.meta["val"] = torch.randn(10, 8)
        else:
            # Rank 1: shallow path created first during tracing
            neg_node = test_graph.create_node(
                "call_function", torch.ops.aten.neg.default, (p2,)
            )
            neg_node.meta["val"] = torch.randn(10, 8)
            ag = test_graph.create_node(
                "call_function",
                torch.ops._c10d_functional.all_gather_into_tensor.default,
                (p1,),
            )
            wt = test_graph.create_node(
                "call_function",
                torch.ops._c10d_functional.wait_tensor.default,
                (ag,),
            )
            wt.meta["val"] = torch.randn(10, 8)
            relu_node = test_graph.create_node(
                "call_function", torch.ops.aten.relu.default, (wt,)
            )
            relu_node.meta["val"] = torch.randn(10, 8)

        test_graph.output((relu_node, neg_node))

        # Verify the bug condition: the old name-based hash diverges because
        # graph.nodes iteration order differs across ranks.
        node_str = "/".join(x.name for x in test_graph.nodes)
        local_hash = hashlib.sha256(node_str.encode("utf-8")).hexdigest()

        self._init_process_group()

        all_hashes = [None, None]
        torch.distributed.all_gather_object(all_hashes, local_hash)
        self.assertNotEqual(all_hashes[0], all_hashes[1])

        test_gm = torch.fx.GraphModule({}, test_graph)
        _canonicalize_joint_graph(test_gm)

        # Simulate divergent min-cut: rank 0 saves relu, rank 1 saves neg.
        if self.rank == 0:
            saved_values = [relu_node]
        else:
            saved_values = [neg_node]

        # With the canonical naming fix, sync succeeds despite different
        # node orderings. Both ranks agree on the same saved node.
        result = _sync_decision_cross_ranks(test_graph, saved_values)
        self.assertEqual(len(result), 1)

        # All ranks should agree on the result
        result_targets = [None, None]
        torch.distributed.all_gather_object(result_targets, str(result[0].target))
        self.assertEqual(result_targets[0], result_targets[1])

    @skip_if_lt_x_gpu(2)
    def test_sync_decision_cross_ranks_invalid_node_error(self):
        # Reproduces the "Node X was invalid, but is output" assertion error.
        #
        # When two ranks have isomorphic graphs with matching node names and
        # iteration order (so has_same_nodes returns True), but the same name
        # maps to structurally different nodes across ranks, the old name-based
        # sync communicates the wrong saved values. Using these wrong values
        # for backward graph extraction triggers the assertion.
        #
        # Setup: both ranks create two relu nodes in the same order, but
        # wire them to different placeholders:
        #   Rank 0: relu="relu(p1)", relu_1="relu(p2)"
        #   Rank 1: relu="relu(p2)", relu_1="relu(p1)"
        # The backward computation needs relu(p1). On rank 0 that's "relu",
        # on rank 1 that's "relu_1". Name-based sync broadcasts "relu" →
        # rank 1 gets relu(p2) instead → backward extraction fails.
        from torch._functorch._aot_autograd.descriptors import PlainAOTOutput
        from torch._functorch._aot_autograd.graph_compile import (
            _canonicalize_joint_graph,
        )
        from torch._functorch.partitioners import (
            _extract_graph_with_inputs_outputs,
            _sync_decision_cross_ranks,
        )

        test_graph = torch.fx.Graph()
        p1 = test_graph.placeholder("primals_1")
        p1.meta["val"] = torch.randn(10, 8)
        p2 = test_graph.placeholder("primals_2")
        p2.meta["val"] = torch.randn(10, 8)
        t1 = test_graph.placeholder("tangents_1")
        t1.meta["val"] = torch.randn(10, 8)

        # Both ranks create relu nodes in the same order → same auto-names.
        # But the wiring to placeholders differs across ranks.
        if self.rank == 0:
            relu_a = test_graph.create_node(
                "call_function", torch.ops.aten.relu.default, (p1,)
            )
            relu_b = test_graph.create_node(
                "call_function", torch.ops.aten.relu.default, (p2,)
            )
        else:
            relu_a = test_graph.create_node(
                "call_function", torch.ops.aten.relu.default, (p2,)
            )
            relu_b = test_graph.create_node(
                "call_function", torch.ops.aten.relu.default, (p1,)
            )
        relu_a.meta["val"] = torch.randn(10, 8)
        relu_b.meta["val"] = torch.randn(10, 8)

        # Collective (required for has_collectives to return True)
        ag = test_graph.create_node(
            "call_function",
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            (relu_a,),
        )
        wt = test_graph.create_node(
            "call_function",
            torch.ops._c10d_functional.wait_tensor.default,
            (ag,),
        )
        wt.meta["val"] = torch.randn(10, 8)

        # Backward: grad depends on relu(p1) specifically.
        # On rank 0 that's relu_a, on rank 1 that's relu_b.
        relu_p1 = relu_a if self.rank == 0 else relu_b
        grad = test_graph.create_node(
            "call_function", torch.ops.aten.mul.Tensor, (t1, relu_p1)
        )
        grad.meta["val"] = torch.randn(10, 8)

        test_graph.output((wt, relu_b, grad))
        test_gm = torch.fx.GraphModule({}, test_graph)
        _canonicalize_joint_graph(test_gm)

        self._init_process_group()

        # Each rank correctly identifies relu(p1) as the node to save.
        saved_values = [relu_p1]
        result = _sync_decision_cross_ranks(test_graph, saved_values)

        # Extract backward subgraph using the synced saved values.
        # Without the fix: wrong node → "Node mul was invalid, but is output"
        bwd_inputs = [t1] + result
        bwd_outputs = [grad]
        bwd_descs = [PlainAOTOutput(idx=0)]
        _extract_graph_with_inputs_outputs(
            test_graph, bwd_inputs, bwd_outputs, bwd_descs
        )

    @skip_if_lt_x_gpu(2)
    def test_align_runtime_estimations_across_all_distributed_ranks(self):
        from torch._inductor.ir import ExternKernel
        from torch._inductor.scheduler import (
            BaseSchedulerNode,
            ExternKernelSchedulerNode,
            GroupedSchedulerNode,
        )

        mock_node_1 = mock.create_autospec(ExternKernelSchedulerNode)
        mock_node_1.node = mock.create_autospec(ExternKernel)
        mock_node_1.node.python_kernel_name = "extern_kernels.mm"

        mock_node_2 = mock.create_autospec(ExternKernelSchedulerNode)
        mock_node_3 = mock.create_autospec(BaseSchedulerNode)
        leaves = [mock_node_1, mock_node_2, mock_node_3]
        estimates = [(0.125, 0.75, 0.5), (0.25, 0.375, 0.875)]
        for index, leaf in enumerate(leaves):
            leaf.get_name.return_value = f"op{index}"
            leaf.override_estimated_runtime = None
            leaf.get_estimated_runtime.return_value = estimates[self.rank][index]

        nested_group = object.__new__(GroupedSchedulerNode)
        nested_group.node = None
        nested_group.snodes = [mock_node_2]
        nested_group.temp_grouping = True
        nested_group.override_estimated_runtime = 99.0
        group = object.__new__(GroupedSchedulerNode)
        group.node = None
        group.snodes = [mock_node_1, nested_group]
        group.temp_grouping = False
        group.override_estimated_runtime = 99.0

        self._init_process_group()
        with comms.config.patch(estimate_op_runtime="default"):
            self.assertTrue(
                comms.align_runtime_estimations_across_all_distributed_ranks(
                    [group, mock_node_3]
                )
            )
            for leaf, expected in zip(leaves, (0.125, 0.375, 0.5)):
                self.assertEqual(leaf.override_estimated_runtime, expected)
                self.assertEqual(comms.estimate_op_runtime(leaf), expected)
                leaf.get_estimated_runtime.assert_called_once_with()
            self.assertEqual(comms.estimate_op_runtime(nested_group), 0.375)
            self.assertEqual(comms.estimate_op_runtime(group), 0.5)

    @skip_if_lt_x_gpu(2)
    def test_all_gather_comm_analysis(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        torch.cuda.set_device(self.rank)
        c10d.init_process_group(
            backend="nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(
            group_name, torch.distributed.group.WORLD
        )
        group_size = group.size()

        def func(inp, group_size, group_name):
            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                inp, group_size, group_name
            )
            ag_0_wait = torch.ops.c10d_functional.wait_tensor(ag_0_out)
            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0_wait, group_size, group_name
            )
            ag_1_wait = torch.ops.c10d_functional.wait_tensor(ag_1_out)
            return ag_1_wait

        # test for static shape input estimation
        gm = make_fx(func)(torch.ones(4, 4, device=self.device), group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_all_gather_into_tensor(n):
                valid_sizes = ["torch.Size([8, 4])", "torch.Size([16, 4])"]
                if str(n.meta["val"].size()) not in valid_sizes:
                    raise AssertionError(
                        f"Expected size in {valid_sizes}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

        # test for unbacked dynamic shape input estimation
        class TestModule(nn.Module):
            def __init__(self, group_size, group_name):
                super().__init__()
                self.group_size = group_size
                self.group_name = group_name

            def forward(self, x):
                u = x.item()
                # Use u as a dimension of a new tensor:
                y = torch.empty(u, 4, device=x.device)
                return func(y, self.group_size, self.group_name)

        inp = torch.tensor(1, device=self.device)
        model = TestModule(group_size, group_name).to(self.device)
        exported_program = torch.export.export(
            model,
            (inp,),
        )
        gm = exported_program.module()
        g = gm.graph
        for n in g.nodes:
            if is_all_gather_into_tensor(n):
                valid_sizes = ["torch.Size([2*u0, 4])", "torch.Size([4*u0, 4])"]
                if str(n.meta["val"].size()) not in valid_sizes:
                    raise AssertionError(
                        f"Expected size in {valid_sizes}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

        # test for backed dynamic shape input estimation
        inp = torch.ones(4, 4, device=self.device)
        torch._dynamo.mark_dynamic(inp, 0, min=1, max=100)
        gm = make_fx(func, tracing_mode="symbolic")(inp, group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_all_gather_into_tensor(n):
                valid_sizes = [
                    "torch.Size([16, 4])",
                    "torch.Size([2*s75, s75])",
                    "torch.Size([4*s75, s75])",
                ]
                if str(n.meta["val"].size()) not in valid_sizes:
                    raise AssertionError(
                        f"Expected size in {valid_sizes}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_comm_analysis(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        torch.cuda.set_device(self.rank)
        c10d.init_process_group(
            backend="nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(
            group_name, torch.distributed.group.WORLD
        )
        group_size = group.size()

        def func(inp, group_size, group_name):
            rs_0_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                inp, "sum", group_size, group_name
            )
            rs_0_wait = torch.ops.c10d_functional.wait_tensor(rs_0_out)
            rs_1_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                rs_0_wait, "sum", group_size, group_name
            )
            rs_1_wait = torch.ops.c10d_functional.wait_tensor(rs_1_out)
            return rs_1_wait

        # test for static shape input estimation
        gm = make_fx(func)(torch.ones(4, 4, device=self.device), group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_reduce_scatter_tensor(n):
                valid_sizes = ["torch.Size([1, 4])", "torch.Size([2, 4])"]
                if str(n.meta["val"].size()) not in valid_sizes:
                    raise AssertionError(
                        f"Expected size in {valid_sizes}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

        # test for unbacked dynamic shape input estimation
        class TestModule(nn.Module):
            def __init__(self, group_size, group_name):
                super().__init__()
                self.group_size = group_size
                self.group_name = group_name

            def forward(self, x):
                u = x.item()
                # Use u as a dimension of a new tensor:
                y = torch.empty(u, 4, device=x.device)
                return func(y, self.group_size, self.group_name)

        inp = torch.tensor(1, device=self.device)
        model = TestModule(group_size, group_name).to(self.device)
        exported_program = torch.export.export(
            model,
            (inp,),
        )
        gm = exported_program.module()
        g = gm.graph
        for n in g.nodes:
            if is_reduce_scatter_tensor(n):
                valid_sizes = ["torch.Size([(u0//2), 4])", "torch.Size([(u0//4), 4])"]
                if str(n.meta["val"].size()) not in valid_sizes:
                    raise AssertionError(
                        f"Expected size in {valid_sizes}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

        # test for backed dynamic shape input estimation
        inp = torch.ones(4, 4, device=self.device)
        torch._dynamo.mark_dynamic(inp, 0, min=1, max=100)
        gm = make_fx(func, tracing_mode="symbolic")(inp, group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_reduce_scatter_tensor(n):
                valid_sizes = [
                    "torch.Size([(s75//2), s75])",
                    "torch.Size([(s75//4), s75])",
                ]
                if str(n.meta["val"].size()) not in valid_sizes:
                    raise AssertionError(
                        f"Expected size in {valid_sizes}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

    @skip_if_lt_x_gpu(2)
    def test_all_reduce_comm_analysis(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        torch.cuda.set_device(self.rank)
        c10d.init_process_group(
            backend="nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(
            group_name, torch.distributed.group.WORLD
        )
        group_size = group.size()

        def func(inp, group_size, group_name):
            ar_0_out = torch.ops._c10d_functional.all_reduce(inp, "sum", group_name)
            ar_0_wait = torch.ops.c10d_functional.wait_tensor(ar_0_out)
            ar_1_out = torch.ops._c10d_functional.all_reduce(
                ar_0_wait, "sum", group_name
            )
            ar_1_wait = torch.ops.c10d_functional.wait_tensor(ar_1_out)
            return ar_1_wait

        # test for static shape input estimation
        gm = make_fx(func)(torch.ones(4, 4, device=self.device), group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_all_reduce_tensor(n):
                expected_size = "torch.Size([4, 4])"
                if str(n.meta["val"].size()) != expected_size:
                    raise AssertionError(
                        f"Expected size {expected_size}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

        # test for unbacked dynamic shape input estimation
        class TestModule(nn.Module):
            def __init__(self, group_size, group_name):
                super().__init__()
                self.group_size = group_size
                self.group_name = group_name

            def forward(self, x):
                u = x.item()
                # Use u as a dimension of a new tensor:
                y = torch.empty(u, 4, device=x.device)
                return func(y, self.group_size, self.group_name)

        inp = torch.tensor(1, device=self.device)
        model = TestModule(group_size, group_name).to(self.device)
        exported_program = torch.export.export(
            model,
            (inp,),
        )
        gm = exported_program.module()
        g = gm.graph
        for n in g.nodes:
            if is_all_reduce_tensor(n):
                expected_size = "torch.Size([u0, 4])"
                if str(n.meta["val"].size()) != expected_size:
                    raise AssertionError(
                        f"Expected size {expected_size}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

        # test for backed dynamic shape input estimation
        inp = torch.ones(4, 4, device=self.device)
        torch._dynamo.mark_dynamic(inp, 0, min=1, max=100)
        gm = make_fx(func, tracing_mode="symbolic")(inp, group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_all_reduce_tensor(n):
                expected_size = "torch.Size([s75, s75])"
                if str(n.meta["val"].size()) != expected_size:
                    raise AssertionError(
                        f"Expected size {expected_size}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

    @skip_if_lt_x_gpu(2)
    def test_all_to_all_comm_analysis(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        torch.cuda.set_device(self.rank)
        c10d.init_process_group(
            backend="nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(
            group_name, torch.distributed.group.WORLD
        )
        group_size = group.size()

        def func(inp, group_size, group_name):
            chunk = inp.numel() // self.world_size
            split_sizes = [chunk] * self.world_size
            a2a_0_out = torch.ops._c10d_functional.all_to_all_single(
                inp,
                split_sizes,
                split_sizes,
                group_name,
            )
            a2a_0_wait = torch.ops.c10d_functional.wait_tensor(a2a_0_out)
            a2a_1_out = torch.ops._c10d_functional.all_to_all_single(
                a2a_0_wait,
                split_sizes,
                split_sizes,
                group_name,
            )
            a2a_1_wait = torch.ops.c10d_functional.wait_tensor(a2a_1_out)
            return a2a_1_wait

        # test for static shape input estimation
        gm = make_fx(func)(
            torch.ones(group_size * 4, 1, device=self.device), group_size, group_name
        )
        g = gm.graph
        for n in g.nodes:
            if is_all_to_all_tensor(n):
                expected_size = "torch.Size([8, 1])"
                if str(n.meta["val"].size()) != expected_size:
                    raise AssertionError(
                        f"Expected size {expected_size}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

        # test for unbacked dynamic shape input estimation
        class TestModule(nn.Module):
            def __init__(self, group_size, group_name):
                super().__init__()
                self.group_size = group_size
                self.group_name = group_name

            def forward(self, x):
                u = x.item()
                # Use u as a dimension of a new tensor:
                y = torch.empty(u, 4, device=x.device)
                return func(y, self.group_size, self.group_name)

        inp = torch.tensor(1, device=self.device)
        model = TestModule(group_size, group_name).to(self.device)
        exported_program = torch.export.export(
            model,
            (inp,),
        )
        gm = exported_program.module()
        g = gm.graph
        for n in g.nodes:
            if is_all_to_all_tensor(n):
                expected_size = "torch.Size([4*u0, 4])"
                if str(n.meta["val"].size()) != expected_size:
                    raise AssertionError(
                        f"Expected size {expected_size}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                # TODO(ruisizhang123): Currently, NCCL estimation API does not support kwargs input
                # (input_split_sizes & output_split_sizes in all-to-all) with dynamic shapes.
                # est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                #     n, use_nccl_estimator=True
                # )
                # assert est_ms_nccl > 0

        # test for backed dynamic shape input estimation
        inp = torch.ones(4, 4, device=self.device)
        torch._dynamo.mark_dynamic(inp, 0, min=1, max=100)
        gm = make_fx(func, tracing_mode="symbolic")(inp, group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_all_to_all_tensor(n):
                expected_size = "torch.Size([2*(((s75**2)//2)), s75])"
                if str(n.meta["val"].size()) != expected_size:
                    raise AssertionError(
                        f"Expected size {expected_size}, got {n.meta['val'].size()}"
                    )
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                # TODO(ruisizhang123): Currently, NCCL estimation API does not support kwargs input
                # (input_split_sizes & output_split_sizes in all-to-all) with dynamic shapes.
                # est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                #     n, use_nccl_estimator=True
                # )
                # assert est_ms_nccl > 0

    @skip_if_lt_x_gpu(2)
    @requires_gloo()
    def test_regression_use_nccl_estimate_with_gloo(self):
        # Test checks that using nccl estimator option does not hard fail
        # with backends that does not support runtime estimations, e.g. gloo
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(
            group_name, torch.distributed.group.WORLD
        )
        group_size = group.size()

        def func(inp, group_size, group_name):
            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                inp, group_size, group_name
            )
            ag_0_wait = torch.ops.c10d_functional.wait_tensor(ag_0_out)
            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0_wait, group_size, group_name
            )
            ag_1_wait = torch.ops.c10d_functional.wait_tensor(ag_1_out)
            return ag_1_wait

        gm = make_fx(func)(torch.ones(4, 4), group_size, group_name)
        g = gm.graph
        for n in g.nodes:
            if is_all_gather_into_tensor(n):
                from torch._inductor.comm_analysis import (
                    estimate_nccl_collective_runtime_from_fx_node,
                )

                est_ms = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=False
                )
                if not (est_ms > 0):
                    raise AssertionError(f"Expected est_ms > 0, got {est_ms}")
                est_ms_nccl = estimate_nccl_collective_runtime_from_fx_node(
                    n, use_nccl_estimator=True
                )
                if not (est_ms_nccl > 0):
                    raise AssertionError(f"Expected est_ms_nccl > 0, got {est_ms_nccl}")

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not SM80OrLater, "bfloat16")
    def test_schedule_overlap_benchmark(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        torch.cuda.set_device(self.rank)
        c10d.init_process_group(
            backend="nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(
            group_name, torch.distributed.group.WORLD
        )
        group_size = group.size()

        def func(x, w, ag_0, ag_1, ag_2, ag_3, group_size, group_name):
            # do some unrelated matmuls
            y = torch.mm(x, w)

            # cast the inputs
            ag_0_cast = ag_0.to(torch.bfloat16)
            ag_1_cast = ag_1.to(torch.bfloat16)

            # allgather
            group_name = (
                torch.distributed.distributed_c10d._get_default_group().group_name
            )
            ag_0_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_0_cast, group_size, group_name
            )
            ag_1_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_1_cast, group_size, group_name
            )

            # wait op
            ag_0_out = torch.ops.c10d_functional.wait_tensor(ag_0_out)
            ag_1_out = torch.ops.c10d_functional.wait_tensor(ag_1_out)

            rs_0_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_0_cast, "sum", group_size, group_name
            )
            rs_1_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_1_cast, "sum", group_size, group_name
            )

            # wait op
            rs_0_out = torch.ops.c10d_functional.wait_tensor(rs_0_out)
            rs_1_out = torch.ops.c10d_functional.wait_tensor(rs_1_out)
            y += torch.mm(2 * x, 2 * w)

            # cast the inputs
            ag_2_cast = ag_2.to(torch.bfloat16)
            ag_3_cast = ag_3.to(torch.bfloat16)
            ag_2_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_2_cast, group_size, group_name
            )
            ag_3_out = torch.ops._c10d_functional.all_gather_into_tensor(
                ag_3_cast, group_size, group_name
            )

            # wait op
            ag_2_out = torch.ops.c10d_functional.wait_tensor(ag_2_out)
            ag_3_out = torch.ops.c10d_functional.wait_tensor(ag_3_out)

            #
            rs_2_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_2_cast, "sum", group_size, group_name
            )
            rs_3_out = torch.ops._c10d_functional.reduce_scatter_tensor(
                ag_3_cast, "sum", group_size, group_name
            )

            # wait op
            rs_2_out = torch.ops.c10d_functional.wait_tensor(rs_2_out)
            rs_3_out = torch.ops.c10d_functional.wait_tensor(rs_3_out)
            return (
                y,
                ag_0_out,
                ag_1_out,
                ag_2_out,
                ag_3_out,
                rs_0_out,
                rs_1_out,
                rs_2_out,
                rs_3_out,
            )

        x = torch.ones(4, 384, device=self.device, dtype=torch.float32)
        w = torch.ones(384, 512, device=self.device, dtype=torch.float32)
        ag_0 = torch.ones(1024, 512, device=self.device, dtype=torch.float32)
        ag_1 = torch.ones(512, 1024, device=self.device, dtype=torch.float32)
        ag_2 = torch.ones(1024, 512, device=self.device, dtype=torch.float32)
        ag_3 = torch.ones(512, 1024, device=self.device, dtype=torch.float32)
        inputs = [x, w, ag_0, ag_1, ag_2, ag_3]
        from torch._inductor.fx_passes.overlap_scheduling import (
            schedule_overlap_bucketing,
        )

        def _pass(
            gm: torch.fx.Graph,
        ) -> torch.fx.GraphModule:
            return schedule_overlap_bucketing(
                gm.owning_module,
                collective_bucketing=True,
                insert_overlap_deps=True,
                max_memory_increase_ratio=0.0,
                collective_estimator="benchmark",
                log_final_collectives_estimations=True,
            )

        torch._inductor.config.post_grad_custom_post_pass = _pass
        torch.compile(func, backend="inductor", fullgraph=True)(
            *inputs, group_size, group_name
        )

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_overlap_scheduling_device_put_sync(self):
        """
        Test that overlap scheduling handles async device_put correctly.

        This test exercises the pattern from torchtitan's expert_parallel.py:
        - Compute splits on GPU
        - Transfer to CPU with .to(cpu, non_blocking=True/False)
        - Use the CPU tensors in subsequent operations

        The make_all_device_put_sync function in OverlapScheduler.__init__
        protects against race conditions by converting all non_blocking=True
        device_puts to non_blocking=False. This ensures the transfer completes
        before the data is used.

        Without this protection, the overlap scheduler could reorder operations
        in a way that reads from an async-transferred tensor before the data
        is ready, causing dirty reads. While this race is timing-dependent and
        may not manifest in every run, this test verifies the pattern works
        correctly with overlap scheduling.
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        torch.cuda.set_device(self.rank)
        c10d.init_process_group(
            backend="nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(group_name, group)
        group_size = group.size()

        def overlap_pass(graph: torch.fx.Graph) -> torch.fx.GraphModule:
            """Custom pass that runs overlap scheduling and verifies device_put sync."""
            from torch._inductor.fx_passes.overlap_scheduling import (
                schedule_overlap_bucketing,
            )

            result = schedule_overlap_bucketing(
                graph.owning_module,
                collective_bucketing=False,
                insert_overlap_deps=True,
                max_memory_increase_ratio=0.05,
                collective_estimator="analytical",
            )

            # Verify all device_put nodes have non_blocking=False
            for n in result.graph.nodes:
                if (
                    n.op == "call_function"
                    and n.target == torch.ops.prims.device_put.default
                ):
                    # non_blocking can be in args (position 2) or kwargs
                    # If not specified, it defaults to False
                    non_blocking = False
                    if len(n.args) >= 3:
                        non_blocking = n.args[2]
                    elif "non_blocking" in n.kwargs:
                        non_blocking = n.kwargs["non_blocking"]
                    if non_blocking is not False:
                        raise AssertionError(
                            f"device_put has non_blocking=True after overlap scheduling: {n}"
                        )

            return result

        def func(num_tokens_per_expert, routed_input, group_size, group_name):
            """
            Pattern from expert_parallel.py:
            1. Exchange token counts via all_to_all
            2. Compute splits from CUDA tensors and transfer to CPU (one async, one sync)
            3. Convert to list with .tolist() and use in all_to_all for data routing

            The race condition occurs because:
            - input_splits is computed and transferred with non_blocking=True
            - output_splits is transferred with non_blocking=False
            - .tolist() reads from the CPU tensors
            - Without make_all_device_put_sync, overlap scheduler may reorder
              the use of input_splits before the sync transfer completes
            """
            # Exchange token counts
            num_tokens_per_expert_group = torch.ops._c10d_functional.all_to_all_single(
                num_tokens_per_expert,
                [num_tokens_per_expert.size(0) // group_size] * group_size,
                [num_tokens_per_expert.size(0) // group_size] * group_size,
                group_name,
            )
            num_tokens_per_expert_group = torch.ops._c10d_functional.wait_tensor(
                num_tokens_per_expert_group
            )

            # Compute input/output splits - one async, one sync
            # This is the critical pattern from expert_parallel.py
            input_splits = num_tokens_per_expert.view(group_size, -1).sum(dim=1)
            output_splits = num_tokens_per_expert_group.view(group_size, -1).sum(dim=1)

            # Transfer to CPU - async for input_splits, sync for output_splits
            # User relies on the sync transfer to implicitly complete the async one
            cpu_input_splits = input_splits.to(torch.device("cpu"), non_blocking=True)
            cpu_output_splits = output_splits.to(
                torch.device("cpu"), non_blocking=False
            )

            # Convert to lists - this is where the race manifests
            # If async transfer isn't complete, .tolist() reads garbage
            input_splits_list = cpu_input_splits.tolist()
            output_splits_list = cpu_output_splits.tolist()

            routed_output = torch.ops._c10d_functional.all_to_all_single(
                routed_input,
                output_splits_list,
                input_splits_list,
                group_name,
            )
            routed_output = torch.ops._c10d_functional.wait_tensor(routed_output)

            return routed_output

        # Setup inputs matching expert parallel pattern
        num_local_experts = 4
        num_experts = num_local_experts * self.world_size
        num_tokens = 512
        hidden_dim = 128
        top_k = 2

        # Random router scores for each token per expert
        tokens_expert_scores = torch.randn(
            num_tokens, num_experts, device=self.device, dtype=torch.float32
        )

        # Precompute num_tokens_per_expert from topk selection (outside compiled fn)
        with torch.no_grad():
            _, selected_experts = torch.topk(tokens_expert_scores, k=top_k, dim=1)
            flat_experts = selected_experts.reshape(-1)
            num_tokens_per_expert = torch.bincount(
                flat_experts, minlength=num_experts
            ).to(torch.int64)

        # Total routed tokens = sum of tokens per expert
        total_routed_tokens = int(num_tokens_per_expert.sum().item())
        routed_input = torch.randn(
            total_routed_tokens, hidden_dim, device=self.device, dtype=torch.float32
        )

        torch._inductor.config.post_grad_custom_post_pass = overlap_pass

        compiled_fn = torch.compile(func, backend="inductor", fullgraph=True)

        eager_out = func(num_tokens_per_expert, routed_input, group_size, group_name)
        compiled_out = compiled_fn(
            num_tokens_per_expert, routed_input, group_size, group_name
        )

        self.assertTrue(
            torch.allclose(eager_out, compiled_out, rtol=1e-3, atol=1e-3),
            "Mismatch between eager and compiled output.",
        )

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    def test_benchmark_collective_with_symint_args(self):
        """
        Test that collective benchmarking handles SymInt non-tensor arguments.

        When dynamic=True, ops like all_to_all_single receive SymInt split_sizes
        in the FX graph. The benchmark path must convert these to concrete ints
        before calling the collective.
        """
        store = c10d.FileStore(self.file_name, self.world_size)
        torch.cuda.set_device(self.rank)
        c10d.init_process_group(
            backend="nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        group = c10d.distributed_c10d._get_default_group()
        group_name = "default"
        torch._C._distributed_c10d._register_process_group(group_name, group)
        group_size = group.size()

        HIDDEN = 64

        def func(x, w, group_size, group_name):
            seq = x.shape[0]
            pad = (-seq) % group_size
            x_padded = torch.nn.functional.pad(x, (0, 0, 0, pad))
            chunk = x_padded.shape[0] // group_size
            split_sizes = [chunk] * group_size
            gathered = torch.ops._c10d_functional.all_to_all_single(
                x_padded, split_sizes, split_sizes, group_name
            )
            gathered = torch.ops.c10d_functional.wait_tensor(gathered)
            return (gathered @ w).sum()

        from torch._inductor.fx_passes.overlap_scheduling import (
            schedule_overlap_bucketing,
        )

        def _pass(gm):
            return schedule_overlap_bucketing(
                gm.owning_module,
                collective_bucketing=True,
                insert_overlap_deps=True,
                collective_estimator="benchmark",
            )

        torch._inductor.config.post_grad_custom_post_pass = _pass

        w = torch.randn(HIDDEN, HIDDEN, device=self.device)
        compiled = torch.compile(func, backend="inductor", fullgraph=True, dynamic=True)

        for n in (7, 11):
            x = torch.randn(n, HIDDEN, device=self.device)
            compiled(x, w, group_size, group_name)


@unittest.skipIf(not c10d.is_gloo_available(), "Gloo is not available")
class TestCollectiveReinplacementCPU(MultiProcessTestCase):
    def setUp(self):
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self):
        return 2

    @torch._inductor.config.patch(
        {"_collective.auto_select": False, "compile_threads": 1}
    )
    def test_all_reduce_non_contiguous_intermediate(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            "gloo", store=store, rank=self.rank, world_size=self.world_size
        )
        try:

            def f(a, b):
                intermediate = torch.mm(a, b).t()
                return (
                    _functional_collectives.all_reduce(
                        intermediate, "sum", c10d.group.WORLD
                    )
                    + 1
                )

            a = torch.arange(16, dtype=torch.float32).reshape(4, 4) + self.rank + 1
            b = torch.eye(4)
            expected = f(a.clone(), b.clone())
            with fresh_inductor_cache():
                actual = torch.compile(f, fullgraph=True)(a.clone(), b.clone())
            self.assertEqual(actual, expected)
        finally:
            c10d.destroy_process_group()


class TestCompileSyncPgCrossRanks(MultiProcessTestCase):
    """
    The compile time sync runs on a gloo process group over CPU, so unlike the rest of
    TestSyncDecisionCrossRanks these need no accelerator.
    """

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return 2

    def _init_process_group(self, timeout: datetime.timedelta | None = None) -> None:
        store = torch.distributed.FileStore(self.file_name, self.world_size)
        torch.distributed.init_process_group(
            backend="gloo",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timeout,
        )

    @requires_gloo()
    @parametrize("canonicalize", (False, True))
    def test_reversed_dict_sync_converges_saved_plan(self, canonicalize):
        from torch._dynamo.backends.common import aot_autograd
        from torch._dynamo.backends.debugging import boxed_nop
        from torch._functorch.partitioners import (
            _extract_fwd_bwd_modules,
            _is_primal,
            _sync_decision_cross_ranks,
            is_not_collective,
        )

        self._init_process_group(timeout=datetime.timedelta(seconds=40))

        def model(values):
            results = {}
            for key, value in values.items():
                local = value.relu()
                if key == "a":
                    reduced = _functional_collectives.all_reduce(
                        local.detach(), "sum", c10d.group.WORLD
                    )
                    results[key] = (local, reduced)
                else:
                    results[key] = local * 2
            return results["a"][0].sum() + results["a"][1].sum() + results["b"].sum()

        final_saved_names = []
        backward_graphs = []
        dynamo_sources = []
        relu_target = torch.ops.aten.relu.default

        def partition_fn(gm, joint_inputs, **kwargs):
            relus = [node for node in gm.graph.nodes if node.target is relu_target]
            primals = [node for node in gm.graph.nodes if _is_primal(node)]
            self.assertEqual(len(relus), 2)
            self.assertEqual(len(primals), 2)
            selected = relus if self.rank == 0 else primals
            extract = _extract_fwd_bwd_modules
            num_fw = kwargs["num_fwd_outputs"]
            extract(gm, list(selected), saved_sym_nodes=[], num_fwd_outputs=num_fw)
            physical_order = list(gm.graph.nodes)
            saved = _sync_decision_cross_ranks(gm.graph, selected)
            self.assertEqual(list(gm.graph.nodes), physical_order)
            final_saved_names.extend(node.name for node in saved)
            fw, bw = extract(gm, saved, saved_sym_nodes=[], num_fwd_outputs=num_fw)
            for module in (fw, bw):
                module.graph.eliminate_dead_code(is_impure_node=is_not_collective)
                module.graph.lint()
                module.recompile()
            backward_graphs.append(bw)
            return fw, bw

        aot_backend = aot_autograd(
            fw_compiler=boxed_nop,
            bw_compiler=boxed_nop,
            partition_fn=partition_fn,
        )

        def backend(gm, inputs):
            dynamo_sources.extend(
                node._dynamo_source.name
                for node in gm.graph.find_nodes(op="placeholder")
            )
            return aot_backend(gm, inputs)

        a = torch.tensor(
            [[-2, -0.5, 1], [3, 4, 5]], dtype=torch.float64, requires_grad=True
        )
        b = torch.tensor(
            [[1, 2, -3], [-4, 0.5, 6]], dtype=torch.float64, requires_grad=True
        )
        values = {"a": a, "b": b} if self.rank == 0 else {"b": b, "a": a}
        reference = model(values)
        expected_grads = torch.autograd.grad(reference, (a, b))
        with (
            torch._dynamo.config.patch(
                canonicalize_output_graph_node_order=canonicalize
            ),
            torch._functorch.config.patch(_sync_decision_cross_ranks=True),
        ):
            loss = torch.compile(model, backend=backend, fullgraph=True)(values)
            loss.backward()

        saved_names = [None for _ in range(self.world_size)]
        c10d.all_gather_object(saved_names, final_saved_names)
        self.assertEqual(saved_names[0], saved_names[1])
        self.assertEqual(dynamo_sources, ["L['values']['a']", "L['values']['b']"])
        self.assertEqual(len(final_saved_names), 2)
        self.assertEqual(len(backward_graphs), 1)
        self.assertNotIn(
            relu_target,
            [node.target for node in backward_graphs[0].graph.nodes],
        )
        self.assertEqual(loss, reference)
        self.assertEqual((a.grad, b.grad), expected_grads)

    def test_sync_cache_decision_cross_ranks(self):
        # A cache hit on one rank and a miss on another leaves only the missing rank
        # inside _sync_decision_cross_ranks, which desyncs the process group. The hit
        # must be discarded unless every rank hit.
        from torch._dynamo.utils import counters
        from torch._functorch._aot_autograd.autograd_cache import (
            sync_cache_decision_cross_ranks,
        )

        self._init_process_group()

        with torch._functorch.config.patch(_sync_cache_decision_cross_ranks=True):
            self.assertTrue(sync_cache_decision_cross_ranks(True))
            self.assertFalse(sync_cache_decision_cross_ranks(False))

            counters.clear()
            # Rank 0 hits, rank 1 misses.
            self.assertFalse(sync_cache_decision_cross_ranks(self.rank == 0))
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_cross_rank_miss"],
                1 if self.rank == 0 else 0,
            )

        # Disabled by default, so a lone hit survives and no collective is issued.
        self.assertEqual(
            sync_cache_decision_cross_ranks(self.rank == 0), self.rank == 0
        )

    @torch._functorch.config.patch(
        enable_autograd_cache=True, _sync_cache_decision_cross_ranks=True
    )
    @torch._inductor.config.patch(fx_graph_cache=True, compile_threads=1)
    def test_cross_rank_miss_recompiles_and_saves(self):
        # End to end through aot_module_simplified, rank 0 warm and rank 1 cold: rank 1
        # reaches the partitioner's collective alone while rank 0 sails past on its hit.
        # Rejecting that hit is only half of it, the rejected rank also has to populate
        # aot_config.cache_info or its recompile is never saved and the next compile
        # diverges all over again.
        from torch._dynamo.utils import counters
        from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache

        self._init_process_group()
        torch._C._distributed_c10d._register_process_group(
            "default", torch.distributed.group.WORLD
        )
        expected = torch.full((4, 4), self.world_size + 1.0)

        def fn(x):
            return _functional_collectives.all_reduce(x, "sum", "default") + 1

        def compile_and_run():
            counters.clear()
            torch._dynamo.reset()
            self.assertEqual(torch.compile(fn)(torch.ones(4, 4)), expected)

        # Each rank gets its own cache dir, so the clear below only cools rank 1.
        with fresh_inductor_cache():
            compile_and_run()
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

            if self.rank == 1:
                AOTAutogradCache.clear()

            compile_and_run()
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_cross_rank_miss"],
                1 if self.rank == 0 else 0,
            )
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

            # Both ranks are warm again, so the hit survives the sync and is usable.
            compile_and_run()
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_cross_rank_miss"], 0
            )

    def test_compile_sync_pg_built_for_partitioner_sync_alone(self):
        # _sync_decision_cross_ranks builds the pg lazily on the partitioner path, which
        # a partial cache hit leaves to the ranks that missed. Building a group on a
        # subset of ranks hangs and desyncs _world.group_count, so it has to happen here,
        # where every rank is, even though the decision itself passes straight through.
        from torch._dynamo import distributed as dynamo_distributed
        from torch._functorch._aot_autograd.autograd_cache import (
            sync_cache_decision_cross_ranks,
        )

        self._init_process_group()
        self.assertIsNone(dynamo_distributed._COMPILE_SYNC_PG)

        with torch._functorch.config.patch(_sync_decision_cross_ranks=True):
            # A build without gloo has nothing to prime, and priming must not be what
            # surfaces that: the partitioner still raises, and only for the graphs it
            # syncs, rather than every compile that gets here.
            with mock.patch.object(c10d, "is_gloo_available", return_value=False):
                self.assertTrue(sync_cache_decision_cross_ranks(True))
            self.assertIsNone(dynamo_distributed._COMPILE_SYNC_PG)

            self.assertTrue(sync_cache_decision_cross_ranks(True))
            self.assertFalse(sync_cache_decision_cross_ranks(False))

        self.assertIsNotNone(dynamo_distributed._COMPILE_SYNC_PG)

    def test_compile_sync_pg_without_gloo(self):
        from torch._dynamo.distributed import get_compile_sync_pg

        self._init_process_group()

        with mock.patch.object(c10d, "is_gloo_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "a build of PyTorch with gloo"):
                get_compile_sync_pg()

    def test_compile_sync_pg_inherits_default_timeout(self):
        from torch._dynamo.distributed import get_compile_sync_pg

        timeout = datetime.timedelta(seconds=120)
        self._init_process_group(timeout=timeout)

        pg = get_compile_sync_pg()
        device = torch.device(c10d.distributed_c10d._get_object_coll_device(pg))
        self.assertEqual(pg._get_backend(device).options._timeout, timeout)


class TestNodeGroupNameResolution(torch._dynamo.test_case.TestCase):
    """Unit tests for Node-typed group_name handling in bucketing.

    In compile-on-one-rank graphs, collective ops receive
    their group_name as an FX Node reference rather than a string literal.
    These tests verify the resolution helpers work correctly.
    """

    def _make_graph_with_pg_node(self, group_name_str: str):
        class MockPG:
            def __init__(self, name: str):
                self.group_name = name

        graph = torch.fx.Graph()
        pg_node = graph.placeholder("group_name")
        pg_node.meta["val"] = MockPG(group_name_str)
        input_node = graph.placeholder("input")
        input_node.meta["val"] = torch.empty(4, dtype=torch.float32)
        return graph, pg_node, input_node

    def test_resolve_group_name_string(self):
        from torch._inductor.fx_passes.bucketing import _resolve_group_name

        self.assertEqual(_resolve_group_name("pg0"), "pg0")

    def test_resolve_group_name_node(self):
        from torch._inductor.fx_passes.bucketing import _resolve_group_name

        graph, pg_node, _ = self._make_graph_with_pg_node("pg0")
        self.assertEqual(_resolve_group_name(pg_node), "pg0")

    def test_ag_group_key_with_node_group_name(self):
        from torch._inductor.fx_passes.bucketing import _ag_group_key

        graph, pg_node, input_node = self._make_graph_with_pg_node("pg0")
        ag_node = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            args=(input_node, 2, pg_node),
        )
        ag_node.meta["val"] = torch.empty(8, dtype=torch.float32)
        self.assertEqual(_ag_group_key(ag_node), ("pg0", torch.float32, None))

    def test_rs_group_key_with_node_group_name(self):
        from torch._inductor.fx_passes.bucketing import _rs_group_key

        graph, pg_node, input_node = self._make_graph_with_pg_node("pg0")
        rs_node = graph.call_function(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            args=(input_node, "sum", 2, pg_node),
        )
        rs_node.meta["val"] = torch.empty(2, dtype=torch.float32)
        self.assertEqual(_rs_group_key(rs_node), ("pg0", "sum", torch.float32, None))

    def test_ar_group_key_with_node_group_name(self):
        from torch._inductor.fx_passes.bucketing import _ar_group_key

        graph, pg_node, input_node = self._make_graph_with_pg_node("pg0")
        ar_node = graph.call_function(
            torch.ops._c10d_functional.all_reduce.default,
            args=(input_node, "sum", pg_node),
        )
        ar_node.meta["val"] = torch.empty(4, dtype=torch.float32)
        self.assertEqual(_ar_group_key(ar_node), ("pg0", "sum", torch.float32, None))


def _build_graph_with_duplicate_rs(
    n_duplicates: int,
) -> torch.fx.GraphModule:
    fake_mode = torch._subclasses.FakeTensorMode()
    graph = torch.fx.Graph()

    placeholders = []
    for i in range(n_duplicates):
        ph = graph.placeholder(f"input_{i}")
        ph.meta["val"] = fake_mode.from_tensor(torch.randn(10, 128))
        placeholders.append(ph)

    rs_target = torch.ops._c10d_functional.reduce_scatter_tensor.default
    wait_target = torch.ops._c10d_functional.wait_tensor.default
    add_target = torch.ops.aten.add.Tensor

    waits = []
    for ph in placeholders:
        rs = graph.call_function(rs_target, args=(ph, "avg", 2, "0"))
        rs.meta["val"] = fake_mode.from_tensor(torch.randn(5, 128))
        wait = graph.call_function(wait_target, args=(rs,))
        wait.meta["val"] = fake_mode.from_tensor(torch.randn(5, 128))
        waits.append(wait)

    result = waits[0]
    for wait in waits[1:]:
        add_node = graph.call_function(add_target, args=(result, wait))
        add_node.meta["val"] = fake_mode.from_tensor(torch.randn(5, 128))
        result = add_node

    graph.output(result)

    return torch.fx.GraphModule(torch.nn.Module(), graph)


class TestDedupReduceScatter(torch._dynamo.test_case.TestCase):
    def setUp(self):
        super().setUp()
        if not c10d.is_initialized():
            store = c10d.HashStore()
            c10d.init_process_group(backend="fake", store=store, rank=0, world_size=2)

    def tearDown(self):
        super().tearDown()
        if c10d.is_initialized():
            c10d.destroy_process_group()

    def _count_ops(self, gm, target):
        return sum(
            1 for n in gm.graph.nodes if n.op == "call_function" and n.target is target
        )

    def test_two_duplicate_rs(self):
        from torch._inductor.fx_passes.fsdp import dedup_fsdp_reduce_scatter

        gm = _build_graph_with_duplicate_rs(2)

        rs_target = torch.ops._c10d_functional.reduce_scatter_tensor.default
        wait_target = torch.ops._c10d_functional.wait_tensor.default
        add_target = torch.ops.aten.add.Tensor

        self.assertEqual(self._count_ops(gm, rs_target), 2)
        self.assertEqual(self._count_ops(gm, wait_target), 2)
        self.assertEqual(self._count_ops(gm, add_target), 1)

        dedup_fsdp_reduce_scatter(gm)

        self.assertEqual(self._count_ops(gm, rs_target), 1)
        self.assertEqual(self._count_ops(gm, wait_target), 1)
        self.assertEqual(self._count_ops(gm, add_target), 1)

        # 2 placeholders + 3 call_function (add, rs, wait) + 1 output
        self.assertEqual(len(list(gm.graph.nodes)), 6)

        fn_nodes = [n for n in gm.graph.nodes if n.op == "call_function"]
        self.assertIs(fn_nodes[0].target, add_target)
        self.assertIs(fn_nodes[1].target, rs_target)
        self.assertIs(fn_nodes[2].target, wait_target)

        # The add operates on pre-scatter inputs (10, 128), not
        # post-scatter outputs (5, 128).
        self.assertEqual(fn_nodes[0].meta["val"].shape, (10, 128))
        self.assertEqual(fn_nodes[1].meta["val"].shape, (5, 128))
        self.assertEqual(fn_nodes[2].meta["val"].shape, (5, 128))

    def test_four_duplicate_rs(self):
        from torch._inductor.fx_passes.fsdp import dedup_fsdp_reduce_scatter

        gm = _build_graph_with_duplicate_rs(4)

        rs_target = torch.ops._c10d_functional.reduce_scatter_tensor.default
        wait_target = torch.ops._c10d_functional.wait_tensor.default
        add_target = torch.ops.aten.add.Tensor

        self.assertEqual(self._count_ops(gm, rs_target), 4)
        self.assertEqual(self._count_ops(gm, wait_target), 4)
        self.assertEqual(self._count_ops(gm, add_target), 3)

        dedup_fsdp_reduce_scatter(gm)

        self.assertEqual(self._count_ops(gm, rs_target), 1)
        self.assertEqual(self._count_ops(gm, wait_target), 1)
        self.assertEqual(self._count_ops(gm, add_target), 3)

        fn_nodes = [n for n in gm.graph.nodes if n.op == "call_function"]
        for n in fn_nodes[:3]:
            self.assertIs(n.target, add_target)
        self.assertIs(fn_nodes[3].target, rs_target)
        self.assertIs(fn_nodes[4].target, wait_target)

    def test_no_fusion_different_rs_args(self):
        from torch._inductor.fx_passes.fsdp import dedup_fsdp_reduce_scatter

        graph = torch.fx.Graph()

        ph_a = graph.placeholder("input_a")
        ph_a.meta["val"] = torch.randn(10, 128)
        ph_b = graph.placeholder("input_b")
        ph_b.meta["val"] = torch.randn(10, 128)

        rs_target = torch.ops._c10d_functional.reduce_scatter_tensor.default
        wait_target = torch.ops._c10d_functional.wait_tensor.default
        add_target = torch.ops.aten.add.Tensor

        rs_a = graph.call_function(rs_target, args=(ph_a, "avg", 2, "0"))
        rs_a.meta["val"] = torch.randn(5, 128)
        wait_a = graph.call_function(wait_target, args=(rs_a,))
        wait_a.meta["val"] = torch.randn(5, 128)

        # Different group name "1" vs "0" above — can't fuse across groups
        rs_b = graph.call_function(rs_target, args=(ph_b, "avg", 2, "1"))
        rs_b.meta["val"] = torch.randn(5, 128)
        wait_b = graph.call_function(wait_target, args=(rs_b,))
        wait_b.meta["val"] = torch.randn(5, 128)

        add_node = graph.call_function(add_target, args=(wait_a, wait_b))
        add_node.meta["val"] = torch.randn(5, 128)
        graph.output(add_node)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        dedup_fsdp_reduce_scatter(gm)

        self.assertEqual(self._count_ops(gm, rs_target), 2)

    def test_no_fusion_nonlinear_reduce_op(self):
        from torch._inductor.fx_passes.fsdp import dedup_fsdp_reduce_scatter

        graph = torch.fx.Graph()

        ph_a = graph.placeholder("input_a")
        ph_a.meta["val"] = torch.randn(10, 128)
        ph_b = graph.placeholder("input_b")
        ph_b.meta["val"] = torch.randn(10, 128)

        rs_target = torch.ops._c10d_functional.reduce_scatter_tensor.default
        add_target = torch.ops.aten.add.Tensor

        # "max" is non-linear — RS(a) + RS(b) != RS(a + b) for max
        rs_a = graph.call_function(rs_target, args=(ph_a, "max", 2, "0"))
        rs_a.meta["val"] = torch.randn(5, 128)
        wait_a = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, args=(rs_a,)
        )
        wait_a.meta["val"] = torch.randn(5, 128)

        rs_b = graph.call_function(rs_target, args=(ph_b, "max", 2, "0"))
        rs_b.meta["val"] = torch.randn(5, 128)
        wait_b = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, args=(rs_b,)
        )
        wait_b.meta["val"] = torch.randn(5, 128)

        add_node = graph.call_function(add_target, args=(wait_a, wait_b))
        add_node.meta["val"] = torch.randn(5, 128)
        graph.output(add_node)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        dedup_fsdp_reduce_scatter(gm)

        self.assertEqual(self._count_ops(gm, rs_target), 2)

    def test_no_fusion_wait_has_other_users(self):
        from torch._inductor.fx_passes.fsdp import dedup_fsdp_reduce_scatter

        graph = torch.fx.Graph()

        ph_a = graph.placeholder("input_a")
        ph_a.meta["val"] = torch.randn(10, 128)
        ph_b = graph.placeholder("input_b")
        ph_b.meta["val"] = torch.randn(10, 128)

        rs_target = torch.ops._c10d_functional.reduce_scatter_tensor.default
        wait_target = torch.ops._c10d_functional.wait_tensor.default
        add_target = torch.ops.aten.add.Tensor
        neg_target = torch.ops.aten.neg.default

        rs_a = graph.call_function(rs_target, args=(ph_a, "avg", 2, "0"))
        rs_a.meta["val"] = torch.randn(5, 128)
        wait_a = graph.call_function(wait_target, args=(rs_a,))
        wait_a.meta["val"] = torch.randn(5, 128)

        rs_b = graph.call_function(rs_target, args=(ph_b, "avg", 2, "0"))
        rs_b.meta["val"] = torch.randn(5, 128)
        wait_b = graph.call_function(wait_target, args=(rs_b,))
        wait_b.meta["val"] = torch.randn(5, 128)

        # wait_b has 2 users (neg + add) — can't fuse since the RS result is needed independently
        other_use = graph.call_function(neg_target, args=(wait_b,))
        other_use.meta["val"] = torch.randn(5, 128)

        add_node = graph.call_function(add_target, args=(wait_a, wait_b))
        add_node.meta["val"] = torch.randn(5, 128)

        graph.output((add_node, other_use))

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        dedup_fsdp_reduce_scatter(gm)

        self.assertEqual(self._count_ops(gm, rs_target), 2)

    def test_no_fusion_different_dtypes(self):
        from torch._inductor.fx_passes.fsdp import dedup_fsdp_reduce_scatter

        graph = torch.fx.Graph()

        ph_a = graph.placeholder("input_a")
        ph_a.meta["val"] = torch.randn(10, 128, dtype=torch.float32)
        ph_b = graph.placeholder("input_b")
        # Different dtype: bf16 vs f32
        ph_b.meta["val"] = torch.randn(10, 128, dtype=torch.bfloat16)

        rs_target = torch.ops._c10d_functional.reduce_scatter_tensor.default
        add_target = torch.ops.aten.add.Tensor

        rs_a = graph.call_function(rs_target, args=(ph_a, "avg", 2, "0"))
        rs_a.meta["val"] = torch.randn(5, 128, dtype=torch.float32)
        wait_a = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, args=(rs_a,)
        )
        wait_a.meta["val"] = torch.randn(5, 128, dtype=torch.float32)

        rs_b = graph.call_function(rs_target, args=(ph_b, "avg", 2, "0"))
        rs_b.meta["val"] = torch.randn(5, 128, dtype=torch.bfloat16)
        wait_b = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, args=(rs_b,)
        )
        wait_b.meta["val"] = torch.randn(5, 128, dtype=torch.bfloat16)

        add_node = graph.call_function(add_target, args=(wait_a, wait_b))
        add_node.meta["val"] = torch.randn(5, 128)
        graph.output(add_node)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        dedup_fsdp_reduce_scatter(gm)

        self.assertEqual(self._count_ops(gm, rs_target), 2)


instantiate_parametrized_tests(TestCompileSyncPgCrossRanks)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
