# Owner(s): ["oncall: distributed"]

import difflib
import functools
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import torch
import torch.compiler.config as compiler_config
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
import torch.utils._pytree as pytree
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_chunks
from torch.distributed.tensor.parallel import parallelize_module, RowwiseParallel
from torch.distributed.tensor.placement_types import _StridedShard
from torch.fx._graph_pickler import GraphPickler, Options
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    requires_multigpu,
    run_tests,
    skipIfXpu,
    TEST_WITH_DEV_DBG_ASAN,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils._triton import has_triton


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)

device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"
device_module = torch.get_device_module(device_type)


def extract_graph(fx_g, _, graph_cell):
    """Extract the FX graph code into a mutable cell."""
    graph_cell[0] = fx_g.code
    return fx_g


class CaptureGraphs(CustomGraphPass):
    """An inductor custom pass that records ``fn(graph)`` for every graph it sees."""

    def __init__(self, fn=lambda graph: graph.python_code("self").src):
        self.fn = fn
        self.graphs = []

    def __call__(self, graph):
        self.graphs.append(self.fn(graph))

    def uuid(self):
        return None


def device_operands(graph):
    operands = pytree.tree_leaves([(n.args, n.kwargs) for n in graph.nodes])
    return [a for a in operands if isinstance(a, torch.device)]


class TestCompileOnOneRank(DTensorTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _assert_graphs_identical_across_ranks(self, local_graph_code, device_type):
        """Gather compiled graph code from all ranks and assert they are identical."""
        self.assertIsNotNone(local_graph_code, "Graph was not captured")

        graph_bytes = local_graph_code.encode("utf-8")
        graph_tensor = torch.tensor(
            list(graph_bytes), dtype=torch.uint8, device=device_type
        )

        # Pad to same length across ranks
        local_len = torch.tensor(
            [len(graph_bytes)], dtype=torch.int64, device=device_type
        )
        all_lens = [
            torch.zeros(1, dtype=torch.int64, device=device_type)
            for _ in range(self.world_size)
        ]
        dist.all_gather(all_lens, local_len)
        max_len = int(max(l.item() for l in all_lens))

        padded_tensor = torch.zeros(max_len, dtype=torch.uint8, device=device_type)
        padded_tensor[: len(graph_bytes)] = graph_tensor

        all_graphs = [
            torch.zeros(max_len, dtype=torch.uint8, device=device_type)
            for _ in range(self.world_size)
        ]
        dist.all_gather(all_graphs, padded_tensor)

        graph_codes = []
        for graph_t, len_t in zip(all_graphs, all_lens):
            length = int(len_t.item())
            graph_str = bytes(graph_t[:length].tolist()).decode("utf-8")
            graph_codes.append(graph_str)

        rank0_graph = graph_codes[0]
        for rank, graph_code in enumerate(graph_codes[1:], start=1):
            if rank0_graph != graph_code:
                diff = difflib.unified_diff(
                    rank0_graph.splitlines(keepends=True),
                    graph_code.splitlines(keepends=True),
                    fromfile="rank0_graph",
                    tofile=f"rank{rank}_graph",
                )
                diff_str = "".join(diff)
                self.fail(
                    f"Graph on rank {rank} differs from rank 0. "
                    f"This indicates rank-specific literals were baked into the graph.\n"
                    f"Unified diff:\n{diff_str}"
                )

    def _compile_and_capture_graph(self, model):
        """Compile model with a graph-capturing backend and return the graph cell."""
        fw_graph_cell = [None]
        fw_compiler = functools.partial(extract_graph, graph_cell=fw_graph_cell)

        from functorch.compile import min_cut_rematerialization_partition
        from torch._dynamo.backends.common import aot_autograd

        aot_eager_graph = aot_autograd(
            fw_compiler=fw_compiler,
            bw_compiler=fw_compiler,
            partition_fn=min_cut_rematerialization_partition,
        )

        compiled_model = torch.compile(model, backend=aot_eager_graph)
        return compiled_model, fw_graph_cell

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_compiled_rowwise_embedding_graph_consistency(self, device):
        """Test that compiled graphs are identical across all ranks.

        When rowwise sharded embeddings are compiled with torch.compile, the
        _MaskPartial._mask_tensor() function generates bounds checking
        operations (lt, ge, sub, index_put) with rank-specific values that get
        baked into the compiled graph:
        - Rank 0: lt(index, 0), ge(index, 64), sub(index, 0)
        - Rank 1: lt(index, 64), ge(index, 128), sub(index, 64)

        These values should be symbolic/dynamic, not baked-in literals, to
        ensure graph consistency across ranks.
        """
        device_type = torch.device(device).type
        mesh = init_device_mesh(device_type, (self.world_size,))

        class Network(nn.Module):
            def __init__(self, num_embeddings, embedding_dim, device):
                super().__init__()
                self.tok_embeddings = nn.Embedding(
                    num_embeddings, embedding_dim, device=device
                )

            def forward(self, x):
                return self.tok_embeddings(x)

        torch.manual_seed(0)
        num_embeddings = 256
        embedding_dim = 64

        model = Network(num_embeddings, embedding_dim, device=device_type)

        parallelize_module(
            model,
            mesh,
            {
                "tok_embeddings": RowwiseParallel(
                    input_layouts=Replicate(),
                    output_layouts=Shard(1),
                ),
            },
        )

        compiled_model, fw_graph_cell = self._compile_and_capture_graph(model)

        torch.manual_seed(42)
        inp = torch.randint(0, num_embeddings, (64, 16), device=device_type)
        replicated_inp = DTensor.from_local(inp, mesh, [Replicate()], run_check=False)

        compiled_model(replicated_inp)
        self._assert_graphs_identical_across_ranks(fw_graph_cell[0], device_type)

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_all_reduce_with_explicit_pg_input(self, device):
        device_type = torch.device(device).type
        pg = dist.distributed_c10d._get_default_group()

        def f(t, group):
            t = t.clone()
            dist.all_reduce(t, group=group)
            return t + 1

        x = torch.arange(4, dtype=torch.float32, device=device_type)
        opt = torch.compile(f, backend="inductor", fullgraph=True)
        out = opt(x, pg)
        self.assertEqual(out, f(x, pg))

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_replicate_to_partial_sum_integer(self, device):
        """add(R, P(sum)) partitions the integer Replicate operand to
        Partial("sum") without dividing: mesh coordinate 0 keeps the value and
        the other ranks hold zeros. The coordinate is symbolic here, so the
        split must not branch on it in Python.
        """
        device_type = torch.device(device).type
        mesh = self.build_device_mesh()
        r = DTensor.from_local(
            torch.tensor([7, -3], device=device_type), mesh, [Replicate()]
        )
        p = DTensor.from_local(
            torch.tensor([1, 2], device=device_type), mesh, [Partial("sum")]
        )

        def f(r, p):
            return (r + p).to_local()

        out = torch.compile(f, backend="aot_eager", fullgraph=True)(r, p)
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(out, f(r, p))
        self.assertEqual(out, torch.tensor([8, -1]) if self.rank == 0 else p.to_local())

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_collective_reads_its_group_from_the_graph_input(self, device):
        # https://github.com/pytorch/pytorch/issues/209344
        if self.world_size < 4:
            self.skipTest("needs four ranks")
        tp = [dist.new_group(r) for r in ([0, 1], [2, 3])][self.rank // 2]
        dp = [dist.new_group(r) for r in ([0, 2], [1, 3])][self.rank % 2]

        def f(x, group):
            return funcol.all_reduce(x, "sum", group)

        device_type = torch.device(device).type
        opt, fw_graph_cell = self._compile_and_capture_graph(f)
        x = torch.full((1,), 10.0**self.rank, device=device_type)
        self.assertEqual(opt(x, tp), f(x, tp))
        self.assertNotIn("_opaque_obj", fw_graph_cell[0])
        fw_graph_cell[0] = None
        self.assertEqual(opt(x, dp), f(x, dp))
        self.assertIsNone(fw_graph_cell[0], "a group of the same size recompiled")

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_backward_through_collective_with_pg_input(self, device):
        from torch._dynamo.testing import CompileCounterWithBackend
        from torch._dynamo.utils import counters
        from torch._inductor.utils import fresh_cache

        if self.world_size < 4:
            self.skipTest("needs four ranks")
        tp = [dist.new_group(r) for r in ([0, 1], [2, 3])][self.rank // 2]
        dp = [dist.new_group(r) for r in ([0, 2], [1, 3])][self.rank % 2]

        def f(x, w, group):
            return funcol.all_reduce(x @ w, "sum", group).sin().sum()

        device_type = torch.device(device).type
        torch.manual_seed(self.rank)
        x = torch.randn(4, 4, device=device_type)
        w = torch.randn(4, 4, device=device_type, requires_grad=True)
        for backend in ("aot_eager", "inductor"):
            cnt = CompileCounterWithBackend(backend)
            opt = torch.compile(f, backend=cnt, fullgraph=True)
            with fresh_cache():
                for group in (tp, dp):
                    expected = torch.autograd.grad(f(x, w, group), w)[0]
                    actual = torch.autograd.grad(opt(x, w, group), w)[0]
                    self.assertEqual(actual, expected)
            self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_pickle_error"], 0)

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_pg_input_stays_apart_from_the_group_of_a_mesh(self, device):
        from torch._dynamo.testing import CompileCounterWithBackend

        if self.world_size < 4:
            self.skipTest("needs four ranks")
        device_type = torch.device(device).type
        mesh = init_device_mesh(device_type, (2, 2))

        def f(x, w, mesh, group):
            # The trace reads the first group from the mesh inside the graph.
            y = funcol.all_reduce(x @ w, "sum", (mesh, 0))
            # x differs by rank, so a backward over the wrong group changes the gradient.
            return (funcol.all_reduce(y, "sum", group) * x).sin().sum()

        torch.manual_seed(self.rank)
        x = torch.randn(4, 4, device=device_type)
        w = torch.randn(4, 4, device=device_type, requires_grad=True)
        cnt = CompileCounterWithBackend("aot_eager")
        opt = torch.compile(f, backend=cnt, fullgraph=True)
        # First the very group the mesh holds, then another of the same size.
        for group in (mesh.get_group(0), mesh.get_group(1)):
            expected = torch.autograd.grad(f(x, w, mesh, group), w)[0]
            actual = torch.autograd.grad(opt(x, w, mesh, group), w)[0]
            self.assertEqual(actual, expected)
        self.assertEqual(cnt.frame_count, 1)

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_group_of_another_size_recompiles(self, device):
        from torch._dynamo.testing import CompileCounterWithBackend

        if self.world_size < 4:
            self.skipTest("needs four ranks")
        pair = [dist.new_group(r) for r in ([0, 1], [2, 3])][self.rank // 2]

        def f(x, group):
            return funcol.all_gather_single(x, 0, group)

        device_type = torch.device(device).type
        cnt = CompileCounterWithBackend("aot_eager")
        opt = torch.compile(f, backend=cnt, fullgraph=True)
        x = torch.full((1,), float(self.rank), device=device_type)
        for group in (pair, dist.distributed_c10d._get_default_group()):
            self.assertEqual(opt(x, group), f(x, group))
        self.assertEqual(cnt.frame_count, 2)

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_group_of_another_backend_recompiles(self, device):
        from torch._dynamo.testing import CompileCounterWithBackend

        device_type = torch.device(device).type
        backend = f"{device_type}:{self.backend_str(device_type)}"
        # The same ranks three times: the default group, a group created from a
        # device:backend config, and one whose backend does not communicate.
        groups = (
            dist.distributed_c10d._get_default_group(),
            dist.new_group(backend=backend),
            dist.new_group(backend="fake"),
        )

        def f(x, group):
            return funcol.all_reduce(x, "sum", group)

        cnt = CompileCounterWithBackend("aot_eager")
        opt = torch.compile(f, backend=cnt, fullgraph=True)
        x = torch.full((1,), 10.0**self.rank, device=device_type)
        for group in groups:
            self.assertEqual(opt(x, group), f(x, group))
        self.assertEqual(cnt.frame_count, len(groups))

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_compiled_dtensor_rng_op_graph_consistency(self, device):
        """Compiled random ops on sharded DTensors should produce identical graphs."""
        device_type = torch.device(device).type
        mesh = init_device_mesh(device_type, (self.world_size,))
        dt = DTensor.from_local(torch.empty(8, 4, device=device_type), mesh, [Shard(0)])

        fw_graph_cell = [None]
        fw_compiler = functools.partial(extract_graph, graph_cell=fw_graph_cell)

        from functorch.compile import min_cut_rematerialization_partition
        from torch._dynamo.backends.common import aot_autograd

        compiled_f = torch.compile(
            lambda x: torch.rand_like(x),
            backend=aot_autograd(
                fw_compiler=fw_compiler,
                partition_fn=min_cut_rematerialization_partition,
            ),
        )

        compiled_f(dt)
        self._assert_graphs_identical_across_ranks(fw_graph_cell[0], device_type)

    @with_comms
    @compiler_config.patch(compile_on_one_rank=True)
    def test_all_reduce_with_implicit_world_group(self, device):
        """`dist.all_reduce(t)` with no `group=` (implicit `dist.group.WORLD`)
        should compile under compile_on_one_rank=True.

        `WorldMetaClassVariable.tp_getattro_impl` was routing the WORLD lookup through
        `SourcelessBuilder`, dropping the source it had just constructed for the
        guard. The resulting `CustomClassObjectVariable` had the raw ProcessGroup
        as its `proxy` field and blew up later in `as_proxy()` when the PG was
        passed to `_c10d_functional.all_reduce` (which only happens with
        compile_on_one_rank=True, since otherwise the PG is converted to a
        string group name before becoming an op arg).

        Uses backend="aot_eager" to isolate the Dynamo-side fix.
        Regression test for https://github.com/pytorch/pytorch/issues/181890.
        """

        def f(t):
            t = t.clone()
            dist.all_reduce(t)
            return t + 1

        device_type = torch.device(device).type
        x = torch.arange(4, dtype=torch.float32, device=device_type)
        opt = torch.compile(f, backend="aot_eager", fullgraph=True)
        out = opt(x)
        self.assertEqual(out, f(x))


def _factory_from_input_device(x):
    # Factory op whose device + dtype are derived from an input tensor, mirroring
    # real CooR graphs (e.g. token_dispatcher.py: torch.zeros(..., device=x.device)
    # and SimpleFSDP mixed-precision casts). Shape is incidental.
    return torch.zeros(4, x.shape[1], device=x.device, dtype=x.dtype)


def _indexed_accelerator_device_nodes(gm):
    """Nodes carrying a concrete, indexed accelerator device in their args/kwargs.

    These are the rank-specific constants that make a make_fx graph non
    device-agnostic. A device-agnostic graph fetches the device in-graph (via the
    current_device() node) and so has none of these.
    """
    found = []
    for node in gm.graph.nodes:
        operands = list(node.args) + list(node.kwargs.values())
        for operand in operands:
            if (
                isinstance(operand, torch.device)
                and operand.type == device_type
                and operand.index is not None
            ):
                found.append(node)
                break
    return found


def _current_device_nodes(gm):
    """Nodes that fetch the current device in-graph."""
    target = torch.ops.coor.current_device.default
    return [n for n in gm.graph.nodes if n.op == "call_function" and n.target is target]


class TestCompileOnOneRankDeviceAsParameter(TestCase):
    """Device-as-parameter for the make_fx tracing path used by graph_trainer/CooR.

    Under compile_on_one_rank, a factory/cast op whose device matches the current
    accelerator (e.g. cuda:0, or a bare cuda) traces with its device= fed by a single
    in-graph current_device() node, instead of baking the concrete device. At
    runtime the device follows each rank's current accelerator device (not any input),
    so one compiled artifact runs on each rank's real GPU without --virtual-local-rank.
    A device that is a different accelerator, or a different index of the current
    accelerator, is refused (it could not run SPMD).
    """

    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_factory_device_replaced_with_current_device(self, device):
        device_type = torch.device(device).type
        gm = make_fx(_factory_from_input_device, tracing_mode="fake")(
            torch.randn(2, 8, device=f"{device_type}:0")
        )
        ca = _current_device_nodes(gm)
        self.assertEqual(
            len(ca), 1, "device should be fetched in-graph via a single node"
        )
        self.assertTrue(ca[0].users, "the current_device() node must be consumed")
        baked = _indexed_accelerator_device_nodes(gm)
        self.assertEqual(
            baked,
            [],
            lambda msg: f"{msg}\nno node should bake a concrete indexed accelerator device; found: {baked}",
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_dynamo_output_graph_factory_device_not_baked(self, device):
        device_type = torch.device(device).type
        # The same factory pattern as test_factory_device_replaced_with_current_device,
        # but reached through Dynamo instead of calling make_fx directly.
        #
        # Dynamo constant-folds x.device to a concrete torch.device and bakes it into
        # its output graph. The current_device() substitution runs later, during
        # make_fx, so it cannot undo what Dynamo already froze. This is the graph
        # tlparse records as dynamo_output_graph, and in a real CooR job it differs
        # across ranks (index=0 vs index=7), which keeps it from being shareable.
        from torch._dynamo.testing import EagerAndRecordGraphs

        torch._dynamo.reset()
        backend = EagerAndRecordGraphs()
        torch.compile(_factory_from_input_device, backend=backend, fullgraph=True)(
            torch.randn(2, 8, device=f"{device_type}:0")
        )
        self.assertEqual(len(backend.graphs), 1)
        baked = _indexed_accelerator_device_nodes(backend.graphs[0])
        self.assertEqual(
            baked,
            [],
            f"dynamo baked a rank-specific device into its output graph: {baked}",
        )

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_runtime_follows_current_device_not_input(self, device):
        device_type = torch.device(device).type
        # The runtime device follows the process's current device, not the input's.
        # The input is kept on cuda:0 in both runs; only the current device changes.
        gm = make_fx(_factory_from_input_device, tracing_mode="fake")(
            torch.randn(2, 8, device=f"{device_type}:0")
        )
        with torch.accelerator.device_index(0):
            self.assertEqual(
                gm(torch.randn(2, 8, device=f"{device_type}:0")).device,
                torch.device(f"{device_type}:0"),
            )
        with torch.accelerator.device_index(1):
            self.assertEqual(
                gm(torch.randn(2, 8, device=f"{device_type}:0")).device,
                torch.device(f"{device_type}:1"),
            )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    def test_default_path_unchanged_bakes_device(self, device):
        device_type = torch.device(device).type
        # Without compile_on_one_rank the device stays baked (the feature must be
        # gated so it does not perturb the default tracing path).
        gm = make_fx(_factory_from_input_device, tracing_mode="fake")(
            torch.randn(2, 8, device=f"{device_type}:0")
        )
        self.assertEqual(_current_device_nodes(gm), [])
        self.assertTrue(_indexed_accelerator_device_nodes(gm))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_to_copy_explicit_device_replaced(self, device):
        device_type = torch.device(device).type

        # An explicit-device dtype cast (the SimpleFSDP mixed-precision pattern,
        # aten._to_copy with a device= kwarg) also gets its baked device rewired to
        # the current_device() node, alongside the factory-op path.
        def f(x):
            return x.to(device=f"{device_type}:0", dtype=torch.bfloat16)

        gm = make_fx(f, tracing_mode="fake")(
            torch.randn(2, 8, device=f"{device_type}:0")
        )
        self.assertEqual(len(_current_device_nodes(gm)), 1)
        self.assertEqual(_indexed_accelerator_device_nodes(gm), [])

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_unindexed_accelerator_device_replaced(self, device):
        device_type = torch.device(device).type

        # A bare device=device_type (index None) matching the current accelerator is also
        # replaced by the current_device() node.
        def f(x):
            return torch.zeros(4, x.shape[1], device=device_type, dtype=x.dtype)

        gm = make_fx(f, tracing_mode="fake")(
            torch.randn(2, 8, device=f"{device_type}:0")
        )
        self.assertEqual(len(_current_device_nodes(gm)), 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_cpu_device_left_alone(self, device):
        device_type = torch.device(device).type

        # cpu is portable on every rank, so a cpu factory is not rewritten.
        def f(x):
            return torch.zeros(4, x.shape[1], device="cpu")

        gm = make_fx(f, tracing_mode="fake")(
            torch.randn(2, 8, device=f"{device_type}:0")
        )
        self.assertEqual(_current_device_nodes(gm), [])
        cpu_ops = [
            n
            for n in gm.graph.nodes
            if any(
                isinstance(o, torch.device) and o.type == "cpu"
                for o in list(n.args) + list(n.kwargs.values())
            )
        ]
        self.assertTrue(cpu_ops, "the cpu device should stay baked")

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_coor_check_current_accelerator(self, device):
        device_type = torch.device(device).type
        # The shared validator (used by the make_fx input check, the operand rewrite, and the
        # benchmark-harness device renderer) must accept the current accelerator (bare or its
        # index) and cpu, and refuse a non-current accelerator -- so a device cannot be
        # silently re-rendered as the current one. End-to-end harness rendering (bare "cuda",
        # no "cuda:N") is covered by test_inductor_compiles_under_coor.
        from torch.fx.experimental.proxy_tensor import (
            _coor_check_current_accelerator,
            _coor_current_accelerator,
        )

        with torch.accelerator.device_index(0):
            cur = _coor_current_accelerator()
            _coor_check_current_accelerator(torch.device(f"{device_type}:0"), cur)
            _coor_check_current_accelerator(torch.device(device_type), cur)
            _coor_check_current_accelerator(torch.device("cpu"), cur)
            with self.assertRaisesRegex(RuntimeError, "device-agnostic"):
                _coor_check_current_accelerator(torch.device(f"{device_type}:1"), cur)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @torch._inductor.config.patch(cpp_wrapper=True)
    def test_cpp_wrapper_under_coor_rejected(self, device):
        device_type = torch.device(device).type
        # cpp_wrapper/AOTInductor bakes the compile-time device index into the C++ device
        # guard, which is not rank-portable. Compile-on-one-rank must refuse it rather than
        # silently emit a non-portable artifact.
        # Exception (not RuntimeError) because dynamo wraps this in BackendCompilerFailed,
        # so the regex has to carry the specificity.
        with torch.accelerator.device_index(0):
            with self.assertRaisesRegex(
                Exception,
                r"compile-on-one-rank .*not supported with cpp_wrapper/AOTInductor",
            ):
                torch.compile(lambda x: x + 1)(torch.randn(8, device=device_type))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @torch._inductor.config.patch(fx_wrapper=True)
    def test_fx_wrapper_under_coor_rejected(self, device):
        device_type = torch.device(device).type
        # fx_wrapper's device-context codegen is a no-op, so it would bake the compile-time
        # device index like cpp_wrapper. Compile-on-one-rank must refuse it rather than
        # silently emit a non-portable artifact.
        with torch.accelerator.device_index(0):
            with self.assertRaisesRegex(
                Exception, r"compile-on-one-rank .*not supported with .*fx_wrapper"
            ):
                torch.compile(lambda x: x + 1)(torch.randn(8, device=device_type))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_factory_without_matching_input_succeeds(self, device):
        device_type = torch.device(device).type

        # Unlike provenance-following, matching the current accelerator needs no input
        # on that device: a cuda factory in a cpu-input graph is now rewritten, not
        # rejected.
        def f(x):
            return torch.zeros(x.shape[0], device=f"{device_type}:0")

        gm = make_fx(f, tracing_mode="fake")(torch.randn(2, device="cpu"))
        self.assertEqual(len(_current_device_nodes(gm)), 1)
        self.assertEqual(_indexed_accelerator_device_nodes(gm), [])

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_wrong_index_raises(self, device):
        device_type = torch.device(device).type

        # A cuda index that is not the current device's index cannot be made SPMD, so
        # the rewrite refuses it (raised during tracing before the fake op runs, so
        # this needs only the current device to exist).
        def f(x):
            return torch.zeros(4, device=f"{device_type}:1")

        with torch.accelerator.device_index(0):
            with self.assertRaisesRegex(
                RuntimeError, "index differs from the current accelerator"
            ):
                make_fx(f, tracing_mode="fake")(
                    torch.randn(2, device=f"{device_type}:0")
                )

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_noncurrent_device_tensor_rejected(self, device):
        device_type = torch.device(device).type

        # CooR rejects a device *operand* that isn't the current accelerator (see
        # test_wrong_index_raises), but its single-device invariant also requires the
        # graph's *tensors* to be on the current device: the inductor wrapper collapses
        # every device reference to the runtime current device (_coor_device_idx), so a
        # cuda:1 graph would be run on cuda:0. A graph whose input is on a non-current GPU
        # has no device operand to catch, so make_fx must reject it on the tensor device.
        def f(x):
            return x + 1

        with torch.accelerator.device_index(0):
            with self.assertRaisesRegex(RuntimeError, "device-agnostic"):
                make_fx(f, tracing_mode="fake")(
                    torch.randn(4, device=f"{device_type}:1")
                )

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_graph_code_identical_across_devices(self, device):
        device_type = torch.device(device).type

        # The functional FX graph text (.code) must be byte-identical across ranks: the
        # device operand is the current_device() node, never a baked cuda:N. (.code
        # carries no per-tensor device annotations, so it stays clean while the tensor meta
        # remains on its real cuda:N device.)
        def code_on(dev):
            with torch.accelerator.device_index(dev):
                return make_fx(_factory_from_input_device, tracing_mode="fake")(
                    torch.randn(2, 8, device=f"{device_type}:{dev}")
                ).code

        code0, code1 = code_on(0), code_on(1)
        self.assertEqual(code0, code1)
        self.assertNotIn(f"{device_type}:", code0)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_dynamo_output_graph_identical_across_devices(self, device):
        device_type = torch.device(device).type
        # The Dynamo counterpart of test_graph_code_identical_across_devices, and the
        # form the divergence actually takes in a real job: the same factory traces to
        # device(type='cuda', index=0) on one rank and index=N on another, so the two
        # ranks' dynamo_output_graph artifacts are not the same text and the graph
        # cannot be shared between them.
        from torch._dynamo.testing import EagerAndRecordGraphs

        def graph_on(dev):
            with torch.accelerator.device_index(dev):
                torch._dynamo.reset()
                backend = EagerAndRecordGraphs()
                torch.compile(
                    _factory_from_input_device, backend=backend, fullgraph=True
                )(torch.randn(2, 8, device=f"{device_type}:{dev}"))
                return backend.graphs[0].print_readable(print_output=False)

        graph0, graph1 = graph_on(0), graph_on(1)
        self.assertEqual(graph0, graph1)
        self.assertNotIn("index=0", graph0)

    @staticmethod
    def _rng_fn(x):
        a = torch.nn.functional.dropout(x, 0.5, True)
        b = torch.rand_like(x) * torch.randn_like(x)
        return a + b + torch.randint_like(x, 0, 10)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_constant_folding_and_sdpa_fusion_under_coor(self, device):
        # The masked_fill fill value only matches the sfdp pattern once joint_graph's
        # uniform-value constant folding has turned it into a full(); both the folding
        # and the pattern's exact recheck have to accept a current_device() operand.
        device_type = torch.device(device).type
        from torch._dynamo.utils import counters
        from torch._inductor.utils import fresh_cache

        def f(query, key, value):
            q, k, v = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
            bs, k_len = q.size(0), k.size(-2)
            mask = torch.ones(bs, k_len, dtype=torch.bool, device=query.device).tril()
            scores = torch.matmul(q, k.transpose(-2, -1)) / 3.0
            mask = (mask == 0).view((bs, 1, 1, k_len)).expand_as(scores)
            scores = scores.masked_fill(mask, -float("inf"))
            return torch.matmul(torch.softmax(scores, dim=-1), v)

        def graphs_on(dev):
            capture = CaptureGraphs()
            counters.clear()
            torch._dynamo.reset()
            cfg = torch._inductor.config.patch(post_grad_custom_pre_pass=capture)
            args = [
                torch.randn(
                    4, 2, 4, 16, device=f"{device_type}:{dev}", dtype=torch.half
                )
                for _ in range(3)
            ]
            with (
                torch.accelerator.device_index(dev),
                cfg,
                fresh_cache(),
                torch.no_grad(),
            ):
                out = torch.compile(f, backend="inductor")(*args)
            self.assertEqual(out, f(*args), atol=1e-2, rtol=1e-2)
            self.assertEqual(counters["inductor"]["fuse_attention"], 1)
            return "\n".join(capture.graphs)

        graph0, graph1 = graphs_on(0), graphs_on(1)
        self.assertIn("coor.current_device", graph0)
        self.assertNotIn("index=0", graph0)
        self.assertEqual(graph0, graph1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_constant_folding_feeds_backward_under_coor(self, device):
        # The partitioner exempts a device node from the recompute ban only if it has
        # a meta["val"], so a folded full() whose device node lacks one gets saved for
        # the backward instead of recomputed there.
        device_type = torch.device(device).type
        from torch._inductor.utils import fresh_cache

        def f(x):
            return x.sin() * (torch.zeros(x.shape, device=x.device) + 3)

        torch._dynamo.reset()
        x = torch.randn(8, 8, device=device_type, requires_grad=True)
        ref = x.detach().clone().requires_grad_()
        capture = CaptureGraphs()
        cfg = torch._inductor.config.patch(post_grad_custom_pre_pass=capture)
        with cfg, fresh_cache():
            torch.compile(f, backend="inductor")(x).sum().backward()
        f(ref).sum().backward()
        self.assertEqual(x.grad, ref.grad)
        _, bw = capture.graphs
        self.assertIn("coor.current_device", bw)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("trace", ("fwd_only", "partial", "joint_fwd_bwd"))
    @parametrize("search_has_device", (True, False))
    def test_replacement_with_device_rank_agnostic_under_coor(
        self, device, trace, search_has_device
    ):
        # trace_fns trace the replacement with CooR off, so its device has to be
        # swapped for current_device() whatever the trace_fn -- including when the
        # matched graph has no device operand, so no current_device() node, yet.
        device_type = torch.device(device).type
        from torch._inductor.pattern_matcher import (
            fwd_only,
            joint_fwd_bwd,
            PatternMatcherPass,
            register_replacement,
        )
        from torch._inductor.utils import fresh_cache

        def search(x):
            if search_has_device:
                return (x * torch.full(x.shape, 2.0, device=x.device)).sin()
            return (x * 2.0).sin()

        def replace(x):
            return (x + x * torch.ones(x.shape, device=x.device)).sin()

        patterns = PatternMatcherPass()
        trace_fn = {
            "fwd_only": fwd_only,
            "partial": functools.partial(fwd_only),
            "joint_fwd_bwd": joint_fwd_bwd,
        }[trace]
        training = trace == "joint_fwd_bwd"
        example = [torch.empty(4, device=device_type, requires_grad=training)]
        register_replacement(search, replace, example, trace_fn, patterns)

        current_device = torch.ops.coor.current_device.default

        def apply(graph):
            replaced = patterns.apply(graph)
            nodes = graph.find_nodes(op="call_function", target=current_device)
            return replaced, device_operands(graph), any(n.users for n in nodes)

        torch._dynamo.reset()
        x = torch.randn(4, device=device_type, requires_grad=training)
        capture = CaptureGraphs(apply)
        cfg = torch._inductor.config.patch(joint_custom_pre_pass=capture)
        with cfg, fresh_cache(), torch.set_grad_enabled(training):
            self.assertEqual(torch.compile(search, backend="inductor")(x), search(x))
        self.assertEqual(capture.graphs, [(1, [], True)])

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("other_index", (False, True))
    def test_current_device_matches_only_this_ranks_pattern_device(
        self, device, other_index
    ):
        device_type = torch.device(device).type
        from torch._inductor.pattern_matcher import (
            CallFunction,
            PatternMatcherPass,
            register_graph_pattern,
        )

        def f(x):
            return x * torch.full(x.shape, 2.0, device=x.device)

        gm = make_fx(f)(torch.randn(4, device=device_type))
        index = torch.accelerator.current_device_index() + other_index
        pattern = CallFunction(
            torch.ops.aten.full.default,
            [4],
            2.0,
            device=torch.device(device_type, index),
            pin_memory=False,
        )
        patterns = PatternMatcherPass()
        matched = []
        register_graph_pattern(pattern, pass_dict=patterns)(
            lambda match: matched.append(match)
        )
        patterns.apply(gm.graph)
        self.assertEqual(len(matched), 0 if other_index else 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("index_device", sorted({"cpu", device_type}))
    def test_iota_device_fix_rank_agnostic_under_coor(self, device, index_device):
        # fix_iota_device moves an index arange onto the indexed tensor's device during
        # the joint graph passes, where the device must stay a current_device() node.
        device_type = torch.device(device).type
        from torch._inductor.utils import fresh_cache

        def f(x):
            return x[torch.arange(4, device=index_device)]

        def iota_devices(graph):
            iota = torch.ops.prims.iota.default
            nodes = graph.find_nodes(op="call_function", target=iota)
            return [n.kwargs["device"] for n in nodes]

        torch._dynamo.reset()
        x = torch.randn(8, device=device_type)
        capture = CaptureGraphs(iota_devices)
        cfg = torch._inductor.config.patch(post_grad_custom_pre_pass=capture)
        with cfg, fresh_cache():
            self.assertEqual(torch.compile(f, backend="inductor")(x), f(x))
        [[device]] = capture.graphs
        self.assertIsInstance(device, torch.fx.Node)
        self.assertIs(device.target, torch.ops.coor.current_device.default)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @torch._inductor.config.patch(
        {"auto_chunker.enable": True, "auto_chunker.num_chunk": 4}
    )
    @torch._inductor.config.patch({"auto_chunker.output_size_threshold": 1024})
    def test_auto_chunker_rank_agnostic_under_coor(self, device):
        # The auto-chunker runs inside the joint graph passes and inserts factory nodes
        # (the overridden tangent, the accumulators) on the device.
        device_type = torch.device(device).type
        from torch._inductor import metrics
        from torch._inductor.utils import fresh_cache

        def f(x, w):
            return ((x * 2) @ w).softmax(dim=-1).sum()

        torch._dynamo.reset()
        metrics.reset()
        x = torch.randn(1024, 16, device=device_type, requires_grad=True)
        w = torch.randn(16, 1024, device=device_type, requires_grad=True)
        x_ref, w_ref = (t.detach().clone().requires_grad_() for t in (x, w))
        capture = CaptureGraphs(device_operands)
        cfg = torch._inductor.config.patch(joint_custom_post_pass=capture)
        with cfg, fresh_cache():
            torch.compile(f, backend="inductor")(x, w).backward()
        f(x_ref, w_ref).backward()
        self.assertEqual((x.grad, w.grad), (x_ref.grad, w_ref.grad))
        self.assertEqual(metrics.num_auto_chunking, 1)
        devices = [d for graph_devices in capture.graphs for d in graph_devices]
        self.assertEqual([d for d in devices if d.type == device_type], [])

    @staticmethod
    def _repro_storage_line(dev):
        from torch._dynamo.debug_utils import InputWriter

        with torch.accelerator.device_index(dev):
            w = InputWriter(None)
            w.storage(torch.randn(4, device=f"{device_type}:{dev}").untyped_storage())
            return "\n".join(w._lines)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_repro_writer_omits_current_device_index(self, device):
        # fx_graph_runnable records each input storage's device. Writing the concrete
        # index makes every rank's repro differ, and makes a rank-N repro unrunnable
        # anywhere with fewer than N+1 GPUs. Under CooR the inputs are on the current
        # accelerator by invariant, so an index-less device reproduces the same compile
        # and is portable -- the reader puts the storage on whatever device is current.
        self.assertNotIn("index=", self._repro_storage_line(0))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_repro_writer_storage_identical_across_devices(self, device):
        self.assertEqual(self._repro_storage_line(0), self._repro_storage_line(1))

    @requires_multigpu
    def test_repro_writer_keeps_device_index_without_coor(self, device):
        # Outside CooR several devices can be live, so the repro must say which one.
        self.assertIn("index=0", self._repro_storage_line(0))
        self.assertNotEqual(self._repro_storage_line(0), self._repro_storage_line(1))

    # ---- the fx graph cache key must not encode which rank compiled ----
    # The key is computed before post_grad runs, so the graph it hashes is the
    # device-agnostic AOT one. The device index reaches the key only through
    # example_inputs' TensorMetadata, which is what makes every rank miss on every
    # other rank's entry.

    @staticmethod
    def _cache_key_meta_on(dev):
        from torch._inductor.codecache import extract_tensor_metadata_for_cache_key

        with torch.accelerator.device_index(dev):
            return extract_tensor_metadata_for_cache_key(
                torch.randn(4, 8, device=f"{device_type}:{dev}")
            )

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_cache_key_metadata_identical_across_devices(self, device):
        # Same tensor, each rank on its own device: the cache-key metadata has to
        # match, or one compiled artifact can never be reused by another rank.
        self.assertEqual(self._cache_key_meta_on(0), self._cache_key_meta_on(1))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_cache_key_metadata_drops_device_index(self, device):
        self.assertIsNone(self._cache_key_meta_on(0).device.index)

    @requires_multigpu
    def test_cache_key_metadata_keeps_device_index_without_coor(self, device):
        # Gating: outside CooR several devices can be live at once, so the index is
        # real information and two devices must not collide in the cache.
        self.assertEqual(self._cache_key_meta_on(0).device.index, 0)
        self.assertNotEqual(self._cache_key_meta_on(0), self._cache_key_meta_on(1))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_cache_key_metadata_cpu_unchanged(self, device):
        # Single-accelerator invariant: cpu coexists and keeps its own metadata.
        from torch._inductor.codecache import extract_tensor_metadata_for_cache_key

        meta = extract_tensor_metadata_for_cache_key(torch.randn(4, 8))
        self.assertEqual(meta.device.type, "cpu")

    # ---- tensor guards must be rank-invariant without losing their teeth ----
    # A TENSOR_MATCH guard records the device as two independent pieces: the type
    # rides in the DispatchKeySet, and the index is a separate scalar rendered as
    # "device=N". Only the index is rank-specific, so only the index may be relaxed,
    # and it must be relaxed into a check against the *current* device rather than
    # dropped -- CooR's single-accelerator invariant (one accelerator device, with
    # cpu free to coexist) is enforced when tracing, so at runtime the guard is the
    # only thing left watching for a stray device.

    @staticmethod
    def _tensor_guard_parts(fn):
        """The check_tensor(...) guard lines installed for fn."""
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list

        parts = []
        for entry in _debug_get_cache_entry_list(fn):
            parts += [
                line.strip()
                for line in str(entry.guard_manager).splitlines()
                if "check_tensor(" in line
            ]
        return parts

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_guard_does_not_bake_device_index_under_coor(self, device):
        device_type = torch.device(device).type
        import re

        def f(x):
            return x + 1

        torch._dynamo.reset()
        torch.compile(f, backend="eager")(torch.randn(4, device=device_type))
        parts = self._tensor_guard_parts(f)
        self.assertTrue(parts, "expected a check_tensor guard to be installed")
        baked = [p for p in parts if re.search(r"device=\d", p)]
        self.assertEqual(
            baked, [], f"guard baked a rank-specific device index: {baked}"
        )
        self.assertTrue(
            all("device=current" in part for part in parts),
            f"guard did not use the current device: {parts}",
        )

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_guard_still_rejects_noncurrent_device_index_under_coor(self, device):
        device_type = torch.device(device).type
        # Relaxing the index must not mean ignoring it: a tensor on a device that is
        # not the current one still has to fail the guard. Deleting the check outright
        # would silently pass here.
        #
        # Retrying the call does not recompile -- tracing refuses a non-current
        # accelerator input outright (test_noncurrent_device_input_refused_under_coor),
        # which is what keeps the guard decision derivable rather than recorded.
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list
        from torch._dynamo.testing import CompileCounter

        def f(x):
            return x + 1

        cnt = CompileCounter()
        torch._dynamo.reset()
        with torch.accelerator.device_index(0):
            compiled = torch.compile(f, backend=cnt)
            compiled(torch.randn(4, device=f"{device_type}:0"))
            other = torch.randn(4, device=f"{device_type}:1")
            root = _debug_get_cache_entry_list(f)[0].guard_manager.root
            debug_info = root.check_verbose({"x": other})
            self.assertFalse(debug_info.result)
            self.assertIn(
                "current device (0), actual 1",
                "\n".join(debug_info.verbose_code_parts),
            )
            with self.assertRaisesRegex(RuntimeError, "current accelerator"):
                compiled(other)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_noncurrent_device_input_refused_under_coor(self, device) -> None:
        device_type = torch.device(device).type

        # A graph whose input is on an accelerator other than the current one cannot be
        # made rank-portable, so CooR refuses it while tracing. The make_fx backends
        # already do (_coor_check_current_accelerator); Dynamo has to as well, or an
        # eager-backend compile quietly produces a pinned, non-portable artifact --
        # and it is the only thing that makes the relative-vs-exact guard decision
        # derivable on any rank rather than something to record and replay.
        def f(x):
            return x + 1

        torch._dynamo.reset()
        with torch.accelerator.device_index(0):
            with self.assertRaisesRegex(RuntimeError, "current accelerator"):
                torch.compile(f, backend="eager", fullgraph=True)(
                    torch.randn(4, device=f"{device_type}:1")
                )

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_guard_hits_when_current_device_changes_under_coor(self, device):
        device_type = torch.device(device).type
        # The whole point of the relaxation: one compiled artifact serves every rank.
        # Move the current device to 1 and hand it a tensor that followed, and the
        # guard should match the entry compiled on device 0 rather than recompile.
        #
        # This is the test that distinguishes a real fix from a cosmetic one: it fails
        # unless the runtime check became device-relative. Rewording the guard string
        # alone leaves it failing. Read together with
        # test_guard_still_rejects_noncurrent_device_index_under_coor -- same cuda:1
        # tensor, opposite expectation -- the pair pins the check to "the current
        # device" rather than to any fixed index.
        from torch._dynamo.testing import CompileCounter

        def f(x):
            return x + 1

        cnt = CompileCounter()
        torch._dynamo.reset()
        with torch.accelerator.device_index(0):
            compiled = torch.compile(f, backend=cnt)
            compiled(torch.randn(4, device=f"{device_type}:0"))
            before = cnt.frame_count
        with torch.accelerator.device_index(1):
            compiled(torch.randn(4, device=f"{device_type}:1"))
        self.assertEqual(
            cnt.frame_count,
            before,
            "a tensor on the new current device should reuse the existing compile",
        )

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @patch.object(torch._dynamo.config, "use_recursive_dict_tags_for_guards", True)
    def test_dict_tag_fast_path_tracks_current_device_under_coor(self, device):
        device_type = torch.device(device).type
        # The recursive-dict-tag fast path snapshots tensor metadata itself, and an
        # unchanged tag lets it answer without running the TENSOR_MATCH leaf. That
        # snapshot has to record the relative device the leaf uses; pinning the
        # compiling rank's index there makes the fast path accept a parameter left
        # behind on another device, which the leaf rejects. Busting the tag (without
        # changing contents) forces the leaf to run, which is the control.
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.randn(4, device=f"{device_type}:0"))

            def forward(self, x):
                return x + self.p

        mod = Mod()

        def f(x):
            return mod(x)

        torch._dynamo.reset()
        compiled = torch.compile(f, backend="eager", fullgraph=True)
        with torch.accelerator.device_index(0):
            compiled(torch.randn(4, device=f"{device_type}:0"))

        root = _debug_get_cache_entry_list(f)[0].guard_manager
        with torch.accelerator.device_index(0):
            self.assertTrue(
                root.check({"x": torch.randn(4, device=f"{device_type}:0"), "mod": mod})
            )

        with torch.accelerator.device_index(1):
            scope = {"x": torch.randn(4, device=f"{device_type}:1"), "mod": mod}
            self.assertFalse(
                root.check(scope),
                "the dict-tag fast path accepted a parameter that is no longer on "
                "the current device",
            )
            # Invalidate the tag without changing contents, so the leaf guards run.
            mod._coor_tag_bust = 1
            del mod._coor_tag_bust
            self.assertFalse(root.check(scope))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_cloned_tensor_guard_tracks_current_device_under_coor(self, device):
        device_type = torch.device(device).type
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list

        def f(x):
            return x + 1

        torch._dynamo.reset()
        with torch.accelerator.device_index(0):
            compiled = torch.compile(f, backend="eager")
            compiled(torch.zeros(1, device=f"{device_type}:0"))
            root = _debug_get_cache_entry_list(f)[0].guard_manager.root
            cloned_root = root.clone_manager(lambda _: True)

        with torch.accelerator.device_index(1):
            inputs = {"x": torch.zeros(1, device=f"{device_type}:1")}
            self.assertTrue(cloned_root.check(inputs))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("origin", ("input", "intermediate"))
    def test_device_passthrough_still_reuses_compile_under_coor(self, device, origin):
        device_type = torch.device(device).type
        # The payoff of the relaxed index guard, measured the only way it shows up:
        # a recompile count. A tensor's device handed straight to a factory has to
        # keep serving every rank from one artifact, whether it came off an input or
        # off an intermediate.
        #
        # The inductor tests nearby check that the *generated code* is
        # device-agnostic, which anything that merely re-pinned the guard would not
        # change -- only counting frames catches that.
        from torch._dynamo.testing import CompileCounterWithBackend

        def f(x):
            y = x + 1 if origin == "intermediate" else x
            return torch.zeros(4, y.shape[1], device=y.device, dtype=y.dtype) + y.sum()

        cnt = CompileCounterWithBackend("inductor")
        torch._dynamo.reset()
        with torch.accelerator.device_index(0):
            compiled = torch.compile(f, backend=cnt)
            compiled(torch.randn(2, 8, device=f"{device_type}:0"))
            before = cnt.frame_count
        with torch.accelerator.device_index(1):
            out = compiled(torch.randn(2, 8, device=f"{device_type}:1"))
        self.assertEqual(out.device, torch.device(f"{device_type}:1"))
        self.assertEqual(
            cnt.frame_count,
            before,
            "passing a device to a factory is not an observation and must not guard",
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_guard_still_rejects_device_type_under_coor(self, device):
        device_type = torch.device(device).type
        # cpu and cuda tensors coexist freely in one process, so the device *type*
        # must stay guarded; only the index is redundant under CooR.
        from torch._dynamo.testing import CompileCounter

        def f(x):
            return x + 1

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt)
        compiled(torch.randn(4, device=f"{device_type}:0"))
        before = cnt.frame_count
        compiled(torch.randn(4))
        self.assertEqual(
            cnt.frame_count, before + 1, "device type must still be guarded"
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_cpu_tensor_guard_unchanged_under_coor(self, device):
        # The invariant is single-*accelerator*, not single-device: cpu tensors
        # coexist with the accelerator freely under CooR (a cpu factory op is not
        # even rewritten -- see test_cpu_device_left_alone), and a cpu device is
        # portable across ranks already. So a cpu tensor's guard has to come out
        # exactly as it would with the feature off, never relaxed to "current".
        def f(x):
            return x + 1

        torch._dynamo.reset()
        torch.compile(f, backend="eager")(torch.randn(4))
        parts = self._tensor_guard_parts(f)
        self.assertTrue(parts, "expected a check_tensor guard to be installed")
        relaxed = [p for p in parts if "device=current" in p]
        self.assertEqual(
            relaxed, [], f"a cpu tensor's guard must not be relaxed: {relaxed}"
        )

    @requires_multigpu
    def test_device_index_still_guarded_without_coor(self, device):
        device_type = torch.device(device).type
        # Multi-GPU in one process is legal outside CooR (e.g. model parallel), so the
        # relaxation must be gated: with the feature off, the index stays baked and a
        # different index still recompiles.
        import re

        from torch._dynamo.testing import CompileCounter

        def f(x):
            return x + 1

        cnt = CompileCounter()
        torch._dynamo.reset()
        with torch.accelerator.device_index(0):
            compiled = torch.compile(f, backend=cnt)
            compiled(torch.randn(4, device=f"{device_type}:0"))
            before = cnt.frame_count
            self.assertTrue(
                [p for p in self._tensor_guard_parts(f) if re.search(r"device=\d", p)],
                "without compile_on_one_rank the index should stay baked",
            )
            compiled(torch.randn(4, device=f"{device_type}:1"))
            self.assertEqual(cnt.frame_count, before + 1)

    @requires_multigpu
    @unittest.skipIf(not has_triton(), "requires triton")
    def test_synchronize_indexless_device_uses_caller_device_without_coor(self, device):
        # Outside CooR an index-less synchronize means the caller's current device.
        # Inductor runs the call under a guard for the graph's device, so the index
        # has to be resolved at trace time rather than by the runtime.
        device_type = torch.device(device).type
        from torch._inductor.utils import fresh_cache

        def f(x):
            y = x + 1
            torch.get_device_module(device_type).synchronize(torch.device(device_type))
            return y + 2

        torch._dynamo.reset()
        with fresh_cache(), torch.accelerator.device_index(0):
            compiled = torch.compile(f, backend="inductor", fullgraph=True)
            x = torch.zeros(1, device=f"{device_type}:1")
            synced = []
            with patch.object(
                torch._C, "_accelerator_synchronizeDevice", side_effect=synced.append
            ):
                compiled(x)
                with torch.accelerator.device_index(1):
                    compiled(x)

        self.assertEqual(synced, [0, 1])

    # ---- inductor codegen and launcher must be device-agnostic across ranks ----
    # A device-derived factory + a reduction, so inductor emits a real kernel.
    @staticmethod
    def _coor_inductor_fn(x):
        z = torch.zeros(4, x.shape[1], device=x.device, dtype=x.dtype)
        return z + x.sum()

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_inductor_compiles_under_coor(self, device):
        device_type = torch.device(device).type
        # The current_device() node must lower through inductor, and the generated code
        # must be device-agnostic: the device is resolved at runtime with no baked
        # rank-specific index, so one compiled artifact is shareable across ranks.
        from torch._C import FileCheck
        from torch._inductor.utils import run_and_get_code

        torch._dynamo.reset()
        compiled = torch.compile(
            self._coor_inductor_fn, backend="inductor", fullgraph=True
        )
        out, codes = run_and_get_code(compiled, torch.randn(2, 8, device=device_type))
        self.assertEqual(out.device.type, device_type)
        code = "\n".join(codes)
        FileCheck().check(f"torch.{device_type}.current_device()").run(code)
        self._assert_no_baked_device(code)

    @staticmethod
    def _coor_template_fn(a, b):
        return (a @ b).relu()

    @staticmethod
    def _coor_combo_fn(a, b):
        return a.sin(), b.cos()

    @staticmethod
    def _make_coor_user_defined_triton_fn():
        import triton
        import triton.language as tl

        @triton.jit
        def add_one_kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            tl.store(out_ptr + offs, tl.load(in_ptr + offs, mask=mask) + 1, mask=mask)

        def fn(x):
            out = torch.empty_like(x)
            add_one_kernel[(1,)](x, out, x.numel(), BLOCK=128)
            return out

        return fn

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @torch._inductor.config.patch(
        max_autotune=True, max_autotune_gemm_backends="TRITON"
    )
    def test_inductor_template_no_baked_device(self, device):
        device_type = torch.device(device).type
        # A Triton template must not bake the rank-specific device index either.
        #
        # Templates build triton_meta separately from TritonKernel, so this guards
        # the select_algorithm.py construction path.
        #
        # test_inductor_compiles_under_coor does not catch this: _coor_inductor_fn
        # is a factory plus a reduction, which only produces inductor-generated
        # kernels and never reaches the template path.
        from torch._inductor import utils as inductor_utils

        torch._dynamo.reset()
        compiled = torch.compile(
            self._coor_template_fn, backend="inductor", fullgraph=True
        )
        # The metadata path is dtype-independent; float32 keeps it covered on pre-SM80.
        a = torch.randn(256, 256, device=device_type)
        b = torch.randn(256, 256, device=device_type)
        with (
            inductor_utils.fresh_cache(),
            patch.object(inductor_utils, "is_big_gpu", return_value=True),
        ):
            _, codes = inductor_utils.run_and_get_code(compiled, a, b)
        code = "\n".join(codes)
        self.assertIn("triton_tem_fused", code)
        self._assert_no_baked_device(code)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @torch._inductor.config.patch(
        combo_kernels=True,
        benchmark_combo_kernel=False,
        combo_kernel_peak_memory_increase_gb=None,
        combo_kernel_peak_memory_pct_threshold=None,
    )
    def test_inductor_combo_kernel_no_baked_device(self, device):
        device_type = torch.device(device).type
        # Combo kernels build triton_meta separately from ordinary pointwise kernels.
        # Disable benchmarking and memory gating to isolate that codegen path.
        from torch._inductor.utils import fresh_cache, run_and_get_code

        torch._dynamo.reset()
        compiled = torch.compile(
            self._coor_combo_fn, backend="inductor", fullgraph=True
        )
        args = (
            torch.randn(8192, device=device_type),
            torch.randn(4096, device=device_type),
        )
        with fresh_cache():
            _, codes = run_and_get_code(compiled, *args)
        code = "\n".join(codes)
        self.assertIn("combo_grid_meta", code)
        self._assert_no_baked_device(code)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_user_defined_triton_kernel_no_baked_device(self, device):
        device_type = torch.device(device).type
        # A user-defined @triton.jit kernel gets its triton_meta from a third site,
        # define_user_defined_triton_kernel in codegen/wrapper.py, which is neither
        # the TritonKernel path nor the template path.
        from torch._inductor.utils import fresh_cache, run_and_get_code

        torch._dynamo.reset()
        fn = self._make_coor_user_defined_triton_fn()
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        x = torch.randn(128, device=device_type)
        with fresh_cache():
            out, codes = run_and_get_code(compiled, x)
        self.assertEqual(out, x + 1)
        self._assert_no_baked_device("\n".join(codes))

    def _assert_no_baked_device(self, code):
        device_type = self.device_type
        # A baked index reaches generated code in more forms than "cuda:N": repr() of a
        # torch.device gives device(type='cuda', index=0), and triton_meta renders
        # DeviceProperties(..., index=0). Check all three.
        self.assertNotRegex(code, rf"{device_type}:\d")
        self.assertNotRegex(code, rf"device\(type=.{device_type}., index=\d")
        self.assertNotRegex(code, r"DeviceProperties\([^)]*index=\d")

    def _inductor_code_on_device(self, dev, fn, input_shapes):
        device_type = self.device_type
        from torch._inductor.utils import run_and_get_code

        torch._dynamo.reset()
        with torch.accelerator.device_index(dev):
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            inputs = tuple(
                torch.randn(shape, device=f"{device_type}:{dev}")
                for shape in input_shapes
            )
            _, codes = run_and_get_code(compiled, *inputs)
        return "\n".join(codes)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize(
        "path",
        (
            "benchmark_kernel",
            "compile_time_autotune",
            "template",
            "combo_kernel",
            "user_defined_triton",
        ),
    )
    def test_inductor_code_identical_across_devices(self, device, path):
        # The inductor-side rewrite is a dozen independent opt-in `if _coor_enabled():`
        # sites with no structural funnel, so pattern-matching one rank's output cannot
        # show that none was missed. Diffing the code generated on two different devices
        # can. Cover the ordinary kernel's benchmark and compile-time autotune harnesses,
        # plus every independent triton_meta construction path.
        device_type = torch.device(device).type
        import re
        from contextlib import nullcontext

        from torch._inductor import utils as inductor_utils
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen

        def mask_configs(table):
            return re.sub(r": \{.*\},$", ": {...},", table.group(0), flags=re.MULTILINE)

        def norm(s):
            s = re.sub(r"AOT ID: \['\d+_", "AOT ID: ['N_", s)
            # Each device autotunes on its own, so the configs it pins can differ.
            table = r"^KERNEL_CONFIGS = \{\n(?:    .*\n)*?\}"
            return re.sub(table, mask_configs, s, flags=re.MULTILINE)

        cases = {
            "benchmark_kernel": (
                self._coor_inductor_fn,
                ((2, 8),),
                {"benchmark_kernel": True},
                False,
            ),
            "compile_time_autotune": (
                self._coor_inductor_fn,
                ((2, 8),),
                {"triton.autotune_at_compile_time": True},
                False,
            ),
            "template": (
                self._coor_template_fn,
                ((256, 256), (256, 256)),
                {
                    "deterministic": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                },
                True,
            ),
            "combo_kernel": (
                self._coor_combo_fn,
                ((8192,), (4096,)),
                {
                    "combo_kernels": True,
                    "benchmark_combo_kernel": False,
                    "combo_kernel_peak_memory_increase_gb": None,
                    "combo_kernel_peak_memory_pct_threshold": None,
                },
                False,
            ),
            "user_defined_triton": (
                self._make_coor_user_defined_triton_fn,
                ((128,),),
                {},
                False,
            ),
        }
        fn, input_shapes, cfg, force_big_gpu = cases[path]
        if path == "user_defined_triton":
            fn = fn()

        # The python wrapper runs the compile-time autotune block without writing it
        # into the module, so record the block's code and check it with the module's.
        run_block = PythonWrapperCodegen.generate_and_run_autotune_block

        def code_on(dev):
            tuning = []

            def record_block(w):
                for buf in (w.kernel_autotune_defs, w.kernel_autotune_calls):
                    tuning.append(buf.getvalue())
                return run_block(w)

            block_spy = patch.object(
                PythonWrapperCodegen, "generate_and_run_autotune_block", record_block
            )
            big_gpu = (
                patch.object(inductor_utils, "is_big_gpu", return_value=True)
                if force_big_gpu
                else nullcontext()
            )
            with (
                torch._inductor.config.patch(**cfg),
                inductor_utils.fresh_cache(),
                big_gpu,
                block_spy,
            ):
                code = self._inductor_code_on_device(dev, fn, input_shapes)
            return "\n".join([code, *tuning])

        code0 = code_on(0)
        code1 = code_on(1)
        if norm(code0) != norm(code1):
            diff = "".join(
                difflib.unified_diff(
                    norm(code0).splitlines(keepends=True),
                    norm(code1).splitlines(keepends=True),
                    fromfile=f"{device_type}:0",
                    tofile=f"{device_type}:1",
                )
            )
            self.fail(
                f"inductor code differs across devices under CooR for {path}:\n{diff}"
            )
        if path == "template":
            self.assertIn("triton_tem_fused", code0)
        elif path == "combo_kernel":
            self.assertIn("combo_grid_meta", code0)
        elif path == "compile_time_autotune":
            self.assertIn("generate_example_value(", code0)
        self._assert_no_baked_device(code0)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @torch._inductor.config.patch({"triton.force_cooperative_reductions": True})
    def test_cooperative_reduction_workspace_name_not_baked(self, device):
        device_type = torch.device(device).type
        # The cooperative-reduction semaphore workspace is named after its device, and
        # that name is emitted into the wrapper -- so an index in it makes the wrapper
        # differ across ranks even though no "cuda:N" literal appears. This runs on
        # whatever device is current rather than a second GPU: the index would be baked
        # as semaphores_cuda_0 just the same, so the check keeps working on the
        # single-GPU runners that make up most of CI.
        from torch._inductor.utils import run_and_get_code

        torch._dynamo.reset()
        compiled = torch.compile(lambda x: x.sum(), backend="inductor", fullgraph=True)
        _, codes = run_and_get_code(
            compiled, torch.randn(4096, 4096, device=device_type)
        )
        code = "\n".join(codes)
        self.assertIn(
            f"semaphores_{device_type}", code
        )  # the workspace is actually in play
        self.assertNotRegex(code, rf"semaphores_{device_type}_\d")
        self._assert_no_baked_device(code)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_constructor_passes_through_current_device_under_coor(self, device):
        device_type = torch.device(device).type
        # torch.device(d) on a device is the identity, so it has to hand the
        # rank-relative device back rather than fall through to device.__new__.
        from torch._dynamo.testing import CompileCounter

        def f(x):
            return x + torch.zeros(1, device=torch.device(x.device))

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        x = torch.zeros(1, device=device_type)
        self.assertEqual(compiled(x), f(x))
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @skipIfXpu(
        msg="XPU device properties have no multi_processor_count, https://github.com/intel/torch-xpu-ops/issues/4389"
    )
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_properties_graph_break_is_explicit_under_coor(self, device):
        device_type = torch.device(device).type
        # The properties object mixes rank-invariant hardware facts with per-card
        # identity (uuid, pci_bus_id), so folding the compiling rank's answer would
        # be wrong for part of it. Break, and say why rather than reporting the
        # generic "torch.* op returned non-Tensor".
        from torch._dynamo.exc import Unsupported

        def f(x):
            return x + torch.cuda.get_device_properties(x.device).multi_processor_count

        # Not "compile_on_one_rank": this file's own name appears in the traceback.
        torch._dynamo.reset()
        with self.assertRaisesRegex(Unsupported, "rank-relative device"):
            torch.compile(f, fullgraph=True)(torch.zeros(1, device=device_type))

        # Allowing the break, the eager fallback reads the running rank's properties.
        torch._dynamo.reset()
        x = torch.zeros(1, device=device_type)
        self.assertEqual(torch.compile(f)(x), f(x))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_current_device_context_under_coor(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.testing import CompileCounterWithBackend

        def f(x):
            with device_module.device(x.device):
                return torch.ones(1, device=device_type)

        cnt = CompileCounterWithBackend("inductor")
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with device_module.device(f"{device_type}:0"):
            out = compiled(torch.zeros(1, device=f"{device_type}:0"))
            # assertEqual defaults to exact_device=False, so check placement itself:
            # landing on the compiling rank's device is the bug under test.
            self.assertEqual(out.device, torch.device(device_type, 0))
        with device_module.device(f"{device_type}:1"):
            x = torch.zeros(1, device=f"{device_type}:1")
            out = compiled(x)
            self.assertEqual(out, f(x))
            self.assertEqual(out.device, torch.device(device_type, 1))

        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_current_device_context_preserves_type_under_coor(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)

        def f(x):
            ctx = device_module.device(x.device)
            return x + (1 if isinstance(ctx, device_module.device) else 2)

        x = torch.zeros(1, device=device_type)
        self.assertEqual(torch.compile(f, backend="eager", fullgraph=True)(x), f(x))

        def make_context(x):
            return device_module.device(x.device)

        ctx = torch.compile(make_context, backend="eager", fullgraph=True)(x)
        self.assertIsInstance(ctx, device_module.device)

        def make_context_across_graph_break(x):
            ctx = device_module.device(x.device)
            torch._dynamo.graph_break()
            return ctx

        ctx = torch.compile(make_context_across_graph_break, backend="eager")(x)
        self.assertIsInstance(ctx, device_module.device)

        def bind(x):
            with device_module.device(x.device) as d:
                return d

        self.assertIsNone(torch.compile(bind, backend="eager", fullgraph=True)(x))

        # The no-op exit returns False, so an exception must still propagate.
        def raises(x):
            with device_module.device(x.device):
                raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            torch.compile(raises, backend="eager")(x)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_current_device_context_survives_graph_break_rank_relatively(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        # The resumed frame must stay on the running rank's device. The artifact is
        # shared across ranks (frame_count stays 1), so resolving the context to the
        # compiling rank's index in the resume frame put the output on cuda:0 for
        # every rank.
        from torch._dynamo.testing import CompileCounterWithBackend

        def f(x):
            with device_module.device(x.device):
                torch._dynamo.graph_break()
                return torch.ones(1, device=device_type)

        torch._dynamo.reset()
        cnt = CompileCounterWithBackend("eager")
        compiled = torch.compile(f, backend=cnt)
        for dev in (0, 1):
            with device_module.device(dev):
                out = compiled(torch.zeros(1, device=f"{device_type}:{dev}"))
                self.assertEqual(out.device, torch.device(device_type, dev))
        self.assertEqual(cnt.frame_count, 1)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_set_device_is_an_error_under_coor(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        # Device contexts are traced as no-ops on the strength of CooR's one
        # accelerator per rank, so nothing would undo a move off it -- the rest of
        # the frame's rank-relative devices would silently mean the wrong GPU. Even
        # the current device is refused, so the outcome doesn't depend on which rank
        # compiled.
        from torch._dynamo.exc import CompileOnOneRankUnsupported

        def f(x, setter, target):
            setter(target)
            return x + 1

        setters = (
            device_module.set_device,
            torch.accelerator.set_device_index,
            torch.accelerator.set_device_idx,
        )
        for setter in setters:
            for target in (0, 1):
                torch._dynamo.reset()
                with device_module.device(0):
                    x = torch.zeros(1, device=f"{device_type}:0")
                    with self.assertRaisesRegex(
                        CompileOnOneRankUnsupported, "under compile_on_one_rank"
                    ):
                        torch.compile(f, backend="eager")(x, setter, target)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_current_device_context_reconstruct_is_rank_relative(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)

        # Pinning target_values to the compiling rank (torch.device("cuda:0")) passes
        # every test that only ever resumes on device 0, so resolve the reconstructed
        # context's index on a device that did not compile the frame.
        def make_context_across_graph_break(x):
            ctx = device_module.device(x.device)
            torch._dynamo.graph_break()
            return ctx

        torch._dynamo.reset()
        compiled = torch.compile(make_context_across_graph_break, backend="eager")
        for dev in (0, 1):
            with device_module.device(dev):
                ctx = compiled(torch.zeros(1, device=f"{device_type}:{dev}"))
                self.assertEqual(ctx.idx, dev)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_constant_device_context_is_an_error_under_coor(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        # A constant device context bakes the compiling rank's index into the graph
        # and moves the current device away from what every rank-relative device in
        # the frame denotes -- so entering one around a rank-relative context used to
        # silently allocate on the wrong GPU. Refuse it instead.
        from torch._dynamo.exc import CompileOnOneRankUnsupported

        def f(x):
            ctx = device_module.device(x.device)
            with device_module.device(1):
                with ctx:
                    return torch.ones(1, device=device_type)

        torch._dynamo.reset()
        with device_module.device(0):
            x = torch.zeros(1, device=f"{device_type}:0")
            with self.assertRaisesRegex(
                CompileOnOneRankUnsupported,
                rf"Cannot enter torch\.{device_type}\.device\(1\) under compile_on_one_rank",
            ):
                torch.compile(f, backend="eager", fullgraph=True)(x)

        # Even the compiling rank's own index is refused: it is wrong on every other
        # rank that runs the artifact.
        def g(x):
            with device_module.device(0):
                return torch.ones(1, device=device_type) + x

        torch._dynamo.reset()
        with device_module.device(0):
            with self.assertRaisesRegex(
                CompileOnOneRankUnsupported,
                rf"Cannot enter torch\.{device_type}\.device\(0\) under compile_on_one_rank",
            ):
                torch.compile(g, backend="eager")(x)

        # Off CooR the same code is fine, and follows eager onto the input's device.
        torch._dynamo.reset()
        with compiler_config.patch(compile_on_one_rank=False), device_module.device(0):
            out = torch.compile(f, backend="eager", fullgraph=True)(x)
            self.assertEqual(out.device, torch.device(f"{device_type}", 0))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("stream_kind", (device_type, "generic"))
    @parametrize("use_kwarg", (True, False))
    def test_current_device_stream_constructor_under_coor(
        self, device, stream_kind, use_kwarg
    ):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.testing import CompileCounterWithBackend

        def f(x):
            if stream_kind == device_type:
                stream = (
                    device_module.Stream(device=x.device)
                    if use_kwarg
                    else device_module.Stream(x.device)
                )
            else:
                stream = (
                    torch.Stream(device=x.device)
                    if use_kwarg
                    else torch.Stream(x.device)
                )
            return x + 1, stream

        cnt = CompileCounterWithBackend("inductor")
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with device_module.device(0):
            _, stream = compiled(torch.zeros(1, device=f"{device_type}:0"))
            self.assertEqual(stream.device, torch.device(f"{device_type}:0"))
        with device_module.device(1):
            x = torch.zeros(1, device=f"{device_type}:1")
            result, stream = compiled(x)
            self.assertEqual(result, x + 1)
            self.assertEqual(stream.device, torch.device(f"{device_type}:1"))

        self.assertEqual(cnt.frame_count, 1)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize(
        "origin",
        (
            "constructor",
            "generic_default_constructor",
            "generic_none_constructor",
            "generic_bare_constructor",
            "generic_cpu_constructor",
            f"{device_type}_default_constructor",
            "accelerator_current",
            f"{device_type}_current",
        ),
    )
    @parametrize("attr", ("device", "device_index", "device_index_via_device"))
    def test_current_device_stream_observation_under_coor(self, device, origin, attr):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.testing import CompileCounter

        def f(x):
            if origin == "constructor":
                stream = torch.Stream(device=x.device)
            elif origin == "generic_default_constructor":
                stream = torch.Stream()
            elif origin == "generic_none_constructor":
                stream = torch.Stream(device=None)
            elif origin == "generic_bare_constructor":
                stream = torch.Stream(device=device_type)
            elif origin == "generic_cpu_constructor":
                stream = torch.Stream(device="cpu")
            elif origin == f"{device_type}_default_constructor":
                stream = device_module.Stream()
            elif origin == "accelerator_current":
                stream = torch.accelerator.current_stream(x.device)
            else:
                stream = device_module.current_stream(x.device)
            observation = (
                stream.device.index
                if attr == "device_index_via_device"
                else getattr(stream, attr)
            )
            return x + 1, observation

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with device_module.device(0):
            compiled(torch.zeros(1, device=f"{device_type}:0"))
        with device_module.device(1):
            x = torch.zeros(1, device=f"{device_type}:1")
            self.assertEqual(compiled(x), f(x))

        self.assertEqual(cnt.frame_count, 1)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("stream_kind", ("generic", device_type))
    @parametrize("comparison", ("eq", "ne"))
    @parametrize("matches_current", (True, False))
    def test_current_stream_equality_under_coor(
        self, device, stream_kind, comparison, matches_current
    ):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.testing import CompileCounter

        def f(x, stream):
            current = (
                torch.accelerator.current_stream(x.device)
                if stream_kind == "generic"
                else device_module.current_stream(x.device)
            )
            matches = stream == current if comparison == "eq" else stream != current
            return x + (1 if matches else 2)

        def make_stream(matches):
            if stream_kind == "generic":
                return torch.accelerator.current_stream() if matches else torch.Stream()
            return device_module.current_stream() if matches else device_module.Stream()

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with device_module.device(0):
            x = torch.zeros(1, device=f"{device_type}:0")
            stream = make_stream(matches_current)
            compiled(x, stream)
        with device_module.device(1):
            x = torch.zeros(1, device=f"{device_type}:1")
            stream = make_stream(matches_current)
            self.assertEqual(compiled(x, stream), f(x, stream))

            opposite = make_stream(not matches_current)
            self.assertEqual(compiled(x, opposite), f(x, opposite))

        self.assertEqual(cnt.frame_count, 2)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("stream_kind", ("generic", device_type))
    def test_other_device_current_stream_under_coor(self, device, stream_kind):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.testing import CompileCounter

        mod = torch.accelerator if stream_kind == "generic" else device_module

        def f(x, stream):
            return x + (1 if stream == mod.current_stream() else 2)

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with device_module.device(0):
            x = torch.zeros(1, device=f"{device_type}:0")
            # Current on device 1 but not on the current device, so not "current".
            other = mod.current_stream(1)
            self.assertEqual(compiled(x, other), f(x, other))
            own = mod.current_stream(0)
            self.assertEqual(compiled(x, own), f(x, own))

        self.assertEqual(cnt.frame_count, 2)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_cpu_stream_equality_under_coor(self, device):
        device_type = torch.device(device).type

        def f(x, stream):
            return x + (1 if stream == torch.accelerator.current_stream() else 2)

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.zeros(1, device=device_type)
        stream = torch.Stream(device="cpu")
        self.assertEqual(compiled(x, stream), f(x, stream))
        self.assertEqual(compiled(x, stream), f(x, stream))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("stream_kind", ("generic", device_type, "subclass"))
    @parametrize("query", ("generic", device_type))
    @parametrize("comparison", ("eq", "ne"))
    def test_mixed_type_current_stream_comparison_under_coor(
        self, device, stream_kind, query, comparison
    ):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)

        class SubStream(torch.Stream):
            pass

        cls = {"generic": torch.Stream, device_type: device_module.Stream}.get(
            stream_kind, SubStream
        )
        mod = torch.accelerator if query == "generic" else device_module

        def f(x, stream):
            current = mod.current_stream()
            matches = stream == current if comparison == "eq" else stream != current
            return x + (1 if matches else 2)

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.zeros(1, device=device_type)
        # Non-current first, so a guard that misses the flip reuses the wrong graph.
        for base in (torch.Stream(), torch.accelerator.current_stream()):
            stream = cls(
                stream_id=base.stream_id,
                device_index=base.device_index,
                device_type=base.device_type,
            )
            self.assertEqual(compiled(x, stream), f(x, stream))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_current_stream_ordering_raises_under_coor(self, device):
        device_type = torch.device(device).type

        def f(x, stream):
            try:
                return x + (1 if stream < torch.accelerator.current_stream() else 2)
            except TypeError:
                return x + 3

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.zeros(1, device=device_type)
        stream = torch.Stream()
        self.assertEqual(compiled(x, stream), f(x, stream))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("stream_kind", ("generic", device_type))
    def test_nested_current_device_stream_observation_under_coor(
        self, device, stream_kind
    ):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.testing import CompileCounter

        def f(x):
            stream = (
                torch.Stream(device=x.device)
                if stream_kind == "generic"
                else device_module.Stream(device=x.device)
            )
            with stream:
                current = (
                    torch.accelerator.current_stream(x.device)
                    if stream_kind == "generic"
                    else device_module.current_stream(x.device)
                )
                return x + current.device.index, current == stream

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with device_module.device(0):
            compiled(torch.zeros(1, device=f"{device_type}:0"))
        with device_module.device(1):
            # f reads x and writes its result on a side stream that is not
            # ordered with the default stream, so sync on both sides.
            x = torch.zeros(1, device=f"{device_type}:1")
            device_module.synchronize()
            actual, expected = compiled(x), f(x)
            device_module.synchronize()
            self.assertEqual(actual, expected)

        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_explicit_index_stream_is_an_error_under_coor(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.exc import CompileOnOneRankUnsupported

        device_type_enum = torch.accelerator.current_stream().device_type
        ctors = [
            lambda: device_module.Stream(0),
            lambda: device_module.Stream(f"{device_type}:0"),
            lambda: device_module.Stream(device=torch.device(device_type, 0)),
            lambda: device_module.Stream(device_index=0, device_type=device_type_enum),
            lambda: torch.Stream(f"{device_type}:0"),
        ]
        for ctor in ctors:
            torch._dynamo.reset()
            with self.assertRaisesRegex(
                CompileOnOneRankUnsupported, "explicit device index"
            ):
                torch.compile(lambda x: (x + 1, ctor()), backend="eager")(
                    torch.zeros(1, device=f"{device_type}")
                )

        # An index-less device follows the current one and is allowed.
        torch._dynamo.reset()
        _, stream = torch.compile(
            lambda x: (x + 1, device_module.Stream(device_type)), backend="eager"
        )(torch.zeros(1, device=f"{device_type}"))
        self.assertEqual(stream.device.type, f"{device_type}")

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_as_dict_key_under_coor(self, device):
        device_type = torch.device(device).type
        # Equality reports the current device equal to an explicit cuda:N, so under
        # CooR every device of one type hashes alike and equality decides the bucket.
        from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype

        def sourceless():
            x = torch.randn(4, device=device_type)
            y = torch.randn(4, device=device_type)
            return len({x.device: 1, y.device: 2})

        def sourced(x, y):
            return len({x.device: 1, y.device: 2})

        def with_cpu(x):
            return len({x.device: 1, torch.device("cpu"): 2})

        def grouped(x, y):
            return len(_group_tensors_by_device_and_dtype([[x, y]]))

        def mixed(x):
            return len({x.device: 1, torch.device(f"{device_type}:0"): 2})

        x = torch.randn(4, device=device_type)
        y = torch.randn(4, device=device_type)
        cases = [
            (sourceless, ()),
            (sourced, (x, y)),
            (with_cpu, (x,)),
            (grouped, (x, y)),
        ]
        for fn, args in cases:
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(compiled(*args), fn(*args))

        # Against an explicit index, key equality depends on the runtime index.
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.UserError, "Could not guard on data-dependent expression"
        ):
            torch.compile(mixed, backend="eager", fullgraph=True)(x)
        torch._dynamo.reset()
        self.assertEqual(torch.compile(mixed, backend="eager")(x), mixed(x))

        # Without compile_on_one_rank the device is an ordinary constant again.
        with compiler_config.patch(compile_on_one_rank=False):
            torch._dynamo.reset()
            self.assertEqual(
                torch.compile(mixed, backend="eager", fullgraph=True)(x), mixed(x)
            )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_clip_grad_norm_under_coor(self, device):
        device_type = torch.device(device).type
        m = torch.nn.Linear(4, 4, device=device_type)
        inp = torch.randn(2, 4, device=device_type)

        def step(inp):
            m.zero_grad()
            m(inp).sum().backward()
            return torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)

        expected = step(inp)
        for backend in ("eager", "inductor"):
            torch._dynamo.reset()
            self.assertEqual(torch.compile(step, backend=backend)(inp), expected)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_index_observation_is_cached_per_graph(self, device):
        device_type = torch.device(device).type
        # One node per graph, the way _current_device_edge already caches the device
        # itself. A fresh node per read means a fresh unbacked symbol per read, so
        # two reads are not comparable to each other, and N reads cost N fallback
        # kernels and N cudagraph partition boundaries for a value that cannot
        # change within a graph.
        from torch._dynamo.testing import EagerAndRecordGraphs

        backend = EagerAndRecordGraphs()

        def f(x):
            return x + x.device.index + x.get_device() + x.device.index

        torch._dynamo.reset()
        torch.compile(f, backend=backend, fullgraph=True)(
            torch.zeros(1, device=device_type)
        )
        nodes = [
            n
            for g in backend.graphs
            for n in g.graph.nodes
            if "current_device_index" in str(n.target)
        ]
        self.assertEqual(len(nodes), 1, f"expected one cached node, got {len(nodes)}")

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_index_does_not_graph_break_by_default(self, device):
        device_type = torch.device(device).type
        # new_dynamic_size() also trips the allow_dynamic_output_shape_ops gate,
        # which Dynamo sets to "one_graph", so without fullgraph=True a device-index
        # read breaks the graph and claims the op's "output shape depends on input
        # Tensor data" -- which is not true of a nullary op returning a device index.
        from torch._dynamo.testing import EagerAndRecordGraphs

        backend = EagerAndRecordGraphs()
        torch._dynamo.reset()
        torch.compile(lambda x: x * 2 + x.device.index, backend=backend)(
            torch.zeros(1, device=device_type)
        )

        self.assertEqual(len(backend.graphs), 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_index_predicate_is_data_dependent_under_coor(self, device):
        device_type = torch.device(device).type

        def f(x):
            return x + (1 if x.device.index == 0 else 2)

        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.UserError, "Could not guard on data-dependent expression"
        ):
            torch.compile(f, backend="eager", fullgraph=True)(
                torch.zeros(1, device=device_type)
            )

        torch._dynamo.reset()
        x = torch.zeros(1, device=device_type)
        self.assertEqual(torch.compile(f, backend="eager")(x), f(x))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_get_device_predicate_is_data_dependent_under_coor(self, device):
        device_type = torch.device(device).type

        # Branching on the index is the one thing that cannot be honoured. The value
        # is unknown until the artifact runs, so under fullgraph=True there is no
        # answer to fold and the data-dependent error is the correct outcome -- an
        # error is what should happen, not something to be worked around. Pinned
        # because the tempting "fix" is to specialize the branch, which silently
        # hands every rank the tracing rank's answer.
        def branch(x):
            return x + (1 if x.get_device() == 0 else 2)

        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.UserError, "Could not guard on data-dependent expression"
        ):
            torch.compile(branch, backend="eager", fullgraph=True)(
                torch.zeros(1, device=device_type)
            )

        # Without fullgraph the same predicate is a graph break, not an error, and
        # the eager continuation answers it against the device actually in use.
        torch._dynamo.reset()
        x = torch.zeros(1, device=device_type)
        self.assertEqual(torch.compile(branch, backend="eager")(x), branch(x))

        # A predicate the index bound already settles must still fold. get_device()
        # is emitted with a non-negative range, so this is provable for every rank
        # and erroring on it would be over-eager.
        def provable(x):
            return x + (1 if x.get_device() >= 0 else 2)

        torch._dynamo.reset()
        self.assertEqual(
            torch.compile(provable, backend="eager", fullgraph=True)(x), provable(x)
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_inductor_code_identical_across_cache_dirs(self, device):
        # The artifact may be built on one machine and run on another (compatible) one,
        # so generated text must not embed machine-specific paths -- the inductor cache
        # dir is absolute and carries the building user's name. Two fresh cache roots
        # stand in for two machines; a cross-device diff cannot see this class at all
        # because both ranks there share one cache dir.
        import re

        from torch._inductor.utils import fresh_cache

        def code_with_fresh_cache():
            with fresh_cache():
                return self._inductor_code_on_device(
                    0, self._coor_inductor_fn, ((2, 8),)
                )

        code_a, code_b = code_with_fresh_cache(), code_with_fresh_cache()

        def norm(s):
            return re.sub(r"AOT ID: \['\d+_", "AOT ID: ['N_", s)

        if norm(code_a) != norm(code_b):
            diff = "".join(
                difflib.unified_diff(
                    norm(code_a).splitlines(keepends=True),
                    norm(code_b).splitlines(keepends=True),
                    fromfile="cache_dir_a",
                    tofile="cache_dir_b",
                )
            )
            self.fail(
                f"inductor code depends on the cache dir, so it is not portable to "
                f"another machine:\n{diff}"
            )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_extern_kernel_device_arg_not_baked(self, device):
        device_type = torch.device(device).type
        # An aten fallback that keeps a device= argument (randperm has no inductor
        # lowering) renders that argument through val_to_arg_str's repr() path, which
        # bakes the index as device(type='cuda', index=0) -- a form the "cuda:N" checks
        # miss entirely.
        from torch._inductor.utils import run_and_get_code

        def f(x):
            return torch.randperm(8, device=x.device) + 0

        torch._dynamo.reset()
        with torch.accelerator.device_index(0):
            compiled = torch.compile(f, backend="inductor", fullgraph=True)
            out, codes = run_and_get_code(
                compiled, torch.randn(2, 8, device=f"{device_type}:0")
            )
        code = "\n".join(codes)
        self.assertIn("torch.ops.aten.randperm", code)  # still the fallback path
        self._assert_no_baked_device(code)
        self.assertEqual(sorted(out.tolist()), list(range(8)))

    @requires_multigpu
    @skipIfXpu(
        msg="inductor cudagraphs is CUDA-only, https://github.com/intel/torch-xpu-ops/issues/5338"
    )
    @compiler_config.patch(compile_on_one_rank=True)
    @torch._inductor.config.patch({"triton.cudagraphs": True})
    def test_cudagraphs_under_coor_runs_on_nonzero_device(self, device):
        device_type = torch.device(device).type
        # cudagraphs is not refused under CooR (see the guard in compile_fx.py): its
        # device dependence lives in the wrapper-level artifact, which is not shared
        # across ranks today. Pin that it works on a rank's own device.
        inp = torch.randn(2, 8, device=f"{device_type}:1")
        ref = self._coor_inductor_fn(inp)
        torch._dynamo.reset()
        with torch.accelerator.device_index(1):
            compiled = torch.compile(
                self._coor_inductor_fn, backend="inductor", fullgraph=True
            )
            for _ in range(3):  # replay, not just record
                out = compiled(inp)
        self.assertEqual(out.device, torch.device(f"{device_type}:1"))
        self.assertEqual(out, ref)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_inductor_runs_on_nonzero_device(self, device):
        device_type = torch.device(device).type
        # Problem 2 (runtime): a graph compiled under CooR must run on a rank's own
        # (non-zero) device -- the device guard, stream, and kernel load must follow the
        # runtime current device, not a baked index.
        torch._dynamo.reset()
        with torch.accelerator.device_index(1):
            compiled = torch.compile(
                self._coor_inductor_fn, backend="inductor", fullgraph=True
            )
            out = compiled(torch.randn(2, 8, device=f"{device_type}:1"))
        self.assertEqual(out.device, torch.device(f"{device_type}:1"))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_inductor_compiled_on_one_device_runs_on_another(self, device):
        # Problem 3 (shareable artifact): a graph first compiled on cuda:0 must produce a
        # correct result when the same code is compiled and run on cuda:1 with the on-disk
        # cache warm from the cuda:0 run.
        #
        # This now exercises reload of the cuda:0 artifact. The device index used to reach
        # the FX graph cache key through example_inputs' TensorMetadata, so cuda:1 missed
        # and rebuilt; extract_tensor_metadata_for_cache_key drops it under CooR, leaving
        # a key that is byte-identical across ranks. The earlier revision of this test
        # asserted the miss precisely so that landing that key would trip it rather than
        # silently widen what it covers -- this is that landing. The hit is asserted
        # alongside the device and value checks, since a shared artifact is only useful
        # if it still runs on the reusing rank's own device.
        device_type = torch.device(device).type
        from torch._dynamo.utils import counters
        from torch._inductor.utils import clear_caches, fresh_cache

        inp1 = torch.randn(2, 8, device=f"{device_type}:1")
        ref = self._coor_inductor_fn(inp1)
        with fresh_cache():
            with torch.accelerator.device_index(0):
                compiled = torch.compile(
                    self._coor_inductor_fn, backend="inductor", fullgraph=True
                )
                compiled(
                    torch.randn(2, 8, device=f"{device_type}:0")
                )  # populate cache on cuda:0
            # Drop in-memory caches (keeping the on-disk bundle) so the cuda:1 run reloads
            # from disk -- simulating a fresh per-rank process rather than reusing the
            # cuda:0 launcher in memory.
            torch._dynamo.reset()
            clear_caches()
            counters.clear()
            with torch.accelerator.device_index(1):
                compiled = torch.compile(
                    self._coor_inductor_fn, backend="inductor", fullgraph=True
                )
                out = compiled(inp1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(out.device, torch.device(f"{device_type}:1"))
        self.assertEqual(out, ref)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_inductor_shared_kernel_reused_in_process_across_devices(self, device):
        device_type = torch.device(device).type
        # A rank only ever drives one device, but CooR's kernel cache key is
        # device-agnostic, so within one process the in-memory autotuner hands the same
        # loaded launcher to whatever device is current. A loaded CUfunction is
        # device-bound, so the launcher must keep per-device handles; otherwise a kernel
        # first loaded on cuda:0 and then launched on a cuda:1 stream raises `invalid
        # resource handle`. This is not the production execution model, but it is
        # reachable from any process that compiles for two devices -- including this
        # test file -- and it only shows up on a cold cache, so it is pinned here.
        from torch._inductor.utils import clear_caches, fresh_cache

        inp0 = torch.randn(2, 8, device=f"{device_type}:0")
        ref0 = self._coor_inductor_fn(inp0)
        inp1 = torch.randn(2, 8, device=f"{device_type}:1")
        ref1 = self._coor_inductor_fn(inp1)
        torch._dynamo.reset()
        clear_caches()
        with fresh_cache():
            compiled = torch.compile(
                self._coor_inductor_fn, backend="inductor", fullgraph=True
            )
            with torch.accelerator.device_index(0):
                out0 = compiled(inp0)
            # The same in-process autotuner (loaded on cuda:0) now launches on cuda:1.
            with torch.accelerator.device_index(1):
                out1 = compiled(inp1)
        self.assertEqual(out0.device, torch.device(f"{device_type}:0"))
        self.assertEqual(out1.device, torch.device(f"{device_type}:1"))
        self.assertEqual(out0, ref0)
        self.assertEqual(out1, ref1)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_user_defined_triton_kernel_reused_in_process_across_devices(self, device):
        device_type = torch.device(device).type
        # Same cross-device reuse as the test above, for a user-defined triton.jit
        # kernel. That one passes only because an inductor-generated kernel gets the
        # static launcher, which keeps its handles per device. USER_AUTOTUNE is refused
        # by check_can_launch unless static_launch_user_defined_triton_kernels is set,
        # and that defaults off, so these kernels fall back to TritonCompileResult --
        # which binds one CUfunction at _init_handles() time and reuses it for every
        # later launch.
        #
        # Before the index was dropped here, the baked DeviceProperties(index=N) gave
        # each device its own cache key and hence its own autotuner, so the single
        # baked function was never reached. Dropping it is what makes one artifact
        # serve both devices.
        from torch._inductor.utils import clear_caches, fresh_cache

        fn = self._make_coor_user_defined_triton_fn()
        inp0 = torch.randn(128, device=f"{device_type}:0")
        inp1 = torch.randn(128, device=f"{device_type}:1")
        torch._dynamo.reset()
        clear_caches()
        with fresh_cache():
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            with torch.accelerator.device_index(0):
                out0 = compiled(inp0)
            # The same in-process autotuner (loaded on cuda:0) now launches on cuda:1.
            with torch.accelerator.device_index(1):
                out1 = compiled(inp1)
        self.assertEqual(out0.device, torch.device(f"{device_type}:0"))
        self.assertEqual(out1.device, torch.device(f"{device_type}:1"))
        self.assertEqual(out0, inp0 + 1)
        self.assertEqual(out1, inp1 + 1)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_passthrough_custom_backend_tracks_current_device_under_coor(
        self, device
    ):
        device_type = torch.device(device).type
        from torch._dynamo.testing import CompileCounter

        def f(x):
            return torch.zeros(x.shape[0], device=x.device)

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with torch.accelerator.device_index(0):
            compiled(torch.ones(1, device=f"{device_type}:0"))
        with torch.accelerator.device_index(1):
            x = torch.ones(1, device=f"{device_type}:1")
            actual = compiled(x)
            expected = f(x)

        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(actual.device, expected.device)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("origin", ("input", "factory"))
    def test_device_observations_track_current_device_under_coor(self, device, origin):
        device_type = torch.device(device).type
        from torch._dynamo.testing import CompileCounterWithBackend

        def f(x):
            y = torch.zeros(x.shape, device=x.device) if origin == "factory" else x
            return (
                y + y.device.index,
                y.device == torch.device(f"{device_type}:1"),
                torch.device(f"{device_type}:1") == y.device,
                y.device != torch.device(f"{device_type}"),
                y.device,
            )

        cnt = CompileCounterWithBackend("inductor")
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with torch.accelerator.device_index(0):
            x = torch.zeros(1, device=f"{device_type}:0")
            self.assertEqual(compiled(x), f(x))
        with torch.accelerator.device_index(1):
            x = torch.zeros(1, device=f"{device_type}:1")
            self.assertEqual(compiled(x), f(x))

        self.assertEqual(cnt.frame_count, 1)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("consumer", ("synchronize", "current_stream", "get_device_module"))
    def test_current_device_consumers_under_coor(self, device, consumer):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)
        from torch._dynamo.testing import CompileCounter

        def f(x):
            if consumer == "synchronize":
                torch.get_device_module(device_type).synchronize(x.device)
                return x + 1
            if consumer == "current_stream":
                return x + 1, torch.accelerator.current_stream(x.device)
            module = torch.get_device_module(x.device)
            return x + (1 if module is device_module else 2)

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with torch.accelerator.device_index(0):
            compiled(torch.zeros(1, device=f"{device_type}:0"))
        with torch.accelerator.device_index(1):
            x = torch.zeros(1, device=f"{device_type}:1")
            if consumer == "synchronize":
                with patch.object(torch.accelerator, "synchronize") as synchronize:
                    actual = compiled(x)
                self.assertEqual(actual, x + 1)
                self.assertEqual(
                    synchronize.call_args.args, (torch.device(device_type),)
                )
            else:
                self.assertEqual(compiled(x), f(x))

        self.assertEqual(cnt.frame_count, 1)

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("origin", ("input", "intermediate"))
    def test_get_device_tracks_current_device_under_coor(self, device, origin):
        device_type = torch.device(device).type
        # get_device() returns an int, and an int has no index-less form. Folding the
        # tracing rank's index would make every rank sharing the artifact report
        # cuda:0 -- no guard fails, nothing recompiles, and the answer is just wrong.
        #
        # Both assertions matter and neither prejudges the fix. Correctness rules
        # out folding the index; the single cache entry rules out "fixing" it with
        # an exact device guard, which would trade a wrong answer for a per-rank
        # artifact and give up what CooR is for.
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list
        from torch._dynamo.testing import CompileCounter

        def f(x):
            y = x + 1 if origin == "intermediate" else x
            return y + y.get_device()

        torch._dynamo.reset()
        # fullgraph, and count frames rather than only f's own cache entries: a
        # graph-breaking implementation compiles resume functions under their own
        # code objects, which _debug_get_cache_entry_list(f) does not see, so the
        # cache-entry assertion alone passes for an implementation that breaks.
        cnt = CompileCounter()
        compiled = torch.compile(f, backend=cnt, fullgraph=True)
        with torch.accelerator.device_index(0):
            compiled(torch.zeros(1, device=f"{device_type}:0"))

        with torch.accelerator.device_index(1):
            x = torch.zeros(1, device=f"{device_type}:1")
            self.assertEqual(
                compiled(x),
                f(x),
                "get_device() folded the tracing rank's index, so rank 1 was told "
                f"it is on device {device_type}:0",
            )
        self.assertEqual(
            cnt.frame_count,
            1,
            "the traced frame must stay rank-portable; a second compile means a "
            "device guard forced a per-rank recompile",
        )
        self.assertLessEqual(len(_debug_get_cache_entry_list(f)), 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_current_stream_explicit_index_refused_under_coor(self, device):
        device_type = torch.device(device).type
        device_module = torch.get_device_module(device_type)

        def f(x):
            return device_module.current_stream(1), x + 1

        x = torch.zeros(1, device=f"{device_type}:0")
        with self.assertRaisesRegex(
            torch._dynamo.exc.CompileOnOneRankUnsupported,
            "current_stream with an explicit device index",
        ):
            torch.compile(f, backend="eager", fullgraph=True)(x)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_device_index_symbol_preserves_zero_one(self, device):
        # Accelerator indices zero and one must remain valid symbolic values.
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            index = torch.ops.coor.current_device_index.default()

        index_range = shape_env.var_to_range[index.node.expr]
        self.assertEqual(index_range.lower, 0)
        self.assertIn(0, index_range)
        self.assertIn(1, index_range)

    @requires_multigpu
    @skipIfXpu(
        msg="inductor cudagraphs is CUDA-only, https://github.com/intel/torch-xpu-ops/issues/5338"
    )
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("graph_partition", (False, True))
    def test_cudagraphs_reuses_artifact_across_devices(self, device, graph_partition):
        # cudagraphify takes its device from the loaded artifact, so an artifact that
        # recorded the compiling rank's index would capture on cuda:0 for a cuda:1 rank.
        from torch._dynamo.utils import counters
        from torch._inductor.utils import clear_caches, fresh_cache

        inp1 = torch.randn(2, 8, device="cuda:1")
        ref = self._coor_inductor_fn(inp1)
        cfg = {"triton.cudagraphs": True, "graph_partition": graph_partition}
        with fresh_cache(), torch._inductor.config.patch(cfg):
            with torch.cuda.device(0):
                compiled = torch.compile(
                    self._coor_inductor_fn, backend="inductor", fullgraph=True
                )
                compiled(torch.randn(2, 8, device="cuda:0"))
            torch._dynamo.reset()
            clear_caches()
            counters.clear()
            with torch.cuda.device(1):
                compiled = torch.compile(
                    self._coor_inductor_fn, backend="inductor", fullgraph=True
                )
                for _ in range(3):  # replay, not just record
                    out = compiled(inp1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
        self.assertEqual(out.device, torch.device("cuda:1"))
        self.assertEqual(out, ref)


class TestCompileOnOneRankCudaOnly(TestCase):
    hw_classification = HardwareClassification.CUDA
    _rng_fn = staticmethod(TestCompileOnOneRankDeviceAsParameter._rng_fn)
    _assert_no_baked_device = (
        TestCompileOnOneRankDeviceAsParameter._assert_no_baked_device
    )

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @parametrize("align_random_eager", (False, True))
    def test_rng_ops_compile_under_coor(self, device, align_random_eager):
        # replace_random/replace_randint run on the joint graph, where a factory's
        # device operand is still a coor current_device() node. Handing that node to
        # inductor_prims.seed() failed every RNG op:
        #
        #   RuntimeError: prims::inductor_seed() Expected a value of type 'Device'
        #                 for argument 'device' but instead found type 'Node'
        #
        # Comparing against CooR off also checks that the per-replacement
        # current_device() nodes still fuse into one seed; otherwise the values shift.
        device_type = torch.device(device).type
        from torch._inductor.utils import fresh_cache, run_and_get_code

        x = torch.randn(64, 128, device=device_type, requires_grad=True)

        def run(coor):
            torch._dynamo.reset()
            with (
                compiler_config.patch(compile_on_one_rank=coor),
                torch._inductor.config.patch(align_random_eager=align_random_eager),
                fresh_cache(),
            ):
                torch.manual_seed(0)
                compiled = torch.compile(self._rng_fn, backend="inductor")
                return run_and_get_code(compiled, x)

        out, codes = run(True)
        ref, _ = run(False)
        self.assertEqual(out, ref)
        self._assert_no_baked_device("\n".join(codes))

    @requires_multigpu
    @compiler_config.patch(compile_on_one_rank=True)
    @parametrize("align_random_eager", (False, True))
    def test_rng_replacements_rank_agnostic_before_post_grad(
        self, device, align_random_eager
    ):
        # The fx graph cache key hashes the graph before post_grad respecializes
        # current_device(), so a replacement that bakes the compiling rank's device
        # there is invisible in the output code but still splits the cache per rank.
        device_type = torch.device(device).type
        from torch._inductor.utils import fresh_cache

        def graphs_on(dev):
            capture = CaptureGraphs()
            torch._dynamo.reset()
            cfg = torch._inductor.config.patch(
                align_random_eager=align_random_eager,
                post_grad_custom_pre_pass=capture,
            )
            with torch.accelerator.device_index(dev), cfg, fresh_cache():
                x = torch.randn(
                    64, 128, device=f"{device_type}:{dev}", requires_grad=True
                )
                torch.compile(self._rng_fn, backend="inductor")(x).sum().backward()
            return "\n".join(capture.graphs)

        graph0, graph1 = graphs_on(0), graphs_on(1)
        self.assertIn("coor.current_device", graph0)
        self.assertNotIn("index=0", graph0)
        self.assertEqual(graph0, graph1)

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_post_grad_replacement_with_device_under_coor(self, device):
        # pointless_cumsum_replacement builds an arange on the matched device, and it
        # runs after respecialize_current_device_nodes, outside rank_agnostic_passes.
        # A current_device() node spliced in there is never concretised before lowering.
        device_type = torch.device(device).type
        from torch._inductor.utils import fresh_cache, run_and_get_code

        def f(x):
            return torch.full([4, 128], 1.0, device=x.device).cumsum(1) * x

        torch._dynamo.reset()
        x = torch.randn(4, 128, device=device_type)
        with fresh_cache():
            out, codes = run_and_get_code(torch.compile(f, fullgraph=True), x)
        self.assertEqual(out, f(x))
        self._assert_no_baked_device("\n".join(codes))

    @unittest.skipIf(not torch.accelerator.is_available(), "requires an accelerator")
    @compiler_config.patch(compile_on_one_rank=True)
    def test_mutating_custom_op_with_device_arg_under_coor(self, device):
        # decompose_auto_functionalized re-traces its replacement graph; with CooR
        # live that replays a current_device() node, which make_fx cannot handle.
        device_type = torch.device(device).type
        with torch.library._scoped_library("coor_test", "FRAGMENT") as lib:
            lib.define("fill_ones(Tensor(a!) out, Device d) -> ()")

            def fill_ones(out, d):
                out.copy_(torch.ones(out.shape, device=d))

            lib.impl("fill_ones", fill_ones, "CompositeExplicitAutograd")
            lib.impl("fill_ones", lambda out, d: None, "Meta")

            def f(x):
                y = x.clone()
                torch.ops.coor_test.fill_ones(y, x.device)
                return y + x

            torch._dynamo.reset()
            x = torch.randn(8, device=device_type)
            self.assertEqual(torch.compile(f, fullgraph=True)(x), f(x))


class TestCompileOnOneRankNoVisibleDevice(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @unittest.skipIf(
        torch.version.cuda is None
        and torch.version.hip is None
        and torch.version.xpu is None,
        "needs a GPU-enabled build whose devices can be hidden",
    )
    def test_coor_compiles_on_gpu_build_with_no_visible_device(self):
        # A GPU-enabled build running where no device is visible -- a container started
        # without --gpus, a scheduler setting CUDA_VISIBLE_DEVICES="", every GPU already
        # allocated -- must still compile a cpu graph under CooR. current_accelerator()
        # reports what the *build* supports rather than what is present, so without an
        # availability check the device-index lookup raises "No CUDA GPUs are available"
        # from inside wrapper codegen.
        #
        # This needs a subprocess: CI never runs that combination directly (GPU jobs have
        # GPUs, CPU jobs have no GPU build), and the devices have to be hidden before
        # torch initializes them, so hiding them in-process is not possible.
        script = textwrap.dedent(
            """
            import torch
            import torch.compiler.config as compiler_config

            assert torch.accelerator.device_count() == 0, "expected no visible devices"
            with compiler_config.patch(compile_on_one_rank=True):
                compiled = torch.compile(
                    lambda x: x + 1, backend="inductor", fullgraph=True
                )
                out = compiled(torch.randn(4))
            assert out.device.type == "cpu", out.device
            """
        )
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            # Hide SYCL devices, for xpu. An empty ZE_AFFINITY_MASK means "no mask"
            # and an out-of-range index segfaults level-zero init, so exclude every
            # device of every backend with the selector's negative filter instead.
            # current_accelerator() still reports xpu, which is the case under test.
            "ONEAPI_DEVICE_SELECTOR": "!*:*",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
        }
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"CooR compile failed with no visible device:\n{proc.stderr[-3000:]}",
        )


def _baked_pg_constants(gm):
    """get_attr nodes that resolve to a torchbind ProcessGroup baked onto the gm.

    These are unserializable: torch.classes.c10d.ProcessGroup has no
    __getstate__, so GraphPickler.dumps fails on them.
    """
    out = []
    for node in gm.graph.nodes:
        if node.op != "get_attr":
            continue
        val = gm
        for part in node.target.split("."):
            val = getattr(val, part)
        if isinstance(val, torch.ScriptObject) and "ProcessGroup" in val._type().name():
            out.append(node.target)
    return out


def _call_targets(gm):
    return [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]


# GraphPickler metadata filter mirroring graph_trainer's distributed filter:
# distributed ops (mesh_get_process_group) keep a real ProcessGroup in
# node.meta["val"]/["eager_input_vals"], which is not picklable and not needed.
def _drop_distributed_meta(key):
    return key not in (
        "val",
        "eager_input_vals",
        "source_fn_stack",
        "nn_module_stack",
        "fwd_source_fn_stack",
    )


@unittest.skipIf(not dist.is_available(), "distributed not available")
class TestCompileOnOneRankLegacyCollective(TestCase):
    """Legacy in-place c10d collectives (dist.all_reduce) under compile_on_one_rank.

    The in-place op ``c10d.allreduce_`` binds the ProcessGroup directly, so make_fx
    bakes it onto the GraphModule as a torchbind constant that GraphPickler cannot
    serialize. Under compile_on_one_rank two things change so the group flows into
    the graph from the (input) mesh instead of being baked in:
      - DeviceMesh.get_group() emits a mesh_get_process_group op, and
      - legacy collectives are remapped to functional collectives that take the
        group as an op argument.
    Single process with a fake PG -- this is the failing precompile CI step.
    """

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self.store = FakeStore()
        dist.init_process_group(backend="fake", store=self.store, rank=0, world_size=2)
        self.mesh = init_device_mesh("cpu", (2,))

    def tearDown(self):
        dist.destroy_process_group()
        super().tearDown()

    @staticmethod
    def _fn(t, mesh):
        t = t.clone()
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=mesh.get_group())
        return t + 1

    @compiler_config.patch(compile_on_one_rank=True)
    def test_legacy_all_reduce_serializes_under_coor(self):
        gm = make_fx(self._fn, tracing_mode="fake")(torch.arange(4.0), self.mesh)
        targets = _call_targets(gm)

        # Legacy in-place collective is remapped to a functional collective whose
        # group comes from the mesh in-graph; nothing is baked.
        self.assertIn("_dtensor.mesh_get_process_group.default", targets)
        self.assertIn("_c10d_functional.all_reduce.default", targets)
        self.assertNotIn("c10d.allreduce_.default", targets)
        self.assertEqual(_baked_pg_constants(gm), [])

        mgpg = [n for n in gm.graph.nodes if "mesh_get_process_group" in str(n.target)]
        self.assertTrue(mgpg and all(n.users for n in mgpg))

        # Serializes once the distributed node metadata is stripped (the actual
        # failure mode: a baked torchbind ProcessGroup would raise here).
        GraphPickler.dumps(
            gm,
            Options(ops_filter=None, node_metadata_key_filter=_drop_distributed_meta),
        )

    @staticmethod
    def _rs_fn(t, mesh):
        out = torch.empty_like(t)
        group = mesh.get_group()
        dist.reduce_scatter(out, [t, t + 1], op=dist.ReduceOp.MAX, group=group)
        return out + 1

    @compiler_config.patch(compile_on_one_rank=True)
    def test_legacy_reduce_scatter_serializes_under_coor(self):
        gm = make_fx(self._rs_fn, tracing_mode="fake")(torch.arange(4.0), self.mesh)
        targets = _call_targets(gm)

        self.assertIn("_dtensor.mesh_get_process_group.default", targets)
        self.assertIn("_c10d_functional.reduce_scatter_tensor.default", targets)
        self.assertNotIn("c10d.reduce_scatter_.default", targets)
        self.assertEqual(_baked_pg_constants(gm), [])

        GraphPickler.dumps(
            gm,
            Options(ops_filter=None, node_metadata_key_filter=_drop_distributed_meta),
        )

    def test_default_path_bakes_pg(self):
        # Without compile_on_one_rank the legacy in-place op is unchanged and bakes
        # the ProcessGroup as a torchbind constant (the gated-against behavior).
        gm = make_fx(self._fn, tracing_mode="fake")(torch.arange(4.0), self.mesh)
        self.assertIn("c10d.allreduce_.default", _call_targets(gm))
        self.assertTrue(_baked_pg_constants(gm))


@unittest.skipIf(not dist.is_available(), "distributed not available")
class TestCompileOnOneRankLocalShapeAndChunks(TestCase):
    """compute_local_shape_and_chunks traced under compile_on_one_rank.

    The graph reads the mesh coordinate when it runs, so every rank traces the same
    graph. Single process with a fake PG, initialized as each rank of a 2 x 2 mesh
    in turn.
    """

    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def _chunk_values(global_shape, mesh, placements, x):
        # make_fx traces a function of tensors; x is unused.
        return pytree.tree_leaves(
            compute_local_shape_and_chunks(global_shape, mesh, placements)
        )

    def test_compute_local_shape_and_chunks(self):
        # (global_shape, placements, number of mesh dims that shard)
        cases = [
            ((8, 2), [_StridedShard(0, split_factor=2), Replicate()], 1),
            ((7, 6), [_StridedShard(0, split_factor=2), Shard(0)], 2),
            ((7, 6), [Shard(1), _StridedShard(0, split_factor=3)], 2),
            ((13, 4), [Shard(0), _StridedShard(0, split_factor=2)], 2),
            ((5, 3), [Replicate(), Replicate()], 0),
        ]
        for global_shape, placements, num_shard_dims in cases:
            with self.subTest(global_shape=global_shape, placements=placements):
                graphs = set()
                for rank in range(4):
                    with self.subTest(rank=rank):
                        dist.init_process_group(
                            backend="fake", store=FakeStore(), rank=rank, world_size=4
                        )
                        try:
                            mesh = init_device_mesh("cpu", (2, 2))
                            chunks = functools.partial(
                                self._chunk_values, global_shape, mesh, placements
                            )
                            with compiler_config.patch(compile_on_one_rank=True):
                                gm = make_fx(chunks, tracing_mode="symbolic")(
                                    torch.zeros(1)
                                )
                            graphs.add(gm.code)
                            # The coordinate is read only for the mesh dims that shard.
                            self.assertEqual(
                                _call_targets(gm).count(
                                    "device_mesh._runtime_compute_coordinate_on_dim.default"
                                ),
                                num_shard_dims,
                            )
                            self.assertEqual(
                                [int(v) for v in gm(torch.zeros(1))],
                                chunks(torch.zeros(1)),
                            )
                        finally:
                            dist.destroy_process_group()
                self.assertEqual(len(graphs), 1)


@unittest.skipIf(not dist.is_available(), "distributed not available")
class TestCompileOnOneRankPrecompile(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_dtensor_package_loads_in_fresh_process(self):
        # Rank 0 saves a package and rank 1 serves it without tracing, so only an
        # import can have registered the device_mesh ops the compiled graph calls.
        # Needs fresh processes: an op this process traced stays registered.
        script = textwrap.dedent(
            """
            import sys

            import torch
            import torch.distributed as dist
            from torch._dynamo.precompile_context import PrecompileContext
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
            from torch.testing._internal.distributed.fake_pg import FakeStore

            rank = int(sys.argv[1])
            torch.compiler.config.compile_on_one_rank = True
            torch._dynamo.config.caching_precompile = True
            dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=2)
            mesh = init_device_mesh("cpu", (2,))


            def fn(x):
                d = DTensor.from_local(x, mesh, [Replicate()], run_check=False)
                return d.redistribute(mesh, [Shard(0)]).to_local()


            with torch.compiler.set_stance("default" if rank == 0 else "fail_on_recompile"):
                out = torch.compile(fn, fullgraph=True)(torch.arange(4.0))
            assert out.tolist() == [[0.0, 1.0], [2.0, 3.0]][rank], out
            if rank == 0:
                saved = PrecompileContext.save_to_dynamo_cache()
                assert saved["dynamo"] and saved["backends"], saved
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "script.py")
            with open(path, "w") as f:
                f.write(script)
            env = {
                **os.environ,
                "TORCHINDUCTOR_CACHE_DIR": os.path.join(tmp, "cache"),
                "TORCHINDUCTOR_COMPILE_THREADS": "1",
            }
            for rank, step in enumerate(("save", "load")):
                proc = subprocess.run(
                    [sys.executable, path, str(rank)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
                msg = f"rank {rank} ({step}) failed:\n{proc.stderr[-3000:]}"
                self.assertEqual(proc.returncode, 0, msg)


instantiate_device_type_tests(
    TestCompileOnOneRank, globals(), except_for=["cpu"], allow_xpu=True
)
instantiate_device_type_tests(
    TestCompileOnOneRankDeviceAsParameter, globals(), except_for=["cpu"], allow_xpu=True
)
instantiate_device_type_tests(
    TestCompileOnOneRankCudaOnly, globals(), only_for=["cuda"]
)


if __name__ == "__main__":
    run_tests()
