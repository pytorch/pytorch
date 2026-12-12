# Owner(s): ["module: inductor"]
import functools
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch._C import FileCheck
from torch._dynamo.utils import same
from torch._inductor import config, memory
from torch._inductor.choices import InductorChoices
from torch._inductor.dependencies import StarDep, WeakDep
from torch._inductor.test_case import TestCase
from torch._inductor.utils import contains_collective, run_and_get_triton_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    serialTest,
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._triton import has_triton


try:
    import triton
    from triton import language as tl

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


class TestFreeableInputBuf(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_fake_weak_dep_readers(self):
        class FakeSchedulerNode:
            def __init__(self, *reads):
                self.read_writes = SimpleNamespace(reads=reads)

        real_reader = FakeSchedulerNode(StarDep("add"))
        nodes = [
            FakeSchedulerNode(WeakDep("mul", "buf0", is_fake=True)),
            real_reader,
            FakeSchedulerNode(WeakDep("add", "buf1", is_fake=True)),
        ]
        graph = SimpleNamespace(
            name=None,
            get_dep_size_hint=lambda dep: 1 if isinstance(dep, WeakDep) else 16,
        )
        with V.set_graph_handler(graph):
            freeable = memory.get_freeable_input_buf(nodes, OrderedSet(["mul", "add"]))

        self.assertNotIn("mul", freeable)
        self.assertEqual(freeable["add"].mpi_buffer.size_free, 16)
        self.assertEqual(
            freeable["add"].mpi_buffer.succ_nodes, OrderedSet([real_reader])
        )


class TestTopologicalSortLpmf(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def _make_graph(specs, edges, graph_outputs=()):
        class FakeBuf:
            def __init__(self, name, size):
                self._name = name
                self.mpi_buffer = memory.MemoryPlanningInfoForBuffer(
                    size_alloc=size, size_free=size
                )

            def get_name(self):
                return self._name

        class FakeNode:
            def __init__(self, idx, buf):
                self._buf = buf
                self.mpi_node = memory.MemoryPlanningInfoForNode(
                    index=idx, size=buf.mpi_buffer.size_alloc
                )

            def get_outputs(self):
                return [self._buf]

        name_to_buf = {name: FakeBuf(name, sz) for name, sz in specs}
        nodes = [FakeNode(i, name_to_buf[name]) for i, (name, _) in enumerate(specs)]
        for src, dst in edges:
            u, v = nodes[src], nodes[dst]
            u.mpi_node.succ_nodes.add(v)
            v.mpi_node.pred_nodes.add(u)
            buf = u.get_outputs()[0]
            buf.mpi_buffer.succ_nodes.add(v)
            buf.mpi_buffer.succ_nodes_for_ordering.add(v)
            v.mpi_node.pred_buffers.add(buf)
        return nodes, {}, name_to_buf, OrderedSet(graph_outputs)

    def test_empty_dynamic_free_and_size_threshold(self):
        self.assertEqual(memory.topological_sort_lpmf([], {}, {}, OrderedSet()), [])

        # Shared buffer b0 (size 100) has consumers n1 (20) and n2 (50).
        # Scheduling n1 drops b0 outdegree to 1, dynamically raising ready node
        # n2's memory_to_free (delta -50) so n2 beats newly ready n3 (delta -20).
        specs = [("b0", 100), ("b1", 20), ("b2", 50), ("b3", 50), ("b4", 10)]
        edges = [(0, 1), (0, 2), (1, 3), (2, 4)]
        nodes, freeable, name_to_buf, gouts = self._make_graph(specs, edges, ("b4",))
        order = memory.topological_sort_lpmf(nodes, freeable, name_to_buf, gouts)
        self.assertEqual([n.mpi_node.index for n in order], [0, 1, 2, 4, 3])

        # When all ready nodes exceed size_threshold, LPMF selects by smallest
        # successor index (n1 -> n3 beats n0 -> n4), then resumes LPMF on small nodes.
        specs_t = [("t0", 200), ("t1", 200), ("t2", 200), ("t3", 10), ("t4", 10)]
        edges_t = [(0, 4), (1, 3)]
        nodes_t, freeable_t, bufs_t, gouts_t = self._make_graph(
            specs_t, edges_t, ("t3", "t4")
        )
        with config.patch("size_threshold_for_succ_based_strategy", 50):
            order_t = memory.topological_sort_lpmf(nodes_t, freeable_t, bufs_t, gouts_t)
        self.assertEqual([n.mpi_node.index for n in order_t], [1, 3, 0, 4, 2])


class Foo(torch.nn.Module):
    """
    The default compiled graph is
    graph():
        ...
        %op0 : [num_users=2] = call_function[...](args = (%primals_2, %primals_1), ...)
        %op1 : [num_users=2] = call_function[...](args = (%primals_2, %primals_3), ...)
        %op2 : [num_users=1] = call_function[...](args = (%op0, %primals_4), ...)
        %op3 : [num_users=1] = call_function[...](args = (%op1, %primals_5), ...)
        %op4 : [num_users=1] = call_function[...](args = (%op2,), ...)
        %op5 : [num_users=1] = call_function[...](args = (%op3,), ...)
        %op6_op7 : [num_users=1] = call_function[...](args = (%op5, %op4), ...)
    """

    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.ones(2, 10))
        self.w2 = torch.nn.Parameter(torch.ones(2, 2))
        self.w3 = torch.nn.Parameter(torch.ones(10, 1))
        self.w4 = torch.nn.Parameter(torch.ones(2, 10))

    def forward(self, x):
        t1 = torch.matmul(x, self.w1)
        t2 = torch.matmul(x, self.w2)
        t3 = torch.matmul(t1, self.w3)
        t4 = torch.matmul(t2, self.w4)
        return t3.sum() + t4.sum()


# The tests in this class uses very small tensors. The default
# score_fusion_memory threshold will cause different fusion decisions and
# generate a different wrapper. Override the threshold to make these tests
# happy.
# Isolate from batch_linear_lhs (on by default on XPU): the tests below
# assert exact fusion and buffer-reuse behavior that the default would
# otherwise change.
class TestOperatorReorderForPeakMemory(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()

        # The expected buffer order assumes the reduction over 20480 elements is
        # split. Blackwell (sm100+) raises the no-split threshold to 32768, which
        # removes the split and changes the generated buffers, so pin the
        # pre-Blackwell threshold.
        patcher = mock.patch.object(
            InductorChoices,
            "_inner_reduction_no_split_threshold",
            return_value=8192,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.orig_reorder_method = memory.reorder_for_peak_memory

    def _create_model_and_inputs(self, device):
        model = Foo().to(device)
        M = 4096 if torch.version.hip is not None else 2048
        inputs = torch.ones((M, 2), device=device)
        return model, inputs

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @mock.patch.object(config, "reorder_for_peak_memory", True)
    def test_reorder_peak_memory(self, device):
        model, inputs = self._create_model_and_inputs(device)
        outp_corr = model(inputs)
        compiled_model = torch.compile(model)
        code = run_and_get_triton_code(compiled_model, inputs)

        call_str = (
            "def call(self, args):"
            if torch._inductor.config.graph_partition
            else "def call(args):"
        )

        (
            FileCheck()
            .check(call_str)
            .check("buf1 = ")
            .check("buf0 = ")
            .check("buf2 = ")
            .check("buf4 = ")
            .check("buf3 = ")
            .check("buf5 = ")
            .check("buf7 = ")
            .run(code)
        )
        # check for correctness
        outp = compiled_model(inputs)
        self.assertTrue(same(outp, outp_corr))

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @mock.patch.object(config, "reorder_for_peak_memory", True)
    def test_reorder_peak_memory_lpmf(self, device):
        model, inputs = self._create_model_and_inputs(device)
        outp_corr = model(inputs)

        def reorder_with_only_lpmf(
            nodes,
            name_to_buf,
            name_to_fused_node,
            graph_inputs,
            graph_outputs,
            methods=None,
        ):
            return self.orig_reorder_method(
                nodes,
                name_to_buf,
                name_to_fused_node,
                graph_inputs,
                graph_outputs,
                methods=[memory.topological_sort_lpmf],
            )

        call_str = (
            "def call(self, args):"
            if torch._inductor.config.graph_partition
            else "def call(args):"
        )

        with mock.patch.object(
            memory, "reorder_for_peak_memory", reorder_with_only_lpmf
        ):
            compiled_model = torch.compile(model)

            code = run_and_get_triton_code(compiled_model, inputs)
            (
                FileCheck()
                .check(call_str)
                .check("buf1 = ")
                .check("buf0 = ")
                .check("buf2 = ")
                .check("buf4 = ")
                .check("buf3 = ")
                .check("buf5 = ")
                .check("buf7 = ")
                .run(code)
            )
            # check for correctness
            outp = compiled_model(inputs)
            self.assertTrue(same(outp, outp_corr))

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @mock.patch.object(config, "reorder_for_peak_memory", True)
    def test_reorder_peak_memory_bfs(self, device):
        model, inputs = self._create_model_and_inputs(device)
        outp_corr = model(inputs)

        def reorder_with_only_bfs(
            nodes,
            name_to_buf,
            name_to_fused_node,
            graph_inputs,
            graph_outputs,
            methods=None,
        ):
            return self.orig_reorder_method(
                nodes,
                name_to_buf,
                name_to_fused_node,
                graph_inputs,
                graph_outputs,
                methods=[memory.topological_sort_bfs],
            )

        call_str = (
            "def call(self, args):"
            if torch._inductor.config.graph_partition
            else "def call(args):"
        )

        with mock.patch.object(
            memory, "reorder_for_peak_memory", reorder_with_only_bfs
        ):
            compiled_model = torch.compile(model)

            code = run_and_get_triton_code(compiled_model, inputs)

            (
                FileCheck()
                .check(call_str)
                .check("buf0 = ")
                .check("buf1 = ")
                .check("buf2 = ")
                .check("buf3 = ")
                .check("buf4 = ")
                .check("buf5 = ")
                .check("buf7 = ")
                .run(code)
            )
            # check for correctness
            outp = compiled_model(inputs)
            self.assertTrue(same(outp, outp_corr))

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @mock.patch.object(config, "reorder_for_peak_memory", True)
    def test_reorder_peak_memory_dfs(self, device):
        model, inputs = self._create_model_and_inputs(device)
        outp_corr = model(inputs)

        def reorder_with_only_dfs(
            nodes,
            name_to_buf,
            name_to_fused_node,
            graph_inputs,
            graph_outputs,
            methods=None,
        ):
            return self.orig_reorder_method(
                nodes,
                name_to_buf,
                name_to_fused_node,
                graph_inputs,
                graph_outputs,
                methods=[memory.topological_sort_dfs],
            )

        call_str = (
            "def call(self, args):"
            if torch._inductor.config.graph_partition
            else "def call(args):"
        )

        with mock.patch.object(
            memory, "reorder_for_peak_memory", reorder_with_only_dfs
        ):
            compiled_model = torch.compile(model)

            code = run_and_get_triton_code(compiled_model, inputs)
            (
                FileCheck()
                .check(call_str)
                .check("buf0 = ")
                .check("buf2 = ")
                .check("buf4 = ")
                .check("buf1 = ")
                .check("buf3 = ")
                .check("buf5 = ")
                .check("buf7 = ")
                .run(code)
            )
            # check for correctness
            outp = compiled_model(inputs)
            self.assertTrue(same(outp, outp_corr))

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @parametrize("increase_gb", (None, 0.0))
    @mock.patch.object(config, "allow_buffer_reuse", False)
    @unittest.skipUnless(TRITON_AVAILABLE, "Triton is not available")
    @config.patch("test_configs.track_memory_lifecycle", "assert")
    def test_mutation_size_propagation(self, device, increase_gb):
        """
        This tests correct size propagation in the case of mutations.
        In this example, buf1 is a mutation of buf0; we should have:
        * buf0: has size_alloc 2048 and size_free 0;
        * buf1: has size_alloc 0 and size_free 2048.
        This is because
        - when buf1 is created, no additional memory is used; and
        - the 2048 bytes of memory can only be released when buf1 is freed.
        Similar arguments for buf2 and buf3, buf4 and buf5, etc.
        """

        # using triton custom kernel to creat small example with mutations
        @triton.jit
        def convert_to_bf16_kernel(
            input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(input_ptr + offsets, mask=mask)
            x_bf16 = x.to(tl.bfloat16)
            tl.store(output_ptr + offsets, x_bf16, mask=mask)

        def convert_to_bf16(x):
            output = torch.empty_like(x, dtype=torch.bfloat16)
            n_elements = x.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            convert_to_bf16_kernel[grid](
                x.flatten(), output.flatten(), n_elements, BLOCK_SIZE
            )
            return output.view(x.shape)

        # create a custom function to record the buffer size information
        buffer_info = {}
        og_method = memory.assign_memory_planning_info_for_scheduler_buffers

        def assign_memory_planning_info_for_scheduler_buffers_with_records(
            nodes, name_to_buf
        ):
            og_method(nodes, name_to_buf)
            for buf_name, buf in name_to_buf.items():
                buffer_info[buf_name] = (
                    buf.mpi_buffer.size_alloc,
                    buf.mpi_buffer.size_free,
                    buf.mpi_buffer.succ_nodes,
                )

        # test example and checks
        def f(a, p):
            for e in a:
                e = convert_to_bf16(e)
                p = p @ e
            return p

        a = [torch.randn(32, 32, device=device) for _ in range(4)]
        p = torch.ones(a[0].size(), dtype=torch.bfloat16, device=device)

        with (
            mock.patch.object(
                memory,
                "assign_memory_planning_info_for_scheduler_buffers",
                assign_memory_planning_info_for_scheduler_buffers_with_records,
            ),
            config.patch(fusion_memory_timeline_peak_memory_increase_gb=increase_gb),
        ):
            f_compiled = torch.compile(f)
            f_compiled(a, p)

            pre_mutation = ["buf0", "buf2", "buf4", "buf6"]
            post_mutation = ["buf1", "buf3", "buf5", "buf7"]

            for pre, post in zip(pre_mutation, post_mutation):
                self.assertEqual(buffer_info[pre][0:2], (2048, 2048))
                self.assertEqual(buffer_info[post][0:2], (0, 0))
                # succ nodes should be forwarded to pre mutation buffer
                self.assertTrue(buffer_info[post][2] <= buffer_info[pre][2])

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    def test_fusing_reductions_increase_peak_memory(self, device):
        @torch.compile
        def f(a, b, c):
            return (a @ c).sum(dim=-1) + (b @ c).sum(dim=-1)

        a = torch.randn(1024 * 32, 16, device=device)
        b = torch.randn(1024 * 32, 16, device=device)
        c = torch.randn(16, 1024 * 32, device=device)
        torch.get_device_module(device).reset_peak_memory_stats()
        f(a, b, c)
        peak_mem = torch.get_device_module(device).max_memory_allocated()

        expected_bound = a.size(0) * c.size(1) * a.dtype.itemsize * 2
        self.assertLess(peak_mem, expected_bound)

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @serialTest()
    def test_fusion_acc_large_reads(self, device):
        def f(x, y, z):
            res = torch.zeros_like(x[0])
            for _ in range(4):
                temp = torch.matmul(x, y) + z
                res = res + temp
            return res

        N = 128
        x = torch.rand(N, N, dtype=torch.float32, device=device)
        y = torch.rand(N, N, dtype=torch.float32, device=device)
        # Keep the add as pointwise so this test continues to exercise scheduler
        # fusion choices instead of addmm fusion.
        z = torch.rand(1, N, dtype=torch.float32, device=device).expand(N, N)

        from torch._inductor.choices import InductorChoices
        from torch._inductor.scheduler import BaseSchedulerNode, Scheduler

        class CustomInductorChoices(InductorChoices):
            @staticmethod
            def can_fuse(
                scheduler: Scheduler,
                node1: BaseSchedulerNode,
                node2: BaseSchedulerNode,
                shared_data_score: int,
            ) -> bool:
                can_fuse_default = InductorChoices.can_fuse(
                    scheduler, node1, node2, shared_data_score
                )
                if (not can_fuse_default) or (
                    not config.realize_acc_reads_size_threshold
                ):
                    return can_fuse_default

                all_reads = (node1.read_writes.reads | node2.read_writes.reads) - (
                    node1.read_writes.writes | node2.read_writes.writes
                )
                size_of_reads = [scheduler.dep_size_hint(dep) for dep in all_reads]
                return sum(size_of_reads) < config.realize_acc_reads_size_threshold

        torch._inductor.virtualized.V.set_choices_handler(CustomInductorChoices())

        # CASE 1: no restriction on the amount of accumulation
        with config.patch({"realize_acc_reads_size_threshold": float("inf")}):
            f_compiled = torch.compile(f)
            code = run_and_get_triton_code(f_compiled, x, y, z)
            (
                FileCheck()
                .check("triton_poi_fused_add_0.run(buf4, arg2_1, buf1, buf2, buf3")
                .run(code)
            )

        # CASE 2: for tensors with the same size as x (which is 4 * N**2 bytes)
        # at most 12 / 4 = 3 reads can be accumulated during fusion
        with config.patch({"realize_acc_reads_size_threshold": 12 * N**2}):
            f_compiled = torch.compile(f)
            code = run_and_get_triton_code(f_compiled, x, y, z)
            (
                FileCheck()
                .check("triton_poi_fused_add_0.run(buf3, arg2_1, buf1, buf2,")
                .check("triton_poi_fused_add_1.run(buf5, buf4, arg2_1,")
                .run(code)
            )

        # CASE 3: no such fusion allowed
        with config.patch({"realize_acc_reads_size_threshold": N**2}):
            f_compiled = torch.compile(f)
            code = run_and_get_triton_code(f_compiled, x, y, z)
            (
                FileCheck()
                .check("triton_poi_fused_add_0.run(buf2, arg2_1, buf1,")
                .check("triton_poi_fused_add_1.run(buf4, buf3, arg2_1")
                .check("triton_poi_fused_add_1.run(buf6, buf5, arg2_1,")
                .run(code)
            )

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @unittest.skipUnless(TRITON_AVAILABLE, "Triton is not available")
    def test_multiple_mutations_of_buf(self, device):
        @torch.compile()
        def foo(inp, inp2):
            inp = inp @ inp
            inp = inp.view(2, -1, 256)
            x = inp[0]
            y = inp[1]
            x, y = torch._foreach_add([x, y], 1.0)
            out = x.sum()
            out2 = y.sum(dim=-1)

            return out, out2, inp2 @ inp2

        inp = torch.rand([256, 256], device=device)
        inp2 = torch.rand([256, 256], device=device)

        def replace_foreach(gm):
            nodes = gm.find_nodes(
                op="call_function", target=torch.ops.aten._foreach_add.Scalar
            )
            if len(nodes) != 1:
                raise AssertionError
            node = nodes[0]
            nodes[0].target = torch.ops.aten._foreach_add_.Scalar
            for inp, out in zip(node.args[0], list(node.users.keys())):
                out.replace_all_uses_with(inp)
                gm.erase_node(out)

        with torch._inductor.config.patch(
            {
                "post_grad_custom_post_pass": replace_foreach,
                "test_configs.track_memory_lifecycle": "assert",
                "allow_buffer_reuse": False,
                # make sure the mm is at the end so
                # the earlier deallocation is not at the last step,
                # which doesn't distinguish between returned tensors
                # and which tensors are deallocated immediately prior
                "reorder_for_peak_memory": False,
            }
        ):
            code = run_and_get_triton_code(foo, inp, inp2)
            FileCheck().check("allocated=['buf0']").run(code)

    @config.patch("post_grad_fusion_options", {})
    @config.patch("score_fusion_memory_threshold", 1)
    @unittest.skipUnless(TRITON_AVAILABLE, "Triton is not available")
    def test_torch_cond_ordering_consistency(self, device):
        small_sz, large_sz = 256, 1024

        class MultiCondModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("large_buffer", torch.zeros(large_sz))
                self.register_buffer("small_buffer1", torch.zeros(small_sz))
                self.register_buffer("small_buffer2", torch.zeros(small_sz))
                self.register_buffer("counter", torch.tensor(0, dtype=torch.long))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                condition = self.counter % 2 == 0

                def true_fn_large(buf):
                    return buf.clone() * 2.0

                def false_fn_large(buf):
                    return buf.clone()

                def true_fn_small(buf):
                    return buf.clone() * 2.0

                def false_fn_small(buf):
                    return buf.clone()

                result_large = torch.cond(
                    condition,
                    lambda: true_fn_large(self.large_buffer),
                    lambda: false_fn_large(self.large_buffer),
                )
                result_small1 = torch.cond(
                    condition,
                    lambda: true_fn_small(self.small_buffer1),
                    lambda: false_fn_small(self.small_buffer1),
                )
                result_small2 = torch.cond(
                    condition,
                    lambda: true_fn_small(self.small_buffer2),
                    lambda: false_fn_small(self.small_buffer2),
                )
                return (
                    x + result_large.sum() + result_small1.sum() + result_small2.sum()
                )

        def extract_cond_order(code: str) -> list[tuple[str, int]]:
            """
            Extract the order of torch.cond operations from generated code.
            Returns list of (cond_name, buffer_size) tuples in execution order.
            """
            import re

            cond_order = []
            # Look for patterns like "cond" or "cond_1" in the generated code
            # along with their buffer sizes
            lines = code.split("\n")
            for i, line in enumerate(lines):
                # Match true_graph buffer allocations which indicate cond execution
                match = re.search(r"true_graph_(\d+)_buf0\s*=.*\((\d+),", line)
                if match:
                    cond_idx = int(match.group(1))
                    buf_size = int(match.group(2))
                    cond_order.append((f"cond_{cond_idx}", buf_size))
            return cond_order

        model = MultiCondModel().to(device)
        x = torch.randn(10, device=device)

        # Compile with base settings (no reordering)
        torch._dynamo.reset()
        with config.patch({"reorder_for_peak_memory": False}):
            compiled_base = torch.compile(model)
            code_base = run_and_get_triton_code(compiled_base, x)

        base_order = extract_cond_order(code_base)

        # Compile with reorder_for_peak_memory=True
        torch._dynamo.reset()
        with config.patch({"reorder_for_peak_memory": True}):
            compiled_peak_mem = torch.compile(model)
            code_peak_mem = run_and_get_triton_code(compiled_peak_mem, x)

        peak_mem_order = extract_cond_order(code_peak_mem)

        if base_order and peak_mem_order:
            self.assertEqual(
                base_order,
                peak_mem_order,
                msg=(
                    lambda msg: f"{msg}\ntorch.cond operations were reordered by reorder_for_peak_memory!\n"
                    f"Base order: {base_order}\n"
                    f"Peak memory order: {peak_mem_order}\n"
                    f"This can cause NCCL hangs when torch.cond contains collective operations "
                    f"because different ranks may execute collectives in different orders."
                ),
            )


def _hoist(nodes, target):
    # move target and its ancestors to the front, keeping their relative order
    need = [n for n in nodes if n is target or n.get_name() in target.ancestors]
    return need + [n for n in nodes if n not in need]


def _producers(nodes, kind):
    # latest non-collective ancestor of each collective
    return [
        max(
            (m for m in nodes if m.get_name() in c.ancestors and kind(m) == "-"),
            key=nodes.index,
        )
        for c in nodes
        if kind(c) == "C"
    ]


def compute_only(nodes, kind):
    target = next(p for p in _producers(nodes, kind) if nodes.index(p) != 0)
    return _hoist(nodes, target)


def second_collective_first(nodes, kind):
    # collectives are chained by dependencies, so no topological order swaps them; swap positions directly
    # (not a valid order, but the guard must reject it before it is used)
    i, j = (k for k, n in enumerate(nodes) if kind(n) == "C")
    order = list(nodes)
    order[i], order[j] = order[j], order[i]
    return order


def first_wait_last(nodes, kind):
    # only the first wait moves, to just before the final add
    first = next(n for n in nodes if kind(n) == "W")
    rest = [n for n in nodes if n is not first]
    return rest[:-1] + [first, rest[-1]]


@unittest.skipUnless(has_triton(), "Triton not available")
class TestPeakMemoryPreserveCollectiveOrder(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        import torch.distributed as dist
        from torch.testing._internal.distributed.fake_pg import FakeStore

        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
        self.addCleanup(dist.destroy_process_group)
        self.group = dist.group.WORLD.group_name

    def compile_with(self, device, *candidates):
        """Compile mm -> all_reduce -> wait twice offering the candidate orders, each estimated below the
        input order so it is chosen unless rejected. Returns input order, chosen order, candidate orders, log."""
        from torch._inductor.utils import contains_wait

        group, seen = self.group, {}
        orig_reorder = memory.reorder_for_peak_memory
        orig_estimate = memory.estimate_peak_memory

        def fn(x, y):
            c10d = torch.ops._c10d_functional
            r1 = c10d.wait_tensor(c10d.all_reduce(x @ x, "sum", group))
            r2 = c10d.wait_tensor(c10d.all_reduce(y @ y, "sum", group))
            return r1 + r2

        def kind(n):
            return "C" if contains_collective(n) else "W" if contains_wait(n) else "-"

        def favor_candidates(order, *args):
            peak, timeline = orig_estimate(order, *args)
            if list(order) == seen["input"]:
                seen["baseline_peak"] = peak
                return peak, timeline
            return seen["baseline_peak"] - 1, timeline

        def reorder(nodes, *args, methods=None):
            seen["input"] = list(nodes)
            seen["kinds"] = "".join(map(kind, nodes)).replace("-", "")
            seen["candidates"] = [c(nodes, kind) for c in candidates]
            named = [
                functools.update_wrapper(functools.partial(c, kind=kind), c)
                for c in candidates
            ]
            seen["chosen"] = orig_reorder(nodes, *args, methods=named)
            return seen["chosen"]

        x, y = (torch.randn(64, 64, device=device) for _ in range(2))
        with (
            mock.patch.object(memory, "reorder_for_peak_memory", reorder),
            mock.patch.object(memory, "estimate_peak_memory", favor_candidates),
            self.assertLogs("torch._inductor.memory", level="INFO") as logs,
        ):
            torch._dynamo.reset()
            torch.compile(fn)(x, y)
        self.assertEqual(sorted(seen["kinds"]), ["C", "C", "W", "W"])
        return seen["input"], seen["chosen"], seen["candidates"], "\n".join(logs.output)

    @config.patch(
        reorder_for_peak_memory=True,
        reorder_for_peak_memory_preserve_collective_order=True,
    )
    def test_collective_swap_rejected(self, device):
        before, chosen, (candidate,), log = self.compile_with(
            device, second_collective_first
        )
        first, second = (n for n in before if contains_collective(n))
        self.assertIn(first.get_name(), second.ancestors)
        self.assertNotEqual(memory.comm_order(candidate), memory.comm_order(before))
        self.assertIn("second_collective_first rejected: changes collective order", log)
        self.assertEqual(chosen, before)

    @config.patch(
        reorder_for_peak_memory=True,
        reorder_for_peak_memory_preserve_collective_order=True,
    )
    def test_wait_only_move_rejected(self, device):
        before, chosen, _, log = self.compile_with(device, first_wait_last)
        self.assertIn("first_wait_last rejected: changes collective order", log)
        self.assertEqual(chosen, before)

    @config.patch(
        reorder_for_peak_memory=True,
        reorder_for_peak_memory_preserve_collective_order=True,
    )
    def test_all_rejected_keeps_input_order(self, device):
        before, chosen, _, log = self.compile_with(
            device, second_collective_first, first_wait_last
        )
        self.assertEqual(log.count("rejected: changes collective order"), 2)
        self.assertEqual(chosen, before)

    @config.patch(
        reorder_for_peak_memory=True,
        reorder_for_peak_memory_preserve_collective_order=True,
    )
    def test_compute_reorder_chosen(self, device):
        before, chosen, (candidate,), log = self.compile_with(device, compute_only)
        self.assertNotIn("rejected", log)
        self.assertNotEqual(candidate, before)
        self.assertEqual(chosen, candidate)
        self.assertEqual(memory.comm_order(chosen), memory.comm_order(before))

    @config.patch(
        reorder_for_peak_memory=True,
        reorder_for_peak_memory_preserve_collective_order=False,
    )
    def test_disabled_allows_collective_reorder(self, device):
        before, chosen, (candidate,), log = self.compile_with(device, first_wait_last)
        self.assertNotIn("rejected", log)
        self.assertEqual(chosen, candidate)
        self.assertNotEqual(memory.comm_order(chosen), memory.comm_order(before))


instantiate_device_type_tests(
    TestOperatorReorderForPeakMemory, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestPeakMemoryPreserveCollectiveOrder, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if has_triton():
        run_tests()
