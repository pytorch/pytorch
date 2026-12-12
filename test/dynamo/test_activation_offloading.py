# Owner(s): ["oncall: pt2"]

import unittest
from functools import partial

import pytest

import torch
import torch._functorch.config
from functorch.compile import (
    aot_function,
    default_decompositions,
    default_partition,
    min_cut_rematerialization_partition,
)
from torch._dynamo.graph_bytecode_inputs import reset_user_object_tracking
from torch._dynamo.test_case import run_tests, TestCase
from torch._inductor.utils import run_fw_bw_and_get_code
from torch.testing import FileCheck
from torch.testing._internal.common_utils import serialTest
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


networkx = pytest.importorskip("networkx")


def extract_graph(fx_g, _, graph_cell):
    graph_cell[0] = fx_g
    return fx_g


def get_fw_bw_graph(
    f, inps, partitioner=min_cut_rematerialization_partition, dynamic=False
):
    fw_graph_cell = [None]
    bw_graph_cell = [None]
    aot_function(
        f,
        fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
        bw_compiler=partial(extract_graph, graph_cell=bw_graph_cell),
        partition_fn=partitioner,
        decompositions=default_decompositions,
        dynamic=dynamic,
    )(*inps).sum().backward()
    return (fw_graph_cell[0], bw_graph_cell[0])


@unittest.skipIf(not HAS_GPU, "requires GPU")
class ActivationOffloadingTests(TestCase):
    """Tests activation offloading functionality"""

    def setUp(self):
        super().setUp()

        def fn(x):
            return (x[0] + x[1]).sin() + (x[2] + x[3]).sin() + (x[4] + x[5]).sin()

        def mark_one_cos_for_offloading(gm, joint_inputs):
            for node in gm.graph.nodes:
                if node.name == "cos_1":
                    node.meta["should_offload"] = True
            return gm

        dim = 10
        self.x = [
            torch.randn(dim, dim, requires_grad=True, device=GPU_TYPE) for _ in range(6)
        ]
        self.fn = fn
        self.joint_custom_pass = mark_one_cos_for_offloading

    """
    The first set of tests are for the case of adding offload nodes to the fwd and bwd graphs.
    """

    def test_partitioner_offload(self):
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            fw_graph, bw_graph = get_fw_bw_graph(self.fn, [self.x])

        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6):
    add = torch.ops.aten.add.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
    sin = torch.ops.aten.sin.default(add)
    add_1 = torch.ops.aten.add.Tensor(primals_3, primals_4);  primals_3 = primals_4 = None
    sin_1 = torch.ops.aten.sin.default(add_1)
    add_2 = torch.ops.aten.add.Tensor(sin, sin_1);  sin = sin_1 = None
    add_3 = torch.ops.aten.add.Tensor(primals_5, primals_6);  primals_5 = primals_6 = None
    sin_2 = torch.ops.aten.sin.default(add_3)
    add_4 = torch.ops.aten.add.Tensor(add_2, sin_2);  add_2 = sin_2 = None
    cos = torch.ops.aten.cos.default(add_3);  add_3 = None
    cos_1 = torch.ops.aten.cos.default(add_1);  add_1 = None
    cpu_offload_cos_1 = torch.ops.prims.device_put.default(cos_1, device(type='cpu'), non_blocking = True);  cos_1 = None
    cos_2 = torch.ops.aten.cos.default(add);  add = None
    return (add_4, cos, cpu_offload_cos_1, cos_2)""",
        )

        self.assertExpectedInline(
            bw_graph.code.strip(),
            """\
def forward(self, cos, cpu_offload_cos_1, cos_2, tangents_1):
    mul = torch.ops.aten.mul.Tensor(tangents_1, cos);  cos = None
    gpu_reload_cos_1 = torch.ops.prims.device_put.default(cpu_offload_cos_1, device(type='GPU_TYPE', index=0), non_blocking = True);  cpu_offload_cos_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, gpu_reload_cos_1);  gpu_reload_cos_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(tangents_1, cos_2);  tangents_1 = cos_2 = None
    return (mul_2, mul_2, mul_1, mul_1, mul, mul)""".replace("GPU_TYPE", GPU_TYPE),
        )

    def test_inductor_offload(self):
        torch._dynamo.reset()

        def run_compiled():
            return torch.compile(self.fn)(self.x)  # noqa: UNSPECIFIED_BACKEND

        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            _, (fw_code, bw_code) = run_fw_bw_and_get_code(run_compiled)

        (
            FileCheck()
            .check("buf3 = empty_strided_cpu_pinned(")
            .check("buf3.copy_(buf2, True)")
            .run(fw_code)
        )

        (
            FileCheck()
            .check("buf1 = empty_strided_GPU_TYPE(".replace("GPU_TYPE", GPU_TYPE))
            .check("buf1.copy_(cpu_offload_cos_1, True)")
            .check("del cpu_offload_cos_1")
            .run(bw_code)
        )

    def test_partitioner_offload_ao_ops(self):
        """Test that async offload uses ao.offload + ao.wait_tensor with keepalive."""
        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            fw_graph, bw_graph = get_fw_bw_graph(self.fn, [self.x])

        fw_code = fw_graph.code
        # Forward: ao.offload produces async CPU tensor, ao.wait_tensor synchronizes
        (
            FileCheck()
            .check("ao.offload.default")
            .check("ao.wait_tensor.default")
            .run(fw_code)
        )
        # No old stream ops should be present
        self.assertNotIn("streams.fork", fw_code)
        self.assertNotIn("streams.join", fw_code)
        self.assertNotIn("streams.record_stream", fw_code)

        # Verify keepalive: ao.wait_tensor for offload should reference the GPU tensor
        # (cos_1) as its 2nd arg to extend its lifetime
        for node in fw_graph.graph.nodes:
            if (
                node.op == "call_function"
                and node.target == torch.ops.ao.wait_tensor.default
                and isinstance(node.args[0], torch.fx.Node)
                and node.args[0].target == torch.ops.ao.offload.default
            ):
                self.assertEqual(len(node.args), 2)
                offload_node = node.args[0]
                keepalive_node = node.args[1]
                # keepalive should be the same GPU tensor that was offloaded
                self.assertIs(keepalive_node, offload_node.args[0])

        bw_code = bw_graph.code
        # Backward: ao.reload produces async GPU tensor, ao.wait_tensor synchronizes
        (
            FileCheck()
            .check("ao.reload.default")
            .check("ao.wait_tensor.default")
            .run(bw_code)
        )
        self.assertNotIn("streams.fork", bw_code)
        self.assertNotIn("streams.join", bw_code)

        # Verify keepalive: ao.wait_tensor for reload should reference the CPU
        # placeholder as its 2nd arg so its storage is freed after the H2D copy
        for node in bw_graph.graph.nodes:
            if (
                node.op == "call_function"
                and node.target == torch.ops.ao.wait_tensor.default
                and isinstance(node.args[0], torch.fx.Node)
                and node.args[0].target == torch.ops.ao.reload.default
            ):
                self.assertEqual(len(node.args), 2)
                reload_node = node.args[0]
                keepalive_node = node.args[1]
                # keepalive should be the CPU placeholder that was reloaded
                self.assertIs(keepalive_node, reload_node.args[0])

    def test_partitioner_offload_sep_stream_accuracy(self):
        # Run without compilation to get reference gradients
        x_ref = [x.detach().clone().requires_grad_(True) for x in self.x]
        out_ref = self.fn(x_ref)
        out_ref.sum().backward()
        grads_ref = [inp.grad for inp in x_ref]

        # Run with aot_eager compilation and offloading enabled
        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            x_compile = [x.detach().clone().requires_grad_(True) for x in self.x]
            compiled_fn = torch.compile(self.fn, backend="aot_eager")
            out_compiled = compiled_fn(x_compile)
            out_compiled.sum().backward()
            grads_compiled = [inp.grad for inp in x_compile]

        # Verify gradients match between reference and compiled versions
        for grad_ref, grad_compiled in zip(grads_ref, grads_compiled):
            torch.testing.assert_close(
                grad_compiled,
                grad_ref,
                rtol=1e-5,
                atol=1e-5,
            )

    def test_partitioner_offload_ao_ops_sink_wait(self):
        """Test that sink_wait moves ao.wait_tensor for offload to end of forward graph."""
        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            activation_offload_sink_wait=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            fw_graph, _ = get_fw_bw_graph(self.fn, [self.x])

        # The ao.wait_tensor for offload should be sunk to just before the output node
        nodes = list(fw_graph.graph.nodes)
        output_node = next(n for n in nodes if n.op == "output")
        output_idx = nodes.index(output_node)

        for node in nodes:
            if (
                node.op == "call_function"
                and node.target == torch.ops.ao.wait_tensor.default
                and isinstance(node.args[0], torch.fx.Node)
                and node.args[0].target == torch.ops.ao.offload.default
            ):
                wait_idx = nodes.index(node)
                # ao.wait_tensor should be immediately before output
                self.assertEqual(wait_idx, output_idx - 1)

    def test_partitioner_offload_ao_ops_prefetch(self):
        """Test that prefetch moves ao.reload earlier in backward graph."""
        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            activation_reload_prefetch=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            _, bw_graph = get_fw_bw_graph(self.fn, [self.x])

        nodes = list(bw_graph.graph.nodes)
        reload_nodes = [
            n
            for n in nodes
            if n.op == "call_function" and n.target == torch.ops.ao.reload.default
        ]
        wait_nodes = [
            n
            for n in nodes
            if n.op == "call_function"
            and n.target == torch.ops.ao.wait_tensor.default
            and isinstance(n.args[0], torch.fx.Node)
            and n.args[0].target == torch.ops.ao.reload.default
        ]
        # Reload should appear before its corresponding wait (prefetched earlier)
        for reload_node in reload_nodes:
            wait_node = next(w for w in wait_nodes if w.args[0] is reload_node)
            self.assertLess(nodes.index(reload_node), nodes.index(wait_node))

    @serialTest()
    def test_partitioner_offload_sep_stream_reorder_accuracy(self):
        # need larger dimension so that memcpy takes longer, and the code is at the risk of
        # premature memory deallocation
        dim = 1024 * 8
        x_larger = [
            torch.randn(dim, dim, requires_grad=True, device=GPU_TYPE) for _ in range(6)
        ]
        # Run without compilation to get reference gradients
        x_ref = [x.detach().clone().requires_grad_(True) for x in x_larger]
        out_ref = self.fn(x_ref)
        out_ref.sum().backward()
        grads_ref = [inp.grad for inp in x_ref]

        # Run with aot_eager compilation and offloading enabled
        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            activation_offload_sink_wait=True,
            activation_reload_prefetch=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            x_compile = [x.detach().clone().requires_grad_(True) for x in x_larger]
            compiled_fn = torch.compile(self.fn, backend="aot_eager")
            out_compiled = compiled_fn(x_compile)
            out_compiled.sum().backward()
            grads_compiled = [inp.grad for inp in x_compile]

        # Verify gradients match between reference and compiled versions
        for grad_ref, grad_compiled in zip(grads_ref, grads_compiled):
            torch.testing.assert_close(
                grad_compiled,
                grad_ref,
                rtol=1e-5,
                atol=1e-5,
            )

    # With a warm cache, a hit skips the partitioner, which is what imports
    # offload_ops, and the cached code fails with "'ao' object has no
    # attribute 'offload'" (a known issue, not covered here).
    @torch._inductor.config.patch(force_disable_caches=True)
    def test_inductor_offload_ao_ops_source_buffer_reuse_accuracy(self):
        """Inductor can reuse the offload source buffer after its wait."""

        def fn(x, y):
            s = (x + y).sin()
            # Each mm output has the size of the offloaded cos, so Inductor can
            # give it the source buffer once the offload wait is its last use.
            return ((s @ s) * 0.5).relu() @ s

        marked = []

        def mark_cos_for_offloading(gm, joint_inputs):
            for node in gm.graph.nodes:
                if node.target == torch.ops.aten.cos.default:
                    node.meta["should_offload"] = True
                    marked.append(node.name)
            return gm

        inputs = [torch.randn(256, 256, device=GPU_TYPE) for _ in range(2)]
        x_ref = [x.clone().requires_grad_(True) for x in inputs]
        out_ref = fn(*x_ref)
        out_ref.sum().backward()

        for sink_wait in (False, True):
            with self.subTest(sink_wait=sink_wait):
                marked.clear()
                reset_user_object_tracking()
                torch._dynamo.reset()
                x_compile = [x.clone().requires_grad_(True) for x in inputs]
                with torch._functorch.config.patch(
                    enable_activation_offloading=True,
                    activation_offload_separate_stream=True,
                    activation_offload_sink_wait=sink_wait,
                    joint_custom_pass=mark_cos_for_offloading,
                ):
                    out = torch.compile(fn)(*x_compile)  # noqa: UNSPECIFIED_BACKEND
                    out.sum().backward()

                self.assertTrue(marked)
                torch.testing.assert_close(out, out_ref, rtol=1e-4, atol=1e-4)
                for grad, grad_ref in zip(
                    [x.grad for x in x_compile], [x.grad for x in x_ref]
                ):
                    torch.testing.assert_close(grad, grad_ref, rtol=1e-4, atol=1e-4)

    @torch._inductor.config.patch(force_disable_caches=True)
    def test_partitioner_offload_ao_ops_retain_graph_accuracy(self):
        """A retained graph reloads the same CPU copy in every backward."""
        from torch._functorch._activation_offloading.offload_ops import (
            _pinned_pool,
            pinned_memory_pool,
        )

        x_ref = [x.detach().clone().requires_grad_(True) for x in self.x]
        self.fn(x_ref).sum().backward()
        grads_ref = [inp.grad for inp in x_ref]

        for backend in ("aot_eager", "inductor"):
            for use_pool in (False, True):
                with self.subTest(backend=backend, use_pool=use_pool):
                    reset_user_object_tracking()
                    torch._dynamo.reset()
                    x_compile = [
                        x.detach().clone().requires_grad_(True) for x in self.x
                    ]
                    with (
                        torch._functorch.config.patch(
                            enable_activation_offloading=True,
                            activation_offload_separate_stream=True,
                            joint_custom_pass=self.joint_custom_pass,
                        ),
                        pinned_memory_pool(enabled=use_pool),
                    ):
                        out = torch.compile(self.fn, backend=backend)(x_compile)
                        for retain_graph in (True, False):
                            for x in x_compile:
                                x.grad = None
                            out.sum().backward(retain_graph=retain_graph)
                            if retain_graph:
                                # The CPU copy is still saved for the next backward.
                                self.assertEqual(len(_pinned_pool), 0)
                            elif use_pool:
                                # A normal backward releases it to the pool.
                                self.assertEqual(len(_pinned_pool), 1)
                            for grad, grad_ref in zip(
                                [x.grad for x in x_compile], grads_ref
                            ):
                                torch.testing.assert_close(grad, grad_ref)

    def test_wait_tensor_error_no_pending_transfer(self):
        """Test _pop_wait raises RuntimeError for unregistered tensor."""
        from torch._functorch._activation_offloading.offload_ops import (
            _clear_wait_registry,
            _pop_wait,
        )

        _clear_wait_registry()
        x = torch.randn(4, device=GPU_TYPE)
        with self.assertRaisesRegex(RuntimeError, "no pending transfer"):
            _pop_wait(x)

    def test_offload_reload_fake_tensor(self):
        """Test fake tensor implementations for offload, reload, and wait_tensor."""
        import torch._functorch._activation_offloading.offload_ops
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            x_gpu = torch.randn(4, 8, device=GPU_TYPE)

            # offload fake: GPU -> CPU with same shape/dtype
            cpu_result = torch.ops.ao.offload.default(x_gpu)
            self.assertEqual(cpu_result.shape, (4, 8))
            self.assertEqual(cpu_result.device.type, "cpu")
            self.assertEqual(cpu_result.dtype, x_gpu.dtype)

            # reload fake: CPU -> GPU with original strides
            x_cpu = torch.randn(4, 8)
            gpu_result = torch.ops.ao.reload.default(
                x_cpu, torch.device(GPU_TYPE), [4, 8], [8, 1]
            )
            self.assertEqual(gpu_result.shape, (4, 8))
            self.assertEqual(gpu_result.stride(), (8, 1))
            self.assertEqual(gpu_result.device.type, GPU_TYPE)
            self.assertEqual(gpu_result.dtype, x_cpu.dtype)

            # reload fake: CPU -> GPU with non-contiguous strides (e.g. transpose)
            gpu_result_t = torch.ops.ao.reload.default(
                x_cpu, torch.device(GPU_TYPE), [8, 4], [1, 8]
            )
            self.assertEqual(gpu_result_t.shape, (8, 4))
            self.assertEqual(gpu_result_t.stride(), (1, 8))
            self.assertEqual(gpu_result_t.device.type, GPU_TYPE)

            # wait_tensor fake: returns same tensor (aliasing)
            wait_result = torch.ops.ao.wait_tensor.default(x_gpu)
            self.assertEqual(wait_result.shape, x_gpu.shape)
            self.assertEqual(wait_result.device, x_gpu.device)

    def test_multiple_tensors_offload_ao_ops(self):
        """Test offloading all saved tensors simultaneously with ao ops."""

        def mark_all_cos_for_offloading(gm, joint_inputs):
            for node in gm.graph.nodes:
                if node.name.startswith("cos"):
                    node.meta["should_offload"] = True
            return gm

        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=mark_all_cos_for_offloading,
        ):
            fw_graph, bw_graph = get_fw_bw_graph(self.fn, [self.x])

        fw_code = fw_graph.code
        self.assertEqual(fw_code.count("ao.offload.default"), 3)
        self.assertEqual(fw_code.count("ao.wait_tensor.default"), 3)

        bw_code = bw_graph.code
        self.assertEqual(bw_code.count("ao.reload.default"), 3)
        self.assertEqual(bw_code.count("ao.wait_tensor.default"), 3)

    def test_multiple_tensors_offload_ao_ops_accuracy(self):
        """Test accuracy when offloading all saved tensors with ao ops."""

        def mark_all_cos_for_offloading(gm, joint_inputs):
            for node in gm.graph.nodes:
                if node.name.startswith("cos"):
                    node.meta["should_offload"] = True
            return gm

        x_ref = [x.detach().clone().requires_grad_(True) for x in self.x]
        out_ref = self.fn(x_ref)
        out_ref.sum().backward()
        grads_ref = [inp.grad for inp in x_ref]

        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=mark_all_cos_for_offloading,
        ):
            fw_graph, bw_graph = get_fw_bw_graph(self.fn, [self.x])

        # Verify ao ops are used (not old stream ops)
        self.assertIn("ao.offload.default", fw_graph.code)
        self.assertIn("ao.reload.default", bw_graph.code)

        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=mark_all_cos_for_offloading,
        ):
            x_compile = [x.detach().clone().requires_grad_(True) for x in self.x]
            compiled_fn = torch.compile(self.fn, backend="aot_eager")
            out_compiled = compiled_fn(x_compile)
            out_compiled.sum().backward()
            grads_compiled = [inp.grad for inp in x_compile]

        for grad_ref, grad_compiled in zip(grads_ref, grads_compiled):
            torch.testing.assert_close(grad_compiled, grad_ref, rtol=1e-5, atol=1e-5)

    def test_inductor_offload_ao_ops(self):
        """Test inductor code generation with ao ops."""
        reset_user_object_tracking()
        torch._dynamo.reset()

        def run_compiled():
            return torch.compile(self.fn)(self.x)  # noqa: UNSPECIFIED_BACKEND

        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            _, (fw_code, bw_code) = run_fw_bw_and_get_code(run_compiled)

        (FileCheck().check("ao.offload").check("ao.wait_tensor").run(fw_code))
        (FileCheck().check("ao.reload").check("ao.wait_tensor").run(bw_code))

    def test_estimate_transfer_time_config(self):
        """Test bandwidth config controls transfer time estimation."""
        from torch._functorch._activation_offloading.activation_offloading import (
            _estimate_transfer_time_in_ms,
        )

        size_bytes = 1024**3  # 1 GB
        # 1 GB at 50 GB/s = 20 ms
        with torch._functorch.config.patch(activation_offload_cpu_gpu_bw=50.0):
            self.assertAlmostEqual(_estimate_transfer_time_in_ms(size_bytes), 20.0)
        # 1 GB at 25 GB/s = 40 ms
        with torch._functorch.config.patch(activation_offload_cpu_gpu_bw=25.0):
            self.assertAlmostEqual(_estimate_transfer_time_in_ms(size_bytes), 40.0)

    def test_pinned_pool_reuse(self):
        """Pool returns cached buffers on second call with same size."""
        from torch._functorch._activation_offloading.offload_ops import (
            _maybe_pool_alloc,
            _pinned_pool,
            _pool_free,
            pinned_memory_pool,
        )

        with pinned_memory_pool():
            buf = _maybe_pool_alloc(1024, torch.float32)
            self.assertTrue(buf.is_pinned())
            self.assertEqual(buf.nelement(), 1024)

            _pool_free(buf)
            self.assertEqual(len(_pinned_pool[(1024, torch.float32)]), 1)

            buf2 = _maybe_pool_alloc(1024, torch.float32)
            self.assertIs(buf2, buf)  # same object reused
            self.assertEqual(len(_pinned_pool.get((1024, torch.float32), [])), 0)

    def test_pinned_pool_dtype_separation(self):
        """Same nbytes but different dtypes must not share buffers."""
        from torch._functorch._activation_offloading.offload_ops import (
            _maybe_pool_alloc,
            _pool_free,
            pinned_memory_pool,
        )

        with pinned_memory_pool():
            # 16 bytes: 4 float32 or 8 float16
            f32 = _maybe_pool_alloc(16, torch.float32)
            self.assertEqual(f32.dtype, torch.float32)
            _pool_free(f32)

            f16 = _maybe_pool_alloc(16, torch.float16)
            # Must NOT return the float32 buffer
            self.assertEqual(f16.dtype, torch.float16)
            self.assertIsNot(f16, f32)

    def test_pinned_pool_different_sizes(self):
        """Pool buckets by size — different sizes don't share buffers."""
        from torch._functorch._activation_offloading.offload_ops import (
            _maybe_pool_alloc,
            _pool_free,
            pinned_memory_pool,
        )

        with pinned_memory_pool():
            small = _maybe_pool_alloc(256, torch.float32)
            large = _maybe_pool_alloc(1024, torch.float32)

            _pool_free(small)
            _pool_free(large)

            got = _maybe_pool_alloc(1024, torch.float32)
            self.assertIs(got, large)

            got2 = _maybe_pool_alloc(256, torch.float32)
            self.assertIs(got2, small)

    def test_pinned_pool_disabled_outside_context(self):
        """Without pinned_memory_pool(), alloc doesn't pool and free releases storage."""
        from torch._functorch._activation_offloading.offload_ops import (
            _maybe_pool_alloc,
            _pinned_pool,
            _pool_clear,
            _pool_free,
        )

        _pool_clear()
        buf = _maybe_pool_alloc(512, torch.float32)
        self.assertEqual(buf.untyped_storage().size(), 512 * 4)

        _pool_free(buf)
        # Pool should be empty — buffer not cached
        self.assertEqual(len(_pinned_pool), 0)
        # Storage should be freed (resize_(0))
        self.assertEqual(buf.untyped_storage().size(), 0)

        buf2 = _maybe_pool_alloc(512, torch.float32)
        self.assertIsNot(buf2, buf)  # fresh allocation
        _pool_clear()

    def test_pinned_pool_context_manager(self):
        """pinned_memory_pool() enables pooling and clears on exit."""
        from torch._functorch._activation_offloading.offload_ops import (
            _maybe_pool_alloc,
            _pinned_pool,
            _pool_free,
            pinned_memory_pool,
        )

        with pinned_memory_pool():
            buf = _maybe_pool_alloc(1024, torch.float32)
            _pool_free(buf)
            self.assertEqual(len(_pinned_pool[(1024, torch.float32)]), 1)

        # Pool cleared on exit
        self.assertEqual(len(_pinned_pool), 0)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_pinned_pool_offload_roundtrip(self):
        """Offload/reload roundtrip reuses pooled buffers on second step."""
        from torch._functorch._activation_offloading.offload_ops import (
            _pinned_pool,
            pinned_memory_pool,
        )

        with pinned_memory_pool():
            x = torch.randn(64, 64, device=GPU_TYPE)
            x_ref = x.clone().cpu()

            # Step 1: cold — allocates new pinned buffer
            cpu = torch.ops.ao.offload.default(x)
            cpu = torch.ops.ao.wait_tensor.default(cpu, x)
            # The graph, not the offload wait, frees the GPU source.
            self.assertEqual(x.untyped_storage().nbytes(), x.nbytes)
            gpu = torch.ops.ao.reload.default(
                cpu, torch.device(GPU_TYPE), [64, 64], [64, 1]
            )
            gpu = torch.ops.ao.wait_tensor.default(gpu, cpu)
            torch.testing.assert_close(gpu.cpu(), x_ref)

            # Buffer returned to pool
            pool_count = sum(len(v) for v in _pinned_pool.values())
            self.assertEqual(pool_count, 1, "Buffer should be back in pool")

            # Step 2: warm — reuses pooled buffer
            x2 = torch.randn(64, 64, device=GPU_TYPE)
            cpu2 = torch.ops.ao.offload.default(x2)
            pool_count_during = sum(len(v) for v in _pinned_pool.values())
            self.assertEqual(pool_count_during, 0, "Buffer taken from pool")

            cpu2 = torch.ops.ao.wait_tensor.default(cpu2, x2)
            gpu2 = torch.ops.ao.reload.default(
                cpu2, torch.device(GPU_TYPE), [64, 64], [64, 1]
            )
            gpu2 = torch.ops.ao.wait_tensor.default(gpu2, cpu2)

            pool_count_after = sum(len(v) for v in _pinned_pool.values())
            self.assertEqual(pool_count_after, 1, "Buffer back in pool")


@unittest.skipIf(not HAS_GPU, "requires GPU")
class DefaultPartitionerActivationOffloadingTests(TestCase):
    """Tests activation offloading with the default partitioner.

    Note: The default partitioner saves intermediate tensors (like add results)
    and recomputes derived values (like cos) in backward. This differs from
    min-cut partitioner which may save the derived values directly.
    Therefore, we mark 'add_1' for offloading instead of 'cos_1'.
    """

    def setUp(self):
        super().setUp()

        def fn(x):
            return (x[0] + x[1]).sin() + (x[2] + x[3]).sin() + (x[4] + x[5]).sin()

        # Mark add_1 for offloading - this IS saved in forward with default partitioner
        def mark_add_for_offloading(gm, joint_inputs):
            for node in gm.graph.nodes:
                if node.name == "add_1":
                    node.meta["should_offload"] = True
            return gm

        dim = 10
        self.x = [
            torch.randn(dim, dim, requires_grad=True, device=GPU_TYPE) for _ in range(6)
        ]
        self.fn = fn
        self.joint_custom_pass = mark_add_for_offloading

    def test_default_partitioner_offload(self):
        """Test basic offloading with default partitioner"""
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            fw_graph, bw_graph = get_fw_bw_graph(
                self.fn, [self.x], partitioner=default_partition
            )

        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6):
    add = torch.ops.aten.add.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
    sin = torch.ops.aten.sin.default(add)
    add_1 = torch.ops.aten.add.Tensor(primals_3, primals_4);  primals_3 = primals_4 = None
    sin_1 = torch.ops.aten.sin.default(add_1)
    cpu_offload_add_1 = torch.ops.prims.device_put.default(add_1, device(type='cpu'), non_blocking = True);  add_1 = None
    add_2 = torch.ops.aten.add.Tensor(sin, sin_1);  sin = sin_1 = None
    add_3 = torch.ops.aten.add.Tensor(primals_5, primals_6);  primals_5 = primals_6 = None
    sin_2 = torch.ops.aten.sin.default(add_3)
    add_4 = torch.ops.aten.add.Tensor(add_2, sin_2);  add_2 = sin_2 = None
    return (add_4, add, cpu_offload_add_1, add_3)""",
        )

        self.assertExpectedInline(
            bw_graph.code.strip(),
            """\
def forward(self, add, cpu_offload_add_1, add_3, tangents_1):
    cos = torch.ops.aten.cos.default(add_3);  add_3 = None
    mul = torch.ops.aten.mul.Tensor(tangents_1, cos);  cos = None
    gpu_reload_add_1 = torch.ops.prims.device_put.default(cpu_offload_add_1, device(type='GPU_TYPE', index=0), non_blocking = True);  cpu_offload_add_1 = None
    cos_1 = torch.ops.aten.cos.default(gpu_reload_add_1);  gpu_reload_add_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, cos_1);  cos_1 = None
    cos_2 = torch.ops.aten.cos.default(add);  add = None
    mul_2 = torch.ops.aten.mul.Tensor(tangents_1, cos_2);  tangents_1 = cos_2 = None
    return (mul_2, mul_2, mul_1, mul_1, mul, mul)""".replace("GPU_TYPE", GPU_TYPE),
        )

    def test_default_partitioner_offload_ao_ops(self):
        """Test ao ops with default partitioner."""
        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            fw_graph, bw_graph = get_fw_bw_graph(
                self.fn, [self.x], partitioner=default_partition
            )

        fw_code = fw_graph.code
        (
            FileCheck()
            .check("ao.offload.default")
            .check("ao.wait_tensor.default")
            .run(fw_code)
        )
        self.assertNotIn("streams.fork", fw_code)
        self.assertNotIn("streams.join", fw_code)

        bw_code = bw_graph.code
        (
            FileCheck()
            .check("ao.reload.default")
            .check("ao.wait_tensor.default")
            .run(bw_code)
        )
        self.assertNotIn("streams.fork", bw_code)
        self.assertNotIn("streams.join", bw_code)

    def test_default_partitioner_offload_accuracy(self):
        """Test that offloading with default partitioner produces correct gradients"""
        # Run without compilation to get reference gradients
        x_ref = [x.detach().clone().requires_grad_(True) for x in self.x]
        out_ref = self.fn(x_ref)
        out_ref.sum().backward()
        grads_ref = [inp.grad for inp in x_ref]

        # Run with aot_eager compilation and offloading enabled using default partitioner
        reset_user_object_tracking()
        torch._dynamo.reset()
        with torch._functorch.config.patch(
            enable_activation_offloading=True,
            activation_offload_separate_stream=True,
            joint_custom_pass=self.joint_custom_pass,
        ):
            x_compile = [x.detach().clone().requires_grad_(True) for x in self.x]
            compiled_fn = aot_function(
                self.fn,
                fw_compiler=lambda g, _: g,
                bw_compiler=lambda g, _: g,
                partition_fn=default_partition,
                decompositions=default_decompositions,
            )
            out_compiled = compiled_fn(x_compile)
            out_compiled.sum().backward()
            grads_compiled = [inp.grad for inp in x_compile]

        # Verify gradients match between reference and compiled versions
        for grad_ref, grad_compiled in zip(grads_ref, grads_compiled):
            torch.testing.assert_close(
                grad_compiled,
                grad_ref,
                rtol=1e-5,
                atol=1e-5,
            )


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
