# Owner(s): ["module: c10d"]
import unittest
from unittest import mock

import torch
import torch.distributed as dist
from functorch import make_fx
from torch._inductor.decomposition import decompositions
from torch._inductor.fx_passes.micro_pipeline_tp import (
    _get_unexposed_collectives,
    find_all_gather_patterns,
    find_reduce_scatter_patterns,
    micro_pipeline_tp_pass,
)
from torch._inductor.fx_passes.post_grad import (
    pass_patterns,
    remove_noop_ops,
    view_to_reshape,
)
from torch._inductor.utils import (
    FOLDED_SCALED_MM_OUTPUT_SCALE,
    fresh_cache,
    run_and_get_triton_code,
)
from torch.distributed._functional_collectives import (
    all_gather_single,
    all_gather_tensor,
    reduce_scatter_single,
    reduce_scatter_tensor,
)
from torch.distributed._symmetric_memory import _test_mode
from torch.distributed.distributed_c10d import _get_group_size_by_name
from torch.distributed.tensor import DeviceMesh, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    parallelize_module,
    RowwiseParallel,
)
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_FP8
from torch.testing._internal.common_device_type import e4m3_type
from torch.testing._internal.common_utils import (  # type: ignore[attr-defined]
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    run_tests,
    TEST_WITH_ROCM,
    TEST_WITH_TORCHINDUCTOR,
    TEST_XPU,
    TestCase,
    xfailIf,
)
from torch.testing._internal.distributed._tensor.common_dtensor import MLPModule
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.testing._internal.inductor_utils import HAS_GPU


device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)


def _make_post_grad_fx(f, *inps):
    gm = make_fx(f, decompositions, tracing_mode="fake")(*inps)
    remove_noop_ops(gm.graph)
    view_to_reshape(gm)
    return gm


def _fp8_all_gather(
    tensor: torch.Tensor, gather_dim: int, group_name: str
) -> torch.Tensor:
    # We don't yet have a canonical pattern for fp8 all-gather. This is a
    # pattern observed in DTensor + float8_experimental.
    ag = all_gather_single(tensor, gather_dim=0, group=group_name)
    if gather_dim == 0:
        return ag.view(tensor.dtype)
    chunks = ag.chunk(_get_group_size_by_name(group_name))
    chunks = [chunk.view(torch.uint8) for chunk in chunks]
    return torch.cat(chunks, dim=gather_dim).view(tensor.dtype)


@instantiate_parametrized_tests
class MicroPipelineTPTest(TestCase):
    def setUp(self):
        super().setUp()
        torch._inductor.config._micro_pipeline_tp = True

        self.rank = 0
        self.world_size = 2
        torch.accelerator.set_device_index(0)

        store = FakeStore()
        dist.init_process_group(
            backend="fake",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )

    def tearDown(self):
        dist.destroy_process_group()

    def _apply_scaled_mm_output_scale_fold(
        self, gm: torch.fx.GraphModule, expected_folds: int = 0
    ) -> None:
        with torch._inductor.config.patch(
            max_autotune=True,
            max_autotune_gemm_backends="NVGEMM",
        ):
            pass_patterns[1].apply(gm.graph)
        marked = [
            node
            for node in gm.graph.nodes
            if node.target is torch.ops.aten._scaled_mm.default
            and node.meta.get(FOLDED_SCALED_MM_OUTPUT_SCALE, False)
        ]
        self.assertEqual(len(marked), expected_folds)

    @staticmethod
    def _make_nvfp4_inputs(a_shape, packed_k):
        A = torch.randint(0, 256, a_shape, device=device_type, dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        B = (
            torch.randint(
                0, 256, (128, packed_k), device=device_type, dtype=torch.uint8
            )
            .view(torch.float4_e2m1fn_x2)
            .T
        )
        scale_numel = 128 * (packed_k // 8)
        scales = tuple(
            torch.ones(scale_numel, device=device_type, dtype=torch.float8_e4m3fn)
            for _ in range(2)
        )
        return A, B, *scales, torch.tensor(2.0, device=device_type)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, "Test requires FP8 support")
    @fresh_cache()
    @xfailIf(TEST_XPU)  # https://github.com/intel/torch-xpu-ops/issues/5966
    @parametrize("with_reshape", (False, True))
    def test_scaled_mm_output_scale_folds_before_unfusible_all_gather(
        self, with_reshape
    ):
        group = dist.group.WORLD

        def func(A_shard, B, A_scale, B_scale, output_scale):
            A = _fp8_all_gather(A_shard, 0, group.group_name)
            if with_reshape:
                A = A.reshape(-1, A.shape[-1])
            result = (
                torch._scaled_mm(A, B, A_scale, B_scale, out_dtype=torch.bfloat16)
                * output_scale
            )
            return result.reshape(4, 16, 128) if with_reshape else result

        packed_k = 256
        A_shard_shape = (2, 16, packed_k) if with_reshape else (32, packed_k)
        inputs = self._make_nvfp4_inputs(A_shard_shape, packed_k)
        gm = _make_post_grad_fx(func, *inputs)
        self._apply_scaled_mm_output_scale_fold(gm, expected_folds=1)
        with (
            _test_mode(),
            mock.patch.object(dist, "is_nccl_available", return_value=True),
        ):
            micro_pipeline_tp_pass(gm.graph)

        # The output-scale fold only rewrites NVFP4 _scaled_mm, which the
        # symm_mem scaled-matmul ops do not support, so folding never preempts
        # a collective fusion.
        self.assertNotIn("fused_all_gather_scaled_matmul", str(gm.graph))
        self.assertIn("all_gather_into_tensor", str(gm.graph))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, "Test requires FP8 support")
    @fresh_cache()
    @xfailIf(TEST_XPU)  # https://github.com/intel/torch-xpu-ops/issues/5966
    def test_scaled_mm_output_scale_folds_before_unmatched_reduce_scatter(self):
        group = dist.group.WORLD

        def func(A, B, A_scale, B_scale, output_scale):
            C = (
                torch._scaled_mm(A, B, A_scale, B_scale, out_dtype=torch.bfloat16)
                * output_scale
            )
            return reduce_scatter_single(C, "avg", 0, group)

        packed_k = 256
        inputs = self._make_nvfp4_inputs((64, packed_k), packed_k)
        gm = _make_post_grad_fx(func, *inputs)
        self._apply_scaled_mm_output_scale_fold(gm, expected_folds=1)
        with (
            _test_mode(),
            mock.patch.object(dist, "is_nccl_available", return_value=True),
        ):
            micro_pipeline_tp_pass(gm.graph)

        # NVFP4 is not supported by the symm_mem scaled-matmul ops, so the fold
        # does not preempt a collective fusion.
        self.assertNotIn("fused_scaled_matmul_reduce_scatter", str(gm.graph))
        self.assertIn("reduce_scatter_tensor", str(gm.graph))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_find_all_gather_patterns(self):
        group = dist.group.WORLD

        def func(
            inp: torch.Tensor,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            a = all_gather_single(inp, gather_dim=0, group=group.group_name)
            b = all_gather_single(inp, gather_dim=1, group=group.group_name)
            c = _fp8_all_gather(inp, gather_dim=0, group_name=group.group_name)
            d = _fp8_all_gather(inp, gather_dim=1, group_name=group.group_name)
            e_full = all_gather_tensor(inp, gather_dim=0, group=group.group_name)
            e = torch.cat(
                [e_full.narrow(0, 0, 64), e_full.narrow(0, 64, 64)],
                dim=1,
            )
            f_full = all_gather_tensor(inp, gather_dim=0, group=group.group_name)
            f_cat = torch.cat(
                [f_full.narrow(0, 0, 64), f_full.narrow(0, 64, 64)],
                dim=1,
            )
            f = f_cat.narrow(1, 0, 32)
            return a, b, c, d, e, f

        inp = torch.rand(64, 32, device=device_type)

        gm = _make_post_grad_fx(func, inp)
        all_gathers = find_all_gather_patterns(gm.graph)
        self.assertEqual(len(all_gathers), 6)

        # If this test fails, please update find_all_gather_patterns instead of
        # modifying the following assertions.
        for all_gather in all_gathers:
            self.assertEqual(
                all_gather.ag_node.target,
                torch.ops._c10d_functional.all_gather_into_tensor.default,
            )
            self.assertEqual(all_gather.group_name, group.group_name)

        self.assertEqual(all_gathers[0].gather_dim, 0)
        self.assertEqual(
            all_gathers[0].res_node.target,
            torch.ops._c10d_functional.wait_tensor.default,
        )

        self.assertEqual(all_gathers[1].gather_dim, 1)
        self.assertEqual(
            all_gathers[1].res_node.target,
            torch.ops.aten.cat.default,
        )

        self.assertEqual(all_gathers[2].gather_dim, 0)
        self.assertEqual(
            all_gathers[2].res_node.target,
            torch.ops._c10d_functional.wait_tensor.default,
        )

        self.assertEqual(all_gathers[3].gather_dim, 1)
        self.assertEqual(
            all_gathers[3].res_node.target,
            torch.ops.aten.view.dtype,
        )

        self.assertEqual(all_gathers[4].gather_dim, 1)
        self.assertEqual(
            all_gathers[4].res_node.target,
            torch.ops.aten.cat.default,
        )

        self.assertEqual(all_gathers[5].gather_dim, 1)
        self.assertEqual(
            all_gathers[5].res_node.target,
            torch.ops.aten.slice.Tensor,
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_find_reduce_scatter_patterns(self):
        group = dist.group.WORLD

        def func(
            inp: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            a = reduce_scatter_single(inp, "sum", scatter_dim=0, group=group.group_name)
            b = reduce_scatter_single(inp, "avg", scatter_dim=1, group=group.group_name)
            c_inp = torch.cat(
                [inp.narrow(1, 0, 16), inp.narrow(1, 16, 16)],
                dim=0,
            )
            c = reduce_scatter_tensor(
                c_inp, "avg", scatter_dim=0, group=group.group_name
            )
            return a, b, c

        inp = torch.rand(64, 32, device=device_type)

        gm = make_fx(func)(inp)
        reduce_scatters = find_reduce_scatter_patterns(gm.graph)
        self.assertEqual(len(reduce_scatters), 3)

        # If this test fails, please update find_reduce_scatter_patterns
        # instead of modifying the following assertions.
        for reduce_scatter in reduce_scatters:
            self.assertEqual(
                reduce_scatter.input_node.op,
                "placeholder",
            )
            self.assertEqual(
                reduce_scatter.reduce_scatter_node.target,
                torch.ops._c10d_functional.reduce_scatter_tensor.default,
            )
            self.assertEqual(
                reduce_scatter.wait_tensor_node.target,
                torch.ops._c10d_functional.wait_tensor.default,
            )
            self.assertEqual(reduce_scatter.group_name, group.group_name)

        self.assertEqual(reduce_scatters[0].reduce_op, "sum")
        self.assertEqual(reduce_scatters[0].scatter_dim, 0)
        self.assertEqual(reduce_scatters[2].reduce_op, "avg")
        self.assertEqual(reduce_scatters[2].scatter_dim, 1)

        self.assertEqual(reduce_scatters[1].reduce_op, "avg")
        self.assertEqual(reduce_scatters[1].scatter_dim, 1)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_get_unexposed_collectives(self):
        group = dist.group.WORLD

        def func(inp: torch.Tensor) -> torch.Tensor:
            a = inp @ inp.T
            # b is unexposed (hidden by a)
            b = all_gather_single(inp, gather_dim=0, group=group.group_name)
            c = b @ inp.T
            # d is unexposed (hidden by c)
            d = reduce_scatter_single(b, "avg", scatter_dim=0, group=group.group_name)
            # e is exposed
            e = all_gather_single(d, gather_dim=0, group=group.group_name)
            return a, c, e

        inp = torch.rand(64, 32, device=device_type)

        gm = make_fx(func)(inp)
        overlappable_collectives = _get_unexposed_collectives(gm.graph)
        self.assertEqual(
            list(map(str, overlappable_collectives)),
            ["all_gather_into_tensor", "reduce_scatter_tensor"],
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @parametrize("A_dims", [2, 3])
    @parametrize("gather_dim", [0, 1, 2])
    @parametrize("return_A", [True, False])
    @fresh_cache()
    def test_fuse_all_gather_matmul(self, A_dims, gather_dim, return_A):
        if gather_dim >= A_dims:
            return

        group = dist.group.WORLD

        def func(A_shard: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            A = all_gather_single(A_shard, gather_dim=gather_dim, group=group)
            if return_A:
                return A, A @ B
            else:
                return None, A @ B

        if A_dims == 2:
            A_shard_shape = [64, 32]
        elif A_dims == 3:
            A_shard_shape = [2, 64, 32]
        else:
            raise AssertionError(f"Invalid A_dims: {A_dims}")

        A_shard_shape[gather_dim] //= self.world_size
        A_shard = torch.rand(*A_shard_shape, device=device_type)
        B = torch.rand(32, 16, device=device_type)

        with _test_mode():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, A_shard, B)

            eager_stride = func(A_shard, B)[1].stride()
            compiled_stride = compiled(A_shard, B)[1].stride()
            self.assertEqual(eager_stride, compiled_stride)

        if gather_dim == A_dims - 1:
            # Gathering on the K dimension of the matmul -- fusion not supported.
            self.assertNotIn("fused_all_gather_matmul", code)
        else:
            self.assertIn("fused_all_gather_matmul", code)
            self.assertNotIn("all_gather_into_tensor", code)
            self.assertEqual("return_A=True" in code, return_A)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_fuse_all_gather_matmul_view_optimization(self):
        """When batch=1 and gather_dim=1, _maybe_view_chunk_cat uses a view/reshape
        instead of split+cat, and Inductor still fuses the all_gather+matmul."""
        group = dist.group.WORLD

        def func(A_shard: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            A = all_gather_single(A_shard, gather_dim=1, group=group)
            return A @ B

        # batch=1: after all_gather, shape[0] == world_size == group_size,
        # so the view optimization in _maybe_view_chunk_cat applies.
        # Shard is [1, 32, 32], all_gather gives [2, 32, 32], reshape to [1, 64, 32].
        A_shard = torch.rand(1, 32, 32, device=device_type)
        B = torch.rand(32, 16, device=device_type)

        with _test_mode():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, A_shard, B)

        self.assertIn("fused_all_gather_matmul", code)
        self.assertNotIn("all_gather_into_tensor", code)

    @fresh_cache()
    def test_fuse_all_gather_matmul_reshape_reassembly(self):
        group = dist.group.WORLD

        for A_shape, gather_dim, return_A in [
            ((1, 32, 32), 1, False),
            ((1, 32, 32), 1, True),
            ((1, 1, 16, 32), 2, False),
        ]:
            def func(A_shard: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
                A = all_gather_single(A_shard, gather_dim=gather_dim, group=group)
                out = A @ B
                return (A, out) if return_A else out

            A_shard = torch.rand(*A_shape, device="cpu")
            B = torch.rand(32, 16, device="cpu")
            gm = _make_post_grad_fx(func, A_shard, B)

            matches = find_all_gather_patterns(gm.graph)
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].gather_dim, gather_dim)

            with (
                _test_mode(),
                mock.patch("torch.distributed.is_nccl_available", return_value=True),
            ):
                micro_pipeline_tp_pass(gm.graph)

            graph_str = str(gm.graph)
            self.assertIn("fused_all_gather_matmul", graph_str)
            self.assertNotIn("all_gather_into_tensor", graph_str)

    @fresh_cache()
    def test_fuse_all_gather_matmul_reshape_negative_cases(self):
        group = dist.group.WORLD

        # Multi-dim user reshape must not be misclassified as gather_dim > 0.
        def func_multi_dim_reshape(
            A_shard: torch.Tensor, B: torch.Tensor
        ) -> torch.Tensor:
            A = all_gather_single(A_shard, gather_dim=0, group=group)
            return A.reshape(1, 2, 1024) @ B

        A_shard = torch.rand(1, 32, 32, device="cpu")
        B = torch.rand(1024, 16, device="cpu")
        gm = _make_post_grad_fx(func_multi_dim_reshape, A_shard, B)
        matches = find_all_gather_patterns(gm.graph)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].gather_dim, 0)
        self.assertIs(
            matches[0].res_node.target,
            torch.ops._c10d_functional.wait_tensor.default,
        )

        # Non-singleton leading dim before gather_dim must not match reshape reassembly.
        def func_non_singleton_leading(
            A_shard: torch.Tensor, B: torch.Tensor
        ) -> torch.Tensor:
            A = all_gather_single(A_shard, gather_dim=0, group=group)
            return A.reshape(1, 4, 1024) @ B

        A_shard_2 = torch.rand(2, 32, 32, device="cpu")
        gm_2 = _make_post_grad_fx(func_non_singleton_leading, A_shard_2, B)
        matches_2 = find_all_gather_patterns(gm_2.graph)
        self.assertEqual(len(matches_2), 1)
        self.assertEqual(matches_2[0].gather_dim, 0)
        self.assertIs(
            matches_2[0].res_node.target,
            torch.ops._c10d_functional.wait_tensor.default,
        )

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_fuse_all_gather_matmul_slice_cat(self):
        group = dist.group.WORLD

        def func(A_shard: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            A_full = all_gather_tensor(A_shard, gather_dim=0, group=group)
            chunk = A_shard.shape[0]
            A = torch.cat(
                [
                    A_full.narrow(0, 0, chunk),
                    A_full.narrow(0, chunk, chunk),
                ],
                dim=1,
            )
            return A @ B

        A_shard = torch.rand(64, 2048, device=device_type)
        torch._dynamo.decorators.mark_unbacked(
            A_shard, 0, hint_override=A_shard.shape[0]
        )
        B = torch.rand(4096, 16, device=device_type)

        gm = _make_post_grad_fx(func, A_shard, B)
        with _test_mode():
            micro_pipeline_tp_pass(gm.graph)

        self.assertIn("fused_all_gather_matmul", str(gm.graph))
        self.assertNotIn("all_gather_into_tensor", str(gm.graph))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_fuse_all_gather_matmul_slice_cat_trim(self):
        group = dist.group.WORLD

        def func(A_shard: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            A_full = all_gather_tensor(A_shard, gather_dim=0, group=group)
            chunk = A_shard.shape[0]
            A = torch.cat(
                [
                    A_full.narrow(0, 0, chunk),
                    A_full.narrow(0, chunk, chunk),
                ],
                dim=1,
            )
            return A.narrow(1, 0, 4096) @ B

        A_shard = torch.rand(64, 2048, device=device_type)
        torch._dynamo.decorators.mark_unbacked(
            A_shard, 0, hint_override=A_shard.shape[0]
        )
        B = torch.rand(4096, 16, device=device_type)

        gm = _make_post_grad_fx(func, A_shard, B)
        with _test_mode():
            micro_pipeline_tp_pass(gm.graph)

        self.assertIn("fused_all_gather_matmul", str(gm.graph))
        self.assertNotIn("all_gather_into_tensor", str(gm.graph))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, "Test requires FP8 support")
    @parametrize("A_dims", [2, 3])
    @parametrize("gather_dim", [0, 1, 2])
    @parametrize("return_A", [True, False])
    @fresh_cache()
    def test_fuse_all_gather_scaled_matmul(self, A_dims, gather_dim, return_A):
        if gather_dim >= A_dims:
            return

        group = dist.group.WORLD

        def func(
            A_shard: torch.Tensor,
            B: torch.Tensor,
            A_scale: torch.Tensor,
            B_scale: torch.Tensor,
            out_dtype: torch.dtype | None,
        ) -> torch.Tensor:
            A = _fp8_all_gather(
                A_shard, gather_dim=gather_dim, group_name=group.group_name
            )
            if len(A_shard.shape) > 2:
                C = torch._scaled_mm(
                    A.flatten(0, -2), B, A_scale, B_scale, out_dtype=out_dtype
                )
                C = C.view(*A.shape[:-1], -1)
            else:
                C = torch._scaled_mm(A, B, A_scale, B_scale, out_dtype=out_dtype)

            if return_A:
                return A, C
            else:
                return None, C

        if A_dims == 2:
            A_shard_shape = [64, 32]
        elif A_dims == 3:
            A_shard_shape = [2, 64, 32]
        else:
            raise AssertionError(f"Invalid A_dims: {A_dims}")

        A_shard_shape[gather_dim] //= self.world_size
        A_shard = torch.rand(*A_shard_shape, device=device_type).to(e4m3_type)
        B = torch.rand(16, 32, device=device_type).to(e4m3_type).T
        A_scale = torch.tensor(0.1, device=device_type)
        B_scale = torch.tensor(0.1, device=device_type)

        gm = _make_post_grad_fx(func, A_shard, B, A_scale, B_scale, torch.bfloat16)
        with _test_mode():
            micro_pipeline_tp_pass(gm.graph)
        if gather_dim == A_dims - 1:
            self.assertNotIn("fused_all_gather_scaled_matmul", str(gm.graph))
            self.assertIn("all_gather_into_tensor", str(gm.graph))
        else:
            # Decomposing the matmul on the K dimension is not supported
            self.assertIn("fused_all_gather_scaled_matmul", str(gm.graph))
            self.assertNotIn("all_gather_into_tensor", str(gm.graph))

        with _test_mode():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(
                compiled, A_shard, B, A_scale, B_scale, torch.bfloat16
            )
        if gather_dim == A_dims - 1:
            self.assertNotIn("fused_all_gather_scaled_matmul", code)
            self.assertIn("all_gather_into_tensor", code)
        else:
            # Decomposing the matmul on the K dimension is not supported
            self.assertIn("fused_all_gather_scaled_matmul", code)
            self.assertNotIn("all_gather_into_tensor", code)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @parametrize("A_dims", [2, 3])
    @parametrize("scatter_dim", [0, 1, 2])
    @fresh_cache()
    def test_fuse_matmul_reduce_scatter(self, A_dims, scatter_dim):
        if scatter_dim >= A_dims:
            return

        group = dist.group.WORLD

        def func(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            return reduce_scatter_single(A @ B, "avg", scatter_dim, group)

        if A_dims == 2:
            A = torch.rand(64, 32, device=device_type)
        elif A_dims == 3:
            A = torch.rand(2, 64, 32, device=device_type)
        else:
            raise AssertionError(f"Invalid A_dims: {A_dims}")
        B = torch.rand(32, 16, device=device_type)

        with _test_mode():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, A, B)

        self.assertIn("fused_matmul_reduce_scatter", code)
        self.assertNotIn("reduce_scatter_tensor", code)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_fuse_matmul_reduce_scatter_slice_cat(self):
        group = dist.group.WORLD

        def func(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            C = A @ B
            half_out = B.shape[1] // 2
            C = torch.cat(
                [
                    C.narrow(1, 0, half_out),
                    C.narrow(1, half_out, half_out),
                ],
                dim=0,
            )
            return reduce_scatter_tensor(C, "avg", 0, group)

        A = torch.rand(64, 32, device=device_type)
        B = torch.rand(32, 16, device=device_type)
        torch._dynamo.decorators.mark_unbacked(B, 1, hint_override=B.shape[1])

        gm = _make_post_grad_fx(func, A, B)
        with _test_mode():
            micro_pipeline_tp_pass(gm.graph)

        self.assertIn("fused_matmul_reduce_scatter", str(gm.graph))
        self.assertNotIn("reduce_scatter_tensor", str(gm.graph))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @parametrize("use_split", [False, True])
    @parametrize(
        "bounds,should_fuse",
        [
            ([(0, 8), (8, 16)], True),
            ([(8, 16), (0, 8)], False),  # reversed
            ([(0, 4), (4, 8), (8, 12), (12, 16)], False),  # two chunks per rank
            ([(0, 4), (4, 8)], False),  # does not cover the matmul output
            # Repeats the second chunk, since rank 0 gets the first one if fused.
            ([(8, 16), (8, 16)], False),
        ],
        name_fn=lambda bounds, _: "_".join(f"{start}to{end}" for start, end in bounds),
    )
    @fresh_cache()
    def test_fuse_matmul_reduce_scatter_cat_order(self, use_split, bounds, should_fuse):
        group = dist.group.WORLD
        chunk_size = bounds[0][1] - bounds[0][0]

        def func(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            C = A @ B
            if use_split:
                splits = C.split(chunk_size, dim=1)
                pieces = [splits[start // chunk_size] for start, _ in bounds]
            else:
                pieces = [C[:, start:end] for start, end in bounds]
            return reduce_scatter_single(torch.cat(pieces, dim=0), "avg", 0, group)

        A = torch.ones(64, 32, device=device_type)
        # Column j of A @ B is filled with j.
        B = torch.arange(16.0, device=device_type).repeat(32, 1) / 32

        gm = _make_post_grad_fx(func, A, B)
        with _test_mode():
            micro_pipeline_tp_pass(gm.graph)
        self.assertEqual("fused_matmul_reduce_scatter" in str(gm.graph), should_fuse)

        with _test_mode():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, A, B)
            self.assertEqual("fused_matmul_reduce_scatter" in code, should_fuse)
            self.assertEqual(compiled(A, B), func(A, B))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @parametrize("unbacked", [False, True])
    @parametrize(
        "order,check_divisible,should_fuse",
        [
            ((0, 1), True, True),
            ((1, 0), True, False),
            # An odd size would drop the last column, which the fused op can't do.
            ((0, 1), False, False),
        ],
        name_fn=lambda order, check, _: f"{order[0]}{order[1]}_check_{check}",
    )
    @fresh_cache()
    def test_fuse_matmul_reduce_scatter_dynamic_cat_order(
        self, unbacked, order, check_divisible, should_fuse
    ):
        group = dist.group.WORLD

        def func(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            if check_divisible:
                torch._check(B.shape[1] % 2 == 0)
            C = A @ B
            chunk_size = C.shape[1] // 2
            pieces = [C.narrow(1, i * chunk_size, chunk_size) for i in order]
            return reduce_scatter_single(torch.cat(pieces, dim=0), "avg", 0, group)

        def make_inputs(num_cols: int) -> tuple[torch.Tensor, torch.Tensor]:
            A = torch.ones(64, 32, device=device_type)
            B = torch.arange(float(num_cols), device=device_type).repeat(32, 1) / 32
            return A, B

        A, B = make_inputs(16)
        if unbacked:
            torch._dynamo.decorators.mark_unbacked(B, 1, hint_override=16)
        else:
            torch._dynamo.mark_dynamic(B, 1)

        with _test_mode():
            compiled = torch.compile(func, fullgraph=True)
            code = run_and_get_triton_code(compiled, A, B)
            self.assertEqual("fused_matmul_reduce_scatter" in code, should_fuse)
            self.assertEqual(compiled(A, B), func(A, B))
            if not check_divisible:
                A, B = make_inputs(17)
                self.assertEqual(compiled(A, B), func(A, B))

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, "Test requires FP8 support")
    @parametrize("A_dims", [2, 3])
    @parametrize("scatter_dim", [0, 1, 2])
    @fresh_cache()
    def test_fuse_scaled_matmul_reduce_scatter(self, A_dims, scatter_dim):
        if scatter_dim >= A_dims - 1:
            return

        group = dist.group.WORLD

        def func(
            A: torch.Tensor,
            B: torch.Tensor,
            A_scale: torch.Tensor,
            B_scale: torch.Tensor,
            out_dtype: torch.dtype,
        ) -> torch.Tensor:
            if len(A.shape) > 2:
                C = torch._scaled_mm(
                    A.flatten(0, -2), B, A_scale, B_scale, out_dtype=out_dtype
                )
                C = C.view(*A.shape[:-1], B.shape[1])
            else:
                C = torch._scaled_mm(A, B, A_scale, B_scale, out_dtype=out_dtype)
            return reduce_scatter_single(C, "avg", scatter_dim, group)

        if A_dims == 2:
            A = torch.rand(64, 32, device=device_type).to(e4m3_type)
        elif A_dims == 3:
            A = torch.rand(2, 64, 32, device=device_type).to(e4m3_type)
        else:
            raise AssertionError(f"Invalid A_dims: {A_dims}")
        B = torch.rand(16, 32, device=device_type).to(e4m3_type).T
        A_scale = torch.tensor(0.1, device=device_type)
        B_scale = torch.tensor(0.1, device=device_type)

        gm = _make_post_grad_fx(func, A, B, A_scale, B_scale, torch.bfloat16)
        with _test_mode():
            micro_pipeline_tp_pass(gm.graph)
        self.assertIn("fused_scaled_matmul_reduce_scatter", str(gm.graph))
        self.assertNotIn("reduce_scatter_tensor", str(gm.graph))

        with _test_mode():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(
                compiled, A, B, A_scale, B_scale, torch.bfloat16
            )
        self.assertIn("fused_scaled_matmul_reduce_scatter", code)
        self.assertNotIn("reduce_scatter_tensor", code)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, "Test requires FP8 support")
    @parametrize("scatter_dim", [0, 1])
    @fresh_cache()
    def test_fuse_scaled_matmul_reduce_scatter_rowwise_scales_reshape_mm_reshape(
        self, scatter_dim
    ):
        group = dist.group.WORLD

        def reshape_mm_reshape(
            A: torch.Tensor,
            B: torch.Tensor,
            A_scale: torch.Tensor,
            B_scale: torch.Tensor,
            out_dtype: torch.dtype,
        ) -> torch.Tensor:
            """
            Performs a scaled_mm followed by a reduce scatter,
            following the reshape -> scaled_mm -> reshape pattern.
            """
            orig_shape = A.shape

            # reshape tensor and scale together
            A = A.reshape(-1, orig_shape[-1])
            A_scale = A_scale.reshape(-1, A_scale.shape[-1])
            A_scale = torch.reciprocal(A_scale)

            C = torch._scaled_mm(A, B, A_scale, B_scale, out_dtype=out_dtype)

            # reshape output to have same leading dims as original `A` tensor
            C = C.view(*orig_shape[:-1], C.shape[-1])
            return reduce_scatter_single(C, "sum", scatter_dim, group)

        A = torch.rand(2, 16, 32, device=device_type).to(e4m3_type)
        B = torch.rand(64, 32, device=device_type).to(e4m3_type).T

        # A_scale = rowwise scales
        A_scale = torch.full((2, 16, 1), 0.1, device=device_type)

        # B_scale = rowwise scales transposed for A @ B^T
        B_scale = torch.full((1, 64), 0.1, device=device_type)

        gm = _make_post_grad_fx(
            reshape_mm_reshape, A, B, A_scale, B_scale, torch.bfloat16
        )

        with _test_mode():
            micro_pipeline_tp_pass(gm.graph)

        self.assertIn("fused_scaled_matmul_reduce_scatter", str(gm.graph))
        self.assertNotIn("reduce_scatter_tensor", str(gm.graph))

        if device_type == "cuda" and torch.cuda.get_device_capability() < (8, 9):
            return

        with _test_mode():
            compiled = torch.compile(reshape_mm_reshape)
            code = run_and_get_triton_code(
                compiled, A, B, A_scale, B_scale, torch.bfloat16
            )
        self.assertIn("fused_scaled_matmul_reduce_scatter", code)
        self.assertNotIn("reduce_scatter_tensor", code)

    @unittest.skipIf(
        TEST_WITH_TORCHINDUCTOR or IS_LINUX or TEST_WITH_ROCM,
        "https://github.com/pytorch/pytorch/issues/153223",
    )
    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/145924")
    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @parametrize("shard_dim", [0, 1])
    @fresh_cache()
    def test_dtensor_seq_par(self, shard_dim: int):
        model: torch.nn.Module = MLPModule(device=device_type, bias=False)
        device_mesh = DeviceMesh(
            device_type,
            torch.arange(0, self.world_size),
        )
        parallelize_plan = {
            "net1": ColwiseParallel(input_layouts=Shard(shard_dim)),
            "net2": RowwiseParallel(output_layouts=Shard(shard_dim)),
        }
        model = parallelize_module(model, device_mesh, parallelize_plan)
        if shard_dim == 0:
            inp = torch.rand(8, 10, device=device_type)
        elif shard_dim == 1:
            inp = torch.rand(2, 8, 10, device=device_type)
        else:
            raise AssertionError("Invalid shard_dim")

        with _test_mode():
            compiled = torch.compile(model)
            code = run_and_get_triton_code(compiled, inp)

        self.assertIn("fused_all_gather_matmul", code)
        self.assertNotIn("all_gather_into_tensor", code)
        self.assertIn("fused_matmul_reduce_scatter", code)
        self.assertNotIn("reduce_scatter_tensor", code)


@instantiate_parametrized_tests
class MicroPipelineTP4GPUTest(TestCase):
    def setUp(self):
        super().setUp()
        torch._inductor.config._micro_pipeline_tp = True

        self.rank = 0
        self.world_size = 4
        torch.accelerator.set_device_index(0)

        store = FakeStore()
        dist.init_process_group(
            backend="fake",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )

    def tearDown(self):
        dist.destroy_process_group()

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    @torch._inductor.config.patch(shape_padding=False)
    def test_extra_collectives(self):
        device_mesh = DeviceMesh(
            device_type,
            torch.arange(0, self.world_size).view(2, -1),
            mesh_dim_names=("tp", "other"),
        )

        def func(inp: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
            hidden = all_gather_single(inp, 0, (device_mesh, 0)) @ w1.t()
            full_hidden = all_gather_single(hidden, 0, (device_mesh, 1))
            full_hidden /= full_hidden.pow(2).sum().sqrt()
            hidden = reduce_scatter_single(full_hidden, "avg", 0, (device_mesh, 1))
            return reduce_scatter_single(hidden @ w2.t(), "avg", 0, (device_mesh, 0))

        inp = torch.rand(8, 10, device=device_type)
        w1 = torch.rand(7, 10, device=device_type)
        w2 = torch.rand(10, 7, device=device_type)

        with _test_mode(group_names={device_mesh["tp"].get_group().group_name}):
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, inp, w1, w2)

        self.assertIn("fused_all_gather_matmul", code)
        self.assertIn("all_gather_into_tensor", code)
        self.assertIn("fused_matmul_reduce_scatter", code)
        self.assertIn("reduce_scatter_tensor", code)

    @unittest.skipIf(not HAS_GPU, "Inductor+gpu needs triton and recent GPU arch")
    @fresh_cache()
    def test_fusion_without_deprecated_enable(self):
        # Fusion must not require the deprecated enable_symm_mem_for_group
        # (https://github.com/pytorch/pytorch/issues/193027), so no _test_mode here.
        group = dist.group.WORLD

        def ag_mm(A_shard: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            A = all_gather_single(A_shard, gather_dim=0, group=group.group_name)
            return A @ B

        def mm_rs(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            return reduce_scatter_single(
                A @ B, "avg", scatter_dim=0, group=group.group_name
            )

        A_shard = torch.rand(32, 32, device=device_type)
        A = torch.rand(64, 32, device=device_type)
        B = torch.rand(32, 16, device=device_type)

        gm = _make_post_grad_fx(ag_mm, A_shard, B)
        micro_pipeline_tp_pass(gm.graph)
        self.assertIn("fused_all_gather_matmul", str(gm.graph))
        self.assertNotIn("all_gather_into_tensor", str(gm.graph))

        gm = _make_post_grad_fx(mm_rs, A, B)
        micro_pipeline_tp_pass(gm.graph)
        self.assertIn("fused_matmul_reduce_scatter", str(gm.graph))
        self.assertNotIn("reduce_scatter_tensor", str(gm.graph))


if __name__ == "__main__":
    run_tests()
