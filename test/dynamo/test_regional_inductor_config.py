# Owner(s): ["module: dynamo"]

import re
import unittest
from dataclasses import FrozenInstanceError

import torch
import torch._inductor.test_case
from torch._higher_order_ops.invoke_subgraph import (
    get_invoke_subgraph_compile_options,
    NestedCompileRegionOptions,
)
from torch._inductor.test_case import run_tests
from torch._inductor.utils import run_fw_bw_and_get_code
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    skipIfTorchDynamo,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, IS_BIG_GPU
from torch.testing._internal.triton_utils import requires_gpu_and_triton


@skipIfTorchDynamo("Not a suitable dynamo wrapped test")
@torch._dynamo.config.patch("enable_invoke_subgraph_regional_compile", True)
@instantiate_parametrized_tests
class NestedRegionInductorConfigTests(torch._inductor.test_case.TestCase):
    @staticmethod
    def _generated_fn_body(code, signature):
        start = code.index(signature)
        indent = start - (code.rfind("\n", 0, start) + 1)
        lines = code[start:].split("\n")
        body = [lines[0]]
        for line in lines[1:]:
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            body.append(line)
        return "\n".join(body)

    @staticmethod
    def _empty_graph_module():
        graph = torch.fx.Graph()
        graph.output(())
        return torch.fx.GraphModule({}, graph)

    @unittest.skipIf(not IS_BIG_GPU, "requires a GPU with Triton GEMM template support")
    @requires_gpu_and_triton
    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    @torch._inductor.config.patch(
        {
            "fx_graph_cache": False,
            "fx_graph_remote_cache": False,
            "graph_partition": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "triton.cudagraphs": False,
        }
    )
    @parametrize("key", ("max_autotune", "max_autotune_gemm"))
    @parametrize("parent_max_autotune", (False, True))
    @parametrize("nested_max_autotune", (False, True))
    def test_nested_region_inductor_config_max_autotune(
        self, key, parent_max_autotune, nested_max_autotune
    ):
        """Check GEMM backend selection in both forward and backward code."""
        if not IS_BIG_GPU:
            self.skipTest("requires a GPU with Triton GEMM template support")

        nested_config = get_invoke_subgraph_compile_options(
            fw_inductor_config_patches={key: nested_max_autotune},
            bw_inductor_config_patches={key: nested_max_autotune},
        )

        @torch.compiler.nested_compile_region(options=nested_config)
        def region(x, y):
            return x @ y

        def fn(x, y, a, b):
            # Keep the otherwise identical regional and parent GEMMs separate.
            return torch.cat((region(x, y), a @ b))

        inputs = [
            torch.randn(128, 128, device=GPU_TYPE, requires_grad=True) for _ in range(4)
        ]
        with torch.no_grad():
            expected = fn(*inputs)

        with torch._inductor.config.patch({key: parent_max_autotune}):
            result, codes = run_fw_bw_and_get_code(
                lambda: torch.compile(fn, backend="inductor", fullgraph=True)(*inputs)
            )

        # Triton GEMM and hipBLAS sum fp32 products in different orders; both are
        # equally close to fp64, but differ by up to ~4e-4 relative on ROCm.
        if TEST_WITH_ROCM:
            self.assertEqual(result, expected, atol=1e-5, rtol=1e-3)
        else:
            self.assertEqual(result, expected)
        self.assertEqual(len(codes), 2)
        fw_code, bw_code = codes
        regions_and_settings = (
            (
                self._generated_fn_body(fw_code, "def partitioned_fw_subgraph_0_0("),
                nested_max_autotune,
            ),
            (
                self._generated_fn_body(fw_code, "    def call(self, args):"),
                parent_max_autotune,
            ),
            (
                self._generated_fn_body(bw_code, "def partitioned_bw_subgraph_0_0("),
                nested_max_autotune,
            ),
            (
                self._generated_fn_body(bw_code, "    def call(self, args):"),
                parent_max_autotune,
            ),
        )
        for code, max_autotune in regions_and_settings:
            expected_backend = "triton_tem_" if max_autotune else "extern_kernels.mm"
            unexpected_backend = "extern_kernels.mm" if max_autotune else "triton_tem_"
            self.assertIn(expected_backend, code)
            self.assertNotIn(unexpected_backend, code)

    def test_invalid_inductor_config(self):
        """Test that invalid inductor config keys are caught with a clear error."""

        with self.assertRaisesRegex(
            ValueError,
            "Invalid inductor config key 'invalid_config_key'",
        ):
            get_invoke_subgraph_compile_options(
                fw_inductor_config_patches={
                    "invalid_config_key": True,
                }
            )

    @parametrize("direction", ("forward", "backward"))
    def test_unsupported_nested_region_inductor_config(self, direction):
        config_arg = (
            "fw_inductor_config_patches"
            if direction == "forward"
            else "bw_inductor_config_patches"
        )
        with self.assertRaisesRegex(
            ValueError,
            "Inductor config key 'triton.persistent_reductions' "
            f"is not supported in {direction}",
        ):
            get_invoke_subgraph_compile_options(
                **{config_arg: {"triton.persistent_reductions": False}}
            )

    @requires_gpu_and_triton
    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    @torch._inductor.config.patch(
        {
            "fx_graph_cache": False,
            "fx_graph_remote_cache": False,
            "graph_partition": True,
            "triton.cudagraphs": False,
            "max_autotune": False,
            "benchmark_combo_kernel": False,
            "combo_kernel_max_distance": -1,
            "combo_kernel_peak_memory_increase_gb": None,
            "combo_kernel_peak_memory_pct_threshold": None,
        }
    )
    @parametrize("key", ("combo_kernels", "max_autotune_pointwise"))
    @parametrize("parent_value", (False, True))
    @parametrize("nested_value", (False, True))
    def test_supported_nested_region_inductor_config(
        self, key, parent_value, nested_value
    ):
        """Check that region kernels follow the nested value and parent kernels the parent's, forward and backward."""
        nested_config = get_invoke_subgraph_compile_options(
            fw_inductor_config_patches={key: nested_value},
            bw_inductor_config_patches={key: nested_value},
        )

        # Independent pointwise ops on differently sized inputs, so that each
        # graph can group its two kernels into one combo kernel.
        @torch.compiler.nested_compile_region(options=nested_config)
        def region(x, y):
            return x.sin(), y.cos()

        def fn(x, y, a, b):
            return (*region(x, y), a.tan(), b.exp())

        inputs = [
            torch.randn(n, device=GPU_TYPE, requires_grad=True)
            for n in (1024, 512, 1024, 512)
        ]
        with torch.no_grad():
            expected = torch.stack([out.sum() for out in fn(*inputs)])

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        with torch._inductor.config.patch({key: parent_value}):
            result, codes = run_fw_bw_and_get_code(
                lambda: torch.stack([out.sum() for out in compiled(*inputs)])
            )

        self.assertEqual(result, expected)
        self.assertEqual(len(codes), 2)
        marker = (
            "'num_kernels': 2"
            if key == "combo_kernels"
            else "'max_autotune_pointwise': True"
        )
        fw_code, bw_code = codes
        for code, signature, enabled in (
            (fw_code, "def partitioned_fw_subgraph_0_0(", nested_value),
            (fw_code, "    def call(self, args):", parent_value),
            (bw_code, "def partitioned_bw_subgraph_0_0(", nested_value),
            (bw_code, "    def call(self, args):", parent_value),
        ):
            body = self._generated_fn_body(code, signature)
            kernel_metas = []
            for name in re.findall(r"(triton_\w+)\.run\(", body):
                pattern = rf"inductor_meta=\{{.*'kernel_name': '{name}'.*"
                match = re.search(pattern, code)
                self.assertIsNotNone(
                    match, f"no inductor_meta for {name} in {signature!r}"
                )
                kernel_metas.append(match[0])
            self.assertTrue(kernel_metas, f"no kernel launched in {signature!r}")
            self.assertEqual(
                any(marker in meta for meta in kernel_metas),
                enabled,
                f"{marker} in kernels launched by {signature!r}",
            )

    def test_nested_region_options_validate_direct_construction(self):
        with self.assertRaisesRegex(
            ValueError,
            "Inductor config key 'graph_partition' is not supported in forward",
        ):
            NestedCompileRegionOptions(
                inductor_config_patches={"graph_partition": True}
            )

    @parametrize("direction", ("forward", "backward"))
    def test_nested_region_options_freeze_config(self, direction):
        patches = {"fallback_by_default": True}
        field = (
            "inductor_config_patches"
            if direction == "forward"
            else "bw_inductor_config_patches"
        )
        nested_config = NestedCompileRegionOptions(**{field: patches})
        frozen_patches = getattr(nested_config, field)

        patches["fallback_by_default"] = False
        self.assertEqual(frozen_patches, {"fallback_by_default": True})
        with self.assertRaisesRegex(TypeError, "does not support mutation"):
            frozen_patches["fallback_by_default"] = False
        with self.assertRaisesRegex(
            FrozenInstanceError, f"cannot assign to field '{field}'"
        ):
            setattr(nested_config, field, {})

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    @torch._inductor.config.patch(fx_graph_cache=False, fx_graph_remote_cache=False)
    def test_nested_region_options_snapshot_lazy_backward(self):
        backward_patches = {}
        nested_config = get_invoke_subgraph_compile_options(
            bw_inductor_config_patches=backward_patches
        )
        pass_calls = []

        def forbidden_pass(graph):
            pass_calls.append(graph)

        @torch.compiler.nested_compile_region(options=nested_config)
        def region(x):
            return torch.sin(x)

        x = torch.randn(10, requires_grad=True)
        result = torch.compile(region, backend="inductor", fullgraph=True)(x)

        backward_patches["post_grad_custom_post_pass"] = forbidden_pass
        result.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertEqual(pass_calls, [])

    @torch._inductor.config.patch(
        freezing=True,
        fx_graph_cache=False,
        fx_graph_remote_cache=False,
        pre_grad_pass_timing="early",
    )
    def test_nested_region_options_snapshot_freezing_after_pre_grad(self):
        patches = {}
        nested_config = get_invoke_subgraph_compile_options(
            fw_inductor_config_patches=patches
        )
        pass_calls = []

        def forbidden_pass(graph):
            pass_calls.append(graph)

        def mutate_config(_graph):
            patches["post_grad_custom_post_pass"] = forbidden_pass

        @torch.compiler.nested_compile_region(options=nested_config)
        def region(x):
            return torch.sin(x)

        def fn(x):
            return region(torch.cos(x)) + 1

        x = torch.randn(10)
        expected = fn(x)
        with (
            torch.no_grad(),
            torch._inductor.config.patch(pre_grad_custom_pass=mutate_config),
        ):
            result = torch.compile(fn, backend="inductor", fullgraph=True)(x)
        self.assertEqual(result, expected)
        self.assertEqual(pass_calls, [])

    @requires_gpu_and_triton
    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    @torch._inductor.config.patch(
        {
            "fx_graph_cache": False,
            "fx_graph_remote_cache": False,
            "graph_partition": True,
            "triton.cudagraphs": False,
        }
    )
    @parametrize("parent_value", (False, True))
    @parametrize("nested_value", (False, True))
    def test_nested_region_inductor_config_loop_ordering_after_fusion(
        self, parent_value, nested_value
    ):
        """Check loop_ordering_after_fusion applies independently to nested and parent graphs."""
        from unittest.mock import patch

        import torch._inductor.scheduler as sched

        nested_config = get_invoke_subgraph_compile_options(
            fw_inductor_config_patches={"loop_ordering_after_fusion": nested_value},
            bw_inductor_config_patches={"loop_ordering_after_fusion": nested_value},
        )

        @torch.compiler.nested_compile_region(options=nested_config)
        def region(x):
            return (x.transpose(1, 2) * 2.0 + 1.0).relu()

        def fn(x):
            y = region(x)
            return (y.transpose(1, 2) * 3.0).sum(dim=-1)

        seen_values: list[bool] = []
        orig_merge_loops = sched.Scheduler.merge_loops

        def spy_merge_loops(sched_self):
            seen_values.append(bool(torch._inductor.config.loop_ordering_after_fusion))
            return orig_merge_loops(sched_self)

        x = torch.randn(4, 32, 64, device=GPU_TYPE, requires_grad=True)
        with torch.no_grad():
            expected = fn(x)

        with (
            torch._inductor.config.patch({"loop_ordering_after_fusion": parent_value}),
            patch.object(sched.Scheduler, "merge_loops", spy_merge_loops),
        ):
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            result = compiled(x)
            result.sum().backward()

        self.assertEqual(result, expected)
        self.assertIsNotNone(x.grad)
        self.assertIn(parent_value, seen_values)
        self.assertIn(nested_value, seen_values)
        if parent_value == nested_value:
            self.assertEqual(set(seen_values), {parent_value})
        else:
            self.assertEqual(set(seen_values), {False, True})


if __name__ == "__main__":
    run_tests()
