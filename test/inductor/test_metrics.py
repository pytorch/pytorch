# Owner(s): ["module: inductor"]
import os
import tempfile
from unittest import mock

import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo import utils as dynamo_utils
from torch._inductor import config, metrics
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import collect_defined_kernels
from torch._inductor.wrapper_benchmark import get_kernel_category_by_source_code
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import HardwareClassification, IS_WINDOWS
from torch.utils._triton import has_triton


example_kernel = """
@triton_heuristics.reduction(
    size_hints=[1024, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={
        'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'rnumel': 'i32'},
        'device': 0,
        'device_type': 'GPU_TYPE',
        'constants': {},
        'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={
        'autotune_hints': set(),
        'kernel_name': 'triton_red_fused_add_sum_2',
        'mutated_arg_names': ['in_out_ptr0'],
        'no_x_dim': False,
        'kernel_num_gb': 0.0083968
    }
)
@triton.jit
def triton_red_fused_add_sum_2(in_out_ptr0, in_ptr0, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 1024
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp2 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, RBLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(rmask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp4 = tl.load(in_out_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tmp4 + tmp2
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp5, xmask)
"""


def get_new_kernel(device):
    device_type = torch.device(device).type
    new_kernel = example_kernel.replace("GPU_TYPE", device_type)
    return new_kernel


class TestMetrics(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_parse_proper_kernel_fn_code(self, device):
        new_kernel = get_new_kernel(device)
        proper_kernel_fn_code = metrics._parse_proper_kernel_fn_code(new_kernel)
        if not proper_kernel_fn_code.startswith("def "):
            raise AssertionError

    def test_count_args(self, device):
        new_kernel = get_new_kernel(device)
        proper_kernel_fn_code = metrics._parse_proper_kernel_fn_code(new_kernel)
        self.assertEqual(6, metrics._count_args(proper_kernel_fn_code))

    def test_count_pattern(self, device):
        new_kernel = get_new_kernel(device)
        proper_kernel_fn_code = metrics._parse_proper_kernel_fn_code(new_kernel)
        self.assertEqual(2, metrics._count_pattern(proper_kernel_fn_code, "tl.load"))
        self.assertEqual(1, metrics._count_pattern(proper_kernel_fn_code, "tl.store"))
        self.assertEqual(1, metrics._count_pattern(proper_kernel_fn_code, "for "))

    def test_parse_reduction_hint(self, device):
        new_kernel = get_new_kernel(device)
        kernel_category = get_kernel_category_by_source_code(new_kernel)
        self.assertEqual("reduction", kernel_category)
        self.assertEqual(
            "INNER", metrics._parse_reduction_hint(kernel_category, new_kernel)
        )

    @config.patch("fx_graph_remote_cache", False)
    @config.patch("partitioned_scatter_enabled", False)
    def test_atomic_add(self, device):
        @torch.compile
        def f(lhs, index, rhs):
            return lhs.index_put_([index], rhs, accumulate=True)

        lhs = torch.randn(1024, device=device)
        index = torch.randint(0, 1024, [32], device=device, dtype=torch.int32)
        rhs = torch.randn(32, device=device)

        kernel_list = []
        with collect_defined_kernels(kernel_list):
            f(lhs, index, rhs)

        self.assertEqual(len(kernel_list), 1)
        kernel_code = kernel_list[0]
        self.assertEqual(metrics._count_pattern(kernel_code, "tl.atomic_add"), 1)

    @largeTensorTest(25e7 * 2 * 4, inductor=True)
    @config.patch("fx_graph_remote_cache", False)
    @config.patch("benchmark_kernel", True)
    def test_kernel_args_num_gb(self, device):
        @torch.compile
        def f(x):
            return x + 1

        x = torch.randn(int(25e7), device=device)
        kernel_list = []
        with collect_defined_kernels(kernel_list):
            f(x)

        self.assertEqual(len(kernel_list), 1)
        kernel_code = kernel_list[0]
        self.assertEqual(
            metrics._parse_kernel_args_num_gb(kernel_code, "pointwise"), 2.0
        )

    def _assert_autotune_buckets_partition(self, event, expected_nonzero):
        buckets = {
            "template": event.compile_time_autotune_template_time_us,
            "combo": event.compile_time_autotune_combo_time_us,
            "fusion": event.compile_time_autotune_fusion_time_us,
            "triton": event.compile_time_autotune_triton_time_us,
        }
        for name, val in buckets.items():
            if name in expected_nonzero:
                self.assertIsNotNone(val, f"Expected {name} bucket to be populated")
                self.assertGreater(val, 0, f"Expected {name} bucket > 0")
            else:
                self.assertIsNone(val, f"Expected {name} bucket to be None, got {val}")
        total = sum(v for v in buckets.values() if v is not None)
        if expected_nonzero:
            self.assertEqual(event.compile_time_autotune_time_us, total)
        else:
            self.assertIsNone(event.compile_time_autotune_time_us)

    @dynamo_config.patch({"log_compilation_metrics": True})
    @config.patch(
        {
            "force_disable_caches": True,
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON,ATEN",
            "benchmark_fusion": False,
            "combo_kernels": False,
            "triton.autotune_at_compile_time": False,
        }
    )
    def test_template_gemm_autotune_telemetry(self, device):
        class LinearBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(256, 256, bias=False)

            def forward(self, x):
                return self.fc(x)

        model = LinearBlock().to(device=device, dtype=torch.float16)
        x = torch.randn(256, 256, device=device, dtype=torch.float16)
        eager_out = model(x)

        torch._dynamo.reset()
        dynamo_utils.compilation_time_metrics.clear()
        compilation_events = []

        with mock.patch(
            "torch._dynamo.utils.log_compilation_event",
            side_effect=compilation_events.append,
        ):
            compiled_out = torch.compile(model)(x)

        self.assertEqual(compiled_out, eager_out)
        compile_events = [e for e in compilation_events if not e.is_runtime]
        self.assertEqual(len(compile_events), 1)
        compile_event = compile_events[0]
        self.assertIsNone(compile_event.runtime_triton_autotune_time_us)
        self._assert_autotune_buckets_partition(compile_event, {"template"})

    @dynamo_config.patch({"log_compilation_metrics": True})
    @config.patch(
        {
            "force_disable_caches": True,
            "combo_kernels": True,
            "benchmark_combo_kernel": True,
            "combo_kernels_autotune": 1,
            "max_autotune_pointwise": True,
        }
    )
    def test_combo_kernel_benchmark_autotune_telemetry(self, device):
        class ParallelBranches(torch.nn.Module):
            def forward(self, a, b, c):
                return (
                    torch.relu(a * 2.0 + 1.0),
                    torch.sin(b) + b * 0.5,
                    torch.cos(c) - c * 0.25,
                )

        model = ParallelBranches().to(device)
        inputs = (
            torch.randn(2048, 256, device=device),
            torch.randn(2048, 256, device=device),
            torch.randn(2048, 256, device=device),
        )
        eager_out = model(*inputs)

        torch._dynamo.reset()
        dynamo_utils.compilation_time_metrics.clear()
        compilation_events = []
        compile_time_metrics_snapshot = {}
        pt2_events = []

        def record_compilation_event(event):
            compilation_events.append(event)
            if not event.is_runtime:
                compile_time_metrics_snapshot.update(
                    {
                        k: list(v)
                        for k, v in dynamo_utils.compilation_time_metrics.items()
                    }
                )

        def record_pt2_event(event, *args, **kwargs):
            pt2_events.append(event)

        with (
            mock.patch(
                "torch._dynamo.utils.log_compilation_event",
                side_effect=record_compilation_event,
            ),
            mock.patch(
                "torch._dynamo.utils.log_chromium_event_internal",
                side_effect=record_pt2_event,
            ),
        ):
            compiled = torch.compile(model)
            compiled_out = compiled(*inputs)

        pt2_event_names = [e["name"] for e in pt2_events]
        self.assertEqual(compiled_out, eager_out)
        self.assertIn("speedup_by_combo_kernel", compile_time_metrics_snapshot)
        self.assertIn("benchmark_combo_kernel", compile_time_metrics_snapshot)
        self.assertIn("benchmark_codegened_module", compile_time_metrics_snapshot)
        self.assertIn("speedup_by_combo_kernel", pt2_event_names)
        self.assertIn("benchmark_combo_kernel", pt2_event_names)
        self.assertIn("benchmark_codegened_module", pt2_event_names)
        for event in pt2_events:
            if event["name"] == "benchmark_codegened_module":
                self.assertEqual(
                    event["args"].get("dynamo_compile_subcolumn_us"),
                    "compile_time_autotune_combo_time_us",
                )

        compile_events = [e for e in compilation_events if not e.is_runtime]
        self.assertEqual(len(compile_events), 1)
        compile_event = compile_events[0]
        self._assert_autotune_buckets_partition(compile_event, {"combo"})
        self.assertIsNone(compile_event.runtime_triton_autotune_time_us)
        self.assertLessEqual(
            compile_event.compile_time_autotune_time_us,
            compile_event.inductor_cumulative_compile_time_us,
        )

        # Verify nested CachingAutotuner and subkernel spans did not double-count
        # into compile_time_autotune_time_us or leak into fusion/triton.
        outer_keys = (
            "speedup_by_combo_kernel",
            "combo_subkernel_compile_time_autotune",
        )
        outer_durations = [
            t for k in outer_keys for t in compile_time_metrics_snapshot.get(k, [])
        ]
        outer_us = sum(int(t * 1e6) for t in outer_durations)
        inner_us = sum(
            int(t * 1e6)
            for t in compile_time_metrics_snapshot.get(
                "CachingAutotuner.benchmark_all_configs", []
            )
        )
        self.assertGreater(inner_us, 0)
        self.assertLessEqual(
            abs(compile_event.compile_time_autotune_time_us - outer_us),
            len(outer_durations) + 10,
        )
        self.assertLess(
            compile_event.compile_time_autotune_time_us, outer_us + inner_us
        )

    @dynamo_config.patch({"log_compilation_metrics": True})
    @config.patch(
        {
            "force_disable_caches": True,
            "benchmark_fusion": True,
            "max_autotune_pointwise": True,
        }
    )
    def test_benchmark_fusion_autotune_telemetry(self, device):
        class FusibleNorm(torch.nn.Module):
            def forward(self, x):
                y = x.relu() + 1.0
                mean = y.mean(dim=-1, keepdim=True)
                diff = y - mean
                var = (diff * diff).mean(dim=-1, keepdim=True)
                return diff * torch.rsqrt(var + 1e-5)

        model = FusibleNorm().to(device)
        x = torch.randn(512, 1024, device=device)
        eager_out = model(x)

        torch._dynamo.reset()
        dynamo_utils.compilation_time_metrics.clear()
        compilation_events = []
        compile_time_metrics_snapshot = {}
        pt2_events = []

        def record_compilation_event(event):
            compilation_events.append(event)
            if not event.is_runtime:
                compile_time_metrics_snapshot.update(
                    {
                        k: list(v)
                        for k, v in dynamo_utils.compilation_time_metrics.items()
                    }
                )

        def record_pt2_event(event, *args, **kwargs):
            pt2_events.append(event)

        with (
            mock.patch(
                "torch._dynamo.utils.log_compilation_event",
                side_effect=record_compilation_event,
            ),
            mock.patch(
                "torch._dynamo.utils.log_chromium_event_internal",
                side_effect=record_pt2_event,
            ),
        ):
            compiled = torch.compile(model)
            compiled_out = compiled(x)

        pt2_event_names = [e["name"] for e in pt2_events]
        self.assertEqual(compiled_out, eager_out)
        self.assertIn("benchmark_codegened_module", compile_time_metrics_snapshot)
        self.assertIn("benchmark_codegened_module", pt2_event_names)
        for event in pt2_events:
            if event["name"] == "benchmark_codegened_module":
                self.assertEqual(
                    event["args"].get("dynamo_compile_subcolumn_us"),
                    "compile_time_autotune_fusion_time_us",
                )

        compile_events = [e for e in compilation_events if not e.is_runtime]
        self.assertEqual(len(compile_events), 1)
        compile_event = compile_events[0]
        self._assert_autotune_buckets_partition(compile_event, {"fusion"})
        self.assertIsNone(compile_event.runtime_triton_autotune_time_us)
        self.assertLessEqual(
            compile_event.compile_time_autotune_time_us,
            compile_event.inductor_cumulative_compile_time_us,
        )

        outer_keys = (
            "compile_benchmark_kernel",
            "benchmark_kernel_precompiling",
            "benchmark_codegened_module",
            "benchmark_fused_nodes",
        )
        outer_durations = [
            t for k in outer_keys for t in compile_time_metrics_snapshot.get(k, [])
        ]
        outer_us = sum(int(t * 1e6) for t in outer_durations)
        inner_us = sum(
            int(t * 1e6)
            for t in compile_time_metrics_snapshot.get(
                "CachingAutotuner.benchmark_all_configs", []
            )
        )
        self.assertGreater(inner_us, 0)
        self.assertLessEqual(
            abs(compile_event.compile_time_autotune_time_us - outer_us),
            len(outer_durations) + 10,
        )
        self.assertLess(
            compile_event.compile_time_autotune_time_us, outer_us + inner_us
        )

    @dynamo_config.patch({"log_compilation_metrics": True})
    def test_compile_time_vs_runtime_triton_autotune_telemetry(self, device):
        class ReductionBlock(torch.nn.Module):
            def forward(self, x):
                return (x.sin() * 2.0 + 1.0).sum(dim=-1)

        model = ReductionBlock().to(device)
        x = torch.randn(1024, 2048, device=device)
        eager_out = model(x)

        # 1) torch.compile with compile-time Triton autotuning + coordesc.
        torch._dynamo.reset()
        dynamo_utils.compilation_time_metrics.clear()
        events = []
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": tmpdir}),
            config.patch(
                {
                    "fx_graph_cache": False,
                    "fx_graph_remote_cache": False,
                    "autotune_local_cache": True,
                    "autotune_remote_cache": False,
                    "max_autotune_pointwise": True,
                    "coordinate_descent_tuning": True,
                    "triton.autotune_at_compile_time": True,
                }
            ),
            mock.patch(
                "torch._dynamo.utils.log_compilation_event",
                side_effect=events.append,
            ),
        ):
            compiled_out = torch.compile(model)(x)

        self.assertEqual(compiled_out, eager_out)
        self.assertIn(
            "CachingAutotuner.benchmark_all_configs",
            dynamo_utils.compilation_time_metrics,
        )
        self.assertIn(
            "CachingAutotuner.coordinate_descent_tuning",
            dynamo_utils.compilation_time_metrics,
        )
        compile_events = [e for e in events if not e.is_runtime]
        runtime_events = [e for e in events if e.is_runtime]
        self.assertEqual(len(compile_events), 1)
        expected_compile_us = sum(
            int(t * 1e6)
            for k in (
                "CachingAutotuner.benchmark_all_configs",
                "CachingAutotuner.coordinate_descent_tuning",
            )
            for t in dynamo_utils.compilation_time_metrics[k]
        )
        self._assert_autotune_buckets_partition(compile_events[0], {"triton"})
        self.assertLessEqual(
            abs(compile_events[0].compile_time_autotune_time_us - expected_compile_us),
            10,
        )
        self.assertIsNone(compile_events[0].runtime_triton_autotune_time_us)
        for rt_event in runtime_events:
            self.assertIsNone(rt_event.runtime_triton_autotune_time_us)

        # 2) AOTInductor compile-time autotuning via default non-strict export.
        if not IS_WINDOWS:
            torch._dynamo.reset()
            dynamo_utils.compilation_time_metrics.clear()
            aoti_events = []
            ep = torch.export.export(model, (x,))
            with (
                tempfile.TemporaryDirectory() as tmpdir,
                mock.patch(
                    "torch._dynamo.utils.log_compilation_event",
                    side_effect=aoti_events.append,
                ),
            ):
                pkg_path = torch._inductor.aoti_compile_and_package(
                    ep,
                    package_path=os.path.join(tmpdir, "model.pt2"),
                    inductor_configs={
                        "force_disable_caches": True,
                        "max_autotune_pointwise": True,
                        "coordinate_descent_tuning": True,
                        "triton.autotune_at_compile_time": True,
                    },
                )
                aoti_out = torch._inductor.aoti_load_package(pkg_path)(x)

            self.assertEqual(aoti_out, eager_out)
            aoti_compile_events = [e for e in aoti_events if not e.is_runtime]
            self.assertEqual(len(aoti_compile_events), 1)
            self._assert_autotune_buckets_partition(aoti_compile_events[0], {"triton"})
            self.assertIsNone(aoti_compile_events[0].runtime_triton_autotune_time_us)

        # 3) Genuine runtime JIT autotuning outside CompileContext/MetricsContext.
        torch._dynamo.reset()
        dynamo_utils.compilation_time_metrics.clear()
        jit_events = []
        with (
            config.patch(
                {
                    "force_disable_caches": True,
                    "max_autotune_pointwise": True,
                    "coordinate_descent_tuning": True,
                    "triton.autotune_at_compile_time": False,
                }
            ),
            mock.patch(
                "torch._dynamo.utils.log_compilation_event",
                side_effect=jit_events.append,
            ),
        ):
            jit_out = torch.compile(model)(x)

        self.assertEqual(jit_out, eager_out)
        jit_compile_events = [e for e in jit_events if not e.is_runtime]
        jit_runtime_events = [e for e in jit_events if e.is_runtime]
        self.assertEqual(len(jit_compile_events), 1)
        self.assertIsNone(jit_compile_events[0].runtime_triton_autotune_time_us)
        self._assert_autotune_buckets_partition(jit_compile_events[0], set())
        self.assertTrue(
            any(
                e.runtime_triton_autotune_time_us is not None
                and e.runtime_triton_autotune_time_us > 0
                and e.compile_time_autotune_time_us is None
                and e.compile_time_autotune_template_time_us is None
                and e.compile_time_autotune_combo_time_us is None
                and e.compile_time_autotune_fusion_time_us is None
                and e.compile_time_autotune_triton_time_us is None
                for e in jit_runtime_events
            ),
            f"Expected runtime_triton_autotune_time_us > 0 in {jit_runtime_events}",
        )

    @dynamo_config.patch({"log_compilation_metrics": True})
    @config.patch(
        {
            "force_disable_caches": True,
            "combo_kernels": True,
            "benchmark_combo_kernel": False,
            "combo_kernels_autotune": 1,
            "combo_kernel_per_subkernel_blocks": True,
            "combo_kernel_compile_time_autotune": True,
            "max_autotune_pointwise": True,
        }
    )
    def test_combo_subkernel_compile_time_autotune_telemetry(self, device):
        class ParallelBranches(torch.nn.Module):
            def forward(self, a, b, c):
                return (
                    torch.relu(a * 2.0 + 1.0),
                    torch.sin(b) + b * 0.5,
                    torch.cos(c) - c * 0.25,
                )

        model = ParallelBranches().to(device)
        inputs = (
            torch.randn(2048, 256, device=device),
            torch.randn(2048, 256, device=device),
            torch.randn(2048, 256, device=device),
        )
        eager_out = model(*inputs)

        torch._dynamo.reset()
        dynamo_utils.compilation_time_metrics.clear()
        compilation_events = []
        compile_time_metrics_snapshot = {}
        pt2_event_names = []

        def record_compilation_event(event):
            compilation_events.append(event)
            if not event.is_runtime:
                compile_time_metrics_snapshot.update(
                    {
                        k: list(v)
                        for k, v in dynamo_utils.compilation_time_metrics.items()
                    }
                )

        def record_pt2_event(event, *args, **kwargs):
            pt2_event_names.append(event["name"])

        with (
            mock.patch(
                "torch._dynamo.utils.log_compilation_event",
                side_effect=record_compilation_event,
            ),
            mock.patch(
                "torch._dynamo.utils.log_chromium_event_internal",
                side_effect=record_pt2_event,
            ),
        ):
            compiled_out = torch.compile(model)(*inputs)

        self.assertEqual(compiled_out, eager_out)
        self.assertIn(
            "combo_subkernel_compile_time_autotune",
            compile_time_metrics_snapshot,
        )
        self.assertIn("combo_subkernel_compile_time_autotune", pt2_event_names)
        compile_events = [e for e in compilation_events if not e.is_runtime]
        self.assertEqual(len(compile_events), 1)
        compile_event = compile_events[0]
        self._assert_autotune_buckets_partition(compile_event, {"combo"})
        self.assertIsNone(compile_event.runtime_triton_autotune_time_us)
        self.assertLessEqual(
            compile_event.compile_time_autotune_time_us,
            compile_event.inductor_cumulative_compile_time_us,
        )

        outer_durations = compile_time_metrics_snapshot[
            "combo_subkernel_compile_time_autotune"
        ]
        outer_us = sum(int(t * 1e6) for t in outer_durations)
        inner_us = sum(
            int(t * 1e6)
            for t in compile_time_metrics_snapshot.get(
                "CachingAutotuner.benchmark_all_configs", []
            )
        )
        self.assertGreater(inner_us, 0)
        self.assertLessEqual(
            abs(compile_event.compile_time_autotune_time_us - outer_us),
            len(outer_durations) + 10,
        )
        self.assertLess(
            compile_event.compile_time_autotune_time_us, outer_us + inner_us
        )

    @dynamo_config.patch({"log_compilation_metrics": True})
    @config.patch(
        {
            "force_disable_caches": True,
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON,ATEN",
            "benchmark_fusion": True,
            "combo_kernels": True,
            "benchmark_combo_kernel": True,
            "combo_kernels_autotune": 1,
            "triton.autotune_at_compile_time": True,
        }
    )
    def test_multi_category_compile_time_autotune_partition(self, device):
        class MixedCategories(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(256, 256, bias=False)

            def forward(self, x, a, b, c):
                gemm = self.fc(x)
                y = gemm.float().relu() + 1.0
                mean = y.mean(dim=-1, keepdim=True)
                diff = y - mean
                norm = diff * torch.rsqrt(
                    (diff * diff).mean(dim=-1, keepdim=True) + 1e-5
                )
                return (
                    norm,
                    torch.relu(a * 2.0 + 1.0),
                    torch.sin(b) + b * 0.5,
                    torch.cos(c) - c * 0.25,
                )

        model = MixedCategories().to(device)
        model.fc = model.fc.to(dtype=torch.float16)
        inputs = (
            torch.randn(256, 256, device=device, dtype=torch.float16),
            torch.randn(2048, 256, device=device),
            torch.randn(2048, 256, device=device),
            torch.randn(2048, 256, device=device),
        )
        eager_out = model(*inputs)

        torch._dynamo.reset()
        dynamo_utils.compilation_time_metrics.clear()
        compilation_events = []

        with mock.patch(
            "torch._dynamo.utils.log_compilation_event",
            side_effect=compilation_events.append,
        ):
            compiled_out = torch.compile(model)(*inputs)

        self.assertEqual(compiled_out, eager_out)
        compile_events = [e for e in compilation_events if not e.is_runtime]
        self.assertEqual(len(compile_events), 1)
        compile_event = compile_events[0]
        self.assertIsNone(compile_event.runtime_triton_autotune_time_us)
        self._assert_autotune_buckets_partition(
            compile_event, {"template", "combo", "fusion", "triton"}
        )


instantiate_device_type_tests(TestMetrics, globals(), except_for="cpu", allow_xpu=True)


if __name__ == "__main__":
    if has_triton():
        run_tests()
