# Owner(s): ["module: inductor"]
import torch
from torch._inductor import config, metrics
from torch._inductor.codecache import FxGraphCachePickler, FxGraphHashDetails
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache, is_big_gpu, run_and_get_code
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipCPUIf,
)
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_GPU_AND_TRITON


def compile_and_count_kernels(fn, *args):
    torch._dynamo.reset()
    metrics.reset()
    with fresh_cache():
        out = torch.compile(fn)(*args)
    return out, metrics.generated_kernel_count


class NoFusionTests(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_pointwise_chain(self, device):
        def fn(x):
            return torch.relu(x * 2).sum(1)

        x = torch.randn(32, 64, device=device)
        _, fused = compile_and_count_kernels(fn, x)
        with config.patch(no_fusion=True):
            out, unfused = compile_and_count_kernels(fn, x)
        self.assertEqual(fused, 1)
        self.assertEqual(unfused, 3)
        self.assertEqual(out, fn(x))

    def test_mm_bias_activation(self, device):
        # The scale keeps the bias add from being folded into an addmm.
        def fn(x, w, b):
            return torch.relu((x @ w) * 2 + b)

        args = (
            torch.randn(64, 32, device=device),
            torch.randn(32, 16, device=device),
            torch.randn(16, device=device),
        )
        _, fused = compile_and_count_kernels(fn, *args)
        with config.patch(no_fusion=True):
            out, unfused = compile_and_count_kernels(fn, *args)
        # The pointwise ops after the extern mm share one kernel by default.
        self.assertEqual(fused, 1)
        self.assertEqual(unfused, 3)
        self.assertEqual(out, fn(*args))

    def test_numerics(self, device):
        def fn(x, y):
            a = torch.softmax(x * 0.5, dim=-1)
            b = torch.nn.functional.layer_norm(a + y, (x.shape[-1],))
            c = torch.nn.functional.gelu(b).sum(0, keepdim=True)
            return torch.cat([b.t().contiguous().t(), c - b.mean()], 0)

        args = (
            torch.randn(16, 32, device=device),
            torch.randn(16, 32, device=device),
        )
        with config.patch(no_fusion=True):
            out, _ = compile_and_count_kernels(fn, *args)
        self.assertEqual(out, fn(*args))

    @skipCPUIf(True, "Triton GEMM templates are GPU-only")
    @config.patch(max_autotune=True, max_autotune_gemm_backends="TRITON")
    def test_template_epilogue_not_fused(self, device):
        if not is_big_gpu():
            self.skipTest("Triton GEMM templates need a big GPU")

        def fn(x, w, b):
            return torch.relu(x @ w + b)

        args = (
            torch.randn(256, 256, device=device),
            torch.randn(256, 256, device=device),
            torch.randn(256, device=device),
        )

        def num_kernels():
            torch._dynamo.reset()
            with fresh_cache():
                _, codes = run_and_get_code(torch.compile(fn), *args)
            return sum(code.count("@triton.jit") for code in codes)

        # Fuse the epilogue without a benchmark comparison, so the baseline
        # doesn't depend on which kernel benchmarks faster.
        with config.patch(benchmark_template_fusion=False):
            fused = num_kernels()
        with config.patch(no_fusion=True):
            unfused = num_kernels()
        # The template kernel computes the bias add and the relu as its
        # epilogue without no_fusion; with no_fusion they are separate kernels.
        self.assertEqual(fused, 1)
        self.assertEqual(unfused, 3)


class NoFusionCacheKeyTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_cache_key(self):
        with config.patch(no_fusion=False):
            default = FxGraphHashDetails(None, [], {}, [])
        with config.patch(no_fusion=True):
            no_fusion = FxGraphHashDetails(None, [], {}, [])
        pickler = FxGraphCachePickler(torch.fx.GraphModule({}, torch.fx.Graph()))
        self.assertNotEqual(pickler.dumps(default), pickler.dumps(no_fusion))


instantiate_device_type_tests(NoFusionTests, globals(), allow_xpu=True)

if __name__ == "__main__":
    if HAS_CPU or HAS_GPU_AND_TRITON:
        run_tests()
