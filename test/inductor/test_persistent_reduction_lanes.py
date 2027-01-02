# Owner(s): ["module: inductor"]

import torch
import torch.nn.functional as F
from torch._higher_order_ops.inline_asm_elementwise import inline_asm_elementwise
from torch._inductor import config, metrics
from torch._inductor.choices import InductorChoices
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_device_type import (
    expectedFailureXPU,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._triton import has_triton_for_device


# The padded producer's rows are wider than its groups, so its write and the
# grouped read factor the same addresses differently. Ordinary fusion does not
# prove that, and the producer stays a separate kernel.
def rounded_groups(x, y, group):
    x = F.pad(x, (0, group))
    y = F.pad(y, (0, group))
    product = (x.float() * y.float()).to(torch.float16)
    value = (x + product).to(torch.bfloat16)
    return value.reshape(-1, group)


def stacked_lanes(x, y):
    value = rounded_groups(x, y, 32)
    maximum = value.float().abs().amax(-1)
    return torch.stack([maximum + value[:, lane].float() for lane in (0, 7, 31)], -1)


class TestPersistentReductionLanes(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        if not has_triton_for_device(self.device_type):
            self.skipTest(f"requires Triton on {self.device_type}")
        super().setUp()
        self.enterContext(
            config.patch(
                {
                    "emulate_precision_casts": True,
                    "loop_ordering_after_fusion": True,
                    "triton.nested_reduction": True,
                    "cat_fuse_computed_input_copies": True,
                    "triton.multi_kernel": 1,
                    "force_disable_caches": True,
                }
            )
        )

    def check(self, fn, device, group=32, reference=None, extra=(), kernels=1):
        x = torch.randn(37, 3 * group, device=device, dtype=torch.float16)
        inputs = (x, torch.randn_like(x), *extra)
        expected = (reference or fn)(*inputs)
        torch._dynamo.reset()
        metrics.reset()
        actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        source = "\n".join(sources)
        if kernels is not None:
            self.assertEqual(metrics.generated_kernel_count, kernels)
        if kernels == 1:
            self.assertEqual(source.count("tl.load("), 2)
        return source

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6638
    @parametrize("group,all_lanes", [(8, False), (64, False), (32, True)])
    def test_internal_rounded_source(self, device, group, all_lanes):
        def fn(x, y):
            value = rounded_groups(x, y, group)
            maximum = value.float().abs().amax(-1)
            if all_lanes:
                return tuple(maximum + lane.float() for lane in value.unbind(-1))
            return maximum + value[:, 0].float() + value[:, group - 1].float()

        source = self.check(fn, device, group, kernels=2)
        self.assertNotIn("for r0_offset", source)

    @parametrize("pointwise_cat", [False, True])
    def test_disjoint_stack_outputs(self, device, pointwise_cat):
        def fn(x, y):
            product = (x.float() * y.float()).to(torch.float16)
            value = (x + product).to(torch.bfloat16).reshape(-1, 32)
            maximum = value.float().abs().amax(-1)
            return torch.stack(
                [maximum + value[:, lane].float() for lane in range(0, 32, 2)], -1
            )

        limit = 16 if pointwise_cat else 0
        patches = {
            "max_complex_pointwise_cat_inputs": limit,
            "max_pointwise_cat_inputs": limit,
        }
        with config.patch(patches):
            self.check(fn, device)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6638
    def test_three_output_asm_stack(self, device):
        if torch.device(device).type == "xpu":
            add = "add (M1_NM, 32) ${}(0,0)<1> ${}(0,0)<1;1,0> $35(0,0)<1;1,0>"
            reg = "rw"
        elif torch.version.hip:
            add = "v_add_f32 ${}, ${}, $35"
            reg = "v"
        else:
            add = "add.f32 ${}, ${}, $35;"
            reg = "f"
        asm = "\n".join(
            add.format(output, 3 + lane) for output, lane in enumerate((0, 7, 31))
        )
        constraints = ",".join([f"=&{reg}"] * 3 + [reg] * 33)

        def fn(x, y):
            value = rounded_groups(x, y, 32).float()
            maximum = value.abs().amax(-1)
            words = inline_asm_elementwise(
                *value.unbind(-1),
                maximum,
                asm_str=asm,
                constraints=constraints,
                dtype=(torch.float32,) * 3,
            )
            return torch.stack(words, -1)

        self.check(fn, device, reference=stacked_lanes, kernels=2)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6638
    def test_concat_destination_reader_is_separate(self, device):
        def fn(x, y):
            packed = stacked_lanes(x, y)
            return packed, packed[:, 0] + packed[:, 1]

        self.check(fn, device, kernels=3)
        self.assertEqual(metrics.codegen_nested_reduction, 1)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6638
    def test_concat_with_foreign_column(self, device):
        # Only one column of the stack is a lane epilogue; the other column is
        # written by an unrelated reduction.
        def fn(x, y, z):
            value = rounded_groups(x, y, 32)
            maximum = value.float().abs().amax(-1)
            return torch.stack((maximum + value[:, 0].float(), z.amax(-1)), -1)

        z = torch.randn(148, 8, device=device)
        self.check(fn, device, extra=(z,), kernels=None)
        self.assertEqual(metrics.codegen_nested_reduction, 1)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6638
    def test_source_mutation_preserves_versions(self, device):
        def fn(x, y):
            maximum = x.float().abs().amax(-1)
            x.add_(y)
            return maximum + x[:, 0].float() + x[:, 31].float()

        x = torch.randn(37, 32, device=device, dtype=torch.float16)
        y = torch.randn_like(x)
        expected_x = x.clone()
        expected = fn(expected_x, y)
        actual_x = x.clone()
        torch._dynamo.reset()
        actual = torch.compile(fn, fullgraph=True)(actual_x, y)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(actual_x, expected_x, atol=0, rtol=0)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6638
    @parametrize("disable_config", [False, True])
    def test_forced_looped_falls_back(self, device, disable_config):
        class LoopedChoices(InductorChoices):
            @staticmethod
            def should_use_persistent_reduction(features, cooperative_reduction):
                return False

        def fn(x, y):
            value = rounded_groups(x, y, 32)
            return value.float().abs().amax(-1) + value[:, 7].float()

        choices = InductorChoices() if disable_config else LoopedChoices()
        with (
            config.patch({"triton.persistent_reductions": not disable_config}),
            V.set_choices_handler(choices),
        ):
            self.check(fn, device, kernels=None)
        self.assertEqual(metrics.codegen_nested_reduction, 0)

    @config.patch({"triton.multi_kernel": 0})
    def test_declined_persistence_keeps_stored_source_separate(self, device):
        # The transposed read makes the hint non-INNER, so the backend declines
        # a persistent kernel for 128 lanes. The stored value then cannot be
        # read at a lane by the kernel that stores it.
        def fn(x, z):
            value = (x.float() * z.t().float()).to(torch.bfloat16)
            return value, value.float().abs().amax(-1) + value[:, 7].float()

        x = torch.randn(256, 128, device=device)
        z = torch.randn(128, 256, device=device)
        expected = fn(x, z)
        torch._dynamo.reset()
        metrics.reset()
        actual = torch.compile(fn, fullgraph=True)(x, z)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(metrics.generated_kernel_count, 2)

    def test_looped_consumer_keeps_persistent_lane_group(self, device):
        # Alone, out2 plans as a looped stage over x. Joining it to the
        # persistent {w, maximum, out1} group would demote out1's lane read of w.
        def fn(x, y):
            x = x.view(-1, 32)
            w = (x - y.view(-1, 32)).to(torch.bfloat16)
            maximum = (w.float().abs() + x.abs()).amax(-1)
            out1 = maximum + w[:, 7].float()
            out2 = x[:, 0::2] + x[:, 1::2] + maximum[:, None]
            return w, out1, out2

        self.check(fn, device, kernels=2)
        self.assertEqual(metrics.codegen_nested_reduction, 1)

    def test_reduction_pair_keeps_persistent_lane_group(self, device):
        # Merging {v, a1, out1} with the looped sub-parent group {a2, out2} as a
        # reduction pair would re-plan both as looped and demote out1's lane read.
        def fn(x, y, z):
            v = (x * y).to(torch.bfloat16)
            a1 = v.float().abs().amax(-1)
            a2 = z.abs().amax(-1)
            out2 = z[:, 0::2] + z[:, 1::2] + a2[:, None] + a1[:, None]
            return v, a1 + v[:, 7].float(), out2

        inputs = [torch.randn(256, 32, device=device) for _ in range(3)]
        expected = fn(*inputs)
        torch._dynamo.reset()
        metrics.reset()
        actual = torch.compile(fn, fullgraph=True)(*inputs)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(metrics.codegen_nested_reduction, 2)

    def test_upstream_cpu_reduction(self, device):
        def fn(weight, x, y):
            scale = weight.sum(1).to(device)
            value = (x * y * scale[:, None]).to(torch.bfloat16)
            return value, value.float().abs().amax(-1) + value[:, 7].float()

        weight = torch.randint(-4, 5, (256, 32)).float()
        inputs = [torch.randn(256, 32, device=device) for _ in range(2)]
        torch._dynamo.reset()
        metrics.reset()
        actual = torch.compile(fn, fullgraph=True)(weight, *inputs)
        self.assertEqual(actual, fn(weight, *inputs), atol=0, rtol=0)
        self.assertEqual(metrics.codegen_nested_reduction, 1)

    def test_single_group_is_not_forwarded(self, device):
        def fn(x):
            value = (x.float() * 1.5).to(torch.bfloat16).view(-1, 32)
            return value.float().abs().amax(-1) + value[:, 0].float()

        x = torch.randn(1, 32, device=device)
        expected = fn(x)
        torch._dynamo.reset()
        metrics.reset()
        actual = torch.compile(fn, fullgraph=True)(x)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(metrics.codegen_nested_reduction, 0)

    # Multi-kernel with a dynamic reduction size fails upstream independently.
    @config.patch({"triton.multi_kernel": 0})
    def test_dynamic_group_count(self, device):
        # Recompiling at one group per row specializes the group count to 1
        # while the frame keeps it symbolic.
        def fn(x, y):
            value = (x + (x.float() * y.float()).half()).float()
            groups = value.view(x.shape[0], -1, 32)
            return value, groups[..., 17] - groups.amin(-1)

        compiled = torch.compile(fn, fullgraph=True)
        for groups in (8, 1):
            x = torch.randn(6, groups * 32, device=device).half()
            y = torch.randn_like(x)
            torch._dynamo.mark_dynamic(x, 1)
            torch._dynamo.maybe_mark_dynamic(y, 1)
            self.assertEqual(compiled(x, y), fn(x, y), atol=0, rtol=0)

    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/6638
    @parametrize("group", [31, 32])
    def test_cross_row_lane_is_not_forwarded(self, device, group):
        def fn(x, y):
            value = rounded_groups(x, y, group)
            shifted = torch.roll(value, shifts=1, dims=0)
            return value.float().abs().amax(-1) + shifted[:, 0].float()

        self.check(fn, device, group, kernels=None)
        self.assertEqual(metrics.codegen_nested_reduction, 0)

    @config.patch(comprehensive_padding=True, realize_opcount_threshold=1)
    def test_transposed_internal_read_is_not_forwarded(self, device):
        # Padding keeps two loop vars in the write of v, so the transposed read
        # matches it after stride-order normalization but not in loop order.
        def chain(t):
            for _ in range(12):
                t = t * 1.0001 + 0.5
            return t

        def fn(x):
            v = chain(x)
            w = chain(v.permute(1, 2, 0)).contiguous()
            return w.abs().amax(-1) + w[..., 3], w, v * 2

        x = torch.randn(8, 129, 8, device=device)
        self.assertEqual(torch.compile(fn, fullgraph=True)(x), fn(x))


instantiate_device_type_tests(
    TestPersistentReductionLanes, globals(), except_for="cpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
