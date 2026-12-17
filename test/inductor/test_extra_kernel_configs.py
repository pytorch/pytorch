# Owner(s): ["module: inductor"]
import torch
from torch._inductor import config
from torch._inductor.choices import InductorChoices
from torch._inductor.kernel_configs import (
    KERNEL_CONFIG_API_VERSION,
    kernel_config_rules,
    KernelConfig,
    KernelDescriptor,
    KernelKind,
)
from torch._inductor.runtime import triton_heuristics
from torch._inductor.runtime.hints import DeviceProperties, ReductionHint, TileHint
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils._triton import has_triton_for_device


REDUCTION_INNER_RULE = {
    "kind": "REDUCTION",
    "hint": "INNER",
    "configs": [{"block": {"x": 1, "r0_": 4096}, "num_warps": 16}],
}

H100 = DeviceProperties(
    type="cuda", index=0, multi_processor_count=132, cc=90, major=9, warp_size=32
)
MI350 = DeviceProperties(
    type="hip", index=0, multi_processor_count=256, cc="gfx950", major=9, warp_size=64
)


def inner_reduction(device, size_hints=None):
    return KernelDescriptor(
        kind=KernelKind.REDUCTION,
        hint=ReductionHint.INNER,
        size_hints=size_hints or {"x": 1024, "r0_": 2048},
        device=device,
        num_loads=1,
        num_stores=1,
        num_reductions=1,
    )


class RecordingChoices(InductorChoices):
    kernel_config_api_version = KERNEL_CONFIG_API_VERSION

    def __init__(self, configs=()):
        super().__init__()
        self.configs = configs
        self.kernels = []

    def extra_kernel_configs(self, kernel):
        self.kernels.append(kernel)
        return [c for c in self.configs if frozenset(c.block) == kernel.block_prefixes]


def rules(*entries, version=KERNEL_CONFIG_API_VERSION):
    return {"version": version, "rules": list(entries)}


class TestKernelConfigRules(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_parse(self):
        (rule,) = kernel_config_rules(
            rules({**REDUCTION_INNER_RULE, "device_cc": [103]})
        )
        self.assertEqual(rule.kind, KernelKind.REDUCTION)
        self.assertEqual(rule.hint, ReductionHint.INNER)
        self.assertEqual(rule.device_cc, (103,))
        self.assertEqual(
            rule.configs, (KernelConfig({"x": 1, "r0_": 4096}, num_warps=16),)
        )

        (rule,) = kernel_config_rules(rules({**REDUCTION_INNER_RULE, "replace": True}))
        self.assertEqual(
            rule.configs,
            (KernelConfig({"x": 1, "r0_": 4096}, num_warps=16, replace=True),),
        )

        (rule,) = kernel_config_rules(
            rules({"kind": "POINTWISE", "hint": "SQUARE", "ndim": 2, "configs": []})
        )
        self.assertEqual(rule.hint, TileHint.SQUARE)

        rocm_config = {"block": {"x": 1024}, "num_warps": 4, "waves_per_eu": 2}
        (rule,) = kernel_config_rules(
            rules({"kind": "POINTWISE", "configs": [rocm_config]})
        )
        self.assertEqual(
            rule.configs, (KernelConfig({"x": 1024}, num_warps=4, waves_per_eu=2),)
        )

    def test_parse_errors(self):
        with self.assertRaises(KeyError):
            kernel_config_rules(rules({**REDUCTION_INNER_RULE, "kind": "reduction"}))
        with self.assertRaisesRegex(ValueError, "unknown kernel config rule fields"):
            kernel_config_rules(
                rules({**REDUCTION_INNER_RULE, "heuristic": "reduction"})
            )
        with self.assertRaisesRegex(ValueError, "power of 2"):
            KernelConfig({"x": 3}, num_warps=4)
        with self.assertRaisesRegex(ValueError, "num_warps"):
            KernelConfig({"x": 1}, num_warps=64)
        with self.assertRaisesRegex(ValueError, "unknown block prefix"):
            KernelConfig({"z": 1}, num_warps=4)
        with self.assertRaisesRegex(ValueError, "waves_per_eu"):
            KernelConfig({"x": 1}, num_warps=4, waves_per_eu=-1)
        with self.assertRaisesRegex(ValueError, "unknown kernel config fields"):
            misspelled = {"block": {"x": 1, "r0_": 4096}, "num_warp": 16}
            kernel_config_rules(
                rules({**REDUCTION_INNER_RULE, "configs": [misspelled]})
            )
        with self.assertRaisesRegex(TypeError, "version"):
            kernel_config_rules([REDUCTION_INNER_RULE])
        # DeviceProperties.cc is an int on CUDA and an architecture name on ROCm.
        for device_cc in ("gfx950", 103, ["90"], [9.0], [True]):
            with self.assertRaisesRegex(TypeError, "device_cc must be a list"):
                kernel_config_rules(
                    rules({**REDUCTION_INNER_RULE, "device_cc": device_cc})
                )
        with self.assertRaisesRegex(TypeError, "replace must be a bool"):
            kernel_config_rules(rules({**REDUCTION_INNER_RULE, "replace": "true"}))

    def test_rocm_device_cc(self):
        (rule,) = kernel_config_rules(
            rules({**REDUCTION_INNER_RULE, "device_cc": ["gfx942", "gfx950"]})
        )
        self.assertEqual(rule.device_cc, ("gfx942", "gfx950"))
        self.assertTrue(rule.matches(inner_reduction(MI350)))
        self.assertFalse(rule.matches(inner_reduction(MI350._replace(cc="gfx90a"))))
        self.assertFalse(rule.matches(inner_reduction(H100)))

    def test_version_mismatch_ignores_rules(self):
        self.assertEqual(kernel_config_rules({}), ())
        old = rules(REDUCTION_INNER_RULE, version=KERNEL_CONFIG_API_VERSION - 1)
        with self.assertWarnsRegex(UserWarning, "kernel config API version is"):
            self.assertEqual(kernel_config_rules(old), ())


class TestKernelConfigHook(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        if not has_triton_for_device(self.device_type):
            self.skipTest("requires Triton on the test device")
        super().setUp()
        self.old_choices = V.choices

    def tearDown(self):
        V.set_choices_handler(self.old_choices)
        super().tearDown()

    def test_runtime_clamps_to_size_hints(self, device):
        device = DeviceProperties.create(torch.device(device))
        extra = [{"XBLOCK": 1, "R0_BLOCK": 4096, "num_warps": 16, "num_stages": 1}]
        configs = triton_heuristics.reduction(
            {"x": 1024, "r0_": 2048},
            reduction_hint=ReductionHint.INNER,
            triton_meta={"device": device, "signature": {}},
            inductor_meta={"extra_autotune_configs": extra},
            return_configs=True,
        )
        self.assertIn(
            ({"XBLOCK": 1, "R0_BLOCK": 2048}, 16),
            [(c.kwargs, c.num_warps) for c in configs],
        )

    def test_runtime_drops_unlaunchable(self, device):
        device = DeviceProperties.create(torch.device(device))
        too_big = {"XBLOCK": 1024, "R0_BLOCK": 4096, "num_warps": 8, "num_stages": 1}
        configs = triton_heuristics.reduction(
            {"x": 4096, "r0_": 4096},
            reduction_hint=ReductionHint.INNER,
            triton_meta={"device": device, "signature": {}},
            inductor_meta={"extra_autotune_configs": [too_big]},
            return_configs=True,
        )
        self.assertNotIn(
            {"XBLOCK": 1024, "R0_BLOCK": 4096}, [c.kwargs for c in configs]
        )

        z_grid = {
            "XBLOCK": 1,
            "YBLOCK": 1,
            "Z0_BLOCK": 1,
            "num_warps": 1,
            "num_stages": 1,
        }
        configs = triton_heuristics.pointwise(
            {"x": 4, "y": 4, "z0_": 1 << 18},
            triton_meta={"device": device, "signature": {}},
            inductor_meta={"extra_autotune_configs": [z_grid]},
            return_configs=True,
        )
        self.assertNotIn(
            {"XBLOCK": 1, "YBLOCK": 1, "Z0_BLOCK": 1}, [c.kwargs for c in configs]
        )

    def test_runtime_waves_per_eu(self, device):
        device = DeviceProperties.create(torch.device(device))
        extra = {
            "XBLOCK": 2,
            "R0_BLOCK": 512,
            "num_warps": 2,
            "num_stages": 1,
            "waves_per_eu": 2,
        }
        configs = triton_heuristics.reduction(
            {"x": 1024, "r0_": 2048},
            reduction_hint=ReductionHint.INNER,
            triton_meta={"device": device, "signature": {}},
            inductor_meta={"extra_autotune_configs": [extra]},
            return_configs=True,
        )
        (added,) = [
            c
            for c in configs
            if c.kwargs.get("XBLOCK") == 2 and c.kwargs.get("R0_BLOCK") == 512
        ]
        # Like the generated configs, waves_per_eu only reaches Triton on ROCm.
        self.assertEqual(
            added.kwargs.get("waves_per_eu"), 2 if torch.version.hip else None
        )

    def test_runtime_replace(self, device):
        device = DeviceProperties.create(torch.device(device))

        def configs(*extra, deterministic=False):
            result = triton_heuristics.reduction(
                {"x": 1024, "r0_": 2048},
                reduction_hint=ReductionHint.INNER,
                triton_meta={"device": device, "signature": {}},
                inductor_meta={
                    "extra_autotune_configs": list(extra),
                    "deterministic": deterministic,
                },
                return_configs=True,
            )
            return [(c.kwargs, c.num_warps) for c in result]

        small = {"XBLOCK": 2, "R0_BLOCK": 512, "num_warps": 2, "num_stages": 1}
        other = {"XBLOCK": 4, "R0_BLOCK": 256, "num_warps": 4, "num_stages": 1}
        too_big = {"XBLOCK": 1024, "R0_BLOCK": 4096, "num_warps": 8, "num_stages": 1}
        generated = configs()
        self.assertEqual(len(configs(small)), len(generated) + 1)
        replacing = {**small, "replace": True}
        self.assertEqual(
            configs(replacing, too_big), [({"XBLOCK": 2, "R0_BLOCK": 512}, 2)]
        )
        self.assertEqual(
            configs(replacing, other),
            [({"XBLOCK": 2, "R0_BLOCK": 512}, 2), ({"XBLOCK": 4, "R0_BLOCK": 256}, 4)],
        )
        # A replacing config that can't launch replaces nothing.
        self.assertEqual(configs({**too_big, "replace": True}, small), configs(small))
        self.assertEqual(configs({**too_big, "replace": True}), generated)
        self.assertEqual(
            configs(replacing, deterministic=True), configs(deterministic=True)
        )

    @config.patch(force_disable_caches=True)
    def test_config_rules_reach_kernel(self, device):
        x = torch.randn(512, 8192, device=device)
        with config.patch({"triton.extra_kernel_configs": rules(REDUCTION_INNER_RULE)}):
            out, (code,) = run_and_get_code(torch.compile(lambda x: x.sum(-1)), x)
        self.assertEqual(out, x.sum(-1), atol=1e-3, rtol=1e-3)
        self.assertIn("'extra_autotune_configs': [{'XBLOCK': 1, 'R0_BLOCK': 4096", code)
        self.assertNotIn("'replace': True", code)

    @config.patch(force_disable_caches=True)
    def test_waves_per_eu_reaches_kernel(self, device):
        choices = RecordingChoices([KernelConfig({"x": 256}, 4, waves_per_eu=2)])
        V.set_choices_handler(choices)
        x = torch.randn(1024, device=device)
        out, (code,) = run_and_get_code(torch.compile(lambda x: x + 1), x)
        self.assertEqual(out, x + 1)
        self.assertIn("'num_stages': 1, 'waves_per_eu': 2}]", code)

    @config.patch(force_disable_caches=True)
    def test_config_rules_replace(self, device):
        x = torch.randn(512, 8192, device=device)
        replacing = {**REDUCTION_INNER_RULE, "replace": True}
        with config.patch({"triton.extra_kernel_configs": rules(replacing)}):
            out, (code,) = run_and_get_code(torch.compile(lambda x: x.sum(-1)), x)
        self.assertEqual(out, x.sum(-1), atol=1e-3, rtol=1e-3)
        self.assertIn(
            "'extra_autotune_configs': [{'XBLOCK': 1, 'R0_BLOCK': 4096, "
            "'num_warps': 16, 'num_stages': 1, 'replace': True}]",
            code,
        )

    @config.patch(force_disable_caches=True)
    def test_custom_choices_replace(self, device):
        V.set_choices_handler(
            RecordingChoices([KernelConfig({"x": 256}, 4, replace=True)])
        )
        x = torch.randn(1024, device=device)
        out, (code,) = run_and_get_code(torch.compile(lambda x: x + 1), x)
        self.assertEqual(out, x + 1)
        self.assertIn("'num_stages': 1, 'replace': True}]", code)

        # Rules don't make the configs of a handler that doesn't read them replace.
        V.set_choices_handler(RecordingChoices([KernelConfig({"x": 256}, 4)]))
        replacing = {
            "kind": "POINTWISE",
            "replace": True,
            "configs": [{"block": {"x": 512}, "num_warps": 8}],
        }
        torch._dynamo.reset()
        with config.patch({"triton.extra_kernel_configs": rules(replacing)}):
            out, (code,) = run_and_get_code(torch.compile(lambda x: x + 2), x)
        self.assertEqual(out, x + 2)
        self.assertIn(
            "'extra_autotune_configs': [{'XBLOCK': 256, 'num_warps': 4, "
            "'num_stages': 1}]",
            code,
        )

    @config.patch(force_disable_caches=True)
    def test_custom_choices(self, device):
        choices = RecordingChoices(
            [
                KernelConfig({"x": 32, "y": 16}, num_warps=16),
                KernelConfig({"x": 256}, num_warps=4),
            ]
        )
        V.set_choices_handler(choices)
        x = torch.randn(1024, 1024, device=device)
        out, (code,) = run_and_get_code(torch.compile(lambda x: x.t().contiguous()), x)
        self.assertEqual(out, x.t().contiguous())
        (kernel,) = choices.kernels
        self.assertEqual(kernel.kind, KernelKind.POINTWISE)
        self.assertEqual(kernel.hint, TileHint.SQUARE)
        self.assertEqual(kernel.ndim, 2)
        self.assertEqual(
            (kernel.num_loads, kernel.num_stores, kernel.num_reductions), (1, 1, 0)
        )
        self.assertIn("'extra_autotune_configs': [{'XBLOCK': 32, 'YBLOCK': 16", code)

    @config.patch(force_disable_caches=True)
    def test_persistent_reduction_has_no_r_block(self, device):
        choices = RecordingChoices([KernelConfig({"x": 8}, num_warps=1)])
        V.set_choices_handler(choices)
        x = torch.randn(4096, 128, device=device)
        out, (code,) = run_and_get_code(torch.compile(lambda x: x.softmax(-1)), x)
        self.assertEqual(out, x.softmax(-1))
        self.assertEqual(
            {k.kind for k in choices.kernels}, {KernelKind.PERSISTENT_REDUCTION}
        )
        self.assertIn("'extra_autotune_configs': [{'XBLOCK': 8, 'num_warps': 1", code)

    @config.patch(force_disable_caches=True)
    def test_wrong_block_prefixes_raise(self, device):
        class BadChoices(InductorChoices):
            kernel_config_api_version = KERNEL_CONFIG_API_VERSION

            def extra_kernel_configs(self, kernel):
                return [KernelConfig({"x": 8}, num_warps=1)]

        V.set_choices_handler(BadChoices())
        x = torch.randn(512, 8192, device=device)
        with self.assertRaisesRegex(Exception, "must set block sizes for exactly"):
            torch.compile(lambda x: x.sum(-1))(x)

    @config.patch(force_disable_caches=True)
    def test_undeclared_version_disables_hook(self, device):
        class UndeclaredChoices(RecordingChoices):
            kernel_config_api_version = None

        choices = UndeclaredChoices([KernelConfig({"x": 256}, num_warps=4)])
        V.set_choices_handler(choices)
        x = torch.randn(1024, device=device)
        with self.assertWarnsRegex(UserWarning, "kernel config API version is"):
            torch.compile(lambda x: x + 1)(x)
        self.assertEqual(choices.kernels, [])

    @config.patch({"force_disable_caches": True, "triton.native_matmul": True})
    def test_native_matmul_skips_hook(self, device):
        choices = RecordingChoices()
        V.set_choices_handler(choices)
        a = torch.randn(256, 128, device=device)
        b = torch.randn(128, 256, device=device)
        out, (code,) = run_and_get_code(torch.compile(lambda a, b: a @ b), a, b)
        self.assertEqual(out, a @ b, atol=1e-3, rtol=1e-3)
        self.assertIn("'native_matmul': True", code)
        self.assertEqual(choices.kernels, [])

    @config.patch(force_disable_caches=True)
    def test_version_mismatch_disables_hook(self, device):
        class OldChoices(RecordingChoices):
            kernel_config_api_version = KERNEL_CONFIG_API_VERSION - 1

        choices = OldChoices([KernelConfig({"x": 256}, num_warps=4)])
        V.set_choices_handler(choices)
        x = torch.randn(1024, device=device)
        with self.assertWarnsRegex(UserWarning, "kernel config API version is"):
            out, (code,) = run_and_get_code(torch.compile(lambda x: x + 1), x)
        self.assertEqual(choices.kernels, [])
        self.assertNotIn("extra_autotune_configs", code)

        torch._dynamo.reset()
        with config.patch({"triton.strict_kernel_config_version": True}):
            with self.assertRaisesRegex(Exception, "kernel config API version is"):
                torch.compile(lambda x: x + 2)(x)


instantiate_device_type_tests(
    TestKernelConfigHook, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
