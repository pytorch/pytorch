# Owner(s): ["module: dsl-native-ops"]
"""Tests for native-AOT runtime support in torch._native: manifest coverage and
routing, embedded-architecture availability, the AOT Context switch and its
interaction with python_native.<dsl>.disabled(), and _native_aot_embedded() with
its environment opt-out.

These tests do not require the AOT kernel library. Most run without an accelerator;
the lazy-import check is accelerator-gated and verifies that importing torch does
not initialize the device.
"""

import os
import subprocess
import sys
import tempfile
import types
import unittest.mock as mock

import torch
from torch._native import aot_manifest
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


# A minimal declaration module (contract: tools/native_aot/decl.py). covered_axes()
# runs as ordinary Python, so defaults and dim normalization are plain code.
DECLARATION = """\
ATEN_OP = "fakeop"
DISPATCH_KEY = "CUDA"
KERNEL_MODULE = "kernel.py"
ARCHS = ("sm_90",)


def kernel_precompile_grid():
    return [
        {"dtype": ["float32", "bfloat16"], "N": [1024, 2048], "K": [8, 16],
         "deterministic": False},
    ]


def covered_axes(self, k, dim=-1, largest=True, sorted=True):
    import torch

    return {
        "dtype": self.dtype,
        "N": self.shape[-1] if self.dim() >= 1 else 0,
        "K": k,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def cpp_dispatch(spec):
    return "true"


def cpp_launch(spec, launch_fn):
    return f"{launch_fn}();"
"""


class ManifestFixture:
    """Context manager: a temp ops dir holding one fakeop declaration, patched into
    aot_manifest with its cache cleared on entry and exit."""

    def __init__(self, body: str = DECLARATION, op: str = "fakeop"):
        self.body, self.op = body, op

    def __enter__(self):
        self._dir = tempfile.TemporaryDirectory()
        op_dir = os.path.join(self._dir.name, self.op)
        os.makedirs(op_dir)
        with open(os.path.join(op_dir, "aot.py"), "w") as f:
            f.write(self.body)
        self._patch = mock.patch.object(aot_manifest, "_OPS_DIR", self._dir.name)
        self._patch.start()
        self._available = mock.patch.object(
            aot_manifest._Coverage, "is_available", return_value=True
        )
        self._available.start()
        aot_manifest._load_coverage.cache_clear()
        return self

    def __exit__(self, *exc):
        self._patch.stop()
        self._available.stop()
        aot_manifest._load_coverage.cache_clear()
        self._dir.cleanup()


class TestCovers(TestCase):
    def _covered_tensor(self):
        return torch.empty(4, 1024, dtype=torch.float32)

    def test_covered_call(self):
        with ManifestFixture():
            self.assertTrue(
                aot_manifest.covers("fakeop", "CUDA", (self._covered_tensor(), 8), {})
            )

    def test_defaults_fill_omitted_args(self):
        # k-only call: dim/largest/sorted come from covered_axes' own defaults.
        with ManifestFixture():
            x = self._covered_tensor()
            self.assertTrue(aot_manifest.covers("fakeop", "CUDA", (x, 8), {}))
            self.assertTrue(aot_manifest.covers("fakeop", "CUDA", (x,), {"k": 8}))

    def test_off_grid_values_uncovered(self):
        with ManifestFixture():
            x = self._covered_tensor()
            self.assertFalse(
                aot_manifest.covers("fakeop", "CUDA", (x, 32), {})
            )  # K off-grid
            self.assertFalse(
                aot_manifest.covers("fakeop", "CUDA", (torch.empty(4, 512), 8), {})
            )  # N off-grid
            xh = torch.empty(4, 1024, dtype=torch.float16)
            self.assertFalse(
                aot_manifest.covers("fakeop", "CUDA", (xh, 8), {})
            )  # dtype off-grid

    def test_bf16_on_grid(self):
        with ManifestFixture():
            xb = torch.empty(4, 2048, dtype=torch.bfloat16)
            self.assertTrue(aot_manifest.covers("fakeop", "CUDA", (xb, 16), {}))

    def test_runtime_state_bind(self):
        with ManifestFixture():
            x = self._covered_tensor()
            prior = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                self.assertFalse(aot_manifest.covers("fakeop", "CUDA", (x, 8), {}))
            finally:
                torch.use_deterministic_algorithms(prior)
            self.assertTrue(aot_manifest.covers("fakeop", "CUDA", (x, 8), {}))

    def test_overload_shares_base_manifest(self):
        with ManifestFixture():
            self.assertTrue(
                aot_manifest.covers(
                    "fakeop.values", "CUDA", (self._covered_tensor(), 8), {}
                )
            )

    def test_unknown_op_or_key_uncovered(self):
        with ManifestFixture():
            x = self._covered_tensor()
            self.assertFalse(aot_manifest.covers("otherop", "CUDA", (x, 8), {}))
            self.assertFalse(aot_manifest.covers("fakeop", "CPU", (x, 8), {}))

    def test_bind_failure_is_uncovered(self):
        # A covered_axes call that raises must degrade to "uncovered", not propagate.
        with ManifestFixture():
            self.assertFalse(aot_manifest.covers("fakeop", "CUDA", (object(), 8), {}))
            # Too few args to bind at all:
            self.assertFalse(aot_manifest.covers("fakeop", "CUDA", (), {}))

    def test_availability_failure_is_uncovered(self):
        with (
            ManifestFixture(),
            mock.patch.object(
                aot_manifest._Coverage,
                "is_available",
                side_effect=RuntimeError("device query failed"),
            ),
        ):
            self.assertFalse(
                aot_manifest.covers("fakeop", "CUDA", (self._covered_tensor(), 8), {})
            )


class TestGetCoverage(TestCase):
    def test_declared_op_has_coverage(self):
        with ManifestFixture():
            c = aot_manifest.get_coverage("fakeop", "CUDA")
            self.assertIsNotNone(c)
            self.assertTrue(c.covers((torch.empty(4, 1024), 8), {}))
            self.assertFalse(c.covers((torch.empty(4, 512), 8), {}))

    def test_undeclared_op_returns_none(self):
        with ManifestFixture():
            self.assertIsNone(aot_manifest.get_coverage("otherop", "CUDA"))
            self.assertIsNone(aot_manifest.get_coverage("fakeop", "CPU"))

    def test_variant_symbols_share_base_coverage(self):
        # One structured wrapper serves every variant, so all resolve to the base.
        with ManifestFixture():
            base = aot_manifest.get_coverage("fakeop", "CUDA")
            self.assertIs(aot_manifest.get_coverage("fakeop.values", "CUDA"), base)
            self.assertIs(aot_manifest.get_coverage("fakeop_", "CUDA"), base)

    def test_router_declines_covered_calls_once(self):
        # With two registered override paths, a covered call must run covered_axes
        # once and no cond at all, while an uncovered call runs the conds.
        from torch._native import registry

        with ManifestFixture():
            cond_calls, axes_calls = [], []
            coverage = aot_manifest.get_coverage("fakeop", "CUDA")
            inner_axes = coverage._covered_axes

            def counting_axes(*args, **kwargs):
                axes_calls.append(1)
                return inner_axes(*args, **kwargs)

            coverage._covered_axes = counting_axes

            def probe_cond(*args, **kwargs):
                cond_calls.append(1)
                return False

            cond_impl = [(probe_cond, "a"), (probe_cond, "b")]
            _NO_MATCH = object()

            # Mirror of _register_overrides_from_graph._dispatch, which is a closure
            # and so cannot be imported; keep the two in sync.
            def dispatch(args, kwargs):
                if coverage is not None and coverage.covers(args, kwargs):
                    return _NO_MATCH
                for cond, _impl in cond_impl:
                    if cond(*args, **kwargs):
                        return None
                return _NO_MATCH

            self.assertIs(dispatch((torch.empty(4, 1024), 8), {}), _NO_MATCH)
            self.assertEqual(len(axes_calls), 1)
            self.assertEqual(cond_calls, [])
            dispatch((torch.empty(4, 512), 8), {})
            self.assertEqual(len(cond_calls), 2)

        # And the real router must reference get_coverage, in case the check above
        # keeps passing after registry._dispatch drops it.
        import inspect

        src = inspect.getsource(registry._register_overrides_from_graph)
        self.assertIn("get_coverage", src)
        self.assertIn("coverage.covers(args, kwargs)", src)


class TestEmbeddedCoverage(TestCase):
    @parametrize("other_op_embedded", [False, True])
    def test_missing_op_does_not_claim_python_coverage(self, other_op_embedded):
        axes = mock.Mock(return_value={"covered": True})
        coverage = aot_manifest._Coverage("bmm", axes, [{"covered": True}])
        namespace = types.SimpleNamespace()
        if other_op_embedded:
            namespace = types.SimpleNamespace(archs_topk=lambda: [100])
        with mock.patch.object(torch.ops, "_native_aot", namespace):
            self.assertFalse(coverage.covers((torch.empty(1),), {}))
            self.assertFalse(coverage.is_available(torch.device("cuda")))
        axes.assert_not_called()

    @parametrize("capability,expected", [((9, 0), True), ((10, 0), False)])
    def test_availability_uses_embedded_archs_and_requested_device(
        self, capability, expected
    ):
        coverage = aot_manifest._Coverage("bmm", lambda *args: {}, [])
        namespace = types.SimpleNamespace(archs_bmm=lambda: [90])
        device = torch.device("cuda:1")
        with (
            mock.patch.object(torch.ops, "_native_aot", namespace),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as get_capability,
        ):
            self.assertEqual(coverage.is_available(device), expected)
            self.assertEqual(coverage.is_available(device), expected)
            get_capability.assert_called_once_with(device.index)

    def test_availability_cache_tracks_current_device(self):
        coverage = aot_manifest._Coverage("bmm", lambda *args: {}, [])
        namespace = types.SimpleNamespace(archs_bmm=lambda: [90])
        device = torch.device("cuda")
        with (
            mock.patch.object(torch.ops, "_native_aot", namespace),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "current_device", side_effect=[0, 1, 0, 1]),
            mock.patch.object(
                torch.cuda, "get_device_capability", side_effect=[(9, 0), (10, 0)]
            ) as get_capability,
        ):
            self.assertTrue(coverage.is_available(device))
            self.assertFalse(coverage.is_available(device))
            self.assertTrue(coverage.is_available(device))
            self.assertFalse(coverage.is_available(device))
            queried_devices = [call.args[0] for call in get_capability.call_args_list]
            self.assertEqual(queried_devices, [0, 1])

    def test_availability_retries_failed_device_query(self):
        coverage = aot_manifest._Coverage("bmm", lambda *args: {}, [])
        namespace = types.SimpleNamespace(archs_bmm=lambda: [90])
        device = torch.device("cuda:0")
        with (
            mock.patch.object(torch.ops, "_native_aot", namespace),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=[RuntimeError("device query failed"), (9, 0)],
            ) as get_capability,
        ):
            with self.assertRaisesRegex(RuntimeError, "device query failed"):
                coverage.is_available(device)
            self.assertTrue(coverage.is_available(device))
            self.assertTrue(coverage.is_available(device))
            self.assertEqual(get_capability.call_count, 2)

    @parametrize("device,hip", [("cpu", None), ("meta", None), ("cuda", "7.0")])
    def test_unavailable_backend_does_not_probe_cuda(self, device, hip):
        coverage = aot_manifest._Coverage("bmm", lambda *args: {}, [])
        with (
            mock.patch.object(torch.version, "hip", hip),
            mock.patch.object(torch.cuda, "get_device_capability") as get_capability,
        ):
            self.assertFalse(coverage.is_available(torch.device(device)))
            get_capability.assert_not_called()


class TestAotContextSwitch(TestCase):
    def test_masked_switch_restores_jit_coverage(self):
        # With AOT masked, coverage must report uncovered, so covered calls keep
        # their JIT route instead of declining into a stub that will not fire.
        from torch import _native

        with ManifestFixture():
            x = torch.empty(4, 1024, dtype=torch.float32)
            self.assertTrue(aot_manifest.covers("fakeop", "CUDA", (x, 8), {}))
            try:
                _native.set_aot_enabled(False)
                self.assertFalse(aot_manifest.covers("fakeop", "CUDA", (x, 8), {}))
            finally:
                _native.set_aot_enabled(True)
            self.assertTrue(aot_manifest.covers("fakeop", "CUDA", (x, 8), {}))

    def test_set_get_roundtrip(self):
        from torch import _native

        self.assertTrue(_native.aot_enabled())
        try:
            _native.set_aot_enabled(False)
            self.assertFalse(_native.aot_enabled())
        finally:
            _native.set_aot_enabled(True)
        self.assertTrue(_native.aot_enabled())

    def test_disabled_context_masks_and_restores(self):
        from torch import _native

        pn = torch.backends.python_native
        self.assertTrue(_native.aot_enabled())
        with pn.cutedsl.disabled():
            self.assertFalse(_native.aot_enabled())
        self.assertTrue(_native.aot_enabled())

    def test_disabled_context_restores_on_exception(self):
        from torch import _native

        pn = torch.backends.python_native
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with pn.cutedsl.disabled():
                raise RuntimeError("boom")
        self.assertTrue(_native.aot_enabled())


class TestEmbedDetection(TestCase):
    def test_disable_env_var_flips_context_switch(self):
        # Subprocess, because the env var is read once at import. On an embedded
        # build the opt-out flips the Context switch; without artifacts it stays on.
        code = (
            "import torch\n"
            "from torch._native import _native_aot_embedded, aot_enabled\n"
            "if _native_aot_embedded():\n"
            "    assert not aot_enabled()\n"
            "else:\n"
            "    assert aot_enabled()\n"
            "print('OPT_OUT_OK')\n"
        )
        env = dict(os.environ, TORCH_DISABLE_NATIVE_AOT="1")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OPT_OUT_OK", proc.stdout)


class TestEmbedDetectionDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    def test_import_does_not_initialize(self, device):
        device_type = torch.device(device).type
        code = (
            "import torch\n"
            f"assert not torch.{device_type}.is_initialized()\n"
            "print('LAZY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("LAZY_OK", proc.stdout)


instantiate_parametrized_tests(TestEmbeddedCoverage)
instantiate_device_type_tests(TestEmbedDetectionDevice, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
