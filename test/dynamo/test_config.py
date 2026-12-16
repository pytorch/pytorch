# Owner(s): ["module: dynamo"]

import contextlib
import importlib.util
import sys
import tempfile
from unittest.mock import patch

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch._functorch.config
import torch._inductor.config
import torch.compiler.config
from torch._dynamo.utils import disable_cache_limit
from torch.testing._internal import (
    fake_config_module_with_implications as implied_config,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.utils._config_module import _UNSET_SENTINEL


# NB: do NOT include this test class in test_dynamic_shapes.py


@instantiate_parametrized_tests
class ConfigTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _make_config_module(self, name: str):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        module_path = f"{tmpdir.name}/config_module.py"
        with open(module_path, "w") as f:
            f.write(
                "import sys\n"
                "from torch.utils._config_module import install_config_module\n"
                "flag = False\n"
                "install_config_module(sys.modules[__name__])\n"
            )

        spec = importlib.util.spec_from_file_location(name, module_path)
        if spec is None or spec.loader is None:
            raise AssertionError(f"Failed to create spec for {name}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        self.addCleanup(lambda: sys.modules.pop(name, None))
        spec.loader.exec_module(mod)
        return mod

    @disable_cache_limit()
    def test_no_automatic_dynamic(self):
        def fn(a, b):
            return a - b * 10

        torch._dynamo.reset()
        cnt_static = torch._dynamo.testing.CompileCounter()
        with torch._dynamo.config.patch(
            automatic_dynamic_shapes=False, assume_static_by_default=True
        ):
            opt_fn = torch.compile(fn, backend=cnt_static)
            for i in range(2, 12):
                opt_fn(torch.randn(i), torch.randn(i))
        self.assertEqual(cnt_static.frame_count, 10)

    @disable_cache_limit()
    def test_automatic_dynamic(self):
        def fn(a, b):
            return a - b * 10

        torch._dynamo.reset()
        cnt_dynamic = torch._dynamo.testing.CompileCounter()
        with torch._dynamo.config.patch(
            automatic_dynamic_shapes=True, assume_static_by_default=True
        ):
            opt_fn = torch.compile(fn, backend=cnt_dynamic)
            # NB: must not do 0, 1 as they specialized
            for i in range(2, 12):
                opt_fn(torch.randn(i), torch.randn(i))
        # two graphs now rather than 10
        self.assertEqual(cnt_dynamic.frame_count, 2)

    @disable_cache_limit()
    def test_no_assume_static_by_default(self):
        def fn(a, b):
            return a - b * 10

        torch._dynamo.reset()
        cnt_dynamic = torch._dynamo.testing.CompileCounter()
        with torch._dynamo.config.patch(
            automatic_dynamic_shapes=True, assume_static_by_default=False
        ):
            opt_fn = torch.compile(fn, backend=cnt_dynamic)
            # NB: must not do 0, 1 as they specialized
            for i in range(2, 12):
                opt_fn(torch.randn(i), torch.randn(i))
        # one graph now, as we didn't wait for recompile
        self.assertEqual(cnt_dynamic.frame_count, 1)

    def test_config_compile_ignored(self):
        # Remove from this list if no longer relevant
        dynamo_guarded_config_ignorelist = {
            "log_file_name",
            "verbose",
            "verify_correctness",  # will not affect model, will raise RuntimeError
            # (no silent change to compilation behaviour)
            "recompile_limit",
            "accumulated_recompile_limit",
            "replay_record_enabled",
            "cprofile",  # only wraps _compile, not graph
            "repro_after",
            "repro_level",
            "repro_forward_only",
            "repro_tolerance",
            "same_two_models_use_fp64",
            "error_on_recompile",  # safe because: will throw error
            "report_guard_failures",
            "base_dir",  # used for minifying / logging
            "DEBUG_DIR_VAR_NAME",
            "debug_dir_root",
        }
        for k in dynamo_guarded_config_ignorelist:
            if k not in torch._dynamo.config._compile_ignored_keys:
                raise AssertionError(f"Expected {k} to be in _compile_ignored_keys")

    def test_config_hash(self):
        config = torch._dynamo.config
        starting_hash = config.get_hash()

        with config.patch({"verbose": not config.verbose}):
            new_hash = config.get_hash()
            if "verbose" not in config._compile_ignored_keys:
                raise AssertionError("Expected 'verbose' in _compile_ignored_keys")
            if new_hash != starting_hash:
                raise AssertionError(
                    f"Expected hash to remain {starting_hash}, got {new_hash}"
                )

        new_hash = config.get_hash()
        if new_hash != starting_hash:
            raise AssertionError(
                f"Expected hash to remain {starting_hash}, got {new_hash}"
            )

        with config.patch({"suppress_errors": not config.suppress_errors}):
            changed_hash = config.get_hash()
            if "suppress_errors" in config._compile_ignored_keys:
                raise AssertionError(
                    "Expected 'suppress_errors' not in _compile_ignored_keys"
                )
            if changed_hash == starting_hash:
                raise AssertionError(
                    f"Expected hash to change from {starting_hash}, got {changed_hash}"
                )

            # Test nested patch
            with config.patch({"verbose": not config.verbose}):
                inner_changed_hash = config.get_hash()
                if inner_changed_hash != changed_hash:
                    raise AssertionError(
                        f"Expected inner hash {inner_changed_hash} to equal {changed_hash}"
                    )
                if inner_changed_hash == starting_hash:
                    raise AssertionError(
                        f"Expected inner hash {inner_changed_hash} to differ from starting {starting_hash}"
                    )

        newest_hash = config.get_hash()
        if changed_hash == newest_hash:
            raise AssertionError(
                f"Expected changed_hash {changed_hash} to differ from newest_hash {newest_hash}"
            )
        if newest_hash != starting_hash:
            raise AssertionError(
                f"Expected newest_hash {newest_hash} to equal starting_hash {starting_hash}"
            )

    def test_custom_config_module_patch_recompiles(self):
        config = self._make_config_module(f"{__name__}.test_patch_config")
        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt)
        def fn(x):
            if config.flag:
                return x + 1
            return x + 2

        x = torch.randn(4)
        self.assertEqual(fn(x), x + 2)
        self.assertEqual(cnt.frame_count, 1)

        with config.patch(flag=True):
            self.assertEqual(fn(x), x + 1)
            self.assertEqual(cnt.frame_count, 2)

        self.assertEqual(fn(x), x + 2)
        self.assertEqual(cnt.frame_count, 2)

    def test_traced_patch_dynamo_config_restores_unset_override(self):
        entry = torch._dynamo.config._config["verbose"]
        self.assertIs(entry.user_override.get(), _UNSET_SENTINEL)

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            with torch._dynamo.patch_dynamo_config(verbose=True):
                x = x + 1
            return x

        fn(torch.randn(4))
        self.assertIs(entry.user_override.get(), _UNSET_SENTINEL)

    def test_custom_config_module_setattr_updates_value(self):
        config = self._make_config_module(f"{__name__}.test_setattr_config")
        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt)
        def fn(x):
            if config.flag:
                x = x + 1
            setattr(config, "flag", True)  # noqa: B010
            if config.flag:
                x = x + 2
            return x

        x = torch.randn(4)
        self.assertEqual(fn(x), x + 2)
        self.assertEqual(cnt.frame_count, 1)
        self.assertTrue(config.flag)

    @parametrize("nested", (False, True))
    def test_config_implications_recompile(self, nested):
        counter = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x):
            flag = implied_config.nested.enabled if nested else implied_config.enabled
            return (
                x + 1 if flag else x + 2,
                x + implied_config.unrelated + implied_config.downstream,
            )

        x = torch.randn(4)
        with implied_config.patch(mode="default", enabled=False, unrelated=2):
            self.assertEqual(fn(x), (x + 2, x + 2))
            self.assertEqual(counter.frame_count, 1)
            with implied_config.patch(mode="strict"):
                self.assertEqual(fn(x), (x + 1, x + 3))
                self.assertEqual(counter.frame_count, 2)
                with implied_config.patch(mode="default"):
                    self.assertEqual(fn(x), (x + 2, x + 2))
                self.assertEqual(fn(x), (x + 1, x + 3))
            self.assertEqual(fn(x), (x + 2, x + 2))
            self.assertEqual(counter.frame_count, 2)

    @parametrize(
        "backend,requires_grad,backward",
        [
            ("eager", False, False),
            ("aot_eager", False, False),
            ("aot_eager", True, False),
            ("aot_eager", True, True),
        ],
    )
    def test_warm_compiled_call_avoids_slow_config_reads(
        self, backend, requires_grad, backward
    ):
        # Mirrors the runtime_overhead benchmarks. A config read that reaches the
        # module's __getattr__ is the slow path; hot configs should hit descriptors.
        fn = torch.compile(lambda a: a + 1, backend=backend, fullgraph=True)
        x = torch.ones(2, requires_grad=requires_grad)

        def run():
            out = fn(x)
            if backward:
                out.sum().backward()

        for _ in range(3):
            run()
        slow = []
        config_modules = (
            torch._dynamo.config,
            torch._functorch.config,
            torch._inductor.config,
            torch.compiler.config,
        )
        with contextlib.ExitStack() as stack:
            for module in config_modules:

                def record(name, module=module, resolve=module._resolve_attr):
                    slow.append(f"{module.__name__}.{name}")
                    return resolve(name)

                stack.enter_context(
                    patch.dict(module.__dict__, {"__getattr__": record})
                )
            run()
        self.assertEqual(slow, [])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
