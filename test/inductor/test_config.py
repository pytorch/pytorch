# Owner(s): ["module: inductor"]
import contextlib
import functools
import math
import os
import sys
import types
import unittest
import unittest.mock

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.choices import InductorChoices
from torch._inductor.pattern_matcher import PatternMatcherPass
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_TRITON


def dummy_fn(x):
    return torch.sigmoid(x + math.pi) / 10.0


class DummyModule(torch.nn.Module):
    def forward(self, x):
        return dummy_fn(x)


class TestInductorConfigBase(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._saved_config = config.save_config()

    def tearDown(self):
        super().tearDown()
        config.load_config(self._saved_config)


class TestInductorConfigGeneric(TestInductorConfigBase):
    hw_classification = HardwareClassification.GENERIC

    def test_set(self):
        config.max_fusion_size = 13337
        self.assertEqual(config.max_fusion_size, 13337)
        self.assertEqual(config.get_config_copy()["max_fusion_size"], 13337)
        config.max_fusion_size = 32
        self.assertEqual(config.max_fusion_size, 32)

        # a nested config
        prior = config.triton.cudagraphs
        config.triton.cudagraphs = not prior
        self.assertEqual(config.triton.cudagraphs, not prior)
        self.assertEqual(config.get_config_copy()["triton.cudagraphs"], not prior)

    def test_save_load(self):
        config.max_fusion_size = 123
        config.triton.cudagraphs = True
        saved1 = config.save_config()
        config.max_fusion_size = 321
        config.triton.cudagraphs = False
        saved2 = config.save_config()

        self.assertEqual(config.max_fusion_size, 321)
        self.assertEqual(config.triton.cudagraphs, False)
        config.load_config(saved1)
        self.assertEqual(config.max_fusion_size, 123)
        self.assertEqual(config.triton.cudagraphs, True)
        config.load_config(saved2)
        self.assertEqual(config.max_fusion_size, 321)
        self.assertEqual(config.triton.cudagraphs, False)

    def test_use_block_ptr_enabled_off_by_default(self):
        from torch._inductor.codegen.triton_utils import use_block_ptr_enabled

        with config.patch("triton.use_block_ptr", False):
            self.assertFalse(use_block_ptr_enabled())

    def test_use_block_ptr_enabled_tracks_triton_capability(self):
        # With the flag on, the effective setting follows Triton capability; when
        # the block-pointer API is gone it is a no-op that warns exactly once.
        import torch._inductor.codegen.triton_utils as triton_utils

        with config.patch("triton.use_block_ptr", True):
            with unittest.mock.patch.object(
                triton_utils, "has_triton_block_ptr", lambda: True
            ):
                self.assertTrue(triton_utils.use_block_ptr_enabled())

            triton_utils._warn_block_ptr_unavailable.cache_clear()
            with unittest.mock.patch.object(
                triton_utils, "has_triton_block_ptr", lambda: False
            ):
                with self.assertWarns(FutureWarning):
                    self.assertFalse(triton_utils.use_block_ptr_enabled())

    @staticmethod
    def _patch_compile_iq(env, *, flags=None, fbtriton=True, static=False):
        """Patch `env` into os.environ, fbtriton detection, and a stub triton.magnon
        package.

        `flags` maps triton.magnon.flags function names to their return values; None
        makes importing triton.magnon.flags fail. `static` is whether the fbtriton
        provides triton.magnon.static, which the static launcher calls itself.
        """
        magnon = types.ModuleType("triton.magnon")
        magnon.__path__ = []
        modules = {"triton.magnon": magnon, "triton.magnon.flags": None}
        if flags is not None:
            magnon.flags = types.ModuleType("triton.magnon.flags")
            for name, value in flags.items():
                setattr(magnon.flags, name, lambda value=value: value)
            modules["triton.magnon.flags"] = magnon.flags
        stack = contextlib.ExitStack()
        stack.enter_context(unittest.mock.patch.dict(os.environ, env))
        stack.enter_context(unittest.mock.patch.dict(sys.modules, modules))
        stack.enter_context(
            unittest.mock.patch(
                "torch.utils._triton.has_triton_compile_iq", return_value=fbtriton
            )
        )
        stack.enter_context(
            unittest.mock.patch(
                "torch.utils._triton.has_triton_compile_iq_static",
                return_value=fbtriton and static,
            )
        )
        return stack

    @parametrize("env_var", ["TRITON_COMPILE_IQ_COLLECT", "TRITON_COMPILE_IQ_APPLY"])
    def test_static_cuda_launcher_default_off_for_compile_iq(self, env_var):
        with self._patch_compile_iq({env_var: "1"}):
            self.assertFalse(config.static_cuda_launcher_default())

    @parametrize("env_var", ["TRITON_COMPILE_IQ_COLLECT", "TRITON_COMPILE_IQ_APPLY"])
    def test_static_cuda_launcher_default_ignores_compile_iq_without_fbtriton(
        self, env_var
    ):
        with self._patch_compile_iq(
            {env_var: "1", "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "1"},
            fbtriton=False,
        ):
            self.assertTrue(config.static_cuda_launcher_default())

    @parametrize("env_var", ["TRITON_COMPILE_IQ_COLLECT", "TRITON_COMPILE_IQ_APPLY"])
    def test_compile_iq_overrides_static_cuda_launcher_env(self, env_var):
        with (
            self._patch_compile_iq(
                {env_var: "1", "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "1"}
            ),
            self.assertLogs("torch._inductor.config", level="WARNING") as logs,
        ):
            self.assertFalse(config.static_cuda_launcher_default())
        self.assertIn("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=1", logs.output[0])

    @parametrize("env_var", ["TRITON_COMPILE_IQ_COLLECT", "TRITON_COMPILE_IQ_APPLY"])
    def test_static_cuda_launcher_kept_when_magnon_serves_it(self, env_var):
        with (
            self._patch_compile_iq(
                {env_var: "1", "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "1"},
                static=True,
            ),
            self.assertNoLogs("torch._inductor.config", level="WARNING"),
        ):
            self.assertTrue(config.static_cuda_launcher_default())
            self.assertTrue(config.compile_iq_static_hooks_default())

    def test_compile_iq_static_hooks_default_off_without_compile_iq(self):
        with self._patch_compile_iq({}, static=True):
            self.assertFalse(config.compile_iq_static_hooks_default())

    def test_static_cuda_launcher_default_follows_magnon_flag_parsing(self):
        with self._patch_compile_iq(
            {
                "TRITON_COMPILE_IQ_COLLECT": "0",
                "TRITON_COMPILE_IQ_APPLY": "false",
                "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "1",
            },
            flags={"collect_enabled": False, "apply_enabled": False},
        ):
            self.assertTrue(config.static_cuda_launcher_default())

    def test_static_cuda_launcher_default_tolerates_partial_magnon_flags(self):
        with self._patch_compile_iq(
            {"TRITON_COMPILE_IQ_APPLY": "1"}, flags={"collect_enabled": False}
        ):
            self.assertFalse(config.static_cuda_launcher_default())

    def test_hasattr(self):
        self.assertTrue(hasattr(config, "max_fusion_size"))
        self.assertFalse(hasattr(config, "missing_name"))

    def test_invalid_names(self):
        self.assertRaises(AttributeError, lambda: config.does_not_exist)
        self.assertRaises(AttributeError, lambda: config.triton.does_not_exist)

        def store1():
            config.does_not_exist = True

        def store2():
            config.triton.does_not_exist = True

        self.assertRaises(AttributeError, store1)
        self.assertRaises(AttributeError, store2)

    def test_patch(self):
        with config.patch(max_fusion_size=456):
            self.assertEqual(config.max_fusion_size, 456)
            with config.patch(max_fusion_size=789):
                self.assertEqual(config.max_fusion_size, 789)
            self.assertEqual(config.max_fusion_size, 456)

        with config.patch({"cpp.threads": 9000, "max_fusion_size": 9001}):
            self.assertEqual(config.cpp.threads, 9000)
            self.assertEqual(config.max_fusion_size, 9001)
            with config.patch("cpp.threads", 8999):
                self.assertEqual(config.cpp.threads, 8999)
            self.assertEqual(config.cpp.threads, 9000)

    @parametrize("subconfig", ("cuda", "xpu"))
    def test_cutlass_options_aliases(self, subconfig):
        name = f"{subconfig}.cutlass_max_profiling_configs"
        with config.patch({name: 2}):
            self.assertEqual(config.cutlass.cutlass_max_profiling_configs, 2)
        with config.patch({"cutlass.cutlass_max_profiling_configs": 3}):
            alias_config = getattr(config, subconfig)
            self.assertEqual(alias_config.cutlass_max_profiling_configs, 3)

        opts = {name: 2}
        compiler_config = torch.compile(dummy_fn, options=opts).get_compiler_config()
        self.assertEqual(compiler_config["cutlass.cutlass_max_profiling_configs"], 2)
        self.assertNotIn(name, compiler_config)

    @unittest.skipIf(not HAS_CPU, "requires C++ compiler")
    def test_compile_api(self):
        # these are mostly checking config processing doesn't blow up with exceptions
        x = torch.randn(8)
        y = dummy_fn(x)
        checks = [
            {},
            {"mode": "default"},
            {"mode": "reduce-overhead"},
            {"mode": "max-autotune"},
            {
                "options": {
                    "max-fusion-size": 128,
                    "unroll_reductions_threshold": 32,
                    "triton.cudagraphs": False,
                }
            },
            {"dynamic": True},
            {"fullgraph": True, "backend": "inductor"},
            {"disable": True},
        ]

        for kwargs in checks:
            torch._dynamo.reset()
            opt_fn = torch.compile(dummy_fn, **kwargs)
            torch.testing.assert_close(
                opt_fn(x), y, msg=f"torch.compile(..., **{kwargs!r}) failed"
            )

    def test_get_compiler_config(self):
        from torch._inductor import config as inductor_default_config

        default_cudagraphs = inductor_default_config.triton.cudagraphs

        # nn.Module: should update default config with a new value
        model = DummyModule()
        optimized_module = torch.compile(
            model, options={"triton.cudagraphs": not default_cudagraphs}
        )
        compiler_config = optimized_module.get_compiler_config()
        self.assertEqual(compiler_config["triton.cudagraphs"], not default_cudagraphs)

        # nn.Module: keep default config
        model = DummyModule()
        optimized_module = torch.compile(model)
        compiler_config = optimized_module.get_compiler_config()
        self.assertEqual(
            compiler_config["triton.cudagraphs"],
            default_cudagraphs,
        )

        # compile user func: should update default config with a new value
        optimized_module = torch.compile(
            dummy_fn, options={"triton.cudagraphs": not default_cudagraphs}
        )
        compiler_config = optimized_module.get_compiler_config()
        self.assertEqual(compiler_config["triton.cudagraphs"], not default_cudagraphs)

        # compile user func: keep default config
        optimized_module = torch.compile(dummy_fn)
        compiler_config = optimized_module.get_compiler_config()
        self.assertEqual(
            compiler_config["triton.cudagraphs"],
            default_cudagraphs,
        )

        # backend=eager: expect None
        optimized_module = torch.compile(dummy_fn, backend="eager")
        compiler_config = optimized_module.get_compiler_config()
        self.assertTrue(compiler_config is None)

    def test_compile_api_passes_config(self):
        # ensure configs are actually passed down to inductor
        self.assertRaises(
            torch._dynamo.exc.BackendCompilerFailed,
            lambda: torch.compile(dummy_fn, options={"_raise_error_for_testing": True})(
                torch.randn(10)
            ),
        )

    @parametrize(
        "key",
        (
            "fusion_memory_timeline_peak_memory_increase_gb",
            "fusion_memory_timeline_peak_memory_pct_threshold",
        ),
    )
    @parametrize("value", (None, 0.0, 0.5))
    def test_fusion_memory_timeline_peak_options(self, key, value):
        self.assertIsNone(getattr(config, key))
        optimized = torch.compile(dummy_fn, options={key: value})
        self.assertEqual(optimized.get_compiler_config()[key], value)

    def test_api_options(self):
        reduce_overhead_opts = torch._inductor.list_mode_options("reduce-overhead")
        self.assertEqual(reduce_overhead_opts["triton.cudagraphs"], True)
        self.assertEqual(reduce_overhead_opts.get("max_autotune", False), False)

        max_autotune_opts = torch._inductor.list_mode_options("max-autotune")
        self.assertEqual(max_autotune_opts["max_autotune"], True)
        self.assertEqual(max_autotune_opts["triton.cudagraphs"], True)

        max_autotune_opts = torch._inductor.list_mode_options(
            "max-autotune", dynamic=True
        )
        self.assertEqual(max_autotune_opts["max_autotune"], True)
        self.assertEqual(max_autotune_opts["triton.cudagraphs"], True)

        max_autotune_no_cudagraphs_opts = torch._inductor.list_mode_options(
            "max-autotune-no-cudagraphs"
        )
        self.assertEqual(max_autotune_no_cudagraphs_opts["max_autotune"], True)
        self.assertEqual(
            max_autotune_no_cudagraphs_opts.get("triton.cudagraphs", False), False
        )

    def test_invalid_backend(self):
        self.assertRaises(
            torch._dynamo.exc.InvalidBackend,
            lambda: torch.compile(dummy_fn, backend="does_not_exist")(torch.randn(10)),
        )

    def test_non_inductor_backend(self):
        def assert_options(expected_mode=None, expected_options=None):
            def backend(gm, _, *, mode=None, options=None):
                nonlocal call_count
                self.assertEqual(mode, expected_mode)
                self.assertEqual(options, expected_options)
                call_count += 1
                return gm

            return backend

        inp = torch.randn(8)

        def fn(x):
            return x + 1

        for mode, options in [
            (None, None),
            ("fast-mode", None),
            (None, {"foo": "bar"}),
        ]:
            call_count = 0
            torch.compile(
                fn, backend=assert_options(mode, options), mode=mode, options=options
            )(inp)
            torch._dynamo.reset()
            self.assertEqual(call_count, 1)

    def test_codegen_skips_custom_passes(self):
        class _CustomPass(PatternMatcherPass):
            def __init__(self) -> None:
                super().__init__()

            def __call__(self, g: torch.fx.Graph):
                self.apply(g)

        g = _CustomPass()

        with torch._inductor.config.patch(
            post_grad_custom_post_pass=g,
            post_grad_custom_pre_pass=g,
        ):
            code = torch._inductor.config.codegen_config()
            self.assertNotIn("post_grad_custom", code)

    def test_codegen_serializes_inductor_choices_partial(self):
        partial_choices = functools.partial(InductorChoices, lb=10, ub=100)

        with torch._inductor.config.patch(inductor_choices_class=partial_choices):
            code = torch._inductor.config.codegen_config()

            self.assertIn("inductor_choices_class", code)
            self.assertIn("functools.partial", code)
            self.assertNotIn("<class ", code)
            compile(code, "<codegen_config>", "exec")
            namespace = {"torch": torch}
            exec(code, namespace)
            reconstructed = torch._inductor.config.inductor_choices_class
            self.assertIsInstance(reconstructed, functools.partial)
            self.assertIs(reconstructed.func, InductorChoices)
            self.assertEqual(reconstructed.args, ())
            self.assertEqual(reconstructed.keywords, {"lb": 10, "ub": 100})

    def test_codegen_serializes_builtin_partial_with_container_arg(self):
        partial_choices = functools.partial(max, [1, (2, {"limit": 3})])

        with torch._inductor.config.patch(inductor_choices_class=partial_choices):
            code = torch._inductor.config.codegen_config()
            compile(code, "<codegen_config>", "exec")
            exec(code, {"torch": torch})

            reconstructed = torch._inductor.config.inductor_choices_class
            self.assertIs(reconstructed.func, max)
            self.assertEqual(reconstructed.args, ([1, (2, {"limit": 3})],))

    def test_codegen_partial_over_non_importable_emits_comment(self):
        non_importable = functools.partial(lambda lb=0: None, lb=5)

        with torch._inductor.config.patch(inductor_choices_class=non_importable):
            code = torch._inductor.config.codegen_config()

            self.assertIn("omitted", code)
            self.assertIn("inductor_choices_class", code)
            self.assertNotIn("config.inductor_choices_class = functools.partial", code)
            compile(code, "<codegen_config>", "exec")

    def test_codegen_partial_with_unsupported_arg_emits_comment(self):
        for arg in ({1, 2}, math.inf, math.nan):
            with self.subTest(arg=arg):
                partial_choices = functools.partial(InductorChoices, arg)
                with torch._inductor.config.patch(
                    inductor_choices_class=partial_choices
                ):
                    code = torch._inductor.config.codegen_config()

                self.assertIn("omitted", code)
                self.assertNotIn("config.inductor_choices_class =", code)
                compile(code, "<codegen_config>", "exec")

    def test_codegen_partial_with_unresolvable_identity_emits_comment(self):
        def impostor():
            pass

        impostor.__module__ = InductorChoices.__module__
        impostor.__qualname__ = InductorChoices.__qualname__
        partial_choices = functools.partial(impostor)

        with torch._inductor.config.patch(inductor_choices_class=partial_choices):
            code = torch._inductor.config.codegen_config()

        self.assertIn("partial callable cannot be re-imported", code)
        compile(code, "<codegen_config>", "exec")

    def test_codegen_partial_with_raising_metadata_emits_comment(self):
        class CallableWithRaisingMetadata:
            @property
            def __module__(self):
                raise RuntimeError("module metadata unavailable")

            def __call__(self):
                pass

        partial_choices = functools.partial(CallableWithRaisingMetadata())

        with torch._inductor.config.patch(inductor_choices_class=partial_choices):
            code = torch._inductor.config.codegen_config()

        self.assertIn("partial callable cannot be re-imported", code)
        compile(code, "<codegen_config>", "exec")

    def test_codegen_partial_with_invalid_qualname_emits_comment(self):
        class CallableWithInvalidQualname:
            __module__ = __name__
            __qualname__ = "invalid name"

            def __call__(self):
                pass

        callable_with_invalid_qualname = CallableWithInvalidQualname()
        globals()["invalid name"] = callable_with_invalid_qualname
        try:
            partial_choices = functools.partial(callable_with_invalid_qualname)
            with torch._inductor.config.patch(inductor_choices_class=partial_choices):
                code = torch._inductor.config.codegen_config()
        finally:
            del globals()["invalid name"]

        self.assertIn("partial callable cannot be re-imported", code)
        compile(code, "<codegen_config>", "exec")

    def test_select_decomp_table_fallback_embedding_bag_byte_unpack(self):
        """Test that select_decomp_table removes embedding_bag_byte_unpack when fallback is enabled"""
        from torch._inductor.decomposition import select_decomp_table

        # Test with fallback_embedding_bag_byte_unpack = False (default)
        with config.patch(fallback_embedding_bag_byte_unpack=False):
            decomp_table = select_decomp_table()
            # The operation should be in decompositions when fallback is False
            # Note: We check if it's in the fast_random_decomps() or decompositions table
            self.assertTrue(
                torch.ops.quantized.embedding_bag_byte_unpack.default in decomp_table
                or len(decomp_table)
                > 0  # fast_random_decomps() is used when fallback is False
            )

        # Test with fallback_embedding_bag_byte_unpack = True
        with config.patch(fallback_embedding_bag_byte_unpack=True):
            decomp_table = select_decomp_table()
            # The operation should NOT be in decompositions when fallback is True
            self.assertNotIn(
                torch.ops.quantized.embedding_bag_byte_unpack.default, decomp_table
            )

    @unittest.skipIf(not HAS_CPU, "requires C++ compiler")
    def test_options_do_something(self):
        """
        Verify that we can populate and load functions from the cache.
        """

        counters.clear()

        def fn(x, y):
            yy = y @ y
            return x * 2 + yy.view(25)

        def fn2(x, y):
            yy = y @ y
            return x * 2 + yy.view(25)

        a_orig = torch.rand(25, dtype=torch.float32, device="cpu")
        b_orig = torch.rand(5, 5, dtype=torch.float32, device="cpu")

        compiled_fn = torch.compile(
            fn,
            options={
                "fx_graph_cache": True,
                "fx_graph_remote_cache": False,
                "bundle_triton_into_fx_graph_cache": True,
            },
        )

        a1 = a_orig.clone()
        b1 = b_orig.clone()
        a2 = a_orig.clone()
        b2 = b_orig.clone()

        # A first call should miss in the cache.
        eager_result = fn(a1, b1)
        compiled_result = compiled_fn(a2, b2)
        self.assertEqual(eager_result, compiled_result)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

        counters.clear()

        compiled_fn2 = torch.compile(
            fn2,
            options={
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
                "bundle_triton_into_fx_graph_cache": False,
            },
        )

        # A first call should do nothing since cache is disabled
        eager_result = fn2(a1, b1)
        compiled_result = compiled_fn2(a2, b2)
        self.assertEqual(eager_result, compiled_result)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)

    @torch._inductor.config.patch(fx_graph_cache=False)
    def test_config_read_in_grad_fn(self):
        @torch.compile
        def f(x, y):
            z = x @ y
            return z.sin().sum()

        called = False

        def my_pass(graph):
            nonlocal called
            called = True

        x, y = (
            torch.randn(3, 3, requires_grad=True),
            torch.randn(3, 3),
        )

        with torch._inductor.config.patch(post_grad_custom_pre_pass=my_pass):
            z = f(x, y)
        self.assertTrue(called)

        # Make sure the context gets cleared after forward pass
        called = False
        z.grad_fn.apply(torch.tensor(0))
        self.assertFalse(called)


instantiate_parametrized_tests(TestInductorConfigGeneric)


class TestInductorConfigDevice(TestInductorConfigBase):
    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipIf(not HAS_TRITON, "requires triton")
    @torch._inductor.config.patch(fx_graph_cache=False)
    def test_config_read_in_backwards(self, device):
        @torch.compile
        def f(x, y):
            z = x @ y
            return z.sin().sum()

        called = False

        def my_pass(graph):
            nonlocal called
            called = True

        x, y = (
            torch.randn(3, 3, device=device, requires_grad=True),
            torch.randn(3, 3, device=device),
        )
        z = f(x, y)
        z.backward()
        self.assertFalse(called)
        torch._dynamo.reset()
        z = f(x, y)
        with torch._inductor.config.patch(post_grad_custom_pre_pass=my_pass):
            z.backward()

        self.assertTrue(called)

        called = False
        torch._dynamo.reset()
        z = f(x, y)
        with torch._inductor.config.patch(post_grad_custom_pre_pass=my_pass):
            torch.autograd.grad(z, x)
        self.assertTrue(called)


instantiate_device_type_tests(
    TestInductorConfigDevice, globals(), allow_xpu=True, except_for="cpu"
)

if __name__ == "__main__":
    run_tests()
