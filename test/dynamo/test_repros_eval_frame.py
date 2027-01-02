# Owner(s): ["module: dynamo"]
import contextlib
import functools
import inspect
import sys
import unittest
from unittest import mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch._dynamo.utils
from torch import nn
from torch._dynamo.testing import (
    EagerAndRecordGraphs,
    expectedFailureDynamic,
    skipIfNotPy312,
)
from torch.nn import functional as F
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    xfailIfS390X,
)


class ReproEvalFrameTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        self.exit_stack = contextlib.ExitStack()
        self.exit_stack.enter_context(
            install_guard_manager_testing_hook(self.guard_manager_clone_hook_fn)
        )

    def tearDown(self) -> None:
        self.exit_stack.close()
        super().tearDown()

    def guard_manager_clone_hook_fn(self, guard_manager_wrapper, f_locals, builder):
        root = guard_manager_wrapper.root
        cloned_root = root.clone_manager(lambda x: True)
        cloned_wrapper = torch._dynamo.guards.GuardManagerWrapper(cloned_root)
        self.assertEqual(str(guard_manager_wrapper), str(cloned_wrapper))
        self.assertTrue(cloned_root.check(f_locals))
        if guard_manager_wrapper.diff_guard_root:
            self.assertTrue(guard_manager_wrapper.diff_guard_root.check(f_locals))

    def test_compiled_module_truthiness(self):
        # Test with empty ModuleList
        original_empty = nn.ModuleList()
        compiled_empty = torch.compile(original_empty, backend="eager")
        self.assertEqual(bool(original_empty), bool(compiled_empty))
        self.assertFalse(bool(compiled_empty))
        # Test with non-empty ModuleList
        original_filled = nn.ModuleList([nn.Linear(10, 5)])
        compiled_filled = torch.compile(original_filled, backend="eager")
        self.assertEqual(bool(original_filled), bool(compiled_filled))
        self.assertTrue(bool(compiled_filled))

    def test_attached_attribute_in_dir(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(16, 16)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                return self.relu(self.linear(x))

        mod = torch.compile(MyModule(), backend="eager")
        mod.is_compiled = True
        self.assertTrue("is_compiled" in dir(mod))

    def test_optimized_module_training(self):
        mod = torch.nn.Linear(3, 3)
        mod.eval()

        opt_mod = torch.compile(mod, backend="eager")
        self.assertFalse(opt_mod.training)

        opt_mod.train()
        self.assertTrue(opt_mod.training)
        self.assertTrue(mod.training)

        mod.eval()
        self.assertFalse(opt_mod.training)

    def test_optimized_module_patched_init(self):
        # A regression test for #138157, and the pattern acame from deepspeed.
        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x.mul(5.0)

        def patch_init(init):
            @functools.wraps(init)
            def wrapper(module, *args, **kwargs):
                if not hasattr(module, "_ds_child_entered"):
                    # child's __init__ was called, since parents all see the same object they can now skip post_init
                    module._ds_child_entered = True
                init(module, *args, **kwargs)

            return wrapper

        def patch_init_for_class(cls):
            if "__init__" in cls.__dict__:
                cls._old_init = cls.__init__
                cls.__init__ = patch_init(cls.__init__)

        patch_init_for_class(MyModule)
        mod = MyModule()
        opt_mod = torch.compile(mod, backend="eager")

        x = torch.rand(10)
        ref = mod(x)
        res = opt_mod(x)

        self.assertEqual(ref, res)

    def test_torch_compile_in_compile_frame(self):
        def gn(x, c=None):
            if c is None:
                c = 2
            return c * x

        def outer_func(x):
            return torch.compile(gn, backend="eager")(x)

        compile_outer = torch.compile(outer_func, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref = outer_func(x)
        res = compile_outer(x)
        self.assertEqual(ref, res)

    def test_no_tracing_into_eval_frame(self):
        # test that dynamo doesn't trace into nested calls from eval_frame
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return x + 1

        orig_fn = torch._dynamo.eval_frame._maybe_set_eval_frame

        def bad(*args, **kwargs):
            torch._dynamo.graph_break()
            return orig_fn(*args, **kwargs)

        with mock.patch("torch._dynamo.eval_frame._maybe_set_eval_frame", bad):
            fn(torch.ones(3))

    @torch._dynamo.config.patch(raise_on_ctx_manager_usage=False)
    def test_no_tracing_into_eval_frame_ctx_manager(self):
        # Test that dynamo doesn't trace into nested calls from eval_frame
        # when using a context manager.
        # Even though we don't officially support Dynamo context managers, we still
        # have tests that use them, so we should still make sure the eval_frame callback
        # is set at the correct places in these cases.
        def fn(x):
            return x + 1

        orig_fn = torch._dynamo.eval_frame._maybe_set_eval_frame

        def bad(*args, **kwargs):
            torch._dynamo.graph_break()
            return orig_fn(*args, **kwargs)

        with mock.patch("torch._dynamo.eval_frame._maybe_set_eval_frame", bad):
            with torch._dynamo.optimize_assert("eager"):
                fn(torch.ones(3))

    @torch._dynamo.config.patch(
        recompile_limit=1,
        fail_on_recompile_limit_hit=True,
    )
    def test_compilation_metrics_on_error(self):
        torch._dynamo.utils.clear_compilation_metrics()

        @torch.compile(backend="eager")
        def fn(x):
            # force a recompile in a way friendly to test_dynamic_shapes
            if x.numel() == 100:
                return x.sum()
            elif x.numel() == 10000:
                return x.sum()

        x = torch.randn(10, 10)
        y = torch.randn(100, 100)
        metrics = torch._dynamo.utils._compilation_metrics
        self.assertEqual(len(metrics), 0)

        fn(x)
        self.assertTrue(metrics is torch._dynamo.utils._compilation_metrics)
        self.assertEqual(len(metrics), 1)
        latest_metrics = metrics[-1]
        self.assertTrue(latest_metrics.dynamo_config is not None)
        self.assertTrue(latest_metrics.recompile_reason is None)

        with self.assertRaises(torch._dynamo.exc.FailOnRecompileLimitHit):
            fn(y)
        self.assertTrue(metrics is torch._dynamo.utils._compilation_metrics)
        self.assertEqual(len(metrics), 2)
        latest_metrics = metrics[-1]
        self.assertTrue(latest_metrics.dynamo_config is not None)
        self.assertTrue(latest_metrics.recompile_reason is not None)

        torch._dynamo.utils.clear_compilation_metrics()

    def test_incompatible_configs(self):
        with torch._dynamo.config.patch(
            suppress_errors=False, fail_on_recompile_limit_hit=False
        ):
            torch.compile(lambda: None, backend="eager")

        with torch._dynamo.config.patch(
            suppress_errors=True, fail_on_recompile_limit_hit=False
        ):
            torch.compile(lambda: None, backend="eager")

        with torch._dynamo.config.patch(
            suppress_errors=False, fail_on_recompile_limit_hit=True
        ):
            torch.compile(lambda: None, backend="eager")

        with (
            torch._dynamo.config.patch(
                suppress_errors=True, fail_on_recompile_limit_hit=True
            ),
            self.assertRaises(AssertionError),
        ):
            torch.compile(lambda: None, backend="eager")

    def test_deleted_compile_wrapper_segfault(self):
        def fn(x):
            return x + 1

        opt_fn = torch.compile(fn, backend="eager")
        # This calls cached_backend.clear() which removes any strong references
        # to the callback
        torch._dynamo.reset()
        opt_fn(torch.randn(3))
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn(torch.randn(3))  # possible segfault due to first opt_fn deletion

    @skipIfNotPy312
    def test_sys_monitoring(self):
        found_dynamo = False
        found_compiled_graph = False
        compiled_graph = None

        def backend(gm, _):
            nonlocal compiled_graph
            compiled_graph = gm
            return gm

        def callback(code, offset):
            nonlocal found_dynamo
            nonlocal found_compiled_graph
            torch._dynamo.graph_break()
            if (
                code
                is torch._dynamo.symbolic_convert.InstructionTranslator.run.__code__
            ):
                found_dynamo = True
            elif compiled_graph and code is compiled_graph.__call__.__code__:
                found_compiled_graph = True

        tool_id = 0
        sys.monitoring.use_tool_id(tool_id, "test")
        old_events = sys.monitoring.get_events(tool_id)
        old_callback = sys.monitoring.register_callback(
            tool_id, sys.monitoring.events.PY_START, callback
        )
        sys.monitoring.set_events(tool_id, sys.monitoring.events.PY_START)
        try:

            @torch.compile(backend=backend, fullgraph=True)
            def fn(x):
                return x + 1

            fn(torch.ones(3))
            # sys.monitoring should still run in Python dynamo
            self.assertTrue(found_dynamo)
            # sys.monitoring should still run on the compiled graph
            self.assertTrue(found_compiled_graph)
        finally:
            sys.monitoring.set_events(tool_id, old_events)
            sys.monitoring.register_callback(
                tool_id, sys.monitoring.events.PY_START, old_callback
            )
            sys.monitoring.free_tool_id(tool_id)

    @xfailIfS390X
    @unittest.skipIf(
        sys.version_info < (3, 12) or sys.version_info >= (3, 14),
        "only 3.12, 3.13 affected by c recursion limit",
    )
    def test_dynamo_set_recursion_limit(self):
        old_recursion_limit = sys.getrecursionlimit()
        old_dynamo_recursion_limit = torch._dynamo.get_recursion_limit()
        try:

            def fn(x, n):
                if n == 0:
                    return x
                return fn(x, n - 1) + 1

            sys.setrecursionlimit(100)

            with self.assertRaises(RecursionError):
                fn(torch.ones(3), 500)

            sys.setrecursionlimit(1000)

            fn(torch.ones(3), 500)
            opt_fn = torch.compile(fn, backend="eager", dynamic=False)
            sys.setrecursionlimit(20000)
            with self.assertRaises(Exception):
                opt_fn(torch.ones(3), 500)

            torch._dynamo.set_recursion_limit(20000)
            self.assertEqual(fn(torch.ones(3), 500), opt_fn(torch.ones(3), 500))
        finally:
            torch._dynamo.set_recursion_limit(old_dynamo_recursion_limit)
            sys.setrecursionlimit(old_recursion_limit)

    @unittest.skipIf(
        sys.version_info < (3, 12) or sys.version_info >= (3, 14),
        "only 3.12, 3.13 affected by c recursion limit",
    )
    def test_dynamo_set_recursion_limit_usage(self):
        old_dynamo_recursion_limit = torch._dynamo.get_recursion_limit()
        try:
            torch._dynamo.set_recursion_limit(500)
            self.assertEqual(torch._dynamo.get_recursion_limit(), 500)

            @torch.compile(backend="eager", dynamic=False)
            def fn(x, n):
                if n == 0:
                    return x
                return fn(x, n - 1) + 1

            # a limit of 500 should be lower than the default limit
            with self.assertWarnsRegex(RuntimeWarning, "new c_recursion limit"):
                fn(torch.ones(3), 5)

            with self.assertRaisesRegex(ValueError, "recursion limit"):
                torch._dynamo.set_recursion_limit(0)

            self.assertEqual(torch._dynamo.get_recursion_limit(), 500)
        finally:
            torch._dynamo.set_recursion_limit(old_dynamo_recursion_limit)

    @expectedFailureDynamic
    @torch._dynamo.testing.lru_cache_reordering(True)
    def test_dynamo_default_lru_cache_behavior(self):
        @torch.compile(backend="eager")
        def fn(x):
            return x + 10

        torch._dynamo.reset()
        if torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
            fn._torchdynamo_orig_callable.__code__
        ):
            raise AssertionError("Expected no cache entries after reset")

        # Step 1: Compile a static shapes graph
        x = torch.randn(10, 10)
        fn(x)
        a = torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
            fn._torchdynamo_orig_callable.__code__
        )
        self.assertEqual(len(a), 1)
        static_shapes_cache_entry = a[0]

        # Step 2: Compile a dynamic shapes graph
        y = torch.randn(20, 20)
        fn(y)
        b = torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
            fn._torchdynamo_orig_callable.__code__
        )
        self.assertEqual(len(b), 2)
        self.assertEqual(b[1], static_shapes_cache_entry)
        dynamic_shapes_cache_entry = b[0]

        # Step 3: Run with Step 1's inputs
        # LRU cache will match against dynamic shape graph first
        fn(x)
        c = torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
            fn._torchdynamo_orig_callable.__code__
        )
        self.assertEqual(len(c), 2)
        self.assertEqual(c[0], dynamic_shapes_cache_entry)
        self.assertEqual(c[1], static_shapes_cache_entry)

    @expectedFailureDynamic
    def test_dynamo_disable_lru_cache_behavior(self):
        @torch.compile(backend="eager")
        def fn(x):
            return x + 10

        def run():
            torch._dynamo.reset()
            if torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
                fn._torchdynamo_orig_callable.__code__
            ):
                raise AssertionError("Expected no cache entries after reset")

            # Step 1: Compile a static shapes graph
            x = torch.randn(10, 10)
            fn(x)
            a = torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
                fn._torchdynamo_orig_callable.__code__
            )
            self.assertEqual(len(a), 1)
            static_shapes_cache_entry = a[0]

            # Step 2: Compile a dynamic shapes graph
            y = torch.randn(20, 20)
            fn(y)
            b = torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
                fn._torchdynamo_orig_callable.__code__
            )
            self.assertEqual(len(b), 2)
            self.assertEqual(b[0], static_shapes_cache_entry)
            dynamic_shapes_cache_entry = b[1]

            # Step 3: Run with Step 1's inputs
            # LRU cache is disabled, we should still have static entry first
            fn(x)
            c = torch._C._dynamo.eval_frame._debug_get_cache_entry_list(
                fn._torchdynamo_orig_callable.__code__
            )
            self.assertEqual(len(c), 2)
            self.assertEqual(c[0], static_shapes_cache_entry)
            self.assertEqual(c[1], dynamic_shapes_cache_entry)

        with torch._dynamo.testing.lru_cache_reordering(False):
            run()

    def test_nested_compile_in_tensor_subclass_handling(self):
        def dequantize_impl(int4_data, scales):
            int8_data = torch.stack([int4_data << 4 >> 4, int4_data >> 4], dim=-1)
            fp32_data = int8_data.float().view(*scales.shape, -1) * scales.unsqueeze(-1)
            return fp32_data.flatten(-2).to(scales.dtype)

        dequantize = torch.compile(dequantize_impl, backend="aot_eager")

        class MyEmbedding(nn.Module):
            def __init__(self, num_embeds, embed_dim):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(num_embeds, embed_dim))

            def forward(self, x):
                return F.embedding(x, self.weight)

        class Int4Tensor(torch.Tensor):
            @staticmethod
            def __new__(cls, int4_data, scales):
                shape = int4_data.shape
                return torch.Tensor._make_wrapper_subclass(
                    cls,
                    shape[:-1] + (shape[-1] * 2,),
                    dtype=scales.dtype,
                    device=scales.device,
                )

            def __init__(self, int4_data, scales):
                self.int4_data = int4_data
                self.scales = scales

            def __tensor_flatten__(self):
                return ["int4_data", "scales"], []

            def __repr__(self):
                return f"Int4Tensor(shape={tuple(self.shape)}, device={self.device})"

            @classmethod
            def __tensor_unflatten__(
                cls, tensor_data_dict, tensor_attributes, outer_size, outer_stride
            ):
                return cls(tensor_data_dict["int4_data"], tensor_data_dict["scales"])

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is F.embedding:
                    input = args[0]
                    weight = args[1]
                    return dequantize(
                        F.embedding(input, weight.int4_data),
                        F.embedding(input, weight.scales),
                    )
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **kwargs)

            @classmethod
            def __torch_dispatch__(cls, func, types, args, kwargs):
                kwargs = kwargs or {}
                if func is torch.ops.aten.detach.default:
                    x = args[0]
                    return Int4Tensor(x.int4_data, x.scales)
                raise NotImplementedError(func)

        indices = torch.tensor([3, 17])
        int4_data = torch.randint(-128, 127, size=(100, 16), dtype=torch.int8)
        scales = torch.randn(100, 1)
        embedding = MyEmbedding(100, 32)
        embedding.weight = nn.Parameter(Int4Tensor(int4_data, scales))

        compiled = torch.compile(embedding, backend="aot_eager")
        result = compiled(indices)
        expected = dequantize_impl(
            F.embedding(indices, int4_data), F.embedding(indices, scales)
        )

        self.assertEqual(result, expected)

    def test_nested_compile_allowed_in_custom_aot_fw_compiler(self):
        from functorch.compile import aot_function

        inner_backend = EagerAndRecordGraphs()

        def inner_fn(x):
            return x.sin() + 1

        def fw_compiler(gm, example_inputs):
            torch.compile(inner_fn, backend=inner_backend, fullgraph=True)(
                torch.randn(4)
            )
            return gm

        def f(x):
            return x.cos() + 1

        compiled = aot_function(f, fw_compiler=fw_compiler)
        compiled(torch.randn(4))

        self.assertEqual(len(inner_backend.graphs), 1)

    # https://github.com/pytorch/pytorch/issues/190171
    @parametrize(
        "kind",
        ["module_method", "plain_method", "classmethod", "staticmethod", "function"],
    )
    def test_getattr_on_compiled_method(self, kind):
        # torch.compile(obj.meth) stores the bound method in
        # _torchdynamo_inline. A method owns no __dict__ and forwards lookups to
        # __func__, so materializing its __dict__ used to raise AttributeError.
        # staticmethod/function are controls: those are plain functions.
        class Mod(torch.nn.Module):
            def meth(self, x):
                return x

        class Plain:
            def meth(self, x):
                return x

            @classmethod
            def cls_meth(cls, x):
                return x

            @staticmethod
            def stat(x):
                return x

        def free_fn(x):
            return x

        target = {
            "module_method": Mod().meth,
            "plain_method": Plain().meth,
            "classmethod": Plain.cls_meth,
            "staticmethod": Plain().stat,
            "function": free_fn,
        }[kind]
        wrapped = torch.compile(target, backend="eager")

        def fn(x):
            return x + 1, wrapped.__name__, wrapped.__qualname__

        x = torch.zeros(1)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(expected, actual)

    # https://github.com/pytorch/pytorch/issues/190171
    def test_getfullargspec_on_dynamo_ctx_method(self):
        # What pytorch-lightning does: rebind a step method to a dynamo-wrapped
        # version, then introspect its signature from inside the traced region.
        traced = []

        def takes_param(fn, name):
            if hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__
            return name in inspect.getfullargspec(fn).args

        class Model(torch.nn.Module):
            def step(self, x, dataloader_iter=None):
                traced.append(takes_param(self.step, "dataloader_iter"))
                return x * 2

            def forward(self, x):
                return self.step(x)

        model = Model()
        compiled = torch.compile(model, backend="eager")
        model.step = compiled.dynamo_ctx(model.step)

        expected = takes_param(model.step, "dataloader_iter")
        compiled(torch.randn(4))
        self.assertEqual(traced, [expected])

    @parametrize("kind", ["compile", "lru_cache", "script_if_tracing"])
    def test_wrapper_function_identity(self, kind):
        # A wrapper is not the function it wraps. WrapperUserFunctionVariable
        # stands for the wrapper, so identity must compare against it and not
        # against the inline target reached via attr_to_trace.
        from torch.jit import _script_if_tracing

        def g(x):
            return x + 1

        wrapped = {
            "compile": lambda: torch.compile(g, backend="eager"),
            "lru_cache": lambda: functools.lru_cache(g),
            "script_if_tracing": lambda: _script_if_tracing(g),
        }[kind]()

        def fn(x):
            return x + 1, (wrapped is g), (g is wrapped)

        x = torch.zeros(1)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(expected, actual)


instantiate_parametrized_tests(ReproEvalFrameTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
