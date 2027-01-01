# Owner(s): ["module: dynamo"]

import dataclasses
import functools
import os
import random
import tempfile
from unittest.mock import patch

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._functorch._aot_autograd.autograd_cache as autograd_cache
from torch._dynamo import config as dynamo_config
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd.autograd_cache import (
    AOTAutogradCache,
    autograd_cache_key,
    BypassAOTAutogradCache,
    sanitize_gm_for_cache,
)
from torch._functorch._aot_autograd.schemas import AOTConfig, CacheableAOTConfig
from torch._guards import TracingContext
from torch._inductor import config as inductor_config
from torch._inductor.standalone_compile import (
    autograd_cache_key as standalone_compile_autograd_cache_key,
    CompiledArtifact,
    standalone_compile,
)
from torch._inductor.utils import fresh_cache
from torch._subclasses import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


@torch._dynamo.allow_in_graph
def _opaque_scale(x):
    return x * 2.0


@inductor_config.patch("fx_graph_cache", True)
@instantiate_parametrized_tests
class AOTAutogradCachePicklerTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def default_config(self):
        return AOTConfig(
            fw_compiler=None,
            bw_compiler=None,
            inference_compiler=None,
            partition_fn=None,
            decompositions={},
            num_params_buffers=0,
            aot_id=0,
            keep_inference_input_mutations=False,
            dynamic_shapes=True,
            aot_autograd_arg_pos_to_source=None,
            is_export=False,
            no_tangents=False,
            enable_log=False,
            precompile_backend_id=None,
        )

    def _get_dynamo_output(self, fn, *args, **kwargs):
        # Reset dynamo between runs
        torch._dynamo.reset()
        fx_graph = None
        example_inputs = None

        def compiler(gm, inputs, **kwargs):
            nonlocal fx_graph
            nonlocal example_inputs
            fx_graph = gm
            example_inputs = inputs
            return gm

        g = torch.compile(fn, backend=compiler, fullgraph=True)
        result = g(*args, **kwargs)
        return (result, fx_graph, example_inputs)

    def gen_cache_key(self, f, config, inputs=None, act_input_paths=()):
        if inputs is None:
            inputs = [torch.ones(3)]
        _, fx_g, example_inputs = self._get_dynamo_output(f, *inputs)
        shape_env = ShapeEnv()
        ctx = TracingContext(FakeTensorMode(shape_env=shape_env))
        # Needs a shape env for FxGraphCache.check_can_cache to pass.
        # Not needed for actual key calculation.
        with torch._guards.tracing(ctx):
            with sanitize_gm_for_cache(fx_g):
                return autograd_cache_key(
                    fx_g,
                    example_inputs,
                    config,
                    None,
                    act_input_paths=act_input_paths,
                )

    @parametrize("strict_mode", ["autograd_cache", "precompile"])
    def test_compiled_graph_wrapper_skips_lookup_in_strict_mode(self, strict_mode):
        def hook(compiled, graph_name, *, graph_role):
            return compiled

        _, graph, inputs = self._get_dynamo_output(lambda x: x.sin(), torch.ones(3))
        config = self.default_config()
        context = TracingContext(FakeTensorMode(shape_env=ShapeEnv()))
        with (
            fresh_cache(),
            torch._guards.tracing(context),
            functorch_config.patch(
                compiled_graph_wrapper=hook,
                strict_autograd_cache=strict_mode == "autograd_cache",
            ),
            dynamo_config.patch(strict_precompile=strict_mode == "precompile"),
        ):
            keys = []
            for _ in range(2):
                compiled, updated_config = AOTAutogradCache.try_load(
                    graph, inputs, config, None, local=True, remote=False
                )
                self.assertIsNone(compiled)
                self.assertIsNotNone(updated_config.cache_info)
                keys.append(updated_config.cache_info.cache_key)
            self.assertEqual(keys[0], keys[1])
            self.assertIsNone(config.cache_info)

    @parametrize("aot", [False, True])
    def test_standalone_wrapper_preserves_save_and_reload(self, aot):
        invocations = []

        def hook(compiled, graph_name, *, graph_role):
            @functools.wraps(compiled)
            def replacement(*args):
                invocations.append(graph_role)
                return compiled(*args)

            replacement._boxed_call = getattr(compiled, "_boxed_call", False)
            return replacement

        graph = torch.fx.symbolic_trace(lambda x: (torch.sin(x) * 2,))
        inp = torch.randn(8)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "artifact")
            with fresh_cache(), functorch_config.patch(compiled_graph_wrapper=hook):
                key, _ = standalone_compile_autograd_cache_key(
                    graph, [inp], dynamic_shapes="from_example_inputs", aot=aot
                )
                self.assertIsInstance(key, str)
                compiled = standalone_compile(
                    graph,
                    [inp],
                    dynamic_shapes="from_example_inputs",
                    options={},
                    aot=aot,
                )
                self.assertEqual(compiled(inp), graph(inp))
                self.assertEqual(invocations, ["inference"])
                if not aot:
                    self.assertTrue(compiled.is_saveable())
                compiled.save(path=path)
            invocations.clear()
            with fresh_cache():
                loaded = CompiledArtifact.load(path=path)
                self.assertEqual(loaded(inp), graph(inp))
            self.assertEqual(invocations, [])

    @functorch_config.patch({"bypass_autograd_cache_key": True})
    def test_fallback_nonce_cache_dirs_are_unique(self):
        def fn(x):
            return x.sin()

        config = self.default_config()
        with (
            fresh_cache(),
            patch.object(
                autograd_cache,
                "check_cacheable",
                side_effect=BypassAOTAutogradCache("test fallback"),
            ),
        ):
            random.seed(0)
            key1, _ = self.gen_cache_key(fn, config)
            random.seed(0)
            key2, _ = self.gen_cache_key(fn, config)

            AOTAutogradCache._write_to_local_cache(key1, b"first")
            AOTAutogradCache._write_to_local_cache(key2, b"second")

            self.assertNotEqual(key1, key2)
            self.assertCountEqual(
                os.listdir(AOTAutogradCache._get_tmp_dir()), [key1, key2]
            )

    def test_basic_hash_key(self):
        def fn(x):
            return x.sin().cos()

        config = self.default_config()
        # Check hash is stable on multiple runs
        c1 = self.gen_cache_key(fn, config)
        c2 = self.gen_cache_key(fn, config)
        self.assertEqual(c1, c2)

    def test_region_activation_memory_budget_cache_key(self):
        def make_fn(budget):
            def fn(x):
                size = x.shape[0]
                with torch.autograd.graph.region_activation_memory_budget(budget):
                    return x.sin() + size

            return fn

        config = self.default_config()
        low = self.gen_cache_key(make_fn(0.2), config)
        high = self.gen_cache_key(make_fn(0.7), config)
        low_again = self.gen_cache_key(make_fn(0.2), config)
        self.assertNotEqual(low, high)
        self.assertEqual(low, low_again)

    def test_constant_annotation_cache_key(self):
        def make_fn(value):
            def fn(x):
                with torch.fx.traceback.annotate({"knob": value}):
                    return x.sin()

            return fn

        config = self.default_config()
        keys = [
            self.gen_cache_key(make_fn(v), config)[0] for v in (0, 1, True, 1.0, "a")
        ]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(keys[0], self.gen_cache_key(make_fn(0), config)[0])

    def test_region_activation_memory_budget_coverage_config_cache_key(self):
        def fn(x):
            x = x.sin()
            with torch.autograd.graph.region_activation_memory_budget(0.2):
                return x.cos()

        config = self.default_config()
        with functorch_config.patch(
            activation_memory_budget_require_full_coverage=True
        ):
            strict = self.gen_cache_key(fn, config)
        with functorch_config.patch(
            activation_memory_budget_require_full_coverage=False
        ):
            permissive = self.gen_cache_key(fn, config)
            permissive_again = self.gen_cache_key(fn, config)
        self.assertNotEqual(strict, permissive)
        self.assertEqual(permissive, permissive_again)

    def test_runtime_only_configs_do_not_change_key(self):
        def fn(x):
            return x.sin().cos()

        config = self.default_config()
        config2 = self.default_config()
        config2 = dataclasses.replace(config2, aot_id=1)
        config3 = self.default_config()
        config3 = dataclasses.replace(config3, fw_compiler=lambda gm, inputs: gm)

        c1 = self.gen_cache_key(fn, config)
        c2 = self.gen_cache_key(fn, config2)
        c3 = self.gen_cache_key(fn, config3)
        self.assertEqual(c1, c2)
        self.assertEqual(c1, c3)

    def test_to_cacheable_strips_runtime_only_fields(self):
        config = self.default_config()
        config = dataclasses.replace(
            config,
            fw_compiler=lambda gm, inputs: gm,
            bw_compiler=lambda gm, inputs: gm,
            partition_fn=lambda *args: args,
            decompositions=None,
            inference_compiler=lambda gm, inputs: gm,
            static_input_indices=[0],
            precompile_backend_id="backend",
        )

        cacheable = config.to_cacheable()

        self.assertIsInstance(cacheable, CacheableAOTConfig)
        self.assertEqual(cacheable.static_input_indices, [0])
        self.assertEqual(cacheable.precompile_backend_id, "backend")
        self.assertFalse(hasattr(cacheable, "fw_compiler"))

    def test_different_cacheable_configs(self):
        def fn(x):
            return x.sin().cos()

        base_config = self.default_config()
        base = self.gen_cache_key(fn, base_config)

        config_with_static_inputs = self.default_config()
        config_with_static_inputs = dataclasses.replace(
            config_with_static_inputs, static_input_indices=[0]
        )
        self.assertNotEqual(base, self.gen_cache_key(fn, config_with_static_inputs))

        config_with_backend = self.default_config()
        config_with_backend = dataclasses.replace(
            config_with_backend, precompile_backend_id="backend"
        )
        self.assertNotEqual(base, self.gen_cache_key(fn, config_with_backend))

    def test_different_act_input_paths(self):
        def fn(x):
            return x.sin().cos()

        config = self.default_config()
        base = self.gen_cache_key(fn, config)
        top_level_act = self.gen_cache_key(fn, config, act_input_paths=[(0, ())])
        nested_act = self.gen_cache_key(
            fn, config, act_input_paths=[(0, ("_local_tensor",))]
        )

        self.assertNotEqual(base, top_level_act)
        self.assertNotEqual(top_level_act, nested_act)

    def test_different_graphs(self):
        def fn(x):
            return x.cos().sin()

        def fn2(x):
            return x.sin().cos()

        config = self.default_config()
        c1 = self.gen_cache_key(fn, config)
        c2 = self.gen_cache_key(fn2, config)
        self.assertNotEqual(c1, c2)

    def test_different_configs(self):
        def fn(x):
            return x.cos().sin()

        config = self.default_config()
        config2 = self.default_config()
        config2 = dataclasses.replace(config2, dynamic_shapes=False)
        c1 = self.gen_cache_key(fn, config)
        c2 = self.gen_cache_key(fn, config2)
        self.assertNotEqual(c1, c2)

    def test_incompatible_function(self):
        @torch._dynamo.allow_in_graph
        class AllowInGraphFunc(torch.autograd.Function):
            @staticmethod
            def forward(_, x):
                torch._dynamo.graph_break()
                return x.sin()

        def fn(x):
            return AllowInGraphFunc.apply(x)

        config = self.default_config()
        self.assertRaises(
            BypassAOTAutogradCache, lambda: self.gen_cache_key(fn, config)
        )

    def test_private_namespace(self):
        # TODO: anyone who monkeypatches a **public** function into torch namespace with @allow_in_graph
        # could still break our sanity check and cache something bad. But that's an edge case we'll take the risk on.
        # Monkeypatch some random private function into torch, see that it fails
        @torch._dynamo.allow_in_graph
        def my_private_fun(x):
            return x.sin()

        with patch("torch._my_priv", new=my_private_fun, create=True):

            def fn(x):
                return torch._my_priv(x)

            config = self.default_config()
            self.assertRaises(
                BypassAOTAutogradCache, lambda: self.gen_cache_key(fn, config)
            )

    def test_incompatible_function_in_autograd_function_body(self):
        # The fwd body is hashed as code but the allow_in_graph call it makes is not.
        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return _opaque_scale(x)

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        def fn(x):
            return MyAutogradFunction.apply(x)

        config = self.default_config()
        inputs = [torch.ones(3, requires_grad=True)]
        self.assertRaisesRegex(
            BypassAOTAutogradCache,
            "_opaque_scale",
            lambda: self.gen_cache_key(fn, config, inputs),
        )

    def test_incompatible_function_in_autograd_function_backward_body(self):
        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 3.0

            @staticmethod
            def backward(ctx, grad_output):
                return _opaque_scale(grad_output)

        def fn(x):
            return MyAutogradFunction.apply(x)

        config = self.default_config()
        inputs = [torch.ones(3, requires_grad=True)]
        self.assertRaisesRegex(
            BypassAOTAutogradCache,
            "_opaque_scale",
            lambda: self.gen_cache_key(fn, config, inputs),
        )

    def test_autograd_function_body_with_tensor_methods_is_cacheable(self):
        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.sin().sum(0, keepdim=True)

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                return grad_output.expand_as(x) * x.cos()

        def fn(x):
            return MyAutogradFunction.apply(x)

        config = self.default_config()
        inputs = [torch.ones(3, requires_grad=True)]
        self.gen_cache_key(fn, config, inputs)

    def test_incompatible_function_in_nested_compile_region(self):
        from torch.compiler import nested_compile_region

        @nested_compile_region
        def inner(x):
            return _opaque_scale(x).sum()

        def fn(x):
            return inner(x) + inner(x.cos())

        config = self.default_config()
        self.assertRaisesRegex(
            BypassAOTAutogradCache,
            "_opaque_scale",
            lambda: self.gen_cache_key(fn, config),
        )

    def test_nested_compile_region_with_tensor_methods_is_cacheable(self):
        from torch.compiler import nested_compile_region

        @nested_compile_region
        def inner(x):
            return x.sin().sum()

        def fn(x):
            return inner(x) + inner(x.cos())

        config = self.default_config()
        self.gen_cache_key(fn, config)

    @dynamo_config.patch(use_graph_deduplication=True)
    def test_graph_deduplication_region_with_tensor_methods_is_cacheable(self):
        # Deduplicated regions become invoke_subgraph bodies; their placeholders
        # must carry example_value so Tensor method calls on them pass the check.
        def inner(x, y):
            return x.sum() + (y * 2).sum()

        def fn(x, y):
            return inner(x, y) * inner(x, y.sin())

        captured = []

        def backend(gm, example_inputs):
            captured.append(gm)
            return gm

        config = self.default_config()
        inputs = [torch.ones(3), torch.ones(3)]
        torch._dynamo.reset()
        torch.compile(fn, backend=backend, fullgraph=True)(*inputs)
        self.assertTrue(
            any(
                n.target is torch.ops.higher_order.invoke_subgraph
                for n in captured[0].graph.nodes
            ),
            "expected graph deduplication to produce an invoke_subgraph",
        )
        self.gen_cache_key(fn, config, inputs)

    def test_autocast_no_dtype_in_graph_keys_ambient_dtype(self):
        # torch.autocast(device) with no dtype traces _enter_autocast(device,
        # None, ...), which picks up the ambient autocast dtype at runtime, so
        # that dtype must be in the key even though autocast is disabled when
        # the key is computed. See #191106.
        def fn(x):
            with torch.autocast("cpu"):
                return (x @ x).relu().sum()

        config = self.default_config()
        inputs = [torch.randn(4, 4)]
        key1 = self.gen_cache_key(fn, config, inputs=inputs)
        self.assertEqual(key1, self.gen_cache_key(fn, config, inputs=inputs))
        orig_dtype = torch.get_autocast_dtype("cpu")
        torch.set_autocast_dtype("cpu", torch.float16)
        try:
            key2 = self.gen_cache_key(fn, config, inputs=inputs)
        finally:
            torch.set_autocast_dtype("cpu", orig_dtype)
        self.assertNotEqual(key1, key2)

    def test_inference_mode_in_graph_is_cacheable(self):
        # torch.inference_mode used *inside* a compiled region traces
        # _enter_inference_mode/_exit_inference_mode nodes into the graph. Same
        # bug class as autocast (see #191106): behavior is fully determined by
        # the enabled arg, which is hashed into the cache key.
        def fn(x):
            with torch.inference_mode():
                return (x @ x).relu().sum()

        _, gm, _ = self._get_dynamo_output(fn, torch.randn(4, 4))
        targets = {n.target for n in gm.graph.nodes}
        self.assertIn(torch.autograd.grad_mode._enter_inference_mode, targets)
        config = self.default_config()
        # Should not raise BypassAOTAutogradCache
        self.gen_cache_key(fn, config, inputs=[torch.randn(4, 4)])

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_refs_tensor_in_graph_is_cacheable(self):
        # torch.tensor(data) with a data-dependent scalar in `data` traces a raw
        # torch._refs.tensor node instead of decomposing (see
        # torch/_dynamo/variables/_torch_handlers_tensors.py). Its behavior is
        # fully determined by its args (the data list, whose scalars are graph
        # nodes/constants), so it must be cacheable. See #191106.
        def fn(x):
            return torch.tensor([x.sum().item(), 2.0, 3.0])

        _, gm, _ = self._get_dynamo_output(fn, torch.randn(4))
        self.assertIn(torch._refs.tensor, {n.target for n in gm.graph.nodes})
        config = self.default_config()
        # Should not raise BypassAOTAutogradCache
        self.gen_cache_key(fn, config, inputs=[torch.randn(4)])

    @torch._inductor.config.patch({"freezing": True})
    def test_freezing(self):
        def fn(x):
            return x.cos().sin()

        config = self.default_config()
        self.assertRaises(
            BypassAOTAutogradCache, lambda: self.gen_cache_key(fn, config)
        )

    def test_private_builtin(self):
        # _foreach_add is a private torch function, but
        # it's also a builtin_function_or_method, so it should be allowed to be cached
        # since dynamo allows it in the graph
        def fn(x, b):
            y = (x, x)
            return torch._foreach_add(y, b)

        config = self.default_config()
        r1 = self.gen_cache_key(fn, config, inputs=[torch.ones(3), 1])
        r2 = self.gen_cache_key(fn, config, inputs=[torch.ones(3), 2])
        self.assertNotEqual(r1, r2)

    def test_nn_module_with_params(self):
        class MyMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seq = torch.nn.Parameter(torch.ones((3, 3)))

            def forward(self, x):
                return self.seq + x

        config = self.default_config()
        # Different inputs and parameters, but all the same size
        c1 = self.gen_cache_key(MyMod(), config, inputs=[torch.ones((3, 3))])
        c2 = self.gen_cache_key(MyMod(), config, inputs=[torch.ones((3, 3))])
        self.assertEqual(c1, c2)

    def test_normal_torch_function(self):
        @torch._dynamo.allow_in_graph
        def fn(x):
            y = torch.sin(x)
            z = torch.cos(x)
            w = y + z
            w.abs()
            return w

        config = self.default_config()
        self.gen_cache_key(fn, config)

    def test_safe_torchfunction(self):
        def fn(x):
            a = x.size()
            b = torch.Size([3, 3])
            c = a == b
            x = torch.sym_int(9)
            y = torch.sym_float(x)
            z = torch.sym_int(torch.sym_sqrt(y))
            result = torch.sym_sum([x, y, z])
            return (c, result)

        config = self.default_config()
        self.gen_cache_key(fn, config, inputs=[torch.ones((3, 3))])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
