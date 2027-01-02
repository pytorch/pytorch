# Owner(s): ["module: dynamo"]

import contextlib
import dataclasses
import functools
import operator
import os
import pickle
import random
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._functorch._aot_autograd.autograd_cache as autograd_cache
from torch._dynamo import config as dynamo_config
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd.autograd_cache import (
    _CanonicalSetMetadata,
    AOTAutogradCache,
    AOTAutogradCachePickler,
    autograd_cache_key,
    BypassAOTAutogradCache,
    check_cacheable,
    check_node_safe,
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


@contextlib.contextmanager
def _fake_process_group(rank=0, world_size=2):
    """Context manager for setting up and tearing down a fake process group."""
    import torch.distributed as c10d
    from torch.testing._internal.distributed.fake_pg import FakeStore

    fake_store = FakeStore()
    c10d.init_process_group("fake", store=fake_store, rank=rank, world_size=world_size)
    try:
        yield
    finally:
        c10d.destroy_process_group()


@dataclasses.dataclass
class _MockEntryForPickleTest:
    """Module-level mock entry for pickle tests, so pickle errors come from fields not the class."""

    picklable_field: str
    unpicklable_field: object

    def pre_save(self):
        pass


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

    def test_numpy_wrapper_requires_torch_numpy_target(self):
        def not_torch_numpy(x):
            return x.sin()

        wrapper = torch._dynamo.utils.numpy_to_tensor_wrapper(not_torch_numpy)
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.call_function(wrapper, (x,))
        graph.output(y)
        gm = torch.fx.GraphModule({}, graph)

        with self.assertRaisesRegex(
            BypassAOTAutogradCache, "Unsupported call_function target"
        ):
            check_cacheable(gm)

    def test_call_method_bypass_names_the_method_and_the_receiver(self):
        graph = torch.fx.Graph()
        xs = graph.placeholder("xs")
        value = graph.call_function(torch.sym_int, (xs,))
        graph.output(graph.call_method("size", (value,)))
        gm = torch.fx.GraphModule({}, graph)

        with self.assertRaises(BypassAOTAutogradCache) as ctx:
            check_cacheable(gm)
        message = str(ctx.exception)
        self.assertIn("'size'", message)
        self.assertIn("target=torch.sym_int", message)
        self.assertIn("example_value", message)

    def test_call_method_bypass_formats_bound_builtin_receiver(self):
        graph = torch.fx.Graph()
        xs = graph.placeholder("xs")
        receiver = graph.call_function([].append, (xs,))
        method = graph.call_method("size", (receiver,))

        with self.assertRaises(BypassAOTAutogradCache) as ctx:
            check_node_safe(method)
        self.assertIn("%append : call_function", str(ctx.exception))

    def test_call_method_bypass_names_unsupported_method(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["example_value"] = torch.empty(0)
        method = graph.call_method("size", (x,))
        method.target = operator.getitem

        with self.assertRaisesRegex(
            BypassAOTAutogradCache,
            r"Unsupported call_method method <built-in function getitem>$",
        ):
            check_node_safe(method)

    def test_numpy_wrapper_cache_key_does_not_cache_unknown_callable_ids(self):
        torch._dynamo.utils._torch_numpy_callable_cache_key_by_id.cache_clear()

        def not_torch_numpy(x):
            return x

        self.assertIsNone(
            torch._dynamo.utils._torch_numpy_callable_cache_key(not_torch_numpy)
        )
        cache_info = (
            torch._dynamo.utils._torch_numpy_callable_cache_key_by_id.cache_info()
        )
        self.assertEqual(
            cache_info.currsize,
            0,
        )

    def test_numpy_wrapper_accepts_torch_numpy_alias_target(self):
        import torch._numpy as tnp

        for target in (tnp.abs, tnp.absolute):
            wrapper = torch._dynamo.utils.numpy_to_tensor_wrapper(target)
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            y = graph.call_function(wrapper, (x,))
            graph.output(y)
            gm = torch.fx.GraphModule({}, graph)

            check_cacheable(gm)
            self.assertIsNotNone(torch._dynamo.utils.numpy_wrapper_cache_key(wrapper))

    def test_numpy_wrapper_rejects_spoofed_torch_numpy_target(self):
        def spoofed_round(x):
            return x.sin()

        spoofed_round.__module__ = "torch._numpy._funcs_impl"
        spoofed_round.__qualname__ = "round"
        spoofed_round.__name__ = "round"

        wrapper = torch._dynamo.utils.numpy_to_tensor_wrapper(spoofed_round)
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.call_function(wrapper, (x,))
        graph.output(y)
        gm = torch.fx.GraphModule({}, graph)

        with self.assertRaisesRegex(
            BypassAOTAutogradCache, "Unsupported call_function target"
        ):
            check_cacheable(gm)

    def test_numpy_wrapper_rejects_subclass(self):
        import torch._numpy as tnp

        class CustomWrapper(torch._dynamo.utils.numpy_to_tensor_wrapper):
            def __call__(self, x):
                return x

        wrapper = CustomWrapper(tnp.round)
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.call_function(wrapper, (x,))
        graph.output(y)
        gm = torch.fx.GraphModule({}, graph)

        with self.assertRaisesRegex(
            BypassAOTAutogradCache, "Unsupported call_function target"
        ):
            check_cacheable(gm)

    def test_numpy_wrapper_hash_distinguishes_safe_wrappers(self):
        import torch._numpy as tnp

        def make_gm(target):
            wrapper = torch._dynamo.utils.numpy_to_tensor_wrapper(target)
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            y = graph.call_function(wrapper, (x,))
            graph.output(y)
            return torch.fx.GraphModule({}, graph)

        round_gm = make_gm(tnp.round)
        sin_gm = make_gm(tnp.sin)

        check_cacheable(round_gm)
        check_cacheable(sin_gm)

        self.assertNotEqual(
            AOTAutogradCachePickler(round_gm).get_hash(round_gm),
            AOTAutogradCachePickler(sin_gm).get_hash(sin_gm),
        )

    def test_graph_module_hash_preserves_kernel_idx_strings(self):
        def make_gm(message):
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            graph.call_function(torch._assert, (True, message))
            graph.output(x)
            return torch.fx.GraphModule({}, graph)

        gm1 = make_gm("kernel_idx = 1")
        gm2 = make_gm("kernel_idx = 2")

        check_cacheable(gm1)
        check_cacheable(gm2)

        self.assertNotEqual(
            AOTAutogradCachePickler(gm1).get_hash(gm1),
            AOTAutogradCachePickler(gm2).get_hash(gm2),
        )

    def test_graph_module_hash_with_string_annotation_globals(self):
        # Under `from __future__ import annotations`, symbolic_trace records
        # string annotations, and codegen emits them as `str` globals.
        def make_gm(annotation):
            def pack(x: annotation) -> annotation:
                return x * 2

            return torch.fx.symbolic_trace(pack)

        gm1 = make_gm("torch.Tensor")
        gm2 = make_gm("torch.Tensor")
        # Sanitizes to the same global name as "torch.Tensor", so the
        # generated code is the same and only the global's value differs.
        gm3 = make_gm("torch_Tensor")
        self.assertEqual(gm1.code, gm3.code)
        self.assertIn(
            "torch.Tensor",
            [obj for obj in gm1.recompile().globals.values() if isinstance(obj, str)],
        )

        self.assertEqual(
            AOTAutogradCachePickler(gm1).get_hash(gm1),
            AOTAutogradCachePickler(gm2).get_hash(gm2),
        )
        self.assertNotEqual(
            AOTAutogradCachePickler(gm1).get_hash(gm1),
            AOTAutogradCachePickler(gm3).get_hash(gm3),
        )

    def test_sanitize_gm_for_cache(self):
        def fn(x):
            y = torch.sin(x)
            z = torch.cos(x)
            w = y + z
            w.abs()
            return w

        _, fx_g, example_inputs = self._get_dynamo_output(fn, torch.ones(3))

        ctx = TracingContext(FakeTensorMode(shape_env=ShapeEnv()))
        with torch._guards.tracing(ctx):
            fx_g.meta = {"foo": "bar"}
            fx_g.compile_subgraph_reason = "Blah"
            config = self.default_config()
            # autograd_cache_key now applies sanitize_gm_for_cache
            # internally, so the result is the same whether we wrap the
            # call or not.
            with sanitize_gm_for_cache(fx_g):
                c1 = autograd_cache_key(fx_g, example_inputs, config, None)
            c3 = autograd_cache_key(fx_g, example_inputs, config, None)

            fx_g.meta = {"foo": "baz"}
            fx_g.compile_subgraph_reason = None
            with sanitize_gm_for_cache(fx_g):
                c2 = autograd_cache_key(fx_g, example_inputs, config, None)
            c4 = autograd_cache_key(fx_g, example_inputs, config, None)

            self.assertEqual(c1, c2)
            self.assertEqual(c1, c3)
            self.assertEqual(c1, c4)

    def test_dill_serialization_with_inner_functions(self):
        """
        Test that with dill, we can now serialize graphs that contain inner functions
        in node metadata. Standard pickle would fail on these because inner functions
        are not defined at module level, but dill serializes function code objects and
        closures directly.
        """
        from torch.fx._graph_pickler import GraphPickler, Options
        from torch.utils._import_utils import import_dill

        dill = import_dill()
        if dill is None:
            self.skipTest("dill not available")

        def fn(x):
            return x.sin().cos()

        _, fx_g, example_inputs = self._get_dynamo_output(fn, torch.ones(3))

        def inner_helper(x):
            return x * 2

        for node in fx_g.graph.nodes:
            node.meta["inner_fn"] = inner_helper

        options = Options(node_metadata_key_filter=None)
        serialized = GraphPickler.dumps(fx_g, options)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        deserialized = GraphPickler.loads(serialized, fake_mode)

        self.assertIsInstance(deserialized, torch.fx.GraphModule)
        for node in deserialized.graph.nodes:
            self.assertIn("inner_fn", node.meta)
            self.assertEqual(node.meta["inner_fn"](5), 10)

    def test_pickle_entry_with_unpicklable_field(self):
        from weakref import WeakValueDictionary

        # WeakValueDictionary's internal 'remove' callback is unpicklable
        weak_dict = WeakValueDictionary()
        entry = _MockEntryForPickleTest(
            picklable_field="test",
            unpicklable_field=weak_dict,
        )

        with self.assertLogs(
            "torch._functorch._aot_autograd.autograd_cache", level="WARNING"
        ) as log_context:
            result = AOTAutogradCache._pickle_entry(entry, remote=False)

        self.assertIsNone(result)
        self.assertEqual(len(log_context.output), 1)
        self.assertIn(
            "WeakValueDictionary.__init__.<locals>.remove",
            log_context.output[0],
        )

    def test_pickle_entry_with_lambda(self):
        entry = _MockEntryForPickleTest(
            picklable_field="test",
            unpicklable_field=lambda x: x,  # lambdas are unpicklable
        )

        with (
            patch("torch._logging.trace_structured") as mock_trace,
            self.assertLogs(
                "torch._functorch._aot_autograd.autograd_cache", level="WARNING"
            ) as log_context,
        ):
            result = AOTAutogradCache._pickle_entry(entry, remote=False)

        self.assertIsNone(result)
        self.assertEqual(len(log_context.output), 1)
        self.assertIn(
            """AOTAutogradCachePicklerTests.test_pickle_entry_with_lambda.<locals>.<lambda>""",
            log_context.output[0],
        )
        mock_trace.assert_called_once()
        call_args = mock_trace.call_args
        self.assertEqual(call_args[0][0], "artifact")
        metadata = call_args[1]["metadata_fn"]()
        self.assertEqual(metadata["name"], "aotautograd_cache_pickle_failure")
        self.assertEqual(metadata["encoding"], "json")

    @functorch_config.patch("strict_autograd_cache", True)
    def test_pickle_entry_strict_mode_raises(self):
        entry = _MockEntryForPickleTest(
            picklable_field="test",
            unpicklable_field=lambda x: x,
        )

        # Python 3.14+ raises PicklingError with "Can't pickle local object"
        # Earlier versions raise AttributeError with "Can't get local object"
        with self.assertRaisesRegex(
            (AttributeError, pickle.PicklingError),
            r"AOTAutogradCachePicklerTests.test_pickle_entry_strict_mode_raises.<locals>.<lambda>",
        ):
            AOTAutogradCache._pickle_entry(entry, remote=False)

    def test_stabilize_set_deterministic_order(self):
        """set/frozenset must produce a deterministic canonical form with
        container type preserved, so cache keys are stable across processes
        and set/frozenset don't collide."""
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = AOTAutogradCachePickler(gm)

        dtype_set = {"float32", "bfloat16", "float16", "int8", "uint8"}
        result = pickler._stabilize_tensor_subclass_metadata(dtype_set)
        expected_elements = tuple(sorted(dtype_set, key=pickle.dumps))
        self.assertEqual(
            result,
            _CanonicalSetMetadata(container_type=set, elements=expected_elements),
        )

        # frozenset preserves its own type
        result_fs = pickler._stabilize_tensor_subclass_metadata(frozenset(dtype_set))
        self.assertEqual(
            result_fs,
            _CanonicalSetMetadata(container_type=frozenset, elements=expected_elements),
        )

        # set and frozenset must NOT collide
        self.assertNotEqual(result, result_fs)

    def test_stabilize_set_in_dict_deterministic(self):
        """set nested inside metadata returned by __tensor_flatten__
        must be converted to a canonical form."""
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = AOTAutogradCachePickler(gm)

        metadata = {
            "ragged_idx": 1,
            "allowed_ops": {"add", "mul", "sub"},
        }
        result = pickler._stabilize_tensor_subclass_metadata(metadata)
        expected_ops = tuple(sorted(metadata["allowed_ops"], key=pickle.dumps))
        self.assertEqual(
            result["allowed_ops"],
            _CanonicalSetMetadata(container_type=set, elements=expected_ops),
        )
        self.assertEqual(result["ragged_idx"], 1)

    def test_stabilize_nested_frozenset_in_set(self):
        """frozenset elements inside a set must be recursively stabilized."""
        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = AOTAutogradCachePickler(gm)

        nested = {frozenset({"a", "b"}), frozenset({"c"})}
        result = pickler._stabilize_tensor_subclass_metadata(nested)
        self.assertIsInstance(result, _CanonicalSetMetadata)
        self.assertEqual(result.container_type, set)
        expected = tuple(
            sorted(
                (
                    _CanonicalSetMetadata(
                        container_type=frozenset,
                        elements=tuple(sorted(inner, key=pickle.dumps)),
                    )
                    for inner in nested
                ),
                key=pickle.dumps,
            )
        )
        self.assertEqual(result.elements, expected)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_dtensor_fake_script_object_mesh_cache_key(self):
        from torch._library.fake_class_registry import FakeScriptObject
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Replicate
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

        with _fake_process_group():
            mesh = DeviceMesh("cpu", torch.arange(2))
            fake_mesh = FakeScriptObject(
                mesh,
                f"{DeviceMesh.__module__}.{DeviceMesh.__qualname__}",
                mesh,
            )
            local_tensor = torch.zeros(4, 4)
            tensor_meta = TensorMeta(
                local_tensor.shape, local_tensor.stride(), local_tensor.dtype
            )
            fake_mesh_dtensor = DTensor(
                local_tensor,
                DTensorSpec(
                    fake_mesh,
                    (Replicate(),),
                    tensor_meta=tensor_meta,
                ),
                requires_grad=False,
            )
            real_mesh_dtensor = DTensor(
                local_tensor,
                DTensorSpec(
                    mesh,
                    (Replicate(),),
                    tensor_meta=tensor_meta,
                ),
                requires_grad=False,
            )

            pickler = AOTAutogradCachePickler(
                torch.fx.GraphModule({}, torch.fx.Graph())
            )
            self.assertEqual(
                pickler.get_hash(fake_mesh_dtensor),
                pickler.get_hash(real_mesh_dtensor),
            )

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_dtensor_different_placements_different_cache_key(self):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate, Shard

        with _fake_process_group():
            mesh = init_device_mesh("cpu", (2,))

            local_tensor = torch.zeros(4, 4)
            dtensor_replicate = DTensor.from_local(local_tensor, mesh, [Replicate()])
            dtensor_shard = DTensor.from_local(local_tensor, mesh, [Shard(0)])

            def fn(x):
                return x.sin()

            # Get dynamo output for replicate
            torch._dynamo.reset()
            fx_graph = None

            def compiler(gm, inputs, **kwargs):
                nonlocal fx_graph
                fx_graph = gm
                return gm

            g = torch.compile(fn, backend=compiler, fullgraph=True)
            g(dtensor_replicate)

            pickler = AOTAutogradCachePickler(fx_graph)
            cache_key_replicate = pickler.get_hash(dtensor_replicate)
            cache_key_shard = pickler.get_hash(dtensor_shard)

            # Different placements should produce different cache keys
            self.assertNotEqual(
                cache_key_replicate,
                cache_key_shard,
                "DTensor with Replicate() should have different cache key than Shard(0)",
            )

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @parametrize("compile_on_one_rank", (False, True))
    def test_dtensor_coordinate_cache_key(self, compile_on_one_rank):
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Replicate

        with (
            _fake_process_group(),
            torch.compiler.config.patch(compile_on_one_rank=compile_on_one_rank),
        ):
            mesh0 = DeviceMesh("cpu", [0, 1])
            mesh1 = DeviceMesh("cpu", [0, 1], _rank=1)
            local_tensor = torch.zeros(4, 4)
            dt0 = DTensor.from_local(
                local_tensor, mesh0, [Replicate()], run_check=False
            )
            dt1 = DTensor.from_local(
                local_tensor, mesh1, [Replicate()], run_check=False
            )

            pickler = AOTAutogradCachePickler(
                torch.fx.GraphModule({}, torch.fx.Graph())
            )
            if compile_on_one_rank:
                self.assertEqual(pickler.get_hash(dt0), pickler.get_hash(dt1))
            else:
                self.assertNotEqual(pickler.get_hash(dt0), pickler.get_hash(dt1))

            # XLA meshes omit _coordinate_on_dim and must still hash cleanly.
            xla_mesh = DeviceMesh("xla", [0, 1], _init_backend=False)
            self.assertIsInstance(xla_mesh._stable_hash(), str)

    def test_reducer_override_fallthrough_for_unpicklable_types(self):
        """
        Test that AOTAutogradCachePickler falls through to the parent class
        reducer_override for types that are not tensor subclasses but are
        unpicklable (e.g. pybind11 enums).
        """

        class FakeReduceOp:
            """Simulates a pybind11 enum that cannot be pickled."""

            def __init__(self, name):
                self.name = name

            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle 'FakeReduceOp' object")

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = AOTAutogradCachePickler(gm)

        obj_a = FakeReduceOp("SUM")
        obj_b = FakeReduceOp("SUM")
        obj_c = FakeReduceOp("PRODUCT")

        # Should not raise — parent's reducer_override handles it
        data_a = pickler.dumps(obj_a)
        data_b = pickler.dumps(obj_b)
        data_c = pickler.dumps(obj_c)

        # Same value -> same hash
        self.assertEqual(data_a, data_b)
        # Different value -> different hash
        self.assertNotEqual(data_a, data_c)

    def test_stabilize_weakref_containers(self):
        """
        Test that _stabilize_tensor_subclass_metadata converts weakref
        containers (WeakValueDictionary, WeakKeyDictionary, WeakSet) to
        picklable equivalents. These containers are not picklable because
        their __init__ defines a local callback function that pickle
        cannot resolve.
        """
        import weakref

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = AOTAutogradCachePickler(gm)

        v1, v2, v3 = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()

        wvd = weakref.WeakValueDictionary({"k": v1})
        wkd = weakref.WeakKeyDictionary({v2: "val"})
        ws = weakref.WeakSet([v3])

        metadata = {"wvd": wvd, "wkd": wkd, "ws": ws, "normal": "value"}
        result = pickler._stabilize_tensor_subclass_metadata(metadata)

        self.assertIsInstance(result["wvd"], dict)
        self.assertIsInstance(result["wkd"], dict)
        self.assertIsInstance(result["ws"], set)
        self.assertEqual(len(result["wvd"]), 1)
        self.assertEqual(len(result["wkd"]), 1)
        self.assertEqual(len(result["ws"]), 1)
        self.assertEqual(result["normal"], "value")

        pickle.dumps(result)

    def test_tensor_subclass_with_weakref_metadata_cache_key(self):
        """
        Test that a tensor subclass whose __tensor_flatten__ returns metadata
        containing a WeakValueDictionary can generate a stable cache key.
        Regression test for https://github.com/pytorch/pytorch/issues/189293
        """
        import weakref

        from torch.utils._python_dispatch import return_and_correct_aliasing

        class WeakRefMetaTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data, weak_meta=None):
                return torch.Tensor._make_wrapper_subclass(
                    cls, data.shape, dtype=data.dtype, device=data.device
                )

            def __init__(self, data, weak_meta=None):
                self._data = data
                self._weak_meta = weak_meta or weakref.WeakValueDictionary()

            def __tensor_flatten__(self):
                return ["_data"], {"weak_meta": self._weak_meta}

            @classmethod
            def __tensor_unflatten__(
                cls, inner_tensors, metadata, outer_size, outer_stride
            ):
                return cls(inner_tensors["_data"], weak_meta=metadata.get("weak_meta"))

            @classmethod
            def __torch_dispatch__(cls, func, types, args, kwargs):
                def unwrap(t):
                    return t._data if isinstance(t, WeakRefMetaTensor) else t

                def wrap(t):
                    if isinstance(t, torch.Tensor):
                        return WeakRefMetaTensor(t)
                    return t

                out = func(
                    *torch.utils._pytree.tree_map(unwrap, args),
                    **torch.utils._pytree.tree_map(unwrap, kwargs or {}),
                )
                out_wrapped = torch.utils._pytree.tree_map(wrap, out)
                if isinstance(out_wrapped, WeakRefMetaTensor):
                    return return_and_correct_aliasing(func, args, kwargs, out_wrapped)
                return out_wrapped

        v = torch.nn.Module()
        weak_meta = weakref.WeakValueDictionary({"k": v})

        gm = torch.fx.GraphModule({}, torch.fx.Graph())
        pickler = AOTAutogradCachePickler(gm)
        t = WeakRefMetaTensor(torch.randn(4, 4), weak_meta=weak_meta)

        hash_val = pickler.get_hash(t)
        self.assertIsInstance(hash_val, str)
        self.assertTrue(len(hash_val) > 0)

        # Same tensor should produce the same hash
        hash_val2 = pickler.get_hash(t)
        self.assertEqual(hash_val, hash_val2)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
