# Owner(s): ["module: dynamo"]

import contextlib
import copy
import dataclasses
import functools
import multiprocessing
import operator
import os
import pickle
import random
import shutil
import tempfile
import unittest
from collections.abc import Sequence
from typing import Literal
from unittest.mock import patch

import numpy as np

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._functorch._aot_autograd
import torch._functorch._aot_autograd.autograd_cache as autograd_cache
import torch._functorch.aot_autograd as aot_autograd
import torch._inductor.compile_fx as compile_fx
from torch._dynamo import config as dynamo_config
from torch._dynamo.utils import counters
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
from torch._inductor.custom_graph_pass import (
    CustomGraphPass,
    CustomGraphPassType,
    CustomRuntimeEstimator,
)
from torch._inductor.runtime.runtime_utils import cache_dir
from torch._inductor.runtime.triton_compat import tl, triton
from torch._inductor.standalone_compile import (
    autograd_cache_key as standalone_compile_autograd_cache_key,
    CompiledArtifact,
    standalone_compile,
)
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import fresh_cache, InputType
from torch._subclasses import FakeTensorMode
from torch.compiler._cache import CacheArtifactManager
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_BF16
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    subtest,
    TEST_CUDA,
    TEST_WITH_ASAN,
    TEST_WITH_SLOW,
    TEST_XPU,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, requires_triton
from torch.testing._internal.triton_utils import requires_gpu_and_triton
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils._triton import get_triton_version
from torch.utils.checkpoint import (
    checkpoint,
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)


ACC_TYPE = acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
HAS_ACCELERATOR = torch.accelerator.is_available()


def _acc_supports_bf16():
    if not HAS_ACCELERATOR:
        return False
    if ACC_TYPE == "cuda":
        return PLATFORM_SUPPORTS_BF16
    return True


ACC_SUPPORTS_BF16 = _acc_supports_bf16()
device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)


# Module-level so the cache key can round-trip this callable by import path.
def _wrapped_hash_target(x):
    return x + 1


_OPAQUE_SCALE = [2.0]


# Module-level so the cache key can round-trip this callable by import path.
# A local function's "<locals>" qualname would fail before the stale-hit path.
@torch._dynamo.allow_in_graph
def _opaque_global_scale(x):
    return x * _OPAQUE_SCALE[0]


@torch._dynamo.allow_in_graph
def _opaque_scale(x):
    return x * 2.0


class CustomPreGradPassRemoveIdentMuls(CustomGraphPass):
    """
    Pre-grad pass that removes redundant identity multiplications (1 * x).
    """

    def __call__(self, g: torch.fx.Graph) -> None:
        for n in g.nodes:
            if n.op == "call_function" and n.target is operator.mul:
                lhs, rhs = n.args
                if lhs == 1:
                    n.replace_all_uses_with(rhs)
                    g.erase_node(n)

    def uuid(self):
        return "custom_pre_grad_pass_remove_ident_muls_v1"


class CustomPreGradPassRemoveIdentMulsNoUUID(CustomPreGradPassRemoveIdentMuls):
    def uuid(self):
        return None


custom_pre_grad_pass_remove_ident_muls = CustomPreGradPassRemoveIdentMuls()
custom_pre_grad_pass_remove_ident_muls_wo_uuid = (
    CustomPreGradPassRemoveIdentMulsNoUUID()
)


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


def aot_eager_regional_inductor():
    """
    Regional inductor backend for AOT autograd.
    Uses regional_inductor as both forward and backward compiler.
    """
    from torch._dynamo.backends.common import aot_autograd
    from torch.fx.passes.regional_inductor import regional_inductor

    return aot_autograd(
        fw_compiler=regional_inductor,
        bw_compiler=regional_inductor,
    )


def saved_tensors_hooks_to_gm(
    pack_fn,
    unpack_fn,
    pack_cache_hash=None,
    unpack_cache_hash=None,
    symbolic_tracing=True,
    inp_fn=None,
):
    if symbolic_tracing:
        pack_gm = torch.fx.symbolic_trace(pack_fn)
        unpack_gm = torch.fx.symbolic_trace(unpack_fn)
    else:
        from functorch import make_fx

        if inp_fn:
            inp = inp_fn()
        else:
            inp = torch.randn(2, 3)
            torch._dynamo.mark_dynamic(inp, 0)
            torch._dynamo.mark_dynamic(inp, 1)
        pack_out = pack_fn(inp)
        pack_gm = make_fx(pack_fn)(inp)
        unpack_gm = make_fx(unpack_fn)(pack_out)

    def set_manual_hash(g, manual_hash):
        for node in g.nodes:
            if node.meta and node.meta.get("is_wrapped", False):
                node.meta["user_cache_hash"] = manual_hash

    if pack_cache_hash:
        set_manual_hash(pack_gm.graph, pack_cache_hash)
    if unpack_cache_hash:
        set_manual_hash(unpack_gm.graph, unpack_cache_hash)
    return pack_gm, unpack_gm


def amax_to_scale(
    amax: torch.Tensor,
    float8_dtype: torch.dtype,
    round_scales_to_power_of_2: bool = False,
):
    amax = amax.to(torch.float64)
    res = torch.finfo(float8_dtype).max / torch.clamp(amax, min=1e-12)
    res = res.to(torch.float32)
    return res


# Must be at module level to use fx.wrap
@torch.fx.wrap
def _pack_fp8_with_scale_wrap(x):
    if not x.dtype.is_floating_point:
        return x

    amax = torch.max(torch.abs(x))
    scale = amax_to_scale(amax, torch.float8_e5m2)
    x_scaled = x.to(torch.float32) * scale
    x_fp8 = x_scaled.to(torch.float8_e5m2)
    return x.dtype, scale, x_fp8


@torch.fx.wrap
def _unpack_fp8_with_scale_wrap(x):
    if isinstance(x, torch.Tensor):
        return x

    dtype, scale, x_fp8 = x
    y = x_fp8.to(torch.float32) / scale
    return y.to(dtype)


class CacheKeyEquivalenceMixin:
    """Mixin that verifies the standalone autograd_cache_key API produces the
    same key as the internal compilation pipeline for every torch.compile
    invocation in the test."""

    def setUp(self):
        super().setUp()
        self._compile_fx_patcher = self._install_compile_fx_patcher()
        self._compile_fx_patcher.start()

    def _install_compile_fx_patcher(self):
        real_compile_fx = torch._inductor.compile_fx.compile_fx

        def capturing_compile_fx(mod, example_inputs_, **kwargs):
            mod.recompile()
            mod_code = mod.code

            # Record standalone key before invoking the inner compile_fx function.
            standalone_key = standalone_debug_lines = None
            standalone_bypassed = False
            try:
                standalone_key, standalone_debug_lines = compile_fx.autograd_cache_key(
                    mod, example_inputs_, ignore_shape_env=False
                )
            except (BypassAOTAutogradCache, NotImplementedError):
                standalone_bypassed = True
            mod.recompile()
            self.assertEqual(
                mod.code,
                mod_code,
                "compile_fx.autograd_cache_key must not mutate the model",
            )

            # Setup to capture the ground truth key.
            captured_gt_key = captured_gt_debug_lines = None
            real_cache_key = autograd_cache.autograd_cache_key

            def capturing_cache_key(
                mod, ei, config, compiler_config_extra=None, act_input_paths=()
            ):
                nonlocal captured_gt_key, captured_gt_debug_lines
                result = real_cache_key(
                    mod, ei, config, compiler_config_extra, act_input_paths
                )
                captured_gt_key, captured_gt_debug_lines = result
                return result

            # Setup to capture pre grad changes.
            captured_pre_grad_change = False
            real_run_pre_grad_passes = torch._inductor.compile_fx.run_pre_grad_passes

            def capturing_run_pre_grad_passes(
                mod_inner: GraphModule, example_inputs_: Sequence[InputType]
            ) -> torch.fx.GraphModule:
                nonlocal captured_pre_grad_change
                mod_inner.recompile()
                mod_inner_code = mod_inner.code
                result = real_run_pre_grad_passes(mod_inner, example_inputs_)
                mod_inner.recompile()
                captured_pre_grad_change = mod_inner.code != mod_inner_code
                return result

            # Invoke the inner compile_fx function with capture patches.
            with (
                patch(
                    "torch._functorch._aot_autograd.autograd_cache.autograd_cache_key",
                    side_effect=capturing_cache_key,
                ),
                patch(
                    "torch._inductor.compile_fx.run_pre_grad_passes",
                    side_effect=capturing_run_pre_grad_passes,
                ),
            ):
                result = real_compile_fx(mod, example_inputs_, **kwargs)

            # Verify standalone key matches the one produced during compilation.
            if not standalone_bypassed and not captured_pre_grad_change:
                self.assertEqual(
                    standalone_key,
                    captured_gt_key,
                    "standalone cache key differs from compile_fx cache key",
                )

            return result

        return patch(
            "torch._inductor.compile_fx.compile_fx",
            side_effect=capturing_compile_fx,
        )

    def tearDown(self):
        self._compile_fx_patcher.stop()
        super().tearDown()


@instantiate_parametrized_tests
class AOTAutogradCacheTests(CacheKeyEquivalenceMixin, InductorTestCase):
    def setUp(self):
        """
        Reset all counters and caches before each unit test
        """
        super().setUp()
        counters.clear()
        self._clear_all_caches()

    def _clear_all_caches(self):
        """
        Clear every cache, including AOTAutogradCache and FXCache
        """
        torch._inductor.codecache.FxGraphCache.clear()
        AOTAutogradCache.clear()
        CacheArtifactManager.clear()
        self._clear_dynamo_and_codecache()

    def _clear_dynamo_and_codecache(self):
        """
        Clear unrelated caches, like dynamo and PyCodeCache
        """
        torch._dynamo.reset()
        torch._inductor.codecache.PyCodeCache.cache_clear(purge=True)

    @functorch_config.patch({"enable_autograd_cache": True})
    @inductor_config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "compile_threads": 1,
        }
    )
    def test_local_cache_stats(self):
        from torch._inductor.remote_cache import cache_stats

        cache_stats._stats.clear()

        def fn(x, y):
            return x * 2 + y

        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        a = torch.rand(25)
        b = torch.rand(25)
        compiled_fn(a, b)

        stats = cache_stats._stats.get("LocalAOTAutogradCache")
        self.assertIsNotNone(stats)
        self.assertEqual(stats.miss, 1)
        self.assertEqual(stats.put, 1)
        self.assertEqual(stats.hit, 0)

        self._clear_dynamo_and_codecache()
        compiled_fn(a, b)

        self.assertEqual(stats.hit, 1)
        cache_stats._stats.clear()

    @requires_triton()
    @functorch_config.patch({"enable_autograd_cache": True})
    @inductor_config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "autotune_local_cache": True,
        }
    )
    @parametrize("device", (GPU_TYPE, "cpu"))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    @parametrize("dynamic", (False, True))
    def test_cache_hot_load(self, device, dtype, dynamic):
        """
        Verify that we can populate and hot load functions from the cache.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if device == "cuda" and dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            raise unittest.SkipTest("requires SM80 or later")

        def fn(x, y):
            return x.sin() @ y

        a = torch.rand(100, 100, dtype=dtype, device=device, requires_grad=True)
        b = torch.rand(100, 100, dtype=dtype, device=device, requires_grad=True)

        # Record artifacts
        with fresh_cache():
            compiled_fn = torch.compile(fn, dynamic=dynamic)  # noqa: UNSPECIFIED_BACKEND

            # A first call should miss in the cache.
            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            compiled_result.sum().backward()
            if hasattr(a, "_dynamo_propagated_dynamic_indices"):
                del a._dynamo_propagated_dynamic_indices
            self.assertEqual(eager_result, compiled_result)
            if functorch_config.bundled_autograd_cache:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)
            else:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        artifacts = torch.compiler.save_cache_artifacts()

        self.assertIsNotNone(artifacts)

        artifact_bytes, cache_info = artifacts

        autotune_expect = 2 if device == GPU_TYPE else 0

        if functorch_config.bundled_autograd_cache:
            self.assertEqual(len(cache_info.inductor_artifacts), 0)
        else:
            self.assertEqual(len(cache_info.inductor_artifacts), 2)
        self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
        self.assertEqual(len(cache_info.aot_autograd_artifacts), 1)
        self.assertEqual(len(cache_info.pgo_artifacts), 0)

        self._clear_all_caches()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # We did not load anything so dont hit yet
        with fresh_cache():
            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            self.assertEqual(eager_result, compiled_result)
            compiled_result.sum().backward()
            if hasattr(a, "_dynamo_propagated_dynamic_indices"):
                del a._dynamo_propagated_dynamic_indices
            if functorch_config.bundled_autograd_cache:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)
            else:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 4)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        self._clear_all_caches()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # Hot load and hit
        with fresh_cache():
            cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)
            if functorch_config.bundled_autograd_cache:
                self.assertEqual(len(cache_info.inductor_artifacts), 0)
            else:
                self.assertEqual(len(cache_info.inductor_artifacts), 2)
            self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
            self.assertEqual(len(cache_info.aot_autograd_artifacts), 1)
            self.assertEqual(len(cache_info.pgo_artifacts), 0)

            eager_result = fn(a, b)
            compiled_result = compiled_fn(a, b)
            compiled_result.sum().backward()
            if hasattr(a, "_dynamo_propagated_dynamic_indices"):
                del a._dynamo_propagated_dynamic_indices
            self.assertEqual(eager_result, compiled_result)
            if functorch_config.bundled_autograd_cache:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            else:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 4)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 2)
            self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_nested_invoke_subgraph(self):
        """
        A subgraph HOP nested inside another subgraph must not defeat the cache.

        Loading a cached GraphModule re-traces it symbolically, which calls
        invoke_subgraph with Proxy operands; rejecting those makes every load
        fail, so the entry is saved on every run and never hit.
        """
        from torch.compiler import nested_compile_region

        @nested_compile_region
        def inner(x, y):
            return torch.sigmoid(torch.matmul(x, y))

        @nested_compile_region
        def outer(x, y):
            return inner(x, y) + inner(y, x)

        def fn(x, y):
            return outer(x, y) + outer(y, x)

        x = torch.randn(8, 8, requires_grad=True)
        y = torch.randn(8, 8, requires_grad=True)
        compiled_fn = torch.compile(fn, backend="inductor", fullgraph=True)

        compiled_fn(x, y).sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

        self._clear_dynamo_and_codecache()
        compiled_fn(x, y).sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_basic(self):
        """
        Verify the interactions between FXGraphCache and AOTAutogradCache.
        """

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn, backend="inductor")

        # A first call should miss in the cache.
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # A second call should hit. (First reset so in-memory guards
        # don't prevent compilation).
        self._clear_dynamo_and_codecache()
        self.assertEqual(fn(a, b), compiled_fn(a, b))

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_compiled_graph_wrapper_skips_lookup_and_saves(self):
        """
        An active hook skips lookup while preserving saves and subsequent hits.
        """
        hook_calls: list[str] = []

        def hook(compiled, graph_name, *, graph_role):
            hook_calls.append(graph_role)
            return compiled

        def fn(x):
            return x.sin() * 2

        a = torch.rand(8)
        compiled_fn = torch.compile(fn, backend="inductor")
        self.assertEqual(fn(a), compiled_fn(a))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        with functorch_config.patch(compiled_graph_wrapper=hook):
            for _ in range(2):
                self._clear_dynamo_and_codecache()
                self.assertEqual(fn(a), compiled_fn(a))
        self.assertEqual(hook_calls, ["inference", "inference"])
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 3)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 3)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

        self._clear_dynamo_and_codecache()
        self.assertEqual(fn(a), compiled_fn(a))
        self.assertEqual(hook_calls, ["inference", "inference"])
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(enable_autograd_cache=True, compiled_graph_wrapper=None)
    @parametrize("warm_cache", [False, True])
    def test_late_compiled_graph_wrapper_only_wraps_uncached_backward(self, warm_cache):
        hook_calls: list[str] = []

        def hook(compiled, graph_name, *, graph_role):
            hook_calls.append(graph_role)
            return compiled

        def fn(x):
            return x.sin() * 2

        compiled_fn = torch.compile(fn, backend="inductor", dynamic=False)
        if warm_cache:
            seed = torch.randn(8, requires_grad=True)
            compiled_fn(seed).sum().backward()
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
            self._clear_dynamo_and_codecache()
            counters.clear()

        inp = torch.randn(8, requires_grad=True)
        output = compiled_fn(inp)
        self.assertEqual(output, fn(inp))
        self.assertEqual(
            counters["aot_autograd"]["autograd_cache_hit"], int(warm_cache)
        )
        self.assertEqual(
            counters["aot_autograd"]["autograd_cache_miss"], int(not warm_cache)
        )
        with functorch_config.patch(compiled_graph_wrapper=hook):
            output.sum().backward()

        self.assertEqual(inp.grad, inp.detach().cos() * 2)
        self.assertEqual(hook_calls, [] if warm_cache else ["backward"])

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_storage_overlap_unbacked(self):
        """
        Unbacked sizes make the overlap of inputs that share a storage
        undecidable, which must not keep the graph out of the cache.
        """

        def fn(x, y):
            return x.sum() + y.sum()

        def make_args():
            base = torch.arange(10.0)
            x, y = base[:6], base[2:]
            torch._dynamo.decorators.mark_unbacked(x, 0)
            torch._dynamo.decorators.mark_unbacked(y, 0)
            return x, y

        compiled_fn = torch.compile(fn, backend="inductor")
        self.assertEqual(fn(*make_args()), compiled_fn(*make_args()))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)

        self._clear_dynamo_and_codecache()
        self.assertEqual(fn(*make_args()), compiled_fn(*make_args()))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("dynamic", (False, True))
    def test_input_mutation_storage_overlap(self, dynamic):
        """
        Graphs traced with disjoint vs. overlapping mutated inputs must get
        separate cache entries, and a cache hit must still guard on the input
        storage overlap so the other aliasing pattern recompiles.
        """

        def fn(x, y):
            x.add_(1)
            y.clamp_(min=0)
            return x.clone()

        def disjoint():
            a = torch.full((3,), -10.0)
            return a, a.clone()

        def aliased():
            a = torch.full((3,), -10.0)
            return a, a.view(-1)

        compiled_fn = torch.compile(fn, backend="inductor", dynamic=dynamic)

        def check(make_args):
            eager_args, compiled_args = make_args(), make_args()
            self.assertEqual(fn(*eager_args), compiled_fn(*compiled_args))
            self.assertEqual(eager_args, compiled_args)

        for make_args in (disjoint, aliased):
            check(make_args)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

        self._clear_dynamo_and_codecache()
        for make_args in (disjoint, aliased):
            check(make_args)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {
            "enable_autograd_cache": True,
            "autograd_cache_allow_custom_autograd_functions": True,
        }
    )
    @parametrize("dynamic", (False, True))
    def test_input_mutation_in_bw_storage_overlap(self, dynamic):
        """
        A cache hit for a graph whose input is mutated only in the backward
        must still guard on the input storage overlap, so the other aliasing
        pattern recompiles.
        """

        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf, y):
                ctx.save_for_backward(buf, y)
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                buf, y = ctx.saved_tensors
                before = y.clone()
                buf.add_(1)
                return grad * 2 + (y - before), None, None

        def fn(x, buf, y):
            return Fn.apply(x, buf, y)

        def disjoint():
            return torch.ones(4, requires_grad=True), torch.zeros(4), torch.zeros(4)

        def aliased():
            buf = torch.zeros(4)
            return torch.ones(4, requires_grad=True), buf, buf.view(-1)

        compiled_fn = torch.compile(fn, backend="inductor", dynamic=dynamic)

        def check(make_args):
            eager_args, compiled_args = make_args(), make_args()
            fn(*eager_args).sum().backward()
            compiled_fn(*compiled_args).sum().backward()
            self.assertEqual(eager_args, compiled_args)
            self.assertEqual(eager_args[0].grad, compiled_args[0].grad)

        for make_args in (disjoint, aliased):
            check(make_args)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

        self._clear_dynamo_and_codecache()
        for make_args in (disjoint, aliased):
            check(make_args)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {
            "enable_autograd_cache": True,
            "autograd_cache_allow_custom_autograd_functions": True,
        }
    )
    def test_input_mutation_in_bw_storage_overlap_killswitch(self):
        """
        With the storage-overlap partition guard killswitch off, a cache hit
        installs no overlap guard, so the graph must not depend on input
        aliasing that is only mutated in the backward, including when the entry
        was written with the killswitch on.
        """

        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf, y):
                ctx.save_for_backward(buf)
                return x * 2 + y

            @staticmethod
            def backward(ctx, grad):
                (buf,) = ctx.saved_tensors
                buf.add_(1)
                return grad * 2, None, None

        def fn(x, buf, y):
            return Fn.apply(x, buf, y)

        def disjoint():
            return torch.ones(4, requires_grad=True), torch.zeros(4), torch.ones(4)

        def aliased():
            buf = torch.zeros(4)
            return torch.ones(4, requires_grad=True), buf, buf.view(-1)

        def check(make_args):
            eager_args, compiled_args = make_args(), make_args()
            eager_out, compiled_out = fn(*eager_args), compiled_fn(*compiled_args)
            self.assertEqual(eager_out, compiled_out)
            eager_out.sum().backward()
            compiled_out.sum().backward()
            self.assertEqual(eager_args, compiled_args)

        compiled_fn = torch.compile(fn, backend="inductor")
        check(aliased)
        self._clear_dynamo_and_codecache()
        knob = "pytorch/compiler:aot_autograd_storage_overlap_partition_guard"
        with patch(
            "torch._utils_internal.justknobs_check",
            side_effect=lambda name, default=True: default and name != knob,
        ):
            check(aliased)
            check(disjoint)
            self._clear_dynamo_and_codecache()
            check(aliased)
            check(disjoint)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_lookup_races_with_concurrent_clear(self):
        """
        The local cache root is shared by every process of this user, so another
        process can clear it while we are looking a key up. That must degrade to
        a miss rather than raising out of the compile.
        """

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn, backend="inductor")
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        self._clear_dynamo_and_codecache()

        real_listdir = os.listdir
        aotautograd_dir = AOTAutogradCache._get_tmp_dir()

        def clear_then_listdir(path, *args, **kwargs):
            # Stands in for another process rmtree'ing the cache root after we
            # resolved the subdir for this key but before we list it. Only the
            # AOTAutograd cache root is raced; everything else lists normally.
            if os.fspath(path).startswith(aotautograd_dir):
                AOTAutogradCache.clear()
            return real_listdir(path, *args, **kwargs)

        with patch("torch._inductor.codecache.os.listdir", clear_then_listdir):
            self.assertEqual(fn(a, b), compiled_fn(a, b))

        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_save_races_with_concurrent_clear(self):
        """
        A local cache write can lose the same race, with the key's subdir going
        away between write_atomic()'s temp write and its rename. Skipping the
        save is not a bypass and must not fail the compile, even in strict mode.
        """

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25)
        b = torch.rand(5, 5)

        def raise_missing_dir(path, content, make_dirs=False, encode_utf_8=False):
            raise FileNotFoundError(f"No such file or directory: {path}")

        compiled_fn = torch.compile(fn, backend="inductor")
        with patch.object(autograd_cache, "write_atomic", raise_missing_dir):
            self.assertEqual(fn(a, b), compiled_fn(a, b))

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch({"fx_graph_cache": True, "compile_threads": 1})
    @functorch_config.patch({"enable_autograd_cache": True})
    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_act_input_paths_cache_hit(self):
        import torch.distributed._functional_collectives as funcol
        from torch.distributed._functional_collectives import AsyncCollectiveTensor

        def fn(x):
            return x + 1

        compiled_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        wait_calls = []
        orig_wait_tensor = funcol.wait_tensor

        def counting_wait_tensor(t):
            wait_calls.append(1)
            return orig_wait_tensor(t)

        with patch.object(funcol, "wait_tensor", counting_wait_tensor):
            elem = torch.randn(4)
            act = AsyncCollectiveTensor(elem)
            self.assertFalse(act.completed)
            self.assertEqual(compiled_fn(act), elem + 1)
            self.assertTrue(act.completed)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            wait_calls.clear()
            self._clear_dynamo_and_codecache()

            elem = torch.randn(4)
            act = AsyncCollectiveTensor(elem)
            self.assertFalse(act.completed)
            self.assertEqual(compiled_fn(act), elem + 1)
            self.assertTrue(act.completed)
            self.assertGreaterEqual(len(wait_calls), 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_numpy_round_cache_hit(self):
        def fn(x):
            return np.round(x)

        inp = np.array([[1.2, 2.7], [-3.5, 4.5]], dtype=np.float32)
        compiled_fn = torch.compile(fn, backend="inductor")

        np.testing.assert_array_equal(compiled_fn(inp), fn(inp))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        self._clear_dynamo_and_codecache()
        np.testing.assert_array_equal(compiled_fn(inp), fn(inp))

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_vmap(self):
        """
        make
        """

        def fn(x, y):
            f = lambda x, y: (x * y + 1).sum(dim=0)  # noqa: E731
            vmapped = torch.vmap(f)(x, y)
            return vmapped.sum(dim=0)

        x = torch.randn(25, requires_grad=True)
        y = torch.randn(25, requires_grad=True)
        x2 = x.detach().clone().requires_grad_(True)
        y2 = y.detach().clone().requires_grad_(True)

        compiled_fn = torch.compile(fn, backend="inductor")

        # A first call should miss in the cache.
        self.assertEqual(fn(x, y), compiled_fn(x2, y2))
        fn(x, y).sum().backward()
        compiled_fn(x2, y2).sum().backward()
        self.assertEqual(x.grad, x2.grad)
        self.assertEqual(y.grad, y2.grad)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Reset all tensors
        x = torch.randn(25, requires_grad=True)
        y = torch.randn(25, requires_grad=True)
        x2 = x.detach().clone().requires_grad_(True)
        y2 = y.detach().clone().requires_grad_(True)

        # A second call should hit. (First reset so in-memory guards
        # don't prevent compilation).
        self._clear_dynamo_and_codecache()
        self.assertEqual(fn(x, y), compiled_fn(x2, y2))
        fn(x, y).sum().backward()
        compiled_fn(x2, y2).sum().backward()
        self.assertEqual(x.grad, x2.grad)
        self.assertEqual(y.grad, y2.grad)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"autograd_cache_normalize_inputs": True})
    def test_multi_graph_specialization(self):
        """
        Verify multi graph specializations all cache hit
        """

        def fn(x):
            return x * 5

        a = torch.randn(5)
        a8 = torch.randn(8)
        a16 = torch.randn(16)
        torch._dynamo.mark_dynamic(
            a,
            0,
            specialize_on=[
                lambda x: x == 8,
                lambda x: x == 16,
            ],
        )

        compiled_fn = torch.compile(fn, backend="inductor")

        # A first call should miss in the cache.
        compiled_fn(a)
        compiled_fn(a8)
        compiled_fn(a16)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 3)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 3)

        self._clear_dynamo_and_codecache()

        # A second call should hit on all 3 graphs
        compiled_fn(a)
        compiled_fn(a8)
        compiled_fn(a16)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 3)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 3)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 3)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_symbol_specialization(self):
        """
        Verify the symbol specializations don't cause cache miss.
        """

        def fn(x, y, z):
            return (torch.randn(5) + x + y, z * torch.randn(1))

        a = torch.rand(5)
        torch._dynamo.maybe_mark_dynamic(a, 0)
        b = torch.rand(5)
        c = torch.randn(6)
        torch._dynamo.maybe_mark_dynamic(c, 0)

        compiled_fn = torch.compile(fn, backend="inductor")

        # A first call should miss in the cache.
        compiled_fn(a, b, c)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # A second call should hit even if a new dimension is marked as dynamic
        # that is later specialized as part of tracing.
        a = torch.rand(5)
        torch._dynamo.maybe_mark_dynamic(a, 0)
        b = torch.rand(5)
        torch._dynamo.maybe_mark_dynamic(b, 0)
        c = torch.randn(6)
        torch._dynamo.maybe_mark_dynamic(c, 0)
        self._clear_dynamo_and_codecache()

        compiled_fn(a, b, c)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @functorch_config.patch({"enable_autograd_cache": True})
    def test_aot_runtime_trace_joint(self):
        @torch.compile(backend="inductor")
        def f(x):
            tmp = x.sin()
            s0 = tmp.shape[0]
            return tmp.expand(s0, s0)

        x_a = torch.randn(4, requires_grad=True)
        x = TwoTensor(x_a, x_a.clone())
        out = f(x)
        out.sum().backward()

        self._clear_dynamo_and_codecache()
        out = f(x)
        out.sum().backward()

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_clear_fx_graph_cache(self):
        """
        Verify the interactions between FXGraphCache and AOTAutogradCache.
        """

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn, backend="inductor")

        # A first call should miss in the cache.
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Clear FX graph cache: second call should also be a miss
        self._clear_dynamo_and_codecache()
        torch._inductor.codecache.FxGraphCache.clear()
        self.assertEqual(fn(a, b), compiled_fn(a, b))

        if functorch_config.bundled_autograd_cache:
            # Bundled AutogradCache doesn't care if FxGraphCache is cleared
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        else:
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            # We save again into the cache
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"strict_autograd_cache": True})
    @unittest.skipIf(not HAS_ACCELERATOR, "requires accelerator")
    @unittest.skipIf(not (TEST_CUDA or TEST_XPU), "GPU is unavailable")
    @requires_triton()
    def test_non_bundled_to_bundled_config_change(self):
        if functorch_config.bundled_autograd_cache:
            raise unittest.SkipTest("BundledAutogradCache is already enabled")

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25, device=ACC_TYPE)
        b = torch.rand(5, 5, device=ACC_TYPE)

        compiled_fn = torch.compile(fn, backend="inductor")
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Now turn on bundled autograd cache, see that we successfully save again
        with functorch_config.patch({"bundled_autograd_cache": True}):
            torch._dynamo.reset()
            self.assertEqual(fn(a, b), compiled_fn(a, b))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "view_replay_for_aliased_outputs": True}
    )
    def test_view_replay(self):
        def fn(a):
            tmp = a.detach()
            a.mul_(2)
            return a, tmp

        with torch.autograd._force_original_view_tracking(True):
            compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND

        def run_and_check(miss, hit, bypass):
            self._clear_dynamo_and_codecache()

            inp = torch.rand(2, 3)
            compiled_inp = inp.clone().detach()

            with torch.autograd._force_original_view_tracking(True):
                out = fn(inp)
                compiled_out = compiled_fn(compiled_inp)

            self.assertEqual(out, compiled_out)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], miss)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], hit)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], bypass)

        run_and_check(miss=1, hit=0, bypass=0)
        run_and_check(miss=1, hit=1, bypass=0)
        run_and_check(miss=1, hit=2, bypass=0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_invoke_subgraph(self):
        from torch._higher_order_ops.invoke_subgraph import mark_compile_region

        @mark_compile_region
        def gn(x, y):
            return x + y

        @torch.compile(backend="inductor")
        def fn(x, y):
            return gn(x, y) + gn(x, y)

        a = torch.randn(25)
        b = torch.randn(25)

        fn(a, b)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_unsafe_mark_cacheable(self):
        @torch._dynamo.allow_in_graph
        class AllowInGraphFunc(torch.autograd.Function):
            @staticmethod
            def forward(_, x):
                torch._dynamo.graph_break()
                return x.sin()

        @torch.compile  # noqa: UNSPECIFIED_BACKEND
        def fn(x, y, z):
            return AllowInGraphFunc.apply(x)

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)
        z = torch.randn(4, 4)
        args = (x, y, z)

        with self.assertRaisesRegex(
            torch._dynamo.exc.BackendCompilerFailed,
            r".*BypassAOTAutogradCache: Unsupported call_function target .*",
        ):
            fn(*args)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 1)

        self._clear_dynamo_and_codecache()

        # TODO: Fix allow in graph
        raise unittest.SkipTest(
            "Allow in graph produces an unserializable cache artifact"
        )

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_fx_graph_cache_off(self):
        """
        Should not use cache if FXGraphCache is not enabled
        """

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn, backend="inductor")

        # A first call should miss in the cache.
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

        # Clear FX graph cache: second call should also be a miss
        self._clear_dynamo_and_codecache()

        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    @dynamo_config.patch("compiled_autograd", True)
    def test_compiled_autograd_bypass(self):
        # Need to make the compiled autograd graph serializable
        def fn(a, b):
            out = a.cos() + b
            loss = out.sum()
            ga, gb = torch.autograd.grad(loss, inputs=[a, b])

        a = torch.randn(25, requires_grad=True)
        b = torch.randn(25, requires_grad=True)
        compiled_fn = torch.compile(fn, backend="inductor")
        with self.assertRaisesRegex(
            torch._dynamo.exc.BackendCompilerFailed,
            "BypassAOTAutogradCache: Unsupported call_function target torch._dynamo.compiled_autograd.ops.validate_outputs",
        ):
            compiled_fn(a, b)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @dynamo_config.patch("compiled_autograd", True)
    def test_inference_graph_cache_hit_with_compiled_autograd_enabled(self):
        def fn(a, b):
            out = a.cos() + b
            return out.sum()

        a = torch.randn(25)
        b = torch.randn(25)
        compiled_fn = torch.compile(fn, backend="inductor")
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Clear dynamo and run again. Should be a cache hit.
        counters.clear()
        self._clear_dynamo_and_codecache()
        self.assertEqual(fn(a, b), compiled_fn(a, b))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

    @unittest.skipIf(not HAS_ACCELERATOR, "requires accelerator")
    @requires_triton()
    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_custom_autograd_function_miss(self):
        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = x.sin()
                ctx.save_for_backward(y)
                ctx.foo = x.cos()
                return y

            @staticmethod
            def backward(ctx, grad_output):
                result = ctx.saved_tensors[0]
                return grad_output * result + ctx.foo * grad_output

        def fn(a):
            return MyAutogradFunction.apply(a)

        a = torch.randn(5, device=ACC_TYPE, requires_grad=True)
        a = torch.randn(5, device=device_type, requires_grad=True)
        a2 = a.clone().detach_().requires_grad_(True)
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a)
        result.sum().backward()
        self.assertEqual(fn(a), result)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        class MyAutogradFunction(torch.autograd.Function):  # noqa: F811
            # Change the function slightly
            @staticmethod
            def forward(ctx, x):
                y = x.cos()
                ctx.save_for_backward(y)
                ctx.foo = x.sin()
                return y

            @staticmethod
            def backward(ctx, grad_output):
                result = ctx.saved_tensors[0]
                return grad_output * result + ctx.foo * grad_output

        # Clear dynamo and run again. Should be a cache miss.
        counters.clear()
        self._clear_dynamo_and_codecache()
        result = compiled_fn(a2)
        self.assertEqual(fn(a2), result)
        result.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @unittest.skipIf(not HAS_ACCELERATOR, "requires accelerator")
    @requires_triton()
    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_custom_autograd_function_backward_only_change(self):
        """Changing only a constant in backward misses, and a hit gives eager's gradients."""

        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.sin()

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                return grad_output * x.cos() * 2.0

        def fn(a):
            return MyAutogradFunction.apply(a)

        def check_grad(compiled_fn):
            a = torch.randn(5, device=ACC_TYPE, requires_grad=True)
            ref = a.detach().clone().requires_grad_(True)
            compiled_fn(a).sum().backward()
            fn(ref).sum().backward()
            self.assertEqual(a.grad, ref.grad)

        compiled_fn = torch.compile(fn, backend="inductor")
        check_grad(compiled_fn)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        counters.clear()
        self._clear_dynamo_and_codecache()
        check_grad(compiled_fn)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

        class MyAutogradFunction(torch.autograd.Function):  # noqa: F811
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.sin()

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                return grad_output * x.cos() * 3.0

        counters.clear()
        self._clear_dynamo_and_codecache()
        check_grad(compiled_fn)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

    @unittest.skipIf(not HAS_ACCELERATOR, "requires accelerator")
    @requires_triton()
    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_custom_autograd_function(self):
        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = x.sin()
                ctx.save_for_backward(y)
                ctx.foo = x.cos()
                return y

            @staticmethod
            def backward(ctx, grad_output):
                result = ctx.saved_tensors[0]
                return grad_output * result + ctx.foo * grad_output

        def fn(a):
            return MyAutogradFunction.apply(a)

        a = torch.randn(5, device=ACC_TYPE, requires_grad=True)
        a = torch.randn(5, device=device_type, requires_grad=True)
        a2 = a.clone().detach_().requires_grad_(True)
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a)
        result.sum().backward()
        self.assertEqual(fn(a), result)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Clear dynamo and run again. Should be a cache hit.
        counters.clear()
        self._clear_dynamo_and_codecache()
        result = compiled_fn(a2)
        self.assertEqual(fn(a2), result)
        result.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {
            "enable_autograd_cache": True,
            "autograd_cache_allow_custom_autograd_functions": False,
        }
    )
    def test_custom_autograd_function_opt_out(self):
        """With the flag off, a custom autograd.Function graph bypasses the cache."""

        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = x.sin()
                ctx.save_for_backward(y)
                return y

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * ctx.saved_tensors[0]

        def fn(a):
            return MyAutogradFunction.apply(a)

        a = torch.randn(5, device=device_type, requires_grad=True)
        result = torch.compile(fn, backend="inductor")(a)
        result.sum().backward()
        self.assertEqual(fn(a), result)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_custom_autograd_function_with_custom_triton_kernel(self):
        @triton.jit
        def my_jit(x):
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 1)

        @torch._library.triton_op("test::my_triton_op", mutates_args=())
        def my_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone().detach_().requires_grad_(True)
            torch._library.capture_triton(my_jit)[1,](y)
            return y

        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = torch.ops.test.my_triton_op(x)
                ctx.save_for_backward(y)
                ctx.foo = x.cos()
                return y

            @staticmethod
            def backward(ctx, grad_output):
                result = ctx.saved_tensors[0]
                return grad_output * result + ctx.foo * grad_output

        def fn(a):
            return MyAutogradFunction.apply(a)

        a = torch.randn(5, device=GPU_TYPE, requires_grad=True)
        a2 = a.clone().detach_().requires_grad_(True)
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a)
        self.assertEqual(fn(a), result)
        result.sum().backward()

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Clear dynamo and run again. Should be a cache hit.
        counters.clear()
        self._clear_dynamo_and_codecache()
        result = compiled_fn(a2)
        self.assertEqual(fn(a2), result)
        result.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_custom_autograd_function_with_custom_triton_kernel_cache_invalidation(
        self,
    ):
        @triton.jit
        def my_jit(x):
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 1)

        @torch._library.triton_op("test::my_triton_op", mutates_args=())
        def my_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone().detach_().requires_grad_(True)
            torch._library.capture_triton(my_jit)[1,](y)
            return y

        class MyAutogradFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = torch.ops.test.my_triton_op(x)
                ctx.save_for_backward(y)
                ctx.foo = x.cos()
                return y

            @staticmethod
            def backward(ctx, grad_output):
                result = ctx.saved_tensors[0]
                return grad_output * result + ctx.foo * grad_output

        def fn(a):
            return MyAutogradFunction.apply(a)

        a = torch.randn(5, device=GPU_TYPE, requires_grad=True)
        a2 = a.clone().detach_().requires_grad_(True)
        a3 = a.clone().detach_().requires_grad_(True)
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a)
        self.assertEqual(fn(a), result)
        result.sum().backward()

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Clear dynamo and run again. Should be a cache hit.
        counters.clear()
        self._clear_dynamo_and_codecache()
        result = compiled_fn(a2)
        self.assertEqual(fn(a2), result)
        result.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

        # Now modify the source code of my_jit by redefining it
        @triton.jit
        def my_jit(x):  # noqa: F811
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 2)  # Changed from +1 to +2

        @torch._library.triton_op("test::my_triton_op", mutates_args=())
        def my_triton_op(x: torch.Tensor) -> torch.Tensor:  # noqa: F811
            y = x.clone().detach_().requires_grad_(True)
            torch._library.capture_triton(my_jit)[1,](y)
            return y

        # Clear dynamo and run again. Should be a cache miss due to modified source code.
        counters.clear()
        self._clear_dynamo_and_codecache()
        compiled_fn = torch.compile(fn, backend="inductor")

        result = compiled_fn(a3)
        # Assert that after changing the source code, the cache no longer hits
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(fn(a3), result)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @parametrize("packet", (False, True))
    def test_custom_op_fake_change_misses(self, packet):
        """
        A custom op's fake decides the strides the rest of the graph is compiled
        against, so a new fake must miss instead of reusing stale code. Calling
        the packet (torch.ops.ns.op) leaves an OpOverloadPacket in Dynamo's graph.
        """
        keep_strides = False
        name = f"aot_fake_change_{int(packet)}"

        @torch.library.custom_op(f"mylib::{name}", mutates_args=())
        def op(x: torch.Tensor) -> torch.Tensor:
            if keep_strides:
                return x.clone()
            return x.clone(memory_format=torch.contiguous_format)

        call = getattr(torch.ops.mylib, name)
        if not packet:
            call = call.default

        def fn(x):
            return call(x * 2) + 1

        x = torch.randn(64, 32).t()
        op.register_fake(lambda x: x.new_empty(x.shape))
        self.assertEqual(torch.compile(fn, backend="inductor")(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)

        # The same fake hits.
        self._clear_dynamo_and_codecache()
        self.assertEqual(torch.compile(fn, backend="inductor")(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

        # A fake that keeps the input's strides misses.
        self._clear_dynamo_and_codecache()
        keep_strides = True
        op.register_fake(lambda x: torch.empty_like(x))
        self.assertEqual(torch.compile(fn, backend="inductor")(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

        # Adding a layout-constraint tag misses for both packet and overload calls.
        self._clear_dynamo_and_codecache()
        op._opoverload.tags.append(torch.Tag.needs_contiguous_strides)
        self.addCleanup(op._opoverload.tags.remove, torch.Tag.needs_contiguous_strides)
        self.assertEqual(torch.compile(fn, backend="inductor")(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 3)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_custom_op_effect_change_misses(self):
        from torch._library.effects import EffectType

        with torch.library._scoped_library(
            "mylib_effect_change_aot", "FRAGMENT"
        ) as lib:
            lib.define("f(Tensor x) -> Tensor")
            lib.impl("f", lambda x: x.clone(), "CompositeExplicitAutograd")
            lib._register_fake("f", lambda x: torch.empty_like(x))
            op = torch.ops.mylib_effect_change_aot.f.default

            def fn(x):
                return op(x * 2) + 1

            x = torch.randn(8)
            self.assertEqual(torch.compile(fn, backend="inductor")(x), fn(x))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)

            self._clear_dynamo_and_codecache()
            self.assertEqual(torch.compile(fn, backend="inductor")(x), fn(x))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            self._clear_dynamo_and_codecache()
            lib._register_effectful_op("mylib_effect_change_aot::f", EffectType.ORDERED)
            self.assertEqual(torch.compile(fn, backend="inductor")(x), fn(x))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_custom_op_subclass_dynamic_cache_hit(self):
        """Custom ops returning traceable wrapper subclasses must cache under dynamic=True."""
        from torch.testing._internal.two_tensor import TwoTensor

        with torch.library._scoped_library("mylib_sub_dyn", "DEF") as lib:
            lib.define("make_two(Tensor x) -> Tensor")
            lib.define("sum_two(Tensor x) -> Tensor")

            @torch.library.impl(lib, "make_two", "CompositeImplicitAutograd")
            def make_two_impl(x):
                return TwoTensor(x * 2, x * 3)

            @torch.library.impl(lib, "sum_two", "CompositeImplicitAutograd")
            def sum_two_impl(x):
                return x.a + x.b

            def fn(x):
                return torch.ops.mylib_sub_dyn.sum_two(
                    torch.ops.mylib_sub_dyn.make_two(x)
                )

            x1 = torch.randn(4, 4)
            self.assertEqual(
                torch.compile(fn, backend="inductor", dynamic=True)(x1), fn(x1)
            )
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)

            self._clear_dynamo_and_codecache()
            x2 = torch.randn(6, 6)
            self.assertEqual(
                torch.compile(fn, backend="inductor", dynamic=True)(x2), fn(x2)
            )
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_custom_op_symfloat_change_misses(self):
        """Changing a custom op's SymFloat fake expression must miss AOTAutogradCache."""
        divisor = 2.0

        @torch.library.custom_op("mylib::symfloat_scale", mutates_args=())
        def op(x: torch.Tensor) -> torch.types.Number:
            return x.shape[0] / divisor

        def fn(x):
            return x + op(x)

        op.register_fake(lambda x: x.shape[0] / 2.0)
        x1 = torch.randn(4, 4)
        self.assertEqual(
            torch.compile(fn, backend="inductor", dynamic=True)(x1), fn(x1)
        )
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)

        self._clear_dynamo_and_codecache()
        x2 = torch.randn(6, 6)
        self.assertEqual(
            torch.compile(fn, backend="inductor", dynamic=True)(x2), fn(x2)
        )
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

        self._clear_dynamo_and_codecache()
        divisor = 4.0
        op.register_fake(lambda x: x.shape[0] / 4.0)
        self.assertEqual(
            torch.compile(fn, backend="inductor", dynamic=True)(x2), fn(x2)
        )
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_triton_op_cache_invalidation(self):
        from torch._library import capture_triton

        @triton.jit
        def my_jit(x):
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 1)

        @torch._library.triton_op("test::my_triton_op", mutates_args=())
        def my_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone().detach_().requires_grad_(True)
            capture_triton(my_jit)[1,](y)
            return y

        def fn(a):
            return torch.ops.test.my_triton_op(a)

        a = torch.randn(5, device=GPU_TYPE)
        a2 = a.clone().detach_()
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a)
        self.assertEqual(fn(a), result)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        self._clear_dynamo_and_codecache()

        # Redefine the triton op

        @triton.jit
        def my_jit(x):  # noqa: F811
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 2)

        @torch._library.triton_op("test::my_triton_op", mutates_args=())
        def my_triton_op(x: torch.Tensor) -> torch.Tensor:  # noqa: F811
            y = x.clone().detach_().requires_grad_(True)
            torch._library.capture_triton(my_jit)[1,](y)
            return y

        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a2)

        # Second run should still miss
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        self.assertEqual(fn(a2), result)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_triton_op_local_variable_kernel_detection(self):
        """
        Test that triton kernels passed via local variables are properly detected.

        This tests the pattern:
            kernel_fn = _my_kernel  # global
            wrapped = wrapper(kernel_fn)
            capture_triton(wrapped)[grid](...)

        The local variable tracing in get_inner_triton_kernels should trace
        through the assignments to find the original JITFunction.
        """
        from torch._library import capture_triton
        from torch._library.triton import triton_ops_to_kernels

        @triton.jit
        def inner_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            tl.store(x_ptr + offsets, x + 42, mask=mask)

        def identity_wrapper(kernel):
            # simulate a wrapper function (like unroll_varargs in GDPA)
            # that takes a kernel as argument and returns it
            return kernel

        @torch._library.triton_op("test::local_var_triton_op", mutates_args=())
        def local_var_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone()
            n_elements = y.numel()
            # this is the GDPA pattern:
            # 1. Assign global kernel to local variable
            # 2. Pass it through wrapper functions
            # 3. Use the wrapped result with capture_triton
            kernel_fn = inner_kernel  # Direct assignment from global
            wrapped_kernel = identity_wrapper(kernel_fn)  # Wrapper call
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
            capture_triton(wrapped_kernel)[grid](y, n_elements, BLOCK_SIZE=256)
            return y

        kernels = triton_ops_to_kernels.get("test::local_var_triton_op", [])
        self.assertGreater(
            len(kernels),
            0,
            "Local variable tracing should detect the kernel",
        )

        kernel_names = [getattr(k, "__name__", str(k)) for k in kernels]
        self.assertIn(
            "inner_kernel",
            kernel_names,
            lambda msg: f"{msg}\ninner_kernel should be detected, got: {kernel_names}",
        )

        a = torch.randn(5, device=GPU_TYPE)
        expected = a.clone() + 42
        result = torch.ops.test.local_var_triton_op(a)
        self.assertEqual(result, expected)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_triton_op_local_variable_cache_invalidation(self):
        """
        Test that cache properly invalidates when a kernel passed via local
        variable changes.
        """
        from torch._library import capture_triton

        @triton.jit
        def versioned_kernel(x):
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 1)

        @torch._library.triton_op("test::local_var_cache_test", mutates_args=())
        def local_var_cache_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone().detach_().requires_grad_(True)
            kernel = versioned_kernel  # local assignment
            capture_triton(kernel)[1,](y)
            return y

        def fn(a):
            return torch.ops.test.local_var_cache_test(a)

        a = torch.randn(5, device=GPU_TYPE)
        a2 = a.clone().detach_()
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a)
        self.assertEqual(fn(a), result)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        self._clear_dynamo_and_codecache()

        # redef the kernel with different behavior
        @triton.jit
        def versioned_kernel(x):  # noqa: F811
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 2)

        @torch._library.triton_op("test::local_var_cache_test", mutates_args=())
        def local_var_cache_op(x: torch.Tensor) -> torch.Tensor:  # noqa: F811
            y = x.clone().detach_().requires_grad_(True)
            kernel = versioned_kernel  # local assignment
            capture_triton(kernel)[1,](y)
            return y

        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a2)

        # Should be a cache miss due to kernel source change
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        self.assertEqual(fn(a2), result)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_triton_op_recursive_function_kernel_detection(self):
        """
        Test that triton kernels hidden behind helper function calls are detected.

        This tests the recursive function analysis capability where:
            def helper():
                capture_triton(my_kernel)[grid](...)

            @triton_op(...)
            def my_op(x):
                helper()  # kernel is inside helper, not directly in my_op

        The recursive analysis in get_inner_triton_kernels should trace
        into helper functions to find the triton kernels.
        """
        from torch._library import capture_triton
        from torch._library.triton import triton_ops_to_kernels

        @triton.jit
        def nested_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            tl.store(x_ptr + offsets, x + 100, mask=mask)

        def helper_that_calls_kernel(y, n_elements):
            """Helper function that contains the triton kernel call."""
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
            capture_triton(nested_kernel)[grid](y, n_elements, BLOCK_SIZE=256)

        @torch._library.triton_op("test::recursive_func_triton_op", mutates_args=())
        def recursive_func_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone()
            n_elements = y.numel()
            # The kernel is hidden inside helper_that_calls_kernel
            helper_that_calls_kernel(y, n_elements)
            return y

        kernels = triton_ops_to_kernels.get("test::recursive_func_triton_op", [])
        self.assertGreater(
            len(kernels),
            0,
            "Recursive function analysis should detect the kernel in helper function",
        )

        kernel_names = [getattr(k, "__name__", str(k)) for k in kernels]
        self.assertIn(
            "nested_kernel",
            kernel_names,
            lambda msg: f"{msg}\nnested_kernel should be detected, got: {kernel_names}",
        )

        a = torch.randn(5, device=GPU_TYPE)
        expected = a.clone() + 100
        result = torch.ops.test.recursive_func_triton_op(a)
        self.assertEqual(result, expected)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_triton_op_kernel_factory_function(self):
        """
        Test that triton kernels returned from factory functions are properly detected.

        i.e., the pattern:
            kernel = get_autotune_kernel()
            capture_triton(kernel)[grid](...)
        """
        from torch._library import capture_triton
        from torch._library.triton import triton_ops_to_kernels

        @triton.jit
        def factory_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            tl.store(x_ptr + offsets, x + 42, mask=mask)

        def get_kernel():
            """Factory function that returns a triton kernel."""
            return factory_kernel

        @torch._library.triton_op("test::factory_triton_op", mutates_args=())
        def factory_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone()
            n_elements = y.numel()
            kernel = get_kernel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
            capture_triton(kernel)[grid](y, n_elements, BLOCK_SIZE=256)
            return y

        kernels = triton_ops_to_kernels.get("test::factory_triton_op", [])

        self.assertGreater(
            len(kernels),
            0,
            "we should detect the kernel returned by get_kernel()",
        )

        kernel_names = [getattr(k, "__name__", str(k)) for k in kernels]
        self.assertIn(
            "factory_kernel",
            kernel_names,
            lambda msg: f"{msg}\nfactory_kernel should be detected, got: {kernel_names}",
        )

        a = torch.randn(5, device=GPU_TYPE)
        expected = a.clone() + 42
        result = torch.ops.test.factory_triton_op(a)
        self.assertEqual(result, expected)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_triton_op_lru_cache_factory_function(self):
        """
        Test that triton kernels returned from @lru_cache decorated factory
        functions are properly detected.

        i.e., the pattern:
            @lru_cache
            def get_autotune_kernel_lru():
                return get_autotune_kernel(...)

            kernel = get_autotune_kernel_lru()
            capture_triton(kernel)[grid](...)
        """
        from functools import lru_cache

        from torch._library import capture_triton
        from torch._library.triton import triton_ops_to_kernels

        @triton.jit
        def cached_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            tl.store(x_ptr + offsets, x + 99, mask=mask)

        def get_kernel():
            """Factory function."""
            return cached_kernel

        @lru_cache
        def get_cached_kernel():
            """Calls factory function decorated with @lru_cache."""
            return get_kernel()

        @torch._library.triton_op("test::lru_cache_triton_op", mutates_args=())
        def lru_cache_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone()
            n_elements = y.numel()
            kernel = get_cached_kernel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
            capture_triton(kernel)[grid](y, n_elements, BLOCK_SIZE=256)
            return y

        kernels = triton_ops_to_kernels.get("test::lru_cache_triton_op", [])

        self.assertGreater(
            len(kernels),
            0,
            "we should detect the kernel through @lru_cache",
        )

        kernel_names = [getattr(k, "__name__", str(k)) for k in kernels]
        self.assertIn(
            "cached_kernel",
            kernel_names,
            lambda msg: f"{msg}\ncached_kernel should be detected, got: {kernel_names}",
        )

        a = torch.randn(5, device=GPU_TYPE)
        expected = a.clone() + 99
        result = torch.ops.test.lru_cache_triton_op(a)
        self.assertEqual(result, expected)

    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_triton_op_cache_multiple_ops_invalidation(self):
        @triton.jit
        def my_jit(x):
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 1)

        @triton.jit
        def my_jit2(x):
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 1)

        @torch._library.triton_op("test::my_triton_op", mutates_args=())
        def my_triton_op(x: torch.Tensor) -> torch.Tensor:
            y = x.clone().detach_().requires_grad_(True)
            torch._library.capture_triton(my_jit)[1,](y)
            torch._library.capture_triton(my_jit2)[1,](y)
            return y

        @torch._library.triton_op("test::my_triton_op2", mutates_args=())
        def my_triton_op2(x: torch.Tensor) -> torch.Tensor:
            y = x.clone().detach_().requires_grad_(True)
            torch.ops.test.my_triton_op(y)
            return y

        def fn(a):
            return torch.ops.test.my_triton_op2(a)

        a = torch.randn(5, device=GPU_TYPE)
        a2 = a.clone().detach_()
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a)
        self.assertEqual(fn(a), result)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        self._clear_dynamo_and_codecache()

        # Redefine the triton op

        @triton.jit
        def my_jit(x):  # noqa: F811
            arg_0 = tl.load(x)
            tl.store(x, arg_0 + 2)

        @torch._library.triton_op("test::my_triton_op", mutates_args=())
        def my_triton_op(x: torch.Tensor) -> torch.Tensor:  # noqa: F811
            y = x.clone().detach_().requires_grad_(True)
            torch._library.capture_triton(my_jit)[1,](y)
            torch._library.capture_triton(my_jit2)[1,](y)
            return y

        @torch._library.triton_op("test::my_triton_op2", mutates_args=())
        def my_triton_op2(x: torch.Tensor) -> torch.Tensor:  # noqa: F811
            y = x.clone().detach_().requires_grad_(True)
            torch.ops.test.my_triton_op(y)
            return y

        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(a2)

        # Second run should still miss
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        self.assertEqual(fn(a2), result)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch({"fx_graph_cache": True})
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"strict_autograd_cache": True})
    def test_autograd_lazy_backward(self):
        """
        Lazily compile the backward, and lazily save to cache
        """

        def fn(a, b):
            return a.cos() + b

        a = torch.randn(25, requires_grad=True)
        b = torch.randn(25, requires_grad=True)
        a2 = a.detach().clone().requires_grad_(True)
        b2 = b.detach().clone().requires_grad_(True)
        compiled_fn = torch.compile(fn, backend="inductor")
        self.assertEqual(fn(a, b), compiled_fn(a2, b2))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

        # Clear dynamo and run again. Should be a cache miss still, because backward hasn't run
        self._clear_dynamo_and_codecache()
        self.assertEqual(fn(a, b), compiled_fn(a2, b2))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)

        # Now let's run the backward
        fn(a, b).sum().backward()
        compiled_fn(a2, b2).sum().backward()
        self.assertEqual(a.grad, a2.grad)
        self.assertEqual(b.grad, b2.grad)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Clear dynamo and rerun everything, now there should be a cache hit
        self._clear_dynamo_and_codecache()
        a = torch.randn(25, requires_grad=True)
        b = torch.randn(25, requires_grad=True)
        a2 = a.detach().clone().requires_grad_(True)
        b2 = b.detach().clone().requires_grad_(True)
        self.assertEqual(fn(a, b), compiled_fn(a2, b2))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
        fn(a, b).sum().backward()
        compiled_fn(a2, b2).sum().backward()
        self.assertEqual(a.grad, a2.grad)
        self.assertEqual(b.grad, b2.grad)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch({"fx_graph_cache": True})
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"strict_autograd_cache": True})
    def test_autograd_no_dynamo_trace_backward(self):
        """
        Test that dynamo does not trace into the backward compiled function,
        even on cache hit.
        """
        torch._dynamo.eval_frame.clear_dynamo_tls()

        @torch.compile  # noqa: UNSPECIFIED_BACKEND
        def fn(x):
            # Calls x.sum().backward() during forward execution of fn
            (x_grad,) = torch.autograd.grad(x.sum(), x)
            return x_grad

        a = torch.randn(10, 10, requires_grad=True, device="cpu")
        result = fn(a)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        # Backward of `sum` will run during execution of graph break
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
        traced_frame_infos = copy.deepcopy(
            torch._dynamo.eval_frame.dynamo_tls.traced_frame_infos
        )

        torch._dynamo.reset()
        torch._dynamo.eval_frame.clear_dynamo_tls()
        result2 = fn(a)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
        new_traced_frame_infos = torch._dynamo.eval_frame.dynamo_tls.traced_frame_infos
        self.assertEqual(result, result2)
        # Dynamo should trace exactly the same frames on cache hit
        self.assertEqual(traced_frame_infos, new_traced_frame_infos)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_autograd_function(self):
        """
        Tests autograd cache hits
        """

        def fn(a, b):
            return a.sin() + b

        a = torch.randn(25, requires_grad=True)
        b = torch.randn(25, requires_grad=True)
        a2 = a.detach().clone().requires_grad_(True)
        b2 = b.detach().clone().requires_grad_(True)

        compiled_fn = torch.compile(fn, backend="inductor")

        # A first call should miss in the cache.
        self.assertEqual(fn(a, b), compiled_fn(a2, b2))
        fn(a, b).sum().backward()
        compiled_fn(a2, b2).sum().backward()
        self.assertEqual(a.grad, a2.grad)
        self.assertEqual(b.grad, b2.grad)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Reset all tensors
        a = torch.randn(25, requires_grad=True)
        b = torch.randn(25, requires_grad=True)
        a2 = a.detach().clone().requires_grad_(True)
        b2 = b.detach().clone().requires_grad_(True)

        # A second call should hit. (First reset so in-memory guards
        # don't prevent compilation).
        self._clear_dynamo_and_codecache()
        self.assertEqual(fn(a, b), compiled_fn(a2, b2))
        fn(a, b).sum().backward()
        compiled_fn(a2, b2).sum().backward()
        self.assertEqual(a.grad, a2.grad)
        self.assertEqual(b.grad, b2.grad)

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @largeTensorTest("64GB", device=GPU_TYPE)
    @parametrize("device", (GPU_TYPE,))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_autograd_guard_single_entry(self, device, dtype):
        """
        Test caching the same graph, but under conditions that introduce guards
        for tensor sizes < int32. See test_codecache::TestFxGraphCache::test_cache_load_with_guards_int32_bounds.

        This test in particular tests the behavior of a single entry cache. If we ever make AOTAutogradCache
        support multiple entries under the same key, this test should be updated.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if device == "cuda" and dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            raise unittest.SkipTest("requires CUDA SM80 or later")

        def fn(x, y):
            return (x + x, y + y)

        def expect_miss(compiled_fn, a, b):
            self._clear_dynamo_and_codecache()
            counters.clear()
            res = compiled_fn(a, b)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_guard_miss"],
                0,
            )
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            return res

        def expect_hit(compiled_fn, a, b):
            self._clear_dynamo_and_codecache()
            counters.clear()
            res = compiled_fn(a, b)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_guard_miss"],
                0,
            )
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_hit"],
                1,
            )
            return res

        def expect_guard_miss(compiled_fn, a, b):
            self._clear_dynamo_and_codecache()
            counters.clear()
            res = compiled_fn(a, b)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_guard_miss"],
                1,
            )
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_hit"],
                0,
            )
            return res

        compiled_fn = torch.compile(fn, dynamic=True)  # noqa: UNSPECIFIED_BACKEND

        a_shape = (5, 6)
        b_shape = (7, 8)
        a = torch.rand(a_shape, device=device, dtype=dtype)
        b = torch.rand(b_shape, device=device, dtype=dtype)
        res1 = expect_miss(compiled_fn, a, b)

        # Same shape, should cache hit
        a2 = a.detach().clone()
        b2 = b.detach().clone()

        res2 = expect_hit(compiled_fn, a2, b2)

        self.assertEqual(res1, res2)

        # By changing the shape greatly, despite the same exact input
        # graph, inductor should report a guard miss, leading
        # to a cache miss on our end.
        a_shape = (5, 6)
        b_shape = (47000, 47001)
        a3 = torch.rand(a_shape, device=device, dtype=dtype)
        b3 = torch.rand(b_shape, device=device, dtype=dtype)

        expect_guard_miss(compiled_fn, a3, b3)

        # Wobble the shape a bit, but not enough
        # to trigger a guard miss (since 6, 7 is still less than int32)
        # Should result in a cache hit
        a_shape = (6, 7)
        b_shape = (47000, 47001)
        a4 = torch.rand(a_shape, device=device, dtype=dtype)
        b4 = torch.rand(b_shape, device=device, dtype=dtype)
        expect_hit(compiled_fn, a4, b4)

        # Change the shape back to the original,
        # FXGraphCache should hit because it stores
        # multiple entries
        a_shape = (5, 6)
        b_shape = (7, 8)
        a5 = torch.rand(a_shape, device=device, dtype=dtype)
        b5 = torch.rand(b_shape, device=device, dtype=dtype)
        expect_hit(compiled_fn, a5, b5)

    @largeTensorTest("64GB", device=GPU_TYPE)
    @parametrize("device", (GPU_TYPE,))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("requires_grad", (True, False))
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_autograd_inductor_guards(self, device, dtype, requires_grad):
        """
        Test caching the same graph, but under conditions that introduce guards
        for tensor sizes < int32.
        See test_codecache::TestFxGraphCache::test_cache_load_with_guards_int32_bounds.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if device == "cuda" and dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            raise unittest.SkipTest("requires CUDA SM80 or later")

        def fn(x, y):
            return (x + x, y + y)

        compiled_fn = torch.compile(fn, dynamic=True)  # noqa: UNSPECIFIED_BACKEND

        # Iterate over different shapes, varying whether the total
        # size is below or above int32. For each combination, we expect
        # different guards around whether the symbolic sizes do or do
        # not exceed int32.
        shapes = (
            ((5, 6), (7, 8)),
            ((5, 6), (47000, 47001)),
            ((47000, 47001), (5, 6)),
        )
        expected_hits = expected_misses = expected_saves = 0
        expected_guard_misses = 0
        for a_shape, b_shape in shapes:
            a = torch.rand(
                a_shape, device=device, dtype=dtype, requires_grad=requires_grad
            )
            b = torch.rand(
                b_shape, device=device, dtype=dtype, requires_grad=requires_grad
            )

            # AVOID a dynamo reset here. We expect guards to have been
            # added that will be violated with the new shape. We should
            # see a recompilation (along with a cache miss).
            res1 = compiled_fn(a, b)
            # A first call should miss in the cache.
            expected_misses += 1  # noqa: SIM113
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_miss"], expected_misses
            )
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_guard_miss"],
                expected_guard_misses,
            )

            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_hit"], expected_hits
            )
            # Because dynamic shapes are enabled, we expect backwards to be compiled ahead of time
            # So we should see a cache save here
            expected_saves += 1  # noqa: SIM113
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_saved"], expected_saves
            )
            if requires_grad:
                res1[0].sum().backward()
                # No extra saves
                self.assertEqual(
                    counters["aot_autograd"]["autograd_cache_saved"], expected_saves
                )

            a2 = a.detach().clone().requires_grad_(requires_grad)
            b2 = b.detach().clone().requires_grad_(requires_grad)
            # A second call should hit. (First reset so in-memory guards
            # don't prevent compilation).

            # Now clear dynamo and we should see a cache hit
            # This should populate guards to dynamo's cache, so that a subsequent run with a different
            # shape will still trigger a second call to autograd_cache.
            self._clear_dynamo_and_codecache()
            res2 = compiled_fn(a2, b2)
            expected_hits += 1  # noqa: SIM113
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_miss"], expected_misses
            )
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_guard_miss"],
                expected_guard_misses,
            )
            # First compile is a regular cache miss, subsequent are guard misses
            expected_guard_misses += 1  # noqa: SIM113
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_hit"], expected_hits
            )
            self.assertEqual(
                counters["aot_autograd"]["autograd_cache_saved"], expected_saves
            )
            self.assertEqual(res1, res2)
            if requires_grad:
                res2[0].sum().backward()
                self.assertEqual(a.grad, a2.grad)

    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_nn_module_with_params_global_constant(self):
        class MyMod(torch.nn.Module):
            CONSTANT = torch.tensor([[2, 2], [2, 2]])

            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn([2, 2]))

            def forward(self, x):
                return x.sin() + self.param + MyMod.CONSTANT

        with torch.no_grad():
            compiled_fn = torch.compile(MyMod(), backend="inductor", fullgraph=True)
            res1 = compiled_fn(torch.ones([2, 2]))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

            self._clear_dynamo_and_codecache()
            res2 = compiled_fn(torch.ones([2, 2]))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

            self.assertEqual(res1, res2)
            # Edit the "constant". We'll get a cache hit,
            # but it should result in a different result when run
            # because MyMod.CONSTANT is an input to the graph
            MyMod.CONSTANT = torch.tensor([[3, 3], [3, 3]])
            self._clear_dynamo_and_codecache()
            res3 = compiled_fn(torch.ones([2, 2]))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
            self.assertNotEqual(res1, res3)
            self.assertEqual(res1, res3.sub(torch.ones(2, 2)))

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("always_keep_tensor_constants", True)
    @functorch_config.patch(
        {
            "enable_autograd_cache": True,
            "strict_autograd_cache": True,
            "bundled_autograd_cache": True,
        }
    )
    def test_tensor_constant(self):
        """Bundled AOT cache serialization with strict_autograd_cache should
        succeed when the compiled graph contains tensor constants."""

        def fn(x):
            idx = torch.tensor([], dtype=torch.long, device=x.device)
            return x[idx]

        compiled_fn = torch.compile(fn, backend="inductor", fullgraph=True)
        with torch.no_grad():
            compiled_fn(torch.randn(4, device=GPU_TYPE))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @unittest.skipIf(not HAS_ACCELERATOR, "requires accelerator")
    @requires_triton()
    @requires_gpu_and_triton
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_multiple_compile_triton_kernels(self):
        """
        When we cache hit on AOTAutogradCache, we need to still clear
        CompiledTritonKernels after compiling the kernel.
        """
        from torch._inductor.async_compile import CompiledTritonKernels

        @torch.compile  # noqa: UNSPECIFIED_BACKEND
        def f(x, y):
            return x.sin() + y

        x = torch.randn(10, device=ACC_TYPE)
        y = torch.randn(10, device=ACC_TYPE)
        x = torch.randn(10, device=device_type)
        y = torch.randn(10, device=device_type)
        with torch.no_grad():
            result = f(x, y)
            self.assertEqual(result, x.sin() + y)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(len(CompiledTritonKernels._cache), 0)

        self._clear_dynamo_and_codecache()
        with torch.no_grad():
            result = f(x, y)
            self.assertEqual(result, x.sin() + y)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(len(CompiledTritonKernels._cache), 0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"strict_autograd_cache": True})
    def test_dynamic_shapes_different_sizes(self):
        # The forward and backward function have different symint inputs,
        # but the same underlying symbols
        def fn(x, y):
            z = x * y
            return (torch.cat((x, x), dim=0), z)

        (x1, y1) = torch.randn(5, requires_grad=True), torch.randn(5)
        compiled_fn = torch.compile(fn, backend="inductor", dynamic=True)
        x_compiled, _ = compiled_fn(x1, y1)
        x_compiled.sum().backward()

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
        self._clear_dynamo_and_codecache()

        # Run a second time and see it cache hit instead of erroring
        (x2, y2) = torch.randn(5, requires_grad=True), torch.randn(5)
        x_compiled, _ = compiled_fn(x2, y2)
        x_compiled.sum().backward()

        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @unittest.skipIf(not HAS_ACCELERATOR, "requires accelerator")
    @unittest.skipIf(not ACC_SUPPORTS_BF16, "requires bfloat16/float8 support")
    @unittest.skipIf(not (TEST_CUDA or TEST_XPU), "GPU is unavailable")
    @unittest.skipIf(not (TEST_CUDA and PLATFORM_SUPPORTS_BF16), "bfloat16, float8")
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"activation_memory_budget": 1.0})
    @functorch_config.patch({"activation_memory_budget_runtime_estimator": "testing"})
    @functorch_config.patch({"saved_tensors_hooks_filtering_mode": "all"})
    def test_saved_tensors_hooks_autograd_cache(self):
        ctx = torch.autograd.graph.saved_tensors_hooks
        device = torch.device(f"{ACC_TYPE}:0")
        device = torch.device(f"{device_type}:0")

        def pack_cpu(x):
            return x.to(device="cpu")

        def unpack_cpu(x):
            return x.to(device=device)

        def pack_cpu2(x):
            return x.to(device="cpu")

        def unpack_cpu2(x):
            return x.to(device=device)

        def pack_mul2(x):
            return x * 2

        def unpack_mul2(x):
            return x / 2

        # Can not use custom AutogradFunction here,
        # Cache bypasses AutogradFunction Ctx usage.
        # Can not save in ctx non floating point dtypes.
        # For non-symbolic tracing all dtypes and devices and burned in the graph.

        def fn(x):
            x = x + 1
            x = x.sin().cos()
            x = x.relu()
            x = x.exp()
            x = 2 * x
            return x

        backend = "inductor"

        def inp_fn():
            x = torch.ones(2, 3, device=device, requires_grad=True)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(x, 1)
            return x

        x = inp_fn()
        fn_compiled = torch.compile(fn, backend=backend, fullgraph=True)
        y = fn_compiled(x)
        y.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        with ctx(
            *saved_tensors_hooks_to_gm(
                pack_cpu,
                unpack_cpu,
                symbolic_tracing=False,
                inp_fn=inp_fn,
                pack_cache_hash="cpu_offload",
                unpack_cache_hash="cpu_offload",
            )
        ):
            x = inp_fn()
            y = fn_compiled(x)
            y.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        with ctx(
            *saved_tensors_hooks_to_gm(
                pack_cpu2,
                unpack_cpu2,
                symbolic_tracing=False,
                inp_fn=inp_fn,
                pack_cache_hash="cpu_offload",
                unpack_cache_hash="cpu_offload",
            )
        ):
            x = inp_fn()
            y = fn_compiled(x)
            y.sum().backward()

        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        with ctx(
            *saved_tensors_hooks_to_gm(pack_mul2, unpack_mul2, symbolic_tracing=False)
        ):
            x = inp_fn()
            y = fn_compiled(x)
            y.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 3)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 3)

    @unittest.skipIf(not HAS_ACCELERATOR, "requires accelerator")
    @unittest.skipIf(not ACC_SUPPORTS_BF16, "requires bfloat16/float8 support")
    @unittest.skipIf(not (TEST_CUDA or TEST_XPU), "GPU is unavailable")
    @unittest.skipIf(not (TEST_CUDA and PLATFORM_SUPPORTS_BF16), "bfloat16, float8")
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_saved_tensors_hooks_autograd_cache_symbolic(self):
        def pack_fp8_with_scale(x):
            return _pack_fp8_with_scale_wrap(x)

        def unpack_fp8_with_scale(packed):
            return _unpack_fp8_with_scale_wrap(packed)

        ctx = torch.autograd.graph.saved_tensors_hooks

        def fn(x):
            x = x + 1
            # Relu saves bitmask in AutogradContext
            x = x.relu()
            x = x.relu()
            return x

        device = torch.device(f"{ACC_TYPE}:0")
        device = torch.device(f"{device_type}:0")
        backend = "inductor"

        def inp_fn():
            x = torch.ones(2, 3, device=device, requires_grad=True)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(x, 1)
            return x

        x = inp_fn()
        fn_compiled = torch.compile(fn, backend=backend, fullgraph=True)
        y = fn_compiled(x)
        y.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        with ctx(
            *saved_tensors_hooks_to_gm(
                pack_fp8_with_scale,
                unpack_fp8_with_scale,
                "fp8_with_scale_dtype_floating_point",
                "fp8_with_scale_dtype_floating_point",
            )
        ):
            x = inp_fn()
            y = fn_compiled(x)
            y.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        with ctx(
            *saved_tensors_hooks_to_gm(
                pack_fp8_with_scale,
                unpack_fp8_with_scale,
                "fp8_with_scale_dtype_floating_point",
                "fp8_with_scale_dtype_floating_point",
            )
        ):
            x = inp_fn()
            y = fn_compiled(x)
            y.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)

        with ctx(
            *saved_tensors_hooks_to_gm(
                pack_fp8_with_scale,
                unpack_fp8_with_scale,
                "fp8_with_scale_dtype_floating_point_MISS",
                "fp8_with_scale_dtype_floating_point_MISS",
            )
        ):
            x = inp_fn()
            y = fn_compiled(x)
            y.sum().backward()
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 3)

    @functorch_config.patch({"enable_autograd_cache": True})
    @inductor_config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "autotune_local_cache": True,
        }
    )
    def test_cache_lazy_backward_for_compiled_autograd(self):
        device = "cpu"
        dtype = torch.float32
        dynamic = True
        """
        Verify that we can populate and hot load functions from the cache.
        """
        if device == GPU_TYPE and not HAS_GPU:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")
        if device == "cuda" and dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            raise unittest.SkipTest("requires SM80 or later")

        def fn(x, y):
            return x.sin() @ y

        a = torch.rand(100, 100, dtype=dtype, device=device, requires_grad=True)
        b = torch.rand(100, 100, dtype=dtype, device=device, requires_grad=True)

        # Record artifacts
        with fresh_cache():
            compiled_fn = torch.compile(fn, dynamic=dynamic)  # noqa: UNSPECIFIED_BACKEND

            # A first call should miss in the cache.
            eager_result = fn(a, b)
            expected_grads = torch.autograd.grad(eager_result.sum(), inputs=(a, b))
            compiled_result = compiled_fn(a, b)
            with torch._dynamo.compiled_autograd._enable(
                torch.compile(dynamic=dynamic)  # noqa: UNSPECIFIED_BACKEND
            ):
                actual_grads = torch.autograd.grad(compiled_result.sum(), inputs=(a, b))
            if hasattr(a, "_dynamo_propagated_dynamic_indices"):
                del a._dynamo_propagated_dynamic_indices
            self.assertEqual(eager_result, compiled_result)
            self.assertEqual(expected_grads[0], actual_grads[0])
            self.assertEqual(expected_grads[1], actual_grads[1])
            if functorch_config.bundled_autograd_cache:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)
            else:
                self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 3)
                self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                self.assertEqual(counters["inductor"]["fxgraph_lookup_write_file"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
            self.assertEqual(counters["compiled_autograd"]["captures"], 1)

        artifacts = torch.compiler.save_cache_artifacts()

        self.assertIsNotNone(artifacts)

        artifact_bytes, cache_info = artifacts

        autotune_expect = 2 if device == GPU_TYPE else 0

        if functorch_config.bundled_autograd_cache:
            self.assertEqual(len(cache_info.inductor_artifacts), 0)
        else:
            self.assertEqual(len(cache_info.inductor_artifacts), 3)
        self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
        self.assertEqual(len(cache_info.aot_autograd_artifacts), 1)
        self.assertEqual(len(cache_info.pgo_artifacts), 0)

        self._clear_all_caches()

        # Clean triton kernels
        shutil.rmtree(os.path.join(cache_dir(), "triton"), ignore_errors=True)

        # Hot load and hit, should not recompile
        with fresh_cache():
            cache_info = torch.compiler.load_cache_artifacts(artifact_bytes)

            if functorch_config.bundled_autograd_cache:
                self.assertEqual(len(cache_info.inductor_artifacts), 0)
            else:
                self.assertEqual(len(cache_info.inductor_artifacts), 3)
            self.assertEqual(len(cache_info.autotune_artifacts), autotune_expect)
            self.assertEqual(len(cache_info.aot_autograd_artifacts), 1)
            self.assertEqual(len(cache_info.pgo_artifacts), 0)

            for i in range(3):
                counters.clear()
                eager_result = fn(a, b)
                expected_grads = torch.autograd.grad(eager_result.sum(), inputs=(a, b))
                compiled_result = compiled_fn(a, b)
                with torch._dynamo.compiled_autograd._enable(
                    torch.compile(dynamic=dynamic)  # noqa: UNSPECIFIED_BACKEND
                ):
                    actual_grads = torch.autograd.grad(
                        compiled_result.sum(), inputs=(a, b)
                    )
                if hasattr(a, "_dynamo_propagated_dynamic_indices"):
                    del a._dynamo_propagated_dynamic_indices
                self.assertEqual(eager_result, compiled_result)
                self.assertEqual(expected_grads[0], actual_grads[0])
                self.assertEqual(expected_grads[1], actual_grads[1])

                if i == 0:
                    # initial compile
                    if functorch_config.bundled_autograd_cache:
                        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
                        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
                    else:
                        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
                        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 3)
                        self.assertEqual(
                            counters["inductor"]["fxgraph_lookup_write_file"], 3
                        )
                    self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
                    self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
                    self.assertEqual(
                        counters["aot_autograd"]["autograd_cache_saved"], 0
                    )
                    self.assertEqual(counters["compiled_autograd"]["captures"], 1)
                else:
                    # no recompiles
                    self.assertFalse(counters)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"bundled_autograd_cache": True})
    def test_regional_inductor_basic(self):
        """
        Basic test for regional inductor with bundled autograd cache.
        Tests that regional inductor compilation results can be cached and hit.
        """
        import torch.fx.traceback as fx_traceback

        def fn(x, y):
            sin = torch.sin(x)
            # Mark this region to be compiled with inductor
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1
            return torch.sin(add)

        x = torch.randn(10, device="cpu")
        y = torch.randn(10, device="cpu")

        # Compile with regional inductor backend
        compiled_fn = torch.compile(
            fn, backend=aot_eager_regional_inductor(), fullgraph=True
        )

        # First call should miss in cache
        result1 = compiled_fn(x, y)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Second call should hit (after clearing dynamo)
        self._clear_dynamo_and_codecache()
        result2 = compiled_fn(x, y)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Results should be the same
        self.assertEqual(result1, result2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"bundled_autograd_cache": True})
    def test_regional_inductor_with_backward(self):
        """
        Test regional inductor with backward pass and bundled autograd cache.
        Note: Regional inductor triggers multiple AOT autograd compilations:
        - One for the outer graph (with regional inductor backend)
        - One for each marked region (via standalone_compile)
        """
        import torch.fx.traceback as fx_traceback

        def fn(x, y):
            sin = torch.sin(x)
            # Mark this region to be compiled with inductor
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1
            return torch.sin(add)

        x = torch.randn(10, requires_grad=True)
        y = torch.randn(10, requires_grad=True)
        x2 = x.detach().clone().requires_grad_(True)
        y2 = y.detach().clone().requires_grad_(True)

        # Compile with regional inductor backend
        compiled_fn = torch.compile(
            fn, backend=aot_eager_regional_inductor(), fullgraph=True
        )

        # First call: AOT autograd compiles the outer graph (1 miss)
        # Regional inductor then compiles the marked region (1 more miss)
        result1 = compiled_fn(x, y)
        result1.sum().backward()

        # We expect 2 cache misses: outer graph + marked region
        initial_misses = counters["aot_autograd"]["autograd_cache_miss"]
        initial_saves = counters["aot_autograd"]["autograd_cache_saved"]
        self.assertGreater(initial_misses, 0)
        self.assertGreater(initial_saves, 0)

        # Second call should hit (after clearing dynamo)
        self._clear_dynamo_and_codecache()
        result2 = compiled_fn(x2, y2)
        result2.sum().backward()

        # Should have cache hits now
        final_hits = counters["aot_autograd"]["autograd_cache_hit"]
        self.assertGreater(final_hits, 0)

        # Cache misses and saves should not increase
        self.assertEqual(
            counters["aot_autograd"]["autograd_cache_miss"], initial_misses
        )
        self.assertEqual(
            counters["aot_autograd"]["autograd_cache_saved"], initial_saves
        )

        # Results and gradients should be the same
        self.assertEqual(result1, result2)
        self.assertEqual(x.grad, x2.grad)
        self.assertEqual(y.grad, y2.grad)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"bundled_autograd_cache": True})
    def test_regional_inductor_cache_miss_on_change(self):
        """
        Test that changing the function causes a cache miss with regional inductor.
        Regional inductor creates multiple AOT compilations, so we track
        the change in cache misses rather than absolute counts.
        """
        import torch.fx.traceback as fx_traceback

        def fn1(x, y):
            sin = torch.sin(x)
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 1
            return torch.sin(add)

        def fn2(x, y):
            sin = torch.sin(x)
            with fx_traceback.annotate({"compile_with_inductor": 0}):
                mul = sin * y
                add = mul + 2  # Changed from +1 to +2
            return torch.sin(add)

        x = torch.randn(10)
        y = torch.randn(10)

        # Compile first function
        compiled_fn1 = torch.compile(
            fn1, backend=aot_eager_regional_inductor(), fullgraph=True
        )
        result1 = compiled_fn1(x, y)
        first_misses = counters["aot_autograd"]["autograd_cache_miss"]
        first_saves = counters["aot_autograd"]["autograd_cache_saved"]
        self.assertGreater(first_misses, 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertGreater(first_saves, 0)

        # Compile second function (different graph)
        self._clear_dynamo_and_codecache()
        compiled_fn2 = torch.compile(
            fn2, backend=aot_eager_regional_inductor(), fullgraph=True
        )
        result2 = compiled_fn2(x, y)
        # Should miss because graph is different (more misses than before)
        self.assertGreater(
            counters["aot_autograd"]["autograd_cache_miss"], first_misses
        )
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertGreater(
            counters["aot_autograd"]["autograd_cache_saved"], first_saves
        )

        # Results should be different
        self.assertNotEqual(result1, result2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"activation_memory_budget": 0.5})
    def test_custom_runtime_estimator_cache_hit(self):
        """Test that CustomRuntimeEstimator with valid uuid() results in cache hit."""

        class MyCustomEstimator(CustomRuntimeEstimator):
            def __call__(self, node) -> float:
                return 1.0

            def uuid(self):
                return "my_custom_estimator_v1"

        def fn(x, y):
            return torch.mm(x, y) + 1

        with fresh_cache():
            with functorch_config.patch(
                {"activation_memory_budget_runtime_estimator": MyCustomEstimator()}
            ):
                compiled_fn = torch.compile(fn, backend="inductor")

                x = torch.randn(10, 10, requires_grad=True)
                y = torch.randn(10, 10, requires_grad=True)
                result = compiled_fn(x, y)
                result.sum().backward()

                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

                self._clear_dynamo_and_codecache()

                x2 = torch.randn(10, 10, requires_grad=True)
                y2 = torch.randn(10, 10, requires_grad=True)
                result2 = compiled_fn(x2, y2)
                result2.sum().backward()

                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"activation_memory_budget": 0.5})
    def test_custom_estimator_bypasses_cache(self):
        """Test that cache is bypassed when custom estimator lacks proper uuid."""

        def fn(x, y):
            return torch.mm(x, y) + 1

        # Test 1: Raw callable without uuid() method bypasses cache
        def raw_estimator(node) -> float:
            return 1.0

        with fresh_cache():
            with functorch_config.patch(
                {"activation_memory_budget_runtime_estimator": raw_estimator}
            ):
                compiled_fn = torch.compile(fn, backend="inductor")
                x = torch.randn(10, 10, requires_grad=True)
                y = torch.randn(10, 10, requires_grad=True)
                result = compiled_fn(x, y)
                result.sum().backward()

                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)
                self.assertGreater(counters["aot_autograd"]["autograd_cache_bypass"], 0)

        counters.clear()
        self._clear_dynamo_and_codecache()

        # Test 2: CustomRuntimeEstimator with uuid() returning None bypasses cache
        class EstimatorWithNullUuid(CustomRuntimeEstimator):
            def __call__(self, node) -> float:
                return 1.0

            def uuid(self):
                return None

        with fresh_cache():
            with functorch_config.patch(
                {"activation_memory_budget_runtime_estimator": EstimatorWithNullUuid()}
            ):
                compiled_fn = torch.compile(fn, backend="inductor")
                x = torch.randn(10, 10, requires_grad=True)
                y = torch.randn(10, 10, requires_grad=True)
                result = compiled_fn(x, y)
                result.sum().backward()

                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 0)
                self.assertGreater(counters["aot_autograd"]["autograd_cache_bypass"], 0)

    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch("enable_autograd_cache", True)
    def test_pre_grad_passes_inplace_cpu(self):
        """
        `remove_identity` was an out-place operation previously, and it is called
        for CPU inference inside `pre_grad_passes`. So, it broke the in-place semantics
        of `pre_grad_passes` for CPU inference. This test ensures `pre_grad_passes` is
        in-place in this case.
        """

        from torch._inductor.fx_passes.pre_grad import pre_grad_passes

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
                self.identity = torch.nn.Identity()

            def forward(self, x):
                x = self.linear(x)
                x = self.identity(x)
                return torch.relu(x)

        x = torch.randn(2, 4)
        gm = torch.fx.symbolic_trace(Model().eval())

        with inductor_config.patch(
            pattern_matcher=True,
            freezing=True,
        ):
            with torch.no_grad():
                gm_after = pre_grad_passes(gm, (x,))

        self.assertTrue(id(gm_after) == id(gm))

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"activation_memory_budget": 0.5})
    def test_different_custom_estimator_uuids_cause_cache_miss(self):
        """Test that different uuid values cause cache miss."""

        class EstimatorV1(CustomRuntimeEstimator):
            def __call__(self, node) -> float:
                return 1.0

            def uuid(self):
                return "estimator_v1"

        class EstimatorV2(CustomRuntimeEstimator):
            def __call__(self, node) -> float:
                return 1.0

            def uuid(self):
                return "estimator_v2"

        def fn(x, y):
            return torch.mm(x, y) + 1

        with fresh_cache():
            with functorch_config.patch(
                {"activation_memory_budget_runtime_estimator": EstimatorV1()}
            ):
                compiled_fn = torch.compile(fn, backend="inductor")
                x = torch.randn(10, 10, requires_grad=True)
                y = torch.randn(10, 10, requires_grad=True)
                result = compiled_fn(x, y)
                result.sum().backward()

                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

            self._clear_dynamo_and_codecache()

            with functorch_config.patch(
                {"activation_memory_budget_runtime_estimator": EstimatorV2()}
            ):
                compiled_fn2 = torch.compile(fn, backend="inductor")
                x2 = torch.randn(10, 10, requires_grad=True)
                y2 = torch.randn(10, 10, requires_grad=True)
                result2 = compiled_fn2(x2, y2)
                result2.sum().backward()

                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 2)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"strict_autograd_cache": True})
    def test_output_views_input_dynamic(self):
        class OutputViewsInput(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(64, 64)

            def forward(self, x):
                batch, seq, hidden = x.shape
                y = self.linear(x)
                y = torch.relu(y)
                x_view = x.view(batch * seq, hidden)
                return y, x_view

        model = OutputViewsInput()
        x = torch.randn(2, 16, 64)

        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(x, 1)

        compiled = torch.compile(model, backend="inductor", dynamic=True)

        # First call - should miss
        y, x_view = compiled(x)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Reset dynamo but keep cache
        self._clear_dynamo_and_codecache()

        # Use different dynamic shape
        x2 = torch.randn(4, 8, 64)
        torch._dynamo.mark_dynamic(x2, 0)
        torch._dynamo.mark_dynamic(x2, 1)

        # Second call with different shape - should hit cache
        y2, x_view2 = compiled(x2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

        # Verify correctness
        eager_model = copy.deepcopy(model)
        expected_y, expected_view = eager_model(x2)
        self.assertEqual(y2, expected_y)
        self.assertEqual(x_view2, expected_view)
        # Verify the view shares storage with input (critical for view correctness)
        self.assertEqual(
            x_view2.untyped_storage().data_ptr(), x2.untyped_storage().data_ptr()
        )

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_cache_hit_logs_aot_graphs(self):
        """
        Verify that TORCH_LOGS=aot_graphs prints graphs on cache hit, not just cache miss.
        See https://github.com/pytorch/pytorch/issues/149060
        """
        from torch.testing._internal.logging_utils import logs_to_string

        def fn(x, y):
            return (x * 2, y @ y)

        a = torch.rand(25)
        b = torch.rand(5, 5)

        compiled_fn = torch.compile(fn, backend="inductor")

        # First call: cache miss — aot_graphs should be logged
        log_stream, ctx = logs_to_string(
            "torch._functorch._aot_autograd.graph_capture", "aot_graphs"
        )
        with ctx():
            compiled_fn(a, b)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertIn("Forward graph", log_stream.getvalue())

        # Reset dynamo so guards force recompilation (but keep disk cache)
        self._clear_dynamo_and_codecache()

        # Second call: cache hit — aot_graphs should ALSO be logged.
        # On cache hit the log comes from aot_autograd_result, not graph_capture.
        log_stream2, ctx2 = logs_to_string(
            "torch._functorch._aot_autograd.aot_autograd_result", "aot_graphs"
        )
        with ctx2():
            compiled_fn(a, b)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertIn("Forward graph (from cache)", log_stream2.getvalue())

    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch("enable_autograd_cache", True)
    @parametrize(
        "pre_grad_pass_timing,pre_grad_custom_pass,expect_pre_grad_call_count",
        [
            subtest(
                ("early", custom_pre_grad_pass_remove_ident_muls, (1, 2)),
                name="early_with_uuid",
            ),
            subtest(
                ("late", custom_pre_grad_pass_remove_ident_muls, (1, 1)),
                name="late_with_uuid",
            ),
            subtest(
                ("default", custom_pre_grad_pass_remove_ident_muls, (1, 1)),
                name="default_with_uuid",
            ),
            subtest(
                ("early", custom_pre_grad_pass_remove_ident_muls_wo_uuid, (1, 2)),
                name="early_without_uuid",
            ),
            # late_without_uuid will raise an exception and is tested separately in
            # test_pre_grad_pass_late_timing_without_uuid_raises
            subtest(
                ("default", custom_pre_grad_pass_remove_ident_muls_wo_uuid, (1, 2)),
                name="default_without_uuid",
            ),
        ],
    )
    @parametrize(
        "use_module",
        [
            subtest(False, name="function"),
            subtest(True, name="module"),
        ],
    )
    def test_pre_grad_passes_timing(
        self,
        pre_grad_pass_timing: Literal["early", "late", "default"],
        pre_grad_custom_pass: CustomGraphPassType,
        expect_pre_grad_call_count: tuple[int, int],
        use_module: bool,
    ):
        from torch._inductor.compile_fx import compile_fx_forward, run_pre_grad_passes

        def fn(x, y):
            return 1 * x + y

        class LinearModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x):
                return 1 * self.linear(x)

        pre_grad_call_count = 0
        pre_grad_input_graphs: list[str] = []
        inductor_input_graphs: list[str] = []

        def wrap_run_pre_grad_passes(
            model: GraphModule, example_inputs: Sequence[InputType]
        ) -> GraphModule:
            nonlocal pre_grad_call_count
            pre_grad_call_count += 1
            pre_grad_input_graphs.append(model.print_readable(print_output=False))
            run_pre_grad_passes(model, example_inputs)
            return model

        @torch.utils._typing_utils.copy_func_params(compile_fx_forward)
        def wrap_compile_fx_forward(gm, *args, **kwargs):
            inductor_input_graphs.append(gm.print_readable(print_output=False))
            return compile_fx_forward(gm, *args, **kwargs)

        if use_module:
            target = LinearModel()
            inputs = (torch.randn(10),)
        else:
            target = fn
            inputs = (torch.randn(10), torch.randn(10))

        with (
            unittest.mock.patch(
                "torch._inductor.compile_fx.run_pre_grad_passes",
                wrap_run_pre_grad_passes,
            ),
            unittest.mock.patch(
                "torch._inductor.compile_fx.compile_fx_forward",
                wrap_compile_fx_forward,
            ),
            inductor_config.patch("pre_grad_pass_timing", pre_grad_pass_timing),
            inductor_config.patch("pre_grad_custom_pass", pre_grad_custom_pass),
            # Autograd cache doesn't save entries for modules with trainable
            # parameters, so disable grad to get consistent cache hit counts
            # across the function and module variants.
            torch.no_grad(),
        ):
            self._clear_all_caches()

            # First compilation - expect cache miss.
            compiled = torch.compile(target)  # noqa: UNSPECIFIED_BACKEND
            result1 = compiled(*inputs)

            # Assert cache miss.
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            # Assert #invocation of pre-grad passes.
            self.assertEqual(pre_grad_call_count, expect_pre_grad_call_count[0])

            # The pre-grad graph should contain the identity mul (= 1 * ...)
            # before the custom pass removes it.
            self.assertEqual(len(pre_grad_input_graphs), 1)
            self.assertIn("= 1 * ", pre_grad_input_graphs[0])
            self.assertEqual(len(inductor_input_graphs), 1)
            self.assertNotIn("= 1 * ", inductor_input_graphs[0])

            torch._dynamo.reset()

            # Second compilation - expect cache hit.
            compiled2 = torch.compile(target)  # noqa: UNSPECIFIED_BACKEND
            result2 = compiled2(*inputs)

            # Assert cache hit.
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            # Assert #invocation of pre-grad passes.
            self.assertEqual(pre_grad_call_count, expect_pre_grad_call_count[1])

            self.assertEqual(result1, result2)

    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch("enable_autograd_cache", True)
    @inductor_config.patch("pre_grad_pass_timing", "late")
    def test_pre_grad_pass_late_timing_without_uuid_raises(self):
        """
        Explicitly setting late timing with a pass that has no UUID should
        raise a RuntimeError.
        """

        class NoUuidPass(CustomGraphPass):
            def __call__(self, g: torch.fx.Graph) -> None:
                pass

            def uuid(self):
                return None

        def fn(x, y):
            return x + y

        x = torch.randn(10)
        y = torch.randn(10)

        with inductor_config.patch("pre_grad_custom_pass", NoUuidPass()):
            self._clear_all_caches()
            compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
            with self.assertRaisesRegex(
                RuntimeError, "pre_grad_custom_pass.*NoUuidPass must implement uuid"
            ):
                compiled_fn(x, y)

    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch("enable_autograd_cache", True)
    def test_pre_grad_pass_default_timing_without_uuid_warns(self):
        """
        Default timing with a pass that has no UUID should log a warning about
        the pre-grad pass cache being bypassed, only once per pass class.
        """
        from torch._inductor.codecache import _warned_pre_grad_pass_missing_uuid

        class NoUuidPass(CustomGraphPass):
            def __call__(self, g: torch.fx.Graph) -> None:
                pass

            def uuid(self):
                return None

        def fn(x, y):
            return x + y

        x = torch.randn(10)
        y = torch.randn(10)

        with (
            inductor_config.patch("pre_grad_custom_pass", NoUuidPass()),
            inductor_config.patch("pre_grad_pass_timing", "default"),
        ):
            _warned_pre_grad_pass_missing_uuid.clear()
            self._clear_all_caches()

            # First compilation — should warn.
            compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
            with self.assertLogs(
                "torch._inductor.codecache", level="WARNING"
            ) as log_cm:
                compiled_fn(x, y)
            uuid_warnings = [
                m for m in log_cm.output if "NoUuidPass does not implement uuid()" in m
            ]
            self.assertEqual(len(uuid_warnings), 1)

            # Second compilation — same pass class, should not warn again.
            torch._dynamo.reset()
            compiled_fn2 = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
            with self.assertNoLogs("torch._inductor.codecache", level="WARNING"):
                compiled_fn2(x, y)

    @parametrize(
        "pre_grad_pass_timing,has_uuid,expect_miss_on_different_uuid",
        [
            subtest(("early", True, False), name="early_with_uuid"),
            subtest(("late", True, True), name="late_with_uuid"),
            subtest(("default", True, True), name="default_with_uuid"),
            subtest(("early", False, False), name="early_without_uuid"),
            # late + no uuid raises RuntimeError, tested separately
            subtest(("default", False, False), name="default_without_uuid"),
        ],
    )
    def test_cache_hit_across_processes_pre_grad_custom_pass(
        self, pre_grad_pass_timing, has_uuid, expect_miss_on_different_uuid
    ):
        """
        Verify cache behavior across processes for different pre-grad pass
        timing and UUID configurations.
        """
        import subprocess
        import sys
        import tempfile
        import textwrap

        with tempfile.TemporaryDirectory() as cache_dir:
            script_template = textwrap.dedent(
                """
                import json
                import operator
                import torch
                import torch._dynamo
                from torch._dynamo.utils import counters
                from torch._inductor import config as inductor_config
                from torch._inductor.custom_graph_pass import CustomGraphPass

                inductor_config.fx_graph_cache = True
                inductor_config.fx_graph_remote_cache = False
                inductor_config.pre_grad_pass_timing = "{pre_grad_pass_timing}"
                torch._dynamo.reset()

                class TestPreGradPass(CustomGraphPass):
                    def __call__(self, g):
                        changed = False
                        for n in g.nodes:
                            if n.op == "call_function" and n.target is operator.mul:
                                lhs, rhs = n.args
                                if lhs == 1:
                                    n.replace_all_uses_with(rhs)
                                    g.erase_node(n)
                                    changed = True
                        if not changed:
                            raise RuntimeError(
                                "Custom pass did not change the graph. "
                                "All test cases expect the pass to modify the graph."
                            )

                    def uuid(self):
                        return {pass_uuid}

                inductor_config.pre_grad_custom_pass = TestPreGradPass()

                def fn(x, y):
                    return 1 * x + y

                compiled_fn = torch.compile(fn)
                x = torch.randn(10)
                y = torch.randn(10)
                compiled_fn(x, y)

                print(json.dumps(dict(counters["aot_autograd"])))
                """
            )

            env = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": cache_dir}

            def run_script(pass_uuid):
                script = script_template.format(
                    pre_grad_pass_timing=pre_grad_pass_timing,
                    pass_uuid=repr(pass_uuid),
                )
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                import json

                return json.loads(result.stdout.splitlines()[-1])

            uuid_a = "pass_uuid_A" if has_uuid else None
            uuid_b = "pass_uuid_B" if has_uuid else None

            # First run - expect cache miss
            c1 = run_script(uuid_a)
            self.assertEqual(c1.get("autograd_cache_miss", 0), 1)
            self.assertEqual(c1.get("autograd_cache_hit", 0), 0)

            # Second run with same pass - expect cache hit
            c2 = run_script(uuid_a)
            self.assertEqual(c2.get("autograd_cache_miss", 0), 0)
            self.assertEqual(c2.get("autograd_cache_hit", 0), 1)

            # Third run with different pass UUID - miss only when UUID is
            # part of the cache key (late timing with UUID)
            c3 = run_script(uuid_b)
            if expect_miss_on_different_uuid:
                self.assertEqual(c3.get("autograd_cache_miss", 0), 1)
                self.assertEqual(c3.get("autograd_cache_hit", 0), 0)
            else:
                self.assertEqual(c3.get("autograd_cache_miss", 0), 0)
                self.assertEqual(c3.get("autograd_cache_hit", 0), 1)

    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or TEST_WITH_SLOW,
        "https://github.com/pytorch/pytorch/issues/179689",
    )
    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_dtensor_cache_hit(self):
        """
        Test that DTensor produces cache hits on second compile.

        This follows the standard AOTAutograd cache test pattern: compile once
        (cache miss), reset dynamo, compile again with equivalent input (cache hit).
        """
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate

        with _fake_process_group():
            mesh = init_device_mesh("cpu", (2,))

            def fn(x):
                return x.sin()

            compiled_fn = torch.compile(fn, backend="inductor")

            # First call - cache miss
            dtensor1 = DTensor.from_local(torch.zeros(4, 4), mesh, [Replicate()])
            compiled_fn(dtensor1)

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            # Reset dynamo but keep the cache
            self._clear_dynamo_and_codecache()

            # Second call with equivalent DTensor - should hit cache
            dtensor2 = DTensor.from_local(torch.zeros(4, 4), mesh, [Replicate()])
            compiled_fn(dtensor2)

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @parametrize("compile_on_one_rank", (False, True))
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_dtensor_cache_coordinate(self, compile_on_one_rank):
        # Without compile_on_one_rank, AOTAutograd bakes the rank's mesh
        # coordinate into the graph, so another rank on the same local device
        # string (e.g. CPU or 1 GPU per host) must miss instead of returning
        # rank 0's shard (#206141). With compile_on_one_rank, the graph is
        # rank-independent and rank 1 should hit rank 0's entry.
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate, Shard

        def fn(d):
            return d.redistribute(placements=[Shard(0)]).to_local()

        x = torch.arange(4.0)
        with torch.compiler.config.patch(compile_on_one_rank=compile_on_one_rank):
            with _fake_process_group(rank=0, world_size=2):
                mesh0 = init_device_mesh("cpu", (2,))
                d0 = DTensor.from_local(x, mesh0, [Replicate()], run_check=False)
                out = torch.compile(fn, backend="inductor")(d0)
                self.assertEqual(out, x[:2])
                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

                self._clear_dynamo_and_codecache()
                out = torch.compile(fn, backend="inductor")(d0)
                self.assertEqual(out, x[:2])
                self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            self._clear_dynamo_and_codecache()
            with _fake_process_group(rank=1, world_size=2):
                mesh1 = init_device_mesh("cpu", (2,))
                d1 = DTensor.from_local(x, mesh1, [Replicate()], run_check=False)
                out = torch.compile(fn, backend="inductor")(d1)
                self.assertEqual(out, x[2:])
                if compile_on_one_rank:
                    self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
                    self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 2)
                else:
                    self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
                    self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_non_tuple_return_cache_key(self):
        """autograd_cache_key does not support graphs that don't return a tuple,
        since compile_fx mutates them via make_graph_return_tuple."""
        from torch._subclasses import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def fn(x):
            return x.sin()

        inp = torch.randn(10)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        fake_inp = fake_mode.from_tensor(inp)
        gm = make_fx(fn, tracing_mode="fake")(fake_inp)
        self.assertFalse(compile_fx.graph_returns_tuple(gm))
        with self.assertRaisesRegex(NotImplementedError, "don't return a tuple"):
            compile_fx.autograd_cache_key(gm, [fake_inp], ignore_shape_env=False)
        compile_fx.compile_fx(gm, [fake_inp])

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_flatten_graph_inputs_cache_key(self):
        """autograd_cache_key does not support nested container inputs, since
        compile_fx wraps them via flatten_graph_inputs."""
        from torch._subclasses import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def fn(xs):
            return (xs[0] + xs[1],)

        inp = torch.randn(10)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        fake_x = fake_mode.from_tensor(inp)
        fake_y = fake_mode.from_tensor(inp)
        gm = make_fx(fn, tracing_mode="fake")([fake_x, fake_y])
        with self.assertRaisesRegex(NotImplementedError, "nested container inputs"):
            compile_fx.autograd_cache_key(
                gm, [[fake_x, fake_y]], ignore_shape_env=False
            )
        compile_fx.compile_fx(gm, [[fake_x, fake_y]])

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_autocast_no_dtype_in_graph_cache_hit(self):
        """
        torch.autocast(device) with no dtype inside the compiled function traces
        _enter_autocast(device, None, ...), which picks up the ambient autocast
        dtype at runtime. It must cache, and must not be reused under a
        different ambient dtype. See #191106.
        """

        def fn(x):
            with torch.autocast("cpu"):
                return (x @ x).relu()

        x = torch.randn(8, 8)
        compiled_fn = torch.compile(fn, backend="inductor")

        out = compiled_fn(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

        self._clear_dynamo_and_codecache()
        self.assertEqual(compiled_fn(x), out)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

        orig_dtype = torch.get_autocast_dtype("cpu")
        torch.set_autocast_dtype("cpu", torch.float16)
        try:
            self._clear_dynamo_and_codecache()
            out = compiled_fn(x)
        finally:
            torch.set_autocast_dtype("cpu", orig_dtype)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_inference_mode_in_graph_cache_hit(self):
        """
        torch.inference_mode inside the compiled function traces
        _enter_inference_mode/_exit_inference_mode nodes, which must not bypass
        AOTAutogradCache. See #191106.
        """

        def fn(x):
            with torch.inference_mode():
                return (x @ x).relu().sum()

        x = torch.randn(8, 8)
        compiled_fn = torch.compile(fn, backend="inductor")

        # First call misses and saves (no bypass).
        self.assertEqual(compiled_fn(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

        # Second call hits after clearing in-memory state.
        self._clear_dynamo_and_codecache()
        self.assertEqual(compiled_fn(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_refs_tensor_in_graph_cache_hit(self):
        """
        torch.tensor(data) with a data-dependent scalar traces a raw
        torch._refs.tensor node, which must not bypass AOTAutogradCache. See
        #191106.
        """

        def fn(x):
            return torch.tensor([x.sum().item(), 2.0, 3.0])

        x = torch.randn(8)
        compiled_fn = torch.compile(fn, backend="inductor")

        # First call misses and saves (no bypass).
        self.assertEqual(compiled_fn(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

        # Second call hits after clearing in-memory state.
        self._clear_dynamo_and_codecache()
        self.assertEqual(compiled_fn(x), fn(x))
        self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
        self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)

    @unittest.skipIf(not HAS_GPU, "requires accelerator")
    @functorch_config.patch({"enable_autograd_cache": True})
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    def test_autocast_cache_distinguishes_dtype(self):
        """
        Ensure AOTAutograd cache key includes autocast dtype so that
        graphs compiled under different autocast dtypes are not reused.
        """

        class TwoLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(64, 64)
                self.fc2 = torch.nn.Linear(64, 64)

            def forward(self, x):
                return self.fc2(torch.nn.functional.gelu(self.fc1(x)))

        with fresh_cache():
            model = TwoLinear().to(GPU_TYPE).eval()
            x = torch.randn(2, 64, device=GPU_TYPE)

            # Run 1: compile under bfloat16 autocast
            torch._dynamo.reset()
            compiled1 = torch.compile(model, backend="inductor")
            with torch.no_grad(), torch.amp.autocast(GPU_TYPE, dtype=torch.bfloat16):
                out_bf16 = compiled1(x)
            self.assertEqual(out_bf16.dtype, torch.bfloat16)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            # Run 2: compile under float16 autocast
            counters.clear()
            torch._dynamo.reset()
            compiled2 = torch.compile(model, backend="inductor")
            with torch.no_grad(), torch.amp.autocast(GPU_TYPE, dtype=torch.float16):
                out_fp16 = compiled2(x)
            self.assertEqual(out_fp16.dtype, torch.float16)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            # Run 3: compile under bfloat16 again
            counters.clear()
            torch._dynamo.reset()
            compiled3 = torch.compile(model, backend="inductor")
            with torch.no_grad(), torch.amp.autocast(GPU_TYPE, dtype=torch.bfloat16):
                out_bf16_2 = compiled3(x)
            self.assertEqual(out_bf16_2.dtype, torch.bfloat16)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            # Run 4: compile under float16 again
            counters.clear()
            torch._dynamo.reset()
            compiled4 = torch.compile(model, backend="inductor")
            with torch.no_grad(), torch.amp.autocast(GPU_TYPE, dtype=torch.float16):
                out_fp16_2 = compiled4(x)
            self.assertEqual(out_fp16_2.dtype, torch.float16)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @unittest.skipIf(not HAS_GPU, "requires accelerator")
    @functorch_config.patch({"enable_autograd_cache": True})
    @inductor_config.patch("fx_graph_cache", True)
    @inductor_config.patch("fx_graph_remote_cache", False)
    def test_autocast_in_graph_is_cacheable(self):
        """
        An autocast context manager inside the compiled region is traced into
        _enter_autocast/_exit_autocast nodes. Those are cacheable, and the dtype
        they carry is part of the key, so graphs compiled under different dtypes
        must not be reused for each other.
        """

        def fn(x, w, dtype):
            with torch.amp.autocast(GPU_TYPE, dtype=dtype):
                return torch.nn.functional.gelu(x @ w)

        def run(dtype):
            torch._dynamo.reset()
            counters.clear()
            compiled = torch.compile(fn, backend="inductor")
            with torch.no_grad():
                out = compiled(x, w, dtype)
            return out, (
                counters["aot_autograd"]["autograd_cache_miss"],
                counters["aot_autograd"]["autograd_cache_hit"],
                counters["aot_autograd"]["autograd_cache_bypass"],
            )

        with fresh_cache():
            x = torch.randn(8, 64, device=GPU_TYPE)
            w = torch.randn(64, 64, device=GPU_TYPE)

            out_bf16, (miss, hit, bypass) = run(torch.bfloat16)
            self.assertEqual(out_bf16.dtype, torch.bfloat16)
            # Previously this bypassed the cache entirely.
            self.assertEqual(bypass, 0)
            self.assertEqual((miss, hit), (1, 0))

            # A different dtype must not reuse the bfloat16 entry.
            out_fp16, (miss, hit, bypass) = run(torch.float16)
            self.assertEqual(out_fp16.dtype, torch.float16)
            self.assertEqual(bypass, 0)
            self.assertEqual((miss, hit), (1, 0))

            # Recompiling the original dtype hits.
            out_bf16_2, (miss, hit, bypass) = run(torch.bfloat16)
            self.assertEqual(out_bf16_2.dtype, torch.bfloat16)
            self.assertEqual((miss, hit), (0, 1))
            self.assertEqual(out_bf16_2, out_bf16)

            # ...and so does the second dtype, with its own entry.
            out_fp16_2, (miss, hit, bypass) = run(torch.float16)
            self.assertEqual(out_fp16_2.dtype, torch.float16)
            self.assertEqual((miss, hit), (0, 1))
            self.assertEqual(out_fp16_2, out_fp16)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_region_activation_memory_budget_causes_cache_miss(self):
        """Changing the budget set via torch.autograd.graph.region_activation_memory_budget
        invalidates the AOTAutograd cache."""

        def make_fn(budget):
            def fn(x, y):
                with torch.autograd.graph.region_activation_memory_budget(budget):
                    return (torch.mm(x, y) + 1).relu()

            return fn

        with fresh_cache():
            compiled_fn1 = torch.compile(make_fn(0.3), backend="inductor")
            x1 = torch.randn(10, 10, requires_grad=True)
            y1 = torch.randn(10, 10, requires_grad=True)
            compiled_fn1(x1, y1).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            self._clear_dynamo_and_codecache()

            compiled_fn2 = torch.compile(make_fn(0.8), backend="inductor")
            x2 = torch.randn(10, 10, requires_grad=True)
            y2 = torch.randn(10, 10, requires_grad=True)
            compiled_fn2(x2, y2).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            self._clear_dynamo_and_codecache()

            # Same budget as the first compile -> cache hit.
            compiled_fn3 = torch.compile(make_fn(0.3), backend="inductor")
            x3 = torch.randn(10, 10, requires_grad=True)
            y3 = torch.randn(10, 10, requires_grad=True)
            compiled_fn3(x3, y3).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_region_activation_memory_budget_graph_break_cache(self):
        """With graph breaks, changing one graph's budget causes a miss for
        that graph but a hit for the unchanged graph."""

        def make_fn(budget_a, budget_b):
            def fn(x):
                with torch.autograd.graph.region_activation_memory_budget(budget_a):
                    x = (x + 1).relu()
                torch._dynamo.graph_break()
                with torch.autograd.graph.region_activation_memory_budget(budget_b):
                    return (x * 2).relu()

            return fn

        with fresh_cache():
            # First run: (0.3, 0.5) -> 2 misses (one per graph)
            compiled = torch.compile(make_fn(0.3, 0.5), backend="inductor")
            x = torch.randn(10, 10, requires_grad=True)
            compiled(x).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            self._clear_dynamo_and_codecache()

            # Change only graph B: (0.3, 0.8) -> 1 hit (A), 1 miss (B)
            compiled = torch.compile(make_fn(0.3, 0.8), backend="inductor")
            x = torch.randn(10, 10, requires_grad=True)
            compiled(x).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 3)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            self._clear_dynamo_and_codecache()

            # Change only graph A: (0.7, 0.8) -> 1 miss (A), 1 hit (B)
            compiled = torch.compile(make_fn(0.7, 0.8), backend="inductor")
            x = torch.randn(10, 10, requires_grad=True)
            compiled(x).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 4)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    @functorch_config.patch({"activation_memory_budget_require_full_coverage": False})
    def test_region_activation_memory_budget_partial_coverage_graph_break_cache(
        self,
    ):
        def fn(x):
            with torch.autograd.graph.region_activation_memory_budget(0.3):
                x = (x + 1).relu()
                torch._dynamo.graph_break()
                x = (x * 2).relu()
            return (x + 3).relu()

        with fresh_cache():
            compiled = torch.compile(fn, backend="inductor")
            x = torch.randn(10, 10, requires_grad=True)
            compiled(x).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            self._clear_dynamo_and_codecache()

            compiled = torch.compile(fn, backend="inductor")
            x = torch.randn(10, 10, requires_grad=True)
            compiled(x).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 2)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_annotation_value_causes_cache_miss(self):
        """Dynamo recompiles a frame entered under a different annotation; the
        resulting graphs differ only in node.meta, so the annotation must be in
        the cache key for joint passes that read it."""

        def fn(x):
            return (x + 1).relu()

        with fresh_cache():
            compiled = torch.compile(fn, backend="inductor")
            for stage in (0, 1, 0):
                with torch.fx.traceback.annotate({"stage": stage}):
                    compiled(torch.randn(10, 10, requires_grad=True)).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            self._clear_dynamo_and_codecache()

            with torch.fx.traceback.annotate({"stage": 1}):
                torch.compile(fn, backend="inductor")(
                    torch.randn(10, 10, requires_grad=True)
                ).sum().backward()

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)


@functorch_config.patch({"bundled_autograd_cache": True})
class AOTAutogradCacheBundledTests(AOTAutogradCacheTests):
    pass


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
    @property
    def device_type(self) -> str:
        return ACC_TYPE
        return device_type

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
        return self._gen_cache_key_from_gm(
            fx_g, example_inputs, config, act_input_paths
        )

    def _gen_cache_key_from_gm(self, fx_g, example_inputs, config, act_input_paths=()):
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

    def _make_wrapped_gm(self, target, cache_hash, example):
        """cache_hash=None leaves user_cache_hash unset."""
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["example_value"] = example
        result = graph.call_function(target, (x,))
        result.meta["example_value"] = example
        result.meta["is_wrapped"] = True
        if cache_hash is not None:
            result.meta["user_cache_hash"] = cache_hash
        graph.output(result)
        return GraphModule(torch.nn.Module(), graph)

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

    def test_different_inputs(self):
        def fn(x):
            return x.cos().sin()

        config = self.default_config()
        c1 = self.gen_cache_key(fn, config, inputs=[torch.ones(3)])
        c2 = self.gen_cache_key(fn, config, inputs=[torch.ones(2)])
        self.assertNotEqual(c1, c2)

    def test_different_global_configs(self):
        def fn(x):
            return x.cos().sin()

        config = self.default_config()

        c1 = self.gen_cache_key(fn, config)
        c2 = self.gen_cache_key(fn, config)
        self.assertEqual(c1, c2)

        c1 = self.gen_cache_key(fn, config)

        # Change functorch config
        with functorch_config.patch(
            {"debug_assert": not functorch_config.debug_assert}
        ):
            c2 = self.gen_cache_key(fn, config)

        self.assertNotEqual(c1, c2)

        c1 = self.gen_cache_key(fn, config)
        # Change inductor config
        with inductor_config.patch({"debug": not inductor_config.debug}):
            c2 = self.gen_cache_key(fn, config)

        self.assertNotEqual(c1, c2)

        c1 = self.gen_cache_key(fn, config)
        # Change torch grad enabled
        with torch.no_grad():
            c2 = self.gen_cache_key(fn, config)
        self.assertNotEqual(c1, c2)

    def test_wrapped_user_cache_hash_in_key(self):
        def make_graph(cache_hash, nested):
            example = torch.ones(3)
            inner = self._make_wrapped_gm(_opaque_scale, cache_hash, example)
            if not nested:
                return inner, [example]

            root = torch.nn.Module()
            root.body = inner
            outer_graph = torch.fx.Graph()
            x = outer_graph.placeholder("x")
            x.meta["example_value"] = example
            result = outer_graph.call_module("body", (x,))
            result.meta["example_value"] = example
            outer_graph.output(result)
            return GraphModule(root, outer_graph), [example]

        config = self.default_config()
        for nested in (False, True):
            with self.subTest(nested=nested):
                gm, inputs = make_graph("hash_a", nested)
                key_a, _ = self._gen_cache_key_from_gm(gm, inputs, config)
                gm, inputs = make_graph("hash_a", nested)
                same_key, _ = self._gen_cache_key_from_gm(gm, inputs, config)
                gm, inputs = make_graph("hash_b", nested)
                different_key, _ = self._gen_cache_key_from_gm(gm, inputs, config)

                self.assertEqual(key_a, same_key)
                self.assertNotEqual(key_a, different_key)

                gm, inputs = make_graph(None, nested)
                with self.assertRaises(BypassAOTAutogradCache) as cm:
                    self._gen_cache_key_from_gm(gm, inputs, config)
                message = str(cm.exception)
                self.assertRegex(
                    message,
                    r"Unsupported call_function target .*_opaque_scale",
                )
                if nested:
                    self.assertRegex(message, r"\nSubgraph: body\Z")
                else:
                    self.assertNotIn("Subgraph:", message)

    def test_nested_check_failure_names_subgraph(self):
        # The original exception is re-raised with its type intact; only a
        # message that str() renders verbatim gains the Subgraph line.
        example = torch.ones(3)
        root = torch.nn.Module()
        root.body = self._make_wrapped_gm(_opaque_scale, None, example)
        graph = torch.fx.Graph()
        graph.output(graph.call_module("body", (graph.placeholder("x"),)))
        gm = GraphModule(root, graph)

        for exc, message in (
            (AssertionError("bad"), "bad\nSubgraph: body"),
            (OSError(2, "missing"), "[Errno 2] missing"),
            (KeyError("k"), "'k'"),
        ):

            def fail(node, exc=exc):
                if node.graph is gm.body.graph:
                    raise exc

            with self.subTest(type(exc).__name__):
                with (
                    patch.object(autograd_cache, "check_node_safe", side_effect=fail),
                    self.assertRaises(type(exc)) as cm,
                ):
                    check_cacheable(gm)
                self.assertIs(cm.exception, exc)
                self.assertEqual(str(cm.exception), message)

    def test_wrapped_user_cache_hash_must_be_str(self):
        # A non-string hash is a producer bug, not key material: tensors reduce
        # to metadata only, silently under-keying. The type check must come
        # before any truthiness test: 0 is falsy and bool() of the tensor raises.
        example = torch.ones(3)
        target = _opaque_scale
        for bad_hash in (123, 0, torch.ones(2)):
            with self.subTest(bad_hash=bad_hash):
                gm = self._make_wrapped_gm(target, bad_hash, example)
                (node,) = gm.graph.find_nodes(op="call_function", target=target)
                with self.assertRaisesRegex(
                    AssertionError, f"user_cache_hash on {node.name} must be a str"
                ):
                    check_cacheable(gm)

    def test_wrapped_user_cache_hash_empty_falls_through(self):
        example = torch.ones(3)

        with self.assertRaisesRegex(
            BypassAOTAutogradCache,
            r"Unsupported call_function target .*_opaque_scale",
        ):
            check_cacheable(self._make_wrapped_gm(_opaque_scale, "", example))

        # Empty/absent hashes fall through, so the target must be cacheable.
        target = _wrapped_hash_target
        marked_cacheable = {f"{target.__module__}.{target.__name__}": "v1"}
        config = self.default_config()
        with inductor_config.patch(
            "unsafe_marked_cacheable_functions", marked_cacheable
        ):
            empty_key, _ = self._gen_cache_key_from_gm(
                self._make_wrapped_gm(target, "", example), [example], config
            )
            absent_key, _ = self._gen_cache_key_from_gm(
                self._make_wrapped_gm(target, None, example), [example], config
            )
            # Equality alone would pass if collection skipped this cacheable
            # target.
            hashed_key, _ = self._gen_cache_key_from_gm(
                self._make_wrapped_gm(target, "nonempty_hash", example),
                [example],
                config,
            )
        self.assertEqual(empty_key, absent_key)
        self.assertNotEqual(hashed_key, absent_key)

    def test_wrapped_user_cache_hash_is_module_scoped(self):
        # Node meta is not serialized, so a key without the module path would
        # see the same hash at the same node index in both graphs.
        #
        # Both children must be is_wrapped: FX emits a wrap() preamble per
        # is_wrapped node into the generated code, so marking only the hashed
        # child would split the keys by codegen alone and pass vacuously.
        #
        # Marking the target cacheable lets the unhashed child pass
        # check_node_safe.
        target = _wrapped_hash_target
        marked_cacheable = {f"{target.__module__}.{target.__name__}": "v1"}

        def make_graph(hashed_child):
            example = torch.ones(3)
            root = torch.nn.Module()
            for child in ("body_a", "body_b"):
                cache_hash = "shared_hash" if child == hashed_child else None
                setattr(root, child, self._make_wrapped_gm(target, cache_hash, example))

            outer_graph = torch.fx.Graph()
            x = outer_graph.placeholder("x")
            x.meta["example_value"] = example
            a = outer_graph.call_module("body_a", (x,))
            a.meta["example_value"] = example
            b = outer_graph.call_module("body_b", (a,))
            b.meta["example_value"] = example
            outer_graph.output(b)
            return GraphModule(root, outer_graph), [example]

        config = self.default_config()
        with inductor_config.patch(
            "unsafe_marked_cacheable_functions", marked_cacheable
        ):
            key_a, _ = self._gen_cache_key_from_gm(*make_graph("body_a"), config)
            key_b, _ = self._gen_cache_key_from_gm(*make_graph("body_b"), config)
        self.assertNotEqual(key_a, key_b)

    def test_wrapped_user_cache_hash_is_node_scoped(self):
        # Only the middle call needs its hash; the outer two are marked
        # cacheable. ("v1", "v2", "") and ("", "v1", "v2") list the same
        # non-empty hashes in node order, so only node positions tell them apart.
        target = _wrapped_hash_target
        marked_cacheable = {f"{target.__module__}.{target.__name__}": "v1"}
        example = torch.ones(3)
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        node.meta["example_value"] = example
        wrapped = []
        for fn in (target, _opaque_scale, target):
            node = graph.call_function(fn, (node,))
            node.meta.update(example_value=example, is_wrapped=True)
            wrapped.append(node)
        graph.output(node)
        gm = GraphModule(torch.nn.Module(), graph)
        config = self.default_config()

        def key(hashes):
            for wrapped_node, cache_hash in zip(wrapped, hashes, strict=True):
                wrapped_node.meta["user_cache_hash"] = cache_hash
            return self._gen_cache_key_from_gm(gm, [example], config)[0]

        with inductor_config.patch(
            "unsafe_marked_cacheable_functions", marked_cacheable
        ):
            self.assertNotEqual(key(("v1", "v2", "")), key(("", "v1", "v2")))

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

    @requires_triton()
    @parametrize(
        "version,bypass", [("3.1.0", True), ("3.2.0", False), ("3.10.0", False)]
    )
    def test_triton_version_check(self, version, bypass):
        # As strings, "3.10.0" < "3.2.0".
        def fn(x):
            return x.sin()

        config = self.default_config()
        get_triton_version.cache_clear()
        self.addCleanup(get_triton_version.cache_clear)
        with patch.object(triton, "__version__", version):
            if bypass:
                with self.assertRaisesRegex(
                    BypassAOTAutogradCache, "requires triton 3.2.0"
                ):
                    self.gen_cache_key(fn, config)
            else:
                self.gen_cache_key(fn, config)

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
            r"(?s)_opaque_scale.*\nSubgraph: bwd_body_\d+\Z",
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

    @requires_gpu_and_triton
    def test_prepare_for_pickle_clears_benchmark_failure_reasons(self):
        """prepare_for_pickle clears benchmark_failure_reasons which can hold
        exec'd launcher keys that aren't picklable.
        """
        from torch._inductor.runtime.hints import (
            AttrsDescriptorWrapper,
            DeviceProperties,
            HeuristicType,
        )
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.utils import triton_version_uses_attrs_dict

        meta = {
            "signature": {
                "in_ptr0": "*fp32",
                "out_ptr0": "*fp32",
                "xnumel": "i32",
            },
            "device": DeviceProperties.create(torch.device(GPU_TYPE)),
            "configs": [AttrsDescriptorWrapper(divisible_by_16=(0, 1), equal_to_1=())],
            "constants": {},
        }
        if triton_version_uses_attrs_dict():
            meta["signature"]["XBLOCK"] = "constexpr"

        @triton.jit
        def _add_kernel(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * XBLOCK + tl.arange(0, XBLOCK)
            mask = offsets < xnumel
            x = tl.load(in_ptr0 + offsets, mask=mask)
            tl.store(out_ptr0 + offsets, x + 1.0, mask=mask)

        autotuner = CachingAutotuner(
            fn=_add_kernel,
            triton_meta=meta,
            configs=[triton.Config({"XBLOCK": 128})],
            save_cache_hook=False,
            mutated_arg_names=[],
            optimize_mem=True,
            heuristic_type=HeuristicType.POINTWISE,
            inductor_meta={"grid_type": "Grid1D"},
        )

        xnumel = 256
        inp = torch.randn(xnumel, device=GPU_TYPE)
        out = torch.empty_like(inp)
        autotuner.run(
            inp, out, xnumel, stream=torch.accelerator.current_stream().native_handle
        )
        self.assertEqual(out, inp + 1.0)

        # Inject a launcher key into benchmark_failure_reasons — this is how
        # the leak happens in production (launcher used as dict key).
        self.assertTrue(len(autotuner.launchers) > 0)
        launcher_fn = autotuner.launchers[0]
        autotuner.benchmark_failure_reasons[launcher_fn] = "test"

        # The autotuner is unpicklable: __getstate__ asserts launchers are
        # empty, and benchmark_failure_reasons holds an exec'd launcher key.
        with self.assertRaises((pickle.PicklingError, AttributeError, AssertionError)):
            pickle.dumps(autotuner)

        # prepare_for_pickle clears benchmark_failure_reasons (and other
        # unpicklable fields), making pickle succeed.
        autotuner.prepare_for_pickle()
        self.assertEqual(autotuner.benchmark_failure_reasons, {})
        pickle.dumps(autotuner)

    def test_nested_tensor_subclass_cache_key(self):
        ctx = multiprocessing.get_context("spawn")
        results = []
        for _ in range(2):
            queue = ctx.Queue()
            p = ctx.Process(
                target=_subprocess_gen_nested_subclass_cache_key,
                args=(queue,),
            )
            p.start()
            p.join()

            if p.exitcode != 0:
                self.skipTest(f"Subprocess exited with code {p.exitcode}")

            results.append(queue.get())

        # Cache keys from two different processes should be identical
        self.assertEqual(
            results[0],
            results[1],
            "Nested tensor subclass cache keys should be identical across processes",
        )

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_dtensor_different_process_cache_key(self):
        """
        Test that DTensor cache keys are consistent across different processes.

        This is a critical test for warm start cache hits. The cache key must be
        deterministic and not depend on process-specific values like memory addresses
        or object ids that would differ between processes.
        """
        ctx = multiprocessing.get_context("spawn")
        results = []
        for _ in range(2):
            queue = ctx.Queue()
            p = ctx.Process(
                target=_subprocess_gen_dtensor_cache_key,
                args=(queue,),
            )
            p.start()
            p.join()

            if p.exitcode != 0:
                self.skipTest(f"Subprocess exited with code {p.exitcode}")

            results.append(queue.get())

        # Cache keys from two different processes should be identical
        self.assertEqual(
            results[0],
            results[1],
            "DTensor cache keys should be identical across processes",
        )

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

    def test_current_accelerator_device_index_in_cache_key(self):
        aot_config = self.default_config()

        with FakeTensorMode():
            fake_cpu = torch.empty(4, device="cpu")
            fake_cuda = torch.empty(4, device="cuda:0")

        def make_input_and_arange_gm(input_val):
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            x.meta["example_value"] = input_val
            add = graph.call_function(torch.add, (x, 1))
            add.meta["example_value"] = input_val
            arange = graph.call_function(
                torch.arange, (4,), {"device": torch.device("cuda")}
            )
            arange.meta["example_value"] = fake_cuda
            graph.output((add, arange))
            return torch.fx.GraphModule({}, graph)

        def keys_for_devices(gm, example_inputs, *, compile_on_one_rank=False):
            ctx = TracingContext(FakeTensorMode(shape_env=ShapeEnv()))
            with (
                torch._guards.tracing(ctx),
                torch.compiler.config.patch(compile_on_one_rank=compile_on_one_rank),
                patch.object(
                    torch.accelerator,
                    "current_accelerator",
                    return_value=torch.device("cuda"),
                ),
                patch.object(torch.accelerator, "is_available", return_value=True),
                patch(
                    "torch._inductor.codecache.is_accelerator_initialized",
                    return_value=True,
                ),
                patch.object(
                    torch.accelerator, "current_device_index", return_value=0
                ) as get_device_index,
            ):
                with sanitize_gm_for_cache(gm):
                    key0, _ = autograd_cache_key(gm, example_inputs, aot_config, None)
                get_device_index.return_value = 1
                with sanitize_gm_for_cache(gm):
                    key1, _ = autograd_cache_key(gm, example_inputs, aot_config, None)
                return key0, key1, get_device_index.call_count

        with self.subTest("cpu_input_to_cuda"):
            gm = torch.fx.symbolic_trace(lambda x: (x.to("cuda") + 1,))
            for node in gm.graph.nodes:
                if node.op == "placeholder":
                    node.meta["example_value"] = fake_cpu
                elif node.op in ("call_method", "call_function"):
                    node.meta["example_value"] = fake_cuda
            key0, key1, _ = keys_for_devices(gm, [fake_cpu])
            self.assertNotEqual(key0, key1)

        with self.subTest("cpu_input_cuda_factory"):
            key0, key1, _ = keys_for_devices(
                make_input_and_arange_gm(fake_cpu), [fake_cpu]
            )
            self.assertNotEqual(key0, key1)

        with self.subTest("gpu_input_unqualified_factory"):
            key0, key1, _ = keys_for_devices(
                make_input_and_arange_gm(fake_cuda), [fake_cuda]
            )
            self.assertNotEqual(key0, key1)

        with self.subTest("pure_cpu_graph_shares_cache_and_skips_device_query"):
            gm = torch.fx.symbolic_trace(lambda x: (x.sin(),))
            for node in gm.graph.nodes:
                if node.op in ("placeholder", "call_method"):
                    node.meta["example_value"] = fake_cpu
            key0, key1, calls = keys_for_devices(gm, [fake_cpu])
            self.assertEqual(key0, key1)
            self.assertEqual(calls, 0)

        with self.subTest("compile_on_one_rank_omits_current_device_index"):
            key0, key1, calls = keys_for_devices(
                make_input_and_arange_gm(fake_cpu),
                [fake_cpu],
                compile_on_one_rank=True,
            )
            self.assertEqual(key0, key1)
            self.assertEqual(calls, 0)


def _subprocess_gen_dtensor_cache_key(queue):
    """
    Subprocess helper to generate a DTensor cache key.
    Must be at module level for multiprocessing to work.
    """
    import torch
    import torch._dynamo
    import torch.distributed as c10d
    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCachePickler
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate
    from torch.testing._internal.distributed.fake_pg import FakeStore

    fake_store = FakeStore()
    c10d.init_process_group("fake", store=fake_store, rank=0, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))

        # Create DTensor
        local_tensor = torch.zeros(4, 4)
        dtensor = DTensor.from_local(local_tensor, mesh, [Replicate()])

        def fn(x):
            return x.sin()

        # Get dynamo output
        torch._dynamo.reset()
        fx_graph = None

        def compiler(gm, inputs, **kwargs):
            nonlocal fx_graph
            fx_graph = gm
            return gm

        g = torch.compile(fn, backend=compiler, fullgraph=True)
        g(dtensor)

        pickler = AOTAutogradCachePickler(fx_graph)
        cache_key = pickler.get_hash(dtensor)

        queue.put(cache_key)
    finally:
        c10d.destroy_process_group()


def _subprocess_gen_nested_subclass_cache_key(queue):
    import torch
    import torch._dynamo
    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCachePickler
    from torch.testing._internal.two_tensor import TwoTensor

    inner1 = TwoTensor(torch.zeros(4, 4), torch.zeros(4, 4))
    inner2 = TwoTensor(torch.zeros(4, 4), torch.zeros(4, 4))
    nested_two_tensor = TwoTensor(inner1, inner2)

    def fn(x):
        return x.sin()

    # Get dynamo output
    torch._dynamo.reset()
    fx_graph = None

    def compiler(gm, inputs, **kwargs):
        nonlocal fx_graph
        fx_graph = gm
        return gm

    g = torch.compile(fn, backend=compiler, fullgraph=True)
    g(nested_two_tensor)

    pickler = AOTAutogradCachePickler(fx_graph)
    cache_key = pickler.get_hash(nested_two_tensor)

    queue.put(cache_key)


def _policy_save_mm(ctx, op, *args, **kwargs):
    if op == torch.ops.aten.mm.default:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.MUST_RECOMPUTE


def _policy_save_add(ctx, op, *args, **kwargs):
    if op == torch.ops.aten.add.Tensor:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.MUST_RECOMPUTE


def _policy_no_hash(ctx, op, *args, **kwargs):
    if op == torch.ops.aten.mm.default:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.MUST_RECOMPUTE


class _SACPolicyReceiver:
    """A bound-method SAC context_fn whose policy lives on the receiver."""

    def __init__(self, policy):
        self.policy = policy

    def ctx_fn(self):
        return create_selective_checkpoint_contexts(self.policy)


_SACPolicyReceiver.ctx_fn.cache_hash = "receiver_policy_v1"


def _create_sac_ctx_fn(policy, cache_hash=None):
    """
    Helper to create a SAC context_fn with cache_hash set on the partial.
    """
    ctx_fn = functools.partial(create_selective_checkpoint_contexts, policy)
    if cache_hash is not None:
        ctx_fn.cache_hash = cache_hash
    return ctx_fn


class HOPCacheTests(CacheKeyEquivalenceMixin, torch._dynamo.test_case.TestCase):
    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()

    def tearDown(self):
        super().tearDown()
        counters.clear()
        torch._dynamo.reset()

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_different_sac_policies_cause_cache_miss(self):
        def gn(x, y):
            a = torch.mm(x, y)
            b = torch.add(a, x)
            return b

        ctx_fn_save_mm = _create_sac_ctx_fn(_policy_save_mm, "policy_save_mm_v1")

        ctx_fn_save_add = _create_sac_ctx_fn(_policy_save_add, "policy_save_add_v1")

        @torch.compile(backend="inductor")
        def fn_with_checkpoint(x, y, ctx_fn):
            return checkpoint(gn, x, y, use_reentrant=False, context_fn=ctx_fn)

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        with fresh_cache():
            fn_with_checkpoint(x, y, ctx_fn_save_mm)

            # First run: miss=1, hit=0
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            torch._dynamo.reset()

            fn_with_checkpoint(x, y, ctx_fn_save_add)

            # Different policy: miss=2, hit=0 (policy is part of cache key)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_same_sac_policy_causes_cache_hit(self):
        def gn(x, y):
            a = torch.mm(x, y)
            b = torch.add(a, x)
            return b

        ctx_fn = _create_sac_ctx_fn(_policy_save_mm, "policy_save_mm_v1")

        @torch.compile(backend="inductor")
        def fn_with_checkpoint(x, y):
            return checkpoint(gn, x, y, use_reentrant=False, context_fn=ctx_fn)

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        with fresh_cache():
            fn_with_checkpoint(x, y)

            # First run: miss=1, hit=0
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            torch._dynamo.reset()

            fn_with_checkpoint(x, y)

            # Same policy: miss stays at 1, hit increments to 1
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_checkpoint_with_dropout_caches_correctly(self):
        def gn(x):
            return torch.dropout(x, p=0.5, train=True)

        @torch.compile(backend="inductor")
        def fn(x):
            return checkpoint(gn, x, use_reentrant=False)

        x = torch.randn(4, 4, requires_grad=True)

        with fresh_cache():
            out1 = fn(x.clone().requires_grad_(True))
            out1.sum().backward()

            # First run: miss=1, hit=0
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            torch._dynamo.reset()

            out2 = fn(x.clone().requires_grad_(True))
            out2.sum().backward()

            # Same function with RNG HOPs: miss stays at 1, hit increments to 1
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_sac_bound_method_context_fn_caches_per_receiver(self):
        # A bound method reads cache_hash through to its function, and the
        # receiver is pickled into the key with the graph module, so receivers
        # selecting different policies get different entries.
        def gn(x, y):
            return torch.add(torch.mm(x, y), x)

        @torch.compile(backend="inductor")
        def fn_with_checkpoint(x, y, receiver):
            return checkpoint(gn, x, y, use_reentrant=False, context_fn=receiver.ctx_fn)

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        with fresh_cache():
            fn_with_checkpoint(x, y, _SACPolicyReceiver(_policy_save_mm))
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            torch._dynamo.reset()
            fn_with_checkpoint(x, y, _SACPolicyReceiver(_policy_save_mm))
            # Another receiver with the same policy: hit
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

            torch._dynamo.reset()
            fn_with_checkpoint(x, y, _SACPolicyReceiver(_policy_save_add))
            # A receiver selecting a different policy: miss, not a stale hit
            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch("enable_autograd_cache", True)
    def test_sac_without_cache_hash_bypasses_cache(self):
        def gn(x, y):
            a = torch.mm(x, y)
            b = torch.add(a, x)
            return b

        ctx_fn = _create_sac_ctx_fn(_policy_no_hash)  # No cache_hash

        @torch.compile(backend="inductor")
        def fn_with_checkpoint(x, y):
            return checkpoint(gn, x, y, use_reentrant=False, context_fn=ctx_fn)

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        with fresh_cache():
            fn_with_checkpoint(x, y)

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 0)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)
            self.assertGreater(counters["aot_autograd"]["autograd_cache_bypass"], 0)

    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_changing_cache_hash_invalidates_cache(self):
        def gn(x, y):
            a = torch.mm(x, y)
            b = torch.add(a, x)
            return b

        ctx_fn_mm = _create_sac_ctx_fn(_policy_save_mm, "policy_save_mm_v1")

        ctx_fn_add = _create_sac_ctx_fn(_policy_save_add, "policy_save_add_v1")

        @torch.compile(backend="inductor")
        def fn_mm(x, y):
            return checkpoint(gn, x, y, use_reentrant=False, context_fn=ctx_fn_mm)

        @torch.compile(backend="inductor")
        def fn_add(x, y):
            return checkpoint(gn, x, y, use_reentrant=False, context_fn=ctx_fn_add)

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        with fresh_cache():
            fn_mm(x, y)

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

            torch._dynamo.reset()

            fn_add(x, y)

            self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 2)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 0)

    # NB: no strict_autograd_cache here. The nested-body check bypasses the
    # cache, and strict mode turns a bypass into a hard error.
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch({"enable_autograd_cache": True})
    def test_checkpoint_body_opaque_callable_not_stale(self):
        """A cached checkpoint body must not outlive behavior its key cannot see.

        Dynamo leaves _opaque_global_scale opaque, while AOT traces through it. The
        cache key records its stable import path, not its body or referenced
        state; changing _OPAQUE_SCALE models a deployment changing behavior at
        that path. Assert the gradient and cache participation, not a particular
        outcome: any way of avoiding the stale result is acceptable.
        """

        def grad_of_compiled():
            torch._dynamo.reset()
            x = torch.ones(4, requires_grad=True)
            compiled = torch.compile(
                lambda x: checkpoint(_opaque_global_scale, x, use_reentrant=False),
                backend="inductor",
                fullgraph=True,
            )
            return torch.autograd.grad(compiled(x).sum(), x)[0]

        original_scale = _OPAQUE_SCALE[0]
        try:
            _OPAQUE_SCALE[0] = 2.0
            with fresh_cache():
                self.assertEqual(grad_of_compiled(), torch.full((4,), 2.0))
                _OPAQUE_SCALE[0] = 3.0
                self.assertEqual(grad_of_compiled(), torch.full((4,), 3.0))
                stats = counters["aot_autograd"]
                self.assertEqual(
                    stats["autograd_cache_hit"]
                    + stats["autograd_cache_miss"]
                    + stats["autograd_cache_bypass"],
                    2,
                )
        finally:
            _OPAQUE_SCALE[0] = original_scale


@instantiate_parametrized_tests
class CacheKeyAPITests(torch._dynamo.test_case.TestCase):
    """
    Verify that the exposed autograd_cache_key API function produces the same
    cache key that the internal compilation pipeline would.
    """

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()

    def tearDown(self):
        super().tearDown()
        counters.clear()
        torch._dynamo.reset()

    def _compile_and_capture(self, fn, *args):
        """Run torch.compile with the inductor backend and capture the
        ground-truth cache key, graph module, and example inputs produced
        during compilation."""
        torch._dynamo.reset()
        real_compile_fx = torch._inductor.compile_fx.compile_fx
        captured_key = None
        captured_gm = None
        captured_example_inputs = None

        def capturing_compile_fx(model_, example_inputs_, **kwargs):
            nonlocal captured_gm, captured_example_inputs
            captured_gm = model_
            captured_example_inputs = list(example_inputs_)
            return real_compile_fx(model_, example_inputs_, **kwargs)

        real_cache_key = autograd_cache.autograd_cache_key

        def capturing_cache_key(
            mod, ei, config, compiler_config_extra=None, act_input_paths=()
        ):
            nonlocal captured_key
            result = real_cache_key(
                mod, ei, config, compiler_config_extra, act_input_paths
            )
            captured_key = result[0]
            return result

        with fresh_cache():
            with (
                patch(
                    "torch._inductor.compile_fx.compile_fx",
                    side_effect=capturing_compile_fx,
                ),
                patch(
                    "torch._functorch._aot_autograd.autograd_cache.autograd_cache_key",
                    side_effect=capturing_cache_key,
                ),
            ):
                torch.compile(fn, fullgraph=True)(*args)  # noqa: UNSPECIFIED_BACKEND

        self.assertIsNotNone(captured_key)
        return captured_key, captured_gm, captured_example_inputs

    def _tracing_context(self):
        """Create a TracingContext with a ShapeEnv, as required by
        _check_can_cache inside the cache key computation."""
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        return torch._guards.tracing(TracingContext(fake_mode))

    def _aot_autograd_cache_key(self, fx_graph, example_inputs):
        """Call aot_autograd.autograd_cache_key with the same config and
        tracing context that compile_fx would use."""
        from torch._inductor.compile_fx import create_compiler_config_extra
        from torch._inductor.decomposition import select_decomp_table

        compiler_config_extra = create_compiler_config_extra(fx_graph)
        decompositions = select_decomp_table()

        # Match the config patches that compile_fx applies during compilation
        # so that the autograd_config snapshot is identical.
        with (
            self._tracing_context(),
            functorch_config.patch(
                unlift_effect_tokens=True,
                selective_decompose=inductor_config.selective_decompose,
            ),
        ):
            return aot_autograd.autograd_cache_key(
                fx_graph,
                example_inputs,
                ignore_shape_env=True,
                decompositions=decompositions,
                compiler_config_extra=compiler_config_extra,
                keep_inference_input_mutations=True,
            )

    def _compile_fx_cache_key(self, fx_graph, example_inputs):
        """Call compile_fx.autograd_cache_key, the higher-level API that
        handles decompositions and config patching internally."""
        with self._tracing_context():
            return compile_fx.autograd_cache_key(
                fx_graph,
                example_inputs,
                ignore_shape_env=True,
            )

    @requires_triton()
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_cache_key_matches_torch_compile(self):
        """autograd_cache_key matches the real compile_fx pipeline."""

        def fn(x):
            return x.sin() + x.cos()

        x = torch.randn(4, 4)
        gt_key, fx_graph, example_inputs = self._compile_and_capture(fn, x)
        api_key, _ = self._aot_autograd_cache_key(fx_graph, example_inputs)
        cfx_key, _ = self._compile_fx_cache_key(fx_graph, example_inputs)

        self.assertEqual(gt_key, api_key)
        self.assertEqual(gt_key, cfx_key)

    @requires_triton()
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_cache_key_stable_across_calls(self):
        """Cache keys should be deterministic."""

        def fn(x):
            return x.sin() + x.cos()

        x = torch.randn(4, 4)
        gt_key, fx_graph, example_inputs = self._compile_and_capture(fn, x)
        key1, _ = self._aot_autograd_cache_key(fx_graph, example_inputs)
        key2, _ = self._aot_autograd_cache_key(fx_graph, example_inputs)
        cfx_key1, _ = self._compile_fx_cache_key(fx_graph, example_inputs)
        cfx_key2, _ = self._compile_fx_cache_key(fx_graph, example_inputs)
        self.assertEqual(gt_key, key1)
        self.assertEqual(key1, key2)
        self.assertEqual(gt_key, cfx_key1)
        self.assertEqual(cfx_key1, cfx_key2)

    @requires_triton()
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_cache_key_varies_with_different_inputs(self):
        """Different input dtypes should produce different cache keys."""

        def fn(x):
            return x.sin() + x.cos()

        x_float = torch.randn(4, 4)
        x_double = torch.randn(4, 4, dtype=torch.float64)

        gt_key1, graph1, inputs1 = self._compile_and_capture(fn, x_float)
        gt_key2, graph2, inputs2 = self._compile_and_capture(fn, x_double)
        api_key1, _ = self._aot_autograd_cache_key(graph1, inputs1)
        api_key2, _ = self._aot_autograd_cache_key(graph2, inputs2)
        cfx_key1, _ = self._compile_fx_cache_key(graph1, inputs1)
        cfx_key2, _ = self._compile_fx_cache_key(graph2, inputs2)
        self.assertEqual(gt_key1, api_key1)
        self.assertEqual(gt_key2, api_key2)
        self.assertEqual(gt_key1, cfx_key1)
        self.assertEqual(gt_key2, cfx_key2)
        self.assertNotEqual(gt_key1, gt_key2)

    @requires_triton()
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_cache_key_varies_with_different_graphs(self):
        """Different model functions should produce different cache keys."""

        def fn1(x):
            return x.sin() + x.cos()

        def fn2(x):
            return x.exp() * x.log()

        x = torch.randn(4, 4)

        gt_key1, graph1, inputs1 = self._compile_and_capture(fn1, x)
        gt_key2, graph2, inputs2 = self._compile_and_capture(fn2, x)
        api_key1, _ = self._aot_autograd_cache_key(graph1, inputs1)
        api_key2, _ = self._aot_autograd_cache_key(graph2, inputs2)
        cfx_key1, _ = self._compile_fx_cache_key(graph1, inputs1)
        cfx_key2, _ = self._compile_fx_cache_key(graph2, inputs2)
        self.assertEqual(gt_key1, api_key1)
        self.assertEqual(gt_key2, api_key2)
        self.assertEqual(gt_key1, cfx_key1)
        self.assertEqual(gt_key2, cfx_key2)
        self.assertNotEqual(gt_key1, gt_key2)

    @requires_triton()
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_cache_key_for_module(self):
        """autograd_cache_key matches compilation for nn.Modules."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x).relu()

        mod = MyModule()
        x = torch.randn(4, 4)
        gt_key, fx_graph, example_inputs = self._compile_and_capture(mod, x)
        api_key, _ = self._aot_autograd_cache_key(fx_graph, example_inputs)
        cfx_key, _ = self._compile_fx_cache_key(fx_graph, example_inputs)

        self.assertEqual(gt_key, api_key)
        self.assertEqual(gt_key, cfx_key)

    @requires_triton()
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    def test_cache_key_for_multiple_outputs(self):
        """autograd_cache_key matches compilation for multiple outputs."""

        def fn(x):
            return x.sin(), x.cos()

        x = torch.randn(4, 4)
        gt_key, fx_graph, example_inputs = self._compile_and_capture(fn, x)
        api_key, _ = self._aot_autograd_cache_key(fx_graph, example_inputs)
        cfx_key, _ = self._compile_fx_cache_key(fx_graph, example_inputs)

        self.assertEqual(gt_key, api_key)
        self.assertEqual(gt_key, cfx_key)

    @requires_triton()
    @inductor_config.patch("fx_graph_remote_cache", False)
    @inductor_config.patch("fx_graph_cache", True)
    @functorch_config.patch(
        {"enable_autograd_cache": True, "strict_autograd_cache": True}
    )
    @parametrize(
        "dynamic_shapes",
        ("from_example_inputs", "from_graph", "from_tracing_context"),
    )
    @parametrize("aot", (False, True))
    def test_standalone_compile_cache_key_matches_standalone_compile(
        self, dynamic_shapes, aot
    ):
        """standalone_compile.autograd_cache_key matches the real key
        produced when running standalone_compile end-to-end."""
        from contextlib import nullcontext

        from torch._inductor.standalone_compile import standalone_compile

        # Build an FX graph directly: sin(x) + cos(x)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        with fake_mode:
            fake_x = torch.randn(4, 4)
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["example_value"] = fake_x
        sin = graph.call_method("sin", (x,))
        sin.meta["example_value"] = fake_x.sin()
        cos = graph.call_method("cos", (x,))
        cos.meta["example_value"] = fake_x.cos()
        add = graph.call_function(operator.add, (sin, cos))
        add.meta["example_value"] = fake_x.sin() + fake_x.cos()
        graph.output((add,))
        fx_graph = GraphModule(torch.nn.Module(), graph)
        example_inputs = [torch.randn(4, 4)]

        # from_tracing_context requires an ambient TracingContext, simulating
        # a call from within a torch.compile backend.
        outer_context = (
            torch._guards.tracing(torch._guards.TracingContext(fake_mode))
            if dynamic_shapes == "from_tracing_context"
            else nullcontext()
        )
        standalone_fake_mode = (
            fake_mode if dynamic_shapes == "from_example_inputs" else None
        )

        # Run standalone_compile and capture the real cache key.
        real_cache_key_fn = autograd_cache.autograd_cache_key
        captured_key = None

        def capturing_cache_key(
            mod, ei, config, compiler_config_extra=None, act_input_paths=()
        ):
            nonlocal captured_key
            captured_key, _ = real_cache_key_fn(
                mod, ei, config, compiler_config_extra, act_input_paths
            )
            return captured_key, _

        with outer_context:
            with patch(
                "torch._functorch._aot_autograd.autograd_cache.autograd_cache_key",
                side_effect=capturing_cache_key,
            ):
                standalone_compile(
                    fx_graph,
                    example_inputs,
                    dynamic_shapes=dynamic_shapes,
                    options={},
                    aot=aot,
                    fake_mode=standalone_fake_mode,
                )

            self.assertIsNotNone(captured_key)

            sc_key, _ = standalone_compile_autograd_cache_key(
                fx_graph,
                example_inputs,
                dynamic_shapes=dynamic_shapes,
                aot=aot,
                fake_mode=standalone_fake_mode,
            )
            self.assertEqual(captured_key, sc_key)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
