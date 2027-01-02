# Owner(s): ["oncall: pt2"]

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import gc
import io
import itertools
import logging
import math
import operator
import pickle
import unittest
import warnings
import weakref
from collections.abc import Callable
from contextlib import ContextDecorator, ExitStack, nullcontext
from functools import partial, wraps
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from common_utils import (
    capture_codegen_source,
    decorate,
    decorateForModules,
    saved_tensors_hooks_to_gm,
    skip,
    xfail,
)

import torch
import torch._dynamo as torchdynamo
import torch.nn as nn
import torch.nn.functional as F
import torch.utils._pytree as pytree
from functorch import grad, jacrev, make_fx, vjp, vmap
from functorch.compile import (
    aot_function,
    aot_module,
    aot_module_simplified,
    compiled_function,
    compiled_module,
    default_decompositions,
    default_partition,
    get_aot_compilation_context,
    make_boxed_compiler,
    make_boxed_func,
    memory_efficient_fusion,
    min_cut_rematerialization_partition,
    nnc_jit,
    nop,
)
from functorch.experimental import control_flow
from torch._decomp import decomposition_table
from torch._dynamo.testing import normalize_gm
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd.utils import (
    disable_compiled_graph_wrapper,
    maybe_wrap_compiled_graph,
)
from torch._functorch.aot_autograd import (
    _aot_export_function,
    aot_export_joint_simple,
    aot_export_module,
    SerializableAOTDispatchCompiler,
)
from torch._functorch.partitioners import (
    _extract_fwd_bwd_modules,
    _extract_fwd_bwd_outputs,
    _extract_graph_with_inputs_outputs,
)
from torch._higher_order_ops.out_dtype import out_dtype
from torch._inductor.codecache import compiled_fx_graph_hash
from torch._inductor.custom_graph_pass import CustomPartitionerFn
from torch._inductor.output_code import CompiledFxGraph, MockFXGraphCacheOutput
from torch._inductor.utils import fresh_cache
from torch._logging._internal import trace_log
from torch._subclasses.fake_tensor import DynamicOutputShapeException, FakeTensorMode
from torch.amp.autocast_mode import (
    _get_autocast_dtypes,
    _get_autocast_nesting,
    _restore_autocast_state,
    _snapshot_autocast_state,
)
from torch.fx._lazy_graph_module import _LazyGraphModule, _use_lazy_graph_module
from torch.fx.experimental.proxy_tensor import (
    _FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT,
    _ModuleStackTracer,
    is_sym_node,
)
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode, ShapeEnv
from torch.nn.attention.flex_attention import flex_attention
from torch.nn.utils.rnn import PackedSequence
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_BF16, tf32_off
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    ops,
    skipCUDAIf,
    skipOps,
    skipXPUIf,
    tol,
    toleranceOverride,
)
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_modules import module_db, modules
from torch.testing._internal.common_utils import (
    add_skip_condition,
    compare_equal_outs_and_grads,
    expectedIfCppFakeTensor,
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_ARM64,
    IS_MACOS,
    IS_WINDOWS,
    IS_X86,
    outs_and_grads,
    parametrize,
    run_tests,
    skipIfCppFakeTensor,
    skipIfTorchDynamo,
    TEST_MKL,
    TestCase,
    xfail_inherited_tests,
    xfailIfTorchDynamo,
)
from torch.testing._internal.custom_tensor import ConstantExtraMetadataTensor
from torch.testing._internal.hop_db import hop_db
from torch.testing._internal.optests import (
    _test_aot_autograd_forwards_backwards_helper,
    aot_autograd_check,
)
from torch.testing._internal.subclasses import WrapperSubclass
from torch.testing._internal.two_tensor import TwoTensor, TwoTensorMode
from torch.utils._python_dispatch import (
    is_traceable_wrapper_subclass,
    TorchDispatchMode,
)


USE_TORCHVISION = False
try:
    import torchvision

    USE_TORCHVISION = True
except ImportError:
    warnings.warn(
        "Couldn't import torchvision. Some of our tests use it, try "
        "to install it with commands from pytorch.org, post-fixed with "
        "`--no-deps` to avoid overwriting the pytorch installation",
        UserWarning,
    )

USE_NETWORKX = False
try:
    import networkx  # noqa: F401

    USE_NETWORKX = True
except ImportError:
    warnings.warn("Some tests use networkx but it was not installed", UserWarning)

# NB: numpy is a testing dependency!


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


@torch.fx.wrap
def _pack_fp8_wrap(x):
    if not x.dtype.is_floating_point:
        return x

    if type(x) is not torch.Tensor:
        # Check only during compilation
        # Test calls hooks to get reference output
        ctx = torch._functorch._aot_autograd.graph_compile._get_saved_tensor_hook_context()
        if ctx["_fw_graph"] is None:
            raise AssertionError("Expected _fw_graph to not be None")
        if ctx["_bw_graph"] is None:
            raise AssertionError("Expected _bw_graph to not be None")
        if ctx["_node"] is None:
            raise AssertionError("Expected _node to not be None")

    return (x.dtype, x.to(torch.float8_e5m2))


@torch.fx.wrap
def _unpack_fp8_wrap(x):
    if isinstance(x, torch.Tensor):
        return x

    dtype, tensor = x
    if type(tensor) is not torch.Tensor:
        # Check only during compilation
        # Test calls hooks to get reference output
        ctx = torch._functorch._aot_autograd.graph_compile._get_saved_tensor_hook_context()
        if ctx["_fw_graph"] is None:
            raise AssertionError("Expected _fw_graph to not be None")
        if ctx["_bw_graph"] is None:
            raise AssertionError("Expected _bw_graph to not be None")
        if ctx["_node"] is None:
            raise AssertionError("Expected _node to not be None")
    return tensor.to(dtype)


def pack_fp8(x):
    return _pack_fp8_wrap(x)


def unpack_fp8(packed):
    return _unpack_fp8_wrap(packed)


def pack_fp8_with_scale(x):
    return _pack_fp8_with_scale_wrap(x)


def unpack_fp8_with_scale(packed):
    return _unpack_fp8_with_scale_wrap(packed)


class AOTTestCase(TestCase):
    def assertTensorMetadataEqual(self, actual, expected):
        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        self.assertEqual(actual.stride(), expected.stride())
        self.assertEqual(actual.storage_offset(), expected.storage_offset())

        if is_traceable_wrapper_subclass(expected):
            self.assertTrue(is_traceable_wrapper_subclass(actual))
            expected_attrs, _ = expected.__tensor_flatten__()
            actual_attrs, _ = actual.__tensor_flatten__()
            self.assertEqual(actual_attrs, expected_attrs)
            for attr in expected_attrs:
                expected_inner = getattr(expected, attr)
                actual_inner = getattr(actual, attr)
                if isinstance(expected_inner, torch.Tensor):
                    self.assertTensorMetadataEqual(actual_inner, expected_inner)


class TestCompiledGraphWrapper(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("internal_hook", [False, True])
    def test_disabled_hook_restores_after_an_exception(self, internal_hook) -> None:
        def compiled(x):
            return x

        hook = Mock(return_value=compiled)
        with (
            functorch_config.patch(
                compiled_graph_wrapper=None if internal_hook else hook
            ),
            patch(
                "torch._utils_internal.get_compiled_graph_wrapper", return_value=hook
            ) as getter,
        ):
            with self.assertRaisesRegex(RuntimeError, "scope failed"):
                with disable_compiled_graph_wrapper():
                    self.assertIs(
                        maybe_wrap_compiled_graph(compiled, "forward", graph_name="fw"),
                        compiled,
                    )
                    raise RuntimeError("scope failed")
            hook.assert_not_called()
            getter.assert_not_called()
            self.assertIs(
                maybe_wrap_compiled_graph(compiled, "forward", graph_name="fw"),
                compiled,
            )
            hook.assert_called_once()
            self.assertEqual(getter.call_count, int(internal_hook))

    def test_inductor_pattern_tracing_does_not_invoke_hook(self) -> None:
        roles = []

        def hook(compiled, graph_name, *, graph_role):
            @wraps(compiled)
            def replacement(*args):
                roles.append(graph_role)
                tensors = pytree.tree_leaves(args)
                self.assertFalse(
                    any(isinstance(x, torch._subclasses.FakeTensor) for x in tensors)
                )
                return compiled(*args)

            replacement._boxed_call = getattr(compiled, "_boxed_call", False)
            return replacement

        def attention(q, k, v):
            return (q @ k.transpose(-2, -1) / math.sqrt(8)).softmax(-1) @ v

        inputs = [torch.randn(2, 2, 4, 8, requires_grad=True) for _ in range(3)]
        expected = attention(*inputs)
        expected_grads = torch.autograd.grad(expected.sum(), inputs)
        self.addCleanup(torch._dynamo.reset)
        counters.clear()
        with fresh_cache(), functorch_config.patch(compiled_graph_wrapper=hook):
            for _ in range(2):
                torch._dynamo.reset()
                for inp in inputs:
                    inp.grad = None
                actual = torch.compile(attention, fullgraph=True)(*inputs)
                actual.sum().backward()
                self.assertEqual(actual, expected)
                self.assertEqual([inp.grad for inp in inputs], list(expected_grads))
        self.assertEqual(roles, ["forward", "backward"] * 2)
        self.assertGreater(counters["inductor"]["fuse_attention"], 0)

    def test_unset_hook_returns_the_original_callable(self) -> None:
        compiled = Mock()
        with functorch_config.patch(compiled_graph_wrapper=None):
            self.assertIs(
                maybe_wrap_compiled_graph(
                    compiled, "forward", graph_name="model__0_forward_0"
                ),
                compiled,
            )

    def test_hook_receives_graph_metadata_and_replaces_the_callable(self) -> None:
        def compiled(x):
            return x

        compiled._fx_graph_cache_key = "cache-key"
        compiled._fx_graph_cache_debug_lines = ["debug-line"]
        compiled.guards_expr = "x.size(0) == 3"

        @wraps(compiled)
        def replacement(x):
            return compiled(x)

        wrapper = Mock(return_value=replacement)

        with functorch_config.patch(compiled_graph_wrapper=wrapper):
            actual = maybe_wrap_compiled_graph(
                compiled, "backward", graph_name="model__0_backward_0"
            )

        self.assertIs(actual, replacement)
        wrapper.assert_called_once_with(
            compiled, "model__0_backward_0", graph_role="backward"
        )

    @parametrize(
        "case,expected_reason",
        [
            ("not_callable", "replacement is not callable"),
            ("missing_chain", "does not reach the original"),
            ("cyclic_chain", "cyclic __wrapped__ chain"),
        ],
    )
    def test_invalid_replacement_returns_original(
        self, case: str, expected_reason: str
    ) -> None:
        def compiled(x):
            return x

        if case == "not_callable":
            replacement = None
        elif case == "missing_chain":

            def replacement(x):
                return x

        else:

            def replacement(x):
                return x

            replacement.__wrapped__ = replacement

        wrapper = Mock(return_value=replacement)
        with (
            functorch_config.patch(compiled_graph_wrapper=wrapper),
            self.assertLogs(
                "torch._functorch._aot_autograd.utils", level="WARNING"
            ) as logs,
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "backward", graph_name="model__0_backward_0"
            )

        self.assertIs(actual, compiled)
        self.assertIn("model__0_backward_0", logs.output[0])
        self.assertIn("backward", logs.output[0])
        self.assertIn(expected_reason, logs.output[0])

    def test_unreadable_replacement_metadata_propagates(self) -> None:
        def compiled(x):
            return x

        class BrokenWrapper:
            def __call__(self, x):
                return x

            @property
            def __wrapped__(self):
                raise RuntimeError("broken metadata")

        with (
            functorch_config.patch(
                compiled_graph_wrapper=Mock(return_value=BrokenWrapper())
            ),
            self.assertRaisesRegex(RuntimeError, "broken metadata"),
        ):
            maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

    @parametrize("compiled_boxed,replacement_boxed", [(True, False), (False, True)])
    def test_changed_boxed_call_returns_original(
        self, compiled_boxed: bool, replacement_boxed: bool
    ) -> None:
        def compiled(args):
            return args

        def replacement(args):
            return args

        compiled._boxed_call = compiled_boxed
        replacement._boxed_call = replacement_boxed
        replacement.__wrapped__ = compiled

        with (
            functorch_config.patch(
                compiled_graph_wrapper=Mock(return_value=replacement)
            ),
            self.assertLogs(
                "torch._functorch._aot_autograd.utils", level="WARNING"
            ) as logs,
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

        self.assertIs(actual, compiled)
        self.assertIn("replacement changed _boxed_call", logs.output[0])

    def test_missing_cache_metadata_returns_original(self) -> None:
        metadata_name = "_fx_graph_cache_key"

        def compiled(x):
            return x

        def replacement(x):
            return x

        setattr(compiled, metadata_name, "original")
        replacement.__wrapped__ = compiled

        with (
            functorch_config.patch(
                compiled_graph_wrapper=Mock(return_value=replacement)
            ),
            self.assertLogs(
                "torch._functorch._aot_autograd.utils", level="WARNING"
            ) as logs,
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "inference", graph_name="model__0_inference_0"
            )

        self.assertIs(actual, compiled)
        self.assertIn(
            f"did not preserve instance attribute {metadata_name}", logs.output[0]
        )

    def test_arbitrary_instance_attributes_are_shallowly_preserved(self) -> None:
        def compiled(x):
            return x

        tensor_metadata = torch.randn(2)
        mutable_metadata = {"tensor": tensor_metadata}
        compiled.tensor_metadata = tensor_metadata
        compiled.mutable_metadata = mutable_metadata

        @wraps(compiled)
        def replacement(x):
            return compiled(x)

        replacement.instrumentation = object()
        with functorch_config.patch(
            compiled_graph_wrapper=Mock(return_value=replacement)
        ):
            actual = maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

        self.assertIs(actual, replacement)
        self.assertIs(actual.tensor_metadata, tensor_metadata)
        self.assertIs(actual.mutable_metadata, mutable_metadata)
        self.assertIs(actual.instrumentation, replacement.instrumentation)

    def test_callback_exception_propagates(self) -> None:
        def compiled(x):
            return x

        def wrapper(compiled, graph_name, *, graph_role):
            raise RuntimeError("consumer failed")

        with (
            functorch_config.patch(compiled_graph_wrapper=wrapper),
            self.assertRaisesRegex(RuntimeError, "consumer failed"),
        ):
            maybe_wrap_compiled_graph(
                compiled, "forward", graph_name="model__0_forward_0"
            )

    @parametrize("eager_backward", [False, True])
    def test_replacement_executes_without_repeated_wrapping(
        self, eager_backward: bool
    ) -> None:
        wrap_counts: dict[str, int] = {}
        invocation_counts: dict[str, int] = {}

        def wrapper(compiled, graph_name, *, graph_role):
            wrap_counts[graph_role] = wrap_counts.get(graph_role, 0) + 1

            @wraps(compiled)
            def replacement(*args):
                invocation_counts[graph_role] = invocation_counts.get(graph_role, 0) + 1
                return compiled(*args)

            return replacement

        def fn(x):
            return ((x.sin() * x).sum(),)

        x = torch.randn(4, requires_grad=True)
        expected_out = fn(x.detach())[0]
        expected_grad = x.detach().sin() + x.detach() * x.detach().cos()
        with functorch_config.patch(
            compiled_graph_wrapper=wrapper,
            force_non_lazy_backward_lowering=eager_backward,
        ):
            graph = make_fx(fn)(x)
            compiled = aot_module_simplified(
                graph, (x,), fw_compiler=nop, bw_compiler=nop
            )
            out = compiled(x)[0]
            self.assertEqual(wrap_counts.get("backward", 0), int(eager_backward))
            out.backward()
            self.assertEqual(out, expected_out)
            self.assertEqual(x.grad, expected_grad)

            x.grad = None
            out = compiled(x)[0]
            out.backward()
            self.assertEqual(out, expected_out)
            self.assertEqual(x.grad, expected_grad)

        self.assertEqual(wrap_counts, {"forward": 1, "backward": 1})
        self.assertEqual(invocation_counts, {"forward": 2, "backward": 2})

    def test_inductor_artifact_metadata_and_execution(self) -> None:
        wrapped: dict[str, Callable[..., Any]] = {}
        cache_keys: dict[str, Any] = {}
        invocation_counts: dict[str, int] = {}

        def wrapper(compiled, graph_name, *, graph_role):
            artifact = compiled
            visited: set[int] = set()
            while not isinstance(artifact, CompiledFxGraph):
                self.assertNotIn(id(artifact), visited)
                visited.add(id(artifact))
                self.assertTrue(hasattr(artifact, "__wrapped__"))
                artifact = artifact.__wrapped__
            if graph_role == "forward":
                self.assertIs(compiled, artifact)

            cache_key = compiled._fx_graph_cache_key
            self.assertIsNotNone(cache_key)

            @wraps(compiled)
            def replacement(*args, **kwargs):
                invocation_counts[graph_role] = invocation_counts.get(graph_role, 0) + 1
                return compiled(*args, **kwargs)

            wrapped[graph_role] = replacement
            cache_keys[graph_role] = cache_key
            return replacement

        def fn(x):
            return (x * x).sum()

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        x = torch.randn(4, requires_grad=True)
        expected_out = fn(x.detach())
        expected_grad = 2 * x.detach()
        with (
            fresh_cache(),
            functorch_config.patch(compiled_graph_wrapper=wrapper),
            self.assertNoLogs("torch._functorch._aot_autograd.utils", level="WARNING"),
        ):
            out = torch.compile(fn, backend="inductor", fullgraph=True)(x)
            out.backward()

        self.assertEqual(out, expected_out)
        self.assertEqual(x.grad, expected_grad)
        self.assertEqual(invocation_counts, {"forward": 1, "backward": 1})
        self.assertEqual(set(wrapped), {"forward", "backward"})
        for graph_role, replacement in wrapped.items():
            self.assertIs(replacement._fx_graph_cache_key, cache_keys[graph_role])

    def test_dynamic_eager_backward_hook_exception_propagates_from_forward(
        self,
    ) -> None:
        saw_saved_symint = False

        def backward_compiler(graph, example_inputs):
            nonlocal saw_saved_symint
            saw_saved_symint = any(
                isinstance(value, torch.SymInt) for value in example_inputs
            )
            return graph.forward

        def wrapper(compiled, graph_name, *, graph_role):
            if graph_role == "backward":
                raise RuntimeError("backward wrapper failed")
            return compiled

        compiled = aot_function(
            lambda x: x.sum(dim=1),
            fw_compiler=nop,
            bw_compiler=make_boxed_compiler(backward_compiler),
            dynamic=True,
        )
        x = torch.randn(3, 4, requires_grad=True)
        with (
            functorch_config.patch(
                compiled_graph_wrapper=wrapper,
                force_non_lazy_backward_lowering=False,
            ),
            self.assertRaisesRegex(RuntimeError, "backward wrapper failed"),
        ):
            compiled(x)

        self.assertTrue(saw_saved_symint)
        self.assertIsNone(x.grad)

    def test_dynamic_eager_backward_failure_falls_back_to_lazy_once(self) -> None:
        lowering_attempts = 0
        backward_wraps = 0

        def backward_compiler(graph, example_inputs):
            nonlocal lowering_attempts
            lowering_attempts += 1
            if lowering_attempts == 1:
                raise RuntimeError("eager lowering failed")
            return graph.forward

        def wrapper(compiled, graph_name, *, graph_role):
            nonlocal backward_wraps
            if graph_role == "backward":
                backward_wraps += 1
            return compiled

        compiled = aot_function(
            lambda x: x.sum(dim=1),
            fw_compiler=nop,
            bw_compiler=make_boxed_compiler(backward_compiler),
            dynamic=True,
        )
        with functorch_config.patch(
            compiled_graph_wrapper=wrapper,
            force_non_lazy_backward_lowering=False,
        ):
            first = torch.randn(3, 4, requires_grad=True)
            with self.assertLogs(
                "torch._functorch._aot_autograd.graph_compile", level="WARNING"
            ):
                first_out = compiled(first)
            self.assertEqual(lowering_attempts, 1)
            self.assertEqual(backward_wraps, 0)

            first_out.sum().backward()
            self.assertEqual(first_out, first.sum(dim=1))
            self.assertEqual(first.grad, torch.ones_like(first))
            self.assertEqual(lowering_attempts, 2)
            self.assertEqual(backward_wraps, 1)

            second = torch.randn(3, 4, requires_grad=True)
            second_out = compiled(second)
            second_out.sum().backward()
            self.assertEqual(second_out, second.sum(dim=1))
            self.assertEqual(second.grad, torch.ones_like(second))

        self.assertEqual(lowering_attempts, 2)
        self.assertEqual(backward_wraps, 1)

    @parametrize("mode", ["inference", "eager_backward", "lazy_backward"])
    def test_nested_compilation_preserves_graph_names(self, mode) -> None:
        from torch._functorch._aot_autograd.logging_utils import get_aot_graph_name

        expected_names = []
        observed_names = []

        def compiler(graph, args):
            expected_names.append(get_aot_graph_name())
            inner = aot_function(lambda x: x.cos(), fw_compiler=nop)
            inner(torch.ones(2))
            return graph.forward

        def wrapper(compiled, graph_name, *, graph_role):
            observed_names.append(graph_name)
            return compiled

        x = torch.randn(4, requires_grad=mode != "inference")
        with functorch_config.patch(
            compiled_graph_wrapper=wrapper,
            force_non_lazy_backward_lowering=mode == "eager_backward",
        ):
            graph = make_fx(lambda x: (x.sin().sum(),))(x)
            compiled = aot_module_simplified(
                graph,
                (x,),
                fw_compiler=make_boxed_compiler(compiler),
                bw_compiler=make_boxed_compiler(compiler),
            )
            out = compiled(x)[0]
            self.assertEqual(len(expected_names), 2 if mode == "eager_backward" else 1)
            self.assertEqual(out, x.sin().sum())
            if mode != "inference":
                out.backward()
                self.assertEqual(x.grad, x.detach().cos())

        self.assertEqual(len(expected_names), 1 if mode == "inference" else 2)
        for name in expected_names:
            self.assertIn(name, observed_names)

    def test_hook_is_excluded_from_aot_config_serialization(self) -> None:
        def wrapper(compiled, graph_name, *, graph_role):
            return compiled

        with functorch_config.patch(compiled_graph_wrapper=wrapper):
            serialized = pickle.loads(functorch_config.save_config())

        self.assertNotIn("compiled_graph_wrapper", serialized)


class TestCompiledGraphWrapperDeviceType(AOTTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "forward_hook_enabled,backward_hook_enabled",
        [(True, True), (True, False), (False, True)],
    )
    def test_lazy_backward_uses_current_hook(
        self, device, forward_hook_enabled, backward_hook_enabled
    ):
        wraps_seen = []
        calls_seen = []

        def hook(label, compiled, graph_name, *, graph_role):
            wraps_seen.append((label, graph_role))

            @wraps(compiled)
            def replacement(*args):
                calls_seen.append((label, graph_role))
                return compiled(*args)

            replacement._boxed_call = getattr(compiled, "_boxed_call", False)
            return replacement

        forward_hook = partial(hook, "forward") if forward_hook_enabled else None
        backward_hook = partial(hook, "backward") if backward_hook_enabled else None
        x = torch.randn(4, device=device, requires_grad=True)
        expected_out = (x.detach().sin() * x.detach()).sum()
        expected_grad = x.detach().sin() + x.detach() * x.detach().cos()
        with functorch_config.patch(
            compiled_graph_wrapper=forward_hook,
            force_non_lazy_backward_lowering=False,
        ):
            graph = make_fx(lambda x: ((x.sin() * x).sum(),))(x)
            compiled = aot_module_simplified(
                graph, (x,), fw_compiler=nop, bw_compiler=nop
            )
            out = compiled(x)[0]

        expected_wraps = [("forward", "forward")] if forward_hook_enabled else []
        self.assertEqual(wraps_seen, expected_wraps)
        self.assertEqual(calls_seen, expected_wraps)
        with functorch_config.patch(compiled_graph_wrapper=backward_hook):
            out.backward()
            self.assertEqual(out, expected_out)
            self.assertEqual(x.grad, expected_grad)
            if backward_hook_enabled:
                expected_wraps.append(("backward", "backward"))
            self.assertEqual(wraps_seen, expected_wraps)
            self.assertEqual(calls_seen, expected_wraps)

            x.grad = None
            second_out = compiled(x)[0]
            second_out.backward()
            self.assertEqual(second_out, expected_out)
            self.assertEqual(x.grad, expected_grad)

        self.assertEqual(wraps_seen, expected_wraps)
        self.assertEqual(calls_seen, expected_wraps * 2)

    def test_class_level_boxed_wrapper_executes(self, device):
        calls_seen = []
        originals = []

        class BoxedCallable:
            _boxed_call = True

            def __init__(self, graph, example_inputs):
                self.graph = graph

            def __call__(self, args):
                return self.graph(*args)

        def hook(compiled, graph_name, *, graph_role):
            self.assertIsInstance(compiled, BoxedCallable)
            self.assertNotIn("_boxed_call", compiled.__dict__)
            originals.append(compiled)

            @wraps(compiled)
            def replacement(args):
                self.assertIsInstance(args, list)
                calls_seen.append(graph_role)
                return compiled(args)

            replacement._boxed_call = compiled._boxed_call
            self.assertIs(replacement.graph, compiled.graph)
            return replacement

        x = torch.randn(4, device=device, requires_grad=True)
        with (
            functorch_config.patch(
                compiled_graph_wrapper=hook,
                force_non_lazy_backward_lowering=False,
            ),
            self.assertNoLogs("torch._functorch._aot_autograd.utils", level="WARNING"),
        ):
            graph = make_fx(lambda x: ((x * x).sum(),))(x)
            compiled = aot_module_simplified(
                graph, (x,), fw_compiler=BoxedCallable, bw_compiler=BoxedCallable
            )
            out = compiled(x)[0]
            out.backward()

        self.assertEqual(out, (x.detach() * x.detach()).sum())
        self.assertEqual(x.grad, 2 * x.detach())
        self.assertEqual(calls_seen, ["forward", "backward"])
        self.assertEqual(len(originals), 2)


_pack_body_calls: list[int] = []


@torch.fx.wrap
def _alloc_unbacked_symint(t):
    _pack_body_calls.append(1)
    torch.all(torch.isfinite(t)).item()
    return t


_packed_shapes: list[tuple[int, ...]] = []


@torch.fx.wrap
def _record_packed_shape(t):
    _packed_shapes.append(tuple(t.shape))
    return t


# `type(c) is`, not isinstance: immutable_list / immutable_dict subclass
# list / dict, so isinstance cannot tell them apart.
@torch.fx.wrap
def _unwrap_exact_list(c):
    if type(c) is not list:
        raise AssertionError(f"expected a plain list, got {type(c).__name__}")
    return c[0]


@torch.fx.wrap
def _unwrap_exact_dict(c):
    if type(c) is not dict:
        raise AssertionError(f"expected a plain dict, got {type(c).__name__}")
    return c["t"]


class TestPythonKey(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_make_fx(self):
        def f(x):
            return torch.sin(x)

        inp = torch.randn(3)
        fx_f = make_fx(f)(inp)

        new_inp = torch.randn(3)
        self.assertEqual(fx_f(new_inp), f(new_inp))

    def test_make_fx_grad(self):
        def f(x):
            return torch.sin(x).sum()

        inp = torch.randn(3)
        f = grad(f)
        fx_f = make_fx(f)(inp)

        new_inp = torch.randn(3)
        self.assertEqual(fx_f(new_inp), f(new_inp))

    def test_scalar_device(self):
        def f(a, b):
            return a + b

        inps = [torch.randn(3, device="cpu"), torch.tensor(5)]
        fx_f = make_fx(f)(*inps)
        self.assertEqual(fx_f(*inps), f(*inps))

    def test_make_fx_vmap(self):
        def f(x):
            return torch.sin(x)

        inp = torch.randn(5, 3)
        f = vmap(f)
        fx_f = make_fx(f)(inp)
        new_inp = torch.randn(5, 3)
        self.assertEqual(fx_f(new_inp), f(new_inp))

    def test_make_fx_jacrev(self):
        def f(x):
            return x.sin().sum()

        inp = torch.randn(3)
        f = jacrev(jacrev(f))
        fx_f = make_fx(f)(inp)
        new_inp = torch.randn(3)
        self.assertEqual(fx_f(new_inp), f(new_inp))

    def test_make_fx_vjp(self):
        def f(x):
            return torch.sin(x).sum()

        primals = torch.randn(3)
        _, vjp_fn = vjp(f, primals)
        cotangent = torch.randn(())
        fx_f = make_fx(vjp_fn)(cotangent, True, True)
        new_cotangent = torch.randn(())
        self.assertEqual(fx_f(new_cotangent, True, True), vjp_fn(new_cotangent))

    def test_make_fx_functionalize(self):
        from functorch.experimental import functionalize

        def fn(a):
            a = a * 2
            a.relu_()
            return a

        a = torch.randn(3, device="cpu")
        symbolic_gm = torch.fx.symbolic_trace(fn)
        includes_method_relu_ = any(
            str(n.target) == "relu_" for n in symbolic_gm.graph.nodes
        )
        self.assertTrue(includes_method_relu_)
        # Also verifies fix for https://github.com/pytorch/pytorch/issues/84570
        gm = make_fx(functionalize(symbolic_gm))(a)
        includes_aten_relu = any(
            n.target == torch.ops.aten.relu.default for n in gm.graph.nodes
        )
        self.assertTrue(includes_aten_relu)

    @unittest.skip("error: maximum recursion reached")
    def test_make_fx_no_decompose(self):
        # FIXME
        return self.skipTest("error: maximum recursion reached")

        def f(x):
            return torch.tanh(x).sum()

        fx_f = make_fx(grad(f))(torch.randn(5))
        ops = {i.target for i in fx_f.graph.nodes}

        self.assertEqual(torch.ops.aten.tanh_backward in ops, True)

        fx_f = make_fx(grad(f), decomposition_table)(torch.randn(5))
        ops = {i.target for i in fx_f.graph.nodes}
        self.assertEqual(torch.ops.aten.tanh_backward in ops, False)

    def test_nnc_jit(self):
        def f(x):
            return torch.sin(x)

        jit_f = nnc_jit(f)

        inp = torch.randn(3)
        self.assertEqual(jit_f(inp), f(inp))

    def test_nnc_scalar(self):
        def f(x):
            return torch.sin(x)

        jit_f = nnc_jit(f)

        inp = torch.randn(())
        self.assertEqual(jit_f(inp), f(inp))

    def test_nnc_pytrees(self):
        def f(x):
            return [torch.sin(x[0])]

        jit_f = nnc_jit(f)

        inp = [torch.randn(3)]
        self.assertEqual(jit_f(inp), f(inp))

    def test_external_calls(self):
        def f(a, b):
            return torch.mv(a, b)

        jit_f = nnc_jit(f)
        inp = [torch.randn(3, 3), torch.randn(3)]
        self.assertEqual(jit_f(*inp), f(*inp))

    def test_nnc_passthrough(self):
        def f(x, y):
            return x + y, y

        inp = (torch.randn(3), torch.randn(3))
        jit_f = nnc_jit(f)
        self.assertEqual(jit_f(*inp), f(*inp))

        def f(x):
            x["a"] = x["a"] * 2
            return x

        inp = ({"a": torch.randn(3), "b": torch.randn(3)},)
        jit_f = nnc_jit(f)
        self.assertEqual(jit_f(*inp), f(*inp))

    @unittest.skipIf(not USE_TORCHVISION, "test requires torchvision")
    def test_resnet18_backward_trace(self):
        mod = torchvision.models.resnet18()

        def f(x):
            out = mod(x)
            out.sum().backward()
            return [a.grad for a in mod.parameters()]

        inp = torch.randn(3, 3, 250, 250, requires_grad=True)
        grads = f(inp)

        mod.zero_grad()
        mod(inp).sum().backward()
        grads2 = [a.grad for a in mod.parameters()]
        self.assertEqual(grads, grads2)


def get_base(t):
    return t._base if t._is_view() else t


def is_in_base(t, maybe_tensors):
    t_base = get_base(t)
    for maybe_tensor in maybe_tensors:
        if isinstance(maybe_tensor, torch.Tensor):
            if t_base is get_base(maybe_tensor):
                return True
    return False


def skipIfDynamoInput(reason):
    """
    Skip TestAOTAutograd if running with dynamo input
    """

    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if isinstance(self, TestAOTAutogradWithDynamo):
                self.skipTest(
                    f"Skipping {self._testMethodName} in TestAOTAutogradWithDynamo because {reason}"
                )
            else:
                func(self, *args, **kwargs)

        add_skip_condition(
            wrapper,
            lambda cls: issubclass(cls, TestAOTAutogradWithDynamo),
            f"Skipping in TestAOTAutogradWithDynamo because {reason}",
        )
        return wrapper

    return decorator


class _TestAOTAutogradBase(AOTTestCase):
    def run_autograd(
        self,
        f: Callable,
        fw_graph_cell: list[Callable | None],
        decompositions: dict | None,
        keep_input_mutations: bool,
        dynamic: bool,
    ):
        """
        Runs aot_autograd with the specified settings on f.
        """
        if isinstance(f, nn.Module):
            compiled_f = aot_module(
                f,
                fw_compiler=make_boxed_compiler(
                    partial(extract_graph, graph_cell=fw_graph_cell)
                ),
                bw_compiler=nop,
                decompositions=decompositions,
                keep_inference_input_mutations=keep_input_mutations,
                dynamic=dynamic,
            )
        else:
            compiled_f = aot_function(
                f,
                fw_compiler=make_boxed_compiler(
                    partial(extract_graph, graph_cell=fw_graph_cell)
                ),
                bw_compiler=nop,
                decompositions=decompositions,
                keep_inference_input_mutations=keep_input_mutations,
                dynamic=dynamic,
            )
        return compiled_f

    # test_mutation will:
    # - Ensure that inputs are non-leaves, so our graphs can mutate them
    # - try to mutate outputs of the graph (to ensure that autograd meta is set properly on outputs)
    @patch("functorch.compile.config.debug_assert", True)
    def verify_aot_autograd(
        self,
        f,
        inp_: Callable | list[Any],
        *,
        test_mutation: bool = False,
        check_output: Callable[[Any, list[Any]], None] | None = None,
        keep_inp_mutations: bool = False,
        decompositions: dict | None = None,
        dynamic: bool = False,
        # Only active when inp_ is Callable.
        # TODO: probably consolidate all tests to make inp a Callable.
        make_inputs_subclasses: bool = False,
    ):
        def make_inputs(inp_):
            # Some tests pass in a callable for inp, to generate the inputs
            # (useful if we want to generate complicated aliasing inputs)
            if isinstance(inp_, Callable):
                inp_callable = inp_
                # The callable should return a tuple of f_inputs, f_graph_inputs
                # (The idea is that we might want to compile a function with the graph inputs,
                # but test autograd backprop all the way through the actual inputs)
                with TwoTensorMode() if make_inputs_subclasses else nullcontext():
                    inp, graph_inps = inp_callable()
            else:
                inp = []
                # Our input clones need to mimic when inputs are duplicates of one another
                dupes_map = {}
                for i, x in enumerate(inp_):
                    if x in dupes_map:
                        x_dupe_idx = dupes_map[x]
                        inp.append(inp[x_dupe_idx])
                    else:
                        dupes_map[x] = i
                        if not isinstance(x, torch.Tensor):
                            x_copy = x
                        else:
                            x_copy = x.detach().clone().requires_grad_(x.requires_grad)
                            if x.requires_grad and not x.is_leaf:
                                x_copy = x_copy.clone()

                        inp.append(x_copy)

                if test_mutation:
                    # For graphs where we mutate inputs, need our test to make sure inputs aren't leaves
                    graph_inps = [x.add(1) for x in inp]
                else:
                    graph_inps = inp

            return inp, graph_inps

        def check_results(
            ref_results,
            test_results,
            ref_graph_inps,
            test_graph_inps,
            ref_inp,
            test_inp,
        ):
            ref_out, ref_grad = ref_results
            test_out, test_grad = test_results
            self.assertEqual(ref_grad, test_grad)
            if isinstance(ref_out, torch.Tensor):
                self.assertTrue(isinstance(test_out, torch.Tensor))
                ref_out, test_out = [ref_out], [test_out]
            for ref_o, test_o in zip(ref_out, test_out):
                if isinstance(ref_o, torch.Tensor):
                    self.assertEqual(ref_o.requires_grad, test_o.requires_grad)
                    self.assertEqual(ref_o.is_leaf, test_o.is_leaf)
                    ref_is_view_of_non_interm = is_in_base(
                        ref_o, ref_graph_inps
                    ) or is_in_base(ref_o, ref_out)
                    test_is_view_of_non_interm = is_in_base(
                        test_o, test_graph_inps
                    ) or is_in_base(test_o, test_out)
                    self.assertEqual(
                        ref_is_view_of_non_interm, test_is_view_of_non_interm
                    )
                    self.assertEqual(ref_o, test_o)
                    if test_mutation:
                        # This tests that autograd meta is set properly on the output we can
                        # mutate it.
                        ref_o.add_(2)
                        test_o.add_(2)
                        self.assertEqual(ref_o, test_o)
                        # Reverse the modification
                        ref_o.sub_(2)
                        test_o.sub_(2)
                        self.assertEqual(ref_o, test_o)
            for ref_i, test_i in zip(ref_inp, test_inp):
                if isinstance(ref_i, torch.Tensor):
                    self.assertEqual(ref_i.requires_grad, test_i.requires_grad)
                self.assertEqual(ref_i, test_i)

            # outs_and_grads retains the graph and clears the input gradients.
            # Run extra checks here for both the initial call and cache hits.
            if check_output is not None:
                check_output(test_results[0], test_inp)

        for keep_input_mutations in [True] if keep_inp_mutations else [True, False]:
            inp, graph_inps = make_inputs(inp_)
            test_inp, test_graph_inps = make_inputs(inp_)
            fw_graph_cell = [None]
            compiled_f = self.run_autograd(
                f, fw_graph_cell, decompositions, keep_input_mutations, dynamic
            )
            ref_results = outs_and_grads(f, graph_inps, inp)
            test_results = outs_and_grads(compiled_f, test_graph_inps, test_inp)

            check_results(
                ref_results, test_results, graph_inps, test_graph_inps, inp, test_inp
            )
            if isinstance(self, _AOTAutogradCacheMixin):
                # When testing with cache, run compiled_f a second time
                cached_inp, cached_graph_inps = make_inputs(inp_)
                cached_results = outs_and_grads(
                    compiled_f, cached_graph_inps, cached_inp
                )
                check_results(
                    ref_results,
                    cached_results,
                    graph_inps,
                    cached_graph_inps,
                    inp,
                    cached_inp,
                )

        return fw_graph_cell[0]


class TestAOTAutograd(_TestAOTAutogradBase):
    hw_classification = HardwareClassification.GENERIC

    def test_non_tensor_and_none_inputs(self):
        # int, None, Tensor
        def f(a, b, c):
            return a * c

        inp = [2, None, torch.ones(3, 3, dtype=torch.float32, requires_grad=True)]
        self.verify_aot_autograd(f, inp)
        inp = [2, None, torch.ones(3, 3, dtype=torch.float32, requires_grad=False)]
        self.verify_aot_autograd(f, inp)

    def test_single_output(self):
        def f(a, b):
            return a + b

        inp = [torch.randn(3, 3, requires_grad=True), torch.randn(3, 3)]
        self.verify_aot_autograd(f, inp)
        inp = [torch.randn(3, 3, requires_grad=False), torch.randn(3, 3)]
        self.verify_aot_autograd(f, inp)

    def test_multi_output(self):
        def f(a, b):
            return a + b, a - b

        inp = [torch.randn(3, 3, requires_grad=True), torch.randn(3, 3)]
        self.verify_aot_autograd(f, inp)
        inp = [torch.randn(3, 3, requires_grad=False), torch.randn(3, 3)]
        self.verify_aot_autograd(f, inp)

    def test_multi_output_list(self):
        def f(a, b):
            return [a + b, a - b]

        inp = [torch.randn(3, 3, requires_grad=True), torch.randn(3, 3)]
        self.verify_aot_autograd(f, inp)
        inp = [torch.randn(3, 3, requires_grad=False), torch.randn(3, 3)]
        self.verify_aot_autograd(f, inp)

    # Test for bug occurring at the intersection of fake tensors & functionalization.
    def test_squeeze_mutation(self):
        def f(a):
            b = a.clone().squeeze(-1)
            b.add_(1.0)
            return a + b

        inp = [torch.randn(3, 1, requires_grad=True)]
        self.verify_aot_autograd(f, inp, dynamic=True)
        inp = [torch.randn(3, 1, requires_grad=False)]
        self.verify_aot_autograd(f, inp, dynamic=True)

    def test_to_dense_strided_tensor(self):
        def f(a):
            return (
                a.to_dense(),
                a.to_dense(masked_grad=True),
                a.to_dense(dtype=torch.float32),
                a.to_dense(dtype=torch.float64),
            )

        inp = [torch.randn(3, 4)]
        self.verify_aot_autograd(f, inp, dynamic=True)

    def test_complex_linear(self):
        # https://github.com/pytorch/pytorch/issues/93424
        inp = [torch.randn(1, 10, 10, dtype=torch.complex64)]

        class F(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(10, 10, dtype=torch.complex64)

            def forward(self, x):
                return self.linear(x).sum().abs()

        self.verify_aot_autograd(F(), inp)

    def test_embedding_bag_view_dynamic(self):
        # Backwards pass tries to wrap a sparse tensor in a FunctionalTensorWrapper;
        # test that this works even though the sparse tensor has no storage.

        class F(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.EmbeddingBag(100, 8, sparse=True)

            def forward(self, x, y):
                return self.emb(x, y).view(-1)

        x = torch.arange(3)
        y = torch.arange(3)
        self.verify_aot_autograd(F(), [x, y], dynamic=False)
        self.verify_aot_autograd(F(), [x, y], dynamic=True)

    def test_input_mutation_simple(self):
        def f(a):
            a.mul_(2)
            return a * 3

        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        # Things to note:
        # - the extra clone is because we need to pass the pre-mutated input to grad(),
        #   but autograd operates above functionalization so we need to manually clone.
        #   Hopefully backends can optimize this easily.
        # - The extra return arg is because the compiled forward returns (mutated inputs + outputs)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    mul = torch.ops.aten.mul.Tensor(clone, 2);  clone = None
    mul_1 = torch.ops.aten.mul.Tensor(mul, 3)
    return (mul, mul_1)""",
        )

    def test_input_mutation_set__input_mutation(self):
        def f(a):
            b = torch.arange(9, dtype=a.dtype).reshape(3, 3)
            with torch.no_grad():
                a.set_(b)
            return a * b

        inp = [torch.ones(3, 3, requires_grad=True)]
        self.verify_aot_autograd(f, inp, test_mutation=True, keep_inp_mutations=True)
        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True, keep_inp_mutations=True)

    def test_set__steals_view_chain(self):
        def f(a, b):
            a_ = a.mul(2)
            b_ = b.mul(2)
            b_slice = b_[1].view(3, 3)
            # a_clone should inherit the view chain from b_slice
            a_.set_(b_slice)
            # Also mutates b_,
            a_.view(-1).mul_(2)
            return a_ * b_slice

        inp = [
            torch.ones(3, 3, requires_grad=False),
            torch.zeros(3, 9, requires_grad=False),
        ]
        self.verify_aot_autograd(f, inp, keep_inp_mutations=True)

    @skipIfDynamoInput(
        "Test doesn't make sense with dynamo, which changes order of mutations"
    )
    def test_set__and_data_mutation_good(self):
        def f(a, b):
            # The data mutation happens *after* the set_(). This is ok (see the graph below)
            with torch.no_grad():
                a.set_(b)
                b.mul_(2)
            return a + b

        inp = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=True),
        ]
        fw_graph = self.verify_aot_autograd(
            f, inp, test_mutation=True, keep_inp_mutations=True
        )
        inp = [
            torch.ones(3, 3, requires_grad=False),
            torch.zeros(3, 3, requires_grad=False),
        ]
        self.verify_aot_autograd(f, inp, test_mutation=True, keep_inp_mutations=True)
        # Important things to note:
        # - "return a.set_(b)" desugars into "return b"
        # - Both a and b are recorded as experiencing mutations,
        #   which is why we see "b_updated" (output of the mul) twice in the graph outputs.
        #   a is recorded as both a data mutation and a metadata mutation (due to set_ swapping its storage).
        # - the runtime epilogue for a is "a.set_(mul)"
        # - the runtime epilogue for b is "b.copy_(mul)"
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2):
    mul = torch.ops.aten.mul.Tensor(primals_2, 2)
    add = torch.ops.aten.add.Tensor(mul, mul)
    set_ = torch.ops.aten.set_.source_Tensor(primals_1, mul);  primals_1 = set_ = None
    copy_ = torch.ops.aten.copy_.default(primals_2, mul);  primals_2 = mul = copy_ = None
    return (add,)""",
        )

    # This is a (hopefully) extremely rare case that is difficult to handle,
    # so we ban it.
    # https://github.com/pytorch/pytorch/issues/126236
    # https://github.com/pytorch/pytorch/pull/126113
    @xfailIfTorchDynamo
    def test_set__and_data_mutation_bad(self):
        def f(a):
            a_view = a.view(-1)
            tmp = torch.ones(3, 3, requires_grad=True)
            # Now, any mutations on either tmp
            # will be tracked as graph input mutations.
            with torch.no_grad():
                a.set_(tmp)
                # BAD: a_view is now detached from every graph input,
                # so we won't recognize that this caused an input mutation!
                a_view.mul_(2)
            return a + tmp

        inp = [torch.ones(3, 3, requires_grad=True)]
        with self.assertRaisesRegex(
            RuntimeError, "cannot mutate tensors with frozen storage"
        ):
            self.verify_aot_autograd(
                f, inp, test_mutation=True, keep_inp_mutations=True
            )

    @skipIfDynamoInput(
        "Test doesn't make sense with dynamo, which changes order of mutations"
    )
    def test_set__not_allowed(self):
        def f(a, b):
            with torch.no_grad():
                a.set_(b)
            # Mutating a will change a's grad_fn, which requires us to replay the mutation outside of the graph.
            # We currently ban this today, when the input also received a set_() input mutation.
            a.mul_(2)
            return a + b

        inp = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=True),
        ]
        with self.assertRaisesRegex(
            AssertionError, "but the input has other mutations that we cannot"
        ):
            self.verify_aot_autograd(
                f, inp, test_mutation=True, keep_inp_mutations=True
            )

    def test_input_mutation_set__nop(self):
        def f(a):
            b = torch.arange(9, dtype=a.dtype)
            a_old = torch.ops.aten.alias.default(a)
            with torch.no_grad():
                a.set_(b)
                a.set_(a_old)
            return a + b.reshape(3, 3)

        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(
            f, inp, test_mutation=True, keep_inp_mutations=True
        )
        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True, keep_inp_mutations=True)
        # Things to note:
        # - There are no set_() calls in the graph (we functionalize a.set_(b) into "b")
        # - There is only **1** graph output. We properly realized that the two set_() calls
        #   undo each other, and so effectively no inputs are mutated.
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    arange = torch.ops.aten.arange.default(9, dtype = torch.float32, device = device(type='cpu'), pin_memory = False)
    alias = torch.ops.aten.alias.default(primals_1);  primals_1 = None
    view = torch.ops.aten.view.default(arange, [3, 3]);  arange = None
    add = torch.ops.aten.add.Tensor(alias, view);  alias = view = None
    return (add,)""",
        )

    def test_input_mutation_simple_with_none_and_nontensor(self):
        # Tensor, None, int
        def f(a, b, c):
            return a * c

        f_compiled = aot_function(f, nop)
        for req_grad in [True, False]:
            inp = [torch.ones(3, 3, requires_grad=req_grad), None, 3]
            out_ref = f(*inp)
            out_test = f_compiled(*inp)
            self.assertEqual(out_ref, out_test)

    def test_sparse_csr_creation(self):
        def f(v):
            crow = torch.tensor([0, 2, 4])
            col = torch.tensor([0, 1, 0, 1])
            a = torch.sparse_csr_tensor(crow, col, v, size=(2, 2))
            return a.to_dense() * 2

        f_compiled = aot_function(f, nop)
        inp = torch.randn(4)
        self.assertEqual(f(inp), f_compiled(inp))

    def test_sparse_csr_creation_requires_grad(self):
        def f(v):
            crow = torch.tensor([0, 2, 4])
            col = torch.tensor([0, 1, 0, 1])
            a = torch.sparse_csr_tensor(crow, col, v, size=(2, 2))
            return a.to_dense().sum()

        f_compiled = aot_function(f, nop)
        inp = torch.randn(4, requires_grad=True)
        f_compiled(inp).backward()
        self.assertEqual(inp.grad, torch.ones(4))

    # https://github.com/pytorch/pytorch/issues/93363
    def test_mutates_input_noncontiguous(self):
        def f(a):
            a.add_(1)
            return ()

        f_compiled = aot_function(f, nop)
        ref = torch.ones(4, requires_grad=True) + 0
        ref_view = ref[0::2]

        test = torch.ones(4, requires_grad=True) + 0
        test_view = test[0::2]

        out_ref = f(ref_view)  # noqa: F841
        out_test = f_compiled(test_view)  # noqa: F841
        self.assertEqual(ref, test)

    def test_input_mutation_modifies_autograd_meta_of_aliases(self):
        def f(a):
            a.mul_(2)
            out = a + 1
            return out.detach()

        x_ref = torch.ones(3, 3, requires_grad=True).clone()
        x_ref_view = x_ref.view(3, 3)

        x_test = torch.ones(3, 3, requires_grad=True).clone()
        x_test_view = x_test.view(3, 3)

        f_compiled = aot_function(f, nop, keep_inference_input_mutations=True)
        f(x_ref)
        f_compiled(x_test)
        # f will mutate aliases of the input, including its autograd metadata!
        # y.grad_fn is AsStridedBackward
        self.assertEqual(x_ref_view, x_test_view)
        self.assertEqual(x_ref_view._version, x_test_view._version)
        self.assertEqual(x_ref_view.grad_fn.__class__, x_test_view.grad_fn.__class__)
        # Test the actual gradients are correct
        (x_ref * x_ref_view).sum().backward()
        (x_test * x_test_view).sum().backward()
        self.assertEqual(x_ref.grad, x_test.grad)
        self.assertEqual(x_ref_view.grad, x_test_view.grad)

    def test_nested_subclasses(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x.sin().cos()

        a = torch.ones(4, requires_grad=True)
        a2 = a.detach().clone().requires_grad_()
        a3 = a.detach().clone().requires_grad_()
        a4 = a.detach().clone().requires_grad_()
        aa = TwoTensor(a, a2)
        aa2 = TwoTensor(a3, a4)
        aaaa = TwoTensor(aa, aa2)
        out = f(aaaa)
        self.assertTrue(isinstance(out, TwoTensor))
        self.assertTrue(isinstance(out.a, TwoTensor))
        self.assertTrue(isinstance(out.b, TwoTensor))
        self.assertTrue(isinstance(out.a.a, torch.Tensor))
        self.assertTrue(isinstance(out.a.b, torch.Tensor))
        self.assertTrue(isinstance(out.b.a, torch.Tensor))
        self.assertTrue(isinstance(out.b.b, torch.Tensor))

        out.sum().backward()
        self.assertTrue(isinstance(aaaa.grad, TwoTensor))
        self.assertTrue(isinstance(aaaa.grad.a, TwoTensor))
        self.assertTrue(isinstance(aaaa.grad.b, TwoTensor))

    def test_nested_subclasses_non_nested_grad(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x.sin().cos()

        a = torch.ones(4, requires_grad=True)
        a2 = a.detach().clone().requires_grad_()
        a3 = a.detach().clone().requires_grad_()
        a4 = a.detach().clone().requires_grad_()
        new_aa = TwoTensor(a3, a4)
        aa = TwoTensor(a, a2)

        aa2 = aa.detach().clone().requires_grad_()
        aaaa = TwoTensor(aa, aa2)
        out = f(new_aa)
        new_out = out + aaaa
        with self.assertRaisesRegex(
            RuntimeError,
            """
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.
""",
        ):
            new_out.sum().backward()

    def test_nested_subclasses_non_homogenous(self):
        def f(x):
            x_elem = x.elem
            x_metadata = x.constant_attribute
            return x_metadata * x_elem * x.sin().cos()

        a = torch.ones(4, requires_grad=True)
        a2 = a.detach().clone().requires_grad_()
        a3 = a.detach().clone().requires_grad_()
        a4 = a.detach().clone().requires_grad_()
        aa = TwoTensor(a, a2)
        aa2 = TwoTensor(a3, a4)
        custom_aa = ConstantExtraMetadataTensor(aa)
        custom_aa.constant_attribute = 6
        custom_aa2 = ConstantExtraMetadataTensor(aa2)
        custom_aa2.constant_attribute = 6

        out_eager = f(custom_aa)

        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(custom_aa2)

        self.assertTrue(isinstance(out, TwoTensor))
        self.assertTrue(isinstance(out.a, ConstantExtraMetadataTensor))
        self.assertTrue(isinstance(out.b, ConstantExtraMetadataTensor))
        self.assertTrue(torch.allclose(out_eager, out))

        out_eager.sum().backward()
        out.sum().backward()

        self.assertTrue(torch.allclose(custom_aa.grad, custom_aa2.grad))
        self.assertTrue(isinstance(custom_aa2.grad, TwoTensor))
        self.assertTrue(isinstance(custom_aa2.grad.a, ConstantExtraMetadataTensor))
        self.assertTrue(isinstance(custom_aa2.grad.b, ConstantExtraMetadataTensor))

    def test_subclasses_mixed(self):
        def f(x, y):
            x_metadata = x.constant_attribute
            out_a = x_metadata * x * y.a
            out_b = x * y.a * y.b
            return TwoTensor(out_a, out_b)

        a = torch.ones(4, requires_grad=False)
        a2 = a.clone()
        custom_a = ConstantExtraMetadataTensor(a)
        custom_a.constant_attribute = 5
        custom_a2 = ConstantExtraMetadataTensor(a2)
        custom_a2.constant_attribute = 5

        b = torch.ones(4, requires_grad=False)
        b2 = b.clone()
        b3 = b.clone()
        b4 = b.clone()
        bb = TwoTensor(b, b2)
        bb2 = TwoTensor(b3, b4)

        out_eager = f(custom_a, bb)

        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(custom_a2, bb2)

        self.assertTrue(torch.allclose(out_eager, out))
        self.assertTrue(isinstance(out, TwoTensor))
        self.assertTrue(isinstance(out.a, ConstantExtraMetadataTensor))
        self.assertTrue(isinstance(out.b, ConstantExtraMetadataTensor))

    def test_subclasses_mixed_mode(self):
        def f(x):
            return x.sin().cos()

        class AddConstantMetadataMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if ConstantExtraMetadataTensor not in types:
                    out = ConstantExtraMetadataTensor(out)
                    out.constant_attribute = 5
                return out

        a = torch.ones(4, requires_grad=True)
        a2 = a.detach().clone().requires_grad_()
        a3 = a.detach().clone().requires_grad_()
        a4 = a.detach().clone().requires_grad_()
        aa = TwoTensor(a, a2)
        aa2 = TwoTensor(a3, a4)

        with AddConstantMetadataMode():
            out_eager = f(aa)

        compiled_f = torch.compile(f, backend="aot_eager")

        with AddConstantMetadataMode():
            out = compiled_f(aa2)

        self.assertTrue(isinstance(out, ConstantExtraMetadataTensor))
        self.assertTrue(isinstance(out.elem, TwoTensor))
        self.assertTrue(torch.allclose(out_eager, out))

        out_eager.sum().backward()
        out.sum().backward()

        self.assertTrue(torch.allclose(aa.grad, aa2.grad))
        self.assertTrue(isinstance(aa2.grad, ConstantExtraMetadataTensor))
        self.assertTrue(isinstance(aa2.grad.elem, TwoTensor))

    @unittest.skipIf(IS_WINDOWS, "Windows isn't supported for this case")
    def test_custom_tensor_metadata(self):
        def f(x):
            x_elem = x.elem
            x_elem_elem = x_elem.elem
            x_elem_metadata = x_elem.constant_attribute
            return x * x_elem * x_elem_elem * x_elem_metadata

        a = torch.ones(4, requires_grad=True)
        custom_a = ConstantExtraMetadataTensor(a)
        custom_a.constant_attribute = 6
        custom_aa = ConstantExtraMetadataTensor(custom_a)
        custom_aa.constant_attribute = 4

        custom_aa_compile = custom_aa.detach().clone().requires_grad_()
        custom_aa_compile.elem.constant_attribute = 6
        out_eager = f(custom_aa)

        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(custom_aa_compile)

        self.assertTrue(torch.allclose(out_eager, out))

        out.sum().backward()

        self.assertTrue(isinstance(custom_aa_compile.grad, ConstantExtraMetadataTensor))
        self.assertTrue(
            isinstance(custom_aa_compile.grad.elem, ConstantExtraMetadataTensor)
        )

    def test_nested_subclasses_complicated_inps(self):
        def f(x, y, z):
            temp = x + y
            temp_plain = x.a + y.b
            res = temp.sum() + temp_plain.sum()
            return x.sin().cos() + res

        x = torch.ones(4, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        xx = TwoTensor(x, x2)
        xx2 = xx.detach().clone().requires_grad_()

        x_nested = TwoTensor(xx, xx2)
        x_nested_compile = x_nested.detach().clone().requires_grad_()

        y_nested = x_nested.detach().clone().requires_grad_()
        y_nested_compile = y_nested.detach().clone().requires_grad_()

        z = x.detach().clone().requires_grad_()
        z_compile = z.detach().clone().requires_grad_()

        out_eager = f(x_nested, y_nested, z)
        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(x_nested_compile, y_nested_compile, z_compile)
        self.assertTrue(torch.allclose(out_eager, out))

        self.assertTrue(isinstance(out, TwoTensor))
        self.assertTrue(isinstance(out.a, TwoTensor))
        self.assertTrue(isinstance(out.b, TwoTensor))
        self.assertTrue(isinstance(out.a.a, torch.Tensor))
        self.assertTrue(isinstance(out.a.b, torch.Tensor))
        self.assertTrue(isinstance(out.b.a, torch.Tensor))
        self.assertTrue(isinstance(out.b.b, torch.Tensor))

        out.sum().backward()
        out_eager.sum().backward()

        self.assertTrue(isinstance(x_nested_compile.grad, TwoTensor))
        self.assertTrue(isinstance(x_nested_compile.grad.a, TwoTensor))
        self.assertTrue(isinstance(x_nested_compile.grad.b, TwoTensor))

        self.assertTrue(isinstance(y_nested_compile.grad, TwoTensor))
        self.assertTrue(isinstance(y_nested_compile.grad.a, TwoTensor))
        self.assertTrue(isinstance(y_nested_compile.grad.b, TwoTensor))

        self.assertTrue(torch.allclose(x_nested_compile.grad.a.a, x_nested.grad.a.a))
        self.assertTrue(torch.allclose(x_nested_compile.grad.a.b, x_nested.grad.a.b))
        self.assertTrue(torch.allclose(y_nested_compile.grad.a.a, y_nested.grad.a.a))
        self.assertTrue(torch.allclose(y_nested_compile.grad.a.b, y_nested.grad.a.b))

    @unittest.skipIf(IS_WINDOWS, "Windows isn't supported for this case")
    def test_nested_subclasses_complicated_inps_mixed(self):
        def f(x, y):
            y_elem = y.elem
            y_elem_elem = y_elem.elem
            y_elem_metadata = y_elem.constant_attribute
            return y * y_elem * y_elem_elem * y_elem_metadata + x

        x = torch.ones(4, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        xx = TwoTensor(x, x2)
        xx2 = xx.detach().clone().requires_grad_()

        x_nested = TwoTensor(xx, xx2)
        x_nested_compile = x_nested.detach().clone().requires_grad_()

        a = torch.ones(4, requires_grad=True)
        custom_a = ConstantExtraMetadataTensor(a)
        custom_a.constant_attribute = 6
        custom_aa = ConstantExtraMetadataTensor(custom_a)
        custom_aa.constant_attribute = 4

        custom_aa_compile = custom_aa.detach().clone().requires_grad_()
        custom_aa_compile.constant_attribute = 4
        custom_aa_compile.elem.constant_attribute = 6

        compiled_f = torch.compile(f, backend="aot_eager")
        out_eager = f(x_nested, custom_aa)
        out = compiled_f(x_nested_compile, custom_aa_compile)
        self.assertTrue(torch.allclose(out_eager, out))

        out.sum().backward()
        out_eager.sum().backward()

        self.assertTrue(torch.allclose(x_nested_compile.grad, x_nested.grad))
        self.assertTrue(torch.allclose(custom_aa_compile.grad, custom_aa.grad))

    def test_composite_impl_compile(self):
        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(3, 3)

            def forward(self, a):
                return self.linear(a)

        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(Foo(), inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=False)]
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3):
    t = torch.ops.aten.t.default(primals_1);  primals_1 = None
    addmm = torch.ops.aten.addmm.default(primals_2, primals_3, t);  primals_2 = None
    return (addmm, primals_3, t)""",
        )

        with torch.inference_mode():
            fw_graph = self.verify_aot_autograd(Foo(), inp, test_mutation=True)
            inp = [torch.ones(3, 3, requires_grad=False)]
            self.assertExpectedInline(
                fw_graph.code.strip(),
                """\
def forward(self, arg0_1, arg1_1, arg2_1):
    t = torch.ops.aten.t.default(arg0_1);  arg0_1 = None
    addmm = torch.ops.aten.addmm.default(arg1_1, arg2_1, t);  arg1_1 = arg2_1 = t = None
    return (addmm,)""",
            )

    def test_outputs_are_aliased(self):
        # Tensor, None, int
        def f(a):
            b = a.mul(2)
            c = b.view(-1)
            return b, c

        f_compiled = aot_function(f, nop)
        for req_grad in [True, False]:
            inp = torch.ones(3, requires_grad=req_grad)
            out_ref = f(inp)
            out_test = f_compiled(inp)
            self.assertEqual(out_ref[0], out_test[0])
            self.assertEqual(out_ref[1], out_test[1])
            # Try mutating one of the outputs, which is aliased.
            out_ref[0].mul_(3)
            out_test[0].mul_(3)
            # Assert that the aliasing relationship was preserved
            self.assertEqual(out_ref[0], out_test[0])
            self.assertEqual(out_ref[1], out_test[1])

    def test_input_mutation_is_output(self):
        def f(a):
            a.mul_(2)
            return a

        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    mul = torch.ops.aten.mul.Tensor(clone, 2);  clone = None
    return (mul, mul)""",
        )

    @parametrize("metadata_mutation", [False, True])
    def test_input_mutation_is_output_after_mutated_inputs(self, metadata_mutation):
        # b's mutation is applied after the graph and a's stays in it; the
        # graph returns the updated b before a, and b must not get a's value.
        def f(a, b):
            if metadata_mutation:
                b.t_()
            else:
                b.mul_(2)
            a.add_(1)
            return a

        if metadata_mutation:
            # inference graph
            inp = [torch.zeros(3), torch.ones(2, 3)]
        else:
            # b requires grad: training graph
            inp = [torch.zeros(3), torch.ones(3, requires_grad=True).add(1)]
        # Without test_mutation, the mutated inputs themselves are compared.
        self.verify_aot_autograd(f, inp, keep_inp_mutations=True)

    def test_input_mutation_multiple(self):
        def f(a, b, c):
            a.mul_(2)
            c.mul_(2)
            return a + b + c

        def create_inp(req_grad):
            return [
                torch.ones(3, 3, requires_grad=req_grad),
                torch.ones(3, 3, requires_grad=req_grad),
                torch.ones(3, 3, requires_grad=req_grad),
            ]

        self.verify_aot_autograd(f, create_inp(False), test_mutation=True)

        fw_graph = self.verify_aot_autograd(f, create_inp(True), test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    clone_1 = torch.ops.aten.clone.default(primals_3);  primals_3 = None
    mul = torch.ops.aten.mul.Tensor(clone, 2);  clone = None
    mul_1 = torch.ops.aten.mul.Tensor(clone_1, 2);  clone_1 = None
    add = torch.ops.aten.add.Tensor(mul, primals_2);  primals_2 = None
    add_1 = torch.ops.aten.add.Tensor(add, mul_1);  add = None
    return (mul, mul_1, add_1)""",
        )

    def test_input_mutation_return(self):
        def f(a, b):
            return torch.sin(a, out=b)

        inp = [torch.randn(3, 3), torch.ones(3, 3)]

        fw_graph = self.verify_aot_autograd(
            f, inp, test_mutation=True, keep_inp_mutations=True
        )
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    sin = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
    copy_ = torch.ops.aten.copy_.default(arg1_1, sin);  arg1_1 = sin = None
    return (copy_,)""",
        )

    def test_input_mutation_metadata(self):
        def f(a, b):
            a.transpose_(1, 0)
            return a + b

        def create_inp(req_grad):
            return [
                torch.ones(3, 3, requires_grad=req_grad),
                torch.ones(3, 3, requires_grad=req_grad),
            ]

        self.verify_aot_autograd(f, create_inp(True), test_mutation=True)
        self.verify_aot_autograd(f, create_inp(False), test_mutation=True)

    @parametrize("backend", ["aot_eager", "inductor"])
    @parametrize("view_replay_for_aliased_outputs", [False, True])
    @parametrize("dynamic_shapes", [False, True])
    def test_alias_of_intermediate_detach(
        self, backend, view_replay_for_aliased_outputs, dynamic_shapes
    ):
        with patch(
            "torch._functorch.config.view_replay_for_aliased_outputs",
            view_replay_for_aliased_outputs,
        ):

            def fn(x):
                x = x + 1
                a = x.transpose(0, 1)
                return a.detach(), a

            def inp_fn():
                t = torch.ones(3, 3, requires_grad=True)
                if dynamic_shapes:
                    torch._dynamo.mark_dynamic(t, 0)
                    torch._dynamo.mark_dynamic(t, 1)
                return t

            x_ref = inp_fn()
            y_ref = fn(x_ref)

            x = inp_fn()
            y = torch.compile(fn, backend=backend, fullgraph=True)(x)
            self.assertEqual(y_ref, y)
            y0, y1 = y
            self.assertFalse(y0.requires_grad)
            self.assertTrue(y1.requires_grad)
            # Check that detach and diff view points to the same intermediate tensor storage
            self.assertEqual(y0.data_ptr(), y1.data_ptr())
            self.assertTrue(y1._is_view())

            sum(y_ref).sum().backward()
            sum(y).sum().backward()
            self.assertEqual(x_ref.grad, x.grad)

    def test_input_mutation_storage_resize_up(self):
        def f(a):
            torch.ops.inductor.resize_storage_bytes_(a, 32)
            # float32, 4 bytes per element, 32 bytes == 8 elements
            with torch.no_grad():
                a.copy_(torch.ones(8))
            return a + 1

        inp = torch.zeros(8, requires_grad=True)
        # Input starts with zero-size-storage
        inp.untyped_storage().resize_(0)

        fw_graph_cell = [None]
        compiled_f = aot_function(
            f,
            fw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=fw_graph_cell)
            ),
            bw_compiler=nop,
            decompositions={},
            keep_inference_input_mutations=True,
            dynamic=False,
        )
        compiled_f(inp)
        # Final functionalized graph has two mutation ops:
        # (1) a resize_() to resize input tensor up
        # (2) a copy_() to fill in the resized input with valid data
        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1):
    resize_storage_bytes_ = torch.ops.inductor.resize_storage_bytes_.default(primals_1, 32);  resize_storage_bytes_ = None
    ones = torch.ops.aten.ones.default([8], device = device(type='cpu'), pin_memory = False)
    copy = torch.ops.aten.copy.default(primals_1, ones);  ones = None
    add = torch.ops.aten.add.Tensor(copy, 1)
    copy_ = torch.ops.aten.copy_.default(primals_1, copy);  primals_1 = copy = copy_ = None
    return (add,)""",
        )

    def test_input_mutation_storage_resize_down(self):
        def f(a):
            out = a.sin()
            torch.ops.inductor.resize_storage_bytes_(a, 0)
            return out

        inp = torch.zeros(8, requires_grad=True)

        fw_graph_cell = [None]
        compiled_f = aot_function(
            f,
            fw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=fw_graph_cell)
            ),
            bw_compiler=nop,
            decompositions={},
            keep_inference_input_mutations=True,
            dynamic=False,
        )
        compiled_f(inp)
        # Final functionalized graph has one mutation ops:
        # (1) a resize_() to resize input tensor down
        # Even though there was technically a "data mutation" on the input (from a.copy_()),
        # We don't include it in the graph since the final input size has zero storage
        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1):
    sin = torch.ops.aten.sin.default(primals_1)
    resize_storage_bytes_ = torch.ops.inductor.resize_storage_bytes_.default(primals_1, 0);  resize_storage_bytes_ = None
    return (sin, primals_1)""",
        )

    #     def test_input_mutation_storage_resize_up_down(self):
    #         def f(a):
    #             torch.ops.inductor.resize_storage_bytes_(a, 32)
    #             # float32, 4 bytes per element, 32 bytes == 8 elements
    #             with torch.no_grad():
    #                 a.copy_(torch.ones(8))
    #             out = a.sin()
    #             torch.ops.inductor.resize_storage_bytes_(a, 0)
    #             return out

    #         inp = torch.zeros(8, requires_grad=True)
    #         # Input starts with zero-size-storage
    #         inp.untyped_storage().resize_(0)

    #         fw_graph_cell = [None]
    #         compiled_f = aot_function(
    #             f,
    #             fw_compiler=make_boxed_compiler(
    #                 partial(extract_graph, graph_cell=fw_graph_cell)
    #             ),
    #             bw_compiler=nop,
    #             decompositions={},
    #             keep_inference_input_mutations=True,
    #             dynamic=False,
    #         )
    #         out = compiled_f(inp)
    #         # Final graph has two interesting properties:
    #         # (1) no resizes in the functional graph, since the two resizes cancel out
    #         #     and the final size is zero
    #         # (2) no copy_ in the functional graph, even though we copied data into the input,
    #         #     because the input has no storage at the end of graph execution (so no data to copy)
    #         self.assertExpectedInline(
    #             fw_graph_cell[0].code.strip(),
    #             """\
    # def forward(self, primals_1):
    #     ones = torch.ops.aten.ones.default([8], device = device(type='cpu'), pin_memory = False)
    #     copy = torch.ops.aten.copy.default(primals_1, ones);  primals_1 = ones = None
    #     sin = torch.ops.aten.sin.default(copy)
    #     return [sin, copy]""",
    #         )

    # skipped after confirming with @yf225 and @bdhirsh
    @unittest.skipIf(
        True,
        "using set_ unsafely and PT2 FSDP2 no longer uses set_ as used in this test",
    )
    def test_input_mutation_storage_resize_down_and_set_(self):
        # Meant to mimic ppFSDP
        class TracableCreateParameter(torch.autograd.Function):
            @staticmethod
            def forward(ctx, tensor, placeholder):
                if tensor.requires_grad:
                    raise AssertionError("Expected tensor to not require grad")
                return placeholder.set_(tensor)

            @staticmethod
            def backward(ctx, grad):
                return None, grad  # grad flows to placeholder

        def f(dummy_param, param_shard):
            # simulate allgather
            with torch.no_grad():
                allgather_param = torch.cat([param_shard, param_shard])
            # simulate propagating grad state through dummy param, using data of allgather param
            dummy_param_with_grad_state = TracableCreateParameter.apply(  # noqa: F841
                allgather_param, dummy_param
            )
            out = dummy_param.sin()
            # Resize out dummy param, which now has the allgather data
            torch.ops.inductor.resize_storage_bytes_(dummy_param, 0)
            return out

        # Simulates the local shard of our param
        param_shard = torch.zeros(8, requires_grad=True)
        # The dummy, zero-sized allgathered param that autograd will actually compute gradients on
        dummy_param = torch.zeros(16, requires_grad=True)
        dummy_param.untyped_storage().resize_(0)

        fw_graph_cell = [None]
        compiled_f = aot_function(
            f,
            fw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=fw_graph_cell)
            ),
            bw_compiler=nop,
            decompositions={},
            keep_inference_input_mutations=True,
            dynamic=False,
        )
        compiled_f(dummy_param, param_shard)
        # Important stuff to point out:
        # (1) We save cat for backward (input to the sin()).
        #     While the original code was dummy_param.sin(),
        #     dummy_param actually contains the `cat` tensor due to the set_() call
        # (2) We emit a cat.resize_storage_(0) in the graph.
        #     After the set_(), cat is the actually data of dummy_param, which is what we call resize_() on
        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1, primals_2):
    cat = torch.ops.aten.cat.default([primals_2, primals_2]);  primals_2 = None
    sin = torch.ops.aten.sin.default(cat)
    resize_storage_bytes_ = torch.ops.inductor.resize_storage_bytes_.default(cat, 0);  resize_storage_bytes_ = None
    set_ = torch.ops.aten.set_.source_Tensor(primals_1, cat);  primals_1 = set_ = None
    return (sin, cat)""",
        )

    def test_input_mutation_storage_resize_before_set_(self):
        def f(a):
            with torch.no_grad():
                torch.ops.inductor.resize_storage_bytes_(a, 0)
                a.set_(torch.ones(2))

        inp = torch.zeros(8, requires_grad=True)

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            decompositions={},
            keep_inference_input_mutations=True,
            dynamic=False,
        )
        compiled_f(inp)

    # def test_input_mutation_storage_resize_not_supported(self):
    #     def f(a):
    #         a.mul_(2)
    #         torch.ops.inductor.resize_storage_bytes_(a, 0)
    #         return a

    #     inp = torch.zeros(8, requires_grad=True)

    #     with self.assertRaisesRegex(
    #         AssertionError, "the input has other mutations that we cannot"
    #     ):
    #         compiled_f = aot_function(
    #             f,
    #             fw_compiler=nop,
    #             bw_compiler=nop,
    #             decompositions={},
    #             keep_inference_input_mutations=True,
    #             dynamic=False,
    #         )
    #         out = compiled_f(inp)

    def test_input_output_aliase_custom_autograd_function(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, gx):
                return gx * 0.5

        def f(x):
            return Foo.apply(x)

        inp = [torch.ones(2, 2, requires_grad=True)]
        self.verify_aot_autograd(f, inp, test_mutation=False)

    def test_view_of_custom_autograd_function_output_aliasing_input(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.view_as(x)

            @staticmethod
            def backward(ctx, gx):
                return gx * 100.0

        for name, f in (
            ("unsqueeze", lambda x: Foo.apply(x).unsqueeze(0)),
            ("unsqueeze_expand", lambda x: Foo.apply(x).unsqueeze(0).expand(2, -1)),
        ):
            with self.subTest(name):
                inp = [torch.ones(3, requires_grad=True)]
                self.verify_aot_autograd(f, inp, test_mutation=False)

    def test_mark_dirty_custom_autograd_function_output_still_aliases_input(self):
        class Dirty(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                x.mul_(2)
                ctx.mark_dirty(x)
                return x

            @staticmethod
            def backward(ctx, gx):
                return gx * 2

        def view_of_dirty(x):
            return Dirty.apply(x).view(-1)

        def relu_after_dirty(x):
            Dirty.apply(x)
            x.relu_()
            return x

        for f in (view_of_dirty, relu_after_dirty):
            for compile_fn in (
                lambda f: aot_function(f, nop),
                lambda f: torch.compile(f, backend="aot_eager"),
            ):
                with self.subTest(f.__name__):
                    base_ref = torch.randn(3, requires_grad=True)
                    x_ref = base_ref * 1
                    x_cmp = base_ref.detach().clone().requires_grad_() * 1
                    out_ref = f(x_ref)
                    out_cmp = compile_fn(f)(x_cmp)
                    self.assertEqual(out_cmp, out_ref)
                    self.assertEqual(x_cmp, x_ref)
                    self.assertEqual(
                        out_cmp.untyped_storage().data_ptr(),
                        x_cmp.untyped_storage().data_ptr(),
                    )
                    self.assertEqual(out_cmp is x_cmp, out_ref is x_ref)

    def test_input_mutation_requires_grad_detach(self):
        # Here, "a" requires grad, and gets mutated, so we append a copy_() to the end of the graph.
        # Its mutation doesn't take part in autograd though, because we mutated a detach'd view.
        # Need to make sure that this copy_() doesn't error, and doesn't participate in autograd either.
        def f(a):
            a.detach().mul_(2)
            return a + 3

        inp = [torch.ones(4, requires_grad=True)]
        self.verify_aot_autograd(f, inp, test_mutation=False)
        inp = [torch.ones(4, requires_grad=True)]
        # test_mutation=True will first do some compute on inp, so it is no longer an autograd leaf
        # by the time it becomes a graph input. Good to test both cases.
        self.verify_aot_autograd(f, inp, test_mutation=True)

    def test_input_mutation_hidden_from_autograd_aliasing(self):
        def f(a):
            a_alias = a.view(-1)
            with torch.no_grad():
                a_alias.mul_(2)
            return a + 1

        inp = [torch.ones(4, requires_grad=True)]
        # The important bit: we detected that the input mutation is safe
        # to include **inside** the graph, since it was under no_grad
        # (so all we need to do is use mark_dirty() on the input to bump the VC)
        fw_graph = self.verify_aot_autograd(
            f, inp, test_mutation=True, keep_inp_mutations=True
        )
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    view = torch.ops.aten.view.default(primals_1, [-1])
    mul = torch.ops.aten.mul.Tensor(view, 2);  view = None
    view_1 = torch.ops.aten.view.default(mul, [4]);  mul = None
    add = torch.ops.aten.add.Tensor(view_1, 1)
    copy_ = torch.ops.aten.copy_.default(primals_1, view_1);  primals_1 = view_1 = copy_ = None
    return (add,)""",
        )

    def test_input_mutation_requires_grad_no_grad(self):
        def f(a):
            with torch.no_grad():
                a.mul_(2)
            return a + 3

        inp = [torch.ones(4, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(
            f, inp, test_mutation=True, keep_inp_mutations=True
        )
        # Even though the input requires_grad, we expect the keep the input mutation in the graph
        # (Even though this is a training graph!)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 2)
    add = torch.ops.aten.add.Tensor(mul, 3)
    copy_ = torch.ops.aten.copy_.default(primals_1, mul);  primals_1 = mul = copy_ = None
    return (add,)""",
        )

    def test_input_mutation_requires_grad_no_grad_inference_graph(self):
        def f(a):
            with torch.no_grad():
                a.mul_(2)
                return a + 3

        inp = [torch.ones(4, requires_grad=True)]
        # Even though the input requires_grad, we expect the keep the input mutation in the graph
        fw_graph = self.verify_aot_autograd(
            f, inp, test_mutation=True, keep_inp_mutations=True
        )

        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1):
    mul = torch.ops.aten.mul.Tensor(arg0_1, 2)
    add = torch.ops.aten.add.Tensor(mul, 3)
    copy_ = torch.ops.aten.copy_.default(arg0_1, mul);  arg0_1 = mul = copy_ = None
    return (add,)""",
        )

    def test_input_mutation_requires_grad_no_grad_detach_mixed(self):
        # Perform a mix of mutations on a:
        # 1 normal, 1 in no_grad, 1 on a detach'd tensor.
        # Only the first should participate in gradient computation.
        def f(a):
            a.detach().mul_(2)
            a.mul_(3)
            with torch.no_grad():
                a.mul_(4)
            return a + 5

        inp = [torch.ones(4, requires_grad=True)]
        self.verify_aot_autograd(f, inp, test_mutation=True)

    def test_input_mutation_metadata2(self):
        def f(a):
            a.transpose_(1, 0)
            a.mul_(2)
            return a + 1

        inp = [torch.ones(3, 3, requires_grad=True)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)

    def test_input_mutation_batchnorm(self):
        def f(inpt, weight, bias, running_mean, running_var):
            # This is additionally a good test, because the input tensors that we mutate
            # are *also* saved for backwards.
            # This tests that what we save for the backward is actually cloned inputs,
            # and not the original inputs that got mutated.
            return torch._native_batch_norm_legit(
                inpt, weight, bias, running_mean, running_var, True, 0.5, 1e-5
            )

        def create_inp(req_grad):
            return [
                torch.ones(2, 5, 5, 5, requires_grad=req_grad),
                torch.ones(5, requires_grad=req_grad),
                torch.ones(5, requires_grad=req_grad),
                torch.ones(5),
                torch.ones(5),
            ]

        from torch._decomp import get_decompositions

        # This simulates what inductor does (running the fw + bw decompositions)
        decompositions = get_decompositions(
            [
                torch.ops.aten._native_batch_norm_legit_functional,
                torch.ops.aten.native_batch_norm_backward,
            ]
        )
        self.verify_aot_autograd(
            f, create_inp(True), test_mutation=True, decompositions=decompositions
        )
        self.verify_aot_autograd(
            f, create_inp(False), test_mutation=True, decompositions=decompositions
        )

    def test_batchnorm_inference(self):
        inp = [
            torch.ones(2, 5, 5, 5, requires_grad=True),
            torch.ones(5, requires_grad=True),
            torch.ones(5, requires_grad=True),
            torch.ones(5),
            torch.ones(5),
        ]

        m = torch.nn.BatchNorm2d(4, 4)
        m.eval()
        fw_graph_cell = [None]
        inp = torch.ones(4, 4, 4, 4)
        fw_graph_cell = [None]
        compiled_m = aot_module(
            m,
            fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
            bw_compiler=nop,
            keep_inference_input_mutations=True,
        )
        inp = torch.ones(4, 4, 4, 4)
        with torch.no_grad():
            compiled_m(inp)
        # expectation: there are no copy_() calls in the decomposed batch norm when running under training=False (eval mode)
        code = fw_graph_cell[0].code.strip()
        self.assertTrue("copy_" not in str(code))

    def test_input_output_view_simple(self):
        def f(a):
            return a.view(-1)

        inp = [torch.ones(2, 2, requires_grad=False).add(1)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(2, 2, requires_grad=True).add(1)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        # Outputs that alias inputs are pulled out of the graph entirely, so we don't compile anything here
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1):
    view = torch.ops.aten.view.default(arg0_1, [-1]);  arg0_1 = None
    return (view,)""",
        )

    def test_input_output_view_mutate_multiple(self):
        def f(a, b, c):
            a.mul_(2)
            c.mul_(3)
            return b.view(2, 2), c.view(2, 2)

        def create_inp(req_grad):
            return [
                torch.ones(2, 2, requires_grad=req_grad).add(1),
                torch.ones(2, 2, requires_grad=req_grad).add(1),
                torch.ones(2, 2, requires_grad=req_grad).add(1),
            ]

        self.verify_aot_autograd(f, create_inp(False), test_mutation=True)
        fw_graph = self.verify_aot_autograd(f, create_inp(True), test_mutation=True)
        # The original function returned two outputs, both of which aliased inputs.
        # We expect two outputs in the functional graph, a_updated and c_updated.
        # The actual aliased outputs themselves aren't in the compiled forward graph;
        # Instead, they're generated outside of  the graph.
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    clone_1 = torch.ops.aten.clone.default(primals_3);  primals_3 = None
    mul = torch.ops.aten.mul.Tensor(clone, 2);  clone = None
    mul_1 = torch.ops.aten.mul.Tensor(clone_1, 3);  clone_1 = None
    view = torch.ops.aten.view.default(primals_2, [2, 2]);  primals_2 = None
    view_2 = torch.ops.aten.view.default(mul_1, [2, 2])
    return (mul, mul_1, view, view_2)""",
        )

    def test_input_output_view_metadata_mutate_multiple(self):
        def f(a, b, c):
            b.mul_(3)
            c.t_()
            return a.view(2, 2), b.view(2, 2), c.view(2, 2)

        def create_inp(req_grad):
            return [
                torch.ones(2, 2, requires_grad=req_grad).add(1),
                torch.ones(2, 2, requires_grad=req_grad).add(1),
                torch.ones(2, 2, requires_grad=req_grad).add(1),
            ]

        self.verify_aot_autograd(f, create_inp(False), test_mutation=True)
        fw_graph = self.verify_aot_autograd(f, create_inp(True), test_mutation=True)
        # Important thing to check here: of the three inputs:
        # Only the b.mul_(3) should show up in the graph (we functionalize it and return it).
        # Everything else that does not show up in the graph includes:
        # - The metadata mutation on c (we do it outside the graph)
        # - All 3 original fw outputs, which are aliases of inputs (we regenerate them outside of the graph)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3):
    clone = torch.ops.aten.clone.default(primals_2);  primals_2 = None
    view = torch.ops.aten.view.default(primals_3, [2, 2]);  primals_3 = None
    mul = torch.ops.aten.mul.Tensor(clone, 3);  clone = None
    t = torch.ops.aten.t.default(view);  view = None
    view_1 = torch.ops.aten.view.default(primals_1, [2, 2]);  primals_1 = None
    view_3 = torch.ops.aten.view.default(t, [2, 2])
    view_4 = torch.ops.aten.view.default(mul, [2, 2])
    return (mul, t, view_1, view_4, view_3)""",
        )

    def test_input_mutation_and_output_view(self):
        def f(a):
            a.add_(1)
            return a.view(-1)

        inp = [torch.ones(2, 2, requires_grad=False).add(1)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(2, 2, requires_grad=True).add(1)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        # Here, total # of outputs is 1 because:
        # - num_mutated_inps = 1 (a_updated)
        # - num_fw_outputs = 0 (the output is an alias of the input, so we move it outside the compiled fw)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    add = torch.ops.aten.add.Tensor(clone, 1);  clone = None
    view_1 = torch.ops.aten.view.default(add, [-1])
    return (add, view_1)""",
        )

    def test_input_mutation_output_view_multiple(self):
        def f(a, b, c, d):
            b.transpose_(1, 0)
            c.add_(1)
            return d + 1, b.diagonal(), a + c

        def create_inp(req_grad):
            return [
                torch.arange(4, requires_grad=req_grad, dtype=torch.float32)
                .view(2, 2)
                .add(1),
                torch.arange(4, requires_grad=req_grad, dtype=torch.float32)
                .view(2, 2)
                .add(1),
                torch.ones(2, 2, requires_grad=req_grad).add(1),
                torch.ones(2, 2, requires_grad=req_grad).add(1),
            ]

        self.verify_aot_autograd(f, create_inp(False), test_mutation=True)
        fw_graph = self.verify_aot_autograd(f, create_inp(True), test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3, primals_4):
    view = torch.ops.aten.view.default(primals_2, [2, 2]);  primals_2 = None
    clone = torch.ops.aten.clone.default(primals_3);  primals_3 = None
    transpose = torch.ops.aten.transpose.int(view, 1, 0);  view = None
    add = torch.ops.aten.add.Tensor(clone, 1);  clone = None
    add_1 = torch.ops.aten.add.Tensor(primals_4, 1);  primals_4 = None
    diagonal = torch.ops.aten.diagonal.default(transpose)
    add_2 = torch.ops.aten.add.Tensor(primals_1, add);  primals_1 = None
    return (transpose, add, add_1, diagonal, add_2)""",
        )

    def test_output_aliases_intermediate_single(self):
        def f(a):
            out = torch.mul(a, 3)
            return out.view(-1)

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        # In AOTAutograd, we are obligated to make the compiled forward directly return `out`,
        # and reconstruct `out.view(-1)` as a fresh output.
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3);  primals_1 = None
    view = torch.ops.aten.view.default(mul, [-1]);  mul = None
    return (view,)""",
        )

    def test_output_aliases_input_multi_output_view_should_raise_autograd_error(self):
        def f1(a):
            return list(a.unbind(0))

        f1_compiled = aot_function(f1, nop)

        inp1 = torch.ones(3, 3, requires_grad=True).clone()
        inp2 = torch.ones(3, 3, requires_grad=True).clone()
        inp3 = torch.ones(3, 3, requires_grad=True).clone()

        with self.assertRaisesRegex(
            RuntimeError, "Such functions do not allow the output views"
        ):
            out_test1 = f1_compiled(inp1)
            # This raises a runtime error from autograd in eager mode
            out_test1[0].mul_(2)

        with self.assertRaisesRegex(
            RuntimeError, "Such functions do not allow the output views"
        ):
            out_test2 = f1_compiled(inp2)
            inp2.mul_(2)
            # In eager mode, if we mutate a tensor, any multi-output-view aliases
            # get their grad_fn replaced with error nodes, so accessing grad_fn should error
            out_test2[0].grad_fn

        with self.assertRaisesRegex(
            RuntimeError, "Such functions do not allow the output views"
        ):
            f1_compiled(inp3)
            out_test1[0].detach().mul_(2)
            # The above case also applies to detached aliases (they turn the multi-output-view
            # alias's grad_fns into error nodes)
            out_test2[0].grad_fn

    def test_output_aliases_input_multi_output_view(self):
        # All aliased outs are from multi-output views, so AOTAutograd will hide the aliasing from autograd.
        def f1(a):
            return list(a.unbind(0))

        inp = torch.ones(3, 3, requires_grad=True)
        inp_ref = torch.ones(3, 3, requires_grad=True)
        f1_compiled = aot_function(f1, nop)

        out_ref = f1(inp_ref)
        out_test = f1_compiled(inp)
        # Assert that we get CompiledFunctionBackward in the backward graph,
        # and not AsStridedBackward. No view-regeneration necessary for this mult-output view case.
        # See Note: [AOTAutograd: differentiable outputs that alias each other from a multi-output view call]
        self.assertTrue(
            all("CompiledFunctionBackward" in str(o.grad_fn) for o in out_test)
        )

        sum(out_ref).sum().backward()
        sum(out_test).sum().backward()
        self.assertEqual(inp_ref.grad, inp.grad)

        # Several of the outputs are from multi-output views.
        # However: they are part of the same alias set as "a", and "a.view(out.shape)",
        # which are both user-visible.
        # AOTAutograd will not try to be smart here and hide the aliasing relationships from autograd.
        # Instead, it will perform its "output aliases input" logic, and regenerate all aliases.
        def f3(a):
            return *list(a.unbind(0)), a.view(a.shape)

        inp = torch.ones(3, 3, requires_grad=True)
        inp_ref = torch.ones(3, 3, requires_grad=True)
        f3_compiled = aot_function(f3, nop)

        inp_ref_clone = inp_ref.clone()
        inp_clone = inp.clone()
        out_ref = f3(inp_ref_clone)
        out_test = f3_compiled(inp_clone)
        # Regeneration rebuilds each unbind output as a select, so the grad_fn
        # is a SelectBackward. What has to survive is autograd's refusal to let
        # us mutate an output of a multi-output view, which rides on
        # CreationMeta rather than on the grad_fn.
        for o in out_test[:3]:
            with self.assertRaisesRegex(
                RuntimeError, "output of a function that returns multiple views"
            ):
                o.mul_(2)

        # The last output is not from a multi-output view, so autograd will let us mutate it.
        out_ref[-1].mul_(2)
        out_test[-1].mul_(2)
        # Also mutate the input, which should affect the aliased output.
        inp_ref_clone.view(-1).mul_(3)
        inp_clone.view(-1).mul_(3)
        # Do backward
        (inp_ref + out_ref[-1]).sum().backward()
        (inp + out_test[-1]).sum().backward()
        self.assertEqual(inp_ref.grad, inp.grad)

    def test_output_aliases_intermediate_multi_output_view(self):
        # All aliased outs are from multi-output views, so AOTAutograd will hide the aliasing from autograd.
        def f1(a):
            out = torch.mul(a, 3)
            return list(out.unbind(0))

        inp = torch.ones(3, 3, requires_grad=True)
        inp_ref = torch.ones(3, 3, requires_grad=True)
        f1_compiled = aot_function(f1, nop)

        out_ref = f1(inp_ref)
        out_test = f1_compiled(inp)
        # Assert that we get CompiledFunctionBackward in the backward graph,
        # and not AsStridedBackward. No view-regeneration necessary for this mult-output view case.
        # See Note: [AOTAutograd: differentiable outputs that alias each other from a multi-output view call]
        self.assertTrue(
            all("CompiledFunctionBackward" in str(o.grad_fn) for o in out_test)
        )

        sum(out_ref).sum().backward()
        sum(out_test).sum().backward()
        self.assertEqual(inp_ref.grad, inp.grad)

        # All aliased outs but one are from multi-output views, so AOTAutograd will hide the aliasing from autograd.
        def f2(a):
            out = torch.mul(a, 3)
            return *list(out.unbind(0)), out

        inp = torch.ones(3, 3, requires_grad=True)
        inp_ref = torch.ones(3, 3, requires_grad=True)
        f2_compiled = aot_function(f2, nop)

        out_ref = f2(inp_ref)
        out_test = f2_compiled(inp)
        # Assert that we get CompiledFunctionBackward in the backward graph,
        # and not AsStridedBackward. No view-regeneration necessary for this mult-output view case.
        # See Note: [AOTAutograd: differentiable outputs that alias each other from a multi-output view call]
        self.assertTrue(
            all("CompiledFunctionBackward" in str(o.grad_fn) for o in out_test)
        )

        # The last output is not from a multi-output view, so autograd will let us mutate it.
        out_ref[-1].mul_(2)
        out_test[-1].mul_(2)
        out_ref[-1].sum().backward()
        out_test[-1].sum().backward()
        self.assertEqual(inp_ref.grad, inp.grad)

        # All aliased outs but one are from multi-output views, so AOTAutograd will hide the aliasing from autograd.
        def f3(a):
            out = torch.mul(a, 3)
            return *list(out.unbind(0)), out.view(out.shape)

        inp = torch.ones(3, 3, requires_grad=True)
        inp_ref = torch.ones(3, 3, requires_grad=True)
        f3_compiled = aot_function(f3, nop)

        out_ref = f3(inp_ref)
        out_test = f3_compiled(inp)
        # Assert that we get CompiledFunctionBackward in the backward graph,
        # and not AsStridedBackward. No view-regeneration necessary for this mult-output view case.
        # See Note: [AOTAutograd: differentiable outputs that alias each other from a multi-output view call]
        self.assertTrue(
            all("CompiledFunctionBackward" in str(o.grad_fn) for o in out_test)
        )

        # The last output is not from a multi-output view, so autograd will let us mutate it.
        out_ref[-1].mul_(2)
        out_test[-1].mul_(2)
        out_ref[-1].sum().backward()
        out_test[-1].sum().backward()
        self.assertEqual(inp_ref.grad, inp.grad)

        # There are 5 outputs that all alias each other.
        # 3 of them come from multi-output views, but the other 3 are "ordinary" aliases.
        # Therefore, AOTAutograd will not attempt the multi-output-view optimization,
        # and apply the intermediate_base logic to all aliases.
        # (In theory we could probably get AOTAutograd to only apply the intermediate base
        # logic to the last 2 outputs and not the first 3. We should probably
        # just do the graph partitioning defined in this doc instead though).
        # https://docs.google.com/document/d/1DlfFq8TKbuAn2zyJxLfoW-X1qkkm5PLdHFtySo03QAk/edit
        def f4(a):
            out = torch.mul(a, 3)
            # also return the graph intermediate directly,
            # which will force AOTAutograd to do the "intermediate base" logic.
            # (Why? The user can mutate "out", which should change the autograd metadata
            #  of the other aliased outputs)
            return *list(out.unbind(0)), out, out.view(out.shape)

        inp = torch.ones(3, 3, requires_grad=True)
        inp_ref = torch.ones(3, 3, requires_grad=True)
        f4_compiled = aot_function(f4, nop)

        out_ref = f4(inp_ref)
        out_test = f4_compiled(inp)
        # Mutate the last output of f4 (autograd will allow this, since it is not a multi-output view,
        # as long as *only* the non-multi-output views participate in the backward)
        # Note: We could probably try to hide **only** the multi-output views from autograd here
        # and only do the intermediate base logic for the last two aliases.
        # Longer term solution of graph partitioning is probably cleaner though (see the note).
        out_ref[-1].mul_(2)
        out_test[-1].mul_(2)

        out_ref_sum = out_ref[-1] + out_ref[-2]
        out_test_sum = out_test[-1] + out_test[-2]
        out_ref_sum.sum().backward()
        out_test_sum.sum().backward()
        self.assertEqual(inp_ref.grad, inp.grad)

    def test_output_aliases_intermediate_mutation_linear(self):
        def f(x):
            return (x + 1).view(-1)

        inp = [torch.ones(3, 3, requires_grad=True)]
        # use inductor's decomps (which will e.g. turn _unsafe_view() into view())
        from torch._inductor.decomposition import decompositions

        f_compiled = aot_function(f, nop, decompositions=decompositions)

        out_ref = f(*inp)
        out_test = f_compiled(*inp)

        out_ref.mul_(2)
        out_test.mul_(2)
        self.assertEqual(out_ref, out_test)

    def test_output_aliases_intermediate_no_grad(self):
        def f(a, b):
            out = torch.mul(a, 3)
            # First output is an alias of an intermediate that doesn't require grad
            return out.view(-1), b.add(1)

        inp = [torch.ones(3, 3), torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3), torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        # important bit: we don't bother generating an intermediate base as an output in the graph,
        # because the intermediate base itself didn't require gradients.
        # (the only problematic case is when both the base and the aliasesed output require gradients).
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3);  primals_1 = None
    view = torch.ops.aten.view.default(mul, [-1]);  mul = None
    add = torch.ops.aten.add.Tensor(primals_2, 1);  primals_2 = None
    return (view, add)""",
        )

    def test_output_aliases_intermediate_no_grad_view(self):
        # View of a differentiable intermediate created under no_grad().
        # The view inherits requires_grad from the base but has no grad_fn,
        # so it should not be treated as a differentiable output.
        def f(a):
            out = torch.mul(a, 3)
            with torch.no_grad():
                out_view = out.view(-1)
            return out.sum(), out_view

        inp = torch.ones(3, 3, requires_grad=True)
        compiled_f = aot_function(f, nop)

        ref_loss, ref_view = f(inp)
        test_loss, test_view = compiled_f(inp)
        # The differentiable output (sum) participates in backward.
        self.assertEqual(ref_loss, test_loss)
        self.assertTrue(test_loss.requires_grad)
        # The no_grad view still has requires_grad (matching eager) but
        # does not participate in backward.
        self.assertEqual(ref_view, test_view)
        self.assertTrue(test_view.requires_grad)

        ref_loss.backward()
        ref_grad = inp.grad.clone()
        inp.grad = None
        test_loss.backward()
        test_grad = inp.grad
        self.assertEqual(ref_grad, test_grad)

    def test_output_aliases_intermediate_returned_multiple_times(self):
        def f(a):
            out = torch.mul(a, 3)
            out_view = out.view(-1)
            return out, out_view, out

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        self.verify_aot_autograd(f, inp, test_mutation=True)

    def test_output_aliases_intermediate_multiple(self):
        def f(a):
            out = torch.mul(a, 3)
            # AOTAutograd should manually generate these two output views in the epilogue.
            return out.view(-1), out.view(-1)

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3);  primals_1 = None
    view = torch.ops.aten.view.default(mul, [-1])
    view_1 = torch.ops.aten.view.default(mul, [-1])
    return (view, view_1, mul)""",
        )

    def test_output_aliases_intermediate_and_returned(self):
        def f(a):
            out = torch.mul(a, 3)
            # AOTAutograd should manually generate the first output (a view of an intermediate)
            # but not the second (which is itself the intermediate for the first)
            return out.view(-1), out

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3);  primals_1 = None
    view = torch.ops.aten.view.default(mul, [-1])
    return (view, mul)""",
        )

    def test_output_aliases_intermediate_and_returned_flipped(self):
        def f(a):
            out = torch.mul(a, 3)
            # AOTAutograd should manually generate the first output (a view of an intermediate)
            # but not the second (which is itself the intermediate for the first)
            return out, out.view(-1)

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3);  primals_1 = None
    view = torch.ops.aten.view.default(mul, [-1])
    return (mul, view)""",
        )

    def test_output_aliases_intermediate_and_returned_different_grad(self):
        def f(a):
            out = torch.mul(a, 3)
            # AOTAutograd should manually generate the first output (a view of an intermediate)
            # but not the second (which is itself the intermediate for the first)
            return out.view(-1), out, out[0].detach()

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3);  primals_1 = None
    view = torch.ops.aten.view.default(mul, [-1])
    select = torch.ops.aten.select.int(mul, 0, 0)
    detach = torch.ops.aten.detach.default(select);  select = None
    return (view, mul, detach)""",
        )

    @parametrize("op", ["t_", "unsqueeze_"])
    def test_output_aliases_intermediate_inplace_view(self, op):
        # https://github.com/pytorch/pytorch/issues/90507
        def f(a):
            out = a * 2
            if op == "t_":
                out.t_()
            else:
                out.unsqueeze_(0)
            return out

        def check_output(result, inputs):
            (x,) = inputs
            self.assertFalse(result._is_view())
            result.mul_(3).sum().backward()
            self.assertEqual(x.grad, torch.full_like(x, 6))

        x = torch.randn(2, 4, requires_grad=True)
        self.verify_aot_autograd(f, [x], test_mutation=True, check_output=check_output)

    def test_inplace_view_output_saved_for_backward(self):
        def f(a, b):
            out = a * 2
            out.t_()
            return out, out * b

        def check_output(outputs, _inputs):
            out, product = outputs
            out.mul_(3)
            with self.assertRaisesRegex(
                RuntimeError, "modified by an inplace operation"
            ):
                product.sum().backward()

        a = torch.randn(2, 4, requires_grad=True)
        b = torch.randn(4, 2, requires_grad=True)
        self.verify_aot_autograd(f, [a, b], check_output=check_output)

    def test_output_aliases_intermediate_inplace_view_with_detach(self):
        def f(a):
            out = torch.mul(a, 3)
            out.t_()
            out.detach_()
            return out, a + 1

        def check_output(outputs, inputs):
            out, _ = outputs
            (x,) = inputs
            self.assertFalse(out._is_view())
            self.assertFalse(out.requires_grad)
            out.mul_(x.t())
            self.assertTrue(out.requires_grad)

        inp = [torch.ones(2, 4, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(2, 4, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(
            f, inp, test_mutation=True, check_output=check_output
        )
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3)
    t = torch.ops.aten.t.default(mul);  mul = None
    add = torch.ops.aten.add.Tensor(primals_1, 1);  primals_1 = None
    return (t, add)""",
        )

    def test_output_aliases_intermediate_inplace_view_and_view(self):
        def f(a):
            out = torch.mul(a, 3)
            out_view = out.unsqueeze(0)
            out.t_()
            out_view2 = out.unsqueeze(0)
            return out_view, out, out_view2

        inp = [torch.ones(2, 4, requires_grad=True)]  # noqa: F841

        # TODO: fix this test.
        # See <github issue link>
        # self.verify_aot_autograd(f, inp, test_mutation=True)

    def test_output_aliases_intermediate_multiple_mixed(self):
        def f(a):
            out1 = torch.mul(a, 3)
            out2 = torch.mul(a, 4)
            # AOTAutograd should manually generate these two output views in the epilogue.
            return out1.view(-1), out2.transpose(1, 0), out1.transpose(1, 0)

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3)
    mul_1 = torch.ops.aten.mul.Tensor(primals_1, 4);  primals_1 = None
    view = torch.ops.aten.view.default(mul, [-1])
    transpose = torch.ops.aten.transpose.int(mul_1, 1, 0);  mul_1 = None
    transpose_1 = torch.ops.aten.transpose.int(mul, 1, 0)
    return (view, transpose, transpose_1, mul)""",
        )

    def test_output_input_view_created_under_no_grad(self):
        def f(x):
            with torch.no_grad():
                view = x[1:]
            return view, x[1:], x * 2

        x = torch.arange(1.0, 5.0, requires_grad=True)
        view, grad_view, y = torch.compile(f, backend="aot_eager", fullgraph=True)(x)
        self.assertTrue(view.requires_grad)
        self.assertTrue(view.is_leaf)
        self.assertIsNone(view.grad_fn)
        self.assertIs(view._base, x)

        (view.sum() + grad_view.sum() + y.sum()).backward()
        self.assertEqual(x.grad, torch.tensor([2.0, 3.0, 3.0, 3.0]))

    @parametrize("return_base", [False, True])
    def test_intermediate_views_created_under_no_grad(self, return_base):
        def f(x):
            y = x * 2
            with torch.no_grad():
                first = y[1:]
                second = y[:-1]
            return first, second, y if return_base else y[:1]

        def run(fn):
            x = torch.arange(1.0, 5.0, requires_grad=True)
            first, second, grad_out = fn(x)
            self.assertIsNone(first.grad_fn)
            self.assertIsNone(second.grad_fn)
            self.assertTrue(first.requires_grad)
            self.assertTrue(second.requires_grad)
            self.assertIs(first._base, second._base)
            self.assertIs(first._base, grad_out if return_base else grad_out._base)
            (first.sum() + second.sum() + grad_out.sum()).backward()
            return first, second, grad_out, x.grad

        expected = run(f)
        compiled = torch.compile(f, backend="aot_eager", fullgraph=True)
        self.assertEqual(run(compiled), expected)

    def test_input_view_replay_after_no_grad_first_call(self):
        compiled = aot_function(lambda x: x.t(), nop)
        x = torch.randn(2, 3, requires_grad=True)
        with torch.no_grad():
            compiled(x)
        with torch.enable_grad():
            compiled(x).sum().backward()
        self.assertEqual(x.grad, torch.ones_like(x))

    def test_output_all_alias_types(self):
        # There are 3 types of aliasing that require us to return metadata in the compiled fw:
        # (1) outputs that are views of inputs
        # (2) outputs that are views of intermediates
        # (3) inputs that get metadata mutations
        # test all 3 of them here
        def f(a):
            a.transpose_(1, 0)
            tmp = a.mul(2)
            return tmp.squeeze(), tmp.transpose(1, 0), a.unsqueeze(0)

        def inp_callable(req_grad):
            x = torch.ones(1, 2, 4, requires_grad=req_grad).clone()
            return [(x,), (x,)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        # TODO: make this test run with dynamic shapes so it is more meaningful
        # metadata output order: (a_updated_meta, out1_meta, out2_meta, out3_meta)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    view = torch.ops.aten.view.default(primals_1, [1, 2, 4]);  primals_1 = None
    transpose = torch.ops.aten.transpose.int(view, 1, 0);  view = None
    mul = torch.ops.aten.mul.Tensor(transpose, 2)
    squeeze = torch.ops.aten.squeeze.default(mul)
    transpose_1 = torch.ops.aten.transpose.int(mul, 1, 0)
    unsqueeze = torch.ops.aten.unsqueeze.default(transpose, 0)
    return (transpose, squeeze, transpose_1, unsqueeze, mul)""",
        )

    @parametrize("req_grad", [False, True])
    def test_subclass_metadata_mutation(self, req_grad):
        def f(a):
            a.transpose_(1, 0)
            tmp = a.mul(2)
            return tmp.transpose(1, 0)

        def inp_callable(req_grad):
            x = torch.ones(1, 2, 4, requires_grad=req_grad).clone()
            return [(x,), (x,)]

        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=req_grad),
            test_mutation=True,
            make_inputs_subclasses=True,
        )

    def test_subclass_metadata_mutation_aot_function_metadata(self):
        def f(a):
            a.transpose_(1, 0)
            tmp = a.mul(2)
            return tmp.transpose(1, 0)

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            decompositions=None,
            keep_inference_input_mutations=True,
            dynamic=False,
        )

        with TwoTensorMode():
            ref_inp = torch.ones(1, 2, 4).clone()
        with TwoTensorMode():
            test_inp = torch.ones(1, 2, 4).clone()

        ref_out = f(ref_inp)
        test_out = compiled_f(test_inp)

        self.assertEqual(test_inp, ref_inp)
        self.assertEqual(test_out, ref_out)
        self.assertTensorMetadataEqual(test_inp, ref_inp)
        self.assertTensorMetadataEqual(test_out, ref_out)

    @parametrize("req_grad", [False, True])
    @skipIfDynamoInput("Dynamo fails to fakeify non-contiguous TwoTensor inputs")
    def test_subclass_metadata_mutation_noncontiguous_input(self, req_grad):
        def f(a):
            a.transpose_(1, 0)
            tmp = a.mul(2)
            return tmp.transpose(1, 0)

        def inp_callable(req_grad):
            x = torch.ones(2, 4, requires_grad=req_grad).clone()[:, ::2]
            return [(x,), (x,)]

        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=req_grad),
            test_mutation=True,
            make_inputs_subclasses=True,
        )

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            decompositions=None,
            keep_inference_input_mutations=True,
            dynamic=False,
        )
        with TwoTensorMode():
            ref_inp = torch.ones(2, 4, requires_grad=req_grad).clone()[:, ::2]
        with TwoTensorMode():
            test_inp = torch.ones(2, 4, requires_grad=req_grad).clone()[:, ::2]

        ref_out = f(ref_inp)
        test_out = compiled_f(test_inp)

        self.assertEqual(test_inp, ref_inp)
        self.assertEqual(test_out, ref_out)
        self.assertTensorMetadataEqual(test_inp, ref_inp)
        self.assertTensorMetadataEqual(test_out, ref_out)

    def test_input_data_and_metadata_mutation(self):
        def f(a):
            a.t_()
            a[0].mul_(2)
            return a.view(a.shape)

        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=True)]
        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    t = torch.ops.aten.t.default(clone)
    select = torch.ops.aten.select.int(t, 0, 0);  t = None
    mul = torch.ops.aten.mul.Tensor(select, 2);  select = None
    t_1 = torch.ops.aten.t.default(clone);  clone = None
    select_scatter = torch.ops.aten.select_scatter.default(t_1, mul, 0, 0);  t_1 = mul = None
    t_2 = torch.ops.aten.t.default(select_scatter);  select_scatter = None
    t_4 = torch.ops.aten.t.default(t_2)
    t_6 = torch.ops.aten.t.default(t_2);  t_2 = None
    view_1 = torch.ops.aten.view.default(t_6, [3, 3]);  t_6 = None
    return (t_4, view_1)""",
        )

    def test_view_and_inplace_view(self):
        def f(a, b):
            a.t_()
            return b.view(b.shape), a.view(a.shape)

        def create_inp(req_grad):
            return [
                torch.ones(3, 3, requires_grad=req_grad),
                torch.ones(3, 3, requires_grad=req_grad),
            ]

        self.verify_aot_autograd(f, create_inp(False), test_mutation=True)
        fw_graph = self.verify_aot_autograd(f, create_inp(True), test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    t = torch.ops.aten.t.default(arg0_1);  arg0_1 = None
    view = torch.ops.aten.view.default(arg1_1, [3, 3]);  arg1_1 = None
    view_1 = torch.ops.aten.view.default(t, [3, 3])
    return (t, view, view_1)""",
        )

    def test_view_detach(self):
        def f(a):
            tmp = a.detach()
            a.mul_(2)
            return a, tmp

        inp = [torch.ones(3, 3, requires_grad=True)]
        self.verify_aot_autograd(f, inp, test_mutation=True)
        inp = [torch.ones(3, 3, requires_grad=False)]
        self.verify_aot_autograd(f, inp, test_mutation=True)

    def test_input_inplace_requires_grad_true(self):
        def f(a, b):
            a.requires_grad_(True)
            return a.mul(3), b.mul(4)

        inp = [
            # First inp doesn't require grad, but we switch it on
            torch.ones(3, 3, requires_grad=False),
            torch.ones(3, 3, requires_grad=True),
        ]

        fw_graph = self.verify_aot_autograd(f, inp, test_mutation=True)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2):
    mul = torch.ops.aten.mul.Tensor(primals_1, 3);  primals_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(primals_2, 4);  primals_2 = None
    return (mul, mul_1)""",
        )

    # This is a torture test:
    # a and b get turned into a synthetic base in the compiled graph
    # One gets a data mutation, the other gets a metadata mutation.
    # We need to make sure that the metadata mutation gets propagated
    # back to the original input.
    @skipIfDynamoInput("Dynamo removes runtime error")
    def test_input_data_and_metadata_mutation_aliases_other_input(self):
        # a and b are aliased
        def f(a, b):
            a.mul_(2)
            b.t_()
            return a.mul(b)

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            # Note: in our test, the add() is important because we need the graph inputs to be non-leaves so we can mutate them.
            x = base.add(1)
            inp1 = x[0]
            inp2 = x[0]
            return [base], [inp1, inp2]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        with self.assertRaisesRegex(
            RuntimeError,
            "Encountered aliased inputs that are mutated in the graph, but",
        ):
            self.verify_aot_autograd(
                f,
                partial(inp_callable, req_grad=False),
                test_mutation=True,
                make_inputs_subclasses=True,
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "Encountered aliased inputs that are mutated in the graph, but",
        ):
            self.verify_aot_autograd(
                f,
                partial(inp_callable, req_grad=True),
                test_mutation=True,
                make_inputs_subclasses=True,
            )

    # https://github.com/pytorch/pytorch/issues/106456
    def test_input_mutation_noncontiguous(self):
        def f(a):
            a.mul_(2)
            return a + 1

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            x = base.add(1)
            # create a non-contiguous view to pass as an input to the compiler
            inp = x[:, 0]
            return [base], [inp]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=False),
            test_mutation=True,
            make_inputs_subclasses=True,
        )
        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=True),
            test_mutation=True,
            make_inputs_subclasses=True,
        )

    def test_backward_mutation_data(self):
        class BwMutation(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.clone()

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                # bw mutation
                x.mul_(2)
                return grad_output.clone()

        def f(a, b):
            out = BwMutation.apply(b)
            return a * out

        inp_no_grad = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=False),
        ]

        # Mutation on buffer that does not require grad during the backward is allowed
        self.verify_aot_autograd(f, inp_no_grad, test_mutation=True)

        inp_grad = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=True),
        ]
        self.verify_aot_autograd(f, inp_grad, test_mutation=True)

    def test_fw_bw_mutation_no_functionalization1(self):
        class FwBwMutation(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                # input mutation
                torch._foreach_mul_([b], [2])
                x = b + 1
                # intermediate mutation
                torch._foreach_mul_([x], [3])
                ctx.save_for_backward(x)
                return x * a

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                # bw mutation
                torch._foreach_mul_([x], [4])
                return grad_output * x, grad_output * x

        def f(a, b):
            return FwBwMutation.apply(a, b).sin_().clone()

        inps = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=False),
        ]
        inps_ref = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=False),
        ]

        fw_graph = [None]
        bw_graph = [None]

        def fw_compiler(gm, example_inputs):
            fw_graph[0] = gm
            return gm

        def bw_compiler(gm, example_inputs):
            bw_graph[0] = gm
            return gm

        compiled_f = compiled_function(
            f,
            fw_compiler,
            bw_compiler,
            dynamic=False,
            partition_fn=default_partition,
            keep_inference_input_mutations=True,
            disable_functionalization=True,
        )

        out_ref = f(*inps_ref)
        out = compiled_f(*inps)
        self.assertEqual(out, out_ref)

        out_ref.sum().backward()
        out.sum().backward()
        self.assertEqual(inps_ref[0].grad, inps[0].grad)

        # important bit: there are 2 mutations in the fw
        self.assertExpectedInline(
            fw_graph[0].code.strip(),
            """\
def forward(self, primals_1, primals_2):
    _foreach_mul_ = torch.ops.aten._foreach_mul_.ScalarList([primals_2], [2]);  _foreach_mul_ = None
    add = torch.ops.aten.add.Tensor(primals_2, 1);  primals_2 = None
    _foreach_mul__1 = torch.ops.aten._foreach_mul_.ScalarList([add], [3]);  _foreach_mul__1 = None
    mul = torch.ops.aten.mul.Tensor(add, primals_1);  primals_1 = None
    clone = torch.ops.aten.clone.default(mul)
    sin_ = torch.ops.aten.sin_.default(mul);  mul = None
    clone_1 = torch.ops.aten.clone.default(sin_);  sin_ = None
    return (clone_1, add, clone)""",
        )

        # important bit: there is 1 mutation in the bw
        self.assertExpectedInline(
            bw_graph[0].code.strip(),
            """\
def forward(self, add, clone, tangents_1):
    cos = torch.ops.aten.cos.default(clone);  clone = None
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, cos);  tangents_1 = cos = None
    _foreach_mul__2 = torch.ops.aten._foreach_mul_.ScalarList([add], [4]);  _foreach_mul__2 = None
    mul_2 = torch.ops.aten.mul.Tensor(mul_1, add);  mul_1 = add = None
    return (mul_2, None)""",
        )

    def test_fw_bw_mutation_no_functionalization2(self):
        class FwBwMutation(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                # input mutation
                torch._foreach_mul_([x], [2])
                x = x + 1
                # intermediate mutation
                torch._foreach_mul_([x], [3])
                ctx.save_for_backward(x)
                return x

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                # bw mutation
                torch._foreach_mul_([x], [4])
                return grad_output * x

        def f(a, b):
            out = FwBwMutation.apply(b)
            return out * a

        inps = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=False),
        ]
        inps_ref = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=False),
        ]

        fw_graph = [None]
        bw_graph = [None]

        def fw_compiler(gm, example_inputs):
            fw_graph[0] = gm
            return gm

        def bw_compiler(gm, example_inputs):
            bw_graph[0] = gm
            return gm

        compiled_f = compiled_function(
            f,
            fw_compiler,
            bw_compiler,
            dynamic=False,
            partition_fn=default_partition,
            keep_inference_input_mutations=True,
            disable_functionalization=True,
        )

        out_ref = f(*inps_ref)
        out = compiled_f(*inps)
        self.assertEqual(out, out_ref)

        out_ref.sum().backward()
        out.sum().backward()
        self.assertEqual(inps_ref[0].grad, inps[0].grad)

        # important bit: there are 2 mutations in the fw
        # (the mutation on an activation doesn't get moved to bw)
        self.assertExpectedInline(
            fw_graph[0].code.strip(),
            """\
def forward(self, primals_1, primals_2):
    _foreach_mul_ = torch.ops.aten._foreach_mul_.ScalarList([primals_2], [2]);  _foreach_mul_ = None
    add = torch.ops.aten.add.Tensor(primals_2, 1);  primals_2 = None
    _foreach_mul__1 = torch.ops.aten._foreach_mul_.ScalarList([add], [3]);  _foreach_mul__1 = None
    mul = torch.ops.aten.mul.Tensor(add, primals_1);  primals_1 = None
    return (mul, add)""",
        )

        self.assertExpectedInline(
            bw_graph[0].code.strip(),
            """\
def forward(self, add, tangents_1):
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, add);  tangents_1 = add = None
    return (mul_1, None)""",
        )

    # def test_backward_mutation_metadata(self):
    #     class BwMutation(torch.autograd.Function):
    #         @staticmethod
    #         def forward(ctx, a, b):
    #             ctx.save_for_backward(b)
    #             return a.clone(), b.clone()

    #         @staticmethod
    #         def backward(ctx, grad_a, grad_b):
    #             (b,) = ctx.saved_tensors
    #             # bw metadata mutation
    #             b.transpose_(1, 0)
    #             return grad_a.clone(), grad_b.clone()

    #     def f(a, b):
    #         a_, b_ = BwMutation.apply(a, b)
    #         out = a_ * b_
    #         return out

    #     inp_no_grad = [
    #         torch.ones(3, 3, requires_grad=True),
    #         torch.ones(3, 3, requires_grad=False),
    #     ]

    #     with self.assertRaisesRegex(
    #         AssertionError, "input that had its metadata mutated in the backward"
    #     ):
    #         self.verify_aot_autograd(f, inp_no_grad, test_mutation=True)

    def test_backward_mutation_on_grad_out(self):
        class BwMutation(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad_output):
                grad_output.mul_(2)
                return grad_output.clone()

        def f(a, b):
            tmp = a * b
            out = BwMutation.apply(tmp)
            return out

        inp_grad = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=True),
        ]
        inp_grad_ref = [
            torch.ones(3, 3, requires_grad=True),
            torch.ones(3, 3, requires_grad=True),
        ]

        f_compiled = aot_function(f, nop)
        out = f_compiled(*inp_grad)
        out.mul(2).sum().backward()
        out_ref = f(*inp_grad_ref)
        out_ref.mul(2).sum().backward()
        self.assertEqual(inp_grad[0].grad, inp_grad_ref[0].grad)
        self.assertEqual(inp_grad[1].grad, inp_grad_ref[1].grad)

    def test_backward_mutation_forward_inputs(self):
        @torch.library.custom_op("_test::_clone", mutates_args={})
        def f(x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
            return x.clone()

        def f_fake(x, x1):
            return torch.empty_like(x)

        def backward(ctx, grad):
            with torch.no_grad():
                ctx.x1.zero_()
            return grad * 2, None

        def setup_context(ctx, inputs, output):
            (x, x1) = inputs
            ctx.x = x
            ctx.x1 = x1

        f.register_fake(f_fake)
        f.register_autograd(backward, setup_context=setup_context)

        def fn(x: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
            x2.mul_(5)
            return torch.ops._test._clone(x, x1) + x2

        inp_x, inp_x1, inp_x2 = (
            torch.randn(3, requires_grad=True),
            torch.randn(3, requires_grad=False),
            torch.randn(3, requires_grad=False),
        )

        ref_x, ref_x1, ref_x2 = inp_x.clone(), inp_x1.clone(), inp_x2.clone()
        ref_y = fn(ref_x, ref_x1, ref_x2)

        compiled_f = aot_function(fn, nop, keep_inference_input_mutations=True)

        x, x1, x2 = inp_x.clone(), inp_x1.clone(), inp_x2.clone()
        y = compiled_f(x, x1, x2)

        # Verify mutation in forward applied and mutation in backward is not in forward
        self.assertEqual(ref_x, x)
        self.assertEqual(ref_x1, x1)
        self.assertEqual(ref_x2, x2)
        self.assertEqual(ref_y, y)

        ref_y.sum().backward()
        y.sum().backward()

        # Verify mutations in backward applied
        self.assertEqual(ref_x, x)
        self.assertEqual(ref_x1, x1)
        self.assertEqual(ref_x2, x2)
        self.assertEqual(ref_y, y)

        self.assertEqual(ref_x.grad, x.grad)
        self.assertEqual(ref_x1.grad, x1.grad)
        self.assertEqual(ref_x2.grad, x2.grad)

    def test_backward_mutation_forward_inputs_create_graph(self):
        @torch.library.custom_op("_test::_clone_create_graph", mutates_args={})
        def f(x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
            return x.clone()

        def f_fake(x, x1):
            return torch.empty_like(x)

        def backward(ctx, grad):
            with torch.no_grad():
                ctx.x1.zero_()
            return grad * 2, None

        def setup_context(ctx, inputs, output):
            (x, x1) = inputs
            ctx.x = x
            ctx.x1 = x1

        f.register_fake(f_fake)
        f.register_autograd(backward, setup_context=setup_context)

        def fn(x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
            return torch.ops._test._clone_create_graph(x, x1)

        inp_x, inp_x1 = (
            torch.randn(3, requires_grad=True),
            torch.randn(3, requires_grad=True),
        )

        ref_x, ref_x1 = inp_x.clone(), inp_x1.clone()
        ref_y = f(ref_x, ref_x1)
        ref_y.sum().backward()
        x, x1 = inp_x.clone(), inp_x1.clone()
        compiled_f = aot_function(fn, nop)
        y = compiled_f(x, x1)
        loss = y.sum()
        with self.assertRaisesRegex(
            RuntimeError,
            "aot_autograd does not support input mutations with requires_grad in backward for create_graph=True",
        ):
            torch.autograd.grad(loss, inp_x, create_graph=True)
        # Not checking equality of ref and x as Exception is expected

    # With the tokens unlifted, the forward graph has no token placeholder.
    @functorch_config.patch(unlift_effect_tokens=False)
    def test_backward_mutation_saved_input_effect_tokens(self):
        # The forward saves the caller's buf, found by its index in the runtime
        # args, which leave out the effect token of torch.linalg.inv.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf):
                ctx.save_for_backward(buf)
                return x * 2 + buf.sum()

            @staticmethod
            def backward(ctx, grad):
                (buf,) = ctx.saved_tensors
                buf.add_(1)
                return grad * 2, None

        def fn(m, x, buf):
            return Fn.apply(x, buf) + torch.linalg.inv(m).sum()

        def make_inputs():
            x = torch.ones(4, requires_grad=True)
            return torch.eye(2) * 2, x, torch.zeros(4)

        fw_graphs = []

        def fw_compiler(gm, example_inputs):
            fw_graphs.append(gm)
            return make_boxed_func(gm)

        compiled_fn = aot_function(fn, fw_compiler=fw_compiler, bw_compiler=nop)
        ref_args, args = make_inputs(), make_inputs()
        fn(*ref_args).sum().backward()
        compiled_fn(*args).sum().backward()
        self.assertEqual(ref_args, args)
        self.assertEqual(ref_args[1].grad, args[1].grad)
        with_effects = fw_graphs[0].graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.with_effects
        )
        self.assertTrue(with_effects)

    @parametrize("buf_last", [False, True])
    def test_backward_mutation_saved_input_after_subclass_input(self, buf_last):
        # The forward graph's inputs are the unwrapped TwoTensor, while the
        # caller's buf is found among the forward's args, where it is still
        # wrapped.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf):
                ctx.save_for_backward(buf)
                return x * 2 + buf.sum()

            @staticmethod
            def backward(ctx, grad):
                (buf,) = ctx.saved_tensors
                buf.add_(1)
                return grad * 2, None

        def fn(*args):
            tt, buf, c = (args[0], args[2], args[1]) if buf_last else args
            return Fn.apply(tt, buf).sum() + c.sum()

        def make_inputs():
            tt = TwoTensor(torch.ones(4), torch.ones(4)).requires_grad_()
            buf, c = torch.zeros(4), torch.full((4,), 5.0)
            return (tt, c, buf) if buf_last else (tt, buf, c)

        compiled_fn = aot_function(fn, nop)
        ref_args, args = make_inputs(), make_inputs()
        fn(*ref_args).backward()
        compiled_fn(*args).backward()
        self.assertEqual(ref_args[1:], args[1:])
        self.assertEqual(ref_args[0].grad, args[0].grad)

    def test_backward_mutation_saved_input_recorded(self):
        # Without cudagraphs the forward saves the same tensor either way, so
        # check the metadata that makes it save the caller's buf.
        from torch._dynamo.backends.common import aot_autograd

        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf):
                ctx.save_for_backward(buf)
                return x * 2 + buf.sum()

            @staticmethod
            def backward(ctx, grad):
                (buf,) = ctx.saved_tensors
                buf.add_(1)
                return grad * 2, None

        def fn(x, buf):
            return Fn.apply(x, buf)

        recorded = []

        def fw_compiler(gm, example_inputs):
            metadata = torch._guards.TracingContext.get().fw_metadata
            recorded.append(dict(metadata.saved_tensor_inputs_mutated_in_bw))
            return gm

        backend = aot_autograd(fw_compiler=fw_compiler, bw_compiler=lambda gm, _: gm)
        x = torch.ones(4, requires_grad=True)
        torch.compile(fn, backend=backend)(x, torch.zeros(4)).sum().backward()
        # buf is the only saved tensor, and the second arg.
        self.assertEqual(recorded, [{0: 1}])

    @functorch_config.patch(debug_assert=True)
    @parametrize("keep_input_mutations", [False, True])
    @parametrize("update_uses_grad", [False, True])
    @parametrize("base_requires_grad", [False, True])
    def test_backward_mutation_aliased_inputs(
        self, keep_input_mutations, update_uses_grad, base_requires_grad
    ):
        # buf is mutated only in the backward and y aliases it, so they are
        # merged into a synthetic base. The mutation must stay in the backward.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf, y):
                ctx.save_for_backward(buf, y)
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                buf, y = ctx.saved_tensors
                before = y.clone()
                buf.add_(grad if update_uses_grad else 1)
                return grad * 2 + (y - before), None, None

        def fn(x, buf, y):
            return Fn.apply(x, buf, y)

        def make_inputs():
            x = torch.ones(4, requires_grad=True)
            buf = torch.zeros(4, requires_grad=base_requires_grad) * 1
            return x, buf, buf.view(-1)

        compiled_fn = aot_function(
            fn, nop, keep_inference_input_mutations=keep_input_mutations
        )
        ref_args, args = make_inputs(), make_inputs()
        counters.clear()
        ref_out, out = fn(*ref_args), compiled_fn(*args)
        self.assertEqual(counters["aot_autograd"]["backward_mutation_retrace"], 1)
        self.assertEqual(ref_out, out)
        self.assertEqual(ref_args, args)
        ref_out.sum().backward()
        out.sum().backward()
        self.assertEqual(ref_args, args)
        self.assertEqual(ref_args[0].grad, args[0].grad)

        args = make_inputs()
        with self.assertRaisesRegex(
            RuntimeError,
            "aot_autograd does not support input mutations with requires_grad in backward for create_graph=True",
        ):
            torch.autograd.grad(compiled_fn(*args).sum(), args[0], create_graph=True)

    @functorch_config.patch(debug_assert=True)
    @parametrize(
        "aliasing",
        ["leaf_and_view", "detach", "dtype_view", "duplicate", "duplicate_mutated"],
    )
    def test_backward_mutation_aliased_inputs_no_synthetic_base(self, aliasing):
        # These aliased inputs can't be merged into a synthetic base, so when
        # one is mutated only in the backward they stay separate inputs. That is
        # correct here because no alias is read after the mutation.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf, y):
                ctx.save_for_backward(y if aliasing == "duplicate_mutated" else buf)
                return x * 2 + y.sum()

            @staticmethod
            def backward(ctx, grad):
                (mutated,) = ctx.saved_tensors
                mutated.add_(1)
                return grad * 2, None, None

        def fn(x, buf, y):
            return Fn.apply(x, buf, y)

        def make_inputs():
            x = torch.ones(4, requires_grad=True)
            buf = torch.zeros(4, requires_grad=aliasing == "leaf_and_view")
            if aliasing == "leaf_and_view":
                y = buf.view(-1)
            elif aliasing == "detach":
                y = buf.detach()
            elif aliasing == "dtype_view":
                y = buf.view(torch.int32)
            else:
                y = buf
            return x, buf, y

        compiled_fn = aot_function(fn, nop)
        ref_args, args = make_inputs(), make_inputs()
        counters.clear()
        ref_out, out = fn(*ref_args), compiled_fn(*args)
        # A retrace would trace the same graph, so it is skipped.
        self.assertEqual(counters["aot_autograd"]["backward_mutation_retrace"], 0)
        self.assertEqual(ref_out, out)
        self.assertEqual(ref_args, args)
        ref_out.sum().backward()
        out.sum().backward()
        self.assertEqual(ref_args, args)
        self.assertEqual([a.grad for a in ref_args[:2]], [a.grad for a in args[:2]])

    @functorch_config.patch(debug_assert=True)
    def test_backward_mutation_aliased_inputs_requires_grad_view(self):
        # y requires grad but its base b doesn't, so y regenerated from a
        # synthetic base would lose its grad; b and y stay separate inputs.
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, b, y):
                ctx.save_for_backward(b)
                return y * 2

            @staticmethod
            def backward(ctx, grad):
                (b,) = ctx.saved_tensors
                b.add_(1)
                return None, grad * 2

        def fn(b, y):
            return Fn.apply(b, y)

        def make_inputs():
            b = torch.zeros(4)
            return b, b.view(-1).requires_grad_()

        compiled_fn = aot_function(fn, nop)
        ref_args, args = make_inputs(), make_inputs()
        ref_out, out = fn(*ref_args), compiled_fn(*args)
        self.assertEqual(ref_out, out)
        ref_out.sum().backward()
        out.sum().backward()
        self.assertEqual(ref_args, args)
        self.assertEqual(ref_args[1].grad, args[1].grad)

    def test_backward_mutation_aliased_inputs_with_forward_synthetic_base(self):
        # a and a_view get a synthetic base for the forward mutation, which
        # reorders the inputs that the joint trace reports buf's index in.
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

        def fn(x, a, a_view, buf, y):
            a.add_(1)
            return Fn.apply(x, buf, y) + a_view

        def make_inputs():
            a, buf = torch.zeros(4), torch.zeros(4)
            x = torch.ones(4, requires_grad=True)
            return x, a, a.view(-1), buf, buf.view(-1)

        compiled_fn = aot_function(fn, nop)
        ref_args, args = make_inputs(), make_inputs()
        ref_out, out = fn(*ref_args), compiled_fn(*args)
        self.assertEqual(ref_out, out)
        self.assertEqual(ref_args, args)
        ref_out.sum().backward()
        out.sum().backward()
        self.assertEqual(ref_args, args)
        self.assertEqual(ref_args[0].grad, args[0].grad)

    def test_backward_mutation_aliased_inputs_effect_tokens(self):
        # The synthetic base built for buf and y on the retrace has to keep the
        # effect token of torch.linalg.inv (aten::_linalg_check_errors).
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

        def fn(x, buf, y, m):
            return Fn.apply(x, buf, y) + torch.linalg.inv(m).sum()

        def make_inputs():
            buf = torch.zeros(4)
            x = torch.ones(4, requires_grad=True)
            return x, buf, buf.view(-1), torch.eye(2) * 2

        compiled_fn = aot_function(fn, nop)
        ref_args, args = make_inputs(), make_inputs()
        ref_out, out = fn(*ref_args), compiled_fn(*args)
        self.assertEqual(ref_out, out)
        ref_out.sum().backward()
        out.sum().backward()
        self.assertEqual(ref_args, args)
        self.assertEqual(ref_args[0].grad, args[0].grad)

    # Partially addresses https://github.com/pytorch/pytorch/issues/106457
    def test_input_mutation_false_aliasing(self):
        def f(a, b):
            a.mul_(3)
            b.mul_(2)
            return a.clone().view(-1) + b.clone().view(-1)

        # No overlap, contiguous
        def inp_callable1(req_grad):
            base = torch.ones(4, 4, requires_grad=req_grad)
            x = base.add(1)
            # create two views that share storage, but are actually non-overlapping
            a = x[0:2]
            b = x[2:4]
            return [base], [a, b]

        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable1, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable1, req_grad=True), test_mutation=True
        )
        self.verify_aot_autograd(
            f,
            partial(inp_callable1, req_grad=False),
            test_mutation=True,
            make_inputs_subclasses=True,
        )
        self.verify_aot_autograd(
            f,
            partial(inp_callable1, req_grad=True),
            test_mutation=True,
            make_inputs_subclasses=True,
        )

        # Important characteristic: the graph takes in 2 inputs!
        # That shows that we didn't try to run our complicated synthetic base logic,
        # because we successfully detected false aliasing across the two inputs.
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, arg0_1, arg1_1):
    mul = torch.ops.aten.mul.Tensor(arg0_1, 3);  arg0_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(arg1_1, 2);  arg1_1 = None
    clone = torch.ops.aten.clone.default(mul)
    view = torch.ops.aten.view.default(clone, [-1]);  clone = None
    clone_1 = torch.ops.aten.clone.default(mul_1)
    view_1 = torch.ops.aten.view.default(clone_1, [-1]);  clone_1 = None
    add = torch.ops.aten.add.Tensor(view, view_1);  view = view_1 = None
    return (mul, mul_1, add)""",
        )

        # No overlap, non-contiguous: first tensor ends before second tensor start
        def inp_callable2(req_grad):
            base = torch.ones(256, requires_grad=req_grad)
            x = base.add(1)
            a = x.as_strided((4, 4), (8, 1), storage_offset=0)
            b = x.as_strided((4, 4), (8, 1), storage_offset=28)
            return [base], [a, b]

        # No overlap, non-contiguous: tensors are perfectly interleaved
        def inp_callable3(req_grad):
            base = torch.ones(4, 4, requires_grad=req_grad)
            x = base.add(1)
            a = x[:, 0:2]
            b = x[:, 2:4]
            return [base], [a, b]

        # No overlap, non-contiguous
        def inp_callable4(req_grad):
            base = torch.ones(256, requires_grad=req_grad)
            x = base.add(1)
            a = x.as_strided((4, 4), (9, 1), storage_offset=0)
            b = x.as_strided((4, 4), (9, 1), storage_offset=22)
            return [base], [a, b]

        # No overlap, non-contiguous
        def inp_callable5(req_grad):
            base = torch.ones(256, requires_grad=req_grad)
            x = base.add(1)
            a = x.as_strided((4, 4), (9, 1), storage_offset=0)
            b = x.as_strided((4, 4), (9, 1), storage_offset=23)
            return [base], [a, b]

        # No overlap, non-contiguous
        def inp_callable6(req_grad):
            base = torch.ones(256, requires_grad=req_grad)
            x = base.add(1)
            # a's last element is at offset 195 (24 total elements)
            a = x.as_strided((2, 4, 3), (110, 24, 4), storage_offset=5)
            # b's first element is at offset 196: no overlap
            b = x[196 : 196 + a.numel()]
            return [base], [a, b]

        # overlap! non-contiguous
        def inp_callable_overlap1(req_grad):
            base = torch.ones(256, requires_grad=req_grad)
            x = base.add(1)
            a = x.as_strided((4, 4), (9, 1), storage_offset=0)
            b = x.as_strided((4, 4), (9, 1), storage_offset=24)
            return [base], [a, b]

        # overlap! non-contiguous
        def inp_callable_overlap2(req_grad):
            base = torch.ones(256, requires_grad=req_grad)
            x = base.add(1)
            a = x.as_strided((4, 4), (9, 1), storage_offset=0)
            b = x.as_strided((4, 4), (9, 1), storage_offset=25)
            return [base], [a, b]

        # overlap! non-contiguous
        def inp_callable_overlap3(req_grad):
            base = torch.ones(256, requires_grad=req_grad)
            x = base.add(1)
            # a's last element is at offset 195 (24 total elements)
            a = x.as_strided((2, 4, 3), (110, 24, 4), storage_offset=5)
            # b's first element is at offset 195: overlap!
            b = x[195 : 195 + a.numel()]
            return [base], [a, b]

        fw_graph2 = self.verify_aot_autograd(
            f, partial(inp_callable2, req_grad=False), test_mutation=True
        )
        fw_graph3 = self.verify_aot_autograd(
            f, partial(inp_callable3, req_grad=False), test_mutation=True
        )
        fw_graph4 = self.verify_aot_autograd(
            f, partial(inp_callable4, req_grad=False), test_mutation=True
        )
        fw_graph5 = self.verify_aot_autograd(
            f, partial(inp_callable5, req_grad=False), test_mutation=True
        )
        fw_graph6 = self.verify_aot_autograd(
            f, partial(inp_callable6, req_grad=False), test_mutation=True
        )

        fw_graph_overlap1 = self.verify_aot_autograd(
            f, partial(inp_callable_overlap2, req_grad=False), test_mutation=True
        )
        fw_graph_overlap2 = self.verify_aot_autograd(
            f, partial(inp_callable_overlap1, req_grad=False), test_mutation=True
        )

        # All non-overlap graphs should be the same since we detected false aliasing
        self.assertEqual(str(fw_graph.code), str(fw_graph2.code))
        self.assertEqual(str(fw_graph.code), str(fw_graph3.code))
        self.assertEqual(str(fw_graph.code), str(fw_graph4.code))
        self.assertEqual(str(fw_graph.code), str(fw_graph5.code))
        self.assertEqual(str(fw_graph.code), str(fw_graph6.code))

        # All overlap graphs should be the same since we detected real aliasing
        self.assertNotEqual(str(fw_graph.code), str(fw_graph_overlap1.code))
        self.assertNotEqual(str(fw_graph.code), str(fw_graph_overlap2.code))
        self.assertTrue("as_strided_scatter" in str(fw_graph_overlap1.code))
        self.assertTrue("as_strided_scatter" in str(fw_graph_overlap2.code))

    def _check_merge_view_inputs_error(self, fn, make_inputs, expected_error):
        """Compile fn with aot_eager, assert the error message from merge_view_inputs."""
        torch._dynamo.reset()
        try:
            torch.compile(fn, backend="aot_eager")(*make_inputs())
            self.fail("Expected BackendCompilerFailed")
        except torch._dynamo.exc.BackendCompilerFailed as e:
            self.assertExpectedInline(str(e.inner_exception), expected_error)

    def test_merge_view_inputs_error_non_differentiable_views(self):
        # Training mode (requires_grad) reaches site-1 in merge_view_inputs.
        def make_inputs():
            big = torch.randn(10, requires_grad=True)
            a = big[0:5]  # _base = big
            b = torch.empty(5)
            b.set_(big.untyped_storage(), 0, (5,), (1,))  # _base=None
            return [b, a]

        def fn(a, b):
            a.mul_(2)
            return a + b

        self._check_merge_view_inputs_error(
            fn,
            make_inputs,
            """aot_autograd() does not yet handle non-differentiable view input mutations. input 0 (a) and input 1 (b) share storage but are not differentiable views of each other.""",
        )

    def test_merge_view_inputs_error_different_bases(self):
        # Inference mode (no requires_grad) skips site-1, reaching site-2.
        def make_inputs():
            x = torch.randn(10)
            y = torch.randn(10)
            y.set_(x.untyped_storage(), 0, (10,), (1,))
            v1 = x[0:5]  # _base = x
            v2 = y[0:5]  # _base = y (different object, same storage)
            return [v1, v2]

        def fn(a, b):
            a.mul_(2)
            return a + b

        self._check_merge_view_inputs_error(
            fn,
            make_inputs,
            """aot_autograd() does not yet handle non-differentiable view input mutations. Aliased inputs share storage but have different autograd ._base tensors: input 0 (a) and input 1 (b) have ._base fields that point to different tensors.""",
        )

    def test_merge_view_inputs_error_mixed_base_states(self):
        # Inference mode (no requires_grad) skips site-1, reaching site-3.
        def make_inputs():
            x = torch.randn(10)
            v1 = x[0:5]  # _base = x
            v2 = torch.empty(5)
            v2.set_(x.untyped_storage(), 0, (5,), (1,))  # _base=None
            return [v1, v2]

        def fn(a, b):
            a.mul_(2)
            return a + b

        self._check_merge_view_inputs_error(
            fn,
            make_inputs,
            """aot_autograd() does not yet handle non-differentiable view input mutations. Aliased inputs share storage but have mixed autograd ._base states: ['input 0 (a)'] have ._base set, while ['input 1 (b)'] have ._base=None (and are not the synthetic base).""",
        )

    def test_output_aliases_multiple_inputs_get_correct_one(self):
        # a and b are aliased, but have different shapes
        # The first output should view off the first input, the 2nd output should view off the 2nd input
        def f(a, b):
            return a.view(a.shape), b.view(b.shape)

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            # Note: in our test, the add() is important because we need the graph inputs to be non-leaves so we can mutate them.
            x = base.mul(2)
            inp1 = x.view(-1)
            inp2 = x[0]
            return [base], [inp1, inp2]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=False),
            test_mutation=True,
            make_inputs_subclasses=True,
        )
        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=True),
            test_mutation=True,
            make_inputs_subclasses=True,
        )

    def test_input_mutation_aliases_other_input(self):
        def f(a, b):
            a.add_(1)
            return a + b

        def inp_callable(req_grad):
            base = torch.ones(4, 2, requires_grad=req_grad)
            # Note: in our test, the add() is important because we need the graph inputs to be non-leaves so we can mutate them.
            x = base.add(1)
            inp1 = x[0]
            inp2 = x[0]
            return [base], [inp1, inp2]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        # Important parts of the graph:
        # - the compiled graph takes in a base, and we generate a and b (the views) off of the base
        # - clone() is still in the graph, because we need to call grad() on the original (non-mutated) inputs
        # - We re-generate the views *after* the clone, to preserve view relationships.
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    as_strided = torch.ops.aten.as_strided.default(clone, [2], [1], 0)
    add = torch.ops.aten.add.Tensor(as_strided, 1);  as_strided = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(clone, add, [2], [1], 0);  clone = add = None
    as_strided_2 = torch.ops.aten.as_strided.default(as_strided_scatter, [2], [1], 0)
    as_strided_5 = torch.ops.aten.as_strided.default(as_strided_scatter, [2], [1], 0)
    add_1 = torch.ops.aten.add.Tensor(as_strided_2, as_strided_5);  as_strided_2 = as_strided_5 = None
    return (as_strided_scatter, add_1)""",
        )

    def test_input_mutation_aliases_other_input_effect_tokens(self):
        # torch.linalg.inv runs the effectful aten::_linalg_check_errors, so the
        # synthetic-base metadata has to keep the effect token.
        def f(a, b, m):
            a.add_(1)
            return a + b + torch.linalg.inv(m).sum()

        def inp_callable(req_grad):
            base = torch.ones(4, 2, requires_grad=req_grad)
            x = base.add(1)
            return [base], [x[0], x[0], torch.eye(2) * 2]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        # The graph threads an effect token and writes a and b back through
        # their synthetic base.
        targets = {n.target for n in fw_graph.graph.nodes}
        self.assertIn(torch.ops.higher_order.with_effects, targets)
        self.assertIn(torch.ops.aten.as_strided_scatter.default, targets)

    def test_input_mutation_aliases_other_input2(self):
        def f(a, b):
            a.add_(1)
            return a + b

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            x = base.add(1)
            inp1 = x[0]
            # Here, one of the aliased inputs is the base itself
            inp2 = x
            return [base], [inp1, inp2]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    as_strided = torch.ops.aten.as_strided.default(clone, [2], [1], 0)
    add = torch.ops.aten.add.Tensor(as_strided, 1);  as_strided = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(clone, add, [2], [1], 0);  clone = add = None
    as_strided_2 = torch.ops.aten.as_strided.default(as_strided_scatter, [2], [1], 0)
    as_strided_5 = torch.ops.aten.as_strided.default(as_strided_scatter, [2, 2], [2, 1], 0)
    add_1 = torch.ops.aten.add.Tensor(as_strided_2, as_strided_5);  as_strided_2 = as_strided_5 = None
    return (as_strided_scatter, add_1)""",
        )

    def test_input_mutation_aliases_other_input_no_grad(self):
        def f(a, b):
            with torch.no_grad():
                a.mul_(3)
            return b.square()

        def inp_callable(req_grad):
            x = torch.arange(1, 9, dtype=torch.float32, requires_grad=req_grad)
            base = x * 2
            a = base[:5]
            b = base[2:7]
            return [x], [a, b]

        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=False),
            test_mutation=True,
        )
        self.verify_aot_autograd(
            f,
            partial(inp_callable, req_grad=True),
            test_mutation=True,
        )

    # See https://github.com/pytorch/pytorch/issues/204433
    def test_input_mutation_multiple_aliases_mutated(self):
        def f(a, b):
            a.mul_(2)
            b.mul_(3)
            return a + b

        def inp_callable(req_grad):
            x = torch.arange(1, 9, dtype=torch.float32, requires_grad=req_grad)
            base = x * 2
            return [x], [base[:5], base[2:7]]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )

    # See https://github.com/pytorch/pytorch/issues/204433
    @skipIfDynamoInput("Dynamo fails to handle storage mutation next to synthetic base")
    def test_input_mutation_set_storage_next_to_synthetic_base(self):
        def f(a, b, c, d):
            with torch.no_grad():
                a.set_(b)
                b.mul_(2)
                c.mul_(2)
            return d.square() + a.sum()

        def inp_callable():
            a = torch.arange(4, dtype=torch.float32)
            b = torch.arange(4, dtype=torch.float32) + 1
            x = torch.arange(1, 9, dtype=torch.float32, requires_grad=True)
            base = x * 2
            return [a, b, x], [a, b, base[:5], base[2:7]]

        def run(fn):
            inputs, graph_inputs = inp_callable()
            out = fn(*graph_inputs)
            out.sum().backward()
            return out, inputs, inputs[-1].grad

        self.verify_aot_autograd(
            f, inp_callable, test_mutation=True, keep_inp_mutations=True
        )

    def test_input_mutation_aliases_and_output_alias(self):
        def f(a, b):
            # Here, we need to take care:that because and b are aliased
            # since a and b are aliased, we generate a view off of "updated b"
            a.add_(1)
            return b.view(b.shape)

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            x = base.add(1)
            return [base], [x.view(-1), x.view(-1)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    as_strided = torch.ops.aten.as_strided.default(clone, [4], [1], 0)
    add = torch.ops.aten.add.Tensor(as_strided, 1);  as_strided = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(clone, add, [4], [1], 0);  clone = add = None
    as_strided_9 = torch.ops.aten.as_strided.default(as_strided_scatter, [4], [1], 0)
    view_1 = torch.ops.aten.view.default(as_strided_9, [4]);  as_strided_9 = None
    return (as_strided_scatter, view_1)""",
        )

    @functorch_config.patch(view_replay_for_aliased_outputs=True)
    def test_input_mutation_aliases_offset_input_output_alias(self):
        # b is a view of a with a non-zero storage offset and a different shape.
        # Views of b that are returned must be regenerated relative to b (the
        # original input), not relative to the synthetic base: replaying b's
        # ViewMeta sequence on the base returned a[0] instead of b[0] and
        # asserted on a shape mismatch for b.view(-1). Views of a (which is
        # itself the synthetic base) are returned too.
        def f(a, b):
            a.add_(100)
            return a[0], a.view(-1), b[0], b.view(-1)

        def inp_callable(req_grad):
            base = torch.arange(24.0, requires_grad=req_grad).reshape(4, 6)
            x = base.add(1)
            return [base], [x, x[1:]]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )

    @functorch_config.patch(view_replay_for_aliased_outputs=True)
    def test_input_mutation_aliases_offset_input_output_alias_view_replay(self):
        # a is itself the synthetic base (b = a[1:]), so a's outputs must keep
        # view replay; dropping their ViewMeta sequences would make inductor
        # fall back to as_strided. b's outputs do take that fallback, so also
        # check the gradients through it.
        def f(a, b):
            a.add_(100)
            return a[0], a.view(-1), b[0], b.view(-1)

        def run(fn):
            leaf = torch.arange(24.0, requires_grad=True)
            x = leaf.reshape(4, 6).add(1)
            out = fn(x, x[1:])
            sum(o.sum() for o in out).backward()
            return out, x, leaf.grad

        ref_out, ref_x, ref_grad = run(f)
        out, x, grad = run(torch.compile(f, backend="inductor", fullgraph=True))
        self.assertEqual(ref_out, out)
        self.assertEqual(ref_x, x)
        self.assertEqual(ref_grad, grad)
        self.assertEqual(type(out[0].grad_fn).__name__, "SelectBackward0")
        self.assertEqual(type(out[1].grad_fn).__name__, "ViewBackward0")

    def test_input_aliased_with_mutation_output_alias(self):
        def f(a, b, c):
            # a and c alias
            c.mul_(2)
            # The main thing we're testing here is that
            # (1) We need to reconstruct c.view(-1) from the 3rd input to the forward
            # (2) But we need to be careful to do this *before* converting aliased inputs into synthetic bases.
            #     The original fw takes in 3 args, but the compiled fw takes in only 2 args.
            return b.add(1), c.view(-1)

        def inp_callable(req_grad):
            base1 = torch.ones(2, 2, requires_grad=req_grad)
            base2 = torch.ones(2, 2, requires_grad=req_grad)
            x = base1.add(1)
            y = base2.add(1)
            return [base1, base2], [x.view(-1), y, x.view(-1)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    as_strided_1 = torch.ops.aten.as_strided.default(clone, [4], [1], 0)
    mul = torch.ops.aten.mul.Tensor(as_strided_1, 2);  as_strided_1 = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(clone, mul, [4], [1], 0);  clone = mul = None
    add = torch.ops.aten.add.Tensor(primals_2, 1);  primals_2 = None
    as_strided_7 = torch.ops.aten.as_strided.default(as_strided_scatter, [4], [1], 0)
    view_1 = torch.ops.aten.view.default(as_strided_7, [-1]);  as_strided_7 = None
    return (as_strided_scatter, add, view_1)""",
        )

    def test_input_aliased_with_mutation_nontensor_interleaved(self):
        def f(a, scale, b):
            b.mul_(2)
            return a + scale

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            x = base.add(1)
            return [base], [x.view(-1), 3, x.view(-1)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )

    def test_input_aliased_with_mutation_multiple_nontensors(self):
        def f(a, scale, b, offset, c):
            c.mul_(2)
            return a + scale + offset

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            x = base.add(1)
            standalone = torch.ones(4, requires_grad=req_grad)
            y = standalone.add(1)
            return [base, standalone], [x.view(-1), 3, y, 5, x.view(-1)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )

    def test_input_metadata_mutation_aliases(self):
        def f(a, b):
            # a and b alias, and we do a metadata mutation on a
            # Since we're not mutating data, then b isn't affected at all.
            # We expect aot autograd to not bother with constructing a synthetic base.
            a.t_()
            return a + b

        def inp_callable(req_grad):
            base = torch.ones(2, 2, requires_grad=req_grad)
            x = base.add(1)
            return [base], [x.view(-1), x.view(-1)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        # Expectation: fwd() takes in 2 args, and we don't construct a synthetic base.
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2):
    t = torch.ops.aten.t.default(primals_1);  primals_1 = None
    add = torch.ops.aten.add.Tensor(t, primals_2);  t = primals_2 = None
    return (add,)""",
        )

    def test_input_mutation_aliases_and_none_require_gradients(self):
        def f(a, b, c):
            # a and b alias, but neither require gradients (so they don't have a _base)
            # aot autograd should construct the synthetic base from `torch.Tensor(a.storage())`
            a.mul_(2)
            return b + 1, c + 1

        def inp_callable(req_grad):
            base = torch.ones(2, 2)
            c_arg = torch.ones(2, 2, requires_grad=req_grad)
            x = base.add(1)
            return [base, c_arg], [x.view(-1), x.view(-1), c_arg]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )

        with self.assertRaisesRegex(
            RuntimeError, "is a tensor subclass. This is not supported today"
        ):
            self.verify_aot_autograd(
                f,
                partial(inp_callable, req_grad=False),
                test_mutation=True,
                make_inputs_subclasses=True,
            )

        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2):
    as_strided = torch.ops.aten.as_strided.default(primals_1, [4], [1], 0)
    mul = torch.ops.aten.mul.Tensor(as_strided, 2);  as_strided = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(primals_1, mul, [4], [1], 0);  primals_1 = mul = None
    as_strided_3 = torch.ops.aten.as_strided.default(as_strided_scatter, [4], [1], 0)
    add = torch.ops.aten.add.Tensor(as_strided_3, 1);  as_strided_3 = None
    add_1 = torch.ops.aten.add.Tensor(primals_2, 1);  primals_2 = None
    return (as_strided_scatter, add, add_1)""",
        )

    @skipIfDynamoInput("Fails with dynamo")
    def test_input_mutation_aliases_bases_out_of_order(self):
        # This tests our calling convention: if b and d are aliased, then the outer calling convention
        # that we send to the compiled forward becomes:
        # (b_d_base, a, c)
        # Importantly, even though a and c alias in our test, neither inputs are mutated,
        # So we don't need to do the base construction / deconstruction
        def f(a, b, c, d):
            b.add_(1)
            d.unsqueeze_(0)
            return a + c + d, b.view(-1)

        def inp_callable(req_grad):
            base1 = torch.ones(2, 2, requires_grad=req_grad)
            base2 = torch.ones(2, 2, requires_grad=req_grad)
            x1 = base1.add(1)
            x2 = base2.add(1)
            # a and c alias, b and d alias
            return [base1, base2], [x1.view(-1), x2.view(-1), x1.view(-1), x2.view(-1)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Encountered aliased inputs that are mutated in the graph",
        ):
            self.verify_aot_autograd(
                f,
                partial(inp_callable, req_grad=False),
                test_mutation=True,
                make_inputs_subclasses=True,
            )

        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        # 3 graph inputs: (b_d_base, a, c)
        # 2 returns: (b_updated, a+c+d)
        # (there are 2 original fw outs, but one is a view of b so it's not part of the graph)
        # (there are also 2 input mutations, but one is a metadata-only mutation so the compiled forward doesn't return it)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    as_strided = torch.ops.aten.as_strided.default(clone, [4], [1], 0)
    add = torch.ops.aten.add.Tensor(as_strided, 1);  as_strided = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(clone, add, [4], [1], 0);  clone = add = None
    as_strided_5 = torch.ops.aten.as_strided.default(as_strided_scatter, [4], [1], 0)
    unsqueeze = torch.ops.aten.unsqueeze.default(as_strided_5, 0);  as_strided_5 = None
    add_1 = torch.ops.aten.add.Tensor(primals_2, primals_3);  primals_2 = primals_3 = None
    add_2 = torch.ops.aten.add.Tensor(add_1, unsqueeze);  add_1 = None
    as_strided_14 = torch.ops.aten.as_strided.default(as_strided_scatter, [4], [1], 0)
    view_2 = torch.ops.aten.view.default(as_strided_14, [-1]);  as_strided_14 = None
    return (as_strided_scatter, add_2, view_2, unsqueeze)""",
        )

    def test_input_mutation_unsqueeze_view_of_base_input(self):
        # Regression test: when one input is the base tensor (._base is None)
        # and another is an unsqueeze view of it, returning the base as output
        # must be treated as alias_of_input (not is_input) in the synthetic
        # base calling convention.
        def f(a, b):
            b.add_(1)
            return a

        def inp_callable(req_grad):
            base = torch.ones(4, requires_grad=req_grad)
            x = base.add(1)
            return [base], [x, x.unsqueeze(0)]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )

    def test_input_mutation_alias_everything(self):
        # Mondo test that tests a combination of:
        # input is mutated, that aliases another input (so we make a synthetic base)
        # an output is an alias of another output
        # an output is an alias of an intermediate
        # a and c are aliased
        def f(a, b, c):
            c.mul_(2)  # mutates c
            b.t_()  # metadata mutate b
            tmp = a + c
            out1 = tmp.view(-1)
            out2 = b.t()
            out3 = out1.unsqueeze(0)
            # out1 and out3 are aliases of an intermediate, and alias each other!
            # out2 aliases an input, so we don't return it
            return out1, out2, out3

        def inp_callable(req_grad):
            base1 = torch.ones(2, 2, requires_grad=req_grad)
            base2 = torch.ones(2, 2, requires_grad=req_grad)
            # Note: in our test, the add() is important because we need the graph inputs to be non-leaves so we can mutate them.
            base1_ = base1.add(1)
            base2_ = base2.add(1)
            a = base1_.view(-1)
            b = base2_
            c = base1_.view(-1)
            return [base1, base2], [a, b, c]

        self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=False), test_mutation=True
        )
        fw_graph = self.verify_aot_autograd(
            f, partial(inp_callable, req_grad=True), test_mutation=True
        )
        # Expected:
        # - 2 inputs in the forward: synthetic_base_a_c, b
        # - 1 output in the forward: "tmp"
        #   out2 is an alias of an input, and will be generated off of b outside of the compiled fn
        #   out1 and out3 are aliases of tmp, that we generate outside of the compiled function
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1, primals_2):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    view = torch.ops.aten.view.default(primals_2, [2, 2]);  primals_2 = None
    as_strided_1 = torch.ops.aten.as_strided.default(clone, [4], [1], 0)
    mul = torch.ops.aten.mul.Tensor(as_strided_1, 2);  as_strided_1 = None
    as_strided_scatter = torch.ops.aten.as_strided_scatter.default(clone, mul, [4], [1], 0);  clone = mul = None
    as_strided_2 = torch.ops.aten.as_strided.default(as_strided_scatter, [4], [1], 0)
    t = torch.ops.aten.t.default(view);  view = None
    as_strided_5 = torch.ops.aten.as_strided.default(as_strided_scatter, [4], [1], 0)
    add = torch.ops.aten.add.Tensor(as_strided_5, as_strided_2);  as_strided_5 = as_strided_2 = None
    view_1 = torch.ops.aten.view.default(add, [-1])
    t_1 = torch.ops.aten.t.default(t)
    unsqueeze = torch.ops.aten.unsqueeze.default(view_1, 0)
    return (as_strided_scatter, t, view_1, t_1, unsqueeze, add)""",
        )

    def test_dynamic_shape_output_not_in_bw_graph(self):
        def f(x):
            return [x + 1, x.shape[0]]

        inp = torch.ones(5, requires_grad=True)
        bw_graph_cell = [None]
        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=partial(extract_graph, graph_cell=bw_graph_cell),
            decompositions={},
            keep_inference_input_mutations=False,
            dynamic=True,
        )
        out = compiled_f(inp)
        out[0].sum().backward()
        # The important bit: the forward fn returns 2 outputs,
        # but one of them is a symint so we should only see
        # 1 grad_output as an input to the backward graph.
        # (Otherwise, autograd will plumb a None as the value of the grad_output,
        # which causes inductor to complain).
        self.assertExpectedInline(
            bw_graph_cell[0].code.strip(),
            """\
def forward(self, tangents_1):
    return (tangents_1,)""",
        )

    def test_no_grad_input_output(self):
        def f(a, b):
            return a.cos(), b.cos(), a * b

        inp_thunks = [
            lambda: torch.randn(5, requires_grad=True),
            lambda: torch.randn(5, requires_grad=False),
        ]
        for inps in itertools.product(inp_thunks, repeat=2):
            inps = [i() for i in inps]
            self.verify_aot_autograd(f, inps)

    def test_some_output_requires_grad_input_doesnt(self):
        def f(a, b):
            a_view = a.view(-1)
            a_view.requires_grad_(True)
            return a_view

        inp = [torch.randn(3, 3), torch.randn(3, 3, requires_grad=True)]
        self.verify_aot_autograd(f, inp)

    def test_some_outputs_dont_require_grad_view(self):
        def f(a, b):
            return a.detach(), b

        inp = [
            torch.randn(3, 3, requires_grad=True),
            torch.randn(3, 3, requires_grad=True),
        ]
        self.verify_aot_autograd(f, inp)

    def test_some_outputs_dont_require_grad_non_view(self):
        def f(a, b):
            return a.add(1).detach(), b

        inp = [
            torch.randn(3, 3, requires_grad=True),
            torch.randn(3, 3, requires_grad=True),
        ]
        self.verify_aot_autograd(f, inp)

    def test_inner_grad(self):
        def foo(x):
            y = torch.exp(x)
            z = torch.autograd.grad(y, x)
            return z

        inps = [torch.randn((), requires_grad=True)]
        self.verify_aot_autograd(foo, inps)

    def test_grad_context(self):
        def foo(x):
            return x * 2

        inps = [torch.randn((), requires_grad=True)]
        graph_size = None

        def get_graph_size(fx_g, _):
            nonlocal graph_size
            graph_size = len(fx_g.graph.nodes)
            return fx_g

        f = aot_function(foo, nop, get_graph_size)
        with torch.set_grad_enabled(False):
            f(*inps)
        self.assertIsNone(graph_size)

        f = aot_function(foo, nop, get_graph_size)
        with torch.set_grad_enabled(True):
            out = f(*inps)
            self.assertIsNone(graph_size)
            out.sum().backward()
            self.assertTrue(graph_size > 2)

    def test_output_dict(self):
        def f(x):
            return {"a": x, "b": x}

        inp = [torch.randn(3, 3, requires_grad=True)]
        self.verify_aot_autograd(f, inp)

        def f(x, y):
            return {"a": x, "b": y + x}

        inp = [torch.randn(3, requires_grad=True), torch.randn(3)]
        self.verify_aot_autograd(f, inp)

        def f(x):
            new_d = {}
            for k in x:
                new_d[k] = x[k] * 2
            return new_d

        a = torch.randn(3, requires_grad=True)
        b = torch.randn(3, requires_grad=True)

        def inp_callable():
            inps = [{"a": a, "b": b}]
            return inps, inps

        self.verify_aot_autograd(f, inp_callable)

    def test_module(self):
        mod = nn.Sequential(nn.Linear(32, 32), nn.ReLU())
        compiled_mod = compiled_module(mod, nop, nop)
        inp = torch.randn(32, 32)
        ref_out = mod(inp)
        ref_out.sum().backward()
        ref_grads = sorted([(name, p.grad) for name, p in mod.named_parameters()])
        out = compiled_mod(inp)
        out.sum().backward()
        grads = sorted([(name, p.grad) for name, p in mod.named_parameters()])
        self.assertEqual((out, grads), (ref_out, ref_grads))

    def test_batchnorm(self):
        mod = compiled_module(nn.BatchNorm2d(4), nop, nop)
        x = torch.ones(1, 4, 2, 2)
        mod(x).sum().backward()

    def test_list_codegen(self):
        def list_nop(f, _):
            def g(inps):
                return f(*inps)

            g._boxed_call = True
            return g

        def f(a, b, c):
            return a.sin() * b.cos() * c.sin()

        f = aot_function(f, list_nop)
        inp = [torch.randn(5, requires_grad=True) for _ in range(3)]
        f(*inp).sum().backward()

    @patch("torch._functorch.aot_autograd.AOT_COUNTER", new_callable=itertools.count)
    def test_compilation_context(self, counter):
        def f(x):
            return x.sin().sin()

        count = []

        def compiler(fx_g, _):
            context = get_aot_compilation_context()
            count.append((context[0], len(fx_g.graph.nodes)))
            return fx_g

        f = aot_function(f, compiler)
        out = f(torch.randn(5, requires_grad=True))
        f = aot_function(f, compiler)
        f(torch.randn(5))
        out.sum().backward()
        self.assertExpectedInline(
            str(count),
            """[(['0_forward'], 4), (['1_inference'], 4), (['0_backward'], 8)]""",
        )

    def test_dupe_arg(self):
        def f(x, y):
            return x + y

        x = torch.randn(3, 3, requires_grad=True)
        self.verify_aot_autograd(f, [x, x])

    def test_dupe_arg_torture(self):
        def f(x, y):
            x.t_()
            y.unsqueeze_(0)
            return x + y

        x = torch.randn(3, 3, requires_grad=True).clone()
        self.verify_aot_autograd(f, [x, x])

    # See https://github.com/pytorch/pytorch/issues/100224
    def test_dupe_arg_returned_as_output(self):
        def f(a, b, a_):
            a[0].add_(1)
            return a_

        f_compiled = aot_function(f, nop)
        a = torch.ones(2)
        b = torch.ones(2)
        out_ref = f(a, b, a)

        a2 = torch.ones(2)
        b2 = torch.ones(2)
        out_test = f_compiled(a2, b2, a2)

        self.assertEqual(out_ref, out_test)
        self.assertEqual(a, a2)

    # See https://github.com/pytorch/pytorch/issues/191449
    def test_dupe_arg_with_no_grad_alias_of_output(self):
        # Duplicating and mutating an input routes metadata through
        # AOTDedupeWrapper, which remaps base_idx through add_dupe_map. Only
        # alias_of_input / is_input hold an input index there; a no-grad alias
        # of a user output holds a user-output index and must be left alone.
        # The leading outputs push that index past the input count, so remapping
        # it used to raise IndexError.
        def f(x, y):
            y.mul_(2)
            a, b, c = x + 1, x + 2, x + 3
            d = x + 4 + y
            return a, b, c, d, d.view(-1)

        f_compiled = aot_function(f, nop)
        x = torch.ones(4)
        out_ref = f(x, x)

        x2 = torch.ones(4)
        out_test = f_compiled(x2, x2)

        self.assertEqual(out_ref, out_test)
        self.assertEqual(x, x2)
        # Eager returns two distinct objects sharing storage, so the compiled
        # function must too, or an eager resize_() on the alias corrupts d.
        self.assertIsNot(out_test[3], out_test[4])
        self.assertEqual(out_test[3].data_ptr(), out_test[4].data_ptr())

    # See https://github.com/pytorch/pytorch/issues/191449
    def test_synthetic_base_with_no_grad_alias_of_output(self):
        # Overlapping aliased inputs plus a mutation build synthetic bases,
        # which remap base_idx through synthetic_base_info. As with dedup, only
        # alias_of_input / is_input hold an input index there.
        def f(x, y):
            y.mul_(2)
            a, b, c = x + 1, x + 2, x + 3
            d = x + 4 + y
            return a, b, c, d, d.view(-1)

        f_compiled = aot_function(f, nop)
        base = torch.ones(8)
        out_ref = f(base[0:6], base[2:8])

        base2 = torch.ones(8)
        out_test = f_compiled(base2[0:6], base2[2:8])

        self.assertEqual(out_ref, out_test)
        self.assertEqual(base, base2)
        self.assertIsNot(out_test[3], out_test[4])
        self.assertEqual(out_test[3].data_ptr(), out_test[4].data_ptr())

    @patch("torch._functorch.aot_autograd.AOT_COUNTER", new_callable=itertools.count)
    @patch("torch._functorch.config.debug_assert", True)
    def test_invalid_dupe_left_bias(self, counter):
        # This test checks that, just because only the first
        # argument did a metadata mutation, we still correctly
        # switch to strategy 2 (deduplicate)
        # See: https://github.com/pytorch/pytorch/pull/89896#discussion_r1036224447
        class F(torch.nn.Module):
            def forward(self, x, y):
                x.t_()
                return (x + y,)

        x = torch.randn(3, 3, requires_grad=True).clone()
        y = torch.randn(3, 3, requires_grad=True)
        self.verify_aot_autograd(F(), [x, x])

        fxx = aot_module_simplified(F(), (x, x), nop)
        self.assertExpectedRaisesInline(
            AssertionError,
            lambda: fxx(x, y),
            """At compilation time, graph 2 was compiled under the assumption that input 1 would be a duplicate of input 0, but at runtime this was not the case.  This indicates a guard bug in AOTAutograd or Dynamo, please file a bug to PyTorch.""",
        )

    @patch("torch._functorch.aot_autograd.AOT_COUNTER", new_callable=itertools.count)
    @patch("torch._functorch.config.debug_assert", True)
    def test_invalid_dupe(self, counter):
        self._test_invalid_dupe(counter, fake=False)

    # See Note: Dynamo recompilation guarding invalid grad for why this test exists
    @patch("torch._functorch.aot_autograd.AOT_COUNTER", new_callable=itertools.count)
    @patch("torch._functorch.config.debug_assert", True)
    def test_invalid_dupe_fake(self, counter):
        self._test_invalid_dupe(counter, fake=True)

    def _test_invalid_dupe(self, counter, fake):
        class F(torch.nn.Module):
            def forward(self, x, y):
                x.unsqueeze_(0)
                y.unsqueeze_(0)
                return (x + y,)

        x = torch.randn(3, 3, requires_grad=True).clone()
        y = torch.randn(3, 3, requires_grad=True).clone()

        if fake:
            shape_env = ShapeEnv()
            fake_mode = FakeTensorMode(shape_env=shape_env)

            fake_x = fake_mode.from_tensor(x)
            fake_y = fake_mode.from_tensor(y)

        if fake:
            fxy = aot_module_simplified(F(), (fake_x, fake_y), nop)
        else:
            fxy = aot_module_simplified(F(), (x, y), nop)

        fxy(x, y)
        x = torch.randn(3, 3, requires_grad=True).clone()
        y = torch.randn(3, 3, requires_grad=True).clone()
        fxy(x, x)  # is ok!

        if fake:
            fxx = aot_module_simplified(F(), (fake_x, fake_x), nop)
        else:
            fxx = aot_module_simplified(F(), (x, x), nop)

        x = torch.randn(3, 3, requires_grad=True).clone()
        y = torch.randn(3, 3, requires_grad=True).clone()
        fxx(x, x)
        # Note This should not raise! Once we have guards in place here,
        # we will have this working correctly, as it should recompile.
        x = torch.randn(3, 3, requires_grad=True).clone()
        y = torch.randn(3, 3, requires_grad=True).clone()
        self.assertExpectedRaisesInline(
            AssertionError,
            lambda: fxx(x, y),
            """At compilation time, graph 1 was compiled under the assumption that input 1 would be a duplicate of input 0, but at runtime this was not the case.  This indicates a guard bug in AOTAutograd or Dynamo, please file a bug to PyTorch.""",
        )

    @patch("torch._functorch.aot_autograd.AOT_COUNTER", new_callable=itertools.count)
    @patch("torch._functorch.config.debug_assert", True)
    def test_invalid_requires_grad(self, counter):
        self._test_invalid_requires_grad(counter, fake=False)

    # See Note: Dynamo recompilation guarding invalid grad for why this test exists
    @patch("torch._functorch.aot_autograd.AOT_COUNTER", new_callable=itertools.count)
    @patch("torch._functorch.config.debug_assert", True)
    def test_invalid_requires_grad_fake(self, counter):
        self._test_invalid_requires_grad(counter, fake=True)

    def _test_invalid_requires_grad(self, counter, fake):
        class F(torch.nn.Module):
            def forward(self, x, y):
                return (x + y,)

        x = torch.randn(3, 3, requires_grad=True)
        y = torch.randn(3, 3, requires_grad=True)
        z = torch.randn(3, 3, requires_grad=False)

        if fake:
            shape_env = ShapeEnv()
            fake_mode = FakeTensorMode(shape_env=shape_env)

            fake_x = fake_mode.from_tensor(x)
            fake_y = fake_mode.from_tensor(y)
            fake_z = fake_mode.from_tensor(z)

        if fake:
            fxy = aot_module_simplified(F(), (fake_x, fake_y), nop)
        else:
            fxy = aot_module_simplified(F(), (x, y), nop)

        compare_equal_outs_and_grads(self, F(), fxy, (x, y))
        compare_equal_outs_and_grads(self, F(), fxy, (x, z))

        if fake:
            fxz = aot_module_simplified(F(), (fake_x, fake_z), nop)
        else:
            fxz = aot_module_simplified(F(), (x, z), nop)

        compare_equal_outs_and_grads(self, F(), fxz, (x, z))

        self.assertExpectedRaisesInline(
            AssertionError,
            lambda: fxz(x, y),
            """At compilation time, graph 1 was compiled under the assumption that input 1 would not require grad, but at runtime this was not the case.  This indicates a guard bug in AOTAutograd or Dynamo, please file a bug to PyTorch.""",
        )

    def test_custom_autograd(self):
        class CustomFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output + 1

        def f(x):
            return CustomFn.apply(x)

        self.verify_aot_autograd(f, [torch.randn(3)])

    def test_output_op_depending_on_symint(self):
        """
        It won't be obvious from reading this test what it's testing for.  We should probably make it into a more
        focused unit test.

        An issue with the following program was the expand op would end up depending on a symint whose proxy was
        incorrectly associated with one of the grad tensors rather than input tensors.  It broke partitioner logic
        and the net result was aot_function failed to produce a function and threw an exception instead.
        """
        inp = torch.randn(5, requires_grad=True)

        def f(x):
            return x.expand(x.shape)

        # TODO(whc) make this work (test setup is wrong somehow)
        # joint_forward_backward = create_joint_forward_backward(f)
        # out = f(inp)
        # joint_inputs =  ([inp], [out.detach().contiguous()])
        # fx_g = make_fx(joint_forward_backward)(*joint_inputs)
        # TODO: assert outputs of fwd graph trace to correct symint

        # e2e test that fails without symint clone fix
        af = aot_function(
            f,
            nop,
            partition_fn=partial(
                min_cut_rematerialization_partition, compiler="inductor"
            ),
            dynamic=True,
        )
        out = af(inp)
        self.assertEqual(out, f(inp))

    def test_inference_mode(self):
        m = torch.nn.Linear(4, 4)
        inp = torch.randn(4, 4)

        aot_mod = aot_module(m, fw_compiler=nop)

        with torch.inference_mode():
            out_ref = m(inp)
            out_test = aot_mod(inp)
        self.assertEqual(out_ref, out_test)

    def test_default_partitioner_saves_symints_not_tensors_for_bw(self):
        """
        In this test, the important thing is that primals_1 is **only** needed in the backward
        in order to grab its sizes.
        We need to assert that what we save for the backward are the tensor's sizes, and not the tensor itself.

        The way this test is set up, it will actually fail if we try to save the input tensor for backward.
        Why?
        b.masked_fill_(c, 0) has a backward that requires knowing a's sizes
        b.masked_fill_(c, 0) **also** mutates a (because b and a are aliased)
        The autograd engine yells at us if we save "a" for backward, and then try to mutate it.
        """

        def f(a):
            b = a[0]
            c = torch.ones_like(b, dtype=torch.bool)
            d = b.masked_fill_(c, 0)
            return d

        compiled_f = aot_function(f, nop, dynamic=True)
        inp_ref = torch.ones(2, 2, requires_grad=True)
        inp_test = torch.ones(2, 2, requires_grad=True)

        out_ref = f(inp_ref.clone())
        out_test = compiled_f(inp_test.clone())

        self.assertEqual(out_ref, out_test)

        out_ref.sum().backward()
        out_test.sum().backward()

        self.assertEqual(inp_ref.grad, inp_test.grad)

    def test_buffer_copied_in_graph(self):
        class MyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.buf = torch.nn.Buffer(torch.zeros(1))
                self.w1 = torch.nn.Parameter(torch.zeros(1))
                self.w2 = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                self.buf.add_(1)
                return (self.w1 * x * self.w2).sum() + self.buf.sum()

        model_for_eager = MyModel()
        model_for_compile = copy.deepcopy(model_for_eager)

        fw_graph_cell = [None]
        compiled_f = aot_module(
            model_for_compile,
            fw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=fw_graph_cell)
            ),
            bw_compiler=nop,
            keep_inference_input_mutations=True,
        )
        inp_ref = torch.ones(1, requires_grad=True)
        inp_test = torch.ones(1, requires_grad=True)

        out_ref = model_for_eager(inp_ref.clone())
        out_test = compiled_f(inp_test.clone())

        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3, primals_4):
    add = torch.ops.aten.add.Tensor(primals_3, 1)
    mul = torch.ops.aten.mul.Tensor(primals_1, primals_4)
    mul_1 = torch.ops.aten.mul.Tensor(mul, primals_2)
    sum_1 = torch.ops.aten.sum.default(mul_1);  mul_1 = None
    sum_2 = torch.ops.aten.sum.default(add)
    add_1 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    copy_ = torch.ops.aten.copy_.default(primals_3, add);  primals_3 = add = copy_ = None
    return (add_1, primals_1, primals_2, primals_4, mul)""",
        )

        self.assertEqual(out_ref, out_test)

        out_ref.sum().backward()
        out_test.sum().backward()

        eager_grads = [p.grad for _, p in model_for_eager.named_parameters()]
        compile_grads = [p.grad for _, p in model_for_compile.named_parameters()]

        self.assertEqual(eager_grads, compile_grads)
        self.assertEqual(inp_ref.grad, inp_test.grad)

    def test_buffer_copied_in_graph_with_different_shapes(self):
        class MyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.buf = torch.nn.Buffer(torch.ones(4, 4))
                self.w = torch.nn.Parameter(
                    torch.Tensor([[4, 5], [1, 2], [6, 7], [8, 9]])
                )

            def forward(self, x):
                self.buf.add_(1)
                return (self.w @ x).sum() + self.buf.sum()

        model_for_eager = MyModel()
        model_for_compile = copy.deepcopy(model_for_eager)

        fw_graph_cell = [None]
        compiled_f = aot_module(
            model_for_compile,
            fw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=fw_graph_cell)
            ),
            bw_compiler=nop,
            keep_inference_input_mutations=True,
        )
        inp_ref = torch.ones(2, 4, requires_grad=True)
        inp_test = torch.ones(2, 4, requires_grad=True)

        out_ref = model_for_eager(inp_ref.clone())
        out_test = compiled_f(inp_test.clone())

        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3):
    add = torch.ops.aten.add.Tensor(primals_2, 1)
    mm = torch.ops.aten.mm.default(primals_1, primals_3)
    sum_1 = torch.ops.aten.sum.default(mm);  mm = None
    sum_2 = torch.ops.aten.sum.default(add)
    add_1 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    copy_ = torch.ops.aten.copy_.default(primals_2, add);  primals_2 = add = copy_ = None
    return (add_1, primals_1, primals_3)""",
        )
        self.assertEqual(out_ref, out_test)

        out_ref.sum().backward()
        out_test.sum().backward()

        eager_grads = [p.grad for _, p in model_for_eager.named_parameters()]
        compile_grads = [p.grad for _, p in model_for_compile.named_parameters()]

        self.assertEqual(eager_grads, compile_grads)

        self.assertEqual(inp_ref.grad, inp_test.grad)

    def test_buffer_batch_norm(self):
        class MyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.m = torch.nn.BatchNorm1d(100)

            def forward(self, x):
                return self.m(x)

        model_for_eager = MyModel()
        model_for_compile = copy.deepcopy(model_for_eager)

        fw_graph_cell = [None]
        bw_graph_cell = [None]
        compiled_f = aot_module(
            model_for_compile,
            fw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=fw_graph_cell)
            ),
            bw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=bw_graph_cell)
            ),
            keep_inference_input_mutations=True,
        )
        inp_ref = torch.ones(20, 100, requires_grad=True)
        inp_test = torch.ones(20, 100, requires_grad=True)

        out_ref = model_for_eager(inp_ref.clone())
        out_test = compiled_f(inp_test.clone())

        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6):
    add = torch.ops.aten.add.Tensor(primals_5, 1)
    _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(primals_6, primals_1, primals_2, primals_3, primals_4, True, 0.1, 1e-05);  primals_2 = None
    getitem = _native_batch_norm_legit_functional[0]
    getitem_1 = _native_batch_norm_legit_functional[1]
    getitem_2 = _native_batch_norm_legit_functional[2]
    getitem_3 = _native_batch_norm_legit_functional[3]
    getitem_4 = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
    copy_ = torch.ops.aten.copy_.default(primals_3, getitem_3);  primals_3 = copy_ = None
    copy__1 = torch.ops.aten.copy_.default(primals_4, getitem_4);  primals_4 = copy__1 = None
    copy__2 = torch.ops.aten.copy_.default(primals_5, add);  primals_5 = add = copy__2 = None
    return (getitem, primals_1, primals_6, getitem_1, getitem_2, getitem_3, getitem_4)""",
        )

        self.assertEqual(out_ref, out_test)

        out_ref.sum().backward()
        out_test.sum().backward()

        eager_grads = [p.grad for _, p in model_for_eager.named_parameters()]
        compile_grads = [p.grad for _, p in model_for_compile.named_parameters()]
        self.assertEqual(eager_grads, compile_grads)

        self.assertExpectedInline(
            bw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1, primals_6, getitem_1, getitem_2, getitem_3, getitem_4, tangents_1):
    native_batch_norm_backward = torch.ops.aten.native_batch_norm_backward.default(tangents_1, primals_6, primals_1, getitem_3, getitem_4, getitem_1, getitem_2, True, 1e-05, [True, True, True]);  tangents_1 = primals_6 = primals_1 = getitem_3 = getitem_4 = getitem_1 = getitem_2 = None
    getitem_5 = native_batch_norm_backward[0]
    getitem_6 = native_batch_norm_backward[1]
    getitem_7 = native_batch_norm_backward[2];  native_batch_norm_backward = None
    return (getitem_6, getitem_7, None, None, None, getitem_5)""",
        )

        self.assertEqual(inp_ref.grad, inp_test.grad)

    def test_new_inp_requires_grad_now(self):
        def f(x, y):
            return x.add_(y)

        fw_graph_cell = [None]
        bw_graph_cell = [None]
        compiled_f = aot_function(
            f,
            fw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=fw_graph_cell)
            ),
            bw_compiler=make_boxed_compiler(
                partial(extract_graph, graph_cell=bw_graph_cell)
            ),
            keep_inference_input_mutations=True,
        )

        inp_ref = (
            torch.ones(20, 100, requires_grad=False),
            torch.ones(20, 100, requires_grad=True),
        )
        inp_test = (
            torch.ones(20, 100, requires_grad=False),
            torch.ones(20, 100, requires_grad=True),
        )

        out_ref = f(*inp_ref)
        out_test = compiled_f(*inp_test)

        # There is no copy_ method
        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1, primals_2):
    clone = torch.ops.aten.clone.default(primals_1);  primals_1 = None
    add = torch.ops.aten.add.Tensor(clone, primals_2);  clone = primals_2 = None
    return (add, add)""",
        )

        self.assertEqual(out_ref, out_test)

        out_ref.sum().backward()
        out_test.sum().backward()

        self.assertExpectedInline(
            bw_graph_cell[0].code.strip(),
            """\
def forward(self, tangents_1):
    return (None, tangents_1)""",
        )

    def test_real_weights_in_symbolic_mode(self):
        from functorch.experimental import functionalize

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x):
                x = self.linear(x)
                return x

        m = M().eval()

        inp = torch.randn(2, 5)

        gm = make_fx(m, tracing_mode="symbolic", _allow_non_fake_inputs=True)(inp)
        self.assertEqual(gm(torch.ones(2, 5)), m(torch.ones(2, 5)))

        gm_functionalized = make_fx(
            functionalize(
                gm,
            ),
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )(inp)
        self.assertEqual(gm_functionalized(torch.ones(2, 5)), m(torch.ones(2, 5)))

        inp_count = 0
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                inp_count += 1

        # No more param lifting
        self.assertEqual(inp_count, 1)

        inp_count = 0
        for node in gm_functionalized.graph.nodes:
            if node.op == "placeholder":
                inp_count += 1

        # No more param lifting
        self.assertEqual(inp_count, 1)

        with self.assertRaisesRegex(
            Exception, "Please convert all Tensors to FakeTensors"
        ):
            make_fx(m, tracing_mode="symbolic", _allow_non_fake_inputs=False)(
                torch.randn(2, 5)
            )

    def test_real_weights_in_symbolic_mode_with_inplace_ops(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.buffer = torch.nn.Buffer(torch.ones(4, 5))

            def forward(self, x):
                y = self.buffer.add_(3)
                y.resize_([20])
                if y.shape != self.buffer.shape:
                    raise AssertionError(
                        f"Expected y.shape {y.shape} == buffer.shape {self.buffer.shape}"
                    )
                return x.sum() + self.buffer.sum()

        m = M().eval()
        inp = torch.randn(2, 5)
        # inplace mutation on attr is not allowed
        with self.assertRaisesRegex(Exception, "Can't call metadata"):
            make_fx(m, tracing_mode="symbolic", _allow_non_fake_inputs=True)(inp)

    def _compile_and_erase_bases(self, *output_view_indices):
        # Overrides _base and _view_func tensor attributes, so as to avoid the view-replay
        # execution path when reconstructing views.
        class NoViewReplayTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, tensor):
                kwargs = {
                    "strides": tensor.stride(),
                    "storage_offset": tensor.storage_offset(),
                    "device": tensor.device,
                    "layout": tensor.layout,
                    "requires_grad": tensor.requires_grad,
                    "dtype": tensor.dtype,
                }
                return torch.Tensor._make_wrapper_subclass(cls, tensor.shape, **kwargs)

            @property
            def _base(self):
                return None

            @property
            def _view_func(self):
                return None

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}
                return super().__torch_dispatch__(func, types, args, kwargs)

        # Wraps the outputs that are views of the FX graph 'g' with NoViewReplayTensor,
        # since they are the only ones that will get reconstructed.
        def wrapper(g, *args, **kwargs):
            outs = list(g(*args, **kwargs))
            for i in output_view_indices:
                outs[i] = NoViewReplayTensor(outs[i])
            return tuple(outs)

        return lambda f: aot_function(f, fw_compiler=lambda g, _: partial(wrapper, g))

    def test_output_aliases_input_view_meta_replay(self):
        @self._compile_and_erase_bases(0)
        def f(a):
            return a.view(-1)

        inp = torch.ones(2, 2, requires_grad=True)
        out = f(inp)

        self.assertIsNotNone(out.grad_fn)
        self.assertExpectedInline(
            str(out.grad_fn.__class__), """<class 'ViewBackward0'>"""
        )

    def test_output_aliases_intermediate_view_meta_replay(self):
        @self._compile_and_erase_bases(0, 1)
        def f(a):
            b = a.clone()
            return b.view(-1), b.view(-1)

        inp = torch.ones(2, 2, requires_grad=True)
        out1, out2 = f(inp)

        self.assertIsNotNone(out1.grad_fn)
        self.assertExpectedInline(
            str(out1.grad_fn.__class__), """<class 'ViewBackward0'>"""
        )

        self.assertIsNotNone(out2.grad_fn)
        self.assertExpectedInline(
            str(out2.grad_fn.__class__), """<class 'ViewBackward0'>"""
        )

    def test_output_aliases_output_view_meta_replay(self):
        @self._compile_and_erase_bases(1)
        def f(a):
            b = a.add(10)
            return b, b.view(-1)

        inp = torch.ones(2, 2, requires_grad=True)
        out1, out2 = f(inp)

        self.assertEqual(out1.untyped_storage(), out2.untyped_storage())
        self.assertIsNotNone(out2.grad_fn)
        self.assertExpectedInline(
            str(out2.grad_fn.__class__), """<class 'ViewBackward0'>"""
        )

    @patch("torch._dynamo.config.assume_static_by_default", False)
    def test_dynamic_output_aliases_input_view_meta_replay(self):
        # - torch.compile: using it so we can have a SymInt in the FX graph.
        # - Compiling with inductor, so that tensor._base isn't tracked.
        #
        # This should force the use of as_strided in the view reconstruction path.
        # The first 2 view-replay paths won't be taken because:
        #   - target_functional_tensor will be symbolic (_functionalize_is_symbolic call)
        #   - tensor._base will be None
        @torch.compile(backend="inductor")
        def f(a, sz):
            return a.view(sz), a.view(-1)

        inp = torch.ones(2, 2, requires_grad=True)
        out1, out2 = f(inp, (4,))

        self.assertIsNotNone(out1.grad_fn)
        self.assertExpectedInline(
            str(out1.grad_fn.__class__), """<class 'AsStridedBackward0'>"""
        )

        self.assertIsNotNone(out2.grad_fn)
        self.assertExpectedInline(
            str(out2.grad_fn.__class__), """<class 'ViewBackward0'>"""
        )

    def test_duplicated_arguments_on_tensor_overlap(self):
        # Test whether we correctly handle duplicated arguments when changing the
        # parameters, so that we take the base tensor as argument.
        #
        # - t0 and t1 must have storage overlap: triggers the target execution flow.
        # - s0 and s1 must be equal: triggers the error in the target execution flow.

        @torch.compile(dynamic=True)
        def foo(t0, t1, s0, s1):
            return t0.add_(s0), t1.add_(s1)

        tensor = torch.rand(10)
        foo(tensor, tensor[1:-1], 2, 2)

    @parametrize("use_autograd", [False, True])
    def test_mark_outputs_dynamic(self, use_autograd: bool):
        counters.clear()
        torch._dynamo.reset()

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x, y):
            return torch.matmul(x, y)

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn2(z):
            return z * 2

        # 1. static
        x = torch.randn(10, 10, requires_grad=use_autograd)
        y = torch.randn(10, 10, requires_grad=use_autograd)
        out = fn(x, y)
        self.assertFalse(hasattr(out, "_dynamo_propagated_dynamic_indices"))
        out2 = fn2(out)
        self.assertFalse(hasattr(out2, "_dynamo_propagated_dynamic_indices"))
        self.assertEqual(counters["aot_autograd"]["total"], 2)
        counters.clear()

        # 2. dynamic
        x = torch.randn(20, 20)
        y = torch.randn(20, 20)
        out = fn(x, y)
        self.assertTrue(hasattr(out, "_dynamo_propagated_dynamic_indices"))
        out2 = fn2(out)
        self.assertTrue(hasattr(out2, "_dynamo_propagated_dynamic_indices"))
        self.assertEqual(counters["aot_autograd"]["total"], 2)
        counters.clear()
        torch._dynamo.reset()

    def test_mark_activations_dynamic(self):
        counters.clear()
        torch._dynamo.reset()

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x, y):
            out = torch.matmul(x, y)
            out2 = torch.matmul(out, y)
            out3 = torch.matmul(out2, y)
            return torch.matmul(out3, y)

        def make_assert_pack(dynamic):
            def pack(activation):
                if hasattr(activation, "_dynamo_propagated_dynamic_indices") != dynamic:
                    raise AssertionError(
                        f"Expected hasattr(..., '_dynamo_propagated_dynamic_indices') to be {dynamic}"
                    )
                return activation

            return pack

        def make_assert_unpack(dynamic):
            def unpack(activation):
                if hasattr(activation, "_dynamo_propagated_dynamic_indices") != dynamic:
                    raise AssertionError(
                        f"Expected hasattr(..., '_dynamo_propagated_dynamic_indices') to be {dynamic}"
                    )
                return activation

            return unpack

        # 1. static
        x = torch.randn(10, 10, requires_grad=True)
        y = torch.randn(10, 10, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(
            make_assert_pack(False), make_assert_unpack(False)
        ):
            fn(x, y)
        self.assertEqual(counters["aot_autograd"]["total"], 1)
        counters.clear()

        # 2. dynamic
        x = torch.randn(20, 20, requires_grad=True)
        y = torch.randn(20, 20, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(
            make_assert_pack(True), make_assert_unpack(True)
        ):
            fn(x, y)
        self.assertEqual(counters["aot_autograd"]["total"], 1)
        counters.clear()
        torch._dynamo.reset()

    @torch._functorch.config.patch(saved_tensors_hooks_filtering_mode="no_static")
    @parametrize("pack_out", ["tensor", "list", "dict"])
    def test_saved_tensors_hooks_gm_data_dependent_probe(self, pack_out):
        # Regression: pack GraphModule bodies that allocate a fresh unbacked
        # SymInt (e.g. via `.item()` / `bool(<fake_tensor>)` / nonzero) used
        # to leak into `pending_fresh_unbacked_symbols` because
        # `maybe_inline_graph_saved_tensors_hooks` ran the hook without a
        # ProxyTorchDispatchMode, leaving no tracker to bind the symbol.
        #
        # The list / dict variants additionally pin the immutable_list /
        # immutable_dict -> list / dict normalization of the pack output. Their
        # unpack hooks check `type(c) is list` / `type(c) is dict`, which is the
        # only way the container type is observable.

        def fn(x, w):
            return torch.matmul(x, w).sin()

        # `allocs_per_body` is how many times each variant's pack body calls
        # _alloc_unbacked_symint, so the assertion below is in units of pack
        # body executions regardless of variant.
        if pack_out == "tensor":
            allocs_per_body = 2

            def pack(x):
                x = _alloc_unbacked_symint(x)
                return _alloc_unbacked_symint(x)

            def unpack(packed):
                return packed

        elif pack_out == "list":
            allocs_per_body = 1

            def pack(x):
                return [_alloc_unbacked_symint(x)]

            def unpack(packed):
                return _unwrap_exact_list(packed)

        else:
            allocs_per_body = 1

            def pack(x):
                return {"t": _alloc_unbacked_symint(x)}

            def unpack(packed):
                return _unwrap_exact_dict(packed)

        pack_gm, unpack_gm = saved_tensors_hooks_to_gm(
            pack, unpack, "pack_hash", "unpack_hash"
        )
        x = torch.randn(8, 16, requires_grad=True)
        w = torch.randn(16, 16, requires_grad=True)
        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)

        _pack_body_calls.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm):
            out = compiled(x, w)
            out.sum().backward()

        # `fn` saves 3 tensors, and the pack hook is now only traced -- not
        # additionally executed to obtain an example value. Re-adding that
        # second execution doubles this count, which is the regression this
        # pins.
        pack_body_runs, remainder = divmod(len(_pack_body_calls), allocs_per_body)
        self.assertEqual(remainder, 0)
        self.assertEqual(pack_body_runs, 3)

    @parametrize("subclass_weight", [False, True])
    @parametrize("unlift_effect_tokens", [False, True])
    @parametrize("with_effect", [False, True])
    @torch._functorch.config.patch(saved_tensors_hooks_filtering_mode="no_static")
    def test_saved_tensors_hooks_no_static_param(
        self, with_effect, unlift_effect_tokens, subclass_weight
    ):
        # The weight's primals, of shape (3,), are static and must not be packed,
        # also when an effect token comes first among the forward graph's inputs;
        # x and the activation, of shape (4, 3), must be.
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        @torch.library.custom_op("test::effectful_saved_hooks", mutates_args=())
        def log(x: torch.Tensor) -> None:
            pass

        @log.register_fake
        def _(x):
            pass

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.randn(3)
                if subclass_weight:
                    weight = TwoTensor(weight, torch.randn(3))
                self.weight = torch.nn.Parameter(weight)

            def forward(self, x):
                if with_effect:
                    log(x)
                return (x * self.weight).sin()

        def pack(x):
            return _record_packed_shape(x)

        def unpack(x):
            return x

        pack_gm, unpack_gm = saved_tensors_hooks_to_gm(
            pack, unpack, "pack_hash", "unpack_hash"
        )
        handle = _register_effectful_op(log, EffectType.ORDERED)
        torch._dynamo.reset()
        _packed_shapes.clear()
        try:
            with (
                torch._functorch.config.patch(
                    unlift_effect_tokens=unlift_effect_tokens,
                    # The hooks are traced, filling _packed_shapes, only on a
                    # cache miss.
                    enable_autograd_cache=False,
                ),
                torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm),
            ):
                compiled = torch.compile(
                    Model(), backend="aot_eager", fullgraph=True, dynamic=False
                )
                out = compiled(torch.randn(4, 3, requires_grad=True))
                out.sum().backward()
        finally:
            handle.destroy()
            torch._dynamo.reset()

        self.assertNotIn((3,), _packed_shapes)
        self.assertIn((4, 3), _packed_shapes)

    @torch._functorch.config.patch(saved_tensors_hooks_filtering_mode="all")
    def test_saved_tensors_hooks_placement(self):
        aten = torch.ops.aten

        def fn(x, w):
            a = x.sin()
            c = a.cos().exp()
            d = F.linear(a * c, w)
            return (d * a).sum()

        # Both hooks inline as several nodes, and pack returns a tuple.
        def pack(x):
            return x * 2, x + 1

        def unpack(packed):
            return (packed[0] + packed[1] - 1) / 3

        graphs = {"fw": [], "bw": []}

        def capture(key):
            def compile_fn(gm, example_inputs):
                graphs[key].append(gm.graph)
                return gm

            return make_boxed_compiler(compile_fn)

        def backend(gm, example_inputs):
            return aot_module_simplified(
                gm,
                example_inputs,
                fw_compiler=capture("fw"),
                bw_compiler=capture("bw"),
                partition_fn=default_partition,
            )

        ref_x = torch.randn(4, 8, requires_grad=True)
        ref_w = torch.randn(8, 8, requires_grad=True)
        fn(ref_x, ref_w).backward()

        torch._dynamo.reset()
        x = ref_x.detach().clone().requires_grad_()
        w = ref_w.detach().clone().requires_grad_()
        pack_gm, unpack_gm = saved_tensors_hooks_to_gm(
            pack, unpack, "pack_hash", "unpack_hash"
        )
        with torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm):
            out = torch.compile(fn, backend=backend, fullgraph=True)(x, w)
            out.backward()
        self.assertEqual(out, fn(ref_x, ref_w))
        self.assertEqual(x.grad, ref_x.grad)
        self.assertEqual(w.grad, ref_w.grad)

        (fw_g,) = graphs["fw"]
        (bw_g,) = graphs["bw"]

        def assert_only_hooks_between(start, end, hooks):
            n = start.next
            while n is not end:
                self.assertIn(n, hooks)
                n = n.next

        fw_order = {n: i for i, n in enumerate(fw_g.nodes)}
        packs = {
            n
            for n in fw_g.nodes
            if (n.target is aten.mul.Tensor and n.args[1] == 2)
            or (n.target is aten.add.Tensor and n.args[1] == 1)
        }
        saved_tensors = {n.args[0] for n in packs}

        def base_of(n):
            while n.target in (aten.t.default, aten.detach.default):
                n = n.args[0]
            return n

        moved, kept = [], []
        for saved in saved_tensors:
            group = sorted(
                (n for n in packs if n.args[0] is saved), key=fw_order.__getitem__
            )
            self.assertEqual(len(group), 2)
            self.assertIs(group[0].next, group[1])
            base = base_of(saved)
            if base.op == "placeholder":
                # x, w and t(w) use caller-owned storage: their packs stay last.
                assert_only_hooks_between(group[1], fw_g.output_node(), packs)
                kept.append(saved)
                continue
            # The pack follows the last use of any alias of the saved tensor,
            # e.g. of exp when detach(exp) is saved.
            aliases = [n for n in fw_g.nodes if n not in packs and base_of(n) is base]
            uses = [
                u
                for alias in aliases
                for u in alias.users
                if u not in packs and u.op != "output"
            ]
            last_use = max(aliases + uses, key=fw_order.__getitem__)
            assert_only_hooks_between(last_use, group[0], packs)
            moved.append(saved)
        self.assertTrue(any(s.target is aten.t.default for s in kept))
        # a = sin(x) has three forward uses far apart; its pack follows the last.
        (a,) = (s for s in moved if s.target is aten.sin.default)
        self.assertEqual(len([u for u in a.users if u not in packs]), 3)

        bw_order = {n: i for i, n in enumerate(bw_g.nodes)}
        unpack_outs = [
            n for n in bw_g.nodes if n.target is aten.div.Tensor and n.args[1] == 3
        ]
        unpack_groups = [(n.args[0].args[0], n.args[0], n) for n in unpack_outs]
        unpacks = {n for group in unpack_groups for n in group}
        self.assertEqual(len(unpack_groups), len(saved_tensors))
        max_users = 0
        for add, sub, div in unpack_groups:
            self.assertIs(add.next, sub)
            self.assertIs(sub.next, div)
            users = [u for u in div.users if u.op != "output"]
            max_users = max(max_users, len(users))
            first_use = min(users, key=bw_order.__getitem__)
            assert_only_hooks_between(div, first_use, unpacks)
        # Some unpacked tensor has backward users at different depths.
        self.assertGreater(max_users, 1)

    def test_saved_tensors_hooks_pack_placement_aliases_and_outputs(self):
        from torch._functorch._aot_autograd._saved_tensors_hooks import (
            _pack_insert_points,
        )

        aten = torch.ops.aten
        g = torch.fx.Graph()
        fake_mode = FakeTensorMode()

        def placeholder(name, *shape):
            n = g.placeholder(name)
            with fake_mode:
                n.meta["val"] = torch.empty(shape)
            return n

        def call(target, *args):
            n = g.call_function(target, args)
            vals = pytree.tree_map_only(torch.fx.Node, lambda a: a.meta["val"], args)
            with fake_mode:
                n.meta["val"] = target(*vals)
            return n

        x = placeholder("x", 6, 4)
        w = placeholder("w", 4, 4)
        # a is last used through its view a_t.
        a = call(aten.sin.default, x)
        a_t = call(aten.t.default, a)
        b = call(aten.cos.default, a)
        c = call(aten.sin.default, a_t)
        # q and k share storage with v, which is used later.
        qkv = call(aten.cos.default, x)
        chunks = call(aten.split.Tensor, qkv, 2)
        q = call(operator.getitem, chunks, 0)
        k = call(operator.getitem, chunks, 1)
        v = call(operator.getitem, chunks, 2)
        s = call(aten.add.Tensor, call(aten.sin.default, q), k)
        r = call(aten.exp.default, v)
        # w_t is a view of an input.
        w_t = call(aten.t.default, w)
        mm = call(aten.mm.default, x, w_t)
        # d has no forward use besides its pack.
        d = call(aten.tanh.default, x)
        # f's view f_t is a user output, and e is a user output itself.
        f = call(aten.exp.default, x)
        f_t = call(aten.t.default, f)
        h = call(aten.sin.default, f)
        e = call(aten.neg.default, x)
        tail = call(aten.cos.default, x)
        # u_t is saved without a hook, so u's storage outlives forward.
        u = call(aten.sin.default, x)
        u_t = call(aten.t.default, u)
        saved = [a, q, k, w_t, d, f, e, x, u, u_t]
        user_outs = [b, c, s, r, mm, f_t, h, e, tail]
        # Forward returns the user outputs, then the saved tensors.
        g.output((*user_outs, *saved))

        points = _pack_insert_points(g, set(saved) - {u_t}, len(user_outs))
        self.assertIs(points[a], c)
        self.assertIs(points[q], r)
        self.assertIs(points[k], r)
        self.assertIs(points[d], d)
        # The caller keeps the storage of w_t, f, e, x and u alive, so their
        # packs go right before the output node.
        for n in (w_t, f, e, x, u):
            self.assertIsNone(points[n])

    def test_saved_tensors_hooks_unpack_placement(self):
        from torch._functorch._aot_autograd._saved_tensors_hooks import _first_use

        aten = torch.ops.aten
        g = torch.fx.Graph()
        p0, p1, p2, grad = (g.placeholder(name) for name in ("p0", "p1", "p2", "g"))
        m = g.call_function(aten.mul.Tensor, (grad, grad))
        # p0 and p1 feed one node, and p0 is used again later.
        y = g.call_function(aten.mul.Tensor, (p0, p1))
        z = g.call_function(aten.sin.default, (y,))
        out = g.call_function(aten.mul.Tensor, (z, p0))
        # p2 is used only by the output.
        g.output((out, m, p2))

        order = {n: i for i, n in enumerate(g.nodes)}
        self.assertIs(_first_use(list(p0.users), order), y)
        self.assertIs(_first_use(list(p1.users), order), y)
        self.assertIsNone(_first_use(list(p2.users), order))

    def test_saved_tensors_hooks_placement_detects_streams(self):
        from torch._functorch._aot_autograd._saved_tensors_hooks import _uses_streams

        aten = torch.ops.aten

        def graph(stream=None, sync=False):
            g = torch.fx.Graph()
            x = g.placeholder("x")
            y = g.call_function(aten.sin.default, (x,))
            if stream is not None:
                y.meta["custom"] = {"stream": stream}
            if sync:
                g.call_function(torch.ops.streams.record_event.default, (0, 0))
            g.output((y,))
            return g

        self.assertFalse(_uses_streams(graph()))
        self.assertTrue(_uses_streams(graph(stream=1)))
        self.assertTrue(_uses_streams(graph(sync=True)))

    @skipIfCppFakeTensor("no nested tensor support")
    def test_mark_activations_dynamic_with_nested(self):
        # The flattened tensors of the nested tensor aren't
        # marked as activations, but they add some offset
        # to the fw_outs. This test ensures that we handle
        # that offset properly.
        counters.clear()
        torch._dynamo.reset()

        def make_assert_pack(dynamic):
            def pack(activation):
                if hasattr(activation, "_dynamo_propagated_dynamic_indices") != dynamic:
                    raise AssertionError(
                        f"Expected hasattr(..., '_dynamo_propagated_dynamic_indices') to be {dynamic}"
                    )
                return activation

            return pack

        def make_assert_unpack(dynamic):
            def unpack(activation):
                if hasattr(activation, "_dynamo_propagated_dynamic_indices") != dynamic:
                    raise AssertionError(
                        f"Expected hasattr(..., '_dynamo_propagated_dynamic_indices') to be {dynamic}"
                    )
                return activation

            return unpack

        # 1. static
        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x, y, nt):
            out = torch.matmul(x, y)
            return out.sum() + nt.clone()

        x = torch.randn(10, 10, requires_grad=True)
        y = torch.randn(10, 10, requires_grad=True)
        a = torch.randn(2, 3, requires_grad=True, dtype=torch.float64)
        b = torch.randn(3, 3, requires_grad=True, dtype=torch.float64)
        c = torch.randn(4, 3, requires_grad=True, dtype=torch.float64)
        nt = torch.nested.as_nested_tensor([a, b, c], layout=torch.jagged)
        with torch.autograd.graph.saved_tensors_hooks(
            make_assert_pack(False), make_assert_unpack(False)
        ):
            fn(x, y, nt)
        self.assertEqual(counters["aot_autograd"]["total"], 1)
        counters.clear()

        # 2. dynamic
        x = torch.randn(20, 20, requires_grad=True)
        y = torch.randn(20, 20, requires_grad=True)
        a = torch.randn(2, 3, requires_grad=True, dtype=torch.float64)
        b = torch.randn(3, 3, requires_grad=True, dtype=torch.float64)
        c = torch.randn(4, 3, requires_grad=True, dtype=torch.float64)
        nt = torch.nested.as_nested_tensor([a, b, c], layout=torch.jagged)
        with torch.autograd.graph.saved_tensors_hooks(
            make_assert_pack(True), make_assert_unpack(True)
        ):
            fn(x, y, nt)
        self.assertEqual(counters["aot_autograd"]["total"], 1)
        counters.clear()
        torch._dynamo.reset()

    def test_compute_outer_size_and_stride_bug(self):
        import dataclasses

        from torch._functorch._aot_autograd.schemas import (
            PlainTensorMeta,
            SubclassCreationMeta,
        )

        # Simulate a 2D TwoTensor(4, 6), contiguous, with dynamic shapes.
        # After make_runtime_safe(), outer_size=(None, None), outer_stride=(None, 1).
        # The packed symints in all_args at curr_start_idx are: [4, 6, 6]
        # (2 size symints for the two None entries, 1 stride symint for the first None).
        meta = object.__new__(SubclassCreationMeta)
        for f in dataclasses.fields(SubclassCreationMeta):
            setattr(meta, f.name, f.default)
        meta.flat_tensor_start_idx = 0
        meta.arg_count = 2
        meta.included_subclass_symints = True
        meta.attrs = {
            "a": PlainTensorMeta(unwrapped_idx=0),
            "b": PlainTensorMeta(unwrapped_idx=1),
        }
        meta.outer_size = (None, None)
        meta.outer_stride = (None, 1)
        meta.meta = None
        meta.original_subclass = None
        meta.original_subclass_type = TwoTensor
        meta.memory_format = None

        # all_args: [tensor_a, tensor_b, 4, 6, 6]
        # curr_start_idx = 2 (after the two inner tensors)
        a = torch.randn(4, 6)
        b = torch.randn(4, 6)
        all_args = [a, b, 4, 6, 6]

        outer_size, outer_stride = meta.compute_outer_size_and_stride(
            all_args, curr_start_idx=2
        )
        self.assertEqual(outer_size, (4, 6))
        self.assertEqual(outer_stride, (6, 1))

    def test_subclass_dynamic_stride(self):
        @torch.compile(backend="aot_eager", dynamic=True)
        def f(x):
            return x.sin()

        a = torch.randn(4, 6)
        b = torch.randn(4, 6)
        inp = TwoTensor(a, b)
        out = f(inp)
        self.assertEqual(out.stride(), inp.stride())


class TestAOTAutogradDevice(_TestAOTAutogradBase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "case",
        ["raw", "symbolic_replay", "inference", "concrete_replay", "keep_stride"],
    )
    @torch._dynamo.config.patch(suppress_errors=False)
    def test_output_aliases_input_layout_optimization(self, device, case):
        dynamic = case == "symbolic_replay"
        training = case != "inference"
        replay = case in ("concrete_replay", "symbolic_replay")

        def f(conv, x):
            v = x[: x.shape[0] // 2] if dynamic else x[:1]
            return v, conv(v)

        dtype = torch.float32
        conv = nn.Conv2d(16, 16, 3, padding=1, device=device, dtype=dtype)
        shape = (4 if dynamic else 2, 16, 16, 16)
        x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        conv_ref = copy.deepcopy(conv).cpu().double()
        ref_x = x.detach().cpu().double().requires_grad_()
        with (
            torch._functorch.config.patch(view_replay_for_aliased_outputs=replay),
            torch._inductor.config.patch(
                layout_optimization=True,
                force_layout_optimization=True,
                keep_output_stride=case == "keep_stride",
            ),
            tf32_off(),
            nullcontext() if training else torch.no_grad(),
        ):
            ref = f(conv_ref, ref_x)
            ref_grads = ()
            if training:
                ref_grads = torch.autograd.grad(
                    ref[0].sum(-1).square().mean() * 0.37 + ref[1].square().mean(),
                    (ref_x, *conv_ref.parameters()),
                )
            compiled = torch.compile(f, fullgraph=True, dynamic=dynamic)
            for fn in (f, compiled):
                view, output = fn(conv, x)
                grads = ()
                if training:
                    grads = torch.autograd.grad(
                        view.cpu().double().sum(-1).square().mean() * 0.37
                        + output.cpu().double().square().mean(),
                        (x, *conv.parameters()),
                    )
                self.assertEqual(view.cpu().double(), ref[0], atol=0, rtol=0)
                self.assertTensorMetadataEqual(view, ref[0])
                self.assertEqual(view.requires_grad, ref[0].requires_grad)
                self.assertIs(view._base, x)
                self.assertEqual(
                    view.untyped_storage().data_ptr(), x.untyped_storage().data_ptr()
                )
                self.assertEqual(output.cpu().double(), ref[1], atol=2e-6, rtol=1e-5)
                for actual, expected in zip(grads, ref_grads):
                    actual = actual.cpu().double()
                    self.assertEqual(actual, expected, atol=2e-6, rtol=1e-4)

    @parametrize("case", ["hidden_base", "returned_base", "symbolic_view_replay"])
    @parametrize("dense", [False, True])
    @torch._dynamo.config.patch(suppress_errors=False)
    def test_output_aliases_intermediate_layout_optimization(self, device, case, dense):
        def f(conv, a, b, n):
            params = torch.cat((a, b), 1)
            if dense:
                y, r = params[:n], params[n:]
                s = conv(y)
            else:
                s = conv(params)
                y, r = params[:, :n], params[:, n:]
            outputs = (y, s, r, params) if case == "returned_base" else (y, s, r)
            torch._dynamo.graph_break()
            return outputs

        dtype = torch.float32
        n = 2 if dense else 8
        conv = nn.Conv2d(16, 16, 3, padding=1, device=device, dtype=dtype)
        a = torch.randn(
            4 if dense else 2, 8, 16, 16, device=device, dtype=dtype, requires_grad=True
        )
        b = torch.randn_like(a, requires_grad=False)
        conv_ref = copy.deepcopy(conv).cpu().double()
        ref_a = a.detach().cpu().double().requires_grad_()
        ref = f(conv_ref, ref_a, b.cpu().double(), n)
        ref_grads = torch.autograd.grad(
            sum(c * x.square().mean() for c, x in zip((1.0, 0.37, 0.13), ref[:3])),
            (ref_a, *conv_ref.parameters()),
        )
        dynamic = case == "symbolic_view_replay"
        with (
            torch._functorch.config.patch(view_replay_for_aliased_outputs=dynamic),
            torch._inductor.config.patch(
                layout_optimization=True,
                force_layout_optimization=True,
                keep_output_stride=not dense and case != "returned_base",
            ),
            tf32_off(),
        ):
            for fn in (f, torch.compile(f, backend="inductor", dynamic=dynamic)):
                outputs = fn(conv, a, b, n)
                grads = torch.autograd.grad(
                    sum(
                        c * x.cpu().double().square().mean()
                        for c, x in zip((1.0, 0.37, 0.13), outputs[:3])
                    ),
                    (a, *conv.parameters()),
                )
                for idx in (0, 2):
                    actual, expected = outputs[idx], ref[idx]
                    self.assertEqual(actual.cpu().double(), expected, atol=0, rtol=0)
                    self.assertEqual(actual.stride(), expected.stride())
                    self.assertEqual(actual.storage_offset(), expected.storage_offset())
                    self.assertEqual(actual.requires_grad, expected.requires_grad)
                self.assertEqual(
                    outputs[1].cpu().double(), ref[1], atol=2e-6, rtol=1e-5
                )
                for actual, expected in zip(grads, ref_grads):
                    actual = actual.cpu().double()
                    self.assertEqual(actual, expected, atol=2e-6, rtol=1e-4)
                self.assertIsNotNone(outputs[0]._base)
                self.assertIs(outputs[0]._base, outputs[2]._base)
                if case == "returned_base":
                    self.assertIs(outputs[0]._base, outputs[3])

    def _compile_autocast(self, device, *, forward_autocast):
        with torch.library._scoped_library("mylib", "FRAGMENT") as m:
            m.define("foo(Tensor x) -> Tensor")
            m.impl("foo", torch.clone, "CompositeExplicitAutograd")

            def autocast(x):
                return x + 1

            m.impl("foo", autocast, "AutocastCPU")
            m.impl("foo", autocast, "AutocastCUDA")
            m.impl("foo", autocast, "AutocastXPU")

            foo = torch.ops.mylib.foo.default

            class Foo(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    ctx.save_for_backward(x)
                    return foo(x)

                @staticmethod
                def backward(ctx, grad):
                    (x,) = ctx.saved_tensors
                    return grad * foo(x)

            def fn(x):
                with torch.amp.autocast(device, enabled=False):
                    return Foo.apply(x)

            x = torch.tensor(0.0, device=device, requires_grad=True)
            if forward_autocast:
                with (
                    torch.amp.autocast(device),
                    torch._dynamo.config.patch(recompile_limit=999),
                ):
                    out = torch.compile(fn, fullgraph=True, backend="aot_eager")(x)
            else:
                with torch._dynamo.config.patch(recompile_limit=999):
                    out = torch.compile(fn, fullgraph=True, backend="aot_eager")(x)
            (grad,) = torch.autograd.grad(out, x)
            return out, grad

    @torch._functorch.config.patch(backward_pass_autocast="same_as_forward")
    def test_backward_pass_autocast_on(self, device):
        out, grad = self._compile_autocast(device, forward_autocast=True)
        self.assertEqual(out, torch.zeros_like(out))
        self.assertEqual(grad, torch.ones_like(grad))

    @torch._functorch.config.patch(backward_pass_autocast="off")
    def test_backward_pass_autocast_off(self, device):
        out, grad = self._compile_autocast(device, forward_autocast=True)
        self.assertEqual(out, torch.zeros_like(out))
        self.assertEqual(grad, torch.zeros_like(grad))

    @torch._functorch.config.patch(backward_pass_autocast="off")
    def test_backward_pass_autocast_custom(self, device):
        device_type = torch.device(device).type
        with torch._functorch.config.patch(
            backward_pass_autocast=[{"device_type": device_type}]
        ):
            out, grad = self._compile_autocast(device, forward_autocast=False)
            self.assertEqual(out, torch.zeros_like(out))
            self.assertEqual(grad, torch.ones_like(grad))

    @onlyAccelerator
    def test_mem_leak_from_save_for_bw(self, device):
        # See a full diagnosis at this issue: https://github.com/pytorch/pytorch/issues/94990
        # Note [Detaching saved tensors in AOTAutograd]
        # This program creates a ref-cycle. Long term, we should fix this ref cycle
        # (since it can arise, naturally albeit rarely, from uses of autograd.Function).
        # But AOTAutograd makes it more likely to show up from tracing user programs,
        # so we deal with it by manually detaching the tensors that we save for backward.
        # This is completely wrong and would give wrong results if we were to do double backward.
        # Fortunately today, double backward is explicitly banned in AOTAutograd.
        def f(a, b):
            add = a + a
            split = torch.functional.split(add, [4, 4], dim=1)
            getitem_2 = split[1]
            unsqueeze = getitem_2.unsqueeze(-1)
            mul = unsqueeze * b
            return (getitem_2, mul)

        f_compiled = aot_function(f, nop)
        inps = [
            torch.ones(8, 8, device=device, requires_grad=True),
            torch.ones(1, 4, 1, device=device, requires_grad=True),
        ]
        mem_before = torch.accelerator.memory_allocated()
        f_compiled(*inps)
        mem_after = torch.accelerator.memory_allocated()
        self.assertTrue(mem_after == mem_before)

    @onlyAccelerator
    def test_save_input_view_for_bw_does_not_leak_memory(self, device):
        def f(x):
            return (x * x).sum()

        f_compiled = aot_function(f, nop)

        def run_once(check_saved_view):
            base = torch.randn(1024, 1024, device=device, requires_grad=True)
            non_leaf_base = base * 2
            input_view = non_leaf_base[:512]
            input_view_ref = weakref.ref(input_view)
            non_leaf_base_ref = weakref.ref(non_leaf_base)
            saved_view_refs = []
            saved_base_refs = []

            def pack_hook(t):
                if t._is_view():
                    saved_view_refs.append(weakref.ref(t))
                    saved_base_refs.append(weakref.ref(t._base))
                return t

            if check_saved_view:
                with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
                    out = f_compiled(input_view)
            else:
                out = f_compiled(input_view)

            return (
                out,
                input_view,
                non_leaf_base,
                base,
                input_view_ref,
                non_leaf_base_ref,
                saved_view_refs,
                saved_base_refs,
            )

        warmup = run_once(check_saved_view=False)
        del warmup
        gc.collect()
        torch.accelerator.synchronize()
        mem_before = torch.accelerator.memory_allocated()

        (
            out,
            input_view,
            non_leaf_base,
            base,
            input_view_ref,
            non_leaf_base_ref,
            saved_view_refs,
            saved_base_refs,
        ) = run_once(check_saved_view=True)
        out_ref = weakref.ref(out)
        self.assertGreater(torch.accelerator.memory_allocated(), mem_before)

        self.assertEqual(len(saved_view_refs), 1)
        saved_view = saved_view_refs[0]()
        saved_base = saved_base_refs[0]()
        self.assertIs(saved_view, input_view)
        self.assertIs(saved_base, non_leaf_base)
        self.assertIsNot(saved_base, out)
        self.assertIsNot(saved_base.grad_fn, out.grad_fn)

        saved_view = saved_base = None
        del input_view, non_leaf_base, base
        gc.collect()
        self.assertIsNotNone(out_ref())
        self.assertIsNotNone(input_view_ref())
        self.assertIsNotNone(non_leaf_base_ref())

        del out
        gc.collect()
        torch.accelerator.synchronize()
        mem_after = torch.accelerator.memory_allocated()
        self.assertEqual(mem_after, mem_before)
        self.assertIsNone(out_ref())
        self.assertIsNone(input_view_ref())
        self.assertIsNone(non_leaf_base_ref())

    @onlyAccelerator
    def test_synthetic_base_base_attribute_is_none(self, device):
        def f(a, b):
            a.add_(1)
            return a + b

        def inp_callable():
            base = torch.ones(4, 4, device=device)
            # detach() so that none of the inputs have a ._base attribute.
            a = base[0].detach()
            b = base[1].detach()
            base2 = torch.ones(2, 2, requires_grad=True)  # noqa: F841
            return [base], [a, b]

        self.verify_aot_autograd(f, inp_callable, test_mutation=True)

    @onlyAccelerator
    def test_autocast_disable_guard(self, device):
        with torch._C._DisableAutocast():
            x = torch.rand([4, 4]).to(device=device)
            y = x @ x
            self.assertEqual(y.dtype, torch.float32)

    @onlyAccelerator
    def test_nonidempotent_amp(self, device):
        def f(self_s_emb, add_3):
            einsum_2 = torch.functional.einsum("ah,th->t", self_s_emb, add_3)
            log_softmax_2 = einsum_2.log_softmax(-1)
            return (log_softmax_2,)

        device_type = torch.device(device).type
        args = [
            torch.rand((1, 256), dtype=torch.float32, device=device),
            torch.rand((30, 256), dtype=torch.float16, device=device),
        ]
        with torch.amp.autocast(device_type, enabled=True):
            self.verify_aot_autograd(f, args)

        args = [e.requires_grad_(True) for e in args]
        with torch.amp.autocast(device_type, enabled=True):
            self.verify_aot_autograd(f, args)

    @onlyAccelerator
    @skipCUDAIf(not torch.backends.cudnn.is_available(), "CUDNN is unavailable")
    def test_batch_norm_amp(self, device):
        input_dtype = torch.float16
        param_dtype = torch.float32
        weight, bias = (
            torch.ones(64, device=device, dtype=param_dtype, requires_grad=True)
            for _ in range(2)
        )
        running_mean, running_var = (
            torch.ones(64, device=device, dtype=param_dtype) for _ in range(2)
        )

        device_type = torch.device(device).type

        def bn(x):
            fn = (
                torch.ops.aten.native_batch_norm
                if device_type == "xpu"
                else torch.ops.aten.cudnn_batch_norm
                if torch.version.hip is None
                else torch.ops.aten.miopen_batch_norm
            )
            return fn(
                x,
                weight,
                bias,
                running_mean,
                running_var,
                False,
                0.1,
                1e-05,
            )

        inp = torch.ones(
            torch.Size([16, 64, 112, 112]), dtype=input_dtype, device=device
        )

        ref = bn(inp)
        batch_norm_decomp = torch._decomp.get_decompositions(
            {
                torch.ops.aten.native_batch_norm
                if device_type == "xpu"
                else torch.ops.aten.cudnn_batch_norm
            }
        )
        aot_fn = make_fx(bn, decomposition_table=batch_norm_decomp)(inp)
        res = aot_fn(inp)
        for a, b in zip(ref, res):
            if not torch.allclose(a, b):
                raise AssertionError(f"Tensors not allclose: {a} vs {b}")

    @onlyAccelerator
    @torch._functorch.config.patch(saved_tensors_hooks_filtering_mode="no_static")
    @torch._functorch.config.patch(recompute_views=True)
    def test_saved_tensors_hooks_mutations_raise(self, device):
        ctx = torch.autograd.graph.saved_tensors_hooks

        class SAF(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x

            @staticmethod
            def backward(ctx, gx):
                (saved_x,) = ctx.saved_tensors
                return gx + saved_x

        def mutate(x):
            return x.mul_(2)

        def fn(x):
            x = 2 * x
            x = SAF.apply(x)
            return x

        def inp_fn():
            x = torch.ones(2, 3, device=device, requires_grad=True)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(x, 1)
            return x

        with self.assertRaisesRegex(
            AssertionError, "Saved tensors hooks with inputs mutations are not allowed"
        ):
            try:
                with ctx(*saved_tensors_hooks_to_gm(mutate, mutate, None, None)):
                    x = inp_fn()
                    y = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)
                    y.sum().backward()
            except torch._dynamo.exc.BackendCompilerFailed as e:
                raise e.inner_exception from e

    def _make_model_and_input(self, device, hidden=1024, vocab=4096, seq_len=128):
        """Build a small model that produces non-scalar output (like an LM head)."""
        model = nn.Sequential(
            nn.Linear(hidden, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, vocab, bias=False),
        ).to(device)
        x = torch.randn(seq_len, hidden, device=device, requires_grad=True)
        labels = torch.randint(0, vocab, (seq_len,), device=device)
        return model, x, labels

    def _make_refcount_probe(self):
        """Create a boxed-grads probe that checks the framework holds no extra refs.

        The probe uses boxed_grads_call=True so PyNode::apply moves grads
        into a mutable list (same mechanism as CompiledFunction). After
        removing the grad from the list, a weakref must become dead — proving
        the framework released all its refs.

        Returns (ProbeClass, result_box). After backward,
        result_box["ref_dead"] is True if no extra refs were held."""
        result_box = {}

        class RefcountProbe(torch.autograd.Function):
            boxed_grads_call = True

            @staticmethod
            def forward(ctx, pred):
                return pred.clone()

            @staticmethod
            def backward(ctx, grads):
                grad = grads.pop(0)
                grad_for_return = grad.clone()
                ref = weakref.ref(grad)
                del grad
                result_box["ref_dead"] = ref() is None
                return grad_for_return

        return RefcountProbe, result_box

    def _assert_no_extra_refs(self, result_box):
        """Assert the framework holds no extra refs to the grad tensor."""
        self.assertIn("ref_dead", result_box)
        self.assertTrue(
            result_box["ref_dead"],
            "Framework holds extra refs to tangent: weakref still alive after "
            "removing all user-visible references",
        )

    @onlyAccelerator
    def test_tangent_freed_compiled_model_and_loss(self, device):
        """Scenario: compiled model + compiled loss (torchtitan simple_fsdp pattern).

        Mirrors torchtitan's simple_fsdp training loop:
          pred = compiled_model(input)   # torch.compile(model)
          loss = compiled_loss(pred, labels)  # torch.compile(loss_fn)
          loss.backward()

        The tangent for model backward is created internally by loss backward.
        No user variable holds it — only the C++ pyInputs tuple on the stack.
        The boxed calling convention alone frees it."""
        model, x, labels = self._make_model_and_input(device)
        compiled_model = torch.compile(model, backend="inductor")

        def loss_fn(pred, labels):
            return torch.nn.functional.cross_entropy(pred.float(), labels)

        compiled_loss = torch.compile(loss_fn, backend="inductor")

        Probe, refcount_box = self._make_refcount_probe()
        pred = compiled_model(x)
        pred = Probe.apply(pred)
        loss = compiled_loss(pred, labels)
        del pred
        loss.backward()

        self._assert_no_extra_refs(refcount_box)

    @onlyAccelerator
    def test_tangent_freed_compiled_model_eager_loss(self, device):
        """Scenario: compiled model + eager loss (common training pattern).

        Similar to torchtitan but loss is not compiled. The tangent is
        created by eager cross_entropy backward. Boxed convention frees it."""
        model, x, labels = self._make_model_and_input(device)
        compiled_model = torch.compile(model, backend="inductor")

        Probe, refcount_box = self._make_refcount_probe()
        pred = compiled_model(x)
        pred = Probe.apply(pred)
        loss = torch.nn.functional.cross_entropy(pred.float(), labels)
        del pred
        loss.backward()

        self._assert_no_extra_refs(refcount_box)

    @onlyAccelerator
    def test_tangent_user_provided_via_pop(self, device):
        """Scenario: user creates tangent but releases it before backward runs.

        The user wraps the tangent in a list and calls out.backward(l.pop()).
        After pop(), no Python variable holds the tangent — same as torchtitan.
        The boxed calling convention should free it."""
        model, x, _labels = self._make_model_and_input(device)
        compiled_model = torch.compile(model, backend="inductor")

        def loss_fn(pred, labels):
            return torch.nn.functional.cross_entropy(pred.float(), labels)

        compiled_loss = torch.compile(loss_fn, backend="inductor")
        _, _, labels = self._make_model_and_input(device)

        Probe, refcount_box = self._make_refcount_probe()
        pred = compiled_model(x)
        pred = Probe.apply(pred)
        loss = compiled_loss(pred, labels)
        del pred

        # Wrap loss in a list and use pop() — no user variable holds loss
        # after this. The tangent created by loss backward has no user ref.
        loss_list = [loss]
        del loss
        loss_list.pop().backward()

        self._assert_no_extra_refs(refcount_box)


def extract_graph(fx_g, _, graph_cell):
    graph_cell[0] = fx_g
    return fx_g


def get_ins_outs(fx_g):
    ins = []
    outs = []
    for n in fx_g.graph.nodes:
        if n.op == "placeholder":
            ins.append(n)
        elif n.op == "output":
            outs = tuple(n.args[0])
    return ins, outs


def get_num_ins_outs(fx_g):
    return tuple(len(i) for i in get_ins_outs(fx_g))


def get_fw_bw_graph(
    f, inps, partitioner=min_cut_rematerialization_partition, dynamic=False
):
    fw_graph_cell = [None]
    bw_graph_cell = [None]
    aot_function(
        f,
        fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
        bw_compiler=partial(extract_graph, graph_cell=bw_graph_cell),
        partition_fn=partitioner,
        decompositions=default_decompositions,
        dynamic=dynamic,
    )(*inps).sum().backward()
    return (fw_graph_cell[0], bw_graph_cell[0])


class TestAOTAutocastStates(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self._prior_autocast_state = _snapshot_autocast_state()

    def tearDown(self):
        try:
            super().tearDown()
        finally:
            _restore_autocast_state(self._prior_autocast_state)

    def _collect_metadata(self, f: Callable[..., list[torch.Tensor]]):
        from torch._functorch._aot_autograd.collect_metadata_analysis import (
            run_functionalized_fw_and_collect_metadata,
        )
        from torch._functorch._aot_autograd.descriptors import PlainAOTInput

        collect = run_functionalized_fw_and_collect_metadata(
            f,
            flat_args_descs=[PlainAOTInput(0)],
            keep_input_mutations=False,
        )
        fake_mode = FakeTensorMode()
        x = fake_mode.from_tensor(torch.randn(2))
        return collect, x

    @parametrize("device_type", list(torch._C._autocast_supported_devices()))
    def test_collect_metadata_detects_autocast_dtype_mutation(self, device_type: str):
        prior_dtype = torch.get_autocast_dtype(device_type)
        prior_nesting = _get_autocast_nesting()
        new_dtype = torch.bfloat16 if prior_dtype != torch.bfloat16 else torch.float16

        def f(x: torch.Tensor) -> list[torch.Tensor]:
            torch.set_autocast_dtype(device_type, new_dtype)
            return [x + 1]

        collect, x = self._collect_metadata(f)
        with self.assertRaisesRegex(RuntimeError, f"{device_type} autocast dtype"):
            collect(x)
        self.assertEqual(torch.get_autocast_dtype(device_type), prior_dtype)
        self.assertEqual(_get_autocast_nesting(), prior_nesting)

    def test_collect_metadata_restores_dtype_when_forward_raises(self):
        prior_dtype = torch.get_autocast_dtype("cpu")
        new_dtype = torch.bfloat16 if prior_dtype != torch.bfloat16 else torch.float16

        def f(x: torch.Tensor) -> list[torch.Tensor]:
            torch.set_autocast_dtype("cpu", new_dtype)
            raise RuntimeError("forward failed after dtype mutation")

        collect, x = self._collect_metadata(f)
        with self.assertRaisesRegex(
            RuntimeError, "forward failed after dtype mutation"
        ):
            collect(x)
        self.assertEqual(torch.get_autocast_dtype("cpu"), prior_dtype)

    @parametrize("device_type", list(torch._C._autocast_supported_devices()))
    def test_collect_metadata_rejects_autocast_enabled_mutation(self, device_type: str):
        # Enabled must balance like dtype; ExcludeDispatchKeyGuard restores TLS.
        prior_enabled = torch.is_autocast_enabled(device_type)

        def f(x: torch.Tensor) -> list[torch.Tensor]:
            torch.set_autocast_enabled(device_type, not prior_enabled)
            return [x + 1]

        collect, x = self._collect_metadata(f)
        with self.assertRaisesRegex(RuntimeError, f"{device_type} autocast enabled"):
            collect(x)
        self.assertEqual(torch.is_autocast_enabled(device_type), prior_enabled)

    def test_collect_metadata_rejects_enabled_and_dtype_together(self):
        # One raise lists every mismatch when both enabled and dtype change.
        prior_enabled = torch.is_autocast_enabled("cpu")
        prior_dtype = torch.get_autocast_dtype("cpu")
        new_dtype = torch.float16 if prior_dtype != torch.float16 else torch.bfloat16

        def f(x: torch.Tensor) -> list[torch.Tensor]:
            torch.set_autocast_enabled("cpu", not prior_enabled)
            torch.set_autocast_dtype("cpu", new_dtype)
            return [x + 1]

        collect, x = self._collect_metadata(f)
        with self.assertRaisesRegex(RuntimeError, "autocast state changed") as ctx:
            collect(x)
        msg = str(ctx.exception)
        self.assertIn("cpu autocast enabled", msg)
        self.assertIn("cpu autocast dtype", msg)
        self.assertEqual(torch.is_autocast_enabled("cpu"), prior_enabled)
        self.assertEqual(torch.get_autocast_dtype("cpu"), prior_dtype)

    def test_collect_metadata_restores_autocast_nesting(self):
        prior_nesting = _get_autocast_nesting()

        def f(x: torch.Tensor) -> list[torch.Tensor]:
            torch.autocast_increment_nesting()
            return [x + 1]

        collect, x = self._collect_metadata(f)
        collect(x)
        self.assertEqual(_get_autocast_nesting(), prior_nesting)

    def test_collect_metadata_restores_autocast_nesting_when_forward_raises(self):
        prior_nesting = _get_autocast_nesting()

        def f(x: torch.Tensor) -> list[torch.Tensor]:
            torch.autocast_increment_nesting()
            raise RuntimeError("forward failed after nesting bump")

        collect, x = self._collect_metadata(f)
        with self.assertRaisesRegex(RuntimeError, "forward failed after nesting bump"):
            collect(x)
        self.assertEqual(_get_autocast_nesting(), prior_nesting)

    def test_aot_function_restores_autocast_nesting(self):
        prior_nesting = _get_autocast_nesting()

        def f(x: torch.Tensor) -> torch.Tensor:
            torch.autocast_increment_nesting()
            return x + 1

        x = torch.randn(2)
        compiled = aot_function(f, nop)
        out = compiled(x)
        self.assertEqual(out, x + 1)
        self.assertEqual(_get_autocast_nesting(), prior_nesting)

    def test_enter_exit_autocast_graph_break_aot_eager(self):
        # Unmanaged _enter/_exit_autocast across a graph break leaves enabled
        # unbalanced in the first AOT graph; metadata rejects it. Nesting and
        # enabled TLS must still be restored for the caller.
        def f(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            m = torch.amp.autocast_mode._enter_autocast("cpu")
            x = x @ y
            torch._dynamo.graph_break()
            x = x @ z
            torch.amp.autocast_mode._exit_autocast(m)
            return x

        torch._dynamo.reset()
        prior_nesting = _get_autocast_nesting()
        prior_enabled = torch.is_autocast_enabled("cpu")
        x = torch.randn(3, 3, dtype=torch.float32)
        y = torch.randn(3, 3, dtype=torch.float32)
        z = torch.randn(3, 3, dtype=torch.float32)
        compiled = torch.compile(f, backend="aot_eager", fullgraph=False)
        with self.assertRaisesRegex(RuntimeError, "autocast enabled"):
            compiled(x, y, z)
        self.assertEqual(torch.is_autocast_enabled("cpu"), prior_enabled)
        self.assertEqual(_get_autocast_nesting(), prior_nesting)

    def test_autocast_context_manager_graph_break_aot_eager(self):
        # Balanced with torch.autocast must still compile across graph breaks;
        # Dynamo closes open autocast blocks before the break.
        def f(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            with torch.autocast("cpu", dtype=torch.float16):
                x = x @ y
                torch._dynamo.graph_break()
                x = x @ z
            return x

        torch._dynamo.reset()
        prior_nesting = _get_autocast_nesting()
        prior_dtypes = _get_autocast_dtypes()
        prior_enabled = torch.is_autocast_enabled("cpu")
        x = torch.randn(3, 3, dtype=torch.float32)
        y = torch.randn(3, 3, dtype=torch.float32)
        z = torch.randn(3, 3, dtype=torch.float32)
        expected = f(x, y, z)
        out = torch.compile(f, backend="aot_eager", fullgraph=False)(x, y, z)
        self.assertEqual(out, expected)
        self.assertEqual(out.dtype, expected.dtype)
        self.assertEqual(torch.is_autocast_enabled("cpu"), prior_enabled)
        self.assertEqual(_get_autocast_dtypes(), prior_dtypes)
        self.assertEqual(_get_autocast_nesting(), prior_nesting)

    @parametrize("cache_enabled", [True, False])
    def test_collect_metadata_ignores_autocast_cache_enabled(self, cache_enabled: bool):
        def f(x: torch.Tensor) -> list[torch.Tensor]:
            torch.set_autocast_cache_enabled(not cache_enabled)
            return [x + 1]

        collect, x = self._collect_metadata(f)
        torch.set_autocast_cache_enabled(cache_enabled)
        collect(x)
        self.assertEqual(torch.is_autocast_cache_enabled(), cache_enabled)

    def test_aot_function_allows_balanced_cpu_autocast(self):
        # Use a non-default dtype so a balanced region actually mutates then
        # restores autocast dtype TLS (ambient dtype alone would be a no-op).
        def f(x: torch.Tensor) -> torch.Tensor:
            with torch.autocast("cpu", dtype=torch.float16):
                return x + 1

        x = torch.randn(2)
        prior_dtypes = _get_autocast_dtypes()
        prior_nesting = _get_autocast_nesting()
        expected = f(x)
        compiled = aot_function(f, nop)
        out = compiled(x)
        self.assertEqual(out, expected)
        self.assertEqual(out.dtype, expected.dtype)
        self.assertEqual(_get_autocast_dtypes(), prior_dtypes)
        self.assertEqual(_get_autocast_nesting(), prior_nesting)


class TestMod(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.p = torch.nn.Parameter(torch.ones(2, requires_grad=True))
        self.fn = fn

    def forward(self, *args):
        return self.fn(self.p, *args)


class TestAOTExport(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def test_aot_export_module_graph_module_serialization(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                return (self.relu(self.linear(x)),)

        mod = M().eval()
        inp = torch.randn(2, 4)
        gm, sig = aot_export_module(
            mod,
            (inp,),
            trace_joint=False,
            decompositions=torch._decomp.core_aten_decompositions(),
        )

        buffer = io.BytesIO()
        torch.save(gm, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False)

        graph_inputs = tuple(mod.get_parameter(name) for name in sig.parameters)
        graph_inputs += tuple(mod.get_buffer(name) for name in sig.buffers)
        graph_inputs += (inp,)
        self.assertEqual(gm(*graph_inputs), loaded(*graph_inputs))
        self.assertEqual(
            [(node.op, node.target) for node in gm.graph.nodes],
            [(node.op, node.target) for node in loaded.graph.nodes],
        )

    def test_module_stack_tracer_deserialization_preserves_graph_and_state(self):
        class Shared(torch.nn.Module):
            def forward(self, x):
                return x.sin()

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                shared = Shared()
                self.left = shared
                self.right = shared

            def forward(self, x):
                return self.left(x) + self.right(x)

        def roundtrip(gm):
            buffer = io.BytesIO()
            torch.save(gm, buffer)
            buffer.seek(0)
            return torch.load(buffer, weights_only=False)

        inp = torch.randn(3)
        export_gm = torch.export.export(M(), (inp,), strict=False).graph_module
        self.assertIs(export_gm.graph._tracer_cls, _ModuleStackTracer)

        loaded_export_gm = roundtrip(export_gm)
        self.assertIs(loaded_export_gm.graph._tracer_cls, _ModuleStackTracer)
        self.assertEqual(export_gm(inp), loaded_export_gm(inp))
        self.assertEqual(
            [(node.op, node.target) for node in export_gm.graph.nodes],
            [(node.op, node.target) for node in loaded_export_gm.graph.nodes],
        )

        root = torch.nn.Module()
        root.left = export_gm
        root.right = export_gm
        graph = torch.fx.Graph(tracer_cls=export_gm.graph._tracer_cls)
        x = graph.placeholder("x")
        left = graph.call_module("left", (x,))
        right = graph.call_module("right", (x,))
        graph.output((left, right))
        nested_gm = torch.fx.GraphModule(root, graph)

        sentinel_key = id(inp)
        sentinel_node = next(iter(export_gm.graph.nodes))
        with patch.dict(
            _FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT,
            {sentinel_key: sentinel_node},
            clear=True,
        ):
            loaded_nested_gm = roundtrip(nested_gm)
            self.assertIs(
                _FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT[sentinel_key], sentinel_node
            )

        self.assertEqual(nested_gm(inp), loaded_nested_gm(inp))
        self.assertIs(loaded_nested_gm.graph._tracer_cls, _ModuleStackTracer)
        self.assertIs(loaded_nested_gm.left, loaded_nested_gm.right)
        self.assertEqual(
            [(node.op, node.target) for node in nested_gm.graph.nodes],
            [(node.op, node.target) for node in loaded_nested_gm.graph.nodes],
        )

    def test_module_stack_tracer_deserialization_autowraps_math(self):
        class M(torch.nn.Module):
            def forward(self, x):
                size = (
                    math.trunc(x.shape[-2] + 0.5),
                    math.trunc(x.shape[-1] + 0.5),
                )
                return F.interpolate(x, size=size, mode="bilinear")

        inp = torch.rand(1, 3, 28, 28)
        gm = torch.export.export(
            M(),
            (inp,),
            dynamic_shapes={
                "x": {2: torch.export.Dim.DYNAMIC, 3: torch.export.Dim.DYNAMIC}
            },
            strict=False,
        ).graph_module
        self.assertTrue(any(node.target is math.trunc for node in gm.graph.nodes))

        buffer = io.BytesIO()
        torch.save(gm, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False)

        self.assertEqual(gm(inp), loaded(inp))
        self.assertEqual(
            [(node.op, node.target) for node in gm.graph.nodes],
            [(node.op, node.target) for node in loaded.graph.nodes],
        )

    def test_aot_export_ban_dropout_mut_pre_dispatch(self):
        def fn(p, x):
            y = torch.ops.aten.dropout.default(x, 0.1, train=False)
            y.add_(1)
            return (y,)

        mod = TestMod(fn)
        inp = torch.randn(2, 2)

        with self.assertRaisesRegex(
            RuntimeError, "cannot mutate tensors with frozen storage"
        ):
            aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)

        gm, graph_sig = aot_export_module(
            mod, [inp], trace_joint=False, pre_dispatch=False
        )
        self.assertEqual(graph_sig.user_inputs_to_mutate, {"add": "arg1_1"})
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    add = torch.ops.aten.add.Tensor(arg1_1, 1);  arg1_1 = None
    return (add, add)""",
        )

        fw_graph_cell = [None]
        bw_graph_cell = [None]

        aot_function(
            fn,
            fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
            bw_compiler=partial(extract_graph, graph_cell=bw_graph_cell),
            partition_fn=default_partition,
            decompositions=default_decompositions,
            dynamic=True,
        )(*inp)
        fw_graph = fw_graph_cell[0]

        self.assertExpectedInline(
            str(fw_graph.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    add = torch.ops.aten.add.Tensor(arg1_1, 1);  arg1_1 = None
    return (add, add)""",
        )

    def test_aot_export_predispatch_func_simple(self):
        def fn(p, x):
            y = x + 2
            with torch.no_grad():
                y.add_(2)
            return (x * 2 + y,)

        mod = TestMod(fn)
        inp = torch.randn(2, 2)

        with torch.no_grad():
            gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    add = torch.ops.aten.add.Tensor(arg1_1, 2)
    _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
    add_1 = torch.ops.aten.add.Tensor(add, 2);  add = None
    _set_grad_enabled_1 = torch._C._set_grad_enabled(False);  _set_grad_enabled_1 = None
    mul = torch.ops.aten.mul.Tensor(arg1_1, 2);  arg1_1 = None
    add_2 = torch.ops.aten.add.Tensor(mul, add_1);  mul = add_1 = None
    return (add_2,)""",
        )

    def test_aot_export_predispatch_func_composite_implicit(self):
        def fn(p, x):
            with torch.enable_grad():
                y = x @ x
            y.add_(2)
            return (x.sum() + y.sum(),)

        mod = TestMod(fn)
        inp = torch.randn(2, 2)

        with torch.no_grad():
            gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    _set_grad_enabled = torch._C._set_grad_enabled(True);  _set_grad_enabled = None
    matmul = torch.ops.aten.matmul.default(arg1_1, arg1_1)
    _set_grad_enabled_1 = torch._C._set_grad_enabled(False);  _set_grad_enabled_1 = None
    add = torch.ops.aten.add.Tensor(matmul, 2);  matmul = None
    sum_1 = torch.ops.aten.sum.default(arg1_1);  arg1_1 = None
    sum_2 = torch.ops.aten.sum.default(add);  add = None
    add_1 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    return (add_1,)""",
        )

    def test_aot_export_predispatch_composite_implicit_inplace(self):
        def fn(x, p):
            return (torch.ops.aten.absolute_.default(x.clone()),)

        mod = TestMod(fn)
        inp = torch.randn(2, 2)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    clone = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None
    abs_1 = torch.ops.aten.abs.default(clone);  clone = None
    return (abs_1,)""",
        )

    def test_aot_export_predispatch_composite_implicit_linear(self):
        class MM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return (self.linear(x),)

        mod = MM()
        inp = torch.randn(2, 2)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1, arg2_1):
    linear = torch.ops.aten.linear.default(arg2_1, arg0_1, arg1_1);  arg2_1 = arg0_1 = arg1_1 = None
    return (linear,)""",
        )

    @unittest.expectedFailure
    def test_aot_export_predispatch_outdtype(self):
        class M(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

            def forward(self, x):
                y = x + 2
                y.add_(5)
                return (
                    out_dtype(torch.ops.aten.mm.default, torch.int32, y, self.weight),
                )

        weight = torch.randint(-128, 127, (5, 5), dtype=torch.int8)
        mod = M(weight)
        inp = torch.randint(-128, 127, (5, 5), dtype=torch.int8)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    _set_grad_enabled = torch._C._set_grad_enabled(True);  _set_grad_enabled = None
    mm = torch.ops.aten.mm.default(arg1_1, arg1_1)
    _set_grad_enabled_1 = torch._C._set_grad_enabled(False);  _set_grad_enabled_1 = None
    add = torch.ops.aten.add.Tensor(mm, 2);  mm = None
    sum_1 = torch.ops.aten.sum.default(arg1_1);  arg1_1 = None
    sum_2 = torch.ops.aten.sum.default(add);  add = None
    add_1 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    return (add_1,)""",
        )

    def test_aot_export_predispatch_func_view(self):
        def fn(p, x):
            y = x @ x
            y.add_(2)
            return (x.sum() + y.view(1, 4).sum(),)

        mod = TestMod(fn)
        inp = torch.randn(2, 2)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    matmul = torch.ops.aten.matmul.default(arg1_1, arg1_1)
    add = torch.ops.aten.add.Tensor(matmul, 2);  matmul = None
    sum_1 = torch.ops.aten.sum.default(arg1_1);  arg1_1 = None
    view_1 = torch.ops.aten.view.default(add, [1, 4]);  add = None
    sum_2 = torch.ops.aten.sum.default(view_1);  view_1 = None
    add_1 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    return (add_1,)""",
        )

    def test_aot_export_predispatch_buffer_mutation_metadata(self):
        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.foo = torch.nn.Buffer(torch.zeros(2, 2))

            def forward(self, x):
                self.foo.add_(4)
                return (x.sum() + self.foo.sum(),)

        inp = torch.randn(2, 2)

        gm, graph_sig = aot_export_module(
            Foo(), [inp], trace_joint=False, pre_dispatch=True
        )
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    add = torch.ops.aten.add.Tensor(arg0_1, 4);  arg0_1 = None
    sum_1 = torch.ops.aten.sum.default(arg1_1);  arg1_1 = None
    sum_2 = torch.ops.aten.sum.default(add)
    add_1 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    return (add, add_1)""",
        )
        eager_mod = Foo()
        output_1, output_2 = gm(torch.zeros(2, 2), inp)
        eager_output = eager_mod(inp)
        self.assertTrue(torch.allclose(output_2, eager_output[0]))

        _, output_2 = gm(output_1, inp)
        eager_output = eager_mod(inp)
        self.assertTrue(torch.allclose(output_2, eager_output[0]))
        self.assertTrue("foo" in graph_sig.buffers)
        self.assertTrue(graph_sig.inputs_to_buffers["arg0_1"] == "foo")

    def test_aot_export_predispatch_with_autograd_op(self):
        def foo(p, x):
            with torch.enable_grad():
                y = x + 5
                y.add_(5)
                y.add_(7)
                return (x.cos() + y.sin(),)

        inp = torch.randn(2, 2)
        mod = TestMod(foo)

        with torch.no_grad():
            gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    _set_grad_enabled = torch._C._set_grad_enabled(True);  _set_grad_enabled = None
    add = torch.ops.aten.add.Tensor(arg1_1, 5)
    add_1 = torch.ops.aten.add.Tensor(add, 5);  add = None
    add_2 = torch.ops.aten.add.Tensor(add_1, 7);  add_1 = None
    cos = torch.ops.aten.cos.default(arg1_1);  arg1_1 = None
    sin = torch.ops.aten.sin.default(add_2);  add_2 = None
    add_3 = torch.ops.aten.add.Tensor(cos, sin);  cos = sin = None
    _set_grad_enabled_1 = torch._C._set_grad_enabled(False);  _set_grad_enabled_1 = None
    return (add_3,)""",
        )

    @unittest.skipIf(IS_WINDOWS, "Windows isn't supported for this case")
    @unittest.skipIf(
        not torchdynamo.is_dynamo_supported(), "TorchDynamo is not supported"
    )
    def test_aot_export_predispatch_with_cond_nested(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                def true_fn(x):
                    y = x.sin()
                    y.add_(5)

                    def true_true_fn(x):
                        y = x.sin()
                        y.add_(7)
                        return y.sin()

                    def true_false_fn(x):
                        return x.cos()

                    return torch.cond(
                        y.cos().sum() > 5, true_true_fn, true_false_fn, [y.cos()]
                    )

                def false_fn(x):
                    z = x.cos()
                    z.add_(6)
                    return z.sin()

                a = torch.cond(x.sum() > 4, true_fn, false_fn, [x])
                return (a + 3, a + 4)

        inp = torch.randn(2, 2)
        gm, _ = aot_export_module(M(), [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1):
    sum_1 = torch.ops.aten.sum.default(arg0_1)
    gt = torch.ops.aten.gt.Scalar(sum_1, 4);  sum_1 = None
    true_graph_0 = self.true_graph_0
    false_graph_0 = self.false_graph_0
    cond = torch.ops.higher_order.cond(gt, true_graph_0, false_graph_0, (arg0_1,));  gt = true_graph_0 = false_graph_0 = arg0_1 = None
    getitem = cond[0];  cond = None
    add = torch.ops.aten.add.Tensor(getitem, 3)
    add_1 = torch.ops.aten.add.Tensor(getitem, 4);  getitem = None
    return (add, add_1)""",
        )

        self.assertExpectedInline(
            str(gm.true_graph_0.code).strip(),
            """\
def forward(self, arg0_1):
    sin = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
    add = torch.ops.aten.add.Tensor(sin, 5);  sin = None
    cos = torch.ops.aten.cos.default(add)
    sum_1 = torch.ops.aten.sum.default(cos);  cos = None
    gt = torch.ops.aten.gt.Scalar(sum_1, 5);  sum_1 = None
    cos_1 = torch.ops.aten.cos.default(add);  add = None
    true_graph_0 = self.true_graph_0
    false_graph_0 = self.false_graph_0
    cond = torch.ops.higher_order.cond(gt, true_graph_0, false_graph_0, (cos_1,));  gt = true_graph_0 = false_graph_0 = cos_1 = None
    getitem = cond[0];  cond = None
    return (getitem,)""",
        )

        self.assertExpectedInline(
            str(gm.true_graph_0.true_graph_0.code).strip(),
            """\
def forward(self, arg0_1):
    sin = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
    add = torch.ops.aten.add.Tensor(sin, 7);  sin = None
    sin_1 = torch.ops.aten.sin.default(add);  add = None
    return (sin_1,)""",
        )

    @unittest.skipIf(IS_WINDOWS, "Windows isn't supported for this case")
    @unittest.skipIf(
        not torchdynamo.is_dynamo_supported(), "TorchDynamo is not supported"
    )
    def test_aot_export_predispatch_autocast_in_cond_torch_fn(self):
        class M(torch.nn.Module):
            def forward(self, x):
                def true_fn(x):
                    y = x.sin()
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        z = x.mm(y)
                    return z.float()

                return (torch.cond(x.sum() > 0, true_fn, torch.cos, (x,)),)

        gm, _ = aot_export_module(
            M(), [torch.randn(2, 2)], trace_joint=False, pre_dispatch=True
        )
        autocast_fns = (torch.amp._enter_autocast, torch.amp._exit_autocast)
        self.assertEqual(
            [
                node.meta["torch_fn"]
                for node in gm.true_graph_0.graph.nodes
                if node.target in autocast_fns
            ],
            [
                ("_enter_autocast_1", "function._enter_autocast"),
                ("_exit_autocast_1", "function._exit_autocast"),
            ],
        )
        (mm,) = gm.true_graph_0.graph.find_nodes(
            op="call_function", target=torch.ops.aten.mm.default
        )
        self.assertEqual(mm.meta["val"].dtype, torch.bfloat16)

    @unittest.skipIf(IS_WINDOWS, "Windows isn't supported for this case")
    @unittest.skipIf(
        not torchdynamo.is_dynamo_supported(), "TorchDynamo is not supported"
    )
    def test_aot_export_predispatch_map_1(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                def true_fn(x, r):
                    y = x.sin()
                    y.add_(5)
                    return y.cos() + r.sum()

                def false_fn(x, r):
                    z = x.cos()

                    def f(x, y):
                        a = x.cos()
                        a.add_(5)
                        return a + y

                    return (
                        z
                        + control_flow.map(f, z, r).sum()
                        + control_flow.map(f, z, r).sum()
                    )

                a = torch.cond(x.sum() > 4, true_fn, false_fn, [x, y])
                return (a + 3, a + 4)

        inps = [torch.randn(2, 2), torch.ones(2)]
        gm, _ = aot_export_module(M(), inps, trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            normalize_gm(gm.print_readable(False, expanded_def=True)),
            """\
class <lambda>(torch.nn.Module):
    def forward(
        self,
        arg0_1: "f32[2, 2]",  # PlainAOTInput(idx=0)
        arg1_1: "f32[2]",  # PlainAOTInput(idx=1)
    ):
        sum_1: "f32[]" = torch.ops.aten.sum.default(arg0_1)
        gt: "b8[]" = torch.ops.aten.gt.Scalar(sum_1, 4);  sum_1 = None

        true_graph_0 = self.true_graph_0
        false_graph_0 = self.false_graph_0
        cond = torch.ops.higher_order.cond(gt, true_graph_0, false_graph_0, (arg0_1, arg1_1));  gt = true_graph_0 = false_graph_0 = arg0_1 = arg1_1 = None
        getitem: "f32[2, 2]" = cond[0];  cond = None

        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(getitem, 3)
        add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(getitem, 4);  getitem = None
        return (
            add,  # PlainAOTOutput(idx=0)
            add_1,  # PlainAOTOutput(idx=1)
        )

    class true_graph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[2, 2]", arg1_1: "f32[2]"):
            sin: "f32[2, 2]" = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None

            add: "f32[2, 2]" = torch.ops.aten.add.Tensor(sin, 5);  sin = None

            cos: "f32[2, 2]" = torch.ops.aten.cos.default(add);  add = None

            sum_1: "f32[]" = torch.ops.aten.sum.default(arg1_1);  arg1_1 = None

            add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(cos, sum_1);  cos = sum_1 = None
            return (add_1,)

    class false_graph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[2, 2]", arg1_1: "f32[2]"):
            cos: "f32[2, 2]" = torch.ops.aten.cos.default(arg0_1);  arg0_1 = None

            body_graph_0 = self.body_graph_0
            map_impl = torch.ops.higher_order.map_impl(body_graph_0, [cos], [arg1_1]);  body_graph_0 = None
            getitem: "f32[2, 2]" = map_impl[0];  map_impl = None

            sum_1: "f32[]" = torch.ops.aten.sum.default(getitem);  getitem = None

            add: "f32[2, 2]" = torch.ops.aten.add.Tensor(cos, sum_1);  sum_1 = None

            body_graph_1 = self.body_graph_1
            map_impl_1 = torch.ops.higher_order.map_impl(body_graph_1, [cos], [arg1_1]);  body_graph_1 = cos = arg1_1 = None
            getitem_1: "f32[2, 2]" = map_impl_1[0];  map_impl_1 = None

            sum_2: "f32[]" = torch.ops.aten.sum.default(getitem_1);  getitem_1 = None

            add_1: "f32[2, 2]" = torch.ops.aten.add.Tensor(add, sum_2);  add = sum_2 = None
            return (add_1,)

        class body_graph_0(torch.nn.Module):
            def forward(self, arg0_1: "f32[2]", arg1_1: "f32[2]"):
                cos: "f32[2]" = torch.ops.aten.cos.default(arg0_1);  arg0_1 = None

                add: "f32[2]" = torch.ops.aten.add.Tensor(cos, 5);  cos = None

                add_1: "f32[2]" = torch.ops.aten.add.Tensor(add, arg1_1);  add = arg1_1 = None
                return (add_1,)

        class body_graph_1(torch.nn.Module):
            def forward(self, arg0_1: "f32[2]", arg1_1: "f32[2]"):
                cos: "f32[2]" = torch.ops.aten.cos.default(arg0_1);  arg0_1 = None

                add: "f32[2]" = torch.ops.aten.add.Tensor(cos, 5);  cos = None

                add_1: "f32[2]" = torch.ops.aten.add.Tensor(add, arg1_1);  add = arg1_1 = None
                return (add_1,)
""",
        )

    def test_aot_export_predispatch_map_2(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                z = x.cos()

                def f(x, y):
                    a = x.cos()
                    a.add_(5)
                    return a + y

                return (z + control_flow.map(f, z, y).sum(),)

        inps = [torch.randn(2, 2), torch.ones(2)]
        gm, _ = aot_export_module(M(), inps, trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            normalize_gm(gm.print_readable(False, expanded_def=True)),
            """\
class <lambda>(torch.nn.Module):
    def forward(
        self,
        arg0_1: "f32[2, 2]",  # PlainAOTInput(idx=0)
        arg1_1: "f32[2]",  # PlainAOTInput(idx=1)
    ):
        cos: "f32[2, 2]" = torch.ops.aten.cos.default(arg0_1);  arg0_1 = None

        body_graph_0 = self.body_graph_0
        map_impl = torch.ops.higher_order.map_impl(body_graph_0, [cos], [arg1_1]);  body_graph_0 = arg1_1 = None
        getitem: "f32[2, 2]" = map_impl[0];  map_impl = None

        sum_1: "f32[]" = torch.ops.aten.sum.default(getitem);  getitem = None
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(cos, sum_1);  cos = sum_1 = None
        return (
            add,  # PlainAOTOutput(idx=0)
        )

    class body_graph_0(torch.nn.Module):
        def forward(self, arg0_1: "f32[2]", arg1_1: "f32[2]"):
            cos: "f32[2]" = torch.ops.aten.cos.default(arg0_1);  arg0_1 = None

            add: "f32[2]" = torch.ops.aten.add.Tensor(cos, 5);  cos = None

            add_1: "f32[2]" = torch.ops.aten.add.Tensor(add, arg1_1);  add = arg1_1 = None
            return (add_1,)
""",
        )

    @unittest.skipIf(IS_WINDOWS, "Windows isn't supported for this case")
    @unittest.skipIf(
        not torchdynamo.is_dynamo_supported(), "TorchDynamo is not supported"
    )
    def test_aot_export_predispatch_with_cond(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                def true_fn(x):
                    y = x.sin()
                    z = torch.ops.aten.linear.default(y, torch.randn(2, 2))
                    z.add_(5)
                    return z.cos()

                def false_fn(x):
                    z = x.cos()
                    z.add_(6)
                    return z.sin()

                a = torch.cond(x.sum() > 4, true_fn, false_fn, [x])
                return (a + 3, a + 4)

        inp = torch.randn(2, 2)
        gm, _ = aot_export_module(M(), [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1):
    sum_1 = torch.ops.aten.sum.default(arg0_1)
    gt = torch.ops.aten.gt.Scalar(sum_1, 4);  sum_1 = None
    true_graph_0 = self.true_graph_0
    false_graph_0 = self.false_graph_0
    cond = torch.ops.higher_order.cond(gt, true_graph_0, false_graph_0, (arg0_1,));  gt = true_graph_0 = false_graph_0 = arg0_1 = None
    getitem = cond[0];  cond = None
    add = torch.ops.aten.add.Tensor(getitem, 3)
    add_1 = torch.ops.aten.add.Tensor(getitem, 4);  getitem = None
    return (add, add_1)""",
        )
        self.assertExpectedInline(
            str(gm.true_graph_0.code).strip(),
            """\
def forward(self, arg0_1):
    sin = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
    randn = torch.ops.aten.randn.default([2, 2], device = device(type='cpu'), pin_memory = False)
    linear = torch.ops.aten.linear.default(sin, randn);  sin = randn = None
    add = torch.ops.aten.add.Tensor(linear, 5);  linear = None
    cos = torch.ops.aten.cos.default(add);  add = None
    return (cos,)""",
        )

    def test_aot_export_predispatch_conv_and_bn(self):
        class ConvBatchnorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(1, 3, 1, 1)
                self.bn = torch.nn.BatchNorm2d(3)

            def forward(self, x):
                x = self.conv(x)
                x = self.bn(x)
                return (x,)

        mod = ConvBatchnorm()
        mod.train()
        inp = torch.randn(1, 1, 3, 3)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1):
    conv2d = torch.ops.aten.conv2d.default(arg7_1, arg0_1, arg1_1);  arg7_1 = arg0_1 = arg1_1 = None
    add = torch.ops.aten.add.Tensor(arg6_1, 1);  arg6_1 = None
    _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(conv2d, arg2_1, arg3_1, arg4_1, arg5_1, True, 0.1, 1e-05);  conv2d = arg2_1 = arg3_1 = arg4_1 = arg5_1 = None
    getitem = _native_batch_norm_legit_functional[0]
    getitem_3 = _native_batch_norm_legit_functional[3]
    getitem_4 = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
    return (getitem_3, getitem_4, add, getitem)""",
        )

    def test_aot_export_predispatch_reshape(self):
        class Reshape(torch.nn.Module):
            def forward(self, x):
                y = x.reshape(4, 4)
                return (y.sum(),)

        mod = Reshape()
        inp = torch.randn(2, 8)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1):
    view = torch.ops.aten.view.default(arg0_1, [4, 4]);  arg0_1 = None
    sum_1 = torch.ops.aten.sum.default(view);  view = None
    return (sum_1,)""",
        )

    def test_aot_export_predispatch_contiguous(self):
        class Cont(torch.nn.Module):
            def forward(self, x):
                y = torch.ops.aten.contiguous.default(x)
                return (y.sum(),)

        mod = Cont()
        inp = torch.randn(2, 8)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False, pre_dispatch=True)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1):
    sum_1 = torch.ops.aten.sum.default(arg0_1);  arg0_1 = None
    return (sum_1,)""",
        )

    def test_aot_export_module_joint(self):
        class ConvBatchnormRelu(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(1, 3, 1, 1)
                self.bn = torch.nn.BatchNorm2d(3)

            def forward(self, x):
                x = self.conv(x)
                x = self.bn(x)
                user_out = torch.nn.functional.relu(x)
                loss = user_out.sum()
                return loss, user_out.detach()

        mod = ConvBatchnormRelu()
        mod.train()
        inp = torch.randn(1, 1, 3, 3)
        mod(inp)
        fx_g, signature = aot_export_module(
            mod, [inp], trace_joint=True, output_loss_index=0
        )
        # Some important characteristics of the exported graph below:
        # 8 arguments: 2 params from conv, 2 params from batchnorm, 2 buffers from 1 batchnorm, 1 user input
        # 9 outputs: 3 mutated buffers (from batchnorm), 2 user outputs and 4 gradients (since there were 4 parameters)
        for node in fx_g.graph.nodes:
            node.meta.pop("stack_trace", None)
        self.assertExpectedInline(
            fx_g.print_readable(print_output=False, expanded_def=True),
            """\
class <lambda>(torch.nn.Module):
    def forward(
        self,
        arg0_1: "f32[3, 1, 1, 1]",
        arg1_1: "f32[3]",
        arg2_1: "f32[3]",
        arg3_1: "f32[3]",
        arg4_1: "f32[3]",
        arg5_1: "f32[3]",
        arg6_1: "i64[]",
        arg7_1: "f32[1, 1, 3, 3]",
    ):
        # No stacktrace found for following nodes
        convolution: "f32[1, 3, 3, 3]" = torch.ops.aten.convolution.default(arg7_1, arg0_1, arg1_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg1_1 = None
        add: "i64[]" = torch.ops.aten.add.Tensor(arg6_1, 1);  arg6_1 = None
        _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(convolution, arg2_1, arg3_1, arg4_1, arg5_1, True, 0.1, 1e-05);  arg3_1 = arg4_1 = arg5_1 = None
        getitem: "f32[1, 3, 3, 3]" = _native_batch_norm_legit_functional[0]
        getitem_1: "f32[3]" = _native_batch_norm_legit_functional[1]
        getitem_2: "f32[3]" = _native_batch_norm_legit_functional[2]
        getitem_3: "f32[3]" = _native_batch_norm_legit_functional[3]
        getitem_4: "f32[3]" = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
        relu: "f32[1, 3, 3, 3]" = torch.ops.aten.relu.default(getitem);  getitem = None
        alias: "f32[1, 3, 3, 3]" = torch.ops.aten.alias.default(relu);  alias = None
        alias_1: "f32[1, 3, 3, 3]" = torch.ops.aten.alias.default(relu)
        sum_1: "f32[]" = torch.ops.aten.sum.default(relu)
        alias_2: "f32[1, 3, 3, 3]" = torch.ops.aten.alias.default(relu);  relu = None
        ones_like: "f32[]" = torch.ops.aten.ones_like.default(sum_1, pin_memory = False, memory_format = torch.preserve_format)
        expand: "f32[1, 3, 3, 3]" = torch.ops.aten.expand.default(ones_like, [1, 3, 3, 3]);  ones_like = None
        alias_3: "f32[1, 3, 3, 3]" = torch.ops.aten.alias.default(alias_1);  alias_1 = None
        threshold_backward: "f32[1, 3, 3, 3]" = torch.ops.aten.threshold_backward.default(expand, alias_3, 0);  expand = alias_3 = None
        native_batch_norm_backward = torch.ops.aten.native_batch_norm_backward.default(threshold_backward, convolution, arg2_1, getitem_3, getitem_4, getitem_1, getitem_2, True, 1e-05, [True, True, True]);  threshold_backward = convolution = arg2_1 = getitem_1 = getitem_2 = None
        getitem_5: "f32[1, 3, 3, 3]" = native_batch_norm_backward[0]
        getitem_6: "f32[3]" = native_batch_norm_backward[1]
        getitem_7: "f32[3]" = native_batch_norm_backward[2];  native_batch_norm_backward = None
        convolution_backward = torch.ops.aten.convolution_backward.default(getitem_5, arg7_1, arg0_1, [3], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [False, True, True]);  getitem_5 = arg7_1 = arg0_1 = None
        getitem_8 = convolution_backward[0];  getitem_8 = None
        getitem_9: "f32[3, 1, 1, 1]" = convolution_backward[1]
        getitem_10: "f32[3]" = convolution_backward[2];  convolution_backward = None
        return (getitem_3, getitem_4, add, sum_1, alias_2, getitem_9, getitem_10, getitem_6, getitem_7)
""",
        )

        self.assertExpectedInline(
            str(signature.parameters),
            """['conv.weight', 'conv.bias', 'bn.weight', 'bn.bias']""",
        )
        self.assertExpectedInline(
            str(signature.buffers),
            """['bn.running_mean', 'bn.running_var', 'bn.num_batches_tracked']""",
        )
        self.assertExpectedInline(str(signature.user_inputs), """['arg7_1']""")
        self.assertExpectedInline(
            str(signature.inputs_to_parameters),
            """{'arg0_1': 'conv.weight', 'arg1_1': 'conv.bias', 'arg2_1': 'bn.weight', 'arg3_1': 'bn.bias'}""",
        )
        self.assertExpectedInline(
            str(signature.inputs_to_buffers),
            """{'arg4_1': 'bn.running_mean', 'arg5_1': 'bn.running_var', 'arg6_1': 'bn.num_batches_tracked'}""",
        )
        self.assertExpectedInline(
            str(signature.buffers_to_mutate),
            """{'getitem_3': 'bn.running_mean', 'getitem_4': 'bn.running_var', 'add': 'bn.num_batches_tracked'}""",
        )
        self.assertExpectedInline(
            str(signature.backward_signature.gradients_to_parameters),
            """{'getitem_9': 'conv.weight', 'getitem_10': 'conv.bias', 'getitem_6': 'bn.weight', 'getitem_7': 'bn.bias'}""",
        )
        self.assertExpectedInline(
            str(signature.backward_signature.gradients_to_user_inputs), """{}"""
        )
        self.assertExpectedInline(
            str(signature.backward_signature.loss_output), """getitem_3"""
        )

        # Also check the inference graph
        # Main important thing here is that there are 5 total outputs: 3 total mutated buffers (from batchnorm), 2 user outputs.
        fx_g_inference, signature_inference = aot_export_module(
            mod, [inp], trace_joint=False
        )
        for node in fx_g_inference.graph.nodes:
            node.meta.pop("stack_trace", None)
        self.assertExpectedInline(
            fx_g_inference.print_readable(print_output=False, expanded_def=True),
            """\
class <lambda>(torch.nn.Module):
    def forward(
        self,
        arg0_1: "f32[3, 1, 1, 1]",  # PlainAOTInput(idx=0)
        arg1_1: "f32[3]",  # PlainAOTInput(idx=1)
        arg2_1: "f32[3]",  # PlainAOTInput(idx=2)
        arg3_1: "f32[3]",  # PlainAOTInput(idx=3)
        arg4_1: "f32[3]",  # PlainAOTInput(idx=4)
        arg5_1: "f32[3]",  # PlainAOTInput(idx=5)
        arg6_1: "i64[]",  # PlainAOTInput(idx=6)
        arg7_1: "f32[1, 1, 3, 3]",  # PlainAOTInput(idx=7)
    ):
        # No stacktrace found for following nodes
        convolution: "f32[1, 3, 3, 3]" = torch.ops.aten.convolution.default(arg7_1, arg0_1, arg1_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg7_1 = arg0_1 = arg1_1 = None
        add: "i64[]" = torch.ops.aten.add.Tensor(arg6_1, 1);  arg6_1 = None
        _native_batch_norm_legit_functional = torch.ops.aten._native_batch_norm_legit_functional.default(convolution, arg2_1, arg3_1, arg4_1, arg5_1, True, 0.1, 1e-05);  convolution = arg2_1 = arg3_1 = arg4_1 = arg5_1 = None
        getitem: "f32[1, 3, 3, 3]" = _native_batch_norm_legit_functional[0]
        getitem_3: "f32[3]" = _native_batch_norm_legit_functional[3]
        getitem_4: "f32[3]" = _native_batch_norm_legit_functional[4];  _native_batch_norm_legit_functional = None
        relu: "f32[1, 3, 3, 3]" = torch.ops.aten.relu.default(getitem);  getitem = None
        sum_1: "f32[]" = torch.ops.aten.sum.default(relu)
        detach: "f32[1, 3, 3, 3]" = torch.ops.aten.detach.default(relu);  relu = None
        return (
            getitem_3,  # InputMutationAOTOutput(mutated_input=PlainAOTInput(idx=4))
            getitem_4,  # InputMutationAOTOutput(mutated_input=PlainAOTInput(idx=5))
            add,  # InputMutationAOTOutput(mutated_input=PlainAOTInput(idx=6))
            sum_1,  # PlainAOTOutput(idx=0)
            detach,  # PlainAOTOutput(idx=1)
        )
""",
        )
        # Some important characteristics of the exported graph below:
        # 8 arguments: 2 params from conv, 2 params from batchnorm, 2 buffers from 1 batchnorm, 1 user input
        # 9 outputs: 2 mutated buffers (from batchnorm), 2 user outputs and 4 gradients (since there were 4 parameters)

    def test_aot_export_simplified_basic(self):
        def f(x, y):
            return x * y, y * y.detach()

        x = torch.randn(2, requires_grad=True)
        y = torch.randn(2, requires_grad=True)

        f_graph_fw = aot_export_joint_simple(f, [x, y], trace_joint=False)
        out_ref = f(x, y)
        # No calling convention changes necessary to invoke the traced graph
        out_test = f_graph_fw(x, y)
        self.assertEqual(out_ref, out_test)

        # Now test the backward
        x = torch.randn(2, requires_grad=True)
        y = torch.randn(2, requires_grad=True)
        x2 = x.detach().clone().requires_grad_(True)
        y2 = y.detach().clone().requires_grad_(True)
        x3 = x.detach().clone().requires_grad_(True)
        y3 = y.detach().clone().requires_grad_(True)
        f_graph_joint = aot_export_joint_simple(f, [x, y], trace_joint=True)
        num_fw_outputs = 2
        fw_g, bw_g = default_partition(
            f_graph_joint, [x, y], num_fwd_outputs=num_fw_outputs
        )
        out_ref2 = f(x2, y2)
        fw_outs = fw_g(x3, y3)
        out_test2, activations = fw_outs[:num_fw_outputs], fw_outs[num_fw_outputs:]
        self.assertEqual(out_ref2, out_test2)

        # Test running the traced backward graph with a mocked-up grad_output
        grad_outs = [torch.ones_like(x) for x in out_ref2]
        grads_ref = torch.autograd.grad(out_ref2, [x2, y2], grad_outputs=grad_outs)
        grads_test = bw_g(*activations, *grad_outs)
        for g_ref, g_test in zip(grads_ref, grads_test):
            self.assertEqual(g_ref, g_test)

    def test_aot_export_simplified_preserves_export_default_cia_ops(self):
        def f(x):
            return (
                F.interpolate(x, size=(8, 8), mode="bilinear", align_corners=False),
            )

        x = torch.randn(1, 3, 4, 4)

        gm = aot_export_joint_simple(
            f,
            [x],
            trace_joint=False,
            decompositions=torch.export.default_decompositions(),
        )
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(targets, [torch.ops.aten.upsample_bilinear2d.vec])

    def test_aot_export_simplified_empty_decomp_table_preserves_cia_ops(self):
        def f(x, y):
            return (torch.matmul(x, y),)

        x = torch.randn(2, 3)
        y = torch.randn(3, 4)

        gm = aot_export_joint_simple(
            f,
            [x, y],
            trace_joint=False,
            decompositions={},
        )
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(targets, [torch.ops.aten.matmul.default])

    def test_aot_export_simplified_none_decomp_table_keeps_raw_semantics(self):
        def f(x, y):
            return (torch.matmul(x, y),)

        x = torch.randn(2, 3)
        y = torch.randn(3, 4)

        gm = aot_export_joint_simple(
            f,
            [x, y],
            trace_joint=False,
            decompositions=None,
        )
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(targets, [torch.ops.aten.mm.default])

    def test_aot_export_simplified_joint_keeps_gradients(self):
        # Preserved CIA ops have no autograd kernel, so joint tracing must
        # keep decomposing them instead of dropping the gradients.
        def f(x, y):
            return (torch.matmul(x, y).sum(),)

        x = torch.randn(2, 3, requires_grad=True)
        y = torch.randn(3, 4, requires_grad=True)

        gm = aot_export_joint_simple(
            f,
            [x, y],
            trace_joint=True,
            decompositions={},
        )
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertNotIn(torch.ops.aten.matmul.default, targets)
        output_node = next(n for n in gm.graph.nodes if n.op == "output")
        self.assertTrue(all(out is not None for out in output_node.args[0]))
        self.assertEqual(len(output_node.args[0]), 3)

    def test_aot_export_simplified_keeps_existing_fake_rules(self):
        from torch._subclasses.fake_impls import _is_op_registered_to_fake_rule

        def f(x, y):
            return (torch.matmul(x, y),)

        ops = [torch.ops.aten.item.default, torch.ops.aten.nonzero_numpy.default]
        self.assertTrue(all(_is_op_registered_to_fake_rule(op) for op in ops))
        aot_export_joint_simple(
            f,
            [torch.randn(2, 3), torch.randn(3, 4)],
            trace_joint=False,
            decompositions={},
        )
        self.assertTrue(all(_is_op_registered_to_fake_rule(op) for op in ops))

    def test_aot_export_module_keeps_raw_decomposition_semantics(self):
        class M(torch.nn.Module):
            def forward(self, x, y):
                return (torch.matmul(x, y),)

        x = torch.randn(2, 3)
        y = torch.randn(3, 4)

        gm, _ = aot_export_module(
            M(),
            [x, y],
            trace_joint=False,
            decompositions={},
        )
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(targets, [torch.ops.aten.mm.default])

    def assertFwMetadataArtifact(self, records, name):
        payloads = [
            record.payload
            for record in records
            if record.metadata.get("artifact", {}).get("name") == name
        ]
        self.assertEqual(len(payloads), 1)
        self.assertIn("ViewAndMutationMeta", payloads[0])

    def test_aot_export_metadata_mutation_banned(self):
        def fn(p, x):
            x.t_()
            return (x * 2,)

        mod = TestMod(fn)
        inp = torch.randn(2, 4)
        export_calls = (
            lambda: aot_export_joint_simple(fn, [mod.p, inp], trace_joint=False),
            lambda: aot_export_joint_simple(fn, [mod.p, inp], trace_joint=True),
            lambda: aot_export_module(mod, [inp], trace_joint=False),
        )
        name = "aot_export_metadata_mutation_fw_metadata"
        for export_call in export_calls:
            with (
                self.assertLogs(trace_log, level=logging.DEBUG) as logs,
                self.assertRaisesRegex(
                    RuntimeError,
                    r"(?s)Found an input that received a metadata mutation.*by flat input index\): \[1\]",
                ) as cm,
            ):
                export_call()
            self.assertNotIn("ViewAndMutationMeta", str(cm.exception))
            self.assertIn(
                f"is logged to the structured trace as `{name}`", str(cm.exception)
            )
            self.assertFwMetadataArtifact(logs.records, name)

    def test_aot_export_forward_mutation_no_buffer_mut(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.buffer1 = torch.nn.Buffer(torch.ones(6, 4))

            def forward(self, x):
                x.add_(4)
                return (x.cos().sum() + self.buffer1.sum(),)

        mod = M()
        inp = torch.ones(6, 4)
        gm, sig = aot_export_module(mod, [inp], trace_joint=False)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1):
    add = torch.ops.aten.add.Tensor(arg1_1, 4);  arg1_1 = None
    cos = torch.ops.aten.cos.default(add)
    sum_1 = torch.ops.aten.sum.default(cos);  cos = None
    sum_2 = torch.ops.aten.sum.default(arg0_1);  arg0_1 = None
    add_1 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    return (add, add_1)""",
        )
        self.assertEqual(sig.user_inputs_to_mutate, {"add": "arg1_1"})

    def test_aot_export_forward_mutation_multiple_mut(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.buffer1 = torch.nn.Buffer(torch.ones(6, 4))

            def forward(self, x, y):
                y.add_(4)
                self.buffer1.add_(5)
                return (
                    x.cos().sum() + y.sin().sum(),
                    self.buffer1.sum(),
                )

        mod = M()
        inp = [torch.ones(6, 4), torch.zeros(6, 4)]
        gm, sig = aot_export_module(mod, inp, trace_joint=False)
        self.assertExpectedInline(
            str(gm.code).strip(),
            """\
def forward(self, arg0_1, arg1_1, arg2_1):
    add = torch.ops.aten.add.Tensor(arg2_1, 4);  arg2_1 = None
    add_1 = torch.ops.aten.add.Tensor(arg0_1, 5);  arg0_1 = None
    cos = torch.ops.aten.cos.default(arg1_1);  arg1_1 = None
    sum_1 = torch.ops.aten.sum.default(cos);  cos = None
    sin = torch.ops.aten.sin.default(add)
    sum_2 = torch.ops.aten.sum.default(sin);  sin = None
    add_2 = torch.ops.aten.add.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
    sum_3 = torch.ops.aten.sum.default(add_1)
    return (add_1, add, add_2, sum_3)""",
        )
        self.assertEqual(sig.user_inputs_to_mutate, {"add": "arg2_1"})
        self.assertEqual(sig.buffers_to_mutate, {"add_1": "buffer1"})

    def test_aot_export_input_mutation_on_input_requiring_grad_banned(self):
        class M(torch.nn.Module):
            def forward(self, x):
                x.add_(4)
                return (x,)

        mod = M()
        inp = torch.randn(2, requires_grad=True)
        gm, _ = aot_export_module(mod, [inp], trace_joint=False)
        self.assertExpectedInline(
            str(gm.graph).strip(),
            """\
graph():
    %arg0_1 : [num_users=1] = placeholder[target=arg0_1]
    %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg0_1, 4), kwargs = {})
    return (add, add)""",
        )

    def test_aot_export_input_mutation_on_parameter_banned(self):
        def fn(p, x):
            p.mul_(2)
            return (p + x,)

        mod = TestMod(fn)
        inp = torch.randn(2)
        with self.assertRaisesRegex(
            RuntimeError,
            "aot_export_joint_simple does not support input mutations. ViewAndMutationMeta",
        ):
            aot_export_joint_simple(fn, [mod.p, inp], trace_joint=False)
        with (
            patch.object(trace_log, "handlers", []),
            self.assertRaisesRegex(
                RuntimeError,
                r"(?s)Found a graph input that requires gradients, and received a mutation"
                r".*by flat input index\): \[0\]",
            ) as cm,
        ):
            aot_export_joint_simple(fn, [mod.p, inp], trace_joint=True)
        self.assertNotIn("ViewAndMutationMeta", str(cm.exception))
        self.assertIn("rerun with TORCH_TRACE", str(cm.exception))
        name = "aot_export_requires_grad_mutation_fw_metadata"
        with (
            self.assertLogs(trace_log, level=logging.DEBUG) as logs,
            self.assertRaisesRegex(
                RuntimeError, f"is logged to the structured trace as `{name}`"
            ) as cm,
        ):
            aot_export_joint_simple(fn, [mod.p, inp], trace_joint=True)
        self.assertNotIn("rerun with TORCH_TRACE", str(cm.exception))
        self.assertFwMetadataArtifact(logs.records, name)

        gm, _ = aot_export_module(mod, [inp], trace_joint=False)
        self.assertExpectedInline(
            str(gm.graph).strip(),
            """\
graph():
    %arg0_1 : [num_users=1] = placeholder[target=arg0_1]
    %arg1_1 : [num_users=1] = placeholder[target=arg1_1]
    %mul : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, 2), kwargs = {})
    %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, %arg1_1), kwargs = {})
    return (mul, add)""",
        )

    def test_aot_export_synthetic_bases_banned(self):
        def fn(p, x, y):
            x.mul_(2)
            return (x + y,)

        mod = TestMod(fn)
        inp = torch.randn(2)
        inp2 = inp.view(-1)
        with self.assertRaisesRegex(
            RuntimeError, "Encountered aliased inputs that are mutated"
        ):
            aot_export_joint_simple(fn, [mod.p, inp, inp2], trace_joint=False)
            aot_export_joint_simple(fn, [mod.p, inp, inp2], trace_joint=True)
            aot_export_module(mod, [inp, inp2], trace_joint=False)

    def test_aot_export_input_dupes_banned(self):
        def fn(p, x, y):
            x.mul_(2)
            return (x + y,)

        mod = TestMod(fn)
        inp = torch.randn(2)
        with self.assertRaisesRegex(
            RuntimeError, "Encountered duplicated inputs that are mutated in the graph"
        ):
            aot_export_joint_simple(fn, [mod.p, inp, inp], trace_joint=False)
            aot_export_joint_simple(fn, [mod.p, inp, inp], trace_joint=True)
            aot_export_module(mod, [inp, inp], trace_joint=False)

    def test_aot_export_multiple_outputs_require_grad_banned(self):
        def fn(p, x):
            out = p * x
            return out, out.sum()

        mod = TestMod(fn)
        inp = torch.randn(2)
        with self.assertRaisesRegex(
            RuntimeError,
            "Found an output of the forward that requires gradients, that was not",
        ):
            aot_export_module(mod, [inp], trace_joint=True, output_loss_index=1)

    @unittest.skipIf(IS_WINDOWS, "Windows isn't supported for this case")
    @unittest.skipIf(
        not torch._dynamo.is_dynamo_supported(), "Cond needs dynamo to run"
    )
    def test_aot_export_with_torch_cond(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                def true_fn(x):
                    y = x + 4
                    y.add_(5)
                    return x.cos()

                def false_fn(x):
                    y = x + 5
                    y.add_(6)
                    return x.sin()

                a = torch.cond(x.sum() > 4, true_fn, false_fn, [x])
                return (a + 3, a + 4)

        inp = torch.randn(3, 4)
        gm, _ = aot_export_module(M(), (inp,), trace_joint=False)
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, arg0_1):
    sum_1 = torch.ops.aten.sum.default(arg0_1)
    gt = torch.ops.aten.gt.Scalar(sum_1, 4);  sum_1 = None
    true_graph_0 = self.true_graph_0
    false_graph_0 = self.false_graph_0
    cond = torch.ops.higher_order.cond(gt, true_graph_0, false_graph_0, (arg0_1,));  gt = true_graph_0 = false_graph_0 = arg0_1 = None
    getitem = cond[0];  cond = None
    add = torch.ops.aten.add.Tensor(getitem, 3)
    add_1 = torch.ops.aten.add.Tensor(getitem, 4);  getitem = None
    return (add, add_1)""",
        )

        self.assertExpectedInline(
            gm.true_graph_0.code.strip(),
            """\
def forward(self, arg0_1):
    cos = torch.ops.aten.cos.default(arg0_1);  arg0_1 = None
    return (cos,)""",
        )

        self.assertExpectedInline(
            gm.false_graph_0.code.strip(),
            """\
def forward(self, arg0_1):
    sin = torch.ops.aten.sin.default(arg0_1);  arg0_1 = None
    return (sin,)""",
        )

    def test_aot_export_simplified_pytrees_banned(self):
        def fn(inps):
            return (inps[0] + inps[1],)

        inp1 = torch.randn(2)
        inp2 = torch.randn(2)
        inps = [inp1, inp2]
        with self.assertRaisesRegex(
            RuntimeError,
            "aot_export_joint_simple requires individual inputs not to be pytrees",
        ):
            aot_export_joint_simple(fn, [inps], trace_joint=False)
            aot_export_joint_simple(fn, [inps], trace_joint=True)

    def test_aot_export_functionalized_rng_banned(self):
        def fn(p, x):
            return (p + x,)

        mod = TestMod(fn)
        inp = torch.randn(2)
        with (
            patch("functorch.compile.config.functionalize_rng_ops", True),
            self.assertRaisesRegex(
                RuntimeError,
                "Functionalized RNG is not currently supported in the aot_export",
            ),
        ):
            aot_export_joint_simple(fn, [mod.p, inp], trace_joint=False)
            aot_export_joint_simple(fn, [mod.p, inp], trace_joint=True)
            aot_export_module(mod, [inp], trace_joint=False)

    def test_aot_export_unbacked_arg(self):
        class M(torch.nn.Module):
            def forward(self):
                full = torch.full((), 11)
                i0 = full.item()
                return (torch.full((i0,), 0),)

        gm, _ = aot_export_module(
            mod=M(), args=(), trace_joint=False, dynamic_shapes=True
        )
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self):
    full = torch.ops.aten.full.default([], 11, device = device(type='cpu'), pin_memory = False)
    _local_scalar_dense = torch.ops.aten._local_scalar_dense.default(full);  full = None
    full_1 = torch.ops.aten.full.default([_local_scalar_dense], 0, device = device(type='cpu'), pin_memory = False);  _local_scalar_dense = None
    return (full_1,)""",
        )

    def test_aot_export_input_mutation(self):
        def f(x, buf):
            buf.add_(1)
            return buf * x

        x = torch.randn(2, requires_grad=True)
        buf = torch.zeros(2, requires_grad=False)

        gm, _, _, _ = _aot_export_function(
            f,
            (x, buf),
            decompositions={},
            num_params_buffers=1,
            no_tangents=False,
            pre_dispatch=False,
            dynamic_shapes=False,
            keep_input_mutations=True,
            kwargs={},
        )
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, primals, tangents):
    primals_1, primals_2, tangents_1, = fx_pytree.tree_flatten_spec([primals, tangents], self._in_spec)
    add = torch.ops.aten.add.Tensor(primals_2, 1)
    mul = torch.ops.aten.mul.Tensor(add, primals_1);  primals_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, add);  tangents_1 = None
    copy_ = torch.ops.aten.copy_.default(primals_2, add);  primals_2 = add = copy_ = None
    return pytree.tree_unflatten([mul, mul_1, None], self._out_spec)""",
        )


def _make_effectful_op(name):
    @torch.library.custom_op(f"test::{name}", mutates_args=())
    def op(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @op.register_fake
    def _(x):
        return torch.empty_like(x)

    return op


class _OpaqueScaleForTest(torch._custom_class_base.CustomClassBase):
    def __init__(self, scale: float):
        self.scale = scale


class TestPartitioning(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_recompute_partitioning(self):
        def fn(a, b):
            return torch.sin(torch.sin(a)) + b

        # Reference calculation
        ref_a = torch.rand(10, 10, requires_grad=True)
        ref_b = torch.rand(10, 10, requires_grad=True)
        ref = fn(ref_a, ref_b)
        ref.sum().backward()

        # Compiled function calculation
        res_a = ref_a.detach().clone().requires_grad_(True)
        res_b = ref_b.detach().clone().requires_grad_(True)

        def compile_fn(x, _):
            return x

        compiled_fn = compiled_function(
            fn, compile_fn, compile_fn, min_cut_rematerialization_partition
        )
        res = compiled_fn(res_a, res_b)
        res.sum().backward()
        if not torch.allclose(ref, res, atol=1e-3, rtol=1e-3):
            raise AssertionError("ref and res not allclose")
        if not torch.allclose(ref_a.grad, res_a.grad, atol=1e-3, rtol=1e-3):
            raise AssertionError("ref_a.grad and res_a.grad not allclose")
        if not torch.allclose(ref_b.grad, res_b.grad, atol=1e-3, rtol=1e-3):
            raise AssertionError("ref_b.grad and res_b.grad not allclose")

    def test_training_graphs_only_formatted_when_logged(self):
        def compile_and_count_prints():
            x = torch.randn(4, requires_grad=True)
            with patch.object(
                torch.fx.GraphModule,
                "print_readable",
                autospec=True,
                side_effect=torch.fx.GraphModule.print_readable,
            ) as print_readable:
                aot_function(lambda x: x.sin().exp(), nop)(x).sum().backward()
            self.assertEqual(x.grad, x.cos() * x.sin().exp())
            return print_readable.call_count

        with patch.object(trace_log, "handlers", []):
            self.assertEqual(compile_and_count_prints(), 0)

        with self.assertLogs(trace_log, level=logging.DEBUG) as logs:
            self.assertGreater(compile_and_count_prints(), 0)
        for name in ("aot_joint_graph", "aot_forward_graph", "aot_backward_graph"):
            (payload,) = (r.payload for r in logs.records if name in r.metadata)
            self.assertIn("def forward(", payload)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_partitioned_modules_are_lazy(self):
        modules = []

        def partition_fn(joint_module, joint_inputs, **kwargs):
            with _use_lazy_graph_module(True):
                modules.extend(
                    min_cut_rematerialization_partition(
                        joint_module, joint_inputs, **kwargs
                    )
                )
            for module in modules:
                self.assertIsInstance(module, _LazyGraphModule)
                self.assertTrue(module._needs_recompile())
            return tuple(modules)

        x = torch.randn(4, requires_grad=True)
        fn = aot_function(lambda x: x.sin().exp(), nop, partition_fn=partition_fn)
        fn(x).sum().backward()
        self.assertEqual(len(modules), 2)
        self.assertEqual(x.grad, x.cos() * x.sin().exp())

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize(
        "partition_fn,num_backward_extractions",
        [
            (min_cut_rematerialization_partition, 1),
            # Saves the output of exp, which the backward then turns out not to use.
            (default_partition, 2),
        ],
        name_fn=lambda partition_fn, _: partition_fn.__name__,
    )
    def test_backward_extracted_again_only_if_inputs_change(
        self, partition_fn, num_backward_extractions
    ):
        from torch._functorch import partitioners

        x = torch.randn(4, requires_grad=True)
        with patch.object(
            partitioners,
            "_extract_graph_with_inputs_outputs",
            side_effect=partitioners._extract_graph_with_inputs_outputs,
        ) as extract:
            fn = aot_function(lambda x: x.sin().exp(), nop, partition_fn=partition_fn)
            out = fn(x)
        subgraphs = [call.args[4] for call in extract.call_args_list]
        self.assertEqual(subgraphs.count("backward"), num_backward_extractions)
        out.sum().backward()
        self.assertEqual(x.grad, x.cos() * x.sin().exp())

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_partitioned_backward_nodes_are_backward_tagged(self):
        from torch._functorch.partitioners import CheckpointPolicy

        def run(partition_fn):
            bw_gm = None

            def fw_compiler(gm, _):
                return make_boxed_func(gm.forward)

            def bw_compiler(gm, _):
                nonlocal bw_gm
                bw_gm = gm
                return make_boxed_func(gm.forward)

            def fn(x):
                y = torch.sin(x)
                return torch.cos(y).sum()

            x = torch.randn(4, 4, requires_grad=True)
            compiled_fn = aot_function(
                fn,
                fw_compiler=fw_compiler,
                bw_compiler=bw_compiler,
                partition_fn=partition_fn,
            )

            compiled_fn(x).backward()

            if bw_gm is None:
                raise AssertionError("backward graph was not captured")

            backward_nodes = [
                node
                for node in bw_gm.graph.nodes
                if node.op in ("call_function", "get_attr")
            ]
            self.assertTrue(backward_nodes)
            self.assertTrue(
                all(
                    node.meta.get("autograd_backward", False) for node in backward_nodes
                )
            )
            return bw_gm

        run(default_partition)

        def min_cut_with_forced_recompute(joint_gm, joint_inputs, **kwargs):
            for node in joint_gm.graph.nodes:
                if node.op == "call_function" and node.target in {
                    torch.ops.aten.sin.default,
                    torch.ops.aten.cos.default,
                }:
                    node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
            return min_cut_rematerialization_partition(joint_gm, joint_inputs, **kwargs)

        bw_gm = run(min_cut_with_forced_recompute)
        forward_origin_recomputed_nodes = [
            node
            for node in bw_gm.graph.nodes
            if node.op == "call_function"
            and node.target
            in {
                torch.ops.aten.sin.default,
                torch.ops.aten.cos.default,
            }
            and node.meta.get("partitioner_tag") == "is_forward"
        ]
        self.assertTrue(forward_origin_recomputed_nodes)
        self.assertTrue(
            all(
                node.meta.get("autograd_backward", False)
                for node in forward_origin_recomputed_nodes
            )
        )

    def test_meta_tensor_inplace_op(self):
        # Following module results in inplace ops while tracing. The test checks
        # that the meta tensor information is stored for inplace ops.
        class MockModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(3072, 768, requires_grad=True)
                )
                self.bias = torch.nn.Parameter(torch.randn(3072, requires_grad=True))

            def forward(self, add_4):
                linear_4 = torch.nn.functional.linear(
                    add_4, self.weight, bias=self.bias
                )
                gelu = torch.nn.functional.gelu(linear_4)
                return gelu

        def check_meta_tensor(fx_g, _):
            for node in fx_g.graph.nodes:
                if node.op != "output":
                    if "tensor_meta" not in node.meta:
                        raise AssertionError(
                            f"Expected 'tensor_meta' in node.meta for {node}"
                        )
            return fx_g

        inp0 = torch.randn(16, 128, 768, requires_grad=True)
        inputs = [
            inp0,
        ]
        mod = MockModule().to(device="cpu")
        aot_mod = aot_module(mod, fw_compiler=check_meta_tensor)
        aot_mod(*inputs)

    def test_default_partitioner_getitem(self):
        mod = nn.LayerNorm([10])

        def f(x, mod_weight, mod_bias):
            return torch.nn.functional.layer_norm(
                x, [10], mod_weight, mod_bias, eps=1e-6
            )

        fw_graph, bw_graph = get_fw_bw_graph(
            f,
            [torch.randn(3, 10, requires_grad=True), mod.weight, mod.bias],
            partitioner=default_partition,
        )
        self.assertEqual(get_num_ins_outs(fw_graph), (3, 6))
        self.assertEqual(get_num_ins_outs(bw_graph), (6, 3))

    def test_extract_fwd_bwd_modules_omit_aot_autograd_runtime(self):
        """Test splitting a backward graph into dI/dW subgraphs using
        omit_aot_autograd_runtime and ignore_must_be_in_fw_bw."""
        from torch._functorch.partitioners import is_sym_node

        def f(x, w):
            return ((x @ w).sum(),)

        x = torch.randn(4, 4, requires_grad=True)
        w = torch.randn(4, 4, requires_grad=True)
        joint = aot_export_joint_simple(f, [x, w], trace_joint=True)
        fw_g, bw_g = default_partition(joint, [x, w], num_fwd_outputs=1)

        # Run reference full backward
        fw_outs = fw_g(x.detach(), w.detach())
        activations = fw_outs[1:]
        grad_out = torch.ones_like(fw_outs[0])
        full_bw = bw_g(*activations, grad_out)

        # Re-partition bw_g into dI (grad_x) and dW (grad_w),
        # mimicking the split_dI_dW pattern.
        # NOTE: placeholder names are load-bearing for the partitioner —
        # _is_primal / _is_tangent classify nodes by checking substrings of
        # node.target (e.g. "tangents" in target → is_tangent). We must create
        # new placeholder nodes (not just rename) so the target is also updated.
        bw_gm = copy.deepcopy(bw_g)
        for p in list(bw_gm.graph.find_nodes(op="placeholder")):
            if p.name.startswith("tangent"):
                with bw_gm.graph.inserting_before(p):
                    new_p = bw_gm.graph.placeholder(f"not_tngnt{p.name[8:]}")
                    new_p.meta.update(p.meta)
                    p.replace_all_uses_with(new_p)
                    bw_gm.graph.erase_node(p)
        bw_gm.recompile()

        num_di = 1  # first output = grad_x
        di_outs, dw_outs, di_descs, _ = _extract_fwd_bwd_outputs(
            bw_gm, num_fwd_outputs=num_di
        )
        args = list(bw_gm.graph.find_nodes(op="placeholder"))
        di_graph = _extract_graph_with_inputs_outputs(
            bw_gm.graph,
            args,
            di_outs,
            di_descs,
            "forward",
            ignore_must_be_in_fw_bw=True,
        )
        di_names = {n.name for n in di_graph.nodes if n.op != "output"}

        saved_values = [
            n
            for n in bw_gm.graph.nodes
            if n.name in di_names
            and not is_sym_node(n)
            and "tensor_meta" in n.meta
            and any(n2.name not in di_names for n2 in n.users)
        ]

        di_mod, dw_mod = _extract_fwd_bwd_modules(
            bw_gm,
            saved_values,
            saved_sym_nodes=[],
            num_fwd_outputs=num_di,
            ignore_must_be_in_fw_bw=True,
            omit_aot_autograd_runtime=True,
        )

        # Verify graph structure
        def ph_names(gm):
            return [n.name for n in gm.graph.find_nodes(op="placeholder")]

        self.assertFalse(any(n.startswith("tangent") for n in ph_names(di_mod)))
        self.assertFalse(any(n.startswith("tangent") for n in ph_names(dw_mod)))

        # Verify numerics: dI + dW matches full backward
        bw_inputs = [*activations, grad_out]
        di_outs = di_mod(*bw_inputs)
        grad_x = di_outs[:num_di]
        dw_inputs = di_outs[num_di:]
        grad_w = dw_mod(*dw_inputs)
        if not isinstance(grad_w, (list, tuple)):
            grad_w = [grad_w]
        self.assertEqual(grad_x[0], full_bw[0])
        self.assertEqual(grad_w[0], full_bw[1])

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_partitioner_raise_getitems(self):
        def f(x):
            y = torch.split(x, x.size(0) // 2, dim=0)
            a = y[0].sin()
            b = y[1].cos()
            return a + b

        _, bw_graph = get_fw_bw_graph(f, [torch.randn(4, 4, requires_grad=True)])

        self.assertExpectedInline(
            bw_graph.code.strip(),
            """\
def forward(self, primals_1, tangents_1):
    split = torch.ops.aten.split.Tensor(primals_1, 2);  primals_1 = None
    getitem_1 = split[1]
    getitem = split[0];  split = None
    sin_1 = torch.ops.aten.sin.default(getitem_1);  getitem_1 = None
    neg = torch.ops.aten.neg.default(sin_1);  sin_1 = None
    mul = torch.ops.aten.mul.Tensor(tangents_1, neg);  neg = None
    cos_1 = torch.ops.aten.cos.default(getitem);  getitem = None
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, cos_1);  tangents_1 = cos_1 = None
    cat = torch.ops.aten.cat.default([mul_1, mul]);  mul_1 = mul = None
    return (cat,)""",
        )

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_custom_partitioner_fn(self):
        class MyCustomPartitionerFn(CustomPartitionerFn):
            def __init__(self):
                super().__init__()
                self.called = False

            def __call__(self, gm, joint_inputs, **kwargs):
                self.called = True
                return min_cut_rematerialization_partition(gm, joint_inputs, **kwargs)

            def uuid(self):
                return None

        def f(x):
            return x.cos().cos()

        inp = [torch.randn((4, 4), requires_grad=True)]
        custom_partitioner_fn = MyCustomPartitionerFn()
        fw_graph, bw_graph = get_fw_bw_graph(f, inp, partitioner=custom_partitioner_fn)
        self.assertTrue(custom_partitioner_fn.called)
        self.assertExpectedInline(
            fw_graph.code.strip(),
            """\
def forward(self, primals_1):
    cos = torch.ops.aten.cos.default(primals_1)
    cos_1 = torch.ops.aten.cos.default(cos);  cos = None
    return (cos_1, primals_1)""",
        )
        self.assertExpectedInline(
            bw_graph.code.strip(),
            """\
def forward(self, primals_1, tangents_1):
    cos = torch.ops.aten.cos.default(primals_1)
    sin = torch.ops.aten.sin.default(cos);  cos = None
    neg = torch.ops.aten.neg.default(sin);  sin = None
    mul = torch.ops.aten.mul.Tensor(tangents_1, neg);  tangents_1 = neg = None
    sin_1 = torch.ops.aten.sin.default(primals_1);  primals_1 = None
    neg_1 = torch.ops.aten.neg.default(sin_1);  sin_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(mul, neg_1);  mul = neg_1 = None
    return (mul_1,)""",
        )

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_partitioner_save_shape(self):
        def f(x):
            s = x.sum(dim=1)
            return s

        inp = [torch.ones([10, 10], requires_grad=True)]
        fw_graph, bw_graph = get_fw_bw_graph(f, inp, dynamic=True)
        _, fw_output = get_ins_outs(fw_graph)
        # Both dims of the square input share one symbol, so one size is saved.
        self.assertEqual(get_num_ins_outs(fw_graph), (1, 2))
        self.assertEqual(get_num_ins_outs(bw_graph), (2, 1))
        self.assertEqual(str(fw_output[0]), "sum_1")
        # make sure we don't do the suboptimal thing of saving the bigger primals input to sum,
        # rather than saving the sizes of the primals input for use in backward expand
        self.assertEqual(str(fw_output[1]), "sym_size_int")

        inp = [
            torch.randn(10, requires_grad=True),
            torch.randn((3, 10), requires_grad=True),
            torch.randn((2, 10), requires_grad=True),
        ]

        def f(a, b, c):
            # tried to test what happens if we save a size tuple in the graph;
            # turns out we never will due to how we trace, but this is probably
            # still a good test case for various size manipulations
            sb = torch.ops.aten.sym_size(b)
            sc = c.size()
            x = sb[0] + sc[0]
            a_sz = (x, a.size(0))
            return torch.cat([a.expand(a_sz), b, c])

        fw_graph, bw_graph = get_fw_bw_graph(f, inp, dynamic=True)
        self.assertEqual(get_num_ins_outs(fw_graph), (3, 4))
        self.assertEqual(get_num_ins_outs(bw_graph), (4, 3))
        _, outs = get_ins_outs(fw_graph)
        self.assertTrue(all(is_sym_node(n) for n in outs[1:]))

    def test_default_partitioner_output_tensor_shape_tensor(self):
        inp = [
            torch.randn(10, requires_grad=True),
            torch.randn((3, 10), requires_grad=True),
            torch.randn((2, 10), requires_grad=True),
            torch.randn((10, 1), requires_grad=True),
        ]

        def f(a, b, c, d):
            # Try to force symints intermixed with outputs in the function's returns
            sb = b.size()
            sc = c.size()
            x = sb[0] + sc[0]
            a_sz = (x, a.size(0))
            cat = torch.cat([a.expand(a_sz), b, c])
            mm = torch.mm(cat, d)
            mm2 = torch.mm(
                mm, a.view(mm.size(1), a.size(0))
            )  # this saves 4 new ints for backward. why?
            # and what do i have to do to make it save a tensor for backward?
            return cat, sb, c, mm2

        fw_graph_cell = [None]
        bw_graph_cell = [None]
        compiled_outs = aot_function(
            f,
            fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
            bw_compiler=partial(extract_graph, graph_cell=bw_graph_cell),
            partition_fn=default_partition,
            decompositions=default_decompositions,
            dynamic=True,
        )(*inp)
        fw_graph = fw_graph_cell[0]
        (compiled_outs[0].sum() + compiled_outs[2].sum()).backward()
        bw_graph = bw_graph_cell[0]

        # in the fwd graph, 13 outs because:
        # - 5 original outputs (sb is a tuple, gets expanded to 2 symints)
        # - 8 saved outputs for backward: 5 tensors, 3 symints
        self.assertEqual(get_num_ins_outs(fw_graph), (4, 13))
        # in the bwd graph, 10 inputs (grad outs) because:
        # - The fwd graph had 13 outputs
        # - 1 was a view of an input, which gets regenerated outside of the graph
        #   and doesn't participate in the backward
        # - 2 user outs were symints (b.size()), which don't get tangents in the backward
        self.assertEqual(get_num_ins_outs(bw_graph), (10, 4))
        _, fw_graph_out_nodes = get_ins_outs(fw_graph)
        self.assertEqual(
            # fw outputs include b.size() which expands to 2 symints,
            #
            # TODO(whc)- are the saved-tensors/saved-symints correct here?
            # i just made the test pass based on what default partition did
            # Of the 5 original forward outputs, the 4th (c) is an input,
            # which won't show up in the compiled forward graph
            [False, True, True, False, False] + [False] * 4 + [True] * 4,
            [is_sym_node(n) for n in fw_graph_out_nodes],
        )

        real_outs = f(*inp)
        self.assertEqual(compiled_outs, real_outs)
        self.assertTrue(isinstance(real_outs[1], torch.Size))

        # TODO(whc) we should learn to return torch.Sizes
        self.assertFalse(isinstance(compiled_outs[1], torch.Size))

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_partitioner_output_tensor_shape_tensor(self):
        inp = [
            torch.randn(10, requires_grad=True),
            torch.randn((3, 10), requires_grad=True),
            torch.randn((2, 10), requires_grad=True),
            torch.randn((10, 1), requires_grad=True),
        ]

        def f(a, b, c, d):
            # Try to force symints intermixed with outputs in the function's returns
            sb = b.size()
            sc = c.size()
            x = sb[0] + sc[0]
            a_sz = (x, a.size(0))
            cat = torch.cat([a.expand(a_sz), b, c])
            mm = torch.mm(cat, d)
            mm2 = torch.mm(
                mm, a.view(mm.size(1), a.size(0))
            )  # this saves 4 new ints for backward. why?
            # and what do i have to do to make it save a tensor for backward?
            return cat, sb, c, mm2

        fw_graph_cell = [None]
        bw_graph_cell = [None]
        compiled_outs = aot_function(
            f,
            fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
            bw_compiler=partial(extract_graph, graph_cell=bw_graph_cell),
            partition_fn=min_cut_rematerialization_partition,
            decompositions=default_decompositions,
            dynamic=True,
        )(*inp)
        fw_graph = fw_graph_cell[0]
        (compiled_outs[0].sum() + compiled_outs[2].sum()).backward()
        bw_graph = bw_graph_cell[0]

        self.assertEqual(get_num_ins_outs(fw_graph), (4, 12))
        self.assertEqual(get_num_ins_outs(bw_graph), (9, 4))
        _, fw_graph_out_nodes = get_ins_outs(fw_graph)
        self.assertEqual(
            # fw outputs include b.size() which expands to 2 symints,
            # then 4 tensors (transposes of matrices used for mm) are saved
            # finally 3 symints are saved
            [False, True, True, False, False] + [False] * 4 + [True] * 3,
            [is_sym_node(n) for n in fw_graph_out_nodes],
        )

        real_outs = f(*inp)
        self.assertEqual(compiled_outs, real_outs)
        self.assertTrue(isinstance(real_outs[1], torch.Size))

        # TODO(whc) we should learn to return torch.Sizes
        self.assertFalse(isinstance(compiled_outs[1], torch.Size))

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_partitioner(self):
        def f(x):
            return x.cos().cos().cos()

        fw_graph, bw_graph = get_fw_bw_graph(f, [torch.randn(3, requires_grad=True)])
        self.assertEqual(get_num_ins_outs(fw_graph), (1, 2))
        self.assertEqual(get_num_ins_outs(bw_graph), (2, 1))

        def f(a, b, c, d):
            x = a + b + c + d
            return x.cos().cos()

        fw_graph, bw_graph = get_fw_bw_graph(
            f, [torch.randn(3, requires_grad=True) for _ in range(4)]
        )
        self.assertEqual(get_num_ins_outs(fw_graph), (4, 2))
        self.assertEqual(get_num_ins_outs(bw_graph), (2, 4))

    def test_contiguous(self):
        # The test simulates the condition where transpose followed by view
        # happens in the backward pass.
        # https://discuss.pytorch.org/t/error-on-transpose-and-view/434
        def f(x):
            return x.view(2, 3).t()

        inp = torch.randn(6, requires_grad=True)
        out = aot_function(f, nop)(inp)
        torch.autograd.grad(out, inp, torch.randn(3, 2))

    def test_preserve_random(self):
        def fn(x):
            return torch.nn.functional.dropout(x, 0.5) + x

        x = torch.randn(4)

        torch.manual_seed(0)
        ref = fn(x)

        torch.manual_seed(0)
        aot_fn = aot_function(fn, nop)
        res = aot_fn(x)

        if not torch.allclose(ref, res):
            raise AssertionError("ref and res not allclose")

    # https://github.com/pytorch/pytorch/issues/110666
    def test_generate_gives_inference_graph(self):
        # We expect this to give an inference graph
        def generate(x):
            with torch.no_grad():
                return torch.mul(x, x)

        inference_graph_cell = [None]
        inference_compiler = make_boxed_compiler(
            partial(extract_graph, graph_cell=inference_graph_cell)
        )
        aot_fn = aot_function(generate, nop, inference_compiler=inference_compiler)
        # Even though x requires grad, we should still get an inference graph
        x = torch.randn(4, requires_grad=True)
        aot_fn(x)
        self.assertTrue(inference_graph_cell[0] is not None)

    def test_quantize_activation_duplicate_nodes(self):
        """Test both quantize_activation_fw and quantize_activation_bw handle duplicate nodes correctly"""
        import torch.fx as fx
        from torch._functorch.partitioners import (
            quantize_activation_bw,
            quantize_activation_fw,
        )
        from torch._subclasses.fake_tensor import extract_tensor_metadata

        # Mock the inductor config
        with patch.dict(
            "torch._inductor.config.post_grad_fusion_options",
            {
                "activation_quantization_aten_pass": {
                    "allowed_dtypes": "torch.bfloat16",
                    "size_in_mb": 1,
                    "use_scaling": True,
                    "exclude_primals": False,
                    "skip_dynamo_guards": True,
                    "quantize_dynamic_shape": False,
                    "quant_type": "torch.float16",  # float8_e5m2 must be GPU
                }
            },
        ):
            # Test Forward Graph with duplicate nodes
            fwd_graph = fx.Graph()

            # Create input nodes
            x = fwd_graph.placeholder("x")
            x.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            x.meta["tensor_meta"] = extract_tensor_metadata(x.meta["val"])

            y = fwd_graph.placeholder("y")
            y.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            y.meta["tensor_meta"] = extract_tensor_metadata(y.meta["val"])

            # Create a computation node that will be duplicated in outputs
            mul_node = fwd_graph.call_function(torch.ops.aten.mul.Tensor, (x, y))
            mul_node.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            mul_node.meta["tensor_meta"] = extract_tensor_metadata(mul_node.meta["val"])
            mul_node.meta["saved_for_quantization"] = True

            # Create another node
            add_node = fwd_graph.call_function(torch.ops.aten.add.Tensor, (x, y))
            add_node.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            add_node.meta["tensor_meta"] = extract_tensor_metadata(add_node.meta["val"])

            # Create output with DUPLICATE nodes - mul_node appears at positions 0 and 2
            fwd_graph.output((mul_node, add_node, mul_node))

            # Test the forward quantization function
            quantize_activation_fw(fwd_graph)

            # Get the forward output node
            fwd_output_node = fwd_graph.find_nodes(op="output")[0]
            fwd_output_args = fwd_output_node.args[0]

            # Verify forward graph has the correct structure
            self.assertGreaterEqual(
                len(fwd_output_args), 3, "Should have at least the original 3 outputs"
            )

            # Check that positions 0 and 2 reuse the same quantized node
            pos_0_node = fwd_output_args[0]
            pos_2_node = fwd_output_args[2]

            # Both should be quantized nodes
            self.assertTrue(
                pos_0_node.name.startswith("fp8_quant_"),
                lambda msg: f"{msg}\nPosition 0 should be quantized node, got: {pos_0_node.name}",
            )
            self.assertTrue(
                pos_2_node.name.startswith("fp8_quant_"),
                lambda msg: f"{msg}\nPosition 2 should be quantized node, got: {pos_2_node.name}",
            )

            # The shared quantized node should have the first occurrence position in its name
            self.assertIn(
                "_pos_0",
                pos_0_node.name,
                lambda msg: f"{msg}\nShared quantized node should have '_pos_0' in name: {pos_0_node.name}",
            )
            self.assertIn(
                "_pos_2",
                pos_2_node.name,
                lambda msg: f"{msg}\nShared quantized node should have '_pos_2' in name: {pos_2_node.name}",
            )
            # Find scale nodes in the forward output
            fwd_scale_nodes = [
                node for node in fwd_output_args if "fp8_scale_" in node.name
            ]
            self.assertEqual(
                len(fwd_scale_nodes),
                2,
                "Should have exactly 2 scale node (shared for both quantized instances)",
            )

            # Test Backward Graph with duplicate nodes
            bwd_graph = fx.Graph()

            # Create backward placeholders corresponding to forward outputs
            quant_input1 = bwd_graph.placeholder("fp8_quant_pos_0_mul_tensor")
            quant_input1.meta["val"] = torch.randn(100, 100, dtype=torch.float16)
            quant_input1.meta["tensor_meta"] = extract_tensor_metadata(
                quant_input1.meta["val"]
            )
            quant_input1.meta["saved_for_quantization"] = True
            quant_input1.meta["dequant_type"] = torch.bfloat16

            add_input = bwd_graph.placeholder("add")
            add_input.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            add_input.meta["tensor_meta"] = extract_tensor_metadata(
                add_input.meta["val"]
            )

            quant_input2 = bwd_graph.placeholder("fp8_quant_pos_2_mul_tensor")
            quant_input2.meta["val"] = torch.randn(100, 100, dtype=torch.float16)
            quant_input2.meta["tensor_meta"] = extract_tensor_metadata(
                quant_input2.meta["val"]
            )
            quant_input2.meta["saved_for_quantization"] = True
            quant_input2.meta["dequant_type"] = torch.bfloat16

            # Add scale node (would come from forward)
            scale_input = bwd_graph.placeholder("fp8_scale_pos_0_mul_tensor")
            scale_input.meta["val"] = torch.randn(100, 100, dtype=torch.float32)
            scale_input.meta["tensor_meta"] = extract_tensor_metadata(
                scale_input.meta["val"]
            )

            scale_input2 = bwd_graph.placeholder("fp8_scale_pos_2_mul_tensor")
            scale_input2.meta["val"] = torch.randn(100, 100, dtype=torch.float32)
            scale_input2.meta["tensor_meta"] = extract_tensor_metadata(
                scale_input.meta["val"]
            )
            # Create some backward computation using both quantized inputs
            grad_output1 = bwd_graph.placeholder("tangents_1")
            grad_output1.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            grad_output1.meta["tensor_meta"] = extract_tensor_metadata(
                grad_output1.meta["val"]
            )

            grad_output2 = bwd_graph.placeholder("tangents_2")
            grad_output2.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            grad_output2.meta["tensor_meta"] = extract_tensor_metadata(
                grad_output2.meta["val"]
            )

            # Create backward operations using the quantized inputs
            mul_bwd1 = bwd_graph.call_function(
                torch.ops.aten.mul.Tensor, (quant_input1, grad_output1)
            )
            mul_bwd1.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            mul_bwd1.meta["tensor_meta"] = extract_tensor_metadata(mul_bwd1.meta["val"])

            mul_bwd2 = bwd_graph.call_function(
                torch.ops.aten.mul.Tensor, (quant_input2, grad_output2)
            )
            mul_bwd2.meta["val"] = torch.randn(100, 100, dtype=torch.bfloat16)
            mul_bwd2.meta["tensor_meta"] = extract_tensor_metadata(mul_bwd2.meta["val"])

            # Create output
            bwd_graph.output((mul_bwd1, mul_bwd2))

            # Test the backward quantization function
            quantize_activation_bw(bwd_graph)

            # Verify backward graph processing
            bwd_placeholders = list(bwd_graph.find_nodes(op="placeholder"))
            quantized_placeholders = [
                p for p in bwd_placeholders if "fp8_quant_" in p.name
            ]
            scale_placeholders = [p for p in bwd_placeholders if "fp8_scale_" in p.name]

            # Should have processed the quantized placeholders
            self.assertGreater(
                len(quantized_placeholders), 0, "Should have quantized placeholders"
            )
            self.assertGreater(
                len(scale_placeholders), 0, "Should have scale placeholders"
            )

            # Check that dequantization operations were added
            dequant_operations = [
                node
                for node in bwd_graph.nodes
                if node.op == "call_function"
                and "convert_element_type" in str(node.target)
            ]

            # Should have dequantization operations for each quantized input that was processed
            self.assertGreater(
                len(dequant_operations),
                0,
                "Should have dequantization operations in backward graph",
            )

            # Verify the backward graph users were properly updated
            for quant_placeholder in quantized_placeholders:
                # The quantized placeholder should not be directly used in final operations
                # (it should be replaced by dequantized versions)
                direct_users = [
                    user
                    for user in quant_placeholder.users
                    if user.op == "call_function" and "mul" in str(user.target)
                ]
                # Direct usage should be minimal (only for dequantization chain)
                self.assertLessEqual(
                    len(direct_users),
                    1,
                    lambda msg: f"{msg}\nQuantized placeholder {quant_placeholder.name} should have minimal direct users",
                )

    def test_quantize_activation_segment_placement_and_lint(self):
        import torch.fx as fx
        from torch._functorch._aot_autograd._partitioner_quantization import (
            enable_activation_quantization,
            perform_fp8_activation_quantization,
        )
        from torch._functorch._aot_autograd.descriptors import (
            PlainAOTOutput,
            SavedForBackwardsAOTOutput,
            SavedForBackwardsNoVcCheckAOTOutput,
        )
        from torch._inductor.lowering import _has_saved_lowp_output_use
        from torch._library.fake_class_registry import FakeScriptObject
        from torch._subclasses.fake_tensor import (
            extract_tensor_metadata,
            FakeTensorMode,
        )
        from torch.fx.experimental._backward_state import BackwardState
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        from torch.utils._ordered_set import OrderedSet

        def make_opaque():
            return FakeScriptObject(object(), "dummy_opaque", None)

        def build_modules():
            shape_env = ShapeEnv()
            fake_mode = FakeTensorMode(shape_env=shape_env)
            with fake_mode:
                s0_val = shape_env.create_unbacked_symint()
                t_val = torch.randn(100, 100, dtype=torch.bfloat16)

            fwd_g = fx.Graph()
            x = fwd_g.placeholder("primals_1")
            x.meta["val"] = t_val
            x.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            opq = fwd_g.placeholder("opq")
            opq.meta["val"] = make_opaque()
            sym = fwd_g.placeholder("s0")
            sym.meta["val"] = s0_val

            no_vc = fwd_g.call_function(torch.ops.aten.sin.default, (x,))
            no_vc.meta["val"] = t_val
            no_vc.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            no_vc.meta["saved_tensor_with_no_vc_check"] = True

            vc0 = fwd_g.call_function(torch.ops.aten.mul.Tensor, (x, x))
            vc0.meta["val"] = t_val
            vc0.meta["tensor_meta"] = extract_tensor_metadata(t_val)

            vc1 = fwd_g.call_function(torch.ops.aten.sub.Tensor, (x, x))
            vc1.meta["val"] = t_val
            vc1.meta["tensor_meta"] = extract_tensor_metadata(t_val)

            # Give vc1 (passed as static so it stays unquantized) a forward user
            # so _has_saved_lowp_output_use exercises Inductor's descriptor lookup.
            u0 = fwd_g.call_function(torch.ops.aten.add.Tensor, (x, vc1))
            u0.meta["val"] = t_val
            u0.meta["tensor_meta"] = extract_tensor_metadata(t_val)

            out_n = fwd_g.output((u0, vc0, vc1, no_vc, opq, sym))
            out_n.meta["desc"] = [
                PlainAOTOutput(0),
                SavedForBackwardsAOTOutput(0),
                SavedForBackwardsAOTOutput(1),
                SavedForBackwardsNoVcCheckAOTOutput(2),
                SavedForBackwardsAOTOutput(3),
                SavedForBackwardsAOTOutput(4),
            ]
            out_n.meta["output_stack_traces"] = ["t0", "t1", "t2", "t3", "t4", "t5"]
            fwd_mod = fx.GraphModule({}, fwd_g)

            bwd_g = fx.Graph()
            b_sym = bwd_g.placeholder("s0")
            b_sym.meta["val"] = s0_val
            b_vc0 = bwd_g.placeholder(vc0.name)
            b_vc0.meta["val"] = t_val
            b_vc0.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            b_vc1 = bwd_g.placeholder(vc1.name)
            b_vc1.meta["val"] = t_val
            b_vc1.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            b_no_vc = bwd_g.placeholder(no_vc.name)
            b_no_vc.meta["val"] = t_val
            b_no_vc.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            b_no_vc.meta["saved_tensor_with_no_vc_check"] = True
            b_opq = bwd_g.placeholder("opq")
            b_opq.meta["val"] = make_opaque()
            b_tan = bwd_g.placeholder("tangents_1")
            b_tan.meta["val"] = t_val
            b_tan.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            b_state = bwd_g.placeholder("bw_state")
            b_state.meta["val"] = BackwardState()

            r0 = bwd_g.call_function(torch.ops.aten.mul.Tensor, (b_vc0, b_tan))
            r1 = bwd_g.call_function(torch.ops.aten.add.Tensor, (r0, b_vc1))
            r2 = bwd_g.call_function(torch.ops.aten.add.Tensor, (r1, b_no_vc))
            bwd_g.output((r2,))
            bwd_mod = fx.GraphModule({}, bwd_g)
            return fwd_mod, bwd_mod, [vc0, vc1, no_vc], vc1

        base_cfg = {
            "allowed_dtypes": "torch.bfloat16",
            "size_in_mb": 0.0,
            "exclude_primals": False,
            "skip_dynamo_guards": True,
            "quantize_dynamic_shape": False,
            "quant_type": "torch.float16",
        }

        def assert_placeholders_first(gm):
            seen_non_ph = False
            for node in gm.graph.nodes:
                if node.op == "placeholder":
                    self.assertFalse(
                        seen_non_ph,
                        f"placeholder {node.name!r} appeared after non-placeholder",
                    )
                else:
                    seen_non_ph = True

        # Case 1: use_scaling=True quantizes no_vc while propagating
        # saved_tensor_with_no_vc_check, inserts scales at end of saved_tensors_vc,
        # splices desc/output_stack_traces in place (preserving
        # _has_saved_lowp_output_use), and passes FX lint.
        with patch.dict(
            "torch._inductor.config.post_grad_fusion_options",
            {"activation_quantization_aten_pass": {**base_cfg, "use_scaling": True}},
        ):
            fwd_mod, bwd_mod, saved_vals, static_vc = build_modules()
            assert_placeholders_first(fwd_mod)
            enable_activation_quantization(
                saved_vals,
                fwd_mod,
                bwd_mod,
                static_lifetime_input_nodes=OrderedSet([static_vc]),
                num_fwd_outputs=1,
            )
            fwd_mod.graph.lint()
            bwd_mod.graph.lint()
            assert_placeholders_first(fwd_mod)
            assert_placeholders_first(bwd_mod)

            fwd_out = fwd_mod.graph.find_nodes(op="output")[0]
            self.assertEqual(
                fwd_out.meta["desc"],
                [
                    PlainAOTOutput(0),
                    SavedForBackwardsAOTOutput(0),
                    SavedForBackwardsAOTOutput(1),
                    SavedForBackwardsAOTOutput(2),
                    SavedForBackwardsAOTOutput(3),
                    SavedForBackwardsNoVcCheckAOTOutput(4),
                    SavedForBackwardsAOTOutput(5),
                    SavedForBackwardsAOTOutput(6),
                ],
            )
            self.assertEqual(
                fwd_out.meta["output_stack_traces"],
                ["t0", "t1", "t2", None, None, "t3", "t4", "t5"],
            )
            self.assertTrue(_has_saved_lowp_output_use(static_vc))
            fwd_out_names = [n.name for n in fwd_out.args[0]]
            self.assertEqual(
                fwd_out_names,
                [
                    "add_tensor",
                    "fp8_quant_pos_1_mul_tensor",
                    "sub_tensor",
                    "fp8_scale_pos_1_mul_tensor",
                    "fp8_scale_pos_3_sin_default",
                    "fp8_quant_pos_3_sin_default",
                    "opq",
                    "s0",
                ],
            )
            self.assertTrue(
                fwd_out.args[0][5].meta.get("saved_tensor_with_no_vc_check", False)
            )
            bwd_phs = list(bwd_mod.graph.find_nodes(op="placeholder"))
            self.assertEqual(
                [n.name for n in bwd_phs],
                [
                    "s0",
                    "fp8_quant_pos_1_mul_tensor",
                    "sub_tensor",
                    "fp8_scale_pos_1_mul_tensor",
                    "fp8_scale_pos_3_sin_default",
                    "fp8_quant_pos_3_sin_default",
                    "opq",
                    "tangents_1",
                    "bw_state",
                ],
            )
            self.assertTrue(bwd_phs[5].meta.get("saved_tensor_with_no_vc_check", False))

        # Case 2: use_scaling=False keeps all placeholders before dequant call_functions.
        with patch.dict(
            "torch._inductor.config.post_grad_fusion_options",
            {"activation_quantization_aten_pass": {**base_cfg, "use_scaling": False}},
        ):
            fwd_mod, bwd_mod, saved_vals, _ = build_modules()
            enable_activation_quantization(
                saved_vals, fwd_mod, bwd_mod, num_fwd_outputs=1
            )
            fwd_mod.graph.lint()
            bwd_mod.graph.lint()
            assert_placeholders_first(fwd_mod)
            assert_placeholders_first(bwd_mod)
            bwd_call_names = [
                n.name for n in bwd_mod.graph.nodes if n.op == "call_function"
            ]
            self.assertTrue(
                any("dequant" in name for name in bwd_call_names),
                f"expected dequant nodes in backward graph, got {bwd_call_names}",
            )

        # Case 3: fallback when bwd_module has no trailing placeholders after saved_tensors_vc
        # preserves forward order and keeps all placeholders before dequant ops.
        with patch.dict(
            "torch._inductor.config.post_grad_fusion_options",
            {"activation_quantization_aten_pass": {**base_cfg, "use_scaling": True}},
        ):
            with FakeTensorMode():
                t_val = torch.randn(100, 100, dtype=torch.bfloat16)
            fwd_g = fx.Graph()
            x = fwd_g.placeholder("primals_1")
            x.meta["val"] = t_val
            x.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            a0 = fwd_g.call_function(torch.ops.aten.mul.Tensor, (x, x))
            a0.meta["val"] = t_val
            a0.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            a0.meta["saved_for_quantization"] = True
            a1 = fwd_g.call_function(torch.ops.aten.sub.Tensor, (x, x))
            a1.meta["val"] = t_val
            a1.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            a1.meta["saved_for_quantization"] = True
            fwd_g.output((a0, a1))
            fwd_mod = fx.GraphModule({}, fwd_g)

            bwd_g = fx.Graph()
            b_a0 = bwd_g.placeholder(a0.name)
            b_a0.meta["val"] = t_val
            b_a0.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            b_a0.meta["saved_for_quantization"] = True
            b_a0.meta["dequant_type"] = torch.bfloat16
            b_a1 = bwd_g.placeholder(a1.name)
            b_a1.meta["val"] = t_val
            b_a1.meta["tensor_meta"] = extract_tensor_metadata(t_val)
            b_a1.meta["saved_for_quantization"] = True
            b_a1.meta["dequant_type"] = torch.bfloat16
            res = bwd_g.call_function(torch.ops.aten.add.Tensor, (b_a0, b_a1))
            bwd_g.output((res,))
            bwd_mod = fx.GraphModule({}, bwd_g)

            perform_fp8_activation_quantization(
                fwd_mod,
                bwd_mod,
                {n.name: n for n in bwd_mod.graph.find_nodes(op="placeholder")},
                num_fwd_outputs=0,
            )
            fwd_mod.graph.lint()
            bwd_mod.graph.lint()
            assert_placeholders_first(fwd_mod)
            assert_placeholders_first(bwd_mod)
            self.assertEqual(
                [n.name for n in bwd_mod.graph.find_nodes(op="placeholder")],
                [
                    "fp8_quant_pos_0_mul_tensor",
                    "fp8_quant_pos_1_sub_tensor",
                    "fp8_scale_pos_0_mul_tensor",
                    "fp8_scale_pos_1_sub_tensor",
                ],
            )

        # Case 4: quantizing a saved primal placeholder when another placeholder follows
        # must keep all placeholders first in both forward and backward (both scaling modes).
        for use_scaling in (True, False):
            with (
                self.subTest(use_scaling=use_scaling),
                patch.dict(
                    "torch._inductor.config.post_grad_fusion_options",
                    {
                        "activation_quantization_aten_pass": {
                            "quant_type": "torch.float8_e5m2",
                            "use_scaling": use_scaling,
                        }
                    },
                ),
            ):
                with FakeTensorMode():
                    p_val = torch.randn(100, 100, dtype=torch.bfloat16)
                fwd_g = fx.Graph()
                p0 = fwd_g.placeholder("primals_1")
                p0.meta["val"] = p_val
                p0.meta["tensor_meta"] = extract_tensor_metadata(p_val)
                p0.meta["saved_for_quantization"] = True
                p1 = fwd_g.placeholder("primals_2")
                p1.meta["val"] = p_val
                p1.meta["tensor_meta"] = extract_tensor_metadata(p_val)
                out_y = fwd_g.call_function(torch.ops.aten.add.Tensor, (p0, p1))
                out_y.meta["val"] = p_val
                fwd_g.output((out_y, p0))
                fwd_mod = fx.GraphModule({}, fwd_g)

                bwd_g = fx.Graph()
                b_p0 = bwd_g.placeholder("primals_1")
                b_p0.meta["val"] = p_val
                b_p0.meta["tensor_meta"] = extract_tensor_metadata(p_val)
                b_p0.meta["saved_for_quantization"] = True
                b_p0.meta["dequant_type"] = torch.bfloat16
                b_tan = bwd_g.placeholder("tangents_1")
                b_tan.meta["val"] = p_val
                res = bwd_g.call_function(torch.ops.aten.add.Tensor, (b_p0, b_tan))
                bwd_g.output((res,))
                bwd_mod = fx.GraphModule({}, bwd_g)

                perform_fp8_activation_quantization(
                    fwd_mod,
                    bwd_mod,
                    {n.name: n for n in bwd_mod.graph.find_nodes(op="placeholder")},
                    num_fwd_outputs=1,
                )
                fwd_mod.graph.lint()
                bwd_mod.graph.lint()
                assert_placeholders_first(fwd_mod)
                assert_placeholders_first(bwd_mod)
                fwd_outs4 = next(iter(fwd_mod.graph.find_nodes(op="output"))).args[0]
                bwd_phs4 = [n.name for n in bwd_mod.graph.find_nodes(op="placeholder")]
                self.assertTrue(any("fp8_quant_" in n.name for n in fwd_outs4))
                self.assertTrue(any("fp8_quant_" in name for name in bwd_phs4))
                if use_scaling:
                    self.assertTrue(any("fp8_scale_" in n.name for n in fwd_outs4))
                    self.assertTrue(any("fp8_scale_" in name for name in bwd_phs4))

    def test_functionalize_rng_ops_places_rng_state_in_saved_tensors_vc(self):
        import torch.fx as fx
        from torch._functorch._aot_autograd._partitioner_rng import (
            functionalize_rng_ops,
        )
        from torch._functorch._aot_autograd.descriptors import (
            PlainAOTOutput,
            SavedForBackwardsAOTOutput,
            SavedForBackwardsNoVcCheckAOTOutput,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        from torch.utils.checkpoint import CheckpointPolicy

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        with fake_mode:
            s0_val = shape_env.create_unbacked_symint()
            t_val = torch.randn(4, device="cpu")

            joint_g = fx.Graph()
            j_x = joint_g.placeholder("primals_1")
            j_x.meta["val"] = t_val
            j_rand = joint_g.call_function(torch.ops.aten.rand.default, ([4],))
            j_rand.meta["val"] = t_val
            j_rand.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
            joint_g.output((j_rand,))
            joint_mod = fx.GraphModule({}, joint_g)

            fw_g = fx.Graph()
            f_x = fw_g.placeholder("primals_1")
            f_x.meta["val"] = t_val
            f_sym = fw_g.placeholder("s0")
            f_sym.meta["val"] = s0_val
            f_rand = fw_g.call_function(torch.ops.aten.rand.default, ([4],))
            f_rand.meta["val"] = t_val
            f_u0 = fw_g.call_function(torch.ops.aten.add.Tensor, (f_x, f_rand))
            f_u0.meta["val"] = t_val
            f_vc = fw_g.call_function(torch.ops.aten.mul.Tensor, (f_x, f_x))
            f_vc.meta["val"] = t_val
            f_no_vc = fw_g.call_function(torch.ops.aten.sin.default, (f_x,))
            f_no_vc.meta["val"] = t_val
            f_no_vc.meta["saved_tensor_with_no_vc_check"] = True
            f_out = fw_g.output((f_u0, f_vc, f_no_vc, f_sym))
            f_out.meta["desc"] = [
                PlainAOTOutput(0),
                SavedForBackwardsAOTOutput(0),
                SavedForBackwardsNoVcCheckAOTOutput(1),
                SavedForBackwardsAOTOutput(2),
            ]
            f_out.meta["output_stack_traces"] = ["u", "v", "nv", "s"]
            fw_mod = fx.GraphModule({}, fw_g)

            bw_g = fx.Graph()
            b_sym = bw_g.placeholder("s0")
            b_sym.meta["val"] = s0_val
            b_vc = bw_g.placeholder(f_vc.name)
            b_vc.meta["val"] = t_val
            b_no_vc = bw_g.placeholder(f_no_vc.name)
            b_no_vc.meta["val"] = t_val
            b_no_vc.meta["saved_tensor_with_no_vc_check"] = True
            b_tan = bw_g.placeholder("tangents_1")
            b_tan.meta["val"] = t_val
            b_rand = bw_g.call_function(torch.ops.aten.rand.default, ([4],))
            b_rand.meta["val"] = t_val
            b_out = bw_g.call_function(torch.ops.aten.add.Tensor, (b_rand, b_tan))
            bw_g.output((b_out,))
            bw_mod = fx.GraphModule({}, bw_g)

            fw_mod, bw_mod = functionalize_rng_ops(
                joint_mod, fw_mod, bw_mod, num_fwd_outputs=1
            )
            fw_mod.graph.lint()
            bw_mod.graph.lint()

            fw_out_node = next(iter(fw_mod.graph.find_nodes(op="output")))
            fw_outs = fw_out_node.args[0]
            self.assertEqual(len(fw_outs), 5)
            self.assertEqual(fw_outs[0].name, "add_tensor")
            self.assertEqual(fw_outs[1].name, "mul_tensor")
            self.assertEqual(fw_outs[2].target, operator.getitem)
            self.assertEqual(fw_outs[2].args[1], 0)
            self.assertEqual(fw_outs[3].name, "sin_default")
            self.assertEqual(fw_outs[4].name, "s0")
            self.assertEqual(
                fw_out_node.meta["desc"],
                [
                    PlainAOTOutput(0),
                    SavedForBackwardsAOTOutput(0),
                    SavedForBackwardsAOTOutput(1),
                    SavedForBackwardsNoVcCheckAOTOutput(2),
                    SavedForBackwardsAOTOutput(3),
                ],
            )
            self.assertEqual(
                fw_out_node.meta["output_stack_traces"], ["u", "v", None, "nv", "s"]
            )

            bw_phs = [n.name for n in bw_mod.graph.find_nodes(op="placeholder")]
            self.assertEqual(
                bw_phs,
                ["s0", "mul_tensor", "rng_state_output_0", "sin_default", "tangents_1"],
            )

            # Clamping check: when saved_tensors_vc is empty and a user output carries
            # saved_tensor_with_no_vc_check, insertion still stops at num_fwd_outputs.
            fw_g2 = fx.Graph()
            f2_x = fw_g2.placeholder("primals_1")
            f2_x.meta["val"] = t_val
            f2_rand = fw_g2.call_function(torch.ops.aten.rand.default, ([4],))
            f2_rand.meta["val"] = t_val
            f2_u0 = fw_g2.call_function(torch.ops.aten.add.Tensor, (f2_x, f2_rand))
            f2_u0.meta["val"] = t_val
            f2_u0.meta["saved_tensor_with_no_vc_check"] = True
            f2_no_vc = fw_g2.call_function(torch.ops.aten.sin.default, (f2_x,))
            f2_no_vc.meta["val"] = t_val
            f2_no_vc.meta["saved_tensor_with_no_vc_check"] = True
            fw_g2.output((f2_u0, f2_no_vc))
            fw_mod2 = fx.GraphModule({}, fw_g2)

            bw_g2 = fx.Graph()
            b2_no_vc = bw_g2.placeholder(f2_no_vc.name)
            b2_no_vc.meta["val"] = t_val
            b2_no_vc.meta["saved_tensor_with_no_vc_check"] = True
            b2_tan = bw_g2.placeholder("tangents_1")
            b2_tan.meta["val"] = t_val
            b2_rand = bw_g2.call_function(torch.ops.aten.rand.default, ([4],))
            b2_rand.meta["val"] = t_val
            b2_out = bw_g2.call_function(torch.ops.aten.add.Tensor, (b2_rand, b2_tan))
            bw_g2.output((b2_out,))
            bw_mod2 = fx.GraphModule({}, bw_g2)

            fw_mod2, bw_mod2 = functionalize_rng_ops(
                joint_mod, fw_mod2, bw_mod2, num_fwd_outputs=1
            )
            fw_mod2.graph.lint()
            bw_mod2.graph.lint()
            fw_outs2 = next(iter(fw_mod2.graph.find_nodes(op="output"))).args[0]
            self.assertEqual(len(fw_outs2), 3)
            self.assertEqual(fw_outs2[0].name, "add_tensor")
            self.assertEqual(fw_outs2[1].target, operator.getitem)
            self.assertEqual(fw_outs2[1].args[1], 0)
            self.assertEqual(fw_outs2[2].name, "sin_default")
            self.assertEqual(
                [n.name for n in bw_mod2.graph.find_nodes(op="placeholder")],
                ["rng_state_output_0", "sin_default", "tangents_1"],
            )

    def test_find_saved_tensors_vc_bw_insert_before_canonical_orders(self):
        import torch.fx as fx
        from torch._functorch._aot_autograd._partitioner_utils import (
            _find_saved_tensors_vc_bw_insert_before,
        )
        from torch._library.fake_class_registry import FakeScriptObject
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            s_val = shape_env.create_unbacked_symint()
            t_val = torch.empty(4)

        def build_bw_graph(kinds):
            g = fx.Graph()
            nodes = {}
            for kind in kinds:
                n = g.placeholder(kind)
                if kind == "s0":
                    n.meta["val"] = s_val
                elif kind == "vc0":
                    n.meta["val"] = t_val
                elif kind == "no_vc0":
                    n.meta["val"] = t_val
                    n.meta["saved_tensor_with_no_vc_check"] = True
                elif kind == "opq0":
                    n.meta["val"] = FakeScriptObject(object(), "dummy_opaque", None)
                elif kind == "tangents_1":
                    n.meta["val"] = t_val
                nodes[kind] = n
            out = g.output(())
            return g, nodes, out

        g1, n1, _ = build_bw_graph(["s0", "vc0", "no_vc0", "opq0", "tangents_1"])
        self.assertIs(_find_saved_tensors_vc_bw_insert_before(g1), n1["no_vc0"])
        g2, n2, _ = build_bw_graph(["s0", "opq0", "tangents_1"])
        self.assertIs(_find_saved_tensors_vc_bw_insert_before(g2), n2["opq0"])
        g3, n3, _ = build_bw_graph(["s0", "tangents_1"])
        self.assertIs(_find_saved_tensors_vc_bw_insert_before(g3), n3["tangents_1"])
        g4, _, out4 = build_bw_graph(["s0", "vc0"])
        self.assertIs(_find_saved_tensors_vc_bw_insert_before(g4), out4)
        g5, _, out5 = build_bw_graph([])
        self.assertIs(_find_saved_tensors_vc_bw_insert_before(g5), out5)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @skipIfTorchDynamo("Invokes torch.compile directly with partitioner passes")
    def test_post_partition_saved_activation_placement_e2e(self):
        from torch._dynamo.backends.common import aot_autograd
        from torch._functorch._aot_autograd.graph_compile import is_opaque_node
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch._library.opaque_object import (
            get_opaque_type_name,
            register_custom_class,
            unregister_custom_class,
        )
        from torch.utils.checkpoint import checkpoint

        fp8_cfg = {
            "allowed_dtypes": "torch.bfloat16",
            "size_in_mb": 0.0,
            "exclude_primals": False,
            "skip_dynamo_guards": True,
            "quantize_dynamic_shape": False,
            "quant_type": "torch.float16",
            "use_scaling": True,
        }

        # 1. ctx-stashed activation under FP8 quantization stays quantized with
        # saved_tensor_with_no_vc_check propagated and scales in saved_tensors_vc.
        with self.subTest("fp8_ctx_stashed_no_vc"):

            class StashOnCtxFP8(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, w):
                    h = w @ w
                    ctx.x = x
                    ctx.h = h
                    return h + x.to(h.dtype)

                @staticmethod
                def backward(ctx, grad_out):
                    # Read ctx.x's value (not just its dtype) so x is genuinely
                    # lifted as a no-vc saved tensor and x.add_(1.0) exercises
                    # the in-place mutation path end to end.
                    return grad_out.to(ctx.x.dtype) * ctx.x, (
                        grad_out * ctx.h
                    ).sum() * torch.ones_like(ctx.h)

            seen_fw, seen_bw = [], []
            with patch.dict(
                "torch._inductor.config.post_grad_fusion_options",
                {"activation_quantization_aten_pass": fp8_cfg},
            ):
                x = torch.randn(32, 32, dtype=torch.float32, requires_grad=True)
                w = torch.randn(32, 32, dtype=torch.bfloat16, requires_grad=True)
                cf = torch.compile(
                    lambda a, b: StashOnCtxFP8.apply(a, b),
                    backend=aot_autograd(
                        fw_compiler=lambda gm, _: (seen_fw.append(gm), gm)[1],
                        bw_compiler=lambda gm, _: (seen_bw.append(gm), gm)[1],
                        partition_fn=min_cut_rematerialization_partition,
                    ),
                    fullgraph=True,
                )
                out = cf(x, w)
                with torch.no_grad():
                    x.add_(1.0)
                out.sum().backward()

            fw_outs = seen_fw[0].graph.output_node().args[0]
            bw_phs = seen_bw[0].graph.find_nodes(op="placeholder")
            scale_fw_idxs = [i for i, n in enumerate(fw_outs) if "fp8_scale_" in n.name]
            quant_fw_idxs = [i for i, n in enumerate(fw_outs) if "fp8_quant_" in n.name]
            self.assertTrue(scale_fw_idxs)
            self.assertTrue(quant_fw_idxs)
            self.assertLess(max(scale_fw_idxs), min(quant_fw_idxs))
            self.assertTrue(
                all(
                    fw_outs[i].meta.get("saved_tensor_with_no_vc_check", False)
                    for i in quant_fw_idxs
                )
            )
            scale_bw_idxs = [i for i, n in enumerate(bw_phs) if "fp8_scale_" in n.name]
            quant_bw_idxs = [i for i, n in enumerate(bw_phs) if "fp8_quant_" in n.name]
            self.assertTrue(scale_bw_idxs)
            self.assertTrue(quant_bw_idxs)
            self.assertLess(max(scale_bw_idxs), min(quant_bw_idxs))
            self.assertTrue(
                all(
                    bw_phs[i].meta.get("saved_tensor_with_no_vc_check", False)
                    for i in quant_bw_idxs
                )
            )

        # 2. ctx-stashed activation + AC RNG places rng_state_output before no-vc.
        with self.subTest("ac_rng_ctx_stashed_no_vc"):

            class StashOnCtxRNG(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    y = x.sin()
                    ctx.y = y
                    return y

                @staticmethod
                def backward(ctx, grad_out):
                    return grad_out * ctx.y.cos()

            def fn_rng_novc(x):
                def ckpt_body(t):
                    return (t + torch.rand_like(t)).sin()

                return StashOnCtxRNG.apply(
                    checkpoint(ckpt_body, x, use_reentrant=False)
                )

            seen_bw2 = []
            with functorch_config.patch(graphsafe_rng_functionalization=False):
                x2 = torch.randn(8, 8, requires_grad=True)
                cf2 = torch.compile(
                    fn_rng_novc,
                    backend=aot_autograd(
                        fw_compiler=lambda gm, _: gm,
                        bw_compiler=lambda gm, _: (seen_bw2.append(gm), gm)[1],
                        partition_fn=min_cut_rematerialization_partition,
                    ),
                    fullgraph=True,
                )
                out2 = cf2(x2)
                out2.detach().add_(1.0)
                out2.sum().backward()

            bw2_phs = seen_bw2[0].graph.find_nodes(op="placeholder")
            rng_idx = next(
                i for i, n in enumerate(bw2_phs) if "rng_state_output" in n.name
            )
            novc_idx = next(
                i
                for i, n in enumerate(bw2_phs)
                if n.meta.get("saved_tensor_with_no_vc_check", False)
            )
            self.assertLess(rng_idx, novc_idx)

        # 3. Saved opaque object with AC RNG and with FP8 activation quantization.
        register_custom_class(_OpaqueScaleForTest, typ="symbolic")
        self.addCleanup(unregister_custom_class, _OpaqueScaleForTest)
        box_type = get_opaque_type_name(_OpaqueScaleForTest)
        with torch.library._scoped_library("test_aot_post_part_e2e", "FRAGMENT") as lib:
            torch.library.define(
                "test_aot_post_part_e2e::scale_box",
                f"(Tensor x, {box_type} box) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )
            torch.library.impl(
                "test_aot_post_part_e2e::scale_box",
                "CompositeExplicitAutograd",
                lambda x, box: x * box.scale,
                lib=lib,
            )
            torch.library.register_fake(
                "test_aot_post_part_e2e::scale_box",
                lambda x, box: torch.empty_like(x),
                lib=lib,
            )

            def _setup(ctx, inputs, output):
                ctx.box = inputs[1]

            def _bwd(ctx, grad):
                return torch.ops.test_aot_post_part_e2e.scale_box(grad, ctx.box), None

            torch.library.register_autograd(
                "test_aot_post_part_e2e::scale_box",
                _bwd,
                setup_context=_setup,
                lib=lib,
            )

            with self.subTest("opaque_with_ac_rng"):

                def fn_opaque_rng(x, box):
                    def ckpt_body(t):
                        return (t + torch.rand_like(t)).sin()

                    return torch.ops.test_aot_post_part_e2e.scale_box(
                        checkpoint(ckpt_body, x, use_reentrant=False), box
                    )

                seen_bw3 = []
                with functorch_config.patch(graphsafe_rng_functionalization=False):
                    x3 = torch.randn(8, 8, requires_grad=True)
                    cf3 = torch.compile(
                        fn_opaque_rng,
                        backend=aot_autograd(
                            fw_compiler=lambda gm, _: gm,
                            bw_compiler=lambda gm, _: (seen_bw3.append(gm), gm)[1],
                            partition_fn=min_cut_rematerialization_partition,
                        ),
                        fullgraph=True,
                    )
                    out3 = cf3(x3, _OpaqueScaleForTest(2.0))
                    out3.sum().backward()

                bw3_phs = seen_bw3[0].graph.find_nodes(op="placeholder")
                rng_i = next(
                    i for i, n in enumerate(bw3_phs) if "rng_state_output" in n.name
                )
                opq_i = next(i for i, n in enumerate(bw3_phs) if is_opaque_node(n))
                self.assertLess(rng_i, opq_i)

            with self.subTest("opaque_with_fp8"):

                def fn_opaque_fp8(w, box):
                    return torch.ops.test_aot_post_part_e2e.scale_box(
                        (w @ w).sin(), box
                    )

                seen_bw4 = []
                with patch.dict(
                    "torch._inductor.config.post_grad_fusion_options",
                    {"activation_quantization_aten_pass": fp8_cfg},
                ):
                    w4 = torch.randn(32, 32, dtype=torch.bfloat16, requires_grad=True)
                    cf4 = torch.compile(
                        fn_opaque_fp8,
                        backend=aot_autograd(
                            fw_compiler=lambda gm, _: gm,
                            bw_compiler=lambda gm, _: (seen_bw4.append(gm), gm)[1],
                            partition_fn=min_cut_rematerialization_partition,
                        ),
                        fullgraph=True,
                    )
                    out4 = cf4(w4, _OpaqueScaleForTest(2.0))
                    out4.sum().backward()

                bw4_phs = seen_bw4[0].graph.find_nodes(op="placeholder")
                scale_idxs = [
                    i for i, n in enumerate(bw4_phs) if "fp8_scale_" in n.name
                ]
                opq_i = next(i for i, n in enumerate(bw4_phs) if is_opaque_node(n))
                self.assertTrue(scale_idxs)
                self.assertLess(max(scale_idxs), opq_i)

    def test_offload_activation_preserves_no_vc_check(self):
        import torch.fx as fx
        from torch._functorch._activation_offloading.activation_offloading import (
            offload_activation_fw,
            offload_activation_fw_async,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode

        for offload_fn in (offload_activation_fw, offload_activation_fw_async):
            with self.subTest(offload_fn=offload_fn.__name__), FakeTensorMode():
                g = fx.Graph()
                p = g.placeholder("x")
                p.meta["val"] = torch.empty(4)
                s = g.call_function(torch.ops.aten.sin.default, (p,))
                s.meta["val"] = torch.empty(4)
                s.meta["saved_for_offloading"] = True
                s.meta["saved_tensor_with_no_vc_check"] = True
                out_n = g.output((s,))
                offload_fn(g)
                replaced = out_n.args[0][0]
                self.assertIsNot(replaced, s)
                self.assertTrue(
                    replaced.meta.get("saved_tensor_with_no_vc_check", False)
                )

    def test_categorize_saved_tensors_dynamic_idx_and_real_tensors(self):
        import torch.fx as fx
        from torch._functorch._aot_autograd.graph_compile import (
            _categorize_saved_tensors_for_backward,
        )
        from torch._functorch._aot_autograd.schemas import (
            InputAliasInfo,
            ViewAndMutationMeta,
        )
        from torch._library.fake_class_registry import FakeScriptObject
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        with fake_mode:
            s0 = shape_env.create_unbacked_symint()
            dyn_t = torch.empty((s0, 4))

        def make_meta(num_inputs: int):
            plain_inp = InputAliasInfo(
                is_leaf=True,
                mutates_data=False,
                mutates_metadata=False,
                mutations_hidden_from_autograd=True,
                mutations_under_no_grad_or_inference_mode=False,
                mutation_inductor_storage_resize=False,
                mutation_is_shallow_copy_data=False,
                mutates_storage_metadata=False,
                requires_grad=False,
                keep_input_mutations=True,
            )
            return ViewAndMutationMeta(
                input_info=[plain_inp] * num_inputs,
                output_info=[],
                num_intermediate_bases=0,
                keep_input_mutations=True,
                traced_tangents=[],
                traced_tangents_descs=[],
                subclass_inp_meta=[],
                subclass_fw_graph_out_meta=[],
                subclass_tangent_meta=[],
            )

        bw_g = fx.Graph()
        bw_g.output(())
        bw_mod = fx.GraphModule({}, bw_g)

        # Subtest 1: real torch.Tensor + dynamic FakeTensor + opaque in partitioner order.
        with self.subTest("real_tensor_and_partitioner_order"):
            fw_g = fx.Graph()
            x = fw_g.placeholder("x")
            x.meta["val"] = dyn_t
            opq = fw_g.placeholder("opq")
            opq.meta["val"] = FakeScriptObject(object(), "dummy_opaque", None)
            real_n = fw_g.call_function(torch.ops.aten.ones.default, ([2, 2],))
            real_n.meta["val"] = torch.ones(2, 2)
            fw_g.output((real_n, x, opq))
            fw_mod = fx.GraphModule({}, fw_g)
            meta = make_meta(2)
            num_saved, num_syms = _categorize_saved_tensors_for_backward(
                fw_mod, bw_mod, None, meta, num_inner_fwd_outputs=0
            )
            self.assertEqual(num_saved, 3)
            self.assertEqual(num_syms, 0)
            self.assertEqual(meta.num_opaque_objects_saved_for_bw, 1)
            self.assertEqual(meta.saved_tensor_is_graph_input, [False, True])
            self.assertEqual(meta.dynamic_saved_tensors_idxs, {1: {0}})

        # Subtest 2: non-tensor saved outputs before a dynamic tensor must not
        # shift dynamic_saved_tensors_idxs (saved-tensor index 0, raw index 2).
        # Guard against globally enabled debug_assert, since this synthetic
        # fixture uses an intentionally non-canonical output order.
        with (
            self.subTest("dynamic_idx_excludes_preceding_non_tensors"),
            functorch_config.patch(debug_assert=False),
        ):
            fw_g = fx.Graph()
            s_node = fw_g.placeholder("s0")
            s_node.meta["val"] = s0
            opq = fw_g.placeholder("opq")
            opq.meta["val"] = FakeScriptObject(object(), "dummy_opaque", None)
            x = fw_g.placeholder("x")
            x.meta["val"] = dyn_t
            fw_g.output((s_node, opq, x))
            fw_mod = fx.GraphModule({}, fw_g)
            meta = make_meta(3)
            num_saved, num_syms = _categorize_saved_tensors_for_backward(
                fw_mod, bw_mod, None, meta, num_inner_fwd_outputs=0
            )
            self.assertEqual(num_saved, 3)
            self.assertEqual(num_syms, 1)
            self.assertEqual(meta.num_opaque_objects_saved_for_bw, 1)
            self.assertEqual(meta.saved_tensor_is_graph_input, [True])
            self.assertEqual(meta.dynamic_saved_tensors_idxs, {0: {0}})

        # Subtest 3: missing meta["val"] marks as non-input; explicit non-Tensor val fails.
        with self.subTest("missing_val_and_corrupt_val"):
            fw_g = fx.Graph()
            missing_val_n = fw_g.call_function(torch.ops.aten.zeros.default, ([2, 2],))
            fw_g.output((missing_val_n,))
            fw_mod = fx.GraphModule({}, fw_g)
            meta = make_meta(0)
            num_saved, num_syms = _categorize_saved_tensors_for_backward(
                fw_mod, bw_mod, None, meta, num_inner_fwd_outputs=0
            )
            self.assertEqual(num_saved, 1)
            self.assertEqual(num_syms, 0)
            self.assertEqual(meta.saved_tensor_is_graph_input, [False])

            fw_g2 = fx.Graph()
            bad_val_n = fw_g2.call_function(torch.ops.aten.zeros.default, ([2, 2],))
            bad_val_n.meta["val"] = None
            fw_g2.output((bad_val_n,))
            with self.assertRaisesRegex(AssertionError, "Tensor val"):
                _categorize_saved_tensors_for_backward(
                    fx.GraphModule({}, fw_g2),
                    bw_mod,
                    None,
                    make_meta(0),
                    num_inner_fwd_outputs=0,
                )

    def test_unlift_tokens_trims_desc_and_output_stack_traces(self):
        import torch.fx as fx
        from torch._functorch._aot_autograd.descriptors import (
            ForwardTokenAOTOutput,
            PlainAOTOutput,
        )
        from torch._functorch._aot_autograd.schemas import (
            AOTConfig,
            ViewAndMutationMeta,
        )
        from torch._functorch._aot_autograd.utils import unlift_tokens

        fw_g = fx.Graph()
        tok = fw_g.placeholder("token")
        x = fw_g.placeholder("x")
        eff = fw_g.call_function(
            torch.ops.higher_order.with_effects,
            (tok, torch.ops.aten.add.Tensor, x, x),
        )
        out_tok = fw_g.call_function(operator.getitem, (eff, 0))
        out_val = fw_g.call_function(operator.getitem, (eff, 1))
        out_n = fw_g.output((out_tok, out_val))
        out_n.meta["desc"] = [ForwardTokenAOTOutput(0), PlainAOTOutput(0)]
        out_n.meta["output_stack_traces"] = ["tok_trace", "val_trace"]
        fw_mod = fx.GraphModule({}, fw_g)

        meta = ViewAndMutationMeta(
            input_info=[],
            output_info=[],
            num_intermediate_bases=0,
            keep_input_mutations=True,
            traced_tangents=[],
            traced_tangents_descs=[],
            subclass_inp_meta=[],
            subclass_fw_graph_out_meta=[],
            subclass_tangent_meta=[],
            tokens={object(): None},
        )
        aot_config = AOTConfig(
            fw_compiler=lambda gm, _: gm,
            bw_compiler=lambda gm, _: gm,
            partition_fn=lambda gm, _: (gm, gm),
            decompositions={},
            num_params_buffers=0,
            aot_id=0,
            keep_inference_input_mutations=True,
        )
        unlift_tokens(fw_mod, meta, aot_config, bw_module=None, inner_meta=meta)
        out_n = next(iter(fw_mod.graph.find_nodes(op="output")))
        self.assertEqual(len(out_n.args[0]), 1)
        self.assertEqual(out_n.meta["desc"], [PlainAOTOutput(0)])
        self.assertEqual(out_n.meta["output_stack_traces"], ["val_trace"])

    def test_non_strict_export_buffer_assignment_syncs_metadata(self):
        from torch._functorch._aot_autograd import graph_compile
        from torch._functorch._aot_autograd.descriptors import (
            InputMutationAOTOutput,
            PlainAOTOutput,
        )
        from torch._functorch._aot_autograd.schemas import MutationType
        from torch._functorch.aot_autograd import aot_export_module

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.zeros(2, 2))
                self.register_buffer("buf2", torch.ones(2, 2))

            def forward(self, x):
                # Assign in reverse declaration order to verify output/desc sorting.
                self.buf2 = self.buf2 * x
                self.buf = self.buf + x
                return (x + 1,)

        class Wrapper(torch.nn.Module):
            def __init__(self, mod) -> None:
                super().__init__()
                self._export_root = mod

            def forward(self, *args):
                return self._export_root(*args)

        captured: list[tuple] = []
        orig = graph_compile.aot_dispatch_base_graph

        def spy(*args, **kwargs):
            res = orig(*args, **kwargs)
            captured.append((res[0], kwargs["fw_metadata"]))
            return res

        root = M()
        with patch.object(graph_compile, "aot_dispatch_base_graph", spy):
            _, sig = aot_export_module(
                Wrapper(root),
                (torch.randn(2, 2),),
                trace_joint=False,
                pre_dispatch=False,
            )

        self.assertEqual(len(captured), 1)
        fw_mod, fw_metadata = captured[0]
        self.assertEqual(
            sig.buffers_to_mutate,
            {"add": "_export_root.buf", "mul": "_export_root.buf2"},
        )
        self.assertEqual(fw_metadata.mutated_inp_runtime_indices, [0, 1])
        self.assertEqual(fw_metadata.num_mutated_inp_runtime_indices, 2)
        self.assertEqual(fw_metadata.num_forward_returns, 3)
        self.assertEqual(fw_metadata.num_forward, 3)
        for idx in (0, 1):
            self.assertFalse(fw_metadata.input_info[idx].keep_input_mutations)
            self.assertEqual(
                fw_metadata.input_info[idx].mutation_type,
                MutationType.MUTATED_OUT_GRAPH,
            )
        out_n = next(iter(fw_mod.graph.find_nodes(op="output")))
        phs = list(fw_mod.graph.find_nodes(op="placeholder"))
        self.assertEqual(len(out_n.args[0]), fw_metadata.num_forward)
        self.assertEqual(len(out_n.meta["desc"]), 3)
        self.assertEqual(
            out_n.meta["desc"][0], InputMutationAOTOutput(phs[0].meta["desc"])
        )
        self.assertEqual(
            out_n.meta["desc"][1], InputMutationAOTOutput(phs[1].meta["desc"])
        )
        self.assertIsInstance(out_n.meta["desc"][2], PlainAOTOutput)

        # Mixed in-place mutation on lower-index buffer + assignment on higher-index
        # buffer must merge into ascending input-index order after any tokens.
        class MixedM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf_inplace", torch.zeros(2, 2))
                self.register_buffer("buf_assigned", torch.ones(2, 2))

            def forward(self, x):
                self.buf_inplace.add_(x)
                self.buf_assigned = self.buf_assigned * x
                return (x + 1,)

        captured.clear()
        with patch.object(graph_compile, "aot_dispatch_base_graph", spy):
            _, mixed_sig = aot_export_module(
                Wrapper(MixedM()),
                (torch.randn(2, 2),),
                trace_joint=False,
                pre_dispatch=False,
            )

        self.assertEqual(len(captured), 1)
        mixed_fw, mixed_meta = captured[0]
        self.assertEqual(
            mixed_sig.buffers_to_mutate,
            {"add": "_export_root.buf_inplace", "mul": "_export_root.buf_assigned"},
        )
        self.assertEqual(mixed_meta.mutated_inp_runtime_indices, [0, 1])
        mixed_out = next(iter(mixed_fw.graph.find_nodes(op="output")))
        mixed_phs = list(mixed_fw.graph.find_nodes(op="placeholder"))
        self.assertEqual(
            mixed_out.meta["desc"][0], InputMutationAOTOutput(mixed_phs[0].meta["desc"])
        )
        self.assertEqual(
            mixed_out.meta["desc"][1], InputMutationAOTOutput(mixed_phs[1].meta["desc"])
        )
        self.assertIsInstance(mixed_out.meta["desc"][2], PlainAOTOutput)

        # Same buffer mutated in place AND then reassigned must emit a single
        # mutation output (the final assigned node) rather than duplicating it.
        class SameBufM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.ones(2, 2))

            def forward(self, x):
                self.buf.add_(x)
                self.buf = self.buf * 2
                return (x + 1,)

        captured.clear()
        with patch.object(graph_compile, "aot_dispatch_base_graph", spy):
            _, same_sig = aot_export_module(
                Wrapper(SameBufM()),
                (torch.randn(2, 2),),
                trace_joint=False,
                pre_dispatch=False,
            )

        self.assertEqual(len(captured), 1)
        same_fw, same_meta = captured[0]
        self.assertEqual(same_meta.mutated_inp_runtime_indices, [0])
        self.assertEqual(same_meta.num_forward, 2)
        self.assertEqual(same_sig.buffers_to_mutate, {"mul": "_export_root.buf"})
        same_out = next(iter(same_fw.graph.find_nodes(op="output")))
        same_phs = list(same_fw.graph.find_nodes(op="placeholder"))
        self.assertEqual(len(same_out.args[0]), 2)
        self.assertEqual(
            same_out.meta["desc"][0], InputMutationAOTOutput(same_phs[0].meta["desc"])
        )
        self.assertIsInstance(same_out.meta["desc"][1], PlainAOTOutput)

    @skipIfTorchDynamo("Invokes torch.compile directly with saved_tensors_hooks")
    def test_inline_saved_tensors_hooks_preserves_desc_for_lowp_emulation(self):
        from torch._dynamo.backends.common import aot_autograd
        from torch._functorch._aot_autograd.descriptors import (
            PlainAOTOutput,
            SavedForBackwardsAOTOutput,
        )
        from torch._inductor.lowering import _has_saved_lowp_output_use

        seen_fw_mods: list[torch.fx.GraphModule] = []

        def spy_fw_compiler(gm, example_inputs):
            seen_fw_mods.append(gm)
            return gm

        def fn(x):
            y = torch.sin(x)
            z = torch.cos(y)
            return z * y

        def pack(t):
            # Return two tensors so hook inlining changes forward output count
            # (stale pre-inline desc/output_stack_traces would have wrong length),
            # while keeping the original bf16 intermediate (which has a forward
            # consumer) as a saved output.
            return (t, t * 2.0)

        def unpack(packed):
            return packed[1] * 0.5

        pack_gm, unpack_gm = saved_tensors_hooks_to_gm(
            pack, unpack, "pack_lowp", "unpack_lowp"
        )
        x = torch.randn(4, 4, dtype=torch.bfloat16, requires_grad=True)
        with (
            functorch_config.patch(saved_tensors_hooks_filtering_mode="donated"),
            torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm),
        ):
            compiled = torch.compile(
                fn,
                backend=aot_autograd(
                    fw_compiler=spy_fw_compiler, bw_compiler=lambda gm, _: gm
                ),
                fullgraph=True,
            )
            out = compiled(x)
            out.sum().backward()

        self.assertEqual(len(seen_fw_mods), 1)
        fw_mod = seen_fw_mods[0]
        # Verify the 2-tensor pack hook was actually inlined and grew saved outputs.
        self.assertTrue(
            any(
                n.target is torch.ops.aten.mul.Tensor and 2.0 in n.args
                for n in fw_mod.graph.nodes
            )
        )
        fw_out = next(iter(fw_mod.graph.find_nodes(op="output")))
        num_saved = len(fw_out.args[0]) - 1
        self.assertGreaterEqual(num_saved, 4)
        self.assertEqual(
            fw_out.meta["desc"],
            [
                PlainAOTOutput(0),
                *(SavedForBackwardsAOTOutput(i) for i in range(num_saved)),
            ],
        )
        self.assertIn("output_stack_traces", fw_out.meta)
        self.assertEqual(len(fw_out.meta["output_stack_traces"]), len(fw_out.args[0]))
        expected_saved_traces = [
            n.meta.get("stack_trace") if isinstance(n, torch.fx.Node) else None
            for n in fw_out.args[0][1:]
        ]
        self.assertTrue(
            any(t is not None for t in expected_saved_traces),
            "expected non-None stack_trace on saved nodes to pin output_stack_traces",
        )
        self.assertEqual(fw_out.meta["output_stack_traces"][1:], expected_saved_traces)
        # Hooked bf16 intermediate sin(x) still has forward consumer cos(y) and
        # must trigger Inductor's low-precision saved-output check.
        sin_nodes = [
            n
            for n in fw_out.args[0][1:]
            if isinstance(n, torch.fx.Node) and n.target is torch.ops.aten.sin.default
        ]
        self.assertEqual(len(sin_nodes), 1)
        self.assertTrue(_has_saved_lowp_output_use(sin_nodes[0]))

    @skipIfTorchDynamo("Invokes torch.compile directly with saved_tensors_hooks")
    def test_inline_saved_tensors_hooks_preserves_no_vc_check(self):
        from torch._dynamo.backends.common import aot_autograd
        from torch.fx.experimental.proxy_tensor import make_fx

        class StashSinOnCtx(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = x.sin()
                ctx.y = y
                return y

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out * ctx.y.cos()

        # Returning a view creates a new node sharing storage with y/out so
        # inline_pack renames it and mutating out bumps its version counter.
        pack_gm = make_fx(lambda t: t.view_as(t))(torch.empty(4, 4))
        unpack_gm = make_fx(lambda t: t)(torch.empty(4, 4))

        seen_fw: list[torch.fx.GraphModule] = []
        x = torch.randn(4, 4, requires_grad=True)
        with (
            functorch_config.patch(saved_tensors_hooks_filtering_mode="all"),
            torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm),
        ):
            cf = torch.compile(
                lambda t: StashSinOnCtx.apply(t),
                backend=aot_autograd(
                    fw_compiler=lambda gm, _: (seen_fw.append(gm), gm)[1],
                    bw_compiler=lambda gm, _: gm,
                ),
                fullgraph=True,
            )
            out = cf(x)
            out.detach().add_(1.0)
            out.sum().backward()

        self.assertEqual(len(seen_fw), 1)
        fw_outs = seen_fw[0].graph.output_node().args[0]
        hook_nodes = [n for n in fw_outs[1:] if "_hook_" in n.name]
        self.assertEqual(len(hook_nodes), 1)
        self.assertTrue(hook_nodes[0].meta.get("saved_tensor_with_no_vc_check", False))
        # Verify the unpack path produced the exact eager gradient after mutating out.
        xe = x.detach().clone().requires_grad_(True)
        out_e = StashSinOnCtx.apply(xe)
        out_e.detach().add_(1.0)
        out_e.sum().backward()
        self.assertEqual(x.grad, xe.grad)

    def test_size_of_device_valued_node(self):
        """_size_of should treat a device-valued node as zero bytes, not raise.

        _size_of dispatches on the type of node.meta["val"] and raises
        "Unknown metadata type" for anything it does not recognize. A torch.device
        is metadata rather than data, so it occupies no activation memory and should
        size as 0.

        This is reachable from a real compile: the partitioner sizes a node's fx.Node
        arguments (the ban_if_reduction check in min_cut_rematerialization_partition),
        so a device passed as an operand to a factory op gets sized. Today that
        surfaces as a BackendCompilerFailed out of inductor rather than as anything
        actionable.
        """
        import torch.fx as fx
        from torch._functorch.partitioners import _size_of

        graph = fx.Graph()
        node = graph.placeholder("dev")
        node.meta["val"] = torch.device("cuda:0")
        self.assertEqual(_size_of(node), 0)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_partitioner_unbounded_error_message(self):
        """Test that NetworkXUnbounded errors produce user-friendly error messages."""
        import math

        import networkx as nx

        from torch._functorch.partitioners import _find_infinite_capacity_path, INT_INF

        # Test 1: Verify _find_infinite_capacity_path finds a path with edge reasons
        nx_graph = nx.DiGraph()
        # Create a simple graph with an infinite capacity path and reasons
        nx_graph.add_edge(
            "source", "node1_in", capacity=math.inf, reason="cannot recompute: banned"
        )
        nx_graph.add_edge(
            "node1_in",
            "node1_out",
            capacity=math.inf,
            reason="cannot save: non-tensor output",
        )
        nx_graph.add_edge(
            "node1_out",
            "sink",
            capacity=math.inf,
            reason="must be computed in backward: required for gradient",
        )

        path = _find_infinite_capacity_path(nx_graph)
        self.assertIsNotNone(path)
        # path is a list of (from_node, to_node, reason) tuples
        self.assertEqual(len(path), 3)
        self.assertEqual(path[0][0], "source")  # first edge starts from source
        self.assertEqual(path[0][1], "node1_in")
        self.assertIn("cannot recompute", path[0][2])
        self.assertEqual(path[-1][1], "sink")  # last edge ends at sink
        self.assertIn("must be computed in backward", path[-1][2])

        del nx_graph["source"]["node1_in"]["capacity"]
        self.assertIsNotNone(_find_infinite_capacity_path(nx_graph))

        # Test 2: Verify path not found when there's no infinite capacity path
        nx_graph2 = nx.DiGraph()
        nx_graph2.add_edge(
            "source", "node1_in", capacity=math.inf, reason="cannot recompute: banned"
        )
        nx_graph2.add_edge(
            "node1_in", "node1_out", capacity=1.0
        )  # Finite capacity breaks the chain
        nx_graph2.add_edge(
            "node1_out",
            "sink",
            capacity=math.inf,
            reason="must be computed in backward",
        )

        path2 = _find_infinite_capacity_path(nx_graph2)
        self.assertIsNone(path2)

        # INT_INF is a large finite penalty, so the specialized solver can cut it.
        nx_graph2["node1_in"]["node1_out"]["capacity"] = INT_INF
        self.assertIsNone(_find_infinite_capacity_path(nx_graph2))

        # Test 3: Verify data dependency edges have reasons
        nx_graph3 = nx.DiGraph()
        nx_graph3.add_edge(
            "source", "node1_in", capacity=math.inf, reason="cannot recompute: primal"
        )
        nx_graph3.add_edge(
            "node1_in", "node1_out", capacity=math.inf, reason="cannot save: view op"
        )
        nx_graph3.add_edge(
            "node1_out", "node2_in", capacity=math.inf, reason="data dependency"
        )
        nx_graph3.add_edge(
            "node2_in",
            "sink",
            capacity=math.inf,
            reason="must be computed in backward: required for gradient",
        )

        path3 = _find_infinite_capacity_path(nx_graph3)
        self.assertIsNotNone(path3)
        self.assertEqual(len(path3), 4)
        # Check that data dependency edge is captured
        data_dep_edge = next(
            (e for e in path3 if e[0] == "node1_out" and e[1] == "node2_in"), None
        )
        self.assertIsNotNone(data_dep_edge)
        self.assertEqual(data_dep_edge[2], "data dependency")

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_partitioner_getitem_of_banned_multi_output(self):
        """Test that getitem from a banned multi-output node doesn't cause NetworkXUnbounded.

        Uses selective checkpoint to mark var_mean as MUST_SAVE (banning recomputation),
        with a custom autograd.Function that returns the mean (getitem from var_mean)
        directly as the gradient output.

        This test is doing weird things, because ordinarily the returned grad_output will
        always be a function of the input tangent, preventing it from being returned directly
        as a forward output. It is still important to test this case because it can actually
        happen if you use subclasses.
        """
        from torch.utils.checkpoint import (
            checkpoint,
            create_selective_checkpoint_contexts,
        )

        class GetitemAsGradOutput(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                var, mean = torch.var_mean(torch.stack([x, x]), dim=0)
                ctx.save_for_backward(mean)
                return var

            @staticmethod
            def backward(ctx, grad_var):
                return ctx.saved_tensors[0]

        context_fn = partial(
            create_selective_checkpoint_contexts,
            [torch.ops.aten.var_mean.correction],
        )

        @torch.compile(backend="aot_eager_decomp_partition", fullgraph=True)
        def fn(x):
            return checkpoint(
                GetitemAsGradOutput.apply,
                x,
                use_reentrant=False,
                context_fn=context_fn,
            )

        x = torch.randn(4, requires_grad=True)
        fn(x).sum().backward()

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_partitioner_multi_output_must_save_budget(self):
        """MUST_SAVE on a multi-output (tuple) producer under a fractional
        activation_memory_budget must not crash and must be honored.

        With a low budget, choose_saved_values_set can reach the branch where
        there is nothing left for the knapsack to trade off (every banned node
        is must-save). That branch used to return inputs + must_save_nodes, which
        leaked the non-saveable tuple producer node into saved_values and tripped
        a downstream "expected all ... to be Tensors" assertion. It must instead
        return a real min-cut, saving the producer's getitem tensors.
        """
        import torch._functorch.config as functorch_config
        from torch.utils.checkpoint import CheckpointPolicy

        producer = torch.ops.aten.topk.default

        def f(x):
            vals, idx = torch.topk(x.sin(), k=4, dim=1)
            return (vals.cos() * idx.float().sin()).sum()

        def mark_producer_must_save(gm, joint_inputs):
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target is producer:
                    node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
            return gm

        bw_graph = {}

        def bw_compiler(gm, _):
            bw_graph["gm"] = gm
            return gm

        compiled = aot_function(
            f,
            fw_compiler=lambda gm, _: gm,
            bw_compiler=bw_compiler,
            partition_fn=min_cut_rematerialization_partition,
        )

        x = torch.randn(64, 64, requires_grad=True)
        with functorch_config.patch(
            activation_memory_budget=0.1,
            joint_custom_pass=mark_producer_must_save,
        ):
            compiled(x).backward()

        x_ref = x.detach().clone().requires_grad_()
        f(x_ref).backward()
        self.assertEqual(x.grad, x_ref.grad)

        # MUST_SAVE on the producer is honored: it is saved, not recomputed,
        # so the producer op does not appear in the backward graph.
        self.assertNotIn("topk", bw_graph["gm"].code)

    # Recompute defers a read to backward time. A read of a tensor that is mutated
    # in between is a snapshot, so deferring it past the mutation changes its value.
    # Each case below is a different way such a read can reach the mutated input.

    NUM_BINS = 16
    # Counts start at zero and each update adds 1, so a touched bin crosses this in
    # one step: the forward sees False where a recompute would see True.
    THRESHOLD = 0.5

    def _min_cut_run(self, case, budget, compiled, keep=True):
        """Run `case()` eagerly or under min-cut; return (grads, backward code).

        `case()` builds fresh state and returns (fn, args, leaves).
        """
        import torch._functorch.config as functorch_config

        torch.manual_seed(0)
        fn, args, leaves = case()
        bw_graph = {}

        if not compiled:
            fn(*args).backward()
            return [leaf.grad for leaf in leaves], ""

        def backend(gm, example_inputs):
            return aot_module_simplified(
                gm,
                example_inputs,
                fw_compiler=lambda g, _: g,
                bw_compiler=lambda g, _: bw_graph.setdefault("gm", g),
                partition_fn=min_cut_rematerialization_partition,
                keep_inference_input_mutations=keep,
            )

        with functorch_config.patch(activation_memory_budget=budget):
            torch._dynamo.reset()
            torch.compile(fn, backend=backend, fullgraph=True)(*args).backward()
        bw_gm = bw_graph["gm"]
        # A pinned read is computed in the forward, so the backward only loads it.
        pinned_in_bw = [
            n.name
            for n in bw_gm.graph.nodes
            if n.op == "call_function" and n.meta.get("reads_fw_mutated_input")
        ]
        self.assertEqual(pinned_in_bw, [])
        return [leaf.grad for leaf in leaves], bw_gm.print_readable(print_output=False)

    def _assert_matches_eager(self, case, budget, keep=True):
        expected, _ = self._min_cut_run(case, budget, compiled=False)
        actual, code = self._min_cut_run(case, budget, compiled=True, keep=keep)
        for a, b in zip(expected, actual):
            self.assertEqual(a, b)
        return code

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_no_recompute_through_mutated_input(self):
        # Two gathers off one buffer, updated at the second one's bin ids. The second
        # head reads the first's output, so the first gather is also an ancestor of
        # the update.
        outer, n = self, self.NUM_BINS

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = torch.nn.Linear(8, 1), torch.nn.Linear(8, 1)
                self.register_buffer("counts", torch.zeros(n, dtype=torch.float64))
                self.register_buffer("boundaries", torch.linspace(0.0, 1.0, n - 1))

            def forward(self, x, label):
                loss, out = 0.0, torch.zeros_like(label)
                for head in (self.a, self.b):
                    pred = torch.sigmoid(head(x + out[:, None])).reshape(-1)
                    bin_ids = torch.bucketize(pred, self.boundaries)
                    cond = self.counts[bin_ids] > outer.THRESHOLD
                    out = torch.where(cond, pred * 0.5, pred)
                    loss = loss + (out - label).pow(2).mean()
                self.counts.index_add_(0, bin_ids, self.counts.new_ones(len(bin_ids)))
                return loss

        def case():
            x = torch.randn(32, 8, requires_grad=True)
            return M(), (x, torch.rand(32)), [x]

        code = self._assert_matches_eager(case, budget=0.05)
        self.assertNotIn("aten.index.Tensor", code)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize("read", ["direct", "view", "chunk"])
    def test_min_cut_no_recompute_read_of_mutated_buffer_default_budget(self, read):
        # The default torch.compile path: at budget 1.0, min-cut would recompute
        # buf * 2 in the backward, after add_. view and chunk reach buf through an
        # alias, which the min-cut ban must also cover.
        alias = {
            "direct": lambda b: b,
            "view": lambda b: b.view(16),
            "chunk": lambda b: b.chunk(2)[1],
        }[read]

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.randn(4, 4))

            def forward(self, x):
                y = (x * (alias(self.buf) * 2)).sum()
                self.buf.add_(1.0)
                return y

        def case():
            m = M()
            x = torch.randn(alias(m.buf).shape, requires_grad=True)
            return m, (x,), [x]

        self._assert_matches_eager(case, budget=1.0)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize("read", ["view", "chunk", "updated"])
    def test_min_cut_no_recompute_read_of_mutated_input(self, read):
        # view: saving it pins an alias of counts, not a snapshot. chunk: its
        # getitems carry no schema, so aliasing is decided by storage. updated: the
        # forward reads the value after an update. Budget 0 only: above it, min-cut
        # saves the small bool cond anyway (the default-budget test covers aliases).
        cond_fn = {
            "view": lambda c: c.view(-1) > self.THRESHOLD,
            "chunk": lambda c: c.chunk(2)[0] > self.THRESHOLD,
            "updated": lambda c: c.add_(1) > self.THRESHOLD + 1,
        }[read]

        def f(x, counts):
            cond = cond_fn(counts)
            counts.add_(1)
            return torch.where(cond, x * 0.5, x).sum()

        def case():
            x = torch.ones(1, requires_grad=True)
            return f, (x, torch.zeros(self.NUM_BINS, dtype=torch.float64)), [x]

        self._assert_matches_eager(case, budget=0.0)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize("budget", [0.0, 1.0])
    def test_min_cut_no_recompute_read_of_set_input(self, budget):
        # set_ on an input must run under no_grad and stays in the graph (keep=False
        # rejects it), so only the in-graph write-back reveals the mutation.
        import torch._functorch.config as functorch_config

        def f(x, buf):
            y = (x * (buf * 2)).sum()
            with torch.no_grad():
                buf.set_(buf + 1)
            return y

        from torch._functorch import partitioners

        saved = []
        choose = partitioners.choose_saved_values_set

        def spy(*args, **kwargs):
            saved.extend(out := choose(*args, **kwargs))
            return out

        x = torch.ones(4, requires_grad=True)
        compiled = aot_function(
            f,
            nop,
            partition_fn=min_cut_rematerialization_partition,
            keep_inference_input_mutations=True,
        )
        with (
            functorch_config.patch(activation_memory_budget=budget),
            unittest.mock.patch.object(partitioners, "choose_saved_values_set", spy),
        ):
            compiled(x, torch.arange(4.0)).backward()
        self.assertEqual(x.grad, torch.arange(4.0) * 2)
        if budget == 0.0:
            # The budget-0 path saves pinned nodes directly, so the write-back itself
            # must not be pinned. Min-cut never saves it, having no path to the sink.
            targets = [n.target for n in saved]
            self.assertNotIn(torch.ops.aten.set_.source_Tensor, targets)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize("budget", [0.0, 1.0])
    def test_min_cut_no_recompute_read_only_saved_for_backward(self, budget):
        # buf * 2 is outside the DCE'd forward graph, since only the backward uses it.
        class Scale(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, buf):
                ctx.save_for_backward(buf * 2)
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                (scale,) = ctx.saved_tensors
                return grad * scale, None

        def f(x, buf):
            y = Scale.apply(x, buf).sum()
            buf.add_(1)
            return y

        def case():
            x = torch.ones(4, requires_grad=True)
            return f, (x, torch.arange(4.0)), [x]

        self._assert_matches_eager(case, budget=budget)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_no_recompute_read_of_metadata_mutated_input(self):
        # The runtime epilogue applies t_() to the saved input before the backward;
        # a metadata-only mutation is never kept in the graph, whatever
        # keep_inference_input_mutations says. Dynamo does not trace metadata
        # mutations of inputs, hence aot_function.
        def f(a, b):
            y = (a.cos() * b).sin().sum()
            a.t_()
            return y

        a, b = torch.randn(2, 3), torch.randn(2, 3, requires_grad=True)
        f(a.clone(), b).backward()
        expected, b.grad = b.grad, None
        compiled = aot_function(
            f,
            nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        compiled(a, b).backward()
        self.assertEqual(b.grad, expected)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize("budget", [0.0, 0.05, 1.0])
    def test_min_cut_no_recompute_tuple_output_read_by_backward(self, budget):
        # A tuple-producing op cannot be saved, only its getitems. The backward reads
        # them directly, and min-cut never bans a getitem, so pinning them alone lets
        # it recompute the producer after the mutation. max is recomputable and its
        # outputs are larger than counts, so min-cut would rather recompute it than
        # save them. neg_ swaps the larger element, so a recompute changes both the
        # values (the gradient of a) and the indices (the gradient of b).
        def f(a, b, counts):
            s = counts.expand(64, 2).max(dim=1)
            counts.neg_()
            return (a * s.values).sum() + (b * s.indices.double()).sum()

        def case():
            a, b = (
                torch.ones(64, dtype=torch.float64, requires_grad=True)
                for _ in range(2)
            )
            counts = torch.tensor([1.0, 2.0], dtype=torch.float64)
            return f, (a, b, counts), [a, b]

        self._assert_matches_eager(case, budget=budget)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize("budget", [0.0, 1.0])
    def test_min_cut_no_recompute_nested_tuple_output(self, budget):
        # A (Tensor, Tensor[]) output nests getitems two deep, and checkpoint tags
        # each level PREFER_RECOMPUTE, so every level must be pinned. Eager
        # checkpointing recomputes after the mutation, so compare with the function
        # without checkpointing: d/da of sum(a * 2c) + sum(a * 3c * 4c).
        from torch.utils.checkpoint import checkpoint

        with torch.library._scoped_library("_test_nested", "FRAGMENT") as lib:
            lib.define("read(Tensor t) -> (Tensor, Tensor[])")
            for key in ("CompositeExplicitAutograd", "Meta"):
                lib.impl("read", lambda t: (t * 2, [t * 3, t * 4]), key)
            read = torch.ops._test_nested.read.default

            def f(a, counts):
                def fn(a):
                    s, (l0, l1) = read(counts)
                    return (a * s).sum() + (a * l0 * l1).sum()

                y = checkpoint(fn, a, use_reentrant=False)
                counts.add_(1)
                return y

            c = torch.arange(self.NUM_BINS, dtype=torch.float64)

            def case():
                a = torch.ones(self.NUM_BINS, dtype=torch.float64, requires_grad=True)
                return f, (a, c.clone()), [a]

            (grad,), _ = self._min_cut_run(case, budget, compiled=True)
            self.assertEqual(grad, 2 * c + 12 * c * c)

    def test_tensor_results_follow_only_getitems(self):
        # Stream syncs are wrapped in control_deps nodes that can take a tuple
        # producer as a dependency. Such a node uses the producer but is not one of
        # its results.
        import torch.fx as fx
        from torch._functorch.partitioners import _leaf_results, _tensor_results

        def pair(*args):
            return args[0], args[0]

        graph = fx.Graph()
        x = graph.placeholder("x")
        producer = graph.call_function(pair, (x,))
        result = graph.call_function(operator.getitem, (producer, 0))
        dep = graph.call_function(pair, (x, producer))
        graph.call_function(operator.getitem, (dep, 0))
        self.assertEqual(_tensor_results(producer), [producer, result])
        self.assertEqual(_leaf_results(producer), [result])

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    def test_min_cut_no_recompute_batch_norm_saved_stats(self):
        # Training BN reads the running stats, so it is saved, not recomputed, even
        # though its main outputs depend only on batch stats; conservative but
        # consistent. Inductor decomposes BN before partitioning and is unaffected.
        def case():
            m = torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, 3, padding=1),
                torch.nn.BatchNorm2d(4),
                torch.nn.ReLU(),
            )
            x = torch.randn(2, 3, 8, 8, requires_grad=True)
            return (lambda x: m(x).sum()), (x,), [x]

        code = self._assert_matches_eager(case, budget=0.0)
        self.assertNotIn("_native_batch_norm_legit_functional", code)

    @unittest.skipIf(not USE_NETWORKX, "networkx not available")
    @parametrize("subclass", [False, True])
    @parametrize("mutate", [False, True])
    @parametrize("keep", [False, True])
    def test_min_cut_recompute_of_input_read(self, keep, mutate, subclass):
        # Reads of an input are recomputed as before unless the forward mutates it,
        # whether the mutation is kept in the graph or applied by the epilogue.
        def f(x, counts, ids):
            y = torch.where(counts[ids] > self.THRESHOLD, x * 0.5, x).sum()
            if mutate:
                counts.add_(1)
            return y

        def case():
            x = torch.ones(self.NUM_BINS)
            counts = torch.zeros(self.NUM_BINS, dtype=torch.float64)
            if subclass:
                x, counts = TwoTensor(x, x.clone()), TwoTensor(counts, counts.clone())
            return f, (x.requires_grad_(), counts, torch.arange(self.NUM_BINS)), [x]

        code = self._assert_matches_eager(case, budget=0.0, keep=keep)
        self.assertEqual("aten.index.Tensor" in code, not mutate)

    def _default_partition_checkpointed_buffer_read(
        self, keep, read=lambda buf: buf.view(-1) * 2, **checkpoint_kwargs
    ):
        from torch.utils.checkpoint import checkpoint

        def f(x, buf):
            fn = lambda x: (x * read(buf)).sum()  # noqa: E731
            y = checkpoint(fn, x, use_reentrant=False, **checkpoint_kwargs)
            with torch.no_grad():
                buf.add_(1)
            return y

        def backend(gm, example_inputs):
            return aot_module_simplified(
                gm,
                example_inputs,
                fw_compiler=nop,
                partition_fn=default_partition,
                keep_inference_input_mutations=keep,
            )

        x = torch.ones(4, requires_grad=True)
        torch._dynamo.reset()
        compiled = torch.compile(f, backend=backend, fullgraph=True)
        compiled(x, torch.arange(4.0)).backward()
        return x.grad

    @parametrize("keep", [False, True])
    def test_default_partition_no_recompute_read_of_mutated_input(self, keep):
        # Matches the un-checkpointed function: the read sees buf before add_(1).
        grad = self._default_partition_checkpointed_buffer_read(keep)
        self.assertEqual(grad, torch.arange(4.0) * 2)

    def _must_recompute_context_fn(self):
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        torch._logging._internal.warning_once.cache_clear()
        return partial(
            create_selective_checkpoint_contexts,
            lambda ctx, op, *args, **kwargs: CheckpointPolicy.MUST_RECOMPUTE,
        )

    def test_must_recompute_read_of_mutated_input_is_honored(self):
        context_fn = self._must_recompute_context_fn()
        with self.assertLogs("torch._functorch.partitioners", "WARNING") as logs:
            grad = self._default_partition_checkpointed_buffer_read(
                True, context_fn=context_fn
            )
        self.assertIn("Honoring MUST_RECOMPUTE", logs.output[0])
        # The read is recomputed after add_(1), as in eager checkpointing.
        self.assertEqual(grad, (torch.arange(4.0) + 1) * 2)

    @torch._functorch.config.patch(unsafe_allow_recompute_of_mutated_input_reads=True)
    def test_unsafe_allow_recompute_of_mutated_input_reads(self):
        # The read is recomputed after add_(1), as in eager checkpointing.
        grad = self._default_partition_checkpointed_buffer_read(True)
        self.assertEqual(grad, (torch.arange(4.0) + 1) * 2)

    def test_must_recompute_of_metadata_read_does_not_warn(self):
        context_fn = self._must_recompute_context_fn()
        with self.assertNoLogs("torch._functorch.partitioners", "WARNING"):
            grad = self._default_partition_checkpointed_buffer_read(
                True, read=torch.ones_like, context_fn=context_fn
            )
        self.assertEqual(grad, torch.ones(4))

    def test_disable_functionalization_ignores_effect_token_metadata(self):
        def fn(args):
            (x,) = args
            return torch.linalg.inv(x)

        compiled_fn = compiled_function(
            fn,
            nop,
            nop,
            partition_fn=default_partition,
            keep_inference_input_mutations=True,
            disable_functionalization=True,
        )

        x = torch.tensor(
            [[2.0, 0.1, -0.2], [0.3, 1.7, 0.4], [-0.1, 0.2, 2.1]]
        ).requires_grad_()
        eager_x = x.detach().clone().requires_grad_()
        compiled_x = x.detach().clone().requires_grad_()

        eager_out = fn([eager_x])
        (eager_grad,) = torch.autograd.grad(eager_out.sum(), eager_x)

        compiled_out = compiled_fn([compiled_x])
        (compiled_grad,) = torch.autograd.grad(compiled_out.sum(), compiled_x)

        self.assertEqual(compiled_out, eager_out)
        self.assertEqual(compiled_grad, eager_grad)

    def test_static_input_indices_with_effect_tokens(self):
        """Test that static_input_indices are correctly offset when effect tokens are prepended."""
        from torch._functorch._aot_autograd.descriptors import PlainAOTInput
        from torch._functorch._aot_autograd.graph_capture_wrappers import (
            handle_effect_tokens_fn,
        )
        from torch._functorch._aot_autograd.schemas import ViewAndMutationMeta
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        @torch.library.custom_op("test::effectful_static_idx_op", mutates_args=())
        def effectful_static_idx_op(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @effectful_static_idx_op.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        handle = _register_effectful_op(effectful_static_idx_op, EffectType.ORDERED)

        try:
            meta = ViewAndMutationMeta(
                input_info=[],
                output_info=[],
                num_intermediate_bases=0,
                keep_input_mutations=False,
                traced_tangents=[],
                subclass_inp_meta=[],
                subclass_fw_graph_out_meta=[],
                subclass_tangent_meta=[],
                traced_tangents_descs=[],
            )
            meta.tokens = {EffectType.ORDERED: torch.tensor([])}
            # Simulate: params at indices 1, 2 before token insertion
            meta.static_input_indices = [1, 2]

            args = [torch.randn(4, 3), torch.randn(2, 3), torch.randn(2)]
            args_descs = [PlainAOTInput(i) for i in range(3)]

            _, new_args, _ = handle_effect_tokens_fn(
                lambda *a: (torch.randn(1), []),
                args,
                args_descs,
                meta=meta,
                trace_joint=False,
                inner_meta=meta,
            )

            num_tokens = len(meta.tokens)
            self.assertGreater(num_tokens, 0)
            # After prepending tokens, args grow and indices must be offset
            self.assertEqual(len(new_args), len(args) + num_tokens)
            self.assertEqual(
                meta.static_input_indices,
                [1 + num_tokens, 2 + num_tokens],
            )
        finally:
            handle.destroy()

    @parametrize("subclass_weight", [False, True])
    @parametrize("unlift_effect_tokens", [False, True])
    @parametrize("with_effect", [False, True])
    def test_static_input_stamps_with_effect_tokens_in_training(
        self, with_effect, unlift_effect_tokens, subclass_weight
    ):
        """The joint graph's primals start with the effect tokens, so the
        static input indices passed to the partitioner must be offset by the
        token count. Otherwise the is_static_input stamps shift: the parameter
        loses its stamp and a dynamic input can gain one. A tensor-subclass
        parameter is unwrapped into several primals, all of them static."""
        from torch._dynamo.backends.common import aot_autograd
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        @torch.library.custom_op(
            "test::effectful_training_static_stamp", mutates_args=()
        )
        def log(x: torch.Tensor) -> None:
            pass

        @log.register_fake
        def _(x):
            pass

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.randn(3)
                if subclass_weight:
                    weight = TwoTensor(weight, torch.randn(3))
                self.weight = torch.nn.Parameter(weight)

            def forward(self, x):
                if with_effect:
                    log(x)
                return (x * self.weight).sin().sum()

        stamps = []

        def partition_fn(joint_module, joint_inputs, **kwargs):
            out = min_cut_rematerialization_partition(
                joint_module, joint_inputs, **kwargs
            )
            for node in joint_module.graph.find_nodes(op="placeholder"):
                shape = tuple(node.meta["val"].shape)
                if "is_static_input" in node.meta and shape in [(3,), (4, 3)]:
                    stamps.append((shape, node.meta["is_static_input"]))
            return out

        handle = _register_effectful_op(log, EffectType.ORDERED)
        torch._dynamo.reset()
        try:
            with torch._functorch.config.patch(
                unlift_effect_tokens=unlift_effect_tokens,
                enable_autograd_cache=False,
            ):
                backend = aot_autograd(
                    fw_compiler=nop, bw_compiler=nop, partition_fn=partition_fn
                )
                compiled = torch.compile(Model(), backend=backend, fullgraph=True)
                compiled(torch.randn(4, 3, requires_grad=True)).backward()
        finally:
            handle.destroy()
            torch._dynamo.reset()

        num_weights = 2 if subclass_weight else 1
        self.assertEqual(
            sorted(stamps), [((3,), True)] * num_weights + [((4, 3), False)]
        )

    @parametrize("subclass_weight", [False, True])
    @parametrize("training", [False, True])
    @parametrize("unlift_effect_tokens", [False, True])
    def test_static_input_indices_after_effect_token_removal(
        self, unlift_effect_tokens, training, subclass_weight
    ):
        from torch._dynamo.backends.common import aot_autograd
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        @torch.library.custom_op(
            "test::effectful_static_indices_unlift", mutates_args=()
        )
        def log(x: torch.Tensor) -> None:
            pass

        @log.register_fake
        def _(x):
            pass

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.randn(3)
                if subclass_weight:
                    weight = TwoTensor(weight, torch.randn(3))
                self.weight = torch.nn.Parameter(weight)
                self.register_buffer("bias", torch.randn(5))

            def forward(self, x):
                log(x)
                return x.sum() + self.weight.sum() + self.bias.sum()

        captured = []

        def compiler(gm, example_inputs):
            metadata = torch._guards.TracingContext.get().fw_metadata
            if metadata is None:
                raise AssertionError("Expected forward metadata in compiler")
            captured.append(
                (
                    list(metadata.static_input_indices),
                    [tuple(x.shape) for x in example_inputs],
                )
            )
            return make_boxed_func(gm.forward)

        handle = _register_effectful_op(log, EffectType.ORDERED)
        torch._dynamo.reset()
        try:
            with (
                torch.set_grad_enabled(training),
                torch._functorch.config.patch(
                    unlift_effect_tokens=unlift_effect_tokens,
                    enable_autograd_cache=False,
                ),
            ):
                compiled = torch.compile(
                    Model(),
                    backend=aot_autograd(fw_compiler=compiler, bw_compiler=nop),
                    fullgraph=True,
                    dynamic=False,
                )
                out = compiled(torch.randn(7, requires_grad=training))
                if training:
                    out.backward()
        finally:
            handle.destroy()
            torch._dynamo.reset()

        self.assertEqual(len(captured), 1)
        indices, shapes = captured[0]
        weight_shapes = [(3,), (3,)] if subclass_weight else [(3,)]
        # The inputs are the token (if kept), x, the weight and the bias.
        num_tokens = int(not unlift_effect_tokens)
        self.assertEqual(len(shapes), num_tokens + 1 + len(weight_shapes) + 1)
        self.assertTrue(all(0 <= i < len(shapes) for i in indices))
        self.assertEqual(sorted(shapes[i] for i in indices), [*weight_shapes, (5,)])

    def _make_wrapper_via_post_compile(self, compiled_fn, num_tokens):
        from torch._functorch._aot_autograd.runtime_wrappers import EffectTokensWrapper

        mock_meta = SimpleNamespace(tokens=dict.fromkeys(range(num_tokens)))
        mock_aot_config = SimpleNamespace()
        return EffectTokensWrapper().post_compile(
            compiled_fn, mock_aot_config, runtime_metadata=mock_meta
        )

    def test_effect_tokens_codegen_single(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_single_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:
            with capture_codegen_source("effect_tokens_wrapper") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.ops.test.codegen_single_effect(x)

                x = torch.randn(4)
                out = f(x)

            self.assertEqual(out, x)
            self.assertEqual(
                len(captured),
                1,
                "Expected effect_tokens_wrapper codegen artifact to be emitted",
            )
            source = captured[0]
            self.assertIn("None", source)
            self.assertIn("outs[1:]", source)
        finally:
            handle.destroy()

    def test_effect_tokens_no_codegen_when_zero(self):
        with capture_codegen_source("effect_tokens_wrapper") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4)
            out = f(x)

        self.assertEqual(out, x * 2)
        self.assertEqual(
            len(captured),
            0,
            "No codegen artifact should be emitted when there are no effect tokens",
        )

    def test_effect_tokens_codegen_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_correctness_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_correctness_effect(x)
                return y + 1

            x = torch.randn(3, 3)
            out = f(x)
            self.assertEqual(out, x + 1)
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_with_mutation(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_mutation_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_mutation_effect(x)
                x.add_(1)
                return y

            x = torch.randn(4)
            x_ref = x.clone()
            out = f(x)

            self.assertEqual(out, x_ref)
            self.assertEqual(x, x_ref + 1)
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_multiple_outputs(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_multi_out_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_multi_out_effect(x)
                return y, x * 2, x + 1

            x = torch.randn(4)
            out1, out2, out3 = f(x)

            self.assertEqual(out1, x)
            self.assertEqual(out2, x * 2)
            self.assertEqual(out3, x + 1)
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_training_path(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_training_effect")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return grad

        op.register_autograd(backward, setup_context=setup_context)
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_training_effect(x)
                return y * 2

            x = torch.randn(3, requires_grad=True)
            out = f(x)
            out.sum().backward()

            self.assertEqual(out, x * 2)
            self.assertEqual(x.grad, torch.full((3,), 2.0))
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_multiple_tokens(self):
        call_log = []

        def mock_compiled_fn(args):
            call_log.append(list(args))
            return list(range(len(args)))

        wrapper = self._make_wrapper_via_post_compile(mock_compiled_fn, num_tokens=2)

        args = [10, 20, 30]
        result = wrapper(args)
        self.assertEqual(len(call_log), 1)
        self.assertEqual(call_log[0], [None, None, 10, 20, 30])
        self.assertEqual(args, [])
        self.assertEqual(list(result), [2, 3, 4])

    def test_effect_tokens_codegen_none_output(self):
        def mock_compiled_fn(args):
            return None

        wrapper = self._make_wrapper_via_post_compile(mock_compiled_fn, num_tokens=2)

        result = wrapper([10, 20])
        self.assertIsNone(result)

    # An AOTAutogradCache hit skips the fw/bw compilers, so the backend never captures a graph.
    @torch._functorch.config.patch(enable_autograd_cache=False)
    def test_force_save_effectful_ops(self):
        """Test that effectful op outputs are saved, not recomputed.

        This test traces a function with a with_effects node and verifies
        that the getitem outputs are marked MUST_SAVE.
        """
        from torch._functorch.partitioners import (
            CheckpointPolicy,
            force_save_effectful_ops,
        )
        from torch._higher_order_ops.effects import _register_effectful_op, with_effects
        from torch._library.effects import EffectType

        @torch.library.custom_op("test::effectful_op", mutates_args=())
        def effectful_op(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        @effectful_op.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        handle = _register_effectful_op(effectful_op, EffectType.ORDERED)

        try:
            gm = None

            def graph_capture_backend(graph_module, example_inputs):
                """Custom backend that captures the graph before passing to inductor."""
                nonlocal gm

                from torch._inductor.compile_fx import compile_fx, compile_fx_inner

                def log_and_compile(graph_module, example_inputs, **kwargs):
                    nonlocal gm
                    gm = graph_module
                    return compile_fx_inner(graph_module, example_inputs, **kwargs)

                return compile_fx(
                    graph_module, example_inputs, inner_compile=log_and_compile
                )

            @torch.compile(backend=graph_capture_backend)
            def fn(x, weight):
                a = torch.ops.test.effectful_op(x)
                return a.sum() * weight

            x = torch.randn(4, 4)
            weight = torch.randn(4, 4)
            fn(x, weight)
            self.assertIsNotNone(gm, "backend did not capture a graph")

            force_save_effectful_ops(gm)

            with_effects_nodes = [
                n
                for n in gm.graph.nodes
                if n.op == "call_function" and n.target == with_effects
            ]
            self.assertEqual(
                len(with_effects_nodes), 1, "should have one with_effects node"
            )

            getitem_nodes = [
                n
                for n in gm.graph.nodes
                if n.op == "call_function"
                and n.target == operator.getitem
                and n.args[0] == with_effects_nodes[0]
            ]

            def is_must_save(node):
                return node.meta.get("recompute") == CheckpointPolicy.MUST_SAVE

            must_save_count = sum(1 for n in getitem_nodes if is_must_save(n))
            self.assertEqual(
                must_save_count,
                2,
                lambda msg: f"{msg}\n2 items should be MUST_SAVE, got {must_save_count}",
            )
            self.assertEqual(
                len(getitem_nodes),
                must_save_count,
                "all getitem nodes should be MUST_SAVE",
            )
        finally:
            handle.destroy()

    # An AOTAutogradCache hit skips the fw/bw compilers, so the backend never captures a graph.
    @torch._functorch.config.patch(enable_autograd_cache=False)
    def test_force_save_effectful_ops_nested_tuple(self):
        """Test that effectful ops returning tuples have all tensor outputs marked MUST_SAVE.

        This test creates a custom op that returns a tuple, registers it as effectful,
        and verifies that all tensor getitems are marked MUST_SAVE after tracing.
        """
        from torch._functorch.partitioners import (
            CheckpointPolicy,
            force_save_effectful_ops,
        )
        from torch._higher_order_ops.effects import _register_effectful_op, with_effects
        from torch._library.effects import EffectType

        @torch.library.custom_op("test::effectful_tuple_op", mutates_args=())
        def effectful_tuple_op(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x * 2, x + 1

        @effectful_tuple_op.register_fake
        def _(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), torch.empty_like(x)

        handle = _register_effectful_op(effectful_tuple_op, EffectType.ORDERED)

        try:
            gm = None

            def graph_capture_backend(graph_module, example_inputs):
                """Custom backend that captures the graph before passing to inductor."""
                nonlocal gm

                from torch._inductor.compile_fx import compile_fx, compile_fx_inner

                def log_and_compile(graph_module, example_inputs, **kwargs):
                    nonlocal gm
                    gm = graph_module
                    return compile_fx_inner(graph_module, example_inputs, **kwargs)

                return compile_fx(
                    graph_module, example_inputs, inner_compile=log_and_compile
                )

            @torch.compile(backend=graph_capture_backend)
            def fn(x):
                a, b = torch.ops.test.effectful_tuple_op(x)
                return a.sum() + b.sum()

            x = torch.randn(4, 4)
            fn(x)
            self.assertIsNotNone(gm, "backend did not capture a graph")

            with_effects_node = None
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target == with_effects:
                    with_effects_node = node
                    break
            self.assertIsNotNone(with_effects_node, "should have a with_effects node")

            getitem_nodes = [
                n
                for n in gm.graph.nodes
                if n.op == "call_function"
                and n.target == operator.getitem
                and n.args[0] == with_effects_node
            ]

            force_save_effectful_ops(gm)

            def is_must_save(node):
                return node.meta.get("recompute") == CheckpointPolicy.MUST_SAVE

            tensor_getitem_count = 0
            must_save_count = 0
            for node in getitem_nodes:
                val = node.meta.get("val")
                if isinstance(val, torch.Tensor):
                    tensor_getitem_count += 1
                    if is_must_save(node):
                        must_save_count += 1

            self.assertEqual(
                tensor_getitem_count,
                3,
                lambda msg: f"{msg}\nexpected 3 getitems, got {tensor_getitem_count}",
            )
            self.assertEqual(
                must_save_count,
                tensor_getitem_count,
                lambda msg: f"{msg}\nall {tensor_getitem_count} tensor getitems should be MUST_SAVE, got {must_save_count}",
            )
        finally:
            handle.destroy()

    # --- FunctionalizedRngRuntimeWrapper codegen tests ---

    def _make_rng_wrapper_via_post_compile(
        self, compiled_fn, *, return_new_outs=True, num_forward_returns=1
    ):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            FunctionalizedRngRuntimeWrapper,
        )

        mock_meta = SimpleNamespace(
            is_rng_op_functionalized=True,
            num_mutated_inp_runtime_indices=0,
            num_outputs=num_forward_returns,
            num_intermediate_bases=0,
            num_forward_returns=num_forward_returns,
            num_outputs_rng_offset=1,
        )
        mock_aot_config = SimpleNamespace()
        return FunctionalizedRngRuntimeWrapper(
            return_new_outs=return_new_outs
        ).post_compile(compiled_fn, mock_aot_config, runtime_metadata=mock_meta)

    def test_functionalized_rng_no_codegen(self):
        with capture_codegen_source("functionalized_rng_wrapper") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(
            len(captured),
            0,
            "No codegen should be emitted when RNG is not functionalized",
        )

    def test_functionalized_rng_no_codegen_returns_same_fn(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            FunctionalizedRngRuntimeWrapper,
        )

        sentinel = lambda args: args  # noqa: E731
        mock_meta = SimpleNamespace(
            is_rng_op_functionalized=False,
            num_forward_returns=1,
        )
        result = FunctionalizedRngRuntimeWrapper().post_compile(
            sentinel, SimpleNamespace(), runtime_metadata=mock_meta
        )
        self.assertIs(result, sentinel)

    def test_functionalized_rng_codegen_unit_return_new_outs(self):
        set_offset_log = []

        def mock_get_rng_state():
            return ("seed", "offset")

        def mock_set_offset(val):
            set_offset_log.append(val)

        def mock_compiled_fn(args):
            return [f"out_{i}" for i in range(len(args))]

        from unittest.mock import patch as mock_patch

        with (
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.get_torch_state_as_tuple",
                mock_get_rng_state,
            ),
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.set_new_offset",
                mock_set_offset,
            ),
        ):
            wrapper = self._make_rng_wrapper_via_post_compile(
                mock_compiled_fn, return_new_outs=True, num_forward_returns=2
            )
            result = wrapper(["a", "b"])

        self.assertEqual(set_offset_log, ["out_2"])
        self.assertEqual(result, ["out_0", "out_1", "out_3"])

    def test_functionalized_rng_codegen_unit_no_return_new_outs(self):
        set_offset_log = []

        def mock_get_rng_state():
            return ("seed", "offset")

        def mock_set_offset(val):
            set_offset_log.append(val)

        def mock_compiled_fn(args):
            return [f"out_{i}" for i in range(len(args))]

        from unittest.mock import patch as mock_patch

        with (
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.get_torch_state_as_tuple",
                mock_get_rng_state,
            ),
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.set_new_offset",
                mock_set_offset,
            ),
        ):
            wrapper = self._make_rng_wrapper_via_post_compile(
                mock_compiled_fn, return_new_outs=False, num_forward_returns=2
            )
            result = wrapper(["a", "b"])

        self.assertEqual(set_offset_log, ["out_2"])
        self.assertEqual(result, ["out_0", "out_1", "out_2", "out_3"])

    # --- Backward prologue codegen tests ---

    def test_backward_prologue_codegen_emitted(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            out = f(x)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _backward_prologue(", source)
        self.assertIn("torch._C._functorch.peek_interpreter_stack()", source)

    def test_backward_prologue_no_codegen_for_inference(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_backward_prologue_baked_arity(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x + 1, x * 2, x - 1

            x = torch.randn(4, requires_grad=True)
            out1, out2, out3 = f(x)
            (out1 + out2 + out3).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("if len(flat_args) != 3:", source)

    def test_backward_prologue_tangent_filtering(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2, x.view(-1)

            x = torch.randn(2, 3, requires_grad=True)
            out1, out2 = f(x)
            out1.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_bw_grads = [flat_args[0]]", source)

    def test_backward_prologue_correctness_multi_output(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y, x + y

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        o1, o2 = f(x, y)
        (o1.sum() + o2.sum()).backward()
        self.assertEqual(x.grad, y + 1)
        self.assertEqual(y.grad, x + 1)

    def test_backward_prologue_correctness_with_alias(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x.view(-1)

        x = torch.randn(2, 3, requires_grad=True)
        out1, out2 = f(x)
        out1.sum().backward()
        self.assertEqual(x.grad, torch.full((2, 3), 2.0))

    @xfailIfTorchDynamo
    def test_backward_prologue_correctness_with_mutation(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(x, y):
            x.add_(1)
            return y * 2

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        compiled_f = aot_function(f, nop)
        out = compiled_f(x, y)
        out.sum().backward()
        self.assertEqual(y.grad, torch.full((4,), 2.0))

    def test_backward_prologue_no_deterministic_check_when_true(self):
        prev = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            with capture_codegen_source("backward_prologue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return x * 2

                x = torch.randn(4, requires_grad=True)
                out = f(x)
                out.sum().backward()
        finally:
            torch.use_deterministic_algorithms(prev)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("are_deterministic_algorithms_enabled", source)

    def test_backward_prologue_elides_tokens_when_zero(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("[None]", source)

    def test_backward_prologue_deterministic_check_when_false(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("are_deterministic_algorithms_enabled", source)

    def test_backward_prologue_correctness_with_subclass(self):
        from torch.testing._internal.two_tensor import TwoTensor

        def f(x):
            return x * 2

        a_ref = torch.randn(4, requires_grad=True)
        b_ref = torch.randn(4, requires_grad=True)
        tt_ref = TwoTensor(a_ref, b_ref)
        out_ref = f(tt_ref)
        out_ref.sum().backward()

        a = a_ref.clone().detach().requires_grad_(True)
        b = b_ref.clone().detach().requires_grad_(True)
        tt = TwoTensor(a, b)
        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(tt)
        out.sum().backward()

        self.assertEqual(tt.grad.a, tt_ref.grad.a)
        self.assertEqual(tt.grad.b, tt_ref.grad.b)

    def test_backward_prologue_includes_tokens_when_nonzero(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_prologue_token_bwd")
        fwd_op = _make_effectful_op("bw_prologue_token_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_prologue_token_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_prologue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.ops.test.bw_prologue_token_fwd(x) * 2

                x = torch.randn(4, requires_grad=True)
                out = f(x)
                out.sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[None]", source)
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_prologue_create_graph_mutation_codegen(self):
        @torch.library.custom_op("test::_bw_prologue_clone_mutate", mutates_args={})
        def clone_op(x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @clone_op.register_fake
        def _(x, x1):
            return torch.empty_like(x)

        def backward(ctx, grad):
            with torch.no_grad():
                ctx.x1.zero_()
            return grad * 2, None

        def setup_context(ctx, inputs, output):
            (x, x1) = inputs
            ctx.x1 = x1

        clone_op.register_autograd(backward, setup_context=setup_context)

        with capture_codegen_source("backward_prologue") as captured:

            def fn(x, x1):
                return torch.ops.test._bw_prologue_clone_mutate(x, x1)

            x = torch.randn(3, requires_grad=True)
            x1 = torch.randn(3, requires_grad=True)
            compiled_f = aot_function(fn, nop)
            out = compiled_f(x, x1)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("create_graph=True", source)

    def test_backward_prologue_create_graph_mutation_raises(self):
        @torch.library.custom_op("test::_bw_prologue_clone_mutate2", mutates_args={})
        def clone_op(x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @clone_op.register_fake
        def _(x, x1):
            return torch.empty_like(x)

        def backward(ctx, grad):
            with torch.no_grad():
                ctx.x1.zero_()
            return grad * 2, None

        def setup_context(ctx, inputs, output):
            (x, x1) = inputs
            ctx.x1 = x1

        clone_op.register_autograd(backward, setup_context=setup_context)

        def fn(x, x1):
            return torch.ops.test._bw_prologue_clone_mutate2(x, x1)

        x = torch.randn(3, requires_grad=True)
        x1 = torch.randn(3, requires_grad=True)
        compiled_f = aot_function(fn, nop)
        out = compiled_f(x, x1)
        loss = out.sum()
        with self.assertRaisesRegex(
            RuntimeError,
            "aot_autograd does not support input mutations with "
            "requires_grad in backward for create_graph=True",
        ):
            torch.autograd.grad(loss, x, create_graph=True)

    # --- CompiledFunction.forward codegen tests ---

    def test_compiled_forward_codegen_emitted(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _compiled_forward(", source)
        self.assertIn("if isinstance(fw_outs, tuple):", source)
        self.assertIn("elif not isinstance(fw_outs, list):", source)

    def test_compiled_forward_elides_backward_state(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("BackwardState", source)

    def test_compiled_forward_elides_amp(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("DisableAutocast", source)

    def test_compiled_forward_includes_amp_when_active(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            with torch.autocast("cpu"):
                x = torch.randn(4, requires_grad=True)
                f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_DisableAutocast_", source)

    def test_compiled_forward_no_codegen_for_inference(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_compiled_forward_elides_rng_when_off(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_rng_add_(ctx, args)", source)

    def test_compiled_forward_correctness(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y, x + y

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        o1, o2 = f(x, y)
        (o1.sum() + o2.sum()).backward()
        self.assertEqual(x.grad, y + 1)
        self.assertEqual(y.grad, x + 1)

    # --- CompiledFunction.backward codegen tests ---

    def test_compiled_backward_codegen_emitted(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _compiled_backward(", source)

    def test_compiled_backward_no_codegen_for_inference(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_compiled_backward_elides_rng(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_rng_add_(_ctx_", source)

    def test_compiled_backward_elides_vc_check(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_tensors_no_vc_check", source)

    def test_compiled_backward_correctness(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y + 1

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        out = f(x, y)
        out.sum().backward()
        self.assertEqual(x.grad, y)
        self.assertEqual(y.grad, x)

    def test_compiled_backward_vc_check_codegen(self):
        class VcCheckFn(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x * 2

            @staticmethod
            def setup_context(ctx, inputs, output):
                ctx.out = output

            @staticmethod
            def backward(ctx, grad):
                return grad * ctx.out

        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return VcCheckFn.apply(x)

            x = torch.randn(4, requires_grad=True)
            out = f(x)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_tensors_no_vc_check", source)
        self.assertEqual(x.grad, 2 * x)

    def test_compiled_backward_double_backward(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * x

        x = torch.randn(4, requires_grad=True)
        out = f(x)
        (grad_x,) = torch.autograd.grad(out.sum(), x, create_graph=True)
        self.assertEqual(grad_x, 2 * x)
        self.assertTrue(grad_x.requires_grad)
        self.assertIsNotNone(grad_x.grad_fn)
        with self.assertRaisesRegex(
            RuntimeError, "does not currently support double backward"
        ):
            grad_x.sum().backward()

    def test_compiled_backward_multiple_outputs(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x * x, x + 1

        x = torch.randn(4, requires_grad=True)
        a, b, c = f(x)
        (a + b + c).sum().backward()
        self.assertEqual(x.grad, 2 + 2 * x + 1)

    def test_compiled_backward_dynamic_shapes(self):
        @torch.compile(backend="aot_eager", dynamic=True)
        def f(x):
            return x * x

        for n in [4, 8, 16]:
            x = torch.randn(n, requires_grad=True)
            f(x).sum().backward()
            self.assertEqual(x.grad, 2 * x)

    def test_compiled_backward_rejects_non_list_args(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_compiled_backward,
        )

        bwd_fn = _codegen_compiled_backward(
            num_rng=0, num_tensors_no_vc_check=None, inputs_require_grad=False
        )

        def noop(*a, **kw):
            return None

        with self.assertRaisesRegex(AssertionError, "single mutable list"):
            bwd_fn(
                (torch.tensor(1.0),),
                None,
                noop,
                noop,
                noop,
                noop,
                noop,
            )
        with self.assertRaisesRegex(AssertionError, "single mutable list"):
            bwd_fn(
                (torch.tensor(1.0), torch.tensor(2.0)),
                None,
                noop,
                noop,
                noop,
                noop,
                noop,
            )

    # --- Backward epilogue codegen tests ---

    def test_backward_epilogue_codegen_emitted(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _backward_epilogue(", source)
        self.assertIn("tuple(out)", source)

    def test_backward_epilogue_no_codegen_for_inference(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_backward_epilogue_elides_rng_when_off(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_set_offset_", source)

    def test_backward_epilogue_elides_tokens_when_zero(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("[:-", source)

    def test_backward_epilogue_correctness(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y + 1

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        out = f(x, y)
        out.sum().backward()
        self.assertEqual(x.grad, y)
        self.assertEqual(y.grad, x)

    def test_backward_epilogue_correctness_multi_output(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x * 3

        x = torch.randn(4, requires_grad=True)
        a, b = f(x)
        (a.sum() + b.sum()).backward()
        self.assertEqual(x.grad, torch.full((4,), 5.0))

    def test_backward_epilogue_correctness_with_subclass(self):
        from torch.testing._internal.two_tensor import TwoTensor

        def f(x):
            return x * 2

        a_ref = torch.randn(4, requires_grad=True)
        b_ref = torch.randn(4, requires_grad=True)
        tt_ref = TwoTensor(a_ref, b_ref)
        out_ref = f(tt_ref)
        out_ref.sum().backward()

        a = a_ref.clone().detach().requires_grad_(True)
        b = b_ref.clone().detach().requires_grad_(True)
        tt = TwoTensor(a, b)
        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(tt)
        out.sum().backward()

        self.assertEqual(tt.grad.a, tt_ref.grad.a)
        self.assertEqual(tt.grad.b, tt_ref.grad.b)

    def test_backward_epilogue_subclass_emits_wrap(self):
        from torch.testing._internal.two_tensor import TwoTensor

        with capture_codegen_source("backward_epilogue") as captured:

            def f(x):
                return x * 2

            a = torch.randn(4, requires_grad=True)
            b = torch.randn(4, requires_grad=True)
            tt = TwoTensor(a, b)
            compiled_f = torch.compile(f, backend="aot_eager")
            out = compiled_f(tt)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_wrap_", source)

    def test_backward_epilogue_includes_tokens_when_nonzero(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_epilogue_token_bwd")
        fwd_op = _make_effectful_op("bw_epilogue_token_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epilogue_token_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_epilogue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.ops.test.bw_epilogue_token_fwd(x) * 2

                x = torch.randn(4, requires_grad=True)
                out = f(x)
                out.sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[:-", source)
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_epilogue_tokens_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_epilogue_tok_corr_bwd")
        fwd_op = _make_effectful_op("bw_epilogue_tok_corr_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epilogue_tok_corr_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                return torch.ops.test.bw_epilogue_tok_corr_fwd(x) * 2

            x = torch.randn(4, requires_grad=True)
            out = f(x)
            out.sum().backward()

            self.assertEqual(x.grad, torch.full((4,), 2.0))
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_epilogue_create_graph(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * x

        x = torch.randn(4, requires_grad=True)
        out = f(x)
        (grad_x,) = torch.autograd.grad(out.sum(), x, create_graph=True)
        self.assertEqual(grad_x, 2 * x)

    def test_backward_epilogue_subclass_and_tokens_codegen(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType
        from torch.testing._internal.two_tensor import TwoTensor

        bwd_op = _make_effectful_op("bw_epi_sub_tok_bwd")
        fwd_op = _make_effectful_op("bw_epi_sub_tok_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epi_sub_tok_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_epilogue") as captured:

                def f(x):
                    return torch.ops.test.bw_epi_sub_tok_fwd(x) * 2

                a = torch.randn(4, requires_grad=True)
                b = torch.randn(4, requires_grad=True)
                tt = TwoTensor(a, b)
                compiled_f = torch.compile(f, backend="aot_eager")
                out = compiled_f(tt)
                out.sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[:-", source)
            self.assertIn("_wrap_", source)
        finally:
            h1.destroy()
            h2.destroy()

    @unittest.skip(
        "TwoTensor + effectful tokens backward interaction not yet supported"
    )
    def test_backward_epilogue_subclass_and_tokens_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType
        from torch.testing._internal.two_tensor import TwoTensor

        bwd_op = _make_effectful_op("bw_epi_sub_tok_c_bwd")
        fwd_op = _make_effectful_op("bw_epi_sub_tok_c_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epi_sub_tok_c_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:

            def f(x):
                return torch.ops.test.bw_epi_sub_tok_c_fwd(x) * 2

            a = torch.randn(4, requires_grad=True)
            b = torch.randn(4, requires_grad=True)
            tt = TwoTensor(a, b)
            compiled_f = torch.compile(f, backend="aot_eager")
            out = compiled_f(tt)
            out.sum().backward()

            self.assertEqual(a.grad, torch.full((4,), 2.0))
            self.assertEqual(b.grad, torch.full((4,), 2.0))
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_epilogue_multi_token_codegen(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op1 = _make_effectful_op("bw_epi_mt_bwd1")
        fwd_op1 = _make_effectful_op("bw_epi_mt_fwd1")
        bwd_op2 = _make_effectful_op("bw_epi_mt_bwd2")
        fwd_op2 = _make_effectful_op("bw_epi_mt_fwd2")

        def setup_context1(ctx, inputs, output):
            pass

        def backward1(ctx, grad):
            return torch.ops.test.bw_epi_mt_bwd1(grad)

        def setup_context2(ctx, inputs, output):
            pass

        def backward2(ctx, grad):
            return torch.ops.test.bw_epi_mt_bwd2(grad)

        fwd_op1.register_autograd(backward1, setup_context=setup_context1)
        fwd_op2.register_autograd(backward2, setup_context=setup_context2)
        h1 = _register_effectful_op(fwd_op1, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op1, EffectType.ORDERED)
        h3 = _register_effectful_op(fwd_op2, EffectType.ORDERED)
        h4 = _register_effectful_op(bwd_op2, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_epilogue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    y = torch.ops.test.bw_epi_mt_fwd1(x)
                    return torch.ops.test.bw_epi_mt_fwd2(y) * 2

                x = torch.randn(4, requires_grad=True)
                f(x).sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[:-1]", source)
        finally:
            h1.destroy()
            h2.destroy()
            h3.destroy()
            h4.destroy()

    def test_backward_epilogue_multi_token_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op1 = _make_effectful_op("bw_epi_mtc_bwd1")
        fwd_op1 = _make_effectful_op("bw_epi_mtc_fwd1")
        bwd_op2 = _make_effectful_op("bw_epi_mtc_bwd2")
        fwd_op2 = _make_effectful_op("bw_epi_mtc_fwd2")

        def setup_context1(ctx, inputs, output):
            pass

        def backward1(ctx, grad):
            return torch.ops.test.bw_epi_mtc_bwd1(grad)

        def setup_context2(ctx, inputs, output):
            pass

        def backward2(ctx, grad):
            return torch.ops.test.bw_epi_mtc_bwd2(grad)

        fwd_op1.register_autograd(backward1, setup_context=setup_context1)
        fwd_op2.register_autograd(backward2, setup_context=setup_context2)
        h1 = _register_effectful_op(fwd_op1, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op1, EffectType.ORDERED)
        h3 = _register_effectful_op(fwd_op2, EffectType.ORDERED)
        h4 = _register_effectful_op(bwd_op2, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.bw_epi_mtc_fwd1(x)
                return torch.ops.test.bw_epi_mtc_fwd2(y) * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

            self.assertEqual(x.grad, torch.full((4,), 2.0))
        finally:
            h1.destroy()
            h2.destroy()
            h3.destroy()
            h4.destroy()

    def test_backward_epilogue_subclass_and_rng_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=True,
            num_outputs_rng_offset=1,
        )

        def dummy_wrap(out):
            return out

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(
                fw_metadata, SimpleNamespace(grad_input_metas=[]), dummy_wrap
            )

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_set_offset_", source)
        self.assertIn("_wrap_", source)
        self.assertNotIn("[:-", source)

    def test_backward_epilogue_subclass_tokens_and_rng_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=2,
            is_rng_op_functionalized=True,
            num_outputs_rng_offset=1,
        )

        def dummy_wrap(out):
            return out

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(
                fw_metadata, SimpleNamespace(grad_input_metas=[]), dummy_wrap
            )

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("[:-2]", source)
        self.assertIn("_set_offset_", source)
        self.assertIn("_wrap_", source)
        token_pos = source.index("[:-2]")
        rng_pos = source.index("_set_offset_")
        wrap_pos = source.index("_wrap_")
        self.assertLess(token_pos, rng_pos)
        self.assertLess(rng_pos, wrap_pos)

    def test_backward_epilogue_subclass_fallback_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(fw_metadata, subclass_meta, None)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_wrap_subclasses_", source)
        self.assertNotIn("_wrap_(", source)

    def test_backward_epilogue_subclass_fallback_none_metas_raises(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=None)

        with self.assertRaises(AssertionError):
            _codegen_backward_epilogue(fw_metadata, subclass_meta, None)

    def test_backward_epilogue_make_subclass_override_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        def dummy_wrap(out):
            return out

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(fw_metadata, subclass_meta, dummy_wrap)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("make_subclass_override", source)
        self.assertIn("_wrap_(", source)
        self.assertIn("_wrap_subclasses_(", source)

    def test_backward_epilogue_make_subclass_override_fast_path(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        call_log = []

        def fast_wrap(out):
            call_log.append("fast")
            return out

        fn = _codegen_backward_epilogue(fw_metadata, subclass_meta, fast_wrap)
        fn([1, 2, 3])
        self.assertEqual(call_log, ["fast"])

    def test_backward_epilogue_make_subclass_override_slow_path(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        call_log = []

        def fast_wrap(out):
            call_log.append("fast")
            return out

        def override(meta, is_runtime, args):
            call_log.append("override")
            return args[0]

        fn = _codegen_backward_epilogue(fw_metadata, subclass_meta, fast_wrap)
        fn([], make_subclass_override=override)
        self.assertNotIn("fast", call_log)

    def test_backward_epilogue_no_subclass_no_override_param(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(fw_metadata, None, None)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("make_subclass_override", source)

    # --- Compiled autograd + backward epilogue integration tests ---

    def _run_with_compiled_autograd(self, fn, compiler_fn=None):
        from torch._dynamo import compiled_autograd

        if compiler_fn is None:

            def compiler_fn(gm):
                return torch.compile(
                    gm, backend="aot_eager", fullgraph=True, dynamic=True
                )

        torch._dynamo.reset()
        with (
            compiled_autograd._enable(compiler_fn),
            torch.autograd.set_multithreading_enabled(False),
        ):
            return fn()

    def test_backward_epilogue_compiled_autograd_basic(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2

        def run():
            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()
            return x.grad

        expected = run()
        torch._dynamo.reset()
        actual = self._run_with_compiled_autograd(run)
        self.assertEqual(actual, expected)

    def test_backward_epilogue_compiled_autograd_multi_output(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x * 3

        def run():
            x = torch.randn(4, requires_grad=True)
            a, b = f(x)
            (a.sum() + b.sum()).backward()
            return x.grad

        expected = run()
        torch._dynamo.reset()
        actual = self._run_with_compiled_autograd(run)
        self.assertEqual(actual, expected)

    def test_backward_epilogue_compiled_autograd_subclass(self):
        from torch.testing._internal.two_tensor import TwoTensor

        def f(x):
            return x * 2

        compiled_f = torch.compile(f, backend="aot_eager")

        def run():
            a = torch.randn(4, requires_grad=True)
            b = torch.randn(4, requires_grad=True)
            tt = TwoTensor(a, b)
            out = compiled_f(tt)
            out.sum().backward()
            return a.grad, b.grad

        expected = run()
        torch._dynamo.reset()
        actual = self._run_with_compiled_autograd(run)
        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])

    # --- AOTSyntheticBaseWrapper codegen tests ---

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_emitted(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        with capture_codegen_source("synthetic_base_wrapper") as captured:

            def f(a, b):
                a.mul_(2)
                return a + 1

            base = torch.randn(8)
            compiled_f = aot_function(f, nop)
            compiled_f(base[:6], base[2:])

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _synthetic_base_wrapper(", source)
        self.assertIn("_bases", source)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_correctness(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(a, b):
            a.mul_(2)
            return a + b

        base = torch.randn(8)
        a = base[:6]
        b = base[2:]
        a_ref = a.clone()
        compiled_f = aot_function(f, nop)
        compiled_f(a, b)
        self.assertEqual(a, a_ref * 2)

    def test_synthetic_base_no_codegen_when_not_needed(self):
        with capture_codegen_source("synthetic_base_wrapper") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_metadata_mutation(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(a, b):
            a.mul_(2)
            b.t_()
            return a + 1

        base = torch.randn(4, 4)
        a = base[:3, :]
        b = base[1:, :]

        with capture_codegen_source("synthetic_base_wrapper") as captured:
            compiled_f = aot_function(f, nop)
            compiled_f(a, b)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("as_strided_", source)
        self.assertIn("_meta_mut", source)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_multiple_base_groups(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        base1 = torch.randn(8)
        base2 = torch.randn(8)
        a1 = base1[:6]
        a2 = base1[2:]
        b1 = base2[:6]
        b2 = base2[2:]

        def f(a1, a2, b1, b2):
            a1.mul_(2)
            b1.mul_(3)
            return a1 + a2 + b1 + b2

        with capture_codegen_source("synthetic_base_wrapper") as captured:
            compiled_f = aot_function(f, nop)
            compiled_f(a1, a2, b1, b2)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("[None] * 2", source)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_with_non_aliased_args(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        base = torch.randn(8)
        a = base[:6]
        b = base[2:]
        c = torch.randn(6)

        def f(a, b, c):
            a.mul_(2)
            return a + b + c

        compiled_f = aot_function(f, nop)
        a_ref = a.clone()
        compiled_f(a, b, c)
        self.assertEqual(a, a_ref * 2)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_base_is_none(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(a, b):
            a.add_(1)
            return a + b

        base = torch.randn(8)
        a = base[:6].detach()
        b = base[2:].detach()
        self.assertIsNone(a._base)
        self.assertIsNone(b._base)

        a_ref = a.clone()
        with capture_codegen_source("synthetic_base_wrapper") as captured:
            compiled_f = aot_function(f, nop)
            compiled_f(a, b)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("torch.empty((0,)", source)
        self.assertIn("set_", source)
        self.assertEqual(a, a_ref + 1)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_metadata_mutation_correctness(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(a, b):
            a.mul_(2)
            b.t_()
            return a + 1

        base = torch.randn(4, 4)
        a = base[:3, :]
        b = base[1:, :]

        a_ref = a.clone()
        b_shape_before = b.shape

        compiled_f = aot_function(f, nop)
        compiled_f(a, b)

        self.assertEqual(a, a_ref * 2)
        self.assertEqual(b.shape, (b_shape_before[1], b_shape_before[0]))

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_multiple_groups_correctness(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        base1 = torch.randn(8)
        base2 = torch.randn(8)
        a1 = base1[:6]
        a2 = base1[2:]
        b1 = base2[:6]
        b2 = base2[2:]

        def f(a1, a2, b1, b2):
            a1.mul_(2)
            b1.mul_(3)
            return a1 + a2 + b1 + b2

        a1_ref = a1.clone()
        b1_ref = b1.clone()

        compiled_f = aot_function(f, nop)
        compiled_f(a1, a2, b1, b2)

        self.assertEqual(a1, a1_ref * 2)
        self.assertEqual(b1, b1_ref * 3)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_all_aliased_no_others(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(a, b):
            a.mul_(2)
            return a + b

        base = torch.randn(8)
        a = base[:6]
        b = base[2:]

        a_ref = a.clone()

        with capture_codegen_source("synthetic_base_wrapper") as captured:
            compiled_f = aot_function(f, nop)
            compiled_f(a, b)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_bases + []", source)
        self.assertEqual(a, a_ref * 2)

    @xfailIfTorchDynamo
    def test_synthetic_base_codegen_non_aliased_before_aliased(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(c, a, b):
            a.mul_(2)
            return a + b + c

        c = torch.randn(6)
        base = torch.randn(8)
        a = base[:6]
        b = base[2:]

        c_ref = c.clone()
        a_ref = a.clone()

        compiled_f = aot_function(f, nop)
        compiled_f(c, a, b)

        self.assertEqual(a, a_ref * 2)
        self.assertEqual(c, c_ref)

    def _compile_with_aot_stage2(
        self,
        f: Callable[[torch.Tensor], torch.Tensor],
        arg: torch.Tensor,
        *,
        fw_compiler: Callable[[torch.fx.GraphModule, list[Any]], Callable[..., Any]],
        bw_compiler: Callable[[torch.fx.GraphModule, list[Any]], Callable[..., Any]]
        | None = None,
        inference_compiler: Callable[
            [torch.fx.GraphModule, list[Any]], Callable[..., Any]
        ]
        | None = None,
    ) -> tuple[Callable[..., Any], pytree.TreeSpec, Any]:
        from torch._functorch._aot_autograd.descriptors import PlainAOTInput
        from torch._functorch._aot_autograd.frontend_utils import (
            construct_fake_mode,
            process_inputs,
        )
        from torch._functorch._aot_autograd.graph_compile import (
            aot_stage1_graph_capture,
            aot_stage2_compile,
        )
        from torch._functorch._aot_autograd.utils import create_tree_flattened_fn
        from torch._functorch.aot_autograd import AOTConfig, create_aot_state

        flat_args = [arg]
        flat_fn, out_spec = create_tree_flattened_fn(f, (arg,), {})
        aot_config = AOTConfig(
            fw_compiler=None,
            bw_compiler=None,
            inference_compiler=None,
            partition_fn=None,
            decompositions=None,
            num_params_buffers=0,
            aot_id=0,
            keep_inference_input_mutations=True,
            enable_log=False,
        )
        fake_mode, shape_env = construct_fake_mode(flat_args, aot_config)
        fake_flat_args, act_input_paths = process_inputs(
            flat_args, aot_config, fake_mode, shape_env
        )
        flat_args_descs = [PlainAOTInput(i) for i in range(len(fake_flat_args))]

        with ExitStack() as stack:
            aot_state = create_aot_state(
                stack,
                flat_fn,
                fake_flat_args,
                flat_args_descs,
                aot_config,
                fake_mode,
                shape_env,
            )
            aot_state.fw_metadata.act_input_paths = act_input_paths
            aot_config_before_stage2 = aot_state.aot_config
            aot_graph_capture = aot_stage1_graph_capture(aot_state, flat_fn)
            compiled_fn, _ = aot_stage2_compile(
                aot_state,
                aot_graph_capture,
                default_partition,
                fw_compiler,
                bw_compiler,
                inference_compiler,
            )

        return compiled_fn, out_spec, aot_config_before_stage2

    def test_aot_stage2_keeps_aot_config_immutable_for_lazy_backward(self):
        import dataclasses

        bw_compile_calls = [0]

        def f(x):
            return (x.sin() * x).sum()

        def fw_compiler(gm, example_inputs):
            return make_boxed_func(gm)

        def bw_compiler(gm, example_inputs):
            bw_compile_calls[0] += 1
            return make_boxed_func(gm)

        compiled_x = torch.randn(4, requires_grad=True)
        eager_x = compiled_x.detach().clone().requires_grad_()

        compiled_fn, out_spec, aot_config = self._compile_with_aot_stage2(
            f,
            compiled_x,
            fw_compiler=fw_compiler,
            bw_compiler=bw_compiler,
        )

        self.assertIsNone(aot_config.partition_fn)
        self.assertIsNone(aot_config.fw_compiler)
        self.assertIsNone(aot_config.bw_compiler)
        self.assertIsNone(aot_config.inference_compiler)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            aot_config.partition_fn = default_partition

        compiled_out = out_spec.unflatten(compiled_fn([compiled_x]))
        eager_out = f(eager_x)
        self.assertEqual(bw_compile_calls[0], 0)
        compiled_out.backward()
        eager_out.backward()

        self.assertEqual(compiled_out, eager_out)
        self.assertEqual(compiled_x.grad, eager_x.grad)
        self.assertEqual(bw_compile_calls[0], 1)

    def test_aot_stage2_uses_explicit_inference_compiler(self):
        fw_compile_calls = [0]
        inference_compile_calls = [0]

        def f(x):
            return x.cos()

        def fw_compiler(gm, example_inputs):
            fw_compile_calls[0] += 1
            return make_boxed_func(gm)

        def inference_compiler(gm, example_inputs):
            inference_compile_calls[0] += 1
            return make_boxed_func(gm)

        x = torch.randn(4)

        compiled_fn, out_spec, aot_config = self._compile_with_aot_stage2(
            f,
            x,
            fw_compiler=fw_compiler,
            inference_compiler=inference_compiler,
        )

        compiled_out = out_spec.unflatten(compiled_fn([x]))

        self.assertEqual(compiled_out, f(x))
        self.assertEqual(fw_compile_calls[0], 0)
        self.assertEqual(inference_compile_calls[0], 1)
        self.assertIsNone(aot_config.inference_compiler)

    def test_collect_metadata_subclass_fw_outs_follow_input_mutation_type(self):
        from torch._functorch._aot_autograd.collect_metadata_analysis import (
            run_functionalized_fw_and_collect_metadata,
        )
        from torch._functorch._aot_autograd.descriptors import PlainAOTInput
        from torch._functorch._aot_autograd.schemas import SubclassCreationMeta

        def f(x):
            x.add_(1)
            return [torch.sin(x)]

        fake_mode = FakeTensorMode()
        subclass_arg = TwoTensor(
            fake_mode.from_tensor(torch.ones(2)),
            fake_mode.from_tensor(torch.ones(2)),
        )

        keep_input_mutations_meta = run_functionalized_fw_and_collect_metadata(
            f,
            flat_args_descs=[PlainAOTInput(0)],
            keep_input_mutations=True,
            static_input_indices=[],
        )(subclass_arg)
        self.assertEqual(keep_input_mutations_meta.mutated_inp_runtime_indices, [])
        self.assertEqual(len(keep_input_mutations_meta.subclass_fw_graph_out_meta), 1)
        self.assertIsInstance(
            keep_input_mutations_meta.subclass_fw_graph_out_meta[0],
            SubclassCreationMeta,
        )
        self.assertEqual(
            keep_input_mutations_meta.subclass_fw_graph_out_meta[
                0
            ].flat_tensor_start_idx,
            0,
        )

        out_of_graph_mutation_meta = run_functionalized_fw_and_collect_metadata(
            f,
            flat_args_descs=[PlainAOTInput(0)],
            keep_input_mutations=False,
            static_input_indices=[],
        )(subclass_arg)
        self.assertEqual(out_of_graph_mutation_meta.mutated_inp_runtime_indices, [0])
        self.assertEqual(len(out_of_graph_mutation_meta.subclass_fw_graph_out_meta), 2)
        self.assertIsInstance(
            out_of_graph_mutation_meta.subclass_fw_graph_out_meta[0],
            SubclassCreationMeta,
        )
        self.assertIsInstance(
            out_of_graph_mutation_meta.subclass_fw_graph_out_meta[1],
            SubclassCreationMeta,
        )
        self.assertEqual(
            out_of_graph_mutation_meta.subclass_fw_graph_out_meta[
                0
            ].flat_tensor_start_idx,
            0,
        )
        self.assertEqual(
            out_of_graph_mutation_meta.subclass_fw_graph_out_meta[
                1
            ].flat_tensor_start_idx,
            2,
        )

    def test_collect_metadata_subclass_fw_outs_include_metadata_only_mutation(self):
        from torch._functorch._aot_autograd.collect_metadata_analysis import (
            run_functionalized_fw_and_collect_metadata,
        )
        from torch._functorch._aot_autograd.descriptors import PlainAOTInput
        from torch._functorch._aot_autograd.schemas import (
            PlainTensorMeta,
            SubclassCreationMeta,
        )

        def f(x):
            x.transpose_(0, 1)
            return [TwoTensor(torch.sin(x), torch.cos(x))]

        fake_mode = FakeTensorMode()
        arg = fake_mode.from_tensor(torch.ones(2, 3))

        metadata = run_functionalized_fw_and_collect_metadata(
            f,
            flat_args_descs=[PlainAOTInput(0)],
            keep_input_mutations=True,
            static_input_indices=[],
        )(arg)

        self.assertEqual(metadata.mutated_inp_runtime_indices, [0])
        self.assertEqual(len(metadata.subclass_fw_graph_out_meta), 2)
        self.assertIsInstance(metadata.subclass_fw_graph_out_meta[0], PlainTensorMeta)
        self.assertEqual(metadata.subclass_fw_graph_out_meta[0].unwrapped_idx, 0)
        self.assertIsInstance(
            metadata.subclass_fw_graph_out_meta[1],
            SubclassCreationMeta,
        )
        self.assertEqual(
            metadata.subclass_fw_graph_out_meta[1].flat_tensor_start_idx,
            1,
        )

    def test_collect_metadata_subclass_fw_outs_include_intermediate_bases(self):
        from torch._functorch._aot_autograd.collect_metadata_analysis import (
            run_functionalized_fw_and_collect_metadata,
        )
        from torch._functorch._aot_autograd.descriptors import PlainAOTInput
        from torch._functorch._aot_autograd.schemas import PlainTensorMeta

        def f(x):
            y = x.a + x.b
            return [y.view(-1), y.view(-1)]

        fake_mode = FakeTensorMode()
        subclass_arg = TwoTensor(
            fake_mode.from_tensor(torch.ones(2, 3, requires_grad=True)),
            fake_mode.from_tensor(torch.ones(2, 3, requires_grad=True)),
        )

        metadata = run_functionalized_fw_and_collect_metadata(
            f,
            flat_args_descs=[PlainAOTInput(0)],
            keep_input_mutations=True,
            static_input_indices=[],
        )(subclass_arg)

        self.assertEqual(metadata.num_intermediate_bases, 1)
        self.assertEqual(len(metadata.subclass_fw_graph_out_meta), 3)
        self.assertTrue(
            all(
                isinstance(out_meta, PlainTensorMeta)
                for out_meta in metadata.subclass_fw_graph_out_meta
            )
        )
        self.assertEqual(
            [
                out_meta.unwrapped_idx
                for out_meta in metadata.subclass_fw_graph_out_meta
            ],
            [0, 1, 2],
        )

    def test_collect_metadata_no_grad_no_op_view_of_user_output(self):
        # https://github.com/pytorch/pytorch/issues/191449
        # Without gradients, a no-op view of another user output must still be
        # classified as an alias so the runtime wrapper regenerates a distinct
        # tensor object; otherwise the backend may return one object for both
        # outputs, while eager returns distinct objects.
        from torch._functorch._aot_autograd.collect_metadata_analysis import (
            run_functionalized_fw_and_collect_metadata,
        )
        from torch._functorch._aot_autograd.descriptors import PlainAOTInput
        from torch._functorch._aot_autograd.schemas import OutputType

        def f(x):
            base = x + 1
            return [base.view(-1), base]

        fake_mode = FakeTensorMode()
        arg = fake_mode.from_tensor(torch.ones(1))

        metadata = run_functionalized_fw_and_collect_metadata(
            f,
            flat_args_descs=[PlainAOTInput(0)],
            keep_input_mutations=True,
            static_input_indices=[],
        )(arg)

        self.assertEqual(
            metadata.output_info[0].output_type,
            OutputType.alias_of_intermediate_base_is_user_output,
        )
        self.assertEqual(metadata.output_info[0].base_idx, 1)
        self.assertEqual(metadata.output_info[1].output_type, OutputType.non_alias)
        self.assertEqual(metadata.num_intermediate_bases, 0)

    def test_register_hook_in_checkpoint_accumulated_grad(self):
        def body(y):
            y.register_hook(lambda grad: grad * 0.5)
            return y.clone()

        def fn(x):
            y = x * 2
            z = torch.utils.checkpoint.checkpoint(body, y, use_reentrant=False)
            return z + y

        x = torch.randn(4, requires_grad=True)
        out = fn(x)
        out.sum().backward()
        eager_grad = x.grad.clone()

        x2 = x.detach().clone().requires_grad_(True)
        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        out2 = opt_fn(x2)
        out2.sum().backward()
        self.assertEqual(x2.grad, eager_grad)

    def test_size_of_void_returning_nodes(self):
        # Void-returning ops have no `val` metadata. _size_of must return 0
        # for them instead of raising RuntimeError.
        from torch._functorch.partitioners import _size_of

        g = torch.fx.Graph()
        for target in (
            torch.ops.aten._assert_async.default,
            torch.ops.aten._assert_async.msg,
            torch.ops.aten._assert_scalar.default,
            torch.ops.aten.sym_constrain_range.default,
            torch.ops.aten._assert_tensor_metadata.default,
        ):
            node = g.call_function(target, args=())
            self.assertEqual(_size_of(node), 0)

    def test_estimate_runtime_device_argument(self):
        import torch._functorch.config as functorch_config
        from torch._functorch.partitioners import estimate_runtime

        graph = torch.fx.Graph()
        device = graph.placeholder("device")
        device.meta["val"] = torch.device("cpu")
        node = graph.call_function(
            torch.ops.aten.ones.default, args=([2, 3],), kwargs={"device": device}
        )
        with functorch_config.patch(activation_memory_budget_runtime_estimator="flops"):
            self.assertEqual(estimate_runtime(node), 1)

        outputs = []

        def benchmark(fn):
            outputs.append(fn())
            return 1.0

        with (
            functorch_config.patch(
                activation_memory_budget_runtime_estimator="profile"
            ),
            patch(
                "torch._inductor.runtime.benchmarking.benchmarker.benchmark_gpu",
                side_effect=benchmark,
            ) as timer,
        ):
            self.assertEqual(estimate_runtime(node), 1.0)
        timer.assert_called_once()
        self.assertEqual(outputs, [torch.ones(2, 3, device="cpu")])

    def test_size_of_fake_script_object(self):
        import torch._functorch.config as functorch_config
        from torch._functorch.partitioners import _size_of
        from torch._library.fake_class_registry import FakeScriptObject

        g = torch.fx.Graph()
        node = g.call_function(torch.ops.aten.abs.default, args=())
        node.meta["val"] = FakeScriptObject(None, "test_class", None)

        # A (Fake)ScriptObject may hold tensors internally, so by default
        # _size_of refuses to guess its memory footprint and raises.
        with self.assertRaisesRegex(RuntimeError, "Cannot compute the size"):
            _size_of(node)

        # The unsafe escape hatch makes _size_of assume such objects are
        # zero size, unblocking compilation at the cost of soundness.
        with functorch_config.patch(unsafe_treat_script_objects_as_zero_size=True):
            self.assertEqual(_size_of(node), 0)

    def _build_control_deps_graph(
        self,
        deps,
        additional_deps=(),
        subgraph_op=None,
        fwd_uses=None,
    ):
        """Build a minimal control_deps test graph.

        Args:
            deps: list of ("fwd" | "bw") indicating validity of each dep
            additional_deps: list of ("fwd" | "bw") for ordering deps
            subgraph_op: if provided, the subgraph's first output is
                         op(dep_0) instead of None
            fwd_uses: which dep indices (0-based) to consume in the forward
                      output. Defaults to all fwd deps.
        Returns: (graph, inputs, outputs, outputs_descs, mod)
        """
        import torch.fx as fx
        from torch._functorch._aot_autograd.descriptors import DummyAOTOutput
        from torch._inductor.fx_passes.control_dependencies import (
            control_deps as cd_hop,
        )

        g = fx.Graph()
        mod = torch.nn.Module()
        t = torch.randn(4)

        fwd_in = g.placeholder("primals_0")
        fwd_in.meta = {"val": t}
        bw_in = g.placeholder("tangents_0")
        bw_in.meta = {"val": t}

        def _make_val(label):
            if label == "fwd":
                n = g.call_function(torch.ops.aten.sin.default, (fwd_in,))
            else:
                n = g.call_function(torch.ops.aten.cos.default, (bw_in,))
            n.meta = {"val": t}
            return n

        dep_nodes = [_make_val(d) for d in deps]
        addl_nodes = [_make_val(d) for d in additional_deps]

        sg = fx.Graph()
        sg_phs = [sg.placeholder(f"d{i}") for i in range(len(deps))]
        if subgraph_op is not None:
            op_out = sg.call_function(subgraph_op, (sg_phs[0],))
            sg.output(tuple([op_out] + sg_phs))
        else:
            sg.output(tuple([None] + sg_phs))
        sg_name = "_test_cd_sg"
        setattr(mod, sg_name, fx.GraphModule(torch.nn.Module(), sg))
        g.owning_module = mod  # type: ignore[assignment]

        sg_node = g.get_attr(sg_name)
        sg_node.meta = {}

        n_outputs = 1 + len(deps)
        cd = g.call_function(
            cd_hop,
            args=(tuple(addl_nodes), sg_node, *dep_nodes),
        )
        cd.meta = {"val": tuple(t for _ in range(n_outputs))}

        for i in range(n_outputs):
            gi = g.call_function(operator.getitem, (cd, i))
            gi.meta = {"val": t}

        if fwd_uses is None:
            fwd_uses = [i for i, d in enumerate(deps) if d == "fwd"]
        fwd_getitems = []
        for gi_node in list(g.nodes):
            if (
                gi_node.op == "call_function"
                and gi_node.target is operator.getitem
                and gi_node.args[0] is cd
            ):
                idx = gi_node.args[1]
                if idx == 0 and subgraph_op is not None:
                    fwd_getitems.append(gi_node)
                elif idx - 1 in fwd_uses:
                    fwd_getitems.append(gi_node)

        if len(fwd_getitems) == 0:
            fwd_out = g.call_function(torch.ops.aten.sin.default, (fwd_in,))
        elif len(fwd_getitems) == 1:
            fwd_out = g.call_function(torch.ops.aten.relu.default, (fwd_getitems[0],))
        else:
            fwd_out = fwd_getitems[0]
            for gi in fwd_getitems[1:]:
                fwd_out = g.call_function(torch.ops.aten.add.Tensor, (fwd_out, gi))
        fwd_out.meta = {"val": t}
        g.output((fwd_out,))

        return (
            g,
            [fwd_in],
            [fwd_out],
            [DummyAOTOutput(0)],
            mod,
        )

    def _extract_and_check(self, graph, inputs, outputs, descs):
        from torch._inductor.fx_passes.control_dependencies import (
            control_deps as cd_hop,
        )

        new_graph = _extract_graph_with_inputs_outputs(
            graph, inputs, outputs, descs, ignore_must_be_in_fw_bw=True
        )
        new_graph.lint()
        cd_nodes = [
            n for n in new_graph.nodes if n.op == "call_function" and n.target is cd_hop
        ]
        gi_nodes = [
            n
            for n in new_graph.nodes
            if n.op == "call_function" and n.target is operator.getitem
        ]
        return new_graph, cd_nodes, gi_nodes

    def test_extract_graph_keeps_inputs_that_must_be_in_backward(self):
        from torch._functorch._aot_autograd.descriptors import DummyAOTOutput

        g = torch.fx.Graph()
        x = g.placeholder("x")
        given = g.call_function(torch.ops.aten.sin.default, (x,))
        given.meta["partitioner_tag"] = "must_be_in_backward"
        out = g.call_function(torch.ops.aten.cos.default, (given,))
        g.output((out,))

        def extract(inputs):
            return _extract_graph_with_inputs_outputs(
                g, inputs, [out], [DummyAOTOutput(0)], "forward"
            )

        self.assertEqual(
            [n.name for n in extract([x, given]).find_nodes(op="placeholder")],
            [x.name, given.name],
        )
        with self.assertRaisesRegex(AssertionError, "invalid"):
            extract([x])

    def test_extract_graph_control_deps_mixed_validity(self):
        g, ins, outs, descs, _ = self._build_control_deps_graph(deps=["fwd", "bw"])
        _, cd_nodes, gi_nodes = self._extract_and_check(g, ins, outs, descs)
        self.assertEqual(len(cd_nodes), 1)
        self.assertEqual(len(cd_nodes[0].args) - 2, 1)
        self.assertEqual(len(gi_nodes), 1)
        self.assertEqual(gi_nodes[0].args[1], 1)

    def test_extract_graph_control_deps_all_invalid(self):
        g, ins, outs, descs, _ = self._build_control_deps_graph(deps=["bw"])
        _, cd_nodes, _ = self._extract_and_check(g, ins, outs, descs)
        self.assertEqual(len(cd_nodes), 0)

    def test_extract_graph_control_deps_getitem_index_remap(self):
        g, ins, outs, descs, _ = self._build_control_deps_graph(deps=["bw", "fwd"])
        _, cd_nodes, gi_nodes = self._extract_and_check(g, ins, outs, descs)
        self.assertEqual(len(cd_nodes), 1)
        self.assertEqual(len(gi_nodes), 1)
        self.assertEqual(gi_nodes[0].args[1], 1)

    def test_extract_graph_control_deps_additional_deps_filtered(self):
        g, ins, outs, descs, _ = self._build_control_deps_graph(
            deps=["fwd", "bw"], additional_deps=["fwd"]
        )
        _, cd_nodes, _ = self._extract_and_check(g, ins, outs, descs)
        self.assertEqual(len(cd_nodes), 1)
        self.assertEqual(len(cd_nodes[0].args[0]), 1)
        self.assertEqual(len(cd_nodes[0].args) - 2, 1)

    def test_extract_graph_control_deps_preserves_subgraph_operation(self):
        g, ins, outs, descs, mod = self._build_control_deps_graph(
            deps=["fwd", "bw"], subgraph_op=torch.ops.aten.abs.default
        )
        _, cd_nodes, gi_nodes = self._extract_and_check(g, ins, outs, descs)
        self.assertEqual(len(cd_nodes), 1)
        sg_mod = getattr(mod, cd_nodes[0].args[1].target)
        sg_ops = [n for n in sg_mod.graph.nodes if n.op == "call_function"]
        self.assertEqual(len(sg_ops), 1)
        self.assertEqual(sg_ops[0].target, torch.ops.aten.abs.default)
        gi_indices = sorted(n.args[1] for n in gi_nodes)
        self.assertIn(0, gi_indices)
        self.assertIn(1, gi_indices)
        self.assertNotIn(2, gi_indices)

    def _build_backward_extract_graph(self, dep_labels, cd_tag, subgraph_op):
        """Build a graph for testing backward extraction of control_deps.

        Args:
            dep_labels: list of ("bw_input" | "not_input") per dep.
                "bw_input" deps become backward extraction inputs.
                "not_input" deps are placeholders NOT in the input list.
            cd_tag: partitioner_tag for the control_deps node.
            subgraph_op: op for the sync subgraph (makes _control_deps_has_sync_op True).
        Returns: (graph, bw_inputs, bw_output_node, descs, mod)
        """
        import torch.fx as fx
        from torch._functorch._aot_autograd.descriptors import DummyAOTOutput
        from torch._inductor.fx_passes.control_dependencies import (
            control_deps as cd_hop,
        )

        g = fx.Graph()
        mod = torch.nn.Module()
        t = torch.randn(4)

        dep_nodes = []
        bw_inputs = []
        for i, label in enumerate(dep_labels):
            ph = g.placeholder(f"dep_{i}")
            ph.meta = {"val": t}
            dep_nodes.append(ph)
            if label == "bw_input":
                bw_inputs.append(ph)

        sg = fx.Graph()
        sg_phs = [sg.placeholder(f"d{i}") for i in range(len(dep_labels))]
        op_out = sg.call_function(subgraph_op, (sg_phs[0],))
        sg.output(tuple([op_out] + sg_phs))
        sg_name = "_test_cd_sg"
        setattr(mod, sg_name, fx.GraphModule(torch.nn.Module(), sg))
        g.owning_module = mod  # type: ignore[assignment]

        sg_node = g.get_attr(sg_name)
        sg_node.meta = {}

        n_outputs = 1 + len(dep_labels)
        cd = g.call_function(cd_hop, args=((), sg_node, *dep_nodes))
        cd.meta = {
            "val": tuple(t for _ in range(n_outputs)),
            "partitioner_tag": cd_tag,
        }

        getitems = []
        for i in range(n_outputs):
            gi = g.call_function(operator.getitem, (cd, i))
            gi.meta = {"val": t}
            getitems.append(gi)

        # Build an output that uses only bw_input getitems (indices 1-based).
        bw_input_set = {id(n) for n in bw_inputs}
        used = [
            getitems[i + 1]
            for i, dep in enumerate(dep_nodes)
            if id(dep) in bw_input_set
        ]
        if not used:
            out = g.call_function(torch.ops.aten.sin.default, (bw_inputs[0],))
        elif len(used) == 1:
            out = g.call_function(torch.ops.aten.relu.default, (used[0],))
        else:
            out = used[0]
            for u in used[1:]:
                out = g.call_function(torch.ops.aten.add.Tensor, (out, u))
        out.meta = {"val": t}
        g.output((out,))

        return g, bw_inputs, [out], [DummyAOTOutput(0)], mod

    def test_backward_extract_eliminates_fwd_sync_fully_valid(self):
        """All deps are backward inputs -- forward sync control_deps
        should be eliminated entirely, getitems resolve to deps."""
        from torch._functorch._aot_autograd.streams import _SYNC_OPS
        from torch._inductor.fx_passes.control_dependencies import (
            control_deps as cd_hop,
        )

        g, ins, outs, descs, _ = self._build_backward_extract_graph(
            dep_labels=["bw_input", "bw_input"],
            cd_tag="is_forward",
            subgraph_op=_SYNC_OPS[0],
        )
        new_graph = _extract_graph_with_inputs_outputs(
            g, ins, outs, descs, subgraph="backward"
        )
        new_graph.lint()
        cd_nodes = [
            n for n in new_graph.nodes if n.op == "call_function" and n.target is cd_hop
        ]
        self.assertEqual(len(cd_nodes), 0)
        phs = [n for n in new_graph.nodes if n.op == "placeholder"]
        self.assertEqual(len(phs), 2)
        out_node = next(n for n in new_graph.nodes if n.op == "output")
        self.assertIsNotNone(out_node)

    def test_backward_extract_eliminates_fwd_sync_mixed_validity(self):
        """Some deps are backward inputs, some are not -- forward sync
        control_deps eliminated, valid getitems resolve to deps."""
        from torch._functorch._aot_autograd.streams import _SYNC_OPS
        from torch._inductor.fx_passes.control_dependencies import (
            control_deps as cd_hop,
        )

        g, ins, outs, descs, _ = self._build_backward_extract_graph(
            dep_labels=["bw_input", "not_input"],
            cd_tag="is_forward",
            subgraph_op=_SYNC_OPS[0],
        )
        new_graph = _extract_graph_with_inputs_outputs(
            g, ins, outs, descs, subgraph="backward"
        )
        new_graph.lint()
        cd_nodes = [
            n for n in new_graph.nodes if n.op == "call_function" and n.target is cd_hop
        ]
        self.assertEqual(len(cd_nodes), 0)
        phs = [n for n in new_graph.nodes if n.op == "placeholder"]
        self.assertEqual(len(phs), 1)

    def test_backward_extract_preserves_bwd_sync_control_deps(self):
        """Backward-tagged sync control_deps must stay in the backward graph."""
        from torch._functorch._aot_autograd.streams import _SYNC_OPS
        from torch._inductor.fx_passes.control_dependencies import (
            control_deps as cd_hop,
        )

        g, ins, outs, descs, _ = self._build_backward_extract_graph(
            dep_labels=["bw_input"],
            cd_tag="must_be_in_backward",
            subgraph_op=_SYNC_OPS[0],
        )
        new_graph = _extract_graph_with_inputs_outputs(
            g, ins, outs, descs, subgraph="backward"
        )
        new_graph.lint()
        cd_nodes = [
            n for n in new_graph.nodes if n.op == "call_function" and n.target is cd_hop
        ]
        self.assertEqual(len(cd_nodes), 1)
        sg_node = cd_nodes[0].args[1]
        sg_mod = getattr(
            g.owning_module,
            sg_node.target,  # type: ignore[union-attr]
        )
        sg_ops = [n for n in sg_mod.graph.nodes if n.op == "call_function"]
        self.assertEqual(len(sg_ops), 1)


class TestPartitioningDevice(AOTTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    @unittest.skipIf(not USE_TORCHVISION, "test requires torchvision")
    def test_autocast(self, device):
        mod = torchvision.models.resnet18().to(device)
        mod.train()

        x = torch.randn(16, 3, 32, 32, device=device)
        aot_mod = memory_efficient_fusion(mod)

        # Ensure that AOT Autograd works with AMP
        device_type = torch.device(device).type
        with torch.amp.autocast(device_type, enabled=True):
            res = aot_mod(x)
        res.sum().backward()

    @onlyAccelerator
    def test_control_deps_mixed_fwd_bw_deps_e2e(self, device):
        """Forward compilation and backward must not crash when
        wait_stream's control_deps collects forward deps."""
        device_type = torch.device(device).type

        def fn(x, w):
            s1 = torch.get_device_module(device_type).Stream()
            s1.wait_stream(torch.get_device_module(device_type).current_stream())
            with torch.get_device_module(device_type).stream(s1):
                h = x @ w
            ev = torch.get_device_module(device_type).Event()
            ev.record(s1)
            ev.wait()
            return h

        w = torch.randn(64, 64, device=device, requires_grad=True)
        x = torch.randn(4, 64, device=device, requires_grad=True)
        compiled = torch.compile(fn, backend="aot_eager")
        out = compiled(x, w)
        out.sum().backward()

    @onlyAccelerator
    @torch._functorch.config.patch(saved_tensors_hooks_filtering_mode="all")
    def test_saved_tensors_hooks_stay_at_boundary_with_streams(self, device):
        """The stream passes run before the hooks are inlined, so in a graph that
        uses streams the hooks stay at the graph boundary."""
        device_mod = torch.get_device_module(torch.device(device).type)

        def fn(x):
            a = x.sin()
            s1 = device_mod.Stream()
            s1.wait_stream(device_mod.current_stream())
            with device_mod.stream(s1):
                d = a.cos() * a
            device_mod.current_stream().wait_stream(s1)
            return d.sum()

        def pack(x):
            return x * 2

        def unpack(packed):
            return packed / 2

        graphs = {"fw": [], "bw": []}

        def capture(key):
            def compile_fn(gm, example_inputs):
                graphs[key].append(gm.graph)
                return gm

            return make_boxed_compiler(compile_fn)

        def backend(gm, example_inputs):
            return aot_module_simplified(
                gm,
                example_inputs,
                fw_compiler=capture("fw"),
                bw_compiler=capture("bw"),
                partition_fn=default_partition,
            )

        ref_x = torch.randn(4, 8, device=device, requires_grad=True)
        fn(ref_x).backward()
        torch._dynamo.reset()
        x = ref_x.detach().clone().requires_grad_()
        pack_gm, unpack_gm = saved_tensors_hooks_to_gm(
            pack, unpack, "pack_hash", "unpack_hash"
        )
        with torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm):
            out = torch.compile(fn, backend=backend, fullgraph=True)(x)
            out.backward()
        self.assertEqual(out, fn(ref_x))
        self.assertEqual(x.grad, ref_x.grad)

        (fw_g,) = graphs["fw"]
        (bw_g,) = graphs["bw"]
        packs = [
            n
            for n in fw_g.nodes
            if n.target is torch.ops.aten.mul.Tensor and n.args[1] == 2
        ]
        unpacks = [
            n
            for n in bw_g.nodes
            if n.target is torch.ops.aten.div.Tensor and n.args[1] == 2
        ]
        self.assertGreater(len(packs), 0)
        self.assertEqual(len(packs), len(unpacks))
        # Packs sit right before the output node, unpacks right after the
        # placeholders.
        self.assertEqual(set(list(fw_g.nodes)[-1 - len(packs) : -1]), set(packs))
        first_bw = [n for n in bw_g.nodes if n.op != "placeholder"]
        self.assertEqual(set(first_bw[: len(unpacks)]), set(unpacks))

    @onlyAccelerator
    def test_min_cut_partitions_device_valued_node(self, device):
        """A device-valued node must be placeable, not just sizeable.

        Sizing it as zero (test_size_of_device_valued_node) only gets past the first
        gate. solve_min_cut still has to put the node somewhere, and it has no tensor
        to weigh: get_node_weight gives a non-tensor output infinite weight, and the
        op is not in the recomputable allowlist, so it can be neither saved across the
        boundary nor recomputed in the backward.

        Reaching that needs two things at once, which is why a device-valued node on
        its own does not show it:
          - a current_device() node, from any device= operand, and
          - a cheap cast of a parameter, which min-cut elects to recompute in the
            backward rather than save, dragging the device node across with it.
        Drop either -- make the parameter already bf16, or the cast dtype-only -- and
        min-cut keeps the device node in the forward and never has to classify it.

        Mixed-precision casting of a parameter is the ordinary way a real model hits
        this. Note the default partitioner config is the one that fails;
        aggressive_recomputation=True happens to route around it.
        """
        from functorch.compile import min_cut_rematerialization_partition
        from torch._dynamo.backends.common import aot_autograd

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(64, 64, device=device))

            def forward(self, x):
                w = self.w.to(device=device, dtype=torch.bfloat16)
                return (x @ w).relu().sum()

        backend = aot_autograd(
            fw_compiler=lambda gm, _: gm.forward,
            bw_compiler=lambda gm, _: gm.forward,
            partition_fn=min_cut_rematerialization_partition,
        )
        torch._dynamo.reset()
        model = M().to(device)
        x = torch.randn(64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.compiler.config.patch(compile_on_one_rank=True):
            torch.compile(model, backend=backend, fullgraph=True)(x).backward()
        self.assertIsNotNone(x.grad)

    @onlyAccelerator
    def test_min_cut_partitions_must_save_device_valued_node(self, device):
        """A device-valued node tagged MUST_SAVE by selective AC must still be placeable.

        compile_on_one_rank emits one current_device() node per graph, at the first
        device= operand. When that operand is inside a checkpointed region whose
        policy says MUST_SAVE, the node inherits the tag, and the same node later
        feeds the parameter cast that min-cut recomputes in the backward (see
        test_min_cut_partitions_device_valued_node). A MUST_SAVE node is banned from
        recompute, and a device cannot be saved, so no finite cut existed.
        """
        from functorch.compile import min_cut_rematerialization_partition
        from torch._dynamo.backends.common import aot_autograd
        from torch.utils.checkpoint import (
            checkpoint,
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        def must_save(ctx, op, *args, **kwargs):
            return CheckpointPolicy.MUST_SAVE

        context_fn = partial(create_selective_checkpoint_contexts, must_save)
        w = torch.randn(64, 64, device=device, requires_grad=True)

        def inner(x):
            return x.sin() + torch.zeros(x.shape, device=device, dtype=x.dtype)

        def f(x):
            y = checkpoint(inner, x, use_reentrant=False, context_fn=context_fn)
            return (y @ w.to(device=device, dtype=torch.bfloat16)).relu().sum()

        backend = aot_autograd(
            fw_compiler=lambda gm, _: gm.forward,
            bw_compiler=lambda gm, _: gm.forward,
            partition_fn=min_cut_rematerialization_partition,
        )
        torch._dynamo.reset()
        x = torch.randn(64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.compiler.config.patch(compile_on_one_rank=True):
            torch.compile(f, backend=backend, fullgraph=True)(x).backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(w.grad)

    # --- FunctionalizedRngRuntimeWrapper codegen tests ---

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_functionalized_rng_codegen_emitted(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):
            with capture_codegen_source("functionalized_rng_wrapper") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.rand_like(x) + x

                x = torch.randn(4, device=device)
                f(x)

        self.assertEqual(
            len(captured),
            1,
            "Expected functionalized_rng_wrapper codegen artifact",
        )
        source = captured[0]
        self.assertIn("_get_rng_state_", source)
        self.assertIn("_set_offset_", source)

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_functionalized_rng_codegen_correctness(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):

            @torch.compile(backend="aot_eager")
            def f(x):
                return torch.rand_like(x)

            x = torch.randn(8, device=device)
            out = f(x)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.device, x.device)
        self.assertTrue((out >= 0).all() and (out <= 1).all())

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_functionalized_rng_codegen_multi_output(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):

            @torch.compile(backend="aot_eager")
            def f(x):
                noise = torch.rand_like(x)
                return x + noise, x * 2

            x = torch.randn(4, device=device)
            out1, out2 = f(x)

        self.assertEqual(out2, x * 2)
        self.assertEqual(out1.shape, x.shape)

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_functionalized_rng_codegen_advances_state(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):

            @torch.compile(backend="aot_eager")
            def f(x):
                return torch.rand_like(x)

            x = torch.randn(100, device=device)
            out1 = f(x)
            out2 = f(x)

        self.assertFalse(
            torch.allclose(out1, out2),
            "Successive calls should produce different random outputs",
        )

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_functionalized_rng_codegen_source_structure(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):
            with capture_codegen_source("functionalized_rng_wrapper") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.rand_like(x)

                f(torch.randn(4, device=device))

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _functionalized_rng_wrapper", source)
        self.assertIn("extend", source)
        self.assertIn("outs[", source)

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_functionalized_rng_codegen_training(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):

            @torch.compile(backend="aot_eager")
            def f(x):
                return torch.rand_like(x) * x

            x = torch.randn(4, device=device, requires_grad=True)
            out = f(x)
            out.sum().backward()

            self.assertEqual(out.shape, x.shape)
            self.assertIsNotNone(x.grad)
            self.assertEqual(x.grad.shape, x.shape)

    # --- Backward prologue codegen tests ---

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_backward_prologue_rng_codegen(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):
            with capture_codegen_source("backward_prologue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.rand_like(x) + x

                x = torch.randn(4, device=device, requires_grad=True)
                out = f(x)
                out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_get_rng_state_", source)

    # --- CompiledFunction.forward codegen tests ---

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/5255")
    def test_compiled_forward_rng_codegen(self, device):
        # _rng_add_ is emitted when num_graphsafe_rng_states > 0, which
        # requires recomputable RNG ops (e.g. from activation checkpointing).
        from torch.utils.checkpoint import checkpoint

        with capture_codegen_source("compiled_function_forward") as captured:

            def gn(x):
                return torch.rand_like(x) * x

            @torch.compile(backend="aot_eager")
            def f(x):
                return checkpoint(gn, x, use_reentrant=False)

            x = torch.randn(4, device=device, requires_grad=True)
            out = f(x)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_rng_add_(ctx, args)", source)

    # --- CompiledFunction.backward codegen tests ---

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/5255")
    def test_compiled_backward_rng_codegen(self, device):
        # _rng_add_ is emitted when num_graphsafe_rng_states > 0, which
        # requires recomputable RNG ops (e.g. from activation checkpointing),
        # not functionalize_rng_ops (a separate mechanism using seed/offset).
        from torch.utils.checkpoint import checkpoint

        with capture_codegen_source("compiled_function_backward") as captured:

            def gn(x):
                return torch.rand_like(x) * x

            @torch.compile(backend="aot_eager")
            def f(x):
                return checkpoint(gn, x, use_reentrant=False)

            x = torch.randn(4, device=device, requires_grad=True)
            out = f(x)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_rng_add_(_ctx_", source)

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_compiled_backward_rng_correctness(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):

            @torch.compile(backend="aot_eager")
            def f(x):
                return torch.rand_like(x) + x

            x = torch.randn(4, device=device, requires_grad=True)
            out = f(x)
            out.sum().backward()
            self.assertEqual(x.grad, torch.ones_like(x))

    # --- Backward epilogue codegen tests ---

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_backward_epilogue_rng_codegen(self, device):
        with torch._functorch.config.patch(functionalize_rng_ops=True):
            with capture_codegen_source("backward_epilogue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.rand_like(x) + x

                x = torch.randn(4, device=device, requires_grad=True)
                out = f(x)
                out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_set_offset_", source)

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_backward_epilogue_rng_correctness(self, device):
        def f(x):
            return torch.rand_like(x) + x * 2

        x_ref = torch.randn(4, device=device, requires_grad=True)
        torch.manual_seed(42)
        out_ref = f(x_ref)
        out_ref.sum().backward()

        x = x_ref.clone().detach().requires_grad_(True)
        with torch._functorch.config.patch(functionalize_rng_ops=True):

            @torch.compile(backend="aot_eager")
            def f_compiled(x):
                return torch.rand_like(x) + x * 2

            torch.manual_seed(42)
            out = f_compiled(x)
            out.sum().backward()

        self.assertEqual(x.grad, x_ref.grad)

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_backward_epilogue_tokens_and_rng_codegen(self, device):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_epi_tok_rng_bwd")
        fwd_op = _make_effectful_op("bw_epi_tok_rng_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epi_tok_rng_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with torch._functorch.config.patch(functionalize_rng_ops=True):
                with capture_codegen_source("backward_epilogue") as captured:

                    @torch.compile(backend="aot_eager")
                    def f(x):
                        return torch.ops.test.bw_epi_tok_rng_fwd(
                            x
                        ) * 2 + torch.rand_like(x)

                    x = torch.randn(4, device=device, requires_grad=True)
                    f(x).sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[:-", source)
            self.assertIn("_set_offset_", source)
            token_pos = source.index("[:-")
            rng_pos = source.index("_set_offset_")
            self.assertLess(token_pos, rng_pos)
        finally:
            h1.destroy()
            h2.destroy()

    @onlyAccelerator
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/1970")
    def test_backward_epilogue_tokens_and_rng_correctness(self, device):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_epi_tokrng_c_bwd")
        fwd_op = _make_effectful_op("bw_epi_tokrng_c_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epi_tokrng_c_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with torch._functorch.config.patch(functionalize_rng_ops=True):

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.ops.test.bw_epi_tokrng_c_fwd(x) * 2 + torch.rand_like(
                        x
                    )

                x = torch.randn(4, device=device, requires_grad=True)
                f(x).sum().backward()

            self.assertEqual(x.grad, torch.full((4,), 2.0, device=device))
        finally:
            h1.destroy()
            h2.destroy()


class TestAOTDispatch(AOTTestCase):
    # Tests to add cases for (non-exhaustive list, mostly for my notes):
    # - subclass / mode introduced in the middle of the compiled fn
    # - various input mutation / intermediate base tests
    # - input mutation that changes a tensor into a subclass
    # - metadata mutation? (TBD)
    # - guard tests (fw guards *and* bw guards)
    # - subclass test involving _indices_of_inps_to_detach
    hw_classification = HardwareClassification.GENERIC

    def test_aminmax_out_dtype_mismatch_errors(self):
        def f(inp, out_min, out_max):
            return torch.aminmax(inp, dim=-1, out=(out_min, out_max))

        inp = torch.rand(10, 10)
        out_min = torch.empty(10, dtype=torch.float64)
        out_max = torch.empty(10, dtype=torch.float64)

        with self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            f(inp, out_min, out_max)

        compiled_f = torch.compile(f, backend="aot_eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.TorchRuntimeError,
            "Expected out tensor to have dtype",
        ):
            compiled_f(inp, out_min, out_max)

    def test_aot_dispatch_simple(self):
        # a is a subclass, b is not
        def f(a, b):
            aa = torch.mul(a, 6)
            bb = torch.div(b, 2)
            return aa + bb

        a1_ref = torch.ones(3, 3, requires_grad=True)
        a2_ref = torch.ones(3, 3, requires_grad=True)
        a_ref = TwoTensor(a1_ref, a2_ref)
        b_ref = torch.ones(3, 3, requires_grad=True)

        a1_test = a1_ref.detach().clone().requires_grad_(True)
        a2_test = a2_ref.detach().clone().requires_grad_(True)
        a_test = TwoTensor(a1_test, a2_test)
        b_test = b_ref.detach().clone().requires_grad_(True)

        fw_graph_cell = [None]
        bw_graph_cell = [None]

        compiled_f = aot_function(
            f,
            fw_compiler=partial(extract_graph, graph_cell=fw_graph_cell),
            bw_compiler=partial(extract_graph, graph_cell=bw_graph_cell),
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref = f(a_ref, b_ref)
        out_test = compiled_f(a_test, b_test)

        # Output is a TwoTensor (check both inner tensors)
        self.assertEqual(out_ref.a, out_test.a)
        self.assertEqual(out_ref.b, out_test.b)

        out_ref.sum().backward()
        out_test.sum().backward()
        # Both grad_inputs are TwoTensor
        self.assertEqual(a_ref.grad.a, a_test.grad.a)
        self.assertEqual(a_ref.grad.b, a_test.grad.b)
        self.assertEqual(b_ref.grad.a, b_test.grad.a)
        self.assertEqual(b_ref.grad.b, b_test.grad.b)

        # Important pieces of the graph:
        # - mul() and div() show up twice, because we called them on a TwoTensor
        # - add() shows up once, because we called it on a plain Tensor
        # - The user forward() fn returns 1 output (the result of add),
        #   while the graph itself returns two outputs (add, add_1)
        # - add, add_1 correspond to the two inner dense tensors that will be wrapped
        # - into a single TwoTensor output.
        self.assertExpectedInline(
            fw_graph_cell[0].code.strip(),
            """\
def forward(self, primals_1, primals_2, primals_3):
    mul = torch.ops.aten.mul.Tensor(primals_1, 6);  primals_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(primals_2, 6);  primals_2 = None
    div = torch.ops.aten.div.Tensor(primals_3, 2);  primals_3 = None
    add = torch.ops.aten.add.Tensor(mul, div);  mul = None
    add_1 = torch.ops.aten.add.Tensor(mul_1, div);  mul_1 = div = None
    return (add, add_1)""",
        )

        # Important pieces of the graph:
        # - 4 total dense outputs.
        #   This corresponds to the fact that each user fwd input (a, b)
        #   will get a gradient that is a TwoTensor subclass,
        #   so (mul_2, mul_3) will be wrapped into a.grad
        #   and (div_1, div_2) will be wrapped into b.grad
        # - 4 total dense outputs,
        self.assertExpectedInline(
            bw_graph_cell[0].code.strip(),
            """\
def forward(self, tangents_1, tangents_2):
    div_1 = torch.ops.aten.div.Tensor(tangents_1, 2)
    div_2 = torch.ops.aten.div.Tensor(tangents_2, 2)
    mul_2 = torch.ops.aten.mul.Tensor(tangents_1, 6);  tangents_1 = None
    mul_3 = torch.ops.aten.mul.Tensor(tangents_2, 6);  tangents_2 = None
    return (mul_2, mul_3, div_1, div_2)""",
        )

    def test_aot_dispatch_inference(self):
        # a is a subclass, b is not
        def f(a, b):
            aa = torch.mul(a, 6)
            bb = torch.div(b, 2)
            return aa + bb

        a1_ref = torch.ones(3, 3)
        a2_ref = torch.ones(3, 3)
        a_ref = TwoTensor(a1_ref, a2_ref)
        b_ref = torch.ones(3, 3)

        a1_test = a1_ref.clone()
        a2_test = a2_ref.clone()
        a_test = TwoTensor(a1_test, a2_test)
        b_test = b_ref.clone()

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref = f(a_ref, b_ref)
        out_test = compiled_f(a_test, b_test)

        # Output is a TwoTensor (check both inner tensors)
        self.assertEqual(out_ref.a, out_test.a)
        self.assertEqual(out_ref.b, out_test.b)

    def test_aot_dispatch_incorrect_backward(self):
        # a is a subclass, b is not
        def f(a, b):
            aa = torch.mul(a, 2)
            bb = torch.add(b, 3)
            out_subclass = torch.div(aa, bb)
            out_reg = torch.add(b, b)
            # When creating the joint, we assume that the second grad_out
            # is not a subclass.
            # In the below test case though, we end up being wrong.
            # This would require re-tracing and recompiling the backward.
            return out_subclass, out_reg

        a1_ref = torch.ones(3, 3, requires_grad=True)
        a2_ref = torch.ones(3, 3, requires_grad=True)
        a_ref = TwoTensor(a1_ref, a2_ref)
        b_ref = torch.ones(3, 3, requires_grad=True)

        a1_test = a1_ref.detach().clone().requires_grad_(True)
        a2_test = a2_ref.detach().clone().requires_grad_(True)
        a_test = TwoTensor(a1_test, a2_test)
        b_test = b_ref.detach().clone().requires_grad_(True)

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref = f(a_ref, b_ref)
        out_test = compiled_f(a_test, b_test)
        # First out is a TwoTensor, second is an ordinary tensor
        self.assertEqual(out_ref[0].a, out_test[0].a)
        self.assertEqual(out_ref[0].b, out_test[0].b)
        self.assertEqual(out_ref[1], out_test[1])

        # We compiled our graph assuming type(grad_out[1]) is torch.Tensor,
        # but we were wrong: in the below tests, it is a subclass.
        # This will eventually require a repartition + recompile
        with self.assertRaisesRegex(
            RuntimeError,
            """
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.
""",
        ):
            (out_test[0] + out_test[1]).sum().backward()

    def test_aot_dispatch_output_alias(self):
        # a is a tensor, b is a TwoTensor
        def f(a, b):
            return b.view(b.shape), a * b

        b1_ref = torch.ones(3, 3, requires_grad=True)
        b2_ref = torch.ones(3, 3, requires_grad=True)
        b_ref = TwoTensor(b1_ref, b2_ref)
        a_ref = torch.ones(3, 3, requires_grad=True)

        b1_test = b1_ref.detach().clone().requires_grad_(True)
        b2_test = b2_ref.detach().clone().requires_grad_(True)
        b_test = TwoTensor(b1_test, b2_test)
        a_test = a_ref.detach().clone().requires_grad_(True)

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref1, out_ref2 = f(a_ref, b_ref)
        out_test1, out_test2 = compiled_f(a_test, b_test)
        self.assertEqual(out_ref1, out_test1)
        self.assertEqual(out_ref2.a, out_test2.a)
        self.assertEqual(out_ref2.b, out_test2.b)

        (out_ref1 + out_ref2).sum().backward()
        (out_test1 + out_test2).sum().backward()
        # Both grad_inputs are TwoTensor
        self.assertEqual(a_ref.grad.a, a_test.grad.a)
        self.assertEqual(a_ref.grad.b, a_test.grad.b)
        self.assertEqual(b_ref.grad.a, b_test.grad.a)
        self.assertEqual(b_ref.grad.b, b_test.grad.b)

    @torch._functorch.config.patch(
        {
            "disable_guess_zero_tangent_for_mutated_input_subclass": True,
        }
    )
    def test_aot_dispatch_input_mutation(self):
        def f(a, b):
            a.mul_(2)
            b.mul_(3)
            return a + b

        b1_ref = torch.ones(3, 3, requires_grad=True)
        b2_ref = torch.ones(3, 3, requires_grad=True)
        b_ref_base = TwoTensor(b1_ref, b2_ref)
        a_ref_base = torch.ones(3, 3, requires_grad=True)
        b_ref = b_ref_base + 1
        a_ref = a_ref_base + 1

        b1_test = b1_ref.detach().clone().requires_grad_(True)
        b2_test = b2_ref.detach().clone().requires_grad_(True)
        b_test_base = TwoTensor(b1_test, b2_test)
        a_test_base = a_ref_base.detach().clone().requires_grad_(True)
        b_test = b_test_base + 1
        a_test = a_test_base + 1

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref = f(a_ref, b_ref)
        out_test = compiled_f(a_test, b_test)
        self.assertEqual(out_ref.a, out_test.a)
        self.assertEqual(out_ref.b, out_test.b)

        # confirm input mutations worked
        self.assertEqual(a_test, a_ref)
        self.assertEqual(b_test.a, b_ref.a)
        self.assertEqual(b_test.b, b_ref.b)
        self.assertTensorMetadataEqual(a_test, a_ref)
        self.assertTensorMetadataEqual(b_test, b_ref)
        self.assertTensorMetadataEqual(out_test, out_ref)

        # NOTE: we need to use b in our gradient compute. Otherwise we will need to recompile the backward.
        (b_ref * out_ref).sum().backward()
        (b_test * out_test).sum().backward()
        # Both grad_inputs are TwoTensor
        self.assertEqual(a_ref_base.grad.a, a_test_base.grad.a)
        self.assertEqual(a_ref_base.grad.b, a_test_base.grad.b)
        self.assertEqual(b_ref_base.grad.a, b_test_base.grad.a)
        self.assertEqual(b_ref_base.grad.b, b_test_base.grad.b)

    def test_aot_dispatch_input_metadata_mutation(self):
        def f(a, b):
            a.t_()
            b.unsqueeze_(0)
            return a + b

        b1_ref = torch.arange(9, requires_grad=True, dtype=torch.float32).reshape(3, 3)
        b2_ref = torch.arange(9, requires_grad=True, dtype=torch.float32).reshape(3, 3)
        b_ref_base = TwoTensor(b1_ref, b2_ref)
        a_ref_base = (
            torch.arange(9, dtype=torch.float32)
            .reshape(3, 3)
            .detach()
            .requires_grad_(True)
        )
        b_ref = b_ref_base + 1
        a_ref = a_ref_base + 1

        b1_test = b1_ref.detach().clone().requires_grad_(True)
        b2_test = b2_ref.detach().clone().requires_grad_(True)
        b_test_base = TwoTensor(b1_test, b2_test)
        a_test_base = a_ref_base.detach().clone().requires_grad_(True)
        b_test = b_test_base + 1
        a_test = a_test_base + 1

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref = f(a_ref, b_ref)
        out_test = compiled_f(a_test, b_test)
        self.assertEqual(out_ref.a, out_test.a)
        self.assertEqual(out_ref.b, out_test.b)

        # confirm input mutations worked
        self.assertEqual(a_test, a_ref)
        self.assertEqual(b_test.a, b_ref.a)
        self.assertEqual(b_test.b, b_ref.b)
        self.assertTensorMetadataEqual(a_test, a_ref)
        self.assertTensorMetadataEqual(b_test, b_ref)
        self.assertTensorMetadataEqual(out_test, out_ref)

        # NOTE: we need to use b in our gradient compute. Otherwise we will need to recompile the backward.
        (b_ref * out_ref).sum().backward()
        (b_test * out_test).sum().backward()
        # Both grad_inputs are TwoTensor
        self.assertEqual(a_ref_base.grad.a, a_test_base.grad.a)
        self.assertEqual(a_ref_base.grad.b, a_test_base.grad.b)
        self.assertEqual(b_ref_base.grad.a, b_test_base.grad.a)
        self.assertEqual(b_ref_base.grad.b, b_test_base.grad.b)

    # NB: Mixed data and metadata mutations still need tangent metadata support.
    @unittest.expectedFailure
    def test_aot_dispatch_input_data_and_metadata_mutation(self):
        def f(a, b):
            a.t_()
            b.unsqueeze_(0)
            a.mul_(2)
            b.mul_(3)
            return a + b

        b1_ref = torch.arange(9, requires_grad=True, dtype=torch.float32).reshape(3, 3)
        b2_ref = torch.arange(9, requires_grad=True, dtype=torch.float32).reshape(3, 3)
        b_ref_base = TwoTensor(b1_ref, b2_ref)
        a_ref_base = (
            torch.arange(9, dtype=torch.float32)
            .reshape(3, 3)
            .detach()
            .requires_grad_(True)
        )
        b_ref = b_ref_base + 1
        a_ref = a_ref_base + 1

        b1_test = b1_ref.detach().clone().requires_grad_(True)
        b2_test = b2_ref.detach().clone().requires_grad_(True)
        b_test_base = TwoTensor(b1_test, b2_test)
        a_test_base = a_ref_base.detach().clone().requires_grad_(True)
        b_test = b_test_base + 1
        a_test = a_test_base + 1

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref = f(a_ref, b_ref)
        out_test = compiled_f(a_test, b_test)
        self.assertEqual(out_ref.a, out_test.a)
        self.assertEqual(out_ref.b, out_test.b)

        # confirm input mutations worked
        self.assertEqual(a_test, a_ref)
        self.assertEqual(b_test.a, b_ref.a)
        self.assertEqual(b_test.b, b_ref.b)

        # NOTE: we need to use b in our gradient compute. Otherwise we will need to recompile the backward.
        (b_ref * out_ref).sum().backward()
        (b_test * out_test).sum().backward()
        # Both grad_inputs are TwoTensor
        self.assertEqual(a_ref_base.grad.a, a_test_base.grad.a)
        self.assertEqual(a_ref_base.grad.b, a_test_base.grad.b)
        self.assertEqual(b_ref_base.grad.a, b_test_base.grad.a)
        self.assertEqual(b_ref_base.grad.b, b_test_base.grad.b)

    @torch._functorch.config.patch(
        {
            "disable_guess_zero_tangent_for_mutated_input_subclass": True,
        }
    )
    def test_aot_dispatch_input_mutation_and_output_alias(self):
        def f(a, b):
            a.mul_(2)
            b.mul_(3)
            return b.view(b.shape), a + b

        b1_ref = torch.arange(9, requires_grad=True, dtype=torch.float32).reshape(3, 3)
        b2_ref = torch.arange(9, requires_grad=True, dtype=torch.float32).reshape(3, 3)
        b_ref_base = TwoTensor(b1_ref, b2_ref)
        a_ref_base = (
            torch.arange(9, dtype=torch.float32)
            .reshape(3, 3)
            .detach()
            .requires_grad_(True)
        )
        b_ref = b_ref_base + 1
        a_ref = a_ref_base + 1

        b1_test = b1_ref.detach().clone().requires_grad_(True)
        b2_test = b2_ref.detach().clone().requires_grad_(True)
        b_test_base = TwoTensor(b1_test, b2_test)
        a_test_base = a_ref_base.detach().clone().requires_grad_(True)
        b_test = b_test_base + 1
        a_test = a_test_base + 1

        compiled_f = aot_function(
            f,
            fw_compiler=nop,
            bw_compiler=nop,
            partition_fn=min_cut_rematerialization_partition,
        )
        out_ref1, out_ref2 = f(a_ref, b_ref)
        out_test1, out_test2 = compiled_f(a_test, b_test)
        self.assertEqual(out_ref1.a, out_test1.a)
        self.assertEqual(out_ref1.b, out_test1.b)
        self.assertEqual(out_ref2.a, out_test2.a)
        self.assertEqual(out_ref2.b, out_test2.b)

        # confirm input mutations worked
        self.assertEqual(a_test, a_ref)
        self.assertEqual(b_test.a, b_ref.a)
        self.assertEqual(b_test.b, b_ref.b)

        (out_ref1 * out_ref2).sum().backward()
        (out_test1 * out_test2).sum().backward()
        # Both grad_inputs are TwoTensors
        self.assertEqual(a_ref_base.grad.a, a_test_base.grad.a)
        self.assertEqual(a_ref_base.grad.b, a_test_base.grad.b)

    def test_aot_dispatch_output_requires_grad_in_no_grad(self):
        def fn(x):
            out1 = x.sin()
            with torch.enable_grad():
                out2 = x.cos()
            return out1, out2

        inp_fns = [
            lambda: torch.ones(10, requires_grad=True),
            lambda: torch.ones(10, requires_grad=False),
        ]

        compiled_f = aot_function(fn, nop)
        for inp_fn in inp_fns:
            with torch.no_grad():
                ref_x = inp_fn()
                ref_out = fn(ref_x)
                x = inp_fn()
                out = compiled_f(x)
                for r, o in zip(ref_out, out):
                    self.assertEqual(r.requires_grad, o.requires_grad)
            if ref_x.requires_grad:
                with torch.enable_grad():
                    (ref_out[0] + ref_out[1]).sum().backward()
                    (out[0] + out[1]).sum().backward()
                    self.assertEqual(ref_x.grad, x.grad)
                    if not torch.allclose(ref_x.grad, x.grad, atol=1e-3, rtol=1e-3):
                        raise AssertionError("ref_x.grad and x.grad not allclose")

    def test_aot_dispatch_output_requires_grad_in_no_grad_views(self):
        # view-type ops preserve requires_grad even in no_grad.
        def fn(x):
            return x.view(-1), x.sin()

        inference_graph_cell = [None]
        inference_compiler = make_boxed_compiler(
            partial(extract_graph, graph_cell=inference_graph_cell)
        )
        compiled_fn = aot_function(fn, nop, inference_compiler=inference_compiler)

        inp_x0 = torch.ones(2, 3, requires_grad=True)
        # Clone in no_grad will make requires_grad=False tensors, keep clone outside of no_grad
        ref_x0 = inp_x0.clone()
        x0 = inp_x0.clone()
        with torch.no_grad():
            ref_out1, ref_out2 = fn(ref_x0)

            out1, out2 = compiled_fn(x0)
            # Assert that we executed inference graph
            self.assertTrue(inference_graph_cell[0] is not None)

            self.assertEqual(ref_out1.requires_grad, out1.requires_grad)
            self.assertEqual(ref_out2.requires_grad, out2.requires_grad)


class GradsNoForceContiguousContextManager(ContextDecorator):
    def __enter__(self):
        # noqa: SCOPED_LIBRARY
        self.lib = torch.library.Library("_test_aotdispatch_lib", "FRAGMENT")
        self.d = {
            torch.channels_last: 0,
            torch.contiguous_format: 0,
        }
        self.tangent_strides = []

        self.lib.define("log_tangents_memory_format(Tensor x) -> Tensor")
        self.lib.define("log_tangents_memory_format_log(Tensor x) -> Tensor")

        def log_tangents_memory_format_impl(a):
            return a.clone()

        def log_tangents_memory_format_meta(a):
            return a.clone()

        def log_tangents_memory_format_log_impl(x):
            self.d[torch._prims_common.suggest_memory_format(x)] += 1
            self.tangent_strides.append(x.stride())
            return x.clone()

        def log_tangents_memory_format_log_meta(a):
            return a.clone()

        for backend in ["CPU", "CUDA", "XPU"]:
            self.lib.impl(
                "log_tangents_memory_format", log_tangents_memory_format_impl, backend
            )
            self.lib.impl(
                "log_tangents_memory_format_log",
                log_tangents_memory_format_log_impl,
                backend,
            )

        self.lib.impl(
            "log_tangents_memory_format", log_tangents_memory_format_meta, "Meta"
        )
        self.lib.impl(
            "log_tangents_memory_format_log",
            log_tangents_memory_format_log_meta,
            "Meta",
        )

        def log_tangents_memory_format_bwd(ctx, grad):
            torch.ops._test_aotdispatch_lib.log_tangents_memory_format_log(grad)
            return grad.clone()

        torch.library.register_autograd(
            "_test_aotdispatch_lib::log_tangents_memory_format",
            log_tangents_memory_format_bwd,
            lib=self.lib,
        )

        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

        _register_effectful_op(
            torch.ops._test_aotdispatch_lib.log_tangents_memory_format.default,
            _EffectType.ORDERED,
        )
        _register_effectful_op(
            torch.ops._test_aotdispatch_lib.log_tangents_memory_format_log.default,
            _EffectType.ORDERED,
        )

        return self

    def __exit__(self, type, value, tb):
        self.lib._destroy()
        return False

    def reset_counters(self):
        self.d = {
            torch.channels_last: 0,
            torch.contiguous_format: 0,
        }


class TestAOTModuleSimplified(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_aot_module_simplified(self):
        class MockModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(20, 30)

            def forward(self, x, y):
                return (self.linear(x) + y,)

        mod = MockModule()
        mod.zero_grad()

        x = torch.randn(128, 20, requires_grad=True)
        y = torch.randn(128, 30, requires_grad=True)
        inputs = [x, y]
        cloned_inputs = [x.detach().clone().requires_grad_(True) for x in inputs]

        ref = mod(*inputs)
        ref[0].sum().backward()

        compiled_f = aot_module_simplified(mod, cloned_inputs, nop)
        mod.zero_grad()
        res = compiled_f(*cloned_inputs)
        res[0].sum().backward()

        if not torch.allclose(ref[0], res[0]):
            raise AssertionError("ref[0] and res[0] not allclose")
        if not torch.allclose(inputs[0].grad, cloned_inputs[0].grad):
            raise AssertionError(
                "inputs[0].grad and cloned_inputs[0].grad not allclose"
            )
        if not torch.allclose(inputs[1].grad, cloned_inputs[1].grad):
            raise AssertionError(
                "inputs[1].grad and cloned_inputs[1].grad not allclose"
            )

    def test_aot_module_simplified_dynamic(self):
        class MockModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(20, 30)

            def forward(self, x, y):
                return (self.linear(x) + y,)

        mod = MockModule()

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)

        x = torch.randn(128, 20, requires_grad=True)
        y = torch.randn(128, 30, requires_grad=True)

        inputs = [x, y]
        fake_inputs = [fake_mode.from_tensor(x) for x in inputs]
        compiled_f = aot_module_simplified(mod, fake_inputs, nop)

        ref = mod(*inputs)
        ref[0].sum().backward()

        cloned_inputs = [x.detach().clone().requires_grad_(True) for x in inputs]
        res = compiled_f(*cloned_inputs)
        res[0].sum().backward()

        self.assertExpectedInline(
            shape_env.format_guards(),
            expectedIfCppFakeTensor(
                """\
 - Eq(s49, 20)
 - Eq(30, s70)""",
                """\
 - Eq(s49, 20)
 - Eq(s70, 30)""",
            ),
        )

        if not torch.allclose(ref[0], res[0]):
            raise AssertionError("ref[0] and res[0] not allclose")
        if not torch.allclose(inputs[0].grad, cloned_inputs[0].grad):
            raise AssertionError(
                "inputs[0].grad and cloned_inputs[0].grad not allclose"
            )
        if not torch.allclose(inputs[1].grad, cloned_inputs[1].grad):
            raise AssertionError(
                "inputs[1].grad and cloned_inputs[1].grad not allclose"
            )

    # https://github.com/pytorch/pytorch/issues/105327
    def test_lift_fresh_copy_in_graph(self):
        class MyMod(torch.nn.Module):
            def forward(self, x):
                _tensor_constant0 = torch.tensor([1])
                lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(
                    _tensor_constant0
                )
                y = x.mul(lift_fresh_copy)
                return (y,)

        mod = MyMod()
        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        x = torch.ones(4, requires_grad=True)
        inputs = [x]
        fake_inputs = [fake_mode.from_tensor(x) for x in inputs]
        compiled_f = aot_module_simplified(mod, fake_inputs, nop)

        out_ref = mod(x)
        out_test = compiled_f(x)
        self.assertEqual(out_ref[0].detach(), out_test[0].detach())

    def test_inference_python_dispatcher(self):
        # Extracted from unet
        class MockModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.upsample = torch.nn.Upsample(
                    scale_factor=2, mode="bilinear", align_corners=True
                )

            def forward(self, x):
                return (self.upsample(x),)

        mod = MockModule()
        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        x = torch.randn(2, 512, 40, 59)  # NB: must not require grad
        inputs = [x]
        fake_inputs = [fake_mode.from_tensor(x) for x in inputs]
        aot_module_simplified(mod, fake_inputs, nop)

    def test_aot_module_simplified_preserves_stack_trace(self):
        class MockModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(20, 30)

            def forward(self, x, y):
                z = self.linear(x)
                z = z + y
                z = z.relu()
                return (z,)

        tracer = torch.fx.Tracer()
        tracer.record_stack_traces = True
        graph = tracer.trace(MockModule())
        mod = torch.fx.GraphModule(tracer.root, graph)

        for node in mod.graph.nodes:
            if node.op != "call_function":
                continue
            self.assertTrue(node.stack_trace is not None)
            if "test_aotdispatch.py" not in node.stack_trace:
                raise AssertionError(
                    f"Expected 'test_aotdispatch.py' in stack trace, got: {node.stack_trace}"
                )

        def assert_compiler(gm: torch.fx.GraphModule, _):
            for node in gm.graph.nodes:
                if node.op == "output" or node.op == "placeholder":
                    continue
                self.assertTrue(node.stack_trace is not None)
                if "test_aotdispatch.py" not in node.stack_trace:
                    raise AssertionError(
                        f"Expected 'test_aotdispatch.py' in stack trace, got: {node.stack_trace}"
                    )
            return gm.forward  # return a python callable

        x = torch.randn(128, 20, requires_grad=True)
        y = torch.randn(128, 30, requires_grad=True)
        inputs = [x, y]

        compiled_f = aot_module_simplified(
            mod, inputs, fw_compiler=assert_compiler, bw_compiler=assert_compiler
        )
        res = compiled_f(*inputs)
        res[0].sum().backward()

    def test_aot_joint_print_readable_marks_backward_stack_trace(self):
        class MockModule(torch.nn.Module):
            def forward(self, x):
                y = x.to(dtype=torch.float32)
                return ((y * y).sum(),)

        mod = torch.fx.symbolic_trace(MockModule())
        for node in mod.graph.nodes:
            if node.name == "to":
                node.stack_trace = (
                    '  File "/tmp/model.py", line 5, in forward\n'
                    "    y = x.to(dtype=torch.float32)\n"
                )
            elif node.name in {"mul", "sum_1"}:
                node.stack_trace = (
                    '  File "/tmp/model.py", line 6, in forward\n'
                    "    return ((y * y).sum(),)\n"
                )

        def compiler(gm: torch.fx.GraphModule, _):
            return make_boxed_func(gm.forward)

        joint_graph: str | None = None

        def partition_fn(gm: torch.fx.GraphModule, inputs, **kwargs):
            nonlocal joint_graph
            joint_graph = gm.print_readable(print_output=False)
            return default_partition(gm, inputs, **kwargs)

        x = torch.randn(4, dtype=torch.bfloat16, requires_grad=True)
        compiled_f = aot_module_simplified(
            mod,
            [x],
            fw_compiler=compiler,
            bw_compiler=compiler,
            partition_fn=partition_fn,
        )
        compiled_f(x)[0].backward()

        self.assertIsNotNone(joint_graph)
        fwd_to_comment = (
            "# File: /tmp/model.py:5 in forward, code: y = x.to(dtype=torch.float32)"
        )
        bw_to_comment = (
            "# Backward of forward node: File: /tmp/model.py:5 in forward, "
            "code: y = x.to(dtype=torch.float32)"
        )
        FileCheck().check(fwd_to_comment).check("_to_copy").check(bw_to_comment).check(
            "_to_copy_1"
        ).run(joint_graph)

    def test_aot_module_simplified_preserves_stack_trace_from_mutation(self):
        class MockModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                x_view = x[0]
                x_view.mul_(2)
                return (x + x,)

        tracer = torch.fx.Tracer()
        tracer.record_stack_traces = True
        graph = tracer.trace(MockModule())
        mod = torch.fx.GraphModule(tracer.root, graph)

        for node in mod.graph.nodes:
            if node.op != "call_function":
                continue
            self.assertTrue(node.stack_trace is not None)
            if "test_aotdispatch.py" not in node.stack_trace:
                raise AssertionError("Expected 'test_aotdispatch.py' in stack trace")

        def assert_compiler(gm: torch.fx.GraphModule, _):
            if torch.ops.aten.copy_.default not in [x.target for x in gm.graph.nodes]:
                raise AssertionError("Expected aten.copy_.default in graph nodes")
            for node in gm.graph.nodes:
                if node.target == torch.ops.aten.copy_.default:
                    if "stack_trace" not in node.meta:
                        raise AssertionError("Expected 'stack_trace' in node.meta")
                    if "x_view.mul_(2)" not in node.meta["stack_trace"]:
                        raise AssertionError("Expected 'x_view.mul_(2)' in stack trace")
            return gm.forward  # return a python callable

        x = torch.randn(128, 20)
        inputs = [x]

        aot_module_simplified(
            mod,
            inputs,
            fw_compiler=assert_compiler,
            bw_compiler=assert_compiler,
            keep_inference_input_mutations=True,
        )

    def test_aot_module_simplified_fake_tensor_gm_raises(self):
        fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()
        real_x = torch.randn(4, requires_grad=True)
        fake_x = fake_mode.from_tensor(real_x)
        real_z = torch.randn(4)
        fake_z = fake_mode.from_tensor(real_z)

        class MockModule(torch.nn.Module):
            def forward(self, x):
                # Accessing a free variable fake tensor will look like a
                # constant to make_fx, and result in the tensor being traced
                # into the graph, which is an error condition.  Make sure we
                # report adequately in this case.
                return (x + fake_z,)

        with self.assertRaisesRegex(AssertionError, "Unexpected fake"):
            aot_module_simplified(MockModule(), (fake_x,), nop)

    def test_aot_test_subclasses_with_tensor_factories(self):
        from torch.testing._internal.common_subclass import SubclassWithTensorFactory

        inp = SubclassWithTensorFactory(torch.zeros(3, 5))

        def fn(x):
            return 2 * x

        ref_out = fn(inp)
        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(inp)
        self.assertEqual(ref_out, out)

    # Next several tests are related to issue:
    # https://github.com/pytorch/pytorch/issues/134644
    # AOTD tries to predict tangents for tracing ahead of time.
    # The first strategy was to coerce traced_tangents and runtime_tangents to be contiguous().
    # But for models working in channels_last memory format this will add additional contiguous() calls.
    # The fix is predicting tangents memory format to be similar to outputs memory format.
    # And coerce runtime tangents to that traced memory format.
    def test_grads_no_force_contiguous_dense(self):
        with GradsNoForceContiguousContextManager() as ctx:

            class M(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.conv = torch.nn.Conv2d(3, 3, 3)

                def forward(self, x, y, cont_inp):
                    z = y + 3
                    y.mul_(2)
                    r = self.conv(x)
                    r = torch.ops._test_aotdispatch_lib.log_tangents_memory_format(r)
                    return (
                        r,
                        r.transpose(0, 1),
                        z.view(-1),
                        z.transpose(0, 1),
                        cont_inp * 2,
                    )

            m = M()
            m.to(memory_format=torch.channels_last)
            m.train()

            def dense_inps():
                return (
                    torch.randn(2, 3, 5, 5, requires_grad=True).to(
                        memory_format=torch.channels_last
                    ),
                    torch.randn(3, 2, 1, 1, requires_grad=True).to(
                        memory_format=torch.channels_last
                    ),
                    torch.randn(3, 2, 1, 1, requires_grad=True),
                )

            ref_inps = dense_inps()
            ref_outs = m(*ref_inps)
            ref_outs[0].sum().backward()

            ctx.reset_counters()
            inps = dense_inps()
            outs = torch.compile(m, backend="inductor", fullgraph=True)(*inps)
            outs[0].sum().backward()

            self.assertEqual(ctx.d[torch.channels_last], 1)
            self.assertEqual(ctx.d[torch.contiguous_format], 0)

    def test_grads_no_force_contiguous_subclass(self):
        with GradsNoForceContiguousContextManager() as ctx:

            class M(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.conv = torch.nn.Conv2d(3, 3, 3)

                def forward(self, x, y):
                    r = self.conv(x)
                    r = torch.ops._test_aotdispatch_lib.log_tangents_memory_format(r)
                    return r, y + 1

            m = M()
            m.to(memory_format=torch.channels_last)
            m.train()

            def inps_fn():
                return (
                    TwoTensor(
                        torch.randn(2, 3, 5, 5, requires_grad=True).to(
                            memory_format=torch.channels_last
                        ),
                        torch.randn(2, 3, 5, 5, requires_grad=True).to(
                            memory_format=torch.channels_last
                        ),
                    ),
                    torch.randn(3, 2, requires_grad=True).clone(),
                )

            ref_outs = m(*inps_fn())
            ref_outs[0].sum().backward()

            ctx.reset_counters()
            mc = M()
            mc.to(memory_format=torch.channels_last)
            mc.train()
            outs = torch.compile(mc, backend="aot_eager", fullgraph=True)(*inps_fn())
            outs[0].sum().backward()

            self.assertEqual(ctx.d[torch.channels_last], 2)
            self.assertEqual(ctx.d[torch.contiguous_format], 0)

    def test_grads_no_force_contiguous_nested_subclass(self):
        with GradsNoForceContiguousContextManager() as ctx:

            class M(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.conv = torch.nn.Conv2d(3, 3, 3)

                def forward(self, x):
                    r = self.conv(x)
                    r = torch.ops._test_aotdispatch_lib.log_tangents_memory_format(r)
                    return r

            m = M()
            m.to(memory_format=torch.channels_last)
            m.train()

            def inps_fn(x):
                return (
                    TwoTensor(
                        TwoTensor(x.clone(), x.clone()), TwoTensor(x.clone(), x.clone())
                    ),
                )

            x = torch.randn(2, 3, 5, 5, requires_grad=True).to(
                memory_format=torch.channels_last
            )
            ref_inps = inps_fn(x)
            ref_outs = m(*ref_inps)
            ref_outs[0].sum().backward()

            ctx.reset_counters()

            mc = M()
            mc.to(memory_format=torch.channels_last)
            mc.train()

            x = torch.randn(2, 3, 5, 5, requires_grad=True).to(
                memory_format=torch.channels_last
            )
            inps = inps_fn(x)
            outs = torch.compile(mc, backend="aot_eager", fullgraph=True)(*inps)
            outs[0].sum().backward()
            self.assertEqual(ctx.d[torch.channels_last], 4)
            self.assertEqual(ctx.d[torch.contiguous_format], 0)

    @skipIfCppFakeTensor("no nested tensor support")
    def test_grads_no_force_contiguous_nested_tensor_tangent(self):
        # NestedTensor setattr could fails with AttributeError for attr "_min_seqlen_tensor"
        # Adding test to verify that it is handled.
        def fn(x):
            return x.clone()

        a = torch.randn(2, 3, requires_grad=True, dtype=torch.float64)
        b = torch.randn(3, 3, requires_grad=True, dtype=torch.float64)
        c = torch.randn(4, 3, requires_grad=True, dtype=torch.float64)
        nt = torch.nested.as_nested_tensor([a, b, c], layout=torch.jagged)

        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(nt)
        out_buffer = out.values()
        ga, gb, gc = torch.autograd.grad(out_buffer.sum(), (a, b, c))

    def test_wrong_guess_tangent_type(self):
        def fn(x):
            return x.clone()

        ref_x = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        ref_y = fn(ref_x)
        ref_y.backward(gradient=TwoTensor(torch.randn(2, 3), torch.randn(2, 3)))

        fn_comp = torch.compile(fn, fullgraph=True)

        x = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        y = fn_comp(x)
        y.backward(gradient=TwoTensor(torch.randn(2, 3), torch.randn(2, 3)))

        x2 = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        y2 = fn_comp(x2)
        with self.assertRaisesRegex(
            RuntimeError,
            r"""
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.
Expected a .* tangent but got a plain Tensor.""",
        ):
            y2.backward(gradient=torch.randn(2, 3))

    def test_tangent_type_coercion(self):
        def fn(x):
            return x.clone()

        ref_y = fn(WrapperSubclass(torch.randn(2, 3, requires_grad=True)))
        ref_y.sum().backward()

        fn_comp = torch.compile(fn, fullgraph=True)

        x = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        y = fn_comp(x)
        y.backward(gradient=TwoTensor(torch.randn(2, 3), torch.randn(2, 3)))

        x2 = TwoTensor(
            torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        )
        y2 = fn_comp(x2)
        # Test coercion WrapperSubclass -> TwoTensor
        y2.backward(gradient=WrapperSubclass(torch.randn(2, 3)))

        y3 = torch.compile(fn, fullgraph=True)(torch.randn(2, 3, requires_grad=True))
        # Test coercion WrapperSubclass -> Tensor
        y3.backward(gradient=WrapperSubclass(torch.randn(2, 3)))

    @torch._inductor.config.patch({"freezing": True})
    def test_inductor_freezing_with_subclasses(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = TwoTensor(torch.randn(3, 4), torch.randn(3, 4))
                self.wt = torch.randn(3, 4)

            def forward(self, x):
                return (
                    x.index_select(
                        dim=0, index=torch.tensor([0, 2, 1], dtype=torch.int64)
                    )
                    + self.w
                    + self.wt
                )

        m = M()
        inp = torch.randn(3, 4)
        with torch.no_grad():
            torch.compile(m, fullgraph=True)(inp)

    def test_rrelu(self):
        def fn(x):
            return torch.rrelu(x, training=True)

        def fn_(x):
            torch.rrelu_(x, training=True)
            return x

        x = torch.randn(4, 4)
        torch.compile(fn, backend="inductor", fullgraph=True)(x)
        torch.compile(fn_, backend="inductor", fullgraph=True)(x)

    def test_layer_norm(self):
        def fn(x):
            return F.layer_norm(x, normalized_shape=(8,))

        x = torch.randn(2, 4, 8)
        eager = fn(x)
        aot_eager = torch.compile(backend="aot_eager")(fn)(x)
        self.assertEqual(eager, aot_eager, atol=0, rtol=0)

    def test_subclass_parameters(self):
        class _M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(
                    TwoTensor(
                        TwoTensor(torch.zeros(3, 4), torch.randn(3, 4)),
                        torch.ones(3, 4),
                    )
                )

            def forward(self, x):
                return x + self.p

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p1 = torch.nn.Parameter(torch.ones(3, 4))
                self.p2 = torch.nn.Parameter(
                    TwoTensor(
                        torch.ones(3, 4),
                        TwoTensor(torch.randn(3, 4), torch.randn(3, 4)),
                    )
                )
                self._m = _M()

            def forward(self, x):
                return self._m(x) + x + 2 * self.p1 + self.p2

        m = M()
        ref_x = torch.randn(3, 4)
        ref_out = m(ref_x)
        ref_out.sum().backward()
        m.zero_grad()

        from torch._functorch._aot_autograd.subclass_parametrization import (
            unwrap_tensor_subclass_parameters,
        )

        unwrap_tensor_subclass_parameters(m)

        ref_x2 = ref_x.detach().clone()
        ref_out2 = m(ref_x2)
        self.assertEqual(ref_out2, ref_out)
        ref_out2.sum().backward()
        self.assertEqual(ref_x2.grad, ref_x.grad)
        m.zero_grad()

        x = ref_x.detach().clone()
        comp_fn = torch.compile(m, backend="aot_eager", fullgraph=True)
        out = comp_fn(x)
        self.assertEqual(ref_out, out)
        out.sum().backward()
        self.assertEqual(ref_x.grad, x.grad)

    def test_subclass_parameters_torture_case(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p1 = torch.nn.Parameter(torch.ones(3, 4))
                self.p2 = torch.nn.Parameter(
                    TwoTensor(
                        TwoTensor(
                            torch.ones(3, 4),
                            TwoTensor(torch.randn(3, 4), torch.randn(3, 4)),
                        ),
                        TwoTensor(
                            TwoTensor(torch.randn(3, 4), torch.randn(3, 4)),
                            TwoTensor(torch.ones(3, 4), torch.randn(3, 4)),
                        ),
                    )
                )

            def forward(self, x):
                return x + 2 * self.p1 + self.p2.a.b

        m = M()
        ref_x = torch.randn(3, 4)
        ref_out = m(ref_x)
        ref_out.sum().backward()
        m.zero_grad()

        from torch._functorch._aot_autograd.subclass_parametrization import (
            unwrap_tensor_subclass_parameters,
        )

        unwrap_tensor_subclass_parameters(m)

        ref_x2 = ref_x.detach().clone()
        ref_out2 = m(ref_x2)
        self.assertEqual(ref_out2, ref_out)
        ref_out2.sum().backward()
        self.assertEqual(ref_x2.grad, ref_x.grad)
        m.zero_grad()

        x = ref_x.detach().clone()
        comp_fn = torch.compile(m, backend="aot_eager", fullgraph=True)
        out = comp_fn(x)
        self.assertEqual(ref_out, out)
        out.sum().backward()
        self.assertEqual(ref_x.grad, x.grad)

    def test_rrelu_with_noise_mutation(self):
        def fn_functional(x):
            noise = torch.ones_like(x)
            result, noise_out = torch.ops.aten.rrelu_with_noise_functional(
                x, noise, 0.2, 0.8, True
            )
            return result, noise_out

        def fn_mutation(x):
            noise = torch.ones_like(x)
            result = torch.ops.aten.rrelu_with_noise(x, noise, 0.2, 0.8, True)
            return result, noise

        def fn_inplace(x):
            noise = torch.ones_like(x, requires_grad=False)
            torch.ops.aten.rrelu_with_noise_(x, noise, 0.2, 0.8, True)
            return x, noise

        def _test_fn(fn, check_backward=True):
            x = -torch.abs(torch.randn(4, 4, dtype=torch.bfloat16, requires_grad=True))

            ref_y, ref_noise = fn(x)
            self.assertTrue(torch.all(ref_noise < torch.ones_like(ref_noise)).item())

            comp_y, comp_noise = torch.compile(fn, backend="inductor", fullgraph=True)(
                x
            )

            if check_backward:
                comp_y.sum().backward()
            self.assertTrue(torch.all(comp_noise < torch.ones_like(comp_noise)).item())

        _test_fn(fn_functional)
        _test_fn(fn_mutation)
        _test_fn(fn_inplace, check_backward=False)

    @parametrize("case", ["sum_expand", "computed_view_expand"])
    @patch("torch._functorch.config.guess_tangent_strides_as_outputs", True)
    def test_backward_with_expanded_computed_output(self, case):
        def fn(x):
            if case == "sum_expand":
                return x.sum(dim=0, keepdim=True).expand_as(x)
            elif case == "computed_view_expand":
                return x[:1].sin().expand_as(x)
            raise AssertionError(f"unexpected case: {case}")

        ref_x = torch.randn(4, 8, requires_grad=True)
        x = ref_x.detach().clone().requires_grad_(True)
        ref_grad = torch.randn(4, 8)
        grad = ref_grad.detach().clone()

        ref_y = fn(ref_x)
        y = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref_y, y)
        self.assertEqual(ref_y.stride(), y.stride())
        self.assertTrue(0 in y.stride())

        ref_y.backward(ref_grad)
        y.backward(grad)
        self.assertEqual(ref_x.grad, x.grad)

    @patch("torch._functorch.config.guess_tangent_strides_as_outputs", True)
    def test_backward_with_overlapping_unfold_output(self):
        # Each window shares 2 of its 3 rows with the next one (_debug_has_internal_overlap == 2).
        def fn(x):
            return x.sin().unfold(0, 3, 1)

        ref_x = torch.randn(4, 8, requires_grad=True)
        x = ref_x.detach().clone().requires_grad_(True)

        ref_y = fn(ref_x)
        y = torch.compile(fn, backend="aot_eager", fullgraph=True)(x)

        self.assertEqual(ref_y, y)
        self.assertEqual(ref_y.stride(), y.stride())
        self.assertEqual(torch._debug_has_internal_overlap(y), 2)

        ref_grad = torch.randn(ref_y.shape)
        grad = ref_grad.detach().clone()
        ref_y.backward(ref_grad)
        y.backward(grad)

        self.assertEqual(ref_x.grad, x.grad)

    @parametrize("transpose", [False, True])
    @parametrize("kv_source", ["input", "intermediate"])
    @patch("torch._functorch.config.guess_tangent_strides_as_outputs", True)
    def test_dense_grad_of_output_with_gaps_is_not_copied(self, transpose, kv_source):
        # v holds 5 of every 8 elements of kv, so it has gaps. Its gradient comes
        # dense in v's dim order (randn_like keeps that order, as empty_like does).
        def fn(kv):
            if kv_source == "intermediate":
                kv = kv.sin()
            k, v = kv.split([3, 5], dim=-1)
            return k * 2, v

        backward_args = []

        def backward_compiler(graph, example_inputs):
            def run(*args):
                backward_args.extend(args)
                return graph(*args)

            return run

        compiled = aot_function(
            fn, fw_compiler=nop, bw_compiler=make_boxed_compiler(backward_compiler)
        )
        kv_leaf = torch.randn(6, 4, 8, requires_grad=True)
        kv = kv_leaf.transpose(0, 1) if transpose else kv_leaf

        k, v = compiled(kv)
        grad_k, grad_v = torch.randn_like(k), torch.randn_like(v)

        self.assertFalse(torch._prims_common.is_non_overlapping_and_dense_or_false(v))
        self.assertTrue(
            torch._prims_common.is_non_overlapping_and_dense_or_false(grad_v)
        )

        torch.autograd.backward([k, v], [grad_k, grad_v])

        # The compiled backward received grad_v's own memory.
        received = [
            arg.data_ptr() for arg in backward_args if isinstance(arg, torch.Tensor)
        ]
        self.assertIn(grad_v.data_ptr(), received)

        ref_kv = kv_leaf.detach().clone().requires_grad_(True)
        ref_k, ref_v = fn(ref_kv.transpose(0, 1) if transpose else ref_kv)
        torch.autograd.backward([ref_k, ref_v], [grad_k, grad_v])

        self.assertEqual(kv_leaf.grad, ref_kv.grad)

    @parametrize("freed_hook", ["pack", "unpack"])
    def test_saved_tensors_hooks_freed_invalidates_cache_entry(self, freed_hook):
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list
        from torch._dynamo.testing import CompileCounter

        def pack(x):
            return x * 2

        def unpack(x):
            return x / 2

        def make_hooks():
            return list(
                saved_tensors_hooks_to_gm(pack, unpack, "pack_hash", "unpack_hash")
            )

        def fn(x):
            return x.sin()

        torch._dynamo.reset()
        cnt = CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3, requires_grad=True)
        hooks = make_hooks()
        for _ in range(2):
            with torch.autograd.graph.saved_tensors_hooks(*hooks):
                opt_fn(x)
        self.assertEqual(cnt.frame_count, 1)
        annotations = [e.trace_annotation for e in _debug_get_cache_entry_list(fn)]
        self.assertEqual(len(annotations), 1)
        self.assertNotEqual(annotations[0], "Invalidated")

        # New hooks can be allocated at a freed hook's address, so freeing
        # either hook must invalidate the entry instead of leaving it reachable.
        i = ("pack", "unpack").index(freed_hook)
        hooks[i] = None
        gc.collect()
        self.assertEqual(
            [e.trace_annotation for e in _debug_get_cache_entry_list(fn)],
            ["Invalidated"],
        )

        # Replace only the freed hook: if the new one reused the freed address,
        # the stale entry's guard would still pass.
        hooks[i] = make_hooks()[i]
        with torch.autograd.graph.saved_tensors_hooks(*hooks):
            opt_fn(x)
        self.assertEqual(cnt.frame_count, 2)

    @torch._functorch.config.patch(donated_buffer=True)
    @torch._functorch.config.patch(saved_tensors_hooks_filtering_mode="no_static")
    def test_saved_tensors_hooks_donated_buffers(self):
        pack_gm, unpack_gm = saved_tensors_hooks_to_gm(
            pack_fp8,
            unpack_fp8,
            "pack_hash",
            "unpack_hash",
        )
        logger_name = "torch._functorch._aot_autograd.graph_compile"

        class SAF(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x

            @staticmethod
            def backward(ctx, gx):
                (saved_x,) = ctx.saved_tensors
                return gx + saved_x

        def fn(x):
            x0 = x
            x = SAF.apply(x)
            return x0, torch.nn.functional.relu(x)

        inp = torch.rand([3, 3], requires_grad=True)
        # 1. No donated buffers without hooks, as relu saves input which is also user output.
        with self.assertLogs(logger_name, level="INFO") as captured:
            out = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)(
                inp
            )
            out[1].sum().backward()
            expected_msg = "bw_donated_idxs=[]"

        FileCheck().check(expected_msg).run("\n".join(captured.output))

        # 2. Hooks applied for all saved, as we set saved_tensors_hooks_no_filtering=True
        # Results of the hooks become donated buffers.
        inp = torch.rand([3, 3], requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm):
            with self.assertLogs(logger_name, level="INFO") as captured:
                out = torch.compile(
                    fn, backend="aot_eager", fullgraph=True, dynamic=False
                )(inp)
                out[1].sum().backward()
                expected_msg = "bw_donated_idxs=[0, 1]"

        FileCheck().check(expected_msg).run("\n".join(captured.output))


class TestAOTModuleSimplifiedDevice(AOTTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    def test_rms_norm(self, device):
        # Only CUDA rms norm fails to be decomposed
        def fn(x):
            return F.rms_norm(x, normalized_shape=(8,))

        x = torch.randn(2, 4, 8, device=device)
        eager = fn(x)
        aot_eager = torch.compile(backend="aot_eager")(fn)(x)
        self.assertEqual(eager, aot_eager, atol=0, rtol=0)

    @parametrize("dynamic_shapes", [True, False])
    @parametrize("test_subclasses", [True, False])
    @patch("torch._functorch.config.guess_tangent_strides_as_outputs", True)
    def test_noncontig_nonmemformat_tangents(
        self, device, dynamic_shapes, test_subclasses
    ):
        B = 2
        T = 4
        E = 6

        def fn(x):
            x = x + 1
            return x.transpose(1, 2)

        def _inp_dense():
            t = torch.randn(B, T, E, device=device, requires_grad=True)
            if dynamic_shapes:
                for i in range(t.ndim):
                    torch._dynamo.mark_dynamic(t, i)
            return t

        def _inp_sc():
            return TwoTensor(_inp_dense(), _inp_dense())

        _inp = _inp_dense if not test_subclasses else _inp_sc

        comp_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)

        def _tg3(y):
            t = torch.randn(
                2 * y.shape, dtype=y.dtype, layout=y.layout, device=y.device
            )
            return t.as_strided(y.shape, tuple(s * 2 for s in y.stride()))

        TEST_CASES = [
            (_inp, lambda y: torch.ones(y.shape, dtype=y.dtype, device=y.device)),
            # Memory overlap, dense tangent
            (
                _inp,
                lambda y: torch.tensor([1], dtype=y.dtype, device=y.device).as_strided(
                    y.shape, (0,) * y.ndim
                ),
            ),
            # No memory overlap, not-dense tangent
            (_inp, _tg3),
        ]

        for inp_fn, tg_fn in TEST_CASES:
            ref_x = inp_fn()
            x = ref_x.detach().clone().requires_grad_()

            ref_y = fn(ref_x)

            y = comp_fn(x)
            self.assertEqual(ref_y, y)

            ref_tg = (
                tg_fn(ref_y)
                if not test_subclasses
                else TwoTensor(tg_fn(ref_y), tg_fn(ref_y))
            )
            tg = ref_tg.clone()

            ref_y.backward(ref_tg)
            y.backward(tg)

            self.assertEqual(ref_x.grad, x.grad)

    @patch("torch._functorch.config.guess_tangent_strides_as_outputs", True)
    def test_overlapping_output_unfold_tangent(self, device):
        # https://github.com/pytorch/pytorch/issues/207881
        # An unfold output has overlapping strides, so the incoming
        # gradient cannot be coerced into the output's strides.
        def fn(x):
            return (2 * x).unfold(0, 2, 1)

        x = torch.zeros(3, device=device, requires_grad=True)
        weights = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)

        ref_grad = torch.autograd.grad(fn(x), x, weights)[0]

        x2 = torch.zeros(3, device=device, requires_grad=True)
        comp_fn = torch.compile(fn, backend="aot_eager")
        grad = torch.autograd.grad(comp_fn(x2), x2, weights)[0]

        self.assertEqual(ref_grad, grad)

    @onlyAccelerator
    @patch("torch._functorch.config.guess_tangent_strides_as_outputs", True)
    def test_flex_attn_noncontiguous_tangents(self, device):
        with GradsNoForceContiguousContextManager() as ctx:
            E = 16  # embedding dim
            H = 4  # number of heads

            @torch.compile(backend="aot_eager", fullgraph=True)
            def attn_fn(q, k, v):
                y = flex_attention(query=q, key=k, value=v)
                y = torch.ops._test_aotdispatch_lib.log_tangents_memory_format(y)
                return y

            class M(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.c_attn = torch.nn.Linear(E, 3 * E)

                def forward(self, x):
                    B, T, E = x.size()
                    q, k, v = self.c_attn(x).split(E, dim=2)
                    k = k.view(B, T, H, E // H).transpose(1, 2)  # (B, nh, T, hs)
                    q = q.view(B, T, H, E // H).transpose(1, 2)  # (B, nh, T, hs)
                    v = v.view(B, T, H, E // H).transpose(1, 2)  # (B, nh, T, hs)

                    y = attn_fn(q, k, v)

                    return y.transpose(1, 2).contiguous().view(B, T, E)

            m = M().to(device)
            B = 1
            T = 8

            def _inp():
                return torch.randn(B, T, E, requires_grad=True, device=device)

            x = _inp()
            y = m(x)
            y.backward(torch.ones_like(y).contiguous())

            self.assertEqual(1, len(ctx.tangent_strides))
            self.assertEqual((128, 4, 16, 1), ctx.tangent_strides[0])

    def _test_pack_hooks(
        self,
        fn,
        inp_fn,
        hooks,
        symbolic_tracing=True,
        pre_compile_fn=None,
        backend="aot_eager",
    ):
        ctx = torch.autograd.graph.saved_tensors_hooks
        torch._dynamo.reset()
        with ExitStack() as stack:
            # All hooks in eager to get ref
            for hook, _ in hooks:
                pack, unpack = hook
                stack.enter_context(ctx(pack, unpack))
            ref_x = inp_fn()

            def _f(t):
                if t.dtype.is_floating_point:
                    return t.detach().clone().requires_grad_()

                return t

            x = pytree.tree_map_only(torch.Tensor, _f, ref_x)

            ref_y = fn(*ref_x)
            ref_y.sum().backward()
        if pre_compile_fn:
            pre_compile_fn()

        with ExitStack() as stack:
            for hook, inline in hooks:
                pack, unpack = hook
                if inline:
                    if symbolic_tracing:
                        stack.enter_context(
                            ctx(
                                *saved_tensors_hooks_to_gm(
                                    pack,
                                    unpack,
                                    "pack_hash",
                                    "unpack_hash",
                                )
                            )
                        )
                    else:
                        stack.enter_context(
                            ctx(
                                *saved_tensors_hooks_to_gm(
                                    pack, unpack, "pack_hash", "unpack_hash"
                                )
                            )
                        )
                else:
                    stack.enter_context(ctx(pack, unpack))
            y = torch.compile(fn, backend=backend, fullgraph=True)(*x)
            y.sum().backward()
            self.assertEqual(ref_y, y, atol=1e-2, rtol=1e-2)
            ref_x_grad = pytree.tree_map_only(torch.Tensor, lambda t: t.grad, ref_x)
            x_grad = pytree.tree_map_only(torch.Tensor, lambda t: t.grad, x)
            self.assertEqual(ref_x_grad, x_grad, atol=1e-2, rtol=1e-2)

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "bfloat16, float8")
    @parametrize("saved_tensors_hooks_filtering_mode", ["donated", "no_static", "all"])
    def test_saved_tensors_hooks_base(self, device, saved_tensors_hooks_filtering_mode):
        with patch(
            "torch._functorch.config.saved_tensors_hooks_filtering_mode",
            saved_tensors_hooks_filtering_mode,
        ):
            # y argument is expected to test saving of int tensor,
            # to check filtering functionality to not apply hooks for e.g. is_floating_point
            class SAF(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, y):
                    ctx.save_for_backward(x, y)
                    return x

                @staticmethod
                def backward(ctx, gx):
                    (saved_x, saved_y) = ctx.saved_tensors
                    return gx + saved_x + saved_y, None

            class AF(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    ctx.save_for_backward(x)
                    ctx.d1 = x.size(1)
                    return x

                @staticmethod
                def backward(ctx, gx):
                    (saved_x,) = ctx.saved_tensors
                    d1 = ctx.d1
                    return gx + saved_x * d1

            def fn(x, y):
                x = x.relu()
                x = x + 1
                x = x.relu()
                x = 2 * x
                x = AF.apply(x)
                return x

            def simple_fn(x, y):
                x = x + 1
                x = x.t()
                x = x.relu()
                x = x.t()
                x = SAF.apply(x, y)
                return x

            def inp_fn():
                x = torch.ones(2, 2, device=device, requires_grad=True)
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(x, 1)
                y = torch.zeros(2, 2, device=device, dtype=torch.int64)
                return x, y

            def pack_dev_sym_cpu(x):
                return x.dtype, x.device, x.size(1), x.cpu()

            def unpack_dev_sym_cpu(packed):
                dtype, device, dim1, x = packed
                x = x.to(device=device)
                return x.to(dtype)

            def pack_tensor(x):
                return x.device, x.cpu()

            def unpack_tensor(packed):
                device, t_cpu = packed
                return t_cpu.to(device)

            def pack_bf16(x):
                return x.dtype, x.to(dtype=torch.bfloat16)

            def unpack_bf16(packed):
                dtype, x = packed
                return x.to(dtype)

            def pack_mul2(x):
                return x.dtype, x * 2

            def unpack_mul2(x):
                dtype, x = x
                x = x / 2
                return x.to(dtype)

            def pack_wrapper_sc(x):
                return WrapperSubclass(x)

            def unpack_wrapper_sc(x):
                return x.a

            def pack_wrapper_two_tensor(x):
                return TwoTensor(x, x)

            def unpack_wrapper_two_tensor(x):
                return x.a + x.b

            def pack_mul2_eager(x):
                return x * 2

            def unpack_mul2_eager(x):
                return x / 2

            def pack_cpu(x):
                return x.to(device="cpu")

            def unpack_cpu(x):
                return x.to(device=device)

            for test_fn in [simple_fn, fn]:
                self._test_pack_hooks(
                    test_fn,
                    inp_fn,
                    [((pack_cpu, unpack_cpu), True)],
                    symbolic_tracing=False,
                )
                self._test_pack_hooks(
                    test_fn, inp_fn, [((pack_bf16, unpack_bf16), True)]
                )
                self._test_pack_hooks(
                    test_fn, inp_fn, [((pack_mul2, unpack_mul2), True)]
                )
                self._test_pack_hooks(
                    test_fn, inp_fn, [((pack_tensor, unpack_tensor), True)]
                )
                self._test_pack_hooks(
                    test_fn, inp_fn, [((pack_dev_sym_cpu, unpack_dev_sym_cpu), True)]
                )
                self._test_pack_hooks(
                    test_fn, inp_fn, [((pack_mul2_eager, unpack_mul2_eager), False)]
                )
                self._test_pack_hooks(
                    test_fn,
                    inp_fn,
                    [((pack_fp8, unpack_fp8), True)],
                )
                self._test_pack_hooks(
                    test_fn,
                    inp_fn,
                    [((pack_fp8_with_scale, unpack_fp8_with_scale), True)],
                )
                # Disable testing of Subclasses for now
                # self._test_pack_hooks(test_fn, inp_fn, [(pack_wrapper_sc, unpack_wrapper_sc)])
                # self._test_pack_hooks(
                #     test_fn, inp_fn, [(pack_wrapper_two_tensor, unpack_wrapper_two_tensor)]
                # )

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "bfloat16, float8")
    def test_saved_tensors_hooks_params(self, device):
        with torch.library._scoped_library("_test_aotdispatch_lib", "FRAGMENT") as lib:
            logged_shapes = []
            logged_dtypes = []
            lib.define("log(Tensor x) -> Tensor")

            def log_impl(x):
                logged_shapes.append(list(x.shape))
                logged_dtypes.append(x.dtype)
                return x.clone()

            def log_meta(x):
                return x.clone()

            for backend in ["CPU", "CUDA", "XPU"]:
                lib.impl(
                    "log",
                    log_impl,
                    backend,
                )
            lib.impl("log", log_meta, "Meta")

            def pack_fp8_with_scale_and_log(x):
                torch.ops._test_aotdispatch_lib.log(x)
                return _pack_fp8_with_scale_wrap(x)

            def unpack_fp8_with_scale_and_log(packed):
                return _unpack_fp8_with_scale_wrap(packed)

            def m_inp_fn():
                x = torch.ones(
                    2, 2, 2, device=device, dtype=torch.float64, requires_grad=True
                )
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(x, 1)
                return (x,)

            class SAF0(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    ctx.save_for_backward(x)
                    return x

                @staticmethod
                def backward(ctx, gx):
                    (saved_x,) = ctx.saved_tensors
                    return gx + saved_x

            class M(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.fc1 = nn.Linear(2, 2)
                    self.relu = nn.ReLU()
                    self.fc2 = nn.Linear(2, 2)

                def forward(self, x):
                    x = SAF0.apply(x)
                    x = x.to(dtype=torch.float32)
                    x = self.fc1(x)
                    x = self.relu(x)
                    x = self.fc2(x)
                    return x

            def _reset_logged():
                logged_shapes.clear()
                logged_dtypes.clear()

            m = M().to(device=device)

            def _test_m():
                self._test_pack_hooks(
                    m,
                    m_inp_fn,
                    [
                        (
                            (
                                pack_fp8_with_scale_and_log,
                                unpack_fp8_with_scale_and_log,
                            ),
                            True,
                        )
                    ],
                    pre_compile_fn=_reset_logged,
                    backend="aot_eager",
                )

            with patch(
                "torch._functorch.config.saved_tensors_hooks_filtering_mode", "donated"
            ):
                _reset_logged()
                _test_m()
                # Check that hooks were not applied to Parameters
                # parameters excluded
                self.assertFalse([2, 2] in logged_shapes)
                self.assertTrue([2, 2, 2] in logged_shapes)
                # input excluded
                self.assertFalse(torch.float64 in logged_dtypes)

            with patch(
                "torch._functorch.config.saved_tensors_hooks_filtering_mode",
                "no_static",
            ):
                _reset_logged()
                _test_m()
                # Check that hooks were not applied to Parameters
                # parameters excluded
                self.assertFalse([2, 2] in logged_shapes)
                self.assertTrue([2, 2, 2] in logged_shapes)
                self.assertTrue(torch.float64 in logged_dtypes)

            with patch(
                "torch._functorch.config.saved_tensors_hooks_filtering_mode", "all"
            ):
                _reset_logged()
                _test_m()
                # Check that hooks were applied to all saved tensors
                self.assertTrue([2, 2] in logged_shapes)
                self.assertTrue([2, 2, 2] in logged_shapes)
                self.assertTrue(torch.float64 in logged_dtypes)

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "bfloat16, float8")
    @torch._functorch.config.patch(saved_tensors_hooks_filtering_mode="all")
    def test_saved_tensors_hooks_recompile(self, device):
        ctx = torch.autograd.graph.saved_tensors_hooks

        def pack_bf16(x):
            return x.to(dtype=torch.bfloat16)

        def unpack_bf16(x):
            return x.to(dtype=torch.float)

        def pack_mul2(x):
            return x * 2

        def unpack_mul2(x):
            return x / 2

        def _test(hooks, inline, expected_compile_count):
            class SAF(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    ctx.save_for_backward(x)
                    return x

                @staticmethod
                def backward(ctx, gx):
                    (saved_x,) = ctx.saved_tensors
                    return gx + saved_x

            class AF(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    ctx.save_for_backward(x)
                    ctx.d1 = x.size(1)
                    return x

                @staticmethod
                def backward(ctx, gx):
                    (saved_x,) = ctx.saved_tensors
                    d1 = ctx.d1
                    return gx + saved_x * d1

            def fn(x):
                x = x.relu()
                x = x + 1
                x = 2 * x
                x = AF.apply(x)
                return x

            def inp_fn():
                x = torch.ones(2, 3, device=device, requires_grad=True)
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_dynamic(x, 1)
                return x

            from torch._dynamo.testing import CompileCounter

            cnt = CompileCounter()
            x = inp_fn()
            y = torch.compile(fn, backend=cnt, fullgraph=True)(x)
            y.sum().backward()

            def _test_with_hooks(hooks):
                with ExitStack() as stack:
                    pack, unpack = hooks
                    if inline:
                        stack.enter_context(
                            ctx(
                                *saved_tensors_hooks_to_gm(
                                    pack, unpack, "pack_hash", "unpack_hash"
                                )
                            )
                        )
                    else:
                        stack.enter_context(ctx(pack, unpack))

                    x = inp_fn()
                    y = torch.compile(fn, backend=cnt, fullgraph=True)(x)
                    y.sum().backward()

            _test_with_hooks(hooks[0])
            _test_with_hooks(hooks[1])
            self.assertEqual(cnt.frame_count, expected_compile_count)

        _test(
            ((pack_bf16, unpack_bf16), (pack_mul2, unpack_mul2)),
            inline=False,
            expected_compile_count=1,
        )
        _test(
            ((pack_bf16, unpack_bf16), (pack_mul2, unpack_mul2)),
            inline=True,
            expected_compile_count=3,
        )


# entries in here don't work and need to be fixed.
# Each one of these is a bug (or needs to be investigated)
aot_autograd_failures = {
    # data-dependent control flow
    xfail("cov"),
    xfail("nn.functional.gaussian_nll_loss"),
    xfail("tensor_split"),
    xfail("corrcoef"),
    skip("narrow"),
    xfail("istft"),
    xfail("linalg.eig"),
    skip("as_strided", "partial_views"),  # flaky
    # Given input size: (s0xs1x2). Calculated output size: ...
    skip("max_pool2d_with_indices_backward"),
    # Misc
    xfail("to_sparse"),
    xfail("corrcoef"),
    xfail("cov"),
    xfail("chalf"),  # RuntimeError: "sum_cpu" not implemented for 'ComplexHalf'
    xfail("sparse.sampled_addmm"),
    xfail("sparse.mm", "reduce"),
    skip("nn.functional.binary_cross_entropy_with_logits"),  # seems to fail sometimes?
    skip("nn.functional.margin_ranking_loss"),  # seems flaky
    skip("linalg.lu_solve"),  # flaky
    decorate("matmul", decorator=unittest.skipIf(IS_ARM64, "flaky")),
    decorate("__rmatmul__", decorator=unittest.skipIf(IS_ARM64, "flaky")),
    # overrides atol=1e-4, rtol=1e-5 would do as well
    decorate(
        "svd_lowrank",
        decorator=toleranceOverride({torch.float32: tol(atol=1e-04, rtol=1e-05)}),
    ),
    decorate(
        "linalg.householder_product",
        decorator=unittest.skipIf(IS_MACOS and IS_X86, "flaky"),
    ),
    decorate(
        "linalg.pinv",
        "singular",
        # This delta is coming entirely from the clone() on tangents
        # in AOTDispatcher to make them contiguous
        decorator=toleranceOverride({torch.float32: tol(atol=1e-02, rtol=1e-02)}),
    ),
    decorate(
        "linalg.pinv",
        "hermitian",
        # Small gradient entries come from cancellation against much larger ones
        # (max |grad| ~3e4 for cond ~7e2), so eager vs compiled rounding
        # differences are absolute rather than relative to each entry
        decorator=toleranceOverride({torch.float32: tol(atol=1e-03, rtol=1e-05)}),
    ),
    decorate(
        "cholesky_inverse",
        # Numerical differences due to tangent stride differences between
        # eager (.sum().backward() uses contiguous tangent) and compiled
        # (tangent strides match output strides). With ill-conditioned inputs,
        # matmul accumulates rounding errors differently for different layouts.
        decorator=toleranceOverride({torch.float32: tol(atol=3e02, rtol=2e-03)}),
    ),
    decorate(
        "nn.functional.interpolate",
        "bicubic",
        decorator=toleranceOverride({torch.float32: tol(atol=1e-04, rtol=1e-05)}),
    ),
    # conv2d sometimes nondeterministic in this config?
    decorate("nn.functional.conv2d", decorator=unittest.skipIf(IS_ARM64, "flaky")),
}

if not TEST_MKL:
    aot_autograd_failures.update(
        {
            decorate(
                "matmul",
                decorator=toleranceOverride(
                    {torch.float32: tol(atol=6e-05, rtol=4e-06)}
                ),
            ),
            decorate(
                "__rmatmul__",
                decorator=toleranceOverride(
                    {torch.float32: tol(atol=6e-05, rtol=4e-06)}
                ),
            ),
        }
    )
else:
    # Eager and AOTDispatcher gradients of matmul differ by up to 5.1e-5 in float32
    # with MKL 2026.2 (measured on the AVX-512 CI runners; the default atol is 1e-5).
    # 1e-4 leaves about 2x headroom for the AVX2 and AMD runners, where MKL picks other
    # kernels.
    # linalg.pinv/pinverse gradients differ by ~1.4e-5 with MKL 2026.2.
    aot_autograd_failures.update(
        {
            decorate(
                "matmul",
                decorator=toleranceOverride(
                    {torch.float32: tol(atol=1e-04, rtol=4e-06)}
                ),
            ),
            decorate(
                "__rmatmul__",
                decorator=toleranceOverride(
                    {torch.float32: tol(atol=1e-04, rtol=4e-06)}
                ),
            ),
            decorate(
                "linalg.pinv",
                decorator=toleranceOverride(
                    {torch.float32: tol(atol=5e-05, rtol=1.3e-06)}
                ),
            ),
            decorate(
                "pinverse",
                decorator=toleranceOverride(
                    {torch.float32: tol(atol=5e-05, rtol=1.3e-06)}
                ),
            ),
        }
    )

symbolic_aot_autograd_failures = {
    xfail(
        "linalg.lstsq", ""
    ),  # aten.linalg_lstsq.default - couldn't find symbolic meta function/decomposition
    xfail(
        "linalg.lstsq", "grad_oriented"
    ),  # aten.linalg_lstsq.default - couldn't find symbolic meta funct...
    xfail(
        "linalg.lu_solve", ""
    ),  # aten.linalg_lu_solve.default - couldn't find symbolic meta function/deco...
    skip(
        "nn.functional.batch_norm", ""
    ),  # '0 is not tracked with proxy for <torch.fx.experimental.proxy_te..
    xfail(
        "nn.functional.ctc_loss", ""
    ),  # aten._ctc_loss.default - DynamicOutputShapeException (list lengths)
    xfail(
        "nn.functional.fractional_max_pool3d", ""
    ),  # rand() received an invalid combination of arguments - g...
    decorate(
        "linalg.householder_product",
        decorator=unittest.skipIf(IS_MACOS and IS_X86, "flaky"),
    ),
}


_aot_autograd_ops = [op for op in op_db + hop_db if op.supports_autograd]


def _test_aot_autograd_helper(
    self,
    device,
    dtype,
    op,
    dynamic=False,
    disable_functionalization=False,
):
    # aot_autograd_check is able to check data specialization by
    # randomizing the inputs. Here's a list of ops that really do not
    # like random inputs for which we want to disable that.
    cant_check_data_specialization = set(
        {
            "nn.functional.max_unpool1d",
            "nn.functional.max_unpool2d",
            "nn.functional.max_unpool3d",
        }
    )
    try_check_data_specialization = op.name not in cant_check_data_specialization

    sample_inputs_itr = op.sample_inputs(device, dtype, requires_grad=True)
    for sample_input in sample_inputs_itr:
        t_args = [sample_input.input] + list(sample_input.args)
        t_kwargs = sample_input.kwargs
        try:
            aot_autograd_check(
                op.op,
                t_args,
                t_kwargs,
                dynamic,
                self.assertRaisesRegex,
                self.assertEqual,
                check_gradients=True,
                try_check_data_specialization=try_check_data_specialization,
                skip_correctness_check=op.skip_correctness_check_compile_vs_eager,
                disable_functionalization=disable_functionalization,
            )
        except DynamicOutputShapeException:
            self.skipTest("Dynamic output shape operation in trace")
        except GuardOnDataDependentSymNode:
            # Carveout for getitem; I don't want to xfail the entire test
            # because that will reject known to be good tests see
            # https://github.com/pytorch/pytorch/issues/94705
            if op.name == "__getitem__":
                self.skipTest("Dynamic output shape operation in trace")
            else:
                raise


def _test_aot_autograd_module_helper(
    self, device, dtype, training, module_info, *, dynamic=False
):
    module_cls = module_info.module_cls
    module_inputs = module_info.module_inputs_func(
        module_info, device=device, dtype=dtype, requires_grad=True, training=training
    )
    for module_input in module_inputs:
        if module_input.forward_input is None:
            continue

        args, kwargs = (
            module_input.constructor_input.args,
            module_input.constructor_input.kwargs,
        )
        m = module_cls(*args, **kwargs)
        m.to(device).to(dtype)
        m.train(training)

        # Lazy modules need to see an input first to initialize params.
        args, kwargs = (
            module_input.forward_input.args,
            module_input.forward_input.kwargs,
        )
        flat_args, args_spec = pytree.tree_flatten((args, kwargs))

        # PackedSequence is only used for RNNs. It might be possible to fake-ify if they're pytrees but
        # torchdynamo already doesn't support RNNs
        if any(tuple(isinstance(flat_arg, PackedSequence) for flat_arg in flat_args)):
            continue

        if issubclass(module_info.module_cls, torch.nn.modules.lazy.LazyModuleMixin):
            with torch.no_grad():
                m(*args, **kwargs)

        sentinel_val = -42
        is_tensor_spec = [
            sentinel_val if isinstance(arg, torch.Tensor) else arg for arg in flat_args
        ]
        args = [arg for arg in flat_args if isinstance(arg, torch.Tensor)]

        def f(params_buffers_args):
            named_params, named_buffers, args = params_buffers_args
            cur_flat_args = list(is_tensor_spec)
            args = iter(args)
            for idx, v in enumerate(cur_flat_args):
                if v == sentinel_val:
                    cur_flat_args[idx] = next(args)
            c_args, c_kwargs = pytree.tree_unflatten(cur_flat_args, args_spec)
            params_and_buffers = {**named_params, **named_buffers}
            return torch.func.functional_call(m, params_and_buffers, c_args, c_kwargs)

        named_params = dict(m.named_parameters(remove_duplicate=False))
        named_buffers = dict(m.named_buffers(remove_duplicate=False))
        num_params_buffers = len(named_params) + len(named_buffers)
        compiled_f = aot_function(
            f, nop, num_params_buffers=num_params_buffers, dynamic=dynamic
        )
        params_buffers_args = [named_params, named_buffers, args]
        _test_aot_autograd_forwards_backwards_helper(
            f,
            compiled_f,
            params_buffers_args,
            self.assertRaisesRegex,
            self.assertEqual,
            True,
        )


class TestEagerFusionOpInfo(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    @ops(_aot_autograd_ops, allowed_dtypes=(torch.float,))
    @skipOps(aot_autograd_failures)
    def test_aot_autograd_exhaustive(self, device, dtype, op):
        _test_aot_autograd_helper(self, device, dtype, op)

    @ops(_aot_autograd_ops, allowed_dtypes=(torch.float,))
    @patch("functorch.compile.config.debug_assert", True)
    @skipOps(
        aot_autograd_failures | symbolic_aot_autograd_failures,
    )
    def test_aot_autograd_symbolic_exhaustive(self, device, dtype, op):
        _test_aot_autograd_helper(self, device, dtype, op, dynamic=True)

    @ops(_aot_autograd_ops, allowed_dtypes=(torch.float,))
    @skipOps(
        aot_autograd_failures,
    )
    def test_aot_autograd_disable_functionalization_exhaustive(self, device, dtype, op):
        _test_aot_autograd_helper(
            self, device, dtype, op, disable_functionalization=True
        )

    @ops(_aot_autograd_ops, allowed_dtypes=(torch.float,))
    @patch("functorch.compile.config.debug_assert", True)
    @skipOps(
        aot_autograd_failures | symbolic_aot_autograd_failures,
    )
    def test_aot_autograd_disable_functionalization_symbolic_exhaustive(
        self, device, dtype, op
    ):
        _test_aot_autograd_helper(
            self,
            device,
            dtype,
            op,
            dynamic=True,
            disable_functionalization=True,
        )


aot_autograd_module_failures = set(
    {
        torch.nn.CTCLoss,  # torch._subclasses.fake_tensor.DynamicOutputShapeException: aten._ctc_loss.default
        torch.nn.GaussianNLLLoss,  # RuntimeError: It appears that you're trying to get value out
        # of a tracing tensor with aten._local_scalar_dense.default -
        # erroring out! It's likely that this is caused by data-dependent
        # control flow or similar.
        torch.nn.TransformerEncoder,  # DataDependentOutputException: aten.eq compares a mask input
        # to a causal mask tensor, to see if Boolean is_causal should be set
        # for TransformerEncoder layers, MHA and sdp custom kernels
        torch.nn.Transformer,  # DataDependentOutputException: aten.equal compares a mask input
        # to a causal mask tensor, to see if Boolean is_causal should be set
        # for TransformerEncoder layers, MHA and sdp custom kernels
        # (this bubbles up to Transformer)
    }
)

symbolic_aot_autograd_module_failures = {
    torch.nn.Transformer,  # DataDependentOutputException: aten.equal compares a mask input to a mask producing a bool
    torch.nn.TransformerEncoder,  # DataDependentOutputException: aten.equal compares a mask input to a mask producing a bool
    torch.nn.GaussianNLLLoss,  # NotImplementedError: local_scalar_dense/item NYI for torch.bool
    torch.nn.FractionalMaxPool3d,  # int() argument must be a string, a bytes-like object or a number, not 'SymFloat'
}


class TestEagerFusionModuleInfo(AOTTestCase):
    hw_classification = HardwareClassification.GENERIC

    @modules(module_db, allowed_dtypes=(torch.float,))
    @decorateForModules(unittest.expectedFailure, aot_autograd_module_failures)
    def test_aot_autograd_module_exhaustive(self, device, dtype, training, module_info):
        _test_aot_autograd_module_helper(self, device, dtype, training, module_info)

    @modules(module_db, allowed_dtypes=(torch.float,))
    @decorateForModules(
        unittest.expectedFailure,
        aot_autograd_module_failures | symbolic_aot_autograd_module_failures,
    )
    def test_aot_autograd_symbolic_module_exhaustive(
        self, device, dtype, training, module_info
    ):
        _test_aot_autograd_module_helper(
            self, device, dtype, training, module_info, dynamic=True
        )


def inherit_device_tests(cls):
    """
    Copy inherited device-generic tests into the decorated class' own __dict__.

    instantiate_device_type_tests() only looks at generic_test_class.__dict__, so a
    subclass that adds no tests of its own would otherwise be instantiated empty.
    """
    for name in dir(cls):
        if name.startswith("test") and name not in cls.__dict__:
            setattr(cls, name, getattr(cls, name))
    return cls


class _AOTAutogradDynamoMixin:
    """
    Runs dynamo first to get a graph module, then runs aot_autograd on it.
    """

    def assertExpectedInline(self, *args, **kwargs):
        # These will have different outputs because dynamo returns a different graph module
        # But we don't really care about that assertion when testing with dynamo,
        # only that the outputs match, etc.
        pass

    def make_compiler(self, graph_cell):
        return make_boxed_compiler(partial(extract_graph, graph_cell=graph_cell))

    # Compiler to passes to dynamo
    def run_autograd(
        self,
        f: Callable,
        fw_graph_cell: list[Callable | None],
        decompositions: dict | None,
        keep_input_mutations: bool,
        dynamic: bool,
    ):
        """
        Runs dynamo and aot_autograd with the specified settings
        """

        def dynamo_compiler(gm, inputs, **kwargs):
            result = aot_module_simplified(
                gm,
                inputs,
                fw_compiler=self.make_compiler(fw_graph_cell),
                bw_compiler=self.make_compiler([None]),
                decompositions=decompositions,
                keep_inference_input_mutations=keep_input_mutations,
                # Dynamic is calculated from whether the inputs have fake tensors
            )
            return result

        def torch_compile_wrapper(*args, **kwargs):
            torch._dynamo.reset()
            fn = torch.compile(f, backend=dynamo_compiler)
            try:
                result = fn(*args, **kwargs)
            except torch._dynamo.exc.BackendCompilerFailed as e:
                # So that assertRaises works properly
                raise e.inner_exception from e
            return result

        return torch_compile_wrapper


@xfail_inherited_tests(
    [
        "test_set__and_data_mutation_bad",
    ]
)
class TestAOTAutogradWithDynamo(_AOTAutogradDynamoMixin, TestAOTAutograd):
    """
    These are the same as TestAOTAutograd tests, but we run dynamo first to get a graph module.
    """

    hw_classification = HardwareClassification.GENERIC

    def test_inputs_overlapping_unsqueeze_with_mutation(self):
        def f(x, y):
            x.add_(1)
            y.add_(1)
            return x

        def run(f):
            base = torch.ones(10)
            inputs = [base.unsqueeze(0), base.unsqueeze(0)]
            return f(*inputs)

        optf = torch.compile(backend="aot_eager", dynamic=True)(f)

        out = run(f)
        optout = run(optf)

        self.assertEqual(out, optout)

    def test_inputs_overlapping_with_mutation_guard_base(self):
        def f(x, y):
            x.add_(1)
            y.add_(1)
            return x

        def run(f):
            base = torch.ones(10)
            inputs = [base[1:], base[1:]]
            return f(*inputs)

        optf = torch.compile(backend="aot_eager", dynamic=True)(f)

        out = run(f)
        optout = run(optf)

        self.assertEqual(out, optout)

    def test_lift_after_factory(self):
        def f(low, high, size):
            y = torch.randint(low=low, high=high, size=size)
            return torch.ops.aten.lift.default(y)

        torch.manual_seed(0)
        out = f(0, 100, [2, 3])
        torch.manual_seed(0)
        opt_out = torch.compile(f, backend="aot_eager", fullgraph=True)(0, 100, [2, 3])

        self.assertEqual(out, opt_out)

    def test_mutations_in_bw_detached_from_tangent(self):
        class AF(torch.autograd.Function):
            @staticmethod
            def forward(ctx, dummy, inplace_tensor):
                ctx.inplace_tensor = inplace_tensor
                return dummy.clone()

            @staticmethod
            def backward(ctx, grad_output):
                inplace_tensor = ctx.inplace_tensor
                gradient_attachment = grad_output * 0 + 1
                inplace_tensor.add_(1 * gradient_attachment)
                return grad_output, None, None

        def fn(dummy, inplace_tensor):
            return AF.apply(dummy, inplace_tensor)

        def _inps():
            dummy = torch.zeros((2,), requires_grad=True)
            inplace_tensor = torch.zeros((2,), requires_grad=False)
            return dummy, inplace_tensor

        inps = _inps()
        out = fn(*inps)
        ref_inps_after_fw = [x.clone().detach() for x in inps]
        out.sum().backward()
        ref_inps_after_bw = [x.clone().detach() for x in inps]

        inps = _inps()
        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(*inps)
        inps_after_fw = [x.clone().detach() for x in inps]
        out.sum().backward()
        inps_after_bw = [x.clone().detach() for x in inps]

        self.assertEqual(ref_inps_after_fw, inps_after_fw)
        self.assertEqual(ref_inps_after_bw, inps_after_bw)

    def test_mutations_in_bw_requires_grad_input(self):
        # Inplace mutation of a requires_grad=True forward input during the
        # backward pass should not trigger the check_inplace error
        class AF(torch.autograd.Function):
            @staticmethod
            def forward(ctx, dummy, inplace_tensor):
                ctx.save_for_backward(inplace_tensor)
                return dummy.clone()

            @staticmethod
            def backward(ctx, grad_output):
                (inplace_tensor,) = ctx.saved_tensors
                inplace_tensor.mul_(2.0)
                return grad_output, None

        def fn(dummy, inplace_tensor):
            return AF.apply(dummy, inplace_tensor)

        def _inps():
            dummy = torch.zeros((2,), requires_grad=True)
            # requires_grad=True is what triggered the bug
            inplace_tensor = torch.ones((2,), requires_grad=True)
            return dummy, inplace_tensor

        inps = _inps()
        out = fn(*inps)
        ref_inps_after_fw = [x.clone().detach() for x in inps]
        out.sum().backward()
        ref_inps_after_bw = [x.clone().detach() for x in inps]

        inps = _inps()
        out = torch.compile(fn, backend="aot_eager", fullgraph=True)(*inps)
        inps_after_fw = [x.clone().detach() for x in inps]
        out.sum().backward()
        inps_after_bw = [x.clone().detach() for x in inps]

        self.assertEqual(ref_inps_after_fw, inps_after_fw)
        self.assertEqual(ref_inps_after_bw, inps_after_bw)

    def test_mutation_of_input_in_fw_and_bw(self):
        class AF(torch.autograd.Function):
            @staticmethod
            def forward(ctx, dummy, inplace_tensor):
                inplace_tensor.add_(1)

                ctx.inplace_tensor = inplace_tensor
                return dummy.clone()

            @staticmethod
            def backward(ctx, grad_output):
                inplace_tensor = ctx.inplace_tensor
                inplace_tensor.add_(1)
                return grad_output, None, None

        def fn(dummy, inplace_tensor):
            return AF.apply(dummy, inplace_tensor)

        def inps():
            dummy = torch.randn((2,), requires_grad=True)
            inplace_tensor = torch.zeros((2,), requires_grad=False)
            return dummy, inplace_tensor

        def sc_inps():
            dummy = TwoTensor(
                torch.randn((2,), requires_grad=True),
                torch.randn((2,), requires_grad=True),
            )
            inplace_tensor = TwoTensor(
                torch.zeros((2,), requires_grad=False),
                torch.zeros((2,), requires_grad=False),
            )
            return dummy, inplace_tensor

        for _inps in [inps, sc_inps]:
            dummy, inplace = _inps()
            y = fn(dummy, inplace)
            ref0 = inplace.clone().detach()
            y.sum().backward()
            ref = inplace.clone().detach()

            dummy, inplace = _inps()
            y = torch.compile(fn, backend="aot_eager", fullgraph=True)(dummy, inplace)
            self.assertEqual(ref0, inplace)
            y.sum().backward()
            self.assertEqual(ref, inplace)


@inherit_device_tests
class TestAOTAutogradDeviceWithDynamo(_AOTAutogradDynamoMixin, TestAOTAutogradDevice):
    """
    These are the same as TestAOTAutogradDevice tests, but we run dynamo first to get a graph module.
    """

    hw_classification = HardwareClassification.ACCELERATOR


class MockFXGraphCache:
    """
    In memory version of FXGraphCache so we can isolate testing for FXGraphCache
    """

    def __init__(self) -> None:
        self.cache = {}

    def save(self, key, gm):
        self.cache[key] = gm

    def load(self, gm, inputs):
        key, _ = compiled_fx_graph_hash(gm, inputs, {}, [])
        if key not in self.cache:
            self.cache[key] = gm
        gm, _ = self.load_with_key(key, [], inputs, None, None, None, None, None)
        return gm

    def load_with_key(
        self,
        key,
        debug_lines,
        inputs,
        local,
        remote_cache,
        is_backward,
        constants,
        evaluate_guards,
        fx_kwargs=None,
    ):
        gm = self.cache.get(key)
        if gm is not None:
            gm = make_boxed_func(gm)
            gm = MockFXGraphCacheOutput(gm)
            gm._fx_graph_cache_key = key  # (cache_key, debug lines)
            gm._fx_graph_cache_debug_lines = []
            gm._time_taken_ns = 0
        return gm, {}


# The following tests fail in strict caching mode (i.e. they bypass or
# cache miss instead of cache hitting).
FAILING_CACHE_TESTS = (
    # Not a bypass: effect tokens fail under the cache, even without aliased
    # inputs.
    "test_input_mutation_aliases_other_input_effect_tokens",
)


class _AOTAutogradCacheMixin(_AOTAutogradDynamoMixin):
    """
    In memory version of FXGraphCache so we can isolate testing for FXGraphCache
    """

    def make_compiler(self, fw_graph_cell):
        mock_inductor_cache = self.inductor_cache

        def compiler(gm, example_inputs):
            nonlocal mock_inductor_cache, fw_graph_cell
            result = mock_inductor_cache.load(gm, example_inputs)
            fw_graph_cell[0] = gm
            return result

        compiler = SerializableAOTDispatchCompiler(MockFXGraphCacheOutput, compiler)
        return compiler

    def run_autograd(
        self,
        f: Callable,
        fw_graph_cell: list[Callable | None],
        decompositions: dict | None,
        keep_input_mutations: bool,
        dynamic: bool,
    ):
        return super().run_autograd(
            f,
            fw_graph_cell,
            decompositions,
            keep_input_mutations,
            dynamic,
        )

    @torch._functorch.config.patch(
        {
            "enable_autograd_cache": True,
            "strict_autograd_cache": True,
        }
    )
    @torch._inductor.config.patch("fx_graph_cache", True)
    def verify_aot_autograd(
        self,
        f,
        inp_: Callable | list[Any],
        *,
        test_mutation: bool = False,
        check_output: Callable[[Any, list[Any]], None] | None = None,
        keep_inp_mutations: bool = False,
        decompositions: dict | None = None,
        dynamic: bool = False,
        # Only active when inp_ is Callable.
        # TODO: probably consolidate all tests to make inp a Callable.
        make_inputs_subclasses: bool = False,
    ):
        self.inductor_cache = MockFXGraphCache()
        mock_fx_graph_cache = patch(
            "torch._inductor.codecache.FxGraphCache.load_with_key",
            new=self.inductor_cache.load_with_key,
        )
        # fresh_cache() rather than AOTAutogradCache.clear(): clear() rmtree's the
        # cache root shared by every process of this user, so under a parallel
        # runner it deletes entries other workers are mid-read/mid-write on.
        with fresh_cache(), mock_fx_graph_cache:
            return super().verify_aot_autograd(
                f,
                inp_,
                test_mutation=test_mutation,
                check_output=check_output,
                keep_inp_mutations=keep_inp_mutations,
                decompositions=decompositions,
                dynamic=dynamic,
                make_inputs_subclasses=make_inputs_subclasses,
            )


@xfail_inherited_tests(FAILING_CACHE_TESTS)
class TestAOTAutogradWithCache(_AOTAutogradCacheMixin, TestAOTAutogradWithDynamo):
    """
    In memory version of FXGraphCache so we can isolate testing for FXGraphCache
    """

    hw_classification = HardwareClassification.GENERIC

    # Cannot be xfailed because it causes undefined behavior under ASAN.
    @unittest.skip("Skipping because it fails in strict cache mode")
    def test_input_mutation_false_aliasing(self):
        # This test is disabled because it fails in strict cache mode
        # But also can't be xfailed because it causes undefined behavior for
        # ASAN
        self.skipTest("Skipping because it fails in strict cache mode")


@inherit_device_tests
class TestAOTAutogradDeviceWithCache(
    _AOTAutogradCacheMixin, TestAOTAutogradDeviceWithDynamo
):
    """
    In memory version of FXGraphCache so we can isolate testing for FXGraphCache
    """

    hw_classification = HardwareClassification.ACCELERATOR


instantiate_parametrized_tests(TestAOTAutograd)
instantiate_parametrized_tests(TestAOTAutocastStates)
instantiate_device_type_tests(
    TestAOTAutogradDevice, globals(), only_for=("cpu", "cuda", "xpu"), allow_xpu=True
)
instantiate_device_type_tests(
    TestAOTAutogradDeviceWithDynamo,
    globals(),
    only_for=("cpu", "cuda", "xpu"),
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestAOTAutogradDeviceWithCache,
    globals(),
    only_for=("cpu", "cuda", "xpu"),
    allow_xpu=True,
)

instantiate_parametrized_tests(TestPartitioning)
instantiate_device_type_tests(TestPartitioningDevice, globals(), allow_xpu=True)

instantiate_parametrized_tests(TestAOTModuleSimplified)
instantiate_device_type_tests(
    TestAOTModuleSimplifiedDevice,
    globals(),
    only_for=("cpu", "cuda", "xpu"),
    allow_xpu=True,
)

instantiate_parametrized_tests(TestCompiledGraphWrapper)
instantiate_device_type_tests(
    TestCompiledGraphWrapperDeviceType, globals(), only_for=("cpu", "cuda")
)
instantiate_device_type_tests(TestEagerFusionOpInfo, globals(), only_for="cpu")
instantiate_device_type_tests(TestEagerFusionModuleInfo, globals(), only_for="cpu")


if __name__ == "__main__":
    run_tests()
