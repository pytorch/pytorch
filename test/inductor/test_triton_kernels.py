# Owner(s): ["module: inductor"]
# ruff: noqa: F841
# flake8: noqa: E731
# Skip do not assign a lambda expression, use a def
import contextlib
import dataclasses
import functools
import inspect
import io
import json
import logging
import math
import os
import subprocess
import sys
import threading
import unittest
from typing import NamedTuple
from unittest import mock

import torch
import torch._dynamo.testing
import torch._inductor.test_case
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch._C import DispatchKey
from torch._dynamo import config as dynamo_config
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import ReinplaceCounters, ReInplaceTrigger
from torch._higher_order_ops.reinplace_trigger import TRIGGER_DSLS
from torch._higher_order_ops.triton_kernel_wrap import (
    generate_ttir,
    kernel_side_table,
    maybe_unpack_host_tma_descriptor,
    triton_kernel_wrapper_functional,
    triton_kernel_wrapper_mutation,
)
from torch._higher_order_ops.user_kernel_hop import (
    _user_kernel_hops,
    functional_hop_dense,
    functional_hop_fake,
    get_user_kernel_hop_info,
    is_user_kernel_functional_hop,
    is_user_kernel_mutation_hop,
    register_user_kernel_hop,
    register_user_kernel_hop_dispatch,
    trace_user_kernel_wrapper,
    user_kernel_hop_infos,
    UserKernelHOPInfo,
    UserKernelWrapperHOP,
)
from torch._higher_order_ops.utils import register_fake
from torch._inductor import config as inductor_config, ir, lowering, metrics
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import UserDefinedTritonKernel
from torch._inductor.pattern_matcher import (
    CallFunctionVarArgs,
    PatternMatcherPass,
    register_graph_pattern,
)
from torch._inductor.utils import (
    fresh_cache,
    run_and_get_code,
    run_and_get_graph_lowering,
    run_and_get_kernels,
    triton_version_uses_attrs_dict,
)
from torch._library import capture_triton
from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode
from torch.testing import FileCheck
from torch.testing._internal import common_utils
from torch.testing._internal.common_cuda import SM90OrLater
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import parametrize
from torch.testing._internal.inductor_utils import (
    get_func_call,
    GPU_TYPE,
    HAS_CPU,
    HAS_CUDA_AND_TRITON,
    HAS_GPU,
    HAS_GPU_AND_TRITON,
    HAS_XPU_AND_TRITON,
    requires_block_ptr,
    TRITON_HAS_CPU,
)
from torch.testing._internal.logging_utils import log_settings, logs_to_string

# Defines all the kernels for tests
from torch.testing._internal.triton_utils import *  # noqa: F403
from torch.utils._triton import (
    has_triton_cuda_tma_device,
    has_triton_experimental_host_tma,
    has_triton_package,
    has_triton_tensor_descriptor_host_tma,
)


# Module-level NamedTuple for CPU unit tests of #192288 (no GPU/triton needed).
class ModuleLevelStrides(NamedTuple):
    batch: int
    token: int


requires_cuda_tma = unittest.skipIf(
    GPU_TYPE == "cuda" and not has_triton_cuda_tma_device(),
    "requires CUDA TMA device support",
)


@contextlib.contextmanager
def _dump_launch_params(value: str):
    launch_params_file = f"{os.path.abspath(sys.argv[0])}.launch_params"
    if value == "1" and os.path.exists(launch_params_file):
        os.remove(launch_params_file)
    with mock.patch.dict(os.environ, {"TORCHINDUCTOR_DUMP_LAUNCH_PARAMS": value}):
        try:
            yield
        finally:
            if value == "1" and os.path.exists(launch_params_file):
                os.remove(launch_params_file)


if HAS_GPU:
    import triton
    import triton as alias_triton
    import triton.language as alias_tl
    from triton import language as tl

    from torch.library import fusible_store

    if HAS_CUDA_AND_TRITON:
        try:
            from triton.language.extra import libdevice as alias_libdevice
            from triton.language.extra.libdevice import (  # @manual
                fast_dividef,
                fast_dividef as my_fast_dividef,
            )
        except ImportError:
            from triton.language.extra.cuda import libdevice as alias_libdevice
            from triton.language.extra.cuda.libdevice import (  # @manual
                fast_dividef,
                fast_dividef as my_fast_dividef,
            )
    elif HAS_XPU_AND_TRITON:
        from triton.language.extra.intel import libdevice as alias_libdevice
        from triton.language.extra.intel.libdevice import (  # @manual
            fast_dividef,
            fast_dividef as my_fast_dividef,
        )

    def _triton_get_ast_equal_to_str(params):
        try:
            from triton.backends.compiler import AttrsDescriptor  # noqa: F401

            return f"'tt.equal_to': {params}"
        except ImportError:
            return f"equal_to_1={params}"

    # Define shared triton constants here.
    CONSTANT_C: tl.constexpr = tl.constexpr(4)
    STRING_CONSTANT_C: tl.constexpr = tl.constexpr("CONSTANT_C")
    BOOL_CONSTANT_C: tl.constexpr = tl.constexpr(True)
    FLOAT_CONSTANT_C = tl.constexpr(3.14)  # intentionally un-annotated
    # Compute at module level to avoid dynamo tracing issue with
    # torch.backends.cuda.matmul.fp32_precision getter
    USE_TF32 = torch.backends.cuda.matmul.fp32_precision == "tf32"

    if hasattr(triton, "constexpr_function"):
        # Helper functions for triton kernels must be in globals.
        @triton.constexpr_function
        def log2(n):
            return len(bin(n)) - 3

        _get_int_dtype_test = triton.constexpr_function(tl.core.get_int_dtype)

        @triton.jit
        def _dtype_helper_test(x):
            idtype = _get_int_dtype_test(
                bitwidth=x.dtype.primitive_bitwidth, signed=True
            )
            return x.to(idtype, bitcast=True)

    # Module-level NamedTuple + kernel for #192288 (avoid local classes so FX
    # graph cache can pickle the cache key).
    class MatrixStrides(NamedTuple):
        batch: int
        token: int

    @triton.jit
    def copy_first_row_namedtuple_kernel(
        x_ptr,
        out_ptr,
        N: tl.constexpr,
        X_STRIDES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK)
        values = tl.load(
            x_ptr + 0 * X_STRIDES.batch + offsets * X_STRIDES.token,
            mask=offsets < N,
        )
        tl.store(out_ptr + offsets, values, mask=offsets < N)

    # Kernel with dunder name for name-mangling regression test (issue #170398).
    @triton.jit
    def __dunder_add_kernel(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    @triton.jit
    def _add_kernel_with_interleaved_tma_args(
        in_desc_ptr0,
        scale_ptr,
        in_desc_ptr1,
        bias_ptr,
        out_desc_ptr,
        BLOCK_SIZE_X: "tl.constexpr",
        BLOCK_SIZE_Y: "tl.constexpr",
    ):
        pid_x = tl.program_id(axis=0)
        pid_y = tl.program_id(axis=1)
        offsets = [pid_x * BLOCK_SIZE_X, pid_y * BLOCK_SIZE_Y]
        x = tl.load_tensor_descriptor(in_desc_ptr0, offsets)
        scale = tl.load(scale_ptr)
        y = tl.load_tensor_descriptor(in_desc_ptr1, offsets)
        bias = tl.load(bias_ptr)
        tl.store_tensor_descriptor(out_desc_ptr, offsets, x * scale + y + bias)

    def _get_backend_options_kernel(*, with_enable_fp_fusion):
        # These kernels are intentionally illustrative. `enable_fp_fusion` is a
        # real backend option name, but the branch below only makes the kwarg's
        # kernel-argument binding observable; it is not modeling the compiler
        # option's normal optimization behavior.
        if with_enable_fp_fusion:

            @triton.jit
            def add_kernel(
                in_ptr0,
                in_ptr1,
                out_ptr,
                n_elements,
                BLOCK_SIZE: "tl.constexpr",
                enable_fp_fusion: "tl.constexpr",
            ):
                pid = tl.program_id(axis=0)
                block_start = pid * BLOCK_SIZE
                offsets = block_start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_elements
                x = tl.load(in_ptr0 + offsets, mask=mask)
                y = tl.load(in_ptr1 + offsets, mask=mask)
                if enable_fp_fusion:
                    result = x + y
                else:
                    result = x * y
                tl.store(out_ptr + offsets, result, mask=mask)

        else:

            @triton.jit
            def add_kernel(
                in_ptr0,
                in_ptr1,
                out_ptr,
                n_elements,
                BLOCK_SIZE: "tl.constexpr",
            ):
                pid = tl.program_id(axis=0)
                block_start = pid * BLOCK_SIZE
                offsets = block_start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_elements
                x = tl.load(in_ptr0 + offsets, mask=mask)
                y = tl.load(in_ptr1 + offsets, mask=mask)
                tl.store(out_ptr + offsets, x + y, mask=mask)

        return add_kernel

    def _get_backend_options_fn(add_kernel, **launch_kwargs):
        def f(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](
                x,
                y,
                output,
                n_elements,
                **launch_kwargs,
            )
            return output

        return f


class _ScaleKernelWrapper(UserKernelWrapperHOP):
    def __call__(self, /, *args, **kwargs):
        return super().__call__(*args, **kwargs)


# A second user-kernel DSL for the DSL-agnostic passes, built with the helpers that
# Triton's HOP pair uses. Its kernel writes kwargs["x"] * scale into kwargs["out"].
scale_kernel_wrapper_mutation = _ScaleKernelWrapper("scale_kernel_wrapper_mutation")
scale_kernel_wrapper_functional = _ScaleKernelWrapper("scale_kernel_wrapper_functional")


@scale_kernel_wrapper_mutation.py_impl(DispatchKey.CompositeExplicitAutograd)
def scale_kernel_wrapper_mutation_dense(*, scale, kwargs):
    kwargs["out"].copy_(kwargs["x"] * scale)


@register_fake(scale_kernel_wrapper_mutation, skip_cache=True)
def scale_kernel_wrapper_mutation_fake(*, scale, kwargs):
    return None


@scale_kernel_wrapper_mutation.py_impl(ProxyTorchDispatchMode)
def scale_kernel_wrapper_mutation_proxy(mode, **kwargs):
    return trace_user_kernel_wrapper(mode, scale_kernel_wrapper_mutation, kwargs)


@scale_kernel_wrapper_functional.py_impl(DispatchKey.CompositeExplicitAutograd)
def scale_kernel_wrapper_functional_dense(
    *, scale, kwargs, tensors_to_clone, tensor_bases=None
):
    return functional_hop_dense(
        scale_kernel_wrapper_mutation,
        hop_kwargs={"scale": scale},
        kwargs=kwargs,
        tensors_to_clone=tensors_to_clone,
        tensor_bases=tensor_bases,
    )


@register_fake(scale_kernel_wrapper_functional, skip_cache=True)
def scale_kernel_wrapper_functional_fake(
    *, scale, kwargs, tensors_to_clone, tensor_bases=None
):
    return functional_hop_fake(
        kwargs=kwargs, tensors_to_clone=tensors_to_clone, tensor_bases=tensor_bases
    )


@scale_kernel_wrapper_functional.py_impl(ProxyTorchDispatchMode)
def scale_kernel_wrapper_functional_proxy(mode, **kwargs):
    return trace_user_kernel_wrapper(mode, scale_kernel_wrapper_functional, kwargs)


register_user_kernel_hop_dispatch(
    scale_kernel_wrapper_mutation, scale_kernel_wrapper_functional
)

# Has no CompositeExplicitAutograd py_impl, so it cannot be registered.
scale_kernel_wrapper_no_dense = _ScaleKernelWrapper("scale_kernel_wrapper_no_dense")

# Registered only while a test that uses it runs.
scale_kernel_hop_info = UserKernelHOPInfo(
    dsl="scale",
    mutation=scale_kernel_wrapper_mutation,
    functional=scale_kernel_wrapper_functional,
    get_mutated_tensors=lambda hop_kwargs, kwargs: ["out"],
    get_kernel_name=lambda hop_kwargs: "scale_kernel",
    get_layout_constraint=lambda: "needs_fixed_stride_order",
    reinplace_trigger=ReInplaceTrigger.USER_KERNEL_OPS,
    serializable=False,
)

# Another HOP pair, which test_user_kernel_hop_registry only registers.
other_kernel_wrapper_mutation = _ScaleKernelWrapper("other_kernel_wrapper_mutation")
other_kernel_wrapper_functional = _ScaleKernelWrapper("other_kernel_wrapper_functional")


@other_kernel_wrapper_functional.py_impl(DispatchKey.CompositeExplicitAutograd)
def other_kernel_wrapper_functional_dense(
    *, kwargs, tensors_to_clone, tensor_bases=None
):
    return functional_hop_dense(
        other_kernel_wrapper_mutation,
        hop_kwargs={},
        kwargs=kwargs,
        tensors_to_clone=tensors_to_clone,
        tensor_bases=tensor_bases,
    )


class KernelTests(torch._inductor.test_case.TestCase):
    def _kernel_launched_in_code(self, kernel_name: str, code: str) -> bool:
        if inductor_config.cpp_wrapper:
            return f"launchKernel({kernel_name}" in code
        return f"{kernel_name}.run(" in code

    def test_codegen_namedtuple_defs_for_triton_meta(self):
        # NamedTuple constexpr values stringify as TypeName(...); the generated
        # Triton module must define those types so triton_meta={...!r} can eval.
        # See https://github.com/pytorch/pytorch/issues/192288
        import pickle

        from torch._inductor.codegen.wrapper import codegen_namedtuple_defs
        from torch._inductor.runtime.namedtuple_helpers import namedtuple_type
        from torch._inductor.utils import (
            sanitize_constexpr_for_repr as _sanitize_for_repr,
        )

        class LocalStrides(NamedTuple):
            batch: int
            token: int

        class Nested(NamedTuple):
            outer: int
            strides: LocalStrides

        strides = _sanitize_for_repr(LocalStrides(batch=8, token=1))
        strides_type = namedtuple_type("LocalStrides", ("batch", "token"))
        strides_alias = strides_type.__qualname__
        defs = codegen_namedtuple_defs({"X_STRIDES": strides})
        self.assertIn(
            "from torch._inductor.runtime.namedtuple_helpers import namedtuple_type",
            defs,
        )
        self.assertIn(
            f"{strides_alias} = namedtuple_type('LocalStrides', ('batch', 'token'))",
            defs,
        )
        # Never import the user's defining module (remote cache / non-importable).
        self.assertNotIn("import LocalStrides", defs)
        self.assertNotIn("collections.namedtuple", defs)

        # Round-trip: defs + repr(value) must eval without the original type.
        ns: dict = {}
        exec(defs, ns)
        reconstructed = eval(repr(strides), ns)
        self.assertEqual(reconstructed.batch, 8)
        self.assertEqual(reconstructed.token, 1)
        self.assertEqual(reconstructed[0], 8)
        self.assertIsInstance(reconstructed, tuple)

        # Reconstructed instances must pickle (compile-worker return path).
        pickled = pickle.loads(pickle.dumps(reconstructed))
        self.assertEqual(pickled.batch, 8)
        self.assertEqual(pickled.token, 1)
        self.assertIs(
            type(pickled),
            namedtuple_type("LocalStrides", ("batch", "token")),
        )

        nested = _sanitize_for_repr(Nested(outer=2, strides=strides))
        nested_defs = codegen_namedtuple_defs({"X": nested})
        self.assertIn(
            f"{strides_alias} = namedtuple_type('LocalStrides', ('batch', 'token'))",
            nested_defs,
        )
        self.assertIn(
            f"{type(nested).__qualname__} = namedtuple_type('Nested', ('outer', 'strides'))",
            nested_defs,
        )
        exec(nested_defs, ns)
        self.assertEqual(eval(repr(nested), ns), nested)

        # Plain tuples need no defs (already self-contained under ``repr``).
        self.assertEqual(codegen_namedtuple_defs({"t": (8, 1)}), "")

        # Same __name__ + same fields: emit once (structurally interchangeable).
        import collections

        DupA = collections.namedtuple("DupStrides", ["batch", "token"])
        DupB = collections.namedtuple("DupStrides", ["batch", "token"])
        dup_defs = codegen_namedtuple_defs(
            {
                "a": DupA(batch=1, token=2),
                "b": DupB(batch=3, token=4),
            }
        )
        self.assertEqual(dup_defs.count(" = namedtuple_type"), 1)

        # Same __name__ + different fields: use distinct structural aliases.
        Conflict = collections.namedtuple("DupStrides", ["token", "batch"])
        values = _sanitize_for_repr(
            {"a": DupA(batch=1, token=2), "b": Conflict(token=3, batch=4)}
        )
        conflict_defs = codegen_namedtuple_defs(values)
        self.assertEqual(conflict_defs.count(" = namedtuple_type"), 2)
        exec(conflict_defs, ns)
        rebuilt = eval(repr(values), ns)
        self.assertEqual(rebuilt["a"].batch, 1)
        self.assertEqual(rebuilt["b"].batch, 4)

        # Module-level NamedTuple also uses namedtuple_type (never user import).
        module_defs = codegen_namedtuple_defs(
            {"X_STRIDES": ModuleLevelStrides(batch=8, token=1)}
        )
        self.assertIn(
            " = namedtuple_type('ModuleLevelStrides', ('batch', 'token'))",
            module_defs,
        )
        self.assertNotIn("import ModuleLevelStrides", module_defs)

    def test_add_namedtuple_types_to_launcher_scope(self):
        # Heuristics inlines constexprs via repr; Nested field types must be bound.
        from torch._inductor.runtime.triton_heuristics import (
            _add_namedtuple_types_to_scope,
        )
        from torch._inductor.utils import (
            sanitize_constexpr_for_repr as _sanitize_for_repr,
        )

        class LocalStrides(NamedTuple):
            batch: int
            token: int

        class Nested(NamedTuple):
            outer: int
            strides: LocalStrides

        strides = LocalStrides(batch=8, token=1)
        scope: dict = {}
        _add_namedtuple_types_to_scope({"X": Nested(outer=2, strides=strides)}, scope)
        sanitized = _sanitize_for_repr(Nested(outer=2, strides=strides))
        self.assertIs(scope[type(sanitized).__qualname__], type(sanitized))
        self.assertIs(
            scope[type(sanitized.strides).__qualname__], type(sanitized.strides)
        )
        self.assertEqual(eval(repr(sanitized), scope).strides.batch, 8)

    def test_namedtuple_constexpr_collisions_and_nested_values(self):
        import collections
        import dataclasses
        import sys
        import types

        from torch._inductor.codegen.wrapper import codegen_namedtuple_defs
        from torch._inductor.runtime.triton_heuristics import (
            _add_namedtuple_types_to_scope,
        )
        from torch._inductor.utils import (
            get_importable_constexpr_types,
            sanitize_constexpr_for_repr as _sanitize_for_repr,
        )

        first = collections.namedtuple("Strides", ("x", "y"), module="module_a")
        second = collections.namedtuple("Strides", ("x", "z"), module="module_b")
        module = types.ModuleType("_inductor_namedtuple_collision_test")
        config_type = dataclasses.make_dataclass("Strides", [("nested", object)])
        config_type.__module__ = module.__name__
        module.Strides = config_type
        values = {
            "first": first(1, 2),
            "second": second(3, 4),
            "config": config_type(first(5, 6)),
            "mapping": {second(7, 8): first(9, 10)},
        }
        reserved = (
            "tl",
            "triton",
            "torch",
            "DeviceProperties",
            "TensorDescriptor",
            "bin",
            "runner",
            "namedtuple_type",
            "math",
        )
        for name in reserved:
            values[name] = collections.namedtuple(name, ("x",))(11)
        values = _sanitize_for_repr(values)
        self.assertIs(_sanitize_for_repr(values), values)
        with mock.patch.dict(sys.modules, {module.__name__: module}):
            defs = codegen_namedtuple_defs(values)
            for launcher in (False, True):
                with self.subTest(launcher=launcher):
                    sentinels = {name: object() for name in reserved}
                    scope = dict(sentinels)
                    if launcher:
                        _add_namedtuple_types_to_scope(values, scope)
                    else:
                        exec(defs, scope)
                    # The helper import intentionally binds namedtuple_type.
                    for name in reserved:
                        if name != "namedtuple_type" or launcher:
                            self.assertIs(scope[name], sentinels[name])
                    imports = get_importable_constexpr_types(values.values())
                    self.assertEqual(len(imports), 1)
                    exec(f"from {module.__name__} import Strides", scope)
                    rebuilt = eval(repr(values), scope)
                    self.assertEqual(rebuilt["first"].y, 2)
                    self.assertEqual(rebuilt["second"].z, 4)
                    self.assertEqual(rebuilt["config"].nested.y, 6)
                    key = next(iter(rebuilt["mapping"]))
                    self.assertEqual(key.z, 8)
                    self.assertEqual(rebuilt["mapping"][key].y, 10)

    @parametrize(
        "container",
        ["dataclass", "attrs", "pydantic", "mapping_key", "set", "frozenset"],
    )
    @parametrize("launcher", [False, True])
    def test_namedtuple_constexpr_repr_containers(self, container, launcher):
        import collections

        from triton_constexpr_configs import (
            UserDefinedAttrsLikeConfig,
            UserDefinedPydanticLikeConfig,
            UserDefinedTritonKernelNestedConfig,
        )

        from torch._inductor.codegen.wrapper import codegen_namedtuple_defs
        from torch._inductor.runtime.namedtuple_helpers import namedtuple_type
        from torch._inductor.runtime.triton_heuristics import (
            _add_namedtuple_types_to_scope,
        )
        from torch._inductor.utils import sanitize_constexpr_for_repr

        strides = ModuleLevelStrides(8, 1)
        hidden = collections.namedtuple("HiddenStrides", ("unused",))(9)
        values = {
            "dataclass": UserDefinedTritonKernelNestedConfig(strides),
            "attrs": UserDefinedAttrsLikeConfig(strides, hidden),
            "pydantic": UserDefinedPydanticLikeConfig(strides, hidden),
            "mapping_key": collections.OrderedDict([(strides, 3)]),
            "set": {strides},
            "frozenset": frozenset({strides}),
        }
        expected_type = namedtuple_type("ModuleLevelStrides", ("batch", "token"))
        prepared_strides = sanitize_constexpr_for_repr(strides)
        raw = values[container]
        prepared = sanitize_constexpr_for_repr(raw)
        scope = {}
        if launcher:
            _add_namedtuple_types_to_scope(raw, scope)
        else:
            defs = codegen_namedtuple_defs({"X": prepared})
            self.assertEqual(defs.count(" = namedtuple_type"), 1)
            exec(defs, scope)
        self.assertIs(scope[expected_type.__qualname__], expected_type)
        self.assertEqual(eval(repr(prepared_strides), scope), strides)
        # Only repr-visible children need bindings. Hidden fields must not
        # introduce unrelated NamedTuple definitions.
        self.assertNotIn("HiddenStrides", scope)
        self.assertNotIn(
            namedtuple_type("HiddenStrides", ("unused",)).__qualname__, scope
        )

    def test_namedtuple_constexpr_reserved_alias_import(self):
        import dataclasses
        import sys
        import types

        from torch._inductor.runtime.namedtuple_helpers import namedtuple_type
        from torch._inductor.utils import get_importable_constexpr_types

        pair_type = namedtuple_type("Strides", ("x",))
        module = types.ModuleType("_inductor_namedtuple_alias_test")
        config_type = dataclasses.make_dataclass(
            pair_type.__qualname__, [("nested", object)]
        )
        config_type.__module__ = module.__name__
        setattr(module, pair_type.__qualname__, config_type)
        # This import would replace the alias emitted for the NamedTuple.
        with mock.patch.dict(sys.modules, {module.__name__: module}):
            with self.assertRaisesRegex(ImportError, "reserved by generated Triton"):
                get_importable_constexpr_types([pair_type(5), config_type(3)])

    def test_namedtuple_constexpr_legacy_source_and_pickle(self):
        import pickle

        from torch._inductor.codegen.wrapper import codegen_namedtuple_defs
        from torch._inductor.runtime.triton_heuristics import (
            _add_namedtuple_types_to_scope,
        )
        from torch._inductor.utils import (
            sanitize_constexpr_for_repr as _sanitize_for_repr,
        )

        # Previously cached source still calls the original two-argument API.
        scope = {}
        exec(
            "from torch._inductor.runtime.namedtuple_helpers import namedtuple_type\n"
            "Legacy = namedtuple_type('Legacy', ('x',))\n"
            "value = Legacy(x=3)\n",
            scope,
        )
        value = scope["value"]
        sanitized = _sanitize_for_repr(value)
        self.assertEqual(type(sanitized).__name__, "Legacy")
        self.assertEqual(repr(sanitized), repr(value))
        self.assertEqual(repr(_sanitize_for_repr(sanitized)), repr(value))
        defs = codegen_namedtuple_defs({"x": value})
        self.assertEqual(defs, codegen_namedtuple_defs({"x": sanitized}))
        launcher_scope = {}
        _add_namedtuple_types_to_scope(value, launcher_scope)
        self.assertEqual(eval(repr(value), launcher_scope).x, 3)
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            rebuilt = pickle.loads(pickle.dumps(value, protocol=protocol))
            self.assertIs(type(rebuilt), type(value))
            self.assertEqual(repr(rebuilt), repr(value))

    def test_namedtuple_constexpr_preserves_device_metadata(self):
        from torch._inductor.codegen.wrapper import (
            _sanitize_for_repr,
            codegen_namedtuple_defs,
        )
        from torch._inductor.runtime.hints import DeviceProperties
        from torch._inductor.utils import sanitize_constexpr_for_repr

        device = DeviceProperties(
            type="cuda", index=0, multi_processor_count=1, cc=80, warp_size=32
        )

        class Strides(NamedTuple):
            x: int

        for constants in ({}, {"strides": Strides(3)}):
            with self.subTest(constants=constants):
                meta = {"device": device, "constants": constants}
                meta["constants"] = sanitize_constexpr_for_repr(meta["constants"])
                sanitized = _sanitize_for_repr(meta)
                self.assertIs(sanitized["device"], device)
                self.assertIs(type(sanitized["device"]), DeviceProperties)
                self.assertEqual(sanitized["device"].warp_size_or_default, 32)
                self.assertEqual(repr(sanitized["device"]), repr(device))
                scope = {"DeviceProperties": DeviceProperties}
                exec(codegen_namedtuple_defs(sanitized["constants"]), scope)
                rebuilt = eval(repr(sanitized), scope)
                self.assertIs(type(rebuilt["device"]), DeviceProperties)
                self.assertEqual(rebuilt["device"].warp_size_or_default, 32)

    def _run_and_get_triton_compile_options(self, fn, *args):
        # TestCase already gives each test a fresh compile cache. This patch
        # only keeps compilation in-process while the triton.compile mock is
        # installed, so we can assert on the actual options passed to Triton.
        with (
            inductor_config.patch("compile_threads", 1),
            mock.patch.object(triton, "compile", wraps=triton.compile) as compile_mock,
        ):
            out, codes = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        compile_options = [
            dict(call.kwargs["options"])
            for call in compile_mock.call_args_list
            if "options" in call.kwargs
        ]
        self.assertTrue(compile_options)
        return out, codes, compile_options

    def _assert_triton_compile_option(self, options, name, expected_value):
        self.assertTrue(
            any(option.get(name) == expected_value for option in options),
            f"expected triton.compile options to include "
            f"{name}={expected_value!r}, got {options!r}",
        )

    @requires_gpu
    def test_triton_kernel_with_kernel_param(self):
        @triton.jit
        def pass_kernel(kernel):
            pass

        @torch.compile(backend="eager")
        def f(x):
            grid = (x.numel(),)
            pass_kernel[grid](kernel=x)

        t1 = torch.rand(5, device=GPU_TYPE)
        f(t1)
        # No need to assert anything, the goal is to make sure dynamo does
        # not crash

    @requires_gpu
    def test_triton_kernel_dunder_name_no_name_mangling(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/170398
        # Triton kernels whose names start with ``__`` must not trigger
        # Python class-based name mangling in the generated code.
        # Use globals() to reference the dunder-named kernel without triggering
        # name mangling inside this class body.
        kernel = globals()["__dunder_add_kernel"]

        def f(x, y):
            out = torch.empty_like(x)
            n_elements = x.numel()
            kernel[(n_elements,)](x, y, out, n_elements, BLOCK_SIZE=16)
            return out

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        eager_out = f(x, y)
        compiled_out, (code,) = run_and_get_code(torch.compile(f), x, y)
        self.assertEqual(compiled_out, eager_out)
        # Match as a standalone identifier; substrings inside other names
        # (e.g. cpp_wrapper's `call__dunder_add_kernel_0`) are harmless C++
        # identifiers and aren't subject to Python name mangling.
        import re as _re

        self.assertIsNone(_re.search(r"\b__dunder_add_kernel_0\b", code))
        self.assertIsNotNone(_re.search(r"\b_dunder_add_kernel_0\b", code))

    @requires_gpu
    @parametrize("cfg", ["normal", "cpp_wrapper"])
    def test_triton_kernel_namedtuple_constexpr(self, cfg):
        # Regression test for https://github.com/pytorch/pytorch/issues/192288
        # NamedTuple tl.constexpr args must compile under torch.compile(fullgraph=True).
        # Keep MatrixStrides / kernel at module scope (see above) so FX graph
        # cache pickling works.
        config_kwargs = {"cpp_wrapper": cfg == "cpp_wrapper"}

        def copy_first_row(x):
            out = torch.empty_like(x[0])
            copy_first_row_namedtuple_kernel[(1,)](
                x,
                out,
                N=x.shape[1],
                X_STRIDES=MatrixStrides(
                    batch=x.stride(0),
                    token=x.stride(1),
                ),
                BLOCK=16,
            )
            return out

        x = torch.arange(16, device=GPU_TYPE).reshape(2, 8)
        expected = x[0].clone()
        eager = copy_first_row(x)
        self.assertEqual(eager, expected)

        with inductor_config.patch(**config_kwargs):
            compiled = torch.compile(copy_first_row, fullgraph=True)
            compiled_result, (code,) = run_and_get_code(compiled, x)
            self.assertEqual(compiled_result, expected)
            kernel_name = "copy_first_row_namedtuple_kernel_0"
            self.assertTrue(self._kernel_launched_in_code(kernel_name, code))
            # Python wrapper embeds triton_meta via !r (also present under
            # cpp_wrapper in the Python compile path). Reconstruct via the
            # pickle-safe helper, never via a user-module import.
            self.assertIn(" = namedtuple_type('MatrixStrides',", code)
            self.assertNotIn("import MatrixStrides", code)

    @inductor_config.patch(strict_signed_zero=True)
    @requires_gpu_and_triton
    def test_dim_max_min_reuse_argreduce_value(self):
        dtypes = [torch.float32, torch.float16]
        if get_interface_for_device(GPU_TYPE).is_dtype_supported(
            torch.bfloat16, including_emulation=False
        ):
            dtypes.append(torch.bfloat16)

        for op, indexed_helper, value_helper, selected_value in (
            (torch.max, "max_with_index", "max2", 100.0),
            (torch.min, "min_with_index", "min2", -100.0),
        ):
            torch._dynamo.reset()

            def fn(x):
                return op(x, -1)

            for dtype in dtypes:
                x = torch.randn(8, 4097, dtype=dtype, device=GPU_TYPE)
                x[:, 4095] = selected_value
                expected_values, expected_indices = fn(x)
                with fresh_cache():
                    actual, codes = run_and_get_code(torch.compile(fn, dynamic=True), x)
                actual_values, actual_indices = actual

                self.assertEqual(actual_values, expected_values)
                self.assertEqual(actual_indices, expected_indices)

                source = "\n".join(codes)
                self.assertEqual(source.count(f"triton_helpers.{indexed_helper}"), 1)
                self.assertNotIn(f"triton_helpers.{value_helper}", source)

                torch._dynamo.reset()

                def value_only(x):
                    return op(x, -1).values

                with fresh_cache():
                    actual_values, value_codes = run_and_get_code(
                        torch.compile(value_only, dynamic=True), x
                    )

                self.assertEqual(actual_values, expected_values)

                value_source = "\n".join(value_codes)
                self.assertEqual(
                    value_source.count(f"triton_helpers.{indexed_helper}"), 1
                )
                self.assertNotIn(f"triton_helpers.{value_helper}", value_source)
                self.assertEqual(value_source.count("tl.store("), 1)

        x = torch.tensor([[0.0, -0.0], [-0.0, 0.0]], device=GPU_TYPE)
        for op in (torch.max, torch.min):
            torch._dynamo.reset()

            def fn(x):
                return op(x, -1)

            expected_values, expected_indices = fn(x)
            with fresh_cache():
                actual_values, actual_indices = torch.compile(fn, dynamic=True)(x)

            self.assertEqual(
                torch.signbit(actual_values), torch.signbit(expected_values)
            )
            self.assertEqual(actual_indices, expected_indices)

            torch._dynamo.reset()

            def value_only(x):
                return op(x, -1).values

            expected_values = value_only(x)
            with fresh_cache():
                actual_values = torch.compile(value_only, dynamic=True)(x)

            self.assertEqual(
                torch.signbit(actual_values), torch.signbit(expected_values)
            )

        for value_op, index_op in (
            (torch.amax, torch.argmax),
            (torch.amin, torch.argmin),
        ):
            torch._dynamo.reset()

            def separate_value_and_index(x):
                return value_op(x, -1), index_op(x, -1)

            expected_values, expected_indices = separate_value_and_index(x)
            with fresh_cache():
                actual_values, actual_indices = torch.compile(
                    separate_value_and_index, dynamic=True
                )(x)

            self.assertEqual(
                torch.signbit(actual_values), torch.signbit(expected_values)
            )
            self.assertEqual(actual_indices, expected_indices)

    @requires_gpu
    def test_triton_kernel_ill_formed(self):
        if inductor_config.cpp_wrapper:
            # With lazy compile, kernel errors happen at runtime, not codegen
            self.skipTest("kernel errors happen at runtime instead of codegen time")

        @triton.jit
        def ill_formed_kernel(kernel):
            off_n = tl.program_id(0)
            seq_len_a = 5
            if off_n < seq_len_a:
                out_row_idx = off_n + seq_len_a
            else:
                out_row_idx = (off_n + seq_len_a).to(tl.int64)
            tl.store(kernel, out_row_idx)

        @torch.compile(backend="inductor")
        def f(x):
            grid = (x.numel(),)
            ill_formed_kernel[grid](kernel=x)

        catch_error = False
        try:
            t1 = torch.rand(5, device=GPU_TYPE)
            f(t1)
        except torch._inductor.exc.InductorError as e:
            if isinstance(e.inner_exception, triton.compiler.errors.CompilationError):
                catch_error = True
            if (
                isinstance(
                    e.inner_exception,
                    torch._inductor.compile_worker.subproc_pool.SubprocException,
                )
                and "triton.compiler.errors.CompilationError"
                in e.inner_exception.details
            ):
                catch_error = True
        finally:
            # we assert user custom Triton kernel compile error can be captured
            # after torch.compile
            self.assertTrue(catch_error)

    @requires_gpu
    def test_triton_kernel_higher_order_func(self):
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        add_kernel_id = kernel_side_table.add_kernel(add_kernel)

        t1 = torch.rand(5, device=GPU_TYPE)
        t2 = torch.rand(5, device=GPU_TYPE)

        torch_add = t1 + t2

        # Test higher order function with mutation
        output = torch.zeros_like(t1)
        n_elements = output.numel()
        constant_args_idx = kernel_side_table.add_constant_args(
            {"n_elements": n_elements, "BLOCK_SIZE": 16}
        )
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        triton_kernel_wrapper_mutation(
            kernel_idx=add_kernel_id,
            constant_args_idx=constant_args_idx,
            grid=[grid],
            tma_descriptor_metadata={},
            kwargs={
                "in_ptr0": t1,
                "in_ptr1": t2,
                "out_ptr": output,
            },
        )
        self.assertEqual(output, torch_add)
        # Make sure it is modified
        self.assertNotEqual(output, torch.zeros_like(t1))

        # Test higher order function without mutation
        output = torch.zeros_like(t1)
        out_dict = triton_kernel_wrapper_functional(
            kernel_idx=add_kernel_id,
            constant_args_idx=constant_args_idx,
            grid=[grid],
            tma_descriptor_metadata={},
            kwargs={
                "in_ptr0": t1,
                "in_ptr1": t2,
                "out_ptr": output,
            },
            tensors_to_clone=["in_ptr0", "in_ptr1", "out_ptr"],
        )
        self.assertEqual(out_dict["out_ptr"], torch_add)
        # Make sure it is NOT modified
        self.assertEqual(output, torch.zeros_like(t1))

    @parametrize(
        "case",
        ["e8m0", "complex", "meta", "sparse", "fp8", "fp8_uint8", "cpu_output"],
    )
    @parametrize(
        "dsl", [common_utils.subtest("triton", decorators=[requires_gpu]), "scale"]
    )
    @mock.patch.dict(_user_kernel_hops)
    def test_triton_kernel_functional_decomposition_before_type_fallback(
        self, dsl, case
    ):
        import torch._inductor.codegen.triton_utils as triton_utils
        import torch._inductor.lowering as lowering
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._inductor.fx_passes.post_grad import (
            decompose_user_kernel_wrapper_functional,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        if dsl == "triton":
            kernel_side_table.reset_table()
            kernel_idx = kernel_side_table.add_kernel(add_kernel_with_optional_param)
            constant_args_idx = kernel_side_table.add_constant_args(
                {"n_elements": 16, "ARGS_PASSED": "one", "BLOCK_SIZE": 16}
            )
            info = get_user_kernel_hop_info(triton_kernel_wrapper_functional)

            def f(src, output):
                out = triton_kernel_wrapper_functional(
                    kernel_idx=kernel_idx,
                    constant_args_idx=constant_args_idx,
                    grid=[(1,)],
                    tma_descriptor_metadata={},
                    kwargs={"in_ptr0": src, "in_ptr1": src, "out_ptr": output},
                    tensors_to_clone=["out_ptr"],
                )
                return out["out_ptr"]

            device = {"meta": "meta", "sparse": "cpu", "cpu_output": "cpu"}.get(
                case, GPU_TYPE
            )
        else:
            info = scale_kernel_hop_info
            register_user_kernel_hop(info)

            def f(src, output):
                return scale_kernel_wrapper_functional(
                    scale=2, kwargs={"x": src, "out": output}, tensors_to_clone=["out"]
                )["out"]

            device = "meta" if case == "meta" else "cpu"

        dtype = {
            "e8m0": torch.float8_e8m0fnu,
            "complex": torch.complex64,
            "fp8": torch.float8_e4m3fn,
            "fp8_uint8": torch.float8_e4m3fn,
        }.get(case, torch.float32)
        src = torch.empty(16, dtype=dtype, device=device)
        output = torch.empty(16, device=device)
        if case == "sparse":
            src = torch.sparse_coo_tensor([[0]], [1.0], (16,))

        # These inputs exercise wrapper decomposition, not kernel execution.
        with (
            inductor_config.patch(disable_cpp_codegen=case == "cpu_output"),
            contextlib.ExitStack() as stack,
        ):
            if case in ("fp8", "fp8_uint8"):
                stack.enter_context(
                    mock.patch.object(
                        lowering,
                        "is_triton_fp8_dtype_supported",
                        return_value=False,
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        triton_utils,
                        "use_uint8_triton_storage_for_cuda_float8_e4m3fn",
                        return_value=case == "fp8_uint8",
                    )
                )

            gm = make_fx(f, tracing_mode="fake")(src, output)
            functional_nodes = gm.graph.find_nodes(
                op="call_function", target=info.functional
            )
            self.assertEqual(len(functional_nodes), 1)
            decompose_user_kernel_wrapper_functional(gm.graph)
            mutation_nodes = gm.graph.find_nodes(
                op="call_function", target=info.mutation
            )
            self.assertEqual(len(mutation_nodes), 1)

    @requires_gpu
    def test_triton_kernel_functionalize(self):
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._subclasses.functional_tensor import (
            CppFunctionalizeAPI,
            FunctionalTensorMode,
            PythonFunctionalizeAPI,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        kernel_side_table.reset_table()

        def f(x, output):
            out = triton_kernel_wrapper_functional(
                kernel_idx=kernel_side_table.add_kernel(mul2_kernel),
                constant_args_idx=kernel_side_table.add_constant_args(
                    {"n_elements": output.numel(), "BLOCK_SIZE": 16}
                ),
                grid=[(x.numel(),)],
                tma_descriptor_metadata={},
                kwargs={
                    "in_ptr0": x,
                    "out_ptr": output,
                },
                tensors_to_clone=["in_ptr0", "out_ptr"],
            )
            return out["out_ptr"]

        t1 = torch.rand(5, device=GPU_TYPE)
        t2 = torch.rand(5, device=GPU_TYPE)
        with FunctionalTensorMode():
            gm = make_fx(PythonFunctionalizeAPI().functionalize(f))(t1, t2)
        # Make sure t2 was not modified
        self.assertNotEqual(gm(t1, t2), t2)

        gm = make_fx(CppFunctionalizeAPI().functionalize(f))(t1, t2)
        # Make sure t2 was not modified
        self.assertNotEqual(gm(t1, t2), t2)

        gm = make_fx(torch.func.functionalize(f))(t1, t2)
        # Make sure t2 was not modified
        self.assertNotEqual(gm(t1, t2), t2)

        gm = make_fx(f, tracing_mode="fake")(t1, t2)
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, x_1, output_1):
    triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 0, constant_args_idx = 3, grid = [(5,)], tma_descriptor_metadata = {}, kwargs = {'in_ptr0': x_1, 'out_ptr': output_1}, tensors_to_clone = ['in_ptr0', 'out_ptr']);  x_1 = output_1 = None
    getitem = triton_kernel_wrapper_functional_proxy['in_ptr0'];  getitem = None
    getitem_1 = triton_kernel_wrapper_functional_proxy['out_ptr'];  triton_kernel_wrapper_functional_proxy = None
    return getitem_1""",
        )

    @common_utils.parametrize(
        "dsl", [common_utils.subtest("triton", decorators=[requires_gpu]), "scale"]
    )
    @common_utils.parametrize("folder", ["export", "inductor"])
    @mock.patch.dict(_user_kernel_hops)
    def test_constant_folding_skips_every_user_kernel(self, folder, dsl):
        # Folding a user kernel is wrong (see the TODO in both folders), so every
        # functional HOP of every DSL stays unknown to the folder. Two kernels,
        # because a match on the node name finds only the first: the others are
        # named <hop>_proxy_1, ...
        from torch._export.passes import constant_folding as export_folding
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._inductor import constant_folding as inductor_folding
        from torch.fx.experimental.proxy_tensor import make_fx

        constant_fold = {
            "export": export_folding.constant_fold,
            "inductor": inductor_folding.constant_fold,
        }[folder]
        if dsl == "triton":
            device = GPU_TYPE
            hop = triton_kernel_wrapper_functional
            kernel_idx = kernel_side_table.add_kernel(add_kernel)
            constant_args_idx = kernel_side_table.add_constant_args(
                {"n_elements": 16, "BLOCK_SIZE": 16}
            )

            def double(x, out):
                return hop(
                    kernel_idx=kernel_idx,
                    constant_args_idx=constant_args_idx,
                    grid=[(1,)],
                    tma_descriptor_metadata={},
                    kwargs={"in_ptr0": x, "in_ptr1": x, "out_ptr": out},
                    tensors_to_clone=["out_ptr"],
                )["out_ptr"]

        else:
            device = "cpu"
            hop = scale_kernel_wrapper_functional
            register_user_kernel_hop(scale_kernel_hop_info)

            def double(x, out):
                kwargs = {"x": x, "out": out}
                return hop(scale=2, kwargs=kwargs, tensors_to_clone=["out"])["out"]

        # Each kernel gets its own constants, each used once, so folding a kernel
        # also leaves its constants unused and removed.
        x1, o1, x2, o2 = (torch.randn(16, device=device) for _ in range(4))

        def f(z):
            # The tensors are closed over, so make_fx stores them as graph constants
            # and both kernels see only constant inputs.
            return double(x1, o1) + z, double(x2, o2) + z

        gm = make_fx(f)(torch.zeros(16, device=device))

        def kernel_nodes():
            return gm.graph.find_nodes(op="call_function", target=hop)

        name = f"{hop.__name__}_proxy"
        self.assertEqual([n.name for n in kernel_nodes()], [name, f"{name}_1"])
        constant_fold(gm)
        self.assertEqual(len(kernel_nodes()), 2)
        z = torch.randn(16, device=device)
        self.assertEqual(gm(z), (2 * x1 + z, 2 * x2 + z))

    @requires_gpu
    @inductor_config.patch(freezing=True, cpp_wrapper=False)
    def test_freezing_keeps_every_user_kernel(self):
        # Freezing turns the parameters into constants and runs Inductor's constant
        # folding; both kernels on them must still be launched.
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.x = torch.nn.Parameter(torch.randn(16, device=GPU_TYPE))
                self.y = torch.nn.Parameter(torch.randn(16, device=GPU_TYPE))

            def forward(self, z):
                out1 = self.x.clone()
                add_kernel[(1,)](self.x, self.y, out1, 16, BLOCK_SIZE=16)
                out2 = self.y.clone()
                add_kernel[(1,)](self.y, self.y, out2, 16, BLOCK_SIZE=16)
                return out1 + z, out2 + z

        m = M()
        z = torch.randn(16, device=GPU_TYPE)
        with torch.no_grad():
            out, (code,) = run_and_get_code(torch.compile(m), z)
            self.assertEqual(out, (m.x + m.y + z, m.y + m.y + z))
        FileCheck().check_count("add_kernel_0.run(", 2, exactly=True).run(code)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_registry(self):
        info = scale_kernel_hop_info
        scale_mutation = scale_kernel_wrapper_mutation
        scale_functional = scale_kernel_wrapper_functional
        infos = user_kernel_hop_infos()
        register_user_kernel_hop(info)
        # Registering the same object again changes nothing.
        register_user_kernel_hop(info)
        self.assertEqual(user_kernel_hop_infos(), [*infos, info])
        for hop in (scale_mutation, scale_functional):
            self.assertIs(get_user_kernel_hop_info(hop), info)
        self.assertIsNone(get_user_kernel_hop_info(torch.ops.higher_order.cond))
        self.assertIs(get_user_kernel_hop_info(scale_mutation, "mutation"), info)
        self.assertIs(get_user_kernel_hop_info(scale_functional, "functional"), info)
        self.assertTrue(is_user_kernel_mutation_hop(scale_mutation))
        self.assertFalse(is_user_kernel_mutation_hop(scale_functional))
        self.assertTrue(is_user_kernel_functional_hop(scale_functional))
        self.assertFalse(is_user_kernel_functional_hop(scale_mutation))
        # Infos compare by identity, so an equal copy is refused.
        msg = (
            "scale_kernel_wrapper_mutation is already registered by the scale DSL with "
            "another UserKernelHOPInfo object; only that object can be registered again"
        )
        with self.assertRaisesRegex(RuntimeError, msg):
            register_user_kernel_hop(dataclasses.replace(info))
        # Only a DSL of another name is refused a member other than USER_KERNEL_OPS
        # (test_user_kernel_hop_registration_refused): a third DSL can count its
        # reinplacing under USER_KERNEL_OPS as the scale DSL does, and a DSL can
        # register a second pair with its own member, as the triton DSL does here.
        for dsl, trigger in (
            ("other", ReInplaceTrigger.USER_KERNEL_OPS),
            ("triton", ReInplaceTrigger.TRITON_OPS),
        ):
            other = dataclasses.replace(
                info,
                dsl=dsl,
                mutation=other_kernel_wrapper_mutation,
                functional=other_kernel_wrapper_functional,
                reinplace_trigger=trigger,
            )
            with mock.patch.dict(_user_kernel_hops):
                register_user_kernel_hop(other)
                self.assertEqual(user_kernel_hop_infos(), [*infos, info, other])

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_info_with_unhashable_callable(self):
        # Infos compare by identity, so a DSL can register a callable that cannot be
        # hashed, such as a functor dataclass, and the passes that list every
        # registered DSL still work.
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._inductor.lowering import lowerings
        from torch.fx.experimental.proxy_tensor import make_fx

        aten = torch.ops.aten

        @dataclasses.dataclass
        class LayoutConstraint:
            value: str

            def __call__(self):
                return self.value

        constraint = LayoutConstraint("needs_fixed_stride_order")
        info = dataclasses.replace(
            scale_kernel_hop_info, get_layout_constraint=constraint
        )
        register_user_kernel_hop(info)
        self.assertIs(user_kernel_hop_infos()[-1], info)

        def f(x):
            kwargs = {"x": x, "out": torch.empty_like(x)}
            out = scale_kernel_wrapper_functional(
                scale=2, kwargs=kwargs, tensors_to_clone=["out"]
            )["out"]
            return (out,)

        def lower_scale(*, scale, kwargs):
            value = lowerings[aten.mul.Tensor](kwargs["x"], scale)
            lowerings[aten.copy_.default](kwargs["out"], value)
            return {}

        x = torch.randn(4)
        gm = make_fx(f, tracing_mode="fake")(x)
        with (
            mock.patch.dict(lowerings, {scale_kernel_wrapper_mutation: lower_scale}),
            inductor_config.patch(force_disable_caches=True),
        ):
            (out,) = compile_fx_inner(gm, [x])([x])
        self.assertEqual(out, 2 * x)

    @common_utils.parametrize(
        "field,value,error,msg",
        [
            (
                "mutation",
                triton_kernel_wrapper_mutation,
                RuntimeError,
                "triton_kernel_wrapper_mutation is already registered by the triton "
                "DSL with another UserKernelHOPInfo object",
            ),
            (
                "functional",
                triton_kernel_wrapper_functional,
                RuntimeError,
                "triton_kernel_wrapper_functional is already registered by the triton "
                "DSL with another UserKernelHOPInfo object",
            ),
            (
                "functional",
                torch.ops.higher_order.cond,
                TypeError,
                "cond is not a UserKernelWrapperHOP",
            ),
            (
                "functional",
                scale_kernel_wrapper_no_dense,
                TypeError,
                "scale_kernel_wrapper_no_dense has no CompositeExplicitAutograd "
                "py_impl",
            ),
            (
                "functional",
                scale_kernel_wrapper_mutation,
                ValueError,
                "scale_kernel_wrapper_mutation cannot be both the mutation and the "
                "functional HOP of the scale DSL",
            ),
            (
                "reinplace_trigger",
                "USER_KERNEL_OPS",
                TypeError,
                "'USER_KERNEL_OPS' is not a ReInplaceTrigger",
            ),
            common_utils.subtest(
                (
                    "reinplace_trigger",
                    ReInplaceTrigger.TRITON_OPS,
                    ValueError,
                    "ReInplaceTrigger.TRITON_OPS belongs to the triton DSL; register "
                    "the scale DSL with ReInplaceTrigger.USER_KERNEL_OPS or a member "
                    "of its own",
                ),
                name="reinplace_trigger_TRITON_OPS",
            ),
        ],
        name_fn=lambda field, value, error, msg: f"{field}_{value}",
    )
    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_registration_refused(self, field, value, error, msg):
        # A refused registration leaves the registry as it was.
        registry = dict(_user_kernel_hops)
        info = dataclasses.replace(scale_kernel_hop_info, **{field: value})
        with self.assertRaisesRegex(error, msg):
            register_user_kernel_hop(info)
        self.assertEqual(_user_kernel_hops, registry)

    def test_user_kernel_hop_registry_lock(self):
        registry = "torch._higher_order_ops.user_kernel_hop._user_kernel_hops"
        # Two threads register equal copies of the scale pair. Each registry lookup
        # waits for the other thread after reading, so without the lock both would
        # pass the ownership checks before either writes, and both would register.
        barrier = threading.Barrier(2, timeout=0.5)

        class WaitingRegistry(dict):
            def get(self, key, default=None):
                value = super().get(key, default)
                with contextlib.suppress(threading.BrokenBarrierError):
                    barrier.wait()
                return value

        infos = [dataclasses.replace(scale_kernel_hop_info) for _ in range(2)]
        refused = []

        def register(info):
            try:
                register_user_kernel_hop(info)
            except RuntimeError:
                refused.append(info)

        with mock.patch(registry, WaitingRegistry()):
            threads = [threading.Thread(target=register, args=(i,)) for i in infos]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(len(refused), 1)
            self.assertEqual(
                user_kernel_hop_infos(), [i for i in infos if i not in refused]
            )

        # A lookup made between a registration's two writes waits for the lock
        # instead of finding the pair half registered.
        info = scale_kernel_hop_info
        first_written, looked_up = threading.Event(), threading.Event()
        found = []

        class PausingRegistry(dict):
            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                if len(self) == 1:
                    first_written.set()
                    looked_up.wait(timeout=0.5)

        def look_up():
            first_written.wait(timeout=5)
            found.append(get_user_kernel_hop_info(info.functional))
            looked_up.set()

        with mock.patch(registry, PausingRegistry()):
            reader = threading.Thread(target=look_up)
            reader.start()
            register_user_kernel_hop(info)
            reader.join()
        self.assertEqual(found, [info])

    @common_utils.parametrize("trigger", ["AUTO_FUNC_V1", "AUTO_FUNC_V2"])
    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_auto_functionalize_trigger_refused(self, trigger):
        # auto_functionalize's triggers would merge a DSL's reinplacing counters into
        # auto_functionalize's, and AUTO_FUNC_V2 would also keep reinplacing from
        # rewriting the getitem users of the DSL's functional HOP.
        registry = dict(_user_kernel_hops)
        info = dataclasses.replace(
            scale_kernel_hop_info, reinplace_trigger=ReInplaceTrigger[trigger]
        )
        msg = "register the scale DSL with ReInplaceTrigger.USER_KERNEL_OPS"
        with self.assertRaisesRegex(ValueError, msg):
            register_user_kernel_hop(info)
        self.assertEqual(_user_kernel_hops, registry)

    @mock.patch.dict(_user_kernel_hops, clear=True)
    def test_user_kernel_hop_trigger_refused_before_its_dsl_registers(self):
        # TRITON_OPS belongs to the triton DSL whether or not Triton has registered
        # yet (it registers when triton_kernel_wrap is first imported), so another DSL
        # registering first cannot take it and make Triton's own registration fail.
        msg = (
            "ReInplaceTrigger.TRITON_OPS belongs to the triton DSL; register the scale "
            "DSL with ReInplaceTrigger.USER_KERNEL_OPS or a member of its own"
        )
        info = dataclasses.replace(
            scale_kernel_hop_info, reinplace_trigger=ReInplaceTrigger.TRITON_OPS
        )
        with self.assertRaisesRegex(ValueError, msg):
            register_user_kernel_hop(info)
        self.assertEqual(_user_kernel_hops, {})

    @mock.patch.dict(TRIGGER_DSLS, clear=True)
    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_trigger_without_an_entry_refused(self):
        # A DSL-specific member without a TRIGGER_DSLS entry belongs to no DSL, so no
        # DSL can register with it: a DSL that adds a member must add its entry.
        registry = dict(_user_kernel_hops)
        info = dataclasses.replace(
            scale_kernel_hop_info, reinplace_trigger=ReInplaceTrigger.TRITON_OPS
        )
        msg = (
            "^ReInplaceTrigger.TRITON_OPS has no entry in TRIGGER_DSLS; add one naming "
            "the DSL it belongs to$"
        )
        with self.assertRaisesRegex(ValueError, msg):
            register_user_kernel_hop(info)
        self.assertEqual(_user_kernel_hops, registry)

    @common_utils.parametrize("serializable", [False, True])
    @common_utils.parametrize("which", ["mutation", "functional"])
    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_serialization(self, which, serializable):
        # torch.export's serializer refuses the nodes of a pair registered with
        # serializable=False, and writes them otherwise, whatever the DSL's name.
        from torch._export.serde.serialize import SerializeError

        info = dataclasses.replace(scale_kernel_hop_info, serializable=serializable)
        register_user_kernel_hop(info)

        class M(torch.nn.Module):
            def forward(self, x):
                kwargs = {"x": x, "out": torch.empty_like(x)}
                if which == "mutation":
                    scale_kernel_wrapper_mutation(scale=2, kwargs=kwargs)
                    return kwargs["out"]
                return scale_kernel_wrapper_functional(
                    scale=2, kwargs=kwargs, tensors_to_clone=["out"]
                )["out"]

        ep = torch.export.export(M(), (torch.randn(4),), strict=False)
        if serializable:
            torch.export.save(ep, io.BytesIO())
            return
        msg = rf"Serializing scale_kernel_wrapper_{which} nodes \(scale user kernels\)"
        with self.assertRaisesRegex(SerializeError, msg):
            torch.export.save(ep, io.BytesIO())

    @mock.patch.dict(_user_kernel_hops)
    def test_clone_of_offset_view_passed_to_user_kernel_hop_is_kept(self):
        # Any DSL's kernel may need an aligned base, like a Triton kernel, so a clone
        # it receives is not erased as a no-op when its source has a storage offset.
        from torch._inductor.fx_passes.post_grad import remove_noop_ops
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)

        def f(x):
            return scale_kernel_wrapper_functional(
                scale=2,
                kwargs={"x": x.clone(), "out": torch.empty_like(x)},
                tensors_to_clone=["out"],
            )["out"]

        gm = make_fx(f, tracing_mode="fake")(torch.arange(65.0)[1:])
        remove_noop_ops(gm.graph)
        clone = torch.ops.aten.clone.default
        self.assertEqual(len(gm.graph.find_nodes(op="call_function", target=clone)), 1)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_cse_keeps_written_buffers(self):
        # CSE does not merge the buffers that any DSL's functional HOP writes, so two
        # identical calls on new buffers stay two calls, each on its own buffer.
        from torch._functorch.compile_utils import fx_graph_cse
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)

        def f(x):
            return [
                scale_kernel_wrapper_functional(
                    scale=2,
                    kwargs={"x": x, "out": torch.empty_like(x)},
                    tensors_to_clone=["out"],
                )["out"]
                for _ in range(2)
            ]

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4))
        hop = scale_kernel_wrapper_functional
        nodes = fx_graph_cse(gm.graph).find_nodes(op="call_function", target=hop)
        self.assertEqual(len({n.kwargs["kwargs"]["out"] for n in nodes}), 2)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_mutation_is_canonicalization_barrier(self):
        # Canonicalizing a graph does not reorder any DSL's mutation HOP, which writes
        # through its kwargs, so a read of the written tensor stays after it.
        from torch._dynamo.output_graph import _canonicalize_graph
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.passes.canonicalize import _is_safe_to_reorder

        register_user_kernel_hop(scale_kernel_hop_info)

        def f(x):
            out = torch.zeros_like(x)
            scale_kernel_wrapper_mutation(scale=2, kwargs={"x": x, "out": out})
            return out.neg()

        x = torch.randn(4)
        gm = make_fx(f)(x)
        hop = scale_kernel_wrapper_mutation
        (node,) = gm.graph.find_nodes(op="call_function", target=hop)
        self.assertFalse(_is_safe_to_reorder(node))
        _canonicalize_graph(gm.graph)
        gm.recompile()
        self.assertEqual(gm(x), -2 * x)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_dict_expanded_before_sync(self):
        # A sync between any DSL's functional HOP and its getitem gets a control_deps
        # passing through the getitem, moved before the sync, instead of the dict.
        from torch._functorch._aot_autograd.streams import (
            wrap_all_sync_nodes_with_control_deps,
        )
        from torch._inductor.fx_passes.control_dependencies import control_deps
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)
        scale_functional = scale_kernel_wrapper_functional

        def f(x, out):
            return scale_functional(
                scale=2, kwargs={"x": x, "out": out}, tensors_to_clone=["out"]
            )["out"]

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4), torch.empty(4))
        graph = gm.graph
        (hop,) = graph.find_nodes(op="call_function", target=scale_functional)
        (orig_getitem,) = hop.users
        with graph.inserting_after(hop):
            graph.call_function(torch.ops.streams.record_event.default, (0, 0))
        wrap_all_sync_nodes_with_control_deps(gm)

        (ctrl,) = graph.find_nodes(op="call_function", target=control_deps)
        (getitem,) = ctrl.args[2:]
        self.assertIs(getitem, orig_getitem)
        self.assertEqual(getitem.args, (hop, "out"))
        self.assertLess(getitem, ctrl)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_counts_as_user_kernel_wrapper(self):
        # _graph_contains_user_kernel_wrappers, which keeps such graphs out of a
        # compile subprocess, finds either HOP of any registered DSL, and only those.
        from torch._inductor.compile_fx_ext import (
            _graph_contains_user_kernel_wrappers as contains,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def mutation(x):
            out = torch.empty_like(x)
            scale_kernel_wrapper_mutation(scale=2, kwargs={"x": x, "out": out})
            return out

        def functional(x):
            kwargs = {"x": x, "out": torch.empty_like(x)}
            return scale_kernel_wrapper_functional(
                scale=2, kwargs=kwargs, tensors_to_clone=["out"]
            )["out"]

        def trace(f):
            return make_fx(f, tracing_mode="fake")(torch.randn(4))

        self.assertFalse(contains(trace(lambda x: x.sin())))
        # The same graph counts once its HOP's DSL is registered.
        mutation_gm = trace(mutation)
        self.assertFalse(contains(mutation_gm))
        register_user_kernel_hop(scale_kernel_hop_info)
        self.assertTrue(contains(mutation_gm))
        self.assertTrue(contains(trace(functional)))

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_mutation_storages_and_padding(self):
        # Inductor counts every tensor that any DSL's mutation HOP receives as written
        # (V.graph.mutated_storages, so ConcatKernel does not compute a buffer over
        # such storage straight into its output) and the HOP as disliking padding.
        from torch._inductor.fx_utils import get_mutated_storages, get_node_storage
        from torch._inductor.graph import mark_nodes_dislike_padding
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)

        def f(x, y):
            out = torch.empty_like(x)
            scale_kernel_wrapper_mutation(scale=2, kwargs={"x": x, "out": out})
            return out + y

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4), torch.randn(4))
        hop = scale_kernel_wrapper_mutation
        (node,) = gm.graph.find_nodes(op="call_function", target=hop)
        written = {get_node_storage(n) for n in node.kwargs["kwargs"].values()}
        self.assertEqual(len(written), 2)
        self.assertEqual(set(get_mutated_storages(gm)), written)
        with inductor_config.patch(comprehensive_padding=True):
            mark_nodes_dislike_padding(gm.graph, {})
        self.assertIs(node.meta.get("dislike_padding"), True)

    @requires_gpu
    @inductor_config.patch(use_post_grad_passes=False)
    @mock.patch.dict(_user_kernel_hops)
    def test_lite_mode_decomposes_every_user_kernel_hop(self):
        # Lite mode's post-grad step decomposes the functional HOP of every registered
        # DSL, each into its own DSL's mutation HOP. The rest of that step is checked
        # on CPU by test_lite_mode_decomposes_user_kernel_hop.
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._inductor.compile_fx import _recursive_post_grad_passes
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)
        kernel_idx = kernel_side_table.add_kernel(add_kernel)
        constant_args_idx = kernel_side_table.add_constant_args(
            {"n_elements": 16, "BLOCK_SIZE": 16}
        )

        def f(x):
            kwargs = {"x": x, "out": torch.empty_like(x)}
            a = scale_kernel_wrapper_functional(
                scale=2, kwargs=kwargs, tensors_to_clone=["out"]
            )["out"]
            return triton_kernel_wrapper_functional(
                kernel_idx=kernel_idx,
                constant_args_idx=constant_args_idx,
                grid=[(1,)],
                tma_descriptor_metadata={},
                kwargs={"in_ptr0": a, "in_ptr1": x, "out_ptr": torch.empty_like(x)},
                tensors_to_clone=["out_ptr"],
            )["out_ptr"]

        x = torch.randn(16, device=GPU_TYPE)
        gm = make_fx(f, tracing_mode="fake")(x)
        _recursive_post_grad_passes(gm)

        def nodes(target):
            return gm.graph.find_nodes(op="call_function", target=target)

        self.assertEqual(nodes(scale_kernel_wrapper_functional), [])
        self.assertEqual(nodes(triton_kernel_wrapper_functional), [])
        self.assertEqual(len(nodes(scale_kernel_wrapper_mutation)), 1)
        self.assertEqual(len(nodes(triton_kernel_wrapper_mutation)), 1)
        self.assertEqual(gm(x), 3 * x)

    @inductor_config.patch(use_post_grad_passes=False)
    @mock.patch.dict(_user_kernel_hops)
    def test_lite_mode_decomposes_user_kernel_hop(self):
        # Lite mode's post-grad step reinplaces a registered DSL's functional HOPs,
        # counting what it misses under the DSL's trigger, and decomposes each into
        # the DSL's mutation HOP, which gets the functional HOP's eager input values.
        from torch._inductor.compile_fx import _recursive_post_grad_passes
        from torch._inductor.fx_passes.post_grad import (
            decompose_user_kernel_wrapper_functional,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        aten = torch.ops.aten
        register_user_kernel_hop(scale_kernel_hop_info)

        def scale(x, out, factor):
            return scale_kernel_wrapper_functional(
                scale=factor, kwargs={"x": x, "out": out}, tensors_to_clone=["out"]
            )["out"]

        def f(x, out, acc):
            # The kernel writes the empty_like buffer in place, and acc too, whose new
            # value is copied back into it (the copy_ epilogue that functionalization
            # adds for a mutated input). out is a graph input that nothing copies
            # back into, so it keeps its clone.
            a = scale(x, torch.empty_like(x), 2)
            b = scale(x, out, 3)
            acc.copy_(scale(x, acc, 4))
            return a + b

        x, out, acc = torch.randn(16), torch.zeros(16), torch.zeros(16)
        gm = make_fx(f, tracing_mode="fake")(x, out, acc)

        def nodes(target):
            return gm.graph.find_nodes(op="call_function", target=target)

        functional_nodes = nodes(scale_kernel_wrapper_functional)
        eager_kwargs = [n.meta["eager_input_vals"][1] for n in functional_nodes]
        ReinplaceCounters.clear()
        _recursive_post_grad_passes(gm)

        self.assertEqual(nodes(scale_kernel_wrapper_functional), [])
        mutation_nodes = nodes(scale_kernel_wrapper_mutation)
        self.assertEqual(len(mutation_nodes), 3)
        for node, functional_kwargs in zip(mutation_nodes, eager_kwargs):
            args, kwargs = node.meta["eager_input_vals"]
            self.assertEqual((args, set(kwargs)), ((), {"scale", "kwargs"}))
            for name, val in kwargs["kwargs"].items():
                self.assertIs(val, functional_kwargs["kwargs"][name])
        self.assertEqual(len(nodes(aten.clone.default)), 1)
        self.assertEqual(nodes(aten.copy_.default), [])
        # Reinplacing replaced a's getitem with the buffer the kernel now writes.
        (add,) = nodes(aten.add.Tensor)
        self.assertEqual(add.args[0].target, aten.empty_like.default)
        self.assertEqual(
            dict(ReinplaceCounters._values),
            {"missed_tensors_USER_KERNEL_OPS": 1, "missed_bytes_USER_KERNEL_OPS": 64},
        )
        self.assertEqual(gm(x, out, acc), 5 * x)
        self.assertEqual(out, torch.zeros_like(out))
        self.assertEqual(acc, 4 * x)

        # A functional HOP that is left behind is reported by name.
        gm = make_fx(f, tracing_mode="fake")(x, out, acc)
        msg = "scale_kernel_wrapper_functional was not removed"
        with (
            mock.patch.object(PatternMatcherPass, "apply"),
            self.assertRaisesRegex(AssertionError, msg),
        ):
            decompose_user_kernel_wrapper_functional(gm.graph)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_decomposition_traces_eager_impl(self):
        # The decomposition traces the functional HOP's CompositeExplicitAutograd
        # py_impl, the impl that eager runs, so the two cannot drift apart.
        from torch._inductor.fx_passes.post_grad import (
            decompose_user_kernel_wrapper_functional,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)
        hop = scale_kernel_wrapper_functional
        key = DispatchKey.CompositeExplicitAutograd
        calls = []

        def dense(**kwargs):
            calls.append(kwargs["tensors_to_clone"])
            return scale_kernel_wrapper_functional_dense(**kwargs)

        def f(x, out):
            kwargs = {"x": x, "out": out}
            return hop(scale=2, kwargs=kwargs, tensors_to_clone=["out"])["out"]

        x, out = torch.randn(4), torch.zeros(4)
        gm = make_fx(f, tracing_mode="fake")(x, out)
        with mock.patch.dict(hop.py_kernels, {key: dense}):
            decompose_user_kernel_wrapper_functional(gm.graph)
        gm.recompile()
        self.assertEqual(calls, [["out"]])
        self.assertEqual(gm(x, out), 2 * x)
        self.assertEqual(out, torch.zeros(4))

    @common_utils.parametrize("name", ["user_kernel_hop", "match"])
    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_decomposition_passes_any_kwarg(self, name):
        # A DSL's own HOP kwarg reaches the functional HOP's py_impl unchanged,
        # whatever its name, even one the decomposition's handler could use.
        from torch._inductor.fx_passes.post_grad import (
            decompose_user_kernel_wrapper_functional,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)
        hop = scale_kernel_wrapper_functional
        key = DispatchKey.CompositeExplicitAutograd
        received = []

        def dense(**kwargs):
            received.append(kwargs.pop(name))
            return scale_kernel_wrapper_functional_dense(**kwargs)

        def f(x, out):
            kwargs = {"x": x, "out": out}
            return hop(scale=2, kwargs=kwargs, tensors_to_clone=["out"])["out"]

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4), torch.zeros(4))
        (node,) = gm.graph.find_nodes(op="call_function", target=hop)
        node.kwargs = {**node.kwargs, name: "dsl_arg"}
        with mock.patch.dict(hop.py_kernels, {key: dense}):
            decompose_user_kernel_wrapper_functional(gm.graph)
        self.assertEqual(received, ["dsl_arg"])

    @common_utils.parametrize("include", [False, True])
    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_is_non_builtin_to_include(self, include):
        # Min-cut's denylist mode recomputes a kernel of any DSL when that is cheaper
        # than saving its output, unless is_non_builtin_to_include is set.
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)

        def joint(x, tangents):
            buf = x.new_empty(64, 4)
            out = scale_kernel_wrapper_functional(
                scale=2, kwargs={"x": x, "out": buf}, tensors_to_clone=["out"]
            )["out"]
            return out, tangents * out

        gm = make_fx(joint, tracing_mode="fake")(torch.randn(4), torch.randn(64, 4))
        with torch._functorch.config.patch(
            ban_recompute_not_in_allowlist=False, is_non_builtin_to_include=include
        ):
            _, bw = min_cut_rematerialization_partition(gm, None, num_fwd_outputs=1)
        bw_targets = [n.target for n in bw.graph.nodes]
        self.assertEqual(scale_kernel_wrapper_functional in bw_targets, not include)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_min_cut_fusion(self):
        # Min-cut fuses the producer of a buffer that any DSL's kernel writes into the
        # kernel's clone of it, and fuses nothing into the kernel's output, so it saves
        # x rather than a, and the kernel's output rather than z.
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch.fx.experimental.proxy_tensor import make_fx

        register_user_kernel_hop(scale_kernel_hop_info)

        def joint(x, tangents):
            a = x.cos()
            out = scale_kernel_wrapper_functional(
                scale=2, kwargs={"x": x, "out": a}, tensors_to_clone=["out"]
            )["out"]
            z = out.cos()
            return z.sin(), tangents * a * z

        gm = make_fx(joint, tracing_mode="fake")(torch.randn(16), torch.randn(16))
        _, bw = min_cut_rematerialization_partition(gm, None, num_fwd_outputs=1)
        bw_inputs = [n.name for n in bw.graph.find_nodes(op="placeholder")]
        self.assertEqual(bw_inputs, ["x_1", "getitem", "tangents_1"])

    @requires_gpu
    @inductor_config.patch(
        force_disable_caches=True,
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
    )
    def test_user_kernel_hop_get_mutated_tensors_args(self):
        # What UserKernelHOPInfo.get_mutated_tensors is documented to be passed. With
        # caches on, a graph compiled before would not be lowered again.
        from torch._inductor.ir import IRNode
        from torch._subclasses.fake_tensor import is_fake_tensor

        info = get_user_kernel_hop_info(triton_kernel_wrapper_mutation)
        calls = []

        def get_mutated_tensors(hop_kwargs, kernel_kwargs):
            calls.append((hop_kwargs, kernel_kwargs))
            return info.get_mutated_tensors(hop_kwargs, kernel_kwargs)

        spy = dataclasses.replace(info, get_mutated_tensors=get_mutated_tensors)

        def f(x, y):
            out = torch.empty_like(x)
            add_kernel[(1,)](x, y, out, 16, BLOCK_SIZE=16)
            return out

        x, y = (torch.randn(16, device=GPU_TYPE) for _ in range(2))
        spies = {info.mutation: spy, info.functional: spy}
        with mock.patch.dict(_user_kernel_hops, spies):
            self.assertEqual(torch.compile(f)(x, y), x + y)
        ((hop_kwargs, kernel_kwargs),) = calls
        self.assertIsInstance(hop_kwargs["kwargs"]["in_ptr0"], IRNode)
        self.assertTrue(is_fake_tensor(kernel_kwargs["in_ptr0"]))

    @common_utils.parametrize(
        "scale_layout", ["needs_fixed_stride_order", "flexible_layout"]
    )
    @common_utils.parametrize(
        "triton_layout", ["needs_fixed_stride_order", "flexible_layout"]
    )
    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_dsl_layout_constraint(self, triton_layout, scale_layout):
        # A DSL's mutation HOP gets the layout constraint its own getter returns,
        # whatever Triton's config says.
        from torch._inductor import ir
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._inductor.lowering import lowerings
        from torch.fx.experimental.proxy_tensor import make_fx

        aten = torch.ops.aten
        info = dataclasses.replace(
            scale_kernel_hop_info, get_layout_constraint=lambda: scale_layout
        )
        register_user_kernel_hop(info)

        def f(inp):
            x = inp.permute(1, 0) * 2
            kwargs = {"x": x, "out": torch.empty_like(x)}
            out = scale_kernel_wrapper_functional(
                scale=3, kwargs=kwargs, tensors_to_clone=["out"]
            )["out"]
            return (out,)

        # The strides of x that the lowering receives.
        strides = []

        def lower_scale(*, scale, kwargs):
            x = ir.ExternKernel.realize_input(kwargs["x"])
            strides.append(tuple(x.get_stride()))
            value = lowerings[aten.mul.Tensor](kwargs["x"], scale)
            lowerings[aten.copy_.default](kwargs["out"], value)
            return {}

        inp = torch.randn(4, 8)
        gm = make_fx(f, tracing_mode="fake")(inp)
        with (
            mock.patch.dict(lowerings, {scale_kernel_wrapper_mutation: lower_scale}),
            inductor_config.patch(
                force_disable_caches=True,
                triton_kernel_default_layout_constraint=triton_layout,
            ),
        ):
            compiled = compile_fx_inner(gm, [inp])
        # x is traced with strides (1, 8). The kernel gets those when its DSL asks for
        # them, and Inductor's contiguous (4, 1) otherwise.
        layout_strides = {"needs_fixed_stride_order": (1, 8), "flexible_layout": (4, 1)}
        self.assertEqual(strides, [layout_strides[scale_layout]])
        (out,) = compiled([inp])
        self.assertEqual(out, inp.T * 6)

    @requires_gpu
    @common_utils.parametrize(
        "scale_layout", ["needs_fixed_stride_order", "flexible_layout"]
    )
    @common_utils.parametrize(
        "triton_layout", ["needs_fixed_stride_order", "flexible_layout"]
    )
    @mock.patch.dict(_user_kernel_hops)
    def test_triton_kernel_layout_constraint_with_user_kernel_hop(
        self, triton_layout, scale_layout
    ):
        # A Triton kernel gets the layout constraint of Triton's config, whatever the
        # constraint of another DSL's kernel in the same graph (which
        # test_user_kernel_hop_dsl_layout_constraint checks on CPU).
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._inductor import ir
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._inductor.lowering import lowerings
        from torch.fx.experimental.proxy_tensor import make_fx

        aten = torch.ops.aten
        info = dataclasses.replace(
            scale_kernel_hop_info, get_layout_constraint=lambda: scale_layout
        )
        register_user_kernel_hop(info)
        kernel_idx = kernel_side_table.add_kernel(add_kernel)
        constant_args_idx = kernel_side_table.add_constant_args(
            {"n_elements": 32, "BLOCK_SIZE": 32}
        )

        def f(inp):
            x = inp.permute(1, 0) * 2
            scaled = scale_kernel_wrapper_functional(
                scale=3,
                kwargs={"x": x, "out": torch.empty_like(x)},
                tensors_to_clone=["out"],
            )["out"]
            added = triton_kernel_wrapper_functional(
                kernel_idx=kernel_idx,
                constant_args_idx=constant_args_idx,
                grid=[(1, 1, 1)],
                tma_descriptor_metadata={},
                kwargs={"in_ptr0": x, "in_ptr1": x, "out_ptr": torch.empty_like(x)},
                tensors_to_clone=["out_ptr"],
            )["out_ptr"]
            return scaled, added

        # The strides of x that the Triton lowering receives.
        strides = []
        triton_lowering = lowerings[triton_kernel_wrapper_mutation]

        def lower_triton(**hop_kwargs):
            x = ir.ExternKernel.realize_input(hop_kwargs["kwargs"]["in_ptr0"])
            strides.append(tuple(x.get_stride()))
            return triton_lowering(**hop_kwargs)

        def lower_scale(*, scale, kwargs):
            value = lowerings[aten.mul.Tensor](kwargs["x"], scale)
            lowerings[aten.copy_.default](kwargs["out"], value)
            return {}

        inp = torch.randn(4, 8, device=GPU_TYPE)
        gm = make_fx(f, tracing_mode="fake")(inp)
        lowering_patches = {
            triton_kernel_wrapper_mutation: lower_triton,
            scale_kernel_wrapper_mutation: lower_scale,
        }
        with (
            mock.patch.dict(lowerings, lowering_patches),
            inductor_config.patch(
                force_disable_caches=True,
                triton_kernel_default_layout_constraint=triton_layout,
            ),
        ):
            compiled = compile_fx_inner(gm, [inp])
        # x is traced with strides (1, 8); Inductor's contiguous strides are (4, 1).
        layout_strides = {"needs_fixed_stride_order": (1, 8), "flexible_layout": (4, 1)}
        self.assertEqual(strides, [layout_strides[triton_layout]])
        scaled, added = compiled([inp])
        self.assertEqual(scaled, inp.T * 6)
        self.assertEqual(added, inp.T * 4)

    @mock.patch.dict(_user_kernel_hops)
    def test_user_kernel_hop_unknown_layout_constraint(self):
        # An unknown constraint is reported with the DSL that returned it.
        from torch._inductor.compile_fx import compile_fx_inner
        from torch.fx.experimental.proxy_tensor import make_fx

        info = dataclasses.replace(
            scale_kernel_hop_info, get_layout_constraint=lambda: "unknown"
        )
        register_user_kernel_hop(info)

        def f(x):
            kwargs = {"x": x, "out": torch.empty_like(x)}
            out = scale_kernel_wrapper_functional(
                scale=2, kwargs=kwargs, tensors_to_clone=["out"]
            )["out"]
            return (out,)

        x = torch.randn(4)
        gm = make_fx(f, tracing_mode="fake")(x)
        msg = "Unknown layout constraint for scale user kernels: unknown"
        with self.assertRaisesRegex(RuntimeError, msg):
            compile_fx_inner(gm, [x])

    @common_utils.parametrize("value", ["needs_fixed_stride_order", "flexible_layout"])
    def test_triton_layout_constraint_config(self, value):
        info = get_user_kernel_hop_info(triton_kernel_wrapper_mutation)
        with inductor_config.patch(triton_kernel_default_layout_constraint=value):
            self.assertEqual(info.get_layout_constraint(), value)

    def test_triton_layout_constraint_config_checked(self):
        # The config module does not check values against their Literal type, so
        # Triton's getter does, and names the setting to fix.
        info = get_user_kernel_hop_info(triton_kernel_wrapper_mutation)
        setting = "triton_kernel_default_layout_constraint"
        msg = f"Unknown {setting}: fixed_stride_order"
        with (
            inductor_config.patch(setting, "fixed_stride_order"),
            self.assertRaisesRegex(RuntimeError, msg),
        ):
            info.get_layout_constraint()

    @requires_gpu
    def test_triton_kernel_mutation_type(self):
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch._subclasses.functional_tensor import (
            FunctionalTensor,
            FunctionalTensorMode,
        )

        def prep():
            x = torch.ones(4, device=GPU_TYPE, requires_grad=True)
            with FunctionalTensorMode():
                x_func = FunctionalTensor.to_functional(x)
            self.assertTrue(torch._is_functional_tensor(x_func.elem))
            return x_func

        # normal mutation only
        with FakeTensorMode():
            x_func = prep()

            with FunctionalTensorMode():
                x_func.mul_(2)

            self.assertFalse(
                torch._functionalize_are_all_mutations_hidden_from_autograd(x_func.elem)
            )

        # triton kernel mutation only
        with FakeTensorMode():
            x_func = prep()

            with FunctionalTensorMode():
                triton_kernel_wrapper_mutation(
                    kernel_idx=kernel_side_table.add_kernel(mul2_inplace_kernel),
                    constant_args_idx=kernel_side_table.add_constant_args(
                        {"n_elements": x_func.numel(), "BLOCK_SIZE": 16}
                    ),
                    grid=[(x_func.numel(),)],
                    tma_descriptor_metadata={},
                    kwargs={
                        "ptr": x_func,
                    },
                )

            self.assertTrue(
                torch._functionalize_are_all_mutations_hidden_from_autograd(x_func.elem)
            )

        # normal mutation + triton kernel mutation
        with FakeTensorMode():
            x_func = prep()

            with FunctionalTensorMode():
                x_func.mul_(2)
                triton_kernel_wrapper_mutation(
                    kernel_idx=kernel_side_table.add_kernel(mul2_inplace_kernel),
                    constant_args_idx=kernel_side_table.add_constant_args(
                        {"n_elements": x_func.numel(), "BLOCK_SIZE": 16}
                    ),
                    grid=[(x_func.numel(),)],
                    tma_descriptor_metadata={},
                    kwargs={
                        "ptr": x_func,
                    },
                )

            self.assertFalse(
                torch._functionalize_are_all_mutations_hidden_from_autograd(x_func.elem)
            )

    @requires_gpu
    def test_triton_kernel_clone_wekdeps(self):
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._inductor.choices import InductorChoices
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._inductor.virtualized import V
        from torch.fx.experimental.proxy_tensor import make_fx

        TENSOR_SIZE = 30_000_000
        BLOCK_SIZE = 1024

        @triton.jit
        def dual_output_kernel_with_inline_asm(
            in_ptr0,
            out_ptr0,
            out_ptr1,
            n_elements,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            result = x.to(tl.float32)
            tl.store(out_ptr0 + offsets, result, mask=mask)
            tl.store(out_ptr1 + offsets, result + x, mask=mask)

        kernel_side_table.reset_table()

        def f(x: torch.Tensor):
            full_default = torch.full(
                (TENSOR_SIZE,), 0.0, device=x.device, dtype=x.dtype
            )
            running_sum = torch.empty_like(x)
            running_sum.fill_(0.0)

            for _ in range(7):
                n_elements = full_default.numel()
                grid = (triton.cdiv(n_elements, BLOCK_SIZE), 1, 1)
                out = triton_kernel_wrapper_functional(
                    kernel_idx=kernel_side_table.add_kernel(
                        dual_output_kernel_with_inline_asm
                    ),
                    constant_args_idx=kernel_side_table.add_constant_args(
                        {"n_elements": n_elements, "BLOCK_SIZE": BLOCK_SIZE}
                    ),
                    grid=[grid],
                    tma_descriptor_metadata={},
                    kwargs={
                        "in_ptr0": x,
                        "out_ptr0": full_default,
                        "out_ptr1": full_default,
                    },
                    tensors_to_clone=["out_ptr0", "out_ptr1"],
                )
                dk_output = out["out_ptr0"]
                dv_output = out["out_ptr1"]
                running_sum = running_sum + dk_output + dv_output

            return (running_sum,)

        t = torch.rand(TENSOR_SIZE, device=GPU_TYPE)

        class NoFusionChoices(InductorChoices):
            def can_fuse(self, scheduler, node1, node2, shared_data_score) -> bool:
                return False

        gm = make_fx(f, tracing_mode="fake")(t)

        with V.set_choices_handler(NoFusionChoices()):
            log_stream, ctx = logs_to_string("torch._inductor.codecache", "output_code")
            with ctx():
                compiled_gm = compile_fx_inner(gm, [t])
                compiled_result = compiled_gm([t])[0]

            output_code = log_stream.getvalue()

        FileCheck().check("del buf3").check(
            "dual_output_kernel_with_inline_asm_0.run(x_1, buf0,"
        ).run(output_code)

        eager_result = f(t.clone())[0]
        self.assertEqual(eager_result, compiled_result)

    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_with_views(self, dynamic, backend):
        def call_triton_take_view(x: torch.Tensor):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            mul2_kernel[grid](x, output, n_elements, BLOCK_SIZE=16)
            return output

        def call_triton_return_view(x: torch.Tensor):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            mul2_kernel[grid](x, output, n_elements, BLOCK_SIZE=16)
            return output.view(4, 4)

        t = torch.rand(4, 4, device=GPU_TYPE)
        t_view = t.view(16)

        compiled_func = torch.compile(
            call_triton_take_view, backend=backend, fullgraph=True, dynamic=dynamic
        )
        self.assertEqual(2 * t_view, compiled_func(t_view))
        self.assertEqual(2 * t, compiled_func(t_view).view(4, 4))

        compiled_func = torch.compile(
            call_triton_return_view, backend=backend, fullgraph=True, dynamic=dynamic
        )
        self.assertEqual(2 * t_view, compiled_func(t).view(16))
        self.assertEqual(2 * t, compiled_func(t))

    @requires_gpu
    def test_no_nan_kernels(self):
        @triton.jit
        def add_one_kernel(
            in_ptr0,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            output = x + 1
            tl.store(out_ptr + offsets, output, mask=mask)

        def add_one(x, out):
            n_elements = x.numel()
            add_one_kernel[(n_elements,)](x, out, n_elements, BLOCK_SIZE=4)

        class AddOne(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                out = torch.empty_like(x)
                add_one(x, out)
                ctx.save_for_backward(out)
                return out

            @staticmethod
            def backward(ctx, grad):
                (saved,) = ctx.saved_tensors
                out = torch.empty_like(grad)
                add_one(saved, out)
                return out

        @torch.compile
        def f(x):
            return AddOne.apply(x)

        log_stream, ctx = logs_to_string("torch._inductor.codecache", "output_code")

        x = torch.randn(3, requires_grad=True, device=GPU_TYPE)
        with ctx():
            y = f(x)

        output_code = "\n".join(log_stream.getvalue().strip().split("\n")[3:]).strip()
        self.assertTrue(len(output_code) > 0, msg="output code is not empty")
        if inductor_config.cpp_wrapper:
            self.assertEqual(
                output_code.count("std::numeric_limits<double>::quiet_NaN()"), 0
            )
        else:
            self.assertEqual(output_code.count('float("nan")'), 0)
            self.assertEqual(output_code.count("float('nan')"), 0)

    @requires_gpu_and_triton
    def test_fp_self_sub_rewrite_preserves_nonfinite_semantics(self):
        def fn(x):
            a = x * x
            return a - a

        x = torch.randn(1024, device=GPU_TYPE)
        out, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(out, torch.zeros_like(out), atol=0, rtol=0)
        self.assertIn("tl.where", code)
        self.assertIn("libdevice.isinf", code)
        self.assertNotIn("'enable_fp_fusion': False", code)

        special = torch.tensor(
            [float("nan"), float("inf"), -float("inf"), 2.0],
            device=GPU_TYPE,
        )
        expected = fn(special)
        actual = torch.compile(fn, fullgraph=True)(special)
        torch.testing.assert_close(actual, expected, equal_nan=True)

    @requires_gpu_and_triton
    @common_utils.parametrize("per_subkernel", [False, True])
    def test_combo_fp_self_sub_rewrite(self, per_subkernel):
        def fn(a, b):
            c = a * a
            return c - c, b + 1

        a, b = (torch.rand(1024, device=GPU_TYPE) for _ in range(2))
        with inductor_config.patch(
            {
                "combo_kernels": True,
                "benchmark_combo_kernel": False,
                "combo_kernel_per_subkernel_blocks": per_subkernel,
                "combo_kernel_max_distance": -1,
                "combo_kernel_peak_memory_increase_gb": None,
                "combo_kernel_peak_memory_pct_threshold": None,
            }
        ):
            metrics.reset()
            actual, (code,) = run_and_get_code(torch.compile(fn), a, b)

        self.assertEqual(actual, fn(a, b), atol=0, rtol=0)
        self.assertEqual(metrics.generated_kernel_count, 1)
        self.assertIn("'combo_grid_meta':", code)
        self.assertIn("tl.where", code)
        self.assertNotIn("'enable_fp_fusion': False", code)

    @requires_gpu_and_triton
    def test_duplicate_mse_loss_operands_are_zero(self):
        torch.manual_seed(0)
        x = torch.randn(10000, device=GPU_TYPE)

        for op in (F.gelu, F.mish):

            def fn(x, op=op):
                return F.mse_loss(op(x), op(x), reduction="none").max()

            actual = torch.compile(fn, fullgraph=True)(x)
            self.assertEqual(actual, torch.zeros_like(actual), atol=0, rtol=0)

    @requires_gpu
    @common_utils.parametrize("grad_fn", [torch.no_grad, torch.enable_grad])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_with_grad_option(self, grad_fn, backend):
        def call_triton(x: torch.Tensor):
            with grad_fn():
                output = torch.zeros_like(x)
                n_elements = output.numel()
                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
                mul2_kernel[grid](x, output, n_elements, BLOCK_SIZE=16)
                return output

        t = torch.rand(5, device=GPU_TYPE)
        compiled_func = torch.compile(call_triton, backend=backend, fullgraph=True)
        self.assertEqual(2 * t, compiled_func(t))

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager"])
    def test_triton_kernel_in_place_omitted_default_arg(self, backend):
        @triton.jit
        def scale_kernel(
            out_ptr,
            in_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
            SCALE: "tl.constexpr" = 2.0,
        ):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, x * SCALE, mask=mask)

        def f(x):
            scale_kernel[(1,)](x, x, x.numel(), BLOCK_SIZE=16)
            return x

        t = torch.rand(5, device=GPU_TYPE)
        expected = 2 * t
        self.assertEqual(expected, torch.compile(f, backend=backend, fullgraph=True)(t))

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_inner_triton_function(self, backend):
        def f(x: torch.Tensor):
            @triton.jit
            def pow2_kernel(
                in_ptr0,
                out_ptr,
                n_elements,
                BLOCK_SIZE: "tl.constexpr",
            ):
                pid = tl.program_id(axis=0)
                block_start = pid * BLOCK_SIZE
                offsets = block_start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_elements
                x = tl.load(in_ptr0 + offsets, mask=mask)
                output = x * x
                tl.store(out_ptr + offsets, output, mask=mask)

            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            pow2_kernel[grid](x, output, n_elements, BLOCK_SIZE=16)
            return output

        t = torch.rand(5, device=GPU_TYPE)

        compiled_func = torch.compile(f, backend=backend, fullgraph=True)
        # TODO(oulgen): NYI - Support this
        # self.assertEqual(t * t, compiled_func(t))

    @requires_gpu
    @common_utils.parametrize("grad", [False, True])
    @common_utils.parametrize("dynamic", [False, True])
    @inductor_config.patch("implicit_fallbacks", False)
    def test_triton_kernel_no_clones(self, grad, dynamic):
        from torch._inductor.utils import run_and_get_code

        def call_triton(x: torch.Tensor, y: torch.Tensor, output: torch.Tensor):
            n_elements = output.numel()

            tmp = torch.add(x, 1)
            grid = (x.numel(),)
            add_kernel.run(
                x, y, output, n_elements, warmup=False, grid=grid, BLOCK_SIZE=16
            )

            return output, tmp

        t1 = torch.rand(5, device=GPU_TYPE, requires_grad=grad)
        t2 = torch.rand(5, device=GPU_TYPE, requires_grad=grad)
        o1 = torch.zeros_like(t1, requires_grad=grad)

        torch_add = call_triton(t1, t2, o1)
        metrics.reset()
        o2 = torch.zeros_like(t1, requires_grad=grad)
        test, (code,) = run_and_get_code(
            torch.compile(call_triton, dynamic=dynamic), t1, t2, o2
        )
        if not grad:
            self.assertEqual(metrics.generated_kernel_count, 1)
        self.assertEqual(torch_add, test)
        # These two asserts are not optimal since it requires original aten
        # to be in the metadata, so there might be false negatives
        self.assertNotIn(
            "aoti_torch_copy_" if inductor_config.cpp_wrapper else "aten.copy", code
        )
        self.assertNotIn(
            "aoti_torch_clone" if inductor_config.cpp_wrapper else "aten.clone", code
        )
        # The following checks that there are only the tensor output is in
        # the compiled graph
        if dynamic and grad:
            if inductor_config.cpp_wrapper:
                self.assertIn("output_handles[0] = ", code)
                self.assertIn("output_handles[1] = ", code)
            else:
                self.assertIn("return (buf0, s92, )", code)
        else:
            self.assertIn(
                "output_handles[0] = "
                if inductor_config.cpp_wrapper
                else "return (buf0, )",
                code,
            )

    @requires_gpu
    def test_triton_kernel_caching(self):
        from torch._inductor.utils import run_and_get_code

        def add_in_loop(
            x: torch.Tensor,
            y: torch.Tensor,
        ):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel_autotuned[grid](x, y, output, n_elements)
            return output

        def call_triton_add(
            x: torch.Tensor,
            y: torch.Tensor,
        ):
            for _ in range(4):
                x = add_in_loop(x, y)
            return x

        t1 = torch.ones(5, device=GPU_TYPE)
        t2 = torch.ones(5, device=GPU_TYPE)

        test, (code,) = run_and_get_code(torch.compile(call_triton_add), t1, t2)
        self.assertEqual(test, 5 * torch.ones(5, device=GPU_TYPE))
        self.assertTrue("add_kernel_autotuned_1.run" not in code)

    @requires_gpu
    def test_triton_kernel_caching_duplicate(self):
        from torch._inductor.utils import run_and_get_code

        class C:
            @triton.jit
            def pass_kernel(
                in_ptr0,
                out_ptr,
                n_elements,
                BLOCK_SIZE: "tl.constexpr",
            ):
                pid = tl.program_id(axis=0)
                block_start = pid * BLOCK_SIZE
                offsets = block_start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_elements
                x = tl.load(in_ptr0 + offsets, mask=mask)
                tl.store(out_ptr + offsets, x, mask=mask)

        class D:
            @triton.jit
            def pass_kernel(
                in_ptr0,
                out_ptr,
                n_elements,
                BLOCK_SIZE: "tl.constexpr",
            ):
                pid = tl.program_id(axis=0)
                block_start = pid * BLOCK_SIZE
                offsets = block_start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_elements
                x = tl.load(in_ptr0 + offsets, mask=mask)
                tl.store(out_ptr + offsets, x, mask=mask)

        def call_triton(x: torch.Tensor):
            output1 = torch.zeros_like(x)
            output2 = torch.zeros_like(x)
            n_elements = output1.numel()
            grid = (n_elements,)
            C.pass_kernel[grid](x, output1, n_elements, BLOCK_SIZE=16)
            D.pass_kernel[grid](x, output2, n_elements, BLOCK_SIZE=16)
            return output1 + output2

        t = torch.ones(5, device=GPU_TYPE)
        test, (code,) = run_and_get_code(torch.compile(call_triton), t)
        # Make sure we emitted two kernels here
        self.assertTrue(self._kernel_launched_in_code("pass_kernel_0", code))
        self.assertTrue(self._kernel_launched_in_code("pass_kernel_1", code))

    @requires_gpu
    def test_triton_kernel_various_args(self):
        @triton.autotune(
            configs=[triton.Config({"BLOCK_SIZE": 128})],
            key=[],
        )
        @triton.jit
        def pass_kernel(
            out_ptr,
            n_elements,
            dummy_None,
            dummy_empty,
            dummy_float,
            BLOCK_SIZE: "tl.constexpr",
            RANDOM_SIZE: "tl.constexpr",
        ):
            pass

        @torch.compile
        def call_triton(output):
            n_elements = output.numel()
            grid = (n_elements,)
            pass_kernel[grid](
                output,
                n_elements,
                None,
                torch.empty_like(output),
                3.1415926,
                RANDOM_SIZE=0,
            )
            return output

        output = torch.randn(5, device=GPU_TYPE)
        # Make sure this does not crash
        call_triton(output)

    @requires_gpu
    def test_triton_kernel_dependancies(self):
        def call_triton(
            x: torch.Tensor,
            y: torch.Tensor,
        ):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel_autotuned[grid](x, y, output, n_elements)
            output2 = torch.zeros_like(output)
            add_kernel_autotuned[grid](output, y, output2, n_elements)
            output3 = torch.add(output2, 1)
            return output3

        t1 = torch.rand(5, device=GPU_TYPE)
        t2 = torch.rand(5, device=GPU_TYPE)
        torch_result = call_triton(t1, t2)
        compiled_result = torch.compile(call_triton)(t1, t2)
        self.assertEqual(torch_result, compiled_result)

    @requires_gpu
    def test_triton_kernel_reinplace_inplaceable_pass(self):
        def call_triton(
            x: torch.Tensor,
            y: torch.Tensor,
        ):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel_autotuned[grid](x, y, output, n_elements)
            add_kernel_autotuned[grid](output, x, output, n_elements)
            return output

        t1 = torch.rand(5, device=GPU_TYPE)
        t2 = torch.rand(5, device=GPU_TYPE)
        torch_result = call_triton(t1, t2)
        compiled_result = torch.compile(call_triton)(t1, t2)
        self.assertEqual(torch_result, compiled_result)

    @requires_gpu
    @common_utils.parametrize("grad", [False, True])
    def test_triton_kernel_multi_kernel(self, grad):
        @triton.jit
        def mul2_and_add_and_zero_negatives_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
            ACTIVATION: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            indirection_kernel(
                in_ptr0,
                in_ptr0,
                n_elements,
                BLOCK_SIZE=BLOCK_SIZE,
                ACTIVATION="mul2_inplace_kernel",
            )
            indirection_kernel(
                in_ptr1,
                in_ptr1,
                n_elements,
                BLOCK_SIZE=BLOCK_SIZE,
                ACTIVATION="mul2_inplace_kernel",
            )
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            if ACTIVATION == "zero_negs":
                output = zero_negs(output)
            tl.store(out_ptr + offsets, output, mask=mask)

        @torch.compile
        def call_triton(
            x: torch.Tensor,
            y: torch.Tensor,
            xi: torch.Tensor,
            yi: torch.Tensor,
            output: torch.Tensor,
            outputi: torch.Tensor,
        ):
            n_elements = output.numel()

            grid = (x.numel(),)
            mul2_and_add_and_zero_negatives_kernel[grid](
                x, y, output, n_elements, BLOCK_SIZE=16, ACTIVATION="zero_negs"
            )
            mul2_and_add_and_zero_negatives_kernel[grid](
                xi, yi, outputi, n_elements, BLOCK_SIZE=16, ACTIVATION=None
            )

            return (output, outputi)

        t1 = torch.tensor(
            [-2.0, -1.0, 0.0, 1.0, 2.0], device=GPU_TYPE, requires_grad=grad
        )
        t2 = torch.tensor(
            [-2.0, -1.0, 0.0, 1.0, 2.0], device=GPU_TYPE, requires_grad=grad
        )
        float_result = 2 * t1 + 2 * t2
        float_result = float_result.where(float_result >= 0, 0.0)

        t1i = torch.randint(-2, 2, (5,), device=GPU_TYPE)
        t2i = torch.randint(-2, 2, (5,), device=GPU_TYPE)
        o = torch.zeros_like(t1, requires_grad=grad)
        oi = torch.zeros_like(t1i)
        int_result = 2 * t1i + 2 * t2i

        (result, resulti) = call_triton(t1, t2, t1i, t2i, o, oi)
        self.assertEqual(float_result, result)
        self.assertEqual(int_result, resulti)

    @requires_gpu
    def test_triton_kernel_constants(self):
        @triton.jit
        def mulC_kernel(
            in_ptr0,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
            CONSTANT_NAME: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE

            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            if CONSTANT_NAME == STRING_CONSTANT_C:
                output = CONSTANT_C * x
            if BOOL_CONSTANT_C:
                output *= CONSTANT_C
            tl.store(out_ptr + offsets, output, mask=mask)

        def call_triton(
            x: torch.Tensor,
        ):
            output = torch.zeros_like(x)
            n_elements = output.numel()

            grid = (x.numel(),)
            mulC_kernel[grid](
                x, output, n_elements, BLOCK_SIZE=16, CONSTANT_NAME="CONSTANT_C"
            )
            return output

        # Triton kernels capture global constants by their parse time value
        # not runtime value
        global CONSTANT_C
        prev_c = CONSTANT_C
        # If the behavior of triton kernels change, this test will fail
        CONSTANT_C = tl.constexpr(10)
        if CONSTANT_C == prev_c:
            raise AssertionError

        t = torch.randn(5, device=GPU_TYPE)
        torch_result = call_triton(t)
        compiled_result = torch.compile(call_triton)(t)

        self.assertEqual(torch_result, compiled_result)

        # reset back
        CONSTANT_C = prev_c

    @requires_gpu
    @common_utils.parametrize("grad", [False, True])
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("grid_type", [1, 2, 3])
    def test_triton_kernel_autotune(self, grad, dynamic, backend, grid_type):
        def call_triton(x: torch.Tensor, y: torch.Tensor, output: torch.Tensor):
            n_elements = output.numel()

            def grid_fn(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            if grid_type == 1:
                grid = (n_elements,)
            elif grid_type == 2:
                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            elif grid_type == 3:
                grid = grid_fn

            add_kernel_autotuned[grid](x, y, output, n_elements)
            return output

        t1 = torch.rand(256, device=GPU_TYPE, requires_grad=grad)
        t2 = torch.rand(256, device=GPU_TYPE, requires_grad=grad)
        output = torch.zeros_like(t1, requires_grad=grad)

        torch_add = call_triton(t1, t2, output)
        compiled_func = torch.compile(
            call_triton, backend=backend, fullgraph=True, dynamic=dynamic
        )

        output2 = torch.zeros_like(t1, requires_grad=grad)
        self.assertEqual(compiled_func(t1, t2, output2), torch_add)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @inductor_config.patch("unsafe_ignore_unsupported_triton_autotune_args", True)
    def test_triton_kernel_autotune_with_unsupported_args(self, backend):
        def call_triton(x: torch.Tensor, y: torch.Tensor):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            add_kernel_autotuned_with_unsupported_args[(n_elements,)](
                x, y, output, n_elements
            )
            return output

        t1 = torch.rand(256, device=GPU_TYPE)
        t2 = torch.rand(256, device=GPU_TYPE)

        torch_add = call_triton(t1, t2)
        compiled_func = torch.compile(call_triton, backend=backend, fullgraph=True)
        compiled_add = compiled_func(t1, t2)
        self.assertEqual(compiled_add, torch_add)

    @requires_gpu
    @common_utils.parametrize("grad", [False, True])
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("grid_type", [1, 2, 3])
    @common_utils.parametrize("tdlp", ["0", "1"])
    def test_triton_kernel_2d_autotune(self, grad, dynamic, backend, grid_type, tdlp):
        def call_triton(x: torch.Tensor, y: torch.Tensor, output: torch.Tensor):
            x_elements = output.size()[0]
            y_elements = output.size()[1]

            def grid_fn(meta):
                return (
                    triton.cdiv(x_elements, meta["BLOCK_SIZE_X"]),
                    triton.cdiv(y_elements, meta["BLOCK_SIZE_Y"]),
                )

            if grid_type == 1:
                grid = (x_elements, y_elements)
            elif grid_type == 2:
                grid = lambda meta: (
                    triton.cdiv(x_elements, meta["BLOCK_SIZE_X"]),
                    triton.cdiv(y_elements, meta["BLOCK_SIZE_Y"]),
                )
            elif grid_type == 3:
                grid = grid_fn

            add_kernel_2d_autotuned[grid](x, y, output, x_elements, y_elements)
            return output

        t1 = torch.rand((512, 256), device=GPU_TYPE, requires_grad=grad)
        t2 = torch.rand((512, 256), device=GPU_TYPE, requires_grad=grad)
        output = torch.zeros_like(t1, requires_grad=grad)

        torch_result = call_triton(t1, t2, output)

        with _dump_launch_params(tdlp):
            compiled_func = torch.compile(
                call_triton, backend=backend, fullgraph=True, dynamic=dynamic
            )
            output2 = torch.zeros_like(t1, requires_grad=grad)
            self.assertEqual(compiled_func(t1, t2, output2), torch_result)

    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    def test_triton_kernel_tracing(self, dynamic):
        def call_triton_add(
            x: torch.Tensor,
            y: torch.Tensor,
            grid_type: int,
            num=1,
            positional=False,
            autotuned=False,
        ):
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid_fn(meta):
                return (triton.cdiv(num, meta["BLOCK_SIZE"]),)

            if grid_type == 0:
                grid = (x.numel(),)
            elif grid_type == 1:
                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            elif grid_type == 2:
                grid = grid_fn
            else:
                grid = [x.numel()]

            if autotuned:
                capture_triton(add_kernel_autotuned)[grid](x, y, output, n_elements)
            else:
                if positional:
                    capture_triton(add_kernel)[grid](x, y, output, n_elements, 16)
                else:
                    capture_triton(add_kernel)[grid](
                        x, y, output, n_elements, BLOCK_SIZE=16
                    )

            return output

        t0 = torch.rand(5, device=GPU_TYPE, requires_grad=True)
        t1 = torch.rand(5, device=GPU_TYPE, requires_grad=True)
        t2 = torch.rand(5, device=GPU_TYPE, requires_grad=True)
        t3 = torch.rand(5, device=GPU_TYPE, requires_grad=True)
        torch_add = t2 + t3

        tests = [
            functools.partial(call_triton_add, grid_type=0),
            functools.partial(call_triton_add, grid_type=1),
            functools.partial(call_triton_add, grid_type=1, num=1, positional=True),
            functools.partial(call_triton_add, grid_type=2, num=200),
            functools.partial(call_triton_add, grid_type=3),
            functools.partial(call_triton_add, grid_type=0, autotuned=True),
            functools.partial(call_triton_add, grid_type=1, num=1, autotuned=True),
            functools.partial(call_triton_add, grid_type=2, num=200, autotuned=True),
            functools.partial(call_triton_add, grid_type=3, autotuned=True),
        ]
        from torch.fx.experimental.proxy_tensor import make_fx

        tracing_mode = "symbolic" if dynamic else "fake"

        for test in tests:
            gm = make_fx(test, tracing_mode=tracing_mode)(t0, t1)
            result = test(t2, t3)
            self.assertEqual(result, torch_add)

    @requires_gpu
    @common_utils.parametrize("grad", [False, True])
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @inductor_config.patch("implicit_fallbacks", False)
    def test_triton_kernel_native(self, grad, dynamic, backend):
        def call_triton_add(
            x: torch.Tensor,
            y: torch.Tensor,
            output: torch.Tensor,
            grid_type: int,
            num=1,
            positional=False,
        ):
            n_elements = output.numel()

            def grid_fn(meta):
                return (triton.cdiv(num, meta["BLOCK_SIZE"]),)

            if grid_type == 0:
                grid = (x.numel(),)
            elif grid_type == 1:
                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            else:
                grid = grid_fn

            if positional:
                add_kernel[grid](x, y, output, n_elements, 16)
            else:
                add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=16)

            return output

        t1 = torch.rand(5, device=GPU_TYPE, requires_grad=grad)
        t2 = torch.rand(5, device=GPU_TYPE, requires_grad=grad)
        o1 = torch.zeros_like(t1, requires_grad=grad)

        torch_add = t1 + t2

        # No Dynamo -- Make sure triton kernel works
        self.assertEqual(call_triton_add(t1, t2, o1, 1), torch_add)
        # No Dynamo -- Make sure triton kernel works (with positional BLOCK_SIZE)
        o2 = torch.zeros_like(t1, requires_grad=grad)
        self.assertEqual(call_triton_add(t1, t2, o2, 1, True), torch_add)

        # With Dynamo
        compiled_func = torch.compile(
            call_triton_add, backend=backend, fullgraph=True, dynamic=dynamic
        )
        # With simple kernel
        o3 = torch.zeros_like(t1, requires_grad=grad)
        self.assertEqual(compiled_func(t1, t2, o3, 0), torch_add)
        # With lambda kernel
        o4 = torch.zeros_like(t1, requires_grad=grad)
        self.assertEqual(compiled_func(t1, t2, o4, 1), torch_add)
        # With lambda kernel (with positional BLOCK_SIZE)
        o5 = torch.zeros_like(t1, requires_grad=grad)
        self.assertEqual(compiled_func(t1, t2, o5, 1, 1, True), torch_add)
        # With user defined function kernel
        o6 = torch.zeros_like(t1, requires_grad=grad)
        self.assertEqual(compiled_func(t1, t2, o6, 2, 200), torch_add)

    @requires_gpu
    def test_triton_kernel_mutation_not_mark_dirty(self):
        @torch.compile
        def f(x):
            n_elements = x.numel()
            add_kernel[(n_elements,)](x, x, x, n_elements, 16)
            return x

        x = torch.randn(5, device=GPU_TYPE, requires_grad=True)
        x_cloned = x.clone()
        out = x_cloned.sin()
        f(x_cloned)
        out.sum().backward()

    @requires_gpu
    @inductor_config.patch("allow_buffer_reuse", True)
    def test_triton_kernel_inputs_buffer_reuse(self):
        def _mul2(x):
            y = torch.empty_like(x)
            mul2_kernel[(10,)](
                in_ptr0=x,
                out_ptr=y,
                n_elements=x.numel(),
                BLOCK_SIZE=1,
            )
            return y

        @torch.compile
        def f(x):
            for _ in range(4):
                # The output of one kernel is the input to the next kernel, but
                # at some point we should reuse buffers not allocate new ones.
                x = _mul2(x)
            return x + 1

        x = torch.randn(10, device=GPU_TYPE, dtype=torch.float32)
        eager_out = f(x)
        compiled_out, (code,) = run_and_get_code(torch.compile(f), x)
        self.assertEqual(compiled_out, eager_out)

        # Check that we're allocating the minimal # of buffers.
        code_string = (
            "aoti_torch_empty_strided("
            if inductor_config.cpp_wrapper
            else f"empty_strided_{GPU_TYPE}((10, ), (1, ), torch.float32)"
        )
        num_bufs_allocated = code.count(code_string)
        self.assertEqual(num_bufs_allocated, 2)

        # Check we're reusing buffers if not allocating.
        num_bufs_reused = code.count(
            "// reuse" if inductor_config.cpp_wrapper else "# reuse"
        )
        self.assertEqual(num_bufs_reused, 3)

    @requires_gpu
    def test_triton_kernel_matmul_tracking(self):
        @triton.jit
        def ones_kernel(x_ptr, n_elements, BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = 1.0
            tl.store(x_ptr + offsets, x, mask=mask)

        @torch.compile
        def f(x):
            out = torch.zeros_like(x)
            ones_kernel[(4,)](out, 16, BLOCK_SIZE=16)
            return torch.mm(out, x) + 10

        x = torch.randn(4, 4, device=GPU_TYPE)
        torch_out = f(x)
        python_out = torch.mm(torch.ones(4, 4, device=GPU_TYPE), x) + 10
        self.assertEqual(torch_out, python_out)

    @requires_gpu
    def test_triton_kernel_strided_input(self):
        def f(inp):
            # left has strides [256, 1]
            left, right = torch.split(inp, [128, 128], dim=1)
            out = torch.empty_like(left)
            X_BLOCK_SIZE, Y_BLOCK_SIZE = 32, 16
            grid = (left.size(1) // X_BLOCK_SIZE, left.size(0) // Y_BLOCK_SIZE)
            double_strided_kernel[grid](
                in_ptr=left,
                out_ptr=out,
                in_y_stride=left.stride(0),
                out_y_stride=out.stride(0),
                X_BLOCK_SIZE=X_BLOCK_SIZE,
                Y_BLOCK_SIZE=Y_BLOCK_SIZE,
            )
            return out

        inp = torch.randn(64, 256, device=GPU_TYPE)

        eager_out = f(inp)
        compiled_out = torch.compile(f)(inp)
        self.assertEqual(compiled_out, eager_out)

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order"
    )
    @requires_gpu
    def test_layout_constraint_needs_fixed_stride_order(self):
        # Construct a custom op whose output strides are (1, 2)
        @torch.library.custom_op("mylib::weird_op_with_lowering", mutates_args={})
        def weird_op_with_lowering(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_strided((2, 2), (1, 2), dtype=x.dtype, device=x.device)

        @weird_op_with_lowering.register_fake
        def _(x):
            return torch.empty_strided((2, 2), (1, 2), dtype=x.dtype, device=x.device)

        # The lowering for the custom op produces output strides (2, 1).
        from torch._inductor.lowering import empty_strided, register_lowering

        @register_lowering(torch.ops.mylib.weird_op_with_lowering)
        def _(x):
            return empty_strided(
                x.shape, (2, 1), dtype=x.dtype, device=torch.device(GPU_TYPE, 0)
            )

        # Triton kernel that has different behavior depending on the input strides.
        @triton.jit
        def kernel(
            in_ptr0,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            output = offsets
            tl.store(out_ptr + offsets, output, mask=mask)

        def arange_out(x, out):
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            kernel[grid](x, out, n_elements, BLOCK_SIZE=4)

        def f(x):
            y = weird_op_with_lowering(x)
            # Inductor lowering will decide that y is better having strides (2, 1).
            # This is different from the strides at tracing time (1, 2).
            # Under the "needs_fixed_stride_order" config, inductor will coerce
            # y to have strides (1, 2) before passing it to arange_out.
            # If it doesn't, then the result will be different from eager mode.
            arange_out(x, y)
            return x + y

        x = torch.randn(2, 2, device=GPU_TYPE)
        eager_out = f(x)

        compiled_inductor_f = torch.compile(f, backend="inductor", fullgraph=True)
        compiled_inductor_out = compiled_inductor_f(x)
        self.assertEqual(compiled_inductor_out, eager_out)

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
        force_disable_caches=True,
    )
    @requires_gpu
    @parametrize("dynamic", [False, True])
    def test_layout_constraint_materializes_a_shared_input_once(self, dynamic):
        def f(x, y):
            z = (x * 2).relu()
            a = torch.empty_like(x)
            b = torch.empty_like(x)
            n_elements = x.numel()
            add_kernel[(n_elements // 16,)](z, z, a, n_elements, BLOCK_SIZE=16)
            add_kernel[(n_elements // 16,)](z, y, b, n_elements, BLOCK_SIZE=16)
            return a + b

        # 2D, so that dynamic shapes give symbolic strides.
        x = torch.randn(8, 8, device=GPU_TYPE)
        y = torch.randn(8, 8, device=GPU_TYPE)
        compiled_out, (graph,) = run_and_get_graph_lowering(
            torch.compile(f, fullgraph=True, dynamic=dynamic), x, y
        )
        self.assertEqual(compiled_out, f(x, y))
        kernels = [
            op for op in graph.operations if isinstance(op, UserDefinedTritonKernel)
        ]
        self.assertEqual(len(kernels), 2)
        shared_inputs = (
            kernels[0].kwargs["in_ptr0"],
            kernels[0].kwargs["in_ptr1"],
            kernels[1].kwargs["in_ptr0"],
        )
        self.assertEqual(len({arg.get_name() for arg in shared_inputs}), 1)

    def _check_written_input_apart(self, source, write, copy_kind="clone"):
        # One program, so its loads after the barrier see its stores.
        @triton.jit
        def store_then_load_transpose_kernel(
            x_ptr,
            xt_ptr,
            n_elements,
            ROWS: tl.constexpr,
            COLS: tl.constexpr,
            X_STRIDES: tl.constexpr,
            XT_STRIDES: tl.constexpr,
            BLOCK_SIZE: tl.constexpr,
        ):
            offsets = tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x_offsets = offsets // COLS * X_STRIDES[0] + offsets % COLS * X_STRIDES[1]
            xt_rows = offsets // ROWS
            xt_offsets = xt_rows * XT_STRIDES[0] + offsets % ROWS * XT_STRIDES[1]
            tl.store(x_ptr + x_offsets, tl.zeros([BLOCK_SIZE], tl.float32), mask=mask)
            tl.debug_barrier()
            xt = tl.load(xt_ptr + xt_offsets, mask=mask)
            tl.store(x_ptr + x_offsets, xt + 1, mask=mask)

        def cat_split(value):
            return torch.cat(value.split([3, 4], dim=1), dim=1)

        def split_cat(value):
            other = value.new_ones(2, value.shape[1])
            return torch.cat([value, other]).split([value.shape[0], 2])[0]

        def copy(value):
            if copy_kind == "clone":
                return value.clone()
            if copy_kind == "mul":
                return value * 1
            if copy_kind == "nested_split":
                return split_cat(split_cat(value))
            value = cat_split(value)
            return cat_split(value) if copy_kind == "nested_cat" else value

        def f(x, y):
            # z is realized before the second kernel unless it is pointwise.
            z = torch.mm(x, y) if source == "mm" else (x * 2).relu()
            # The kernel writes w and reads wt, which eager keeps apart, so a copy
            # must stay. Graph passes visit two copies in either order.
            if write == "both_read_first":
                read = copy(z)
                w = copy(z)
            else:
                w = copy(z) if write in ("copy", "both") else z
                read = copy(z) if write in ("source", "both") else z
            wt = read.T
            a = torch.zeros_like(z)
            if source in ("shared", "shared_noop", "shared_copy"):
                if source == "shared_noop":
                    shared = z * 1
                elif source == "shared_copy":
                    shared = read + 0
                else:
                    shared = z
                add_kernel[(1,)](shared, shared, a, z.numel(), BLOCK_SIZE=32)
            store_then_load_transpose_kernel[(1,)](
                w,
                wt,
                w.numel(),
                ROWS=w.shape[0],
                COLS=w.shape[1],
                X_STRIDES=w.stride(),
                XT_STRIDES=wt.stride(),
                BLOCK_SIZE=32,
            )
            # Returning w itself would realize z before the kernel is lowered.
            return a, w + 1

        # cat returns a contiguous tensor, and the layout constraint would copy a z
        # with other strides to match it, keeping the arguments apart anyway.
        x = torch.randn(7, 3, device=GPU_TYPE).T
        if copy_kind in ("cat", "nested_cat", "nested_split"):
            x = x.contiguous()
        y = torch.randn(7, 7, device=GPU_TYPE)
        compiled_out, (graph,) = run_and_get_graph_lowering(
            torch.compile(f, fullgraph=True), x, y
        )
        self.assertEqual(compiled_out, f(x, y))
        (kernel,) = [
            op
            for op in graph.operations
            if isinstance(op, UserDefinedTritonKernel) and "x_ptr" in op.kwargs
        ]
        self.assertNotEqual(
            kernel.kwargs["x_ptr"].get_name(), kernel.kwargs["xt_ptr"].get_name()
        )
        return graph

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
        force_disable_caches=True,
    )
    @requires_gpu
    @parametrize("source", ["pointwise", "shared", "mm"])
    @parametrize("write", ["copy", "source", "both", "both_read_first"])
    def test_layout_constraint_keeps_a_written_input_apart(self, source, write):
        self._check_written_input_apart(source, write)

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
        force_disable_caches=True,
    )
    @requires_gpu
    @parametrize("copy_kind", ["mul", "cat", "nested_cat", "nested_split"])
    @parametrize("write", ["copy", "source", "both", "both_read_first"])
    def test_layout_constraint_keeps_a_noop_copy_apart(self, copy_kind, write):
        # joint_graph.remove_no_ops drops z * 1, and a post-grad lowering pattern
        # drops cat(z.split(...)).
        self._check_written_input_apart("shared", write, copy_kind)

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
        force_disable_caches=True,
    )
    @requires_gpu
    @parametrize("source,write", [("shared_noop", "copy"), ("shared_copy", "source")])
    def test_layout_constraint_keeps_a_copy_apart_after_noop_removal(
        self, source, write
    ):
        # remove_no_ops first drops the earlier kernel's z * 1 or read + 0, which gives
        # z or read that node's metadata, whose storage is not the one their views'
        # metadata names, so the check must follow the graph instead of metadata.
        graph = self._check_written_input_apart(source, write, copy_kind="mul")
        first, second = [
            op for op in graph.operations if isinstance(op, UserDefinedTritonKernel)
        ]
        self.assertEqual(
            first.kwargs["in_ptr0"].get_name(), second.kwargs["xt_ptr"].get_name()
        )

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
        force_disable_caches=True,
    )
    @requires_gpu
    def test_layout_constraint_never_shares_a_written_input(self):
        # With the clone dropped, the kernel writes the pointwise z and reads z.T,
        # and the shared-storage pass must still leave them a copy each.
        checked = []
        written_args = lowering._written_args

        def check_written(fx_node, args, kwargs, fake_kwargs):
            if (
                fx_node.target is triton_kernel_wrapper_mutation
                and "x_ptr" in kwargs["kwargs"]
            ):
                kernel_args = kwargs["kwargs"]
                x = kernel_args["x_ptr"]
                self.assertIsInstance(x, ir.TensorBox)
                self.assertIsInstance(x.data, ir.StorageBox)
                view = kernel_args["xt_ptr"]
                while isinstance(view, (ir.TensorBox, ir.BaseView)):
                    view = view.data
                self.assertIs(view, x.data)
                checked.append(fx_node)
            return written_args(fx_node, args, kwargs, fake_kwargs)

        with (
            mock.patch(
                "torch._inductor.fx_passes.post_grad._aliased_by_writing_op",
                return_value=False,
            ) as guard,
            mock.patch.object(lowering, "_written_args", check_written),
        ):
            self._check_written_input_apart("pointwise", "copy")
        guard.assert_called()
        self.assertEqual(len(checked), 1)

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
        force_disable_caches=True,
    )
    @requires_gpu
    @parametrize("view_first", [False, True])
    @parametrize("use_eager_input_vals", [False, True])
    def test_layout_constraint_shares_input_with_transpose(
        self, view_first, use_eager_input_vals
    ):
        @triton.jit
        def add_strided_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            COLS0: tl.constexpr,
            COLS1: tl.constexpr,
            STRIDES0: tl.constexpr,
            STRIDES1: tl.constexpr,
            BLOCK_SIZE: tl.constexpr,
        ):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            offsets0 = offsets // COLS0 * STRIDES0[0] + offsets % COLS0 * STRIDES0[1]
            offsets1 = offsets // COLS1 * STRIDES1[0] + offsets % COLS1 * STRIDES1[1]
            mask = offsets < n_elements
            a = tl.load(in_ptr0 + offsets0, mask=mask)
            b = tl.load(in_ptr1 + offsets1, mask=mask)
            tl.store(out_ptr + offsets, a + b, mask=mask)

        def f(x):
            z = (x * 2).relu()
            a, b = (z.T, z) if view_first else (z, z.T)
            out = torch.empty(x.numel(), dtype=x.dtype, device=x.device)
            add_strided_kernel[(triton.cdiv(x.numel(), 32),)](
                a,
                b,
                out,
                x.numel(),
                COLS0=a.shape[1],
                COLS1=b.shape[1],
                STRIDES0=a.stride(),
                STRIDES1=b.stride(),
                BLOCK_SIZE=32,
            )
            return out

        run_node = GraphLowering.run_node
        lowered = []

        # The decomposition of the functional HOP copies eager_input_vals to the
        # mutation node (_propagate_user_kernel_eager_input_vals), so drop them
        # at lowering to take the constrain_to_fx_strides path.
        def lower_node(graph, n):
            if n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation:
                lowered.append("eager_input_vals" in n.meta)
                if not use_eager_input_vals:
                    n.meta.pop("eager_input_vals", None)
            return run_node(graph, n)

        x = torch.randn(7, 3, device=GPU_TYPE).T
        with mock.patch.object(GraphLowering, "run_node", lower_node):
            compiled_out, (graph,) = run_and_get_graph_lowering(
                torch.compile(f, fullgraph=True), x
            )
        self.assertEqual(lowered, [True])
        self.assertEqual(compiled_out, f(x))
        kernels = [
            op for op in graph.operations if isinstance(op, UserDefinedTritonKernel)
        ]
        self.assertEqual(len(kernels), 1)
        self.assertEqual(
            kernels[0].kwargs["in_ptr0"].get_name(),
            kernels[0].kwargs["in_ptr1"].get_name(),
        )

    @inductor_config.patch(
        triton_kernel_default_layout_constraint="needs_fixed_stride_order",
        force_disable_caches=True,
    )
    @requires_gpu
    def test_layout_constraint_preserves_missing_triton_scalar_metadata(self):
        @triton.jit
        def add_with_offset(in_ptr0, in_ptr1, out_ptr, OFFSET: tl.constexpr):
            offsets = tl.arange(0, 32)
            a = tl.load(in_ptr0 + offsets)
            b = tl.load(in_ptr1 + offsets)
            tl.store(out_ptr + offsets, a + b + OFFSET)

        def f(x):
            z = (x * 2).relu()
            out = torch.empty_like(z)
            add_with_offset[(1,)](z, z, out, OFFSET=0)
            return out

        run_node = GraphLowering.run_node
        written_args = lowering._written_args
        checked = []

        def lower_node(graph, node):
            if node.target is triton_kernel_wrapper_mutation:
                hop_kwargs = dict(node.kwargs)
                kernel_args = dict(hop_kwargs["kwargs"])
                constant_args_idx = hop_kwargs["constant_args_idx"]
                constants = dict(kernel_side_table.get_constant_args(constant_args_idx))
                # Keep OFFSET in the FX arguments so the side table cannot mask
                # the missing scalar metadata in the mutation analysis.
                if "OFFSET" in constants:
                    kernel_args["OFFSET"] = constants.pop("OFFSET")
                    hop_kwargs["kwargs"] = kernel_args
                    constant_args_idx = kernel_side_table.add_constant_args(constants)
                    hop_kwargs["constant_args_idx"] = constant_args_idx
                    node.kwargs = hop_kwargs
                self.assertEqual(kernel_args["OFFSET"], 0)
                fake_args, fake_kwargs = node.meta["eager_input_vals"]
                fake_kernel_args = {**fake_kwargs["kwargs"], "OFFSET": None}
                node.meta["eager_input_vals"] = (
                    fake_args,
                    {
                        **fake_kwargs,
                        "constant_args_idx": constant_args_idx,
                        "kwargs": fake_kernel_args,
                    },
                )
            return run_node(graph, node)

        def check_written(node, args, kwargs, fake_kwargs):
            result = written_args(node, args, kwargs, fake_kwargs)
            if node.target is triton_kernel_wrapper_mutation:
                self.assertEqual(kwargs["kwargs"]["OFFSET"], 0)
                self.assertIsNone(fake_kwargs["kwargs"]["OFFSET"])
                self.assertEqual(len(result), 1)
                self.assertIs(result[0], kwargs["kwargs"]["out_ptr"])
                checked.append(True)
            return result

        x = torch.randn(32, device=GPU_TYPE)
        with (
            mock.patch.object(GraphLowering, "run_node", lower_node),
            mock.patch.object(lowering, "_written_args", check_written),
        ):
            compiled_out, (graph,) = run_and_get_graph_lowering(
                torch.compile(f, fullgraph=True), x
            )
        self.assertEqual(checked, [True])
        self.assertEqual(compiled_out, f(x))
        (kernel,) = [
            op for op in graph.operations if isinstance(op, UserDefinedTritonKernel)
        ]
        self.assertEqual(
            kernel.kwargs["in_ptr0"].get_name(), kernel.kwargs["in_ptr1"].get_name()
        )

    @unittest.skipIf(not has_triton_package(), "requires triton")
    def test_config_to_dict_keeps_ctas_per_cga(self):
        import triton

        from torch._inductor.runtime.triton_heuristics import (
            _pop_config_kwargs,
            config_to_dict,
        )

        # triton.Config keeps a list as it is given; setting the attribute works
        # with any Triton.
        cfg = triton.Config({"BLOCK": 64})
        cfg.ctas_per_cga = [2, 1, 1]
        cfg_dict = config_to_dict(cfg)
        self.assertIsInstance(cfg_dict["ctas_per_cga"], tuple)
        # A JSON round trip turns the cluster shape into a list.
        for d in (cfg_dict, json.loads(json.dumps(cfg_dict))):
            ctas_per_cga = _pop_config_kwargs({**d})["ctas_per_cga"]
            self.assertIsInstance(ctas_per_cga, tuple)
            self.assertEqual(ctas_per_cga, (2, 1, 1))

    @unittest.skipIf(not has_triton_package(), "requires triton")
    def test_config_from_dict_restores_ctas_per_cga(self):
        import triton

        from torch._inductor.runtime.triton_compat import _triton_config_has
        from torch._inductor.runtime.triton_heuristics import (
            config_from_dict,
            config_to_dict,
        )

        if not _triton_config_has("ctas_per_cga"):
            raise unittest.SkipTest("triton.Config has no ctas_per_cga")
        cfg_dict = config_to_dict(triton.Config({"BLOCK": 64}, ctas_per_cga=(2, 1, 1)))
        for d in (cfg_dict, json.loads(json.dumps(cfg_dict))):
            config = config_from_dict(d)
            self.assertIsInstance(config.ctas_per_cga, tuple)
            self.assertEqual(config.ctas_per_cga, (2, 1, 1))
            self.assertEqual(config.kwargs, {"BLOCK": 64})

    @requires_gpu
    def test_triton_kernel_strided_input_nonzero_offset(self):
        def f(inp):
            # right has strides [256, 1] and storage offset 128
            left, right = torch.split(inp, [128, 128], dim=1)
            out = torch.empty_like(right)
            X_BLOCK_SIZE, Y_BLOCK_SIZE = 32, 16
            grid = (right.size(1) // X_BLOCK_SIZE, right.size(0) // Y_BLOCK_SIZE)
            double_strided_kernel[grid](
                in_ptr=right,
                out_ptr=out,
                in_y_stride=right.stride(0),
                out_y_stride=out.stride(0),
                X_BLOCK_SIZE=X_BLOCK_SIZE,
                Y_BLOCK_SIZE=Y_BLOCK_SIZE,
            )
            return out

        inp = torch.randn(64, 256, device=GPU_TYPE)

        eager_out = f(inp)
        compiled_out = torch.compile(f)(inp)
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    def test_triton_kernel_slice_and_view_input(self):
        def f(inp):
            # left has strides [256, 1]
            left = inp[:, :128]
            left = left.view(64, 4, 32)
            out = torch.empty_like(left)
            X_BLOCK_SIZE, Y_BLOCK_SIZE = 32, 16
            grid = (
                (left.size(1) * left.size(2)) // X_BLOCK_SIZE,
                left.size(0) // Y_BLOCK_SIZE,
            )
            double_strided_kernel[grid](
                in_ptr=left,
                out_ptr=out,
                in_y_stride=left.stride(0),
                out_y_stride=out.stride(0),
                X_BLOCK_SIZE=X_BLOCK_SIZE,
                Y_BLOCK_SIZE=Y_BLOCK_SIZE,
            )
            return out + left

        inp = torch.randn(64, 256, device=GPU_TYPE)

        eager_out = f(inp)
        compiled_out = torch.compile(f)(inp)
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @common_utils.parametrize("gap", [1, 2])
    def test_triton_kernel_mutated_offset_view_not_miscompiled(self, gap):
        # Functionalizing a mutated pointer arg used to clone the view itself, via an
        # as_strided spanning storage_offset + span elements of the *base* storage.
        # Once Inductor realized the view as its own buffer that extent was past the
        # end, and the copy kernel read out of bounds with no mask -- returning freed
        # memory for the elements the kernel chose not to write.
        # gap=1 gives a dense row; gap=2 makes the view non-dense, so its clone has
        # to materialize the gaps between elements as well.
        @triton.jit
        def maybe_fill_kernel(
            out_ptr, do_write, n_cols, GAP: tl.constexpr, BLOCK: tl.constexpr
        ):
            # do_write has to stay a runtime arg: as a tl.constexpr Triton folds
            # the store away and the pointer is no longer seen as mutated.
            if do_write != 0:
                offs = tl.arange(0, BLOCK)
                tl.store(out_ptr + offs * GAP, 1.0, mask=offs < n_cols)

        # The skipped row is the detector, and two things decide whether it detects
        # anything. Its contents must be something stale memory cannot return by luck:
        # a zeros base caught nothing at gap=1 because the over-extent read came back
        # zeroed as well, and a uniform fill is matched whenever the read lands in
        # another copy of that fill, so use one distinct value per element. And the
        # row has to sit far enough from offset 0 that the read overshoots by several
        # rows -- at skipped_row=1 it lands one row short and finds the same values it
        # was supposed to read, which is a pass for the wrong reason.
        n_cols, n_rows, skipped_row = 256, 8, 7
        width = n_cols * gap

        def make_base():
            return torch.arange(
                1, n_rows * width + 1, dtype=torch.float32, device=GPU_TYPE
            ).reshape(n_rows, width)

        def f():
            base = make_base()
            for i in range(n_rows):
                row = base[i : i + 1, ::gap]  # storage_offset = i * width
                maybe_fill_kernel[(1,)](
                    row, 0 if i == skipped_row else 1, n_cols, GAP=gap, BLOCK=n_cols
                )
                # The write-back is what forces the view to be realized as its own
                # buffer, which is what used to put the as_strided out of bounds.
                base[i : i + 1, ::gap] = row
            return base

        expected = make_base()
        for i in range(n_rows):
            if i != skipped_row:
                expected[i, ::gap] = 1.0
        self.assertEqual(f(), expected)
        self.assertEqual(torch.compile(f, fullgraph=True)(), expected)

    @requires_gpu
    @common_utils.parametrize("bind", ["slice", "set_"])
    def test_triton_kernel_mutated_no_base_arg(self, bind):
        # The other test's views are built inside the graph, so they always have a
        # _base. A mutated arg reaches clone_mutated_arg's base=None fallback when
        # it is a graph input instead: a placeholder is rebuilt from metadata, which
        # drops whatever _base the caller's tensor had. Tensor.set_() gets there too,
        # but only from the caller -- inside a compiled region it graph breaks.
        # base=None is right here, because such an arg lowers to an InputBuffer,
        # whose storage-relative offset Inductor rebases onto the incoming pointer.
        @triton.jit
        def half_fill_kernel(out_ptr, n_cols, GAP: tl.constexpr, BLOCK: tl.constexpr):
            # Skips the upper half, so a clone that read outside the arg shows up as
            # garbage in elements the kernel never wrote.
            offs = tl.arange(0, BLOCK)
            tl.store(out_ptr + offs * GAP, 1.0, mask=offs < n_cols // 2)

        n_cols, gap = 256, 2
        width = n_cols * gap

        def make_arg():
            base = torch.arange(
                2 * width, device=GPU_TYPE, dtype=torch.float32
            ).reshape(2, width)
            if bind == "slice":
                return base[1:2, ::gap]
            return torch.empty(0, device=GPU_TYPE).set_(
                base.untyped_storage(), width, (n_cols,), (gap,)
            )

        def f(x):
            half_fill_kernel[(1,)](x, n_cols, GAP=gap, BLOCK=n_cols)
            return x.clone()

        expected = make_arg().clone()
        expected[..., : n_cols // 2] = 1.0
        self.assertEqual(f(make_arg()), expected)

        from torch._higher_order_ops import user_kernel_hop
        from torch._prims_common import is_non_overlapping_and_dense_or_false

        with mock.patch.object(
            user_kernel_hop,
            "clone_mutated_arg",
            wraps=user_kernel_hop.clone_mutated_arg,
        ) as clone_mock:
            self.assertEqual(torch.compile(f, fullgraph=True)(make_arg()), expected)
        # A dense arg, or one at offset 0, would take a different branch and leave
        # this test covering nothing, so pin all three at the call site.
        self.assertTrue(clone_mock.call_args_list)
        for call in clone_mock.call_args_list:
            _, val, tensor_bases = call.args
            self.assertFalse(is_non_overlapping_and_dense_or_false(val))
            self.assertNotEqual(val.storage_offset(), 0)
            self.assertFalse(tensor_bases)

    @requires_gpu
    def test_triton_kernel_mutated_offset_view_inference_mode(self):
        # The gapped regression above traces with view tracking on, so the mutated
        # arg always carries a _base. inference_mode disables ADInplaceOrView;
        # FunctionalTensor records ancestry in _inference_mode_base instead, but only
        # under the export configs that populate it. If the base is lost here the
        # clone goes back to spanning storage_offset + span of a buffer sized to the
        # view alone -- either the original silent miscompile, or the InductorError
        # the as_strided extent check now raises for it. Both fail this test.
        @triton.jit
        def maybe_fill_kernel(
            out_ptr, do_write, n_cols, GAP: tl.constexpr, BLOCK: tl.constexpr
        ):
            if do_write != 0:
                offs = tl.arange(0, BLOCK)
                tl.store(out_ptr + offs * GAP, 1.0, mask=offs < n_cols)

        n_cols, n_rows, skipped_row, gap = 256, 8, 7, 2
        width = n_cols * gap

        def make_base():
            return torch.arange(
                1, n_rows * width + 1, dtype=torch.float32, device=GPU_TYPE
            ).reshape(n_rows, width)

        def f():
            base = make_base()
            for i in range(n_rows):
                row = base[i : i + 1, ::gap]
                maybe_fill_kernel[(1,)](
                    row, 0 if i == skipped_row else 1, n_cols, GAP=gap, BLOCK=n_cols
                )
                base[i : i + 1, ::gap] = row
            return base

        from torch._higher_order_ops import user_kernel_hop

        with torch.inference_mode():
            expected = make_base()
            for i in range(n_rows):
                if i != skipped_row:
                    expected[i, ::gap] = 1.0
            with mock.patch.object(
                user_kernel_hop,
                "clone_mutated_arg",
                wraps=user_kernel_hop.clone_mutated_arg,
            ) as clone_mock:
                self.assertEqual(torch.compile(f, fullgraph=True)(), expected)
        # Numerics are the contract; this pins the mechanism, so a change that stops
        # threading the base fails here instead of passing on whatever memory holds.
        self.assertTrue(clone_mock.call_args_list)
        self.assertTrue(any(call.args[2] for call in clone_mock.call_args_list))

    @requires_gpu
    def test_triton_kernel_mutated_column_slice_of_intermediate(self):
        # Regression for the minimal repro in #161115, the shape that reaches this
        # from real workloads: the mutated arg is a contiguous column prefix of an
        # intermediate, so it is non-dense with a large row stride but a zero
        # storage_offset. Cloning it through as_strided spans
        # row_stride * (rows - 1) + cols elements of a buffer allocated for
        # rows * cols, so the clone is filled from past the end of that buffer and
        # every value the kernel reads back is whatever the memory held.
        # n_rows matters: below about 64 Inductor keeps the view inside the
        # workspace buffer and there is nothing out of bounds to catch, and far
        # above it the read runs off the allocation into a hard CUDA fault that
        # would take the rest of the suite with it.
        @triton.jit
        def scale_inplace_kernel(x_ptr, row_stride, n_cols, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            mask = offs < n_cols
            vals = tl.load(x_ptr + row * row_stride + offs, mask=mask)
            tl.store(x_ptr + row * row_stride + offs, vals * 2.0, mask=mask)

        n_rows, width, n_cols = 64, 4096, 512

        def f(base):
            workspace = torch.tanh(base)
            x = workspace[:, :n_cols]
            scale_inplace_kernel[(n_rows,)](x, x.stride(0), n_cols, BLOCK=n_cols)
            return x

        base = torch.randn(n_rows, width, device=GPU_TYPE)
        expected = torch.tanh(base)[:, :n_cols] * 2.0
        self.assertEqual(torch.compile(f, fullgraph=True)(base), expected)

    @requires_gpu
    @largeTensorTest("6GB", device=GPU_TYPE)
    def test_triton_kernel_mutated_offset_view_large_tensor(self):
        # The bug itself is shape-independent -- the same over-extent read is emitted
        # at any size. What only a base past 2**31 elements covers is index width:
        # Inductor has to promote its own generated kernels to int64, and an int32
        # index would wrap and corrupt the row the kernel leaves alone.
        @triton.jit
        def maybe_fill_kernel(out_ptr, do_write, n_elements, BLOCK: tl.constexpr):
            if do_write != 0:
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                tl.store(out_ptr + offs, 1, mask=offs < n_elements)

        n_cols, n_rows, skipped_row, block = 2**30 + 1024, 2, 1, 1024
        fill = 7  # not zero, so stale memory reading back zeroed is still a failure
        self.assertGreater(n_rows * n_cols, torch.iinfo(torch.int32).max)

        def f():
            base = torch.full((n_rows, n_cols), fill, device=GPU_TYPE, dtype=torch.int8)
            for i in range(n_rows):
                row = base[i : i + 1]
                maybe_fill_kernel[(triton.cdiv(n_cols, block),)](
                    row, 0 if i == skipped_row else 1, n_cols, BLOCK=block
                )
                base[i : i + 1] = row
            return base

        out = torch.compile(f, fullgraph=True)()
        # min/max per row rather than a full compare, which would need another copy
        # of a multi-gigabyte tensor.
        for i in range(n_rows):
            want = fill if i == skipped_row else 1
            self.assertEqual(out[i].min().item(), want)
            self.assertEqual(out[i].max().item(), want)

    @requires_gpu
    def test_triton_kernel_fallback(self):
        def f(x, y):
            out = torch.zeros_like(x)
            out2 = torch.zeros_like(x)
            # torch.mm is ExternKernelOut
            add_kernel[(4,)](x, torch.mm(x, y), out, 4, 16)
            # torch.sort creates fallback kernel and hence MultiOutput
            add_kernel[(4,)](x, torch.sort(y).values, out, 4, 16)
            return out, out2

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)
        eager_out = f(x, y)
        compiled_out = torch.compile(f)(x, y)
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    def test_triton_kernel_to_cpu(self):
        def f(x, y):
            out = torch.zeros_like(x)
            add_kernel[(1,)](x, y, out, 16, 16)
            out_cpu = out.cpu() + 1
            return out_cpu

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)
        eager_out = f(x, y)
        compiled_out = torch.compile(f)(x, y)
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    def test_triton_kernel_out_of_order(self):
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            BLOCK_SIZE: "tl.constexpr",
            out_ptr,
            n_elements,
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        def f(x, y):
            out = torch.zeros_like(x)
            n_elements = x.numel()
            add_kernel[(n_elements,)](x, y, 4, out, n_elements)
            return out

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        eager_out = f(x, y)
        compiled_out = torch.compile(f)(x, y)
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @dynamo_config.patch(capture_dynamic_output_shape_ops=True)
    @dynamo_config.patch(capture_scalar_outputs=True)
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_unbacked_shape_tensor(self, backend):
        @triton.jit
        def square(
            in_ptr,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            output = x * x
            tl.store(out_ptr + offsets, output, mask=mask)

        def f(x):
            x = x[x > 2]
            n_elements = x.numel()
            output = torch.zeros_like(x)
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            square[grid](x, output, n_elements, BLOCK_SIZE=16)
            return output

        x = torch.randn(4, device=GPU_TYPE)
        eager_out = f(x)
        compiled_out = torch.compile(f, fullgraph=True, backend=backend)(x)
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @common_utils.parametrize("dump_launch_params", ["0", "1"])
    @common_utils.parametrize("dynamic", [False, True])
    def test_triton_kernel_equal_to_1_arg(self, dynamic, dump_launch_params):
        @triton.jit
        def add_kernel_half_n_elements(
            in_ptr0,
            in_ptr1,
            out_ptr,
            half_n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < half_n_elements * 2
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        def f(x, y):
            out = torch.empty_like(x)
            half_n_elements = x.numel() // 2
            add_kernel_half_n_elements[(half_n_elements,)](
                x, y, out, half_n_elements, BLOCK_SIZE=16
            )
            return out

        x = torch.randn(2, device=GPU_TYPE)
        y = torch.randn(2, device=GPU_TYPE)
        eager_out = f(x, y)

        with _dump_launch_params(dump_launch_params):
            compiled_out, sources = run_and_get_code(
                torch.compile(f, dynamic=dynamic), x, y
            )

            if triton_version_uses_attrs_dict():
                self.assertFalse("equal_to" in sources[0])
            else:
                if dynamic:
                    # when half_n_elements passed to the Triton kernel is
                    # dynamic, equal_to_1 specialization can't be enforced

                    # also, equal_to_1 specialization doesn't occur (or appear in the signature)
                    # for newer versions of triton (i.e. the ones where triton_version_uses_attrs_dict() == True)
                    self.assertTrue(_triton_get_ast_equal_to_str(()) in sources[0])
                else:
                    self.assertTrue(_triton_get_ast_equal_to_str((3,)) in sources[0])
            self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    def test_triton_kernel_equal_to_1_float_arg(self, dynamic):
        def f(x, y):
            out = torch.empty_like(x)
            n_elements = x.numel()
            scaling_factor = (n_elements**0) / 1.0
            add_kernel_with_scaling[(n_elements,)](
                x,
                y,
                out,
                n_elements,
                scaling_factor,
                BLOCK_SIZE=16,
            )
            return out

        x = torch.randn(2, device=GPU_TYPE)
        y = torch.randn(2, device=GPU_TYPE)
        eager_out = f(x, y)
        compiled_out, sources = run_and_get_code(
            torch.compile(f, dynamic=dynamic), x, y
        )

        # float 1.0 (both literal or symbolic)
        # should not be added to equal_to_1
        if not triton_version_uses_attrs_dict():
            self.assertTrue(_triton_get_ast_equal_to_str(()) in sources[0])
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    def test_triton_kernel_with_imported_module(self):
        @triton.jit
        def add_kernel_with_imported_module(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = alias_triton.language.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + alias_tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = alias_tl.load(in_ptr0 + offsets, mask=mask)
            y = alias_tl.load(in_ptr1 + offsets, mask=mask)
            alias_tl.store(out_ptr + offsets, x + y, mask=mask)

        def f(x, y):
            out = torch.empty_like(x)
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel_with_imported_module[grid](x, y, out, n_elements, BLOCK_SIZE=16)
            return out

        x = torch.randn(33, device=GPU_TYPE)
        y = torch.randn_like(x)
        eager_out = f(x, y)
        compiled_out = torch.compile(f, fullgraph=True)(x, y)

        self.assertEqual(eager_out, x + y)
        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON or HAS_XPU_AND_TRITON,
        "requires CUDA or XPU libdevice",
    )
    def test_triton_kernel_with_imported_submodule(self):
        @triton.jit
        def divide_kernel_with_imported_submodule(
            in_ptr,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            output = alias_libdevice.fast_dividef(x, 3.14)
            tl.store(out_ptr + offsets, output, mask=mask)

        def f(x):
            out = torch.empty_like(x)
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            divide_kernel_with_imported_submodule[grid](
                x, out, n_elements, BLOCK_SIZE=16
            )
            return out

        x = torch.randn(33, device=GPU_TYPE)
        eager_out = f(x)
        compiled_out = torch.compile(f, fullgraph=True)(x)

        self.assertEqual(eager_out, x / 3.14)
        self.assertEqual(compiled_out, eager_out)

    @unittest.skipIf(not has_triton_package(), "requires triton")
    def test_triton_kernel_source_ignores_unrelated_module(self):
        import triton

        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        # This synthetic fixture is only inspected, never compiled or launched.
        @triton.jit
        def kernel():
            return sys.maxsize

        source = user_defined_triton_kernel_transitive_closure_source_code(kernel)
        self.assertNotIn("import sys", source)
        self.assertNotIn("from sys", source)

    @unittest.skipIf(not has_triton_package(), "requires triton")
    def test_triton_kernel_source_imports_math(self):
        import triton

        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        # This synthetic fixture is only inspected, never compiled or launched.
        @triton.jit
        def kernel():
            return math.log(2)

        source = user_defined_triton_kernel_transitive_closure_source_code(kernel)
        self.assertIn("import math as math", source)

    @requires_gpu
    def test_triton_kernel_with_imported_symbol(self):
        @triton.jit
        def add_kernel_with_imported_symbol(
            in_ptr,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            output = fast_dividef(x, 3.14)
            tl.store(out_ptr + offsets, output, mask=mask)

        def f(x):
            out = torch.empty_like(x)
            n_elements = x.numel()
            add_kernel_with_imported_symbol[(n_elements,)](
                x, out, n_elements, BLOCK_SIZE=16
            )
            return out

        x = torch.randn(4, device=GPU_TYPE)
        eager_out = f(x)
        compiled_out = torch.compile(f)(x)

        self.assertEqual(compiled_out, eager_out)

    @unittest.skipIf(
        not HAS_GPU or not hasattr(triton, "constexpr_function"),
        "newer triton version required",
    )
    def test_triton_kernel_with_constexpr_function(self):
        @triton.jit
        def kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)

            FIRST_DIM: tl.constexpr = x.shape[0]
            output = x + log2(FIRST_DIM)
            tl.store(output_ptr + offsets, output, mask=mask)

        def f(x):
            out = torch.zeros_like(x)
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            kernel[grid](x, out, n_elements, BLOCK_SIZE=16)
            return out

        x = torch.randn(16, device=GPU_TYPE)
        eager_out = f(x)
        compiled_out, (triton_code,) = run_and_get_code(
            torch.compile(f, fullgraph=True), x
        )

        self.assertIn("@triton.constexpr_function", triton_code)
        self.assertEqual(compiled_out, eager_out)

    @unittest.skipIf(
        not HAS_GPU or not hasattr(triton, "constexpr_function"),
        "newer triton version required",
    )
    def test_triton_kernel_with_constexpr_dtype_annotations(self):
        """
        Test that constexpr functions with dtype type annotations work correctly.
        This tests the fix for proper handling of:
        1. Type annotations using triton.language.core.dtype
        2. Dtype instances (int8, uint8, etc.) that lack __name__ attribute
        3. Function name aliasing
        """

        @triton.jit
        def kernel_with_dtype_annotation(out_ptr, n: tl.constexpr):
            offs = tl.arange(0, n)
            x = tl.full([n], 1.0, dtype=tl.float32)
            y = _dtype_helper_test(x)
            tl.store(out_ptr + offs, y.to(tl.float32, bitcast=True))

        def f(n):
            out = torch.empty(n, device=GPU_TYPE)
            kernel_with_dtype_annotation[(1,)](out, n)
            return out

        n = 8
        eager_out = f(n)
        compiled_out, kernels = run_and_get_kernels(torch.compile(f, fullgraph=True), n)
        triton_code = "\n".join(kernels)

        # Verify the generated code has proper imports
        self.assertIn("from triton.language.core import dtype as dtype", triton_code)
        self.assertIn("@triton.constexpr_function", triton_code)
        self.assertIn("_get_int_dtype_test = get_int_dtype", triton_code)
        # Verify dtype instances are emitted correctly
        self.assertIn("int8 = tl.int8", triton_code)
        self.assertIn("@triton.jit", triton_code)
        self.assertIn("def _dtype_helper_test", triton_code)

        # Verify correctness
        self.assertEqual(compiled_out, eager_out)
        self.assertTrue(torch.all(compiled_out == 1.0).item())

    @requires_gpu
    def test_triton_kernel_with_imported_symbol_with_custom_name(self):
        @triton.jit
        def add_kernel_with_imported_symbol(
            in_ptr,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            output = my_fast_dividef(x, 3.14)
            tl.store(out_ptr + offsets, output, mask=mask)

        def f(x):
            out = torch.empty_like(x)
            n_elements = x.numel()
            add_kernel_with_imported_symbol[(n_elements,)](
                x, out, n_elements, BLOCK_SIZE=16
            )
            return out

        x = torch.randn(4, device=GPU_TYPE)
        eager_out = f(x)
        compiled_out = torch.compile(f)(x)

        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @common_utils.parametrize("size", [4, 16])
    @common_utils.parametrize("dynamic", [False, True])
    def test_triton_kernel_different_shapes(self, size, dynamic):
        from torch._inductor.utils import run_and_get_code

        def f(x, y, xx, yy):
            n_elements = x.numel()
            output_1 = torch.zeros_like(x)
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, y, output_1, n_elements, BLOCK_SIZE=4)

            n_elements = xx.numel()
            output_2 = torch.zeros_like(xx)
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](xx, yy, output_2, n_elements, BLOCK_SIZE=4)

            return output_1, output_2

        x = torch.rand(size, device=GPU_TYPE)
        y = torch.rand(size, device=GPU_TYPE)
        xx = torch.rand(size, size, device=GPU_TYPE)
        yy = torch.rand(size, size, device=GPU_TYPE)
        args = [x, y, xx, yy]

        eager_out = f(*args)
        compiled_out, (code,) = run_and_get_code(
            torch.compile(f, fullgraph=True, dynamic=dynamic, backend="inductor"), *args
        )
        if size == 4 and not dynamic:
            # Produce 2 kernels due to divisibility
            self.assertTrue(self._kernel_launched_in_code("add_kernel_0", code))
            self.assertTrue(self._kernel_launched_in_code("add_kernel_1", code))
        else:
            # size == 16 or dynamic
            # Only one kernel
            self.assertTrue(self._kernel_launched_in_code("add_kernel_0", code))
            self.assertFalse(self._kernel_launched_in_code("add_kernel_1", code))

        self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_triton_dtype(self, dynamic, backend):
        @triton.jit
        def add_kernel_with_dtype(
            in_ptr0,
            in_ptr1,
            out_ptr,
            dtype: "tl.constexpr",
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask).to(dtype)
            y = tl.load(in_ptr1 + offsets, mask=mask).to(dtype)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        def f(x, y, dtype_torch, dtype_triton):
            output = torch.zeros_like(x).to(dtype=dtype_torch)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel_with_dtype[grid](
                x, y, output, dtype_triton, n_elements, BLOCK_SIZE=4
            )
            return output

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        args_list = [(x, y, torch.float32, tl.float32)]
        if GPU_TYPE == "xpu" or torch.cuda.is_bf16_supported(including_emulation=False):
            args_list.append((x, y, torch.bfloat16, tl.bfloat16))

        for args in args_list:
            eager_out = f(*args)
            compiled_out = torch.compile(
                f, fullgraph=True, backend=backend, dynamic=dynamic
            )(*args)
            self.assertEqual(compiled_out, eager_out)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_special_kwargs_with_autotune(self, backend):
        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 128}),
                triton.Config({"BLOCK_SIZE": 64}),
            ],
            key=["n_elements"],
        )
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        @torch.compile(fullgraph=True, backend=backend)
        def f(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](
                x,
                y,
                output,
                n_elements,
                num_warps=8,
                num_stages=3,
            )
            return output

        x = torch.randn(4, device=GPU_TYPE)
        f(x, x)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_empty_autotune_config_dict(self, backend):
        @triton.autotune(
            configs=[
                triton.Config({}, num_stages=2),
                triton.Config({}, num_stages=3),
            ],
            key=["n_elements"],
        )
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        @torch.compile(fullgraph=True, backend=backend)
        def f(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](
                x,
                y,
                output,
                n_elements,
                BLOCK_SIZE=128,
            )
            return output

        x = torch.randn(4, device=GPU_TYPE)
        f(x, x)

    @requires_gpu
    @common_utils.parametrize("autotune", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_special_params(self, autotune, backend):
        if backend == "inductor" and inductor_config.cpp_wrapper:
            raise unittest.SkipTest(
                "cpp-wrapper doesn't support num_warps/num_stages as constexpr"
            )

        @triton.jit
        def special_params_kernel(
            in_ptr,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
            num_warps: "tl.constexpr",
            num_stages: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            output = x * num_stages + num_warps
            tl.store(out_ptr + offsets, output, mask=mask)

        NUM_WARPS = 4
        NUM_STAGES = 3

        if autotune:
            special_params_kernel = triton.autotune(
                configs=[
                    triton.Config(
                        {"BLOCK_SIZE": 128},
                        num_stages=NUM_STAGES,
                        num_warps=NUM_WARPS,
                    ),
                    triton.Config(
                        {"BLOCK_SIZE": 64},
                        num_stages=NUM_STAGES,
                        num_warps=NUM_WARPS,
                    ),
                ],
                key=["n_elements"],
            )(special_params_kernel)
            kwargs = {}
        else:
            kwargs = {
                "BLOCK_SIZE": 128,
                "num_stages": NUM_STAGES,
                "num_warps": NUM_WARPS,
            }

        def f(x):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            special_params_kernel[grid](
                x,
                output,
                n_elements,
                **kwargs,
            )
            return output

        x = torch.randn(4, device=GPU_TYPE)
        eager_out = f(x)
        compiled_out = torch.compile(f, fullgraph=True, backend=backend)(x)
        expected_out = x * NUM_STAGES + NUM_WARPS
        self.assertEqual(eager_out, expected_out)
        self.assertEqual(compiled_out, expected_out)

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_on_device_tma(self, dynamic, tma_version):
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")
        kernel = (
            add_kernel_on_device_tma_new_api
            if tma_version == "new"
            else add_kernel_on_device_tma_old_api
        )

        def f(a, b):
            BLOCK_SIZE = 32
            out = torch.zeros_like(a)
            m, n = out.size()

            # Allocate workspace for on-device TMA descriptors
            # Need 128 bytes per descriptor, 3 descriptors total
            if tma_version == "old":
                workspace = torch.zeros(3 * 128, dtype=torch.uint8, device=a.device)
            else:
                workspace = None

            grid = lambda meta: (
                triton.cdiv(m, meta["BLOCK_SIZE"]),
                triton.cdiv(n, meta["BLOCK_SIZE"]),
            )

            kernel[grid](
                a,
                b,
                out,
                m,
                n,
                workspace,
                BLOCK_SIZE=BLOCK_SIZE,
            )

            return out

        a = torch.randn((32, 32), device=GPU_TYPE)
        b = torch.randn((32, 32), device=GPU_TYPE)

        expected_out = a + b
        triton.set_allocator(
            lambda size, align, stream: torch.empty(
                size, dtype=torch.int8, device=GPU_TYPE
            )
        )
        eager_out = f(a, b)
        compiled_out = torch.compile(f, fullgraph=True, dynamic=dynamic)(a, b)

        self.assertEqual(eager_out, expected_out)
        self.assertEqual(compiled_out, expected_out)

    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_multiple_outputs(self, dynamic, backend):
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            out_ptr2,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)
            tl.store(out_ptr2 + offsets, output + 1, mask=mask)

        @torch.compile(fullgraph=True, backend=backend, dynamic=dynamic)
        def f(x, y, z):
            output = torch.empty_like(x)
            output2 = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, y, output, output2, n_elements, BLOCK_SIZE=16)
            # The z return is intentional: we're testing training
            return output, output2, z**2

        x = torch.randn(3, requires_grad=True, device=GPU_TYPE)
        y = torch.randn(3, requires_grad=True, device=GPU_TYPE)
        z = torch.randn(3, requires_grad=True, device=GPU_TYPE)
        out, out2, out3 = f(x, y, z)
        self.assertEqual(out, x + y)
        self.assertEqual(out2, x + y + 1)
        self.assertEqual(out3, z**2)

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_tma_capture_and_functionalize(self, dynamic, tma_version):
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")

        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        kernel_side_table.reset_table()
        kernel = (
            add_kernel_with_tma_1d_new_api
            if tma_version == "new"
            else add_kernel_with_tma_1d_old_api
        )

        def f(a, b):
            BLOCK_SIZE = 256
            out = torch.zeros_like(a)
            n_elements = out.numel()

            desc_a, desc_b, desc_out = (
                create_tensor_descriptor_shim(
                    t, [BLOCK_SIZE], new_api=(tma_version == "new")
                )
                for t in (a, b, out)
            )

            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            kernel[grid](
                desc_a,
                desc_b,
                desc_out,
                BLOCK_SIZE=BLOCK_SIZE,
            )

            return out

        a = torch.randn(301, device=GPU_TYPE)
        b = torch.randn(301, device=GPU_TYPE)

        backend = torch._dynamo.testing.AotEagerAndRecordGraphs()
        _ = f(a, b)
        torch.compile(
            f,
            fullgraph=True,
            backend=backend,
            dynamic=dynamic,
        )(a, b)

        if dynamic:
            if tma_version == "new":
                self.assertExpectedInline(
                    backend.fw_graphs[0].code.strip(),
                    """\
def forward(self, arg0_1, arg1_1, arg2_1):
    add = arg1_1 + 255;  arg1_1 = None
    floordiv = add // 256;  add = None
    zeros_like = torch.ops.aten.zeros_like.default(arg0_1, pin_memory = False)
    triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 0, constant_args_idx = 0, grid = [(floordiv, 1, 1)], tma_descriptor_metadata = {'in_desc_ptr0': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor')), 'in_desc_ptr1': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor')), 'out_desc_ptr': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor'))}, kwargs = {'in_desc_ptr0': arg0_1, 'in_desc_ptr1': arg2_1, 'out_desc_ptr': zeros_like}, tensors_to_clone = ['out_desc_ptr'], launch_kwargs = ('BLOCK_SIZE',));  floordiv = arg0_1 = arg2_1 = zeros_like = None
    getitem = triton_kernel_wrapper_functional_proxy['out_desc_ptr'];  triton_kernel_wrapper_functional_proxy = None
    return (getitem,)""",
                )
            elif tma_version == "old":
                self.assertExpectedInline(
                    backend.fw_graphs[0].code.strip(),
                    """\
def forward(self, arg0_1, arg1_1, arg2_1):
    zeros_like = torch.ops.aten.zeros_like.default(arg1_1, pin_memory = False)
    add_2 = arg0_1 + 256
    sub_1 = add_2 - 1;  add_2 = None
    floordiv = sub_1 // 256;  sub_1 = None
    triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 0, constant_args_idx = 0, grid = [(floordiv, 1, 1)], tma_descriptor_metadata = {'in_desc_ptr0': ('experimental', ([arg0_1], [256], 4)), 'in_desc_ptr1': ('experimental', ([arg0_1], [256], 4)), 'out_desc_ptr': ('experimental', ([arg0_1], [256], 4))}, kwargs = {'in_desc_ptr0': arg1_1, 'in_desc_ptr1': arg2_1, 'out_desc_ptr': zeros_like}, tensors_to_clone = ['out_desc_ptr']);  floordiv = arg0_1 = arg1_1 = arg2_1 = zeros_like = None
    getitem = triton_kernel_wrapper_functional_proxy['out_desc_ptr'];  triton_kernel_wrapper_functional_proxy = None
    return (getitem,)""",
                )
        else:
            if tma_version == "new":
                self.assertExpectedInline(
                    backend.fw_graphs[0].code.strip(),
                    """\
def forward(self, arg0_1, arg1_1):
    zeros_like = torch.ops.aten.zeros_like.default(arg0_1, pin_memory = False)
    triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 0, constant_args_idx = 0, grid = [(2, 1, 1)], tma_descriptor_metadata = {'in_desc_ptr0': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor')), 'in_desc_ptr1': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor')), 'out_desc_ptr': ('stable', ([256], 'triton.tools.tensor_descriptor', 'TensorDescriptor'))}, kwargs = {'in_desc_ptr0': arg0_1, 'in_desc_ptr1': arg1_1, 'out_desc_ptr': zeros_like}, tensors_to_clone = ['out_desc_ptr'], launch_kwargs = ('BLOCK_SIZE',));  arg0_1 = arg1_1 = zeros_like = None
    getitem = triton_kernel_wrapper_functional_proxy['out_desc_ptr'];  triton_kernel_wrapper_functional_proxy = None
    return (getitem,)""",
                )
            elif tma_version == "old":
                self.assertExpectedInline(
                    backend.fw_graphs[0].code.strip(),
                    """\
def forward(self, arg0_1, arg1_1):
    zeros_like = torch.ops.aten.zeros_like.default(arg0_1, pin_memory = False)
    triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 0, constant_args_idx = 0, grid = [(2, 1, 1)], tma_descriptor_metadata = {'in_desc_ptr0': ('experimental', ([301], [256], 4)), 'in_desc_ptr1': ('experimental', ([301], [256], 4)), 'out_desc_ptr': ('experimental', ([301], [256], 4))}, kwargs = {'in_desc_ptr0': arg0_1, 'in_desc_ptr1': arg1_1, 'out_desc_ptr': zeros_like}, tensors_to_clone = ['out_desc_ptr']);  arg0_1 = arg1_1 = zeros_like = None
    getitem = triton_kernel_wrapper_functional_proxy['out_desc_ptr'];  triton_kernel_wrapper_functional_proxy = None
    return (getitem,)""",
                )

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("after_data_ptr", [False, True])
    @common_utils.parametrize("after_create_desc", [False, True])
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_tma_graph_breaks(self, after_data_ptr, after_create_desc, tma_version):
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")

        kernel = (
            add_kernel_with_tma_1d_new_api
            if tma_version == "new"
            else add_kernel_with_tma_1d_old_api
        )

        def f(a, b):
            BLOCK_SIZE = 256
            out = torch.zeros_like(a)
            n_elements = out.numel()

            if after_data_ptr:
                torch._dynamo.graph_break()

            descs = [
                create_tensor_descriptor_shim(
                    t, [BLOCK_SIZE], new_api=(tma_version == "new")
                )
                for t in (a, b, out)
            ]

            if after_create_desc:
                torch._dynamo.graph_break()

            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            kernel[grid](
                *descs,
                BLOCK_SIZE=BLOCK_SIZE,
            )

            return out

        a = torch.randn(301, device=GPU_TYPE)
        b = torch.randn(301, device=GPU_TYPE)

        expected_out = a + b
        eager_out = f(a, b)
        compiled_out = torch.compile(
            f,
            fullgraph=False,
            backend="eager",
            dynamic=False,
        )(a, b)

        self.assertEqual(eager_out, expected_out)
        self.assertEqual(compiled_out, expected_out)

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_tma_descriptor_1d(self, dynamic, backend, tma_version):
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")

        kernel = (
            add_kernel_with_tma_1d_new_api
            if tma_version == "new"
            else add_kernel_with_tma_1d_old_api
        )

        def f(a, b):
            BLOCK_SIZE = 256
            out = torch.zeros_like(a)
            n_elements = out.numel()

            desc_a, desc_b, desc_out = (
                create_tensor_descriptor_shim(
                    t, [BLOCK_SIZE], new_api=(tma_version == "new")
                )
                for t in (a, b, out)
            )

            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            kernel[grid](
                desc_a,
                desc_b,
                desc_out,
                BLOCK_SIZE=BLOCK_SIZE,
            )

            return out

        a = torch.randn(301, device=GPU_TYPE)
        b = torch.randn(301, device=GPU_TYPE)

        expected_out = a + b
        eager_out = f(a, b)

        if backend == "inductor":
            log_stream, ctx = logs_to_string("torch._inductor.debug", "ir_post_fusion")
            with ctx():
                compiled_out = torch.compile(
                    f,
                    fullgraph=True,
                    backend=backend,
                    dynamic=dynamic,
                )(a, b)

            FileCheck().check("op4.unmet_dependencies").check(
                "WeakDep(name='buf3', mutating_buf='buf4', is_fake=False)"
            ).run(log_stream.getvalue())
        else:
            compiled_out = torch.compile(
                f,
                fullgraph=True,
                backend=backend,
                dynamic=dynamic,
            )(a, b)

        self.assertEqual(eager_out, expected_out)
        self.assertEqual(compiled_out, expected_out)

    @requires_gpu
    def test_clone_of_offset_view_passed_to_triton_kernel_is_kept(self):
        # A user kernel may need an aligned base, e.g. for a device-side TMA
        # descriptor, so a clone it receives is not erased as a no-op.
        @triton.jit
        def copy_kernel(in_ptr, out_ptr, BLOCK_SIZE: "tl.constexpr"):
            offsets = tl.arange(0, BLOCK_SIZE)
            tl.store(out_ptr + offsets, tl.load(in_ptr + offsets))

        def f(x):
            y = x.clone()
            out = torch.empty_like(y)
            copy_kernel[(1,)](y, out, BLOCK_SIZE=64)
            return out

        x = torch.arange(65, dtype=torch.float32, device=GPU_TYPE)[1:].view(4, 16)
        graphs = []
        with inductor_config.patch(
            post_grad_custom_post_pass=lambda graph: graphs.append(str(graph)),
            force_disable_caches=True,
        ):
            self.assertEqual(torch.compile(f, fullgraph=True)(x), x)
        self.assertRegex("".join(graphs), r"in_ptr: %clone\b")

    @requires_cuda_tma
    @requires_gpu
    def test_tma_descriptor_clone_with_pointer_and_view(self):
        if not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")

        @triton.jit
        def add_pointer_and_descriptor(
            in_ptr, in_desc, out_ptr, BLOCK_SIZE: "tl.constexpr"
        ):
            offsets = tl.arange(0, BLOCK_SIZE)
            values = tl.load(in_ptr + offsets) + in_desc.load([0])
            tl.store(out_ptr + offsets, values)

        def f(x):
            y = x.clone()
            out = torch.empty_like(y)
            desc = create_tensor_descriptor_shim(y.view(-1), [64], new_api=True)
            add_pointer_and_descriptor[(1,)](y, desc, out, BLOCK_SIZE=64)
            return out

        x = torch.arange(65, dtype=torch.float32, device=GPU_TYPE)[1:].view(4, 16)
        expected = x + x
        self.assertEqual(f(x), expected)
        with inductor_config.patch(force_disable_caches=True):
            self.assertEqual(torch.compile(f, fullgraph=True)(x), expected)

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_tma_descriptor_dedup(self, tma_version):
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")

        kernel = (
            add_kernel_with_tma_1d_new_api
            if tma_version == "new"
            else add_kernel_with_tma_1d_old_api
        )

        def f(a):
            BLOCK_SIZE = 256
            out = torch.zeros_like(a)
            n_elements = out.numel()

            desc_a, desc_out = (
                create_tensor_descriptor_shim(
                    t, [BLOCK_SIZE], new_api=(tma_version == "new")
                )
                for t in (a, out)
            )

            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            kernel[grid](
                desc_a,
                desc_a,
                desc_out,
                BLOCK_SIZE=BLOCK_SIZE,
            )

            return out

        a = torch.randn(301, device=GPU_TYPE)

        expected_out = a + a
        eager_out = f(a)
        compiled_out, (code,) = run_and_get_code(
            torch.compile(
                f,
                fullgraph=True,
                backend="inductor",
                dynamic=True,
            ),
            a,
        )

        self.assertEqual(eager_out, expected_out)
        self.assertEqual(compiled_out, expected_out)

        # 2 calls: one for two inputs (dedupped), one for the output
        if tma_version == "new":
            if (
                not inductor_config.cpp_wrapper
                or inductor_config.triton.autotune_at_compile_time
            ):
                # Lazy kernel compilation implicitly calls TensorDescriptor.from_tensor
                # when calling run_triton_kernel_with_autotune
                self.assertEqual(code.count("TensorDescriptor.from_tensor("), 2)
        else:
            self.assertEqual(code.count("create_1d_tma_descriptor("), 2)

    @requires_gpu
    @unittest.skipIf(
        not has_triton_tensor_descriptor_host_tma(),
        "requires triton.tools.tensor_descriptor TMA support",
    )
    @inductor_config.patch("cpp_wrapper", False)
    def test_tma_descriptor_subclass_codegen(self):
        import triton.tools.tensor_descriptor as descriptor_module

        class InductorTestTensorDescriptor(descriptor_module.TensorDescriptor):
            @staticmethod
            def from_tensor(tensor, block_shape):
                return InductorTestTensorDescriptor(
                    tensor, tensor.shape, tensor.stride(), block_shape
                )

        InductorTestTensorDescriptor.__module__ = descriptor_module.__name__
        with mock.patch.object(
            descriptor_module,
            InductorTestTensorDescriptor.__name__,
            InductorTestTensorDescriptor,
            create=True,
        ):

            def f(a):
                block_size = 256
                out = torch.zeros_like(a)
                desc_a = InductorTestTensorDescriptor.from_tensor(a, [block_size])
                desc_out = InductorTestTensorDescriptor.from_tensor(out, [block_size])

                grid = lambda meta: (triton.cdiv(out.numel(), meta["BLOCK_SIZE"]),)
                add_kernel_with_tma_1d_new_api[grid](
                    desc_a,
                    desc_a,
                    desc_out,
                    BLOCK_SIZE=block_size,
                )
                return out

            a = torch.randn(301, device=GPU_TYPE)
            compiled_out, (code,) = run_and_get_code(
                torch.compile(f, fullgraph=True, backend="inductor"), a
            )

        self.assertEqual(compiled_out, a + a)
        factory = (
            f"{descriptor_module.__name__}."
            f"{InductorTestTensorDescriptor.__name__}.from_tensor("
        )
        self.assertEqual(code.count(factory), 2)

    @requires_gpu
    def test_wrap_tma_args_skips_constexpr(self):
        if not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")

        from unittest.mock import Mock

        from triton.tools.tensor_descriptor import TensorDescriptor

        from torch._inductor.runtime.triton_lazy_compile import _wrap_tma_args

        # Simulate a signature where constexpr entries appear before TMA
        # descriptor params. The signature includes constexpr entries but
        # runtime args exclude them, so _wrap_tma_args must account for the
        # index offset.
        kernel_fn = Mock()
        kernel_fn.triton_meta = {
            "signature": {
                "ADD_ALPHA": "constexpr",
                "in_desc_ptr0": "tensordesc<fp32[256]>",
                "in_desc_ptr1": "tensordesc<fp32[256]>",
                "out_desc_ptr": "tensordesc<fp32[256]>",
                "BLOCK_SIZE": "constexpr",
            }
        }

        t0 = torch.randn(256, device=GPU_TYPE)
        t1 = torch.randn(256, device=GPU_TYPE)
        t2 = torch.zeros(256, device=GPU_TYPE)
        args = [t0, t1, t2]

        wrapped = _wrap_tma_args(args, kernel_fn)

        self.assertEqual(len(wrapped), 3)
        self.assertIsInstance(wrapped[0], TensorDescriptor)
        self.assertIsInstance(wrapped[1], TensorDescriptor)
        self.assertIsInstance(wrapped[2], TensorDescriptor)

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("backend", ["eager", "aot_eager"])
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_tma_descriptor_2d(self, dynamic, backend, tma_version):
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")

        kernel = (
            add_kernel_with_tma_2d_new_api
            if tma_version == "new"
            else add_kernel_with_tma_2d_old_api
        )

        def f(a, b):
            BLOCK_SIZE_X = 16
            BLOCK_SIZE_Y = 32
            out = torch.zeros_like(a)
            x_size, y_size = out.size()

            desc_a, desc_b, desc_out = (
                create_tensor_descriptor_shim(
                    t, [BLOCK_SIZE_X, BLOCK_SIZE_Y], new_api=(tma_version == "new")
                )
                for t in (a, b, out)
            )

            grid = lambda meta: (
                triton.cdiv(x_size, meta["BLOCK_SIZE_X"]),
                triton.cdiv(y_size, meta["BLOCK_SIZE_Y"]),
            )
            kernel[grid](
                desc_a,
                desc_b,
                desc_out,
                BLOCK_SIZE_X=BLOCK_SIZE_X,
                BLOCK_SIZE_Y=BLOCK_SIZE_Y,
            )

            return out

        a = torch.randn((25, 16), device=GPU_TYPE)
        b = torch.randn((25, 16), device=GPU_TYPE)

        expected_out = a + b
        eager_out = f(a, b)
        compiled_out = torch.compile(
            f,
            fullgraph=True,
            backend=backend,
            dynamic=dynamic,
        )(a, b)

        self.assertEqual(eager_out, expected_out)
        self.assertEqual(compiled_out, expected_out)

    @requires_cuda_tma
    @requires_gpu
    def test_tma_descriptor_on_realigning_clone(self):
        # Cloning an input whose base is not 16-byte aligned gives a TMA descriptor
        # an aligned base; Inductor must not remove the clone as a no-op.
        if not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")

        def f(a, b):
            BLOCK_SIZE_X = 16
            BLOCK_SIZE_Y = 32
            a, b = a.clone(), b.clone()
            out = torch.zeros_like(a)
            x_size, y_size = out.size()
            desc_a, desc_b, desc_out = (
                create_tensor_descriptor_shim(
                    t, [BLOCK_SIZE_X, BLOCK_SIZE_Y], new_api=True
                )
                for t in (a, b, out)
            )
            grid = (
                triton.cdiv(x_size, BLOCK_SIZE_X),
                triton.cdiv(y_size, BLOCK_SIZE_Y),
            )
            add_kernel_with_tma_2d_new_api[grid](
                desc_a,
                desc_b,
                desc_out,
                BLOCK_SIZE_X=BLOCK_SIZE_X,
                BLOCK_SIZE_Y=BLOCK_SIZE_Y,
            )
            return out

        a, b = (
            torch.randn(25 * 16 + 1, device=GPU_TYPE)[1:].view(25, 16) for _ in range(2)
        )
        self.assertNotEqual(a.data_ptr() % 16, 0)
        compiled_out = torch.compile(f, fullgraph=True, backend="inductor")(a, b)
        self.assertEqual(compiled_out, a + b)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_num_ctas(self, backend):
        @triton.jit
        def kernel(X):
            return

        @torch.compile(fullgraph=True, backend=backend)
        def f(x):
            kernel[(1,)](x, num_ctas=1)
            kernel.run(x, num_ctas=1, grid=(1,), warmup=False)
            return x

        msg = "Passing num_ctas directly to the Triton kernel is not supported. Please use a Config in @triton.autotune instead."
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            x = torch.randn(4, device=GPU_TYPE)
            f(x)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_special_kwargs_without_autotune(self, backend):
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        @torch.compile(fullgraph=True, backend=backend)
        def f(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](
                x,
                y,
                output,
                n_elements,
                BLOCK_SIZE=128,
                num_warps=8,
                num_stages=3,
            )
            return output

        x = torch.randn(4, device=GPU_TYPE)
        f(x, x)

    @requires_gpu
    def test_triton_kernel_backend_options_without_signature(self):
        # A launch kwarg that is not in the kernel signature should be kept as
        # a backend option and emitted in the generated Triton metadata.
        add_kernel = _get_backend_options_kernel(with_enable_fp_fusion=False)
        f = _get_backend_options_fn(add_kernel, BLOCK_SIZE=128, enable_fp_fusion=False)

        x = torch.randn(4, device=GPU_TYPE)
        out, _, options = self._run_and_get_triton_compile_options(f, x, x)
        self.assertEqual(out, x + x)
        self._assert_triton_compile_option(options, "enable_fp_fusion", False)

    @requires_gpu
    def test_triton_kernel_invalid_backend_options_error(self):
        # Dynamo leaves the determination of the target triton backend to
        # inductor, so it will accept constant non-kernel arguments provided
        # to a user defined triton kernels launch. Inductor will then validate
        # backend compiler options once the target is known:
        # every launch kwarg must be either a kernel parameter or a
        # backend option accepted by backend.parse_options(), matching direct
        # Triton's _pack_args check.
        add_kernel = _get_backend_options_kernel(with_enable_fp_fusion=False)
        f = _get_backend_options_fn(
            add_kernel, BLOCK_SIZE=128, not_a_backend_option=False
        )

        x = torch.randn(4, device=GPU_TYPE)
        msg = "Triton launch kwargs must be kernel parameters or valid backend options"
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(f, fullgraph=True)(x, x)

    @requires_gpu
    def test_triton_kernel_backend_options_also_used_as_kernel_kwarg(self):
        # For `def kernel(..., enable_fp_fusion: tl.constexpr)`, the call
        # `kernel[grid](..., enable_fp_fusion=False)` has two meanings in
        # direct Triton: the binder uses it as a kernel parameter, and
        # _pack_args still exposes it to backend.parse_options(), so Triton
        # also parses it as a compiler option. Preserve both meanings without
        # replaying it as the illegal form
        # `kernel[grid](..., False, enable_fp_fusion=False)`, which passes the
        # same kernel parameter both positionally and by keyword.
        add_kernel = _get_backend_options_kernel(with_enable_fp_fusion=True)
        f = _get_backend_options_fn(add_kernel, BLOCK_SIZE=128, enable_fp_fusion=False)

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        eager_backend_out = torch.compile(f, backend="eager", fullgraph=True)(x, y)
        self.assertEqual(eager_backend_out, x * y)

        out, _, options = self._run_and_get_triton_compile_options(f, x, y)
        self.assertEqual(out, x * y)
        self._assert_triton_compile_option(options, "enable_fp_fusion", False)

    @requires_gpu
    def test_triton_kernel_backend_options_also_kernel_kwarg_with_autotune(self):
        # Same dual-meaning kwarg case as above, but through a user-provided
        # triton.Config. The launch kwarg should remain both a kernel
        # parameter and a backend option after the autotune wrapper is applied.
        add_kernel = triton.autotune(
            configs=[triton.Config({"BLOCK_SIZE": 128}, num_warps=4)],
            key=[],
        )(_get_backend_options_kernel(with_enable_fp_fusion=True))
        f = _get_backend_options_fn(add_kernel, enable_fp_fusion=False)

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        eager_backend_out = torch.compile(f, backend="eager", fullgraph=True)(x, y)
        self.assertEqual(eager_backend_out, x * y)

        out, (code,), options = self._run_and_get_triton_compile_options(f, x, y)
        self.assertEqual(out, x * y)
        self.assertIn("@triton_heuristics.user_autotune", code)
        self._assert_triton_compile_option(options, "enable_fp_fusion", False)

    @requires_gpu
    def test_triton_kernel_autotune_config_conflicts_with_launch_kwarg(self):
        # Direct Triton errors when a generic autotune config kwarg is also
        # passed as a launch kwarg. The config does not override the launch
        # kwarg; it would create duplicate keyword arguments at launch.
        add_kernel = triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
                triton.Config(
                    {"BLOCK_SIZE": 128, "enable_fp_fusion": True}, num_warps=4
                ),
            ],
            key=[],
        )(_get_backend_options_kernel(with_enable_fp_fusion=True))
        f = _get_backend_options_fn(add_kernel, enable_fp_fusion=False)

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        msg = "Triton launch kwargs conflict with autotune config kwargs"
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            torch.compile(f, backend="eager", fullgraph=True)(x, y)
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            torch.compile(f, fullgraph=True)(x, y)

    @requires_gpu
    def test_triton_kernel_autotune_config_maxnreg_conflicts_with_launch_kwarg(self):
        # Same as above for a Config's maxnreg, which is a Config attribute
        # rather than a kwarg: direct Triton raises on the duplicate keyword.
        add_kernel = triton.autotune(
            configs=[triton.Config({"BLOCK_SIZE": 128}, num_warps=4, maxnreg=64)],
            key=[],
        )(_get_backend_options_kernel(with_enable_fp_fusion=False))
        f = _get_backend_options_fn(add_kernel, maxnreg=40)

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        msg = "Triton launch kwargs conflict with autotune config kwargs"
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            torch.compile(f, backend="eager", fullgraph=True)(x, y)
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            torch.compile(f, fullgraph=True)(x, y)

    @requires_gpu
    def test_triton_kernel_backend_options_with_autotune(self):
        # Backend options passed at launch should survive through the
        # user-defined Triton autotune wrapper as compile metadata.
        add_kernel = triton.autotune(
            configs=[triton.Config({"BLOCK_SIZE": 128}, num_warps=4)],
            key=[],
        )(_get_backend_options_kernel(with_enable_fp_fusion=False))
        f = _get_backend_options_fn(add_kernel, enable_fp_fusion=False)

        x = torch.randn(4, device=GPU_TYPE)
        out, (code,), options = self._run_and_get_triton_compile_options(f, x, x)
        self.assertEqual(out, x + x)
        self.assertIn("@triton_heuristics.user_autotune", code)
        self._assert_triton_compile_option(options, "enable_fp_fusion", False)

    @requires_gpu
    def test_triton_kernel_backend_options_preserved_in_fx_wrapper_hop(self):
        add_kernel = _get_backend_options_kernel(with_enable_fp_fusion=False)
        f = _get_backend_options_fn(add_kernel, BLOCK_SIZE=128, enable_fp_fusion=False)

        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch._inductor.codegen.wrapper_fxir import FxConverter

        captured_gms = []
        orig_generate = FxConverter.generate

        def record_generate(self):
            gm = orig_generate(self)
            captured_gms.append(gm)
            return gm

        x = torch.randn(4, device=GPU_TYPE)
        with (
            inductor_config.patch({"fx_wrapper": True, "compile_threads": 1}),
            mock.patch.object(FxConverter, "generate", record_generate),
        ):
            out = torch.compile(f, fullgraph=True)(x, x)

        self.assertEqual(out, x + x)
        self.assertTrue(captured_gms)
        hop_node = next(
            node
            for node in captured_gms[0].graph.nodes
            if node.op == "call_function"
            and node.target is triton_kernel_wrapper_mutation
            and "enable_fp_fusion" in node.kwargs.get("launch_kwargs", ())
        )
        constant_args = kernel_side_table.get_constant_args(
            hop_node.kwargs["constant_args_idx"]
        )
        hop_kwargs = {**hop_node.kwargs["kwargs"], **constant_args}

        # The FX wrapper runs the HOP directly, so names alone are not enough:
        # non-signature backend options also need their values in the HOP
        # payload. Otherwise the direct FXIR run re-enters Triton JIT with
        # default compiler options and may compile a different kernel.
        self.assertEqual(hop_node.kwargs["launch_kwargs"], ("enable_fp_fusion",))
        self.assertEqual(hop_kwargs["enable_fp_fusion"], False)

    @requires_gpu
    def test_triton_kernel_special_kwargs_with_autotune_use_configs(self):
        # SPECIAL_CONFIG_NAMES keep the existing behavior: they update Triton
        # configs instead of being preserved as generic backend options.
        add_kernel = triton.autotune(
            configs=[triton.Config({"BLOCK_SIZE": 128}, num_warps=4)],
            key=[],
        )(_get_backend_options_kernel(with_enable_fp_fusion=False))
        f = _get_backend_options_fn(add_kernel, num_warps=8)

        x = torch.randn(4, device=GPU_TYPE)
        out, (code,) = run_and_get_code(torch.compile(f, fullgraph=True), x, x)
        self.assertEqual(out, x + x)
        self.assertIn("'num_warps': 8", code)
        self.assertNotIn("backend_options", code)

    @requires_gpu
    def test_capture_triton_backend_options_preserve_launch_kwarg_names(self):
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pass

        def f(x, y):
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            capture_triton(add_kernel)[grid](
                x,
                y,
                output,
                n_elements=n_elements,
                BLOCK_SIZE=16,
                enable_fp_fusion=False,
            )
            return output

        from torch.fx.experimental.proxy_tensor import make_fx

        x = torch.randn(4, device=GPU_TYPE)
        y = torch.randn(4, device=GPU_TYPE)
        gm = make_fx(f, tracing_mode="symbolic")(x, y)
        hop_node = next(
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target is triton_kernel_wrapper_mutation
        )

        # capture_triton preserves the original launch kwarg names separately
        # from the normalized argument values. Kernel args are present here too
        # because names such as enable_fp_fusion may have direct Triton dual
        # meaning as both a kernel parameter and a compiler option. Inductor
        # later recovers values by name and filters them with the target
        # backend before serializing triton_meta.
        self.assertEqual(
            set(hop_node.kwargs["launch_kwargs"]),
            {
                "n_elements",
                "BLOCK_SIZE",
                "enable_fp_fusion",
            },
        )

    @requires_gpu
    def test_capture_triton_backend_options_also_kernel_kwarg(self):
        @triton.jit
        def add_kernel(
            in_ptr0,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
            enable_fp_fusion: "tl.constexpr",
        ):
            pass

        def f(x):
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            capture_triton(add_kernel)[grid](
                x,
                output,
                n_elements,
                BLOCK_SIZE=16,
                enable_fp_fusion=False,
            )
            return output

        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(f)(torch.randn(4, device=GPU_TYPE))
        hop_node = next(
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target is triton_kernel_wrapper_mutation
        )

        # Direct Triton gives a kwarg such as enable_fp_fusion two meanings
        # when the kernel also has a parameter with that name: it binds the
        # tl.constexpr parameter and backend.parse_options() still sees it as
        # a backend option. The tracing path should preserve the launch-site
        # name instead of dropping it just because it is also a kernel arg.
        self.assertEqual(
            hop_node.kwargs["launch_kwargs"],
            ("BLOCK_SIZE", "enable_fp_fusion"),
        )

    @requires_gpu
    def test_capture_triton_autotune_config_does_not_materialize_default_args(self):
        @triton.autotune(
            configs=[triton.Config({"BLOCK_SIZE": 16}, num_warps=4)],
            key=[],
        )
        @triton.jit
        def add_kernel(
            in_ptr0,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr" = 2,
        ):
            pass

        def f(x):
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            capture_triton(add_kernel)[grid](
                x,
                output,
                n_elements,
            )
            return output

        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(f)(torch.randn(4, device=GPU_TYPE))
        hop_node = next(
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target is triton_kernel_wrapper_mutation
        )

        # Omitted Python defaults should stay omitted from the HOP payload.
        # The autotune config still provides BLOCK_SIZE to grid(meta), giving a
        # single-program grid for four elements. This prevents the default
        # BLOCK_SIZE=2 from being recorded as an explicit constant argument and
        # competing with the config's BLOCK_SIZE=16 downstream.
        constant_args = kernel_side_table.get_constant_args(
            hop_node.kwargs["constant_args_idx"]
        )
        self.assertEqual(
            set(hop_node.kwargs["kwargs"]), {"in_ptr0", "out_ptr", "n_elements"}
        )
        self.assertNotIn("BLOCK_SIZE", hop_node.kwargs["kwargs"])
        self.assertNotIn("BLOCK_SIZE", constant_args)
        self.assertEqual(hop_node.kwargs["grid"], [(1, 1, 1)])
        self.assertNotIn("launch_kwargs", hop_node.kwargs)

    @requires_gpu
    def test_capture_triton_dynamic_backend_options_error(self):
        @triton.jit
        def add_kernel(
            in_ptr0,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pass

        def f(x):
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            capture_triton(add_kernel)[grid](
                in_ptr0=x,
                out_ptr=output,
                n_elements=n_elements,
                BLOCK_SIZE=16,
                maxnreg=n_elements,
            )
            return output

        from torch.fx.experimental.proxy_tensor import make_fx

        # Unlike n_elements above, maxnreg is not a kernel parameter. If it
        # contains a symbolic value, it cannot be represented as a concrete
        # compile-time backend option.
        with self.assertRaisesRegex(
            RuntimeError, "Triton backend options must be concrete values"
        ):
            make_fx(f, tracing_mode="symbolic")(torch.randn(4, device=GPU_TYPE))

    @requires_cuda_and_triton
    @common_utils.parametrize("autotune_at_compile_time", [True, False])
    def test_triton_kernel_autotune_config_maxnreg(self, autotune_at_compile_time):
        # A triton.Config's maxnreg must survive serialization into the
        # generated code, config deduplication, and reach triton.compile. The
        # capped config differs from the first one ONLY in maxnreg, so both
        # must be compiled.
        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
                triton.Config({"BLOCK_SIZE": 128}, num_warps=4, maxnreg=64),
            ],
            key=[],
        )
        @triton.jit
        def add_kernel(in_ptr0, out_ptr, n_elements, BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + 1, mask=mask)

        def f(x):
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, output, n_elements)
            return output

        x = torch.randn(1024, device=GPU_TYPE)
        with inductor_config.patch(
            {"triton.autotune_at_compile_time": autotune_at_compile_time}
        ):
            out, _, options = self._run_and_get_triton_compile_options(f, x)
        self.assertEqual(out, x + 1)
        # One compile per config on every backend. Backends without a maxnreg
        # option (e.g. ROCm) drop it in parse_options, so both configs compile
        # to the same kernel there; config dedup does not know the device.
        self.assertCountEqual([o.get("maxnreg") for o in options], [None, 64])

    @requires_cuda_and_triton
    @unittest.skipIf(
        not SM90OrLater or torch.version.hip, "thread block clusters need CUDA SM90+"
    )
    @common_utils.parametrize("autotune_at_compile_time", [True, False])
    def test_triton_kernel_autotune_config_ctas_per_cga(self, autotune_at_compile_time):
        # Like test_triton_kernel_autotune_config_maxnreg, for a cluster shape. It
        # is given as a list, which triton.Config keeps, and the generated code
        # rebuilds it as a tuple. The last config's BLOCK_SIZE matches no other
        # config, so it finds a precomputed grid only if config_to_dict writes a
        # tuple.
        from torch._inductor.runtime.triton_compat import _triton_config_has

        if not _triton_config_has("ctas_per_cga"):
            raise unittest.SkipTest("triton.Config has no ctas_per_cga")

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
                triton.Config({"BLOCK_SIZE": 128}, num_warps=4, ctas_per_cga=[2, 1, 1]),
                triton.Config({"BLOCK_SIZE": 64}, num_warps=4, ctas_per_cga=[2, 1, 1]),
            ],
            key=[],
        )
        @triton.jit
        def add_kernel(in_ptr0, out_ptr, n_elements, BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + 1, mask=mask)

        def f(x):
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, output, n_elements)
            return output

        x = torch.randn(1024, device=GPU_TYPE)
        with inductor_config.patch(
            {"triton.autotune_at_compile_time": autotune_at_compile_time}
        ):
            out, _, options = self._run_and_get_triton_compile_options(f, x)
        self.assertEqual(out, x + 1)
        clusters = [o.get("ctas_per_cga") for o in options]
        self.assertCountEqual(clusters, [None, (2, 1, 1), (2, 1, 1)])

    @requires_gpu
    @common_utils.decorateIf(
        unittest.skip("compile-time autotuning only exists in inductor"),
        lambda params: params["autotune_at_compile_time"]
        and params["backend"] != "inductor",
    )
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("autotune_at_compile_time", [True, False])
    def test_triton_kernel_restore_value(self, backend, autotune_at_compile_time):
        if autotune_at_compile_time and backend != "inductor":
            raise unittest.SkipTest("compile-time autotuning only exists in inductor")

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 16}, num_stages=3, num_warps=8),
                triton.Config({"BLOCK_SIZE": 32}, num_stages=3, num_warps=8),
            ],
            key=[],
            restore_value=["in_ptr0"],
        )
        @triton.jit
        def increment_kernel(
            in_ptr0,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            output = x + 1
            tl.store(in_ptr0 + offsets, output, mask=mask)

        @torch.compile(fullgraph=True, backend=backend)
        def f(x):
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            increment_kernel[grid](x, n_elements=n_elements)
            return x

        x = torch.rand(4, device=GPU_TYPE)
        prev = x.clone()

        with inductor_config.patch(
            {"triton.autotune_at_compile_time": autotune_at_compile_time}
        ):
            f(x)

        # make sure x was restored after autotuning
        torch.testing.assert_close(x, prev + 1)

    @requires_gpu
    @parametrize("dtype", (torch.float16, torch.float32, torch.float64))
    def test_triton_kernel_float64_constant(self, dtype):
        def f(x):
            return x * (0.12 * x.shape[0])

        x = torch.ones(200, device=GPU_TYPE, dtype=dtype)

        eager_out = f(x)
        compiled_out = torch.compile(f, dynamic=True)(x)
        self.assertEqual(compiled_out, eager_out)

    # TODO enable this test case on XPU.
    @requires_gpu_and_triton
    @parametrize("cfg", ["normal", "cpp_wrapper"])
    def test_triton_kernel_dtype_view(self, cfg):
        # https://github.com/pytorch/pytorch/issues/136159
        if cfg == "normal":
            config_kwargs = {"cpp_wrapper": False}
        elif cfg == "cpp_wrapper":
            config_kwargs = {"cpp_wrapper": True}

        with inductor_config.patch(**config_kwargs):

            @triton.jit
            def _triton_kernel(out_ptr, numel, BLOCK_SIZE: tl.constexpr):
                pid = tl.program_id(0)
                offsets = BLOCK_SIZE * pid + tl.arange(0, BLOCK_SIZE)
                mask = offsets < numel
                ones = tl.full((BLOCK_SIZE,), 1, tl.float16)
                tl.store(out_ptr + offsets, ones, mask)

            def fn(x):
                buf = torch.empty(x.shape, device=x.device, dtype=torch.float16)
                # the buf.view() should be a view sharing the same storage as buf.
                bfloat_buf = buf.view(dtype=torch.bfloat16)
                BLOCK_SIZE = 256
                numel = buf.numel()
                grid = (triton.cdiv(numel, BLOCK_SIZE),)
                _triton_kernel[grid](bfloat_buf, numel, BLOCK_SIZE)
                return buf, bfloat_buf

            fn_c = torch.compile(fn)

            x = torch.randn(8, device=GPU_TYPE)
            out_c = fn_c(x)
            out_e = fn(x)

            # expect view() to be an actual view, sharing the same data as the original buffer
            # verify first that this is true in the eager output
            self.assertEqual(out_e[0].data_ptr(), out_e[1].data_ptr())
            # .. and also in the compiled output
            self.assertEqual(out_c[0].data_ptr(), out_c[1].data_ptr())

            self.assertEqual(out_e[0], out_c[0])
            self.assertEqual(out_e[1], out_c[1])

    # TODO enable this test case on XPU.
    @requires_gpu
    def test_i64_input(self):
        # The i64 "seed" input needs to be marked as "i64", not "i32".
        @triton.jit
        def triton_add_noise_(x_ptr, y_ptr, seed, numel, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

            x = tl.load(x_ptr + offsets, mask=(offsets < numel))
            rnd = tl.rand(seed, offsets)
            res = x + rnd
            tl.store(y_ptr + offsets, res, mask=(offsets < numel))

        def add_noise(x, seed):
            y = torch.empty_like(x)
            numel = x.numel()
            BLOCK_SIZE = 256

            def grid(meta):
                return (triton.cdiv(numel, meta["BLOCK_SIZE"]),)

            triton_add_noise_[grid](x, y, seed, numel, BLOCK_SIZE)
            return y

        def fn(x):
            x = x * x
            seed = torch.randint(
                low=2**32, high=2**62, size=(1,), dtype=torch.int64
            ).item()
            return add_noise(x, seed)

        inp = torch.rand(400, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(inp, 0)

        fn_c = torch.compile(fn, fullgraph=True)
        with dynamo_config.patch(capture_scalar_outputs=True):
            res = fn_c(inp)

        self.assertTrue(((res < 2) & (res >= 0)).all().item())

    @requires_gpu
    @parametrize("wrapped", [False, True])
    @parametrize("autotune", [False, True])
    def test_constexpr_dynamic_shapes(self, wrapped, autotune):
        # https://github.com/pytorch/pytorch/issues/136504
        @triton.jit
        def triton_(
            x_ptr,
            y_ptr,
            NUMEL: tl.constexpr,
            IS_ODD: tl.constexpr,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offsets = BLOCK_SIZE * pid + tl.arange(0, BLOCK_SIZE)
            mask = offsets < NUMEL

            data = tl.load(x_ptr + offsets, mask)
            result = data * data
            if IS_ODD:
                result = result + 1

            tl.store(y_ptr + offsets, result, mask)

        if autotune:
            triton_ = triton.autotune(
                [
                    triton.Config(kwargs={"BLOCK_SIZE": 128}),
                    triton.Config(kwargs={"BLOCK_SIZE": 256}),
                ],
                key=[],
            )(triton_)

        def triton_kernel_impl(x: torch.Tensor) -> torch.Tensor:
            y = torch.empty_like(x)
            numel = x.numel()

            args = [x, y, numel, numel % 2 == 0]
            if not autotune:
                args.append(256)  # BLOCK_SIZE

            def grid(meta):
                return (triton.cdiv(numel, meta["BLOCK_SIZE"]),)

            if wrapped:
                capture_triton(triton_)[grid](*args)
            else:
                triton_[grid](*args)
            return y

        if wrapped:
            triton_kernel = torch.library.triton_op(
                "constexpr_test::square", triton_kernel_impl, mutates_args={}
            )
        else:
            triton_kernel = triton_kernel_impl

        def fn(x):
            return triton_kernel(x)

        fn_c = torch.compile(fn, dynamic=True)

        x = torch.randn(512 + 5, device=GPU_TYPE)
        res = fn_c(x)
        self.assertEqual(x * x, res)

        x2 = torch.randn(1024 + 5, device=GPU_TYPE)
        res2 = fn_c(x2)
        self.assertEqual(x2 * x2, res2)

    @requires_gpu
    def test_triton_kernel_none_args(self):
        # https://github.com/pytorch/pytorch/issues/115344
        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 32}, num_stages=5, num_warps=2),
                triton.Config({"BLOCK_SIZE": 64}, num_stages=4, num_warps=4),
            ],
            key=["n_elements"],
        )
        @triton.jit
        def sin_kernel(
            in_ptr0,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            if in_ptr0 is not None:
                x = tl.load(in_ptr0 + offsets, mask=mask)
            else:
                x = 0.0
            output = tl.sin(x)
            tl.store(out_ptr + offsets, output, mask=mask)

        def sin_triton(x, out):
            n_elements = out.numel()
            sin_kernel[(n_elements,)](x, out, n_elements)

        x = torch.randn(65, device=GPU_TYPE)
        out = torch.empty_like(x)
        out_compiled = torch.empty_like(x)
        sin_triton_compiled = torch.compile(fullgraph=True)(sin_triton)

        sin_triton(x, out)
        sin_triton_compiled(x, out_compiled)
        self.assertEqual(out, out_compiled)

        sin_triton(None, out)
        sin_triton_compiled(None, out_compiled)
        self.assertEqual(out, out_compiled)

    @requires_gpu
    def test_triton_kernel_global_constexpr(self):
        @triton.jit
        def triton_(in_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            x = tl.load(in_ptr + offsets)
            output = x + FLOAT_CONSTANT_C
            tl.store(out_ptr + offsets, output)

        def fn(x):
            y = torch.empty_like(x)
            BLOCK_SIZE = 256
            grid = (triton.cdiv(x.numel(), BLOCK_SIZE),)
            triton_[grid](x, y, BLOCK_SIZE)
            return y

        # make sure FLOAT_CONSTANT_C is NOT annotated
        self.assertFalse("FLOAT_CONSTANT_C" in sys.modules[__name__].__annotations__)
        # sanity check: STRING_CONSTANT_C _should_ be annotated
        self.assertTrue("STRING_CONSTANT_C" in sys.modules[__name__].__annotations__)

        x = torch.randn(512, device=GPU_TYPE)
        expected = x + 3.14
        actual = torch.compile(fn)(x)
        self.assertEqual(expected, actual)

    @requires_gpu
    def test_triton_kernel_constexpr_arg(self):
        @triton.jit
        def kernel(in_ptr, out_ptr, n, MODE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n
            x = tl.load(in_ptr + offsets, mask=mask)
            if MODE == 0:
                out = tl.abs(x)
            else:
                out = x * x
            tl.store(out_ptr + offsets, out, mask=mask)

        def fn(x):
            out = torch.empty_like(x)
            n = x.numel()
            grid = (triton.cdiv(n, 1024),)
            kernel[grid](x, out, n, MODE=CONSTANT_C, BLOCK_SIZE=1024)
            return out

        x = torch.randn(2048, device=GPU_TYPE)
        expected = fn(x)
        actual = torch.compile(fn, fullgraph=True)(x)
        self.assertEqual(expected, actual)

    @requires_gpu
    @unittest.skipIf(
        not triton_version_uses_attrs_dict(),
        "Test is only valid for new triton versions where attrs is represented by a raw dict",
    )
    def test_triton_attrs_dict_equal_1_None_format(self):
        @triton.jit
        def triton_(in_ptr, out_ptr, numel, add_amount, BLOCK_SIZE: tl.constexpr):
            offsets = tl.arange(0, BLOCK_SIZE)
            x = tl.load(in_ptr + offsets, mask=(offsets < numel))
            output = x * x
            if add_amount is not None:
                output = output + add_amount
            tl.store(out_ptr + offsets, output, mask=(offsets < numel))

        def fn(x):
            y = torch.empty_like(x)
            BLOCK_SIZE = 256
            grid = (1,)
            triton_[grid](x, y, x.numel(), None, BLOCK_SIZE)
            return y

        x = torch.full((1,), 2.5, device=GPU_TYPE)
        expected = fn(x)

        fn_c = torch.compile(fn)
        res, code = run_and_get_code(fn_c, x)
        self.assertEqual(expected, res)

        FileCheck().check("triton_meta=").check("'constants':").check("'numel': 1").run(
            code[0]
        )
        FileCheck().check("triton_meta=").check("'constants':").check(
            "'add_amount': None"
        ).run(code[0])
        FileCheck().check("triton_meta=").check("'constants':").check(
            "'BLOCK_SIZE': 256"
        ).run(code[0])

        FileCheck().check("triton_meta=").check("'signature':").check(
            "'numel': 'constexpr'"
        ).run(code[0])
        FileCheck().check("triton_meta=").check("'signature':").check(
            "'add_amount': 'constexpr'"
        ).run(code[0])
        FileCheck().check("triton_meta=").check("'signature':").check(
            "'BLOCK_SIZE': 'constexpr'"
        ).run(code[0])

    @requires_gpu
    @inductor_config.patch({"triton.autotune_at_compile_time": True})
    @parametrize("quotes", ["single", "double"])
    @parametrize("cpp_wrapper", [False, True])
    def test_kernel_with_docstring(self, quotes, cpp_wrapper):
        kernel = (
            kernel_with_docstring_single_quotes
            if quotes == "single"
            else kernel_with_docstring_double_quotes
        )

        # https://github.com/pytorch/pytorch/issues/155006
        def fn(sz):
            x = torch.empty(sz, device=GPU_TYPE)
            BLOCK_SIZE = 32
            grid = (triton.cdiv(sz, BLOCK_SIZE),)
            kernel[grid](x, sz, BLOCK_SIZE)
            return x

        actual = fn(345)
        with inductor_config.patch(cpp_wrapper=cpp_wrapper):
            compiled = torch.compile(fn, fullgraph=True)
            expected, code = run_and_get_code(compiled, 345)
        self.assertEqual(actual, expected)
        if cpp_wrapper:
            # Only a wrapper that consumes string kernels carries the escaped block.
            self.assertIn("Compile-time auto-tuning block", "\n".join(code))

    @requires_gpu
    @inductor_config.patch({"triton.autotune_at_compile_time": True})
    @parametrize("cpp_wrapper", [False, True])
    def test_kernel_with_backslash_in_docstring(self, cpp_wrapper):
        # https://github.com/pytorch/pytorch/issues/183420
        # Backslash escapes in the kernel source text must be doubled before
        # the source is spliced into the generated triple-quoted wrapper,
        # otherwise '\n' becomes a real newline in the second-stage .py file
        # and parsing fails with SyntaxError.
        def fn(sz):
            x = torch.empty(sz, device=GPU_TYPE)
            BLOCK_SIZE = 32
            grid = (triton.cdiv(sz, BLOCK_SIZE),)
            kernel_with_backslash_in_docstring[grid](x, sz, BLOCK_SIZE)
            return x

        actual = fn(345)
        with inductor_config.patch(cpp_wrapper=cpp_wrapper):
            compiled = torch.compile(fn, fullgraph=True)
            expected, code = run_and_get_code(compiled, 345)
        self.assertEqual(actual, expected)
        if cpp_wrapper:
            self.assertIn("Compile-time auto-tuning block", "\n".join(code))

    @requires_gpu
    @inductor_config.patch({"triton.autotune_at_compile_time": True})
    @parametrize("quotes", ["single", "double"])
    @parametrize("cpp_wrapper", [False, True])
    def test_kernel_inline_asm(self, quotes, cpp_wrapper):
        if torch.version.cuda:
            kernel = (
                kernel_inline_asm_single_quotes
                if quotes == "single"
                else kernel_inline_asm_double_quotes
            )
        elif GPU_TYPE == "xpu":
            kernel = (
                kernel_inline_asm_xpu_single_quotes
                if quotes == "single"
                else kernel_inline_asm_xpu_double_quotes
            )
        else:
            kernel = (
                kernel_inline_asm_rocm_single_quotes
                if quotes == "single"
                else kernel_inline_asm_rocm_double_quotes
            )

        # https://github.com/pytorch/pytorch/issues/155006
        def fn(inp):
            sz = inp.size(0)
            x = torch.empty(sz, device=GPU_TYPE)
            BLOCK_SIZE = 32
            grid = (triton.cdiv(sz, BLOCK_SIZE),)
            kernel[grid](inp, x, sz, BLOCK_SIZE)
            return x

        inp = torch.randn(345, device=GPU_TYPE)
        actual = fn(inp)
        with inductor_config.patch(cpp_wrapper=cpp_wrapper):
            compiled = torch.compile(fn, fullgraph=True)
            expected, code = run_and_get_code(compiled, inp)
        self.assertEqual(actual, expected)
        if cpp_wrapper:
            self.assertIn("Compile-time auto-tuning block", "\n".join(code))

    @requires_gpu
    @inductor_config.patch("emulate_precision_casts", True)
    def test_triton_kernel_emulate_precision_unaffected(self):
        @triton.jit
        def triton_(in_ptr, out_ptr, numel, add_amount, BLOCK_SIZE: tl.constexpr):
            offsets = tl.arange(0, BLOCK_SIZE)
            x = tl.load(in_ptr + offsets, mask=(offsets < numel))
            output = x * x
            if add_amount is not None:
                output = output + add_amount
            tl.store(out_ptr + offsets, output, mask=(offsets < numel))

        def fn(x):
            y = torch.empty_like(x)
            BLOCK_SIZE = 256
            grid = (1,)
            triton_[grid](x, y, x.numel(), None, BLOCK_SIZE)
            return y

        t1 = torch.rand(5, device=GPU_TYPE)
        fn = torch.compile(fn)
        _, (code,) = run_and_get_code(fn, t1)
        self.assertTrue("enable_fp_fusion" not in code)

    @requires_gpu
    @inductor_config.patch("emulate_precision_casts", True)
    @inductor_config.patch("max_autotune_gemm_backends", "TRITON")
    def test_triton_kernel_emulate_precision_mm_kernels_do_not_change(self):
        from torch._inductor.utils import run_and_get_code

        @torch.compile(mode="max-autotune")
        def fn(a, b):
            return a @ b

        t1 = torch.rand(512, 512, device=GPU_TYPE)
        t2 = torch.rand(512, 512, device=GPU_TYPE)
        try:
            _, (code,) = run_and_get_code(fn, t1, t2)
            self.assertTrue("enable_fp_fusion" not in code)
        except Exception as e:
            if "NoValidChoicesError" in str(e):
                raise unittest.SkipTest(
                    "where inductor has no triton mm kernels available, this test is meaningless"
                ) from e
            raise

    @requires_gpu
    def test_constexpr_handling(self):
        @triton.jit
        def copy_kernel(
            src_ptr,
            dst_ptr,
            n_elements,
            stride,
            maybe_param,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(src_ptr + offs * stride, mask=mask)
            scale = tl.where(maybe_param != 0, 0.5, 1.0)
            x = x * scale

            tl.store(dst_ptr + offs * stride, x, mask=mask)

        t = torch.randn(1024, device=GPU_TYPE)
        out = torch.empty(1024, device=GPU_TYPE)

        kwargs = {
            "src_ptr": t,
            "dst_ptr": out,
            "n_elements": 1024,
            "stride": 1,
            "maybe_param": None,  # semantically wrong, but testing frontend specialization
            "BLOCK_SIZE": 256,
        }

        ttir_module, _ = generate_ttir(copy_kernel, kwargs, tma_descriptor_metadata={})
        ttir_str = str(ttir_module)

        # `constexpr` and None values get inlined, and do not appear as function parameters.
        self.assertIn("src_ptr", ttir_str)
        self.assertIn("dst_ptr", ttir_str)
        self.assertIn("n_elements", ttir_str)
        self.assertIn("stride", ttir_str)
        self.assertNotIn("BLOCK_SIZE", ttir_str)
        self.assertNotIn("maybe_param", ttir_str)


def make_mutation_test(fn):
    @requires_gpu
    def test_fn(self):
        from torch._higher_order_ops.triton_kernel_wrap import identify_accessed_tensors

        kernel, inputs, tma_descriptor_metadata, outputs = fn()
        tensor_accesses = identify_accessed_tensors(
            kernel, inputs, tma_descriptor_metadata
        )
        mutated_tensor_names = [dep.name for dep in tensor_accesses.read_writes.writes]
        self.assertListEqual(
            mutated_tensor_names,
            outputs,
        )

    return test_fn


# Triton codegen suffers from scoping issues.
# Define helpers here
if HAS_GPU:

    @triton.jit
    def helper_id(p):
        return p

    @triton.jit
    def helper_add_and_out(x, y, out_ptr):
        return x + y, out_ptr


class MutationTests(torch._inductor.test_case.TestCase):
    # Tests injected below

    # Test that a scalar args are not flagged as mutated when passed
    # to a tt.call op.
    @make_mutation_test
    def test_scalar_via_nested_write():
        @triton.jit
        def inner(ptr, scalar_offset):
            tl.store(ptr + scalar_offset, 1.0)

        @triton.jit
        def outer(out_ptr, n_elements):
            inner(out_ptr, n_elements)

        t = torch.randn(4)
        return (
            outer,
            {"out_ptr": t, "n_elements": 4},
            {},
            ["out_ptr"],
        )

    # Regression test for #169782
    @make_mutation_test
    def test_with_none_arg():
        @triton.jit
        def add_kernel_with_none_arg(
            in_ptr0,
            optional_ptr,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            if optional_ptr is not None:
                y = tl.load(optional_ptr + offsets, mask=mask)
                x = x + y
            tl.store(out_ptr + offsets, x, mask=mask)

        t = torch.randn(4)
        return (
            add_kernel_with_none_arg,
            {
                "in_ptr0": t,
                "optional_ptr": None,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_omitted_default_arg():
        @triton.jit
        def scale_kernel(
            out_ptr,
            in_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
            SCALE: "tl.constexpr" = 2.0,
        ):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, x * SCALE, mask=mask)

        t = torch.randn(4)
        return (
            scale_kernel,
            {"out_ptr": t, "in_ptr": t, "n_elements": 4, "BLOCK_SIZE": 4},
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_out_of_order_kernel():
        @triton.jit
        def add_kernel_out_of_order(
            in_ptr0,
            n_elements,
            in_ptr1,
            out_ptr,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            add_kernel_out_of_order,
            {
                "in_ptr0": t,
                "n_elements": 4,
                "in_ptr1": t,
                "out_ptr": t,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_out_of_order_kernel_call():
        @triton.jit
        def add_kernel_out_of_order_fn1(
            in_ptr0,
            n_elements,
            in_ptr1,
            out_ptr,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            add_kernel_out_of_order_fn2(
                in_ptr0, in_ptr1, n_elements, out_ptr, BLOCK_SIZE=BLOCK_SIZE
            )

        t = torch.randn(4)
        return (
            add_kernel_out_of_order_fn1,
            {
                "in_ptr0": t,
                "n_elements": 4,
                "in_ptr1": t,
                "out_ptr": t,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_reduce_sum():
        @triton.jit
        def reduce_sum_kernel(a_ptr, c_ptr, stride_am, stride_an):
            offs_am = tl.arange(0, 4)
            offs_an = tl.arange(0, 4)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_an[None, :] * stride_an
            )
            a = tl.load(a_ptrs)
            m = tl.sum(a, axis=1)
            tl.store(c_ptr + tl.arange(0, 4), m)

        t = torch.randn(4)
        kernel = reduce_sum_kernel
        kwargs = {
            "a_ptr": t,
            "c_ptr": t,
            "stride_am": 4,
            "stride_an": 4,
        }

        # TODO(aakhundov): tt.reduce is now supported, but only
        # in the new MLIR-based Triton analysis pass (not in the
        # old TTIR string parsing-based one). remove this gating
        # and use ["c_ptr"] as `expected` after the new Triton
        # pin lands both in OSS and internally.
        ttir_module, _ = generate_ttir(kernel, kwargs, tma_descriptor_metadata={})
        if hasattr(ttir_module, "walk"):
            # with MLIR-based Triton analysis pass
            expected = ["c_ptr"]
        else:
            # with TTIR string parsing-based Triton analysis pass
            expected = ["a_ptr", "c_ptr"]

        return (
            kernel,
            kwargs,
            {},
            expected,
        )

    @make_mutation_test
    def test_argmax():
        @triton.jit
        def argmax_kernel(a_ptr, c_ptr, stride_am, stride_an):
            offs_am = tl.arange(0, 4)
            offs_an = tl.arange(0, 4)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_an[None, :] * stride_an
            )
            a = tl.load(a_ptrs)
            m = tl.argmax(a, axis=1)
            tl.store(c_ptr + tl.arange(0, 4), m)

        t = torch.randn(4)
        kernel = argmax_kernel
        kwargs = {
            "a_ptr": t,
            "c_ptr": t,
            "stride_am": 4,
            "stride_an": 4,
        }

        # TODO(aakhundov): tt.reduce is now supported, but only
        # in the new MLIR-based Triton analysis pass (not in the
        # old TTIR string parsing-based one). remove this gating
        # and use ["c_ptr"] as `expected` after the new Triton
        # pin lands both in OSS and internally.
        ttir_module, _ = generate_ttir(kernel, kwargs, tma_descriptor_metadata={})
        if hasattr(ttir_module, "walk"):
            # with MLIR-based Triton analysis pass
            expected = ["c_ptr"]
        else:
            # with TTIR string parsing-based Triton analysis pass
            expected = ["a_ptr", "c_ptr"]

        return (
            kernel,
            kwargs,
            {},
            expected,
        )

    @requires_gpu
    def test_triton_kernel_inference_mode(self):
        def f(x, y, out):
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=4)

        with torch.inference_mode():
            x = torch.ones(32, device=GPU_TYPE)
            y = torch.ones(32, device=GPU_TYPE)
            out_ref = torch.zeros_like(x)
            out_test = torch.zeros_like(x)
            f(x, y, out_ref)
            torch.compile(f)(x, y, out_test)
            self.assertEqual(out_ref, out_test)

    @make_mutation_test
    def test_cumsum():
        @triton.jit
        def cumsum_kernel(in_ptr, out_ptr, XBLOCK: tl.constexpr, RBLOCK: tl.constexpr):
            rindex = tl.arange(0, RBLOCK)[None, :]
            xindex = tl.arange(0, XBLOCK)[:, None]
            data = tl.load(in_ptr + rindex)
            scan = tl.cumsum(data, 1)
            expected_max = tl.sum(data, 1)
            tl.device_assert(scan <= expected_max)
            tl.store(out_ptr + xindex * RBLOCK + rindex, scan)

        t = torch.randn(4)
        kernel = cumsum_kernel
        kwargs = {
            "in_ptr": t,
            "out_ptr": t,
            "XBLOCK": 4,
            "RBLOCK": 16,
        }

        # TODO(aakhundov): tt.scan is now supported, but only
        # in the new MLIR-based Triton analysis pass (not in the
        # old TTIR string parsing-based one). remove this gating
        # and use ["out_ptr"] as `expected` after the new Triton
        # pin lands both in OSS and internally.
        ttir_module, _ = generate_ttir(kernel, kwargs, tma_descriptor_metadata={})
        if hasattr(ttir_module, "walk"):
            # with MLIR-based Triton analysis pass
            expected = ["out_ptr"]
        else:
            # with TTIR string parsing-based Triton analysis pass
            expected = ["in_ptr", "out_ptr"]

        return (
            kernel,
            kwargs,
            {},
            expected,
        )

    @make_mutation_test
    def test_fn_call_one_return():
        @triton.jit
        def add_kernel_with_fn_call(
            in_ptr0,
            in_ptr1,
            n_elements,
            out_ptr,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            out = helper_id(out_ptr)
            tl.store(out + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            add_kernel_with_fn_call,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "n_elements": 4,
                "out_ptr": t,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_fn_call_multi_return():
        @triton.jit
        def add_kernel_with_fn_call(
            in_ptr0,
            in_ptr1,
            n_elements,
            out_ptr,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output, out = helper_add_and_out(x, y, out_ptr)
            tl.store(out + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            add_kernel_with_fn_call,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "n_elements": 4,
                "out_ptr": t,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_nested_cond_op_kernel():
        @triton.jit
        def nested_cond_op_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            if tl.program_id(0) == 0:
                if tl.program_id(1) == 0:
                    output = x + y
                    tl.store(out_ptr + offsets, output, mask=mask)
            else:
                pass

        t = torch.randn(4)
        return (
            nested_cond_op_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_add_for_loop():
        @triton.jit
        def add_4_times_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements: "tl.constexpr",
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
            for _ in range(4):
                output += x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            add_4_times_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_add_for_loop2():
        @triton.jit
        def add_1_time_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            for i in range(BLOCK_SIZE):
                i = tl.multiple_of(i, 1)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            add_1_time_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_add_nested_for_loop():
        @triton.jit
        def add_4_times_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements: "tl.constexpr",
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
            for _ in range(2):
                for _ in range(2):
                    output += x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            add_4_times_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_add_nested_for_loop_multi_return():
        @triton.jit
        def add_4_times_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements: "tl.constexpr",
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
            output2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
            for _ in range(2):
                for _ in range(2):
                    output1 += y
                    output2 += x
            output = output1 + output2
            tl.store(out_ptr + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            add_4_times_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_labels():
        @triton.jit
        def kernel_with_label(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            if pid > 1:
                return
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        t = torch.randn(4)
        return (
            kernel_with_label,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        )

    @make_mutation_test
    def test_for_loop_arg():
        @triton.jit
        def fwd_kernel(
            X_ptr,
            W1_ptr,
            b1_ptr,
            O_ptr,
            M: tl.constexpr,
            C1: tl.constexpr,
            C2: tl.constexpr,
            BLOCK_SIZE_M: tl.constexpr,
            BLOCK_SIZE_C2: tl.constexpr,
        ):
            # Get program ids
            pid_m = tl.program_id(0)

            # Compute offsets
            offs_c1 = tl.arange(0, C1)
            offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

            # Load input data
            x_block_ptr = X_ptr + offs_m[:, None] * C1 + offs_c1[None, :]
            x = tl.load(x_block_ptr)

            # Compute gating
            for c2 in range(tl.cdiv(C2, BLOCK_SIZE_C2)):
                # Compute block pointers
                offs_c2 = c2 * BLOCK_SIZE_C2 + tl.arange(0, BLOCK_SIZE_C2)
                o_block_ptr = O_ptr + offs_m[:, None] * C2 + offs_c2[None, :]
                w1_block_ptr = W1_ptr + offs_c1[:, None] * C2 + offs_c2[None, :]
                b1_block_ptr = b1_ptr + offs_c2

                # Compute output
                w = tl.load(w1_block_ptr)
                b = tl.load(b1_block_ptr)
                o = tl.dot(x, w, allow_tf32=False)
                o += b[None, :]

                # Store output
                tl.store(o_block_ptr, o)

        t = torch.randn(64)
        return (
            fwd_kernel,
            {
                "X_ptr": t,
                "W1_ptr": t,
                "b1_ptr": t,
                "O_ptr": t,
                "M": 64,
                "C1": 64,
                "C2": 64,
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_C2": 64,
            },
            {},
            ["O_ptr"],
        )

    @requires_block_ptr
    @make_mutation_test
    def test_for_loop_arg_2():
        @triton.jit
        def fwd_kernel(
            x_ptr,
            o_ptr,
            M,
            N,
            stride_m,
            stride_n,
            BLOCK_B: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            # Get program ids
            pid_m = tl.program_id(0)
            X_block_ptr = tl.make_block_ptr(
                base=x_ptr,
                shape=(M, N),
                strides=(stride_m, stride_n),
                offsets=(0, 0),
                block_shape=(BLOCK_M, BLOCK_N),
                order=(1, 0),
            )
            O_block_ptr = tl.make_block_ptr(
                base=o_ptr,
                shape=(M, N),
                strides=(stride_m, stride_n),
                offsets=(0, 0),
                block_shape=(BLOCK_M, BLOCK_N),
                order=(1, 0),
            )

            for _ in range(BLOCK_B):
                x = tl.load(X_block_ptr)
                tl.store(O_block_ptr, x)

                X_block_ptr = tl.advance(X_block_ptr, (BLOCK_M, 0))
                O_block_ptr = tl.advance(O_block_ptr, (BLOCK_M, 0))

        t = torch.randn((32, 64, 128))
        o = torch.empty_like(t)
        B, M, N = t.shape
        return (
            fwd_kernel,
            {
                "x_ptr": t,
                "o_ptr": o,
                "M": M,
                "N": N,
                "stride_m": N,
                "stride_n": 1,
                "BLOCK_B": B,
                "BLOCK_M": M,
                "BLOCK_N": N,
            },
            {},
            ["o_ptr"],
        )

    @requires_block_ptr
    @make_mutation_test
    def test_while_loop():
        @triton.jit
        def fwd_kernel(
            x_ptr,
            o_ptr,
            M,
            N,
            stride_m,
            stride_n,
            BLOCK_B: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            # Get program ids
            pid_m = tl.program_id(0)
            X_block_ptr = tl.make_block_ptr(
                base=x_ptr,
                shape=(M, N),
                strides=(stride_m, stride_n),
                offsets=(0, 0),
                block_shape=(BLOCK_M, BLOCK_N),
                order=(1, 0),
            )
            O_block_ptr = tl.make_block_ptr(
                base=o_ptr,
                shape=(M, N),
                strides=(stride_m, stride_n),
                offsets=(0, 0),
                block_shape=(BLOCK_M, BLOCK_N),
                order=(1, 0),
            )

            i = 0
            while i < BLOCK_B:
                x = tl.load(X_block_ptr)
                tl.store(O_block_ptr, x)

                X_block_ptr = tl.advance(X_block_ptr, (BLOCK_M, 0))
                O_block_ptr = tl.advance(O_block_ptr, (BLOCK_M, 0))
                i += 1

        t = torch.randn((32, 64, 128))
        o = torch.empty_like(t)
        B, M, N = t.shape
        return (
            fwd_kernel,
            {
                "x_ptr": t,
                "o_ptr": o,
                "M": M,
                "N": N,
                "stride_m": N,
                "stride_n": 1,
                "BLOCK_B": B,
                "BLOCK_M": M,
                "BLOCK_N": N,
            },
            {},
            ["o_ptr"],
        )

    @make_mutation_test
    def test_branch_with_multiple_yield_args():
        @triton.jit
        def branch_with_multiple_yield_args(
            in_ptr0,
            in_ptr1,
            out_ptr,
            conditional_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            conditional = tl.load(conditional_ptr)
            if conditional:
                in0 = in_ptr0 + 1
                in1 = in_ptr1 + 1
                out = out_ptr + 1
            else:
                in0 = in_ptr0
                in1 = in_ptr1
                out = out_ptr
            x = tl.load(in0 + offsets, mask=mask)
            y = tl.load(in1 + offsets, mask=mask)
            tl.store(out + offsets, x + y, mask=mask)

        x = torch.randn(15)
        y = torch.randn(15)
        out = torch.zeros(15)
        conditional = torch.tensor(True)
        return (
            branch_with_multiple_yield_args,
            {
                "in_ptr0": x,
                "in_ptr1": y,
                "out_ptr": out,
                "conditional_ptr": conditional,
                "n_elements": 14,
                "BLOCK_SIZE": 16,
            },
            {},
            ["out_ptr"],
        )

    def test_get_tma_stores(self):
        from torch._higher_order_ops.triton_kernel_wrap import (
            get_tma_stores,
            Intermediate,
            Op,
            Param,
        )

        functions = {
            "helper": {
                Intermediate(idx=0): [
                    Op(
                        "tt.reinterpret_tensor_descriptor",
                        None,
                        [Param(idx=0)],
                        Intermediate(idx=0),
                    )
                ],
            },
            "main": {
                Intermediate(idx=-1): [
                    Op(
                        "tt.call",
                        "helper",
                        [Param(idx=0), Param(idx=1)],
                        Intermediate(idx=-1),
                    )
                ],
            },
        }

        self.assertEqual(get_tma_stores(functions, "helper"), set())
        self.assertEqual(get_tma_stores(functions, "main"), set())

        functions["helper"][Intermediate(idx=-1)] = [
            Op(
                "tt.experimental_descriptor_store",
                None,
                [Intermediate(idx=0), Param(idx=1)],
                Intermediate(idx=-1),
            )
        ]
        get_tma_stores.reset()

        self.assertEqual(
            get_tma_stores(functions, "helper"), {Param(idx=0), Intermediate(idx=0)}
        )
        self.assertEqual(get_tma_stores(functions, "main"), {Param(idx=0)})

    def test_tensormap_create_marks_descriptor_write(self):
        from torch._higher_order_ops.triton_kernel_wrap import (
            analyze_kernel_access,
            Intermediate,
            Op,
            Param,
        )

        functions = {
            "main": {
                Intermediate(idx=-1): [
                    Op(
                        "tt.experimental_tensormap_create",
                        None,
                        [Param(idx=0), Param(idx=1)],
                        Intermediate(idx=-1),
                    )
                ],
            },
        }

        analyze_kernel_access.reset()
        tensor_accesses = analyze_kernel_access(
            functions,
            "main",
            2,
            ("workspace", "global_ptr"),
            frozenset({0, 1}),
        )

        write_names = [dep.name for dep in tensor_accesses.read_writes.writes]
        self.assertListEqual(write_names, ["workspace"])

    def test_register_kernel_access_op_updates_direct_analysis_after_reset(self):
        from torch._higher_order_ops import triton_kernel_wrap as tkw
        from torch._higher_order_ops.triton_kernel_wrap import (
            analyze_kernel_access,
            get_tma_stores,
            Intermediate,
            Op,
            Param,
        )

        custom_store = "custom_tma.cache_test_store"
        functions = {
            "main": {
                Intermediate(idx=-1): [
                    Op(custom_store, None, [Param(idx=0)], Intermediate(idx=-1))
                ],
            },
        }

        try:
            analyze_kernel_access.reset()
            tensor_accesses = analyze_kernel_access(
                functions,
                "main",
                1,
                ("out_ptr",),
                frozenset({0}),
            )
            self.assertEqual(len(tensor_accesses.read_writes.writes), 0)

            tkw.register_kernel_access_op(custom_store, write_indexes=[0])
            # identify_accessed_tensors resets production caches per invocation.
            # Direct analyze_kernel_access callers must reset before re-analysis.
            analyze_kernel_access.reset()
            tensor_accesses = analyze_kernel_access(
                functions,
                "main",
                1,
                ("out_ptr",),
                frozenset({0}),
            )
            write_names = [dep.name for dep in tensor_accesses.read_writes.writes]
            self.assertListEqual(write_names, ["out_ptr"])
        finally:
            tkw.unregister_kernel_access_op(custom_store)
            analyze_kernel_access.reset()
            get_tma_stores.reset()

    def test_clone_preserve_strides_still_importable(self):
        # Dispatch modes outside torch import it from triton_kernel_wrap.
        from torch._higher_order_ops.triton_kernel_wrap import clone_preserve_strides
        from torch._prims_common import clone_preserve_strides as expected

        self.assertIs(clone_preserve_strides, expected)

    def test_register_kernel_access_op_rejects_ignore_with_indexes(self):
        from torch._higher_order_ops import triton_kernel_wrap as tkw

        msg = "custom_tma.invalid: ignore_if cannot be combined with read/write indexes"
        with self.assertRaisesRegex(AssertionError, msg):
            tkw.register_kernel_access_op(
                "custom_tma.invalid", write_indexes=[0], ignore_if=lambda op: True
            )

    def test_kernel_access_op_can_read_and_write(self):
        from torch._higher_order_ops.triton_kernel_wrap import (
            analyze_kernel_access,
            Intermediate,
            Op,
            Param,
        )

        functions = {
            "main": {
                Intermediate(idx=-1): [
                    Op("tt.atomic_rmw", None, [Param(idx=0)], Intermediate(idx=-1))
                ],
            },
        }

        analyze_kernel_access.reset()
        tensor_accesses = analyze_kernel_access(
            functions,
            "main",
            1,
            ("in_out_ptr",),
            frozenset({0}),
        )
        read_names = [dep.name for dep in tensor_accesses.read_writes.reads]
        write_names = [dep.name for dep in tensor_accesses.read_writes.writes]
        self.assertListEqual(read_names, ["in_out_ptr"])
        self.assertListEqual(write_names, ["in_out_ptr"])

    @unittest.skipIf(
        not has_triton_experimental_host_tma(),
        "requires experimental TMA descriptor API",
    )
    @make_mutation_test
    def test_add_kernel_on_device_tma_old_api():
        a = torch.randn(1024, 1024)
        b = torch.randn(1024, 1024)
        c = torch.empty(1024, 1024)
        workspace = torch.empty(128 * 3, dtype=torch.int8)
        return (
            add_kernel_on_device_tma_old_api,
            {
                "a_ptr": a,
                "b_ptr": b,
                "c_ptr": c,
                "m": 1024,
                "n": 1024,
                "workspace": workspace,
                "BLOCK_SIZE": 32,
            },
            {},
            ["c_ptr", "workspace"],
        )

    @unittest.skipIf(
        not has_triton_tensor_descriptor_host_tma(),
        "requires TensorDescriptor API in Triton",
    )
    @make_mutation_test
    def test_add_kernel_on_device_tma_new_api():
        a = torch.randn(1024, 1024)
        b = torch.randn(1024, 1024)
        c = torch.empty(1024, 1024)
        workspace = torch.empty(
            128 * 3, dtype=torch.int8
        )  # Not used by the new API but kept for consistency
        return (
            add_kernel_on_device_tma_new_api,
            {
                "a_ptr": a,
                "b_ptr": b,
                "c_ptr": c,
                "m": 1024,
                "n": 1024,
                "workspace": workspace,
                "BLOCK_SIZE": 32,
            },
            {},
            ["c_ptr"],
        )

    @unittest.skipIf(
        not has_triton_tensor_descriptor_host_tma(),
        "requires TensorDescriptor API in Triton",
    )
    @requires_gpu
    def test_descriptor_load_store_read_write_detection(self):
        """
        Regression test: tl.make_tensor_descriptor + desc.load()/desc.store()
        generates tt.descriptor_load/tt.descriptor_store ops in TTIR. These
        must be recognized by identify_accessed_tensors so that Inductor
        correctly tracks read/write dependencies.
        """
        from torch._higher_order_ops.triton_kernel_wrap import identify_accessed_tensors

        @triton.jit
        def add_kernel_descriptor_method(
            in_ptr0,
            in_ptr1,
            out_ptr,
            M,
            N,
            BLOCK_M: "tl.constexpr",
            BLOCK_N: "tl.constexpr",
        ):
            in0_desc = tl.make_tensor_descriptor(
                in_ptr0,
                [M, N],
                [N, 1],
                [BLOCK_M, BLOCK_N],
            )
            in1_desc = tl.make_tensor_descriptor(
                in_ptr1,
                [M, N],
                [N, 1],
                [BLOCK_M, BLOCK_N],
            )
            out_desc = tl.make_tensor_descriptor(
                out_ptr,
                [M, N],
                [N, 1],
                [BLOCK_M, BLOCK_N],
            )
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            off_m = pid_m * BLOCK_M
            off_n = pid_n * BLOCK_N
            a = in0_desc.load([off_m, off_n])
            b = in1_desc.load([off_m, off_n])
            out_desc.store([off_m, off_n], a + b)

        t = torch.randn(64, 64)
        tensor_accesses = identify_accessed_tensors(
            add_kernel_descriptor_method,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "M": 64,
                "N": 64,
                "BLOCK_M": 32,
                "BLOCK_N": 32,
            },
            {},
        )
        read_names = [dep.name for dep in tensor_accesses.read_writes.reads]
        write_names = [dep.name for dep in tensor_accesses.read_writes.writes]
        self.assertListEqual(read_names, ["in_ptr0", "in_ptr1"])
        self.assertListEqual(write_names, ["out_ptr"])

    @unittest.skipUnless(
        HAS_GPU or (HAS_CPU and TRITON_HAS_CPU),
        "requires gpu or triton cpu",
    )
    def test_custom_tma_descriptor_ops_keep_triton_launcher(self):
        import triton

        from torch._higher_order_ops import triton_kernel_wrap as tkw
        from torch._higher_order_ops.triton_kernel_wrap import (
            analyze_kernel_access,
            get_tma_stores,
            identify_accessed_tensors,
            Intermediate,
            Op,
            Param,
        )

        custom_store = "custom_tma.descriptor_store"
        custom_load = "custom_tma.descriptor_load"
        device = GPU_TYPE if HAS_GPU else "cpu"

        functions = {
            "mul2_kernel": {
                Intermediate(idx=0): [
                    Op(
                        "tt.make_tensor_descriptor",
                        None,
                        [Param(idx=0)],
                        Intermediate(idx=0),
                    )
                ],
                Intermediate(idx=1): [
                    Op(
                        "tt.make_tensor_descriptor",
                        None,
                        [Param(idx=1)],
                        Intermediate(idx=1),
                    )
                ],
                Intermediate(idx=2): [
                    Op(custom_load, None, [Intermediate(idx=0)], Intermediate(idx=2))
                ],
                Intermediate(idx=-1): [
                    Op(
                        custom_store,
                        None,
                        [Intermediate(idx=1), Intermediate(idx=2)],
                        Intermediate(idx=-1),
                    )
                ],
            }
        }

        try:
            tkw.register_kernel_access_op(
                custom_store, write_indexes=[0], is_tma_store=True
            )
            tkw.register_kernel_access_op(custom_load, read_indexes=[0])
            with (
                mock.patch.object(
                    tkw,
                    "generate_ttir",
                    return_value=(
                        object(),
                        ["in_ptr0", "out_ptr", "n_elements", "BLOCK_SIZE"],
                    ),
                ),
                mock.patch.object(tkw, "ttir_to_functions", return_value=functions),
            ):
                x = torch.rand(16, device=device)
                tensor_accesses = identify_accessed_tensors(
                    mul2_kernel,
                    {
                        "in_ptr0": x,
                        "out_ptr": x,
                        "n_elements": x.numel(),
                        "BLOCK_SIZE": 16,
                    },
                    {},
                )
                read_names = [dep.name for dep in tensor_accesses.read_writes.reads]
                write_names = [dep.name for dep in tensor_accesses.read_writes.writes]
                self.assertListEqual(read_names, ["in_ptr0"])
                self.assertListEqual(write_names, ["out_ptr"])

                def f(x):
                    output = torch.zeros_like(x)
                    grid = (triton.cdiv(x.numel(), 16),)
                    mul2_kernel[grid](x, output, x.numel(), BLOCK_SIZE=16)
                    return output

                config_patch = (
                    inductor_config.patch("cpu_backend", "triton")
                    if device == "cpu"
                    else contextlib.nullcontext()
                )
                with config_patch:
                    actual, (code,) = run_and_get_code(torch.compile(f), x)
                self.assertEqual(actual, 2 * x)
                if inductor_config.cpp_wrapper:
                    self.assertIn("launchKernel(mul2_kernel_0", code)
                else:
                    self.assertIn("mul2_kernel_0.run(", code)
        finally:
            tkw.unregister_kernel_access_op(custom_store)
            tkw.unregister_kernel_access_op(custom_load)
            analyze_kernel_access.reset()
            get_tma_stores.reset()


if HAS_GPU:
    t = torch.randn(4)
    tt = torch.randn(4, 1)
    tests = [
        [
            add_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        ],
        [
            add_kernel_2d_autotuned,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "x_elements": 4,
                "y_elements": 4,
            },
            {},
            ["out_ptr"],
        ],
        [
            indirection_kernel,
            {
                "in_ptr0": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
                "ACTIVATION": "mul2_inplace_kernel",
            },
            {},
            ["in_ptr0", "out_ptr"],
        ],
        [
            indirection_kernel,
            {
                "in_ptr0": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
                "ACTIVATION": "add_kernel",
            },
            {},
            ["out_ptr"],
        ],
        [
            mul2_inplace_kernel,
            {"ptr": t, "n_elements": 4, "BLOCK_SIZE": 4},
            {},
            ["ptr"],
        ],
        [
            inline_asm_kernel_is_pure_true,
            {"X": t, "Y": t, "Z": t, "n": 4, "BLOCK": 4},
            {},
            ["Z"],
        ],
        [
            inline_asm_kernel_is_pure_false,
            {"X": t, "Y": t, "Z": t, "n": 4, "BLOCK": 4},
            {},
            ["X", "Y", "Z"],
        ],
        [
            add_kernel_with_block_ptr,
            {
                "x_ptr": t,
                "y_ptr": t,
                "output_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["output_ptr"],
        ],
        [
            kernel_with_block_ptr_2d,
            {
                "x_ptr": tt,
                "output_ptr": tt,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["output_ptr"],
        ],
        [
            add_kernel_with_import,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        ],
        [
            atomic_add_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        ],
        [
            add_4_times_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        ],
        [
            cond_op_kernel,
            {
                "in_ptr0": t,
                "in_ptr1": t,
                "out_ptr": t,
                "n_elements": 4,
                "BLOCK_SIZE": 4,
            },
            {},
            ["out_ptr"],
        ],
    ]
    for kernel, inputs, tma_descriptor_metadata, outputs in tests:
        fn = make_mutation_test(
            # Add default arguments to avoid Python lambda capture pitfall
            # This forces the capture at lambda creation
            lambda kernel=kernel,
            inputs=inputs,
            tma_descriptor_metadata=tma_descriptor_metadata,
            outputs=outputs: (
                kernel,
                inputs,
                tma_descriptor_metadata,
                outputs,
            )
        )
        name = f"test_mutations_{kernel.fn.__name__}"
        # Poor way to make test names be unique
        while name in MutationTests.__dict__:
            name += "1"

        if kernel.fn.__name__ == "add_kernel_2d_autotuned":
            fn = unittest.skip("Fails with Triton update")(fn)
        elif kernel.fn.__name__ in {
            "add_kernel_with_block_ptr",
            "kernel_with_block_ptr_2d",
        }:
            fn = requires_block_ptr(fn)

        setattr(MutationTests, name, fn)


class CustomOpTests(torch._inductor.test_case.TestCase):
    """Tests for custom ops wrapping triton kernels"""

    @unittest.skipIf(not has_triton_package(), "requires Triton")
    @common_utils.parametrize(
        "path_kind",
        ["valid", "main", "missing_module", "missing_class", "rebound_class"],
    )
    def test_host_tma_descriptor_import_path(self, path_kind):
        import triton.tools.tensor_descriptor as descriptor_module

        class HostDescriptor(descriptor_module.TensorDescriptor):
            @classmethod
            def from_tensor(cls, tensor, block_shape):
                return cls(tensor, tensor.shape, tensor.stride(), block_shape)

        HostDescriptor.__module__ = descriptor_module.__name__
        x = torch.randn(16)
        descriptor = HostDescriptor.from_tensor(x, [16])
        with (
            mock.patch.object(
                descriptor_module, "HostDescriptor", HostDescriptor, create=True
            ),
            mock.patch(
                "torch.utils._triton.has_triton_tensor_descriptor_host_tma",
                return_value=True,
            ),
        ):
            if path_kind == "main":
                HostDescriptor.__module__ = "__main__"
            elif path_kind == "missing_module":
                HostDescriptor.__module__ = "_missing_tma_descriptor_test_module"
            elif path_kind == "missing_class":
                HostDescriptor.__name__ = "MissingHostDescriptor"
            elif path_kind == "rebound_class":
                descriptor_module.HostDescriptor = descriptor_module.TensorDescriptor

            if path_kind == "valid":
                base, metadata = maybe_unpack_host_tma_descriptor(descriptor)
                self.assertIs(base, x)
                self.assertEqual(
                    metadata,
                    ("stable", ([16], descriptor_module.__name__, "HostDescriptor")),
                )
            else:
                with self.assertRaisesRegex(RuntimeError, "class must be importable"):
                    maybe_unpack_host_tma_descriptor(descriptor)

    @unittest.skipIf(not has_triton_package(), "requires Triton")
    @common_utils.parametrize("padding", ["zero", "nan"])
    @common_utils.parametrize("round_f32_to_tf32", [False, True])
    def test_host_tma_descriptor_factory_defaults(self, padding, round_f32_to_tf32):
        import triton.tools.tensor_descriptor as descriptor_module

        factory_calls = []

        class HostDescriptor(descriptor_module.TensorDescriptor):
            @classmethod
            def from_tensor(
                cls,
                tensor,
                block_shape,
                padding=padding,
                round_f32_to_tf32=round_f32_to_tf32,
            ):
                factory_calls.append(tensor)
                return cls(
                    tensor,
                    tensor.shape,
                    tensor.stride(),
                    block_shape,
                    padding,
                    round_f32_to_tf32,
                )

        HostDescriptor.__module__ = descriptor_module.__name__
        x = torch.randn(16)
        descriptor = HostDescriptor(x, x.shape, x.stride(), [16])
        with (
            mock.patch.object(
                descriptor_module, "HostDescriptor", HostDescriptor, create=True
            ),
            mock.patch(
                "torch.utils._triton.has_triton_tensor_descriptor_host_tma",
                return_value=True,
            ),
        ):
            if padding == "zero" and not round_f32_to_tf32:
                base, metadata = maybe_unpack_host_tma_descriptor(descriptor)
                self.assertIs(base, x)
                self.assertEqual(
                    metadata,
                    ("stable", ([16], descriptor_module.__name__, "HostDescriptor")),
                )
            else:
                with self.assertRaisesRegex(RuntimeError, "defaults do not reproduce"):
                    maybe_unpack_host_tma_descriptor(descriptor)
            self.assertEqual(factory_calls, [])

    @unittest.skipIf(not has_triton_package(), "requires Triton")
    @common_utils.parametrize("signature_kind", ["wrapped", "custom_signature"])
    @common_utils.parametrize("padding", ["zero", "nan"])
    def test_host_tma_descriptor_signature_metadata(self, signature_kind, padding):
        import triton.tools.tensor_descriptor as descriptor_module

        factory_calls = []

        class HostDescriptor(descriptor_module.TensorDescriptor):
            pass

        def from_tensor(tensor, block_shape, *, padding=padding):
            factory_calls.append(tensor)
            return HostDescriptor(
                tensor, tensor.shape, tensor.stride(), block_shape, padding
            )

        original = descriptor_module.TensorDescriptor.from_tensor
        if signature_kind == "wrapped":
            from_tensor = functools.wraps(original)(from_tensor)
        else:
            from_tensor.__signature__ = inspect.signature(original)
        HostDescriptor.from_tensor = staticmethod(from_tensor)
        HostDescriptor.__module__ = descriptor_module.__name__
        tensor = torch.randn(16)
        descriptor = HostDescriptor.from_tensor(tensor, [16], padding="zero")
        factory_calls.clear()
        with (
            mock.patch.object(
                descriptor_module, "HostDescriptor", HostDescriptor, create=True
            ),
            mock.patch(
                "torch.utils._triton.has_triton_tensor_descriptor_host_tma",
                return_value=True,
            ),
        ):
            if padding == "nan":
                with self.assertRaisesRegex(RuntimeError, "defaults do not reproduce"):
                    maybe_unpack_host_tma_descriptor(descriptor)
            else:
                base, metadata = maybe_unpack_host_tma_descriptor(descriptor)
                self.assertIs(base, tensor)
                self.assertEqual(
                    metadata,
                    ("stable", ([16], descriptor_module.__name__, "HostDescriptor")),
                )
            self.assertEqual(factory_calls, [])

    @unittest.skipIf(not has_triton_package(), "requires Triton")
    @common_utils.parametrize("keyword_only", [False, True])
    def test_host_tma_descriptor_unmodeled_factory_option(self, keyword_only):
        import triton.tools.tensor_descriptor as descriptor_module

        factory_calls = []

        class HostDescriptor(descriptor_module.TensorDescriptor):
            pass

        if keyword_only:

            @classmethod
            def from_tensor(cls, tensor, block_shape, *, padding_mode="nan"):
                factory_calls.append(tensor)
                return cls(
                    tensor,
                    tensor.shape,
                    tensor.stride(),
                    block_shape,
                    padding=padding_mode,
                )

        else:

            @classmethod
            def from_tensor(cls, tensor, block_shape, padding_mode="nan"):
                factory_calls.append(tensor)
                return cls(
                    tensor,
                    tensor.shape,
                    tensor.stride(),
                    block_shape,
                    padding=padding_mode,
                )

        HostDescriptor.from_tensor = from_tensor
        HostDescriptor.__module__ = descriptor_module.__name__
        tensor = torch.randn(16)
        descriptor = HostDescriptor.from_tensor(tensor, [16], padding_mode="zero")
        factory_calls.clear()
        with (
            mock.patch.object(
                descriptor_module, "HostDescriptor", HostDescriptor, create=True
            ),
            mock.patch(
                "torch.utils._triton.has_triton_tensor_descriptor_host_tma",
                return_value=True,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "unsupported optional arguments"):
                maybe_unpack_host_tma_descriptor(descriptor)
            self.assertEqual(factory_calls, [])

    @unittest.skipIf(not has_triton_package(), "requires Triton")
    @common_utils.parametrize(
        "signature_kind", ["positional", "keyword_only", "uninspectable"]
    )
    def test_host_tma_descriptor_factory_signature(self, signature_kind):
        import triton.tools.tensor_descriptor as descriptor_module

        class HostDescriptor(descriptor_module.TensorDescriptor):
            pass

        if signature_kind == "keyword_only":

            @classmethod
            def from_tensor(cls, tensor, block_shape, *, required):
                return cls(tensor, tensor.shape, tensor.stride(), block_shape)

        else:

            @classmethod
            def from_tensor(cls, tensor, block_shape, required):
                return cls(tensor, tensor.shape, tensor.stride(), block_shape)

        HostDescriptor.__module__ = descriptor_module.__name__
        x = torch.randn(16)
        descriptor = HostDescriptor(x, x.shape, x.stride(), [16])
        signature_patch = (
            mock.patch(
                "torch._higher_order_ops.triton_kernel_wrap.inspect.signature",
                side_effect=ValueError("signature unavailable"),
            )
            if signature_kind == "uninspectable"
            else contextlib.nullcontext()
        )
        with (
            mock.patch.object(
                descriptor_module, "HostDescriptor", HostDescriptor, create=True
            ),
            mock.patch.object(HostDescriptor, "from_tensor", from_tensor),
            mock.patch(
                "torch.utils._triton.has_triton_tensor_descriptor_host_tma",
                return_value=True,
            ),
            signature_patch,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "must be reconstructible with from_tensor"
            ):
                maybe_unpack_host_tma_descriptor(descriptor)

    @requires_gpu
    @common_utils.parametrize("autotuned", [False, True])
    @common_utils.parametrize("dynamic", [False, True])
    def test_add_kernel(self, autotuned, dynamic):
        from torch._inductor.utils import run_and_get_code

        libname = "my_cool_namespace"
        opname = "my_triton_operator"

        @torch.library.triton_op(f"{libname}::{opname}", mutates_args={})
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            if autotuned:
                capture_triton(add_kernel_autotuned)[grid](x, y, output, n_elements)
            else:
                capture_triton(add_kernel)[grid](x, y, output, n_elements, 16)
            return output

        def f(x, y):
            return add(x, y)

        x = torch.randn(3, device=GPU_TYPE)
        y = torch.randn(3, device=GPU_TYPE)

        out = f(x, y)
        expected = x + y
        self.assertEqual(out, expected)
        out_compiled, codes = run_and_get_code(torch.compile(f, dynamic=dynamic), x, y)
        self.assertEqual(out_compiled, expected)
        self.assertEqual(len(codes), 1)

        # Check that we decomposed the operator away
        code = "\n".join(codes[0])
        self.assertNotIn(libname, code)
        self.assertNotIn(opname, code)

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("backend", ["aot_eager", "inductor", "aoti"])
    def test_host_tma_descriptor_in_triton_op(self, backend):
        # Host-side TMA descriptors built inside a triton_op body are captured by
        # the non-Dynamo tracing path, which must turn them into TMA descriptor
        # metadata instead of leaving them as opaque constant args.
        if not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")

        from triton.tools.tensor_descriptor import TensorDescriptor

        libname = "my_cool_namespace"
        opname = "my_tma_operator"
        BLOCK_SIZE_X, BLOCK_SIZE_Y = 16, 32

        @torch.library.triton_op(f"{libname}::{opname}", mutates_args={})
        def tma_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            x_size, y_size = out.size()

            def grid(meta):
                return (
                    triton.cdiv(x_size, meta["BLOCK_SIZE_X"]),
                    triton.cdiv(y_size, meta["BLOCK_SIZE_Y"]),
                )

            descs = [
                TensorDescriptor.from_tensor(t, [BLOCK_SIZE_X, BLOCK_SIZE_Y])
                for t in (x, y, out)
            ]
            capture_triton(add_kernel_with_tma_2d_new_api)[grid](
                *descs,
                BLOCK_SIZE_X=BLOCK_SIZE_X,
                BLOCK_SIZE_Y=BLOCK_SIZE_Y,
            )
            return out

        def f(x, y):
            return tma_add(x, y)

        x = torch.randn((25, 16), device=GPU_TYPE)
        y = torch.randn((25, 16), device=GPU_TYPE)
        expected = x + y

        self.assertEqual(f(x, y), expected)

        if backend == "aoti":
            try:
                from .test_aot_inductor_utils import AOTIRunnerUtil
            except ImportError:
                from test_aot_inductor_utils import AOTIRunnerUtil

            empty_x = torch.empty((0, 16), device=GPU_TYPE)
            empty_y = torch.empty((0, 16), device=GPU_TYPE)
            batch = torch.export.Dim("tma_batch")
            with inductor_config.patch("triton.autotune_at_compile_time", False):
                outputs = AOTIRunnerUtil.run_multiple(
                    f,
                    [(x, y), (empty_x, empty_y)],
                    dynamic_shapes=(({0: batch}, {0: batch}),),
                )
            self.assertEqual(outputs[0], expected)
            self.assertEqual(outputs[1], empty_x + empty_y)
            return

        compiled = torch.compile(f, fullgraph=True, backend=backend)
        if backend == "inductor":
            from torch._inductor.utils import run_and_get_code

            compiled_out, codes = run_and_get_code(compiled, x, y)
            # The descriptors must be codegen'd as TMA descriptor args rather
            # than passed through as opaque constant args.
            self.assertIn("TensorDescriptor.from_tensor(", codes[0])
            self.assertIn(f"tensordesc<fp32[{BLOCK_SIZE_X}, {BLOCK_SIZE_Y}]>", codes[0])
        else:
            compiled_out = compiled(x, y)
        self.assertEqual(compiled_out, expected)

    @requires_cuda_tma
    @requires_gpu
    @common_utils.parametrize("backend", ["inductor", "aoti"])
    def test_host_tma_descriptor_wide_block_interleaved_args(self, backend):
        # A descriptor whose innermost block spans more than 128 bytes
        # (fp16 x 128 = 256B). The compiler chooses the swizzle and final box
        # shape; AOTI must use that metadata rather than re-derive either value.
        if not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")

        from triton.tools.tensor_descriptor import TensorDescriptor

        BLOCK_SIZE_X, BLOCK_SIZE_Y = 64, 128
        TENSOR_SIZE_X, TENSOR_SIZE_Y = 128, 256

        @torch.library.triton_op("my_cool_namespace::my_wide_tma_op", mutates_args={})
        def tma_add_wide(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: torch.Tensor,
            bias: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.zeros_like(x)
            x_view = x.view(TENSOR_SIZE_X, TENSOR_SIZE_Y)
            y_view = y.view(TENSOR_SIZE_X, TENSOR_SIZE_Y)
            out_view = out.view(TENSOR_SIZE_X, TENSOR_SIZE_Y)

            def grid(meta):
                return (
                    triton.cdiv(TENSOR_SIZE_X, meta["BLOCK_SIZE_X"]),
                    triton.cdiv(TENSOR_SIZE_Y, meta["BLOCK_SIZE_Y"]),
                )

            descs = [
                TensorDescriptor.from_tensor(t, [BLOCK_SIZE_X, BLOCK_SIZE_Y])
                for t in (x_view, y_view, out_view)
            ]
            capture_triton(_add_kernel_with_interleaved_tma_args)[grid](
                descs[0],
                scale,
                descs[1],
                bias,
                descs[2],
                BLOCK_SIZE_X=BLOCK_SIZE_X,
                BLOCK_SIZE_Y=BLOCK_SIZE_Y,
            )
            return out

        def f(x, y, scale, bias):
            return tma_add_wide(x, y, scale, bias)

        input_shape = (128, 2, 128)
        x = torch.randn(input_shape, device=GPU_TYPE, dtype=torch.float16)
        y = torch.randn(input_shape, device=GPU_TYPE, dtype=torch.float16)
        scale = torch.tensor([2.0], device=GPU_TYPE, dtype=torch.float16)
        bias = torch.tensor([3.0], device=GPU_TYPE, dtype=torch.float16)
        x2 = torch.randn(input_shape, device=GPU_TYPE, dtype=torch.float16)
        y2 = torch.randn(input_shape, device=GPU_TYPE, dtype=torch.float16)
        scale2 = torch.tensor([-1.0], device=GPU_TYPE, dtype=torch.float16)
        bias2 = torch.tensor([0.5], device=GPU_TYPE, dtype=torch.float16)
        expected = x * scale + y + bias
        expected2 = x2 * scale2 + y2 + bias2

        self.assertEqual(f(x, y, scale, bias), expected)

        if backend == "aoti":
            try:
                from .test_aot_inductor_utils import AOTIRunnerUtil
            except ImportError:
                from test_aot_inductor_utils import AOTIRunnerUtil

            for autotune_at_compile_time in (True, False):
                with (
                    self.subTest(autotune_at_compile_time=autotune_at_compile_time),
                    inductor_config.patch(
                        "triton.autotune_at_compile_time", autotune_at_compile_time
                    ),
                ):
                    outputs = AOTIRunnerUtil.run_multiple(
                        f,
                        [
                            (x, y, scale, bias),
                            (x2, y2, scale2, bias2),
                        ],
                    )
                    self.assertEqual(outputs[0], expected)
                    self.assertEqual(outputs[1], expected2)
        else:
            configs = (
                ("default", {}),
                (
                    "cpp_wrapper_lazy",
                    {
                        "cpp_wrapper": True,
                        "triton.autotune_at_compile_time": False,
                    },
                ),
            )
            for name, config in configs:
                with self.subTest(config=name), inductor_config.patch(config):
                    compiled = torch.compile(f, fullgraph=True, backend=backend)
                    self.assertEqual(compiled(x, y, scale, bias), expected)
                    self.assertEqual(compiled(x2, y2, scale2, bias2), expected2)

    @requires_gpu
    def test_subclass(self):
        libname = "my_cool_namespace"
        opname = "my_triton_operator"

        @torch.library.triton_op(f"{libname}::{opname}", mutates_args={})
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            capture_triton(add_kernel)[grid](x, y, output, n_elements, 16)
            return output

        def f(x, y):
            return add(x, y)

        x0 = torch.randn(3, device=GPU_TYPE)
        y0 = torch.randn(3, device=GPU_TYPE)
        x1 = torch.randn(3, device=GPU_TYPE)
        y1 = torch.randn(3, device=GPU_TYPE)

        from torch.testing._internal.two_tensor import TwoTensor

        x = TwoTensor(x0, x1)
        y = TwoTensor(y0, y1)

        out = torch.compile(f, fullgraph=True)(x, y)
        expected = f(x, y)
        self.assertEqual(out.a, expected.a)
        self.assertEqual(out.b, expected.b)

    @requires_gpu
    @dynamo_config.patch("recompile_limit", 1)
    def test_triton_dynamic_grid_no_recompile(self):
        libname = "my_cool_namespace"
        opname = "my_triton_operator"

        @torch.library.triton_op(f"{libname}::{opname}", mutates_args={})
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()
            capture_triton(add_kernel)[(n_elements,)](x, y, output, n_elements, 16)
            return output

        @torch.compile(fullgraph=True, dynamic=True)
        def f(x):
            return add(x, x)

        f(torch.randn(8, device=GPU_TYPE))
        f(torch.randn(16, device=GPU_TYPE))

    @unittest.skipIf(not has_triton_package(), "requires triton")
    def test_capture_triton_meta(self):
        import triton
        import triton.language as tl

        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        @torch.library.triton_op("mylib::add", mutates_args=())
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            capture_triton(add_kernel)[grid](x, y, output, n_elements, 16)
            return output

        def f(x, y):
            return add(x, y)

        x = torch.randn(3, device="meta")
        y = torch.randn(3, device="meta")

        out = f(x, y)
        expected = torch.empty_like(x)
        self.assertEqual(out, expected)

    @requires_gpu
    def test_wrap_triton_disabled_in_triton_op(self):
        import triton  # @manual
        import triton.language as tl  # @manual

        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        add_kernel_decorated = torch.library.wrap_triton(add_kernel)

        status = []

        @torch.library.triton_op("mylib::add", mutates_args=())
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            import torch._higher_order_ops.triton_kernel_wrap

            status.append(torch._library.triton.is_wrap_triton_enabled())

            # capture_triton should return the kernel directly if disabled
            result = torch.library.wrap_triton(add_kernel)
            self.assertIs(result, add_kernel)

            # Smoke test: check that with capture_triton disabled this still does something
            output = torch.empty_like(x)
            output2 = torch.empty_like(x)

            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel_decorated[grid](x, y, output, n_elements, BLOCK_SIZE=16)

            add_kernel_decorated.run(
                x, y, output2, n_elements, BLOCK_SIZE=16, grid=grid, warmup=False
            )

            return output + output2

        x = torch.randn(3, device=GPU_TYPE)
        y = torch.randn(3, device=GPU_TYPE)
        z = add(x, y)
        self.assertEqual(status[-1], False)
        self.assertEqual(z, (x + y) * 2)

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_wrap_triton_triton_interpret_eager(self):
        script = """
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch.testing._internal.inductor_utils import GPU_TYPE


@triton.jit
def add_kernel(
    in_ptr0,
    in_ptr1,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr0 + offsets, mask=mask)
    y = tl.load(in_ptr1 + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)


@triton.autotune(configs=[triton.Config({"BLOCK_SIZE": 16})], key=[])
@triton.jit
def autotuned_add_kernel(
    in_ptr0,
    in_ptr1,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr0 + offsets, mask=mask)
    y = tl.load(in_ptr1 + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)


def add(x, y):
    output = torch.empty_like(x)
    n_elements = output.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    wrap_triton(add_kernel)[grid](x, y, output, n_elements, 16)
    return output


def autotuned_add(x, y):
    output = torch.empty_like(x)
    n_elements = output.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    wrap_triton(autotuned_add_kernel)[grid](x, y, output, n_elements)
    return output


x = torch.randn(1024, device=GPU_TYPE)
torch.testing.assert_close(add(x, x), x + x)
torch.testing.assert_close(autotuned_add(x, x), x + x)


class Wrapper:
    fn = add_kernel


try:
    wrap_triton(Wrapper())
except RuntimeError as exc:
    assert "wrap_triton only works" in str(exc)
else:
    raise AssertionError("wrap_triton accepted an arbitrary .fn wrapper")
"""

        subprocess.run([sys.executable, "-c", script], check=True)

    @requires_gpu
    @common_utils.parametrize(
        "variant", ["triton_kernel", "custom_op", "mutable_custom_op"]
    )
    def test_preserves_strides(self, variant):
        import triton
        import triton.language as tl

        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        x = torch.randn(4, 4, 2, 2, device=GPU_TYPE)
        other = torch.randn(4, 4, 2, 2, device=GPU_TYPE)

        def add_triton(y, z):
            grid = (z.numel(),)
            out = torch.empty_like(z, memory_format=torch.contiguous_format)
            add_kernel[grid](y, z, out, z.numel(), BLOCK_SIZE=16)
            return out

        class _CustomPass(PatternMatcherPass):
            def __init__(self) -> None:
                super().__init__()

            def __call__(self, g: torch.fx.Graph):
                self.apply(g)

        g = _CustomPass()
        called = False

        @register_graph_pattern(
            CallFunctionVarArgs(torch.ops.aten.permute),
            pass_dict=g,
        )
        def _(match, *args, **kwargs):
            flat_args, spec = pytree.tree_flatten((args, kwargs))

            def decomp(*flat_args):
                args, kwargs = pytree.tree_unflatten(flat_args, spec)
                return torch.ops.mylib.force_channels_last(
                    torch.ops.aten.permute(*args, **kwargs)
                )

            nonlocal called
            called = True
            match.replace_by_example(decomp, flat_args)

        from torch._inductor import config

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define(
                "force_channels_last(Tensor x) -> Tensor",
                tags=[torch._C.Tag.flexible_layout],
            )

            def impl2(x):
                return x.clone(memory_format=torch.channels_last)

            lib.impl("force_channels_last", impl2, "CompositeExplicitAutograd")

            lib.define(
                "add_op(Tensor x, Tensor y) -> Tensor",
            )

            def impl(x, y):
                return add_triton(x, y)

            def meta(x, y):
                return torch.empty_like(y, memory_format=torch.contiguous_format)

            lib.impl("add_op", impl, "CompositeExplicitAutograd")
            lib.impl("add_op", meta, "Meta")

            lib.define(
                "add_out_op(Tensor x, Tensor y, Tensor(a!) out) -> ()",
            )

            def impl_out(x, y, out):
                grid = (y.numel(),)
                add_kernel[grid](x, y, out, y.numel(), BLOCK_SIZE=16)

            lib.impl("add_out_op", impl_out, "CompositeExplicitAutograd")
            lib.impl("add_out_op", lambda x, y, out: None, "Meta")

            def f(x, other):
                y = x.transpose(2, 3).contiguous().transpose(2, 3)
                z = y.sin().transpose(2, 3)
                if variant == "triton_kernel":
                    return add_triton(y, z)
                elif variant == "custom_op":
                    return torch.ops.mylib.add_op.default(y, z)
                elif variant == "mutable_custom_op":
                    out = torch.empty_like(y, memory_format=torch.contiguous_format)
                    torch.ops.mylib.add_out_op(y, z, out)
                    return out
                else:
                    raise AssertionError("should not be hit")

            with config.patch(
                post_grad_custom_post_pass=g,
            ):
                f_compile = torch.compile(f, fullgraph=True)
                self.assertEqual(f(x, other), f_compile(x, other))
                self.assertTrue(called)

    @requires_gpu
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("autotune", [False, True])
    def test_capture_triton_special_kwargs(self, dynamic, autotune):
        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            output = x + y
            tl.store(out_ptr + offsets, output, mask=mask)

        if autotune:
            add_kernel = triton.autotune(
                configs=[
                    triton.Config({"BLOCK_SIZE": 128}),
                    triton.Config({"BLOCK_SIZE": 64}),
                ],
                key=["n_elements"],
            )(add_kernel)

        def f(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            if autotune:
                kwargs = {}
            else:
                kwargs = {"BLOCK_SIZE": 128}
            capture_triton(add_kernel)[grid](
                x,
                y,
                output,
                n_elements,
                num_warps=8,
                num_stages=3,
                **kwargs,
            )
            return output

        x = torch.randn(4, device=GPU_TYPE)
        tracing_mode = "symbolic" if dynamic else "fake"

        result = f(x, x)
        self.assertEqual(result, x + x)

        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(f, tracing_mode=tracing_mode)(x, x)
        self.assertEqual(gm(x, x), x + x)

    @requires_gpu
    @inductor_config.patch("cpp_wrapper", True)
    @inductor_config.patch("triton.autotune_at_compile_time", True)
    def test_autotune_unbacked(self):
        import triton
        import triton.language as tl

        def get_op_configs():
            return [
                triton.Config(
                    {
                        "BLOCK_M": 32,
                        "BLOCK_N": 64,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=5,
                    num_warps=2,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 128,
                        "BLOCK_N": 256,
                        "BLOCK_K": 64,
                        "GROUP_M": 8,
                    },
                    num_stages=3,
                    num_warps=8,
                ),
            ]

        @triton.autotune(
            configs=get_op_configs(),
            key=["N", "K"],
        )
        @triton.jit
        def op_zeros(
            x_ptr,
            w_ptr,
            z_ptr,
            M,
            N,
            K,
            stride_xm,
            stride_xk,
            stride_wk,
            stride_wn,
            stride_zm,
            stride_zn,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
            GROUP_M: tl.constexpr,
            ALLOW_TF32: tl.constexpr,
        ):
            pid = tl.program_id(axis=0)
            num_pid_m = tl.cdiv(M, BLOCK_M)
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (pid % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m

            offs_m = tl.arange(0, BLOCK_M)
            offs_n = tl.arange(0, BLOCK_N)
            mask_m = (pid_m * BLOCK_M + offs_m)[:, None] < M
            mask_n = (pid_n * BLOCK_N + offs_n)[None, :] < N

            z_mask = mask_m & mask_n
            z = 0.0
            z_ptr += pid_m.to(tl.int64) * BLOCK_M * stride_zm
            z_ptr += pid_n.to(tl.int64) * BLOCK_N * stride_zn
            z_ptrs = z_ptr + stride_zm * offs_m[:, None] + stride_zn * offs_n[None, :]
            tl.store(z_ptrs, z, mask=z_mask)

        @torch.compile()
        def foo(x, w):
            M, K = x.shape
            KB, N = w.shape
            assert K == KB, f"incompatible dimensions {K}, {KB}"  # noqa: S101

            z = torch.empty((M, N), device=x.device, dtype=x.dtype)

            def grid(META):
                return (
                    triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
                )

            op_zeros[grid](
                x,
                w,
                z,
                M,
                N,
                K,
                x.stride(0),
                x.stride(1),
                w.stride(0),
                w.stride(1),
                z.stride(0),
                z.stride(1),
                ALLOW_TF32=USE_TF32,
            )
            return z

        M, K, N = 128, 64, 32
        x = torch.randn(M, K, device=GPU_TYPE)
        w = torch.randn(K, N, device=GPU_TYPE)

        torch._dynamo.decorators.mark_unbacked(x, 0)

        with (
            log_settings("+output_code"),
            self.assertLogs(logger="torch._inductor", level=logging.DEBUG) as log,
        ):
            foo(x, w)

        output = "\n".join(record.getMessage() for record in log.records)
        # correct grid example values updated per block size
        FileCheck().check("Compile-time auto-tuning block:").check(
            "PrecomputedGrid"
        ).check("(31 + _launcher_s0) // 32").check("(127 + _launcher_s0) // 128").run(
            output
        )

    # Triton 3.2.0 adds the required flags to the Autotuner object for this test
    # PR: https://github.com/triton-lang/triton/pull/5092
    @requires_gpu
    def test_autotune_no_pre_or_post_hook_user_defined(self):
        from triton.runtime.autotuner import Autotuner

        def init_to_zero(name):
            return lambda nargs: nargs[name].zero_()

        @triton.autotune(
            configs=[
                triton.Config(
                    {"BLOCK_SIZE": 1024},
                    num_warps=4,
                    num_stages=2,
                    pre_hook=init_to_zero("output_ptr"),
                )
            ],
            pre_hook=init_to_zero("output_ptr"),
            post_hook=init_to_zero("output_ptr"),
            key=["n_elements"],
        )
        @triton.jit
        def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)

            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements

            x = tl.load(x_ptr + offsets, mask=mask)
            y = tl.load(y_ptr + offsets, mask=mask)
            output = x + y
            tl.atomic_add(output_ptr + offsets, output, mask=mask)

        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.ones(x.shape, device=x.device, dtype=x.dtype)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, y, output, n_elements)
            return output

        x = torch.ones((4096,), device=GPU_TYPE, dtype=torch.float16)
        y = torch.ones((4096,), device=GPU_TYPE, dtype=torch.float16)

        # should always pass
        if add(x, y).mean() != 2:
            raise AssertionError("Problem with add kernel")

        # assert that the user_defined_* flags are properly set on the kernel before compilation
        self.assertEqual(isinstance(add_kernel, Autotuner), True)
        if not hasattr(add_kernel, "user_defined_pre_hook") or not hasattr(
            add_kernel, "user_defined_post_hook"
        ):
            raise unittest.SkipTest(
                "test requires Triton version >= 3.2.0 for Autotuner.user_defined* hooks"
            )

        self.assertEqual(add_kernel.user_defined_pre_hook, True)
        self.assertEqual(add_kernel.user_defined_post_hook, True)

        # this should cause an exception, since pre_hook is not allowed
        msg = "pre_hook and post_hook are not supported in triton.Autotune or triton.Config"
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            add_compiled = torch.compile(add, mode="reduce-overhead", fullgraph=True)
            add_compiled(x, y).mean()

    @requires_gpu
    @common_utils.decorateIf(
        unittest.skip("compile-time autotuning only exists in inductor"),
        lambda params: params["autotune_at_compile_time"]
        and params["backend"] != "inductor",
    )
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("autotune_at_compile_time", [True, False])
    def test_triton_kernel_reset_to_zero(self, backend, autotune_at_compile_time):
        if autotune_at_compile_time and backend != "inductor":
            raise unittest.SkipTest("compile-time autotuning only exists in inductor")

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 64}, num_stages=3, num_warps=8),
                triton.Config({"BLOCK_SIZE": 32}, num_stages=3, num_warps=8),
                triton.Config({"BLOCK_SIZE": 16}, num_stages=3, num_warps=8),
            ],
            key=[],
            reset_to_zero=["increment_ptr"],
        )
        @triton.jit
        def increment_kernel(
            in_ptr0,
            increment_ptr,  # reset this to zero every time
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements

            in_ptr_vals = tl.load(in_ptr0 + offsets, mask=mask)
            increment_val = tl.load(increment_ptr + offsets, mask=mask)
            # increment_val should always be zero
            tl.store(in_ptr0 + offsets, in_ptr_vals + increment_val, mask=mask)

        @torch.compile(fullgraph=True, backend=backend)
        def f(x, increment):
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            increment_kernel[grid](x, increment, n_elements=n_elements)
            return x

        x = torch.rand(4, device=GPU_TYPE)
        y = torch.clone(x)
        increment = torch.rand(4, device=GPU_TYPE)

        # during autotuning, x should not change in value
        with inductor_config.patch(
            {"triton.autotune_at_compile_time": autotune_at_compile_time}
        ):
            # we will add rand a single time to x
            f(x, increment)

        self.assertEqual(y + increment, x)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_reset_to_zero_restore_value_with_prune_configs_by(
        self, backend
    ):
        def noop_prune(configs, named_args, **kwargs):
            return configs

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 64}, num_stages=3, num_warps=8),
                triton.Config({"BLOCK_SIZE": 32}, num_stages=3, num_warps=8),
                triton.Config({"BLOCK_SIZE": 16}, num_stages=3, num_warps=8),
            ],
            key=[],
            reset_to_zero=["acc_ptr"],
            restore_value=["counter_ptr"],
            prune_configs_by={"early_config_prune": noop_prune},
        )
        @triton.jit
        def accumulate_kernel(
            in_ptr0,
            acc_ptr,  # accumulated into, so reset to zero before every config
            counter_ptr,  # updated in place, so restored after every config
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            tl.atomic_add(acc_ptr + offsets, x, mask=mask)
            counter = tl.load(counter_ptr + offsets, mask=mask)
            tl.store(counter_ptr + offsets, counter + 1, mask=mask)

        @torch.compile(fullgraph=True, backend=backend)
        def f(x, counter):
            acc = torch.zeros_like(x)
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            accumulate_kernel[grid](x, acc, counter, n_elements=n_elements)
            return acc

        x = torch.rand(4, device=GPU_TYPE)
        counter = torch.zeros(4, device=GPU_TYPE)

        # The autotuner rebuilt after pruning must keep reset_to_zero and
        # restore_value, or every benchmarking run leaks into acc and counter.
        self.assertEqual(f(x, counter), x)
        self.assertEqual(counter, torch.ones_like(counter))

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_single_autotune(self, backend):
        @triton.autotune(
            configs=[
                triton.Config(
                    {"BLOCK_SIZE": 4096},
                )
            ],
            key=["n_elements"],
        )
        # Currently, this autotuning decorator will never run!
        # We only support having a single autotuning decorator on each Triton kernel
        @triton.autotune(
            configs=[
                triton.Config(
                    {"BLOCK_SIZE": 1024},
                )
            ],
            key=["n_elements"],
        )
        @triton.jit
        def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)

            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements

            x = tl.load(x_ptr + offsets, mask=mask)
            y = tl.load(y_ptr + offsets, mask=mask)
            output = x + y
            tl.store(output_ptr + offsets, output, mask=mask)

        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.ones(x.shape, device=x.device, dtype=x.dtype)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, y, output, n_elements)
            return output

        x = torch.ones((4096,), device=GPU_TYPE, dtype=torch.float16)
        y = torch.ones((4096,), device=GPU_TYPE, dtype=torch.float16)

        # this should cause an exception, since pre_hook is not allowed
        msg = "Passing multiple @triton.autotune decorators is not supported. Please use a single @triton.autotune decorator instead."
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            add_compiled = torch.compile(
                add, mode="reduce-overhead", fullgraph=True, backend=backend
            )
            add_compiled(x, y).mean()

    @requires_gpu
    @common_utils.parametrize("non_strict", [True, False])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("with_perf_model", [True, False])
    def test_triton_kernel_prune_configs_by(self, backend, with_perf_model, non_strict):
        # for non-strict mode
        libname = "my_cool_namespace"
        opname = "my_triton_operator"

        records = {}

        def early_config_prune(configs, named_args, **kwargs):
            # we need to save the records to the returned config
            records["run_early_config_prune"] = True
            if "N" in kwargs and kwargs["N"] == 1024:
                records["capture_kwargs"] = True
            # named args are: dst, src, add_float
            if "dst" in named_args and "src" in named_args and len(named_args) == 3:
                records["capture_named_args"] = True
            return [configs[0]]

        def perf_model(*args, **kwargs):
            records["run_perf_model"] = True
            return kwargs["BLOCK_SIZE"] * -1

        if with_perf_model:
            prune_configs_by = {"perf_model": perf_model, "top_k": 1}
        else:
            prune_configs_by = {"early_config_prune": early_config_prune}

        @triton.autotune(
            configs=[
                triton.Config(kwargs={"BLOCK_SIZE": 32}),
                triton.Config(kwargs={"BLOCK_SIZE": 128}),
            ],
            key=["N"],
            prune_configs_by=prune_configs_by,
        )
        @triton.jit
        def prune_by_kernel(
            dst,
            src,
            add_float,
            N,
            BLOCK_SIZE: tl.constexpr,
        ):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            x = tl.load(src + offsets, mask=offsets < N)
            # we only modify dst if our perf_model is applied (and a BLOCK_SIZE of 128 is selected)
            if BLOCK_SIZE == 128:
                x = x + add_float
            tl.store(dst + offsets, x, mask=offsets < N)

        def f(
            dst: torch.Tensor,
            src: torch.Tensor,
            add_float: float,
            N: int,
        ) -> None:
            grid = lambda META: (triton.cdiv(N, META["BLOCK_SIZE"]),)
            if non_strict:
                torch.library.wrap_triton(prune_by_kernel)[grid](
                    dst, src, add_float, N=N
                )
            else:
                prune_by_kernel[grid](dst, src, add_float, N=N)

        if non_strict:
            decorator = torch.library.triton_op(
                f"{libname}::{opname}", mutates_args={"dst"}
            )(f)
        else:
            # we can just pass the function 'f' for dynamo
            decorator = f

        compiled_f = torch.compile(decorator, backend=backend)
        N = 1024
        src = torch.randn(N, device=GPU_TYPE)
        dst = torch.empty(N, device=GPU_TYPE)
        compiled_f(dst, src, 1.5, N)

        if with_perf_model:
            # when applying the perf_model: kwargs["BLOCK_SIZE"] * -1, the largest config (BLOCK_SIZE==128) is selected
            self.assertEqual(len(records), 1)
            self.assertEqual(src + 1.5, dst)
        else:
            # without the perf_model, the BLOCK_SIZE==32, and as a result dst is not modified and remains equal to src
            self.assertEqual(src, dst)
            self.assertEqual(len(records), 3)
            self.assertTrue(records["run_early_config_prune"])
            self.assertTrue(records["capture_kwargs"])
            self.assertTrue(records["capture_named_args"])

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("with_perf_model", [True, False])
    def test_triton_kernel_prune_configs_by_recompile(self, backend, with_perf_model):
        """
        We want to recompile if anyone changes configs in the autotuner object
        In short if for example the following sequence of events happens:
        1. foo = torch.compile(bar)
        1. call foo
        2. autotuner.configs = [new configs list]
        3. call foo

        A recompile event should occur, which we check with Dynamo counters
        This tests that we are installing guards on input objects properly
        """

        # We don't modify records here because we are testing whether or not
        # recompiles occur/guards are installed
        # If we modified the non-local records dict here, this would trigger
        # recompile events.
        def early_config_prune(configs, named_args, **kwargs):
            return [configs[0]]

        def perf_model(*args, **kwargs):
            return kwargs["BLOCK_SIZE"] * -1

        if with_perf_model:
            prune_configs_by = {"perf_model": perf_model, "top_k": 1}
        else:
            prune_configs_by = {"early_config_prune": early_config_prune}

        @triton.autotune(
            configs=[
                triton.Config(kwargs={"BLOCK_SIZE": 32}),
                triton.Config(kwargs={"BLOCK_SIZE": 128}),
            ],
            key=["N"],
            prune_configs_by=prune_configs_by,
        )
        @triton.jit
        def prune_by_kernel(
            dst,
            src,
            add_float,
            N,
            BLOCK_SIZE: tl.constexpr,
        ):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            x = tl.load(src + offsets, mask=offsets < N)
            # Let's make sure we always select a block size of 128 based on our perf_model
            if BLOCK_SIZE == 128:
                x = x + add_float
            tl.store(dst + offsets, x, mask=offsets < N)

        torch._dynamo.reset()
        counter = torch._dynamo.testing.CompileCounterWithBackend(backend=backend)

        @torch.compile(fullgraph=True, backend=counter)
        def f(dst, src, add_float, N):
            grid = lambda META: (triton.cdiv(N, META["BLOCK_SIZE"]),)
            prune_by_kernel[grid](dst, src, add_float, N=N)

        N = 1024
        src = torch.randn(N, device=GPU_TYPE)
        dst = torch.empty(N, device=GPU_TYPE)

        # first compilation, this prunes the configs
        f(dst, src, 1.5, N)

        self.assertEqual(counter.op_count, 1)

        f(dst, src, 1.5, N)

        # this should not trigger a recompilation
        # this is because we modified the test to not touch the records dict
        # as we do in test_triton_kernel_prune_configs_by. If we kept it, it would trigger a recompile here.
        self.assertEqual(counter.op_count, 1)

        # Modify the autotuner object
        prune_by_kernel.configs = [triton.Config(kwargs={"BLOCK_SIZE": 64})]

        # Calling the kernel after modifying the autotuner should
        # trigger a recompile
        f(dst, src, 1.5, N)

        self.assertEqual(counter.op_count, 2)

        # there should be no recompile here
        f(dst, src, 1.5, N)

        self.assertEqual(counter.op_count, 2)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_prune_configs_by_called_twice(self, backend):
        def early_config_prune(configs, named_args, **kwargs):
            return [configs[0]]

        @triton.autotune(
            configs=[
                triton.Config(kwargs={"BLOCK_SIZE": 128}),
                triton.Config(kwargs={"BLOCK_SIZE": 256}),
            ],
            key=["N"],
            prune_configs_by={"early_config_prune": early_config_prune},
        )
        @triton.jit
        def add_kernel(
            x_ptr,
            y_ptr,
            out_ptr,
            N,
            BLOCK_SIZE: tl.constexpr,
        ):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < N
            x = tl.load(x_ptr + offsets, mask=mask)
            y = tl.load(y_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        def call_kernel(x, y):
            out = torch.empty_like(x)
            n_elements = x.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
            add_kernel[grid](x, y, out, N=n_elements)
            return out

        @torch.compile(fullgraph=True, backend=backend)
        def f(x, y):
            out = call_kernel(x, y)
            return call_kernel(out, y)

        x = torch.randn(1024, device=GPU_TYPE)
        y = torch.randn(1024, device=GPU_TYPE)

        self.assertEqual(f(x, y), x + y + y)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_heuristics_and_prune_configs_by(self, backend):
        def noop_prune(configs, named_args, **kwargs):
            return configs

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 128}),
                triton.Config({"BLOCK": 256}),
            ],
            key=["N"],
            prune_configs_by={"early_config_prune": noop_prune},
        )
        @triton.heuristics({"EVEN": lambda args: args["N"] % 128 == 0})
        @triton.jit
        def kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr, EVEN: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < N
            tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) * 2, mask=mask)

        def f(x):
            out = torch.empty_like(x)
            kernel[(triton.cdiv(x.numel(), 128),)](x, out, x.numel())
            return out

        compiled_f = torch.compile(f, backend=backend, fullgraph=True)
        x = torch.randn(1024, device=GPU_TYPE)
        self.assertEqual(compiled_f(x), x * 2)

    @requires_gpu
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    def test_triton_kernel_run_with_prune_configs_by(self, backend):
        def noop_prune(configs, named_args, **kwargs):
            return configs

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 64}),
                triton.Config({"BLOCK": 128}),
            ],
            key=["N"],
            prune_configs_by={"early_config_prune": noop_prune},
        )
        @triton.jit
        def kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < N
            tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1, mask=mask)

        def f(x):
            out = torch.empty_like(x)
            kernel.run(
                x,
                out,
                x.numel(),
                grid=(triton.cdiv(x.numel(), 64),),
                warmup=False,
            )
            return out

        compiled_f = torch.compile(f, backend=backend, fullgraph=True)
        x = torch.randn(1024, device=GPU_TYPE)
        self.assertEqual(compiled_f(x), x + 1)

    # see: https://github.com/triton-lang/triton/blob/67ea999935f4511a535a25bdecb27e79e3c3af41/python/test/unit/language/test_decorator.py#L31
    @requires_gpu
    @common_utils.parametrize("non_strict", [True, False])
    @common_utils.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @common_utils.parametrize("autotune_at_compile_time", [True, False])
    def test_triton_kernel_heuristic(
        self, backend, autotune_at_compile_time, non_strict
    ):
        # for non-strict mode
        libname = "my_cool_namespace"
        opname = "my_triton_operator"

        @triton.autotune(
            configs=[
                triton.Config(kwargs={"BLOCK_SIZE": 32}),
            ],
            key=["N"],
        )
        # we should be able to modify existing keys in kwargs
        @triton.heuristics({"BLOCK_SIZE": lambda nargs: nargs["BLOCK_SIZE"] * 2})
        # test kwargs
        @triton.heuristics({"EVEN_N": lambda nargs: nargs["N"] + 10})
        @triton.heuristics({"EVEN_N": lambda nargs: nargs["EVEN_N"] * 2})
        # test args
        # There are differences here from OSS Triton because we run these functions in Dynamo
        # We don't have access to the .data_ptr() of TensorVariables
        @triton.heuristics({"NDIM_src": lambda nargs: nargs["src"] is None})
        # test that heuristics are applied in the correct order
        @triton.heuristics({"EVEN_N": lambda nargs: nargs["EVEN_N"] - 10})
        @triton.jit
        def heuristics_kernel(
            dst,
            src,
            N,
            BLOCK_SIZE: tl.constexpr,
            EVEN_N: tl.constexpr,
            NDIM_src: tl.constexpr,
        ):
            tl.store(dst, EVEN_N + BLOCK_SIZE)
            tl.store(dst + 1, NDIM_src)

        grid = lambda META: (triton.cdiv(N, META["BLOCK_SIZE"]),)

        def f(
            dst: torch.Tensor,
            src: torch.Tensor,
            N: int,
        ) -> None:
            grid = lambda META: (triton.cdiv(N, META["BLOCK_SIZE"]),)
            if non_strict:
                torch.library.wrap_triton(heuristics_kernel)[grid](dst, src, N=N)
            else:
                heuristics_kernel[grid](dst, src, N=N)

        if non_strict:
            decorator = torch.library.triton_op(
                f"{libname}::{opname}", mutates_args={"dst"}
            )(f)
        else:
            # we can just pass the function 'f' for dynamo
            decorator = f

        compiled_f = torch.compile(decorator, backend=backend)

        N = 1023
        src = torch.empty(N, device=GPU_TYPE)
        dst = torch.zeros(N, device=GPU_TYPE)

        with inductor_config.patch(
            {"triton.autotune_at_compile_time": autotune_at_compile_time}
        ):
            compiled_f(dst, src, N=N)

        # now let's run without torch.compile to compare
        triton_src = torch.empty(N, device=GPU_TYPE)
        triton_dst = torch.zeros(N, device=GPU_TYPE)
        heuristics_kernel[grid](triton_dst, triton_src, N=N)

        # triton_dst[0].item() is 2120
        # (1023 + 10) * 2 - 10 + BLOCK_SIZE = 2056 + 64 = 2120
        # this is to test that we apply the heuristics in the correct order
        self.assertEqual(triton_dst[0].item(), 2120)
        self.assertEqual(triton_dst[1].item(), 0.0)

        # Results should match
        self.assertEqual(dst[0].item(), triton_dst[0].item())
        self.assertEqual(dst[1].item(), triton_dst[1].item())

        # @triton.heuristics cannot return non-constant values
        # check for the exception
        if not non_strict:

            @triton.autotune(
                configs=[
                    triton.Config(kwargs={"BLOCK_SIZE": 32}),
                ],
                key=["N"],
            )
            # torch.randint(...)[0] will produce a non-constant value
            @triton.heuristics({"EVEN_N": lambda nargs: torch.randint(1, (1, 1))[0]})
            @triton.jit
            def heuristics_kernel(
                dst,
                src,
                N,
                BLOCK_SIZE: tl.constexpr,
                EVEN_N: tl.constexpr,
            ):
                tl.store(dst, N)

            grid = lambda META: (triton.cdiv(N, META["BLOCK_SIZE"]),)

            def f(
                dst: torch.Tensor,
                src: torch.Tensor,
                N: int,
            ) -> None:
                grid = lambda META: (triton.cdiv(N, META["BLOCK_SIZE"]),)
                heuristics_kernel[grid](dst, src, N=N)

            compiled_f = torch.compile(f, backend=backend, fullgraph=True)
            N = 1023
            src = torch.empty(N, device=GPU_TYPE)
            dst = torch.zeros(N, device=GPU_TYPE)
            msg = "@triton.heuristics must return constant values because configs can only contain constant values."
            with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
                compiled_f(dst, src, N=N)


class TestUserKernelEpilogueFusion(torch._inductor.test_case.TestCase):
    def check_code(self, code_str, num_kernels, num_allocs, num_deallocs):
        from torch._inductor import config

        kernel_launch = "call_" if config.cpp_wrapper else ".run("
        FileCheck().check(get_func_call()).check_count(
            kernel_launch,
            num_kernels,
            exactly=True,
        ).run(code_str)

        if num_allocs is not None:
            FileCheck().check(get_func_call()).check_count(
                "empty_strided", num_allocs, exactly=True
            ).run(code_str)

        # skip the deallocation check when using cpp_wrapper; most deallocations happen
        # outside of our control via RAIIAtenTensorHandle
        if num_deallocs is not None and not config.cpp_wrapper:
            FileCheck().check(get_func_call()).check_count(
                "del", num_deallocs, exactly=True
            ).run(code_str)

    @requires_gpu_and_triton
    def test_fusion_relu_epilogue(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

    @requires_gpu_and_triton
    def test_fusion_sigmoid_epilogue(self):
        @triton.jit
        def add_kernel(in_ptr0, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + x
            )

        def fn(a):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, out, a.numel(), BLOCK_SIZE=1024)
            return out.sigmoid()

        a = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a)
        self.assertEqual(out, fn(a), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=1)

    @requires_gpu_and_triton
    def test_fusion_with_unused_buffer(self):
        @triton.jit
        def kernel_unused_tensor(
            X,
            Y,
            unused,
            n: tl.constexpr,
            BLOCK_SIZE: tl.constexpr,
        ):
            idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = idx < n
            x = tl.load(X + idx, mask=mask)
            fusible_store(
                Y, [n], [1], [BLOCK_SIZE], [tl.program_id(0) * BLOCK_SIZE], x * 2
            )

        def fn(a):
            out = torch.empty_like(a)
            unused = torch.empty(a.numel(), device=GPU_TYPE)
            kernel_unused_tensor[(1,)](a, out, unused, a.numel(), BLOCK_SIZE=16)
            return out.relu()

        a = torch.randn(10, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(fn), a)
        self.assertEqual(out, fn(a))
        self.check_code(code[0], num_kernels=1, num_allocs=2, num_deallocs=2)

    @requires_gpu_and_triton
    def test_fusion_with_ordering_constraints(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def add(a, b):
            out = torch.empty_like(a)
            add_kernel[(a.numel(),)](a, b, out, a.numel(), BLOCK_SIZE=1)
            return out

        def fn(a, b):
            c = add(a, b)
            c = add(c, b)
            return c.relu()

        a = torch.randn(10, device=GPU_TYPE)
        b = torch.randn(10, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b))
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_fusion_cache(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def add(a, b):
            out = torch.empty_like(a)
            add_kernel[(a.numel(),)](a, b, out, a.numel(), BLOCK_SIZE=1)
            return out

        def fn(a, b):
            c = add(a, b).sigmoid()
            c = add(c, b).relu()
            return c

        a = torch.randn(10, device=GPU_TYPE)
        b = torch.randn(10, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b))
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_fusion_custom_kernel_with_linebreaks(self):
        # we do AST manipulation / string manipulation of the kernel source code
        # so we wanna make sure to correctly handle edge cases with tricky line breaks
        # which `ast.parse`-`ast.unparse` roundtrip does not recover
        @triton.jit
        def add_kernel(in_ptr0, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            # forcing newlines before `fusible_store`

            fusible_store(
                out_ptr,
                (n_elements,),
                (1,),
                (BLOCK_SIZE,),
                (pid * BLOCK_SIZE,),
                # forcing the `value` arg to be written in multiple lines
                (
                    # forcing the `value` arg to be written in multiple lines
                    x + x
                ),
            )

        def fn(a):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, out, a.numel(), BLOCK_SIZE=1024)
            return out.sigmoid()

        a = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a)
        self.assertEqual(out, fn(a), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=1)

    @requires_gpu_and_triton
    def test_no_fusion_for_read_write_tensors(self):
        # cannot epilogue-fuse this one because the kernel reads from `out_ptr` before writing to it
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            original_out = tl.load(out_ptr + offs, mask=mask)
            fusible_store(
                out_ptr,
                [n_elements],
                [1],
                [BLOCK_SIZE],
                [pid * BLOCK_SIZE],
                x + y + original_out,
            )

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        _, code = run_and_get_code(torch.compile(fn), a, b)
        # no fusion, so 2 kernels: add_kernel, relu
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_no_fusion_for_multiple_stores(self):
        # cannot epilogue-fuse this one because the kernel stores twice (once directly and once indirectly via another triton func)
        """
        We defined these globally after this class, because triton doesn't like local jit functions that reference each other..

        @triton.jit
        def custom_store(ptr, val, mask):
            tl.store(ptr, val, mask)

        @triton.jit
        def add_kernel_with_custom_store(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y)
            custom_store(out_ptr + offs, x + y, mask=mask)
        """

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel_with_custom_store[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        _, code = run_and_get_code(torch.compile(fn), a, b)
        # no fusion, so 2 kernels: add_kernel, relu
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_no_fusion_for_non_empty_outputs(self):
        # cannot epilogue-fuse this one because the kernel writes to buffer initialized with non-UB values
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out = torch.ones_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b), atol=0.05, rtol=0.05)
        # no fusion, so 3 kernels: ones, add_kernel, relu
        self.check_code(code[0], num_kernels=3, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_no_fusion_for_concat_outputs(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out_first_half = torch.empty(
                int(len(a) / 2), dtype=a.dtype, device=GPU_TYPE
            )
            out_second_half = torch.empty(
                int(len(a) / 2), dtype=a.dtype, device=GPU_TYPE
            )
            out = torch.concat((out_first_half, out_second_half))
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b), atol=0.05, rtol=0.05)
        # no fusion, so 3 kernels: concat, add_kernel, relu
        self.check_code(code[0], num_kernels=3, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_fusion_multiple_epilogue_outputs(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu(), out.sigmoid()

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=2, num_deallocs=2)

    @requires_gpu_and_triton
    def test_no_fusion_for_atomic_store(self):
        # on ROCm we skip this because `tl.atomic_xchg` fails to compile in ROCm
        if torch.version.hip:
            return

        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            tl.atomic_xchg(out_ptr + offs, x + y, mask=mask)

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_fusion_indexing_var_usage(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu() + torch.arange(out.shape[0], device=GPU_TYPE)

        a = torch.tensor([-0.3] * 8, dtype=torch.float32, device=GPU_TYPE)
        b = torch.tensor(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            dtype=torch.float32,
            device=GPU_TYPE,
        )

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=None, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_non_unary_epilogue(self):
        @triton.jit
        def add_kernel(a_ptr, b_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < numel
            a = tl.load(a_ptr + offs, mask=mask)
            b = tl.load(b_ptr + offs, mask=mask)
            out = a + b
            fusible_store(out_ptr, [numel], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], out)

        def fn(a, b, c):
            out = torch.empty_like(a)
            GRID = (a.numel(),)
            add_kernel[GRID](a, b, out, a.numel(), 1)
            return out + c

        a = torch.randn(10, dtype=torch.float32, device=GPU_TYPE)
        b = torch.randn(10, dtype=torch.float32, device=GPU_TYPE)
        c = torch.randn(10, dtype=torch.float32, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(fn), a, b, c)
        self.assertEqual(out, fn(a, b, c))
        self.check_code(code[0], num_kernels=1, num_allocs=None, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_3d_tile(self):
        @triton.jit
        def double_kernel(
            x_ptr,
            out_ptr,
            B,
            M,
            N,
            BB: tl.constexpr,
            BM: tl.constexpr,
            BN: tl.constexpr,
        ):
            ob = tl.program_id(0) * BB
            om = tl.program_id(1) * BM
            on = tl.program_id(2) * BN
            b = ob + tl.arange(0, BB)[:, None, None]
            m = om + tl.arange(0, BM)[None, :, None]
            n = on + tl.arange(0, BN)[None, None, :]
            mask = (b < B) & (m < M) & (n < N)
            x = tl.load(x_ptr + b * M * N + m * N + n, mask=mask)
            fusible_store(
                out_ptr, [B, M, N], [M * N, N, 1], [BB, BM, BN], [ob, om, on], x * 2
            )

        def fn(x):
            out = torch.empty_like(x)
            B, M, N = x.shape
            grid = (triton.cdiv(B, 2), triton.cdiv(M, 16), triton.cdiv(N, 32))
            double_kernel[grid](x, out, B, M, N, BB=2, BM=16, BN=32)
            return out.relu()

        x = torch.randn(4, 32, 64, dtype=torch.float32, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(out, fn(x))
        self.check_code(code[0], num_kernels=1, num_allocs=None, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_cast_epilogue(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.to(torch.float16)

        a = torch.randn(8, 16, dtype=torch.float32, device=GPU_TYPE)
        b = torch.randn(8, 16, dtype=torch.float32, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b))
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

    @requires_gpu_and_triton
    def test_no_fusion_for_out_of_place_epilogue(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.T.contiguous().relu()

        a = torch.randn(32, 32, device=GPU_TYPE)
        b = torch.randn(32, 32, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b))
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    def test_no_fusion_for_tl_store(self):
        # only kernels that store through fusible_store opt in to fusion
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            tl.store(out_ptr + offs, x + y, mask=mask)

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.randn(8, device=GPU_TYPE)
        b = torch.randn(8, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b))
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    @inductor_config.patch(user_defined_triton_kernel_fusible_store=False)
    def test_no_fusion_when_disabled(self):
        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            fusible_store(
                out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
            )

        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        a = torch.randn(8, device=GPU_TYPE)
        b = torch.randn(8, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(fn), a, b)
        self.assertEqual(out, fn(a, b))
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @requires_gpu_and_triton
    @parametrize("block_shape", [(256,), (16, 128)])
    def test_fusion_row_reduction_epilogue(self, block_shape):
        def fn(x):
            out = double(x, block_shape)
            return out / out.sum(-1, keepdim=True)

        x = torch.rand(64, 64, device=GPU_TYPE) + 1
        out, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(out, fn(x))
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_reduction_epilogue_single_row(self):
        # With one row, the tile's row dim is simplified out of the index of the
        # reduction's output, which is still stored from a tile of BLOCK_M rows.
        def fn(x):
            out = double(x, (16, 64))
            return out.view(1, 4, 32).pow(2).sum(-1)

        x = torch.randn(1, 128, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(out, fn(x))
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_gemm_qk_norm_epilogue(self):
        # RMSNorm over each head of the GEMM output. Each block row holds two heads, so
        # the tile is reshaped into reduction ranges of one head.
        T, H, D = 64, 4, 32

        def fn(a, b, w):
            c = torch.empty(T, H * D, device=a.device)
            matmul_kernel[(T // 16, H * D // 64)](
                a, b, c, T, H * D, a.shape[1], BLOCK_M=16, BLOCK_N=64, BLOCK_K=32
            )
            heads = c.view(T, H, D)
            rms = torch.rsqrt(heads.pow(2).mean(-1, keepdim=True) + 1e-6)
            return (heads * rms * w).view(T, H * D)

        a = torch.randn(T, 64, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(64, H * D, dtype=torch.float16, device=GPU_TYPE)
        w = torch.rand(D, device=GPU_TYPE) + 0.5
        out, code = run_and_get_code(torch.compile(fn), a, b, w)
        self.assertEqual(out, fn(a, b, w), atol=1e-4, rtol=1e-4)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_rms_norm_dynamic_quant_epilogue(self):
        # Per-row int8 quantisation of the RMSNorm output, returning a second output.
        M, N = 32, 96

        def fn(x, w):
            y = torch.empty_like(x)
            rms_norm_kernel[(M,)](x, w, y, M, N, BLOCK_N=128)
            scale = y.abs().amax(-1, keepdim=True) / 127
            q = (y / scale).round().clamp(-128, 127).to(torch.int8)
            return q, scale

        x = torch.randn(M, N, device=GPU_TYPE)
        w = torch.rand(N, device=GPU_TYPE) + 0.5
        (q, scale), code = run_and_get_code(torch.compile(fn), x, w)
        q_ref, scale_ref = fn(x, w)
        self.assertEqual(scale, scale_ref)
        self.assertEqual(q, q_ref, atol=1, rtol=0)
        self.check_code(code[0], num_kernels=1, num_allocs=2, num_deallocs=None)

    @requires_gpu_and_triton
    @parametrize("block_shape", [(256,), (16, 128)])
    def test_no_fusion_for_column_reduction_epilogue(self, block_shape):
        # Loads of the kernel output are replaced by the stored tile, which a column
        # reduction does not read in memory order.
        def fn(x):
            out = double(x, block_shape)
            return out / out.sum(0, keepdim=True)

        x = torch.rand(64, 64, device=GPU_TYPE) + 1
        out, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(out, fn(x))
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @requires_gpu_and_triton
    @parametrize("block_shape", [(32,), (16, 32)])
    def test_no_fusion_for_reduction_split_across_blocks(self, block_shape):
        def fn(x):
            out = double(x, block_shape)
            return out / out.sum(-1, keepdim=True)

        x = torch.rand(64, 64, device=GPU_TYPE) + 1
        out, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(out, fn(x))
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @requires_gpu_and_triton
    @parametrize("block_shape", [(256,), (16, 64)])
    def test_no_fusion_for_reduction_across_rows(self, block_shape):
        # Groups of 64 elements over rows of 96, so some groups span two rows.
        def fn(x):
            groups = double(x, block_shape).view(-1, 64)
            return (groups / groups.sum(-1, keepdim=True)).view(64, 96)

        x = torch.rand(64, 96, device=GPU_TYPE) + 1
        out, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(out, fn(x))
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @requires_gpu_and_triton
    @parametrize("block_shape", [(256,), (16, 32)])
    def test_no_fusion_for_dynamic_shapes(self, block_shape):
        def fn(x, b):
            return torch.sigmoid(double(x, block_shape) + b)

        x = torch.randn(37, 50, device=GPU_TYPE)
        b = torch.randn(50, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(fn, dynamic=True), x, b)
        self.assertEqual(out, fn(x, b))
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @requires_gpu_and_triton
    @parametrize("block_shape", [(256,), (16, 32)])
    def test_fusion_multiple_consumers(self, block_shape):
        # The kernel output is also returned, so its store is kept and the epilogue's
        # result is stored as an additional output.
        def fn(x, b):
            out = double(x, block_shape)
            return out, torch.sigmoid(out + b)

        x = torch.randn(64, 64, device=GPU_TYPE)
        b = torch.randn(64, device=GPU_TYPE)
        (out, y), code = run_and_get_code(torch.compile(fn), x, b)
        out_ref, y_ref = fn(x, b)
        self.assertEqual(out, out_ref)
        self.assertEqual(y, y_ref)
        self.check_code(code[0], num_kernels=1, num_allocs=2, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_saved_for_backward(self):
        # The GEMM output is saved for the backward of the epilogue, so its store is kept.
        def fn(a, b, bias):
            c = torch.empty(64, 128, device=a.device)
            matmul_kernel[(64 // 16, 128 // 64)](
                a, b, c, 64, 128, 64, BLOCK_M=16, BLOCK_N=64, BLOCK_K=32
            )
            return torch.nn.functional.gelu(c + bias)

        a = torch.randn(64, 64, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(64, 128, dtype=torch.float16, device=GPU_TYPE)
        bias = torch.randn(128, device=GPU_TYPE, requires_grad=True)
        out, code = run_and_get_code(torch.compile(fn), a, b, bias)
        out_ref = fn(a, b, bias)
        self.assertEqual(out, out_ref, atol=1e-4, rtol=1e-4)
        self.assertEqual(
            torch.autograd.grad(out.sum(), bias),
            torch.autograd.grad(out_ref.sum(), bias),
            atol=1e-4,
            rtol=1e-4,
        )
        self.check_code(code[0], num_kernels=1, num_allocs=2, num_deallocs=None)

    @requires_gpu_and_triton
    def test_fusion_triton_op(self):
        @torch.library.triton_op("test_fusion::double", mutates_args=())
        def double_op(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            M, N = x.shape
            torch.library.wrap_triton(double_kernel_2d)[(M // 16, N // 32)](
                x, out, M, N, BLOCK_M=16, BLOCK_N=32
            )
            return out

        def fn(x, b):
            return torch.sigmoid(double_op(x) + b)

        x = torch.randn(64, 64, device=GPU_TYPE)
        b = torch.randn(64, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(fn), x, b)
        self.assertEqual(out, fn(x, b))
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=None)


if HAS_GPU_AND_TRITON:

    @triton.jit
    def custom_store(ptr, val, mask):
        tl.store(ptr, val, mask)

    @triton.jit
    def add_kernel_with_custom_store(
        in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(in_ptr0 + offs, mask=mask)
        y = tl.load(in_ptr1 + offs, mask=mask)
        fusible_store(
            out_ptr, [n_elements], [1], [BLOCK_SIZE], [pid * BLOCK_SIZE], x + y
        )
        custom_store(out_ptr + offs, x + y, mask=mask)

    @triton.jit
    def double_kernel_1d(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        offset = tl.program_id(0) * BLOCK_SIZE
        offs = offset + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offs, mask=offs < n_elements)
        fusible_store(out_ptr, [n_elements], [1], [BLOCK_SIZE], [offset], x * 2)

    @triton.jit
    def double_kernel_2d(
        x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        om = tl.program_id(0) * BLOCK_M
        on = tl.program_id(1) * BLOCK_N
        m = om + tl.arange(0, BLOCK_M)[:, None]
        n = on + tl.arange(0, BLOCK_N)[None, :]
        x = tl.load(x_ptr + m * N + n, mask=(m < M) & (n < N))
        fusible_store(out_ptr, [M, N], [N, 1], [BLOCK_M, BLOCK_N], [om, on], x * 2)

    def double(x, block_shape):
        out = torch.empty_like(x)
        if len(block_shape) == 1:
            (block,) = block_shape
            grid = (triton.cdiv(x.numel(), block),)
            double_kernel_1d[grid](x, out, x.numel(), BLOCK_SIZE=block)
        else:
            M, N = x.shape
            block_m, block_n = block_shape
            grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
            double_kernel_2d[grid](x, out, M, N, BLOCK_M=block_m, BLOCK_N=block_n)
        return out

    @triton.jit
    def matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        om = tl.program_id(0) * BLOCK_M
        on = tl.program_id(1) * BLOCK_N
        m = om + tl.arange(0, BLOCK_M)
        n = on + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(
                a_ptr + m[:, None] * K + k[None, :],
                mask=(m[:, None] < M) & (k[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                b_ptr + k[:, None] * N + n[None, :],
                mask=(k[:, None] < K) & (n[None, :] < N),
                other=0.0,
            )
            acc += tl.dot(a, b)
        fusible_store(c_ptr, [M, N], [N, 1], [BLOCK_M, BLOCK_N], [om, on], acc)

    @triton.jit
    def rms_norm_kernel(x_ptr, w_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        n = tl.arange(0, BLOCK_N)
        mask = n < N
        x = tl.load(x_ptr + row * N + n, mask=mask, other=0.0)
        w = tl.load(w_ptr + n, mask=mask, other=0.0)
        y = x * tl.math.rsqrt(tl.sum(x * x, axis=0) / N + 1e-6) * w
        fusible_store(out_ptr, [M, N], [N, 1], [1, BLOCK_N], [row, 0], y[None, :])


common_utils.instantiate_parametrized_tests(KernelTests)
common_utils.instantiate_parametrized_tests(CustomOpTests)
common_utils.instantiate_parametrized_tests(TestUserKernelEpilogueFusion)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
