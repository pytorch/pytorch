# Owner(s): ["module: custom-operators"]
# ruff: noqa: F841

import collections
import contextlib
import gc
import inspect
import io
import itertools
import os
import re
import subprocess
import sys
import tempfile
import threading
import typing
import unittest
import warnings
import weakref
from functools import partial, wraps
from pathlib import Path
from types import SimpleNamespace
from typing import *  # noqa: F403
from unittest.mock import patch

import numpy as np
import yaml

import torch._custom_ops as custom_ops
import torch.distributed
import torch.testing._internal.optests as optests
import torch.utils._pytree as pytree
import torch.utils.cpp_extension
from torch import Tensor
from torch._custom_op.impl import CustomOp, infer_schema
from torch._library.custom_ops import OPDEF_TO_LIB, OPDEFS
from torch._library.fake_profile import (
    generate_yaml_from_profiles,
    load_op_profiles,
    MissingOpProfile,
    OpProfile,
    read_profiles_from_yaml,
    save_op_profiles,
    TensorMetadata,
)
from torch._library.infer_schema import tuple_to_list
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._utils_internal import get_file_path_2  # @manual
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal import custom_op_db
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    OpDTypes,
    ops,
    PYTORCH_CUDA_MEMCHECK,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    IS_MACOS,
    IS_WINDOWS,
    parametrize,
    run_tests,
    scoped_load_inline,
    skipIfCrossRef,
    skipIfTorchDynamo,
    skipIfXpu,
    subtest,
    TemporaryFileName,
    TEST_ACCELERATOR,
    TEST_WITH_ASAN,
    TEST_WITH_SLOW,
    TEST_WITH_TORCHDYNAMO,
    TEST_XPU,
    TestCase,
)
from torch.testing._internal.custom_op_db import numpy_nonzero
from torch.testing._internal.optests.aot_autograd import _clone_input_for_aot_autograd
from torch.testing._internal.two_tensor import TwoTensor


# Shadowed by `torch.testing._internal.common_utils.custom_op`
from torch._custom_op.impl import custom_op  # usort: skip

# Needed by TestTypeConversion.test_string_type:
MyList = list
MyTensor = torch.Tensor

device_type = (
    acc.type
    if (acc := torch.accelerator.current_accelerator(check_available=True))
    else "cpu"
)


class AOTAutogradCopyNoIsPinnedWrapperSubclass(torch.Tensor):
    @staticmethod
    def __new__(cls, elem):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            elem.size(),
            strides=elem.stride(),
            storage_offset=elem.storage_offset(),
            dtype=elem.dtype,
            layout=elem.layout,
            requires_grad=elem.requires_grad,
            device=elem.device,
        )

    def __init__(self, elem):
        self.elem = elem

    def __tensor_flatten__(self):
        return ["elem"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        if metadata is not None:
            raise AssertionError("Expected metadata to be None")
        return AOTAutogradCopyNoIsPinnedWrapperSubclass(
            inner_tensors["elem"].as_strided(outer_size, outer_stride)
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.is_pinned.default:
            raise AssertionError(
                "AOT input copying should not check pinning on wrapper subclasses"
            )
        if kwargs is None:
            kwargs = {}
        args = pytree.tree_map_only(
            AOTAutogradCopyNoIsPinnedWrapperSubclass, lambda x: x.elem, args
        )
        kwargs = pytree.tree_map_only(
            AOTAutogradCopyNoIsPinnedWrapperSubclass, lambda x: x.elem, kwargs
        )
        out = func(*args, **kwargs)
        return pytree.tree_map_only(
            torch.Tensor, AOTAutogradCopyNoIsPinnedWrapperSubclass, out
        )


class CustomOpTestCaseBase(TestCase):
    test_ns = "_test_custom_op"

    def setUp(self):
        super().setUp()
        self.libraries = []

    def tearDown(self):
        super().tearDown()
        import torch._custom_op

        keys = list(torch._custom_op.impl.global_registry.keys())
        for key in keys:
            if not key.startswith(f"{self.test_ns}::"):
                continue
            torch._custom_op.impl.global_registry[key]._destroy()
        if hasattr(torch.ops, self.test_ns):
            delattr(torch.ops, self.test_ns)
        for lib in self.libraries:
            lib._destroy()
        del self.libraries

    def ns(self):
        return getattr(torch.ops, self.test_ns)

    def lib(self):
        result = torch.library.Library(self.test_ns, "FRAGMENT")  # noqa: SCOPED_LIBRARY
        self.libraries.append(result)
        return result

    def get_op(self, qualname):
        return torch._custom_op.impl.get_op(qualname)


class TestCustomOpTesting(CustomOpTestCaseBase):
    @parametrize("check_gradients", (False, "auto"))
    @parametrize("dynamic", (True, False))
    def test_aot_autograd_check_degenerate_cases(
        self, device, dynamic, check_gradients
    ):
        def simple(x):
            return x.clone()

        # Should not raise
        x = torch.randn(3, device=device)
        optests.aot_autograd_check(
            simple, (x,), {}, dynamic=dynamic, check_gradients=check_gradients
        )

        def outputs_dont_require_grad(x):
            return x.detach()

        # Should not raise
        y = torch.randn(3, device=device, requires_grad=True)
        optests.aot_autograd_check(
            simple, (y,), {}, dynamic=dynamic, check_gradients=check_gradients
        )

        def no_outputs(x):
            return x.detach()

        # Should not raise
        x = torch.randn(3, device=device, requires_grad=True)
        y = torch.randn(3, device=device, requires_grad=False)
        optests.aot_autograd_check(
            no_outputs, (x,), {}, dynamic=dynamic, check_gradients=check_gradients
        )
        optests.aot_autograd_check(
            no_outputs, (y,), {}, dynamic=dynamic, check_gradients=check_gradients
        )

    def test_incorrect_schema_mutation(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                guard = torch._C._AutoDispatchBelowAutograd()
                try:
                    return op(x)
                finally:
                    del guard

            @staticmethod
            def backward(ctx, gx):
                return gx

        def foo_impl(x):
            x.sin_()
            return x.clone()

        lib.impl("foo", Foo.apply, "Autograd")
        lib.impl("foo", foo_impl, "CPU")
        lib.impl("foo", foo_impl, "CUDA")
        lib.impl("foo", foo_impl, "XPU")

        x = torch.tensor(3.14159 / 3, requires_grad=True, device=device)
        with self.assertRaisesRegex(
            optests.OpCheckError, "Argument x is not defined as mutable but was mutated"
        ):
            torch.library.opcheck(op, (x,), {})

    def test_incorrect_schema_view(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                # Emulate AutoDispatchBelowADInplaceOrView, which is not bound into python
                with torch._C._AutoDispatchBelowAutograd():
                    with torch._C._ExcludeDispatchKeyGuard(
                        torch._C.DispatchKeySet(torch._C.DispatchKey.ADInplaceOrView)
                    ):
                        return op(x)

            @staticmethod
            def backward(ctx, gx):
                return gx

        def foo_impl(x):
            return x.view_as(x)

        def foo_meta(x):
            return x.view_as(x)

        lib.impl("foo", Foo.apply, "Autograd")
        lib.impl("foo", foo_impl, "CPU")
        lib.impl("foo", foo_meta, "Meta")

        x = torch.tensor(3.14159 / 3, requires_grad=True)
        with self.assertRaisesRegex(
            optests.OpCheckError,
            "Argument x is not defined to alias output but was aliasing",
        ):
            torch.library.opcheck(op, (x,), {})

    # https://github.com/pytorch/pytorch/issues/149468
    def test_opcheck_cpu_stride_mismatch(self, device):
        @torch.library.custom_op("test::stride_mismatch", mutates_args=())
        def stride_mismatch(x: torch.Tensor) -> torch.Tensor:
            return x.clone().permute(2, 0, 1)

        @stride_mismatch.register_fake
        def _(x):
            c, h, w = x.shape[2], x.shape[0], x.shape[1]
            return x.new_empty(c, h, w)

        x = torch.randn(4, 4, 3, device=device)
        with self.assertRaisesRegex(optests.OpCheckError, "Stride mismatch"):
            torch.library.opcheck(stride_mismatch, (x,))

    # https://github.com/pytorch/pytorch/issues/142410
    def test_opcheck_unbacked_stride(self, device):
        @torch.library.custom_op("test::f", mutates_args=[])
        def f(x: torch.Tensor) -> torch.Tensor:
            return x.new_zeros((x.size(0), 18))

        @f.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            ctx = torch.library.get_ctx()
            s = ctx.new_dynamic_size()
            return torch.empty(x.shape[0], s, device=x.device, dtype=x.dtype)

        example = torch.zeros([10, 20], device=device)
        torch.library.opcheck(f, args=[example])

    # https://github.com/pytorch/pytorch/issues/150472
    def test_single_element_tuple_output(self, device):
        # Helper function to register id_tuple custom and the fake tensor implementation
        # so that Dynamo has the fake tensor implementation
        def get_id_tuple():
            @torch.library.custom_op("test::id_tuple", mutates_args=[])
            def id_tuple(x: torch.Tensor) -> Tuple[torch.Tensor]:
                return (x.clone(),)

            @id_tuple.register_fake
            def _(
                x: torch.Tensor,
            ) -> Tuple[torch.Tensor]:
                return (x.clone(),)

            return id_tuple

        id_tuple = get_id_tuple()
        x = torch.randn(3, device=device)
        ret = id_tuple(x)
        # Check if ret is a tuple and has exactly one and the same element
        self.assertIsInstance(ret, tuple)
        self.assertEqual(len(ret), 1)
        self.assertEqual(x, ret[0])

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/179898"
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or TEST_WITH_TORCHDYNAMO or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/118253",
    )
    def test_missing_abstract_impl(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                with torch._C._AutoDispatchBelowAutograd():
                    return op(x)

            @staticmethod
            def backward(ctx, gx):
                return 2 * gx

        def foo_impl(x):
            return torch.tensor(x.cpu().numpy() ** 2, device=x.device)

        lib.impl("foo", Foo.apply, "Autograd")
        lib.impl("foo", foo_impl, "CPU")
        lib.impl("foo", foo_impl, "CUDA")
        lib.impl("foo", foo_impl, "XPU")

        x = torch.tensor([0, 1.0], requires_grad=True)
        with self.assertRaisesRegex(
            optests.OpCheckError,
            "_test_custom_op.foo.default",
        ):
            torch.library.opcheck(op, (x,), {})

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_incorrect_abstract_impl(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                # Emulate AutoDispatchBelowADInplaceOrView, which is not bound into python
                with (
                    torch._C._AutoDispatchBelowAutograd(),
                    torch._C._ExcludeDispatchKeyGuard(
                        torch._C.DispatchKeySet(torch._C.DispatchKey.ADInplaceOrView)
                    ),
                ):
                    return op(x)

            @staticmethod
            def backward(ctx, gx):
                return gx

        def foo_impl(x):
            return x**2

        def foo_meta(x):
            return x.unsqueeze(1) ** 2

        lib.impl("foo", Foo.apply, "Autograd")
        lib.impl("foo", foo_impl, "CPU")
        lib.impl("foo", foo_impl, "CUDA")
        lib.impl("foo", foo_impl, "XPU")
        lib.impl("foo", foo_meta, "Meta")

        x = torch.tensor([0, 1.0], requires_grad=True)
        with self.assertRaisesRegex(optests.OpCheckError, "Shapes .* are not equal"):
            torch.library.opcheck(op, (x,), {})

    def test_missing_functionalization(self, device):
        lib = self.lib()
        lib.define("foo(Tensor(a!) x) -> Tensor(a!)")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.mark_dirty(x)
                with torch._C._AutoDispatchBelowAutograd():
                    return op(x)

            @staticmethod
            def backward(ctx, gx):
                return gx

        def foo_impl(x):
            return x.sin_()

        def foo_meta(x):
            return x

        lib.impl("foo", Foo.apply, "Autograd")
        lib.impl("foo", foo_impl, "CPU")
        lib.impl("foo", foo_impl, "CUDA")
        lib.impl("foo", foo_impl, "XPU")
        lib.impl("foo", foo_meta, "Meta")

        x = torch.tensor([0, 1.0])
        y = x.clone()
        with self.assertRaisesRegex(
            optests.OpCheckError,
            "We only support functionalizing operators whose outputs do not have alias annotations",
        ):
            torch.library.opcheck(op, (y,), {})

    def test_autograd_registered_at_backend(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, gx):
                return gx * 0.5

        lib.impl("foo", Foo.apply, "CPU")
        lib.impl("foo", Foo.apply, "CUDA")
        lib.impl("foo", Foo.apply, "XPU")
        lib.impl("foo", lambda x: x.clone(), "Meta")

        x = torch.randn([], requires_grad=True)

        with self.assertRaisesRegex(
            torch.testing._internal.optests.OpCheckError,
            "does not have an autograd kernel",
        ):
            torch.library.opcheck(op, (x,), {})

        # I'm not sure why this is necessary
        del lib

    def test_global_state_mutation(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            invoked = 0

            @staticmethod
            def forward(ctx, x):
                Foo.invoked += 1
                return x.clone() * Foo.invoked

            @staticmethod
            def backward(ctx, gx):
                return gx

        lib.impl("foo", Foo.apply, "CompositeImplicitAutograd")

        x = torch.tensor(3.14159 / 3, requires_grad=True)
        with self.assertRaisesRegex(
            optests.OpCheckError, "eager-mode PyTorch vs AOTDispatcher"
        ):
            torch.library.opcheck(op, (x,), {})

        # Test that we can actually see the absolute difference numbers
        try:
            torch.library.opcheck(op, (x,), {})
        except optests.OpCheckError as err:
            orig = err.__context__.__context__
            self.assertIn("Absolute difference:", str(orig))

        # Test atol/rtol overrides
        torch.library.opcheck(op, (x,), {}, atol=3, rtol=0.01)

    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/180338",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/180323",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/180301",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/180262",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/180214",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/180196",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/179992",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/179909",
    )
    @ops(custom_op_db.custom_op_db, dtypes=OpDTypes.any_one)
    def test_opcheck_opinfo(self, device, dtype, op):
        for sample_input in op.sample_inputs(
            device, dtype, requires_grad=op.supports_autograd
        ):
            args = [sample_input.input] + list(sample_input.args)
            kwargs = sample_input.kwargs
            torch.library.opcheck(op.op, args, kwargs)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/179991"
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or TEST_WITH_TORCHDYNAMO or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/119159",
    )
    def test_opcheck_fails_basic(self, device):
        @custom_op(f"{self.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor: ...

        @foo.impl(["cpu", "cuda"])
        def foo_impl(x):
            return x.sum()

        x = torch.randn(3, device=device, requires_grad=True)
        # Triggers the CustomOp autograd NYI error
        with self.assertRaisesRegex(
            optests.OpCheckError, "Autograd has not been implemented for operator"
        ):
            torch.library.opcheck(self.get_op(f"{self.test_ns}::foo"), (x,), {})

    def test_autograd_registration_check_autograd_kernel(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                with torch._C._AutoDispatchBelowAutograd():
                    return op(x)

            @staticmethod
            def backward(ctx, gx):
                return gx

        def foo_impl(x):
            return x.sin()

        lib.impl("foo", Foo.apply, "Autograd")
        lib.impl("foo", foo_impl, "CPU")
        lib.impl("foo", foo_impl, "CUDA")
        lib.impl("foo", foo_impl, "XPU")

        x = torch.randn(3, requires_grad=True, device=device)
        # Should not raise
        optests.autograd_registration_check(op, (x,), {})

    def test_autograd_registration_check_compositeimplicitautograd(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        def foo_impl(x):
            return x.sin().cos()

        lib.impl("foo", foo_impl, "CompositeImplicitAutograd")

        x = torch.randn(3, requires_grad=True, device=device)
        # Should not raise
        optests.autograd_registration_check(op, (x,), {})

    def test_autograd_registration_check_incorrect_composite(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        def foo_impl(x):
            return x.sin().cos()

        lib.impl("foo", foo_impl, "CompositeExplicitAutograd")

        x = torch.randn(3, requires_grad=True, device=device)
        with self.assertRaisesRegex(AssertionError, "incorrectly registered"):
            optests.autograd_registration_check(op, (x,), {})

    def test_autograd_registration_check_incorrect(self, device):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        op = self.ns().foo.default

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return torch.sin(x)

            @staticmethod
            def backward(ctx, gx):
                return gx

        lib.impl("foo", Foo.apply, "CPU")
        lib.impl("foo", Foo.apply, "CUDA")
        lib.impl("foo", Foo.apply, "XPU")

        x = torch.randn(3, requires_grad=True, device=device)
        with self.assertRaisesRegex(AssertionError, "incorrectly registered"):
            optests.autograd_registration_check(op, (x,), {})

    def test_assert_raises_regex(self, device):
        from torch.testing._internal.optests.aot_autograd import assert_raises_regex

        with assert_raises_regex(RuntimeError, "c"):
            raise RuntimeError("abcd")
        with assert_raises_regex(RuntimeError, "c.*"):
            raise RuntimeError("abcd")
        with self.assertRaisesRegex(AssertionError, "instead got"):
            with assert_raises_regex(RuntimeError, "c.*"):
                raise ValueError("abcd")
        with self.assertRaisesRegex(AssertionError, "Expected exception"):
            with assert_raises_regex(RuntimeError, "c.*"):
                pass
        with self.assertRaisesRegex(AssertionError, "to match regex"):
            with assert_raises_regex(RuntimeError, "f"):
                raise RuntimeError("abcd")


class TestCustomOp(CustomOpTestCaseBase):
    test_ns = "_test_custom_op"

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_library_impl_does_not_enable_pyobject_dispatch_by_default(self):
        lib = self.lib()
        lib.define("pyobject_dispatch_composite(Tensor x) -> Tensor")

        calls = []

        def composite_impl(x):
            calls.append("composite")
            return x + 1

        lib.impl(
            "pyobject_dispatch_composite",
            composite_impl,
            "CompositeImplicitAutograd",
        )

        op = self.ns().pyobject_dispatch_composite.default
        x = torch.ones(2)
        self.assertFalse(op._is_pyobj_dispatcher_enabled())
        self.assertEqual(op(x), x + 1)
        self.assertTrue(calls)
        self.assertTrue(all(call == "composite" for call in calls))

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_custom_op_enabled_by_default(self):
        calls = []

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_custom_op", mutates_args=()
        )
        def f(x: Tensor) -> Tensor:
            calls.append("custom")
            return x + 1

        op = self.ns().pyobject_dispatch_custom_op.default
        self.assertTrue(op._is_pyobj_dispatcher_enabled())

        x = torch.ones(2)
        self.assertEqual(f(x), x + 1)
        self.assertEqual(calls, ["custom"])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @skipIfCrossRef
    def test_pyobject_dispatch_records_profiler_events(self):
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_profiled", mutates_args=()
        )
        def f(x: Tensor) -> Tensor:
            return x.clone()

        op = self.ns().pyobject_dispatch_profiled.default
        self.assertTrue(op._is_pyobj_dispatcher_enabled())
        name = f"{self.test_ns}::pyobject_dispatch_profiled"
        x = torch.randn(3)
        for enabled in (True, False):
            op._enable_pyobj_dispatch(enabled)
            self.assertEqual(op._is_pyobj_dispatcher_enabled(), enabled)
            with torch.profiler.profile(record_shapes=True) as prof:
                y = f(x)
            self.assertEqual(y, x)
            events = [e for e in prof.events() if e.name == name]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].input_shapes, [[3]])

        # The fast path records the call itself, without handing it back to
        # the C++ entry point.
        handed_back = []

        def cpp_dispatch(*args, **kwargs):
            handed_back.append(args)
            return op._cpp_dispatch_handle(*args, **kwargs)

        dispatch = torch._C._dispatch_make_pyobj_dispatch_fns(
            op._handle, cpp_dispatch, op._handle.redispatch_boxed, op
        )[0]
        with torch.profiler.profile(record_shapes=True) as prof:
            self.assertEqual(dispatch(x), x)
        events = [e for e in prof.events() if e.name == name]
        self.assertEqual(len(events), 1)
        self.assertEqual(handed_back, [])
        # A call it can't take is handed back.
        with self.assertRaisesRegex(RuntimeError, "Expected a value of type"):
            dispatch(1.0)
        self.assertEqual(handed_back, [(1.0,)])

        # sequence_nr matches the C++ path (and the autograd node) for a
        # differentiable op with requires_grad=True and under torch.no_grad().
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_profiled_grad", mutates_args=()
        )
        def g(x: Tensor) -> Tensor:
            return x.clone()

        g.register_autograd(lambda ctx, grad: grad)
        op_g = self.ns().pyobject_dispatch_profiled_grad.default
        name_g = f"{self.test_ns}::pyobject_dispatch_profiled_grad"
        xg = torch.randn(3, requires_grad=True)
        no_grad_seq_nrs = []
        for enabled in (True, False):
            op_g._enable_pyobj_dispatch(enabled)
            with torch.profiler.profile(record_shapes=True) as prof:
                yg = g(xg)
            events = [e for e in prof.events() if e.name == name_g]
            self.assertEqual(len(events), 1)
            self.assertGreaterEqual(events[0].sequence_nr, 0)
            self.assertEqual(events[0].sequence_nr, yg.grad_fn._sequence_nr())

            with torch.profiler.profile(record_shapes=True) as prof, torch.no_grad():
                g(xg)
            events = [e for e in prof.events() if e.name == name_g]
            self.assertEqual(len(events), 1)
            no_grad_seq_nrs.append(events[0].sequence_nr)
        self.assertEqual(no_grad_seq_nrs[0], no_grad_seq_nrs[1])
        self.assertEqual(no_grad_seq_nrs[0], -1)

        # A kernel that raises while profiling runs end callbacks cleanly and
        # preserves the Python exception without handing back to C++.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_profiled_raises", mutates_args=()
        )
        def h(x: Tensor) -> Tensor:
            raise ValueError("profiled boom")

        op_h = self.ns().pyobject_dispatch_profiled_raises.default
        name_h = f"{self.test_ns}::pyobject_dispatch_profiled_raises"
        for enabled in (True, False):
            op_h._enable_pyobj_dispatch(enabled)
            with torch.profiler.profile(record_shapes=True) as prof:
                with self.assertRaisesRegex(ValueError, "profiled boom"):
                    h(x)
            events = [e for e in prof.events() if e.name == name_h]
            self.assertEqual(len(events), 1)

        handed_back.clear()

        def cpp_dispatch_h(*args, **kwargs):
            handed_back.append(args)
            return op_h._cpp_dispatch_handle(*args, **kwargs)

        dispatch_h = torch._C._dispatch_make_pyobj_dispatch_fns(
            op_h._handle, cpp_dispatch_h, op_h._handle.redispatch_boxed, op_h
        )[0]
        with torch.profiler.profile(record_shapes=True) as prof:
            with self.assertRaisesRegex(ValueError, "profiled boom"):
                dispatch_h(x)
        events = [e for e in prof.events() if e.name == name_h]
        self.assertEqual(len(events), 1)
        self.assertEqual(handed_back, [])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @skipIfCrossRef
    def test_pyobject_dispatch_python_key_matches_cpp(self):
        # The fast path runs a TorchDispatchMode or a subclass's
        # __torch_dispatch__ itself. What the handlers see must match the C++
        # Dispatcher's Python key: the arguments, the dispatch keys excluded
        # while they run, and the dispatch state enable_reentrant_dispatch
        # restores (from before g's Autograd kernel).
        @torch.library.custom_op(f"{self.test_ns}::python_key", mutates_args=())
        def f(x: Tensor, n: int = 2, *, scale: float = 1.0) -> list[Tensor]:
            return [x * n * scale]

        @torch.library.custom_op(f"{self.test_ns}::python_key_grad", mutates_args=())
        def g(x: Tensor) -> Tensor:
            return x.clone()

        g.register_autograd(lambda ctx, grad: grad)

        @torch.library.custom_op(f"{self.test_ns}::python_key_list", mutates_args=())
        def list_op(xs: list[Tensor]) -> Tensor:
            return xs[0] + xs[1]

        @torch.library.custom_op(f"{self.test_ns}::python_key_two", mutates_args=())
        def two_op(x: Tensor, y: Tensor) -> Tensor:
            return x + y

        @torch.library.custom_op(f"{self.test_ns}::python_key_mut", mutates_args=("x",))
        def mut_op(x: Tensor) -> None:
            x.add_(1)

        ops = (
            f._opoverload,
            g._opoverload,
            list_op._opoverload,
            two_op._opoverload,
            mut_op._opoverload,
        )
        seen = []

        def record(who, func, types, args, kwargs):
            if func in ops:
                excluded = torch._C._dispatch_tls_local_exclude_set().raw_repr()
                with torch.overrides.enable_reentrant_dispatch():
                    reentrant = torch._C._dispatch_tls_local_exclude_set().raw_repr()
                args = pytree.tree_map_only(Tensor, lambda t: type(t).__name__, args)
                seen.append((who, types, args, kwargs, excluded, reentrant))

        class Mode(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                record("mode", func, types, args, kwargs)
                return func(*args, **(kwargs or {}))

        class ClearListMode(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is list_op._opoverload:
                    record("clear_mode", func, types, args, kwargs)
                    args[0].clear()
                    return NotImplemented
                return func(*args, **(kwargs or {}))

        class RaisingMode(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                record("raising_mode", func, types, args, kwargs)
                raise RuntimeError("dispatch boom")

        class SubBase(torch.Tensor):
            @staticmethod
            def __new__(cls, t):
                return torch.Tensor._make_wrapper_subclass(cls, t.shape, dtype=t.dtype)

            def __init__(self, t):
                self.t = t

            __torch_function__ = torch._C._disabled_torch_function_impl

        class Sub(SubBase):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                record("subclass", func, types, args, kwargs)
                if func is list_op._opoverload and not args[0]:
                    return torch.zeros(3)
                args = pytree.tree_map_only(SubBase, lambda s: s.t, args)
                return func(*args, **(kwargs or {}))

        class SubChild(Sub):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                record("subchild", func, types, args, kwargs)
                return NotImplemented

        class SubOther(SubBase):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                record("subother", func, types, args, kwargs)
                return NotImplemented

        x = torch.randn(3)
        y = torch.randn(3)
        xg = torch.randn(3, requires_grad=True)
        # name: (context, call, the handlers that see the call, in order)
        calls = {
            "kwargs": (Mode, lambda: f(x, scale=3.0), ["mode"]),
            "subclass": (contextlib.nullcontext, lambda: f(Sub(x), 3), ["subclass"]),
            "mode, then subclass": (Mode, lambda: f(Sub(x)), ["mode", "subclass"]),
            # Below g's Autograd kernel, which the fast path skips for x and
            # runs for xg.
            "autograd skipped": (Mode, lambda: g(x), ["mode"]),
            "autograd": (Mode, lambda: g(xg), ["mode"]),
            # Tensor[] with a handler that empties the list and returns
            # NotImplemented; overloaded_refs must keep the fresh items alive.
            "tensorlist clear and fallback": (
                ClearListMode,
                lambda: list_op([Sub(x), Sub(y)]),
                ["clear_mode", "subclass"],
            ),
            # Two subclasses: subclass-before-superclass precedence and
            # argument-order precedence.
            "subclass inheritance precedence": (
                contextlib.nullcontext,
                lambda: two_op(Sub(x), SubChild(y)),
                ["subchild", "subclass"],
            ),
            "two unrelated subclasses": (
                contextlib.nullcontext,
                lambda: two_op(SubOther(x), Sub(y)),
                ["subother", "subclass"],
            ),
        }
        for name, (ctx, call, handlers) in calls.items():
            results = []
            for enabled in (True, False):
                for op in ops:
                    op._enable_pyobj_dispatch(enabled)
                seen.clear()
                with ctx():
                    out = call()
                results.append((list(seen), out))
            (seen_fast, out_fast), (seen_cpp, out_cpp) = results
            # repr tells a list from a tuple, and 1 from 1.0.
            self.assertEqual(repr(seen_fast), repr(seen_cpp), msg=name)
            self.assertEqual(out_fast, out_cpp, msg=name)
            self.assertEqual(
                pytree.tree_structure(out_fast), pytree.tree_structure(out_cpp)
            )
            self.assertEqual([who for who, *_ in seen_fast], handlers, msg=name)

        # Every handler returning NotImplemented raises TypeError identically.
        not_impl_results = []
        for enabled in (True, False):
            two_op._opoverload._enable_pyobj_dispatch(enabled)
            seen.clear()
            with self.assertRaises(TypeError) as cm:
                two_op(SubOther(x), SubOther(y))
            not_impl_results.append((list(seen), str(cm.exception)))
        self.assertEqual(repr(not_impl_results[0][0]), repr(not_impl_results[1][0]))
        self.assertEqual(not_impl_results[0][1], not_impl_results[1][1])
        self.assertEqual([who for who, *_ in not_impl_results[0][0]], ["subother"])

        # A raising handler restores the exclude set and mode stack cleanly.
        for enabled in (True, False):
            f._opoverload._enable_pyobj_dispatch(enabled)
            seen.clear()
            with Mode():
                ex_before = torch._C._dispatch_tls_local_exclude_set().raw_repr()
                stack_before = torch._C._len_torch_dispatch_stack()
                with self.assertRaisesRegex(RuntimeError, "dispatch boom"):
                    with RaisingMode():
                        f(x)
                self.assertEqual(
                    torch._C._dispatch_tls_local_exclude_set().raw_repr(), ex_before
                )
                self.assertEqual(torch._C._len_torch_dispatch_stack(), stack_before)
                self.assertEqual(f(x), [x * 2])
            self.assertEqual([who for who, *_ in seen], ["raising_mode", "mode"])

        # mutates_args under a mode: version is bumped once, before the handler.
        class VersionCheckMode(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is mut_op._opoverload:
                    seen_versions.append(args[0]._version - v0)
                return func(*args, **(kwargs or {}))

        mut_results = []
        for enabled in (True, False):
            mut_op._opoverload._enable_pyobj_dispatch(enabled)
            seen_versions = []
            t = torch.ones(3)
            v0 = t._version
            with VersionCheckMode():
                mut_op(t)
            mut_results.append((seen_versions, t._version - v0, t))
        self.assertEqual(mut_results[0][0], mut_results[1][0])
        self.assertEqual(mut_results[0][0], [1])
        self.assertEqual(mut_results[0][1], 1)
        self.assertEqual(mut_results[1][1], 1)
        self.assertEqual(mut_results[0][2], mut_results[1][2])

        # The fast path takes these calls itself, without handing them back to
        # either of the C++ Dispatcher's entry points.
        handed_back = []

        def make_dispatch(target_op):
            def cpp_dispatch(*args, **kwargs):
                handed_back.append("dispatch")
                return target_op._cpp_dispatch_handle(*args, **kwargs)

            def redispatch_boxed(*args, **kwargs):
                handed_back.append("redispatch")
                return target_op._handle.redispatch_boxed(*args, **kwargs)

            return torch._C._dispatch_make_pyobj_dispatch_fns(
                target_op._handle, cpp_dispatch, redispatch_boxed, target_op
            )[0]

        dispatch = make_dispatch(f._opoverload)
        seen.clear()
        with Mode():
            self.assertEqual(dispatch(x), [x * 2])
        self.assertEqual(dispatch(Sub(x)), [x * 2])
        self.assertEqual([who for who, *_ in seen], ["mode", "subclass"])
        self.assertEqual(handed_back, [])

        dispatch_list = make_dispatch(list_op._opoverload)
        seen.clear()
        with ClearListMode():
            self.assertEqual(dispatch_list([Sub(x), Sub(y)]), torch.zeros(3))
        self.assertEqual([who for who, *_ in seen], ["clear_mode", "subclass"])
        self.assertEqual(handed_back, [])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_python_key_own_kernel(self):
        # An op's own Python-key kernel takes precedence over the fallback
        # that calls __torch_dispatch__.
        @torch.library.custom_op(f"{self.test_ns}::python_key_own", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x.clone()

        lib = self.lib()
        lib.impl("python_key_own", lambda x: x + 1, "Python")
        seen = []

        class Mode(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                seen.append(func)
                return func(*args, **(kwargs or {}))

        for enabled in (True, False):
            f._opoverload._enable_pyobj_dispatch(enabled)
            seen.clear()
            with Mode():
                self.assertEqual(f(torch.zeros(2)), torch.ones(2))
            self.assertNotIn(f._opoverload, seen)

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_python_key_profiler_events(self):
        # Like the C++ Dispatcher's Python key, the fast path records a
        # PythonDispatchMode event around the mode's __torch_dispatch__.
        @torch.library.custom_op(f"{self.test_ns}::python_key_prof", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x.clone()

        class Mode(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        names = ("PythonDispatchMode", f"{self.test_ns}::python_key_prof")
        x = torch.randn(3)
        counts = []
        for enabled in (True, False):
            f._opoverload._enable_pyobj_dispatch(enabled)
            with torch.profiler.profile() as prof, Mode():
                f(x)
            counts.append(
                collections.Counter(e.name for e in prof.events() if e.name in names)
            )
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(counts[0]["PythonDispatchMode"], 1)

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @scoped_load_inline
    def test_pyobject_dispatch_samples_callbacks_once(self, load_inline):
        # A sampled RecordFunction callback sees each call with its sampling
        # probability, whether or not the call takes the PyObject fast path.
        module = load_inline(
            name="test_pyobject_dispatch_sampled_callback",
            cpp_sources="""
#include <ATen/record_function.h>
#include <torch/extension.h>
#include <atomic>
#include <string>

static std::atomic<int64_t> calls{0};
static std::string op_name;
static at::CallbackHandle handle = 0;

void add_callback(const std::string& name, double p) {
  op_name = name;
  at::set_record_function_seed_for_testing(0);
  handle = at::addGlobalCallback(
      at::RecordFunctionCallback(
          [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {
            if (op_name == fn.name()) {
              calls++;
            }
            return nullptr;
          })
          .scopes({at::RecordScope::FUNCTION})
          .samplingProb(p));
}

void remove_callback() {
  at::removeCallback(handle);
}

int64_t count() {
  return calls.load();
}
""",
            functions=["add_callback", "remove_callback", "count"],
            verbose=True,
        )

        @torch.library.custom_op(f"{self.test_ns}::sampled", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x.clone()

        x = torch.randn(2)
        n = 4000
        counts = []
        module.add_callback(f"{self.test_ns}::sampled", 0.5)
        try:
            for enabled in (True, False):
                f._opoverload._enable_pyobj_dispatch(enabled)
                before = module.count()
                for _ in range(n):
                    f(x)
                counts.append(module.count() - before)
        finally:
            module.remove_callback()
        # ~2000 each, give or take ~32; sampling twice would give ~1000.
        for count in counts:
            self.assertGreater(count, 0.4 * n)
            self.assertLess(count, 0.6 * n)

        # A C++ kernel the fast path calls after recording the call doesn't
        # record it again. (The profiler can't show this: it merges an event
        # into a parent of the same name.)
        neg = torch.ops.aten.neg.default
        neg_dispatch = torch._C._dispatch_make_pyobj_dispatch_fns(
            neg._handle, neg._cpp_dispatch_handle, neg._handle.redispatch_boxed, neg
        )[0]
        expected = -x
        module.add_callback("aten::neg", 1.0)
        try:
            before = module.count()
            out = neg_dispatch(x)
            self.assertEqual(module.count() - before, 1)
        finally:
            module.remove_callback()
        self.assertEqual(out, expected)

    @skipIfTorchDynamo("Checks which dispatcher kernels run in eager")
    def test_skip_autograd_kernel_if_no_grad(self):
        lib = self.lib()
        calls = []

        def define(name, skip_if_no_grad):
            lib.define(f"{name}(Tensor x, Tensor[] ys) -> Tensor")
            op = getattr(self.ns(), name).default

            def autograd_kernel(keyset, x, ys):
                calls.append("autograd")
                with torch._C._AutoDispatchBelowAutograd():
                    keyset = keyset & torch._C._after_autograd_keyset
                    return op.redispatch(keyset, x, ys)

            lib.impl(name, lambda x, ys: x + 1, "CPU")
            lib._impl_with_options(
                name,
                autograd_kernel,
                "Autograd",
                with_keyset=True,
                skip_if_no_grad=skip_if_no_grad,
            )
            return op

        op = define("skip_if_no_grad", True)
        x = torch.zeros(2)
        xg = torch.zeros(2, requires_grad=True)
        for pyobj_dispatch in (True, False):
            op._enable_pyobj_dispatch(pyobj_dispatch)
            self.assertEqual(op._is_pyobj_dispatcher_enabled(), pyobj_dispatch)
            calls.clear()
            self.assertEqual(op(x, [x]), x + 1)
            with torch.no_grad():
                op(xg, [xg])
            self.assertEqual(calls, [])
            op(xg, [x])
            op(x, [xg])
            self.assertEqual(calls, ["autograd", "autograd"])

        # Without the flag, the kernel runs on every call.
        op = define("no_skip_if_no_grad", False)
        for pyobj_dispatch in (True, False):
            op._enable_pyobj_dispatch(pyobj_dispatch)
            self.assertEqual(op._is_pyobj_dispatcher_enabled(), pyobj_dispatch)
            calls.clear()
            self.assertEqual(op(x, [x]), x + 1)
            self.assertEqual(calls, ["autograd"])

        for key in ("CPU", "CompositeExplicitAutograd"):
            msg = f"skip_if_no_grad for 'skip_if_no_grad' needs an Autograd dispatch key, got {key}"
            with self.assertRaisesRegex(ValueError, msg):
                lib._impl_with_options(
                    "skip_if_no_grad", lambda x, ys: x, key, skip_if_no_grad=True
                )

        with self.assertRaisesRegex(
            ValueError,
            "skip_if_no_grad is not supported with fallthrough_kernel for 'skip_if_no_grad'",
        ):
            lib._impl_with_options(
                "skip_if_no_grad",
                torch.library.fallthrough_kernel,
                "Autograd",
                skip_if_no_grad=True,
            )

        # Per-backend Autograd key (e.g. AutogradCPU) is accepted.
        lib.define("skip_if_no_grad_cpu(Tensor x) -> Tensor")
        op_cpu = self.ns().skip_if_no_grad_cpu.default

        def autograd_cpu_kernel(keyset, x):
            calls.append("autograd_cpu")
            with torch._C._AutoDispatchBelowAutograd():
                keyset = keyset & torch._C._after_autograd_keyset
                return op_cpu.redispatch(keyset, x)

        lib.impl("skip_if_no_grad_cpu", lambda x: x + 1, "CPU")
        lib._impl_with_options(
            "skip_if_no_grad_cpu",
            autograd_cpu_kernel,
            "AutogradCPU",
            with_keyset=True,
            skip_if_no_grad=True,
        )
        calls.clear()
        self.assertEqual(op_cpu(x), x + 1)
        self.assertEqual(calls, [])
        op_cpu(xg)
        self.assertEqual(calls, ["autograd_cpu"])

        # Boxed any_requires_grad inspects Tensor?[] and Any[] lists too.
        lib.define(
            "skip_if_no_grad_opt_any(Tensor x, Tensor?[] opt_ys, Any[] any_ys) -> Tensor"
        )
        op_opt_any = self.ns().skip_if_no_grad_opt_any.default

        def autograd_opt_any_kernel(keyset, x, opt_ys, any_ys):
            calls.append("autograd")
            with torch._C._AutoDispatchBelowAutograd():
                keyset = keyset & torch._C._after_autograd_keyset
                return op_opt_any.redispatch(keyset, x, opt_ys, any_ys)

        lib.impl("skip_if_no_grad_opt_any", lambda x, opt_ys, any_ys: x + 1, "CPU")
        lib._impl_with_options(
            "skip_if_no_grad_opt_any",
            autograd_opt_any_kernel,
            "Autograd",
            with_keyset=True,
            skip_if_no_grad=True,
        )
        op_opt_any._enable_pyobj_dispatch(False)
        calls.clear()
        self.assertEqual(op_opt_any(x, [None, x], [x]), x + 1)
        self.assertEqual(calls, [])
        op_opt_any(x, [None, xg], [x])
        op_opt_any(x, [None, x], [xg])
        self.assertEqual(calls, ["autograd", "autograd"])

    @skipIfTorchDynamo("Checks which dispatcher kernels run in eager")
    def test_custom_op_skips_autograd_kernel_if_no_grad(self):
        calls = []
        make_autograd_impl = torch._library.autograd.make_autograd_impl

        def counting_make_autograd_impl(op, info):
            autograd_impl = make_autograd_impl(op, info)

            def counted(*args, **kwargs):
                calls.append("autograd")
                return autograd_impl(*args, **kwargs)

            return counted

        with patch.object(
            torch._library.autograd, "make_autograd_impl", counting_make_autograd_impl
        ):

            @torch.library.custom_op(f"{self.test_ns}::skips_autograd", mutates_args=())
            def f(x: Tensor) -> Tensor:
                return x.clone()

        f.register_autograd(lambda ctx, grad: grad)
        op = f._opoverload
        for pyobj_dispatch in (True, False):
            op._enable_pyobj_dispatch(pyobj_dispatch)
            self.assertEqual(op._is_pyobj_dispatcher_enabled(), pyobj_dispatch)
            calls.clear()
            f(torch.randn(2))
            self.assertEqual(calls, [])
            f(torch.randn(2, requires_grad=True))
            self.assertEqual(calls, ["autograd"])

    @skipIfTorchDynamo("Checks eager autograd behavior")
    def test_custom_op_kernel_runs_below_autograd_without_grad(self):
        w = torch.randn(3, requires_grad=True)

        @torch.library.custom_op(
            f"{self.test_ns}::uses_captured_param", mutates_args=()
        )
        def f(x: Tensor) -> Tensor:
            return x * w

        for pyobj_dispatch in (True, False):
            f._opoverload._enable_pyobj_dispatch(pyobj_dispatch)
            self.assertEqual(
                f._opoverload._is_pyobj_dispatcher_enabled(), pyobj_dispatch
            )
            self.assertFalse(f(torch.randn(3)).requires_grad)

    def _make_direct_pyobj_dispatch(self, op, handed_back):
        # The fast path's dispatch function, recording calls handed back to the
        # C++ Dispatcher's Python entry points instead of staying on the fast path.
        def cpp_dispatch(*args, **kwargs):
            handed_back.append(("dispatch", op))
            return op._cpp_dispatch_handle(*args, **kwargs)

        def redispatch_boxed(*args):
            handed_back.append(("redispatch", op))
            return op._handle.redispatch_boxed(*args)

        return torch._C._dispatch_make_pyobj_dispatch_fns(
            op._handle, cpp_dispatch, redispatch_boxed, op
        )[0]

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @skipIfCrossRef
    def test_pyobject_dispatch_calls_cpp_kernels(self):
        # aten ops whose kernel for the dispatch key set is a C++ kernel,
        # including non-Tensor args, kwargs, and omitted defaults.
        a, b = torch.randn(3, 3), torch.randn(3, 3)
        cases = [
            (torch.ops.aten.mul.Tensor, (a, b), {}),
            (torch.ops.aten.neg.default, (a,), {}),
            (torch.ops.aten.mm.default, (a, b), {}),
            (torch.ops.aten.where.self, (a > 0, a, b), {}),
            (torch.ops.aten.mm.default, (a, torch.randn(2, 2)), {}),
            # out is keyword-only.
            (torch.ops.aten.neg.out, (a, torch.empty(3, 3)), {}),
            (torch.ops.aten.add.Tensor, (a, b), {}),
            (torch.ops.aten.add.Tensor, (a, b), {"alpha": 2}),
            (torch.ops.aten.sum.dim_IntList, (a, (0,)), {}),
        ]
        handed_back = []
        direct_dispatch = lambda op: self._make_direct_pyobj_dispatch(op, handed_back)  # noqa: E731

        def call(fn, args, kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                return type(e), str(e).splitlines()[0]

        for op, args, kwargs in cases:
            expected = call(op._cpp_dispatch_handle, args, kwargs)
            handed_back.clear()
            self.assertEqual(call(direct_dispatch(op), args, kwargs), expected)
            # Only neg.out, with its keyword-only argument passed positionally,
            # goes back to the C++ entry point.
            neg_out = op is torch.ops.aten.neg.out
            self.assertEqual(handed_back, [("dispatch", op)] if neg_out else [])

        handed_back.clear()
        x = torch.randn(3, requires_grad=True)
        direct_dispatch(torch.ops.aten.mul.Tensor)(x, b[0]).sum().backward()
        self.assertEqual(x.grad, b[0])
        self.assertEqual(handed_back, [])

        c = a.clone()
        version = c._version
        self.assertIs(direct_dispatch(torch.ops.aten.mul_.Tensor)(c, b), c)
        self.assertGreater(c._version, version)
        self.assertEqual(c, a * b)
        self.assertEqual(handed_back, [])

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_functionalized", mutates_args=()
        )
        def f(x: Tensor) -> Tensor:
            return x + 1

        # Under torch.func.functionalize, the top-level kernel is functorch's
        # C++ DynamicLayerFrontMode kernel.
        functionalized = torch.func.functionalize(direct_dispatch(f._opoverload))
        self.assertEqual(functionalized(a), a + 1)
        self.assertEqual(handed_back, [])
        # On a functional tensor, the top-level kernel is f's Autograd kernel;
        # below Autograd, the call reaches the C++ Functionalize kernel directly.
        x = torch._to_functional_tensor(a)
        torch._enable_functionalization(reapply_views=False)
        try:
            out = direct_dispatch(f._opoverload)(x)
        finally:
            torch._disable_functionalization()
        self.assertEqual(torch._from_functional_tensor(out), a + 1)
        self.assertEqual(handed_back, [])

        # A pybind11 builtin_exception (TypeError from bad Python kernel return)
        # raised inside a C++ kernel's callBoxed (here Conjugate fallback) must
        # surface as its own Python exception type, not RuntimeError.
        lib = self.lib()
        lib.define("pyobj_cpp_bad_ret(Tensor x) -> (Tensor, Tensor)")
        lib.impl("pyobj_cpp_bad_ret", lambda x: None, "CPU")
        lib.impl("pyobj_cpp_bad_ret", torch.library.fallthrough_kernel, "Autograd")
        bad_ret_op = self.ns().pyobj_cpp_bad_ret.default
        conj_x = torch.randn(2, dtype=torch.cfloat).conj()
        expected = call(bad_ret_op._cpp_dispatch_handle, (conj_x,), {})
        self.assertIs(expected[0], TypeError)
        handed_back.clear()
        self.assertEqual(call(direct_dispatch(bad_ret_op), (conj_x,), {}), expected)
        self.assertEqual(handed_back, [])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_unbuildable_defaults(self):
        # Defaults the fast path can't build as Python objects make calls fall
        # back; building the fast path's per-op table must not fail, even if
        # thread-local UTF-8 ignore mode is on when the table is built.
        lib = self.lib()
        seen = []

        def kernel(*args, **kwargs):
            seen.append((args, kwargs))
            return args[0]

        schemas = {
            "bad_dtype_default": "(Tensor x, ScalarType dtype=100) -> Tensor",
            "bad_str_default": "(Tensor x, str s='\\377abc') -> Tensor",
        }
        x = torch.zeros(1)
        torch._C._jit_set_utf8_decoding_ignore(True)
        try:
            for name, schema in schemas.items():
                lib.define(name + schema)
                lib.impl(name, kernel, "CPU")
                lib.impl(name, torch.library.fallthrough_kernel, "Autograd")
                op = getattr(self.ns(), name).default
                op._enable_pyobj_dispatch(True)
                self.assertTrue(op._is_pyobj_dispatcher_enabled())
        finally:
            torch._C._jit_set_utf8_decoding_ignore(False)

        def call(fn, *args):
            seen.clear()
            try:
                fn(*args)
                return ("ok", list(seen))
            except Exception as e:
                return ("err", type(e), str(e).splitlines()[0])

        op_dtype = self.ns().bad_dtype_default.default
        op_str = self.ns().bad_str_default.default
        for op, call_args in [
            (op_dtype, (x,)),
            (op_dtype, (x, torch.float32)),
            (op_str, (x,)),
            (op_str, (x, "abc")),
        ]:
            handed_back = []
            direct = self._make_direct_pyobj_dispatch(op, handed_back)
            expected = call(op._cpp_dispatch_handle, *call_args)
            actual = call(direct, *call_args)
            self.assertEqual(actual, expected)
            if not torch._C._is_torch_function_mode_enabled():
                self.assertEqual(handed_back, [("dispatch", op)])
            # Passing "abc" must NOT match the invalid-UTF-8 default '\377abc'.
            if op is op_str and len(call_args) == 2:
                self.assertEqual(actual[0], "ok")
                self.assertEqual(actual[1][0][0][1], "abc")

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_normalizes_args(self):
        # What a Python kernel receives, and any error, must not depend on
        # whether the op was dispatched through the PyObject fast path.
        lib = self.lib()
        seen = []

        def kernel(*args, **kwargs):
            seen.append((args, kwargs))
            return torch.zeros(1)

        def strict_kernel(x):  # has no parameter for the defaulted argument
            seen.append(((x,), {}))
            return torch.zeros(1)

        def describe(value):
            if isinstance(value, torch.Tensor):
                return ("Tensor", id(value))
            if isinstance(value, (list, tuple)):
                return (type(value).__name__, [describe(v) for v in value])
            if isinstance(value, dict):
                return {k: describe(v) for k, v in value.items()}
            if isinstance(value, torch.device):
                return ("device", str(value))
            return (type(value).__name__, value)

        x, y = torch.randn(2), torch.randn(2)
        # Each call tuple is (args, kwargs, stays_on_fast_path).
        cases = {
            "a": (
                "(Tensor x, int n) -> Tensor",
                [((x, 3), {}, True), ((x,), {"n": 3}, True),
                 ((), {"x": x, "n": 3}, True), ((x, True), {}, False),
                 ((x, 3.0), {}, False), ((x, 2**70), {}, False),
                 ((x,), {}, False), ((x, 3), {"n": 3}, False),
                 ((x, None), {}, False)],
            ),
            "b": (
                "(Tensor x, int n=1, float s=0.5) -> Tensor",
                [((x,), {}, True), ((x, 1), {}, True), ((x, 2), {}, True),
                 ((x, 1, 0.5), {}, True), ((x, 1, 0.25), {}, True),
                 ((x,), {"s": 0.5}, True), ((x,), {"s": 0.25}, True),
                 ((x, 1, 1), {}, False)],
            ),
            "c": (
                "(Tensor x, *, int k=3, bool flag=False) -> Tensor",
                [((x,), {}, True), ((x,), {"k": 3}, True), ((x,), {"k": 4}, True),
                 ((x,), {"flag": True, "k": 3}, True), ((x, 3), {}, False),
                 ((x,), {"bogus": 1}, False)],
            ),
            "d": (
                "(Tensor x, Tensor? y=None, str mode='sum') -> Tensor",
                [((x,), {}, True), ((x, None), {}, True), ((x, y), {}, True),
                 ((x, y, "sum"), {}, True), ((x, None, "mean"), {}, True),
                 ((x,), {"mode": "max"}, True), ((x, None, "\ud800"), {}, False)],
            ),
            "e": (
                "(Tensor[] xs, int[] dims=[0], ScalarType? dtype=None) -> Tensor",
                [(([x, y],), {}, True), (((x, y),), {}, True),
                 (([x], [0]), {}, True), (([x], (0,)), {}, True),
                 (([x], [1, 2], torch.float32), {}, True),
                 (([x], [0], None), {}, True), (([x, 1],), {}, False)],
            ),
            "f": (
                "(Tensor x, Scalar alpha=1, Layout? layout=None, Device? device=None) -> Tensor",
                [((x,), {}, True), ((x, 1), {}, True), ((x, 2.5), {}, True),
                 ((x, True), {}, True), ((x, 1, torch.strided), {}, True),
                 ((x, 1, None, torch.device("cpu")), {}, True),
                 ((x, 1, None, "cpu"), {}, False)],
            ),
            "g": (
                "(Tensor x, SymInt n, float[] fs, Tensor?[] ys) -> Tensor",
                [((x, 3, [1.0, 2.0], [x, None]), {}, True),
                 ((x, 3, (1.0,), (None,)), {}, True),
                 ((x, 3, [1, 2], [x]), {}, False)],
            ),
            "h": (
                "(Tensor x, int n=1) -> Tensor",
                [((x,), {}, True), ((x, 1), {}, True), ((x, 2), {}, True)],
            ),
            "i": (
                "(Tensor x, int[2] n=3) -> Tensor",
                [((x,), {}, True), ((x, 3), {}, False), ((x, [3, 3]), {}, True),
                 ((x, 4), {}, False), ((x, [1, 2]), {}, True)],
            ),
        }  # fmt: skip
        tf_mode = torch._C._is_torch_function_mode_enabled()
        for name, (schema, calls) in cases.items():
            opname = f"normalize_args_{name}"
            lib.define(opname + schema)
            lib.impl(opname, strict_kernel if name == "h" else kernel, "CPU")
            lib.impl(opname, torch.library.fallthrough_kernel, "Autograd")
            op = getattr(self.ns(), opname).default
            handed_back = []
            direct = self._make_direct_pyobj_dispatch(op, handed_back)
            for args, kwargs, expect_fast in calls:
                results = []
                for fn in (op._cpp_dispatch_handle, direct):
                    seen.clear()
                    handed_back.clear()
                    try:
                        fn(*args, **kwargs)
                        results.append(describe(seen))
                    except Exception as e:
                        results.append((type(e), str(e).splitlines()[0]))
                self.assertEqual(
                    results[0], results[1], msg=f"{schema} with {args!r}, {kwargs!r}"
                )
                if not tf_mode:
                    self.assertEqual(
                        handed_back == [],
                        expect_fast,
                        msg=f"fast path mismatch for {schema} with {args!r}, {kwargs!r}",
                    )

        # Calls like these take the fast path: the kernel gets the caller's own
        # float, where the C++ Dispatcher would make a new one.
        lib.define("normalize_args_fast(Tensor x, float s, *, int k=0) -> Tensor")
        lib.impl("normalize_args_fast", kernel, "CPU")
        lib.impl("normalize_args_fast", torch.library.fallthrough_kernel, "Autograd")
        op = self.ns().normalize_args_fast.default
        op._enable_pyobj_dispatch(True)
        s = float("0.75")
        if not tf_mode:
            for args, kwargs in [((x, s), {}), ((x,), {"s": s}), ((x, s), {"k": 1})]:
                seen.clear()
                op(*args, **kwargs)
                self.assertIs(seen[0][0][1], s)

        # List inputs (int[], float[], Tensor?[], and kwargs) are copied so
        # mutating them in the kernel never mutates the caller's list.
        op_e = self.ns().normalize_args_e.default
        op_g = self.ns().normalize_args_g.default
        handed_back = []
        direct_e = self._make_direct_pyobj_dispatch(op_e, handed_back)
        direct_g = self._make_direct_pyobj_dispatch(op_g, handed_back)
        dims_in, fs_in, ys_in = [1, 2], [1.0, 2.0], [x, None]
        seen.clear()
        handed_back.clear()
        direct_e([x], dims=dims_in)
        self.assertIsNot(seen[0][0][1], dims_in)
        if not tf_mode:
            self.assertEqual(handed_back, [])
        seen.clear()
        handed_back.clear()
        direct_g(x, 3, fs_in, ys_in)
        self.assertIsNot(seen[0][0][2], fs_in)
        self.assertIsNot(seen[0][0][3], ys_in)
        if not tf_mode:
            self.assertEqual(handed_back, [])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_copies_list_defaults(self):
        # A kernel may mutate a default it's passed without changing the
        # default for later calls.
        lib = self.lib()
        lib.define(
            "pyobject_dispatch_list_default(Tensor x, int[] dims=[0], int n=1) -> Tensor"
        )
        seen = []

        def kernel(x, dims, n=1):
            seen.append(list(dims))
            dims.append(1)
            return x.clone()

        lib.impl("pyobject_dispatch_list_default", kernel, "CPU")
        lib.impl(
            "pyobject_dispatch_list_default",
            torch.library.fallthrough_kernel,
            "Autograd",
        )
        op = self.ns().pyobject_dispatch_list_default.default
        handed_back = []
        direct = self._make_direct_pyobj_dispatch(op, handed_back)
        x = torch.ones(2)
        for _ in range(2):
            direct(x, n=2)
        self.assertEqual(seen, [[0], [0]])
        if not torch._C._is_torch_function_mode_enabled():
            self.assertEqual(handed_back, [])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_custom_op_non_tensor_returns(self):
        # custom_op uses with_keyset=True, skip_if_no_grad=True on its Autograd
        # kernel; cover non-Tensor returns (int and (Tensor, int)) with the fast
        # path on/off and with/without requires_grad.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobj_custom_ret_int", mutates_args=()
        )
        def ret_int(x: Tensor) -> int:
            return x.numel()

        @torch.library.custom_op(
            f"{self.test_ns}::pyobj_custom_ret_tensor_int", mutates_args=()
        )
        def ret_tensor_int(x: Tensor) -> tuple[Tensor, int]:
            return x * 2, x.numel()

        def backward(ctx, grad_out, _grad_n):
            return grad_out * 2

        ret_tensor_int.register_autograd(backward)
        self.assertTrue(ret_int._opoverload._is_pyobj_dispatcher_enabled())
        self.assertTrue(ret_tensor_int._opoverload._is_pyobj_dispatcher_enabled())

        tf_mode = torch._C._is_torch_function_mode_enabled()
        for req_grad in (False, True):
            results_int = []
            results_ti = []
            for enabled in (False, True):
                ret_int._opoverload._enable_pyobj_dispatch(enabled)
                ret_tensor_int._opoverload._enable_pyobj_dispatch(enabled)
                x1 = torch.randn(3, requires_grad=req_grad)
                results_int.append(ret_int(x1))
                x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=req_grad)
                out_t, out_n = ret_tensor_int(x2)
                if req_grad:
                    out_t.sum().backward()
                results_ti.append((out_t.detach(), out_n, x2.grad))
            self.assertEqual(results_int[0], results_int[1])
            self.assertEqual(results_ti[0], results_ti[1])

        if not tf_mode:
            for op in (ret_int._opoverload, ret_tensor_int._opoverload):
                handed_back = []
                direct = self._make_direct_pyobj_dispatch(op, handed_back)
                direct(torch.randn(3))
                self.assertEqual(handed_back, [])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_normalizes_results(self):
        # What a caller gets back, and any error, must not depend on whether
        # the op was dispatched through the PyObject fast path.
        lib = self.lib()
        x, y = torch.randn(2), torch.randn(2)
        cases = {
            "t": ("(Tensor x) -> Tensor", [x, None, 3]),
            "ot": ("(Tensor x) -> Tensor?", [x, None, 3]),
            "ol": ("(Tensor x) -> Tensor[]?", [None, [x], 3]),
            "l": ("(Tensor x) -> Tensor[]", [[x, y], (x, y), [x, 3], x]),
            "tt": (
                "(Tensor x) -> (Tensor, Tensor)",
                [(x, y), [x, y], (x,), (x, None), None, 3],
            ),
            "tl": ("(Tensor x) -> (Tensor, Tensor[])", [(x, [y]), (x, (y,)), (x, [3])]),
            "ti": ("(Tensor x) -> (Tensor, int)", [(x, 3), (x, 3.5)]),
            "i": ("(Tensor x) -> int", [3, True, 3.5, 2**70]),
            "si": ("(Tensor x) -> SymInt", [3, 3.5]),
            "f": ("(Tensor x) -> float", [0.5, 1, True]),
            "b": ("(Tensor x) -> bool", [True, 1]),
            "s": ("(Tensor x) -> str", ["hi", 3, "\ud800"]),
            "n": ("(Tensor x) -> ()", [None, 3, x]),
            "dt": ("(Tensor x) -> ScalarType", [torch.float32, "hi"]),
            "sc": ("(Tensor x) -> Scalar", [1, 2.5, True, x]),
        }
        returned = {}

        def lists(value):
            # The ids of the lists in value, at any depth.
            if isinstance(value, (list, tuple)):
                ids = {id(value)} if isinstance(value, list) else set()
                return ids.union(*(lists(v) for v in value))
            return set()

        def describe(value):
            if isinstance(value, torch.Tensor):
                return ("Tensor", id(value))
            if isinstance(value, (list, tuple)):
                return (type(value).__name__, [describe(v) for v in value])
            return (type(value).__name__, value)

        for name, (schema, values) in cases.items():
            opname = f"normalize_result_{name}"
            lib.define(opname + schema)
            lib.impl(opname, lambda x, name=name: returned[name], "CPU")
            lib.impl(opname, torch.library.fallthrough_kernel, "Autograd")
            op = getattr(self.ns(), opname).default
            for value in values:
                returned[name] = value
                results = []
                for pyobj_dispatch in (False, True):
                    op._enable_pyobj_dispatch(pyobj_dispatch)
                    self.assertEqual(op._is_pyobj_dispatcher_enabled(), pyobj_dispatch)
                    try:
                        result = op(x)
                    except Exception as e:
                        results.append((type(e), str(e).splitlines()[0]))
                    else:
                        # A Tensor[] comes back as a new list, never the kernel's.
                        copied = lists(result).isdisjoint(lists(value))
                        results.append((describe(result), copied))
                self.assertEqual(
                    results[0], results[1], msg=f"{schema} returning {value!r}"
                )

        # Pin some results with the fast path on.
        t = self.ns().normalize_result_t.default
        tt = self.ns().normalize_result_tt.default
        n = self.ns().normalize_result_n.default
        for op in (t, tt, n):
            op._enable_pyobj_dispatch(True)
            self.assertTrue(op._is_pyobj_dispatcher_enabled())
        returned["tt"] = (x, y)
        # Only the fast path hands back the kernel's own tuple.
        self.assertIs(tt(x), returned["tt"])
        returned["tt"] = [x, y]
        self.assertIsInstance(tt(x), tuple)
        returned["tt"] = (x, None)
        self.assertEqual(tt(x), (x, None))
        returned["tt"] = None
        with self.assertRaisesRegex(TypeError, "NoneType"):
            tt(x)
        returned["t"] = None
        self.assertIsNone(t(x))
        returned["t"] = 3
        with self.assertRaisesRegex(RuntimeError, "Unable to cast 3 to Tensor"):
            t(x)
        returned["n"] = None
        self.assertIsNone(n(x))
        returned["n"] = 3
        with self.assertRaisesRegex(RuntimeError, "to return None"):
            n(x)
        # Well-typed values come back as the kernel's own objects, without the
        # round trip, which would build new ones.
        for name, value in [
            ("s", "".join(["h", "i"])),
            ("f", 0.5),
            ("i", 1000),
            ("ti", (x, 1000)),
        ]:
            returned[name] = value
            op = getattr(self.ns(), f"normalize_result_{name}").default
            self.assertIs(op(x), value, msg=name)

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @parametrize("autograd_fallthrough", [False, True])
    def test_pyobject_dispatch_allows_numbers_as_tensors_like_cpp(
        self, autograd_fallthrough
    ):
        # The Python entry point lets a prims kernel return a number for a
        # Tensor; so must the fast path.
        with torch.library._scoped_library("prims", "FRAGMENT") as lib:
            lib.define("_test_numbers_as_tensors(Tensor x) -> Tensor")
            lib.impl("_test_numbers_as_tensors", lambda x: 3, "CPU")
            # With a fallthrough, the fast path calls the kernel itself and
            # converts its result; without one, the C++ Autograd fallback
            # redispatches to the kernel, under the setting the call made.
            if autograd_fallthrough:
                lib.impl(
                    "_test_numbers_as_tensors",
                    torch.library.fallthrough_kernel,
                    "Autograd",
                )
            op = torch.ops.prims._test_numbers_as_tensors.default
            results = []
            for pyobj_dispatch in (False, True):
                op._enable_pyobj_dispatch(pyobj_dispatch)
                self.assertEqual(op._is_pyobj_dispatcher_enabled(), pyobj_dispatch)
                results.append(op(torch.randn(2)))
            op._enable_pyobj_dispatch(False)
            self.assertEqual([type(r) for r in results], [int, int])
            self.assertEqual(results, [3, 3])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_custom_op_autograd(self):
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_custom_op_autograd",
            mutates_args=(),
        )
        def f(x: Tensor) -> Tensor:
            return x.sin()

        def setup_context(ctx, inputs, output):
            (x,) = inputs
            ctx.save_for_backward(x)

        backward_called = False

        def backward(ctx, grad):
            nonlocal backward_called
            backward_called = True
            (x,) = ctx.saved_tensors
            return grad * x.cos()

        f.register_autograd(backward, setup_context=setup_context)

        op = self.ns().pyobject_dispatch_custom_op_autograd.default
        self.assertTrue(op._is_pyobj_dispatcher_enabled())

        x = torch.randn(3, requires_grad=True)
        f(x).sum().backward()
        self.assertTrue(backward_called)
        self.assertEqual(x.grad, x.detach().cos())

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_normalizes_tensor_list_output(self):
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_tensor_list_output",
            mutates_args=(),
        )
        def f(x: Tensor, sizes: Tensor) -> List[Tensor]:
            return tuple(t.clone() for t in torch.split(x, sizes.tolist(), dim=0))  # type: ignore[return-value]

        def setup_context(ctx, inputs, output):
            pass

        backward_called = False

        def backward(ctx, grad_outputs):
            nonlocal backward_called
            backward_called = True
            self.assertIsInstance(grad_outputs, list)
            return torch.cat(grad_outputs, dim=0), None

        f.register_autograd(backward, setup_context=setup_context)

        op = self.ns().pyobject_dispatch_tensor_list_output.default
        self.assertTrue(op._is_pyobj_dispatcher_enabled())

        x = torch.randn(6, 2, requires_grad=True)
        sizes = torch.tensor([1, 2, 3])
        y = f(x, sizes)
        self.assertIsInstance(y, list)
        self.assertEqual([part.shape[0] for part in y], sizes.tolist())

        sum(part.sum() for part in y).backward()
        self.assertTrue(backward_called)
        self.assertEqual(x.grad, torch.ones_like(x))

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_normalizes_tensor_list_output_for_module(self):
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_module_tensor_list_output",
            mutates_args=(),
        )
        def f(x: Tensor, sizes: Tensor) -> Tuple[List[Tensor], Tensor]:
            splits = tuple(t.clone() for t in torch.split(x, sizes.tolist(), dim=0))
            return typing.cast(List[Tensor], splits), x.clone()

        class ModuleExpectingTensor(torch.nn.Module):
            def forward(self, input: Tensor) -> Tensor:
                return torch.empty(input.size(0))

        class ListModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.module_expecting_tensor = ModuleExpectingTensor()
                self.register_forward_pre_hook(self._forward_pre_hook)

            def _forward_pre_hook(self, module, inputs):
                self.module_expecting_tensor(input=inputs[0][0])
                return inputs

            def forward(self, input_embs: List[Tensor]) -> List[Tensor]:
                return input_embs

        class Consumer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.list_module = ListModule()

            def forward(self, input_embs: List[Tensor]) -> Tensor:
                if not isinstance(input_embs, list):
                    input_embs = [input_embs]
                return self.list_module([input_embs[0]])[0]

        op = self.ns().pyobject_dispatch_module_tensor_list_output.default
        self.assertTrue(op._is_pyobj_dispatcher_enabled())

        x = torch.randn(6, 2)
        sizes = torch.tensor([1, 2, 3])
        y, passthrough = f(x, sizes)
        self.assertIsInstance(y, list)
        self.assertEqual(passthrough, x)
        self.assertEqual(Consumer()(y), y[0])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_normalizes_tensor_list_input(self):
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_tensor_list", mutates_args=()
        )
        def f(xs: list[Tensor]) -> Tensor:
            xs.append(torch.ones(()))
            return xs[0].clone()

        xs = [torch.zeros(())]
        f(xs)
        self.assertEqual(len(xs), 1)

        op = self.ns().pyobject_dispatch_tensor_list.default
        op._enable_pyobj_dispatch(False)
        xs = [torch.zeros(())]
        f(xs)
        self.assertEqual(len(xs), 1)

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_passes_keyset_to_python_kernel(self):
        lib = self.lib()
        lib.define("pyobject_dispatch_with_keyset(Tensor x) -> Tensor")

        seen_keysets = []

        def kernel(keyset, x):
            seen_keysets.append(keyset)
            return x + 3

        lib.impl("pyobject_dispatch_with_keyset", kernel, "CPU", with_keyset=True)
        lib.impl("pyobject_dispatch_with_keyset", kernel, "Meta", with_keyset=True)
        lib.impl(
            "pyobject_dispatch_with_keyset",
            torch.library.fallthrough_kernel,
            "Autograd",
        )

        op = self.ns().pyobject_dispatch_with_keyset.default
        op._enable_pyobj_dispatch(True)

        x = torch.ones(2)
        self.assertEqual(op(x), torch.full((2,), 4.0))
        self.assertEqual(len(seen_keysets), 1)
        self.assertTrue(seen_keysets[0].has(torch._C.DispatchKey.CPU))

        # Calls with different key sets each get their own (the fast path
        # reuses keyset objects across calls).
        seen_keysets.clear()
        devices = ["cpu", "meta"] * 3
        for device in devices:
            op(torch.ones(2, device=device))
        for device, keyset in zip(devices, seen_keysets, strict=True):
            on_cpu = keyset.has(torch._C.DispatchKey.CPU)
            on_meta = keyset.has(torch._C.DispatchKey.Meta)
            self.assertEqual((on_cpu, on_meta), (device == "cpu", device == "meta"))
        # Calls with the same key set share one, once both are cached.
        self.assertIs(seen_keysets[2], seen_keysets[4])
        self.assertIs(seen_keysets[1], seen_keysets[3])

        # The cache is process-wide, so another thread shares the same object.
        cpu_keyset = seen_keysets[2]
        seen_keysets.clear()
        t = threading.Thread(target=lambda: op(torch.ones(2)))
        t.start()
        t.join()
        self.assertEqual(len(seen_keysets), 1)
        self.assertIs(seen_keysets[0], cpu_keyset)

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @skipIfCrossRef
    def test_pyobject_redispatch_requires_keyset(self):
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_redispatch_requires_keyset",
            mutates_args=(),
        )
        def f(x: Tensor) -> Tensor:
            return x

        op = self.ns().pyobject_dispatch_redispatch_requires_keyset.default
        for name in ("redispatch", "redispatch_below_autograd"):
            fn = getattr(op._pyobj_dispatcher, name)
            usage = f"{name}\\(\\) expected {name}\\(keyset, \\*args, \\*\\*kwargs\\)"
            with self.assertRaisesRegex(TypeError, usage):
                fn()
            for keyset in (1, None):
                msg = (
                    f"{name}\\(\\) expected a DispatchKeySet as its first "
                    f"argument, but got {type(keyset).__name__}"
                )
                with self.assertRaisesRegex(TypeError, msg):
                    fn(keyset, torch.ones(2))

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @skipIfCrossRef
    def test_pyobject_redispatch_below_autograd(self):
        lib = self.lib()
        lib.define("pyobject_redispatch_below_autograd(Tensor x) -> Tensor")
        autograd_excluded = []

        def cpu_impl(x):
            autograd_excluded.append(
                torch._C._dispatch_tls_is_dispatch_key_excluded(
                    torch._C.DispatchKey.AutogradOther
                )
            )
            return x + 1

        def autograd_impl(x):
            raise AssertionError("the Autograd kernel should be skipped")

        lib.impl("pyobject_redispatch_below_autograd", cpu_impl, "CPU")
        lib.impl("pyobject_redispatch_below_autograd", autograd_impl, "Autograd")
        op = self.ns().pyobject_redispatch_below_autograd.default
        handed_back = []

        def redispatch_boxed(keyset, *args, **kwargs):
            handed_back.append(keyset)
            return op._handle.redispatch_boxed(keyset, *args, **kwargs)

        redispatch = torch._C._dispatch_make_pyobj_dispatch_fns(
            op._handle, op._cpp_dispatch_handle, redispatch_boxed, op
        )[2]

        class TorchFunctionTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return super().__torch_function__(func, types, args, kwargs or {})

        keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU) | (
            torch._C.DispatchKeySet(torch._C.DispatchKey.AutogradCPU)
        )
        x = torch.ones(2)
        sub = x.as_subclass(TorchFunctionTensor)
        # A __torch_function__ input sends the redispatch through the C++
        # Dispatcher, with the Autograd keys removed.
        for arg, num_handed_back in ((x, 0), (sub, 1)):
            autograd_excluded.clear()
            handed_back.clear()
            self.assertEqual(redispatch(keyset, arg), torch.full((2,), 2.0))
            self.assertEqual(autograd_excluded, [True])
            self.assertEqual(len(handed_back), num_handed_back)
            for ks in handed_back:
                self.assertFalse(ks.has(torch._C.DispatchKey.AutogradCPU))
        self.assertFalse(
            torch._C._dispatch_tls_is_dispatch_key_excluded(
                torch._C.DispatchKey.AutogradOther
            )
        )

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @skipIfCrossRef
    def test_register_autograd_redispatch_no_grad(self):
        # lib.define + register_autograd has no skip_if_no_grad, so a non-grad
        # call goes through autograd_impl's redispatch_no_grad path.
        lib = self.lib()
        lib.define("register_autograd_redispatch_no_grad(Tensor x) -> Tensor")
        autograd_excluded = []
        autograd_impl_calls = 0

        def cpu_impl(x):
            autograd_excluded.append(
                torch._C._dispatch_tls_is_dispatch_key_excluded(
                    torch._C.DispatchKey.AutogradOther
                )
            )
            return x + 1

        lib.impl("register_autograd_redispatch_no_grad", cpu_impl, "CPU")
        orig_make_autograd_impl = torch._library.autograd.make_autograd_impl

        def counting_make_autograd_impl(*args, **kwargs):
            impl = orig_make_autograd_impl(*args, **kwargs)

            def wrapper(*wargs, **wkwargs):
                nonlocal autograd_impl_calls
                autograd_impl_calls += 1
                return impl(*wargs, **wkwargs)

            return wrapper

        with unittest.mock.patch.object(
            torch._library.autograd,
            "make_autograd_impl",
            side_effect=counting_make_autograd_impl,
        ):
            torch.library.register_autograd(
                f"{self.test_ns}::register_autograd_redispatch_no_grad",
                lambda ctx, grad: grad,
                lib=lib,
            )
        op = self.ns().register_autograd_redispatch_no_grad.default
        x = torch.ones(2)
        for enabled in (False, True):
            autograd_excluded.clear()
            autograd_impl_calls = 0
            op._enable_pyobj_dispatch(enabled)
            self.assertEqual(op(x), torch.full((2,), 2.0))
            self.assertEqual(autograd_excluded, [True])
            self.assertEqual(autograd_impl_calls, 1)

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_custom_op_autograd_defaults(self):
        setup_context_inputs = []

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_autograd_defaults", mutates_args=()
        )
        def f(x: Tensor, n: int = 2, *, k: int = 3) -> Tensor:
            return x * n * k

        def setup_context(ctx, inputs, keyword_only_inputs, output):
            setup_context_inputs.append((inputs[1:], keyword_only_inputs))
            ctx.c = inputs[1] * keyword_only_inputs["k"]

        f.register_autograd(
            lambda ctx, grad: (grad * ctx.c, None), setup_context=setup_context
        )
        # Without fill_defaults, with and without PyObject dispatch: the call's
        # args and kwargs, the expected gradient, and what setup_context gets.
        calls = [
            ((), {}, 6.0, ((2,), {"k": 3})),
            ((5,), {}, 15.0, ((5,), {"k": 3})),
            ((), {"k": 4}, 8.0, ((2,), {"k": 4})),
        ]
        no_fill = AssertionError("fill_defaults called")
        with patch("torch._library.utils.fill_defaults", side_effect=no_fill):
            for enabled in (True, False):
                f._opoverload._enable_pyobj_dispatch(enabled)
                for args, kwargs, grad, inputs in calls:
                    setup_context_inputs.clear()
                    x = torch.randn(3, requires_grad=True)
                    f(x, *args, **kwargs).sum().backward()
                    self.assertEqual(x.grad, torch.full_like(x, grad))
                    self.assertEqual(setup_context_inputs, [inputs])

        # Each call's setup_context gets its own copy of a list default.
        seen_dims = []

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_autograd_list_default",
            mutates_args=(),
            schema="(Tensor x, int[] dims=[0]) -> Tensor",
        )
        def g(x, dims=None):
            return x.clone()

        def append_to_dims(ctx, inputs, output):
            seen_dims.append(list(inputs[1]))
            inputs[1].append(1)

        g.register_autograd(lambda ctx, grad: grad, setup_context=append_to_dims)
        for _ in range(2):
            g(torch.randn(3, requires_grad=True))
        self.assertEqual(seen_dims, [[0], [0]])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_respects_torch_function_mode(self):
        import torch._refs
        from torch._prims.context import TorchRefsMode

        op = torch.ops.prims.abs.default
        self.assertTrue(op._is_pyobj_dispatcher_enabled())

        x = torch.randn(2)
        expected = x.abs()
        with TorchRefsMode():
            self.assertEqual(torch._refs.abs(x), expected)

    @skipIfTorchDynamo("recursive dynamo")
    def test_custom_op_call_compiles_to_the_op(self):
        # CustomOpDef.__call__ has no Python body to trace; Dynamo must still
        # trace a call to it as a call to the op, with the arguments as passed.
        import torch._dynamo.testing

        @torch.library.custom_op(f"{self.test_ns}::call_compiles", mutates_args=())
        def f(x: Tensor, y: Tensor) -> Tensor:
            return x + y

        f.register_fake(lambda x, y: torch.empty_like(x))
        x, y = torch.randn(3), torch.randn(3)
        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        fn = torch.compile(lambda a, b: f(a, y=b) * 2, backend=backend, fullgraph=True)
        self.assertEqual(fn(x, y), (x + y) * 2)
        graph = backend.graphs[0].graph
        (node,) = [n for n in graph.nodes if n.target is f._opoverload]
        self.assertEqual(len(node.args), 1)
        self.assertEqual(list(node.kwargs), ["y"])

        # Replacing CustomOpDef.__call__ on the class must take effect in
        # compiled code too, both for already-compiled functions (via guard)
        # and freshly compiled ones.
        def wrapped_call(op_self, *args, **kwargs):
            return op_self._opoverload(*args, **kwargs) + 1

        with unittest.mock.patch.object(
            torch._library.custom_ops.CustomOpDef, "__call__", wrapped_call
        ):
            self.assertEqual(fn(x, y), (x + y + 1) * 2)
            fn2 = torch.compile(
                lambda a, b: f(a, y=b) * 2, backend="eager", fullgraph=True
            )
            self.assertEqual(fn2(x, y), (x + y + 1) * 2)

    def test_custom_op_signature(self):
        @torch.library.custom_op(f"{self.test_ns}::signature", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x.clone()

        for enabled in (False, True):
            f._opoverload._enable_pyobj_dispatch(enabled)
            self.assertEqual(str(inspect.signature(f)), "(*args, **kwargs)")
        self.assertIn(
            "namespace",
            inspect.signature(torch._library.custom_ops.CustomOpDef).parameters,
        )
        # CustomOpDef.__call__ calls _opoverload._op, which is only right while
        # the OpOverload's own __call__ just calls _op.
        self.assertIs(type(f._opoverload).__call__, torch._ops.OpOverload.__call__)

    @skipIfTorchDynamo("Checks eager _forward_inputs.stack directly")
    def test_register_autograd_forward_inputs_stack(self):
        # The autograd kernel hands forward the keyset and keyword-only args
        # through a per-thread stack; every call must leave it as it was.
        from torch._library.autograd import _forward_inputs

        @torch.library.custom_op(f"{self.test_ns}::stack_scale", mutates_args=())
        def scale(x: Tensor, *, k: int = 2) -> Tensor:
            if k == 0:
                raise ValueError("kernel error")
            return x * k

        scale.register_fake(lambda x, *, k=2: torch.empty_like(x))

        def setup_context(ctx, inputs, keyword_only_inputs, output):
            if keyword_only_inputs["k"] == 3:
                raise ValueError("setup_context error")
            ctx.k = keyword_only_inputs["k"]

        scale.register_autograd(
            lambda ctx, grad: grad * ctx.k, setup_context=setup_context
        )

        @torch.library.custom_op(f"{self.test_ns}::stack_square", mutates_args=())
        def square(x: Tensor) -> Tensor:
            return x * x

        square.register_fake(lambda x: torch.empty_like(x))

        def square_backward(ctx, grad):
            (x,) = ctx.saved_tensors
            return grad * scale(x)  # recorded too, with create_graph=True

        square.register_autograd(
            square_backward,
            setup_context=lambda ctx, inputs, output: ctx.save_for_backward(*inputs),
        )

        sentinel = (None, None, None)
        _forward_inputs.stack.append(sentinel)
        depth = len(_forward_inputs.stack)
        try:

            def check_stack():
                self.assertEqual(len(_forward_inputs.stack), depth)
                self.assertIs(_forward_inputs.stack[-1], sentinel)

            x = torch.randn(3, requires_grad=True)
            (gx,) = torch.autograd.grad(scale(x, k=4).sum(), x)
            self.assertEqual(gx, torch.full_like(x, 4.0))
            check_stack()
            for k, msg in ((0, "kernel error"), (3, "setup_context error")):
                with self.assertRaisesRegex(ValueError, msg):
                    scale(x, k=k)
                check_stack()
            # Under torch.func transforms, apply currently raises before forward
            # runs, so the autograd kernel has to take its entry back.
            with self.assertRaisesRegex(
                RuntimeError, "must override the setup_context"
            ):
                torch.func.grad(lambda t: scale(t).sum())(torch.randn(3))
            check_stack()
            (g1,) = torch.autograd.grad(square(x).sum(), x, create_graph=True)
            (g2,) = torch.autograd.grad(g1.sum(), x)
            self.assertEqual(g1, 2 * x)
            self.assertEqual(g2, torch.full_like(x, 2.0))
            check_stack()
        finally:
            tail = _forward_inputs.stack[depth - 1 :]
            del _forward_inputs.stack[depth - 1 :]
            self.assertEqual(len(tail), 1)
            self.assertIs(tail[0], sentinel)

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_mutated_version_bumps(self):
        # Each mutated Tensor's version is bumped once, whether or not the op
        # uses PyObject dispatch.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_mutated", mutates_args={"y", "z", "w"}
        )
        def f(
            x: Tensor,
            y: Optional[Tensor],
            z: List[Tensor],
            w: List[Optional[Tensor]],
        ) -> None:
            return

        def make_args():
            tensors = [torch.randn(3) for _ in range(5)]
            return (
                tensors[0],
                tensors[1],
                [tensors[2], tensors[3]],
                [tensors[4], None],
            )

        def versions(args):
            return pytree.tree_map_only(torch.Tensor, lambda t: t._version, args)

        results = []
        for enabled in (True, False):
            f._opoverload._enable_pyobj_dispatch(enabled)
            args = make_args()
            before = versions(args)
            f(*args)
            f(args[0], y=args[1], z=args[2], w=args[3])
            f(args[0], None, args[2], args[3])
            after = versions(args)
            results.append(
                pytree.tree_map(
                    lambda a, b: a - b if a is not None else None, after, before
                )
            )
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], (0, 2, [3, 3], [3, None]))

        # Keyword-only mutated Tensor (torch.Tag.out) preceded by a defaulted
        # kwarg-only arg: call_args omits `n`, so indexing call_args instead of
        # all_args (schema order) would miss `out`.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_mutated_out",
            mutates_args={"out"},
            tags=[torch.Tag.out],
            schema="(Tensor x, *, int n=0, Tensor(a!) out) -> Tensor(a!)",
        )
        def f_out(x: Tensor, *, n: int = 0, out: Tensor) -> Tensor:
            return out

        out_bumps = []
        for enabled in (True, False):
            f_out._opoverload._enable_pyobj_dispatch(enabled)
            x, out = torch.randn(3), torch.randn(3)
            before = out._version
            f_out(x, out=out)
            out_bumps.append(out._version - before)
        self.assertEqual(out_bumps, [1, 1])

        # None passed for a non-optional mutated Tensor becomes an undefined
        # Tensor in C++ and must be skipped, not raise in bump_version.
        # (PyObject dispatch rejects None for a non-Optional Tensor, so both
        # iterations exercise the C++ MutationVersionBumpKernel path.)
        seen_y = []

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_mutated_undef", mutates_args={"y"}
        )
        def g(x: Tensor, y: Tensor) -> None:
            seen_y.append(y)

        for enabled in (True, False):
            g._opoverload._enable_pyobj_dispatch(enabled)
            g(torch.randn(3), None)
        self.assertEqual(seen_y, [None, None])

        # Nor again when the next kernel is a C++ one, here the Conjugate
        # fallback for a conjugated input.
        bumps = []
        for enabled in (True, False):
            f._opoverload._enable_pyobj_dispatch(enabled)
            x, y = (torch.randn(3, dtype=torch.complex64) for _ in range(2))
            before = y._version
            f(x.conj(), y, [], [])
            bumps.append(y._version - before)
        self.assertEqual(bumps, [1, 1])

        # Verify the inline MutationVersionBumpKernel branch actually ran:
        # after bumping inline it recurses with all_args=nullptr, so the
        # Conjugate C++ fallback is entered via redispatch_boxed.
        if not torch._C._is_torch_function_mode_enabled():
            handed_back = []
            direct = self._make_direct_pyobj_dispatch(f._opoverload, handed_back)
            x, y = (torch.randn(3, dtype=torch.complex64) for _ in range(2))
            before = y._version
            direct(x.conj(), y, [], [])
            self.assertEqual(y._version - before, 1)
            self.assertEqual(handed_back, [("redispatch", f._opoverload)])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_torch_function_handoff(self):
        # __torch_function__ handlers must see the same call, and the caller
        # the same result, whether or not the op uses PyObject dispatch.
        lib = self.lib()
        lib.define(
            "torch_function_handoff(Tensor x, Tensor[] ys, *, int k=0) -> Tensor"
        )
        lib.impl("torch_function_handoff", lambda x, ys, k=0: x + k, "CPU")
        lib.impl("torch_function_handoff", torch.library.fallthrough_kernel, "Autograd")
        op = self.ns().torch_function_handoff.default
        seen = []

        def record(handler, func, types, args, kwargs):
            tensor_ids = pytree.tree_map_only(torch.Tensor, id, (args, kwargs))
            seen.append((handler, func, types, tensor_ids))

        class RecordingMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                record(RecordingMode, func, types, args, kwargs)
                return func(*args, **(kwargs or {}))

        class RecordingTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                record(cls, func, types, args, kwargs)
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        class SubRecordingTensor(RecordingTensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                record(cls, func, types, args, kwargs)
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        class NotImplementedTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return NotImplemented

        sentinel = object()

        class ConstantMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return sentinel

        class NotImplementedMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return NotImplemented

        x = torch.ones(2)
        sub = torch.ones(2).as_subclass(RecordingTensor)
        sub2 = torch.ones(2).as_subclass(SubRecordingTensor)
        not_impl = torch.ones(2).as_subclass(NotImplementedTensor)
        # The number of handler calls: under the mode, the mode's call
        # reaches the subclass's handler too.
        calls = [
            (RecordingMode, (x, [x]), {}, 1),
            (RecordingMode, (x, [x]), {"k": 2}, 1),
            (contextlib.nullcontext, (x, [sub]), {}, 1),
            (contextlib.nullcontext, (sub, [x]), {"k": 1}, 1),
            (contextlib.nullcontext, (sub, [sub2]), {}, 1),
            (contextlib.nullcontext, (sub2, [sub]), {}, 1),
            (RecordingMode, (x,), {"ys": [sub]}, 2),
        ]
        for mode, args, kwargs, num_handler_calls in calls:
            results = []
            for enabled in (False, True):
                op._enable_pyobj_dispatch(enabled)
                seen.clear()
                with mode():
                    out = op(*args, **kwargs)
                results.append((list(seen), type(out), out))
            msg = f"{mode} {args} {kwargs}"
            # == checks the containers' types too.
            self.assertTrue(results[0][0] == results[1][0], msg=msg)
            self.assertEqual(results[0][1:], results[1][1:], msg=msg)
            self.assertEqual(len(results[1][0]), num_handler_calls, msg=msg)

        # The two paths name the op differently; the fast path names the
        # OpOverload, which also shows that the handoff took it.
        op_name = f"torch._ops.{self.test_ns}.torch_function_handoff.default"
        names = {False: ".*torch_function_handoff", True: re.escape(op_name)}
        for enabled in (False, True):
            op._enable_pyobj_dispatch(enabled)
            with ConstantMode():
                self.assertIs(op(x, [x]), sentinel)
            msg = f"Multiple dispatch failed for '{names[enabled]}'"
            with self.assertRaisesRegex(TypeError, msg):
                with NotImplementedMode():
                    op(x, [x])
            with self.assertRaisesRegex(TypeError, msg):
                op(not_impl, [x])

        # Verify subclass-only calls stay on the fast path instead of handing
        # back to cpp_dispatch.
        if not torch._C._is_torch_function_mode_enabled():
            handed_back = []
            direct = self._make_direct_pyobj_dispatch(op, handed_back)
            for args, kwargs in (
                ((x, [sub]), {}),
                ((sub, [x]), {"k": 1}),
                ((sub, [sub2]), {}),
                ((sub2, [sub]), {}),
            ):
                handed_back.clear()
                seen.clear()
                direct(*args, **kwargs)
                self.assertEqual(handed_back, [])
                self.assertEqual(len(seen), 1)
            handed_back.clear()
            with self.assertRaisesRegex(
                TypeError, f"Multiple dispatch failed for '{re.escape(op_name)}'"
            ):
                direct(not_impl, [x])
            self.assertEqual(handed_back, [])

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_respects_torch_function_redispatch(self):
        from torch.testing._internal.common_subclass import RedispatchTensor

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_torch_function_redispatch",
            mutates_args=(),
        )
        def f(x: Tensor) -> Tensor:
            return x + 1

        x = RedispatchTensor(torch.ones(2))
        y = f(x)
        self.assertIsInstance(y, RedispatchTensor)
        self.assertEqual(y, torch.full((2,), 2.0))

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @scoped_load_inline
    def test_pyobject_dispatch_falls_back_to_cpp_dispatcher(self, load_inline):
        namespace = "_test_pyobject_dispatch_cpp_fallback_" + type(self).__name__
        load_inline(
            name="test_pyobject_dispatch_cpp_fallback",
            cpp_sources="""
#include <torch/extension.h>

torch::Tensor pyobject_dispatch_cpp_fallback(const torch::Tensor& x) {
  return x + 2;
}

TORCH_LIBRARY(_test_pyobject_dispatch_cpp_fallback, m) {
  m.def("foo(Tensor x) -> Tensor");
  m.impl("foo", c10::DispatchKey::CPU, TORCH_FN(pyobject_dispatch_cpp_fallback));
  m.impl("foo", c10::DispatchKey::Autograd, torch::CppFunction::makeFallthrough());
}
""".replace("_test_pyobject_dispatch_cpp_fallback", namespace),
            is_python_module=False,
            verbose=True,
        )

        op = getattr(torch.ops, namespace).foo.default
        op._enable_pyobj_dispatch(True)

        x = torch.ones(2)
        self.assertEqual(op(x), torch.full((2,), 3.0))

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @scoped_load_inline
    def test_pyobject_dispatch_cpp_fallback_consumes_torch_function_skip(
        self, load_inline
    ):
        namespace = (
            "_test_pyobject_dispatch_cpp_fallback_torch_function_" + type(self).__name__
        )
        load_inline(
            name="test_pyobject_dispatch_cpp_fallback_torch_function",
            cpp_sources="""
#include <torch/extension.h>

torch::Tensor pyobject_dispatch_cpp_fallback_torch_function(const torch::Tensor& x) {
  return x + 2;
}

TORCH_LIBRARY(_test_pyobject_dispatch_cpp_fallback_torch_function, m) {
  m.def("foo(Tensor x) -> Tensor");
  m.impl("foo", c10::DispatchKey::CPU, TORCH_FN(pyobject_dispatch_cpp_fallback_torch_function));
  m.impl("foo", c10::DispatchKey::Autograd, torch::CppFunction::makeFallthrough());
}
""".replace("_test_pyobject_dispatch_cpp_fallback_torch_function", namespace),
            is_python_module=False,
            verbose=True,
        )

        class RedispatchMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return torch.overrides.redispatch_function(func, types, args, kwargs)

        op = getattr(torch.ops, namespace).foo.default
        op._enable_pyobj_dispatch(True)

        x = torch.ones(2)
        with RedispatchMode():
            self.assertEqual(op(x), torch.full((2,), 3.0))

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    def test_pyobject_dispatch_custom_op_schema_overwrite(self):
        x = torch.ones(2)

        # Growing arity: calling the superseded CustomOpDef must not read out
        # of bounds against the wider live schema / DispatchKeyExtractor.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_grow",
            mutates_args=(),
        )
        def op_old(a: Tensor, flag: bool = True) -> Tensor:
            return a + 1

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_grow",
            mutates_args=(),
        )
        def op_new(a: Tensor, flag: bool = True, scale: float = 2.0) -> Tensor:
            return a * scale

        self.assertEqual(op_old(x), x * 2.0)
        self.assertEqual(op_old(x, scale=3.0), x * 3.0)
        self.assertEqual(op_new(x), x * 2.0)

        # Shrinking arity: calling the superseded CustomOpDef must still
        # extract dispatch keys from argument 0 rather than a shifted slot.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_shrink",
            mutates_args=(),
        )
        def op_wide(a: Tensor, flag: bool = True, scale: float = 2.0) -> Tensor:
            return a * scale

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_shrink",
            mutates_args=(),
        )
        def op_narrow(a: Tensor, flag: bool = True) -> Tensor:
            return a + 1

        @op_narrow.register_kernel("cpu")
        def _(a, flag=True):
            return a * 10

        self.assertEqual(op_wide(x), x * 10)
        self.assertEqual(op_narrow(x), x * 10)

        # Same arity, different argument and return types: the stale wrapper
        # must validate against the live schema instead of its cached one.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_same_arity",
            mutates_args=(),
        )
        def op_int(a: Tensor, n: int = 1) -> Tensor:
            return a + n

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_same_arity",
            mutates_args=(),
        )
        def op_str(a: Tensor, s: str = "hi") -> tuple[Tensor, int]:
            return a + 1, len(s)

        self.assertEqual(op_int(x), (x + 1, 2))
        self.assertEqual(op_int(x, "abc"), (x + 1, 3))
        with self.assertRaisesRegex(RuntimeError, "Expected a value of type 'str'"):
            op_int(x, 123)

        # Multiple overwrites, including GC of an intermediate CustomOpDef.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_chain",
            mutates_args=(),
        )
        def chain_1(a: Tensor) -> Tensor:
            return a + 1

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_chain",
            mutates_args=(),
        )
        def chain_2(a: Tensor, n: int = 2) -> Tensor:
            return a + n

        chain_2_ref = weakref.ref(chain_2)

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_chain",
            mutates_args=(),
        )
        def chain_3(a: Tensor, n: int = 2, scale: float = 3.0) -> Tensor:
            return (a + n) * scale

        del chain_2
        gc.collect()
        self.assertIsNone(chain_2_ref())

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_chain",
            mutates_args=(),
        )
        def chain_4(
            a: Tensor, n: int = 2, scale: float = 3.0, offset: float = 1.0
        ) -> Tensor:
            return (a + n) * scale + offset

        self.assertEqual(chain_1(x), (x + 2) * 3.0 + 1.0)
        self.assertEqual(chain_1(x, scale=4.0, offset=2.0), (x + 2) * 4.0 + 2.0)
        self.assertIs(chain_1._opoverload, chain_4._opoverload)

        # Saved OpOverload and redispatch callables across custom_op overwrite
        # when an external Library keeps the OperatorDef alive, plus
        # TorchFunctionMode on the rebound CustomOpDef.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_saved_op",
            mutates_args=(),
        )
        def saved_old(a: Tensor) -> Tensor:
            return a + 1

        keep_lib = self.lib()
        keep_lib.impl(
            "pyobject_dispatch_overwrite_saved_op", lambda a, *args: a, "PrivateUse1"
        )
        saved_overload = saved_old._opoverload
        saved_redispatch = saved_overload._pyobj_dispatcher.redispatch

        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_saved_op",
            mutates_args=(),
        )
        def saved_new(a: Tensor, n: int = 4) -> Tensor:
            return a + n

        keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
        self.assertEqual(saved_overload(x), x + 4)
        self.assertEqual(saved_overload(x, 7), x + 7)
        self.assertEqual(saved_redispatch(keyset, x, 7), x + 7)

        seen_funcs = []

        class RecordingMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                seen_funcs.append(func)
                return func(*args, **(kwargs or {}))

        with RecordingMode():
            res = saved_old(x)
        self.assertEqual(res, x + 4)
        self.assertIs(seen_funcs[0], saved_new._opoverload)

        # Failed overwrite: validation before library teardown keeps the old op
        # alive, and a failure after teardown invalidates old._opoverload rather
        # than leaving a dangling OperatorDef*.
        @torch.library.custom_op(
            f"{self.test_ns}::pyobject_dispatch_overwrite_fail",
            mutates_args=(),
        )
        def fail_old(a: Tensor) -> Tensor:
            return a + 1

        with self.assertRaisesRegex(NotImplementedError, "kwarg-only Tensor"):

            @torch.library.custom_op(
                f"{self.test_ns}::pyobject_dispatch_overwrite_fail",
                mutates_args=(),
            )
            def _(a: Tensor, *, b: Tensor) -> Tensor:
                return a + b

        self.assertEqual(fail_old(x), x + 1)

        with self.assertRaisesRegex(ValueError, "mutates_args"):

            @torch.library.custom_op(
                f"{self.test_ns}::pyobject_dispatch_overwrite_fail",
                mutates_args=("a",),
                schema="(Tensor a) -> Tensor",
            )
            def _(a: Tensor) -> Tensor:
                return a + 2

        self.assertEqual(fail_old(x), x + 1)

        with self.assertRaisesRegex(ValueError, "inplace"):

            @torch.library.custom_op(
                f"{self.test_ns}::pyobject_dispatch_overwrite_fail",
                mutates_args=(),
                schema="(Tensor a) -> Tensor",
                tags=torch.Tag.inplace,
            )
            def _(a: Tensor) -> Tensor:
                return a + 2

        fail_qualname = f"{self.test_ns}::pyobject_dispatch_overwrite_fail"
        self.assertNotIn(fail_qualname, OPDEFS)
        self.assertNotIn(fail_qualname, OPDEF_TO_LIB)
        with self.assertRaisesRegex(RuntimeError, "doesn't have a schema registered"):
            fail_old(x)

        @torch.library.custom_op(
            fail_qualname,
            mutates_args=(),
        )
        def fail_recovered(a: Tensor, n: int = 5) -> Tensor:
            return a + n

        self.assertEqual(fail_old(x), x + 5)

        # A failure in register_kernel after opdef_cls() succeeds must also
        # roll back OPDEFS/OPDEF_TO_LIB and invalidate live CustomOpDefs.
        with self.assertRaisesRegex(RuntimeError, "not_a_real_device"):

            @torch.library.custom_op(
                fail_qualname,
                mutates_args=(),
                device_types="not_a_real_device",
            )
            def _(a: Tensor) -> Tensor:
                return a + 9

        self.assertNotIn(fail_qualname, OPDEFS)
        self.assertNotIn(fail_qualname, OPDEF_TO_LIB)
        with self.assertRaisesRegex(RuntimeError, "doesn't have a schema registered"):
            fail_old(x)

        @torch.library.custom_op(
            fail_qualname,
            mutates_args=(),
        )
        def fail_recovered_again(a: Tensor, n: int = 6) -> Tensor:
            return a + n

        self.assertEqual(fail_old(x), x + 6)

    @skipIfTorchDynamo("recursive dynamo")
    def test_custom_op_overwrite_torch_compile(self):
        import torch._dynamo.testing

        qualname = f"{self.test_ns}::compile_overwrite"

        @torch.library.custom_op(qualname, mutates_args=())
        def op_old(x: Tensor) -> Tensor:
            return x + 1

        op_old.register_fake(lambda x: torch.empty_like(x))

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        fn = torch.compile(lambda a: op_old(a), backend=backend, fullgraph=True)
        x = torch.ones(2)
        self.assertEqual(fn(x), x + 1)
        self.assertEqual(len(backend.graphs), 1)

        @torch.library.custom_op(qualname, mutates_args=())
        def op_new(x: Tensor, n: int = 4) -> Tensor:
            return x + n

        op_new.register_fake(lambda x, n=4: torch.empty_like(x))

        self.assertEqual(fn(x), x + 4)
        self.assertEqual(len(backend.graphs), 2)
        nodes = backend.graphs[1].graph.nodes
        (_node,) = [n for n in nodes if n.target is op_new._opoverload]

    @skipIfTorchDynamo("PyObject dispatch test is eager-only")
    @skipIfCrossRef
    def test_pyobject_dispatch_library_schema_change(self):
        x = torch.ones(2)
        keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
        keyset_with_autograd = keyset | torch._C.DispatchKeySet(
            torch._C.DispatchKey.AutogradCPU
        )

        # Keep a separate Library holding an impl so OperatorDef stays alive
        # across lib1._destroy(); otherwise Dispatcher::cleanup() frees it and
        # any existing OperatorHandle becomes dangling.
        impl_lib = self.lib()
        impl_lib.impl("pyobject_dispatch_lib_schema_change", lambda x: x + 1, "CPU")

        lib1 = self.lib()
        lib1.define("pyobject_dispatch_lib_schema_change(Tensor x) -> Tensor")
        op = self.ns().pyobject_dispatch_lib_schema_change.default
        op._enable_pyobj_dispatch(True)
        redispatch = op._pyobj_dispatcher.redispatch
        redispatch_below = op._pyobj_dispatcher.redispatch_below_autograd
        self.assertEqual(op(x), x + 1)

        # Deregistering the schema without re-registering must fall back to C++
        # dispatch and raise rather than using stale schema_info (including when
        # a TorchFunctionMode is active).
        lib1._destroy()
        with self.assertRaisesRegex(RuntimeError, "doesn't have a schema registered"):
            op(x)
        with self.assertRaisesRegex(RuntimeError, "doesn't have a schema registered"):
            redispatch(keyset, x)
        with self.assertRaisesRegex(RuntimeError, "doesn't have a schema registered"):
            redispatch_below(keyset_with_autograd, x)

        mode_called = []

        class DeregMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                mode_called.append(func)
                return func(*args, **(kwargs or {}))

        with (
            DeregMode(),
            self.assertRaisesRegex(RuntimeError, "doesn't have a schema registered"),
        ):
            op(x)
        self.assertEqual(mode_called, [])

        # Re-registering with a wider schema must work through the old
        # OpOverload and its previously created redispatch callables, and
        # redispatch_below_autograd must still mask Autograd on fallback.
        lib2 = self.lib()
        lib2.define(
            "pyobject_dispatch_lib_schema_change(Tensor x, int n=3) -> Tensor[]"
        )
        lib2.impl(
            "pyobject_dispatch_lib_schema_change",
            lambda x, n=3: (x + n,),
            "CPU",
        )
        self.assertEqual(op(x), [x + 3])
        self.assertIsInstance(op(x), list)
        self.assertEqual(op(x, 5), [x + 5])
        self.assertEqual(redispatch(keyset, x), [x + 3])
        self.assertIsInstance(redispatch(keyset, x), list)

        def fail_autograd(*args, **kwargs):
            raise AssertionError("Autograd kernel should be masked")

        lib2.impl(
            "pyobject_dispatch_lib_schema_change",
            fail_autograd,
            "Autograd",
        )
        self.assertEqual(redispatch_below(keyset_with_autograd, x, 5), [x + 5])

        # Shrinking arity through a stale OpOverload must also fall back rather
        # than extracting dispatch keys from a shifted argument slot.
        shrink_impl = self.lib()
        shrink_impl.impl(
            "pyobject_dispatch_lib_schema_shrink",
            lambda x, *args: x + 1,
            "CompositeExplicitAutograd",
        )
        shrink_impl.impl(
            "pyobject_dispatch_lib_schema_shrink",
            lambda x, *args: x * 10,
            "CPU",
        )
        lib_wide = self.lib()
        lib_wide.define(
            "pyobject_dispatch_lib_schema_shrink(Tensor x, bool flag=True, float scale=2.0) -> Tensor"
        )
        op_wide = self.ns().pyobject_dispatch_lib_schema_shrink.default
        op_wide._enable_pyobj_dispatch(True)
        self.assertEqual(op_wide(x), x * 10)
        lib_wide._destroy()
        lib_narrow = self.lib()
        lib_narrow.define(
            "pyobject_dispatch_lib_schema_shrink(Tensor x, bool flag=True) -> Tensor"
        )
        self.assertEqual(op_wide(x), x * 10)

        # Re-entrant schema change during __torch_function__ attribute lookup
        # returning _disabled_torch_function_impl must fall back instead of
        # reading out of bounds (dispatch) or accepting a Tensor under stale
        # returns_one_tensor (redispatch).
        for call_mode in ("dispatch", "redispatch"):
            op_name = f"pyobject_dispatch_reentrant_{call_mode}"
            reent_impl = self.lib()
            reent_impl.impl(op_name, lambda t, *args: t + 1, "CPU")
            lib_old = self.lib()
            lib_old.define(f"{op_name}(Tensor x) -> Tensor")
            reent_op = getattr(self.ns(), op_name).default
            reent_op._enable_pyobj_dispatch(True)
            reent_redispatch = reent_op._pyobj_dispatcher.redispatch

            mutated = [False]
            lib_new = self.lib()

            class MutatingTensor(torch.Tensor):
                @property
                def __torch_function__(self):
                    if not mutated[0]:
                        mutated[0] = True
                        lib_old._destroy()
                        if call_mode == "dispatch":
                            lib_new.define(f"{op_name}(Tensor x, int n=7) -> Tensor[]")
                            lib_new.impl(op_name, lambda t, n=7: (t + n,), "CPU")
                        else:
                            # Replace return type with int while CPU impl still
                            # returns a Tensor; stale returns_one_tensor would
                            # otherwise silently accept the Tensor.
                            lib_new.define(f"{op_name}(Tensor x) -> int")
                    return torch._C._disabled_torch_function_impl

            sub = x.as_subclass(MutatingTensor)
            if call_mode == "dispatch":
                res = reent_op(sub)
                self.assertEqual(res, [x + 7])
                self.assertIsInstance(res, list)
            else:
                with self.assertRaisesRegex(RuntimeError, "Unable to cast|int"):
                    reent_redispatch(keyset, sub)

    def test_functionalize_error(self):
        with torch.library._scoped_library(self.test_ns, "FRAGMENT") as lib:
            lib.define("foo(Tensor(a!) x) -> Tensor(a!)")

            def foo(x):
                return x.sin_()

            lib.impl("foo", foo, "CompositeExplicitAutograd")
            foo_op = self.get_op(f"{self.test_ns}::foo")

            lib.define("bar(Tensor(a) x) -> Tensor(a)")

            def bar(x):
                return x.view(-1)

            lib.impl("bar", bar, "CompositeExplicitAutograd")
            bar_op = self.get_op(f"{self.test_ns}::bar")

            msg = r".*We only support functionalizing operators whose outputs do not have alias annotations"

            x = torch.randn(3)

            @torch.compile(backend="aot_eager", fullgraph=True)
            def f(x):
                return foo_op(x)

            @torch.compile(backend="aot_eager", fullgraph=True)
            def g(x):
                return bar_op(x)

            with self.assertRaisesRegex(RuntimeError, msg):
                f(x)
            with self.assertRaisesRegex(RuntimeError, msg):
                g(x)

    def test_invalid_schemas(self):
        # function schema validation goes through torchgen, so this is just a
        # basic test.
        with self.assertRaisesRegex(AssertionError, "Invalid function schema: foo"):
            custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo", "(")

    def test_invalid_qualname(self):
        with self.assertRaisesRegex(ValueError, "overload"):
            custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo.Tensor", "() -> ()")

    def test_name_must_match(self):
        with self.assertRaisesRegex(ValueError, "to have name"):

            @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
            def baz(x: Tensor) -> Tensor:
                raise NotImplementedError

    def test_unsupported_schemas(self):
        with self.assertRaisesRegex(ValueError, "only supports functional"):
            custom_ops.custom_op(
                f"{TestCustomOp.test_ns}::foo", "(Tensor(a!) x) -> Tensor(a)"
            )(foo)
        with self.assertRaisesRegex(ValueError, "only supports functional"):
            custom_ops.custom_op(
                f"{TestCustomOp.test_ns}::foo", "(Tensor(a) x) -> Tensor(a)"
            )(foo)
        with self.assertRaisesRegex(ValueError, "only supports functional"):
            custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo", "(Tensor x) -> ()")(
                foo
            )
        with self.assertRaisesRegex(ValueError, "self"):
            custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo", "(Tensor self) -> ()")(
                foo
            )

    # Tests for the older custom_op API
    def test_schema_matches_signature(self):
        with self.assertRaisesRegex(ValueError, "signature to match"):

            @custom_op(f"{TestCustomOp.test_ns}::blah", "(Tensor y) -> Tensor")
            def blah(x):
                pass

        with self.assertRaisesRegex(ValueError, "signature to match"):

            @custom_op(
                f"{TestCustomOp.test_ns}::blah2", "(Tensor x, *, Tensor y) -> Tensor"
            )
            def blah2(x, y):
                pass

        with self.assertRaisesRegex(ValueError, "signature to match"):

            @custom_op(
                f"{TestCustomOp.test_ns}::blah3",
                "(Tensor x, *, Tensor w, Tensor z) -> Tensor",
            )
            def blah3(x, *, y, z):
                pass

        with self.assertRaisesRegex(ValueError, "signature to match"):

            @custom_op(
                f"{TestCustomOp.test_ns}::blah4",
                "(Tensor x, *, Tensor z, Tensor y) -> Tensor",
            )
            def blah4(x, *, y, z):
                pass

        with self.assertRaisesRegex(ValueError, "not supported"):

            @custom_op(f"{TestCustomOp.test_ns}::blah5", "(Tensor x) -> Tensor")
            def blah5(*args):
                pass

        with self.assertRaisesRegex(ValueError, "not supported"):

            @custom_op(
                f"{TestCustomOp.test_ns}::blah6", "(*, Tensor z, Tensor y) -> Tensor"
            )
            def blah6(**kwargs):
                pass

        with self.assertRaisesRegex(ValueError, "default arguments"):

            @custom_op(
                f"{TestCustomOp.test_ns}::blah7", "(Tensor x, *, Tensor y) -> Tensor"
            )
            def blah7(x=1, *, y):
                pass

        with self.assertRaisesRegex(ValueError, "default arguments"):

            @custom_op(
                f"{TestCustomOp.test_ns}::blah8", "(Tensor x, *, Tensor y) -> Tensor"
            )
            def blah8(x, *, y=1):
                pass

        # kwonly-arg works
        @custom_op(
            f"{TestCustomOp.test_ns}::blah9", "(Tensor x, *, Tensor y) -> Tensor"
        )
        def blah9(x, *, y):
            pass

    def test_infer_schema_no_return(self):
        with self.assertRaisesRegex(
            ValueError, "No return type annotation was provided. Please add one."
        ):

            @torch.library.custom_op("mylib::foo", mutates_args={})
            def foo(x: torch.Tensor, y: int):
                return x * y

    def test_infer_schema_supported(self):
        def a(x: Tensor) -> Tensor:
            return torch.empty([])

        self.assertExpectedInline(
            infer_schema(a, mutates_args=()), """(Tensor x) -> Tensor"""
        )

        def kwonly1(x: Tensor, *, y: int, z: float) -> Tensor:
            return torch.empty([])

        self.assertExpectedInline(
            infer_schema(kwonly1, mutates_args=()),
            """(Tensor x, *, SymInt y, float z) -> Tensor""",
        )

        def kwonly2(*, y: Tensor) -> Tensor:
            return torch.empty([])

        self.assertExpectedInline(
            infer_schema(kwonly2, mutates_args=()), """(*, Tensor y) -> Tensor"""
        )

        def b(
            x: Tensor,
            y: int,
            z: bool,
            a: float,
            b: torch.dtype,
            c: torch.device,
            d: torch.types.Number,
        ) -> Tuple[Tensor, int, float, bool]:
            return torch.empty([]), 1, 0.1, True

        self.assertExpectedInline(
            infer_schema(b, mutates_args=()),
            """(Tensor x, SymInt y, bool z, float a, ScalarType b, Device c, Scalar d) -> (Tensor, SymInt, float, bool)""",
        )

        def c(
            x: Tensor,
            y: Sequence[Tensor],
            z: Optional[Tensor],
            w: Sequence[Optional[Tensor]],
        ) -> List[Tensor]:
            return [torch.empty([])]

        self.assertExpectedInline(
            infer_schema(c, mutates_args=()),
            """(Tensor x, Tensor[] y, Tensor? z, Tensor?[] w) -> Tensor[]""",
        )

        def d(x: Tensor) -> Tuple[List[Tensor], Tensor]:
            return [torch.empty([])], torch.empty([])

        self.assertExpectedInline(
            infer_schema(d, mutates_args=()), """(Tensor x) -> (Tensor[], Tensor)"""
        )

        def d2(
            x: list[Tensor],
            y: Optional[list[Tensor]],
            z: List[Tensor],
            w: Optional[List[Tensor]],
            q: Optional[Sequence[Tensor]],
            r: list[Optional[Tensor]],
            s: Optional[list[Optional[Tensor]]],
        ) -> Tensor:
            return torch.empty([])

        self.assertExpectedInline(
            infer_schema(d2, mutates_args=()),
            """(Tensor[] x, Tensor[]? y, Tensor[] z, Tensor[]? w, Tensor[]? q, Tensor?[] r, Tensor?[]? s) -> Tensor""",
        )

        self.assertExpectedInline(
            infer_schema(d2, mutates_args={"y", "w", "s"}),
            """(Tensor[] x, Tensor(a1!)[]? y, Tensor[] z, Tensor(a3!)[]? w, Tensor[]? q, Tensor?[] r, Tensor(a6!)?[]? s) -> Tensor""",
        )

        def d3(x: Optional[list[Tensor]] = None) -> Tensor:
            return torch.empty([])

        self.assertExpectedInline(
            infer_schema(d3, mutates_args=()), """(Tensor[]? x=None) -> Tensor"""
        )

        def e() -> Tensor:
            return torch.empty([])

        self.assertExpectedInline(infer_schema(e, mutates_args=()), """() -> Tensor""")

        def f(x: Tensor) -> None:
            pass

        self.assertExpectedInline(
            infer_schema(f, mutates_args=()), """(Tensor x) -> ()"""
        )

        def g(
            x: Tensor, y: List[Tensor], z: List[Tensor], w: List[Optional[Tensor]]
        ) -> None:
            pass

        self.assertExpectedInline(
            infer_schema(g, mutates_args=()),
            """(Tensor x, Tensor[] y, Tensor[] z, Tensor?[] w) -> ()""",
        )

        self.assertExpectedInline(
            infer_schema(g, mutates_args={"x", "w", "z"}),
            """(Tensor(a0!) x, Tensor[] y, Tensor(a2!)[] z, Tensor(a3!)?[] w) -> ()""",
        )

        self.assertExpectedInline(
            infer_schema(g, mutates_args="unknown"),
            """(Tensor(a0!) x, Tensor(a1!)[] y, Tensor(a2!)[] z, Tensor(a3!)?[] w) -> ()""",
        )

        def h(
            x: Tensor,
            a: Optional[int] = None,
            b: float = 3.14,
            c: bool = True,
            d: int = 3,
            e: str = "foo",
            f: torch.dtype = torch.float,
            g: torch.dtype = torch.float32,
            h: torch.dtype = torch.int,
            i: torch.device = torch.device("cpu:0"),
            j: torch.device = "cpu",
        ) -> None:
            pass

        self.assertExpectedInline(
            infer_schema(h, mutates_args=()),
            (
                """(Tensor x, SymInt? a=None, float b=3.14, bool c=True, SymInt d=3, str e="foo", """
                """ScalarType f=float32, ScalarType g=float32, ScalarType h=int32, Device i="cpu:0", Device j="cpu") -> ()"""
            ),
        )

        def foo_impl(x: torch.Tensor) -> torch.Tensor:
            return x.sin()

        schema = torch.library.infer_schema(foo_impl, op_name="myop", mutates_args={})
        self.assertExpectedInline(schema, "myop(Tensor x) -> Tensor")

        def inplace_fn(x: torch.Tensor) -> torch.Tensor:
            return x

        schema = torch.library.infer_schema(
            inplace_fn,
            mutates_args={"x"},
            tags=torch.Tag.inplace,
        )
        self.assertExpectedInline(schema, "(Tensor(a0!) x) -> Tensor(a0!)")

        def out_fn(x: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
            return out

        schema = torch.library.infer_schema(
            out_fn,
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        self.assertExpectedInline(
            schema, "(Tensor x, *, Tensor(a1!) out) -> Tensor(a1!)"
        )

        # Ensure that a global in this file is properly found & evaluated.
        def stringy_fn(x: torch.Tensor) -> "MyList[torch.Tensor]":
            return [torch.randn_like(x)]

        schema = infer_schema(stringy_fn, mutates_args={})
        self.assertExpectedInline(schema, "(Tensor x) -> Tensor[]")

        # Make sure that substrings are evaluated properly.
        def substringy_fn(
            x: torch.Tensor,
        ) -> list["MyTensor"]:
            return [torch.randn_like(x)]

        schema = infer_schema(substringy_fn, mutates_args={})
        self.assertExpectedInline(schema, "(Tensor x) -> Tensor[]")

    def test_infer_schema_unsupported(self):
        with self.assertRaisesRegex(ValueError, "varargs"):

            def foo(*args):
                raise NotImplementedError

            infer_schema(foo, mutates_args=())

        with self.assertRaisesRegex(ValueError, "varkwargs"):

            def foo(**kwargs):
                raise NotImplementedError

            infer_schema(foo, mutates_args=())

        with self.assertRaisesRegex(ValueError, "must have a type annotation"):

            def foo(x):
                raise NotImplementedError

            infer_schema(foo, mutates_args=())

        with self.assertRaisesRegex(ValueError, "unsupported"):

            def foo(x: Tensor) -> Tuple[Tensor, ...]:
                raise NotImplementedError

            infer_schema(foo, mutates_args=())

        with self.assertRaisesRegex(ValueError, "can be mutated"):

            def foo(x: Tensor, y: int) -> Tensor:
                raise NotImplementedError

            infer_schema(foo, mutates_args={"y"})

        # Ensure that a global defined in infer_schema's file ISN'T found.
        with self.assertRaisesRegex(
            ValueError,
            r"Unsupported type annotation list\[_TestTensor\]\. It is not a type\.",
        ):

            def stringy_bad_type(
                x: torch.Tensor,
            ) -> "list[_TestTensor]":
                return [torch.randn_like(x)]

            self.assertTrue(hasattr(torch._library.infer_schema, "_TestTensor"))
            schema = infer_schema(stringy_bad_type, mutates_args={})

    def _generate_examples(self, typ):
        if typ is int:
            return [17]
        if typ is float:
            return [3.14]
        if typ is bool:
            return [True]
        if typ is str:
            return ["foo"]
        if torch.distributed.is_available():
            from torch.distributed.distributed_c10d import GroupName

            if typ is GroupName:
                return ["group"]
        if typ is torch.dtype:
            return [torch.float32]
        if typ is torch.device:
            return [torch.device("cpu")]
        if typ == torch.types.Number:
            return [2.718]
        if typ is torch.Tensor:
            return [torch.tensor(3)]
        if typ == Optional[torch.types.Number]:
            return [None, 2.718]
        origin = typing.get_origin(typ)
        if origin is Union:
            args = typing.get_args(typ)
            if not (
                len(args) == 2 and (args[0] is type(None) or args[1] is type(None))
            ):
                raise AssertionError(f"expected Optional type, got {args}")
            elt = args[0] if args[1] is type(None) else args[1]
            return self._generate_examples(elt) + [None]
        if origin is list:
            args = typing.get_args(typ)
            if len(args) != 1:
                raise AssertionError(f"expected list with 1 arg, got {len(args)}")
            elt = args[0]
            return [
                self._generate_examples(elt),
                self._generate_examples(elt),
                self._generate_examples(elt),
            ]
        if origin is collections.abc.Sequence:
            args = typing.get_args(typ)
            if len(args) != 1:
                raise AssertionError(f"expected Sequence with 1 arg, got {len(args)}")
            examples = self._generate_examples(args[0])
            return list(itertools.product(examples, examples)) + []
        raise NotImplementedError(
            f"testrunner cannot generate instanstance of type {typ}"
        )

    def test_supported_return_types_single_return(self):
        for typ in torch._library.infer_schema.SUPPORTED_RETURN_TYPES:
            for example in self._generate_examples(typ):
                try:

                    @custom_ops.custom_op(f"{self.test_ns}::foo")
                    def foo(x: Tensor) -> typ:
                        raise NotImplementedError

                    @custom_ops.impl(f"{self.test_ns}::foo")
                    def foo_impl(x: Tensor) -> typ:
                        return example

                    op = self.get_op(f"{self.test_ns}::foo")
                    result = op(torch.randn([]))
                    self.assertEqual(
                        result, example, msg=lambda msg: f"{msg}\n{typ} {example}"
                    )
                finally:
                    custom_ops._destroy(f"{self.test_ns}::foo")

    def test_supported_return_types_multi_return(self):
        for typ in torch._library.infer_schema.SUPPORTED_RETURN_TYPES:
            for example in self._generate_examples(typ):
                try:

                    @custom_ops.custom_op(f"{self.test_ns}::foo")
                    def foo(x: Tensor) -> Tuple[typ, typ]:
                        raise NotImplementedError

                    @custom_ops.impl(f"{self.test_ns}::foo")
                    def foo_impl(x: Tensor) -> Tuple[typ, typ]:
                        return (example, example)

                    op = self.get_op(f"{self.test_ns}::foo")
                    result = op(torch.randn([]))
                    expected = (example, example)
                    self.assertEqual(
                        result, expected, msg=lambda msg: f"{msg}\n{typ} {example}"
                    )
                finally:
                    custom_ops._destroy(f"{self.test_ns}::foo")

    def test_supported_param_types(self):
        for typ in torch._library.infer_schema.SUPPORTED_PARAM_TYPES:

            @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
            def foo(x: Tensor, y: typ) -> Tensor:
                raise NotImplementedError

            yeet = None

            @custom_ops.impl(f"{TestCustomOp.test_ns}::foo", device_types=["cpu"])
            def foo_cpu(x, y):
                nonlocal yeet
                yeet = y
                return x.clone()

            try:
                for example in self._generate_examples(typ):
                    op = self.get_op(f"{self.test_ns}::foo")
                    op(torch.randn([]), example)
                    self.assertEqual(
                        yeet, example, msg=lambda msg: f"{msg}\n{typ} {example}"
                    )
                    yeet = None
            finally:
                custom_ops._destroy(f"{TestCustomOp.test_ns}::foo")

    def test_sequences(self):
        # Sequence[int] gets automagically turned into int[] in the schema.
        # This test checks that we actually do support arbitrary sequence types.
        class MySequence(collections.abc.Sequence):
            def __init__(self) -> None:
                self._container = [1, 2, 3]

            def __getitem__(self, idx):
                return self._container[idx]

            def __len__(self):
                return len(self._container)

        @custom_ops.custom_op(f"{self.test_ns}::foo")
        def foo(x: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
            raise NotImplementedError

        called = 0

        @custom_ops.impl(f"{self.test_ns}::foo", device_types="cpu")
        def foo_cpu(x, sizes):
            nonlocal called
            called += 1
            # Dispatcher will normalize the sequence type into a List
            self.assertEqual(sizes, [1, 2, 3])
            return x.clone()

        x = torch.randn([])
        seq = MySequence()
        op = self.get_op(f"{self.test_ns}::foo")
        op(x, seq)
        self.assertEqual(called, 1)

    def test_unsupported_param_types(self):
        # Not comprehensive (it doesn't need to be), just a check that our mechanism works
        with self.assertRaisesRegex(ValueError, "unsupported type"):

            @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
            def foo(x: Tensor, y: List[Optional[int]]) -> Tensor:
                raise NotImplementedError

            del foo

        with self.assertRaisesRegex(ValueError, "unsupported type"):
            # int[N] in Dispatcher is a bit wild, so we don't try to support it.
            @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
            def foo(x: Tensor, y: Tuple[int, int]) -> Tensor:
                raise NotImplementedError

            del foo

        with self.assertRaisesRegex(ValueError, r"For example, list\[int\]"):
            # test that we propose a correct and supported type.
            @torch.library.custom_op(f"{TestCustomOp.test_ns}::foo", mutates_args={})
            def foo(x: Tensor, y: Tuple[int, int]) -> Tensor:
                raise NotImplementedError

            del foo

        with self.assertRaises(ValueError) as cm:

            @torch.library.custom_op(f"{TestCustomOp.test_ns}::foo", mutates_args={})
            def foo(x: Tensor, y: Tuple[int, float]) -> Tensor:
                raise NotImplementedError

            del foo

            self.assertNotIn("example", str(cm.exception), "")

        with self.assertRaisesRegex(ValueError, "unsupported type"):

            @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
            def foo(x: Tensor, y: Callable) -> Tensor:
                raise NotImplementedError

            del foo

        # Define a named tuple for a Point with x and y coordinates
        Point = collections.namedtuple("Point", ["x", "y"])
        with self.assertRaisesRegex(ValueError, "unsupported type"):

            @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
            def foo(x: Tensor, y: Point) -> Tensor:
                raise NotImplementedError

            del foo

    def test_supported_schemas(self):
        # All of these should already be tested by PyTorch codegen
        # (we share the same mechanism), but here's a sanity check.
        schemas = [
            "(Tensor x) -> Tensor",
            "(Tensor x) -> Tensor y",
            "(Tensor[] x) -> Tensor y",
            "(Tensor x) -> (Tensor, Tensor)",
            "(Tensor x) -> (Tensor y, Tensor z)",
            "(Tensor x) -> (Tensor y, Tensor z)",
        ]
        other_schemas = [
            "(Tensor x, Tensor w) -> (Tensor y, Tensor z)",
            "(Tensor x, Tensor w) -> (Tensor, Tensor)",
            "(Tensor x, Tensor w) -> Tensor",
            "(Tensor? x, Tensor w) -> Tensor",
            "(Tensor? x, Tensor[] w) -> Tensor",
            "(Tensor x, int[] w) -> Tensor",
            "(Tensor x, SymInt[] w) -> Tensor",
            "(Tensor x, Scalar w) -> Tensor",
            "(Tensor x, float w) -> Tensor",
            "(Tensor x, float? w) -> Tensor",
            "(Tensor x, bool[] w) -> Tensor",
        ]

        for schema in schemas:
            custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo", schema)
            custom_ops._destroy(f"{TestCustomOp.test_ns}::foo")
        for schema in other_schemas:
            custom_ops.custom_op(f"{TestCustomOp.test_ns}::bar", schema)
            custom_ops._destroy(f"{TestCustomOp.test_ns}::bar")

    def test_reserved_ns(self):
        from torch._custom_op.impl import RESERVED_NS

        for ns in RESERVED_NS:
            with self.assertRaisesRegex(ValueError, "is a reserved namespace"):
                custom_ops.custom_op(f"{ns}::foo", "(Tensor x) -> Tensor")

            with self.assertRaisesRegex(ValueError, "is a reserved namespace"):

                @custom_ops.custom_op(f"{ns}::foo2")
                def foo2(x: torch.Tensor) -> torch.Tensor:
                    raise NotImplementedError

    def test_private_ctor(self):
        with self.assertRaisesRegex(RuntimeError, "CustomOp constructor is private"):
            CustomOp(None, None, None, None, None)

    def test_lifetime(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        custom_op = torch._custom_op.impl.get_op(f"{TestCustomOp.test_ns}::foo")

        # We can't define an op multiple times,
        with self.assertRaisesRegex(RuntimeError, "multiple times"):

            @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
            def foo(x: torch.Tensor) -> torch.Tensor:
                raise NotImplementedError

        # Unless we delete the original op.
        custom_ops._destroy(f"{TestCustomOp.test_ns}::foo")

        # Smoke test
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        custom_ops._destroy(f"{TestCustomOp.test_ns}::foo")

    def test_autograd_notimplemented(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        x = torch.randn(3, requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        with self.assertRaisesRegex(RuntimeError, "Autograd has not been implemented"):
            op(x)
        custom_ops._destroy(f"{TestCustomOp.test_ns}::foo")
        del foo

        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: Sequence[torch.Tensor]) -> torch.Tensor:
            raise NotImplementedError

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3)
        op = self.get_op(f"{self.test_ns}::foo")
        with self.assertRaisesRegex(RuntimeError, "Autograd has not been implemented"):
            op([y, x])
        custom_ops._destroy(f"{TestCustomOp.test_ns}::foo")
        del foo

        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3)
        op = self.get_op(f"{self.test_ns}::foo")
        with self.assertRaisesRegex(RuntimeError, "Autograd has not been implemented"):
            op(y, x)
        custom_ops._destroy(f"{TestCustomOp.test_ns}::foo")

    def test_autograd_notimplemented_gradmode(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x, y):
            return x * y

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3)
        op = self.get_op(f"{self.test_ns}::foo")
        with torch.no_grad():
            # Shouldn't raise, because we are in no_grad
            op(y, x)

    def test_impl_cpu(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo", device_types="cpu")
        def foo_cpu(x):
            return x.sin()

        x = torch.randn(3)
        op = self.get_op(f"{self.test_ns}::foo")
        result = op(x)
        self.assertEqual(result, foo_cpu(x))

    def test_impl_invalid_devices(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        def foo_impl(x):
            return x.sin()

        from torch._custom_op.impl import SUPPORTED_DEVICE_TYPE_TO_KEY

        for device_type in SUPPORTED_DEVICE_TYPE_TO_KEY:
            # Smoke test: should not raise error
            custom_ops.impl(f"{TestCustomOp.test_ns}::foo", device_types=device_type)(
                foo_impl
            )

        # Not supported by this API: we can either support them in the future
        # or provide some other CustomOp.def_* function. This depends on how
        # common the use cases are.
        for invalid_type in ["hip", "xla", "mkldnn", ["cpu", "hip"]]:
            with self.assertRaisesRegex(ValueError, "we only support device_type"):
                custom_ops.impl(
                    f"{TestCustomOp.test_ns}::foo", device_types=invalid_type
                )(foo_impl)

    def test_backward_partially_registered(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x):
            return x.sin()

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return grad * saved.cos()

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        with self.assertRaisesRegex(
            RuntimeError, "unable to find a 'save_for_backward'"
        ):
            y = op(x)
            y.backward()

    def test_save_for_backward_inputs_are_namedtuple(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x):
            return x.sin()

        hit = 0

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            nonlocal hit
            hit += 1
            self.assertTrue(isinstance(inputs, tuple))
            self.assertEqual(list(inputs._asdict().keys()), ["x"])
            return inputs.x

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"x": grad * saved.cos()}

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(x)
        self.assertEqual(hit, 1)
        y.backward()
        self.assertEqual(hit, 1)

    def test_backward_returns_dict(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x):
            return x.sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.x

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return grad * saved.cos()

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(x)
        with self.assertRaisesRegex(RuntimeError, "to be a dict"):
            y.backward()

    def test_backward_dict_invalid_keys(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x):
            return x.sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.x

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"x": grad * saved.cos(), "y": None}

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(x)
        with self.assertRaisesRegex(RuntimeError, "to have keys {'x'}"):
            y.backward()

    def test_backward_dict_grad_for_nontensor(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor, dim: int) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x, dim):
            return x.sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.x

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"x": grad * saved.cos(), "dim": None}

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(x, 32)
        with self.assertRaisesRegex(RuntimeError, "non-Tensor-like types"):
            y.backward()

    def test_backward_dict_requires_keys_for_input_tensors(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x, y):
            return x.sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.x

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"x": grad * saved.cos()}

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(x, x)
        with self.assertRaisesRegex(RuntimeError, r"to have keys {.*'y'.*}"):
            y.backward()

    def test_backward_dict_requires_keys_for_input_optional_tensors(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor, y: Optional[torch.Tensor]) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x, y):
            return x.sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.x

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"x": grad * saved.cos()}

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(x, None)
        with self.assertRaisesRegex(RuntimeError, r"to have keys {.*'y'.*}"):
            y.backward()

    def test_backward_grads_are_tensor_or_none(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x):
            return x.sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.x

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"x": (grad * saved.cos(),)}

        x = torch.randn([], requires_grad=True)
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(x)
        with self.assertRaisesRegex(RuntimeError, "either None or a Tensor"):
            y.backward()

    def test_backward_tensorlist_input_requires_list_grads_with_same_numel(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(xs: Sequence[torch.Tensor]) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(xs):
            return xs[0].sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.xs[0]

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"xs": [grad * saved.cos(), None]}

        xs = [torch.randn([], requires_grad=True) for _ in range(3)]
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(xs)
        with self.assertRaisesRegex(RuntimeError, "3 gradients but got 2"):
            y.backward()

    def test_backward_tensorlist_input_requires_list_grads_none_or_Tensor(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(xs: Sequence[torch.Tensor]) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(xs):
            return xs[0].sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.xs[0]

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"xs": [grad * saved.cos(), None, (None,)]}

        xs = [torch.randn([], requires_grad=True) for _ in range(3)]
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(xs)
        with self.assertRaisesRegex(RuntimeError, "None or Tensor"):
            y.backward()

    def test_backward_tensorlist_input_requires_list_grads(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(xs: Sequence[torch.Tensor]) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(xs):
            return xs[0].sin()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return inputs.xs[0]

        @custom_ops.impl_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_backward(ctx, saved, grad):
            return {"xs": None}

        xs = [torch.randn([], requires_grad=True) for _ in range(3)]
        op = self.get_op(f"{self.test_ns}::foo")
        y = op(xs)
        with self.assertRaisesRegex(RuntimeError, "list of gradients"):
            y.backward()

    def test_backward_output_differentiability_type(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(xs: Sequence[torch.Tensor]) -> torch.Tensor:
            raise NotImplementedError

        with self.assertRaisesRegex(RuntimeError, "output_differentiability"):

            @custom_ops.impl_backward(
                f"{TestCustomOp.test_ns}::foo", output_differentiability=True
            )
            def foo_backward(ctx, saved, grad):
                return {"xs": None}

    def test_backward_output_differentiability_numel(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(xs: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
            raise NotImplementedError

        with self.assertRaisesRegex(RuntimeError, "output_differentiability"):

            @custom_ops.impl_backward(
                f"{TestCustomOp.test_ns}::foo", output_differentiability=[True]
            )
            def foo_backward(ctx, saved, grad):
                return {"xs": None}

    def test_backward_output_differentiability_tensorlist(self):
        @custom_ops.custom_op(f"{self.test_ns}::foo")
        def foo(x: Tensor) -> Tuple[List[Tensor], Tensor]:
            raise NotImplementedError

        @custom_ops.impl(f"{self.test_ns}::foo")
        def foo_impl(x):
            return [x.clone(), x.clone()], x.clone()

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return []

        @custom_ops.impl_backward(
            f"{TestCustomOp.test_ns}::foo", output_differentiability=[False, True]
        )
        def foo_backward(ctx, saved, grad_lst, grad):
            return {"x": grad}

        op = self.get_op(f"{self.test_ns}::foo")
        x = torch.randn(3, requires_grad=True)
        [a, b], c = op(x)
        self.assertFalse(a.requires_grad)
        self.assertFalse(b.requires_grad)
        self.assertTrue(c.requires_grad)

    def test_backward_output_differentiability_non_tensor(self):
        @custom_ops.custom_op(f"{self.test_ns}::foo")
        def foo(x: Tensor) -> Tuple[Tensor, int]:
            raise NotImplementedError

        @custom_ops.impl(f"{self.test_ns}::foo")
        def foo_impl(x):
            return x.clone(), 3

        @custom_ops.impl_save_for_backward(f"{TestCustomOp.test_ns}::foo")
        def foo_save_for_backward(inputs, output):
            return []

        @custom_ops.impl_backward(
            f"{TestCustomOp.test_ns}::foo", output_differentiability=[True, True]
        )
        def foo_backward(ctx, saved, grad0, grad1):
            return {"x": grad0}

        op = self.get_op(f"{self.test_ns}::foo")
        x = torch.randn(3, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "is not a Tensor"):
            op(x)

    @skipIfXpu(msg="Deprecated torch.custom_ops API")
    @unittest.skipIf(not TEST_CUDA and not TEST_XPU, "requires CUDA or XPU")
    def test_impl_separate(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo", device_types="cpu")
        def foo_cpu(x):
            return x.sin()

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo", device_types=device_type)
        def foo_cuda(x):
            return x.cos()

        x = torch.randn(3)
        op = self.get_op(f"{self.test_ns}::foo")
        result = op(x)
        self.assertEqual(result, foo_cpu(x))

        x_cuda = x.to(device_type)
        op = self.get_op(f"{self.test_ns}::foo")
        result = op(x_cuda)
        self.assertEqual(result, foo_cuda(x_cuda))

    @skipIfXpu(msg="Deprecated torch.custom_ops API")
    @unittest.skipIf(not TEST_CUDA and not TEST_XPU, "requires CUDA or XPU")
    def test_impl_multiple(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @custom_ops.impl(f"{TestCustomOp.test_ns}::foo")
        def foo_impl(x):
            return x.cos()

        op = self.get_op(f"{self.test_ns}::foo")
        x = torch.randn(3)
        result = op(x)
        self.assertEqual(result, foo_impl(x))

        x_cuda = x.to(device_type)
        result = op(x_cuda)
        self.assertEqual(result, foo_impl(x_cuda))

    def test_impl_abstract_overload(self):
        lib = self.lib()
        lib.define("sin.blah(Tensor x) -> Tensor")

        torch.library.register_fake(
            f"{self.test_ns}::sin.blah", torch.empty_like, lib=lib
        )

        op = self.ns().sin.blah
        x = torch.randn(3, device="meta")
        op(x)

    def test_impl_meta(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor, dim: int) -> torch.Tensor:
            raise NotImplementedError

        @torch.library.register_fake(f"{TestCustomOp.test_ns}::foo", lib=self.lib())
        def foo_meta(x, dim):
            output_shape = list(x.shape)
            del output_shape[dim]
            return x.new_empty(output_shape)

        x = torch.randn(2, 3, device="meta")
        op = self.get_op(f"{self.test_ns}::foo")
        result = op(x, 1)
        self.assertEqual(result.shape, foo_meta(x, 1).shape)

    def test_duplicate_impl(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor, dim: int) -> torch.Tensor:
            raise NotImplementedError

        @torch.library.register_fake(f"{TestCustomOp.test_ns}::foo", lib=self.lib())
        def foo_meta(x, dim):
            output_shape = list(x.shape)
            del output_shape[dim]
            return x.new_empty(output_shape)

        with self.assertRaisesRegex(RuntimeError, r"test_custom_ops.py:\d+"):

            @torch.library.register_fake(
                f"{TestCustomOp.test_ns}::foo", lib=self.lib(), allow_override=False
            )
            def foo_meta2(x, dim):
                output_shape = list(x.shape)
                del output_shape[dim]
                return x.new_empty(output_shape)

    def test_new_data_dependent_symint(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @torch.library.register_fake(f"{TestCustomOp.test_ns}::foo", lib=self.lib())
        def foo_meta(x):
            ctx = torch.library.get_ctx()
            r = ctx.new_dynamic_size(min=1)
            with self.assertRaisesRegex(ValueError, "greater than or equal to 0"):
                ctx.new_dynamic_size(min=-1)
            with self.assertRaisesRegex(ValueError, "SymInt"):
                ctx.new_dynamic_size(max=x.numel())
            # NB: You must return dynamic sizes!
            return x.new_empty(r)

        x = torch.randn(2, 3, device="cpu")
        op = self.get_op(f"{self.test_ns}::foo")
        make_fx(op, tracing_mode="symbolic")(x)

    def test_meta_for_data_dependent_shape_operation(self):
        x = torch.randn(10, device="meta")
        with self.assertRaisesRegex(RuntimeError, "data-dependent shape"):
            numpy_nonzero(x)

    def test_basic_make_fx(self):
        # More serious tests are in our CustomOp opinfo db,
        # this one is just a sanity check.
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        @torch.library.register_fake(f"{TestCustomOp.test_ns}::foo", lib=self.lib())
        def foo_meta(x):
            return x.sum()

        x = torch.randn(3)
        op = self.get_op(f"{self.test_ns}::foo")
        gm = make_fx(op, tracing_mode="symbolic")(x)
        self.assertTrue(f"{TestCustomOp.test_ns}.foo" in gm.code)

    def test_not_implemented_error(self):
        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::foo")
        def foo(x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError

        x = torch.randn(3)
        op = self.get_op(f"{self.test_ns}::foo")
        with self.assertRaisesRegex(NotImplementedError, "cpu impl registered"):
            op(x)

        x = torch.randn(3, device="meta")
        with self.assertRaisesRegex(NotImplementedError, "no fake impl or Meta kernel"):
            op(x)

        @custom_ops.custom_op(f"{TestCustomOp.test_ns}::bar")
        def bar(sizes: Sequence[int]) -> torch.Tensor:
            raise NotImplementedError

        op = self.get_op(f"{self.test_ns}::bar")
        with self.assertRaisesRegex(NotImplementedError, "no Tensor inputs"):
            op((1, 2, 3))

    def test_data_dependent_basic(self):
        x = torch.randn(5, 5)
        gm = make_fx(numpy_nonzero, tracing_mode="symbolic")(x)
        self.assertTrue("nonzero" in gm.code)

    def test_data_dependent_fake_tracing(self):
        x = torch.randn(5, 5)
        # We've updated to attempt to use unbacked symints even for fake
        # tracing
        make_fx(numpy_nonzero, tracing_mode="fake")(x)

    def test_symints(self):
        def f(x):
            return torch.ops._torch_testing.numpy_view_copy(x, x.shape)

        x = torch.randn(2, 3, 4)
        gm = make_fx(f, tracing_mode="symbolic")(x)
        result = gm(x)
        self.assertEqual(result, f(x))
        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, x_1):
    sym_size_int = torch.ops.aten.sym_size.int(x_1, 0)
    sym_size_int_1 = torch.ops.aten.sym_size.int(x_1, 1)
    sym_size_int_2 = torch.ops.aten.sym_size.int(x_1, 2)
    numpy_view_copy = torch.ops._torch_testing.numpy_view_copy.default(x_1, [sym_size_int, sym_size_int_1, sym_size_int_2]);  x_1 = sym_size_int = sym_size_int_1 = sym_size_int_2 = None
    return numpy_view_copy""",
        )

    def test_data_dependent_compile(self):
        import torch._dynamo.testing
        from torch._dynamo.utils import counters

        counters.clear()
        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt)
        def f(x):
            return numpy_nonzero(x.clone()).clone()

        f(torch.randn(10))

        self.assertEqual(len(counters["graph_break"]), 1)
        self.assertEqual(next(iter(counters["graph_break"].values())), 1)
        self.assertExpectedInline(
            next(iter(counters["graph_break"].keys())).replace(";", "\n"),
            """\
Dynamic shape operator
  Explanation: Operator `_torch_testing.numpy_nonzero.default`'s output shape depends on input Tensor data.
  Hint: Enable tracing of dynamic shape operators with `torch._dynamo.config.capture_dynamic_output_shape_ops = True`

  Developer debug context: _torch_testing.numpy_nonzero.default

 For more details about this graph break, please visit: https://meta-pytorch.github.io/compile-graph-break-site/gb/gb0036.html""",
        )

    # pre-existing problem: torch.compile(dynamic=True) will, by default,
    # graph break on data-dependent operations. Eventually we'll make it so
    # that it never graph breaks on data-dependent operations.
    @unittest.expectedFailure
    def test_data_dependent_nms_dynamic_compile(self):
        import torch._dynamo.testing
        from torch._dynamo.utils import counters

        counters.clear()
        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, dynamic=True)
        def f(x, s, i):
            return torch.ops._torch_testing.numpy_nms(x.clone(), s, i).clone()

        f(torch.randn(20, 4), torch.randn(20), 0.1)

        self.assertEqual(len(counters["graph_break"]), 0)

    def test_impl_on_existing_op(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"

        @torch._custom_ops.impl(qualname)
        def foo_impl(x):
            return x.sin()

        op = self.get_op(qualname)
        x = torch.randn(3)
        result = op(x)
        self.assertEqual(result, x.sin())

    @parametrize(
        "key", ["CPU", "CUDA", "CompositeImplicitAutograd", "CompositeExplicitAutograd"]
    )
    def test_impl_on_existing_op_with_cpu_registration(self, key):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"

        def foo_impl(x):
            return x.sin()

        lib.impl("foo", foo_impl, key)
        op = self.get_op(qualname)

        with self.assertRaisesRegex(RuntimeError, "already has an implementation"):
            custom_ops.impl(qualname, func=foo_impl)

    @parametrize("active", [False, True])
    @parametrize("not_implemented", [False, True])
    def test_abstract_impl_on_existing_op(self, active, not_implemented):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"
        mode = FakeTensorMode()
        calls = 0

        @torch.library.register_fake(qualname, lib=self.lib())
        def foo_impl(x):
            nonlocal calls
            calls += 1
            self.assertIs(torch._guards.active_fake_mode(), mode)
            self.assertIs(torch.library.get_ctx()._fake_mode, mode)
            if not_implemented:
                return NotImplemented
            return x.sin()

        op = self.get_op(qualname)
        with mode:
            x = torch.randn(3)
        with mode if active else contextlib.nullcontext():
            if not_implemented:
                with self.assertRaisesRegex(RuntimeError, "returned NotImplemented"):
                    op(x)
            else:
                result = op(x)
                self.assertEqual(result.shape, x.shape)
                self.assertEqual(result.stride(), x.stride())
                self.assertEqual(result.dtype, x.dtype)
                self.assertEqual(result.device, x.device)
                self.assertIs(
                    torch._subclasses.fake_tensor.maybe_get_fake_mode(result), mode
                )
            self.assertIs(torch._guards.active_fake_mode(), mode if active else None)
        self.assertEqual(calls, 1)

    def test_register_fake_before_define(self):
        qualname = f"{self.test_ns}::foo"
        # An impl without a schema makes the op known to the dispatcher but not
        # to torch.ops (e.g. a C++ TORCH_LIBRARY_IMPL whose def loads later).
        self.lib().impl("foo", lambda x: x.sin(), "CPU")

        @torch.library.register_fake(qualname, lib=self.lib())
        def foo_impl(x):
            return x.sin()

        self.lib().define("foo(Tensor x) -> Tensor")
        op = self.get_op(qualname)
        with torch._subclasses.FakeTensorMode():
            x = torch.randn(3)
            self.assertEqual(op(x).shape, x.shape)

    def test_abstract_impl_on_existing_op_with_meta(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"

        def foo_impl(x):
            return x.sin()

        lib.impl("foo", foo_impl, "Meta")
        op = self.get_op(qualname)

        with self.assertRaisesRegex(RuntimeError, r"already has .*Meta implementation"):
            torch.library.register_fake(
                qualname, foo_impl, lib=self.lib(), allow_override=False
            )

    def test_abstract_impl_on_existing_op_with_CompositeImplicitAutograd(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"

        def foo_impl(x):
            return x.sin()

        lib.impl("foo", foo_impl, "CompositeImplicitAutograd")
        op = self.get_op(qualname)

        with self.assertRaisesRegex(RuntimeError, "CompositeImplicitAutograd"):
            torch.library.register_fake(qualname, foo_impl, lib=self.lib())

    def test_register_fake_does_not_leak_on_failure(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"

        def foo_impl(x):
            return x.sin()

        # CompositeImplicitAutograd kernel makes lib.impl(..., "Meta", ...)
        # inside FakeImplHolder.register raise *after* the kernel has been
        # appended to the holder's singleton kernel list.
        lib.impl("foo", foo_impl, "CompositeImplicitAutograd")

        entry = torch._library.simple_registry.singleton.find(qualname)
        self.assertEqual(len(entry.fake_impl.kernels), 0)

        # allow_override=True bypasses the early guard and exercises the
        # exception-safety path in FakeImplHolder.register.
        with self.assertRaisesRegex(RuntimeError, "CompositeImplicitAutograd"):
            torch.library.register_fake(
                qualname, foo_impl, lib=self.lib(), allow_override=True
            )

        # The failed registration must not leave a dangling kernel in the
        # process-wide FakeImplHolder; otherwise teardown leaks it and
        # corrupts subsequent register_fake() calls for the same qualname.
        self.assertEqual(len(entry.fake_impl.kernels), 0)

    def test_abstract_impl_on_existing_op_with_CompositeExplicitAutograd(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"

        def foo_impl(x):
            return x.sin()

        lib.impl("foo", foo_impl, "CompositeExplicitAutograd")
        op = self.get_op(qualname)

        torch.library.register_fake(qualname, lambda x: x.sum(), lib=self.lib())
        with torch._subclasses.FakeTensorMode():
            x = torch.randn(10)
            result = op(x)
            self.assertEqual(result.shape, ())

    def _test_backward_impl_raises(self, qualname, err_regex):
        with self.assertRaisesRegex(RuntimeError, err_regex):

            @custom_ops.impl_save_for_backward(qualname)
            def foo2(x):
                return

        with self.assertRaisesRegex(RuntimeError, err_regex):

            @custom_ops.impl_backward(qualname)
            def foo3(x):
                return

    def test_backward_impl_on_existing_op_incorrect_schema_views(self):
        lib = self.lib()
        lib.define("foo(Tensor(a) x) -> Tensor(a)")
        qualname = f"{self.test_ns}::foo"
        self._test_backward_impl_raises(qualname, "operator that returns views")

    def test_backward_impl_on_existing_op_incorrect_schema_mutable(self):
        lib = self.lib()
        lib.define("foo(Tensor(a!) x) -> Tensor")
        qualname = f"{self.test_ns}::foo"
        self._test_backward_impl_raises(qualname, "non-functional")

    def test_backward_impl_on_existing_op_incorrect_schema_no_output(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> ()")
        qualname = f"{self.test_ns}::foo"
        self._test_backward_impl_raises(qualname, "no returns")

    def test_backward_impl_on_existing_op_CompositeImplicitAutograd(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"
        lib.impl("foo", lambda x: x.sin().cos(), "CompositeImplicitAutograd")
        self._test_backward_impl_raises(qualname, "CompositeImplicitAutograd")

    @parametrize("key", ["Autograd", "AutogradCPU", "AutogradCUDA"])
    def test_backward_impl_on_existing_op_with_key(self, key):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"
        lib.impl("foo", lambda x: x.sin().cos(), key)
        self._test_backward_impl_raises(qualname, key)

    def test_is_functional_schema(self):
        tests = {
            "foo(Tensor x) -> Tensor": True,
            "foo(Tensor(a) x) -> Tensor": True,
            "foo(Tensor(a!) x) -> Tensor": False,
            "foo(Tensor(a) x) -> Tensor(a)": False,
            "foo(Tensor x) -> ()": False,
        }
        for schema_str, expected in tests.items():
            res = torch._library.utils.is_functional_schema(schema_str)
            self.assertEqual(res, expected)

            from torchgen.model import FunctionSchema

            schema = FunctionSchema.parse(schema_str)
            res = torch._library.utils.is_functional_schema(schema)
            self.assertEqual(res, expected)

            schema = torch._C.parse_schema(schema_str)
            res = torch._library.utils.is_functional_schema(schema)
            self.assertEqual(res, expected)

    def test_incorrect_schema_types(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            with self.assertRaisesRegex(RuntimeError, "unknown type specifier"):
                lib.define("foo12(Tensor a) -> asdfasdf")
            with self.assertRaisesRegex(RuntimeError, "unknown type specifier"):
                lib.define("foo12(asdf a) -> Tensor")
            with self.assertRaisesRegex(RuntimeError, "Use `SymInt` or `int`"):
                lib.define("foo12(int64_t a) -> Tensor")
            with self.assertRaisesRegex(RuntimeError, "Use `float`"):
                lib.define("foo12(double a) -> Tensor")
            with self.assertRaisesRegex(RuntimeError, "unknown type specifier"):
                lib.define("foo12(PyObject a) -> Tensor")
            type_name = "torch.testing.OpaqueObjectForCustomOpsTest"
            if torch._C._is_opaque_type_registered(type_name):
                torch._C._unregister_opaque_type(type_name)
            torch._C._register_opaque_type(type_name)
            try:
                lib.define(f"foo12({type_name} a) -> Tensor")
            finally:
                torch._C._unregister_opaque_type(type_name)

    def test_is_tensorlist_like_type(self):
        tensorlists = [
            # Tensor[]
            torch.ops.aten.where.default._schema.returns[0].type,
            # Tensor?[]
            torch.ops.aten.index.Tensor._schema.arguments[1].type,
            # Tensor[]?
            torch._C.parse_schema("foo(Tensor[]? x) -> ()").arguments[0].type,
            # Tensor?[]?
            torch._C.parse_schema("foo(Tensor?[]? x) -> ()").arguments[0].type,
        ]
        non_tensorlists = [
            # Tensor
            torch.ops.aten.sin.default._schema.arguments[0].type,
            # IntList
            torch.ops.aten.sum.dim_IntList._schema.arguments[1].type,
        ]
        for a in tensorlists:
            self.assertTrue(torch._library.utils.is_tensorlist_like_type(a))
        for a in non_tensorlists:
            self.assertFalse(torch._library.utils.is_tensorlist_like_type(a))

    def test_is_supported_custom_op_schema_type(self):
        for schema_str in (
            "foo(Tensor x) -> Tensor",
            "foo(Tensor? x) -> Tensor?",
            "foo(Tensor[] x) -> Tensor[]",
            "foo(Tensor?[] x) -> Tensor?[]",
            "foo(Tensor[]? x) -> Tensor",
            "foo(Tensor?[]? x) -> Tensor",
            "foo(Tensor[2] x) -> (Tensor, Tensor[])",
            "foo(Tensor(a!) x, Tensor(b!)[] y, Tensor(c!)?[] z) -> Tensor(a!)",
            "foo(int a, float? b, bool[] c, str d, Scalar e, Device? f, SymInt[] g) -> int",
            # Return types are not inspected by DispatchKeyExtractor and must not warn.
            "foo(Tensor x) -> Tensor[][]",
            "foo(Tensor x) -> (Tensor a, Tensor[][] b)",
            "foo(Tensor x) -> Tensor[]?",
            "foo(Tensor x) -> ((Tensor, Tensor))",
            "foo(Tensor[][] x, Tensor[] anchor) -> Tensor",
            "foo(Dict(str, Tensor) x, Tensor? anchor=None) -> Tensor",
            "foo(Dict(str, Tensor) x, Tensor[]? anchor=None) -> Tensor",
        ):
            parsed = torch._C.parse_schema(schema_str)
            self.assertEqual(
                torch._library.utils.find_unsupported_custom_op_schema_types(parsed),
                [],
            )

        for schema_str, expected in (
            (
                "foo(Tensor[][][][] x) -> Tensor",
                [("argument 'x'", "Tensor[][][][]")],
            ),
            ("foo(Tensor[][] x) -> Tensor", [("argument 'x'", "Tensor[][]")]),
            (
                "foo(Tensor[][] x, Tensor?[]? ignored=None) -> Tensor",
                [("argument 'x'", "Tensor[][]")],
            ),
            (
                "foo(Dict(str, Tensor) x) -> Tensor",
                [("argument 'x'", "Dict(str, Tensor)")],
            ),
            (
                "foo((Tensor, Tensor) x) -> Tensor",
                [("argument 'x'", "(Tensor, Tensor)")],
            ),
            (
                "foo((Tensor, int)? x) -> Tensor",
                [("argument 'x'", "(Tensor, int)?")],
            ),
            (
                "foo(Union(Tensor, int) x) -> Tensor",
                [("argument 'x'", "Union(Tensor, int)")],
            ),
            (
                "foo((Tensor, Scalar) x) -> Tensor",
                [("argument 'x'", "(Tensor, Scalar)")],
            ),
            (
                "foo(Future(Tensor[]) x) -> Tensor",
                [("argument 'x'", "Future(Tensor[])")],
            ),
        ):
            self.assertEqual(
                torch._library.utils.find_unsupported_custom_op_schema_types(
                    schema_str
                ),
                expected,
            )

    def test_define_warns_for_unsupported_tensor_schema_types(self):
        cases = (
            (
                "op_4d",
                "op_4d(Tensor[][][][] x) -> Tensor",
                "Tensor[][][][]",
                "flatten nested tensor lists",
            ),
            (
                "op_2d",
                "op_2d(Tensor[][] x) -> Tensor",
                "Tensor[][]",
                "flatten nested tensor lists",
            ),
            (
                "op_dict",
                "op_dict(Dict(str, Tensor) x) -> Tensor",
                "Dict(str, Tensor)",
                "pass tensor dicts",
            ),
            (
                "op_tuple",
                "op_tuple((Tensor, Tensor) x) -> Tensor",
                "(Tensor, Tensor)",
                "unpack tensor tuples",
            ),
            (
                "op_union",
                "op_union(Union(Tensor, int) x) -> Tensor",
                "Union(Tensor, int)",
                "split Union types containing Tensor",
            ),
            (
                "op_overload",
                "op_overload.bar(Tensor[][] x) -> Tensor",
                f"'{self.test_ns}::op_overload.bar'",
                "ignores dispatch keys",
            ),
        )
        with torch.library._scoped_library(self.test_ns, "FRAGMENT") as lib:
            for op_name, schema_str, expected_type, expected_hint in cases:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", FutureWarning)
                    lib.define(schema_str)
                fws = [w for w in caught if issubclass(w.category, FutureWarning)]
                self.assertEqual(len(fws), 1)
                msg = str(fws[0].message)
                self.assertIn(expected_type, msg)
                self.assertIn(expected_hint, msg)
                self.assertIn("ignores dispatch keys", msg)
                self.assertIn(
                    "No input in this schema can supply tensor dispatch keys", msg
                )
                self.assertNotIn("will be removed", msg)
                self.assertTrue(hasattr(getattr(torch.ops, self.test_ns), op_name))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FutureWarning)
                lib.define("op_multi(Tensor[][] x, Dict(str, Tensor) y) -> Tensor[][]")
            fws = [w for w in caught if issubclass(w.category, FutureWarning)]
            self.assertEqual(len(fws), 1)
            msg = str(fws[0].message)
            self.assertIn("argument 'x' (Tensor[][])", msg)
            self.assertIn("argument 'y' (Dict(str, Tensor))", msg)
            self.assertIn("flatten nested tensor lists", msg)
            self.assertIn("pass tensor dicts", msg)
            self.assertNotIn("return", msg)

    def test_define_does_not_warn_for_supported_schema_types(self):
        schemas = [
            "ok_tensor(Tensor x) -> Tensor",
            "ok_opt(Tensor? x) -> Tensor?",
            "ok_list(Tensor[] x) -> Tensor[]",
            "ok_list_opt(Tensor?[] x) -> Tensor?[]",
            "ok_opt_list(Tensor[]? x) -> Tensor",
            "ok_opt_list_opt(Tensor?[]? x) -> Tensor",
            "ok_fixed_list(Tensor[2] x) -> (Tensor, Tensor[])",
            "ok_mut(Tensor(a!) x, Tensor(b!)[] y, Tensor(c!)?[] z) -> Tensor(a!)",
            "ok_scalars(int a, float? b, bool[] c, str d, Scalar e, ScalarType? f, Device? g, SymInt[] h, Generator? gen) -> (int, float)",
            "ok_ret_2d(Tensor x) -> Tensor[][]",
            "ok_ret_opt_list(Tensor x) -> Tensor[]?",
            "ok_ret_nested_tuple(Tensor x) -> ((Tensor, Tensor))",
            "ok_nested_with_anchor(Tensor[][] x, Tensor[] flat) -> Tensor",
            "ok_dict_with_anchor(Dict(str, Tensor) x, Tensor? anchor=None) -> Tensor",
        ]
        type_name = "torch.testing.OpaqueSupportedTypeTest"
        if torch._C._is_opaque_type_registered(type_name):
            torch._C._unregister_opaque_type(type_name)
        torch._C._register_opaque_type(type_name)
        self.addCleanup(torch._C._unregister_opaque_type, type_name)
        schemas.append(f"ok_opaque({type_name} a) -> Tensor")

        with torch.library._scoped_library(self.test_ns, "FRAGMENT") as lib:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FutureWarning)
                for schema_str in schemas:
                    lib.define(schema_str)
            fws = [w for w in caught if issubclass(w.category, FutureWarning)]
            self.assertEqual(fws, [])

    def test_define_warning_as_error_no_leak(self):
        with torch.library._scoped_library(self.test_ns, "FRAGMENT") as lib:
            with warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                with self.assertRaisesRegex(
                    FutureWarning,
                    r"unsupported tensor-bearing input argument type\(s\): argument 'x' \(Tensor\[\]\[\]\)",
                ):
                    lib.define("err_op(Tensor[][] x) -> Tensor")
            lib.define("err_op(Tensor x) -> Tensor")
            self.assertTrue(hasattr(getattr(torch.ops, self.test_ns), "err_op"))

        qualname = f"{self.test_ns}::err_top_op"
        keep_alive_before = len(torch.library._keep_alive)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                with self.assertRaisesRegex(
                    FutureWarning,
                    r"unsupported tensor-bearing input argument type\(s\): argument 'x' \(Tensor\[\]\[\]\)",
                ):
                    torch.library.define(qualname, "(Tensor[][] x) -> Tensor")
            self.assertEqual(len(torch.library._keep_alive), keep_alive_before)
        finally:
            while len(torch.library._keep_alive) > keep_alive_before:
                torch.library._keep_alive.pop()._destroy()

    def test_custom_op_overwrite_warning_as_error_preserves_old_op(self):
        from torch._library.custom_ops import OPDEF_TO_LIB

        exist_qualname = f"{self.test_ns}::err_overwrite_custom"
        valid_op = torch.library.custom_op(
            exist_qualname,
            lambda x: x + 1,
            mutates_args=(),
            schema="(Tensor x) -> Tensor",
        )
        old_lib = OPDEF_TO_LIB[exist_qualname]

        def _cleanup_exist():
            old_lib._destroy()
            OPDEF_TO_LIB.pop(exist_qualname, None)
            OPDEFS.pop(exist_qualname, None)

        self.addCleanup(_cleanup_exist)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaisesRegex(
                FutureWarning,
                r"unsupported tensor-bearing input argument type\(s\): argument 'x' \(Tensor\[\]\[\]\)",
            ):
                torch.library.custom_op(
                    exist_qualname,
                    lambda x: x[0][0],
                    mutates_args=(),
                    schema="(Tensor[][] x) -> Tensor",
                )
        self.assertIs(OPDEF_TO_LIB[exist_qualname], old_lib)
        self.assertIsNotNone(old_lib.m)
        self.assertIs(OPDEFS[exist_qualname], valid_op)
        x = torch.tensor([1.0, 2.0])
        self.assertEqual(valid_op(x), x + 1)
        self.assertEqual(
            getattr(torch.ops, self.test_ns).err_overwrite_custom(x), x + 1
        )

    def test_custom_op_single_warning_and_stacklevel(self):
        from torch._library.custom_ops import OPDEF_TO_LIB

        def _cur_line() -> int:
            frame = inspect.currentframe()
            if frame is None or frame.f_back is None:
                raise RuntimeError("Missing caller frame")
            return frame.f_back.f_lineno

        # Direct call form points at user code and emits a single FutureWarning.
        direct_qualname = f"{self.test_ns}::single_warn_custom_direct"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            expected_direct = _cur_line() + 1
            direct_op = torch.library.custom_op(
                direct_qualname,
                lambda x: x[0][0],
                mutates_args=(),
                schema="(Tensor[][] x) -> Tensor",
            )

        def _cleanup_direct():
            direct_op._lib._destroy()
            OPDEF_TO_LIB.pop(direct_qualname, None)
            OPDEFS.pop(direct_qualname, None)

        self.addCleanup(_cleanup_direct)
        fws = [w for w in caught if issubclass(w.category, FutureWarning)]
        self.assertEqual(len(fws), 1)
        self.assertEqual((fws[0].filename, fws[0].lineno), (__file__, expected_direct))

        # Decorator form also points at user code and emits a single FutureWarning.
        deco_qualname = f"{self.test_ns}::single_warn_custom_deco"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            expected_deco = _cur_line() + 2

            @torch.library.custom_op(
                deco_qualname, mutates_args=(), schema="(Tensor[][] x) -> Tensor"
            )
            def deco_op(x):
                return x[0][0]

        def _cleanup_deco():
            deco_op._lib._destroy()
            OPDEF_TO_LIB.pop(deco_qualname, None)
            OPDEFS.pop(deco_qualname, None)

        self.addCleanup(_cleanup_deco)
        fws = [w for w in caught if issubclass(w.category, FutureWarning)]
        self.assertEqual(len(fws), 1)
        self.assertEqual((fws[0].filename, fws[0].lineno), (__file__, expected_deco))
        # Ensure decorator stack depth for _register_fake caller attribution is preserved.
        entry = torch._library.simple_registry.singleton.find(deco_qualname)
        self.assertIn(__file__, entry.fake_impl.kernels[0].source)

    def test_define_invalid_lib_or_namespace_errors_without_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            with torch.library._scoped_library(self.test_ns, "IMPL") as impl_lib:
                with self.assertRaisesRegex(
                    RuntimeError, r"TORCH_LIBRARY_IMPL|cannot.*define|def\(\)"
                ):
                    impl_lib.define("impl_err(Tensor[][] x) -> Tensor")
            with torch.library._scoped_library(self.test_ns, "FRAGMENT") as frag_lib:
                with self.assertRaisesRegex(RuntimeError, r"namespace|other_ns"):
                    frag_lib.define("other_ns::ns_err(Tensor[][] x) -> Tensor")
        self.assertEqual(
            [w for w in caught if issubclass(w.category, FutureWarning)], []
        )

    def test_define_warning_stacklevel_and_monkeypatch(self):
        def _cur_line() -> int:
            frame = inspect.currentframe()
            if frame is None or frame.f_back is None:
                raise RuntimeError("Missing caller frame")
            return frame.f_back.f_lineno

        with torch.library._scoped_library(self.test_ns, "FRAGMENT") as lib:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FutureWarning)
                expected = _cur_line() + 1
                lib.define("sl_lib(Tensor[][] x) -> Tensor")
            fws = [w for w in caught if issubclass(w.category, FutureWarning)]
            self.assertEqual(len(fws), 1)
            self.assertEqual((fws[0].filename, fws[0].lineno), (__file__, expected))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FutureWarning)
                expected = _cur_line() + 1
                torch.library.define(
                    f"{self.test_ns}::sl_top",
                    "(Dict(str, Tensor) x) -> Tensor",
                    lib=lib,
                )
            fws = [w for w in caught if issubclass(w.category, FutureWarning)]
            self.assertEqual(len(fws), 1)
            self.assertEqual((fws[0].filename, fws[0].lineno), (__file__, expected))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FutureWarning)
                expected = _cur_line() + 2

                @torch.library.define(lib, "sl_legacy((Tensor, Tensor) x) -> Tensor")
                def _sl_legacy(x):
                    return x[0]

            fws = [w for w in caught if issubclass(w.category, FutureWarning)]
            self.assertEqual(len(fws), 1)
            self.assertEqual((fws[0].filename, fws[0].lineno), (__file__, expected))

            # Monkeypatching Library.define is respected (not bypassed).
            orig_define = torch.library.Library.define
            with patch.object(
                torch.library.Library,
                "define",
                autospec=True,
                side_effect=orig_define,
            ) as mock_define:
                torch.library.define(
                    f"{self.test_ns}::sl_patched", "(Tensor x) -> Tensor", lib=lib
                )
            self.assertEqual(mock_define.call_count, 1)

    def test_backward_impl_on_existing_op(self):
        lib = self.lib()
        lib.define("foo(Tensor x) -> Tensor")
        qualname = f"{self.test_ns}::foo"

        @custom_ops.impl(qualname)
        def foo_impl(x):
            with torch.no_grad():
                return x.sin()

        @custom_ops.impl_save_for_backward(qualname)
        def foo_save_for_backward(inputs, output):
            return inputs.x

        @custom_ops.impl_backward(qualname)
        def foo_backward(ctx, saved, grad_out):
            return {"x": grad_out * saved.cos()}

        op = self.get_op(qualname)
        x = torch.randn([], requires_grad=True)
        y = op(x)
        (gx,) = torch.autograd.grad(y, x)
        self.assertEqual(gx, x.cos())

    @parametrize(
        "tags",
        [
            subtest(torch.Tag.pointwise, "single"),
            subtest((torch.Tag.pointwise,), "tuple"),
            subtest([torch.Tag.pointwise], "list"),
        ],
    )
    def test_define_with_tags(self, tags):
        lib = self.lib()
        tags = (torch.Tag.pointwise,)
        torch.library.define(
            f"{self.test_ns}::foo", "(Tensor x) -> Tensor", lib=lib, tags=tags
        )
        actual = self.ns().foo.default.tags
        self.assertTrue(isinstance(actual, list))
        self.assertEqual(actual, list(tags))

    def test_builtin_aten_ops_are_pt2_compliant(self):
        for op in [torch.ops.aten.sin.default, torch.ops.aten.sum.dim_IntList]:
            self.assertIn(torch.Tag.pt2_compliant_tag, op.tags)

    def test_builtin_torchscript_ops(self):
        for op in [torch.ops.aten.sub.complex, torch.ops.aten.mul.complex]:
            self.assertIn(torch.Tag.pt2_compliant_tag, op.tags)

    def test_autogen_aten_ops_are_pt2_compliant(self):
        for op in [torch.ops.aten.fill.Tensor_out]:
            self.assertIn(torch.Tag.generated, op.tags)
            self.assertIn(torch.Tag.pt2_compliant_tag, op.tags)

    def test_resolve_packet(self):
        x = torch.randn(3)
        result = torch._C._jit_resolve_packet("aten::sum", x)
        self.assertEqual(result, "default")

        result = torch._C._jit_resolve_packet("aten::sum", x, dim=1)
        self.assertEqual(result, "dim_IntList")

        with self.assertRaisesRegex(RuntimeError, "failed to match any schema"):
            result = torch._C._jit_resolve_packet("aten::sum", x, x, x)

    def test_define_bad_schema(self):
        lib = self.lib()
        with self.assertRaisesRegex(ValueError, "expected schema to look like"):
            torch.library.define(f"{self.test_ns}::foo", "foo(Tensor x) -> Tensor")

    def test_define_and_impl(self):
        lib = self.lib()
        torch.library.define(f"{self.test_ns}::foo", "(Tensor x) -> Tensor", lib=lib)

        @torch.library.impl(f"{self.test_ns}::foo", "CPU", lib=lib)
        def f(x):
            return torch.from_numpy(np.sin(x.numpy()))

        x = torch.randn(3)
        y = self.ns().foo(x)
        if not torch.allclose(y, x.sin()):
            raise AssertionError("expected y to equal x.sin()")

    def test_define_validation(self):
        with self.assertRaisesRegex(ValueError, "namespace"):
            torch.library.define("foo", "(Tensor x) -> Tensor")

    def test_legacy_define(self):
        lib = self.lib()

        @torch.library.define(lib, "foo(Tensor x) -> Tensor")
        def f(x):
            return torch.from_numpy(np.sin(x.numpy()))

        x = torch.randn(3)
        y = self.ns().foo(x)
        if not torch.allclose(y, x.sin()):
            raise AssertionError("expected y to equal x.sin()")

    def test_impl_function(self):
        lib = self.lib()
        torch.library.define(f"{self.test_ns}::foo", "(Tensor x) -> Tensor", lib=lib)

        def f(x):
            return torch.from_numpy(np.sin(x.numpy()))

        torch.library.impl(f"{self.test_ns}::foo", "CPU", f, lib=lib)
        x = torch.randn(3)
        y = self.ns().foo(x)
        if not torch.allclose(y, x.sin()):
            raise AssertionError("expected y to equal x.sin()")

    def test_legacy_impl(self):
        lib = self.lib()
        torch.library.define(f"{self.test_ns}::foo", "(Tensor x) -> Tensor", lib=lib)

        @torch.library.impl(lib, "foo", "CPU")
        def f(x):
            return torch.from_numpy(np.sin(x.numpy()))

        x = torch.randn(3)
        y = self.ns().foo(x)
        if not torch.allclose(y, x.sin()):
            raise AssertionError("expected y to equal x.sin()")

    def test_defined_in_python(self):
        self.assertFalse(torch.ops.aten.sin.default._defined_in_python)
        self.assertFalse(torch.ops.aten.sum.dim_IntList._defined_in_python)

        lib = self.lib()
        torch.library.define("{self._test_ns}::foo", "(Tensor x) -> Tensor", lib=lib)
        ns = self.ns()
        self.assertTrue(ns.foo.default._defined_in_python)

        torch.library.define(
            "{self._test_ns}::bar.overload", "(Tensor x) -> Tensor", lib=lib
        )
        self.assertTrue(ns.bar.overload._defined_in_python)

    def _test_impl_device(self, name, types, device):
        lib = self.lib()
        torch.library.define(f"{self.test_ns}::{name}", "(Tensor x) -> Tensor", lib=lib)

        @torch.library.impl(f"{self.test_ns}::{name}", types)
        def f(x):
            x_np = x.cpu().numpy()
            y = torch.from_numpy(np.sin(x_np))
            return y.to(device=x.device)

        x = torch.randn(3, device=device)
        y = getattr(self.ns(), name)(x)
        if not torch.allclose(y, x.sin()):
            raise AssertionError("expected y to equal x.sin()")

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_impl_device_cpu(self):
        self._test_impl_device("foo1", "default", "cpu")
        self._test_impl_device("foo2", ["cpu"], "cpu")
        self._test_impl_device("foo3", ["cpu", "cuda"], "cpu")

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_CUDA and not TEST_XPU, "requires cuda or xpu")
    def test_impl_device_cuda(self):
        self._test_impl_device("foo4", "default", device_type)
        self._test_impl_device("foo5", [device_type], device_type)
        self._test_impl_device("foo6", ["cpu", device_type], device_type)

    def test_impl_device_function(self):
        lib = self.lib()
        torch.library.define(f"{self.test_ns}::foo", "(Tensor x) -> Tensor", lib=lib)

        def f(x):
            x_np = x.cpu().numpy()
            y = torch.from_numpy(np.sin(x_np))
            return y.to(device=x.device)

        torch.library.impl(f"{self.test_ns}::foo", "default", f, lib=lib)
        x = torch.randn(3)
        y = self.ns().foo(x)
        if not torch.allclose(y, x.sin()):
            raise AssertionError("expected y to equal x.sin()")

    def test_impl_device_invalid(self):
        with self.assertRaisesRegex(RuntimeError, "Expected one of cpu, cuda"):
            torch.library.impl("blah::blah", "somethingsomething")

    def test_override_impl(self):
        lib = self.lib()
        op_name = f"{self.test_ns}::foo"
        torch.library.define(op_name, "(Tensor x) -> Tensor", lib=lib)
        op = self.ns().foo.default

        def foo_impl1(x):
            return x * 1

        # Register cpu impl to foo_impl1
        lib.impl("foo", foo_impl1, "CPU")
        self.assertEqual(op(torch.ones(3)), torch.ones(3))

        def foo_impl2(x):
            return torch.cat([x, x])

        with self.assertRaisesRegex(RuntimeError, "already a kernel registered"):
            lib.impl("foo", foo_impl2, "CPU", allow_override=False)

        # Override cpu impl to foo_impl2
        lib.impl(op_name, foo_impl2, "CPU")
        self.assertEqual(op(torch.ones(3)), torch.ones(6))

    def test_override_impl_empty_dispatch_key(self):
        lib = self.lib()
        op_name = f"{self.test_ns}::foo"
        torch.library.define(op_name, "(Tensor x) -> Tensor", lib=lib)
        op = self.ns().foo.default

        def foo_impl1(x):
            return x * 1

        def foo_impl2(x):
            return x * 2

        lib.impl("foo", foo_impl1)
        with self.assertRaisesRegex(RuntimeError, "already a kernel registered"):
            lib.impl(
                "foo", foo_impl2, "CompositeImplicitAutograd", allow_override=False
            )
        self.assertEqual(op(torch.ones(3)), torch.ones(3))

        lib.impl("foo", foo_impl2, "CPU", allow_override=False)
        self.assertEqual(op(torch.ones(3)), torch.ones(3) * 2)

        lib2 = self.lib()
        torch.library.define(f"{self.test_ns}::bar", "(Tensor x) -> Tensor", lib=lib)
        lib.impl("bar", foo_impl1, "CompositeImplicitAutograd")
        with self.assertRaisesRegex(RuntimeError, "already a kernel registered"):
            lib2.impl("bar", foo_impl2, allow_override=False)
        self.assertEqual(self.ns().bar.default(torch.ones(3)), torch.ones(3))

        lib.impl("bar", foo_impl2)
        self.assertEqual(self.ns().bar.default(torch.ones(3)), torch.ones(3) * 2)

    def test_override_fake(self):
        lib = self.lib()
        op_name = f"{self.test_ns}::foo"
        torch.library.define(op_name, "(Tensor x) -> Tensor", lib=lib)
        op = self.ns().foo.default

        def foo_impl1(x):
            return x * 1

        # Register fake kernel to foo_impl1
        torch.library.register_fake(op_name, foo_impl1, lib=lib)

        with FakeTensorMode():
            self.assertEqual(op(torch.ones(3)).shape, [3])
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [3])

        def foo_impl2(x):
            return torch.cat([x, x])

        with self.assertRaisesRegex(RuntimeError, "already has a fake impl"):
            torch.library.register_fake(
                op_name, foo_impl2, lib=lib, allow_override=False
            )

        # Override fake kernel to foo_impl2
        torch.library.register_fake(op_name, foo_impl2, lib=lib)
        with FakeTensorMode():
            self.assertEqual(op(torch.ones(3)).shape, [6])
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [6])

        # Use scoped_library to temporarily register Fake kernel to foo_impl1
        with torch.library._scoped_library(self.test_ns, "FRAGMENT") as lib2:
            torch.library.register_fake(op_name, foo_impl1, lib=lib2)
            with FakeTensorMode():
                self.assertEqual(op(torch.ones(3)).shape, [3])
            self.assertEqual(op(torch.ones(3, device="meta")).shape, [3])

        # Fake kernel should go back to foo_impl2
        with FakeTensorMode():
            self.assertEqual(op(torch.ones(3)).shape, [6])
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [6])

    def test_override_meta(self):
        lib = self.lib()
        op_name = f"{self.test_ns}::foo"
        torch.library.define(op_name, "(Tensor x) -> Tensor", lib=lib)
        op = self.ns().foo.default

        def foo_impl1(x):
            return x * 1

        # Register Meta kernel to foo_impl1
        lib.impl("foo", foo_impl1, "Meta")
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [3])

        def foo_impl2(x):
            return torch.cat([x, x])

        with self.assertRaisesRegex(RuntimeError, "already a kernel registered"):
            lib.impl("foo", foo_impl2, "Meta", allow_override=False)

        # Override Meta kernel to foo_impl2
        lib.impl("foo", foo_impl2, "Meta")
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [6])

        # Use scoped_library to temporarily register Meta kernel to foo_impl1
        with torch.library._scoped_library(self.test_ns, "FRAGMENT") as lib2:
            lib2.impl("foo", foo_impl1, "Meta")
            self.assertEqual(op(torch.ones(3, device="meta")).shape, [3])

        # Meta kernel should go back to foo_impl2
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [6])

        # Use register_fake to override Meta kernel to foo_impl1
        torch.library.register_fake(op_name, foo_impl1, lib=lib)
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [3])

    def test_override_cea(self):
        lib = self.lib()
        op_name = f"{self.test_ns}::foo"
        torch.library.define(op_name, "(Tensor x) -> Tensor", lib=lib)
        op = self.ns().foo.default

        def foo_impl1(x):
            return x * 1

        # Register CEA impl to foo_impl1
        lib.impl("foo", foo_impl1, "CompositeExplicitAutograd")
        with torch._subclasses.FakeTensorMode():
            self.assertEqual(op(torch.ones(3)).shape, [3])
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [3])

        def foo_impl2(x):
            return torch.cat([x, x])

        # Override Meta/fake kernel with foo_impl2
        torch.library.register_fake(op_name, foo_impl2, lib=lib)
        with torch._subclasses.FakeTensorMode():
            self.assertEqual(op(torch.ones(3)).shape, [6])
        self.assertEqual(op(torch.ones(3, device="meta")).shape, [6])

    @scoped_load_inline
    def test_autograd_function_backed_op(self, load_inline):
        namespace = "test_autograd_function_backed_op_" + type(self).__name__
        cpp_source = """
struct CustomOpAutogradFunction : public torch::autograd::Function<CustomOpAutogradFunction> {
  static constexpr bool is_traceable = true;

  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& x) {
    return x;
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext *ctx,
      torch::autograd::variable_list grad_output) {
    return grad_output;
  }
};

torch::Tensor custom_op_backed_by_autograd_fn(const torch::Tensor& x) {
  return CustomOpAutogradFunction::apply(x);
}

TORCH_LIBRARY(test_autograd_function_backed_op, m) {
    m.def("custom_op_backed_by_autograd_fn", custom_op_backed_by_autograd_fn);
}
        """

        module = load_inline(
            name="test_autograd_function_backed_op",
            cpp_sources=cpp_source.replace(
                "test_autograd_function_backed_op", namespace
            ),
            functions="custom_op_backed_by_autograd_fn",
            verbose=True,
        )

        x = torch.ones(2, 2, requires_grad=True)
        temp = x.detach().clone()
        out = getattr(torch.ops, namespace).custom_op_backed_by_autograd_fn(x)
        loss = out.sum()
        loss.backward()
        self.assertEqual(x.grad, temp)

    def test_torch_ops_warning_propagation(self):
        x = torch.ones(2)
        y = torch.ones(2)
        out = torch.empty(2, 2)
        with self.assertWarnsRegex(UserWarning, "torch.ger is deprecated"):
            torch.ops.aten.ger.out(x, y, out=out)

    def test_dispatch_call_boxed_warning_propagation(self):
        op = torch._C._dispatch_find_schema_or_throw("aten::ger", "out")
        x = torch.ones(2)
        y = torch.ones(2)
        out = torch.empty(2, 2)
        with self.assertWarnsRegex(UserWarning, "torch.ger is deprecated"):
            torch._C._dispatch_call_boxed(op, x, y, out=out)

    @scoped_load_inline
    def test_torch_ops_out_of_range_raises_index_error(self, load_inline):
        namespace = "_test_out_of_range_index_error_" + type(self).__name__
        load_inline(
            name="test_out_of_range_index_error",
            cpp_sources="""
#include <torch/extension.h>

#include <stdexcept>

torch::Tensor out_of_range_op(const torch::Tensor& x) {
  throw std::out_of_range("index 5 is out of bounds");
}

TORCH_LIBRARY(_test_out_of_range_index_error, m) {
  m.def("foo(Tensor x) -> Tensor");
  m.impl("foo", c10::DispatchKey::CPU, TORCH_FN(out_of_range_op));
}
""".replace("_test_out_of_range_index_error", namespace),
            is_python_module=False,
            verbose=True,
        )

        x = torch.ones(2)
        with self.assertRaisesRegex(IndexError, "index 5 is out of bounds"):
            getattr(torch.ops, namespace).foo.default(x)

    # Using a non-existent DSO is a quick way to trigger an OSError,
    # which can be used to not break BC.
    def test_load_library(self):
        with self.assertRaisesRegex(
            OSError, "Could not load this library: .*libnoexist.so"
        ):
            torch.ops.load_library("libnoexist.so")

    def test_list_scalar_type(self):
        lib = self.lib()
        lib.define("scalar_list(Tensor x, ScalarType[] dts) -> Tensor")

        received = None

        @torch.library.impl(lib, "scalar_list", "CPU")
        def _(x, dts):
            nonlocal received
            received = dts
            return x.clone()

        x = torch.randn(3)
        torch.ops._test_custom_op.scalar_list(x, [torch.float32, torch.bfloat16])
        self.assertEqual(received, [torch.float32, torch.bfloat16])

    def test_list_layout(self):
        lib = self.lib()
        lib.define("layout_list(Tensor x, Layout[] layouts) -> Tensor")

        received = None

        @torch.library.impl(lib, "layout_list", "CPU")
        def _(x, layouts):
            nonlocal received
            received = layouts
            return x.clone()

        x = torch.randn(3)
        torch.ops._test_custom_op.layout_list(x, [torch.strided, torch.sparse_coo])
        self.assertEqual(received, [torch.strided, torch.sparse_coo])

    def test_list_memory_format(self):
        lib = self.lib()
        lib.define("memfmt_list(Tensor x, MemoryFormat[] fmts) -> Tensor")

        received = None

        @torch.library.impl(lib, "memfmt_list", "CPU")
        def _(x, fmts):
            nonlocal received
            received = fmts
            return x.clone()

        x = torch.randn(3)
        torch.ops._test_custom_op.memfmt_list(
            x, [torch.contiguous_format, torch.channels_last]
        )
        self.assertEqual(received, [torch.contiguous_format, torch.channels_last])


def op_with_incorrect_schema(testcase, name):
    lib = testcase.lib()
    lib.define(f"{name}(Tensor x) -> Tensor")
    qualname = f"{testcase.test_ns}::{name}"
    lib.impl(name, lambda x: x[:], "CompositeExplicitAutograd")
    return testcase.get_op(qualname)


class MiniOpTest(CustomOpTestCaseBase):
    test_ns = "mini_op_test"

    def _init_op_delayed_backward_error(self):
        name = "delayed_error"
        qualname = f"{self.test_ns}::{name}"
        lib = self.lib()
        lib.define(f"{name}(Tensor x) -> Tensor")
        lib.impl(name, lambda x: x.clone(), "CompositeExplicitAutograd")
        op = self.get_op(qualname)

        class Op(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                with torch._C._AutoDispatchBelowAutograd():
                    return op(x)

            @staticmethod
            def backward(ctx, grad):
                raise NotImplementedError

        def autograd_impl(x):
            return Op.apply(x)

        lib.impl(name, autograd_impl, "Autograd")
        return op

    def _init_op_with_no_abstract_impl(self):
        name = "no_abstract"
        qualname = f"{self.test_ns}::{name}"
        lib = self.lib()
        lib.define(f"{name}(Tensor x) -> Tensor", tags=(torch.Tag.pt2_compliant_tag,))
        lib.impl(name, lambda x: x.clone(), "CPU")
        return torch._library.utils.lookup_op(qualname)

    def setUp(self):
        super().setUp()
        self._op_with_no_abstract_impl = self._init_op_with_no_abstract_impl()
        self._op_delayed_backward_error = self._init_op_delayed_backward_error()

    @optests.dontGenerateOpCheckTests("Testing this API")
    def test_dont_generate(self):
        op = op_with_incorrect_schema(self, "incorrect_schema")
        x = torch.randn(3)
        op(x)

    def test_mm(self):
        x = torch.randn(2, 3, requires_grad=True)
        y = torch.randn(3, 5)
        result = torch.ops.aten.mm.default(x, y)
        self.assertEqual(result, x @ y)

    def test_mm_meta(self):
        x = torch.randn(2, 3, requires_grad=True, device="meta")
        y = torch.randn(3, 5, device="meta")
        result = torch.ops.aten.mm.default(x, y)
        self.assertEqual(result.shape, (x @ y).shape)

    def test_mm_fake(self):
        with torch._subclasses.fake_tensor.FakeTensorMode():
            x = torch.randn(2, 3, requires_grad=True, device="cpu")
            y = torch.randn(3, 5, device="cpu")
            result = torch.ops.aten.mm.default(x, y)
            self.assertEqual(result.shape, (x @ y).shape)

    def test_mm_errors(self):
        x = torch.randn(2, 3, requires_grad=True)
        y = torch.randn(4, 5)
        with self.assertRaisesRegex(RuntimeError, "cannot be multiplied"):
            result = torch.ops.aten.mm.default(x, y)

    def test_nonzero(self):
        x = torch.tensor([0, 1, 2, 0, 0])
        y = torch.ops.aten.nonzero.default(x)
        self.assertEqual(y, torch.tensor([[1], [2]]))

    def test_inplace(self):
        x = torch.randn(3)
        x_clone = x.clone()
        y = torch.ops.aten.sin_(x)
        self.assertEqual(x, x_clone.sin())

    def test_incorrect_schema(self):
        op = op_with_incorrect_schema(self, "incorrect_schema")
        x = torch.randn(3)
        op(x)

    def test_no_abstract(self):
        op = self._op_with_no_abstract_impl
        x = torch.randn(3)
        op(x)

    def test_delayed_error(self):
        op = self._op_delayed_backward_error
        x = torch.randn([], requires_grad=True)
        y = op(x)
        with self.assertRaises(NotImplementedError):
            y.sum().backward()

    def test_delayed_error_no_requires_grad(self):
        op = self._op_delayed_backward_error
        x = torch.randn([])
        y = op(x)


class TestCustomOpAPI(TestCase):
    def test_custom_op_explicit_schema_rejects_unknown_mutates_args(self):
        def f(x: Tensor) -> None:
            x.add_(1)

        with self.assertRaisesRegex(
            ValueError,
            'mutates_args="unknown".*explicit schema.*names of the mutated arguments',
        ):
            torch.library.custom_op(
                "_torch_testing::explicit_schema_unknown_mutates_args",
                f,
                mutates_args="unknown",
                schema="(Tensor(a!) x) -> ()",
            )

    @parametrize(
        "tags, opname",
        [
            subtest((torch.Tag.pointwise, "single"), name="single"),
            subtest(([torch.Tag.pointwise], "list"), name="list"),
            subtest(((torch.Tag.pointwise,), "tuple"), name="tuple"),
        ],
    )
    def test_custom_op_tags(self, tags, opname):
        @torch.library.custom_op(
            f"_torch_testing::tags_{opname}",
            mutates_args=(),
            tags=tags,
        )
        def f(x: Tensor) -> Tensor:
            return x.clone()

        self.assertIn(torch.Tag.pt2_compliant_tag, f._opoverload.tags)
        self.assertIn(torch.Tag.pointwise, f._opoverload.tags)

    def test_collecting_a_redefined_ops_old_library_keeps_torch_ops(self):
        def define():
            @torch.library.custom_op("_torch_testing::destroy_gc_foo", mutates_args=())
            def foo(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            return foo

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            old = define()
            new = define()
            op = torch.ops._torch_testing.destroy_gc_foo.default
            del old
            gc.collect()
            self.assertIs(torch.ops._torch_testing.destroy_gc_foo.default, op)
            self.assertIn("_torch_testing::destroy_gc_foo", torch.library._defs)
        finally:
            if gc_was_enabled:
                gc.enable()

    def test_custom_op_tags_dedup_pt2_compliant(self):
        @torch.library.custom_op(
            "_torch_testing::tags_dedup_pt2",
            mutates_args=(),
            tags=[torch.Tag.pt2_compliant_tag, torch.Tag.pointwise],
        )
        def f(x: Tensor) -> Tensor:
            return x.clone()

        tags = f._opoverload.tags
        self.assertEqual(tags.count(torch.Tag.pt2_compliant_tag), 1)
        self.assertIn(torch.Tag.pointwise, tags)

    def test_custom_op_inplace_out_tags_mutually_exclusive(self):
        def f(x: Tensor, *, out: Tensor) -> Tensor:
            return out

        with self.assertRaisesRegex(AssertionError, "mutually exclusive"):
            torch.library.custom_op(
                "_torch_testing::inplace_out_tags_mutually_exclusive",
                f,
                mutates_args={"x", "out"},
                tags=[torch.Tag.inplace, torch.Tag.out],
            )

    def test_custom_op_inplace_tag(self):
        @torch.library.custom_op(
            "_torch_testing::inplace_tag",
            mutates_args={"x"},
            tags=torch.Tag.inplace,
        )
        def f(x: Tensor, y: Tensor) -> Tensor:
            x.add_(y)
            return x

        self.assertIn(torch.Tag.inplace, f._opoverload.tags)
        schema = f._opoverload._schema
        self.assertTrue(schema.arguments[0].alias_info.is_write)
        self.assertTrue(schema.returns[0].alias_info.is_write)
        self.assertEqual(
            schema.arguments[0].alias_info.before_set,
            schema.returns[0].alias_info.before_set,
        )

        x = torch.randn(3)
        y = torch.randn(3)
        expected = x + y
        result = f(x, y)
        self.assertIs(result, x)
        self.assertEqual(x, expected)

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            fake_y = torch.randn(3)
            fake_result = f(fake_x, fake_y)
            self.assertIs(fake_result, fake_x)

    def test_custom_op_inplace_tag_returns_wrong_tensor(self):
        @torch.library.custom_op(
            "_torch_testing::inplace_tag_returns_wrong_tensor",
            mutates_args={"x"},
            tags=torch.Tag.inplace,
        )
        def f(x: Tensor, y: Tensor) -> Tensor:
            x.add_(y)
            return y

        with self.assertRaisesRegex(RuntimeError, "must return its first argument"):
            f(torch.randn(3), torch.randn(3))

    def test_custom_op_inplace_tag_mutates_args_iterable(self):
        def mutates_args():
            yield "x"

        @torch.library.custom_op(
            "_torch_testing::inplace_tag_mutates_args_iterable",
            mutates_args=mutates_args(),
            tags=torch.Tag.inplace,
        )
        def f(x: Tensor) -> Tensor:
            return x

        schema = f._opoverload._schema
        self.assertTrue(schema.arguments[0].alias_info.is_write)
        self.assertTrue(schema.returns[0].alias_info.is_write)
        self.assertEqual(
            schema.arguments[0].alias_info.before_set,
            schema.returns[0].alias_info.before_set,
        )

        x = torch.randn(3)
        self.assertIs(f(x), x)

    def test_custom_op_inplace_tag_autograd(self):
        @torch.library.custom_op(
            "_torch_testing::inplace_tag_autograd",
            mutates_args={"x"},
            tags=torch.Tag.inplace,
        )
        def f(x: Tensor, y: Tensor) -> Tensor:
            x.add_(y)
            return x

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3)
        expected = x.detach() + y
        result = f(x, y)
        self.assertEqual(x, expected)
        self.assertTrue(result.requires_grad)
        with self.assertRaisesRegex(RuntimeError, "no autograd formula"):
            result.sum().backward()

    def test_custom_op_inplace_tag_register_fake_warns(self):
        @torch.library.custom_op(
            "_torch_testing::inplace_tag_register_fake_warns",
            mutates_args={"x"},
            tags=torch.Tag.inplace,
        )
        def f(x: Tensor) -> Tensor:
            return x

        with self.assertWarnsRegex(UserWarning, "torch.Tag.inplace"):

            @f.register_fake
            def _(x):
                return x.clone()

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            self.assertIsNot(f(fake_x), fake_x)

    @skipIfTorchDynamo("recursive dynamo")
    @parametrize(
        "backend, fullgraph",
        [
            subtest(("eager", False), name="eager"),
            subtest(("eager", True), name="eager_fullgraph"),
            subtest(("inductor", True), name="inductor_fullgraph"),
        ],
    )
    def test_custom_op_inplace_tag_compile(self, backend, fullgraph):
        name = f"{backend}_{'fullgraph' if fullgraph else 'default'}"

        @torch.library.custom_op(
            f"_torch_testing::inplace_tag_compile_{name}",
            mutates_args={"x"},
            tags=torch.Tag.inplace,
        )
        def f(x: Tensor, y: Tensor) -> Tensor:
            x.add_(y)
            return x

        def fn(x, y):
            return f(x, y)

        x = torch.randn(3)
        y = torch.randn(3)
        expected = x + y
        result = torch.compile(fn, backend=backend, fullgraph=fullgraph)(x, y)
        self.assertIs(result, x)
        self.assertEqual(x, expected)

    def test_custom_op_inplace_tag_no_positional_arg(self):
        def f(*, x: Tensor) -> Tensor:
            return x

        with self.assertRaisesRegex(ValueError, "torch.Tag.inplace"):
            torch.library.custom_op(
                "_torch_testing::inplace_tag_no_positional_arg",
                f,
                mutates_args={"x"},
                tags=torch.Tag.inplace,
            )

    def test_custom_op_inplace_tag_first_arg_not_tensor(self):
        def f(x: int, y: Tensor) -> Tensor:
            return y

        with self.assertRaisesRegex(ValueError, "first positional argument"):
            torch.library.custom_op(
                "_torch_testing::inplace_tag_first_arg_not_tensor",
                f,
                mutates_args={"y"},
                tags=torch.Tag.inplace,
            )

    def test_custom_op_inplace_tag_mutates_non_first_arg(self):
        def f(x: Tensor, y: Tensor) -> Tensor:
            return y

        with self.assertRaisesRegex(ValueError, "mutates_args"):
            torch.library.custom_op(
                "_torch_testing::inplace_tag_mutates_non_first_arg",
                f,
                mutates_args={"y"},
                tags=torch.Tag.inplace,
            )

    def test_custom_op_inplace_tag_return_none(self):
        def f(x: Tensor) -> None:
            pass

        with self.assertRaisesRegex(ValueError, "return annotation"):
            torch.library.custom_op(
                "_torch_testing::inplace_tag_return_none",
                f,
                mutates_args={"x"},
                tags=torch.Tag.inplace,
            )

    def test_custom_op_inplace_tag_multiple_returns(self):
        def f(x: Tensor) -> tuple[Tensor, Tensor]:
            return x, x

        with self.assertRaisesRegex(ValueError, "return annotation"):
            torch.library.custom_op(
                "_torch_testing::inplace_tag_multiple_returns",
                f,
                mutates_args={"x"},
                tags=torch.Tag.inplace,
            )

    def test_custom_op_inplace_tag_manual_schema(self):
        @torch.library.custom_op(
            "_torch_testing::inplace_tag_manual_schema",
            mutates_args={"x"},
            schema="(Tensor(a!) x, Tensor y) -> Tensor(a!)",
            tags=torch.Tag.inplace,
        )
        def f(x, y):
            x.add_(y)
            return x

        self.assertIn(torch.Tag.inplace, f._opoverload.tags)
        schema = f._opoverload._schema
        self.assertTrue(schema.arguments[0].alias_info.is_write)
        self.assertTrue(schema.returns[0].alias_info.is_write)
        self.assertEqual(
            schema.arguments[0].alias_info.before_set,
            schema.returns[0].alias_info.before_set,
        )

        x = torch.randn(3)
        y = torch.randn(3)
        expected = x + y
        result = f(x, y)
        self.assertIs(result, x)
        self.assertEqual(x, expected)

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            fake_y = torch.randn(3)
            self.assertIs(f(fake_x, fake_y), fake_x)

    def test_custom_op_inplace_tag_bad_manual_schema(self):
        with self.assertRaisesRegex(ValueError, "return must alias"):

            @torch.library.custom_op(
                "_torch_testing::inplace_tag_bad_manual_schema",
                mutates_args={"x"},
                schema="(Tensor(a!) x) -> Tensor",
                tags=torch.Tag.inplace,
            )
            def f(x):
                return x

    def test_custom_op_out_tag(self):
        @torch.library.custom_op(
            "_torch_testing::out_tag",
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        def f(x: Tensor, y: Tensor, *, out: Tensor) -> Tensor:
            out.copy_(x + y)
            return out

        self.assertIn(torch.Tag.out, f._opoverload.tags)
        schema = f._opoverload._schema
        self.assertTrue(schema.arguments[2].kwarg_only)
        self.assertTrue(schema.arguments[2].alias_info.is_write)
        self.assertTrue(schema.returns[0].alias_info.is_write)
        self.assertEqual(
            schema.arguments[2].alias_info.before_set,
            schema.returns[0].alias_info.before_set,
        )

        x = torch.randn(3)
        y = torch.randn(3)
        out = torch.empty_like(x)
        result = f(x, y, out=out)
        self.assertIs(result, out)
        self.assertEqual(out, x + y)

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            fake_y = torch.randn(3)
            fake_out = torch.empty_like(fake_x)
            fake_result = f(fake_x, fake_y, out=fake_out)
            self.assertIs(fake_result, fake_out)

    @skipIfTorchDynamo("recursive dynamo")
    @parametrize(
        "backend, fullgraph",
        [
            subtest(("eager", False), name="eager"),
            subtest(("eager", True), name="eager_fullgraph"),
            subtest(("inductor", True), name="inductor_fullgraph"),
        ],
    )
    def test_custom_op_out_tag_compile(self, backend, fullgraph):
        name = f"{backend}_{'fullgraph' if fullgraph else 'default'}"

        @torch.library.custom_op(
            f"_torch_testing::out_tag_compile_{name}",
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        def f(x: Tensor, y: Tensor, *, out: Tensor) -> Tensor:
            out.copy_(x + y)
            return out

        def fn(x, y, out):
            return f(x, y, out=out)

        x = torch.randn(3)
        y = torch.randn(3)
        out = torch.empty_like(x)
        expected = x + y
        result = torch.compile(fn, backend=backend, fullgraph=fullgraph)(x, y, out)
        if backend == "eager":
            self.assertIs(result, out)
        self.assertEqual(out, expected)
        self.assertEqual(result, expected)

    def test_custom_op_out_tag_multiple_returns(self):
        @torch.library.custom_op(
            "_torch_testing::out_tag_multiple_returns",
            mutates_args={"add_out", "mul_out"},
            tags=torch.Tag.out,
        )
        def f(
            x: Tensor, y: Tensor, *, add_out: Tensor, mul_out: Tensor
        ) -> tuple[Tensor, Tensor]:
            add_out.copy_(x + y)
            mul_out.copy_(x * y)
            return add_out, mul_out

        schema = f._opoverload._schema
        out_args = schema.arguments[2:]
        self.assertTrue(all(arg.kwarg_only for arg in out_args))
        self.assertEqual(len(schema.returns), 2)
        for arg, ret in zip(out_args, schema.returns):
            self.assertTrue(arg.alias_info.is_write)
            self.assertTrue(ret.alias_info.is_write)
            self.assertEqual(
                arg.alias_info.before_set,
                ret.alias_info.before_set,
            )

        x = torch.randn(3)
        y = torch.randn(3)
        add_out = torch.empty_like(x)
        mul_out = torch.empty_like(x)
        result = f(x, y, add_out=add_out, mul_out=mul_out)
        self.assertIs(result[0], add_out)
        self.assertIs(result[1], mul_out)
        self.assertEqual(add_out, x + y)
        self.assertEqual(mul_out, x * y)

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            fake_y = torch.randn(3)
            fake_add_out = torch.empty_like(fake_x)
            fake_mul_out = torch.empty_like(fake_x)
            fake_result = f(
                fake_x,
                fake_y,
                add_out=fake_add_out,
                mul_out=fake_mul_out,
            )
            self.assertIs(fake_result[0], fake_add_out)
            self.assertIs(fake_result[1], fake_mul_out)

    def test_custom_op_out_tag_returns_wrong_tensor(self):
        @torch.library.custom_op(
            "_torch_testing::out_tag_returns_wrong_tensor",
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        def f(x: Tensor, *, out: Tensor) -> Tensor:
            return x

        with self.assertRaisesRegex(RuntimeError, "mutable keyword-only arguments"):
            f(torch.randn(3), out=torch.empty(3))

    def test_custom_op_out_tag_autograd(self):
        @torch.library.custom_op(
            "_torch_testing::out_tag_autograd",
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        def f(x: Tensor, *, out: Tensor) -> Tensor:
            out.copy_(x.sin())
            return out

        error_msg = (
            r"functions with out=\.\.\. arguments don't support automatic "
            "differentiation"
        )
        with self.assertRaisesRegex(RuntimeError, error_msg):
            f(torch.randn(3, requires_grad=True), out=torch.empty(3))

        with self.assertRaisesRegex(RuntimeError, error_msg):
            f(torch.randn(3), out=torch.empty(3, requires_grad=True))

        x = torch.randn(3, requires_grad=True)
        out = torch.empty(3, requires_grad=True)
        with torch.no_grad():
            result = f(x, out=out)
        self.assertIs(result, out)
        self.assertTrue(out.requires_grad)
        self.assertIsNone(out.grad_fn)
        self.assertEqual(out, x.sin())

    def test_custom_op_out_tag_register_fake_warns(self):
        @torch.library.custom_op(
            "_torch_testing::out_tag_register_fake_warns",
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        def f(x: Tensor, *, out: Tensor) -> Tensor:
            out.copy_(x)
            return out

        with self.assertWarnsRegex(UserWarning, "torch.Tag.out"):

            @f.register_fake
            def _(x, *, out):
                return out.clone()

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            fake_out = torch.empty_like(fake_x)
            self.assertIsNot(f(fake_x, out=fake_out), fake_out)

    def test_custom_op_register_fake_ordinary_op(self):
        @torch.library.custom_op(
            "_torch_testing::register_fake_ordinary_op",
            mutates_args=(),
        )
        def f(x: Tensor) -> Tensor:
            return x.clone()

        called = False

        @f.register_fake
        def _(x):
            nonlocal called
            called = True
            return x.new_empty(x.shape)

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            fake_result = f(fake_x)
            self.assertIsNot(fake_result, fake_x)
        self.assertTrue(called)

    def test_custom_op_out_tag_register_autograd(self):
        @torch.library.custom_op(
            "_torch_testing::out_tag_register_autograd",
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        def f(x: Tensor, *, out: Tensor) -> Tensor:
            out.copy_(x.sin())
            return out

        def backward(ctx, grad):
            return grad

        with self.assertRaisesRegex(
            RuntimeError, "Out variants do not support autograd"
        ):
            f.register_autograd(backward)

        with self.assertRaisesRegex(
            RuntimeError, "Out variants do not support autograd"
        ):
            torch.library.register_autograd(f, backward)

    def test_library_register_autograd_out_tag_low_level(self):
        with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
            lib.define(
                "out_tag_register_autograd_low_level(Tensor x, *, Tensor(a!) out) -> Tensor(a!)",
                tags=torch.Tag.out,
            )

            def backward(ctx, grad):
                return grad

            with self.assertRaisesRegex(
                RuntimeError, "Out variants do not support autograd"
            ):
                torch.library.register_autograd(
                    "_torch_testing::out_tag_register_autograd_low_level",
                    backward,
                    lib=lib,
                )

    def test_custom_op_out_tag_positional_mutable_arg(self):
        def f(x: Tensor, out: Tensor) -> Tensor:
            return out

        with self.assertRaisesRegex(ValueError, "keyword-only"):
            torch.library.custom_op(
                "_torch_testing::out_tag_positional_mutable_arg",
                f,
                mutates_args={"out"},
                tags=torch.Tag.out,
            )

    def test_custom_op_out_tag_no_mutable_out(self):
        def f(x: Tensor, *, out: Tensor) -> Tensor:
            return out

        with self.assertRaisesRegex(ValueError, "at least one"):
            torch.library.custom_op(
                "_torch_testing::out_tag_no_mutable_out",
                f,
                mutates_args=(),
                tags=torch.Tag.out,
            )

    def test_custom_op_out_tag_optional_mutable_out(self):
        def f(x: Tensor, *, out: Optional[Tensor]) -> Tensor:
            return x if out is None else out

        with self.assertRaisesRegex(ValueError, "only supports"):
            torch.library.custom_op(
                "_torch_testing::out_tag_optional_mutable_out",
                f,
                mutates_args={"out"},
                tags=torch.Tag.out,
            )

    def test_custom_op_out_tag_list_mutable_out(self):
        def f(x: Tensor, *, out: List[Tensor]) -> Tensor:
            return out[0]

        with self.assertRaisesRegex(ValueError, "only supports"):
            torch.library.custom_op(
                "_torch_testing::out_tag_list_mutable_out",
                f,
                mutates_args={"out"},
                tags=torch.Tag.out,
            )

    def test_custom_op_out_tag_manual_schema_requires_tensor_out(self):
        with self.assertRaisesRegex(ValueError, "only supports Tensor"):

            @torch.library.custom_op(
                "_torch_testing::out_tag_manual_schema_requires_tensor_out",
                mutates_args={"out"},
                schema="(Tensor x, *, int(a!) out) -> int(a!)",
                tags=torch.Tag.out,
            )
            def f(x, *, out):
                return out

    def test_custom_op_out_tag_return_mismatch(self):
        def f(x: Tensor, *, out1: Tensor, out2: Tensor) -> Tensor:
            return out1

        with self.assertRaisesRegex(ValueError, "return annotation"):
            torch.library.custom_op(
                "_torch_testing::out_tag_return_mismatch",
                f,
                mutates_args={"out1", "out2"},
                tags=torch.Tag.out,
            )

    def test_custom_op_out_tag_single_return_tuple_mismatch(self):
        def f(x: Tensor, *, out: Tensor) -> tuple[Tensor]:
            return (out,)

        with self.assertRaisesRegex(ValueError, "return annotation"):
            torch.library.custom_op(
                "_torch_testing::out_tag_single_return_tuple_mismatch",
                f,
                mutates_args={"out"},
                tags=torch.Tag.out,
            )

    def test_custom_op_out_tag_manual_schema(self):
        @torch.library.custom_op(
            "_torch_testing::out_tag_manual_schema",
            mutates_args={"out"},
            schema="(Tensor x, Tensor y, *, Tensor(a!) out) -> Tensor(a!)",
            tags=torch.Tag.out,
        )
        def f(x, y, *, out):
            out.copy_(x + y)
            return out

        self.assertIn(torch.Tag.out, f._opoverload.tags)
        schema = f._opoverload._schema
        self.assertTrue(schema.arguments[2].kwarg_only)
        self.assertTrue(schema.arguments[2].alias_info.is_write)
        self.assertTrue(schema.returns[0].alias_info.is_write)
        self.assertEqual(
            schema.arguments[2].alias_info.before_set,
            schema.returns[0].alias_info.before_set,
        )

        x = torch.randn(3)
        y = torch.randn(3)
        out = torch.empty_like(x)
        result = f(x, y, out=out)
        self.assertIs(result, out)
        self.assertEqual(out, x + y)

        with torch._subclasses.fake_tensor.FakeTensorMode():
            fake_x = torch.randn(3)
            fake_y = torch.randn(3)
            fake_out = torch.empty_like(fake_x)
            self.assertIs(f(fake_x, fake_y, out=fake_out), fake_out)

    def test_custom_op_out_tag_bad_manual_schema(self):
        with self.assertRaisesRegex(ValueError, "keyword-only"):

            @torch.library.custom_op(
                "_torch_testing::out_tag_bad_manual_schema",
                mutates_args={"out"},
                schema="(Tensor x, Tensor(a!) out) -> Tensor(a!)",
                tags=torch.Tag.out,
            )
            def f(x, out):
                return out

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_basic(self):
        @torch.library.custom_op("_torch_testing::add", mutates_args=())
        def add(x: Tensor, y: float) -> Tensor:
            x_np = x.numpy(force=True)
            out_np = x_np + y
            return torch.from_numpy(out_np).to(x.device)

        x = torch.randn(3)
        y = 3.14
        z = add(x, y)
        self.assertEqual(z, x + y)

        cpu_called = False

        @add.register_kernel("cpu")
        def _(x, y):
            nonlocal cpu_called
            cpu_called = True
            x_np = x.numpy()
            out_np = x_np + y
            return torch.from_numpy(out_np)

        z = add(x, y)
        self.assertEqual(z, x + y)
        self.assertTrue(cpu_called)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_no_grad_skips_autograd(self):
        @torch.library.custom_op("_torch_testing::add", mutates_args=())
        def add(x: Tensor, y: float) -> Tensor:
            x_np = x.numpy(force=True)
            out_np = x_np + y
            return torch.from_numpy(out_np).to(x.device)

        called = 0

        def setup_context(ctx, inputs, output):
            nonlocal called
            called += 1

        def backward(ctx, grad):
            raise AssertionError("should not be reached")

        add.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        with torch.no_grad():
            y = add(x, 2.0)
        self.assertEqual(called, 0)
        self.assertEqual(y, x + 2.0)

        x.requires_grad_(False)
        y = add(x, 2.0)
        self.assertEqual(called, 0)
        self.assertEqual(y, x + 2.0)

        x = torch.randn(3, requires_grad=True)
        y = add(x, 2.0)
        self.assertEqual(called, 1)
        self.assertEqual(y, x + 2.0)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @parametrize(
        "op_factory, opname",
        [
            subtest((torch.library.custom_op, "custom"), name="custom_op"),
            subtest((torch.library.triton_op, "triton"), name="triton_op"),
        ],
    )
    def test_register_autograd_incorrect_num_gradients(self, op_factory, opname):
        @op_factory(
            f"_torch_testing::incorrect_num_gradients_{opname}",
            mutates_args=(),
        )
        def f(x: Tensor) -> Tensor:
            return x.sin()

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad_output):
            return ()

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError,
            r"incorrect number of gradients \(expected 1, got 0\)",
        ):
            f(x).sum().backward()

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @parametrize(
        "op_factory, opname",
        [
            subtest((torch.library.custom_op, "custom"), name="custom_op"),
            subtest((torch.library.triton_op, "triton"), name="triton_op"),
        ],
    )
    def test_register_autograd_defaulted_inputs_full_gradients(
        self, op_factory, opname
    ):
        @op_factory(
            f"_torch_testing::defaulted_input_gradients_{opname}",
            mutates_args=(),
        )
        def f(
            x: Tensor,
            y: Optional[Tensor] = None,
            scale: float = 2.0,
            enabled: bool = False,
        ) -> Tensor:
            return x.sin()

        def setup_context(ctx, inputs, output):
            self.assertEqual(len(inputs), 4)
            self.assertIs(inputs[1], None)
            self.assertEqual(inputs[2], 2.0)
            self.assertFalse(inputs[3])
            (x, _, _, _) = inputs
            ctx.save_for_backward(x)

        def backward(ctx, grad_output):
            self.assertEqual(ctx.needs_input_grad, (True,))
            (x,) = ctx.saved_tensors
            return grad_output * x.cos(), None, None, None

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        f(x).sum().backward()
        self.assertEqual(x.grad, x.cos())

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @parametrize(
        "op_factory, opname",
        [
            subtest((torch.library.custom_op, "custom"), name="custom_op"),
            subtest((torch.library.triton_op, "triton"), name="triton_op"),
        ],
    )
    def test_register_autograd_defaulted_inputs_actual_gradients(
        self, op_factory, opname
    ):
        @op_factory(
            f"_torch_testing::defaulted_input_actual_gradients_{opname}",
            mutates_args=(),
        )
        def f(
            x: Tensor,
            y: Optional[Tensor] = None,
            scale: float = 2.0,
            enabled: bool = False,
        ) -> Tensor:
            return x.sin()

        def setup_context(ctx, inputs, output):
            self.assertEqual(len(inputs), 4)
            (x, _, _, _) = inputs
            ctx.save_for_backward(x)

        def backward(ctx, grad_output):
            self.assertEqual(ctx.needs_input_grad, (True,))
            (x,) = ctx.saved_tensors
            return grad_output * x.cos()

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        f(x).sum().backward()
        self.assertEqual(x.grad, x.cos())

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @parametrize(
        "op_factory, opname",
        [
            subtest((torch.library.custom_op, "custom"), name="custom_op"),
            subtest((torch.library.triton_op, "triton"), name="triton_op"),
        ],
    )
    def test_register_autograd_defaulted_inputs_too_few_gradients(
        self, op_factory, opname
    ):
        @op_factory(
            f"_torch_testing::defaulted_input_too_few_gradients_{opname}",
            mutates_args=(),
        )
        def f(
            x: Tensor,
            y: Optional[Tensor] = None,
            scale: float = 2.0,
            enabled: bool = False,
        ) -> Tensor:
            return x.sin()

        def setup_context(ctx, inputs, output):
            (x, _, _, _) = inputs
            ctx.save_for_backward(x)

        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * x.cos(), None, None

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError,
            r"incorrect number of gradients \(expected 1 or 4, got 3\)",
        ):
            f(x).sum().backward()

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @parametrize(
        "op_factory, opname",
        [
            subtest((torch.library.custom_op, "custom"), name="custom_op"),
            subtest((torch.library.triton_op, "triton"), name="triton_op"),
        ],
    )
    def test_register_autograd_defaulted_inputs_non_none_gradient(
        self, op_factory, opname
    ):
        @op_factory(
            f"_torch_testing::defaulted_input_non_none_gradient_{opname}",
            mutates_args=(),
        )
        def f(x: Tensor, y: Optional[Tensor] = None) -> Tensor:
            return x.sin()

        def setup_context(ctx, inputs, output):
            (x, _) = inputs
            ctx.save_for_backward(x)

        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * x.cos(), grad_output

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError,
            "returned a non-None gradient for an input that was not passed",
        ):
            f(x).sum().backward()

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_autograd_pt_metadata_ctx_attr_is_not_tensorlist(self):
        @torch.library.custom_op(
            "_torch_testing::pt_metadata_ctx_attr_is_not_tensorlist",
            mutates_args=(),
        )
        def f(x: Tensor, y: Optional[Tensor] = None) -> Tensor:
            return x.sin()

        def setup_context(ctx, inputs, output):
            ctx._pt_metadata = "user attr"
            (x, _) = inputs
            ctx.save_for_backward(x)

        def backward(ctx, grad_output):
            self.assertEqual(ctx._pt_metadata, "user attr")
            (x,) = ctx.saved_tensors
            return grad_output * x.cos(), None

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        f(x).sum().backward()
        self.assertEqual(x.grad, x.cos())

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_autograd_tensorlist_defaulted_input(self):
        @torch.library.custom_op(
            "_torch_testing::tensorlist_defaulted_input_gradients",
            mutates_args=(),
        )
        def f(xs: list[Tensor], scale: float = 2.0) -> Tensor:
            return sum(x.sin() for x in xs) * scale

        def setup_context(ctx, inputs, output):
            xs, scale = inputs
            self.assertIn(scale, (2.0, 3.0))
            ctx.save_for_backward(*xs)
            ctx.scale = scale

        def backward(ctx, grad_output):
            if ctx.scale == 2.0:
                self.assertEqual(ctx.needs_input_grad, ([True, True],))
            else:
                self.assertEqual(ctx.needs_input_grad, ([True, True], False))
            grads = [grad_output * x.cos() * ctx.scale for x in ctx.saved_tensors]
            return grads, None

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3, requires_grad=True)
        f([x, y]).sum().backward()
        self.assertEqual(x.grad, x.cos() * 2.0)
        self.assertEqual(y.grad, y.cos() * 2.0)

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3, requires_grad=True)
        f([x, y], 3.0).sum().backward()
        self.assertEqual(x.grad, x.cos() * 3.0)
        self.assertEqual(y.grad, y.cos() * 3.0)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_autograd_tensorlist_return_defaulted_input(self):
        @torch.library.custom_op(
            "_torch_testing::tensorlist_return_defaulted_input_gradients",
            mutates_args=(),
        )
        def f(x: Tensor, scale: float = 2.0) -> list[Tensor]:
            return [x.sin() * scale, x.cos() * scale]

        def setup_context(ctx, inputs, output):
            x, scale = inputs
            ctx.save_for_backward(x)
            ctx.scale = scale

        def backward(ctx, grad_outputs):
            if ctx.scale == 2.0:
                self.assertEqual(ctx.needs_input_grad, (True,))
            else:
                self.assertEqual(ctx.needs_input_grad, (True, False))
            (x,) = ctx.saved_tensors
            grad_x = (
                grad_outputs[0] * x.cos() * ctx.scale
                - grad_outputs[1] * x.sin() * ctx.scale
            )
            return grad_x, None

        f.register_autograd(backward, setup_context=setup_context)

        x = torch.randn(3, requires_grad=True)
        y0, y1 = f(x, 3.0)
        (y0.sum() + y1.sum()).backward()
        self.assertEqual(x.grad, (x.cos() - x.sin()) * 3.0)

        x = torch.randn(3, requires_grad=True)
        y0, y1 = f(x)
        (y0.sum() + y1.sum()).backward()
        self.assertEqual(x.grad, (x.cos() - x.sin()) * 2.0)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_manual_schema(self):
        @torch.library.custom_op(
            "_torch_testing::add",
            mutates_args=(),
            schema="(Tensor x, float y) -> Tensor",
        )
        def add(x, y):
            x_np = x.numpy(force=True)
            out_np = x_np + y
            return torch.from_numpy(out_np).to(x.device)

        x = torch.randn(3)
        y = 3.14
        z = add(x, y)
        self.assertEqual(z, x + y)

        @torch.library.custom_op(
            "_torch_testing::sin_",
            mutates_args=["x"],
            schema="(Tensor(a!) x) -> ()",
        )
        def sin_(x):
            x_np = x.numpy()
            np.sin(x_np, out=x_np)

        x = torch.randn(3)
        expected = x.sin()
        sin_(x)
        self.assertEqual(x, expected)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_subclass_accessor_view_error(self):
        @torch.library.custom_op(
            "_torch_testing::_failing_two_tensor_accessor",
            mutates_args=(),
            schema="(Tensor(a) tx, SymInt idx) -> Tensor(a)",
        )
        def _failing_two_tensor_accessor(tx, idx):
            return tx.view_as(tx)

        def noop(*args):
            pass

        _failing_two_tensor_accessor.register_autograd(noop, setup_context=noop)

        t = torch.rand(2)
        with self.assertRaisesRegex(
            RuntimeError, "Custom ops that are views do not support SymInt."
        ):
            torch.ops._torch_testing._failing_two_tensor_accessor(t, 2)

        @torch.library.custom_op(
            "_torch_testing::_failing_two_tensor_accessor_list",
            mutates_args=(),
            schema="(Tensor(a) tx, SymInt[] idx) -> Tensor(a)",
        )
        def _failing_two_tensor_accessor_list(tx, idx):
            return tx.view_as(tx)

        def noop(*args):
            pass

        _failing_two_tensor_accessor_list.register_autograd(noop, setup_context=noop)

        t = torch.rand(2)
        with self.assertRaisesRegex(
            RuntimeError, "Custom ops that are views do not support SymInt."
        ):
            torch.ops._torch_testing._failing_two_tensor_accessor_list(t, (2,))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_subclass_accessor_view(self):
        class MyTwoTensor(TwoTensor):
            @classmethod
            def __torch_dispatch__(cls, func, types, args, kwargs):
                if func is torch.ops._torch_testing._two_tensor_accessor.default:
                    self.assertIsInstance(args[0], MyTwoTensor)
                    self.assertIn(args[1], (0, 1))
                    if args[1] == 0:
                        res = args[0].a
                    else:
                        res = args[0].b
                    # Always return a fresh Tensor!
                    return res.view_as(res)
                return super().__torch_dispatch__(func, types, args, kwargs)

        @torch.library.custom_op(
            "_torch_testing::_two_tensor_accessor",
            mutates_args=(),
            schema="(Tensor(a) tx, int idx) -> Tensor(a)",
        )
        def _two_tensor_accessor(tx, idx):
            raise RuntimeError("Should never be called")

        def backward(ctx, gO):
            gI = gO.clone()
            if ctx.idx == 0:
                return MyTwoTensor(gI, torch.zeros_like(gO)), None
            else:
                return MyTwoTensor(torch.zeros_like(gO), gI), None

        def setup_ctx(ctx, inputs, output):
            ctx._is_pure_view = True
            ctx.idx = inputs[1]

        _two_tensor_accessor.register_autograd(backward, setup_context=setup_ctx)

        x = torch.rand(3)
        y = torch.rand(3)
        z = MyTwoTensor(x, y, requires_grad=True)
        res = torch.ops._torch_testing._two_tensor_accessor(z, 0)
        res.sum().backward()
        self.assertEqual(res, x)
        self.assertTrue(res._is_view())
        self.assertTrue(res._base is z)
        self.assertEqual(z.grad, torch.ones_like(z.grad))

        res = torch.ops._torch_testing._two_tensor_accessor(z, 1)
        res.sum().backward()
        self.assertEqual(res, y)
        self.assertTrue(res._is_view())
        self.assertTrue(res._base is z)
        self.assertEqual(z.grad, TwoTensor(torch.ones(3), torch.ones(3)))

        leaf = MyTwoTensor(torch.rand(3), torch.rand(3), requires_grad=True)
        non_leaf = leaf.clone()
        view_a = torch.ops._torch_testing._two_tensor_accessor(non_leaf, 0)
        self.assertTrue(view_a._is_view())
        self.assertTrue(view_a._base is non_leaf)
        view_a *= 2
        self.assertEqual(non_leaf.a, view_a)
        self.assertNotEqual(leaf.a, view_a)
        non_leaf.sum().backward()
        self.assertEqual(leaf.grad, MyTwoTensor(2 * torch.ones(3), torch.ones(3)))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_kwarg_only_tensors(self):
        with self.assertRaisesRegex(NotImplementedError, "kwarg-only Tensor args"):

            @torch.library.custom_op("_torch_testing::foo", mutates_args=())
            def foo(x: Tensor, *, y: int, z: Tensor) -> Tensor:
                pass

        with self.assertRaisesRegex(NotImplementedError, "kwarg-only Tensor args"):

            @torch.library.custom_op("_torch_testing::foo", mutates_args=())
            def foo2(x: Tensor, *, y: int, z: Optional[Tensor]) -> Tensor:
                pass

        with self.assertRaisesRegex(NotImplementedError, "kwarg-only Tensor args"):

            @torch.library.custom_op("_torch_testing::foo", mutates_args=())
            def foo3(x: Tensor, *, y: int, z: List[Tensor]) -> Tensor:
                pass

        with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
            lib.define("foo(Tensor x, *, Tensor y) -> Tensor")
            with self.assertRaisesRegex(NotImplementedError, "kwarg-only Tensor args"):
                torch.library.register_autograd(
                    "_torch_testing::foo",
                    lambda grad: grad,
                    setup_context=lambda ctx, inputs, keyword_only_inputs, output: None,
                )

            with self.assertRaisesRegex(NotImplementedError, "kwarg-only Tensor args"):
                torch.library.register_vmap(
                    "_torch_testing::foo",
                    lambda info, in_dims, x, *, y: (x, 0),
                )

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_autograd_kwargonly_low_level(self):
        with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
            lib.define("foo(Tensor x, *, float y) -> Tensor")
            called = False

            def foo_impl(x, *, y):
                return x * y

            lib.impl("foo", foo_impl, "CPU")

            def backward(ctx, grad):
                nonlocal called
                called = True
                return grad * ctx.y

            def setup_context(ctx, inputs, keyword_only_inputs, output):
                if tuple(keyword_only_inputs.keys()) != ("y",):
                    raise AssertionError(
                        f"expected keyword_only_inputs.keys() == ('y',), got {tuple(keyword_only_inputs.keys())}"
                    )
                ctx.y = keyword_only_inputs["y"]

            torch.library.register_autograd(
                "_torch_testing::foo", backward, setup_context=setup_context, lib=lib
            )

            x = torch.randn(3, requires_grad=True)
            torch.ops._torch_testing.foo(x, y=3.14).sum().backward()
            self.assertTrue(called)
            self.assertEqual(x.grad, torch.tensor([3.14, 3.14, 3.14]))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_autograd_defaults(self):
        with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
            lib.define("foo(Tensor w, int x = 2, *, int y = 3, int z) -> Tensor")

            def foo_impl(w, x=2, *, y=3, z):
                return w * x * y * z

            lib.impl("foo", foo_impl, "CPU")

            called = False

            def backward(ctx, grad):
                nonlocal called
                called = True
                return grad * ctx.c

            def setup_context(ctx, inputs, keyword_only_inputs, output):
                if len(inputs) != 2:
                    raise AssertionError(
                        f"expected len(inputs) == 2, got {len(inputs)}"
                    )
                if inputs[1] != 2:
                    raise AssertionError(f"expected inputs[1] == 2, got {inputs[1]}")
                if keyword_only_inputs != {"y": 3, "z": 42}:
                    raise AssertionError(
                        f"expected keyword_only_inputs == {{'y': 3, 'z': 42}}, got {keyword_only_inputs}"
                    )
                ctx.c = keyword_only_inputs["y"] * keyword_only_inputs["z"] * inputs[1]

            torch.library.register_autograd(
                "_torch_testing::foo", backward, setup_context=setup_context, lib=lib
            )

            w = torch.randn(3, requires_grad=True)
            torch.ops._torch_testing.foo(w, z=42).sum().backward()
            self.assertTrue(called)
            self.assertEqual(w.grad, torch.full_like(w, 2 * 3 * 42))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_manual_schema_error(self):
        with self.assertRaisesRegex(ValueError, "the op mutates {'x'}"):

            @torch.library.custom_op(
                "_torch_testing::sin_",
                mutates_args=(),
                schema="(Tensor(a!) x) -> ()",
            )
            def sin_(x):
                x_np = x.numpy()
                np.sin(x_np, out=x_np)

    def test_supports_tensorlist(self):
        @torch._library.autograd.supports_tensorlist
        class Stack(torch.autograd.Function):
            @staticmethod
            def forward(ctx, xs):
                ctx.num_xs = len(xs)
                return torch.stack(xs)

            @staticmethod
            def backward(ctx, grad):
                expected = ([True] * ctx.num_xs,)
                self.assertEqual(ctx.needs_input_grad, expected)
                return list(grad.unbind(0))

        # call two applies, do a backward on the first
        def t():
            return torch.randn([], requires_grad=True)

        xs0 = [t(), t(), t()]
        xs1 = [t(), t(), t(), t()]
        y0 = Stack.apply(xs0)
        y1 = Stack.apply(xs1)
        grads = torch.autograd.grad(y0.sum(), xs0)
        self.assertEqual(grads, [torch.tensor(1.0) for _ in range(3)])

        # call one apply, do multiple backwards
        xs = [t(), t(), t()]
        y = Stack.apply(xs)
        _ = torch.autograd.grad(y.sum(), xs, retain_graph=True)
        _ = torch.autograd.grad(y.sum(), xs, retain_graph=True)
        grads = torch.autograd.grad(y.sum(), xs, retain_graph=True)
        self.assertEqual(grads, [torch.tensor(1.0) for _ in range(3)])

        # error: on access forward, backward directly
        with self.assertRaisesRegex(NotImplementedError, "Function.forward directly"):
            Stack.forward(None, xs)
        with self.assertRaisesRegex(NotImplementedError, "Function.backward directly"):
            Stack.backward(None, xs)

        # the recursive case
        @torch._library.autograd.supports_tensorlist
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, xs):
                if len(xs) > 1:
                    return Foo.apply(xs[1:])
                ctx.len_xs = len(xs)
                return xs[0].sin()

            @staticmethod
            def backward(ctx, grad):
                result = [None] * ctx.len_xs
                result[-1] = grad.cos()
                return result

        # should work
        result = Foo.apply(xs)
        expected = xs[-1].sin()
        self.assertEqual(result, expected)

        # recursive on backward
        @torch._library.autograd.supports_tensorlist
        class Bar(torch.autograd.Function):
            @staticmethod
            def forward(ctx, xs):
                return [xs[i] + i for i in range(len(xs))]

            @staticmethod
            def backward(ctx, grads):
                f1 = Bar.apply(grads[:2])
                f2 = Bar.apply(grads[2:])
                return f1 + f2

        xs = [torch.tensor(0.0, requires_grad=True) for _ in range(5)]
        ys = Bar.apply(xs)
        sum(ys).backward()
        result = [xi.grad for xi in xs]
        self.assertEqual(result, torch.tensor([1.0, 2, 1, 2, 3]).unbind(0))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_default_values(self):
        defaults = []

        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(
            x: Tensor,
            a: Optional[int] = None,
            b: float = 3.14,
            c: bool = True,
            d: int = 3,
            e: str = "foo",
            f: torch.dtype = torch.float,
            g: torch.dtype = torch.float32,
            h: torch.dtype = torch.int,
            i: torch.device = torch.device("cpu:0"),
            j: torch.device = "cpu",
        ) -> Tensor:
            defaults.extend([a, b, c, d, e, f, g, h, i, j])
            return x.clone()

        x = torch.randn(3)
        f(x)
        self.assertEqual(
            defaults,
            [
                None,
                3.14,
                True,
                3,
                "foo",
                torch.float,
                torch.float32,
                torch.int,
                torch.device("cpu:0"),
                "cpu",
            ],
        )
        default_values = [
            arg.default_value
            for arg in torch.ops._torch_testing.f.default._schema.arguments
        ]
        # enum values taken from c10/core/ScalarType.h
        type_enum = {
            "float": 6,
            "int": 3,
        }
        self.assertEqual(
            default_values,
            [
                None,
                None,
                3.14,
                True,
                3,
                "foo",
                type_enum["float"],
                type_enum["float"],
                type_enum["int"],
                torch.device("cpu:0"),
                torch.device("cpu"),
            ],
        )

    def test_mutated_error(self):
        with self.assertRaisesRegex(
            ValueError, r".*{'y'} in mutates_args were not found"
        ):

            @torch.library.custom_op(
                "_torch_testing::numpy_sin_inplace",
                mutates_args={"y"},
                device_types="cpu",
            )
            def numpy_sin_inplace(x: Tensor) -> None:
                x_np = x.numpy()
                np.sin(x_np, out=x_np)

    def test_mutated(self):
        @torch.library.custom_op(
            "_torch_testing::numpy_sin_inplace", mutates_args={"x"}, device_types="cpu"
        )
        def numpy_sin_inplace(x: Tensor) -> None:
            x_np = x.numpy()
            np.sin(x_np, out=x_np)

        x = torch.randn(3)
        version = x._version
        expected = x.sin()
        numpy_sin_inplace(x)
        self.assertEqual(x, expected)
        self.assertGreater(x._version, version)

        @torch.library.custom_op("_torch_testing::f", mutates_args={"y", "z", "w"})
        def f(
            x: Tensor, y: Optional[Tensor], z: List[Tensor], w: List[Optional[Tensor]]
        ) -> None:
            return

        x = torch.randn(3)
        y = torch.randn(3)
        z = [torch.randn(3), torch.randn(3)]
        w = [torch.randn(3), None, torch.randn(3)]
        initial_versions = pytree.tree_map_only(
            torch.Tensor, lambda x: x._version, (x, y, z, w)
        )
        f(x, y, z, w)
        new_versions = pytree.tree_map_only(
            torch.Tensor, lambda x: x._version, (x, y, z, w)
        )

        self.assertEqual(initial_versions[0], new_versions[0])
        initial_versions, _ = pytree.tree_flatten(initial_versions[1:])
        new_versions, _ = pytree.tree_flatten(new_versions[1:])
        for prev, after in zip(initial_versions, new_versions):
            if prev is None and after is None:
                continue
            self.assertGreater(after, prev)

    @skipIfTorchDynamo("recursive dynamo")
    def test_mutated_optional_list(self):
        @torch.library.custom_op(
            "_torch_testing::mutated_optional_list", mutates_args={"y"}
        )
        def g(x: Tensor, y: Optional[List[Tensor]]) -> None:
            if y is not None:
                y[1].copy_(x + 1)
            return None

        x = torch.randn(3)
        y = [torch.randn(3), torch.randn(3)]
        initial_versions = pytree.tree_map_only(
            torch.Tensor, lambda x: x._version, (x, y)
        )
        g(x, y)
        new_versions = pytree.tree_map_only(torch.Tensor, lambda x: x._version, (x, y))
        self.assertEqual(initial_versions[0], new_versions[0])
        for prev, after in zip(initial_versions[1], new_versions[1]):
            self.assertGreater(after, prev)
        self.assertEqual(y[1], x + 1)

        g(x, None)
        new_versions = pytree.tree_map_only(torch.Tensor, lambda x: x._version, (x, y))
        self.assertEqual(initial_versions[0], new_versions[0])

        compiled_g = torch.compile(g, backend="aot_eager", fullgraph=True)
        x = torch.randn(3)
        y = [torch.randn(3), torch.randn(3)]
        compiled_g(x, y)
        self.assertEqual(y[1], x + 1)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_mutated_optional_arg_default_none(self):
        @torch.library.custom_op(
            "_torch_testing::copy_optional_out", mutates_args={"out"}
        )
        def copy_optional_out(x: Tensor, out: Optional[Tensor] = None) -> Tensor:
            if out is not None:
                out.copy_(x)
                return x.new_empty(0)
            return x.clone()

        x = torch.randn(3)
        self.assertEqual(copy_optional_out(x), x)

        out = torch.empty_like(x)
        version = out._version
        result = copy_optional_out(x, out=out)
        self.assertEqual(result.numel(), 0)
        self.assertEqual(out, x)
        self.assertGreater(out._version, version)

    def test_mutated_version_bump_does_not_fill_all_defaults(self):
        @torch.library.custom_op(
            "_torch_testing::mutated_fastpath", mutates_args={"x", "ys"}
        )
        def mutated_fastpath(
            x: Tensor,
            a: Tensor,
            b: Tensor,
            c: Tensor,
            d: Tensor,
            ys: List[Tensor],
        ) -> None:
            pass

        @torch.library.custom_op(
            "_torch_testing::mutated_fastpath_out",
            mutates_args={"out"},
            tags=torch.Tag.out,
        )
        def mutated_fastpath_out(x: Tensor, *, out: Tensor) -> Tensor:
            out.copy_(x)
            return out

        @torch.library.custom_op(
            "_torch_testing::mutated_fastpath_default", mutates_args={"out"}
        )
        def mutated_fastpath_default(x: Tensor, out: Optional[Tensor] = None) -> Tensor:
            if out is None:
                return x.clone()
            out.copy_(x)
            return out

        x = torch.randn(3)
        args = [torch.randn(3) for _ in range(4)]
        ys = [torch.randn(3), torch.randn(3)]
        out = torch.empty_like(x)

        initial_versions = pytree.tree_map_only(
            torch.Tensor, lambda t: t._version, (x, ys, out)
        )
        with patch(
            "torch._library.utils.fill_defaults",
            side_effect=AssertionError("unexpected fill_defaults"),
        ):
            mutated_fastpath(
                x=x,
                a=args[0],
                b=args[1],
                c=args[2],
                d=args[3],
                ys=ys,
            )
            mutated_fastpath_out(x, out=out)
            self.assertEqual(mutated_fastpath_default(x), x)
        new_versions = pytree.tree_map_only(
            torch.Tensor, lambda t: t._version, (x, ys, out)
        )

        self.assertGreater(new_versions[0], initial_versions[0])
        for new_version, initial_version in zip(new_versions[1], initial_versions[1]):
            self.assertGreater(new_version, initial_version)
        self.assertGreater(new_versions[2], initial_versions[2])

    def test_mutated_no_warning(self):
        # Run in subprocess since the warning is emitted only once
        script = """\
import warnings
import torch
from torch import Tensor

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    torch.set_warn_always(True)

    @torch.library.custom_op("mylib::func", mutates_args=("x",))
    def func(x: Tensor) -> None:
        x.add_(1)

    if len(w) > 0:
        raise AssertionError(f"Unexpected warning: {w[0].message}")
"""
        try:
            subprocess.check_output(
                [sys.executable, "-c", script],
                stderr=subprocess.STDOUT,
                cwd=os.path.dirname(os.path.realpath(__file__)),
            )
        except subprocess.CalledProcessError as e:
            self.fail(e.output.decode("utf-8"))

    def test_mutated_unknown(self):
        @torch.library.custom_op(
            "_torch_testing::f", mutates_args="unknown", device_types="cpu"
        )
        def f(x: Tensor) -> None:
            x_np = x.numpy()
            np.sin(x_np, out=x_np)

        x = torch.randn(3)
        version = x._version
        expected = x.sin()
        f(x)
        self.assertEqual(x, expected)
        self.assertGreater(x._version, version)

        @torch.library.custom_op("_torch_testing::f2", mutates_args="unknown")
        def f2(
            x: Tensor, y: Optional[Tensor], z: List[Tensor], w: List[Optional[Tensor]]
        ) -> None:
            return

        x = torch.randn(3)
        y = torch.randn(3)
        z = [torch.randn(3), torch.randn(3)]
        w = [torch.randn(3), None, torch.randn(3)]
        initial_versions = pytree.tree_map_only(
            torch.Tensor, lambda x: x._version, (x, y, z, w)
        )
        f2(x, y, z, w)
        new_versions = pytree.tree_map_only(
            torch.Tensor, lambda x: x._version, (x, y, z, w)
        )

        initial_versions, _ = pytree.tree_flatten(initial_versions)
        new_versions, _ = pytree.tree_flatten(new_versions)
        for prev, after in zip(initial_versions, new_versions):
            if prev is None and after is None:
                continue
            self.assertGreater(after, prev)

        with self.assertRaisesRegex(ValueError, "string"):

            @torch.library.custom_op("_torch_testing::f3", mutates_args="x")
            def f3(x: Tensor) -> None:
                return

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_torch_dispatch_rule_subclass(self):
        from torch.testing._internal.two_tensor import TwoTensor

        @torch.library.custom_op("mylib::foo", mutates_args={})
        def f(x: torch.Tensor) -> torch.Tensor:
            return x.sin()

        x = torch.randn(3)
        y = torch.randn(3)
        z = TwoTensor(x, y)

        with torch.library._scoped_library("mylib", "FRAGMENT") as m:
            called = 0

            def TwoTensor_foo(cls, func, types, args, kwargs):
                nonlocal called
                if cls is not TwoTensor:
                    raise AssertionError(f"expected cls is TwoTensor, got {cls}")
                called += 1
                return x.sin()

            m._register_torch_dispatch_rule("foo", TwoTensor, TwoTensor_foo)

            out = f(z)
            out2 = z.cos()

        self.assertEqual(called, 1)

    @skipIfTorchDynamo("This test exercises eager tensor subclass dispatch")
    def test_dispatch_from_optional_tensor_list(self):
        with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
            name = "dispatch_from_optional_tensor_list"
            lib.define(f"{name}(Tensor x, Tensor[]? tensors=None) -> Tensor")
            lib.impl(name, lambda x, tensors=None: x.clone(), "CPU")
            lib._register_torch_dispatch_rule(
                name, TwoTensor, lambda cls, func, types, args, kwargs: args[0].neg()
            )
            op = torch.ops._torch_testing.dispatch_from_optional_tensor_list.default

            x = torch.ones(3)
            self.assertEqual(op(x), x)
            self.assertEqual(op(x, []), x)
            self.assertEqual(op(x, [x]), x)
            # The list is the only source of the Python dispatch key.
            self.assertEqual(op(x, [TwoTensor(x, x)]), -x)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_torch_dispatch_rule_mode(self):
        from torch.testing._internal.two_tensor import TwoTensorMode

        @torch.library.custom_op("mylib::foo", mutates_args={})
        def f(x: torch.Tensor) -> torch.Tensor:
            return x.sin()

        x = torch.randn(3)

        with torch.library._scoped_library("mylib", "FRAGMENT") as m:
            called = 0

            def TwoTensor_foo(mode, func, types, args, kwargs):
                nonlocal called
                called += 1
                return x.sin()

            m._register_torch_dispatch_rule("foo", TwoTensorMode, TwoTensor_foo)

            with TwoTensorMode():
                out = f(x)
                out2 = x.cos()

        self.assertEqual(called, 1)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @parametrize("idx", [0, 1, 2, 3, 4, 5])
    def test_library_register_fake_source(self, idx):
        opname = f"source{idx}"
        op = getattr(torch.ops._torch_testing, opname).default
        entry = torch._library.simple_registry.singleton.find(op._name)
        source = entry.fake_impl.kernel.source
        if source is None:
            raise AssertionError("expected source to be not None")
        self.assertTrue("custom_op_db.py" in source)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @torch._dynamo.config.patch(fake_tensor_cache_enabled=False)
    @parametrize("profile_op", ["custom", "aten"])
    def test_library_register_fake(self, profile_op):
        for mode in ["function", "qualname", "opoverload"]:
            opname = f"register_fake_{mode}_{profile_op}"
            qualname = f"_torch_testing::{opname}"

            @torch.library.custom_op(qualname, mutates_args=())
            def add(x: Tensor, y: float) -> Tensor:
                x_np = x.cpu().numpy()
                out_np = x_np + y
                return torch.from_numpy(out_np).to(x.device)

            called = False

            if mode == "function":
                dec = torch.library.register_fake(add)
                self.assertIsNotNone(dec)
            elif mode == "qualname":
                dec = torch.library.register_fake(qualname)
                self.assertIsNotNone(dec)
            elif mode == "opoverload":
                dec = torch.library.register_fake(
                    getattr(torch.ops._torch_testing, opname).default
                )
                self.assertIsNotNone(dec)
            else:
                raise AssertionError("should not get here")

            @dec
            def _(x, y):
                nonlocal called
                called = True
                return torch.empty_like(x)

            with FakeTensorMode():
                x = torch.randn(3)
                y = 3.14
                z = add(x, y)
                self.assertEqual(z.shape, x.shape)
                self.assertTrue(called)

                op = (
                    add._opoverload
                    if profile_op == "custom"
                    else torch.ops.aten.add.Tensor
                )
                args = (x, y) if profile_op == "custom" else (x, x)

                def profiled_kernel(func, mode, x, y):
                    self.assertIs(func, op)
                    with mode:
                        return x.new_empty(x.numel() + 1)

                profiles = SimpleNamespace(
                    data={op}, generic_fake_kernel=profiled_kernel
                )
                with torch._dynamo.config.patch(_custom_ops_profile=profiles):
                    called = False
                    self.assertEqual(op(*args).shape, (4,))
                    self.assertFalse(called)
                    profiles.data.clear()
                    self.assertEqual(op(*args).shape, (3,))
                    self.assertEqual(called, profile_op == "custom")
                    profiles.data.add(op)
                    self.assertEqual(op(*args).shape, (4,))
                    with torch._dynamo.config.patch(_custom_ops_profile=None):
                        self.assertEqual(op(*args).shape, (3,))
                    self.assertEqual(op(*args).shape, (4,))
                self.assertEqual(op(*args).shape, (3,))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_torch_dispatch(self):
        for mode in ["function", "qualname", "opoverload"]:

            class MyMode(torch.utils._python_dispatch.TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    return func(*args, **kwargs)

            @torch.library.custom_op("_torch_testing::add", mutates_args=())
            def add(x: Tensor, y: float) -> Tensor:
                x_np = x.cpu().numpy()
                out_np = x_np + y
                return torch.from_numpy(out_np).to(x.device)

            called = False

            if mode == "function":
                dec = torch.library.register_torch_dispatch(add, MyMode)
                self.assertIsNotNone(dec)
            elif mode == "qualname":
                dec = torch.library.register_torch_dispatch(
                    "_torch_testing::add", MyMode
                )
                self.assertIsNotNone(dec)
            elif mode == "opoverload":
                dec = torch.library.register_torch_dispatch(
                    torch.ops._torch_testing.add.default, MyMode
                )
                self.assertIsNotNone(dec)
            else:
                raise AssertionError("should not get here")

            @dec
            def _(mode, func, types, args, kwargs):
                nonlocal called
                called = True
                return func(*args, **kwargs)

            with MyMode():
                x = torch.randn(3)
                y = 3.14
                z = add(x, y)
                self.assertEqual(z.shape, x.shape)
                self.assertTrue(called)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_torch_dispatch_low_level(self):
        modes = ["qualname", "opoverload"]
        calls = ["decorator", "function"]
        device_types_options = [("cpu", "cuda"), "cpu", None]

        for mode, call, device_types in itertools.product(
            modes, calls, device_types_options
        ):
            with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
                lib.define("add10(Tensor x, float y) -> Tensor")

                if mode == "qualname":
                    op = "_torch_testing::add10"
                else:
                    if mode != "opoverload":
                        raise AssertionError(
                            f"expected mode == 'opoverload', got {mode!r}"
                        )
                    op = torch.ops._torch_testing.add10.default

                called = False

                class MyMode(torch.utils._python_dispatch.TorchDispatchMode):
                    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                        return func(*args, **kwargs)

                if call == "decorator":

                    @torch.library.register_torch_dispatch(op, MyMode, lib=lib)
                    def _(mode, func, types, args, kwargs):
                        x, y = args
                        nonlocal called
                        called = True
                        return x + y

                else:
                    if call != "function":
                        raise AssertionError(
                            f"expected call == 'function', got {call!r}"
                        )

                    def add_stuff(mode, func, types, args, kwargs):
                        x, y = args
                        nonlocal called
                        called = True
                        return x + y

                    torch.library.register_torch_dispatch(
                        op, MyMode, add_stuff, lib=lib
                    )

                x = torch.randn(3)
                y = 3.14
                with MyMode():
                    z = torch.ops._torch_testing.add10.default(x, y)
                self.assertEqual(z, x + y)
                self.assertTrue(called)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_kernel(self):
        modes = ["function", "qualname", "opoverload"]
        calls = ["decorator", "function"]
        device_types_options = ["cpu", None]

        for mode, call, device_types in itertools.product(
            modes, calls, device_types_options
        ):

            @torch.library.custom_op(
                "_torch_testing::add", mutates_args=(), device_types="cuda"
            )
            def add(x: Tensor, y: float) -> Tensor:
                x_np = x.cpu().numpy()
                out_np = x_np + y
                return torch.from_numpy(out_np).to(x.device)

            if mode == "function":
                op = add
            elif mode == "qualname":
                op = "_torch_testing::add"
            else:
                if mode != "opoverload":
                    raise AssertionError(f"expected mode == 'opoverload', got {mode!r}")
                op = torch.ops._torch_testing.add.default

            called = False

            if call == "decorator":

                @torch.library.register_kernel(op, device_types)
                def _(x, y):
                    nonlocal called
                    called = True
                    x_np = x.numpy()
                    out_np = x_np + y
                    return torch.from_numpy(out_np)

            else:
                if call != "function":
                    raise AssertionError(f"expected call == 'function', got {call!r}")

                def add_cpu(x, y):
                    nonlocal called
                    called = True
                    x_np = x.numpy()
                    out_np = x_np + y
                    return torch.from_numpy(out_np)

                torch.library.register_kernel(op, device_types, add_cpu)

            x = torch.randn(3)
            y = 3.14
            z = add(x, y)
            self.assertEqual(z, x + y)
            self.assertTrue(called)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_kernel_low_level(self):
        modes = ["qualname", "opoverload"]
        calls = ["decorator", "function"]
        device_types_options = [("cpu", "cuda"), "cpu", None]

        for mode, call, device_types in itertools.product(
            modes, calls, device_types_options
        ):
            with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
                lib.define("add9(Tensor x, float y) -> Tensor")

                if mode == "qualname":
                    op = "_torch_testing::add9"
                else:
                    if mode != "opoverload":
                        raise AssertionError(
                            f"expected mode == 'opoverload', got {mode!r}"
                        )
                    op = torch.ops._torch_testing.add9.default

                called = False

                if call == "decorator":

                    @torch.library.register_kernel(op, device_types, lib=lib)
                    def _(x, y):
                        nonlocal called
                        called = True
                        x_np = x.numpy()
                        out_np = x_np + y
                        return torch.from_numpy(out_np)

                else:
                    if call != "function":
                        raise AssertionError(
                            f"expected call == 'function', got {call!r}"
                        )

                    def add_cpu(x, y):
                        nonlocal called
                        called = True
                        x_np = x.numpy()
                        out_np = x_np + y
                        return torch.from_numpy(out_np)

                    torch.library.register_kernel(op, device_types, add_cpu, lib=lib)

                x = torch.randn(3)
                y = 3.14
                z = torch.ops._torch_testing.add9.default(x, y)
                self.assertEqual(z, x + y)
                self.assertTrue(called)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_ACCELERATOR, "requires accelerator.")
    def test_library_register_autocast(self):
        for device in [torch.accelerator.current_accelerator().type, "cpu"]:
            for mode in ["function", "qualname", "opoverload"]:

                @torch.library.custom_op("mylib::my_sin", mutates_args=())
                def my_sin(x: Tensor) -> Tensor:
                    return torch.sin(x)

                if mode == "function":
                    torch.library.register_autocast(my_sin, device, torch.float16)
                elif mode == "qualname":
                    torch.library.register_autocast(
                        "mylib::my_sin", device, torch.float16
                    )
                elif mode == "opoverload":
                    torch.library.register_autocast(
                        torch.ops.mylib.my_sin.default, device, torch.float16
                    )

                x = torch.randn(3, dtype=torch.float32, device=device)
                with torch.autocast(device, dtype=torch.float16):
                    y = torch.ops.mylib.my_sin(x)
                self.assertEqual(y.dtype, torch.float16)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_ACCELERATOR, "requires accelerator.")
    def test_library_register_autocast_low_level(self):
        for device in [torch.accelerator.current_accelerator().type, "cpu"]:
            for mode in ["qualname", "opoverload"]:
                with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
                    lib.define("my_sin(Tensor x) -> Tensor")

                    def my_sin(x: Tensor) -> Tensor:
                        return torch.sin(x)

                    lib.impl("my_sin", my_sin, device.upper())

                    if mode == "qualname":
                        torch.library.register_autocast(
                            "_torch_testing::my_sin", device, torch.float16, lib=lib
                        )
                    elif mode == "opoverload":
                        torch.library.register_autocast(
                            torch.ops._torch_testing.my_sin.default,
                            device,
                            torch.float16,
                            lib=lib,
                        )

                    x = torch.randn(3, dtype=torch.float32, device=device)
                    with torch.autocast(device, dtype=torch.float16):
                        y = torch.ops._torch_testing.my_sin(x)
                    self.assertEqual(y.dtype, torch.float16)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_ACCELERATOR, "requires accelerator.")
    def test_library_register_autocast_list_input(self):
        for device in [torch.accelerator.current_accelerator().type, "cpu"]:
            for mode in ["function", "qualname", "opoverload"]:

                @torch.library.custom_op("mylib::my_add_sin", mutates_args=())
                def my_add_sin(x: List[Tensor]) -> Tensor:
                    return torch.sin(x[0] + x[1])

                if mode == "function":
                    torch.library.register_autocast(my_add_sin, device, torch.float16)
                elif mode == "qualname":
                    torch.library.register_autocast(
                        "mylib::my_add_sin", device, torch.float16
                    )
                elif mode == "opoverload":
                    torch.library.register_autocast(
                        torch.ops.mylib.my_add_sin.default, device, torch.float16
                    )

                lst = [
                    torch.randn(3, dtype=torch.float32, device=device) for _ in range(2)
                ]
                with torch.autocast(device, dtype=torch.float16):
                    y = torch.ops.mylib.my_add_sin(lst)
                self.assertEqual(y.dtype, torch.float16)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_ACCELERATOR, "requires accelerator.")
    def test_library_register_autocast_multiple_times(self):
        for device in [torch.accelerator.current_accelerator().type, "cpu"]:

            @torch.library.custom_op("mylib::my_sin", mutates_args=())
            def my_sin(x: Tensor) -> Tensor:
                return torch.sin(x)

            torch.library.register_autocast(my_sin, device, torch.float16)

            x = torch.randn(3, dtype=torch.float32, device=device)
            with torch.autocast(device, dtype=torch.float16):
                y1 = my_sin(x)
            self.assertEqual(y1.dtype, torch.float16)

            # Ensure calling register_autocast multiple times does not error out.
            torch.library.register_autocast(my_sin, device, torch.float16)

            with torch.autocast(device, dtype=torch.float16):
                y2 = my_sin(x)
            self.assertEqual(y2.dtype, torch.float16)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_ACCELERATOR, "requires accelerator.")
    def test_library_register_autocast_multiple_times_different_devices(self):
        @torch.library.custom_op("mylib::my_sin", mutates_args=())
        def my_sin(x: Tensor) -> Tensor:
            return torch.sin(x)

        # Register autocast for the current accelerator
        device_type = torch.accelerator.current_accelerator().type
        torch.library.register_autocast(my_sin, device_type, torch.float16)

        x1 = torch.randn(3, dtype=torch.float32, device=device_type)
        with torch.autocast(device_type, dtype=torch.float16):
            y1 = my_sin(x1)
        self.assertEqual(y1.dtype, torch.float16)

        # Register autocast for CPU
        torch.library.register_autocast(my_sin, "cpu", torch.float16)

        x2 = torch.randn(3, dtype=torch.float32, device="cpu")
        with torch.autocast("cpu", dtype=torch.float16):
            y2 = my_sin(x2)
        self.assertEqual(y2.dtype, torch.float16)

        # Register accelerator autocast for the second time
        torch.library.register_autocast(my_sin, device_type, torch.float16)

        with torch.autocast(device_type, dtype=torch.float16):
            y3 = my_sin(x1)
        self.assertEqual(y3.dtype, torch.float16)

        # Register CPU autocast for the second time
        torch.library.register_autocast(my_sin, "cpu", torch.float16)

        with torch.autocast("cpu", dtype=torch.float16):
            y4 = my_sin(x2)
        self.assertEqual(y4.dtype, torch.float16)

        # Nested autocast: verifies no infinite redispatch when both keys are active.
        with (
            torch.autocast("cpu", dtype=torch.float16),
            torch.autocast(device_type, dtype=torch.float16),
        ):
            y5 = my_sin(x1)
            y6 = my_sin(x2)
        self.assertEqual(y5.dtype, torch.float16)
        self.assertEqual(y6.dtype, torch.float16)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_autograd(self):
        for mode in ["function", "qualname", "opoverload"]:

            @torch.library.custom_op("mylib::numpy_sin", mutates_args=())
            def numpy_sin(x: Tensor) -> Tensor:
                x_np = x.cpu().numpy()
                y_np = np.sin(x_np)
                return torch.from_numpy(y_np).to(device=x.device)

            def setup_context(ctx, inputs, output) -> Tensor:
                (x,) = inputs
                ctx.save_for_backward(x)

            called = False

            def backward(ctx, grad):
                nonlocal called
                called = True
                (x,) = ctx.saved_tensors
                return grad * x.cos()

            if mode == "function":
                torch.library.register_autograd(
                    numpy_sin, backward, setup_context=setup_context
                )
            elif mode == "qualname":
                torch.library.register_autograd(
                    "mylib::numpy_sin", backward, setup_context=setup_context
                )
            elif mode == "opoverload":
                torch.library.register_autograd(
                    torch.ops.mylib.numpy_sin.default,
                    backward,
                    setup_context=setup_context,
                )

            x = torch.randn(3, requires_grad=True)
            y = numpy_sin(x)
            (grad_x,) = torch.autograd.grad(y, x, torch.ones_like(y))
            self.assertTrue(called)
            self.assertEqual(grad_x, x.cos())

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_autograd_low_level(self):
        for mode in ["qualname", "opoverload"]:
            with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
                lib.define("sin5(Tensor x) -> Tensor")

                def numpy_sin(x: Tensor) -> Tensor:
                    x_np = x.cpu().detach().numpy()
                    y_np = np.sin(x_np)
                    return torch.from_numpy(y_np).to(device=x.device)

                def setup_context(ctx, inputs, output) -> Tensor:
                    (x,) = inputs
                    ctx.save_for_backward(x)

                called = False

                def backward(ctx, grad):
                    nonlocal called
                    called = True
                    (x,) = ctx.saved_tensors
                    return grad * x.cos()

                lib.impl("sin5", numpy_sin, "CPU")

                called = False

                if mode == "qualname":
                    torch.library.register_autograd(
                        "_torch_testing::sin5",
                        backward,
                        setup_context=setup_context,
                        lib=lib,
                    )
                elif mode == "opoverload":
                    torch.library.register_autograd(
                        torch.ops._torch_testing.sin5.default,
                        backward,
                        setup_context=setup_context,
                        lib=lib,
                    )
                x = torch.randn(3, requires_grad=True)
                y = torch.ops._torch_testing.sin5(x)
                (grad_x,) = torch.autograd.grad(y, x, torch.ones_like(y))
                self.assertTrue(called)
                self.assertEqual(grad_x, x.cos())

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_fake(self):
        @torch.library.custom_op("_torch_testing::add", mutates_args=())
        def add(x: Tensor, y: float) -> Tensor:
            x_np = x.cpu().numpy()
            out_np = x_np + y
            return torch.from_numpy(out_np).to(x.device)

        x = torch.randn(3)
        y = 3.14
        z = add(x, y)
        self.assertEqual(z, x + y)

        try:
            with torch._subclasses.fake_tensor.FakeTensorMode():
                x = torch.randn(3)
                add(x, y)
            raise AssertionError("should not be hit")
        except RuntimeError as e:
            abstract_impl_error_msg = str(e)
        abstract_impl_error_msg = re.sub(
            r"0x.*>\)>", "0xDEADBEEF>)>", abstract_impl_error_msg
        ).replace(". ", ".\n")
        self.assertExpectedInline(
            abstract_impl_error_msg,
            """\
There was no fake impl registered for <CustomOpDef(_torch_testing::add)>.
This is necessary for torch.compile/export/fx tracing to work.
Please use `add.register_fake` to add an fake impl.""",
        )

        if not IS_WINDOWS:

            @torch.compile(backend="eager")
            def f(x, y):
                return add(x, y)

            x = torch.randn(3)
            with self.assertRaisesRegex(RuntimeError, "no fake impl"):
                f(x, y)

        abstract_called = False

        @add.register_fake
        def _(x, y):
            nonlocal abstract_called
            abstract_called = True
            return torch.empty_like(x)

        with torch._subclasses.fake_tensor.FakeTensorMode():
            x = torch.randn(3)
            z = add(x, y)
            self.assertEqual(z.shape, x.shape)
            self.assertTrue(abstract_called)

    @skipIfTorchDynamo("recursive dynamo")
    def test_compile(self):
        called_impl = False
        called_abstract = False

        @torch.library.custom_op("_torch_testing::linear", mutates_args=())
        def custom_linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
            nonlocal called_impl
            called_impl = True
            x_np = x.numpy()
            w_np = weight.numpy()
            b_np = bias.numpy()
            out_np = np.add(x_np @ w_np.T, bias)
            return out_np

        @custom_linear.register_fake
        def _(x, weight, bias):
            nonlocal called_abstract
            called_abstract = True
            if x.dim() != 2:
                raise AssertionError(f"expected x.dim() == 2, got {x.dim()}")
            if weight.dim() != 2:
                raise AssertionError(f"expected weight.dim() == 2, got {weight.dim()}")
            if bias.dim() != 1:
                raise AssertionError(f"expected bias.dim() == 1, got {bias.dim()}")
            if x.shape[1] != weight.shape[1]:
                raise AssertionError(
                    f"expected x.shape[1] == weight.shape[1], got {x.shape[1]} vs {weight.shape[1]}"
                )
            if weight.shape[0] != bias.shape[0]:
                raise AssertionError(
                    f"expected weight.shape[0] == bias.shape[0], got {weight.shape[0]} vs {bias.shape[0]}"
                )
            if x.device != weight.device:
                raise AssertionError(
                    f"expected x.device == weight.device, got {x.device} vs {weight.device}"
                )
            return x.new_empty(x.size(0), weight.size(0))

        x = torch.randn(2, 2)
        weight = torch.randn(2, 2)
        bias = torch.randn(2)
        out = torch.compile(custom_linear, backend="eager", fullgraph=True)(
            x, weight, bias
        )
        self.assertEqual(out, torch.nn.functional.linear(x, weight, bias))
        self.assertTrue(called_impl)
        self.assertTrue(called_abstract)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_autograd_error_cases(self):
        @torch.library.custom_op("_torch_testing::g", mutates_args=())
        def g(x: Tensor) -> Tensor:
            return x.sin()

        x = torch.randn(3, requires_grad=True)
        y = g(x)
        with self.assertRaisesRegex(RuntimeError, "no autograd formula"):
            y.sum().backward()

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_replacement(self):
        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x.sin()

        x = torch.randn(3)
        y = f(x)
        self.assertEqual(y, x.sin())

        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x.cos()

        y = f(x)
        self.assertEqual(y, x.cos())

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_CUDA, "requires CUDA")
    def test_split_device(self):
        cpu_call_count = 0
        cuda_call_count = 0

        @torch.library.custom_op(
            "_torch_testing::f", mutates_args=(), device_types="cpu"
        )
        def f(x: Tensor) -> Tensor:
            nonlocal cpu_call_count
            cpu_call_count += 1
            x_np = x.numpy()
            out_np = np.sin(x_np)
            return torch.from_numpy(out_np)

        @f.register_kernel("cuda")
        def _(x: Tensor) -> Tensor:
            nonlocal cuda_call_count
            cuda_call_count += 1
            x_np = x.cpu().numpy()
            out_np = np.sin(x_np)
            return torch.from_numpy(out_np).to(x.device)

        x = torch.randn(3)
        y = f(x)
        self.assertEqual(y, x.sin())
        self.assertEqual(cpu_call_count, 1)
        self.assertEqual(cuda_call_count, 0)

        x = x.cuda()
        y = f(x)
        self.assertEqual(y, x.sin())
        self.assertEqual(cpu_call_count, 1)
        self.assertEqual(cuda_call_count, 1)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(not TEST_CUDA, "requires CUDA")
    def test_multi_types(self):
        @torch.library.custom_op(
            "_torch_testing::f", mutates_args=(), device_types=("cpu", "cuda")
        )
        def f(x: Tensor) -> Tensor:
            x_np = x.cpu().numpy()
            out_np = np.sin(x_np)
            return torch.from_numpy(out_np).to(x.device)

        x = torch.randn(3)
        y = f(x)
        self.assertEqual(y, x.sin())
        x = x.cuda()
        y = f(x)
        self.assertEqual(y, x.sin())

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_kernel_stale_stub_does_not_overwrite(self):
        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x + 1

        @f.register_kernel("cpu")
        def kernel_a(x):
            return x + 2

        stale = f._backend_fns["cpu"]

        @f.register_kernel("cpu")
        def kernel_b(x):
            return x + 3

        x = torch.ones(1)
        self.assertEqual(stale(x), x + 2)
        self.assertEqual(f(x), x + 3)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_multi_types_register_kernel_for_one(self):
        @torch.library.custom_op(
            "_torch_testing::f", mutates_args=(), device_types=("cpu", "cuda")
        )
        def f(x: Tensor) -> Tensor:
            return x + 1

        @f.register_kernel("cpu")
        def _(x):
            return x + 2

        x = torch.ones(1)
        self.assertEqual(f(x), x + 2)
        with f.set_kernel_enabled("cuda", enabled=False):
            self.assertEqual(f(x), x + 2)
        with f.set_kernel_enabled("cpu", enabled=False):
            self.assertEqual(f(x), x + 1)

        # One function registered for several devices at once: each device
        # must check whether its own kernel is enabled.
        @torch.library.custom_op("_torch_testing::g", mutates_args=())
        def g(x: Tensor) -> Tensor:
            return x + 1

        @g.register_kernel(("cpu", "cuda"))
        def _(x):
            return x + 2

        self.assertEqual(g(x), x + 2)
        with g.set_kernel_enabled("cuda", enabled=False):
            self.assertEqual(g(x), x + 2)
        with g.set_kernel_enabled("cpu", enabled=False):
            self.assertEqual(g(x), x + 1)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_kernel_wrapping_another_function(self):
        # The kernel gets the arguments it takes, not those of the function it
        # wraps.
        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x + 1

        def scaled(x, scale):
            return x * scale

        @f.register_kernel("cpu")
        @wraps(scaled)
        def _(x):
            return scaled(x, 3.0)

        x = torch.ones(1)
        self.assertEqual(f(x), x * 3)
        # The kernel's wrapper takes the kernel's own parameters.
        self.assertEqual(str(inspect.signature(f._backend_fns["cpu"])), "(x)")

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_kernel_argument_error_names_the_kernel(self):
        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor, *, n: int = 1) -> Tensor:
            return x + n

        @f.register_kernel("cpu")
        def my_kernel(x):
            return x + 2

        with self.assertRaisesRegex(TypeError, "my_kernel"):
            f(torch.ones(1), n=3)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @unittest.skipIf(sys.version_info < (3, 14), "needs lazy annotations")
    def test_register_kernel_with_unresolvable_annotation(self):
        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x + 1

        # Building the wrapper reads __code__ directly and never evaluates lazy
        # annotations, so undefined names, raising annotations, and
        # side-effecting annotations all still get an explicit wrapper.
        x = torch.ones(1)
        ran: list[int] = []

        def side_effect():
            ran.append(1)
            return int

        for annotation in ("Undefined", "1 / 0", "side_effect()"):
            ns: dict[str, object] = {"side_effect": side_effect}
            exec(f"def kernel(x, n: {annotation} = None):\n    return x + 2", ns)
            f.register_kernel("cpu")(ns["kernel"])
            self.assertEqual(f(x), x + 2)
            self.assertEqual(f(x), x + 2)
            sig = str(inspect.signature(f._backend_fns["cpu"]))
            self.assertEqual(sig, "(x, n=None)", msg=annotation)
        self.assertEqual(ran, [])

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    @parametrize(
        "kind",
        [
            "shadow_torch",
            "shadow_set_eval_frame",
            "dynamo_prefix",
            "pos_only",
            "varargs",
            "varkwargs",
            "partial",
            "callable_instance",
            "explicit_signature_attr",
        ],
    )
    def test_register_kernel_wrapper_fallbacks(self, kind):
        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x + 1

        class CallableKernel:
            def __call__(self, x):
                return x + 2

        if kind == "shadow_torch":

            def kernel(x, torch=None):
                return x + 2

        elif kind == "shadow_set_eval_frame":

            def kernel(x, set_eval_frame=None):
                return x + 2

        elif kind == "dynamo_prefix":

            def kernel(x, _dynamo_arg=None):
                return x + 2

        elif kind == "pos_only":

            def kernel(x, /):
                return x + 2

        elif kind == "varargs":

            def kernel(*args):
                return args[0] + 2

        elif kind == "varkwargs":

            def kernel(x, **kwargs):
                return x + 2

        elif kind == "partial":
            kernel = partial(lambda x, c: x + c, c=2)
        elif kind == "callable_instance":
            kernel = CallableKernel()
        elif kind == "explicit_signature_attr":

            def kernel(x):
                return x + 2

            kernel.__signature__ = inspect.signature(kernel)
        else:
            raise AssertionError(f"unknown kind: {kind}")

        f.register_kernel("cpu")(kernel)
        x = torch.ones(1)
        self.assertEqual(f(x), x + 2)
        self.assertEqual(f(x), x + 2)
        self.assertEqual(
            str(inspect.signature(f._backend_fns["cpu"])), "(*args, **kwargs)"
        )

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_overloading(self):
        called_f = 0
        called_f1 = 0

        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            nonlocal called_f
            called_f += 1
            return x.clone()

        x = torch.randn(2, 3)
        torch.ops._torch_testing.f(x)
        self.assertEqual(called_f, 1)

        @torch.library.custom_op("_torch_testing::f.overload", mutates_args=())
        def f1(x: Tensor, y: Tensor) -> Tensor:
            nonlocal called_f1
            called_f1 += 1
            return x.clone()

        torch.ops._torch_testing.f(x, x)
        self.assertEqual(called_f1, 1)

    def test_disallows_output_aliasing(self):
        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x.view(-1)

        x = torch.randn(3)
        with self.assertRaisesRegex(RuntimeError, "may not alias"):
            f(x)

        @torch.library.custom_op("_torch_testing::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x

        x = torch.randn(3)
        with self.assertRaisesRegex(RuntimeError, "may not alias"):
            f(x)

        @torch.library.custom_op(
            "_torch_testing::f", mutates_args={"x"}, device_types="cpu"
        )
        def numpy_sin_inplace(x: Tensor) -> Tensor:
            x_np = x.numpy()
            np.sin(x_np, out=x_np)
            return x

        x = torch.randn(3)
        with self.assertRaisesRegex(RuntimeError, "may not alias"):
            numpy_sin_inplace(x)

        @torch.library.custom_op("_torch_testing::f_list", mutates_args=())
        def f_list(x: Tensor) -> list[Tensor]:
            return [x.clone(), x.view(-1)]

        with self.assertRaisesRegex(RuntimeError, "may not alias"):
            f_list(x)

        @torch.library.custom_op("_torch_testing::f_tuple", mutates_args=())
        def f_tuple(x: Tensor) -> tuple[Tensor, Tensor]:
            y = x.clone()
            return y, y.view(-1)

        with self.assertRaisesRegex(RuntimeError, "may not alias"):
            f_tuple(x)

    def test_triton_op_function_is_the_users(self):
        def f(x: Tensor) -> Tensor:
            return x.clone()

        op = torch.library.triton_op("_torch_testing::triton_module", mutates_args=())(
            f
        )
        # Not torch._library.triton's wrapper, so precompile imports this module.
        self.assertEqual(op._init_fn.__module__, __name__)
        self.assertIs(op._init_fn.__wrapped__, f)
        self.assertEqual(op._init_fn.__qualname__, f.__qualname__)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_factory_function(self):
        @torch.library.custom_op(
            "_torch_testing::f", mutates_args={}, device_types="cpu"
        )
        def f(device: torch.device) -> Tensor:
            return torch.ones(3)

        result = f(device="cpu")
        self.assertEqual(result.device, torch.device("cpu"))
        self.assertEqual(result, torch.ones(3))

        with self.assertRaisesRegex(
            RuntimeError, "f does not have a kernel registered for cuda"
        ):
            f("cuda")

        with self.assertRaisesRegex(
            ValueError,
            "Functions without tensor inputs are required to have a `device: torch.device` argument",
        ):

            @torch.library.custom_op(
                "_torch_testing::f2", mutates_args={}, device_types="cpu"
            )
            def f2() -> Tensor:
                return torch.ones(3)

        @torch.library.custom_op("_torch_testing::f3", mutates_args={})
        def f3() -> Tensor:
            raise NotImplementedError("NYI")

        with self.assertRaisesRegex(
            ValueError,
            "Functions without tensor inputs are required to have a `device: torch.device` argument",
        ):

            @f3.register_kernel("cpu")
            def _():
                return torch.zeros(3)

            result = f(x)

        @torch.library.custom_op("_torch_testing::f4", mutates_args={})
        def f4(device: torch.device) -> Tensor:
            raise NotImplementedError("NYI")

        @f4.register_kernel("cpu")
        def _(device: torch.device):
            return torch.zeros(3)

        result = f(device="cpu")
        self.assertEqual(result.device, torch.device("cpu"))
        self.assertEqual(result, torch.ones(3))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_factory_function_default_device(self):
        # The dispatcher drops trailing arguments equal to their default,
        # so BackendSelect must fall back to the schema's default device.
        @torch.library.custom_op(
            "_torch_testing::f_default_device", mutates_args=(), device_types="cpu"
        )
        def f(device: torch.device = torch.device("cpu")) -> Tensor:
            return torch.ones(3, device=device)

        for result in (f(), f("cpu"), f(device=torch.device("cpu"))):
            self.assertEqual(result, torch.ones(3))

        with self.assertRaisesRegex(
            RuntimeError, "f_default_device does not have a kernel registered for cuda"
        ):
            f(device="cuda")

        @torch.library.custom_op(
            "_torch_testing::f_kwarg_only_device",
            mutates_args=(),
            device_types="cpu",
        )
        def g(n: int, *, device: torch.device = torch.device("cpu")) -> Tensor:
            return torch.ones(n, device=device)

        self.assertEqual(g(2), torch.ones(2))
        self.assertEqual(g(2, device="cpu"), torch.ones(2))
        with self.assertRaisesRegex(
            RuntimeError,
            "f_kwarg_only_device does not have a kernel registered for cuda",
        ):
            g(2, device="cuda")

    def test_library_schema_infer(self):
        def foo_impl(x: torch.Tensor) -> torch.Tensor:
            return x.sin()

        schema = torch.library.infer_schema(foo_impl, op_name="myop", mutates_args={})
        self.assertExpectedInline(schema, "myop(Tensor x) -> Tensor")

        schema = torch.library.infer_schema(foo_impl, mutates_args={})
        self.assertExpectedInline(schema, "(Tensor x) -> Tensor")

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_set_kernel_enabled(self):
        x = torch.ones(1)

        @torch.library.custom_op("mylib::f", mutates_args=())
        def f(x: Tensor) -> Tensor:
            return x + 1

        self.assertEqual(f(x), x + 1)
        with self.assertLogs("torch._library.custom_ops") as captured:
            with f.set_kernel_enabled("gpu", enabled=False):
                self.assertEqual(f(x), x + 1)
            self.assertIn(
                "no kernel was registered for this device type", captured.output[0]
            )

        @f.register_kernel("cpu")
        def _(x):
            return x + 2

        self.assertEqual(f(x), x + 2)

        with self.assertLogs("torch._library.custom_ops") as captured:
            with f.set_kernel_enabled("cpu", enabled=True):
                self.assertEqual(f(x), x + 2)
            self.assertIn("already enabled", captured.output[0])

        with f.set_kernel_enabled("cpu", enabled=False):
            self.assertEqual(f(x), x + 1)

            with self.assertLogs("torch._library.custom_ops") as captured:
                with f.set_kernel_enabled("cpu", enabled=False):
                    self.assertEqual(f(x), x + 1)
                self.assertIn("already disabled", captured.output[0])

            self.assertEqual(f(x), x + 1)

        with f.set_kernel_enabled("cpu", enabled=True):
            self.assertEqual(f(x), x + 2)

        with f.set_kernel_enabled("cpu", enabled=False):
            self.assertEqual(f(x), x + 1)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_vmap_kwargonly_low_level(self):
        with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
            lib.define("foo(Tensor x, *, float y) -> Tensor")
            called = False

            def foo_impl(x, *, y):
                return x * y

            lib.impl("foo", foo_impl, "CPU")

            def vmap(info, in_dims, x, *, y):
                nonlocal called
                called = True
                return x * y, 0

            torch.library.register_vmap("_torch_testing::foo", vmap, lib=lib)

            x = torch.ones(3)
            result = torch.vmap(torch.ops._torch_testing.foo)(x, y=3.14)
            self.assertTrue(called)
            self.assertEqual(result, torch.tensor([3.14, 3.14, 3.14]))

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_register_vmap_defaults(self):
        with torch.library._scoped_library("_torch_testing", "FRAGMENT") as lib:
            lib.define("foo(Tensor w, int x = 2, *, int y = 3, int z) -> Tensor")

            def foo_impl(w, x=2, *, y=3, z):
                return w * x * y * z

            lib.impl("foo", foo_impl, "CPU")

            called = False

            def vmap(info, in_dims, w, x=2, *, y=3, z):
                nonlocal called
                called = True
                return w * x * y * z, 0

            torch.library.register_vmap("_torch_testing::foo", vmap, lib=lib)

            w = torch.ones(3)
            result = torch.vmap(torch.ops._torch_testing.foo)(w, z=42)
            self.assertTrue(called)
            self.assertEqual(result, w * 2 * 3 * 42)

    def test_layout_constraint_tags(self):
        needs_exact_strides = torch._C.Tag.needs_exact_strides
        needs_fixed_stride_order = torch._C.Tag.needs_fixed_stride_order
        flexible_layout = torch._C.Tag.flexible_layout
        # (tags, the result of the tag inference)
        tests = [
            ({needs_fixed_stride_order}, needs_fixed_stride_order),
            ({flexible_layout}, flexible_layout),
            # If no tags are provided, then the following is the default
            (set(), needs_exact_strides),
            # If multiple tags are provided, then we use the most constrained tag.
            ({flexible_layout, needs_fixed_stride_order}, needs_fixed_stride_order),
        ]
        from torch._library.utils import get_layout_constraint_tag

        for tags, expected in tests:
            with torch.library._scoped_library("mylib", "FRAGMENT") as m:
                m.define("foobar(Tensor x) -> Tensor", tags=tags)
                result = get_layout_constraint_tag(torch.ops.mylib.foobar.default)
                self.assertEqual(result, expected)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_vmap(self):
        for mode in ["function", "qualname", "opoverload", "c_opdef"]:

            @torch.library.custom_op("mylib::f", mutates_args=())
            def f(x: Tensor, y: Tensor) -> Tensor:
                return x * y

            called = False

            def fvmap(info, in_dims, x, y):
                nonlocal called
                called = True
                x_bdim, y_bdim = in_dims
                x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
                y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
                result = x * y
                result = result.movedim(-1, 0)
                return result, 0

            if mode == "function":
                torch.library.register_vmap(f, fvmap)
            elif mode == "qualname":
                torch.library.register_vmap("mylib::f", fvmap)
            elif mode == "opoverload":
                torch.library.register_vmap(torch.ops.mylib.f.default, fvmap)
            elif mode == "c_opdef":
                f.register_vmap(fvmap)

            x = torch.randn(2, 2)
            y = torch.randn(2, 2)

            result = torch.vmap(f)(x, y)
            self.assertTrue(called)
            self.assertEqual(result, x * y)

            called = False
            result = torch.vmap(f, out_dims=1)(x, y)
            self.assertEqual(result, (x * y).T)
            self.assertTrue(called)

            called = False
            result = torch.vmap(f, in_dims=1)(x, y)
            self.assertEqual(result, (x * y).T)
            self.assertTrue(called)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_vmap_library_decorator(self):
        @torch.library.custom_op("mylib::f", mutates_args=())
        def f(x: Tensor, y: Tensor) -> Tensor:
            return x * y

        called = False

        @torch.library.register_vmap("mylib::f")
        def fvmap(info, in_dims, x, y):
            nonlocal called
            called = True
            x_bdim, y_bdim = in_dims
            x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
            y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
            result = x * y
            result = result.movedim(-1, 0)
            return result, 0

        x = torch.randn(2, 2)
        y = torch.randn(2, 2)

        result = torch.vmap(f)(x, y)
        self.assertTrue(called)
        self.assertEqual(result, x * y)

        x = torch.randn(3)
        y = torch.randn(3)
        result = torch.vmap(torch.vmap(f, in_dims=(0, None)), in_dims=(None, 0))(x, y)
        self.assertEqual(result, y.unsqueeze(-1) * x)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_vmap_op_decorator(self):
        @torch.library.custom_op("mylib::f", mutates_args=())
        def f(x: Tensor, y: Tensor) -> Tensor:
            return x * y

        called = False

        @f.register_vmap
        def fvmap(info, in_dims, x, y):
            nonlocal called
            called = True
            x_bdim, y_bdim = in_dims
            x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
            y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
            result = x * y
            result = result.movedim(-1, 0)
            return result, 0

        x = torch.randn(2, 2)
        y = torch.randn(2, 2)

        result = torch.vmap(f)(x, y)
        self.assertTrue(called)
        self.assertEqual(result, x * y)

        x = torch.randn(3)
        y = torch.randn(2)
        result = torch.vmap(torch.vmap(f, in_dims=(0, None)), in_dims=(None, 0))(x, y)
        self.assertEqual(result, y.unsqueeze(-1) * x)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_vmap_register_multiple_times(self):
        @torch.library.custom_op("mylib::f", mutates_args=())
        def f(x: Tensor, y: Tensor) -> Tensor:
            return x * y

        called = False

        @f.register_vmap
        def fvmap(info, in_dims, x, y):
            nonlocal called
            called = True
            x_bdim, y_bdim = in_dims
            x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
            y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
            result = x * y
            result = result.movedim(-1, 0)
            return result, 0

        x = torch.randn(2, 2)
        y = torch.randn(2, 2)

        result = torch.vmap(f)(x, y)
        self.assertTrue(called)
        self.assertEqual(result, x * y)
        called = False

        @f.register_vmap
        def fvmap2(info, in_dims, x, y):
            nonlocal called
            called = True
            x_bdim, y_bdim = in_dims
            x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
            y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
            result = x + y
            result = result.movedim(-1, 0)
            return result, 0

        result = torch.vmap(f)(x, y)
        self.assertTrue(called)
        self.assertEqual(result, x + y)

    @skipIfTorchDynamo("Expected to fail due to no FakeTensor support; not a bug")
    def test_library_register_vmap_register_multiple_times_2(self):
        @torch.library.custom_op("mylib::f", mutates_args=())
        def f(x: Tensor, y: Tensor) -> Tensor:
            return x * y

        called = False

        @torch.library.register_vmap("mylib::f")
        def fvmap(info, in_dims, x, y):
            nonlocal called
            called = True
            x_bdim, y_bdim = in_dims
            x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
            y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
            result = x * y
            result = result.movedim(-1, 0)
            return result, 0

        x = torch.randn(2, 2)
        y = torch.randn(2, 2)

        result = torch.vmap(f)(x, y)
        self.assertTrue(called)
        self.assertEqual(result, x * y)
        called = False

        @torch.library.register_vmap("mylib::f")
        def fvmap2(info, in_dims, x, y):
            nonlocal called
            called = True
            x_bdim, y_bdim = in_dims
            x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
            y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
            result = x + y
            result = result.movedim(-1, 0)
            return result, 0

        result = torch.vmap(f)(x, y)
        self.assertTrue(called)
        self.assertEqual(result, x + y)

    @skipIfTorchDynamo("Dynamo inspects __class__ while tracing BrokenList")
    @parametrize("use_proxy", [False, True])
    def test_any_requires_grad_preserves_class_lookup(self, use_proxy):
        class BrokenList(list):
            @property
            def __class__(self):
                raise ValueError("class lookup")

        obj = BrokenList()
        arg = weakref.proxy(obj) if use_proxy else obj
        with self.assertRaisesRegex(ValueError, "class lookup"):
            torch._C._any_requires_grad(arg)

    @skipIfTorchDynamo("Skip due to sys.refcount")
    def test_any_requires_grad(self):
        test_fn = torch._C._any_requires_grad
        # Regression test on not leaking kwargs
        t = torch.randn(2, 2)
        t_refcount = sys.getrefcount(t)
        test_fn(t, a=t)
        self.assertEqual(sys.getrefcount(t), t_refcount)

        self.assertTrue(
            test_fn(
                torch.zeros(1, requires_grad=True), torch.ones(1, requires_grad=True)
            )
        )
        self.assertFalse(test_fn(torch.ones(1), torch.zeros(1)))
        self.assertTrue(
            test_fn(
                [torch.zeros(1, requires_grad=True), torch.ones(1, requires_grad=True)]
            )
        )
        # _C_any_requires_grad supports only List[Tensor] in args, not List[List[Tensor]]
        self.assertFalse(test_fn([[torch.zeros(1, requires_grad=True)]], torch.ones(1)))
        self.assertFalse(test_fn([torch.zeros(1), torch.ones(1)]))
        self.assertTrue(test_fn(torch.zeros(1), a=torch.ones(1, requires_grad=True)))
        self.assertFalse(test_fn(torch.zeros(1), a=torch.ones(1)))
        self.assertTrue(
            test_fn([torch.zeros(1, requires_grad=True), torch.ones(1)], torch.zeros(1))
        )
        self.assertFalse(test_fn([torch.zeros(1), torch.ones(1)], torch.zeros(1)))

    @skipIfTorchDynamo("Skip due to sys.refcount")
    def test_any_output_is_alias_to_input_or_output(self):
        test_fn = torch._C._any_output_is_alias_to_input_or_output
        # Regression test on not leaking kwargs (non-empty output ensures
        # inps_kwargs is actually walked).
        t = torch.randn(2, 2)
        t_refcount = sys.getrefcount(t)
        test_fn((t,), {"a": t}, (torch.randn(2, 2),))
        if sys.getrefcount(t) != t_refcount:
            raise AssertionError(f"refcount leak: {sys.getrefcount(t)} != {t_refcount}")

        x = torch.randn(2, 2)
        y = torch.randn(2, 2)
        self.assertTrue(
            test_fn(
                (x,),
                {},
                (x.t(),),
            )
        )
        self.assertFalse(test_fn((x,), None, (2 * x,)))
        self.assertTrue(
            test_fn(
                (),
                {"a": x.view(-1)},
                (x,),
            )
        )
        self.assertTrue(
            test_fn(
                (),
                {"a": x.view(-1)},
                (x.t(),),
            )
        )
        self.assertTrue(test_fn((y,), {}, (y[1:],)))
        self.assertFalse(
            test_fn(
                (x,),
                {"a": x},
                (),
            )
        )
        self.assertFalse(
            test_fn(
                (torch.tensor([]),),
                {},
                (torch.tensor([]),),
            )
        )
        self.assertTrue(
            test_fn(
                ([x], x + 1),
                {},
                (x.t(),),
            )
        )
        self.assertTrue(
            test_fn(
                ([x], x + 1),
                {},
                ([x.t()], x + 1),
            )
        )
        self.assertTrue(
            test_fn(
                ([x], x),
                {},
                ([x.t()], x + 1),
            )
        )
        self.assertTrue(
            test_fn(
                ([x, 1], x),
                {},
                ([x.t()], x + 1),
            )
        )
        self.assertTrue(
            test_fn(
                ([[x]], x),
                {},
                ([x.t()], x + 1),
            )
        )
        self.assertTrue(
            test_fn(
                ([[1, x], 2], 3),
                {},
                ([x.t()], x + 1),
            )
        )
        # A single output may be passed without a tuple.
        self.assertTrue(test_fn((x,), {}, x.t()))
        self.assertFalse(test_fn((x,), {}, y))
        self.assertTrue(test_fn((x,), {}, [y, x.view(-1)]))
        # Outputs may not alias each other.
        self.assertTrue(test_fn((x,), {}, (y, y.view(-1))))
        self.assertTrue(test_fn((x,), {}, ([y, y.t()],)))
        # Outputs must be sorted before adjacent_find catches non-adjacent aliases.
        self.assertTrue(test_fn((x,), {}, (y, x + 1, y.view(-1))))
        xs = [torch.randn(1) for _ in range(100)]
        ys = [torch.randn(1) for _ in range(100)]
        self.assertFalse(test_fn((xs,), {}, (ys,)))
        self.assertTrue(test_fn((xs,), {}, (ys + [xs[57].view(-1)],)))
        # Reversed, so that the check can't rely on allocation order.
        self.assertTrue(test_fn((xs[::-1],), {}, (ys + [xs[57].view(-1)],)))
        self.assertTrue(test_fn((xs,), {}, (ys[::-1] + [ys[17].view(-1)],)))
        with self.assertRaisesRegex(TypeError, "takes 3 arguments"):
            test_fn((), {})

    def test_library_get_kernel(self):
        """Test registering a custom kernel, using it, then deregistering and verifying error."""

        # Register a dummy kernel for arange to the CPU key that returns a tensor of ones
        def dummy_arange_cpu(
            dispatch_keys,
            start,
            end,
            dtype=None,
            layout=torch.strided,
            device=None,
            pin_memory=False,
        ):
            size = max(0, int(end - start))
            return torch.ones(size, dtype=dtype, device=device)

        with torch.library._scoped_library("aten", "IMPL") as lib:
            lib.impl("arange.start", dummy_arange_cpu, "CPU", with_keyset=True)

            kernel = torch.library.get_kernel("aten::arange.start", "CPU")
            dispatch_keys = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
            result = kernel.call_boxed(dispatch_keys, 0, 5)

            self.assertEqual(result, torch.ones(5))

        # The kernel should now be invalidated after exiting the scoped_library context
        with self.assertRaisesRegex(RuntimeError, "has been invalidated"):
            kernel.call_boxed(dispatch_keys, 0, 5)

    def test_library_get_kernel_with_conditional_dispatch(self):
        """Test registering a custom kernel with conditional dispatch logic."""

        def conditional_arange_cpu1(
            original_kernel,
            dispatch_keys,
            start,
            end,
            dtype=None,
            layout=torch.strided,
            device=None,
            pin_memory=False,
        ):
            # If end is even, use the original kernel, otherwise return ones tensor
            if end % 2 == 0:
                op_handle = torch.ops.aten.arange.start._handle
                return original_kernel.call_boxed(
                    dispatch_keys,
                    start,
                    end,
                    dtype=dtype,
                    layout=layout,
                    device=device,
                    pin_memory=pin_memory,
                )
            else:
                size = max(0, int(end - start))
                return torch.ones(size, dtype=dtype, device=device)

        def conditional_arange_cpu2(
            original_kernel,
            dispatch_keys,
            start,
            end,
            dtype=None,
            layout=torch.strided,
            device=None,
            pin_memory=False,
        ):
            # If start is even, use the original kernel, otherwise return twos tensor
            if start % 2 == 0:
                op_handle = torch.ops.aten.arange.start._handle
                return original_kernel.call_boxed(
                    dispatch_keys,
                    start,
                    end,
                    dtype=dtype,
                    layout=layout,
                    device=device,
                    pin_memory=pin_memory,
                )
            else:
                size = max(0, int(end - start))
                return torch.empty(size, dtype=dtype, device=device).fill_(2)

        original_kernel = torch.library.get_kernel("aten::arange.start", "CPU")
        expected_result1, expected_result2 = torch.ones(5), torch.arange(0, 6)
        expected_result3, expected_result4, expected_result5 = (
            torch.ones(5),
            torch.arange(0, 6),
            torch.ones(5).fill_(2),
        )

        with torch.library._scoped_library("aten", "IMPL") as lib2:
            with torch.library._scoped_library("aten", "IMPL") as lib1:
                lib1.impl(
                    "arange.start",
                    partial(conditional_arange_cpu1, original_kernel),
                    "CPU",
                    with_keyset=True,
                )

                self.assertEqual(torch.arange(0, 5), expected_result1)
                self.assertEqual(torch.arange(0, 6), expected_result2)
                new_original_kernel = torch.library.get_kernel(
                    "aten::arange.start", "CPU"
                )
                lib2.impl(
                    "arange.start",
                    partial(conditional_arange_cpu2, new_original_kernel),
                    "CPU",
                    with_keyset=True,
                )

                self.assertEqual(torch.arange(0, 5), expected_result3)
                self.assertEqual(torch.arange(0, 6), expected_result4)
                self.assertEqual(torch.arange(1, 6), expected_result5)

            # The kernel should now be invalidated after destroying lib1
            with self.assertRaisesRegex(RuntimeError, "has been invalidated"):
                torch.arange(0, 5)

            # Should still work after destroying lib1
            self.assertEqual(torch.arange(1, 6), expected_result5)

    def test_library_get_kernel_invalid(self):
        """Test that get_kernel raises an error when no kernel is available."""
        with torch.library._scoped_library("test_invalid_kernel", "DEF") as lib:
            lib.define("cpu_only_op(Tensor x) -> Tensor")
            lib.impl("cpu_only_op", lambda x: x * 2, "CPU")

            cpu_kernel = torch.library.get_kernel(
                "test_invalid_kernel::cpu_only_op", "CPU"
            )
            self.assertIsNotNone(cpu_kernel)

            # CUDA should fail at the isValid() check since no CUDA kernel exists
            with self.assertRaisesRegex(
                RuntimeError, "no kernel for CUDA for test_invalid_kernel::cpu_only_op"
            ):
                torch.library.get_kernel("test_invalid_kernel::cpu_only_op", "CUDA")


class TestLibrarySourceLocation(TestCase):
    def test_library_source_location(self):
        # Library.__init__ uses sys._getframe(1) to capture the caller's
        # filename and line number. Verify this works correctly by creating
        # a Library and checking the source location in the error message
        # that appears when a duplicate DEF library is created.
        script = """\
import torch
lib1 = torch.library.Library("_test_loc", "DEF")
lib1.define("foo(Tensor x) -> Tensor")
try:
    lib2 = torch.library.Library("_test_loc", "DEF")
except RuntimeError as e:
    print(str(e))
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # The error message should reference <string>:2, since
        # lib1 = torch.library.Library(...) is on line 2 of the script.
        self.assertIn("<string>:2", result.stdout)

    def test_kernel_registration_records_the_calling_module(self):
        ns = "_test_kernel_callers"
        ops_source = f"""\
import torch
@torch.library.custom_op("{ns}::f", mutates_args=())
def f(x: torch.Tensor) -> torch.Tensor:
    return x.clone()
@torch.library.custom_op("{ns}::g", mutates_args=(), device_types="cpu")
def g(x: torch.Tensor) -> torch.Tensor:
    return x.clone()
torch.library.define("{ns}::h", "(Tensor x) -> Tensor", lib=lib)
"""
        kernels_source = f"""\
import torch
@f.register_kernel("cpu")
def _(x):
    return x.clone()
@torch.library.impl("{ns}::h", "cpu")
def _(x):
    return x.clone()
"""
        keep_alive = len(torch.library._keep_alive)
        ops = {"__name__": "kernel_callers_ops"}
        try:
            with torch.library._scoped_library(ns, "FRAGMENT") as ops["lib"]:
                exec(compile(ops_source, "/callers/ops.py", "exec"), ops)
                kernels = {"__name__": "kernel_callers_kernels", "f": ops["f"]}
                exec(compile(kernels_source, "/callers/kernels.py", "exec"), kernels)
                self.assertEqual(
                    ops["f"]._backend_fn_callers,
                    {
                        "CompositeExplicitAutograd": "kernel_callers_ops",
                        "CPU": "kernel_callers_kernels",
                    },
                )
                self.assertEqual(
                    ops["g"]._backend_fn_callers, {"CPU": "kernel_callers_ops"}
                )
                self.assertEqual(
                    torch._library.utils.kernel_callers(f"{ns}::h"),
                    {"CPU": "kernel_callers_kernels"},
                )
                # The dispatcher still records torch.library.impl's own Library.
                dump = torch._C._dispatch_dump(f"{ns}::h")
                self.assertRegex(
                    dump, r"CPU: registered at .*torch[/\\]library\.py:\d+ ::"
                )
        finally:
            while len(torch.library._keep_alive) > keep_alive:
                torch.library._keep_alive.pop()._destroy()
            for n in ("f", "g"):
                if n in ops:
                    ops[n]._lib._destroy()
                OPDEFS.pop(f"{ns}::{n}", None)
            torch._library.utils.REGISTRATION_CALLERS.pop((f"{ns}::h", "CPU"), None)


class MiniOpTestOther(CustomOpTestCaseBase):
    test_ns = "mini_op_test"

    def test_nonzero_again(self):
        x = torch.tensor([0, 1, 2, 0, 0])
        y = torch.ops.aten.nonzero.default(x)
        self.assertEqual(y, torch.tensor([[1], [2]]))


optests.generate_opcheck_tests(
    MiniOpTest,
    ["aten", "mini_op_test"],
    get_file_path_2(os.path.dirname(__file__), "minioptest_failures_dict.json"),
    additional_decorators={
        "test_pt2_compliant_tag_mini_op_test_no_abstract": [unittest.expectedFailure]
    },
    test_utils=optests.generate_tests.DEPRECATED_DEFAULT_TEST_UTILS,
)

optests.generate_opcheck_tests(
    MiniOpTestOther,
    ["aten", "mini_op_test"],
    get_file_path_2(os.path.dirname(__file__), "minioptest_failures_dict.json"),
    test_utils=optests.generate_tests.DEPRECATED_DEFAULT_TEST_UTILS,
)


class TestGenerateOpcheckTests(CustomOpTestCaseBase):
    def test_MiniOpTest(self):
        for orig_test in ["test_mm", "test_nonzero"]:
            for (
                test
            ) in torch.testing._internal.optests.generate_tests.DEFAULT_TEST_UTILS:
                expected_test = f"{test}__{orig_test}"
                self.assertTrue(hasattr(MiniOpTest, expected_test), msg=expected_test)

    def test_generate_repro_save_data(self):
        from torch.testing._internal.optests.generate_tests import generate_repro

        args = (torch.ones(2, 2),)
        kwargs = {"mat2": torch.zeros(2, 2)}
        actual = generate_repro(
            "test_schema",
            torch.ops.aten.sin.default,
            args,
            kwargs,
            save_data=True,
            dry_run=True,
        )
        actual = re.sub(r"torch.load\(\".*\.pt\"\)", 'torch.load("repro.pt")', actual)
        self.assertExpectedInline(
            actual,
            """\
# =========================================================
# BEGIN REPRO SCRIPT
# =========================================================
import torch
from torch.testing._internal.optests import opcheck

# Make sure you have loaded the library that contains the op
# via an import or torch.ops.load_library(...)
op = torch.ops.aten.sin.default

args, kwargs = torch.load("repro.pt")
opcheck(op, args, kwargs, test_utils="test_schema")
# =========================================================
# END REPRO SCRIPT
# =========================================================
""",
        )

    def test_generate_repro_no_save_data(self):
        from torch.testing._internal.optests.generate_tests import generate_repro

        args = (torch.ones(2, 2),)
        kwargs = {"mat2": torch.zeros(2, 2)}
        actual = generate_repro(
            "test_schema",
            torch.ops.aten.sin.default,
            args,
            kwargs,
            save_data=False,
            dry_run=True,
        )
        self.assertExpectedInline(
            actual,
            """\
# =========================================================
# BEGIN REPRO SCRIPT
# =========================================================
import torch
from torch.testing._internal.optests import opcheck

# Make sure you have loaded the library that contains the op
# via an import or torch.ops.load_library(...)
op = torch.ops.aten.sin.default

# If you rerun your test with PYTORCH_OPCHECK_PRINT_BETTER_REPRO=1
# we will fill in the same (args, kwargs) as in your test
args = ()  # args to the operator
kwargs = {}  # kwargs to the operator
opcheck(op, args, kwargs, test_utils="test_schema")
# =========================================================
# END REPRO SCRIPT
# =========================================================
""",
        )

    def test_failures_dict_validation(self):
        from torch.testing._internal.optests.generate_tests import (
            FailuresDict,
            validate_failures_dict_structure,
        )

        failures = {
            "mini_op_test::incorrect_schema": {
                "MiniOpTest.test_aot_dispatch_dynamic__test_delayed_error": {
                    "comment": "",
                    "status": "success",
                }
            }
        }
        with self.assertRaisesRegex(RuntimeError, "got status=success"):
            validate_failures_dict_structure(
                FailuresDict("", failures),
                torch.testing._internal.optests.generate_tests.DEFAULT_TEST_UTILS,
                MiniOpTest,
            )

        failures = {
            "mini_op_test::incorrect_schema": {
                "MiniOpTest.test_aot_dispatch__test_delayed_error": {
                    "comment": "",
                    "status": "xfail",
                },
            }
        }
        with self.assertRaisesRegex(RuntimeError, "should begin with one of"):
            validate_failures_dict_structure(
                FailuresDict("", failures),
                torch.testing._internal.optests.generate_tests.DEFAULT_TEST_UTILS,
                MiniOpTest,
            )

        failures = {
            "mini_op_test::incorrect_schema": {
                "MiniOpTest.test_aot_dispatch_dynamic__test_delayed_error_nopenopenope": {
                    "comment": "",
                    "status": "xfail",
                },
            }
        }
        with self.assertRaisesRegex(RuntimeError, "does not exist on the TestCase"):
            validate_failures_dict_structure(
                FailuresDict("", failures),
                torch.testing._internal.optests.generate_tests.DEFAULT_TEST_UTILS,
                MiniOpTest,
            )

    def test_dont_generate_decorator(self):
        self.assertTrue(hasattr(MiniOpTest, "test_dont_generate"))
        self.assertFalse(hasattr(MiniOpTest, "test_schema__test_dont_generate"))

    def test_opcheck(self):
        x = torch.randn(3, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "OpOverload"):
            torch.library.opcheck(torch.sin, (x,))
        with self.assertRaisesRegex(ValueError, "test_utils to be subset of"):
            torch.library.opcheck(torch.ops.aten.sin.default, (x,), test_utils="blah")
        result = torch.library.opcheck(torch.ops.aten.sin.default, (x,))

        self.assertEqual(
            result,
            {
                "test_schema": "SUCCESS",
                "test_autograd_registration": "SUCCESS",
                "test_faketensor": "SUCCESS",
                "test_aot_dispatch_dynamic": "SUCCESS",
            },
        )

        result = torch.library.opcheck(
            torch.ops.aten.sin.default, (x,), test_utils="test_schema"
        )
        self.assertEqual(result, {"test_schema": "SUCCESS"})

        result = torch.library.opcheck(
            torch.ops.aten.sin.default,
            (x,),
            test_utils=["test_schema", "test_faketensor"],
        )
        self.assertEqual(
            result,
            {
                "test_schema": "SUCCESS",
                "test_faketensor": "SUCCESS",
            },
        )

        result = torch.library.opcheck(
            torch.ops.aten.sin.default, (x,), test_utils="ALL"
        )
        self.assertEqual(
            result,
            {
                "test_schema": "SUCCESS",
                "test_autograd_registration": "SUCCESS",
                "test_faketensor": "SUCCESS",
                "test_aot_dispatch_static": "SUCCESS",
                "test_aot_dispatch_dynamic": "SUCCESS",
            },
        )

    @scoped_load_inline
    def test_opcheck_symbolic_faketensor_rejects_meta_guards(self, load_inline):
        load_inline(
            name="test_opcheck_symbolic_meta_guard",
            cpp_sources=r"""
torch::Tensor bad_meta(const torch::Tensor& x) {
  auto s0 = x.sym_size(0).guard_int(__FILE__, __LINE__);
  return at::empty_symint({c10::SymInt(s0), x.sym_size(1)}, x.options());
}

torch::Tensor cpu_impl(const torch::Tensor& x) {
  return x.clone();
}

TORCH_LIBRARY(opcheck_symbolic_meta_guard, m) {
  m.def("foo(Tensor x) -> Tensor");
  m.def("meta_only(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(opcheck_symbolic_meta_guard, CPU, m) {
  m.impl("foo", cpu_impl);
}

TORCH_LIBRARY_IMPL(opcheck_symbolic_meta_guard, Meta, m) {
  m.impl("foo", bad_meta);
  m.impl("meta_only", [](const torch::Tensor& x) {
    TORCH_SYM_CHECK(x.sym_size(1).sym_eq(4), "expected size 4");
    return at::empty_symint({x.sym_size(0), x.sym_size(1)}, x.options());
  });
}
""",
            functions=[],
            is_python_module=False,
        )
        op = torch.ops.opcheck_symbolic_meta_guard.foo.default
        x = torch.randn(3, 4)

        torch.library.opcheck(op, (x,), test_utils="test_faketensor")

        with self.assertRaisesRegex(
            optests.OpCheckError, "Meta/Fake kernel guarded on a symbolic size"
        ):
            torch.library.opcheck(op, (x,), test_utils="test_symbolic_faketensor")

        result = torch.library.opcheck(
            torch.ops.opcheck_symbolic_meta_guard.meta_only.default,
            (x,),
            test_utils="test_symbolic_faketensor",
        )
        self.assertEqual(result, {"test_symbolic_faketensor": "SUCCESS"})

    def test_opcheck_symbolic_faketensor_allows_check_constraints(self):
        lib = self.lib()
        lib.define("check_constraint(Tensor x) -> Tensor")
        lib.impl("check_constraint", lambda x: x.clone(), "CPU")

        @torch.library.register_fake(f"{self.test_ns}::check_constraint", lib=lib)
        def check_constraint_fake(x):
            torch._check(x.shape[1] % 8 == 0)
            return x.new_empty(x.shape)

        result = torch.library.opcheck(
            self.ns().check_constraint.default,
            (torch.randn(3, 8),),
            test_utils="test_symbolic_faketensor",
        )
        self.assertEqual(result, {"test_symbolic_faketensor": "SUCCESS"})

    def test_opcheck_symbolic_faketensor_allows_pad(self):
        import torch.nn.functional as F

        lib = self.lib()
        lib.define("pad(Tensor x) -> Tensor")
        lib.impl("pad", lambda x: F.pad(x, (1, 1)), "CPU")

        @torch.library.register_fake(f"{self.test_ns}::pad", lib=lib)
        def pad_fake(x):
            return F.pad(x, (1, 1))

        result = torch.library.opcheck(
            self.ns().pad.default,
            (torch.randn(3, 4),),
            test_utils="test_symbolic_faketensor",
        )
        self.assertEqual(result, {"test_symbolic_faketensor": "SUCCESS"})

    def test_opcheck_symbolic_faketensor_wrapper_subclass(self):
        lib = self.lib()
        lib.define("wrapper_input(Tensor x) -> Tensor")
        lib.impl("wrapper_input", lambda x: x.clone(), "CPU")

        @torch.library.register_fake(f"{self.test_ns}::wrapper_input", lib=lib)
        def wrapper_input_fake(x):
            return x.new_empty(x.shape)

        x = TwoTensor(torch.randn(3, 4), torch.randn(3, 4))
        result = torch.library.opcheck(
            self.ns().wrapper_input.default,
            (x,),
            test_utils="test_symbolic_faketensor",
        )
        self.assertEqual(result, {"test_symbolic_faketensor": "SUCCESS"})

    @skipIfTorchDynamo("OpCheckMode skips opcheck checks while Dynamo is compiling")
    def test_generate_opcheck_tests_ignores_experimental_xfails_for_pt2_compliance(
        self,
    ):
        lib = self.lib()
        lib.define(
            "symbolic_xfail(Tensor x) -> Tensor",
            tags=(torch.Tag.pt2_compliant_tag,),
        )
        lib.impl("symbolic_xfail", lambda x: x.clone(), "CPU")

        @torch.library.register_fake(f"{self.test_ns}::symbolic_xfail", lib=lib)
        def symbolic_xfail_fake(x):
            return x.new_empty((int(x.shape[0]), x.shape[1]))

        op = self.ns().symbolic_xfail.default

        class GeneratedTest(unittest.TestCase):
            def test_op(self):
                op(torch.randn(3, 4))

        with tempfile.TemporaryDirectory() as tmpdir:
            failures_dict_path = os.path.join(tmpdir, "failures_dict.json")
            optests.generate_tests.FailuresDict(failures_dict_path, {}).save()
            optests.generate_opcheck_tests(
                GeneratedTest,
                [self.test_ns],
                failures_dict_path,
                test_utils=["test_symbolic_faketensor"],
            )

            with patch.dict(os.environ, {"PYTORCH_OPCHECK_ACCEPT": "1"}):
                GeneratedTest("test_symbolic_faketensor__test_op").debug()

            failures_dict = optests.generate_tests.FailuresDict.load(failures_dict_path)
            self.assertEqual(
                failures_dict.get_status(
                    f"{self.test_ns}::symbolic_xfail",
                    "GeneratedTest.test_symbolic_faketensor__test_op",
                ),
                "xfail",
            )

            class GeneratedTagTest(unittest.TestCase):
                def test_op(self):
                    op(torch.randn(3, 4))

            optests.generate_opcheck_tests(
                GeneratedTagTest,
                [self.test_ns],
                failures_dict_path,
                test_utils=["test_symbolic_faketensor"],
            )
            GeneratedTagTest(
                "test_pt2_compliant_tag__test_custom_op_symbolic_xfail"
            ).debug()

    @unittest.skipIf(not TEST_CUDA, "pinned CPU memory requires CUDA")
    @unittest.skipIf(
        PYTORCH_CUDA_MEMCHECK, "is_pinned uses failure to detect pointer property"
    )
    def test_opcheck_preserves_pinned_memory_for_schema_check(self):
        lib = self.lib()
        lib.define("requires_pinned(Tensor x) -> Tensor")
        op = self.ns().requires_pinned.default

        def requires_pinned_impl(x):
            if not x.is_pinned():
                raise RuntimeError("expected pinned input")
            return x.clone()

        lib.impl("requires_pinned", requires_pinned_impl, "CPU")

        x = torch.arange(12, dtype=torch.float32, pin_memory=True).view(3, 4)
        torch.library.opcheck(op, (x,), test_utils="test_schema")

    @unittest.skipIf(not TEST_CUDA, "pinned CPU memory requires CUDA")
    @unittest.skipIf(
        PYTORCH_CUDA_MEMCHECK, "is_pinned uses failure to detect pointer property"
    )
    def test_opcheck_preserves_pinned_memory_by_default(self):
        @torch.library.custom_op(
            f"{self.test_ns}::requires_pinned_default", mutates_args=()
        )
        def requires_pinned_default(x: torch.Tensor) -> torch.Tensor:
            if not x.is_pinned():
                raise RuntimeError("expected pinned input")
            return x + 1

        @requires_pinned_default.register_fake
        def _(x):
            return torch.empty_like(x)

        x = torch.arange(12, dtype=torch.float32, pin_memory=True).view(3, 4)
        result = torch.library.opcheck(requires_pinned_default, (x,))

        self.assertEqual(
            result,
            {
                "test_schema": "SUCCESS",
                "test_autograd_registration": "SUCCESS",
                "test_faketensor": "SUCCESS",
                "test_aot_dispatch_dynamic": "SUCCESS",
            },
        )

    @skipIfTorchDynamo("recursive dynamo")
    def test_safe_aot_autograd_check_checks_gradients_for_non_leaf_inputs(self):
        original_assert_close = torch.testing.assert_close
        gradient_asserts = []

        def assert_close(actual, expected, *args, **kwargs):
            if isinstance(actual, tuple) and isinstance(expected, tuple):
                gradient_asserts.append((actual, expected))
            return original_assert_close(actual, expected, *args, **kwargs)

        leaf = torch.randn(3, requires_grad=True)
        non_leaf = leaf * 2
        with patch("torch.testing.assert_close", assert_close):
            optests.generate_tests.safe_aot_autograd_check(
                torch.ops.aten.sin.default,
                (non_leaf,),
                {},
                dynamic=True,
            )

        self.assertEqual(len(gradient_asserts), 1)

    # Nested breaks expose a Dynamo wrapper-protocol hasattr bug here (#201908).
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_aot_autograd_copy_does_not_check_pinned_memory_for_wrapper_subclass(
        self,
    ):
        x = AOTAutogradCopyNoIsPinnedWrapperSubclass(torch.randn(4, 6))

        cloned = _clone_input_for_aot_autograd(x)

        self.assertIsInstance(cloned, AOTAutogradCopyNoIsPinnedWrapperSubclass)
        self.assertEqual(cloned.elem, x.elem)
        self.assertNotEqual(cloned.elem.data_ptr(), x.elem.data_ptr())

    @unittest.skipIf(not TEST_CUDA, "pinned CPU memory requires CUDA")
    @unittest.skipIf(
        PYTORCH_CUDA_MEMCHECK, "is_pinned uses failure to detect pointer property"
    )
    def test_safe_schema_check_copy_inputs_preserves_pinned_memory_and_copies(self):
        lib = self.lib()
        lib.define("check_and_mutate(Tensor(a!) x) -> ()")
        op = self.ns().check_and_mutate.default
        seen_inputs = []

        def check_and_mutate_impl(x):
            seen_inputs.append((x.is_pinned(), x.data_ptr(), x.stride()))
            x.add_(1)

        lib.impl("check_and_mutate", check_and_mutate_impl, "CPU")

        x = torch.zeros(4, 6, pin_memory=True)[:, ::2]
        optests.generate_tests.safe_schema_check(op, (x,), {}, copy_inputs=True)

        self.assertEqual(x, torch.zeros_like(x))
        self.assertEqual(len(seen_inputs), 1)
        self.assertTrue(seen_inputs[-1][0])
        self.assertNotEqual(seen_inputs[-1][1], x.data_ptr())
        self.assertEqual(seen_inputs[-1][2], x.stride())

        optests.generate_tests.safe_schema_check(op, (x,), {}, copy_inputs=False)

        self.assertEqual(x, torch.ones_like(x))
        self.assertEqual(len(seen_inputs), 2)
        self.assertEqual(seen_inputs[-1][1], x.data_ptr())

    def test_opcheck_customopdef(self):
        sample_inputs = [
            (torch.randn(3),),
            (torch.randn(3, requires_grad=True),),
        ]
        if torch.cuda.is_available():
            sample_inputs.extend(
                [
                    (torch.randn(3, device="cuda"),),
                    (torch.randn(3, device="cuda", requires_grad=True),),
                ]
            )
        for args in sample_inputs:
            torch.library.opcheck(custom_op_db.numpy_cube, args)

    def test_is_inside_opcheck_mode(self):
        self.assertFalse(optests.is_inside_opcheck_mode())
        with optests.generate_tests.OpCheckMode(
            ["foo"], "bar", lambda x: x, None, "baz", "brr"
        ):
            self.assertTrue(optests.is_inside_opcheck_mode())

    @patch("torch._functorch.config.check_custom_op_aliasing", False)
    def test_opcheck_bad_op(self):
        op = op_with_incorrect_schema(self, "foo")
        x = torch.randn(3)
        with self.assertRaisesRegex(Exception, "is not defined to alias output"):
            torch.library.opcheck(op, (x,))

        result = torch.library.opcheck(op, (x,), raise_exception=False)
        self.assertTrue(isinstance(result["test_schema"], RuntimeError))
        del result["test_schema"]
        self.assertEqual(
            result,
            {
                "test_autograd_registration": "SUCCESS",
                "test_faketensor": "SUCCESS",
                "test_aot_dispatch_dynamic": "SUCCESS",
            },
        )

    def test_opcheck_does_not_require_extra_deps(self):
        # torch.testing._internal.common_utils comes with a lot of additional
        # test-time dependencies. Since opcheck is public API, it should be
        # usable only with pytorch install-time dependencies.
        cmd = [
            sys.executable,
            "-c",
            "import torch; import sys; \
               x = torch.randn(3, requires_grad=True); \
               torch.library.opcheck(torch.ops.aten.sin.default, (x,)); \
               assert 'expecttest' not in sys.modules; \
               assert 'torch.testing._internal.common_utils' not in sys.modules",
        ]
        subprocess.check_output(cmd, shell=False)


class TestTypeConversion(TestCase):
    """In infer_schema(), we try to suggest a correct type when the type annotation is wrong."""

    def setUp(self):
        super().setUp()
        self.supported_base_types = [
            int,
            float,
            bool,
            str,
            torch.device,
            torch.Tensor,
            torch.dtype,
            torch.types.Number,
        ]

    def test_simple_tuple(self):
        self.assertEqual(list, tuple_to_list(Tuple))

    def test_supported_types(self):
        for t in self.supported_base_types:
            result_type = tuple_to_list(Tuple[t, t, t])
            self.assertEqual(result_type, list[t])

            result_type = tuple_to_list(Tuple[t])
            self.assertEqual(result_type, list[t])

    def test_optional(self):
        for t in self.supported_base_types:
            result_type = tuple_to_list(Tuple[t, Optional[t]])
            self.assertEqual(result_type, list[Optional[t]])

            result_type = tuple_to_list(Tuple[t, t, Optional[t]])
            self.assertEqual(result_type, list[Optional[t]])

            result_type = tuple_to_list(Tuple[t, ...])
            self.assertEqual(result_type, list[t])

    def test_mixed_types(self):
        result_type = tuple_to_list(Tuple[int, float])
        self.assertEqual(result_type, list[int | float])

        result_type = tuple_to_list(Tuple[int, float, str])
        self.assertEqual(result_type, list[int | float | str])


class TestOpProfiles(TestCase):
    def get_sample_op_profile(self, opname) -> dict[str, set[OpProfile]]:
        return {
            opname: {
                OpProfile(
                    args_profile=(
                        TensorMetadata(
                            rank=2,
                            dtype=torch.float32,
                            device=torch.device("cpu"),
                            layout=torch.strided,
                        ),
                        TensorMetadata(
                            rank=2,
                            dtype=torch.float32,
                            device=torch.device("cpu"),
                            layout=torch.strided,
                        ),
                    ),
                    out_profile=TensorMetadata(
                        rank=2,
                        dtype=torch.float32,
                        device=torch.device("cpu"),
                        layout=torch.strided,
                    ),
                )
            }
        }

    def test_fake_registration(self):
        fm = torch._subclasses.FakeTensorMode(
            shape_env=ShapeEnv(allow_dynamic_output_shape_ops=True)
        )
        t1 = fm.from_tensor(torch.ones(3, 3))
        t2 = fm.from_tensor(torch.ones(3, 3))
        op_profiles = self.get_sample_op_profile("mylib.foo2.default")

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo2",
                "(Tensor a, Tensor b) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo2", "cpu", lib=lib)
            def foo_impl(a, b):
                return a + b

            with (
                self.assertRaisesRegex(
                    torch._subclasses.fake_tensor.UnsupportedOperatorException,
                    "mylib.foo2.default",
                ),
                fm,
            ):
                torch.ops.mylib.foo2(t1, t2)

            with (
                torch._library.fake_profile.unsafe_generate_fake_kernels(op_profiles),
                fm,
            ):
                torch.ops.mylib.foo2(t1, t2)

                with self.assertRaisesRegex(MissingOpProfile, "mylib::foo2"):
                    torch.ops.mylib.foo2(torch.ones(3, 3, 3), torch.ones(3, 3, 3))

            with (
                self.assertRaisesRegex(
                    torch._subclasses.fake_tensor.UnsupportedOperatorException,
                    "mylib.foo2.default",
                ),
                fm,
            ):
                torch.ops.mylib.foo2(t1, t2)

    def test_duplicate_registration_impl(self):
        fm = torch._subclasses.FakeTensorMode(
            shape_env=ShapeEnv(allow_dynamic_output_shape_ops=True)
        )
        t1 = fm.from_tensor(torch.ones(3, 3))
        t2 = fm.from_tensor(torch.ones(3, 3))

        op_profiles = self.get_sample_op_profile("mylib.foo3.default")

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo3",
                "(Tensor a, Tensor b) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo3", "cpu", lib=lib)
            def foo3_impl(a, b):
                return a + b

            @torch.library.register_fake("mylib::foo3", lib=lib)
            def foo3_impl_fake(a, b):
                return (a + b).to(dtype=torch.bfloat16)

            with fm:
                self.assertEqual(torch.ops.mylib.foo3(t1, t2).dtype, torch.bfloat16)

            with torch._library.fake_profile.unsafe_generate_fake_kernels(op_profiles):
                with fm:
                    self.assertEqual(torch.ops.mylib.foo3(t1, t2).dtype, torch.float32)

            with fm:
                self.assertEqual(torch.ops.mylib.foo3(t1, t2).dtype, torch.bfloat16)

    def test_duplicate_registration_custom_op(self):
        fm = torch._subclasses.FakeTensorMode(
            shape_env=ShapeEnv(allow_dynamic_output_shape_ops=True)
        )
        t1 = fm.from_tensor(torch.ones(3, 3))
        t2 = fm.from_tensor(torch.ones(3, 3))

        op_profiles = self.get_sample_op_profile("mylib.foo1.default")

        @torch.library.custom_op("mylib::foo1", mutates_args=())
        def foo_impl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

        @torch.library.register_fake("mylib::foo1")
        def foo_impl_fake(a, b):
            return torch.empty_like(a, dtype=torch.bfloat16)

        with fm:
            self.assertEqual(torch.ops.mylib.foo1(t1, t2).dtype, torch.bfloat16)

        with torch._library.fake_profile.unsafe_generate_fake_kernels(op_profiles):
            with fm:
                self.assertEqual(torch.ops.mylib.foo1(t1, t2).dtype, torch.float32)

        with fm:
            self.assertEqual(torch.ops.mylib.foo1(t1, t2).dtype, torch.bfloat16)

    def test_yaml(self):
        op_profiles = self.get_sample_op_profile("mylib.foo.default")
        yaml_str = generate_yaml_from_profiles(op_profiles)
        loaded = read_profiles_from_yaml(yaml_str)
        self.assertEqual(op_profiles, loaded)

    @unittest.skipIf(IS_WINDOWS, "Windows not supported for this test")
    def test_save_to_file(self):
        op_profile = self.get_sample_op_profile("mylib.foo.default")

        # Saving with buffer
        buffer = io.BytesIO()
        save_op_profiles(op_profile, buffer)
        buffer.seek(0)
        loaded = load_op_profiles(buffer)
        self.assertEqual(op_profile, loaded)

        # Saving with file
        with tempfile.NamedTemporaryFile() as f:
            save_op_profiles(op_profile, f.name)
            f.seek(0)
            loaded = load_op_profiles(f.name)
            self.assertEqual(op_profile, loaded)

        # Saving with Path
        with TemporaryFileName() as fname:
            path = Path(fname)
            save_op_profiles(op_profile, path)
            loaded = load_op_profiles(path)
            self.assertEqual(op_profile, loaded)

    def test_version(self):
        op_profiles = self.get_sample_op_profile("mylib.foo.default")
        yaml_str = generate_yaml_from_profiles(op_profiles)
        loaded = yaml.safe_load(yaml_str)
        loaded["torch_version"] = "2.7"
        yaml_str = yaml.dump(loaded, sort_keys=False)
        with self.assertRaisesRegex(RuntimeError, "Unable to load outdated profile"):
            loaded = read_profiles_from_yaml(yaml_str)


only_for = ("cpu", "cuda", "xpu")
instantiate_device_type_tests(
    TestCustomOpTesting, globals(), only_for=only_for, allow_xpu=True
)
instantiate_parametrized_tests(TestCustomOp)
instantiate_parametrized_tests(TestCustomOpAPI)


if __name__ == "__main__":
    run_tests()
