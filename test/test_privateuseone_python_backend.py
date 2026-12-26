# Owner(s): ["module: PrivateUse1"]
import unittest

import numpy as np

import torch
import torch._C
import torch._dynamo
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils.backend_registration import _setup_privateuseone_for_python_backend


_setup_privateuseone_for_python_backend("npy")

aten = torch.ops.aten


# NOTE: From https://github.com/albanD/subclass_zoo/blob/main/new_device.py
# but using torch.library instead of `__torch_dispatch__`
class MyDeviceTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, size, dtype, raw_data=None, requires_grad=False):
        # Use a meta Tensor here to be used as the wrapper
        res = torch._C._acc.create_empty_tensor(size, dtype)
        res.__class__ = MyDeviceTensor
        return res

    def __init__(self, size, dtype, raw_data=None, requires_grad=False):
        # Store any provided user raw_data
        self.raw_data = raw_data

    def __repr__(self):
        return "MyDeviceTensor" + str(self.raw_data)

    __str__ = __repr__


def wrap(arr, shape, dtype):
    # hard code float32 for tests
    return MyDeviceTensor(shape, dtype, arr)


def unwrap(arr):
    return arr.raw_data


# Add some ops
@torch.library.impl("aten::add.Tensor", "privateuseone")
def add(t1, t2):
    out = unwrap(t1) + unwrap(t2)
    return wrap(out, out.shape, torch.float32)


@torch.library.impl("aten::mul.Tensor", "privateuseone")
def mul(t1, t2):
    # If unsure what should be the result's properties, you can
    # use the super_fn (can be useful for type promotion)
    out = unwrap(t1) * unwrap(t2)
    return wrap(out, out.shape, torch.float32)


DETACH_CALLS = [0]


@torch.library.impl("aten::detach", "privateuseone")
def detach(self):
    DETACH_CALLS[0] += 1
    out = unwrap(self)
    return wrap(out, out.shape, torch.float32)


@torch.library.impl("aten::empty_strided", "privateuseone")
def empty_strided(
    size, stride, *, dtype=None, layout=None, device=None, pin_memory=None
):
    dtype = dtype if dtype is not None else torch.float32
    out = np.empty(size)
    return wrap(out, out.shape, dtype)


@torch.library.impl("aten::_copy_from", "privateuseone")
def _copy_from(a, b):
    if a.device.type == "npy":
        npy_data = unwrap(a)
    else:
        npy_data = a.numpy()
    b.raw_data = npy_data


@torch.library.impl("aten::view", "privateuseone")
def _view(a, b):
    ans = unwrap(a)
    return wrap(ans, a.shape, a.dtype)


@torch.library.impl("aten::empty.memory_format", "privateuseone")
def empty_memory_format(
    size, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None
):
    dtype = dtype if dtype is not None else torch.float32
    ans = np.empty(size)
    return wrap(ans, ans.shape, dtype)


@torch.library.impl("aten::sum", "privateuseone")
def sum_int_list(*args, **kwargs):
    ans = unwrap(args[0]).sum()
    return wrap(ans, ans.shape, torch.float32)


@torch.library.impl("aten::ones_like", "privateuseone")
def ones_like(
    self, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None
):
    ans = np.ones_like(unwrap(self))
    return wrap(ans, ans.shape, torch.float32)


@torch.library.impl("aten::expand", "privateuseone")
def expand(self, size, *, implicit=False):
    ans = np.broadcast_to(self.raw_data, size)
    return wrap(ans, ans.shape, torch.float32)


@torch.library.impl("aten::as_strided", "privateuseone")
def as_strided(self, size, stride, storage_offset=None):
    ans = np.lib.stride_tricks.as_strided(self.raw_data, size, stride)
    return wrap(ans, ans.shape, torch.float32)


@torch.library.impl("aten::pow.Scalar", "privateuseone")
def pow_scalar(scalar, exponent):
    ans = np.power(scalar, unwrap(exponent))
    return wrap(ans, ans.shape, torch.float32)


class PrivateUse1BackendTest(TestCase):
    @classmethod
    def setupClass(cls):
        pass

    def test_accessing_is_pinned(self):
        a_cpu = torch.randn((2, 2))
        # Assert this don't throw:
        _ = a_cpu.is_pinned()

    @unittest.skip(
        "Disabled due to CI failures; see "
        "https://github.com/pytorch/pytorch/issues/190232"
    )
    def test_backend_simple(self):
        a_cpu = torch.randn((2, 2))
        b_cpu = torch.randn((2, 2))
        # Assert this don't throw:
        a = a_cpu.to("privateuseone")
        b = b_cpu.to("privateuseone")

        a.requires_grad = True
        b.requires_grad = True
        c = (a + b).sum()
        c.backward()
        self.assertTrue(np.allclose(a.grad.raw_data, np.ones((2, 2))))

    # The False arm pins the regression: it fails on main.  The True arm only
    # smoke-tests the C++ fake path, which never reaches this constructor.
    @parametrize("requires_grad", [False, True])
    @parametrize("use_cpp_fake_tensor", [False, True])
    def test_fake_tensor_construction_does_not_dispatch_detach(
        self, use_cpp_fake_tensor, requires_grad
    ):
        # https://github.com/pytorch/pytorch/issues/196309
        # FakeTensor construction detaches its element inside
        # Tensor._make_subclass.  mode.from_tensor(x) is safe because that
        # element still carries the Meta bit; fx.view(-1) is what triggers
        # the bug: the view rebuilds a FakeTensor from a backend-typed
        # element, and without the Meta include in
        # torch/_subclasses/fake_tensor.py that detach would reach this
        # fixture's aten::detach kernel, whose unwrap() fails on the meta
        # element with AttributeError.
        a_cpu = torch.randn((2, 2))
        x = wrap(a_cpu, (2, 2), torch.float32)
        x.requires_grad_(requires_grad)
        ft = torch._subclasses.fake_tensor
        exclude_before = torch._C._dispatch_tls_local_exclude_set()
        include_before = torch._C._dispatch_tls_local_include_set()
        detach_calls = DETACH_CALLS[0]
        with torch._dynamo.config.patch(use_cpp_fake_tensor=use_cpp_fake_tensor):
            with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
                fx = mode.from_tensor(x)
                self.assertEqual(DETACH_CALLS[0], detach_calls)
                # The other half of the predicate: a fake element must not take
                # the guard.  is_fake_tensor is what keeps the include out of
                # in_kernel_invocation_manager, so pin it here.  assertIs and
                # not assertFalse, so a deleted final return (None) fails too.
                self.assertIs(ft._detach_needs_meta_include(fx), False)
                fv = fx.view(-1)
        self.assertEqual(tuple(fv.shape), (4,))
        self.assertEqual(fv.device.type, "npy")
        # The detach must stay on the Meta kernel; this fixture's
        # aten::detach would bump the counter (and then fail).
        self.assertEqual(DETACH_CALLS[0], detach_calls)
        # The Meta include guard writes only the thread-local include set and
        # restores it on exit; the exclude set is never touched.  Assert both,
        # so an unbalanced restore, or a guard that starts writing the exclude
        # set, fails here.
        self.assertEqual(torch._C._dispatch_tls_local_exclude_set(), exclude_before)
        self.assertEqual(torch._C._dispatch_tls_local_include_set(), include_before)

        if not use_cpp_fake_tensor:
            # Pin the trigger: with the gate forced off this construction must
            # fail.  Otherwise the element stopped carrying the backend key and
            # the assertions above would pass on unpatched code too, silently
            # turning this into a non-regression test.  The C++ fake arm above
            # smoke-tests the C++ path, which never reaches this predicate.
            orig = ft._detach_needs_meta_include
            ft._detach_needs_meta_include = lambda elem: False
            try:
                with torch._dynamo.config.patch(use_cpp_fake_tensor=False):
                    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
                        fx = mode.from_tensor(x)
                        calls_before = DETACH_CALLS[0]
                        with self.assertRaisesRegex(AttributeError, "raw_data"):
                            fx.view(-1)
                # the failure must come from this fixture's detach kernel
                self.assertEqual(DETACH_CALLS[0], calls_before + 1)
            finally:
                ft._detach_needs_meta_include = orig

    def test_ldexp(self):
        a_cpu = torch.tensor([1.0, 2.0], dtype=torch.float32)
        b_cpu = torch.tensor([1, 2], dtype=torch.int32)
        a = a_cpu.to("privateuseone")
        b = b_cpu.to("privateuseone")
        res = torch.ldexp(a, b)
        # Disable Dynamo tracing on test assertions to prevent compile-time FakeTensor crashes
        torch._dynamo.disable(self.assertTrue)(
            np.allclose(unwrap(res), np.array([2.0, 8.0]))
        )


instantiate_parametrized_tests(PrivateUse1BackendTest)


if __name__ == "__main__":
    run_tests()
