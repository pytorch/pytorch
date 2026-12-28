# Owner(s): ["module: PrivateUse1"]
import subprocess
import sys
import textwrap
import unittest

import numpy as np

import torch
import torch._C
import torch._dynamo
from torch.testing._internal.common_utils import run_tests, TestCase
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


@torch.library.impl("aten::detach", "privateuseone")
def detach(self):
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

    def test_accelerator_synchronize_lazy_init_contracts(self):
        with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
            torch._C._accelerator_synchronizeDevice(device_index=0)  # type: ignore[call-arg]

        sync_err = "Backend doesn't support synchronizing all streams on device."
        cases = {
            "lazy_init_without_context_lazy_init": textwrap.dedent(
                f"""\
                import torch
                from torch.utils.backend_registration import (
                    _setup_privateuseone_for_python_backend,
                )

                class LazyBackend:
                    def __init__(self):
                        self.initialized = False
                        self.lazy_init_calls = 0

                    def _lazy_init(self):
                        self.lazy_init_calls += 1
                        self.initialized = True

                    def init(self):
                        self._lazy_init()

                    def is_initialized(self):
                        return self.initialized

                mod = LazyBackend()
                _setup_privateuseone_for_python_backend("myacc", backend_module=mod)
                for arg in (None, "myacc", torch.device("myacc"), 0):
                    torch.accelerator.synchronize(arg)
                torch.accelerator.synchronize()
                if mod.lazy_init_calls != 0:
                    raise AssertionError(f"expected 0 _lazy_init calls, got {{mod.lazy_init_calls}}")
                try:
                    torch.accelerator.synchronize("cpu")
                    raise AssertionError("expected ValueError for cpu")
                except ValueError as e:
                    if "doesn't match the current accelerator" not in str(e):
                        raise
                mod.init()
                for call in (
                    lambda: torch.accelerator.synchronize(),
                    lambda: torch.accelerator.synchronize("myacc"),
                    lambda: torch.accelerator.synchronize(0),
                ):
                    try:
                        call()
                        raise AssertionError("expected RuntimeError after mod.init()")
                    except RuntimeError as e:
                        if {sync_err!r} not in str(e):
                            raise
                """
            ),
            "eager_dummy_backend_module": textwrap.dedent(
                f"""\
                import torch
                from torch.utils.backend_registration import (
                    _setup_privateuseone_for_python_backend,
                )

                _setup_privateuseone_for_python_backend("myacc")
                for call in (
                    lambda: torch.accelerator.synchronize(),
                    lambda: torch.accelerator.synchronize(0),
                ):
                    try:
                        call()
                        raise AssertionError("expected RuntimeError for eager backend")
                    except RuntimeError as e:
                        if {sync_err!r} not in str(e):
                            raise
                """
            ),
            "no_lazy_init_with_is_initialized_false": textwrap.dedent(
                """\
                import torch
                from torch.utils.backend_registration import (
                    _setup_privateuseone_for_python_backend,
                )

                class UninitBackend:
                    def is_initialized(self):
                        return False

                _setup_privateuseone_for_python_backend(
                    "myacc", backend_module=UninitBackend()
                )
                torch.accelerator.synchronize()
                torch.accelerator.synchronize(0)
                """
            ),
            "no_lazy_init_without_is_initialized": textwrap.dedent(
                f"""\
                import torch
                from torch.utils.backend_registration import (
                    _setup_privateuseone_for_python_backend,
                )

                class BareBackend:
                    pass

                _setup_privateuseone_for_python_backend(
                    "myacc", backend_module=BareBackend()
                )
                try:
                    torch.accelerator.synchronize()
                    raise AssertionError("expected RuntimeError for bare eager backend")
                except RuntimeError as e:
                    if {sync_err!r} not in str(e):
                        raise
                """
            ),
            "is_initialized_exception_propagates": textwrap.dedent(
                """\
                import torch
                from torch.utils.backend_registration import (
                    _setup_privateuseone_for_python_backend,
                )

                class BrokenBackend:
                    def is_initialized(self):
                        raise RuntimeError("is_initialized boom")

                _setup_privateuseone_for_python_backend(
                    "myacc", backend_module=BrokenBackend()
                )
                try:
                    torch.accelerator.synchronize()
                    raise AssertionError("expected RuntimeError from is_initialized()")
                except RuntimeError as e:
                    if "is_initialized boom" not in str(e):
                        raise
                """
            ),
            "moduleless_privateuse1": textwrap.dedent(
                """\
                import sys
                import torch
                from torch.utils.backend_registration import (
                    _DummyDeviceGuard,
                    _DummyPrivateUse1Hook,
                )

                torch.utils.rename_privateuse1_backend("myacc")
                torch._C._acc.register_python_privateuseone_hook(_DummyPrivateUse1Hook())
                torch._C._acc.register_python_privateuseone_device_guard(
                    _DummyDeviceGuard()
                )
                if torch.accelerator.current_accelerator() != torch.device("myacc"):
                    raise AssertionError("expected renamed PrivateUse1 accelerator")
                torch.accelerator.synchronize()
                torch.accelerator.synchronize(0)
                torch.accelerator.graphs._init_accelerator_if_registered()
                sys.modules["torch.myacc"] = None
                torch.accelerator.synchronize()
                torch.accelerator.graphs._init_accelerator_if_registered()
                """
            ),
            "lazy_init_attr_error_propagates": textwrap.dedent(
                """\
                import torch
                from torch.utils.backend_registration import (
                    _setup_privateuseone_for_python_backend,
                )

                class BrokenLazyInitBackend:
                    @property
                    def _lazy_init(self):
                        raise RuntimeError("lazy_init boom")

                _setup_privateuseone_for_python_backend(
                    "myacc", backend_module=BrokenLazyInitBackend()
                )
                try:
                    torch.accelerator.synchronize()
                    raise AssertionError("expected RuntimeError from _lazy_init lookup")
                except RuntimeError as e:
                    if "lazy_init boom" not in str(e):
                        raise
                """
            ),
        }

        for name, script in cases.items():
            with self.subTest(case=name):
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    run_tests()
