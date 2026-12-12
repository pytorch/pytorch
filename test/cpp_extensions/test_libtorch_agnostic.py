# Owner(s): ["module: cpp"]

import gc
import importlib
import math
import sysconfig
import unittest
import warnings
import weakref
from contextlib import nullcontext
from pathlib import Path

import torch
from torch._dynamo.testing import CompileCounter
from torch.testing._internal import common_device_type
from torch.testing._internal.common_cuda import _get_torch_cuda_version
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    dtypes,
    instantiate_device_type_tests,
    onlyCPU,
    onlyCUDA,
    onlyCUDAAndPRIVATEUSE1,
)
from torch.testing._internal.common_dtype import all_types_and
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    install_cpp_extension,
    parametrize,
    run_tests,
    set_warn_always_context,
    skipIfTorchDynamo,
    skipIfWindows,
    subtest,
    TemporaryFileName,
    TEST_WITH_TORCHDYNAMO,
    TestCase,
    xfailIf,
)


def _torchVersionLessThan(major, minor):
    version_parts = torch.__version__.split(".")
    current_major = int(version_parts[0])
    current_minor = int(
        version_parts[1].split("+")[0].split("a")[0].split("b")[0].split("rc")[0]
    )
    return (current_major < major) or (current_major == major and current_minor < minor)


def skipIfTorchVersionLessThan(major, minor):
    """Skip test if PyTorch version is less than specified version."""

    def decorator(func):
        reason = f"Test requires PyTorch >= {major}.{minor}, current version is {torch.__version__}"
        return unittest.skipIf(_torchVersionLessThan(major, minor), reason)(func)

    return decorator


@unittest.skipIf(
    sysconfig.get_config_var("Py_GIL_DISABLED") == 1,
    "Cpython limited API not available, see https://github.com/python/cpython/issues/111506",
)
class TestLibtorchAgnostic(TestCase):
    """
    Tests for versioned libtorch_agnostic extensions.

    This test class supports testing:

    - libtorch_agn_2_9: Extension built with TORCH_TARGET_VERSION=2.9.0
    - libtorch_agn_2_10: Extension built with TORCH_TARGET_VERSION=2.10.0
    - libtorch_agn_2_11: Extension built with TORCH_TARGET_VERSION=2.11.0
    - libtorch_agn_2_12: Extension built with TORCH_TARGET_VERSION=2.12.0
    - libtorch_agn_2_13: Extension built with TORCH_TARGET_VERSION=2.13.0
    - libtorch_agn_2_14: Extension built with TORCH_TARGET_VERSION=2.14.0
    - libtorch_agn_2_15: Extension built with TORCH_TARGET_VERSION=2.15.0
    - libtorch_agn_2_16: Extension built with TORCH_TARGET_VERSION=2.16.0
    - libtorch_agn_2_17: Extension built with TORCH_TARGET_VERSION=2.17.0

    Tests should be decorated with @skipIfTorchVersionLessThan to indicate the
    version that they target.
    """

    @classmethod
    @getattr(common_device_type, "preserves_device_selection", lambda fn: fn)
    def setUpClass(cls):
        # Build versioned extensions
        base_dir = Path(__file__).parent

        try:
            import libtorch_agn_2_9  # noqa: F401
        except Exception:
            install_cpp_extension(
                extension_root=base_dir / "libtorch_agn_2_9_extension"
            )

        # Only build 2.X extension if running on PyTorch 2.X+
        import re

        version_parts = torch.__version__.split(".")
        current_major = int(version_parts[0])
        # Extract just the numeric part of the minor version (handles "10+git", "10a1", etc.)
        current_minor = int(re.match(r"\d+", version_parts[1]).group())

        if (current_major > 2) or (current_major == 2 and current_minor >= 10):
            try:
                import libtorch_agn_2_10  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_10_extension"
                )
        else:
            print(f"Skipping 2.10 extension (running on PyTorch {torch.__version__})")

        if (current_major > 2) or (current_major == 2 and current_minor >= 11):
            try:
                import libtorch_agn_2_11  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_11_extension"
                )
        else:
            print(f"Skipping 2.11 extension (running on PyTorch {torch.__version__})")

        if (current_major > 2) or (current_major == 2 and current_minor >= 12):
            try:
                import libtorch_agn_2_12  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_12_extension"
                )
        else:
            print(f"Skipping 2.12 extension (running on PyTorch {torch.__version__})")

        if (current_major > 2) or (current_major == 2 and current_minor >= 13):
            try:
                import libtorch_agn_2_13  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_13_extension"
                )
        else:
            print(f"Skipping 2.13 extension (running on PyTorch {torch.__version__})")

        if (current_major > 2) or (current_major == 2 and current_minor >= 14):
            try:
                import libtorch_agn_2_14  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_14_extension"
                )
        else:
            print(f"Skipping 2.14 extension (running on PyTorch {torch.__version__})")

        if (current_major > 2) or (current_major == 2 and current_minor >= 15):
            try:
                import libtorch_agn_2_15  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_15_extension"
                )
        else:
            print(f"Skipping 2.15 extension (running on PyTorch {torch.__version__})")

        if (current_major > 2) or (current_major == 2 and current_minor >= 16):
            try:
                import libtorch_agn_2_16  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_16_extension"
                )
        else:
            print(f"Skipping 2.16 extension (running on PyTorch {torch.__version__})")

        if (current_major > 2) or (current_major == 2 and current_minor >= 17):
            try:
                import libtorch_agn_2_17  # noqa: F401
            except Exception:
                install_cpp_extension(
                    extension_root=base_dir / "libtorch_agn_2_17_extension"
                )
        else:
            print(f"Skipping 2.17 extension (running on PyTorch {torch.__version__})")

    def assertStableError(self, error_type, *, regex_before, regex_after):
        regex = regex_before if _torchVersionLessThan(2, 13) else regex_after
        return self.assertRaisesRegex(error_type, regex)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize("case", ["view", "slice", "slice_none", "size"])
    @parametrize("symbolic", [False, True])
    def test_symint_dispatcher(self, device, case, symbolic):
        import libtorch_agn_2_16 as libtorch_agnostic

        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        ops = libtorch_agnostic.ops
        mode = FakeTensorMode(shape_env=shape_env) if symbolic else nullcontext()
        with mode:
            size = shape_env.create_unbacked_symint() if symbolic else 3
            x = torch.empty(
                size + 2 if case == "slice" and not symbolic else size,
                4,
                device=device,
            )
            if case == "size":
                result = ops.symint_size(x, 0)
            elif case == "view":
                result = ops.symint_view(x, [4, size])
                self.assertEqual(result.shape[0], 4)
                result = result.shape[1]
            else:
                if case == "slice":
                    result = ops.symint_slice(
                        x, 0, 0 if symbolic else 1, size if symbolic else size + 1, 1
                    )
                else:
                    result = ops.symint_slice(x, 0, None, None, 1)
                self.assertEqual(result.shape[1], 4)
                result = result.shape[0]
            if symbolic:
                self.assertIsInstance(result, torch.SymInt)
                self.assertEqual(result.node.expr, size.node.expr)
            else:
                self.assertEqual(result, size)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_symint_dispatcher_backed_size(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        from torch._dynamo.source import LocalSource
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        source = LocalSource("size")
        expr = shape_env.create_symbol(3, source)
        size = shape_env.create_symintnode(expr, hint=3, source=source)
        with FakeTensorMode(shape_env=shape_env):
            x = torch.empty(size, 4, device=device)
            x.view(4, size)
            guards_before = list(shape_env.guards)
            viewed = libtorch_agnostic.ops.symint_view(x, [4, size])
            result = libtorch_agnostic.ops.symint_size(viewed, 1)
            self.assertIsInstance(result, torch.SymInt)
            self.assertEqual(result.node.expr, size.node.expr)
            sliced = libtorch_agnostic.ops.symint_slice(
                torch.empty(size + 2, 4, device=device), 0, 1, size + 1, 1
            )
            self.assertEqual(sliced.shape[0].node.expr, size.node.expr)
            self.assertEqual(shape_env.guards, guards_before)

    @skipIfTorchVersionLessThan(2, 16)
    def test_symint_dispatcher_backed_step(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        from torch._dynamo.source import LocalSource
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        source = LocalSource("step")
        expr = shape_env.create_symbol(2, source)
        step = shape_env.create_symintnode(expr, hint=2, source=source)
        self.assertIsInstance(step, torch.SymInt)
        x = torch.arange(36, device=device).reshape(9, 4)
        result = libtorch_agnostic.ops.symint_slice(x, 0, 1, 8, step)
        self.assertEqual(result, x[1:8:2])

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize("value", [7, -(2**63)])  # Inline and heap-backed integers.
    def test_symint_concrete_extraction(self, device, value):
        import libtorch_agn_2_16 as libtorch_agnostic

        ops = libtorch_agnostic.ops
        self.assertEqual(ops.symint_maybe_as_int(value), value)
        self.assertEqual(ops.symint_guard_int(value), value)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @skipIfTorchDynamo("Checks the ShapeEnv guard recorded by the eager shim")
    def test_symint_backed_extraction(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic
        import sympy

        from torch._dynamo.source import LocalSource
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        source = LocalSource("size")
        expr = shape_env.create_symbol(7, source)
        size = shape_env.create_symintnode(expr, hint=7, source=source)
        self.assertIsInstance(size, torch.SymInt)
        ops = libtorch_agnostic.ops
        guards_before = len(shape_env.guards)
        self.assertIsNone(ops.symint_maybe_as_int(size))
        self.assertEqual(len(shape_env.guards), guards_before)
        self.assertEqual(ops.symint_guard_int(size), 7)
        self.assertIn(
            sympy.Eq(expr, 7),
            [guard.expr for guard in shape_env.guards[guards_before:]],
        )

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 14)
    @parametrize("target", [14, 16])
    @parametrize("value", [0, -1, -(2**62), -(2**62) - 1, -(2**63), 2**63 - 1])
    def test_symint_integer_target(self, device, target, value):
        if target == 16:
            if _torchVersionLessThan(2, 16):
                self.skipTest("Target 2.16 requires PyTorch >= 2.16")
            import libtorch_agn_2_16 as libtorch_agnostic
        else:
            import libtorch_agn_2_14 as libtorch_agnostic

        ops = libtorch_agnostic.ops
        self.assertEqual(ops.integer_symint_dispatch(value), value)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 14)
    @parametrize("target", [14, 16])
    @parametrize("case", ["select", "view"])
    @parametrize(
        "valid",
        [
            subtest(
                False,
                decorators=[skipIfTorchDynamo("Checks the eager C++ error message")],
            ),
            True,
        ],
    )
    def test_symint_numeric_wrapper(self, device, target, case, valid):
        if target == 16:
            if _torchVersionLessThan(2, 16):
                self.skipTest("Target 2.16 requires PyTorch >= 2.16")
            import libtorch_agn_2_16 as libtorch_agnostic
        else:
            import libtorch_agn_2_14 as libtorch_agnostic

        ops = libtorch_agnostic.ops
        x = torch.arange(12, device=device).view(3, 4)
        if valid:
            if case == "select":
                self.assertEqual(ops.integer_symint_select(x, 1), x[1])
            else:
                self.assertEqual(ops.integer_symint_view(x, [4, 3]), x.view(4, 3))
        elif case == "select":
            with self.assertRaisesRegex(
                RuntimeError,
                r"select\(\): index -9223372036854775808 out of range",
            ):
                ops.integer_symint_select(x, -(2**63))
        else:
            # Both targets pass the same concrete IValue to view. The runtime
            # can reject it during array conversion or shape validation.
            with self.assertRaisesRegex(
                RuntimeError,
                r"(invalid shape dimension -9223372036854775808 at index 0|"
                r"heap-allocated concrete SymInt at index 0: -9223372036854775808)",
            ):
                ops.integer_symint_view(x, [-(2**63)])

    @onlyCPU
    def test_slow_sgd(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        param = torch.rand(5, device=device)
        grad = torch.rand_like(param)
        weight_decay = 0.01
        lr = 0.001
        maximize = False

        new_param = libtorch_agnostic.ops.sgd_out_of_place(
            param, grad, weight_decay, lr, maximize
        )
        torch._fused_sgd_(
            (param,),
            (grad,),
            (),
            weight_decay=weight_decay,
            momentum=0.0,
            lr=lr,
            dampening=0.0,
            nesterov=False,
            maximize=maximize,
            is_first_step=False,
        )
        self.assertEqual(new_param, param)

    @onlyCUDA
    def test_identity_does_not_hog_memory(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        def _run_identity(prior_mem):
            t = torch.rand(32, 32, device=device)
            self.assertGreater(torch.cuda.memory_allocated(device), prior_mem)
            identi_t = libtorch_agnostic.ops.identity(t)
            if identi_t is not t:
                raise AssertionError("Expected identity op to return the same tensor")

        init_mem = torch.cuda.memory_allocated(device)

        for _ in range(3):
            _run_identity(init_mem)
            curr_mem = torch.cuda.memory_allocated(device)
            self.assertEqual(curr_mem, init_mem)

    def test_exp_neg_is_leaf(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t1 = torch.rand(2, 3, device=device)
        t2 = torch.rand(3, 2, device=device)
        t3 = torch.rand(2, device=device)

        exp, neg, is_leaf = libtorch_agnostic.ops.exp_neg_is_leaf(t1, t2, t3)
        self.assertEqual(exp, torch.exp(t1))
        self.assertEqual(neg, torch.neg(t2))
        self.assertEqual(is_leaf, t3.is_leaf)

    def test_my_abs(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(32, 16, device=device) - 0.5
        res = libtorch_agnostic.ops.my_abs(t)
        self.assertEqual(res, torch.abs(t))

        def _make_cuda_tensors(prior_mem):
            cuda_t = libtorch_agnostic.ops.my_abs(t)
            self.assertGreater(torch.cuda.memory_allocated(device), prior_mem)
            self.assertEqual(cuda_t, torch.abs(t))

        if t.is_cuda:
            init_mem = torch.cuda.memory_allocated(device)
            for _ in range(3):
                _make_cuda_tensors(init_mem)
                curr_mem = torch.cuda.memory_allocated(device)
                self.assertEqual(curr_mem, init_mem)

    def test_neg_exp(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(32, 16, device=device) - 0.5
        res = libtorch_agnostic.ops.neg_exp(t)
        self.assertEqual(res, torch.neg(torch.exp(t)))

        def _make_cuda_tensors(prior_mem):
            cuda_res = libtorch_agnostic.ops.neg_exp(t)
            self.assertGreater(torch.cuda.memory_allocated(device), prior_mem)
            self.assertEqual(cuda_res, torch.neg(torch.exp(t)))

        if t.is_cuda:
            init_mem = torch.cuda.memory_allocated(device)
            for _ in range(3):
                _make_cuda_tensors(init_mem)
                curr_mem = torch.cuda.memory_allocated(device)
                self.assertEqual(curr_mem, init_mem)

    def test_divide_neg_exp(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.zeros(2, 3, device=device) - 0.5
        res = libtorch_agnostic.ops.divide_neg_exp(t)
        self.assertEqual(res, torch.neg(t) / torch.exp(t))

        def _make_cuda_tensors(prior_mem):
            cuda_res = libtorch_agnostic.ops.divide_neg_exp(t)
            self.assertGreater(torch.cuda.memory_allocated(device), prior_mem)
            self.assertEqual(cuda_res, torch.neg(t) / torch.exp(t))

        if t.is_cuda:
            init_mem = torch.cuda.memory_allocated(device)
            for _ in range(3):
                _make_cuda_tensors(init_mem)
                curr_mem = torch.cuda.memory_allocated(device)
                self.assertEqual(curr_mem, init_mem)

    def test_is_contiguous(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(2, 7, device=device)
        self.assertTrue(libtorch_agnostic.ops.is_contiguous(t))
        self.assertFalse(libtorch_agnostic.ops.is_contiguous(t.transpose(0, 1)))

    @skipIfTorchVersionLessThan(2, 14)
    def test_has_storage(self, device):
        import libtorch_agn_2_14 as libtorch_agnostic

        t = torch.rand(2, 7, device=device)
        self.assertTrue(libtorch_agnostic.ops.my_has_storage(t))
        # Sparse tensors do not own a contiguous storage.
        self.assertFalse(libtorch_agnostic.ops.my_has_storage(t.to_sparse()))

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "torch_op,other_high",
        [
            (torch.bitwise_and, 256),
            (torch.bitwise_or, 256),
            (torch.bitwise_left_shift, 8),
            (torch.bitwise_right_shift, 8),
        ],
        name_fn=lambda op, _: op.__name__,
    )
    def test_my_bitwise_ops(self, device, torch_op, other_high):
        """Test bitwise_*.Tensor stable ops (same-shape + broadcasting)."""
        import libtorch_agn_2_10 as libtorch_agnostic

        stable_op = getattr(libtorch_agnostic.ops, f"my_{torch_op.__name__}")

        a = torch.randint(0, 256, (3, 4), device=device, dtype=torch.int64)
        other = torch.randint(0, other_high, (3, 4), device=device, dtype=torch.int64)
        self.assertEqual(stable_op(a, other), torch_op(a, other))

        # Test broadcasting
        other_1d = torch.randint(0, other_high, (4,), device=device, dtype=torch.int64)
        self.assertEqual(stable_op(a, other_1d), torch_op(a, other_1d))

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_permute(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(2, 3, 4, device=device)
        result = libtorch_agnostic.ops.my_permute(t, [-1, -3, 1])
        self.assertEqual(result, t.permute(-1, -3, 1))
        self.assertEqual(result.data_ptr(), t.data_ptr())

        # Permute a non-contiguous view
        t_view = t[:, :, ::2]
        result = libtorch_agnostic.ops.my_permute(t_view, [1, -1, 0])
        self.assertEqual(result, t_view.permute(1, -1, 0))
        self.assertEqual(result.data_ptr(), t_view.data_ptr())

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_view_dtype(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(2, 4, device=device, dtype=torch.float32)

        # Same element size: shape unchanged
        result = libtorch_agnostic.ops.my_view_dtype(t, torch.int32)
        expected = t.view(torch.int32)
        self.assertEqual(result.dtype, expected.dtype)
        self.assertEqual(result.shape, expected.shape)
        self.assertEqual(result.data_ptr(), t.data_ptr())

        # Smaller element size: last dim expands (float32 -> int16)
        result = libtorch_agnostic.ops.my_view_dtype(t, torch.int16)
        expected = t.view(torch.int16)
        self.assertEqual(result.shape, (2, 8))
        self.assertEqual(result, expected)
        self.assertEqual(result.data_ptr(), t.data_ptr())

        # Larger element size: last dim shrinks (float32 -> int64)
        result = libtorch_agnostic.ops.my_view_dtype(t, torch.int64)
        expected = t.view(torch.int64)
        self.assertEqual(result.shape, (2, 2))
        self.assertEqual(result, expected)
        self.assertEqual(result.data_ptr(), t.data_ptr())

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_index_select(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, device=device)
        index = torch.tensor([0, 2], device=device)
        result = libtorch_agnostic.ops.my_index_select(t, -2, index)
        self.assertEqual(result, torch.index_select(t, -2, index))

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_floor_divide(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        a = torch.randint(-19, 20, (3, 4), device=device, dtype=torch.int64)
        b = torch.randint(1, 5, (3, 4), device=device, dtype=torch.int64)
        self.assertEqual(
            libtorch_agnostic.ops.my_floor_divide(a, b), torch.floor_divide(a, b)
        )
        self.assertEqual(
            libtorch_agnostic.ops.my_floor_divide(a, -b), torch.floor_divide(a, -b)
        )

        # Test broadcasting
        b_1d = torch.randint(1, 5, (4,), device=device, dtype=torch.int64)
        self.assertEqual(
            libtorch_agnostic.ops.my_floor_divide(a, b_1d),
            torch.floor_divide(a, b_1d),
        )
        self.assertEqual(
            libtorch_agnostic.ops.my_floor_divide(a, -b_1d),
            torch.floor_divide(a, -b_1d),
        )

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 10)
    def test_my_is_pinned_cpu_false(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(2, 3, device=device)
        self.assertFalse(libtorch_agnostic.ops.my_is_pinned(t))

    @onlyCUDA
    @skipIfTorchVersionLessThan(2, 10)
    def test_my_is_pinned_cuda_true(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        pinned = torch.randn(2, 3, device="cpu", pin_memory=True)
        self.assertTrue(libtorch_agnostic.ops.my_is_pinned(pinned))

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize("descending", [False, True])
    @parametrize("dim", [0, 1, -1, -3])
    def test_my_sort(self, device, dim, descending):
        import libtorch_agn_2_10 as libtorch_agnostic

        my_sort = libtorch_agnostic.ops.my_sort

        t = torch.randint(-2, 2, (3, 8, 5), device=device)
        values, _ = my_sort(t, dim=dim, descending=descending)
        self.assertEqual(values, torch.sort(t, dim=dim, descending=descending).values)

        values, _ = my_sort(t)
        self.assertEqual(values, torch.sort(t).values)

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize("descending", [False, True])
    @parametrize("dim", [0, 1, -1, -3])
    def test_my_sort_stable(self, device, dim, descending):
        import libtorch_agn_2_10 as libtorch_agnostic

        my_sort_stable = libtorch_agnostic.ops.my_sort_stable

        t = torch.randint(-2, 2, (3, 8, 5), device=device)
        values, indices = my_sort_stable(t, stable=True, dim=dim, descending=descending)
        expected = torch.sort(t, stable=True, dim=dim, descending=descending)
        self.assertEqual(values, expected.values)
        self.assertEqual(indices, expected.indices)

        t_view = t.transpose(0, 2)[:, ::2, :]
        values, indices = my_sort_stable(
            t_view, stable=True, dim=dim, descending=descending
        )
        expected = torch.sort(t_view, stable=True, dim=dim, descending=descending)
        self.assertEqual(values, expected.values)
        self.assertEqual(indices, expected.indices)

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo("Dynamo failed to run FX node with fake tensors")
    def test_my_masked_select(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 8, 5, device=device)
        mask = t > 0
        result = libtorch_agnostic.ops.my_masked_select(t, mask)
        self.assertEqual(result, torch.masked_select(t, mask))

        t_view = t.transpose(0, 2)[:, ::2, :]
        mask_view = mask.transpose(0, 2)[:, ::2, :]
        result = libtorch_agnostic.ops.my_masked_select(t_view, mask_view)
        self.assertEqual(result, torch.masked_select(t_view, mask_view))

        broadcast_mask = torch.tensor([True, False, True], device=device).view(3, 1, 1)
        result = libtorch_agnostic.ops.my_masked_select(t, broadcast_mask)
        self.assertEqual(result, torch.masked_select(t, broadcast_mask))

        with self.assertStableError(
            RuntimeError,
            regex_before="API call failed",
            regex_after="expected BoolTensor for mask",
        ):
            libtorch_agnostic.ops.my_masked_select(t, mask.to(torch.int64))

    @skipIfTorchVersionLessThan(2, 10)
    @dtypes(torch.float32, torch.float64)
    @parametrize(
        "torch_op,batch_shape",
        [(torch.mm, ()), (torch.bmm, (4,))],
        name_fn=lambda op, _: op.__name__,
    )
    def test_my_mm_out_ops(self, device, dtype, torch_op, batch_shape):
        import libtorch_agn_2_10 as libtorch_agnostic

        stable_op = getattr(libtorch_agnostic.ops, f"my_{torch_op.__name__}_out")

        a = torch.randn(*batch_shape, 3, 5, device=device, dtype=dtype)
        b = torch.randn(*batch_shape, 5, 2, device=device, dtype=dtype)
        out = torch.empty(*batch_shape, 3, 2, device=device, dtype=dtype)
        result = stable_op(out, a, b)
        self.assertEqual(out, torch_op(a, b))
        self.assertEqual(id(result), id(out))

    @onlyCUDA
    @skipIfTorchVersionLessThan(2, 10)
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "torch_op,batch_shape",
        [(torch.mm, ()), (torch.bmm, (4,))],
        name_fn=lambda op, _: op.__name__,
    )
    def test_my_mm_out_dtype_ops(self, device, dtype, torch_op, batch_shape):
        import libtorch_agn_2_10 as libtorch_agnostic

        stable_op = getattr(libtorch_agnostic.ops, f"my_{torch_op.__name__}_out_dtype")

        a = torch.randn(*batch_shape, 3, 5, device=device, dtype=dtype)
        b = torch.randn(*batch_shape, 5, 2, device=device, dtype=dtype)
        out = torch.empty(*batch_shape, 3, 2, device=device, dtype=torch.float32)
        result = stable_op(out, a, b, torch.float32)
        self.assertEqual(out, torch_op(a, b, out_dtype=torch.float32))
        self.assertEqual(id(result), id(out))

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_flip(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.arange(24, device=device).reshape(2, 3, 4)
        dims = [-1, 0]
        result = libtorch_agnostic.ops.my_flip(t, dims)
        self.assertEqual(result, torch.flip(t, dims))

    @skipIfWindows(msg="TemporaryFileName cannot unlink a memory-mapped file")
    @onlyCPU
    @skipIfTorchVersionLessThan(2, 10)
    def test_my_from_file(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        data = bytearray(range(256))
        with TemporaryFileName() as path:
            Path(path).write_bytes(data)
            result = libtorch_agnostic.ops.my_from_file(
                path, shared=False, size=len(data), dtype=torch.uint8
            )
            self.assertEqual(result, torch.frombuffer(data, dtype=torch.uint8))

    # These exercise the use case: a raw PyObject passed straight from Python
    # (GIL held, no dispatcher boxing) into from_pyobject / to_pyobject, via the
    # extension's importable PyMethodDef module (_interop).
    @onlyCPU
    @skipIfTorchVersionLessThan(2, 14)
    def test_pyobject_roundtrip(self, device):
        import libtorch_agn_2_14 as libtorch_agnostic

        x = torch.randn(3, 4, device=device)
        y = libtorch_agnostic._interop.pyobject_roundtrip(x)
        self.assertIsInstance(y, torch.Tensor)
        self.assertEqual(y, x)
        # from_pyobject / to_pyobject share the underlying TensorImpl.
        self.assertEqual(y.data_ptr(), x.data_ptr())
        x.add_(1)
        self.assertEqual(y, x)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 14)
    def test_pyobject_sum(self, device):
        import libtorch_agn_2_14 as libtorch_agnostic

        x = torch.randn(3, 4, device=device)
        s = libtorch_agnostic._interop.pyobject_sum(x)
        self.assertEqual(s, x.sum())

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 14)
    def test_pyobject_to_parameter_type(self, device):
        import libtorch_agn_2_14 as libtorch_agnostic

        x = torch.randn(2, 2, device=device)
        p = libtorch_agnostic._interop.pyobject_to_type(x, torch.nn.Parameter)
        self.assertIsInstance(p, torch.nn.Parameter)
        self.assertEqual(p.detach(), x)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 14)
    def test_pyobject_non_tensor_raises(self, device):
        import libtorch_agn_2_14 as libtorch_agnostic

        with self.assertRaisesRegex(RuntimeError, "expected torch.Tensor"):
            libtorch_agnostic._interop.pyobject_roundtrip("not a tensor")

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    def test_pyobject_is_tensor(self, device):
        import libtorch_agn_2_15 as libtorch_agnostic

        is_tensor = libtorch_agnostic._interop.is_tensor
        self.assertTrue(is_tensor(torch.randn(2, device=device)))
        self.assertTrue(is_tensor(torch.nn.Parameter(torch.randn(2))))
        self.assertFalse(is_tensor(1))
        self.assertFalse(is_tensor(None))
        self.assertFalse(is_tensor(torch.float32))

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    def test_pyobject_tensor_subclass(self, device):
        import libtorch_agn_2_14
        import libtorch_agn_2_15

        class TensorSubclass(torch.Tensor):
            pass

        x = torch.randn(2, 3, device=device).as_subclass(TensorSubclass)
        self.assertTrue(libtorch_agn_2_15._interop.is_tensor(x))
        y = libtorch_agn_2_14._interop.pyobject_roundtrip(x)
        self.assertEqual(y, x)
        self.assertEqual(y.data_ptr(), x.data_ptr())

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    @skipIfTorchDynamo("Dynamo intercepts the spoofed __class__")
    def test_pyobject_spoofed_tensor_class(self, device):
        import libtorch_agn_2_14
        import libtorch_agn_2_15

        class PretendTensor:
            @property
            def __class__(self):
                return torch.Tensor

        obj = PretendTensor()
        self.assertIsInstance(obj, torch.Tensor)
        self.assertFalse(libtorch_agn_2_15._interop.is_tensor(obj))
        with self.assertRaisesRegex(RuntimeError, "expected torch.Tensor"):
            libtorch_agn_2_14._interop.pyobject_roundtrip(obj)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    @parametrize(
        "dtype",
        [
            torch.float32,
            torch.float64,
            torch.bfloat16,
            torch.int64,
            torch.bool,
            torch.complex64,
            torch.float8_e4m3fn,
        ],
    )
    def test_pyobject_dtype_roundtrip(self, device, dtype):
        import libtorch_agn_2_15 as libtorch_agnostic

        out = libtorch_agnostic._interop.dtype_roundtrip(dtype)
        # torch.dtype objects are singletons.
        self.assertIs(out, dtype)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    # "cuda" (no index) must not come back as cuda:0; constructing the
    # device objects needs no GPU.
    @parametrize("roundtrip_device", ["cpu", "meta", "cuda", "cuda:1"])
    def test_pyobject_device_roundtrip(self, device, roundtrip_device):
        import libtorch_agn_2_15 as libtorch_agnostic

        dev = torch.device(roundtrip_device)
        out = libtorch_agnostic._interop.device_roundtrip(dev)
        self.assertIsInstance(out, torch.device)
        self.assertEqual(out, dev)
        self.assertEqual(out.index, dev.index)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    def test_pyobject_tensor_dtype_and_device(self, device):
        import libtorch_agn_2_15 as libtorch_agnostic

        x = torch.randn(2, 3, device=device, dtype=torch.float64)
        self.assertIs(libtorch_agnostic._interop.tensor_dtype(x), torch.float64)
        self.assertEqual(libtorch_agnostic._interop.tensor_device(x), x.device)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    def test_pyobject_non_dtype_raises(self, device):
        import libtorch_agn_2_15 as libtorch_agnostic

        with self.assertRaisesRegex(RuntimeError, "expected torch.dtype"):
            libtorch_agnostic._interop.dtype_roundtrip("not a dtype")

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    def test_pyobject_unsupported_dtype_raises(self, device):
        import libtorch_agn_2_15 as libtorch_agnostic

        with self.assertRaisesRegex(RuntimeError, "Not yet supported ScalarType"):
            libtorch_agnostic._interop.dtype_roundtrip(torch.qint8)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    def test_pyobject_non_device_raises(self, device):
        import libtorch_agn_2_15 as libtorch_agnostic

        with self.assertRaisesRegex(RuntimeError, "expected torch.device"):
            libtorch_agnostic._interop.device_roundtrip("not a device")

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 15)
    def test_pyobject_unsupported_device_raises(self, device):
        import libtorch_agn_2_15 as libtorch_agnostic

        with self.assertRaisesRegex(RuntimeError, "Not yet supported DeviceType"):
            libtorch_agnostic._interop.device_roundtrip(torch.device("xla"))

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize(
        "layout",
        [
            torch.strided,
            torch.sparse_coo,
            torch.sparse_csr,
            torch.sparse_csc,
            torch.sparse_bsr,
            torch.sparse_bsc,
            torch._mkldnn,
            torch.jagged,
        ],
        name_fn=lambda layout: str(layout).removeprefix("torch."),
    )
    def test_pyobject_layout_roundtrip(self, device, layout):
        import libtorch_agn_2_16 as libtorch_agnostic

        # torch.layout objects are singletons.
        self.assertIs(libtorch_agnostic._interop.layout_roundtrip(layout), layout)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize(
        "layout",
        [torch.strided, torch.sparse_coo],
        name_fn=lambda layout: str(layout).removeprefix("torch."),
    )
    def test_pyobject_tensor_layout(self, device, layout):
        import libtorch_agn_2_16 as libtorch_agnostic

        tensor = torch.randn(2, 3, device=device)
        if layout == torch.sparse_coo:
            tensor = tensor.to_sparse()
        self.assertIs(libtorch_agnostic._interop.tensor_layout(tensor), layout)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_non_layout_raises(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        with self.assertRaisesRegex(RuntimeError, "expected torch.layout"):
            libtorch_agnostic._interop.layout_roundtrip(torch.float32)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize(
        "memory_format",
        [
            torch.contiguous_format,
            torch.preserve_format,
            torch.channels_last,
            torch.channels_last_3d,
        ],
        name_fn=lambda memory_format: str(memory_format).removeprefix("torch."),
    )
    def test_pyobject_memory_format_roundtrip(self, device, memory_format):
        import libtorch_agn_2_16 as libtorch_agnostic

        out = libtorch_agnostic._interop.memory_format_roundtrip(memory_format)
        # torch.memory_format objects are singletons.
        self.assertIs(out, memory_format)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_non_memory_format_raises(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        with self.assertRaisesRegex(RuntimeError, "expected torch.memory_format"):
            libtorch_agnostic._interop.memory_format_roundtrip(torch.strided)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_bool_roundtrip(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.bool_roundtrip
        self.assertIs(roundtrip(True), True)
        self.assertIs(roundtrip(False), False)
        # No truthiness: only the bool singletons are accepted.
        for value in (1, 0, None, "True"):
            with self.assertRaisesRegex(RuntimeError, "expected bool"):
                roundtrip(value)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize("value", [0, -1, 2**63 - 1, -(2**63)])
    def test_pyobject_int64_roundtrip(self, device, value):
        import libtorch_agn_2_16 as libtorch_agnostic

        out = libtorch_agnostic._interop.int64_roundtrip(value)
        self.assertIs(type(out), int)
        self.assertEqual(out, value)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_int64_rejects(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.int64_roundtrip
        # bool is an int subclass but is rejected; floats are not truncated.
        for value in (True, 1.0):
            with self.assertRaisesRegex(RuntimeError, "expected int"):
                roundtrip(value)
        for value in (2**63, -(2**63) - 1):
            with self.assertRaisesRegex(RuntimeError, "Overflow"):
                roundtrip(value)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize("value", [1.5, -0.0, math.inf, -math.inf, math.nan, 3, 1e300])
    def test_pyobject_double_roundtrip(self, device, value):
        import libtorch_agn_2_16 as libtorch_agnostic

        out = libtorch_agnostic._interop.double_roundtrip(value)
        self.assertIs(type(out), float)
        self.assertEqual(out, float(value))
        self.assertEqual(math.copysign(1.0, out), math.copysign(1.0, value))

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_double_error_message(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        self.assertIn(
            "int too large to convert to float",
            libtorch_agnostic._interop.double_error_message(10**400),
        )

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_double_rejects(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.double_roundtrip
        with self.assertRaisesRegex(RuntimeError, "expected float"):
            roundtrip("1.0")
        # CPython raises here; its exception is left set and propagates as is.
        with self.assertRaisesRegex(OverflowError, "int too large to convert to float"):
            roundtrip(10**400)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_string_roundtrip(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.string_roundtrip
        for value in ("", "h\u00e9llo \u4e16\u754c", "a\x00b"):
            self.assertEqual(roundtrip(value), value)
        # bytes are read as is and come back as a UTF-8 decoded str.
        self.assertEqual(roundtrip(b"a\x00\xc3\xa9"), "a\x00\u00e9")

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_string_rejects(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.string_roundtrip
        for value in (1, bytearray(b"a"), None):
            with self.assertRaisesRegex(RuntimeError, "expected str or bytes"):
                roundtrip(value)
        # A lone surrogate cannot be encoded as UTF-8 ...
        with self.assertRaisesRegex(UnicodeEncodeError, "surrogates not allowed"):
            roundtrip("\ud800")
        # ... and invalid UTF-8 bytes cannot be decoded back into a str.
        with self.assertRaisesRegex(UnicodeDecodeError, "invalid start byte"):
            roundtrip(b"\xff")

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @parametrize(
        "kind,value",
        [
            ("double", 1.5),
            ("device", torch.device("cuda:1")),
            # Falsy values are engaged, not None.
            ("bool", False),
            ("int64", 0),
            ("string", ""),
        ],
    )
    def test_pyobject_optional_roundtrip(self, device, kind, value):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = getattr(libtorch_agnostic._interop, f"optional_{kind}_roundtrip")
        self.assertIsNone(roundtrip(None))
        out = roundtrip(value)
        self.assertIs(type(out), type(value))
        self.assertEqual(out, value)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_optional_tensor(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.optional_tensor_roundtrip
        self.assertIsNone(roundtrip(None))
        self.assertIsNone(libtorch_agnostic._interop.optional_undefined_tensor())
        x = torch.randn(2, device=device)
        self.assertEqual(roundtrip(x).data_ptr(), x.data_ptr())
        # An engaged value goes through the leaf conversion and its checks.
        with self.assertRaisesRegex(RuntimeError, "expected torch.Tensor"):
            roundtrip(1)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_list_roundtrip(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        interop = libtorch_agnostic._interop
        # Lists and tuples are read; a list is always returned.
        for values in ([], [1.5, 2], (1.5, -0.0)):
            out = interop.double_list_roundtrip(values)
            self.assertIs(type(out), list)
            self.assertEqual(out, [float(v) for v in values])
            for actual, expected in zip(out, values):
                self.assertIs(type(actual), float)
                if expected == 0:
                    self.assertEqual(
                        math.copysign(1.0, actual), math.copysign(1.0, expected)
                    )
        out = interop.int64_arrayref_roundtrip((3, -1))
        self.assertIs(type(out), list)
        self.assertEqual(out, [3, -1])
        for value in out:
            self.assertIs(type(value), int)
        bools = [True, False, True]
        out = interop.bool_list_roundtrip(bools)
        self.assertIs(type(out), list)
        self.assertEqual(len(out), len(bools))
        for actual, expected in zip(out, bools):
            self.assertIs(actual, expected)
        nested = [["a"], [], ("b", "c")]
        out = interop.string_list_list_roundtrip(nested)
        self.assertIs(type(out), list)
        self.assertEqual(out, [["a"], [], ["b", "c"]])
        for inner in out:
            self.assertIs(type(inner), list)
            for value in inner:
                self.assertIs(type(value), str)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_list_rejects(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.double_list_roundtrip
        # No other iterables, and no broadcasting of a single value.
        for value in ("ab", iter([1.0]), 1.0, None):
            with self.assertRaisesRegex(RuntimeError, "expected list or tuple"):
                roundtrip(value)
        # Each element is converted with the leaf contract.
        with self.assertRaisesRegex(RuntimeError, "expected float"):
            roundtrip([1.0, "2"])
        # Writing fails in the second inner list, after the first was built.
        with self.assertRaisesRegex(UnicodeDecodeError, "invalid start byte"):
            libtorch_agnostic._interop.string_list_list_roundtrip([["ok"], [b"\xff"]])

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_optional_tensor_list(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.optional_tensor_list_roundtrip
        self.assertIsNone(roundtrip(None))
        x = torch.randn(2, device=device)
        out = roundtrip([x, None])
        self.assertIs(type(out), list)
        self.assertEqual(len(out), 2)
        self.assertIs(out[0], x)
        self.assertIsNone(out[1])

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @skipIfTorchDynamo(
        "Eager-only Tensor lifetime coverage; already exercised outside Dynamo"
    )
    def test_pyobject_list_failure_releases_elements(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        roundtrip = libtorch_agnostic._interop.optional_tensor_list_roundtrip
        x = torch.randn(2, device=device)
        x_ref = weakref.ref(x)
        values = [x, "not a tensor"]
        with self.assertRaisesRegex(RuntimeError, "expected torch.Tensor"):
            roundtrip(values)
        # The Tensor converted before the failure, and the reference to it
        # taken from the list, must have been released.
        del x, values
        gc.collect()
        self.assertIsNone(x_ref())

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_list_mutated_during_conversion(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        values = []

        class ClearingInt(int):
            def __float__(self):
                values.clear()
                return 1.0

        values.extend([ClearingInt(1), 2.0])
        # Clearing the list during conversion makes the next index out of range.
        with self.assertRaisesRegex(RuntimeError, "out of range"):
            libtorch_agnostic._interop.double_list_roundtrip(values)

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    def test_pyobject_generator_shares_state(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        class GeneratorSubclass(torch.Generator):
            pass

        interop = libtorch_agnostic._interop
        for g in (torch.Generator(), GeneratorSubclass()):
            self.assertIs(interop.generator_roundtrip(g), g)
            self.assertIs(interop.optional_generator_roundtrip(g), g)
        self.assertIsNone(interop.optional_generator_roundtrip(None))

    @onlyCPU
    @skipIfTorchVersionLessThan(2, 16)
    @skipIfTorchDynamo("Dynamo intercepts the spoofed __class__")
    def test_pyobject_generator_rejects(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        class PretendGenerator:
            @property
            def __class__(self):
                return torch.Generator

        obj = PretendGenerator()
        self.assertIsInstance(obj, torch.Generator)
        for value in (obj, None, 0):
            with self.assertRaisesRegex(RuntimeError, "expected torch.Generator"):
                libtorch_agnostic._interop.generator_roundtrip(value)

    @skipIfTorchVersionLessThan(2, 16)
    @skipIfTorchDynamo("Dynamo failed to run FX node with fake tensors")
    def test_my_add(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        a = torch.randn(3, 4, device=device)
        b = torch.randn(3, 4, device=device)

        result = libtorch_agnostic.ops.my_add(a, b, alpha=2)
        expected = torch.add(a, b, alpha=2)
        self.assertEqual(result, expected)

        i = torch.ones(3, 4, dtype=torch.int64, device=device)
        with self.assertRaisesRegex(
            RuntimeError, "argument alpha must not be a floating point number"
        ):
            libtorch_agnostic.ops.my_add(i, i)

    # TODO: Debug this for Python FakeTensor:
    # torch._dynamo.exc.TorchRuntimeError: Dynamo failed to run FX node with fake tensors:
    # call_function libtorch_agnostic.my_ones_like.default(*(FakeTensor(..., size=(3, 1)), 'cpu'),
    # **{}): got AssertionError("tensor's device must be `meta`, got cpu instead")
    @xfailIf(TEST_WITH_TORCHDYNAMO)
    def test_my_ones_like(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(3, 1, device=device) - 0.5
        cpu_t = libtorch_agnostic.ops.my_ones_like(t, "cpu")
        self.assertEqual(cpu_t, torch.ones_like(t, device="cpu"))

        def _make_cuda_tensors(prior_mem):
            cuda_t = libtorch_agnostic.ops.my_ones_like(t, device)
            self.assertGreater(torch.cuda.memory_allocated(device), prior_mem)
            self.assertEqual(cuda_t, torch.ones_like(t, device=device))

        if t.is_cuda:
            init_mem = torch.cuda.memory_allocated(device)
            for _ in range(3):
                _make_cuda_tensors(init_mem)
                curr_mem = torch.cuda.memory_allocated(device)
                self.assertEqual(curr_mem, init_mem)

    @xfailIf(TEST_WITH_TORCHDYNAMO)
    @skipIfTorchVersionLessThan(2, 11)  # Requires 2.11 for Float8_e8m0fnu support
    def test_my_ones_like_with_Float8_e8m0fnu(self, device):
        import libtorch_agn_2_11 as libtorch_agnostic

        t = torch.zeros(3, 1, device=device, dtype=torch.float8_e8m0fnu)
        cpu_t = libtorch_agnostic.ops.my_ones_like(t, "cpu")
        self.assertEqual(cpu_t, torch.ones_like(t, device="cpu"))

        def _make_cuda_tensors(prior_mem):
            cuda_t = libtorch_agnostic.ops.my_ones_like(t, device)
            self.assertGreater(torch.cuda.memory_allocated(device), prior_mem)
            self.assertEqual(cuda_t, torch.ones_like(t, device=device))

        if t.is_cuda:
            init_mem = torch.cuda.memory_allocated(device)
            for _ in range(3):
                _make_cuda_tensors(init_mem)
                curr_mem = torch.cuda.memory_allocated(device)
                self.assertEqual(curr_mem, init_mem)

    def test_my_transpose(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(2, 7, device=device)
        out = libtorch_agnostic.ops.my_transpose(t, 0, 1)
        self.assertEqual(out, torch.transpose(t, 0, 1))

        if TEST_WITH_TORCHDYNAMO:
            with self.assertRaisesRegex(
                RuntimeError,
                r"(?s)RuntimeError when making fake tensor call.*API call failed",
            ):
                libtorch_agnostic.ops.my_transpose(t, 1, 2)
        else:
            with self.assertStableError(
                RuntimeError,
                regex_before="API call failed",
                regex_after=r"Dimension out of range \(expected to be in range of \[-2, 1\], but got 2\)",
            ):
                libtorch_agnostic.ops.my_transpose(t, 1, 2)

    def test_my_empty_like(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            # set use_deterministic_algorithms to fill uninitialized memory
            torch.use_deterministic_algorithms(True)

            t = torch.rand(2, 7, device=device)
            out = libtorch_agnostic.ops.my_empty_like(t)
            self.assertTrue(id(out != id(t)))
            self.assertEqual(out, torch.empty_like(t))
        finally:
            torch.use_deterministic_algorithms(deterministic)

    @onlyCPU
    def test_my_zero_(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(2, 7, device=device)
        out = libtorch_agnostic.ops.my_zero_(t)
        self.assertEqual(id(out), id(t))
        self.assertEqual(out, torch.zeros_like(t))

    def test_my_amax(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(2, 7, device=device)
        out = libtorch_agnostic.ops.my_amax(t)
        self.assertEqual(out, torch.amax(t, 0))

    def test_my_amax_vec(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(2, 7, 5, device=device)
        out = libtorch_agnostic.ops.my_amax_vec(t)
        self.assertEqual(out, torch.amax(t, (0, 1)))

    def test_my_is_cpu(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(2, 7, device=device)
        out = libtorch_agnostic.ops.my_is_cpu(t)
        self.assertEqual(out, t.is_cpu)

    def test_fill_infinity(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(3, 4, device=device)
        out = libtorch_agnostic.ops.fill_infinity(t)

        self.assertEqual(id(out), id(t))
        expected = torch.full_like(t, math.inf)
        self.assertEqual(out, expected)

    @onlyCPU
    def test_default_constructor(self):
        import libtorch_agn_2_9 as libtorch_agnostic

        defined_tensor_is_defined = libtorch_agnostic.ops.test_default_constructor(True)
        self.assertTrue(defined_tensor_is_defined)

        undefined_tensor_is_defined = libtorch_agnostic.ops.test_default_constructor(
            False
        )
        self.assertFalse(undefined_tensor_is_defined)

    def test_my_pad(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.rand(2, 3, device=device)
        out = libtorch_agnostic.ops.my_pad(t)
        expected = torch.nn.functional.pad(t, [1, 2, 2, 1], "constant", 0.0)
        self.assertEqual(out, expected)

    def test_my_narrow(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.randn(2, 5, device=device)

        dim0 = 0
        start0 = 0
        length0 = 1
        out0 = libtorch_agnostic.ops.my_narrow(t, dim0, start0, length0)
        expected0 = torch.narrow(t, dim0, start0, length0)
        self.assertEqual(out0, expected0)

    def test_my_narrow_conj_neg_view(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        # narrow is backed by a c_shim_aten shim; it should return a view of a
        # conj/neg view, not of a materialized copy.
        conj_t = torch.randn(2, 5, dtype=torch.cfloat, device=device).conj()
        neg_t = torch.randn(2, 5, device=device)._neg_view()
        for t, fill_value in ((conj_t, 1 + 2j), (neg_t, 3.0)):
            out = libtorch_agnostic.ops.my_narrow(t, 0, 0, 1)
            self.assertEqual(out, torch.narrow(t, 0, 0, 1))
            # only fixed in 2.16+
            if _torchVersionLessThan(2, 16):
                self.assertFalse(out.is_conj() or out.is_neg())
                self.assertNotEqual(out.data_ptr(), t.data_ptr())
                continue
            self.assertEqual(out.is_conj(), t.is_conj())
            self.assertEqual(out.is_neg(), t.is_neg())
            out.fill_(fill_value)
            self.assertEqual(t[0], torch.full_like(t[0], fill_value))

    @onlyCPU
    @parametrize(
        "target",
        [
            subtest("2_9"),
            subtest("2_16", decorators=[skipIfTorchVersionLessThan(2, 16)]),
        ],
    )
    def test_my_narrow_symint(self, device, target):
        op = getattr(torch.ops, f"libtorch_agn_{target}").my_narrow_symint

        t1 = torch.randn(4, 5, device=device)
        out = op(t1, 0, 1, 2)
        expected = torch.narrow(t1, 0, 1, 2)
        self.assertEqual(out, expected)

        torch.library.opcheck(op, (t1, 0, 1, 2))

        # Below is a real example to confirm recompilation doesn't happen
        # Wrap in a function so shape computation happens inside the compiled
        # region — t.shape[0] becomes a symbolic SymInt during tracing
        def fn(t):
            return op(t, 0, 2, t.shape[0] - 2)

        cnt = CompileCounter()
        compiled_fn = torch.compile(fn, dynamic=True, backend=cnt)

        out2 = compiled_fn(t1)
        self.assertEqual(out2, torch.narrow(t1, 0, 2, t1.shape[0] - 2))
        frame_count = cnt.frame_count

        # Second call with different shape should not recompile
        t2 = torch.randn(6, 3, device=device)
        out3 = compiled_fn(t2)
        self.assertEqual(out3, torch.narrow(t2, 0, 2, t2.shape[0] - 2))
        self.assertEqual(cnt.frame_count, frame_count)

    @onlyCUDA
    @deviceCountAtLeast(2)
    def test_device_guard(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        device_index = 1
        out = libtorch_agnostic.ops.test_device_guard(device_index)
        self.assertEqual(out, device_index)

    @onlyCUDA
    @deviceCountAtLeast(2)
    def test_device_guard_set_index(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        # This test creates a DeviceGuard with index 1, then sets it to index 0
        # and returns the current device (should be 0)
        out = libtorch_agnostic.ops.test_device_guard_set_index()
        self.assertEqual(out, 0)

    @skipIfTorchVersionLessThan(2, 17)
    @onlyCUDAAndPRIVATEUSE1
    def test_get_stream_from_pool(self, device):
        import libtorch_agn_2_17 as libtorch_agnostic

        target = torch.device(device)
        self.assertEqual(libtorch_agnostic.ops.new_stream(target, 1).device, target)
        first = libtorch_agnostic.ops.stream_from_global_pool(target, True)
        second = libtorch_agnostic.ops.stream_from_global_pool(target, True)
        self.assertEqual(first.device, target)
        self.assertEqual(second.device, target)
        self.assertNotEqual(first.stream_id, second.stream_id)

    @skipIfTorchVersionLessThan(2, 17)
    def test_stream_roundtrip(self, device):
        import libtorch_agn_2_17 as libtorch_agnostic

        original = torch.Stream(device=device)
        returned, stream_device = libtorch_agnostic.ops.stream_and_device(original)
        self.assertIsInstance(returned, torch.Stream)
        self.assertEqual(returned, original)
        self.assertEqual(stream_device, original.device)

    @skipIfTorchVersionLessThan(2, 17)
    def test_stream_device_type(self, device):
        import libtorch_agn_2_17 as libtorch_agnostic

        stream = torch.Stream(device=device)
        self.assertEqual(
            libtorch_agnostic.ops.stream_device_type(stream),
            torch.device(self.device_type),
        )

    @skipIfTorchVersionLessThan(2, 17)
    def test_stream_device_index(self, device):
        import libtorch_agn_2_17 as libtorch_agnostic

        stream = torch.Stream(device=device)
        self.assertEqual(
            libtorch_agnostic.ops.stream_device_index(stream), stream.device_index
        )

    @skipIfTorchVersionLessThan(2, 17)
    @onlyCUDAAndPRIVATEUSE1
    def test_stream_comparisons(self, device):
        import libtorch_agn_2_17 as libtorch_agnostic

        first = torch.Stream(device=device)
        second = torch.Stream(device=device)
        self.assertNotEqual(first.stream_id, second.stream_id)
        self.assertEqual(
            libtorch_agnostic.ops.compare_streams(first, first), (True, False)
        )
        self.assertEqual(
            libtorch_agnostic.ops.compare_streams(first, second), (False, True)
        )

    @skipIfTorchVersionLessThan(2, 17)
    @onlyCUDA
    @deviceCountAtLeast(2)
    def test_stream_comparisons_across_devices(self, devices):
        import libtorch_agn_2_17 as libtorch_agnostic

        first = torch.cuda.default_stream(devices[0])
        second = torch.cuda.default_stream(devices[1])
        self.assertEqual(first.stream_id, second.stream_id)
        self.assertEqual(
            libtorch_agnostic.ops.compare_streams(first, second), (False, True)
        )

    @onlyCUDA
    def test_stream(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        stream = torch.cuda.Stream()
        device = torch.cuda.current_device()

        with stream:
            expected_stream_id = torch.cuda.current_stream(0).stream_id
            stream_id = libtorch_agnostic.ops.test_stream(device)

        self.assertEqual(stream_id, expected_stream_id)

    @skipIfTorchVersionLessThan(2, 13)
    @onlyCUDA
    def test_stream_native_handle(self, device):
        import libtorch_agn_2_13 as libtorch_agnostic

        device_idx = torch.cuda.current_device()
        streams = [torch.cuda.Stream(device=device_idx) for _ in range(3)]

        native_handles = []
        for stream in streams:
            with torch.cuda.stream(stream):
                expected = torch.accelerator.current_stream(device_idx).native_handle
                nh = libtorch_agnostic.ops.test_stream_native_handle(device_idx)

            self.assertEqual(nh, expected)
            self.assertNotIn(nh, native_handles)
            native_handles.append(nh)

    @skipIfTorchVersionLessThan(2, 13)
    @onlyCUDA
    def test_kernel_launch_on_custom_stream(self, device):
        import libtorch_agn_2_13 as libtorch_agnostic

        device_idx = torch.cuda.current_device()
        fill_value = 42

        input_tensor = torch.zeros(1024, dtype=torch.int32, device=f"cuda:{device_idx}")
        custom_stream = torch.cuda.Stream(device=device_idx)

        with torch.cuda.stream(custom_stream):
            output = libtorch_agnostic.ops.test_kernel_launch_on_stream(
                input_tensor, fill_value
            )

        custom_stream.synchronize()
        self.assertEqual(output, torch.full_like(input_tensor, fill_value))

    @skipIfTorchVersionLessThan(2, 13)
    def test_my_rand_with_generator(self, device):
        import libtorch_agn_2_13 as libtorch_agnostic

        g1 = torch.Generator(device=device)
        g1.manual_seed(42)
        g2 = torch.Generator(device=device)
        g2.manual_seed(42)

        out = libtorch_agnostic.ops.my_rand_with_generator([2, 3], g1)
        expected = torch.rand(2, 3, generator=g2, device=device)

        # Generator threaded through correctly => exact match with same seed.
        self.assertEqual(out, expected)
        # Output device is derived from the generator via Generator::device().
        self.assertEqual(out.device.type, torch.device(device).type)

        # Generator state advances across calls, and re-seeding reproduces.
        out2 = libtorch_agnostic.ops.my_rand_with_generator([2, 3], g1)
        self.assertFalse(torch.equal(out, out2))
        g1.manual_seed(42)
        out3 = libtorch_agnostic.ops.my_rand_with_generator([2, 3], g1)
        self.assertEqual(out, out3)

    @onlyCUDA
    @deviceCountAtLeast(2)
    def test_get_current_device_index(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        prev_device = torch.cuda.current_device()

        try:
            expected_device = 1
            torch.cuda.set_device(expected_device)

            current_device = libtorch_agnostic.ops.test_get_current_device_index()
            self.assertEqual(current_device, expected_device)
        finally:
            torch.cuda.set_device(prev_device)

    def test_my_new_empty_dtype_variant(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            # set use_deterministic_algorithms to fill uninitialized memory
            torch.use_deterministic_algorithms(True)
            t = torch.randn(3, 4, device=device)
            out = libtorch_agnostic.ops.my_new_empty_dtype_variant(t)
            ref_out = t.new_empty((2, 5), dtype=torch.bfloat16)

            self.assertEqual(out, ref_out, exact_device=True)
        finally:
            torch.use_deterministic_algorithms(deterministic)

    def test_my_new_zeros_dtype_variant(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.randn(3, 4, device=device)
        out = libtorch_agnostic.ops.my_new_zeros_dtype_variant(t)
        ref_out = t.new_zeros((2, 5), dtype=torch.float)
        self.assertEqual(out, ref_out, exact_device=True)

    def test_my_copy_(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        dst = torch.empty(2, 5, device=device)
        src = torch.randn(2, 5, device=device)

        result = libtorch_agnostic.ops.my_copy_(dst, src, False)
        expected = src
        self.assertEqual(result, expected)
        self.assertEqual(result.data_ptr(), dst.data_ptr())

    def test_my_clone(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.randn(2, 5, device=device)

        result = libtorch_agnostic.ops.my_clone(t)
        expected = t.clone()
        self.assertEqual(result, expected)
        self.assertNotEqual(result.data_ptr(), t.data_ptr())
        self.assertEqual(result.stride(), expected.stride())

    @skipIfTorchVersionLessThan(2, 10)
    def test_my__foreach_mul_(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        N = 5
        tensors = [torch.rand(32, 16, device=device) for _ in range(N)]
        tensors_c = [t.clone() for t in tensors]
        others = [torch.rand(32, 16, device=device) for _ in range(N)]

        libtorch_agnostic.ops.my__foreach_mul_(tensors, others)
        expected_values = torch._foreach_mul(tensors_c, others)

        for tensor_t, expected_t in zip(tensors, expected_values):
            self.assertEqual(tensor_t, expected_t)

    @skipIfWindows(msg="ValueError: vector too long")
    @skipIfTorchVersionLessThan(2, 10)
    def test_my__foreach_mul(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        N = 5
        tensors = [torch.rand(32, 16, device=device) for _ in range(N)]
        others = [torch.rand(32, 16, device=device) for _ in range(N)]

        result = libtorch_agnostic.ops.my__foreach_mul(tensors, others)
        expected = torch._foreach_mul(tensors, others)

        for result_t, expected_t in zip(result, expected):
            self.assertEqual(result_t, expected_t)

        def _make_cuda_tensors(prior_mem):
            cuda_res = libtorch_agnostic.ops.my__foreach_mul(tensors, others)
            self.assertGreater(torch.cuda.memory_allocated(device), prior_mem)

            expected = torch._foreach_mul(tensors, others)
            for result_t, expected_t in zip(cuda_res, expected):
                self.assertEqual(result_t, expected_t)

        if tensors[0].is_cuda:
            init_mem = torch.cuda.memory_allocated(device)
            for _ in range(3):
                _make_cuda_tensors(init_mem)
                curr_mem = torch.cuda.memory_allocated(device)
                self.assertEqual(curr_mem, init_mem)

    @skipIfWindows(msg="ValueError: vector too long")
    @skipIfTorchVersionLessThan(2, 10)
    def test_make_tensor_clones_and_call_foreach(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t1 = torch.rand(2, 5, device=device)
        t2 = torch.rand(3, 4, device=device)
        result = libtorch_agnostic.ops.make_tensor_clones_and_call_foreach(t1, t2)
        self.assertEqual(result[0], t1 * t1)
        self.assertEqual(result[1], t2 * t2)

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCPU
    def test_device(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        cuda_device = libtorch_agnostic.ops.test_device_constructor(
            is_cuda=True, index=1, use_str=False
        )
        self.assertEqual(cuda_device, torch.device("cuda:1"))
        cuda_device = libtorch_agnostic.ops.test_device_constructor(
            is_cuda=True, index=1, use_str=True
        )
        self.assertEqual(cuda_device, torch.device("cuda:1"))

        self.assertEqual(libtorch_agnostic.ops.test_device_index(cuda_device), 1)
        self.assertTrue(
            libtorch_agnostic.ops.test_device_equality(
                cuda_device, torch.device("cuda:1")
            )
        )
        self.assertFalse(
            libtorch_agnostic.ops.test_device_equality(
                cuda_device, torch.device("cuda:0")
            )
        )
        self.assertFalse(libtorch_agnostic.ops.test_device_is_cpu(cuda_device))
        self.assertTrue(libtorch_agnostic.ops.test_device_is_cuda(cuda_device))

        cuda_0_device = libtorch_agnostic.ops.test_device_set_index(cuda_device, 0)
        self.assertEqual(cuda_0_device, torch.device("cuda:0"))

        cpu_device = libtorch_agnostic.ops.test_device_constructor(False, 0, False)
        self.assertEqual(cpu_device, torch.device("cpu"))
        self.assertTrue(
            libtorch_agnostic.ops.test_device_equality(cpu_device, torch.device("cpu"))
        )
        self.assertTrue(libtorch_agnostic.ops.test_device_is_cpu(cpu_device))
        self.assertFalse(libtorch_agnostic.ops.test_device_is_cuda(cpu_device))
        self.assertFalse(
            libtorch_agnostic.ops.test_device_equality(cpu_device, cuda_device)
        )

        with self.assertRaisesRegex(
            RuntimeError, "Device index 129 is out of range for int8_t"
        ):
            libtorch_agnostic.ops.test_device_constructor(
                is_cuda=True, index=129, use_str=False
            )

        with self.assertRaisesRegex(
            RuntimeError, "Device index 129 is out of range for int8_t"
        ):
            libtorch_agnostic.ops.test_device_set_index(cuda_device, 129)

        if not _torchVersionLessThan(2, 16):
            import libtorch_agn_2_16

            self.assertEqual(
                libtorch_agn_2_16.ops.test_device_set_index(torch.device("mtia"), 1),
                torch.device("mtia:1"),
            )

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    @deviceCountAtLeast(2)
    def test_tensor_device(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(2, 3)
        self.assertEqual(libtorch_agnostic.ops.test_tensor_device(t), t.device)

        t_cuda = torch.randn(2, 3, device="cuda")
        self.assertEqual(
            libtorch_agnostic.ops.test_tensor_device(t_cuda), t_cuda.device
        )

        t_cuda_1 = torch.randn(2, 3, device="cuda:1")
        self.assertEqual(
            libtorch_agnostic.ops.test_tensor_device(t_cuda_1), t_cuda_1.device
        )

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCPU
    def test_parallel_for(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        num_threads = torch.get_num_threads()
        size = 100
        grain_size = 10
        expected_num_threads_used = min(
            (size + grain_size - 1) // grain_size, num_threads
        )

        result = libtorch_agnostic.ops.test_parallel_for(size, grain_size)
        result_thread_ids = torch.unique(torch.bitwise_right_shift(result, 32))
        result_values = torch.bitwise_and(result, 0xFFFFFFFF)
        expected = torch.arange(size, dtype=torch.int64)

        self.assertEqual(result_values, expected)
        self.assertEqual(result_thread_ids, torch.arange(expected_num_threads_used))

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCPU
    def test_get_num_threads(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        num_threads = libtorch_agnostic.ops.test_get_num_threads()
        expected_num_threads = torch.get_num_threads()
        self.assertEqual(num_threads, expected_num_threads)

    @skipIfTorchVersionLessThan(2, 15)  # Requires 2.15 for C++ warnings to reach Python
    @skipIfTorchDynamo("Dynamo also runs the op while tracing")
    @onlyCPU
    def test_stable_torch_warn(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        values = (3, 3, -7)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for value in values:
                libtorch_agnostic.ops.test_stable_torch_warn(value)

        self.assertEqual(len(w), len(values))
        for value, warning in zip(values, w):
            self.assertIs(warning.category, UserWarning)
            expected = f"test_stable_torch_warn value={value} scale=0.5 1"
            self.assertIn(expected, str(warning.message))

    def _run_stable_torch_warn_once(self):
        """Runs in a subprocess so neither STABLE_TORCH_WARN_ONCE call site has warned yet."""
        import os
        import subprocess
        import sys

        test_script = """
import warnings

import torch
import libtorch_agn_2_16 as libtorch_agnostic

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    for warn_always in (False, True, False):
        torch.set_warn_always(warn_always)
        for value in (7, 8, -1):
            libtorch_agnostic.ops.test_stable_torch_warn_once(value)

for warning in w:
    print(warning.category.__name__, warning.message)
"""
        env = os.environ.copy()
        # Pass the current sys.path to subprocess so it can find the locally installed extension
        env["PYTHONPATH"] = os.pathsep.join(sys.path)

        result = subprocess.run(
            [sys.executable, "-c", test_script],
            capture_output=True,
            text=True,
            env=env,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    def test_stable_torch_warn_once(self, device):
        emitted = self._run_stable_torch_warn_once()

        expected = ("value=7", "negative value", "value=7", "value=8", "negative value")
        self.assertEqual(len(emitted), len(expected))
        for message, line in zip(expected, emitted):
            self.assertIn(f"UserWarning test_stable_torch_warn_once {message}", line)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @parametrize("warn_always", [False, True])
    def test_is_warn_always_enabled(self, device, warn_always):
        import libtorch_agn_2_16 as libtorch_agnostic

        with set_warn_always_context(warn_always):
            enabled = libtorch_agnostic.ops.my_is_warn_always_enabled()
        self.assertEqual(enabled, warn_always)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    def test_stable_cpu_capabilities(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        getters = {
            int: libtorch_agnostic.ops.my_cpu_capability_int,
            bool: libtorch_agnostic.ops.my_cpu_capability_bool,
            str: libtorch_agnostic.ops.my_cpu_capability_string,
        }
        capabilities = torch.cpu.get_capabilities()
        for key, value in capabilities.items():
            with self.subTest(key=key):
                op = getters[type(value)]
                self.assertEqual(op(key), value)

        missing_key = "nonexistent_test_cpu_capability"
        self.assertNotIn(missing_key, capabilities)
        for kind, op in getters.items():
            with self.subTest(kind=kind):
                self.assertIsNone(op(missing_key))

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    def test_stable_cpu_capabilities_wrong_type(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        with self.assertRaisesRegex(
            RuntimeError, "CPU capability 'architecture' has type String, expected Int"
        ):
            libtorch_agnostic.ops.my_cpu_capability_int("architecture")

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @parametrize("flag", ["conj", "neg", "inference"])
    def test_is_conj_is_neg_is_inference(self, device, flag):
        import libtorch_agn_2_16 as libtorch_agnostic

        with torch.inference_mode(flag == "inference"):
            t = torch.ones(2, device=device, dtype=torch.complex64)
        if flag == "conj":
            t = t.conj()
        elif flag == "neg":
            t = torch._neg_view(t)

        for name in ("conj", "neg", "inference"):
            actual = getattr(libtorch_agnostic.ops, f"my_is_{name}")(t)
            self.assertEqual(actual, name == flag)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("add_c", [False, True])
    def test_cpublas_brgemm(self, device, dtype, add_c):
        import libtorch_agn_2_16 as libtorch_agnostic

        a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
        b = torch.tensor(
            [[7, 8, 9, 10], [11, 12, 13, 14], [15, 16, 17, 18]],
            dtype=dtype,
        )
        c = torch.ones(2, 4, dtype=torch.float32)
        expected = a.float() @ b.float()
        if add_c:
            expected += c

        result = libtorch_agnostic.ops.my_cpublas_brgemm_dispatch(
            a, b, c, add_c=add_c, is_vnni=False
        )
        self.assertEqual(result, expected)
        self.assertEqual(c, expected)
        self.assertEqual(result.data_ptr(), c.data_ptr())

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    def test_cpublas_brgemm_float_rejects_vnni(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        a = torch.ones(1, 1, dtype=torch.float32, device=device)
        b = torch.ones(1, 1, dtype=torch.float32, device=device)
        c = torch.zeros(1, 1, dtype=torch.float32, device=device)
        with self.assertRaisesRegex(
            RuntimeError, "Float Brgemm does not support vnni layout"
        ):
            libtorch_agnostic.ops.my_cpublas_brgemm_dispatch(a, b, c, is_vnni=True)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    @parametrize(
        "case",
        [
            (
                torch.uint8,
                torch.uint8,
                torch.int32,
                "U8 Brgemm",
            ),
            (
                torch.uint8,
                torch.int8,
                torch.int32,
                "I8 Brgemm",
            ),
            (
                torch.int8,
                torch.int8,
                torch.int32,
                "I8 Brgemm",
            ),
            (
                torch.float8_e4m3fn,
                torch.float8_e4m3fn,
                torch.float32,
                "F8 Brgemm",
            ),
            (
                torch.float8_e5m2,
                torch.float8_e5m2,
                torch.float32,
                "F8 Brgemm",
            ),
        ],
    )
    def test_cpublas_brgemm_requires_vnni(self, device, case):
        import libtorch_agn_2_16 as libtorch_agnostic

        dtype_a, dtype_b, dtype_c, message = case
        a = torch.ones(2, 3).to(dtype_a)
        b = torch.ones(3, 4).to(dtype_b)
        c = torch.zeros(2, 4, dtype=dtype_c)

        with self.assertRaisesRegex(RuntimeError, message):
            libtorch_agnostic.ops.my_cpublas_brgemm_dispatch(a, b, c, is_vnni=False)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    @parametrize("transpose_b", [False, True])
    def test_cpublas_gemm_no_downcast_stub(self, device, transpose_b):
        import libtorch_agn_2_16 as libtorch_agnostic

        a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
        b = torch.tensor(
            [[7, 8, 9, 10], [11, 12, 13, 14], [15, 16, 17, 18]],
            dtype=torch.float32,
        )
        if transpose_b:
            b = b.T.contiguous()
        c = torch.ones(2, 4, dtype=torch.float32)
        expected = 1.5 * (a @ (b.T if transpose_b else b)) + 2.0 * c
        result = libtorch_agnostic.ops.my_cpublas_gemm_no_downcast_stub_cpu(
            a, b, c, alpha=1.5, beta=2.0, transpose_b=transpose_b
        )
        self.assertEqual(result, expected)
        self.assertEqual(c, expected)
        self.assertEqual(result.data_ptr(), c.data_ptr())

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    def test_cpublas_could_pack(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        # Float32 cannot be packed; other dtypes depend on oneDNN and the CPU.
        a = torch.empty(1, dtype=torch.float32)
        self.assertFalse(libtorch_agnostic.ops.my_cpublas_could_pack(a))

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    def test_cpublas_brgemm_release(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        # This test creates no BRGEMM context, so it checks only that the stable
        # release call succeeds and returns None.
        self.assertIsNone(libtorch_agnostic.ops.my_cpublas_brgemm_release())

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_empty_strided(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        size, stride = (2, 3), (1, 4)
        cases = [
            {},
            {"dtype": torch.int32},
            {"device": device},
            {"pin_memory": False},
            {
                "dtype": torch.int32,
                "layout": torch.strided,
                "device": device,
                "pin_memory": False,
            },
        ]
        # CUDA provides the pinning runtime. The allocation itself is on CPU.
        if torch.device(device).type == "cuda":
            cases.append({"device": "cpu", "pin_memory": True})

        with DeterministicGuard(True):
            for options in cases:
                actual = libtorch_agnostic.ops.my_empty_strided(size, stride, **options)
                expected = torch.empty_strided(size, stride, **options)
                self.assertEqual(actual, expected, exact_device=True, exact_layout=True)
                self.assertEqual(actual.stride(), expected.stride())
                if options.get("pin_memory"):
                    self.assertTrue(actual.is_pinned())

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_slice(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.arange(12, device=device).reshape(2, 6)
        self.assertEqual(libtorch_agnostic.ops.my_slice(x), x[:])
        view = libtorch_agnostic.ops.my_slice(x, -1, 1, 5, 2)
        self.assertEqual(view, x[:, 1:5:2])
        expected = x.clone()
        expected[:, 1:5:2] = -1
        view.fill_(-1)
        self.assertEqual(x, expected)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @parametrize("outer_enabled", [False, True])
    @parametrize("inner_enabled", [None, False, True])
    def test_inference_mode_guard(self, device, outer_enabled, inner_enabled):
        import libtorch_agn_2_16 as libtorch_agnostic

        with torch.inference_mode(outer_enabled):
            if inner_enabled is None:
                actual = libtorch_agnostic.ops.my_default_inference_mode_guard()
            else:
                actual = libtorch_agnostic.ops.my_inference_mode_guard(inner_enabled)
            self.assertEqual(actual, True if inner_enabled is None else inner_enabled)
            # The stable guard must restore the outer thread-local state.
            self.assertEqual(torch.is_inference_mode_enabled(), outer_enabled)
            self.assertEqual(torch.is_grad_enabled(), not outer_enabled)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCPU
    @parametrize("inference_enabled", [False, True])
    def test_is_inference_mode_enabled(self, device, inference_enabled):
        import libtorch_agn_2_16 as libtorch_agnostic

        # Grad mode is disabled in both cases; only inference mode differs.
        with torch.inference_mode(inference_enabled), torch.no_grad():
            self.assertEqual(
                libtorch_agnostic.ops.my_is_inference_mode_enabled(),
                inference_enabled,
            )

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_roll(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([[0, 3, 1], [2, 5, 0]], device=device)
        actual = libtorch_agnostic.ops.my_roll(x, [-1], [1])
        self.assertEqual(actual, x.roll(-1, 1))

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_repeat_interleave(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([[0, 3, 1], [2, 5, 0]], device=device)
        actual = libtorch_agnostic.ops.my_repeat_interleave(x, 2, 1, output_size=6)
        self.assertEqual(actual, x.repeat_interleave(2, dim=1, output_size=6))
        actual = libtorch_agnostic.ops.my_repeat_interleave(x, 2)
        self.assertEqual(actual, x.repeat_interleave(2))
        with self.assertStableError(
            RuntimeError,
            regex_before="API call failed",
            regex_after="repeat_interleave: Invalid output_size, expected 6 but got 5",
        ):
            libtorch_agnostic.ops.my_repeat_interleave(x, 2, 1, output_size=5)
        ops = libtorch_agnostic.ops
        repeats = torch.tensor([1, 3, 0], device=device)
        self.assertEqual(
            ops.my_repeat_interleave_tensor(repeats, output_size=4),
            torch.repeat_interleave(repeats, output_size=4),
        )
        self.assertEqual(
            ops.my_repeat_interleave_self_tensor(x, repeats, -1, output_size=4),
            x.repeat_interleave(repeats, dim=-1, output_size=4),
        )

    @skipIfTorchDynamo("equal returns a data-dependent bool")
    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_equal(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([0, 3, 1], device=device)
        equal = libtorch_agnostic.ops.my_equal
        self.assertTrue(equal(x, x.clone()))
        self.assertFalse(equal(x, x + 1))

    @skipIfTorchDynamo("nonzero has a data-dependent output shape")
    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_nonzero(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([[0, 3, 1], [2, 5, 0]], device=device)
        self.assertEqual(libtorch_agnostic.ops.my_nonzero(x), x.nonzero())

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_expand(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([[0, 3, 1]], device=device)
        actual = libtorch_agnostic.ops.my_expand(x, [2, 3])
        expected = x.expand(2, 3)
        self.assertEqual(actual, expected)
        self.assertEqual(actual.stride(), expected.stride())

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_all(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([True, False], device=device)
        self.assertEqual(libtorch_agnostic.ops.my_all(x), x.all())
        ops = libtorch_agnostic.ops
        x = torch.tensor([[True, False], [True, True]], device=device)
        self.assertEqual(ops.my_all_dim(x, 0, True), x.all(0, keepdim=True))
        self.assertEqual(ops.my_all_dims(x, [1], True), x.all((1,), keepdim=True))
        self.assertEqual(ops.my_all_dims(x, None), x.all())

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_median(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([[0, 3, 1], [2, 5, 0]], device=device)
        actual = libtorch_agnostic.ops.my_median(x, 1, True)
        self.assertEqual(actual, x.median(1, keepdim=True))
        self.assertEqual(libtorch_agnostic.ops.my_median_default(x), x.median())

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10", name="boxed"),
            subtest(
                "2_16", name="direct", decorators=[skipIfTorchVersionLessThan(2, 16)]
            ),
        ],
    )
    def test_my_index_fill_(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        x = torch.tensor([[0, 3, 1], [2, 5, 0]], device=device)
        index = torch.tensor([1], device=device)
        value = torch.tensor(7, device=device)
        expected = x.clone().index_fill_(1, index, value)
        actual = libtorch_agnostic.ops.my_index_fill_(x, 1, index, value)
        self.assertEqual(actual, expected)
        self.assertEqual(x, expected)

    @skipIfTorchVersionLessThan(2, 16)
    def test_my_index_fill_scalar_(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        x = torch.tensor([[0.0, 3.0, 1.0], [2.0, 5.0, 0.0]], device=device)
        index = torch.tensor([1], device=device)
        expected = x.clone().index_fill_(1, index, -1.5)
        actual = libtorch_agnostic.ops.my_index_fill_scalar_(x, 1, index, -1.5)
        self.assertEqual(actual, expected)
        self.assertEqual(x, expected)

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10"),
            subtest("2_16", decorators=[skipIfTorchVersionLessThan(2, 16)]),
        ],
    )
    @parametrize("layout", [None, torch.strided, torch.sparse_coo])
    @parametrize("memory_format", [None, torch.channels_last, torch.contiguous_format])
    def test_my_empty(self, device, layout, memory_format, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            # set use_deterministic_algorithms to fill uninitialized memory
            torch.use_deterministic_algorithms(True)

            # Use 4D size for channels_last, 2D otherwise
            size = [2, 3, 4, 5] if memory_format == torch.channels_last else [2, 3]

            # sparse_coo layout doesn't support memory_format parameter
            if layout == torch.sparse_coo and memory_format is not None:
                return

            # Test default parameters
            result = libtorch_agnostic.ops.my_empty(
                size, None, layout, None, None, memory_format
            )
            expected = torch.empty(size, layout=layout, memory_format=memory_format)
            self.assertEqual(result, expected, exact_device=True, exact_layout=True)

            # Test with dtype
            result_float = libtorch_agnostic.ops.my_empty(
                size, torch.float32, layout, None, None, memory_format
            )
            expected_float = torch.empty(
                size,
                dtype=torch.float32,
                layout=layout,
                memory_format=memory_format,
            )
            self.assertEqual(
                result_float, expected_float, exact_device=True, exact_layout=True
            )

            # Test with dtype and device
            result_with_device = libtorch_agnostic.ops.my_empty(
                size, torch.float64, layout, device, None, memory_format
            )
            expected_with_device = torch.empty(
                size,
                dtype=torch.float64,
                layout=layout,
                device=device,
                memory_format=memory_format,
            )
            self.assertEqual(
                result_with_device,
                expected_with_device,
                exact_device=True,
                exact_layout=True,
            )

            # Verify layout if specified
            if layout is not None:
                self.assertEqual(result_with_device.layout, layout)

            # Verify memory format if specified
            if memory_format == torch.channels_last:
                self.assertTrue(
                    result_with_device.is_contiguous(memory_format=torch.channels_last)
                )
            elif memory_format == torch.contiguous_format:
                self.assertTrue(result_with_device.is_contiguous())

            # Test pin_memory on CUDA (only once, not for every parameter combination)
            if device == "cuda" and layout is None and memory_format is None:
                result_pinned = libtorch_agnostic.ops.my_empty(
                    [2, 3], torch.float32, None, "cpu", True, None
                )
                expected_pinned = torch.empty(
                    [2, 3], dtype=torch.float32, device="cpu", pin_memory=True
                )
                self.assertEqual(
                    result_pinned,
                    expected_pinned,
                    exact_device=True,
                    exact_layout=True,
                )
                self.assertTrue(result_pinned.is_pinned())
        finally:
            torch.use_deterministic_algorithms(deterministic)

    def test_my_flatten(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.randn(2, 3, 4, device=device)
        result = libtorch_agnostic.ops.my_flatten(t)
        expected = torch.flatten(t)
        self.assertEqual(result, expected)

        result_start = libtorch_agnostic.ops.my_flatten(t, 1)
        expected_start = torch.flatten(t, 1)
        self.assertEqual(result_start, expected_start)

        result_range = libtorch_agnostic.ops.my_flatten(t, 2, -1)
        expected_range = torch.flatten(t, 2, -1)
        self.assertEqual(result_range, expected_range)

    @onlyCPU
    @xfailIf(TEST_WITH_TORCHDYNAMO)
    def test_my_optional_tensor_ref(self, device):
        """Test TORCH_BOX with const std::optional<Tensor>& parameter."""
        import libtorch_agn_2_9 as libtorch_agnostic

        # Test with a tensor provided
        t = torch.randn(5, device=device)
        result = libtorch_agnostic.ops.my_optional_tensor_ref(t, 10)
        self.assertEqual(result, t)

        # Test with None (should return zeros tensor of specified size)
        result_none = libtorch_agnostic.ops.my_optional_tensor_ref(None, 7)
        expected_zeros = torch.zeros(7)
        self.assertEqual(result_none, expected_zeros)
        self.assertEqual(result_none.shape, (7,))

    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    def test_my_storage_offset(self, device):
        """Test storage_offset method on Tensor."""
        import libtorch_agn_2_9 as libtorch_agnostic

        # Test with a regular tensor (storage_offset should be 0)
        t = torch.randn(3, 4, device=device)
        result = libtorch_agnostic.ops.my_storage_offset(t)
        self.assertEqual(result, t.storage_offset())
        self.assertEqual(result, 0)

        # Test with a sliced tensor (storage_offset should be non-zero)
        t_sliced = t[1:]
        result_sliced = libtorch_agnostic.ops.my_storage_offset(t_sliced)
        self.assertEqual(result_sliced, t_sliced.storage_offset())
        self.assertEqual(result_sliced, 4)  # 1 row * 4 columns

        # Test with a view with offset
        t_view = t.view(-1)[2:]
        result_view = libtorch_agnostic.ops.my_storage_offset(t_view)
        self.assertEqual(result_view, t_view.storage_offset())
        self.assertEqual(result_view, 2)

    @dtypes(*all_types_and(torch.float16, torch.bool))
    def test_my_element_size(self, device, dtype):
        """Test element_size method on Tensor."""
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.zeros(2, 3, device=device, dtype=dtype)
        result = libtorch_agnostic.ops.my_element_size(t)
        self.assertEqual(result, t.element_size())

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10"),
            subtest("2_16", decorators=[skipIfTorchVersionLessThan(2, 16)]),
        ],
    )
    def test_my_reshape(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        t = torch.randn(2, 3, 4, device=device)

        result = libtorch_agnostic.ops.my_reshape(t, [6, 4])
        expected = torch.reshape(t, [6, 4])
        self.assertEqual(result, expected)

        result_infer = libtorch_agnostic.ops.my_reshape(t, [-1, 4])
        expected_infer = torch.reshape(t, [-1, 4])
        self.assertEqual(result_infer, expected_infer)

        result_flat = libtorch_agnostic.ops.my_reshape(t, [-1])
        expected_flat = torch.reshape(t, [-1])
        self.assertEqual(result_flat, expected_flat)

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_view(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(2, 3, 4, device=device)

        result = libtorch_agnostic.ops.my_view(t, [6, 4])
        expected = t.view([6, 4])
        self.assertEqual(result, expected)

        result_infer = libtorch_agnostic.ops.my_view(t, [-1, 4])
        expected_infer = t.view([-1, 4])
        self.assertEqual(result_infer, expected_infer)

        result_flat = libtorch_agnostic.ops.my_view(t, [-1])
        expected_flat = t.view([-1])
        self.assertEqual(result_flat, expected_flat)

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_shape(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        expected = (3, 5)
        t = torch.rand(*expected, device=device)
        shape = libtorch_agnostic.ops.my_shape(t)
        self.assertEqual(shape, expected)

    @skipIfTorchVersionLessThan(2, 10)
    @parametrize(
        "target",
        [
            subtest("2_10"),
            subtest("2_16", decorators=[skipIfTorchVersionLessThan(2, 16)]),
        ],
    )
    def test_my_sum(self, device, target):
        libtorch_agnostic = importlib.import_module(f"libtorch_agn_{target}")

        t = torch.randn(3, 4, 5, device=device)

        result = libtorch_agnostic.ops.my_sum(t, [0])
        expected = torch.sum(t, [0])
        self.assertEqual(result, expected)

        result_multi = libtorch_agnostic.ops.my_sum(t, [0, 2])
        expected_multi = torch.sum(t, [0, 2])
        self.assertEqual(result_multi, expected_multi)

        result_keepdim = libtorch_agnostic.ops.my_sum(t, [1], True)
        expected_keepdim = torch.sum(t, [1], keepdim=True)
        self.assertEqual(result_keepdim, expected_keepdim)

        result_dtype = libtorch_agnostic.ops.my_sum(t, [0], False, torch.float64)
        expected_dtype = torch.sum(t, [0], dtype=torch.float64)
        self.assertEqual(result_dtype, expected_dtype)

        # Test sum without dim (sum all elements)
        result_all = libtorch_agnostic.ops.my_sum(t)
        expected_all = torch.sum(t)
        self.assertEqual(result_all, expected_all)

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_sum_out(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, 5, device=device)

        out = torch.empty(4, 5, device=device)
        result = libtorch_agnostic.ops.my_sum_out(out, t, [0])
        expected = torch.sum(t, [0])
        self.assertEqual(out, expected)
        self.assertEqual(id(result), id(out))

        out_keepdim = torch.empty(3, 1, 5, device=device)
        libtorch_agnostic.ops.my_sum_out(out_keepdim, t, [1], True)
        expected_keepdim = torch.sum(t, [1], keepdim=True)
        self.assertEqual(out_keepdim, expected_keepdim)

        out_dtype = torch.empty(4, 5, dtype=torch.float64, device=device)
        libtorch_agnostic.ops.my_sum_out(out_dtype, t, [0], False, torch.float64)
        expected_dtype = torch.sum(t, [0], dtype=torch.float64)
        self.assertEqual(out_dtype, expected_dtype)

        out_all = torch.empty([], device=device)
        libtorch_agnostic.ops.my_sum_out(out_all, t)
        expected_all = torch.sum(t)
        self.assertEqual(out_all, expected_all)

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_sum_all(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, 5, device=device)

        # Test my_sum_all (sums all elements, returns scalar)
        result = libtorch_agnostic.ops.my_sum_all(t)
        expected = torch.sum(t)
        self.assertEqual(result, expected)
        self.assertEqual(result.shape, torch.Size([]))

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_sum_dim1(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, 5, device=device)

        # Test my_sum_dim1 (sums along dimension 1)
        result = libtorch_agnostic.ops.my_sum_dim1(t)
        expected = torch.sum(t, dim=1)
        self.assertEqual(result, expected)
        self.assertEqual(result.shape, torch.Size([3, 5]))

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_full(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        # Test basic full with default parameters
        result = libtorch_agnostic.ops.my_full([2, 3], 3.14)
        expected = torch.full([2, 3], 3.14)
        self.assertEqual(result, expected)

        # Test with dtype
        result_dtype = libtorch_agnostic.ops.my_full([3, 4], 42.0, dtype=torch.int64)
        expected_dtype = torch.full([3, 4], 42, dtype=torch.int64)
        self.assertEqual(result_dtype, expected_dtype)

        # Test with device
        result_device = libtorch_agnostic.ops.my_full([2, 2], 1.5, device=device)
        expected_device = torch.full([2, 2], 1.5, device=device)
        self.assertEqual(result_device, expected_device, exact_device=True)

        # Test with dtype and device
        result_both = libtorch_agnostic.ops.my_full(
            [4, 5], 2.5, dtype=torch.float64, device=device
        )
        expected_both = torch.full([4, 5], 2.5, dtype=torch.float64, device=device)
        self.assertEqual(result_both, expected_both, exact_device=True)

    def test_mv_tensor_accessor(self, device):
        import libtorch_agn_2_9 as libtorch_agnostic

        m = torch.rand(3, 5, device=device)
        v = torch.rand(5, device=device)
        result = libtorch_agnostic.ops.mv_tensor_accessor(m, v)
        expected = torch.mv(m, v)
        self.assertEqual(result, expected)

        # non-contiguous inputs
        m = torch.rand(3 * 2, 5 * 3, device=device)[::2, ::3]
        v = torch.rand(5 * 4, device=device)[::4]
        result = libtorch_agnostic.ops.mv_tensor_accessor(m, v)
        expected = torch.mv(m, v)
        self.assertEqual(result, expected)

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    def test_get_any_data_ptr(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.empty(2, 5, device=device, dtype=torch.float32)
        expected_p = t.data_ptr()

        for mutable in [True, False]:
            p = libtorch_agnostic.ops.get_any_data_ptr(t, mutable)
            self.assertEqual(p, expected_p)

    def get_supported_dtypes_for_data_ptr(self):
        """Return a list of dtypes that are supported for casting Tensor data_ptrs.

        This is an intersection of supported dtypes in the stable ABI and the
        supported dtypes in TensorMethods.cpp/tensor_inl.h.
        """
        supported_by_2_10 = [
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
            torch.uint16,
            torch.uint32,
            torch.uint64,
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float64,
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e5m2fnuz,
            torch.float8_e4m3fnuz,
            torch.complex32,
            torch.complex64,
            torch.complex128,
            torch.bool,
        ]

        supported_by_2_11 = [
            torch.float8_e8m0fnu,
        ]

        return supported_by_2_10 + (
            supported_by_2_11 if not _torchVersionLessThan(2, 11) else []
        )

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    def test_get_template_any_data_ptr(self, device):
        if _torchVersionLessThan(2, 11):
            import libtorch_agn_2_10 as libtorch_agnostic
        else:
            import libtorch_agn_2_11 as libtorch_agnostic

        supported_dtypes = self.get_supported_dtypes_for_data_ptr()
        for dtype in supported_dtypes:
            t = torch.empty(2, 5, device=device, dtype=dtype)
            expected_p = t.data_ptr()

            for rdtype in supported_dtypes:
                if dtype == rdtype:
                    for mutable in [True, False]:
                        p = libtorch_agnostic.ops.get_template_any_data_ptr(
                            t, rdtype, mutable
                        )
                        self.assertEqual(p, expected_p)
                else:
                    for mutable in [True, False]:
                        with self.assertRaisesRegex(
                            RuntimeError, "expected scalar type.* but found"
                        ):
                            libtorch_agnostic.ops.get_template_any_data_ptr(
                                t, rdtype, mutable
                            )

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    def test_my_get_curr_cuda_blas_handle(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        res = libtorch_agnostic.ops.my_get_curr_cuda_blas_handle()
        expected = torch.cuda.current_blas_handle()
        self.assertEqual(res, expected)

    @skipIfTorchVersionLessThan(2, 16)
    @onlyCUDA
    def test_my_get_curr_cuda_blas_handle_v2(self, device):
        import libtorch_agn_2_16 as libtorch_agnostic

        get_handle_stream = libtorch_agnostic.ops.my_get_curr_cuda_blas_handle_stream
        original_stream = torch.cuda.current_stream(device)
        other_stream = torch.cuda.Stream(device=device)
        with torch.cuda.device(device):
            try:
                _, handle_stream = get_handle_stream(True)
                self.assertEqual(handle_stream, original_stream.cuda_stream)
                with torch.cuda.stream(other_stream):
                    handle_without_setup, handle_stream = get_handle_stream(False)
                    # ROCm can select a separate BLAS handle for each stream.
                    if torch.version.hip is None:
                        self.assertEqual(handle_stream, original_stream.cuda_stream)
                    handle_with_setup, handle_stream = get_handle_stream(True)
                    self.assertEqual(handle_stream, other_stream.cuda_stream)

                    expected_handle = torch.cuda.current_blas_handle()
                    self.assertEqual(handle_without_setup, expected_handle)
                    self.assertEqual(handle_with_setup, expected_handle)
            finally:
                get_handle_stream(True)

    @skipIfWindows(msg="ValueError: vector too long")
    @skipIfTorchVersionLessThan(2, 10)
    def test_my_string_op(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.empty(3, 4, 5, device=device)

        dim_vec, result_dim = libtorch_agnostic.ops.my_string_op(t, "dim", "ice")
        self.assertEqual(dim_vec, ["dim", str(t.dim()), "ice"])
        self.assertEqual(result_dim, t.dim())

        size_vec, result_size = libtorch_agnostic.ops.my_string_op(t, "size", "cream")
        self.assertEqual(size_vec, ["size", str(t.size(0)), "cream"])
        self.assertEqual(result_size, t.size(0))

        stride_vec, result_stride = libtorch_agnostic.ops.my_string_op(
            t, "stride", "cake"
        )
        self.assertEqual(stride_vec, ["stride", str(t.stride(0)), "cake"])
        self.assertEqual(result_stride, t.stride(0))

        with self.assertRaisesRegex(RuntimeError, "Unsupported accessor value: "):
            libtorch_agnostic.ops.my_string_op(t, "invalid", "")

    @skipIfWindows(msg="ValueError: vector too long")
    @skipIfTorchVersionLessThan(2, 10)
    def test_my__foreach_mul_vec(self, device):
        """Test my__foreach_mul_vec which uses const std::vector<Tensor>& parameters."""
        import libtorch_agn_2_10 as libtorch_agnostic

        N = 5
        tensors = [torch.rand(32, 16, device=device) for _ in range(N)]
        others = [torch.rand(32, 16, device=device) for _ in range(N)]

        result = libtorch_agnostic.ops.my__foreach_mul_vec(tensors, others)
        expected = torch._foreach_mul(tensors, others)

        for result_t, expected_t in zip(result, expected):
            self.assertEqual(result_t, expected_t)

    @skipIfWindows(msg="ValueError: vector too long")
    @skipIfTorchVersionLessThan(2, 10)
    def test_my_string_op_const_string_ref(self, device):
        """Test my_string_op_const_string_ref which uses const std::string& parameters."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.empty(3, 4, 5, device=device)

        dim_vec, result_dim = libtorch_agnostic.ops.my_string_op_const_string_ref(
            t, "dim", "test1"
        )
        self.assertEqual(dim_vec, ["dim", str(t.dim()), "test1"])
        self.assertEqual(result_dim, t.dim())

        size_vec, result_size = libtorch_agnostic.ops.my_string_op_const_string_ref(
            t, "size", "test2"
        )
        self.assertEqual(size_vec, ["size", str(t.size(0)), "test2"])
        self.assertEqual(result_size, t.size(0))

    @skipIfWindows(msg="ValueError: vector too long")
    @skipIfTorchVersionLessThan(2, 10)
    def test_my_string_op_const_string_view_ref(self, device):
        """Test my_string_op_const_string_view_ref which uses const std::string_view& parameters."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.empty(3, 4, 5, device=device)

        dim_vec, result_dim = libtorch_agnostic.ops.my_string_op_const_string_view_ref(
            t, "dim", "view1"
        )
        self.assertEqual(dim_vec, ["dim", str(t.dim()), "view1"])
        self.assertEqual(result_dim, t.dim())

        stride_vec, result_stride = (
            libtorch_agnostic.ops.my_string_op_const_string_view_ref(
                t, "stride", "view2"
            )
        )
        self.assertEqual(stride_vec, ["stride", str(t.stride(0)), "view2"])
        self.assertEqual(result_stride, t.stride(0))

    @skipIfWindows(msg="ValueError: vector too long")
    @skipIfTorchVersionLessThan(2, 10)
    def test_my_string_op_string_ref(self, device):
        """Test my_string_op_string_ref which uses std::string& (non-const) parameters."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.empty(3, 4, 5, device=device)

        dim_vec, result_dim = libtorch_agnostic.ops.my_string_op_string_ref(
            t, "dim", "ref1"
        )
        self.assertEqual(dim_vec, ["dim", str(t.dim()), "ref1"])
        self.assertEqual(result_dim, t.dim())

        size_vec, result_size = libtorch_agnostic.ops.my_string_op_string_ref(
            t, "size", "ref2"
        )
        self.assertEqual(size_vec, ["size", str(t.size(0)), "ref2"])
        self.assertEqual(result_size, t.size(0))

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCPU
    def test_my_set_requires_grad(self, device):
        """Test set_requires_grad method on Tensor."""
        import libtorch_agn_2_10 as libtorch_agnostic

        # Use torch.no_grad() to prevent autograd from wrapping the output
        # tensor with a grad_fn. When a tensor with requires_grad=True goes
        # through a custom op, PyTorch wraps the output with a grad_fn
        # (e.g., WarnNotImplemented), making requires_grad computed based on
        # inputs rather than directly settable.
        t = torch.randn(3, 4, device=device)
        self.assertFalse(t.requires_grad)

        with torch.no_grad():
            libtorch_agnostic.ops.my_set_requires_grad(t, True)
        self.assertTrue(t.requires_grad)

        with torch.no_grad():
            libtorch_agnostic.ops.my_set_requires_grad(t, False)
        self.assertFalse(t.requires_grad)

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    def test_my_get_current_cuda_stream(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        device_index = torch.device(device).index
        res = libtorch_agnostic.ops.my_get_current_cuda_stream(device_index)
        expected = torch.cuda.current_stream(device_index).cuda_stream
        self.assertEqual(res, expected)

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    def test_my_set_current_cuda_stream(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        device_index = torch.device(device).index
        prev_stream = torch.cuda.current_stream(device_index).cuda_stream
        new_stream = torch.cuda.streams.Stream(device_index).cuda_stream

        try:
            libtorch_agnostic.ops.my_set_current_cuda_stream(new_stream, device_index)
            expected = torch.cuda.current_stream(device_index).cuda_stream
            self.assertEqual(new_stream, expected)
        finally:
            libtorch_agnostic.ops.my_set_current_cuda_stream(prev_stream, device_index)

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    def test_my_get_cuda_stream_from_pool(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        device_index = torch.device(device).index
        prev_stream = torch.cuda.current_stream(device_index).cuda_stream

        try:
            for high_priority in [False, True]:
                stream = libtorch_agnostic.ops.my_get_cuda_stream_from_pool(
                    high_priority, device_index
                )
                libtorch_agnostic.ops.my_set_current_cuda_stream(stream, device_index)
                expected = torch.cuda.current_stream(device_index).cuda_stream
                self.assertEqual(stream, expected)
        finally:
            libtorch_agnostic.ops.my_set_current_cuda_stream(prev_stream, device_index)

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    def test_my_cuda_stream_synchronize(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        device_index = torch.device(device).index
        stream = torch.cuda.current_stream(device_index).cuda_stream
        # sanity check for torch_cuda_stream_synchronize:
        libtorch_agnostic.ops.my_cuda_stream_synchronize(stream, device_index)

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    def test_my_from_blob(self, device):
        import libtorch_agn_2_10 as libtorch_agnostic

        # Create reference implementation using unstable torch::from_blob via load_inline
        source = """
        #include <torch/extension.h>

        at::Tensor reference_from_blob(at::Tensor t) {
            void* data_ptr = t.storage().data_ptr().get();
            auto options = torch::TensorOptions()
                .dtype(t.dtype())
                .device(t.device());

            return torch::from_blob(
                data_ptr,
                t.sizes(),
                t.strides(),
                options);
        }
        """

        module = torch.utils.cpp_extension.load_inline(
            name="test_from_blob_reference",
            cpp_sources=[source],
            functions=["reference_from_blob"],
        )

        # Test basic from_blob with contiguous tensor
        original = torch.rand(2, 3, device=device, dtype=torch.float32)
        stable_result = libtorch_agnostic.ops.my_from_blob(
            original.data_ptr(),
            original.size(),
            original.stride(),
            device,
            torch.float32,
        )
        reference_result = module.reference_from_blob(original)
        self.assertEqual(stable_result, reference_result)
        self.assertEqual(stable_result.data_ptr(), original.data_ptr())

        # Test with non-contiguous strides
        transposed = torch.rand(4, 6, device=device, dtype=torch.float32).t()

        stable_transposed = libtorch_agnostic.ops.my_from_blob(
            transposed.data_ptr(),
            transposed.size(),
            transposed.stride(),
            device,
            transposed.dtype,
        )

        reference_transposed = module.reference_from_blob(transposed)
        self.assertEqual(stable_transposed, reference_transposed)

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    def test_std_cuda_check_success(self, device):
        """Test that STD_CUDA_CHECK works correctly for successful CUDA calls."""
        import libtorch_agn_2_10 as libtorch_agnostic

        result = libtorch_agnostic.ops.test_std_cuda_check_success()
        expected_device = torch.cuda.current_device()
        self.assertEqual(result, expected_device)

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    @parametrize("show_cpp_stacktraces", [False, True])
    def test_std_cuda_check_error(self, device, show_cpp_stacktraces):
        """Test that STD_CUDA_CHECK throws std::runtime_error with CUDA error message.

        When TORCH_SHOW_CPP_STACKTRACES=1, the error should include a C++ stack trace.
        Since this env var is cached on first use, we use subprocess to test both cases.
        """
        import os
        import subprocess
        import sys

        test_script = """
import torch
import libtorch_agn_2_10 as libtorch_agnostic

try:
    libtorch_agnostic.ops.test_std_cuda_check_error()
except RuntimeError as e:
    print(str(e))
"""
        env = os.environ.copy()
        env["TORCH_SHOW_CPP_STACKTRACES"] = "1" if show_cpp_stacktraces else "0"
        # Pass the current sys.path to subprocess so it can find the locally installed extension
        env["PYTHONPATH"] = os.pathsep.join(sys.path)

        result = subprocess.run(
            [sys.executable, "-c", test_script],
            capture_output=True,
            text=True,
            env=env,
        )

        error_message = result.stdout + result.stderr

        self.assertTrue(
            "CUDA error: invalid device ordinal" in error_message
            or "HIP error: invalid device ordinal" in error_message,
            lambda msg: f"{msg}\nExpected 'CUDA/HIP error: invalid device ordinal' in error message, got: {error_message}",
        )
        self.assertIn(
            "GPU device may be out of range, do you have enough GPUs?",
            error_message,
        )

        if show_cpp_stacktraces:
            self.assertRegex(
                error_message,
                r"C\+\+ CapturedTraceback:|Exception raised from[\s\S]*frame #",
            )
            self.assertRegex(
                error_message,
                r"Exception raised from test_std_.*_check_error at .*test_std_.*check\..*:\d+",
            )
        else:
            self.assertNotIn("C++ CapturedTraceback:", error_message)

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo(" Dynamo failed to run FX node with fake tensors")
    def test_my_to_device(self, device):
        """Test to(device) convenience overload."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, device="cpu")

        # Move to current device
        result = libtorch_agnostic.ops.my_to_device(t, device)
        expected = t.to(device)
        self.assertEqual(result, expected, exact_device=True)

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_to_dtype(self, device):
        """Test to(dtype) via the main to function."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, device=device, dtype=torch.float32)

        # Convert to float64
        result = libtorch_agnostic.ops.my_to_dtype(t, torch.float64)
        expected = t.to(torch.float64)
        self.assertEqual(result, expected, exact_device=True)

        # Convert to int32
        t2 = torch.randn(2, 3, device=device, dtype=torch.float32)
        result2 = libtorch_agnostic.ops.my_to_dtype(t2, torch.int32)
        expected2 = t2.to(torch.int32)
        self.assertEqual(result2, expected2, exact_device=True)

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo(" Dynamo failed to run FX node with fake tensors")
    def test_my_to_dtype_layout(self, device):
        """Test the full to.dtype_layout op with various parameter combinations."""
        import libtorch_agn_2_10 as libtorch_agnostic

        # Test dtype conversion
        t = torch.randn(3, 4, device=device, dtype=torch.float32)
        result = libtorch_agnostic.ops.my_to_dtype_layout(t, dtype=torch.float64)
        expected = t.to(dtype=torch.float64)
        self.assertEqual(result, expected, exact_device=True)

        # Test device conversion (move to CPU if on CUDA, or stay on CPU)
        result_cpu = libtorch_agnostic.ops.my_to_dtype_layout(t, device="cpu")
        expected_cpu = t.to(device="cpu")
        self.assertEqual(result_cpu, expected_cpu, exact_device=True)

        # Test copy=True (should always create a copy)
        t_copy = torch.randn(2, 3, device=device)
        result_copy = libtorch_agnostic.ops.my_to_dtype_layout(t_copy, copy=True)
        expected_copy = t_copy.to(copy=True)
        self.assertEqual(result_copy, expected_copy, exact_device=True)
        self.assertNotEqual(result_copy.data_ptr(), t_copy.data_ptr())

        # Test dtype + device together
        t3 = torch.randn(2, 2, device=device, dtype=torch.float32)
        result_both = libtorch_agnostic.ops.my_to_dtype_layout(
            t3, dtype=torch.float64, device="cpu"
        )
        expected_both = t3.to(dtype=torch.float64, device="cpu")
        self.assertEqual(result_both, expected_both, exact_device=True)

        # Test memory_format (channels_last for 4D tensor)
        t4d = torch.randn(2, 3, 4, 5, device=device)
        result_channels_last = libtorch_agnostic.ops.my_to_dtype_layout(
            t4d, memory_format=torch.channels_last
        )
        expected_channels_last = t4d.to(memory_format=torch.channels_last)
        self.assertEqual(
            result_channels_last, expected_channels_last, exact_device=True
        )
        self.assertTrue(
            result_channels_last.is_contiguous(memory_format=torch.channels_last)
        )

        # Test with all None (should return equivalent tensor)
        t_none = torch.randn(2, 3, device=device)
        result_none = libtorch_agnostic.ops.my_to_dtype_layout(t_none)
        expected_none = t_none.to()
        self.assertEqual(result_none, expected_none, exact_device=True)

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_contiguous(self, device):
        """Test contiguous with default memory format."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, device=device).t()
        self.assertFalse(t.is_contiguous())

        result = libtorch_agnostic.ops.my_contiguous(t)
        self.assertTrue(result.is_contiguous())

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_contiguous_memory_format(self, device):
        """Test contiguous with specified memory format."""
        import libtorch_agn_2_10 as libtorch_agnostic

        # Create a 4D tensor (N, C, H, W)
        t = torch.randn(2, 3, 4, 5, device=device)

        # Convert to channels_last format
        result = libtorch_agnostic.ops.my_contiguous_memory_format(
            t, torch.channels_last
        )
        self.assertTrue(result.is_contiguous(memory_format=torch.channels_last))

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    def test_std_cuda_kernel_launch_check_success(self, device):
        """Test that STD_CUDA_KERNEL_LAUNCH_CHECK works correctly for successful kernel launches."""
        import libtorch_agn_2_10 as libtorch_agnostic

        libtorch_agnostic.ops.test_std_cuda_kernel_launch_check_success()

    @skipIfTorchVersionLessThan(2, 10)
    @onlyCUDA
    @parametrize("show_cpp_stacktraces", [False, True])
    @unittest.skipIf(
        _get_torch_cuda_version() >= (13, 0), "To be resolved after branch cut"
    )
    def test_std_cuda_kernel_launch_check_error(self, device, show_cpp_stacktraces):
        """Test that STD_CUDA_KERNEL_LAUNCH_CHECK throws std::runtime_error for invalid kernel launches.

        When TORCH_SHOW_CPP_STACKTRACES=1, the error should include a C++ stack trace.
        Since this env var is cached on first use, we use subprocess to test both cases.
        """
        import os
        import subprocess
        import sys

        test_script = """
import torch
import libtorch_agn_2_10 as libtorch_agnostic

try:
    libtorch_agnostic.ops.test_std_cuda_kernel_launch_check_error()
except RuntimeError as e:
    print(str(e))
"""
        env = os.environ.copy()
        env["TORCH_SHOW_CPP_STACKTRACES"] = "1" if show_cpp_stacktraces else "0"
        # Pass the current sys.path to subprocess so it can find the locally installed extension
        env["PYTHONPATH"] = os.pathsep.join(sys.path)

        result = subprocess.run(
            [sys.executable, "-c", test_script],
            capture_output=True,
            text=True,
            env=env,
        )

        error_message = result.stdout + result.stderr

        self.assertTrue(
            "CUDA error: invalid configuration argument" in error_message
            or "HIP error: invalid configuration argument" in error_message,
            lambda msg: f"{msg}\nExpected 'CUDA|HIP error: invalid configuration argument' in error message, got: {error_message}",
        )

        if show_cpp_stacktraces:
            self.assertRegex(
                error_message,
                r"C\+\+ CapturedTraceback:|Exception raised from[\s\S]*frame #",
            )
            self.assertRegex(
                error_message,
                r"Exception raised from test_std_.*_kernel_launch_check_error at .*test_std_.*_check\..*:\d+",
            )
        else:
            self.assertNotIn("C++ CapturedTraceback:", error_message)

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo(
        "AssertionError(tensor's device must be `meta`, got cpu instead)"
    )
    def test_my_new_empty(self, device):
        """Test new_empty with all kwargs."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, device=device, dtype=torch.float32)

        # Test with default args (should inherit from self)
        result = libtorch_agnostic.ops.my_new_empty(t, [2, 3])
        expected = t.new_empty([2, 3])
        self.assertEqual(result.shape, expected.shape)
        self.assertEqual(result.dtype, expected.dtype)
        self.assertEqual(result.device, expected.device)

        # Test with different dtype and layout
        result_dtype = libtorch_agnostic.ops.my_new_empty(
            t, [2, 3], dtype=torch.float64, layout=torch.sparse_coo
        )
        expected_dtype = t.new_empty(
            [2, 3], dtype=torch.float64, layout=torch.sparse_coo
        )
        self.assertEqual(result_dtype.shape, expected_dtype.shape)
        self.assertEqual(result_dtype.dtype, torch.float64)
        self.assertEqual(result_dtype.layout, expected_dtype.layout)

        # Test with different device (move to CPU)
        pin_memory = torch.cuda.is_available()
        result_device = libtorch_agnostic.ops.my_new_empty(
            t, [2, 3], device="cpu", pin_memory=pin_memory
        )
        expected_device = t.new_empty([2, 3], device="cpu")
        self.assertEqual(result_device.shape, expected_device.shape)
        self.assertEqual(result_device.device.type, "cpu")
        self.assertEqual(result_device.is_pinned(), pin_memory)

        # Test with dtype and device together
        result_both = libtorch_agnostic.ops.my_new_empty(
            t, [4, 5], dtype=torch.int64, device="cpu"
        )
        expected_both = t.new_empty([4, 5], dtype=torch.int64, device="cpu")
        self.assertEqual(result_both.shape, expected_both.shape)
        self.assertEqual(result_both.dtype, torch.int64)
        self.assertEqual(result_both.device.type, "cpu")

    @skipIfTorchVersionLessThan(2, 10)
    @skipIfTorchDynamo(
        "AssertionError(tensor's device must be `meta`, got cpu instead)"
    )
    def test_my_new_zeros(self, device):
        """Test new_zeros with all kwargs."""
        import libtorch_agn_2_10 as libtorch_agnostic

        t = torch.randn(3, 4, device=device, dtype=torch.float32)

        # Test with default args (should inherit from self)
        result = libtorch_agnostic.ops.my_new_zeros(t, [2, 3])
        expected = t.new_zeros([2, 3])
        self.assertEqual(result, expected, exact_device=True)

        # Test with different dtype and layout
        result_dtype = libtorch_agnostic.ops.my_new_zeros(
            t, [2, 3], dtype=torch.float64, layout=torch.sparse_coo
        )
        expected_dtype = t.new_zeros(
            [2, 3], dtype=torch.float64, layout=torch.sparse_coo
        )
        self.assertEqual(
            result_dtype, expected_dtype, exact_device=True, exact_layout=True
        )

        # Test with different device (move to CPU)
        pin_memory = torch.cuda.is_available()
        result_device = libtorch_agnostic.ops.my_new_zeros(
            t, [2, 3], device="cpu", pin_memory=pin_memory
        )
        expected_device = t.new_zeros([2, 3], device="cpu")
        self.assertEqual(result_device, expected_device, exact_device=True)
        self.assertEqual(result_device.is_pinned(), pin_memory)

        # Test with dtype and device together
        result_both = libtorch_agnostic.ops.my_new_zeros(
            t, [4, 5], dtype=torch.int64, device="cpu"
        )
        expected_both = t.new_zeros([4, 5], dtype=torch.int64, device="cpu")
        self.assertEqual(result_both, expected_both, exact_device=True)

    def test_my_unsqueeze(self, device):
        """Test unsqueeze op."""
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.randn(3, 4, device=device)

        # Test unsqueeze at dim 0
        result = libtorch_agnostic.ops.my_unsqueeze(t, 0)
        expected = torch.unsqueeze(t, 0)
        self.assertEqual(result, expected)
        self.assertEqual(result.shape, torch.Size([1, 3, 4]))

        # Test unsqueeze at dim 1
        result1 = libtorch_agnostic.ops.my_unsqueeze(t, 1)
        expected1 = torch.unsqueeze(t, 1)
        self.assertEqual(result1, expected1)
        self.assertEqual(result1.shape, torch.Size([3, 1, 4]))

        # Test unsqueeze at dim -1
        result_neg = libtorch_agnostic.ops.my_unsqueeze(t, -1)
        expected_neg = torch.unsqueeze(t, -1)
        self.assertEqual(result_neg, expected_neg)
        self.assertEqual(result_neg.shape, torch.Size([3, 4, 1]))

    def test_my_squeeze(self, device):
        """Test squeeze.dim op."""
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.randn(3, 1, 4, device=device)

        # Test squeeze at dim 1 (the dimension of size 1)
        result = libtorch_agnostic.ops.my_squeeze(t, 1)
        expected = torch.squeeze(t, 1)
        self.assertEqual(result, expected)
        self.assertEqual(result.shape, torch.Size([3, 4]))

        # Test squeeze at dim 0 (not size 1, should be no-op)
        result0 = libtorch_agnostic.ops.my_squeeze(t, 0)
        expected0 = torch.squeeze(t, 0)
        self.assertEqual(result0, expected0)
        self.assertEqual(result0.shape, torch.Size([3, 1, 4]))

        # Test squeeze at dim -2 (same as dim 1)
        result_neg = libtorch_agnostic.ops.my_squeeze(t, -2)
        expected_neg = torch.squeeze(t, -2)
        self.assertEqual(result_neg, expected_neg)
        self.assertEqual(result_neg.shape, torch.Size([3, 4]))

    def test_my_select(self, device):
        """Test select.int op."""
        import libtorch_agn_2_9 as libtorch_agnostic

        t = torch.randn(3, 4, 5, device=device)

        # Test select at dim 0, index 1
        result = libtorch_agnostic.ops.my_select(t, 0, 1)
        expected = torch.select(t, 0, 1)
        self.assertEqual(result, expected)
        self.assertEqual(result.shape, torch.Size([4, 5]))

        # Test select at dim 1, index 2
        result1 = libtorch_agnostic.ops.my_select(t, 1, 2)
        expected1 = torch.select(t, 1, 2)
        self.assertEqual(result1, expected1)
        self.assertEqual(result1.shape, torch.Size([3, 5]))

        # Test select at dim -1, index 0
        result_neg = libtorch_agnostic.ops.my_select(t, -1, 0)
        expected_neg = torch.select(t, -1, 0)
        self.assertEqual(result_neg, expected_neg)
        self.assertEqual(result_neg.shape, torch.Size([3, 4]))

    def test_my_matmul(self, device):
        """Test matmul op."""
        import libtorch_agn_2_9 as libtorch_agnostic

        # Test 2D x 2D matrix multiplication
        a = torch.randn(3, 4, device=device)
        b = torch.randn(4, 5, device=device)
        result = libtorch_agnostic.ops.my_matmul(a, b)
        expected = torch.matmul(a, b)
        self.assertEqual(result, expected)
        self.assertEqual(result.shape, torch.Size([3, 5]))

        # Test 1D x 2D (vector-matrix)
        v = torch.randn(4, device=device)
        m = torch.randn(4, 5, device=device)
        result_vm = libtorch_agnostic.ops.my_matmul(v, m)
        expected_vm = torch.matmul(v, m)
        self.assertEqual(result_vm, expected_vm)

        # Test 2D x 1D (matrix-vector)
        m2 = torch.randn(3, 4, device=device)
        v2 = torch.randn(4, device=device)
        result_mv = libtorch_agnostic.ops.my_matmul(m2, v2)
        expected_mv = torch.matmul(m2, v2)
        self.assertEqual(result_mv, expected_mv)

        # Test batched matmul
        batch_a = torch.randn(2, 3, 4, device=device)
        batch_b = torch.randn(2, 4, 5, device=device)
        result_batch = libtorch_agnostic.ops.my_matmul(batch_a, batch_b)
        expected_batch = torch.matmul(batch_a, batch_b)
        self.assertEqual(result_batch, expected_batch)

    @skipIfTorchVersionLessThan(2, 10)
    def test_my_subtract(self, device):
        """Test subtract.Tensor op."""
        import libtorch_agn_2_10 as libtorch_agnostic

        a = torch.randn(3, 4, device=device)
        b = torch.randn(3, 4, device=device)

        # Test basic subtraction (alpha=1.0)
        result = libtorch_agnostic.ops.my_subtract(a, b)
        expected = torch.subtract(a, b)
        self.assertEqual(result, expected)

        # Test subtraction with alpha=2.0
        result_alpha = libtorch_agnostic.ops.my_subtract(a, b, alpha=2.0)
        expected_alpha = torch.subtract(a, b, alpha=2.0)
        self.assertEqual(result_alpha, expected_alpha)

        # Test subtraction with alpha=0.5
        result_half = libtorch_agnostic.ops.my_subtract(a, b, alpha=0.5)
        expected_half = torch.subtract(a, b, alpha=0.5)
        self.assertEqual(result_half, expected_half)

        # Test subtraction with broadcasting
        c = torch.randn(4, device=device)
        result_broadcast = libtorch_agnostic.ops.my_subtract(a, c)
        expected_broadcast = torch.subtract(a, c)
        self.assertEqual(result_broadcast, expected_broadcast)

    @skipIfTorchVersionLessThan(2, 11)
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    def test_my_from_blob_with_deleter(self, device):
        """Test for from_blob with custom deleter (2.11 feature)."""
        import libtorch_agn_2_11 as libtorch_agnostic

        is_cuda = torch.device(device).type == "cuda"
        if is_cuda:
            init_mem = torch.cuda.memory_allocated(device)

        def inner():
            libtorch_agnostic.ops.reset_deleter_call_count()
            self.assertEqual(libtorch_agnostic.ops.get_deleter_call_count(), 0)

            # We need an original tensor to create the tensor with from_blob.
            original = torch.rand(2, 3, device=device, dtype=torch.float32)
            blob_tensor = libtorch_agnostic.ops.my_from_blob_with_deleter(
                original.data_ptr(),
                original.size(),
                original.stride(),
                device,
                torch.float32,
            )

            self.assertEqual(blob_tensor, original)
            self.assertEqual(blob_tensor.data_ptr(), original.data_ptr())

            self.assertEqual(libtorch_agnostic.ops.get_deleter_call_count(), 0)

            del blob_tensor
            gc.collect()

            # Ensure the deleter was called. The original tensor still exists
            # and can be used.
            self.assertEqual(libtorch_agnostic.ops.get_deleter_call_count(), 1)
            original += 1
            # original goes out of scope here and its cuda memory should be
            # freed.

        inner()

        if is_cuda:
            # original tensor is out of scope, all the memory should be freed
            torch.cuda.synchronize(device)
            curr_mem = torch.cuda.memory_allocated(device)
            self.assertEqual(curr_mem, init_mem)

    @skipIfTorchVersionLessThan(2, 11)
    @skipIfTorchDynamo("no data pointer defined for FakeTensor, FunctionalTensor")
    def test_my_from_blob_with_lambda_deleter(self, device):
        """Test for from_blob with capturing-lambda deleter (2.11 feature)."""
        import libtorch_agn_2_11 as libtorch_agnostic

        from_blob_fn = libtorch_agnostic.ops.my_from_blob_with_lambda_deleter
        get_count = libtorch_agnostic.ops.get_lambda_deleter_call_count
        reset_count = libtorch_agnostic.ops.reset_lambda_deleter_call_count

        is_cuda = torch.device(device).type == "cuda"
        if is_cuda:
            init_mem = torch.cuda.memory_allocated(device)

        def inner():
            reset_count()
            self.assertEqual(get_count(), 0)

            # We need an original tensor to create the tensor with from_blob.
            original = torch.rand(2, 3, device=device, dtype=torch.float32)
            blob_tensor = from_blob_fn(
                original.data_ptr(),
                original.size(),
                original.stride(),
                device,
                torch.float32,
            )

            self.assertEqual(blob_tensor, original)
            self.assertEqual(blob_tensor.data_ptr(), original.data_ptr())

            self.assertEqual(get_count(), 0)

            del blob_tensor
            gc.collect()

            # Ensure the deleter was called. The original tensor still exists
            # and can be used.
            self.assertEqual(get_count(), 1)
            original += 1
            # original goes out of scope here and its cuda memory should be
            # freed.

        inner()

        if is_cuda:
            # original tensor is out of scope, all the memory should be freed
            torch.cuda.synchronize(device)
            curr_mem = torch.cuda.memory_allocated(device)
            self.assertEqual(curr_mem, init_mem)

    @onlyCUDA
    @skipIfTorchVersionLessThan(2, 11)
    def test_my_from_blob_with_cuda_deleter_no_leak(self, device):
        """Test that from_blob deleter properly frees cudaMalloc'd memory."""
        import libtorch_agn_2_11 as libtorch_agnostic

        torch.cuda.synchronize(device)
        init_mem = torch.cuda.memory_allocated(device)
        numel = 1024 * 1024  # 4 MB per tensor

        for _ in range(10):
            tensor = libtorch_agnostic.ops.my_from_blob_with_cuda_deleter(numel, device)
            # Verify tensor was created correctly
            self.assertEqual(tensor.numel(), numel)
            self.assertEqual(tensor.device, torch.device(device))
            del tensor
            gc.collect()
            torch.cuda.synchronize(device)

            curr_mem = torch.cuda.memory_allocated(device)
            self.assertEqual(curr_mem, init_mem)

    @onlyCUDA
    @skipIfTorchVersionLessThan(2, 11)
    def test_my_from_blob_with_cuda_lambda_deleter_no_leak(self, device):
        """Test that from_blob lambda deleter properly frees cudaMalloc'd memory."""
        import libtorch_agn_2_11 as libtorch_agnostic

        from_blob_fn = libtorch_agnostic.ops.my_from_blob_with_cuda_lambda_deleter

        torch.cuda.synchronize(device)
        init_mem = torch.cuda.memory_allocated(device)
        numel = 1024 * 1024  # 4 MB per tensor

        for _ in range(10):
            tensor = from_blob_fn(numel, device)
            # Verify tensor was created correctly
            self.assertEqual(tensor.numel(), numel)
            self.assertEqual(tensor.device, torch.device(device))
            del tensor
            gc.collect()
            torch.cuda.synchronize(device)

            curr_mem = torch.cuda.memory_allocated(device)
            self.assertEqual(curr_mem, init_mem)

    @skipIfTorchVersionLessThan(2, 12)
    @onlyCPU
    def test_tagged_op(self, device):
        import libtorch_agn_2_12  # noqa: F401

        op = torch.ops.libtorch_agn_2_12.tagged_identity.default
        self.assertIn(torch.Tag.pointwise, op.tags)
        self.assertIn(torch.Tag.pt2_compliant_tag, op.tags)
        self.assertIn(torch.Tag.core, op.tags)

    @onlyCPU
    def test_my_layout(self, device):
        """Test layout() method for various tensor layouts."""
        import libtorch_agn_2_9 as libtorch_agnostic

        # Test strided layout
        t_strided = torch.randn(3, 4, device=device)
        self.assertTrue(libtorch_agnostic.ops.my_layout(t_strided, torch.strided))
        self.assertFalse(libtorch_agnostic.ops.my_layout(t_strided, torch.sparse_coo))

        # Test sparse COO layout
        indices = torch.tensor([[0, 1, 2], [0, 1, 2]])
        values = torch.tensor([1.0, 2.0, 3.0])
        t_sparse_coo = torch.sparse_coo_tensor(indices, values, (3, 3))
        self.assertTrue(libtorch_agnostic.ops.my_layout(t_sparse_coo, torch.sparse_coo))
        self.assertFalse(libtorch_agnostic.ops.my_layout(t_sparse_coo, torch.strided))

        # Test sparse CSR layout
        crow_indices = torch.tensor([0, 1, 2, 3])
        col_indices = torch.tensor([0, 1, 2])
        csr_values = torch.tensor([1.0, 2.0, 3.0])
        t_sparse_csr = torch.sparse_csr_tensor(crow_indices, col_indices, csr_values)
        self.assertTrue(libtorch_agnostic.ops.my_layout(t_sparse_csr, torch.sparse_csr))
        self.assertFalse(libtorch_agnostic.ops.my_layout(t_sparse_csr, torch.strided))

    @skipIfTorchVersionLessThan(2, 13)
    @onlyCPU
    def test_set_python_module_meta_works(self, device):
        import libtorch_agn_2_13  # noqa: F401

        x = torch.randn(3, device="meta")
        out = torch.ops.libtorch_agn_2_13.identity_with_fake_module.default(x)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.device, x.device)

    @skipIfTorchVersionLessThan(2, 13)
    @onlyCPU
    def test_set_python_module_nonexistent_module(self, device):
        # When set_python_module points at a module that doesn't exist, the
        # meta call should fail with the configured module name in the error.
        import libtorch_agn_2_13  # noqa: F401

        x = torch.randn(3, device="meta")
        with self.assertRaisesRegex(
            NotImplementedError, "libtorch_agn_2_13_nonexistent_module"
        ):
            torch.ops.libtorch_agn_2_13.identity_w_nonexistent_fake_module.default(x)

    @skipIfTorchVersionLessThan(2, 13)
    @onlyCPU
    def test_set_python_module_registers_properly(self, device):
        import libtorch_agn_2_13  # noqa: F401

        # Confirm the dispatcher recorded the mapping for both ops.
        fake_module = torch._C._dispatch_pystub(
            "libtorch_agn_2_13::identity_with_fake_module", ""
        )
        self.assertIsNotNone(fake_module)
        self.assertEqual(fake_module[0], "libtorch_agn_2_13")

        fake_module = torch._C._dispatch_pystub(
            "libtorch_agn_2_13::identity_w_nonexistent_fake_module", ""
        )
        self.assertIsNotNone(fake_module)
        self.assertEqual(fake_module[0], "libtorch_agn_2_13_nonexistent_module")

        # Sanity check: the op itself still works on real tensors.
        t = torch.randn(3, device=device)
        out = torch.ops.libtorch_agn_2_13.identity_with_fake_module.default(t)
        self.assertEqual(out, t)

    @skipIfTorchVersionLessThan(2, 13)
    def test_my_exception_what(self, device):
        """Test exception what() handling."""
        import libtorch_agn_2_13 as libtorch_agnostic

        # We'll subtract two tensors of different sizes to create an exception.
        a = torch.randn(3, 4, device=device)
        b = torch.randn(1, 2, device=device)

        # Verify that the provided two tensors should error if subtracted.
        self.assertRaises(RuntimeError, lambda: torch.subtract(a, b))

        # Function to generate an exception that uses TORCH_ERROR_CHECK internally.
        def make_exception_torch():
            libtorch_agnostic.ops.our_subtract_torch_error_check(a, b)

        # Regex to match the simple error.
        expect_re = (
            "aoti_torch_aten_subtract_Tensor\\(self.get\\(\\), other.get\\(\\), alpha, &ret0\\) API call"
            " failed at .+?, line \\d+$"
        )
        # Verify that an operation using TORCH_ERROR_CHECK provides simple errors.
        self.assertRaisesRegex(RuntimeError, expect_re, make_exception_torch)

        # Function that generates an exception that uses STABLE_TORCH_ERROR_CODE_CHECK internally.
        def make_exception_stable():
            libtorch_agnostic.ops.our_subtract_stable_error_check(a, b)

        # This is the actual string we'll expect.
        expect = (
            "The size of tensor a (4) must match the size of tensor b (2) at"
            " non-singleton dimension 1"
        )

        # This is a regular expression to match the error against.
        expect_re = (
            "^The size of tensor a \\(\\d\\) must match the size of "
            "tensor b \\(\\d\\) at non-singleton dimension \\d.*"
        )
        # Verify that an operation using STABLE_TORCH_ERROR_CODE_CHECK provides the
        # detailed error AND wraps it with the "(originally from ...)" annotation
        # naming the failing shim call and its source location.
        with self.assertRaises(RuntimeError) as cm:
            make_exception_stable()
        stable_msg = str(cm.exception)
        self.assertRegex(stable_msg, expect_re)
        self.assertRegex(
            stable_msg,
            r" \(originally from aoti_torch_aten_subtract_Tensor\(.*\) "
            r"API call failed at .*my_stable_error_check\.cpp, line \d+\)$",
        )

        # Retrieve the exception message directly.
        self.assertEqual(
            libtorch_agnostic.ops.my_exception_get_what_without_backtrace(), expect
        )

        # Verify the one with backtrace contains additional information.
        with_backtrace = libtorch_agnostic.ops.my_exception_what()
        self.assertTrue(with_backtrace.startswith(expect))
        self.assertTrue(
            with_backtrace.count("\n") > 10
        )  # Conservative, backtrace is 25 lines.

    @skipIfTorchVersionLessThan(2, 10)
    def test_dynamic_version_call_error_message(self, device):
        """Exercise the dynamic version call (dlsym) path.

        our_subtract_stable_error_check lives in the 2.10 extension, which
        targets 2.10 -- older than the 2.13 torch_exception_get_what* shims that
        STABLE_TORCH_ERROR_CODE_CHECK relies on. It therefore reaches them via
        TORCH_DYNAMIC_VERSION_CALL (a runtime symbol lookup). When the running
        libtorch is >= 2.13 the lookup succeeds and we get the detailed message;
        against an older runtime it falls back to the simple call-site message.
        """
        import libtorch_agn_2_10 as libtorch_agnostic

        # Mismatched shapes so the subtract errors.
        a = torch.randn(3, 4, device=device)
        b = torch.randn(1, 2, device=device)
        self.assertRaises(RuntimeError, lambda: torch.subtract(a, b))

        # The non-stable check always yields the simple call-site message.
        simple_re = (
            "aoti_torch_aten_subtract_Tensor\\(self.get\\(\\), other.get\\(\\), alpha, &ret0\\)"
            " API call failed at .+?, line \\d+$"
        )
        self.assertRaisesRegex(
            RuntimeError,
            simple_re,
            lambda: libtorch_agnostic.ops.our_subtract_torch_error_check(a, b),
        )

        with self.assertStableError(
            RuntimeError,
            # Runtime predates the shim: dlsym returns null, so we fall back to
            # the same simple call-site message as the non-stable check.
            regex_before=simple_re,
            # Runtime has the shim: the dynamic lookup succeeds and we get the
            # detailed error retrieved across the C ABI boundary, wrapped with the
            # "(originally from ...)" annotation naming the failing shim call.
            regex_after=(
                r"^The size of tensor a \(\d\) must match the size of "
                r"tensor b \(\d\) at non-singleton dimension \d"
                r"(?s:.*) \(originally from aoti_torch_aten_subtract_Tensor\(.*\) "
                r"API call failed at .*my_stable_error_check\.cpp, line \d+\)$"
            ),
        ):
            libtorch_agnostic.ops.our_subtract_stable_error_check(a, b)


@unittest.skipIf(
    sysconfig.get_config_var("Py_GIL_DISABLED") == 1,
    "Cpython limited API not available, see https://github.com/python/cpython/issues/111506",
)
@skipIfTorchVersionLessThan(2, 14)
class TestLibtorchAgnosticMetal(TestCase):
    """MPS tests for versioned libtorch_agnostic extensions."""

    @classmethod
    def setUpClass(cls):
        base_dir = Path(__file__).parent

        try:
            import libtorch_agn_2_14  # noqa: F401
        except Exception:
            install_cpp_extension(
                extension_root=base_dir / "libtorch_agn_2_14_extension"
            )

    @parametrize("scale,negate", [(0.5, False), (2.0, True)])
    def test_mps_set_arg_bytes(self, device, scale, negate):
        import libtorch_agn_2_14 as libtorch_agnostic

        x = torch.randn(1000, device=device, dtype=torch.float32)
        low, high = -0.25, 0.9
        out = libtorch_agnostic.ops.my_mps_scale_negate_clamp(
            x, scale, negate, low, high
        )
        expected = (x * scale * (-1.0 if negate else 1.0)).clamp(low, high)
        self.assertEqual(out, expected)

    @parametrize(
        "size,null_ptr,error",
        [
            (4, True, "Pointer is null"),
            (0, False, r"size must be in \(0, 4096\]"),
            (4096, False, None),
            (4097, False, r"size must be in \(0, 4096\]"),
        ],
    )
    def test_mps_set_arg_bytes_validation(self, device, size, null_ptr, error):
        import libtorch_agn_2_14 as libtorch_agnostic

        x = torch.randn(8, device=device, dtype=torch.float32)
        if error is None:
            libtorch_agnostic.ops.my_mps_set_arg_bytes_raw(x, size, null_ptr)
        else:
            with self.assertRaisesRegex(RuntimeError, error):
                libtorch_agnostic.ops.my_mps_set_arg_bytes_raw(x, size, null_ptr)

    def test_mps_set_arg_bytes_lifetime(self, device):
        import libtorch_agn_2_14 as libtorch_agnostic

        x = torch.randn(1000, device=device, dtype=torch.float32)
        out = libtorch_agnostic.ops.my_mps_set_arg_bytes_lifetime(x)
        self.assertEqual(out, x * 3.0)


instantiate_device_type_tests(
    TestLibtorchAgnosticMetal, globals(), allow_mps=True, only_for="mps"
)

instantiate_device_type_tests(TestLibtorchAgnostic, globals(), except_for=None)

if __name__ == "__main__":
    run_tests()
