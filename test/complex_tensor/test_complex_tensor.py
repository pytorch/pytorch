# Owner(s): ["module: complex"]
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist


# Support both when imported from elsewhere or directly as a file
try:
    from .utils import (
        COMPLEX_DTYPES,
        decomposed_op_db,
        Descriptor,
        force_test_op_db,
        implemented_op_db,
        TestCase,
        Variant,
    )
except ImportError:
    from utils import (
        COMPLEX_DTYPES,
        decomposed_op_db,
        Descriptor,
        force_test_op_db,
        implemented_op_db,
        TestCase,
        Variant,
    )

from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    OpDTypes,
    ops,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    unMarkDynamoStrictTest,
)


if TYPE_CHECKING:
    from torch.testing._internal.opinfo.core import OpInfo

aten = torch.ops.aten

SKIPS = {
    Descriptor(op=aten.empty_like, variant=None): "Non-deterministic output",
    Descriptor(op=aten.randn_like, variant=None): "Non-deterministic output",
    Descriptor(op=aten.empty_strided, variant=None): "Non-deterministic output",
    Descriptor(op=aten.new_empty, variant=None): "Non-deterministic output",
    Descriptor(op=aten.new_empty_strided, variant=None): "Non-deterministic output",
    Descriptor(
        op=aten.any, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.all, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.allclose, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.conj_physical, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten._conj_physical, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.cumprod, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.index_add, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.diagonal_scatter, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.flip, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.masked_fill, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.masked_scatter, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.rsub, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.ne, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.squeeze, variant=Variant.Distributed
    ): "does not have a sharding strategy registered",
    Descriptor(
        op=aten.index_select, variant=Variant.Distributed
    ): "Sharding propagation failed",
    Descriptor(op=aten.real, variant=Variant.Distributed): "No scalar support",
    Descriptor(op=aten.imag, variant=Variant.Distributed): "No scalar support",
    Descriptor(op=aten.isfinite, variant=Variant.Distributed): "No scalar support",
    Descriptor(op=aten.transpose, variant=Variant.Distributed): "No scalar support",
    Descriptor(op=aten.view_as_real, variant=Variant.Distributed): "No scalar support",
    Descriptor(
        op=aten.index_fill, variant=Variant.OpInterleaved
    ): "prims.copy_strided not implemented",
    Descriptor(op=aten.allclose, variant=Variant.Compiled): "Data-dependent output",
    Descriptor(op=aten.item, variant=Variant.Compiled): "Graph break",
    Descriptor(op=aten.resize_, variant=Variant.Compiled): "Graph break",
    Descriptor(
        op=aten.randn, variant=Variant.Compiled
    ): "Graph break in the OpInfo's `freeze_rng_state`",
}

EXTRA_KWARGS = {
    Descriptor(
        op=aten.asinh, dtype=torch.complex64, variant=Variant.Op | Variant.OpInterleaved
    ): {
        "rtol": 2e-5,
        "atol": 5e-5,
    },
    Descriptor(
        op=aten.tanh, dtype=torch.complex64, variant=Variant.Op | Variant.OpInterleaved
    ): {
        "rtol": 1e-4,
        "atol": 1e-5,
    },
    Descriptor(
        op=aten.pow, dtype=torch.complex64, variant=Variant.Op | Variant.OpInterleaved
    ): {
        "rtol": 2e-2,
        "atol": 2e-6,
    },
    Descriptor(op=aten.asinh, dtype=torch.complex64, variant=Variant.Distributed): {
        "rtol": 2e-5,
        "atol": 5e-5,
    },
    Descriptor(op=aten.tanh, dtype=torch.complex64, variant=Variant.Distributed): {
        "rtol": 1e-4,
        "atol": 1e-5,
    },
    Descriptor(op=aten.pow, dtype=torch.complex64, variant=Variant.Distributed): {
        "rtol": 2e-2,
        "atol": 2e-6,
    },
    Descriptor(op=aten.tan, dtype=torch.complex64, variant=Variant.Distributed): {
        "rtol": 2e-6,
        "atol": 1e-2,
    },
    Descriptor(op=aten.tan, dtype=torch.complex64, variant=Variant.OpInterleaved): {
        "rtol": 2e-6,
        "atol": 5e-5,
    },
}


class TestComplexTensor(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR
    _default_dtype_check_enabled = True

    @ops(
        implemented_op_db,
        dtypes=OpDTypes.supported,
        allowed_dtypes=list(COMPLEX_DTYPES),
    )
    def test_consistency(self, device, dtype, op: OpInfo):
        self.check_consistency(device, dtype, op, Variant.Op)

    @ops(
        decomposed_op_db,
        dtypes=OpDTypes.supported,
        allowed_dtypes=list(COMPLEX_DTYPES),
    )
    def test_decompositions(self, device, dtype, op: OpInfo):
        self.check_consistency(device, dtype, op, Variant.Op)

    @ops(
        implemented_op_db,
        dtypes=OpDTypes.supported,
        allowed_dtypes=list(COMPLEX_DTYPES),
    )
    @skipIfTorchDynamo("uses torch.compile")
    def test_compiled(self, device, dtype, op: OpInfo):
        self.check_consistency_compiled(device, dtype, op, Variant.Op)

    @ops(
        decomposed_op_db,
        dtypes=OpDTypes.supported,
        allowed_dtypes=list(COMPLEX_DTYPES),
    )
    @skipIfTorchDynamo("uses torch.compile")
    def test_decompositions_compiled(self, device, dtype, op: OpInfo):
        self.check_consistency_compiled(device, dtype, op, Variant.Op)

    @ops(force_test_op_db, allowed_dtypes=list(COMPLEX_DTYPES))
    def test_maybe_error(self, device, dtype, op: OpInfo):
        self.check_consistency(device, dtype, op, Variant.Op)

    @ops(
        implemented_op_db,
        dtypes=OpDTypes.supported,
        allowed_dtypes=list(COMPLEX_DTYPES),
    )
    def test_consistency_interleaved(self, device, dtype, op: OpInfo):
        self.check_consistency(device, dtype, op, Variant.OpInterleaved)

    @ops(force_test_op_db, allowed_dtypes=list(COMPLEX_DTYPES))
    def test_maybe_error_interleaved(self, device, dtype, op: OpInfo):
        self.check_consistency(device, dtype, op, Variant.OpInterleaved)

    @ops(
        decomposed_op_db,
        dtypes=OpDTypes.supported,
        allowed_dtypes=list(COMPLEX_DTYPES),
    )
    def test_decompositions_interleaved(self, device, dtype, op: OpInfo):
        self.check_consistency(device, dtype, op, Variant.OpInterleaved)


class TestComplexTensorGeneric(TestCase):
    hw_classification = HardwareClassification.GENERIC
    _default_dtype_check_enabled = True

    def test_get_set_components(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        c = ComplexTensor.from_interleaved(
            torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64)
        )
        self.assertEqual(c.real, torch.tensor([1, 3], dtype=torch.float32))
        self.assertEqual(c.imag, torch.tensor([2, 4], dtype=torch.float32))

        c.real = torch.tensor([5, 6])
        c.imag = torch.tensor([7, 8])
        self.assertEqual(c.real, torch.tensor([5, 6], dtype=torch.float32))
        self.assertEqual(c.imag, torch.tensor([7, 8], dtype=torch.float32))
        self.assertEqual(c, torch.tensor([5 + 7j, 6 + 8j], dtype=torch.complex64))

    def test_mul_inplace_complex(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        a = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64)
        b = torch.tensor([7 - 8j, -9 + 1j], dtype=torch.complex64)
        expected = a * b

        xa = ComplexTensor.from_interleaved(a)
        result = xa.mul_(ComplexTensor.from_interleaved(b))

        self.assertIs(result, xa)
        self.assertEqual(xa.as_interleaved(), expected)

    def test_ne_real_operand(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        r = torch.tensor([1.0, 3.0, 5.0])
        c = torch.tensor([1 + 2j, 3 + 0j, 0 + 4j], dtype=torch.complex64)
        xc = ComplexTensor.from_interleaved(c)

        self.assertEqual(torch.ne(r, xc), torch.ne(r, c))

    @parametrize("op_name", ["linspace", "logspace"])
    @parametrize(
        "start_is_tensor, end_is_tensor", [(True, True), (True, False), (False, True)]
    )
    @unMarkDynamoStrictTest  # `.item()` isn't supported for complex yet.
    def test_space_complex_endpoints(self, op_name, start_is_tensor, end_is_tensor):
        from torch._subclasses.complex_tensor import ComplexTensor

        op = getattr(torch, op_name)
        start = torch.tensor(1 - 2j, dtype=torch.complex64)
        end = torch.tensor(-3 + 0.5j, dtype=torch.complex64)
        if not start_is_tensor:
            start = start.item()
        if not end_is_tensor:
            end = end.item()

        def as_complex_tensor(x):
            if isinstance(x, torch.Tensor):
                return ComplexTensor.from_interleaved(x)
            return x

        xstart, xend = as_complex_tensor(start), as_complex_tensor(end)
        expected = op(start, end, 5)
        self.assertEqual(op(xstart, xend, 5), expected)

        out = ComplexTensor.from_interleaved(torch.empty(5, dtype=torch.complex64))
        self.assertIs(op(xstart, xend, 5, out=out), out)
        self.assertEqual(out, expected)

    def test_as_strided_inplace_beyond_wrapper_storage(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        xc = ComplexTensor(torch.zeros(10)[:2], torch.zeros(10)[:2])
        result = xc.as_strided_((10,), (1,))

        self.assertIs(result, xc)
        self.assertEqual(xc.shape, (10,))
        self.assertEqual(xc.re.shape, (10,))
        self.assertEqual(xc.im.shape, (10,))

    def test_as_strided_inplace_error_leaves_components_untouched(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        xc = ComplexTensor(torch.zeros(10)[:2], torch.zeros(2))
        with self.assertRaises(RuntimeError):
            xc.as_strided_((10,), (1,))

        self.assertEqual(xc.shape, (2,))
        self.assertEqual(xc.re.shape, (2,))
        self.assertEqual(xc.im.shape, (2,))

    def test_out_overload_writes_destination(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        t = torch.randn(4, dtype=torch.complex64)
        out = ComplexTensor.from_interleaved(torch.zeros(4, dtype=torch.complex64))
        result = torch.fft.fft(ComplexTensor.from_interleaved(t), out=out)

        self.assertIs(result, out)
        self.assertEqual(out.as_interleaved(), torch.fft.fft(t))

    def test_resize_inplace(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        xc = ComplexTensor(torch.randn(2), torch.randn(2))
        result = xc.resize_(3, 4)

        self.assertIs(result, xc)
        self.assertEqual(xc.shape, (3, 4))
        self.assertEqual(xc.stride(), (4, 1))
        self.assertEqual(xc.re.shape, (3, 4))
        self.assertEqual(xc.im.shape, (3, 4))

        r = torch.randn(())
        xc = ComplexTensor(r, r)
        result = xc.resize_(3, 4)
        self.assertEqual(xc.shape, (3, 4))
        self.assertEqual(xc.stride(), (4, 1))
        self.assertEqual(xc.re.shape, (3, 4))
        self.assertEqual(xc.im.shape, (3, 4))

    def test_out_overload_resizes_destination(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        t = torch.randn(4, dtype=torch.complex64)
        out = ComplexTensor.from_interleaved(torch.empty(0, dtype=torch.complex64))
        result = torch.fft.fft(ComplexTensor.from_interleaved(t), out=out)

        self.assertIs(result, out)
        self.assertEqual(out.as_interleaved(), torch.fft.fft(t))

    def test_out_overload_resizes_nonempty_destination(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        t = torch.randn(4, dtype=torch.complex64)
        for shape in [(2,), (2, 3)]:
            with self.subTest(shape=shape):
                out = ComplexTensor.from_interleaved(
                    torch.randn(shape, dtype=torch.complex64)
                )
                result = torch.fft.fft(ComplexTensor.from_interleaved(t), out=out)

                self.assertIs(result, out)
                self.assertEqual(out.shape, (4,))
                self.assertEqual(out.as_interleaved(), torch.fft.fft(t))

    def test_copy(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        src = torch.randn(3, dtype=torch.complex64)
        xsrc = ComplexTensor.from_interleaved(src)

        result = aten.copy(ComplexTensor.from_interleaved(torch.zeros_like(src)), xsrc)
        self.assertEqual(result.as_interleaved(), src)

        with self.assertWarnsRegex(UserWarning, "discards the imaginary part"):
            result = aten.copy(torch.zeros(3), xsrc)
        self.assertEqual(result, src.real)

    def test_index_put_matches_native(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        indices = (torch.tensor([0, 2]),)
        dtypes = (torch.float32, torch.complex64)
        for self_dtype in dtypes:
            for values_dtype in dtypes:
                if not (self_dtype.is_complex or values_dtype.is_complex):
                    continue
                for accumulate in (False, True):
                    with self.subTest(
                        self_dtype=self_dtype,
                        values_dtype=values_dtype,
                        accumulate=accumulate,
                    ):
                        t = torch.randn(4, dtype=self_dtype)
                        v = torch.randn(2, dtype=values_dtype)
                        xt, xv = (
                            ComplexTensor.from_interleaved(a)
                            if a.dtype.is_complex
                            else a
                            for a in (t, v)
                        )
                        if self_dtype != values_dtype:
                            with self.assertRaisesRegex(RuntimeError, "dtypes match"):
                                aten.index_put(t, indices, v, accumulate)
                            with self.assertRaisesRegex(RuntimeError, "dtypes match"):
                                aten.index_put(xt, indices, xv, accumulate)
                            continue
                        expected = aten.index_put(t, indices, v, accumulate)
                        result = aten.index_put(xt, indices, xv, accumulate)
                        self.assertEqual(result.as_interleaved(), expected)

    def test_prims_rev_and_fft(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        prims = torch.ops.prims
        t = torch.randn(4, 6, dtype=torch.complex128)
        xt = ComplexTensor.from_interleaved(t)

        self.assertEqual(prims.rev(xt, [1]).as_interleaved(), prims.rev(t, [1]))
        self.assertEqual(
            prims.fft_c2c(xt, dim=[1], forward=True).as_interleaved(),
            prims.fft_c2c(t, dim=[1], forward=True),
        )
        self.assertEqual(
            prims.fft_c2r(xt, dim=[1], last_dim_size=10),
            prims.fft_c2r(t, dim=[1], last_dim_size=10),
        )

    def test_out_overload_writes_multiple_destinations(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        a = torch.randn(3, 3, dtype=torch.complex128)
        lu = ComplexTensor.from_interleaved(torch.zeros(3, 3, dtype=torch.complex128))
        pivots = torch.zeros(3, dtype=torch.int32)
        info = torch.ones((), dtype=torch.int32)
        result = torch.linalg.lu_factor_ex(
            ComplexTensor.from_interleaved(a), out=(lu, pivots, info)
        )

        self.assertIs(result[0], lu)
        self.assertIs(result[1], pivots)
        self.assertIs(result[2], info)
        expected = torch.linalg.lu_factor_ex(a)
        self.assertEqual(lu.as_interleaved(), expected.LU)
        self.assertEqual(pivots, expected.pivots)
        self.assertEqual(info, expected.info)

    def test_lu_unpack_out_writes_destinations(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        lu_data, pivots = torch.linalg.lu_factor(
            torch.randn(3, 3, dtype=torch.complex128)
        )
        expected = torch.lu_unpack(lu_data, pivots)
        x = ComplexTensor.from_interleaved(lu_data)

        def complex_dest() -> ComplexTensor:
            return ComplexTensor.from_interleaved(
                torch.zeros(3, 3, dtype=torch.complex128)
            )

        # `P` takes the dtype of `LU_data`, so it may be a `ComplexTensor` or a
        # plain complex permutation matrix.
        for p_out in (complex_dest(), torch.zeros(3, 3, dtype=torch.complex128)):
            with self.subTest(p_out=type(p_out).__name__):
                l_out, u_out = complex_dest(), complex_dest()
                result = torch.lu_unpack(x, pivots, out=(p_out, l_out, u_out))

                self.assertIs(result[0], p_out)
                self.assertIs(result[1], l_out)
                self.assertIs(result[2], u_out)
                p = (
                    p_out.as_interleaved()
                    if isinstance(p_out, ComplexTensor)
                    else p_out
                )
                self.assertEqual(p, expected.P)
                self.assertEqual(l_out.as_interleaved(), expected.L)
                self.assertEqual(u_out.as_interleaved(), expected.U)

        # Like native, a real `P` is rejected. The plain-tensor call is the native
        # reference for the `ComplexTensor` one.
        p_real = torch.zeros(3, 3, dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            torch.lu_unpack(lu_data, pivots, out=(p_real, *expected[1:]))
        with self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            torch.lu_unpack(x, pivots, out=(p_real, complex_dest(), complex_dest()))

    # These ops are force-tested, so `TestComplexBwdGradients` doesn't cover them.
    # Their backward formulas need `lu_unpack`.
    @parametrize("op", ["lu_factor_ex", "lu_solve"])
    def test_linalg_backward_matches_native(self, op: str):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        def lu_factor_ex(a: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (torch.linalg.lu_factor_ex(a).LU,)

        def lu_solve(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, ...]:
            lu, pivots, _ = torch.linalg.lu_factor_ex(a)
            return (torch.linalg.lu_solve(lu, pivots, b),)

        fn, shapes = {
            "lu_factor_ex": (lu_factor_ex, [(3, 3)]),
            "lu_solve": (lu_solve, [(3, 3), (3, 2)]),
        }[op]
        inputs = [torch.randn(s, dtype=torch.complex128) for s in shapes]

        def grads(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
            outs = fn(*args)
            return torch.autograd.grad(sum((o.abs() ** 2).sum() for o in outs), args)

        expected = grads(*(t.clone().requires_grad_() for t in inputs))
        actual = grads(*(InterleavedComplexTensor(t).requires_grad_() for t in inputs))
        for a, e in zip(actual, expected, strict=True):
            self.assertEqual(a.as_interleaved(), e)

    @parametrize("op", ["eig", "eigh", "householder_product"])
    def test_linalg_complex_tensor_grad_raises(self, op: str):
        from torch._subclasses.complex_tensor import ComplexTensor

        fn, shapes = {
            "eig": (torch.linalg.eig, [(3, 3)]),
            "eigh": (torch.linalg.eigh, [(3, 3)]),
            "householder_product": (torch.linalg.householder_product, [(4, 3), (2,)]),
        }[op]
        inputs = [torch.randn(s, dtype=torch.complex128) for s in shapes]
        if op == "eigh":
            inputs[0] = inputs[0] + inputs[0].mH

        expected = fn(*inputs)
        actual = fn(*(ComplexTensor.from_interleaved(t) for t in inputs))
        if op == "householder_product":
            self.assertEqual(actual.as_interleaved(), expected)
        else:
            # Eigenvectors are only defined up to a phase.
            self.assertEqual(actual[0], expected[0])
            self.assertEqual(actual[1].abs(), expected[1].abs())

        with self.assertRaisesRegex(NotImplementedError, "only supports"):
            fn(*(ComplexTensor.from_interleaved(t).requires_grad_() for t in inputs))

    @parametrize("a_interleaved", [False, True])
    def test_interleaved_householder_product_backward(self, a_interleaved: bool):
        from torch._subclasses.complex_tensor import (
            ComplexTensor,
            InterleavedComplexTensor,
        )

        a = torch.randn(4, 3, dtype=torch.complex128)
        tau = torch.randn(2, dtype=torch.complex128)
        grad = torch.randn(4, 3, dtype=torch.complex128)
        ar, taur = a.clone().requires_grad_(), tau.clone().requires_grad_()
        expected = torch.autograd.grad(
            torch.linalg.householder_product(ar, taur), (ar, taur), grad
        )

        xa = (
            InterleavedComplexTensor(a)
            if a_interleaved
            else ComplexTensor.from_interleaved(a)
        ).requires_grad_()
        xtau = InterleavedComplexTensor(tau).requires_grad_()
        if not a_interleaved:
            with self.assertRaisesRegex(NotImplementedError, "only supports"):
                torch.linalg.householder_product(xa, xtau)
            return

        out = torch.linalg.householder_product(xa, xtau)
        actual = torch.autograd.grad(out, (xa, xtau), InterleavedComplexTensor(grad))

        self.assertIsInstance(actual[1], InterleavedComplexTensor)
        for x, e in zip(actual, expected, strict=True):
            self.assertEqual(x.as_interleaved(), e)

    @parametrize("op", ["eig", "eigh"])
    @parametrize("eigenvalues_in_loss", [False, True])
    def test_interleaved_eig_backward(self, op: str, eigenvalues_in_loss: bool):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        fn = {"eig": torch.linalg.eig, "eigh": torch.linalg.eigh}[op]
        a = torch.randn(3, 3, dtype=torch.complex128)
        if op == "eigh":
            a = a + a.mH

        def grad(x: torch.Tensor) -> torch.Tensor:
            eigenvalues, eigenvectors = fn(x)
            # Eigenvectors are only defined up to a phase.
            loss = eigenvectors.abs().sum(-2).sum()
            if eigenvalues_in_loss:
                loss = loss + eigenvalues.abs().sum()
            return torch.autograd.grad(loss, x)[0]

        expected = grad(a.clone().requires_grad_())
        actual = grad(InterleavedComplexTensor(a).requires_grad_())
        self.assertEqual(actual.as_interleaved(), expected)

    @parametrize(
        "case", ["diagonal_div", "diagonal_mul", "diagonal_copy", "slice_tril"]
    )
    def test_inplace_on_view_writes_through(self, case: str):
        from torch._subclasses.complex_tensor import ComplexTensor

        fn = {
            "diagonal_div": lambda t: t.diagonal().div_(2),
            "diagonal_mul": lambda t: t.diagonal().mul_(2j),
            "diagonal_copy": lambda t: t.diagonal().copy_(torch.ones(4) * 1j),
            "slice_tril": lambda t: t[..., 1:].tril_(),
        }[case]
        expected = torch.randn(4, 4, dtype=torch.complex64)
        actual = ComplexTensor.from_interleaved(expected.clone())
        fn(actual)
        fn(expected)
        self.assertEqual(actual.as_interleaved(), expected)

    def test_from_interleaved_strides_match_parts(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        x = ComplexTensor.from_interleaved(torch.randn(3, 4, dtype=torch.complex64))
        self.assertEqual(x.stride(), x.re.stride())
        self.assertEqual(x.stride(), x.im.stride())

    @parametrize("op", ["householder_product", "eig"])
    def test_complex_tensor_cotangent(self, op: str):
        from torch._subclasses.complex_tensor import ComplexTensor

        a, ct = torch.randn(2, 4, 4, dtype=torch.complex128)
        tau = torch.randn(3, dtype=torch.complex128)

        def grad(ct):
            x = a.clone().requires_grad_()
            if op == "eig":
                eigenvalues, out = torch.linalg.eig(x)
                loss = eigenvalues.abs().sum()
            else:
                out = torch.linalg.householder_product(x, tau)
                loss = 0
            (loss + (out * ct).abs().sum()).backward()
            return x.grad

        actual = grad(ComplexTensor.from_interleaved(ct))
        self.assertEqual(actual.as_interleaved(), grad(ct))

    def test_interleaved_views_input(self):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        t = torch.randn(4, 6, dtype=torch.complex128)[:, ::2]
        x = InterleavedComplexTensor(t)

        self.assertEqual(x.stride(), t.stride())
        self.assertEqual(x.re.data_ptr(), t.data_ptr())
        self.assertEqual(x.as_interleaved(), t)

        y = x * x
        self.assertIsInstance(y, InterleavedComplexTensor)
        self.assertEqual(y.as_interleaved(), t * t)

        x.real = torch.zeros(4, 3)
        self.assertEqual(t.real, torch.zeros(4, 3, dtype=torch.float64))

    def test_interleaved_result_views_alias(self):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        x = InterleavedComplexTensor(torch.randn(3, 3, dtype=torch.complex128))
        y = x + x.mH
        torch.real(y.diagonal()).mul_(0)
        y.select(-1, 0).fill_(1)

        self.assertEqual(y.re.diagonal()[1:], torch.zeros(2, dtype=torch.float64))
        self.assertEqual(
            y.as_interleaved()[:, 0], torch.ones(3, dtype=torch.complex128)
        )

    def test_interleaved_inplace_writes_through(self):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        a = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64)
        b = torch.tensor([7 - 8j, -9 + 1j], dtype=torch.complex64)
        expected = a * b

        xa = InterleavedComplexTensor(a)
        result = xa.mul_(b)

        self.assertIs(result, xa)
        self.assertEqual(a, expected)

        xa.copy_(b)
        self.assertEqual(a, b)

    def test_interleaved_resize_inplace(self):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        t = torch.randn(2, dtype=torch.complex64)
        x = InterleavedComplexTensor(t.clone())
        result = x.resize_(3, 4)

        self.assertIs(result, x)
        self.assertEqual(x.shape, (3, 4))
        self.assertEqual(x.as_interleaved().shape, (3, 4))
        self.assertEqual(x.as_interleaved().flatten()[:2], t)

    def test_interleaved_unsqueeze_inplace(self):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        t = torch.randn(2, 3, dtype=torch.complex64)
        x = InterleavedComplexTensor(t)
        x.unsqueeze_(0)

        self.assertEqual(x.shape, (1, 2, 3))
        self.assertEqual(x.stride(), x.as_interleaved().stride())
        self.assertEqual(x.as_interleaved(), t.unsqueeze(0))

    @parametrize("inference_mode", [False, True])
    @parametrize("conj", [False, True])
    @parametrize("neg", [False, True])
    @parametrize(
        "op",
        [
            "conj",
            "_neg_view",
            "resolve_conj",
            "resolve_neg",
            "view_as_real",
            "real",
            "imag",
            "vdot",
            "unsqueeze_",
            "copy_",
            "add_",
            "mul_",
            "fill_",
            "zero_",
            "masked_fill_",
            "index_put_",
            "index_add_",
            "scatter_add_",
        ],
    )
    @parametrize("interleaved", [False, True])
    def test_conj_neg_bits(
        self, op: str, neg: bool, conj: bool, inference_mode: bool, interleaved: bool
    ):
        from torch._subclasses.complex_tensor import (
            ComplexTensor,
            InterleavedComplexTensor,
        )

        other = torch.tensor([5 + 6j, 7 + 8j])
        index = torch.tensor([1, 0])
        fn = {
            "vdot": lambda t: torch.vdot(t, other),
            "view_as_real": lambda t: torch.view_as_real(t.resolve_conj()),
            "unsqueeze_": lambda t: t.unsqueeze_(0),
            "copy_": lambda t: t.copy_(other),
            "add_": lambda t: t.add_(other),
            "mul_": lambda t: t.mul_(other),
            "fill_": lambda t: t.fill_(2j),
            "zero_": lambda t: t.zero_(),
            "masked_fill_": lambda t: t.masked_fill_(index.bool(), 2j),
            "index_put_": lambda t: t.index_put_((index,), other),
            "index_add_": lambda t: t.index_add_(0, index, other, alpha=2),
            "scatter_add_": lambda t: t.scatter_add_(0, index, other),
        }.get(op, getattr(torch, op, None))

        with torch.inference_mode(inference_mode):
            expected = torch.tensor([1 + 2j, 3 - 4j])
            if interleaved:
                x = -expected if neg else expected.clone()
                x = x.conj_physical().conj() if conj else x
                x = InterleavedComplexTensor(torch._neg_view(x) if neg else x)
            else:
                re, im = expected.real.clone(), expected.imag.clone()
                x = ComplexTensor(
                    torch._neg_view(-re) if neg else re,
                    torch._neg_view(-im) if neg != conj else im,
                )
            self.assertEqual(x.is_neg(), neg)
            self.assertEqual(x.is_conj(), conj)

            out, ref = fn(x), fn(expected)
            if op.endswith("_"):
                out, ref = x, expected
            if isinstance(out, ComplexTensor | InterleavedComplexTensor):
                out = out.as_interleaved()
            self.assertEqual(out, ref)

    def test_interleaved_rejects_invalid_input(self):
        from torch._subclasses.complex_tensor import InterleavedComplexTensor

        with self.assertRaises(TypeError):
            InterleavedComplexTensor(torch.randn(3))

    @parametrize(
        "divisor",
        [
            "complex_tensor",
            "complex_tensor_broadcast",
            "real_tensor",
            "real_tensor_broadcast",
            "real_scalar",
            "complex_scalar",
        ],
    )
    def test_div_inplace(self, divisor: str):
        from torch._subclasses.complex_tensor import ComplexTensor

        divisors = {
            "complex_tensor": torch.randn(2, 3, dtype=torch.complex128),
            "complex_tensor_broadcast": torch.randn(1, dtype=torch.complex128),
            "real_tensor": torch.randn(2, 3, dtype=torch.float64),
            "real_tensor_broadcast": torch.randn(1, dtype=torch.float64),
            "real_scalar": 2.0,
            "complex_scalar": 2.0 - 1.0j,
        }
        rhs = divisors[divisor]
        xrhs = (
            ComplexTensor.from_interleaved(rhs)
            if isinstance(rhs, torch.Tensor) and rhs.dtype.is_complex
            else rhs
        )
        a = torch.randn(2, 3, dtype=torch.complex128)
        xa = ComplexTensor.from_interleaved(a)
        result = xa.div_(xrhs)

        self.assertIs(result, xa)
        self.assertEqual(xa.as_interleaved(), a / rhs)

    @parametrize("op", ["add_", "sub_", "mul_", "div_"])
    def test_binary_inplace_real_self_raises(self, op: str):
        from torch._subclasses.complex_tensor import ComplexTensor

        a = torch.randn(3, dtype=torch.float64)
        b = torch.randn(3, dtype=torch.complex128)
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            getattr(a.clone(), op)(b)
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            getattr(a.clone(), op)(ComplexTensor.from_interleaved(b))

    def test_fill_inplace_real_self(self):
        from torch._subclasses.complex_tensor import ComplexTensor

        a = torch.zeros(3, dtype=torch.float64)
        value = ComplexTensor.from_interleaved(torch.tensor(1 + 2j))
        with self.assertWarnsRegex(UserWarning, "discards the imaginary part"):
            result = a.fill_(value)

        self.assertIs(result, a)
        self.assertEqual(a, torch.ones(3, dtype=torch.float64))

    @parametrize("shape", [(3, 3), (3, 5), (2, 4, 3)])
    @parametrize("diagonal", [-1, 0, 1])
    def test_tril_inplace(self, shape: tuple[int, ...], diagonal: int):
        from torch._subclasses.complex_tensor import ComplexTensor

        a = torch.randn(shape, dtype=torch.complex128)
        xa = ComplexTensor.from_interleaved(a)
        result = xa.tril_(diagonal)

        self.assertIs(result, xa)
        self.assertEqual(xa.as_interleaved(), a.tril(diagonal))


@unMarkDynamoStrictTest
class TestComplexBwdGradients(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR
    _default_dtype_check_enabled = True

    @ops(
        implemented_op_db,
        dtypes=OpDTypes.supported_backward,
        allowed_dtypes=[torch.complex128],
    )
    def test_fn_grad(self, device: str, dtype: torch.dtype, op: OpInfo) -> None:
        self.check_grad(device, dtype, op, Variant.Op)

    @ops(
        implemented_op_db,
        dtypes=OpDTypes.supported_backward,
        allowed_dtypes=[torch.complex128],
    )
    def test_fn_grad_interleaved(
        self, device: str, dtype: torch.dtype, op: OpInfo
    ) -> None:
        self.check_grad(device, dtype, op, Variant.OpInterleaved)

    @ops(
        implemented_op_db,
        dtypes=OpDTypes.supported_backward,
        allowed_dtypes=[torch.complex128],
    )
    @skipIfTorchDynamo("uses torch.compile")
    def test_fn_grad_compiled(
        self, device: str, dtype: torch.dtype, op: OpInfo
    ) -> None:
        self.check_grad_compiled(device, dtype, op)


instantiate_parametrized_tests(TestComplexTensorGeneric)
instantiate_device_type_tests(TestComplexTensor, globals(), allow_xpu=True)
instantiate_device_type_tests(TestComplexBwdGradients, globals(), allow_xpu=True)


if dist.is_available():
    from torch.testing._internal.common_distributed import MultiProcessTestCase

    @unMarkDynamoStrictTest
    class TestComplexDistributed(TestCase, MultiProcessTestCase):
        hw_classification = HardwareClassification.ACCELERATOR

        @ops(implemented_op_db, allowed_dtypes=list(COMPLEX_DTYPES))
        def test_distributed(self, device, dtype, op: OpInfo):
            self.check_consistency(device, dtype, op, Variant.Distributed)

    instantiate_device_type_tests(TestComplexDistributed, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
