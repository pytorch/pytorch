# Owner(s): ["module: tests"]

import math
import random
import unittest
from fractions import Fraction
from numbers import Number

import numpy as np
import torch

from torch import inf, nan

from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCPU,
    dtypesIfCUDA,
    dtypesIfXPU,
    dtypesIfMPS,
    expectedFailureMPS,
    expectedFailureMPSComplex,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyAccelerator,
    ops,
    precisionOverride,
)
from torch.testing._internal.common_dtype import (
    all_types_and_complex_and,
    complex_types,
    float8_types_and,
    floating_and_complex_types_and,
    floating_types,
    floating_types_and,
    get_all_math_dtypes,
    integral_types_and,
)
from torch.testing._internal.common_methods_invocations import (
    generate_elementwise_unary_extremal_value_tensors,
    generate_elementwise_unary_large_value_tensors,
    generate_elementwise_unary_small_value_tensors,
    generate_elementwise_unary_tensors,
    unary_ufuncs,
)
from torch.testing._internal.common_mps import mps_ops_modifier
from torch.testing._internal.common_utils import (
    decorateIf,
    dtype_name,
    gradcheck,
    HardwareClassification,
    is_iterable_of_tensors,
    numpy_to_torch_dtype_dict,
    parametrize,
    run_tests,
    skipIfNoSciPy,
    skipIfTorchDynamo,
    slowTest,
    subtest,
    suppress_warnings,
    TEST_SCIPY,
    TestCase,
    torch_to_numpy_dtype_dict,
    xfailIfTorchDynamo,
)
from torch.utils import _pytree as pytree

from torch.testing._internal.common_utils import IS_MACOS, IS_WINDOWS, slowTestIf

if TEST_SCIPY:
    import scipy

# silu and round(decimals=0) xfails for integer dtypes only exist because CPU lacks
# them, which matters for MPS-vs-CPU comparisons, but not for the tests below
unary_ufuncs = mps_ops_modifier(unary_ufuncs, xfail_exclusion=["nn.functional.silu", "rounddecimals_0"])

# Refer [scipy reference filter]
# Filter operators for which the reference function
# is available in the current environment (for reference_numerics tests).
reference_filtered_ops = list(filter(lambda op: op.ref is not None, unary_ufuncs))

# Tests for unary "universal functions (ufuncs)" that accept a single
# tensor and have common properties like:
#   - they are elementwise functions
#   - the input shape is the output shape
#   - they typically have method and inplace variants
#   - they typically support the out kwarg
#   - they typically have NumPy or SciPy references

# See NumPy's universal function documentation
# (https://numpy.org/doc/1.18/reference/ufuncs.html) for more details
# about the concept of ufuncs.


# TODO: port test_unary_out_op_mem_overlap
# TODO: add test for inplace variants erroring on broadcasted inputs
class TestUnaryUfuncs(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR
    exact_dtype = True

    @ops(
        [_fn for _fn in unary_ufuncs if _fn.domain != (None, None)],
        allowed_dtypes=floating_types_and(torch.bfloat16, torch.half),
    )
    def test_float_domains(self, device, dtype, op):
        eps = (1e-5, 1e-3, 1e-1, 1, 2, 10, 20, 50, 100)

        low, high = op.domain
        # NOTE: the following two loops are separated for readability
        if low is not None:
            low_tensor = torch.tensor(low, device=device, dtype=dtype)
            for epsilon in eps:
                lower_tensor = low_tensor - epsilon

                # Skips the test if the difference is not representable,
                #   which can occur if, for example, the difference is small
                #   and the dtype is imprecise (like bfloat16 is)
                if lower_tensor.item() == low_tensor.item():
                    continue

                result = op(lower_tensor)
                self.assertEqual(
                    result.item(),
                    float("nan"),
                    msg=(
                        lambda msg: f"{msg}\ninput of {lower_tensor.item()} outside lower domain boundary"
                        f" {low} produced {result.item()}, not nan!"
                    ),
                )

        if high is not None:
            high_tensor = torch.tensor(high, device=device, dtype=dtype)
            for epsilon in eps:
                higher_tensor = high_tensor + epsilon

                # See above comment
                if higher_tensor.item() == high_tensor.item():
                    continue

                result = op(higher_tensor)
                self.assertEqual(
                    result.item(),
                    float("nan"),
                    msg=(
                        lambda msg: f"{msg}\ninput of {higher_tensor.item()} outside upper domain boundary"
                        f" {high} produced {result.item()}, not nan!"
                    ),
                )

    # Helper for comparing torch tensors and numpy arrays
    # TODO: should this or assertEqual also validate that strides are equal?
    def assertEqualHelper(
        self, actual, expected, msg, *, dtype, exact_dtype=True, **kwargs
    ):
        if not isinstance(actual, torch.Tensor):
            raise AssertionError(f"expected actual to be torch.Tensor, got {type(actual)}")

        # Some NumPy functions return scalars, not arrays
        if isinstance(expected, Number):
            self.assertEqual(actual.item(), expected, msg, **kwargs)
        elif isinstance(expected, np.ndarray):
            # Handles exact dtype comparisons between arrays and tensors
            if exact_dtype:
                if (
                    actual.dtype is torch.bfloat16
                    or expected.dtype != torch_to_numpy_dtype_dict[actual.dtype]
                ):
                    # Allows array dtype to be float32 when comparing with bfloat16 tensors
                    #   since NumPy doesn't support the bfloat16 dtype
                    # Also ops like scipy.special.erf, scipy.special.erfc, etc, promote float16
                    # to float32
                    if expected.dtype == np.float32:
                        if actual.dtype not in (
                            torch.float16,
                            torch.bfloat16,
                            torch.float32,
                        ):
                            raise AssertionError(f"actual.dtype {actual.dtype} not in expected dtypes")
                    elif expected.dtype == np.float64:
                        if actual.dtype not in (
                            torch.float16,
                            torch.bfloat16,
                            torch.float32,
                            torch.float64,
                        ):
                            raise AssertionError(f"actual.dtype {actual.dtype} not in expected dtypes")
                    else:
                        self.fail(
                            f"Expected dtype {expected.dtype} but got {actual.dtype}!"
                        )

            self.assertEqual(
                actual,
                torch.from_numpy(expected).to(actual.dtype),
                msg,
                exact_device=False,
                **kwargs,
            )
        else:
            self.assertEqual(actual, expected, msg, exact_device=False, **kwargs)

    # Tests that the function and its (array-accepting) reference produce the same
    #   values on given tensors
    def _test_reference_numerics(self, dtype, op, tensors, equal_nan=True):
        def _helper_reference_numerics(
            expected, actual, msg, exact_dtype, equal_nan=True
        ):
            if not torch.can_cast(
                numpy_to_torch_dtype_dict[expected.dtype.type], dtype
            ):
                exact_dtype = False

            if dtype in [torch.uint8, torch.int8, torch.bool]:
                # NOTE: For these dtypes, PyTorch computes in the default scalar type (float)
                # while NumPy computes in float16
                self.assertEqualHelper(
                    actual,
                    expected,
                    msg,
                    dtype=dtype,
                    exact_dtype=exact_dtype,
                    rtol=1e-3,
                    atol=1e-2,
                )
            elif dtype is torch.bfloat16:
                # Ref: https://github.com/pytorch/pytorch/blob/master/torch/testing/_internal/common_utils.py#L1149
                self.assertEqualHelper(
                    actual,
                    expected,
                    msg,
                    dtype=dtype,
                    exact_dtype=exact_dtype,
                    rtol=16e-3,
                    atol=1e-5,
                )
            elif dtype is torch.half:
                self.assertEqualHelper(
                    actual,
                    expected,
                    msg,
                    dtype=dtype,
                    exact_dtype=exact_dtype,
                    rtol=1.2e-03,
                    atol=1e-03,
                )
            else:
                self.assertEqualHelper(
                    actual,
                    expected,
                    msg,
                    dtype=dtype,
                    equal_nan=equal_nan,
                    exact_dtype=exact_dtype,
                )

        for t in tensors:
            t = t.input
            torch_kwargs, numpy_kwargs = op.sample_kwargs(t.device, dtype, t)
            if dtype is torch.bfloat16:
                a = t.cpu().to(torch.float32).numpy()
            elif dtype in (torch.complex32, torch.bcomplex32):
                a = t.cpu().to(torch.complex64).numpy()
            else:
                a = t.cpu().numpy()

            actual = op(t, **torch_kwargs)
            expected = op.ref(a, **numpy_kwargs)

            # Crafts a custom error message for smaller, printable tensors
            if t.numel() < 10:
                msg = (
                    "Failed to produce expected results! Input tensor was"
                    f" {t}, torch result is {actual}, and reference result is"
                    f" {expected}."
                )
            else:
                msg = None

            exact_dtype = True
            if isinstance(actual, torch.Tensor):
                _helper_reference_numerics(
                    expected, actual, msg, exact_dtype, equal_nan
                )
            else:
                for x, y in zip(expected, actual):
                    # testing multi-outputs results
                    _helper_reference_numerics(x, y, msg, exact_dtype, equal_nan)

    # Tests that the function and its (array-accepting) reference produce the same
    #   values on a range of tensors, including empty tensors, scalar tensors,
    #   1D tensors and a large 2D tensor with interesting and extremal values
    #   and noncontiguities.
    @suppress_warnings
    @ops(reference_filtered_ops)
    @slowTestIf(IS_WINDOWS)
    def test_reference_numerics_normal(self, device, dtype, op):
        tensors = generate_elementwise_unary_tensors(
            op, device=device, dtype=dtype, requires_grad=False
        )
        self._test_reference_numerics(dtype, op, tensors)

    @suppress_warnings
    @ops(reference_filtered_ops)
    @slowTestIf(IS_WINDOWS)
    @decorateIf(unittest.skip("bool has no small values"), lambda p: p["dtype"] is torch.bool)
    def test_reference_numerics_small(self, device, dtype, op):
        if dtype == torch.bool:
            raise self.skipTest("bool has no small values")

        tensors = generate_elementwise_unary_small_value_tensors(
            op, device=device, dtype=dtype, requires_grad=False
        )
        self._test_reference_numerics(dtype, op, tensors)

    @suppress_warnings
    @ops(reference_filtered_ops)
    @slowTestIf(IS_WINDOWS)
    @decorateIf(
        unittest.skip("bool, uint8, and int8 dtypes have no large values"),
        lambda p: p["dtype"] in (torch.bool, torch.uint8, torch.int8),
    )
    def test_reference_numerics_large(self, device, dtype, op):
        if dtype in (torch.bool, torch.uint8, torch.int8):
            raise self.skipTest("bool, uint8, and int8 dtypes have no large values")

        tensors = generate_elementwise_unary_large_value_tensors(
            op, device=device, dtype=dtype, requires_grad=False
        )
        self._test_reference_numerics(dtype, op, tensors)

    @suppress_warnings
    @ops(
        reference_filtered_ops,
        allowed_dtypes=floating_and_complex_types_and(torch.bfloat16, torch.half),
    )
    @slowTestIf(IS_WINDOWS)
    def test_reference_numerics_extremal(self, device, dtype, op):
        tensors = generate_elementwise_unary_extremal_value_tensors(
            op, device=device, dtype=dtype, requires_grad=False
        )
        self._test_reference_numerics(dtype, op, tensors)

    # Tests for testing (non)contiguity consistency
    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_contig_vs_every_other(self, device, dtype, op):
        contig = make_tensor(
            (1026,), device=device, dtype=dtype, low=op.domain[0], high=op.domain[1]
        )
        non_contig = contig[::2]

        self.assertTrue(contig.is_contiguous())
        self.assertFalse(non_contig.is_contiguous())

        torch_kwargs, _ = op.sample_kwargs(device, dtype, non_contig)
        expected = op(non_contig, **torch_kwargs)
        result = op(contig, **torch_kwargs)
        result = pytree.tree_map(lambda x: x[::2], result)
        self.assertEqual(result, expected)

    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_contig_vs_transposed(self, device, dtype, op):
        contig = make_tensor(
            (789, 357), device=device, dtype=dtype, low=op.domain[0], high=op.domain[1]
        )
        non_contig = contig.T

        self.assertTrue(contig.is_contiguous())
        self.assertFalse(non_contig.is_contiguous())

        torch_kwargs, _ = op.sample_kwargs(device, dtype, contig)
        expected = op(non_contig, **torch_kwargs)
        result = op(contig, **torch_kwargs)
        result = pytree.tree_map(lambda x: x.T, result)
        self.assertEqual(result, expected)

    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_non_contig(self, device, dtype, op):
        shapes = [(5, 7), (1024,)]
        for shape in shapes:
            contig = make_tensor(
                shape, dtype=dtype, device=device, low=op.domain[0], high=op.domain[1]
            )
            non_contig = torch.empty(shape + (2,), device=device, dtype=dtype)[..., 0]
            non_contig.copy_(contig)

            self.assertTrue(contig.is_contiguous())
            self.assertFalse(non_contig.is_contiguous())

            torch_kwargs, _ = op.sample_kwargs(device, dtype, contig)
            self.assertEqual(op(contig, **torch_kwargs), op(non_contig, **torch_kwargs))

    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_non_contig_index(self, device, dtype, op):
        contig = make_tensor(
            (2, 2, 1, 2),
            dtype=dtype,
            device=device,
            low=op.domain[0],
            high=op.domain[1],
        )
        non_contig = contig[:, 1, ...]
        contig = non_contig.contiguous()

        self.assertTrue(contig.is_contiguous())
        self.assertFalse(non_contig.is_contiguous())

        torch_kwargs, _ = op.sample_kwargs(device, dtype, contig)
        self.assertEqual(op(contig, **torch_kwargs), op(non_contig, **torch_kwargs))

    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_non_contig_expand(self, device, dtype, op):
        shapes = [(1, 3), (1, 7), (5, 7)]
        for shape in shapes:
            contig = make_tensor(
                shape, dtype=dtype, device=device, low=op.domain[0], high=op.domain[1]
            )
            non_contig = contig.clone().expand(3, -1, -1)

            self.assertTrue(contig.is_contiguous())
            self.assertFalse(non_contig.is_contiguous())

            torch_kwargs, _ = op.sample_kwargs(device, dtype, contig)
            contig = op(contig, **torch_kwargs)
            non_contig = op(non_contig, **torch_kwargs)
            for i in range(3):
                non_contig_i = pytree.tree_map(lambda x: x[i], non_contig)
                self.assertEqual(
                    contig, non_contig_i, msg="non-contiguous expand[" + str(i) + "]"
                )

    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_contig_size1(self, device, dtype, op):
        contig = make_tensor(
            (5, 100), dtype=dtype, device=device, low=op.domain[0], high=op.domain[1]
        )
        contig = contig[:1, :50]
        contig2 = torch.empty(contig.size(), device=device, dtype=dtype)
        contig2.copy_(contig)

        self.assertTrue(contig.is_contiguous())
        self.assertTrue(contig2.is_contiguous())

        torch_kwargs, _ = op.sample_kwargs(device, dtype, contig)
        self.assertEqual(op(contig, **torch_kwargs), op(contig2, **torch_kwargs))

    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_contig_size1_large_dim(self, device, dtype, op):
        contig = make_tensor(
            (5, 2, 3, 1, 4, 5, 3, 2, 1, 2, 3, 4),
            dtype=dtype,
            device=device,
            low=op.domain[0],
            high=op.domain[1],
        )
        contig = contig[:1, :, :, :, :, :, :, :, :, :, :, :]
        contig2 = torch.empty(contig.size(), device=device, dtype=dtype)
        contig2.copy_(contig)

        self.assertTrue(contig.is_contiguous())
        self.assertTrue(contig2.is_contiguous())

        torch_kwargs, _ = op.sample_kwargs(device, dtype, contig)
        self.assertEqual(op(contig, **torch_kwargs), op(contig2, **torch_kwargs))

    # Tests that computation on a multiple batches is the same as
    # per-batch computation.
    @ops(unary_ufuncs)
    @slowTestIf(IS_WINDOWS)
    def test_batch_vs_slicing(self, device, dtype, op):
        input = make_tensor(
            (1024, 512), dtype=dtype, device=device, low=op.domain[0], high=op.domain[1]
        )

        torch_kwargs, _ = op.sample_kwargs(device, dtype, input)
        actual = op(input, **torch_kwargs)

        all_outs = [op(slice, **torch_kwargs) for slice in input]
        if is_iterable_of_tensors(actual):
            expected = [
                torch.stack([out[i] for out in all_outs]) for i in range(len(actual))
            ]
        else:
            expected = torch.stack(all_outs)

        self.assertEqual(actual, expected)

    @dtypes(*all_types_and_complex_and(torch.bool, torch.half))
    def test_nan_to_num(self, device, dtype):
        for contiguous in [False, True]:
            x = make_tensor((64, 64), low=0.0, high=100.0, dtype=dtype, device=device)

            if dtype.is_floating_point:
                # Add extremal values.
                extremals = [float("nan"), float("inf"), -float("inf")]
                for idx, extremal in zip(torch.randint(0, 63, (3,)), extremals):
                    x[idx, :] = extremal

            if not contiguous:
                x = x.T

            # With args
            nan = random.random()
            posinf = random.random() * 5
            neginf = random.random() * 10

            self.compare_with_numpy(
                lambda x: x.nan_to_num(nan=nan, posinf=posinf),
                lambda x: np.nan_to_num(x, nan=nan, posinf=posinf),
                x,
            )
            self.compare_with_numpy(
                lambda x: x.nan_to_num(posinf=posinf, neginf=neginf),
                lambda x: np.nan_to_num(x, posinf=posinf, neginf=neginf),
                x,
            )

            # Out Variant
            out = torch.empty_like(x)
            result = torch.nan_to_num(x)
            torch.nan_to_num(x, out=out)
            self.assertEqual(result, out)

            result = torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)
            torch.nan_to_num(x, out=out, nan=nan, posinf=posinf, neginf=neginf)
            self.assertEqual(result, out)

    def test_nan_to_num_bfloat16(self, device):
        def test_dtype(fn, input, dtype):
            input = input.detach().clone().to(dtype=dtype).requires_grad_(True)
            input2 = input.detach().clone().float().requires_grad_(True)
            out = fn(input)
            out.sum().backward()
            out2 = fn(input2)
            out2.sum().backward()
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(input.grad.dtype, dtype)
            self.assertEqual(out, out2, exact_dtype=False)
            self.assertEqual(input.grad, input2.grad, exact_dtype=False)

        def func():
            return torch.nan_to_num

        shapes = [[1, 3, 6, 6], [1, 3, 6, 128], [1, 3, 256, 256]]
        for shape in shapes:
            x = torch.randn(shape, device=device)
            extremals = [float("nan"), float("inf"), -float("inf")]
            for id1, id2, extremal in zip(
                torch.randint(0, 2, (3,)), torch.randint(0, 5, (3,)), extremals
            ):
                x[0, id1, id2, :] = extremal
            test_dtype(func(), x, torch.bfloat16)

    @dtypes(torch.complex64, torch.complex128)
    def test_nan_to_num_complex(self, device, dtype):
        value_dtype = torch.tensor([], dtype=dtype).real.dtype

        def gen_tensor(a):
            return torch.view_as_complex(
                torch.tensor(a, dtype=value_dtype, device=device)
            )

        for extremal, kwarg_name in zip(
            ["nan", "inf", "-inf"], ["nan", "posinf", "neginf"]
        ):
            a = gen_tensor([123, float(extremal)])
            res = torch.nan_to_num(a, **{kwarg_name: 12})
            res_check = gen_tensor([123, 12])
            self.assertEqual(res, res_check)

            a = gen_tensor([float(extremal), 456])
            res = torch.nan_to_num(a, **{kwarg_name: 21})
            res_check = gen_tensor([21, 456])
            self.assertEqual(res, res_check)

    @dtypes(torch.float32)
    def test_round_decimals_rounding_boundaries(self, device, dtype):
        for decimals, values, expected in [
            (1, [0.25, 1.45], [0.2, 1.4]),
            (-2, [250.0, 1949.9999], [200.0, 1900.0]),
            (-1, [15.0, 1234.0], [20.0, 1230.0]),
        ]:
            x = torch.tensor(values, device=device, dtype=dtype)
            expected = torch.tensor(expected, device=device, dtype=dtype)
            self.assertEqual(torch.round(x, decimals=decimals), expected, atol=0, rtol=0)

    @dtypes(torch.cdouble)
    def test_complex_edge_values(self, device, dtype):
        # sqrt Test Reference: https://github.com/pytorch/pytorch/pull/47424
        x = torch.tensor(0.0 - 1.0e20j, dtype=dtype, device=device)
        self.compare_with_numpy(torch.sqrt, np.sqrt, x)
        # acos test reference: https://github.com/pytorch/pytorch/issues/42952
        if not (dtype == torch.cdouble and "cuda" in device):
            self.compare_with_numpy(torch.acos, np.arccos, x)

        x = torch.tensor(
            (-1.0e60 if dtype == torch.cdouble else -1.0e20) - 4988429.2j,
            dtype=dtype,
            device=device,
        )
        self.compare_with_numpy(torch.sqrt, np.sqrt, x)

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    def test_relu_signed_zero(self, device, dtype):
        x = torch.tensor([-0.0, 0.0], device=device, dtype=dtype)
        exp = torch.tensor([True, False], device=device)

        self.assertEqual(torch.signbit(torch.relu(x)), exp)
        self.assertEqual(torch.signbit(torch.nn.functional.relu(x)), exp)

        y = x.clone()
        y.relu_()
        self.assertEqual(torch.signbit(y), exp)

    @skipIfTorchDynamo("dynamo drops the sign of a -nan constant")
    @dtypes(torch.float16, torch.float32, torch.float64)
    def test_signbit_signed_nan(self, device, dtype):
        x = torch.tensor([-nan, nan], device=device, dtype=dtype)
        exp = torch.tensor([True, False], device=device)
        self.assertEqual(torch.signbit(x), exp)

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    def test_clamp_signed_zero(self, device, dtype):
        x = torch.tensor([-0.0, 0.0], device=device, dtype=dtype)
        exp = torch.signbit(x)

        for name, result in (
            ("clamp_min", torch.clamp_min(x, 0)),
            ("clamp_max", torch.clamp_max(x, 0)),
            ("clamp_min_kwarg", torch.clamp(x, min=0)),
            ("clamp_min_max_kwarg", torch.clamp(x, min=0, max=1))
        ):
            with self.subTest(op=name):
                self.assertEqual(torch.signbit(result), exp)

    @unittest.skipIf(not TEST_SCIPY, "Requires SciPy")
    @dtypes(torch.float, torch.double)
    def test_digamma_special(self, device, dtype):
        # Based on SciPy test for the following special values.
        # Reference:
        # https://github.com/scipy/scipy/blob/3a8a3a1d4657254a6611e77e9c28feafa26e6645/scipy/special/tests/test_digamma.py#L22
        euler = 0.57721566490153286
        dataset = [
            (0.0, -0.0),
            (1, -euler),
            (0.5, -2 * math.log(2) - euler),
            (1 / 3, -math.pi / (2 * math.sqrt(3)) - 3 * math.log(3) / 2 - euler),
            (1 / 4, -math.pi / 2 - 3 * math.log(2) - euler),
            (
                1 / 6,
                -math.pi * math.sqrt(3) / 2
                - 2 * math.log(2)
                - 3 * math.log(3) / 2
                - euler,
            ),
            (
                1 / 8,
                -math.pi / 2
                - 4 * math.log(2)
                - (math.pi + math.log(2 + math.sqrt(2)) - math.log(2 - math.sqrt(2)))
                / math.sqrt(2)
                - euler,
            ),
        ]
        x = torch.tensor(dataset, device=device, dtype=dtype)
        self.compare_with_numpy(torch.digamma, scipy.special.digamma, x)

    @unittest.skipIf(not TEST_SCIPY, "Requires SciPy")
    @dtypes(torch.float, torch.double)
    def test_digamma(self, device, dtype):
        # Tests pole behavior
        tensor = torch.tensor(
            [
                -0.999999994,
                -1.999999994,
                -2.0000000111,
                -100.99999994,
                0.000000111,
                -1931.99999994,
                -0.000000111,
                0,
                -0,
                -1,
                -2,
                -931,
            ],
            dtype=dtype,
            device=device,
        )
        self.compare_with_numpy(torch.digamma, scipy.special.digamma, tensor)

    @dtypes(*floating_types_and(torch.half))
    def test_frexp(self, device, dtype):
        input = make_tensor((50, 50), dtype=dtype, device=device)
        mantissa, exponent = torch.frexp(input)
        np_mantissa, np_exponent = np.frexp(input.cpu().numpy())

        self.assertEqual(mantissa, np_mantissa)
        self.assertEqual(exponent, np_exponent)

        # torch.frexp returns exponent in int32 to be compatible with np.frexp
        self.assertTrue(exponent.dtype == torch.int32)
        self.assertTrue(torch_to_numpy_dtype_dict[exponent.dtype] == np_exponent.dtype)

    @expectedFailureMPS  # iterates over float64/complex128, which MPS does not support
    def test_frexp_assert_raises(self, device):
        invalid_input_dtypes = integral_types_and(torch.bool) + complex_types()
        for dtype in invalid_input_dtypes:
            input = make_tensor((50, 50), dtype=dtype, device=device)
            with self.assertRaisesRegex(
                RuntimeError, r"torch\.frexp\(\) only supports floating-point dtypes"
            ):
                torch.frexp(input)

        for dtype in floating_types_and(torch.half):
            input = make_tensor((50, 50), dtype=dtype, device=device)

            dtypes = list(
                all_types_and_complex_and(torch.bool, torch.half, torch.bfloat16)
            )
            dtypes.remove(dtype)
            for mantissa_dtype in dtypes:
                mantissa = torch.empty_like(input, dtype=mantissa_dtype)
                exponent = torch.empty_like(input, dtype=torch.int)
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"torch\.frexp\(\) expects mantissa to have dtype .+ but got .+",
                ):
                    torch.frexp(input, out=(mantissa, exponent))

            dtypes.append(dtype)
            dtypes.remove(torch.int)
            for exponent_dtype in dtypes:
                mantissa = torch.empty_like(input)
                exponent = torch.empty_like(input, dtype=exponent_dtype)
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"torch\.frexp\(\) expects exponent to have int dtype but got .+",
                ):
                    torch.frexp(input, out=(mantissa, exponent))

    def test_polygamma_neg(self, device):
        with self.assertRaisesRegex(
            RuntimeError, r"polygamma\(n, x\) does not support negative n\."
        ):
            torch.polygamma(-1, torch.tensor([1.0, 2.0], device=device))

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    def test_angle_signed_zero(self, device, dtype):
        x = torch.tensor([-0.0, 0.0, -1.0, 1.0, nan], device=device, dtype=dtype)
        x_np = x.cpu().to(
            torch.float64 if dtype == torch.float64 else torch.float32
        ).numpy()

        actual = torch.angle(x)
        expected = torch.from_numpy(np.angle(x_np)).to(dtype)

        self.assertEqual(actual, expected)

    @dtypes(torch.complex64, torch.complex128)
    def test_abs_angle_complex_to_float(self, device, dtype):
        # Constructs random complex values
        from random import random

        random_vals = []
        for multiplier in (-1, 1, -10, 10, -100, 100):
            for _ in range(10):
                random_vals.append(
                    complex(random() * multiplier, random() * multiplier)
                )

        for vals in (random_vals, []):
            a = np.array(vals, dtype=torch_to_numpy_dtype_dict[dtype])
            t = torch.tensor(vals, device=device, dtype=dtype)

            for fn_name in ("abs", "angle"):
                torch_fn = getattr(torch, fn_name)
                np_fn = getattr(np, fn_name)

                # Tests function
                np_result = torch.from_numpy(np_fn(a))
                torch_result = torch_fn(t).cpu()
                self.assertEqual(np_result, torch_result, exact_dtype=True)

                # Tests float out
                float_dtype = (
                    torch.float32 if dtype is torch.complex64 else torch.float64
                )
                np_float_out = np_fn(a).astype(torch_to_numpy_dtype_dict[float_dtype])
                float_out = torch.empty_like(t, dtype=float_dtype)
                torch_fn(t, out=float_out)
                self.assertEqual(torch.from_numpy(np_float_out), float_out.cpu())

                # Tests float out (resized out)
                float_out = torch.empty(1, device=device, dtype=float_dtype)
                torch_fn(t, out=float_out)
                self.assertEqual(torch.from_numpy(np_float_out), float_out.cpu())

                # Tests complex out
                np_complex_out = np_fn(a).astype(torch_to_numpy_dtype_dict[dtype])
                complex_out = torch.empty_like(t)
                torch_fn(t, out=complex_out)
                self.assertEqual(torch.from_numpy(np_complex_out), complex_out.cpu())

                # Tests complex out (resized out)
                complex_out = torch.empty(0, device=device, dtype=dtype)
                torch_fn(t, out=complex_out)
                self.assertEqual(torch.from_numpy(np_complex_out), complex_out.cpu())

                # Tests long out behavior (expected failure)
                long_out = torch.empty(0, device=device, dtype=torch.long)
                with self.assertRaises(RuntimeError):
                    torch_fn(t, out=long_out)

                # Tests inplace
                if fn_name == "abs":
                    torch_inplace_method = getattr(torch.Tensor, fn_name + "_")
                    np_fn(a, out=a)
                    if dtype.is_complex:
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "In-place abs is not supported for complex tensors.",
                        ):
                            torch_inplace_method(t)
                        return
                    torch_inplace_method(t)
                    self.assertEqual(torch.from_numpy(a), t.cpu())

                # Note: angle does not have an in-place variant
                if fn_name == "angle":
                    with self.assertRaises(AttributeError):
                        torch_inplace_method = getattr(torch.Tensor, fn_name + "_")

    @dtypes(torch.complex64)
    def test_tan_complex_matches_numpy(self, device, dtype):
        # Focused accuracy check for complex tan against NumPy reference
        # Includes values near tan singularities on the real axis
        eps = 1e-3
        specials = torch.tensor(
            [
                math.pi / 2 - eps,
                math.pi / 2 + eps,
                -math.pi / 2 - eps,
                -math.pi / 2 + eps,
            ],
            device=device,
            dtype=torch.float32,
        )
        real = torch.randn(1024, device=device, dtype=torch.float32) * (2 * math.pi)
        imag = torch.randn(1024, device=device, dtype=torch.float32) * 5.0
        real = torch.cat([real, specials])
        imag = torch.cat(
            [
                imag,
                torch.linspace(
                    -3,
                    3,
                    steps=specials.numel(),
                    device=device,
                ),
            ]
        )
        z = torch.complex(real, imag).to(dtype)
        self.compare_with_numpy(torch.tan, np.tan, z)

    @dtypes(torch.complex64)
    def test_tanh_complex_matches_numpy(self, device, dtype):
        # Focused accuracy check for complex tanh against NumPy reference
        real = torch.randn(2048, device=device, dtype=torch.float32) * (2 * math.pi)
        imag = torch.randn(2048, device=device, dtype=torch.float32) * 5.0
        z = torch.complex(real, imag).to(dtype)
        self.compare_with_numpy(torch.tanh, np.tanh, z)

    def check_internal_mem_overlap(
        self, inplace_op, num_inputs, dtype, device, expected_failure=False
    ):
        if isinstance(inplace_op, str):
            inplace_op = getattr(torch.Tensor, inplace_op)
        input = torch.randn(1, dtype=dtype, device=device).expand(3, 3)
        inputs = [input] + [torch.randn_like(input) for i in range(num_inputs - 1)]
        if not expected_failure:
            with self.assertRaisesRegex(RuntimeError, "single memory location"):
                inplace_op(*inputs)
        else:
            with self.assertRaises(AssertionError):
                with self.assertRaisesRegex(RuntimeError, "single memory location"):
                    inplace_op(*inputs)

    def unary_check_input_output_mem_overlap(
        self, data, sz, op, expected_failure=False
    ):
        def _test(op, output, input):
            output_exp = torch.empty_like(output)
            op(input, out=output_exp)
            self.assertEqual(op(input, out=output), output_exp, msg=op.__name__)

        # output is identical to input:
        _test(op, output=data[0:sz], input=data[0:sz])
        # output and input are independent:
        _test(op, output=data[0:sz], input=data[sz : 2 * sz])
        # output partially overlaps with input:
        if not expected_failure:
            with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
                _test(op, data[0:sz], data[1 : sz + 1])
        else:
            with self.assertRaises(AssertionError):
                with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
                    _test(op, data[0:sz], data[1 : sz + 1])

    # https://github.com/pytorch/pytorch/issues/126474
    @xfailIfTorchDynamo
    @dtypes(torch.double)
    def test_unary_out_op_mem_overlap(self, device, dtype):
        sz = 3
        doubles = torch.randn(2 * sz, dtype=dtype, device=device)
        positives = torch.randint(1, 100, (2 * sz,), device=device).double()
        ints = torch.randint(-100, 100, (2 * sz,), device=device)
        unary_mem_overlap_cases = [
            ("abs", doubles, True, True),
            ("acos", doubles, True, True),
            ("asin", doubles, True, True),
            ("atan", doubles, True, True),
            ("acosh", doubles, True, True),
            ("asinh", doubles, True, True),
            ("atanh", doubles, True, True),
            ("bitwise_not", ints, True, True),
            ("ceil", doubles, True, True),
            ("cos", doubles, True, True),
            ("cosh", doubles, True, True),
            ("digamma", doubles, True, True),
            ("erf", doubles, True, True),
            ("erfc", doubles, True, True),
            ("erfinv", doubles, True, True),
            ("exp", doubles, True, True),
            ("exp2", doubles, True, True),
            ("expm1", doubles, True, True),
            ("floor", doubles, True, True),
            ("frac", doubles, True, True),
            ("i0", doubles, True, True),
            ("log", positives, True, True),
            ("log10", positives, True, True),
            ("log1p", positives, True, True),
            ("log2", positives, True, True),
            ("neg", doubles, True, True),
            ("reciprocal", doubles, True, True),
            ("round", doubles, True, True),
            ("rsqrt", positives, True, True),
            ("sin", doubles, True, True),
            ("sinh", doubles, True, True),
            ("sigmoid", doubles, True, True),
            ("logit", doubles, True, True),
            ("sqrt", doubles, True, True),
            ("tan", doubles, True, True),
            ("tanh", doubles, True, True),
            ("trunc", doubles, True, True),
        ]

        for (
            fn,
            inputs,
            has_input_output_mem_overlap_check,
            has_internal_mem_overlap_check,
        ) in unary_mem_overlap_cases:
            out_fn = getattr(torch, fn)
            in_fn = getattr(torch.Tensor, fn + "_")

            self.unary_check_input_output_mem_overlap(
                inputs,
                sz,
                out_fn,
                expected_failure=not has_input_output_mem_overlap_check,
            )

            self.check_internal_mem_overlap(
                in_fn,
                1,
                dtype,
                device,
                expected_failure=not has_internal_mem_overlap_check,
            )

    # TODO: opinfo hardshrink
    @dtypes(torch.float, torch.double, torch.bfloat16)
    def test_hardshrink(self, device, dtype):
        data = torch.tensor([1, 0.5, 0.3, 0.6], dtype=dtype, device=device).view(2, 2)
        self.assertEqual(
            torch.tensor([1, 0.5, 0, 0.6], dtype=dtype, device=device).view(2, 2),
            data.hardshrink(0.3),
        )
        self.assertEqual(
            torch.tensor([1, 0, 0, 0.6], dtype=dtype, device=device).view(2, 2),
            data.hardshrink(0.5),
        )

        # test default lambd=0.5
        self.assertEqual(data.hardshrink(), data.hardshrink(0.5))

        # test non-contiguous case
        self.assertEqual(
            torch.tensor([1, 0, 0.5, 0.6], dtype=dtype, device=device).view(2, 2),
            data.t().hardshrink(0.3),
        )

    @dtypes(torch.float, torch.double, torch.bfloat16)
    def test_hardshrink_edge_cases(self, device, dtype) -> None:
        def h(values, l_expected):
            for l, expected in l_expected.items():
                values_tensor = torch.tensor(
                    [float(v) for v in values], dtype=dtype, device=device
                )
                expected_tensor = torch.tensor(
                    [float(v) for v in expected], dtype=dtype, device=device
                )
                self.assertEqual(
                    expected_tensor == values_tensor.hardshrink(l),
                    torch.ones_like(values_tensor, dtype=torch.bool),
                )

        def test_helper(min, max):
            h(
                [0.0, min, -min, 0.1, -0.1, 1.0, -1.0, max, -max, inf, -inf],
                {
                    0.0: [0.0, min, -min, 0.1, -0.1, 1.0, -1.0, max, -max, inf, -inf],
                    min: [0.0, 0.0, 0.0, 0.1, -0.1, 1.0, -1.0, max, -max, inf, -inf],
                    0.1: [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, max, -max, inf, -inf],
                    1.0: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, max, -max, inf, -inf],
                    max: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, inf, -inf],
                    inf: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
            )

        test_helper(torch.finfo(dtype).tiny, torch.finfo(dtype).max)

    @slowTest
    @dtypes(torch.float)
    @unittest.skipIf(True, "Insufficient memory on linux.(2|4)xlarge")
    def test_exp_slow(self, device, dtype):
        # Test for https://github.com/pytorch/pytorch/issues/17271
        # This is pretty slow on my Macbook but it only takes a few
        # seconds on a beefy Xeon server
        a = torch.exp(torch.ones(2**31, dtype=dtype, device=device))
        b = torch.exp(torch.ones(1, dtype=dtype, device=device))
        self.assertEqual(a, b.expand(2**31))

    @precisionOverride(
        {torch.bfloat16: 1e-2, torch.float: 0.0002, torch.double: 0.0002}
    )
    @dtypes(torch.float, torch.double, torch.bfloat16)
    def test_hardswish(self, device, dtype):
        inputValues = [-1000, -4, -3, -2, 0, 2, 3, 4, 1000]
        expectedOutput = np.multiply(
            inputValues, np.minimum(np.maximum((np.add(inputValues, 3)), 0), 6) / 6.0
        )

        inputTensor = torch.tensor(inputValues, dtype=dtype, device=device)
        expectedOutputTensor = torch.tensor(expectedOutput, dtype=dtype, device=device)

        # normal
        self.assertEqual(
            torch.nn.functional.hardswish(inputTensor), expectedOutputTensor
        )

        # inplace
        inputTensorCpy = inputTensor.detach().clone()
        torch.nn.functional.hardswish(inputTensorCpy, inplace=True)
        self.assertEqual(inputTensorCpy, expectedOutputTensor)

    @precisionOverride(
        {torch.bfloat16: 1e-2, torch.float: 0.0002, torch.double: 0.0002}
    )
    @dtypes(torch.float, torch.double, torch.bfloat16)
    def test_hardsigmoid(self, device, dtype):
        inputValues = [-1000, -4, -3, -2, 0, 2, 3, 4, 1000]
        expectedOutput = np.minimum(np.maximum((np.add(inputValues, 3)), 0), 6) / 6.0

        inputTensor = torch.tensor(inputValues, dtype=dtype, device=device)

        # normal
        self.assertEqual(
            torch.nn.functional.hardsigmoid(inputTensor),
            torch.tensor(expectedOutput, dtype=dtype, device=device),
        )

        # inplace
        inputTensorCpy = inputTensor.detach().clone()
        self.assertEqual(
            torch.nn.functional.hardsigmoid(inputTensorCpy, inplace=True),
            torch.tensor(expectedOutput, dtype=dtype, device=device),
        )

    @precisionOverride(
        {torch.bfloat16: 1e-2, torch.float: 0.0002, torch.double: 0.0002}
    )
    @dtypes(torch.float, torch.double, torch.bfloat16)
    def test_hardsigmoid_backward(self, device, dtype):
        inputValues = [-3.0, 3.0, -2.0, 2.0, -6.0, 6.0]
        expectedValues = [0.0, 0.0, 1.0 / 6.0, 1.0 / 6.0, 0.0, 0.0]
        inputTensor = torch.tensor(
            inputValues, dtype=dtype, device=device
        ).requires_grad_()
        expetedTensor = torch.tensor(expectedValues, dtype=dtype, device=device)
        out = torch.nn.functional.hardsigmoid(inputTensor)
        out.backward(torch.ones_like(inputTensor))
        self.assertEqual(inputTensor.grad, expetedTensor)

    @parametrize("op", ["sigmoid", "tanh"])
    @dtypes(torch.half, torch.bfloat16)
    def test_activation_backward_reduced_precision(self, device, dtype, op):
        # Should be computed in float and rounded once. 1027 elements cover
        # the vectorized loop and the scalar tail.
        grad = torch.randn(1027, device=device).to(dtype)
        out = getattr(torch, op)(torch.randn(1027, device=device)).to(dtype)
        g, y = grad.float(), out.float()
        expected = g * (1 - y) * y if op == "sigmoid" else g * (1 - y * y)
        actual = getattr(torch.ops.aten, f"{op}_backward")(grad, out)
        self.assertEqual(actual, expected.to(dtype), atol=0, rtol=0)

    @dtypes(*floating_types())
    def test_tanh_backward_layout_invariance(self, device, dtype):
        # Contiguous vectorized, scalar tail, unaligned unrolled, and
        # non-contiguous paths should all produce bitwise-identical results.
        # Restricted to float32/float64: half/bf16 squares are exact in float
        # opmath (so FMA contraction cannot differ), and ROCm's strided vs
        # vectorized fp16 paths have a pre-existing 1-ULP difference.
        grad = torch.randn(32, 257, device=device, dtype=dtype)
        out = torch.tanh(torch.randn(32, 257, device=device, dtype=dtype))

        grad_nc, out_nc = grad[:, :256], out[:, :256]
        res_nc = torch.ops.aten.tanh_backward(grad_nc, out_nc)
        res_c = torch.ops.aten.tanh_backward(grad_nc.contiguous(), out_nc.contiguous())
        res_row = torch.ops.aten.tanh_backward(grad_nc[:1], out_nc[:1])
        self.assertEqual(res_nc, res_c, atol=0, rtol=0)
        self.assertEqual(res_nc[:1], res_row, atol=0, rtol=0)

        grad_1d = grad.reshape(-1)
        out_1d = out.reshape(-1)
        res_aligned = torch.ops.aten.tanh_backward(grad_1d, out_1d)
        res_unaligned = torch.ops.aten.tanh_backward(grad_1d[1:], out_1d[1:])
        self.assertEqual(res_unaligned, res_aligned[1:], atol=0, rtol=0)

    @skipIfNoSciPy
    @dtypes(torch.float, torch.double)
    def test_silu(self, device, dtype):
        input_np = np.random.randn(5, 8)
        special_input = [[-1000, -1, -0.1, 0, 0.5, 1, 2, 1000]]
        input_np = np.concatenate((input_np, special_input), axis=0).astype(
            torch_to_numpy_dtype_dict[dtype]
        )
        expected_output_np = input_np * scipy.special.expit(input_np)

        expected_output = torch.from_numpy(expected_output_np).to(device)
        expected_output_noncontig = expected_output.transpose(0, 1)

        atol = 1e-6
        rtol = 1e-6

        input = torch.from_numpy(input_np).clone().contiguous().to(device)
        self.assertEqual(
            torch.nn.functional.silu(input), expected_output, atol=atol, rtol=rtol
        )
        self.assertEqual(
            torch.nn.functional.silu(input, inplace=True),
            expected_output,
            atol=atol,
            rtol=rtol,
        )

        input = torch.from_numpy(input_np).clone().to(device)
        input_noncontig = input.transpose(0, 1)
        self.assertEqual(
            torch.nn.functional.silu(input_noncontig),
            expected_output_noncontig,
            atol=atol,
            rtol=rtol,
        )
        self.assertEqual(
            torch.nn.functional.silu(input_noncontig, inplace=True),
            expected_output_noncontig,
            atol=atol,
            rtol=rtol,
        )

    @dtypes(torch.complex64, torch.complex128)
    def test_silu_complex(self, device, dtype):
        atol = 1e-6
        rtol = 1e-6
        inp_outs = [
            (0.2 + 0.3j, 0.08775215595960617065 + 0.18024823069572448730j),
            (1e-19 + 1e-18j, 4.99999984132761269448e-20 + 5.00000022906852482872e-19j),
            (-1.0 + 2.0j, -0.78546208143234252930 + -0.44626939296722412109j),
            (0.0 + 0.5j, -0.06383547931909561157 + 0.25000000000000000000j),
            (2.0j, -1.55740761756896972656 + 0.99999988079071044922j),
        ]

        for inp, out in inp_outs:
            res = torch.nn.functional.silu(
                torch.tensor(inp, dtype=dtype, device=device)
            )
            self.assertFalse(torch.any(torch.isnan(res)))
            self.assertEqual(res.real, out.real, atol=atol, rtol=rtol)
            self.assertEqual(res.imag, out.imag, atol=atol, rtol=rtol)

        for inp, out in inp_outs:
            res = torch.nn.functional.silu(
                torch.tensor(inp, dtype=dtype, device=device), inplace=True
            )
            self.assertFalse(torch.any(torch.isnan(res)))
            self.assertEqual(res.real, out.real, atol=atol, rtol=rtol)
            self.assertEqual(res.imag, out.imag, atol=atol, rtol=rtol)

    # It is not obvious how to merge this into OpInfo because these inputs
    # succeed for gradcheck but are expected to fail for gradgradcheck
    @dtypes(torch.double)
    def test_sinc(self, device, dtype):
        # The derivative of sinc(x) at x=0 has to be special cased.
        # A naive computation will result in 0/0 -> NaN.
        # We also need to be careful when we are very close to 0, as the
        # derivative's denominator is squared, and there are some floats
        # that are positive and whose squares are zero.
        a = torch.tensor(
            [0.0, torch.finfo(torch.double).tiny, 1.0],
            dtype=dtype,
            requires_grad=True,
            device=device,
        )
        gradcheck(torch.sinc, a)

    # The order-1 Bessel gradients are indeterminate at x = 0 as written: 0/0 for
    # j1/i1 (limit 1/2) and (-inf) - (-inf) for y1 (limit +inf). OpInfo sample
    # generation does not reliably emit exact zeros, and y1's domain floors samples
    # away from 0, so these special-cased values are only covered here.
    # The half-precision counterpart lives in test_mps.py: only MPS has fp16/bf16
    # kernels for these forwards, and this class is not instantiated for MPS.
    @dtypes(torch.float32, torch.double)
    @parametrize(
        "name, expected",
        (
            ("bessel_j1", 0.5),
            ("modified_bessel_i1", 0.5),
            ("bessel_y1", float("inf")),
        ),
    )
    def test_bessel_zero_limit_gradient(self, device, dtype, name, expected):
        op = getattr(torch.special, name)
        x = torch.zeros(4, dtype=dtype, device=device, requires_grad=True)
        (grad,) = torch.autograd.grad(op(x).sum(), x)
        self.assertEqual(grad, torch.full_like(grad, expected))

    # The x = 0 special casing must not swallow NaN: a NaN input has to keep
    # producing a NaN gradient rather than the finite limit at the origin.
    @dtypes(torch.float32, torch.double)
    @parametrize(
        "name",
        ("bessel_j1", "modified_bessel_i1", "i1", "i1e"),
    )
    def test_bessel_nan_input_gradient(self, device, dtype, name):
        op = getattr(torch.special, name)
        x = torch.full((4,), float("nan"), dtype=dtype, device=device).requires_grad_()
        (grad,) = torch.autograd.grad(op(x).sum(), x)
        self.assertTrue(torch.isnan(grad).all())

    @skipIfNoSciPy
    @dtypes(torch.float, torch.double)
    def test_mish(self, device, dtype):
        input_np = np.random.randn(5, 8)
        special_input = [[-1000, -1, -0.1, 0, 0.5, 1, 2, 1000]]
        input_np = np.concatenate((input_np, special_input), axis=0).astype(
            torch_to_numpy_dtype_dict[dtype]
        )
        expected_output_np = input_np * np.tanh(np.log1p(np.exp(input_np)))

        expected_output = torch.from_numpy(expected_output_np).to(device)
        expected_output_noncontig = expected_output.transpose(0, 1)

        atol = 1e-6
        rtol = 1e-6

        input = torch.from_numpy(input_np).clone().contiguous().to(device)
        self.assertEqual(
            torch.nn.functional.mish(input), expected_output, atol=atol, rtol=rtol
        )
        self.assertEqual(
            torch.nn.functional.mish(input, inplace=True),
            expected_output,
            atol=atol,
            rtol=rtol,
        )

        input = torch.from_numpy(input_np).clone().to(device)
        input_noncontig = input.transpose(0, 1)
        self.assertEqual(
            torch.nn.functional.mish(input_noncontig),
            expected_output_noncontig,
            atol=atol,
            rtol=rtol,
        )
        self.assertEqual(
            torch.nn.functional.mish(input_noncontig, inplace=True),
            expected_output_noncontig,
            atol=atol,
            rtol=rtol,
        )

    @dtypes(torch.complex64, torch.complex128)
    @parametrize("x", [-3 / 32, -0.5, -(2.0**-61)])
    def test_log1p_complex_unit_circle(self, device, dtype, x):
        # Compute |1 + z|**2 - 1 exactly for the rounded input (#210513).
        z = torch.tensor(complex(x, math.sqrt(-x * (2 + x))), device=device, dtype=dtype)
        x, y = Fraction(x), Fraction(z.imag.item())
        r = x * (2 + x) + y * y
        expected = 0.5 * math.log1p(float(r))
        eps = torch.finfo(dtype).eps
        # The generic CPU implementation relies on the platform's complex log.
        atol = eps if self.device_type == "cpu" and not IS_MACOS else 0
        self.assertEqual(torch.log1p(z).real, expected, atol=atol, rtol=4 * eps)

    @dtypes(torch.complex64, torch.complex128)
    def test_log1p_complex_signed_zero(self, device, dtype):
        z = torch.tensor([complex(-0.0, 0.0), complex(-0.0, -0.0)], device=device, dtype=dtype)
        self.assertEqual(torch.view_as_real(torch.log1p(z)).signbit(), torch.view_as_real(z).signbit())

    @dtypes(torch.complex64, torch.complex128)
    def test_log1p_complex(self, device, dtype):
        # The output values here were obtained using arbitrary precision math (mpmath)
        # and double checked with WolframAlpha.
        # Not using numpy's log1p here because by the time of writing this,
        # np.log1p has precision problems for small complex input values, see here:
        # https://github.com/numpy/numpy/issues/22609
        inp_outs = [
            (0.2 + 0.3j, 0.21263386770217202 + 0.24497866312686414j),
            (1e-19 + 1e-18j, 1e-19 + 1e-18j),
            (1e-18 + 0.1j, 0.00497517 + 0.0996687j),
            (0.1 + 1e-18j, 0.0953102 + 9.090909090909090909e-19j),
            (0.5 + 0j, 0.40546510810816 + 0j),
            (0.0 + 0.5j, 0.111571776 + 0.463647609j),
            (2.0 + 1.0j, 1.151292546497023 + 0.3217505543966422j),
            (-1.0 + 2.0j, 0.6931471805599453 + 1.570796326794897j),
            (2.0j, 0.80471895621705014 + 1.1071487177940904j),
            (-2.0j, 0.80471895621705014 - 1.1071487177940904j),
        ]
        # test the extreme values
        if dtype == torch.complex128:
            inp_outs += [
                (-1 + 1e250j, 575.6462732485114 + 1.5707963267948966j),
                (1e250 + 1j, 575.6462732485114 + 1e-250j),
                (1e250 + 1e250j, 575.9928468387914 + 0.7853981633974483j),
                (1e-250 + 1e250j, 575.6462732485114 + 1.5707963267948966j),
                (1e-250 + 2e-250j, 1e-250 + 2e-250j),
                (1e250 + 1e-250j, 575.6462732485114 + 0.0j),
            ]
        elif dtype == torch.complex64:
            inp_outs += [
                (-1 + 1e30j, 69.07755278982137 + 1.5707963267948966j),
                (1e30 + 1j, 69.07755278982137 + 1e-30j),
                (1e30 + 1e30j, 69.42412638010134 + 0.7853981633974483j),
                (1e-30 + 1e30j, 69.07755278982137 + 1.5707963267948966j),
                (1e-30 + 2e-30j, 1e-30 + 2e-30j),
                (1e30 + 1e-30j, 69.07755278982137 + 0.0j),
            ]

        # test the log1p individually
        for inp, out in inp_outs:
            res = torch.log1p(torch.tensor(inp, dtype=dtype, device=device))
            self.assertFalse(torch.any(torch.isnan(res)))
            # setting up atol == 0.0 because some part has very small values
            self.assertEqual(res.real, out.real, atol=0.0, rtol=1e-6)
            self.assertEqual(res.imag, out.imag, atol=0.0, rtol=1e-6)

        # test the log1p in tensor
        inp_lst, out_lst = (list(elmt) for elmt in zip(*inp_outs))
        inp_tens = torch.tensor(inp_lst, dtype=dtype, device=device)
        out_tens = torch.tensor(out_lst, dtype=dtype, device=device)
        res_tens = torch.log1p(inp_tens)
        self.assertEqual(res_tens.real, out_tens.real, atol=0.0, rtol=1e-6)
        self.assertEqual(res_tens.imag, out_tens.imag, atol=0.0, rtol=1e-6)

    def _helper_test_igamma(self, loglo, loghi, device, dtype, torch_fcn, scipy_fcn):
        exp1 = 2.71828182846
        vec1 = torch.logspace(loglo, loghi, steps=500, base=exp1, dtype=torch.float64)
        vec1 = vec1.unsqueeze(-1).to(device=device, dtype=dtype)
        inputs = [
            (vec1, vec1.transpose(0, 1)),
            (vec1, vec1),  # for large number, it should approach 0.5
            (vec1, 0.5 * vec1),  # test for considerable ratio
            (vec1, 2.0 * vec1),
            (vec1[::2, :], vec1[::2, :]),  # contiguous/noncontiguous tests
            (vec1[::2, :], vec1[: vec1.shape[0] // 2, :]),
            (vec1[: vec1.shape[0] // 2, :], vec1[::2, :]),
        ]
        half_prec = dtype in [torch.bfloat16, torch.float16]
        for input0, input1 in inputs:
            actual = torch_fcn(input0, input1)
            if half_prec:
                input0 = input0.to(torch.float)
                input1 = input1.to(torch.float)
            expected = scipy_fcn(input0.cpu().numpy(), input1.cpu().numpy())
            expected = torch.from_numpy(expected).to(dtype)
            self.assertEqual(actual, expected)

    @dtypesIfCPU(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @dtypes(torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_igamma_common(self, device, dtype):
        # test igamma for reasonable range of values
        loglo = -4  # approx 0.018
        loghi = 4  # approx 54.6
        self._helper_test_igamma(
            loglo, loghi, device, dtype, torch.igamma, scipy.special.gammainc
        )

    @dtypesIfCPU(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @dtypes(torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_igammac_common(self, device, dtype):
        # test igammac for reasonable range of values
        loglo = -4  # approx 0.018
        loghi = 4  # approx 54.6
        self._helper_test_igamma(
            loglo, loghi, device, dtype, torch.igammac, scipy.special.gammaincc
        )

    @dtypesIfCPU(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @dtypes(torch.float32, torch.float64)
    def test_igamma_edge_cases(self, device, dtype):
        tkwargs = {"dtype": dtype, "device": device}
        infs = torch.zeros((3,), **tkwargs) + float("inf")
        zeros = torch.zeros((3,), **tkwargs)
        ones = torch.ones((3,), **tkwargs)
        zero_to_large = torch.tensor([0.0, 1.0, 1e3], **tkwargs)
        small_to_inf = torch.tensor([1e-3, 1.0, float("inf")], **tkwargs)
        nans = torch.zeros((3,), **tkwargs) + float("nan")
        inp_outs = [
            # (a    ,    x),       out
            ((zeros, small_to_inf), ones),
            ((small_to_inf, zeros), zeros),
            ((infs, zero_to_large), zeros),
            ((zero_to_large, infs), ones),
            ((zeros, zeros), nans),
            ((infs, infs), nans),
            ((-small_to_inf, small_to_inf), nans),
        ]
        for inputs, output in inp_outs:
            input0, input1 = inputs
            calc = torch.igamma(input0, input1)
            if torch.all(torch.isnan(output)):
                self.assertTrue(torch.all(torch.isnan(calc)))
            else:
                self.assertEqual(calc, output)

    @dtypesIfCPU(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @dtypes(torch.float32, torch.float64)
    def test_igammac_edge_cases(self, device, dtype):
        tkwargs = {"dtype": dtype, "device": device}
        infs = torch.zeros((3,), **tkwargs) + float("inf")
        zeros = torch.zeros((3,), **tkwargs)
        ones = torch.ones((3,), **tkwargs)
        zero_to_large = torch.tensor([0.0, 1.0, 1e3], **tkwargs)
        small_to_inf = torch.tensor([1e-3, 1.0, float("inf")], **tkwargs)
        nans = torch.zeros((3,), **tkwargs) + float("nan")
        inp_outs = [
            # (a    ,    x),       out
            ((zeros, small_to_inf), zeros),
            ((small_to_inf, zeros), ones),
            ((infs, zero_to_large), ones),
            ((zero_to_large, infs), zeros),
            ((zeros, zeros), nans),
            ((infs, infs), nans),
            ((-small_to_inf, small_to_inf), nans),
        ]
        for inputs, output in inp_outs:
            input0, input1 = inputs
            calc = torch.igammac(input0, input1)
            if torch.all(torch.isnan(output)):
                self.assertTrue(torch.all(torch.isnan(calc)))
            else:
                self.assertEqual(calc, output)

    def _i0_helper(self, t):
        # Test by comparing to scipy
        dtype = t.dtype
        actual = torch.i0(t)
        if dtype is torch.bfloat16:
            t = t.to(torch.float32)
        expected = scipy.special.i0(t.cpu().numpy())
        # Casting down for dtype float16 is required since scipy upcasts to float32
        if dtype is torch.bfloat16 or dtype is torch.float16:
            expected = torch.from_numpy(expected).to(dtype)
        self.assertEqual(actual, expected)

    def _i0_range_helper(self, range, device, dtype):
        # i0 tests are broken up by the domain for which the function does not overflow for each dtype
        # This is done to ensure that the function performs well across all possible input values, without worrying
        # about inf or nan possibilities
        for r in (range, -range):
            t = torch.rand(1000, device=device).to(dtype) * r
            self._i0_helper(t)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.bfloat16, torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_i0_range1(self, device, dtype):
        # This tests the domain for i0 for which float16 does not overflow
        # The domain is (-13.25, 13.25)
        self._i0_range_helper(13.25, device, dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.bfloat16, torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_i0_range2(self, device, dtype):
        # This tests the domain for i0 for which float32 and bfloat16 does not overflow
        # The domain is (-88.5, 88.5)
        self._i0_range_helper(88.5, device, dtype)

    @dtypes(torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_i0_range3(self, device, dtype):
        # This tests the domain for i0 for which float64 does not overflow
        # The domain is (-709.75, 709.75)
        self._i0_range_helper(709.75, device, dtype)

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.bfloat16, torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_i0_special(self, device, dtype):
        t = torch.tensor([], device=device, dtype=dtype)
        self._i0_helper(t)

        t = torch.tensor([inf, -inf, nan], device=device, dtype=dtype)
        self.assertTrue(torch.i0(t).isnan().all())

    @dtypesIfCUDA(*floating_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_types_and(torch.half, torch.bfloat16))
    @dtypes(torch.bfloat16, torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_special_i0_i1_vs_scipy(self, device, dtype):
        def check_equal(t, torch_fn, scipy_fn):
            # Test by comparing to scipy
            actual = torch_fn(t)
            if dtype is torch.bfloat16:
                t = t.to(torch.float32)
            expected = scipy_fn(t.cpu().numpy())

            # Casting down for dtype float16 is required since scipy upcasts to float32
            if dtype is torch.bfloat16 or dtype is torch.float16:
                expected = torch.from_numpy(expected).to(dtype)
            self.assertEqual(actual, expected)

        t = torch.tensor([], device=device, dtype=dtype)
        check_equal(t, torch.i0, scipy.special.i0)
        check_equal(t, torch.special.i0e, scipy.special.i0e)
        if dtype not in [torch.half, torch.bfloat16]:
            check_equal(t, torch.special.i1, scipy.special.i1)
            check_equal(t, torch.special.i1e, scipy.special.i1e)

        range = (-1e7, 1e7)
        if dtype == torch.half:
            range = (-65000, 65000)

        t = torch.linspace(*range, int(1e4), device=device, dtype=dtype)
        check_equal(t, torch.i0, scipy.special.i0)
        check_equal(t, torch.special.i0e, scipy.special.i0e)
        if dtype not in [torch.half, torch.bfloat16]:
            check_equal(t, torch.special.i1, scipy.special.i1)
            check_equal(t, torch.special.i1e, scipy.special.i1e)

        # NaN, inf, -inf are tested in reference_numerics tests.
        info = torch.finfo(dtype)
        min, max, eps, tiny = info.min, info.max, info.eps, info.tiny
        t = torch.tensor([min, max, eps, tiny], dtype=dtype, device=device)
        check_equal(t, torch.i0, scipy.special.i0)
        check_equal(t, torch.special.i0e, scipy.special.i0e)
        if dtype not in [torch.half, torch.bfloat16]:
            check_equal(t, torch.special.i1, scipy.special.i1)
            check_equal(t, torch.special.i1e, scipy.special.i1e)

    @dtypes(torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    def test_special_ndtr_vs_scipy(self, device, dtype):
        def check_equal(t):
            # Test by comparing to scipy
            actual = torch.special.ndtr(t)
            expected = scipy.special.ndtr(t.cpu().numpy())
            self.assertEqual(actual, expected)

        range = (-10, 10)
        t = torch.linspace(*range, 1, device=device, dtype=dtype)
        check_equal(t)

        # Skip testing NaN, inf, -inf since they are tested in reference_numerics tests.
        info = torch.finfo(dtype)
        min, max, eps, tiny = info.min, info.max, info.eps, info.tiny
        t = torch.tensor([min, max, eps, tiny], dtype=dtype, device=device)
        check_equal(t)

    @dtypes(torch.float32, torch.float64)
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    @expectedFailureMPS  # log_ndtr is not implemented on MPS
    def test_special_log_ndtr_vs_scipy(self, device, dtype):
        def check_equal(t):
            # Test by comparing with scipy
            actual = torch.special.log_ndtr(t)
            expected = scipy.special.log_ndtr(t.cpu().numpy())
            self.assertEqual(actual, expected)

        # Skip testing NaN, inf, -inf since they are tested in reference_numerics tests.
        info = torch.finfo(dtype)
        min, max, eps, tiny = info.min, info.max, info.eps, info.tiny
        t = torch.tensor([min, max, eps, tiny], dtype=dtype, device=device)
        check_equal(t)

    # TODO: allow large opinfo values to be opted-into via metadata
    @dtypes(torch.long)
    def test_abs_big_number(self, device, dtype):
        bignumber = 2**31 + 1
        res = torch.tensor([bignumber], device=device, dtype=dtype)
        self.assertGreater(res.abs()[0], 0)

    # TODO: add signed zero testing to opinfos
    @dtypes(torch.float, torch.double)
    def test_abs_signed_zero(self, device, dtype):
        # Both abs(0.0) and abs(-0.0) should result in 0.0
        size = 128 + 1  # pick a large enough number with remainder so that
        # both vectorized and nonvectorized op is tested
        inp = torch.zeros(size, device=device, dtype=dtype)
        inp[::2] = -0.0
        inp = inp.abs()
        for v in inp:
            self.assertGreater(math.copysign(1.0, v), 0.0)

    # TODO: update to compare against NumPy by rationalizing with OpInfo
    @onlyAccelerator
    @dtypes(torch.float, torch.double)
    def test_abs_zero(self, device, dtype):
        # Both abs(0.0) and abs(-0.0) should result in 0.0
        abs_zeros = torch.tensor([0.0, -0.0], device=device, dtype=dtype).abs().tolist()
        for num in abs_zeros:
            self.assertGreater(math.copysign(1.0, num), 0.0)

    @onlyAccelerator
    @dtypes(torch.bool, torch.int8)
    def test_narrow_dtypes(self, device, dtype):
        x_int = torch.randint(2, (8 * 1024,), device=device, dtype=torch.int)
        x = x_int.to(dtype)
        # check normal conversion
        self.assertEqual(x_int, x.int())
        x.fill_(0)
        self.assertEqual(x.sum(), 0)
        # test unaligned tensor with non-round number of elements
        x[1:4000].fill_(1)
        self.assertEqual(x.sum(), 3999)

    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16))
    def test_isposinf_isneginf_non_boolean_output(self, device, dtype):
        # test non-boolean tensors as the `out=` parameters
        # boolean outputs are tested in the above testcases
        vals = (float("inf"), -float("inf"), 1.2)
        t = torch.tensor(vals, device=device)
        for torch_op in (torch.isposinf, torch.isneginf):
            out = torch.empty_like(t, dtype=dtype)
            with self.assertRaisesRegex(
                RuntimeError, "does not support non-boolean outputs"
            ):
                torch_op(t, out=out)

    @dtypes(*float8_types_and(torch.float8_e8m0fnu))
    @dtypesIfMPS(torch.float8_e4m3fn)
    def test_isinf_isfinite_float8(self, device, dtype):
        # Float8_e5m2 is the only fp8 dtype that can encode infinity; for the
        # rest isinf is trivially false and isfinite reduces to "not NaN".
        vals = [1.0, inf, -inf, nan] if dtype is torch.float8_e5m2 else [1.0, nan]
        ref = torch.tensor(vals, device=device)
        t = ref.to(dtype)

        self.assertEqual(t.isinf(), ref.isinf())
        self.assertEqual(t.isfinite(), ref.isfinite())

    def test_nonzero_empty(self, device):
        def assert_tuple_empty(tup, dim):
            self.assertEqual(dim, len(tup))
            for t in tup:
                self.assertEqual(torch.Size([0]), t.shape)

        x = torch.randn(0, 2, 0, 5, 0, device=device)
        y = torch.nonzero(x)
        z = torch.nonzero(x, as_tuple=True)

        self.assertEqual(0, y.numel())
        self.assertEqual(torch.Size([0, 5]), y.shape)
        assert_tuple_empty(z, 5)

        x = torch.tensor(0.5, device=device)
        y = torch.nonzero(x)
        # nonzero with as_tuple returns a
        # tuple of len 1 for a zero-dim tensor.
        # This is done to match Numpy behavior.
        z = torch.nonzero(x, as_tuple=True)
        self.assertEqual(1, len(z))
        self.assertEqual(torch.zeros(1, dtype=torch.long), z[0])

        x = torch.zeros((), device=device)
        y = torch.nonzero(x)
        z = torch.nonzero(x, as_tuple=True)
        self.assertEqual(torch.Size([0, 0]), y.shape)
        self.assertEqual(1, len(z))
        self.assertEqual(torch.empty(0, dtype=torch.long), z[0])

    @onlyAccelerator
    @dtypes(torch.int8)
    @largeTensorTest("8GB")
    def test_nonzero_large(self, device, dtype):
        indices = (
            torch.tensor((0, 2, 3, 4, 6, 100, 103, 2**30, 2**31 - 3, 2**31 - 2)),
            torch.tensor((0, 1, 1, 1, 0, 1, 0, 1, 0, 0)),
        )

        x = torch.zeros(2**31 - 1, 2, device=device, dtype=dtype)
        x[indices[0], indices[1]] = 1
        y = torch.nonzero(x, as_tuple=True)
        self.assertEqual(y, indices)
        x = x.view(-1).fill_(0)
        indices = indices[0] * 2
        x[indices] = 1
        y = torch.nonzero(x)
        self.assertEqual(y.view(-1), indices)

    def test_nonzero_static(self, device):
        # invalid size
        with self.assertRaisesRegex(
            RuntimeError, "nonzero_static: 'size' must be an non-negative integer"
        ):
            torch.nonzero_static(torch.tensor([8], device=device), size=-2)

        with self.assertRaisesRegex(
            RuntimeError, "nonzero_static: 'size' must be an non-negative integer"
        ):
            torch.nonzero_static(
                torch.tensor([8], device=device),
                size=-2,
                out=torch.tensor(0, device=device),
            )

        # nonzero_static.out: out dtype mismatch
        input_tensor = torch.tensor([8], device=device)
        static_size = 1
        out_tensor = torch.empty(
            (static_size, input_tensor.dim()), dtype=torch.float, device=device
        )
        with self.assertRaisesRegex(
            RuntimeError, "nonzero_static: Expected out tensor to have scalar type Long"
        ):
            torch.nonzero_static(input_tensor, size=static_size, out=out_tensor)

        # nonzero_static.out: out resize (shrink)
        input_tensor = torch.tensor([8], device=device)
        static_size = 1
        out_tensor = torch.empty((10, 10, 10, 10), dtype=torch.long, device=device)
        ref = torch.tensor([[0]], device=device)
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size, out=out_tensor), ref
        )
        self.assertEqual(out_tensor, ref)

        # nonzero_static.out: out resize (enlarge)
        input_tensor = torch.tensor([8], device=device)
        static_size = 1
        out_tensor = torch.empty((0), dtype=torch.long, device=device)
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size, out=out_tensor), ref
        )
        self.assertEqual(out_tensor, ref)

        # 0 rank
        input_tensor = torch.tensor(6, device=device)
        static_size = 2
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size),
            torch.empty(
                (static_size, input_tensor.dim()), device=device, dtype=torch.long
            ),
        )

        # 0 size
        input_tensor = torch.tensor([[[1]]], device=device)
        static_size = 0
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size),
            torch.empty(
                (static_size, input_tensor.dim()), device=device, dtype=torch.long
            ),
        )

        # empty input
        # https://github.com/pytorch/pytorch/issues/162473
        input_tensor = torch.tensor([], device=device)
        static_size = 1
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size),
            torch.tensor([[-1]], device=device),
        )

        # 1D input
        input_tensor = torch.tensor([0, 8], device=device)
        static_size = 1
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size),
            torch.tensor([[1]], device=device),
        )

        input_tensor = torch.tensor([8, 0], device=device)
        static_size = 2
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size),
            torch.tensor(
                [[0], [-1]], device=device
            ),  # padded with default fill_value "-1"
        )

        # 2D input
        input_tensor = torch.tensor([[1.2, 0], [3.4, 5.6]], device=device)
        static_size = 5
        fill_value = -100
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size, fill_value=fill_value),
            torch.tensor(
                [
                    [0, 0],
                    [1, 0],
                    [1, 1],
                    [fill_value, fill_value],
                    [fill_value, fill_value],
                ],
                device=device,
            ),
        )
        input_tensor = torch.tensor([[1.2, 0], [3.4, 5.6]], device=device)
        static_size = 2
        fill_value = -100
        self.assertEqual(
            torch.nonzero_static(input_tensor, size=static_size, fill_value=fill_value),
            torch.tensor([[0, 0], [1, 0]], device=device),
        )

        # 3D input
        input_tensor = torch.tensor(
            [[[0, 0], [0, -3]], [[0, 0], [5, 0]]], device=device
        )
        static_size = 4
        fill_value = -999
        self.assertEqual(
            torch.nonzero_static(
                input_tensor,
                size=static_size,
                fill_value=fill_value,
            ),
            torch.tensor(
                [
                    [0, 1, 1],
                    [1, 1, 0],
                    [fill_value, fill_value, fill_value],
                    [fill_value, fill_value, fill_value],
                ],
                device=device,
            ),
        )

    # TODO: rationalize with exp OpInfo

    @dtypes(*floating_and_complex_types_and(torch.bfloat16))
    @dtypesIfCUDA(*floating_and_complex_types_and(torch.half, torch.bfloat16))
    @dtypesIfXPU(*floating_and_complex_types_and(torch.half, torch.bfloat16))
    @expectedFailureMPSComplex  # exp(inf+infj) is nan+nanj instead of inf+nanj
    def test_exp(self, device, dtype):
        for v in (2, -2) + ((1j, 1 + 1j) if dtype.is_complex else ()):
            a = (
                torch.tensor(v, dtype=dtype, device=device)
                * torch.arange(18, device=device)
                / 3
                * math.pi
            )
            a = a.to(dtype)
            # bfloat16 overflows
            if dtype == torch.bfloat16:
                return
            self.compare_with_numpy(torch.exp, np.exp, a)

            if dtype.is_complex:
                inf_real_zero_imag_in = torch.tensor(
                    complex(float("inf"), 0), device=device, dtype=dtype
                )
                inf_real_zero_imag_out = torch.exp(inf_real_zero_imag_in).item()
                self.assertTrue(math.isinf(inf_real_zero_imag_out.real))
                if self.device_type == "cpu":
                    pass
                    # These are commented out because it cannot be consistently reproduced.
                    # This is incorrect. It should be zero. Need fix!
                    # https://github.com/pytorch/pytorch/issues/40590
                    # self.assertNotEqual(inf_real_zero_imag_out.imag, 0)
                    # This is incorrect. They should equal. Need fix!
                    # https://github.com/pytorch/pytorch/issues/40590
                    # with self.assertRaises(AssertionError):
                    #     self.compare_with_numpy(torch.exp, np.exp, inf_real_zero_imag_in)
                else:
                    self.assertEqual(inf_real_zero_imag_out.imag, 0, atol=0, rtol=0)
                    self.compare_with_numpy(torch.exp, np.exp, inf_real_zero_imag_in)

                zero_real_inf_imag_in = torch.tensor(
                    complex(0, float("inf")), device=device, dtype=dtype
                )
                zero_real_inf_imag_out = torch.exp(zero_real_inf_imag_in).item()
                self.assertTrue(math.isnan(zero_real_inf_imag_out.real))
                self.assertTrue(math.isnan(zero_real_inf_imag_out.imag))
                # Ensure we are notified when NumPy changes its behavior
                self.compare_with_numpy(torch.exp, np.exp, zero_real_inf_imag_in)

                inf_real_imag_in = torch.tensor(
                    complex(float("inf"), float("inf")), device=device, dtype=dtype
                )
                inf_real_imag_out = torch.exp(inf_real_imag_in).item()
                if self.device_type == "cpu":
                    pass
                    # This is incorrect. Need fix! https://github.com/pytorch/pytorch/issues/40590
                    # This is commented out because it cannot be consistently reproduced.
                    # with self.assertRaises(AssertionError):
                    #     self.compare_with_numpy(torch.exp, np.exp, inf_real_imag_in)
                else:
                    self.assertTrue(math.isinf(inf_real_imag_out.real))
                    self.assertTrue(math.isnan(inf_real_imag_out.imag))
                    self.compare_with_numpy(torch.exp, np.exp, inf_real_imag_in)

                inf_real_nan_imag_in = torch.tensor(
                    complex(float("inf"), float("nan")), device=device, dtype=dtype
                )
                inf_real_nan_imag_out = torch.exp(inf_real_nan_imag_in).item()
                if self.device_type == "cpu":
                    pass
                    # This is incorrect. It should be inf. Need fix! https://github.com/pytorch/pytorch/issues/40590
                    # This is commented out because it cannot be consistently reproduced.
                    # with self.assertRaises(AssertionError):
                    #     self.compare_with_numpy(torch.exp, np.exp, inf_real_nan_imag_in)
                else:
                    self.assertTrue(math.isinf(inf_real_nan_imag_out.real))
                    self.assertTrue(math.isnan(inf_real_nan_imag_out.imag))
                    self.compare_with_numpy(torch.exp, np.exp, inf_real_nan_imag_in)

                nan_real_inf_imag_in = torch.tensor(
                    complex(float("nan"), float("inf")), device=device, dtype=dtype
                )
                nan_real_inf_imag_out = torch.exp(nan_real_inf_imag_in).item()
                self.assertTrue(math.isnan(nan_real_inf_imag_out.real))
                self.assertTrue(math.isnan(nan_real_inf_imag_out.imag))
                # Ensure we are notified when NumPy changes its behavior
                self.compare_with_numpy(torch.exp, np.exp, nan_real_inf_imag_in)

    # test for issue #161871 where mvlgamma_ should handle integer input gracefully
    # with a clear error message on all architectures (not crash with FPE on x86)

    @dtypes(torch.int32, torch.int64)
    def test_mvlgamma_inplace_integer_error(self, device, dtype):
        tensor = torch.randint(low=1, high=10, size=(5,), device=device, dtype=dtype)

        with self.assertRaisesRegex(
            RuntimeError,
            r"result type .* can't be cast to the desired output type"
        ):
            tensor.mvlgamma_(2)

    @dtypes(torch.int32, torch.int64)
    def test_mvlgamma_integer_promotion(self, device, dtype):
        tensor = torch.tensor([5, 6, 7], device=device, dtype=dtype)
        result = torch.mvlgamma(tensor, 2)

        self.assertTrue(result.dtype.is_floating_point)
        self.assertTrue(torch.all(torch.isfinite(result)))

    @skipIfNoSciPy
    @dtypes(torch.float32, torch.float64)
    @parametrize("stride", (1, 2))
    def test_erfinv_near_endpoints(self, device, dtype, stride):
        bits = 24 if dtype == torch.float32 else 53
        values = [1 - 2.0**-k for k in range(2, bits + 1)]
        values += [-x for x in values]
        x = torch.empty(len(values) * stride, device=device, dtype=dtype)[::stride]
        x.copy_(torch.tensor(values, device=device, dtype=dtype))
        expected = torch.from_numpy(scipy.special.erfinv(x.cpu().numpy()))
        self.assertEqual(torch.special.erfinv(x), expected, atol=0, rtol=4 * torch.finfo(dtype).eps)

    @skipIfNoSciPy
    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_erf_small_values(self, device, dtype):
        max_k = -int(math.log2(torch.finfo(dtype).tiny))
        values = [m * 2.0**-k for k in range(5, max_k + 1) for m in (1, 1.25, 1.5, 1.75)]
        # Up to the 0.1 switch to the Abramowitz-Stegun branch.
        below_switch = torch.nextafter(torch.tensor(0.1), torch.tensor(0.0)).item()
        values += [0.0625, 0.078125, 0.09375, below_switch]
        x = torch.tensor(values + [-v for v in values] + [-0.0], dtype=dtype)
        expected = torch.from_numpy(scipy.special.erf(x.double().numpy())).to(dtype)
        actual = torch.erf(x.to(device))
        self.assertEqual(actual, expected, atol=0, rtol=2 * torch.finfo(dtype).eps)
        self.assertEqual(actual.signbit().cpu(), x.signbit())


def _polygamma_inf_parity(x, order):
    return [math.inf, math.inf] if order % 2 else [-math.inf, math.inf]


def _polygamma_half_integer_neighbors(points):
    def inputs(dtype, device):
        x = torch.tensor(points, device=device, dtype=dtype)
        below = torch.nextafter(x, torch.full_like(x, -math.inf))
        above = torch.nextafter(x, torch.full_like(x, math.inf))
        return torch.cat((below, above))

    return inputs


def _polygamma_rtol(float32, float64):
    return lambda dtype: float32 if dtype == torch.float32 else float64


def _polygamma_two_eps(dtype):
    return 2 * torch.finfo(dtype).eps


_POLYGAMMA_GAMMA_OVERFLOW = {
    40: [-8327848.721661187, -1.0456275197134683e-38, -6.534094169482355e-99],
    60: [-8.345955089401754e20, -5.074489050284016e-47, -2.5143328721589466e-137],
    100: [-9.333237300479084e56, -1.729482540444945e-55, -5.419983498754258e-206],
    200: [-7.886578711401554e173, -1.289428502515622e-49, -0.0],
}
_POLYGAMMA_NEAR_HALF_INTEGER = {
    (torch.float32, 2): [-0.8288081723144936, -0.0015473789916810635, -12.823114532658765, -0.8287908801942379, 0.0014253105417598986, 12.823114532656946],
    (torch.float32, 4): [-3.475166016430169, -0.1173571018354836, -1072.561971129474, -3.4737917317858114, 0.11735705713427359, 1072.561971129474],
    (torch.float64, 2): [-0.8287966442343415, -6.103422772911467e-05, -2.268073085788694e-08, -0.8287966442343092, -6.103422219204894e-05, 2.2678911868483397e-08],
    (torch.float64, 4): [-3.474249826668932, -2.2569199601860484e-08, -1.7907269179361025e-06, -3.4742498266663717, -2.2132010412911263e-08, 1.7907269179361025e-06],
}

# (name, dtypes, order, x, expected, rtol, check_signbit). x is a value list/scalar or
# x(dtype, device); expected is a value list/scalar or expected(x, order) (values or tensor);
# rtol is a float or rtol(dtype). Comparisons use atol=0.
_POLYGAMMA_CASES = [
    ("reflected_coordinate_precision", (torch.float32,), 22802602, -8388607.5, -0.0014508652966469526, 1e-5, False),
    ("reflected_coordinate_double_precision", (torch.float64,), 12242053029736148, -4503599627370495.5, -6.526404762613034e-8, 1e-12, False),
    ("int64_order_precision", (torch.bfloat16, torch.float32, torch.float64), 3133965575612453543, 1152921504606846976.0, 5.721986471507503e-9, _polygamma_two_eps, False),
    *(
        (f"integer_order_parity_order_{order}", (torch.float16, torch.bfloat16, torch.float32, torch.float64), order, [-1.75, -1.25], _polygamma_inf_parity, 0, False)
        for order in (256, 2048, 16777216, 9223372036854775806, 9223372036854775807)
    ),
    *(
        (f"int64_order_finite_order_{order}", (torch.float64,), order, x, expected, 1e-12, False)
        for order, x, expected in (
            (2147483648, 790015084.3510504, -0.0001574225751854272),
            (4294967296, 1580030168.7021008, -0.0001113145623444198),
            (9007199254740992, 3313563428353948.0, -5.669937532338715e-8),
            (9223372036854775807, 3.393088950634443e18, 4.127275873978224e-145),
        )
    ),
    *(
        (f"near_negative_half_integer_order_{order}", (torch.float32, torch.float64), order, _polygamma_half_integer_neighbors([-0.5, -127.5, -1048575.5]),
         lambda x, order: _POLYGAMMA_NEAR_HALF_INTEGER[x.dtype, order], _polygamma_rtol(1e-5, 1e-12), False)
        for order in (2, 4)
    ),
    *(
        (f"large_order_finite_double_order_{order}", (torch.float64,), order, x, expected, 1e-12, False)
        for order, x, expected in (
            (1000, 367.87944117144235, -0.2307353336857205432384),
            (10000, 3678.7944117144234, -0.07295250225765654676302),
            (1000000, 367879.44117144233, -0.007295113595951233267297),
            (1000000000, 367879441.17144233, -0.0002306916987383346168118),
        )
    ),
    *(
        (f"large_order_finite_order_{order}", (torch.float32,), order, x, expected, 1e-5, False)
        for order, x, expected in (
            (1000, 367.87945556640625, -0.2307262980),
            (10000, 3678.79443359375, -0.07294816325),
            (1000000, 367879.4375, -0.007368283509493551),
        )
    ),
    *(
        (f"negative_half_integer_low_precision_order_{order}", (torch.float16, torch.bfloat16), order, [-63.5, -127.5], expected, _polygamma_two_eps, True)
        for order, expected in ((4, [-3.5755513082649705e-7, -2.2350605007385875e-8]), (40, [-1.1354636749779649e-26, -1.0456275197134683e-38]))
    ),
    # The reflection term vanishes for even orders at half-integers.
    *(
        (f"negative_half_integer_order_{order}", (torch.float32, torch.float64), order, [-127.5, -4095.5, -1048575.5],
         lambda x, order: torch.polygamma(order, 1 - x), _polygamma_rtol(1e-5, 1e-12), False)
        for order in (2, 4)
    ),
    *(
        (f"negative_large_order_infinity_order_{order}", (torch.float32,), order, [-127.75, -127.25], _polygamma_inf_parity, 0, False)
        for order in (39, 40, 128)
    ),
    *(
        (f"gamma_overflow_order_{order}_negative_{negative}", (torch.float32, torch.float64), order,
         [-127.5, -4095.5] if negative else [10.0, 128.5, 4096.5],
         expected[1:] if negative else expected, _polygamma_rtol(1e-4, 1e-12), True)
        for order, expected in _POLYGAMMA_GAMMA_OVERFLOW.items()
        for negative in (False, True)
    ),
]


class TestNativePolygammaNumerics(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "case",
        [
            subtest((case, dtype), name=f"{case[0]}_{dtype_name(dtype)}")
            for case in _POLYGAMMA_CASES
            for dtype in case[1]
        ],
    )
    def test_polygamma(self, device, case):
        (_, _, order, x, expected, rtol, check_signbit), dtype = case
        x = x(dtype, device) if callable(x) else torch.tensor(x, device=device, dtype=dtype)
        if callable(expected):
            expected = expected(x, order)
        expected = torch.as_tensor(expected, device=device, dtype=dtype)
        actual = torch.polygamma(order, x)
        self.assertEqual(actual, expected, atol=0, rtol=rtol(dtype) if callable(rtol) else rtol)
        if check_signbit:
            self.assertEqual(actual.signbit(), expected.signbit())


class TestUnaryUfuncsCpuOnly(TestCase):
    hw_classification = HardwareClassification.CPU

    def test_op_invert(self, device):
        res = 0xFFFF - torch.arange(127, dtype=torch.int8)
        for dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            a = torch.arange(127, dtype=dtype)
            self.assertEqual(res.to(dtype), ~a)

        self.assertEqual(torch.tensor([True, False]), ~torch.tensor([False, True]))

        # test exceptions
        for dtype in (torch.half, torch.float, torch.double):
            a = torch.zeros(10, dtype=dtype)
            with self.assertRaises(TypeError):
                ~a

    @dtypes(*get_all_math_dtypes("cpu"))
    def test_threshold(self, device, dtype):
        if dtype != torch.uint8 and dtype != torch.float16 and not dtype.is_complex:
            # 100 is wide enough to use AVX2 instructions for all types
            x = (
                torch.randn(100, dtype=torch.float, device=device)
                .sign()
                .to(dtype=dtype)
            )
            y = torch.threshold(x, 0, 0)
            self.assertTrue(y.le(0).any())

    # Regression for https://github.com/pytorch/pytorch/issues/177839:
    # when eps > 0.5 the scalar kernel clamps via `x < eps ? eps : ...` (so
    # the lower bound wins over the upper bound when eps > 1 - eps), and the
    # vectorized kernel must match.
    @dtypes(torch.float32, torch.float64, torch.float16, torch.bfloat16)
    @parametrize("eps", [0.49, 0.51, 0.6, 0.9])
    @parametrize("shape", [(2, 16), (4, 32), (8, 64)])
    def test_logit_vectorized_matches_scalar(self, device, dtype, eps, shape):
        torch.manual_seed(0)
        # Slice from a wider tensor so the result is non-contiguous and
        # bypasses the contiguous MKL fast-path — ensures the vectorized
        # kernel we patched is actually exercised on MKL-enabled builds.
        rows, cols = shape
        t = torch.rand((rows, cols + 2), dtype=dtype, device=device) * 2 - 0.5
        x = t[:, :cols]
        self.assertFalse(x.is_contiguous())
        got = torch.special.logit(x, eps=eps)
        # Reference: apply the scalar kernel elementwise against a single-
        # lane tensor of the same dtype. cpu_kernel_vec falls back to its
        # scalar lambda for lengths below `Vectorized::size()`, so this
        # always hits the scalar path and gives a bit-exact ground truth.
        ref = torch.empty_like(x)
        x_flat = x.reshape(-1)
        ref_flat = ref.reshape(-1)
        for i in range(x_flat.numel()):
            ref_flat[i] = torch.special.logit(x_flat[i : i + 1], eps=eps)
        self.assertEqual(got, ref)


class TestUnaryUfuncsDeviceType(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_nonzero_static_large(self, device):
        # large enough to have multiple iters per SM even on H100
        # with 132 sms
        size_inp = 1024 * 16 * 132 + 1024 * 16
        x = torch.zeros(size_inp, device=device)
        # unique indices
        indices = torch.randperm(size_inp, device=device)[: size_inp // 2]
        sorted, _ = torch.sort(indices)
        x[sorted] = 1
        res = torch.nonzero_static(x, size=size_inp // 2).view(-1)
        self.assertEqual(res, sorted)
        # no oob writes
        out = torch.full((size_inp,), 10, device=device, dtype=torch.int64)
        res = torch.nonzero_static(x, size=size_inp // 4, out=out[: size_inp // 2])
        self.assertEqual(out[: size_inp // 4], sorted[: size_inp // 4])
        self.assertEqual(
            out[size_inp // 4 :],
            torch.tensor(10, device=device).expand_as(out[size_inp // 4 :]),
        )
        # correct fill for 2d
        x = x.view(2, size_inp // 2)
        ref = x.nonzero()
        res = x.nonzero_static(size=size_inp // 2 + 2)
        self.assertEqual(res.shape, [size_inp // 2 + 2, 2])
        self.assertEqual(ref, res[: size_inp // 2])
        self.assertEqual(
            res[size_inp // 2 :],
            torch.tensor(-1, device=device).expand_as(res[size_inp // 2 :]),
        )

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_fp8_e4m3fn_conversion_subnormals(self, device, dtype):
        # Regression test for ptxas codegen bug on sm_100 where FADD in the
        # subnormal conversion path gets wrong source register for odd elements
        # in the 8-wide unrolled vectorized_elementwise_kernel.
        # e4m3fn subnormals: |x| < 2^-6
        torch.manual_seed(0)
        N = 2**20
        x = (torch.randn(N, dtype=dtype, device=device) * 1e-3).clamp(-448, 448)
        y = x.to(torch.float8_e4m3fn)
        ref = x.cpu().float().to(torch.float8_e4m3fn)
        self.assertEqual(y.cpu().view(torch.uint8), ref.view(torch.uint8))

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_fp8_e5m2_conversion_subnormals(self, device, dtype):
        # Same regression test for e5m2.
        # e5m2 subnormals: |x| < 2^-14
        torch.manual_seed(0)
        N = 2**20
        x = (torch.randn(N, dtype=dtype, device=device) * 1e-4).clamp(-57344, 57344)
        y = x.to(torch.float8_e5m2)
        ref = x.cpu().float().to(torch.float8_e5m2)
        self.assertEqual(y.cpu().view(torch.uint8), ref.view(torch.uint8))


instantiate_device_type_tests(TestUnaryUfuncs, globals(), allow_mps=True, allow_xpu=True)
instantiate_device_type_tests(TestNativePolygammaNumerics, globals(), except_for=("mps", "xpu"))
instantiate_device_type_tests(TestUnaryUfuncsCpuOnly , globals(), only_for="cpu")
instantiate_device_type_tests(TestUnaryUfuncsDeviceType, globals(), except_for=("cpu",), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
