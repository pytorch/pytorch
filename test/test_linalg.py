# Owner(s): ["module: linear algebra"]
# ruff: noqa: F841

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch._library._out_variant import check_out_variant
from torch._subclasses.fake_tensor import FakeTensorMode
import numpy as np

import os
import unittest
from unittest import mock
import itertools
import warnings
import math
from math import inf, nan, isnan
import re
import random
import tempfile
from random import randrange
from itertools import product
from functools import reduce, partial
from torch._prims_common import DimsType
from packaging import version
from torch.testing._internal.common_device_type import (
    tol,
    toleranceOverride
)

from torch.testing._internal.common_utils import \
    (TestCase, run_tests, TEST_SCIPY, IS_MACOS, IS_WINDOWS, slowTest,
     TEST_WITH_ROCM, IS_FBCODE, IS_REMOTE_GPU, iter_indices,
     make_fullrank_matrices_with_distinct_singular_values,
     freeze_rng_state, IS_SANDCASTLE, TEST_OPT_EINSUM, isRocmArchAnyOf, parametrize, subtest, skipIfTorchDynamo,
     skipIfRocmArch, skipIfRocmVersionInRange, setBlasBackendsToDefaultFinally, setLinalgBackendsToDefaultFinally, serialTest, skipIfRocm,
     skipIfNoLapack,
     MI200_ARCH, MI300_ARCH, MI350_ARCH, NAVI_ARCH,
     skipIfNoNvmath, _restore_fp32_precision, _snapshot_fp32_precision, DeterministicGuard)
from torch.testing._internal.common_device_type import \
    (instantiate_device_type_tests, dtypes, has_cusolver, onlyCPU, skipCPUIfNoLapack, precisionOverride,
     expectedFailure, expectedFailureXPU, skipCUDAIf,
     skipCUDAIfNoCusolver, dtypesIfCPU, dtypesIfCUDA,
     onlyCUDA, onlyAccelerator, skipMeta, skipXLA, skipCUDAIfNotRocm, skipCUDAIfRocm, dtypesIfMPS, largeTensorTest,
     e4m3_type, e5m2_type, largeMPSBufferTest, preserves_device_selection)
from torch.testing import make_tensor
from torch.testing._internal.common_dtype import (
    all_types, all_types_and_complex_and, floating_and_complex_types, integral_types,
    floating_and_complex_types_and, floating_types_and, complex_types,
)
from torch.testing._internal.common_cuda import BF16X9_SUPPORTED, CDNA2OrLater, RDNA3OrLater, IS_SM90, PLATFORM_SUPPORTS_BF16, SM90OrLater, tf32_enabled, tf32_on_and_off, \
    _get_magma_version, _get_torch_cuda_version, TEST_MULTIGPU, PLATFORM_SUPPORTS_FP8, PLATFORM_SUPPORTS_MX_GEMM, blas_library_context, ROCM_VERSION, \
    PLATFORM_SUPPORTS_CUBLASLT_GROUPED_GEMM, gcn_arch_matches
from torch.testing._internal.common_quantization import _group_quantize_tensor, _dynamically_quantize_per_channel, \
    _group_quantize_tensor_symmetric
from torch.testing._internal.common_mkldnn import reduced_f32_on_and_off
from torch.distributions.binomial import Binomial
import torch.backends.opt_einsum as opt_einsum
import operator
import contextlib
from torch.testing._internal.common_utils import (
    decorateIf,
    IS_LINUX,
    TEST_WITH_SLOW,
    set_warn_always_context,
)
from torch.testing._internal.common_utils import HardwareClassification

f8_msg = "FP8 is only supported on H100+, SM 8.9 and MI300+, XPU and CPU devices"
mx_msg = (
    "MX gemm is only supported on CUDA capability 10.0+ and "
    "gfx950/gfx1250/gfx1250-strict"
)

# Protects against includes accidentally setting the default dtype
if torch.get_default_dtype() is not torch.float32:
    raise AssertionError(f"default dtype should be float32, got {torch.get_default_dtype()}")

if TEST_SCIPY:
    import scipy

def blaslt_supported_device():
    if torch.cuda.is_available():
        if torch.version.hip:
            archs = ['gfx90a', 'gfx94']
            if ROCM_VERSION >= (6, 3):
                archs.extend(['gfx110', 'gfx120'])
            if ROCM_VERSION >= (6, 5):
                archs.append('gfx95')
            if ROCM_VERSION >= (7, 14):
                archs.extend(['gfx1250', 'gfx1250-strict'])
            gcn_arch_name = torch.cuda.get_device_properties(0).gcnArchName
            for arch in archs:
                if gcn_arch_matches(gcn_arch_name, arch):
                    return True
        else:
            return True
    return False

def tunableop_matmul(device, dtype, result_filename=None, offline=False):
    # Helper function to test TunableOp in a subprocess
    # requires helper function since lambda function
    # not supported by multiprocessing module
    import os
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"

    if offline:
        torch.cuda.tunable.tuning_enable(False)
        torch.cuda.tunable.record_untuned_enable(True)
    else:
        if result_filename is not None:
            torch.cuda.tunable.set_filename(result_filename)

    torch.cuda.tunable.set_max_tuning_duration(1)
    A = torch.randn((17, 17), device=device, dtype=dtype)
    B = torch.randn((17, 17), device=device, dtype=dtype)
    C = torch.matmul(A, B)
    del os.environ["PYTORCH_TUNABLEOP_ENABLED"]

def get_tunableop_validators():
    if len(torch.cuda.tunable.get_validators()) <= 0:
        raise AssertionError("expected tunable validators to be non-empty")
    validators = dict(torch.cuda.tunable.get_validators())
    return validators

def find_tunableop_result(results, OpSig, ParamSig):
    if not isinstance(results, tuple):
        raise AssertionError(f"results should be tuple, got {type(results)}")
    for inner_tuple in results:
        if OpSig in inner_tuple and ParamSig in inner_tuple:
            return inner_tuple
    return None

def get_tunableop_untuned_filename():
    import os
    ordinal = torch.cuda.current_device()
    untuned_filename_env = os.getenv("PYTORCH_TUNABLEOP_UNTUNED_FILENAME")
    untuned_filename_base, _, _ = untuned_filename_env.rpartition('.')
    untuned_filename = f"{untuned_filename_base}{ordinal}.csv"
    return untuned_filename

def parse_tunable_log(log):
    # Parse the PYTORCH_TUNABLEOP_VERBOSE=3 output into a per-op dict keyed by
    # (op_signature, param_signature). Each entry records how many candidates
    # were considered, which ones were tried, their timings, and the winner.
    tuned = {}
    current_key = None

    finding_re = re.compile(
        r"finding fastest for ([^(]+)\(([^)]+)\) out of (\d+) candidates"
    )
    tuning_re = re.compile(
        r"tuning using .* instance id=\d+, ([^(]+)\(([^)]+)\) (.+)$"
    )
    timing_re = re.compile(
        r"found (?:better|slower) instance id=\d+\. ([0-9.e+-]+)ms\. (.+?) min "
    )
    fastest_re = re.compile(r"found fastest for ([^(]+)\(([^)]+)\) (.+)$")

    for line in log.splitlines():
        finding_match = finding_re.search(line)
        if finding_match:
            current_key = (finding_match.group(1), finding_match.group(2))
            tuned[current_key] = {
                "candidate_count": int(finding_match.group(3)),
                "tried": set(),
                "timings": {},
                "winner": None,
            }
            continue

        tuning_match = tuning_re.search(line)
        if tuning_match:
            key = (tuning_match.group(1), tuning_match.group(2))
            tuned.setdefault(
                key,
                {
                    "candidate_count": 0,
                    "tried": set(),
                    "timings": {},
                    "winner": None,
                },
            )["tried"].add(tuning_match.group(3))
            continue

        timing_match = timing_re.search(line)
        if timing_match and current_key is not None:
            tuned[current_key]["timings"][timing_match.group(2)] = float(
                timing_match.group(1)
            )
            continue

        fastest_match = fastest_re.search(line)
        if fastest_match:
            key = (fastest_match.group(1), fastest_match.group(2))
            tuned.setdefault(
                key,
                {
                    "candidate_count": 0,
                    "tried": set(),
                    "timings": {},
                    "winner": None,
                },
            )["winner"] = fastest_match.group(3)

    return tuned


def get_tunableop_untuned_entry_count():
    # Zero when nothing was recorded: the file is only created on first write.
    import os
    filename = get_tunableop_untuned_filename()
    if not os.path.exists(filename):
        return 0
    with open(filename) as file:
        return sum(1 for line in file if line.strip())


class _TestLinalgMixin:
    def setUp(self):
        super().setUp()
        self._prev_fp32_state = _snapshot_fp32_precision()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self):
        _restore_fp32_precision(self._prev_fp32_state)
        super().tearDown()

    def _gen_shape_inputs_linalg_triangular_solve(self, shape, dtype, device, well_conditioned=False):
        make_arg = partial(make_tensor, dtype=dtype, device=device)
        make_fullrank = partial(make_fullrank_matrices_with_distinct_singular_values, dtype=dtype, device=device)
        b, n, k = shape
        for left, uni, expand_a, tr_a, conj_a, expand_b, tr_b, conj_b in product((True, False), repeat=8):
            # expand means that we generate a batch of matrices with a stride of zero in the batch dimension
            if (conj_a or conj_b) and not dtype.is_complex:
                continue
            # We just expand on the batch size
            if (expand_a or expand_b) and b == 1:
                continue

            size_a = (b, n, n) if left else (b, k, k)
            size_b = (b, n, k) if not tr_b else (b, k, n)

            # If expand_a or expand_b, we'll expand them to the correct size later
            if b == 1 or expand_a:
                size_a = size_a[1:]
            if b == 1 or expand_b:
                size_b = size_b[1:]

            if well_conditioned:
                PLU = torch.linalg.lu(make_fullrank(*size_a))
                if uni:
                    # A = L from PLU
                    A = PLU[1].transpose(-2, -1).contiguous()
                else:
                    # A = U from PLU
                    A = PLU[2].contiguous()
            else:
                A = make_arg(size_a)
                A.triu_()

            diag = A.diagonal(0, -2, -1)
            if uni:
                diag.fill_(1.)
            else:
                diag[diag.abs() < 1e-6] = 1.

            B = make_arg(size_b)

            if tr_a:
                A.transpose_(-2, -1)
            if tr_b:
                B.transpose_(-2, -1)
            if conj_a:
                A = A.conj()
            if conj_b:
                B = B.conj()
            if expand_a:
                A = A.expand(b, *size_a)
            if expand_b:
                B = B.expand(b, n, k)
            yield A, B, left, not tr_a, uni

    def _test_linalg_solve_triangular(self, A, B, upper, left, uni):
        X = torch.linalg.solve_triangular(A, B, upper=upper, left=left, unitriangular=uni)
        if left:
            self.assertEqual(A @ X, B)
        else:
            self.assertEqual(X @ A, B)
        out = B
        # B may be expanded
        if not B.is_contiguous() and not B.transpose(-2, -1).is_contiguous():
            out = B.clone()
        torch.linalg.solve_triangular(A, B, upper=upper, left=left, unitriangular=uni, out=out)
        self.assertEqual(X, out)

    def check_single_matmul(self, x, y):

        def assertEqual(answer, expected):
            if x.dtype.is_floating_point or x.dtype.is_complex:
                k = max(x.shape[-1], 1)  # Scale the atol with the size of the matrix
                self.assertEqual(answer, expected,
                                 msg=lambda msg: f"{msg}\n{x.shape} x {y.shape} = {answer.shape}",
                                 atol=k * 5e-5,
                                 rtol=1e-4)
            else:
                self.assertEqual(answer, expected, msg=lambda msg: f"{msg}\n{x.shape} x {y.shape} = {answer.shape}")

        # test x @ y
        expected = np.matmul(x.cpu(), y.cpu())
        ans = torch.matmul(x, y)
        self.assertTrue(ans.is_contiguous())
        assertEqual(ans, expected)

        # test out
        out = torch.empty_like(ans)
        ans = torch.matmul(x, y, out=out)
        self.assertIs(ans, out)
        self.assertTrue(ans.is_contiguous())
        assertEqual(ans, expected)

    def gen_sizes_matmul(self, x_dim, y_dim=4, matrix_size=4, batch_size=3):
        """
        Generates sequences of tuples (x, y) of with size(x) = x_dim and
        size(y) <= y_dim that are compatible wrt. matmul
        """
        if x_dim < 1:
            raise AssertionError(f"x_dim should be >= 1, got {x_dim}")
        if y_dim < 2:
            raise AssertionError(f"y_dim should be >= 2, got {y_dim}")
        x = x_dim
        for y in range(1, y_dim + 1):
            for batch, mn in product(product(range(batch_size), repeat=max(x - 2, y - 2, 0)),
                                     product(range(matrix_size), repeat=min(y, 2))):
                if x == 1:
                    size_x = mn[:1]
                    size_y = batch + mn
                    yield size_x, size_y
                else:
                    for k in range(matrix_size):
                        size_x = (k,) + mn[:1]
                        if x > 2:
                            size_x = batch[-(x - 2):] + size_x
                        size_y = mn
                        if y > 2:
                            size_y = batch[-(y - 2):] + size_y
                        yield size_x, size_y

    def _test_addmm_addmv(self, f, t, m, v, *, alpha=None, beta=None, transpose_out=False, activation=None):
        dtype = t.dtype
        numpy_dtype = dtype
        if dtype in {torch.bfloat16, torch.half}:
            numpy_dtype = torch.float
        if dtype.is_complex:
            alpha = 0.9 + 0.3j if alpha is None else alpha
            beta = 0.5 + 0.6j if beta is None else beta
        else:
            alpha = 1.2 if alpha is None else alpha
            beta = 0.8 if beta is None else beta
        if activation == "gelu":
            res1 = f(t, m, v, alpha=alpha, beta=beta, use_gelu=True)
        else:
            res1 = f(t, m, v, alpha=alpha, beta=beta)
        res2 = torch.full_like(res1, math.nan)
        if transpose_out:
            res2 = res2.t().clone(memory_format=torch.contiguous_format).t()
        if activation == "gelu":
            f(t, m, v, alpha=alpha, beta=beta, out=res2, use_gelu=True)
        else:
            f(t, m, v, alpha=alpha, beta=beta, out=res2)
        res3 = alpha * (m.to(numpy_dtype).cpu().numpy() @ v.to(numpy_dtype).cpu().numpy())
        if beta != 0:
            res3 += (beta * t).to(numpy_dtype).cpu().numpy()
        if activation == "relu":
            res3 = res3 * (res3 > 0)
        elif activation == "gelu":
            res3_t = torch.from_numpy(res3).to(dtype)
            approximate = "tanh" if t.is_cuda else "none"
            res3_t = torch.nn.functional.gelu(res3_t, approximate=approximate)
            res3 = res3_t.to(numpy_dtype).cpu().numpy()
        else:
            if activation is not None:
                raise AssertionError(f"unsupported activation {activation}")
        res3 = torch.from_numpy(res3).to(dtype)
        self.assertEqual(res1, res2)
        self.assertEqual(res1, res3)

    def _test_addmm_impl(self, func, activation, device, dtype):
        M = torch.randn(10, 25, device=device).to(dtype)
        m1 = torch.randn(10, 50, device=device).to(dtype)
        m2 = torch.randn(50, 25, device=device).to(dtype)
        self._test_addmm_addmv(func, M, m1, m2, activation=activation)

        # vector (or with 1-len dims in shape[:-1])/matrix-shaped bias
        # and beta=1 result in epilogue fusion in CUDA
        V = torch.randn(25, device=device).to(dtype)
        for c in (V, V.unsqueeze(0), M):
            self._test_addmm_addmv(func, c, m1, m2, beta=1, activation=activation)

        # Test 0-strided
        M = torch.randn(10, 1, device=device).to(dtype).expand(10, 25)
        m1 = torch.randn(10, 1, device=device).to(dtype).expand(10, 50)
        m2 = torch.randn(50, 25, device=device).to(dtype)
        self._test_addmm_addmv(func, M, m1, m2, activation=activation)

        # Test beta=0, M=nan
        M = torch.full((10, 25), math.nan, device=device).to(dtype)
        m1 = torch.randn(10, 50, device=device).to(dtype)
        m2 = torch.randn(50, 25, device=device).to(dtype)
        self._test_addmm_addmv(func, M, m1, m2, beta=0, activation=activation)

        # Test transpose
        for t1, t2, t3, t4 in itertools.product([True, False], repeat=4):
            def maybe_transpose(cond, m):
                if not cond:
                    return m
                return m.t().clone(memory_format=torch.contiguous_format).t()

            M = maybe_transpose(t1, torch.randn(10, 25, device=device).to(dtype))
            m1 = maybe_transpose(t2, torch.randn(10, 50, device=device).to(dtype))
            m2 = maybe_transpose(t3, torch.randn(50, 25, device=device).to(dtype))

            for c, beta in itertools.product((M, V, V.unsqueeze(0)), (0, 1)):
                # beta=1 to test epilogue fusions with either vector or matrix input
                self._test_addmm_addmv(func, c, m1, m2, beta=beta, transpose_out=t4, activation=activation)

    def _svd_driver_calls(self, A, driver):
        return (
            ("svd", partial(torch.linalg.svd, A, driver=driver)),
            ("svd_out", partial(
                torch.linalg.svd, A, driver=driver,
                out=(A.new_empty(0), A.real.new_empty(0), A.new_empty(0)))),
            ("svdvals", partial(torch.linalg.svdvals, A, driver=driver)),
            ("svdvals_out", partial(
                torch.linalg.svdvals, A, driver=driver, out=A.real.new_empty(0))),
        )

    def _assert_svd_driver_error(self, A, driver, msg):
        for op, call in self._svd_driver_calls(A, driver):
            with self.subTest(shape=A.shape, op=op):
                with self.assertRaisesRegex(RuntimeError, msg):
                    call()

    def _call_without_rocm_driver_warning(self, call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with set_warn_always_context(True):
                result = call()
        self.assertFalse([w.message for w in caught if "ignored on ROCm" in str(w.message)])
        return result


class TestLinalg(TestCase):
    """Device-independent and CPU-only regression tests, run once rather than per device."""
    hw_classification = HardwareClassification.GENERIC

    @preserves_device_selection
    def setUp(self):
        super().setUp()
        # allow_tf32 writes both the legacy Float32MatmulPrecision enum and the
        # backend-specific fp32_precision, so snapshot and restore all of it.
        self._prev_fp32_state = _snapshot_fp32_precision()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self):
        _restore_fp32_precision(self._prev_fp32_state)
        super().tearDown()

    def test_parse_cuda_scaled_gemm_options_preserves_input_dtype_order(self):
        tokens = ["nt", "16", "32", "64", "ld", "64", "16", "16", "a", "Float8", "e5m2", "b", "Float8", "e4m3fn", "c", "BFloat16", "as", "Float", "bs", "Float", "ast", "0", "bst", "0", "dscale", "0", "fast", "0", "bias", "None"]
        dtype_dict = {
            "BFloat16": torch.bfloat16,
            "Float": torch.float32,
            "Float8_e4m3fn": torch.float8_e4m3fn,
            "Float8_e5m2": torch.float8_e5m2,
        }

        options = torch.cuda.tunable._parse_cuda_scaled_gemm_options(
            tokens, dtype_dict
        )

        self.assertEqual(options.dtypeA, torch.float8_e4m3fn)
        self.assertEqual(options.dtypeB, torch.float8_e5m2)

    def test_vector_norm_decom_unbacked_checks(self):
        from torch._refs.linalg import _check_vector_norm_args

        class Mod(torch.nn.Module):
            def __init__(self, ord, dim):
                super().__init__()
                self.ord = ord
                self.dim = dim

            def forward(self, a):
                x = a.item()
                tensor_unbacked_size = torch.ones(x, x + 1, x + 2)
                _check_vector_norm_args(tensor_unbacked_size, self.ord, self.dim)
                return tensor_unbacked_size

        def test(
            ord: float | int,
            dim: DimsType | None,
            expect_numel_runtime_check: bool,
            expect_index_0_check: bool = False,
        ) -> None:
            m = Mod(ord, dim)
            exported_program: torch.export.ExportedProgram = torch.export.export(
                m, args=tuple(torch.tensor([1]))
            )
            self.assertEqual(
                "Runtime assertion failed for expression Ne(u0*(u0 + 1)*(u0 + 2), 0)"
                in exported_program.graph_module.code,
                expect_numel_runtime_check,
            )
            self.assertEqual(
                "Runtime assertion failed for expression Ne(u0, 0) | Ne(u0*(u0 + 1)*(u0 + 2), 0)"
                in exported_program.graph_module.code,
                expect_index_0_check,
            )

        # dim is int
        test(-1, 1, True)

        # dim is None
        test(-1, None, True)

        # len(dim) == 0
        test(-1, [], True)

        # shape[d] == 0
        test(-1, [0], False, True)

        # u0 + 1 == 0 is False we do not see a runtime assert in the generated graph.
        test(-1, [1], False, False)

        test(-1, [0, 1], False, True)
        test(-1, [0, 0], False, True)

    def test_permute_matmul(self):
        a = torch.ones([2, 5, 24, 24])
        b = torch.ones([3, 2, 5, 24, 24])
        c = a.permute(0, 1, 3, 2).matmul(b)
        self.assertEqual([c.min(), c.max(), c.sum()], [24, 24, 414720])

    def test_lower_precision_accumulation_with_ref_path(self):
        # fix https://github.com/pytorch/pytorch/issues/95125
        # and https://github.com/pytorch/pytorch/issues/83863
        # for bf16 accumulation in gemm ref path
        def check_correctness(fn, dtype, *args):
            expected = fn(*args).to(dtype=dtype)
            with torch.backends.mkldnn.flags(enabled=False):
                def test():
                    lower_args = (arg.to(dtype=dtype) for arg in args)
                    tmp_result = fn(*lower_args)
                    return tmp_result
                c = test()
                if not (torch.all(c == expected)):
                    raise AssertionError(
                        f"Incorrect result with\nexpected: {expected}\ngot: {c}\n"
                    )
        # test matmul
        for dtype in [torch.bfloat16, torch.half]:
            for transa in [True, False]:
                for transb in [True, False]:
                    a = torch.ones(300, 300)
                    b = torch.ones(300, 300)
                    if transa:
                        a = a.transpose(0, 1).contiguous().transpose(0, 1)
                    if transb:
                        b = b.transpose(0, 1).contiguous().transpose(0, 1)
                    check_correctness(torch.matmul, dtype, a, b)
        # test bmm
        a = torch.ones(1, 1, 300)
        b = torch.ones(1, 300, 1)
        check_correctness(torch.bmm, torch.bfloat16, a, b)
        check_correctness(torch.bmm, torch.half, a, b)
        # test baddbmm
        a = torch.ones(1, 1, 300)
        b = torch.ones(1, 300, 1)
        c = torch.ones(1, 1, 1)
        check_correctness(torch.baddbmm, torch.bfloat16, c, a, b)
        check_correctness(torch.baddbmm, torch.half, c, a, b)
        # test mv/addmv
        for dtype in [torch.bfloat16, torch.half]:
            for trans in [True, False]:
                c = torch.ones(300) * -300
                a = torch.ones(300, 300)
                if trans:
                    a = a.transpose(0, 1).contiguous().transpose(0, 1)
                b = torch.ones(300)
                check_correctness(torch.mv, dtype, a, b)
                check_correctness(torch.addmv, dtype, c, a, b)
        # test dot
        a = torch.ones(300)
        b = torch.ones(300)
        check_correctness(torch.dot, torch.bfloat16, a, b)
        check_correctness(torch.dot, torch.half, a, b)


class TestLinalgDevice(_TestLinalgMixin, TestCase):
    """Device-generic linalg tests, instantiated once per supported device."""
    hw_classification = HardwareClassification.ACCELERATOR

    @preserves_device_selection
    def setUp(self):
        super().setUp()

    def _get_other_device(self, dtype=None):
        """Return a device different from self.device_type for error-path testing."""
        if self.device_type != 'cpu':
            return 'cpu'
        if torch.accelerator.is_available():
            other = torch.accelerator.current_accelerator().type
            if other == 'mps':
                return None
            return other
        return None

    exact_dtype = True

    @dtypes(torch.float, torch.cfloat)
    @precisionOverride({torch.float: 1e-06, torch.cfloat: 1e-06})
    @tf32_on_and_off(5e-3)
    @reduced_f32_on_and_off(5e-3)
    def test_inner(self, device, dtype):
        def check(a_sizes_, b_sizes_):
            for a_sizes, b_sizes in ((a_sizes_, b_sizes_), (b_sizes_, a_sizes_)):
                a = torch.randn(a_sizes, dtype=dtype, device=device)
                b = torch.randn(b_sizes, dtype=dtype, device=device)
                res = torch.inner(a, b)
                ref = np.inner(a.cpu().numpy(), b.cpu().numpy())
                self.assertEqual(res.cpu(), torch.from_numpy(np.array(ref)))
                out = torch.zeros_like(res)
                torch.inner(a, b, out=out)
                self.assertEqual(res, out)

        check([], [])                       # scalar x scalar
        check([], [0])                      # scalar x empty
        check([], [3])                      # scalar x 1D
        check([], [2, 3, 4])                # scalar x 3D

        check([0], [0])                     # empty x empty
        check([0], [2, 0])                  # empty x 2D

        check([2], [2])                     # 1D x 1D
        check([2], [3, 1, 2])               # 1D x 3D
        check([2], [3, 0, 2])               # 1D x 3D empty

        check([1, 2], [3, 2])               # 2D x 2D
        check([1, 2], [3, 4, 2])            # 2D x 3D
        check([2, 1, 3, 2], [1, 3, 2, 2])   # 4D x 4D

        # Test error message
        with self.assertRaisesRegex(RuntimeError,
                                    r"inner\(\) the last dimension must match on both "
                                    r"input tensors but got shapes \[2, 3\] and \[2, 2\]"):
            torch.randn(2, 3, device=device, dtype=dtype).inner(torch.randn(2, 2, device=device, dtype=dtype))

    # Tests torch.outer, and its alias, torch.ger, vs. NumPy
    @precisionOverride({torch.bfloat16: 1e-1})
    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool))
    def test_outer(self, device, dtype):
        def run_test_case(a, b):
            if dtype == torch.bfloat16:
                a_np = a.to(torch.double).cpu().numpy()
                b_np = b.to(torch.double).cpu().numpy()
                exact_dtype = False
            else:
                a_np = a.cpu().numpy()
                b_np = b.cpu().numpy()
                exact_dtype = True
            expected = np.outer(a_np, b_np)

            self.assertEqual(torch.outer(a, b), expected, exact_dtype=False)
            self.assertEqual(torch.Tensor.outer(a, b), expected, exact_dtype=False)

            self.assertEqual(torch.ger(a, b), expected, exact_dtype=False)
            self.assertEqual(torch.Tensor.ger(a, b), expected, exact_dtype=False)

            # test out variant
            out = torch.empty(a.size(0), b.size(0), device=device, dtype=dtype)
            torch.outer(a, b, out=out)
            self.assertEqual(out, expected, exact_dtype=False)

            out = torch.empty(a.size(0), b.size(0), device=device, dtype=dtype)
            torch.ger(a, b, out=out)
            self.assertEqual(out, expected, exact_dtype=False)

        a = torch.randn(50).to(device=device, dtype=dtype)
        b = torch.randn(50).to(device=device, dtype=dtype)
        run_test_case(a, b)

        # test 0 strided tensor
        zero_strided = torch.randn(1).to(device=device, dtype=dtype).expand(50)
        run_test_case(zero_strided, b)
        run_test_case(a, zero_strided)

    def test_cholesky_removed_error(self, device):
        a = make_tensor(5, 5, device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            torch.cholesky(a)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            a.cholesky()

    def test_matrix_rank_removed_error(self, device):
        a = make_tensor(5, 5, device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            torch.matrix_rank(a)

    def test_solve_removed_error(self, device):
        a = make_tensor(5, 5, device=device, dtype=torch.float32)
        b = make_tensor(5, 1, device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            torch.solve(b, a)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            b.solve(a)

    def test_eig_removed_error(self, device):
        a = make_tensor(5, 5, device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            torch.eig(a)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            a.eig()

    def test_qr_removed_error(self, device):
        a = make_tensor(5, 5, device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            torch.qr(a)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            a.qr()

    def test_symeig_removed_error(self, device):
        a = make_tensor(5, 5, device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            torch.symeig(a)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            a.symeig()

    def test_lstsq_removed_error(self, device):
        a = make_tensor(5, 5, device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            torch.lstsq(a, a)
        with self.assertRaisesRegex(RuntimeError, "This function was deprecated since version 1.9 and is now removed"):
            a.lstsq(a)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @skipIfTorchDynamo("flaky, needs investigation")
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_lstsq(self, device, dtype):
        from torch.testing._internal.common_utils import random_well_conditioned_matrix
        if self.device_type == 'cpu':
            drivers = ('gels', 'gelsy', 'gelsd', 'gelss', None)
        else:
            drivers = ('gels', None)

        def check_solution_correctness(a, b, sol):
            sol2 = a.pinverse() @ b
            self.assertEqual(sol, sol2, atol=1e-5, rtol=1e-5)

        def check_correctness_ref(a, b, res, ref, driver="default"):
            def apply_if_not_empty(t, f):
                if t.numel():
                    return f(t)
                else:
                    return t

            def select_if_not_empty(t, i):
                selected = apply_if_not_empty(t, lambda x: x.select(0, i))
                return selected

            m = a.size(-2)
            n = a.size(-1)
            nrhs = b.size(-1)
            batch_size = int(np.prod(a.shape[:-2]))
            if batch_size == 0:
                batch_size = 1
            a_3d = a.view(batch_size, m, n)
            b_3d = b.view(batch_size, m, nrhs)

            solution_3d = res.solution.view(batch_size, n, nrhs)
            residuals_2d = apply_if_not_empty(res.residuals, lambda t: t.view(-1, nrhs))
            rank_1d = apply_if_not_empty(res.rank, lambda t: t.view(-1))
            singular_values_2d = res.singular_values.view(batch_size, res.singular_values.shape[-1])

            if a.numel() > 0:
                for i in range(batch_size):
                    sol, residuals, rank, singular_values = ref(
                        a_3d.select(0, i).numpy(),
                        b_3d.select(0, i).numpy()
                    )
                    # Singular values are None when lapack_driver='gelsy' in SciPy
                    if singular_values is None:
                        singular_values = []
                    self.assertEqual(sol, solution_3d.select(0, i), atol=1e-5, rtol=1e-5)
                    self.assertEqual(rank, select_if_not_empty(rank_1d, i), atol=1e-5, rtol=1e-5)
                    self.assertEqual(singular_values, singular_values_2d.select(0, i), atol=1e-5, rtol=1e-5)

                    # SciPy and NumPy operate only on non-batched input and
                    # return an empty array with shape (0,) if rank(a) != n
                    # in PyTorch the batched inputs are supported and
                    # matrices in the batched input can have different ranks
                    # we compute residuals only if all matrices have rank == n
                    # see https://github.com/pytorch/pytorch/issues/56483
                    if m > n:
                        if torch.all(rank_1d == n):
                            self.assertEqual(
                                residuals, select_if_not_empty(residuals_2d, i), atol=1e-5, rtol=1e-5, exact_dtype=False
                            )
                        else:
                            self.assertTrue(residuals_2d.numel() == 0)

            else:
                self.assertEqual(res.solution.shape, (*a.shape[:-2], n, nrhs))
                self.assertEqual(res.rank.shape, a.shape[:-2])

                # residuals are not always computed (and have non-zero shape)
                if m > n and driver != "gelsy":
                    self.assertEqual(res.residuals.shape, (*a.shape[:-2], 0))
                else:
                    self.assertEqual(res.residuals.shape, (0, ))

                # singular_values are not always computed (and have non-zero shape)
                if driver == "default" or driver == "gelsd" or driver == "gelss":
                    self.assertEqual(res.singular_values.shape, (*a.shape[:-2], min(m, n)))
                else:
                    self.assertEqual(res.singular_values.shape, (0, ))

        def check_correctness_scipy(a, b, res, driver, cond):
            # SciPy provides 3 driver options: gelsd, gelss, gelsy
            if TEST_SCIPY and driver in ('gelsd', 'gelss', 'gelsy'):
                import scipy.linalg

                def scipy_ref(a, b):
                    return scipy.linalg.lstsq(a, b, lapack_driver=driver, cond=cond)
                check_correctness_ref(a, b, res, scipy_ref, driver=driver)

        def check_correctness_numpy(a, b, res, driver, rcond):
            # NumPy uses only gelsd routine
            if driver == 'gelsd':

                def numpy_ref(a, b):
                    return np.linalg.lstsq(a, b, rcond=rcond)
                check_correctness_ref(a, b, res, numpy_ref)

        ms = [2 ** i for i in range(5)]
        m_ge_n_sizes = [(m, m // 2) for m in ms] + [(m, m) for m in ms]
        # cases m < n are only supported on CPU and for cuSOLVER path on CUDA
        m_l_n_sizes = [(m // 2, m) for m in ms]
        include_m_l_n_case = (has_cusolver() or device == 'cpu')
        matrix_sizes = m_ge_n_sizes + (m_l_n_sizes if include_m_l_n_case else [])
        batches = [(), (2,), (2, 2), (2, 2, 2)]
        # we generate matrices with singular values sampled from a normal distribution,
        # that is why we use `cond=1.0`, the mean to cut roughly half of all
        # the singular values and compare whether torch.linalg.lstsq agrees with
        # SciPy and NumPy.
        # if rcond is True then set value for it based on the used algorithm
        # rcond == -1 or any other negative value forces LAPACK to use machine precision tolerance
        rconds = (None, True, -1)

        for batch, matrix_size, driver, rcond in itertools.product(batches, matrix_sizes, drivers, rconds):
            # keep the rcond value if it is None or -1, set the driver specific value if it is True
            if rcond and rcond != -1:
                if driver in ('gelss', 'gelsd'):
                    # SVD based algorithm; set to zero roughly half of all the singular values
                    rcond = 1.0
                else:
                    # driver == 'gelsy'
                    # QR based algorithm; setting the value too high might lead to non-unique solutions and flaky tests
                    # so we skip this case
                    continue

            # specifying rcond value has no effect for gels driver so no need to run the tests again
            if driver == 'gels' and rcond is not None:
                continue

            shape = batch + matrix_size
            a = random_well_conditioned_matrix(*shape, dtype=dtype, device=device)
            b = torch.rand(*shape, dtype=dtype, device=device)

            m = a.size(-2)
            n = a.size(-1)
            res = torch.linalg.lstsq(a, b, rcond=rcond, driver=driver)
            sol = res.solution

            # Only checks gelsd, gelss, gelsy drivers
            check_correctness_scipy(a, b, res, driver, rcond)

            # Only checks gelsd driver
            check_correctness_numpy(a, b, res, driver, rcond)

            # gels driver is not checked by comparing to NumPy or SciPy implementation
            # because NumPy and SciPy do not implement this driver
            if driver == 'gels' and rcond is None:
                check_solution_correctness(a, b, sol)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_lstsq_batch_broadcasting(self, device, dtype):
        from torch.testing._internal.common_utils import random_well_conditioned_matrix

        def check_correctness(a, b):
            sol = torch.linalg.lstsq(a, b).solution
            sol2 = a.pinverse() @ b
            self.assertEqual(sol, sol2, rtol=1e-5, atol=1e-5)

        ms = [2 ** i for i in range(5)]
        batches = [(), (0,), (2,), (2, 2), (2, 2, 2)]
        # the case when a single matrix is batch-broadcasted over the rhs
        for m, batch in itertools.product(ms, batches):
            a = random_well_conditioned_matrix(m, m, dtype=dtype, device=device).view(*([1] * len(batch)), m, m)
            b = torch.rand(*(batch + (m, m)), dtype=dtype, device=device)
            check_correctness(a, b)

        # cases with broadcastable shapes
        for m in ms:
            a = random_well_conditioned_matrix(1, 3, 1, 3, m, m, dtype=dtype, device=device)
            b = torch.rand(3, 1, 3, 1, m, m // 2, dtype=dtype, device=device)
            check_correctness(a, b)

            # rhs are vectors, not matrices in this test
            b = torch.rand(3, 1, 3, 1, m, dtype=dtype, device=device)
            # unsqueeze for b because `check_correctness` checks against
            # a.pinverse() @ b, which requires b to be a matrix
            check_correctness(a, b.unsqueeze(-1))

            a = random_well_conditioned_matrix(3, 1, 3, 1, m, m, dtype=dtype, device=device)
            b = torch.rand(1, 3, 1, 3, m, m // 2, dtype=dtype, device=device)
            check_correctness(a, b)

            # rhs are vectors, not matrices in this test
            b = torch.rand(1, 3, 1, 3, m, dtype=dtype, device=device)
            check_correctness(a, b.unsqueeze(-1))

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_lstsq_broadcast_rank_deficient(self, device, dtype):
        # The batched GPU path writes one info per broadcast batch element, so
        # a rank-deficient a[1] is reported at broadcast element 8, which must
        # be inside infos. CPU reports the input batch index instead.
        a = torch.randn(2, 1, 4, 4, dtype=dtype, device=device)
        a[1, 0, :, 3] = 0
        b = torch.randn(2, 8, 4, 4, dtype=dtype, device=device)
        with self.assertRaisesRegex(torch.linalg.LinAlgError, "full rank"):
            torch.linalg.lstsq(a, b, driver="gels")

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_lstsq_input_checks(self, device, dtype):
        # check empty inputs
        # empty batches
        a = torch.rand(0, 0, 3, 3, dtype=dtype, device=device)
        b = torch.rand(0, 0, 3, 2, dtype=dtype, device=device)
        self.assertEqual(
            torch.linalg.lstsq(a, b)[0],
            torch.zeros(0, 0, 3, 2, dtype=dtype, device=device)
        )
        # empty a and b
        a = torch.rand(2, 2, 0, 0, dtype=dtype, device=device)
        b = torch.rand(2, 2, 0, 0, dtype=dtype, device=device)
        self.assertEqual(
            torch.linalg.lstsq(a, b)[0],
            torch.zeros(2, 2, 0, 0, dtype=dtype, device=device)
        )
        # empty a and b
        a = torch.rand(2, 2, 3, 0, dtype=dtype, device=device)
        b = torch.rand(2, 2, 3, 0, dtype=dtype, device=device)
        self.assertEqual(
            torch.linalg.lstsq(a, b)[0],
            torch.zeros(2, 2, 0, 0, dtype=dtype, device=device)
        )
        # empty a but not b
        a = torch.rand(2, 2, 3, 0, dtype=dtype, device=device)
        b = torch.rand(2, 2, 3, 2, dtype=dtype, device=device)
        self.assertEqual(
            torch.linalg.lstsq(a, b)[0],
            torch.zeros(2, 2, 0, 2, dtype=dtype, device=device)
        )

        # empty a and b
        if torch.device(device).type == 'cpu':
            # only CPU since accelerator backends do not support overdetermined systems
            a = torch.rand(2, 2, 0, 3, dtype=dtype, device=device)
            b = torch.rand(2, 2, 0, 3, dtype=dtype, device=device)
            self.assertEqual(
                torch.linalg.lstsq(a, b)[0],
                torch.zeros(2, 2, 3, 3, dtype=dtype, device=device)
            )

        a = torch.rand(2, 3, dtype=dtype, device=device)
        b = torch.rand(3, dtype=dtype, device=device)

        with self.assertRaisesRegex(RuntimeError, 'input must have at least 2 dimensions'):
            torch.linalg.lstsq(b, b)

        with self.assertRaisesRegex(RuntimeError, 'other must have at least 1 dimension'):
            torch.linalg.lstsq(a, torch.tensor(1, dtype=dtype, device=device))

        with self.assertRaisesRegex(RuntimeError, r'input.size\(-2\) should match other.size\(-1\)'):
            torch.linalg.lstsq(a, b)

        with self.assertRaisesRegex(RuntimeError, r'input.size\(-2\) should match other.size\(-2\)'):
            torch.linalg.lstsq(a, b.unsqueeze(-1))

        a = torch.randn(1, 1, 1, dtype=dtype, device=device)
        b = torch.randn(3, 1, dtype=dtype, device=device)

        with self.assertRaisesRegex(RuntimeError, r'input.size\(-2\) should match other.size\(-2\)'):
            torch.linalg.lstsq(a, b)

        def complement_device(device):
            other = self._get_other_device(dtype=dtype)
            if device == 'cpu' and other is not None:
                return other
            else:
                return 'cpu'

        a = torch.rand(2, 2, 2, 2, dtype=dtype, device=device)
        b = torch.rand(2, 2, 2, dtype=dtype, device=complement_device(device))
        if a.device != b.device:
            with self.assertRaisesRegex(RuntimeError, 'be on the same device'):
                torch.linalg.lstsq(a, b)

        b = (torch.rand(2, 2, 2, dtype=dtype, device=device) * 100).long()
        with self.assertRaisesRegex(RuntimeError, 'the same dtype'):
            torch.linalg.lstsq(a, b)

        a = torch.rand(2, 2, 2, 2, dtype=dtype, device=device)
        b = torch.rand(2, 2, 2, dtype=dtype, device=device)

        device_type = torch.device(device).type
        if device_type == 'cuda':
            with self.assertRaisesRegex(RuntimeError, r'`driver` other than `gels` is not supported on CUDA'):
                torch.linalg.lstsq(a, b, driver='fictitious_driver')
        elif device_type in ('cpu', 'xpu'):
            with self.assertRaisesRegex(RuntimeError, r'parameter `driver` should be one of \(gels, gelsy, gelsd, gelss\)'):
                torch.linalg.lstsq(a, b, driver='fictitious_driver')
        else:
            raise AssertionError(f"unexpected device type: {device_type}")


    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        def run_test(shape, batch, contiguous):
            A = random_hermitian_pd_matrix(shape, *batch, dtype=dtype, device=device)
            if A.numel() > 0 and not contiguous:
                A = A.mT
                self.assertFalse(A.is_contiguous())
            expected_L = np.linalg.cholesky(A.cpu().numpy())
            actual_L = torch.linalg.cholesky(A)

            # For fp32 individual entries in matrices can differ between PyTorch and NumPy
            # Let's compare the norms of matrices instead
            if A.numel() > 0 and dtype in [torch.float32, torch.complex64]:
                # axis is specified to calculate matrix norm for batched input
                expected_norm = np.linalg.norm(expected_L, ord=1, axis=(-2, -1))
                actual_norm = torch.linalg.norm(actual_L, ord=1, axis=(-2, -1))
                # Compare the norms with standard tolerances
                self.assertEqual(actual_norm, expected_norm)
                # and individual values with a higher tolerance
                self.assertEqual(actual_L, expected_L, atol=1e-2, rtol=1e-5)
            else:
                self.assertEqual(actual_L, expected_L)

        shapes = (0, 3, 5)
        batches = ((), (3, ), (2, 2))
        larger_input_case = [(100, (5, ), True)]
        for shape, batch, contiguous in list(itertools.product(shapes, batches, (True, False))) + larger_input_case:
            run_test(shape, batch, contiguous)

        # check the out= variant
        A = random_hermitian_pd_matrix(3, 3, dtype=dtype, device=device)
        out = torch.empty_like(A)
        ans = torch.linalg.cholesky(A, out=out)
        self.assertEqual(ans, out)
        expected = torch.linalg.cholesky(A)
        self.assertEqual(expected, out)

        # check the upper= variant
        expected = torch.linalg.cholesky(A).mH
        actual = torch.linalg.cholesky(A, upper=True)
        self.assertEqual(expected, actual)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky_upper_reconstructs(self, device, dtype):
        batch_dims = (1,)
        matrix_size = 65
        A = torch.randn(
            *(batch_dims + (matrix_size, matrix_size)), dtype=dtype, device=device
        )
        pd_matrix = A @ A.mH + torch.eye(matrix_size, dtype=dtype, device=device)
        pd_matrix = pd_matrix.squeeze(0)
        U = torch.linalg.cholesky(pd_matrix, upper=True)
        self.assertEqual(U, torch.triu(U))
        reconstructed = U.mH @ U
        self.assertEqual(pd_matrix, reconstructed, atol=1e-4, rtol=1e-5)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky_errors_and_warnings(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        # cholesky requires the input to be a square matrix or batch of square matrices
        A = torch.randn(2, 3, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, r'must be batches of square matrices'):
            torch.linalg.cholesky(A)
        A = torch.randn(2, 2, 3, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, r'must be batches of square matrices'):
            torch.linalg.cholesky(A)
        with self.assertRaisesRegex(np.linalg.LinAlgError, r'Last 2 dimensions of the array must be square'):
            np.linalg.cholesky(A.cpu().numpy())

        # cholesky requires the input to be at least 2 dimensional tensor
        A = torch.randn(2, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, r'must have at least 2 dimensions'):
            torch.linalg.cholesky(A)
        with self.assertRaisesRegex(np.linalg.LinAlgError,
                                    r'1-dimensional array given\. Array must be at least two-dimensional'):
            np.linalg.cholesky(A.cpu().numpy())

        # if the input matrix is not positive definite, an error should be raised
        A = torch.eye(3, 3, dtype=dtype, device=device)
        A[-1, -1] = 0  # Now A is not positive definite
        with self.assertRaisesRegex(torch.linalg.LinAlgError, r'minor of order 3 is not positive-definite'):
            torch.linalg.cholesky(A)
        with self.assertRaisesRegex(np.linalg.LinAlgError, r'Matrix is not positive definite'):
            np.linalg.cholesky(A.cpu().numpy())

        # if at least one matrix in the batch is singular, an error should be raised
        A = torch.eye(3, 3, dtype=dtype, device=device)
        A = A.reshape((1, 3, 3))
        A = A.repeat(5, 1, 1)
        A[4, -1, -1] = 0  # Now A[4] is not positive definite
        with self.assertRaisesRegex(torch.linalg.LinAlgError, r'\(Batch element 4\): The factorization could not be completed'):
            torch.linalg.cholesky(A)

        # if out tensor with wrong shape is passed a warning is given
        A = random_hermitian_pd_matrix(3, dtype=dtype, device=device)
        out = torch.empty(2, 3, dtype=dtype, device=device)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.cholesky(A, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should be safely castable
        out = torch.empty(*A.shape, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got int instead"):
            torch.linalg.cholesky(A, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, device=wrong_device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
                torch.linalg.cholesky(A, out=out)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky_ex(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        def run_test(n, batch):
            A = random_hermitian_pd_matrix(n, *batch, dtype=dtype, device=device)
            expected_L = np.linalg.cholesky(A.cpu().numpy())
            expected_info = torch.zeros(A.shape[:-2], dtype=torch.int32, device=device)
            actual_L, actual_info = torch.linalg.cholesky_ex(A)

            # For fp32 individual entries in matrices can differ between PyTorch and NumPy
            # Let's compare the norms of matrices instead
            if A.numel() > 0 and dtype in [torch.float32, torch.complex64]:
                # axis is specified to calculate matrix norm for batched input
                expected_norm = np.linalg.norm(expected_L, ord=1, axis=(-2, -1))
                actual_norm = torch.linalg.norm(actual_L, ord=1, axis=(-2, -1))
                # Compare the norms with standard tolerances
                self.assertEqual(actual_norm, expected_norm)
                # and individual values with a higher tolerance
                self.assertEqual(actual_L, expected_L, atol=1e-2, rtol=1e-5)
            else:
                self.assertEqual(actual_L, expected_L)
            self.assertEqual(actual_info, expected_info)

        ns = (0, 3, 5)
        batches = ((), (2, ), (2, 1))
        for n, batch in itertools.product(ns, batches):
            run_test(n, batch)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky_ex_non_pd(self, device, dtype):
        # if the input matrix is not positive definite, info with positive integer is returned
        A = torch.eye(3, 3, dtype=dtype, device=device)
        A[-1, -1] = 0  # Now A is singular
        _, info = torch.linalg.cholesky_ex(A)
        self.assertEqual(info, 3)
        with self.assertRaisesRegex(torch.linalg.LinAlgError, r'minor of order 3 is not positive-definite'):
            torch.linalg.cholesky_ex(A, check_errors=True)

        # if at least one matrix in the batch is not positive definite,
        # batched info with positive integer for the corresponding matrix is returned
        A = torch.eye(3, 3, dtype=dtype, device=device)
        A = A.reshape((1, 3, 3))
        A = A.repeat(5, 1, 1)
        A[3, -2, -2] = 0  # Now A[3] is singular
        _, info = torch.linalg.cholesky_ex(A)

        expected_info = torch.zeros(A.shape[:-2], dtype=torch.int32, device=device)
        expected_info[3] = 2
        self.assertEqual(info, expected_info)
        with self.assertRaisesRegex(torch.linalg.LinAlgError, r'\(Batch element 3\): The factorization could not be completed'):
            torch.linalg.cholesky_ex(A, check_errors=True)

    def _test_addr_vs_numpy(self, device, dtype, beta=1, alpha=1):
        def check(m, a, b, beta, alpha):
            if dtype == torch.bfloat16:
                a_np = a.to(torch.double).cpu().numpy()
                b_np = b.to(torch.double).cpu().numpy()
                m_np = m.to(torch.double).cpu().numpy()
                exact_dtype = False
            else:
                a_np = a.cpu().numpy()
                b_np = b.cpu().numpy()
                m_np = m.cpu().numpy()
                exact_dtype = True
            if beta == 0:
                expected = alpha * np.outer(a_np, b_np)
            else:
                expected = beta * m_np + alpha * np.outer(a_np, b_np)

            res = torch.addr(m, a, b, beta=beta, alpha=alpha)
            self.assertEqual(res, expected, exact_dtype=exact_dtype)

            # Test out variant
            out = torch.empty_like(res)
            torch.addr(m, a, b, beta=beta, alpha=alpha, out=out)
            self.assertEqual(out, expected, exact_dtype=exact_dtype)

        m = make_tensor((50, 50), device=device, dtype=dtype, low=-2, high=2)
        a = make_tensor((50,), device=device, dtype=dtype, low=-2, high=2)
        b = make_tensor((50,), device=device, dtype=dtype, low=-2, high=2)

        check(m, a, b, beta, alpha)

        # test transpose
        m_transpose = torch.transpose(m, 0, 1)
        check(m_transpose, a, b, beta, alpha)

        # test 0 strided tensor
        zero_strided = make_tensor((1,), device=device, dtype=dtype, low=-2, high=2).expand(50)
        check(m, zero_strided, b, beta, alpha)

        # test scalar
        m_scalar = torch.tensor(1, device=device, dtype=dtype)
        check(m_scalar, a, b, beta, alpha)

        # test nans and infs are not propagated to the output when beta == 0
        float_and_complex_dtypes = floating_and_complex_types_and(torch.half, torch.bfloat16)
        if beta == 0 and dtype in float_and_complex_dtypes:
            m[0][10] = m[10][10] = m[20][20] = float('inf')
            m[1][10] = m[11][10] = m[21][20] = float('nan')
        check(m, a, b, 0, alpha)

    @dtypes(torch.bool)
    def test_addr_bool(self, device, dtype):
        self._test_addr_vs_numpy(device, dtype, beta=True, alpha=False)
        self._test_addr_vs_numpy(device, dtype, beta=False, alpha=True)
        self._test_addr_vs_numpy(device, dtype, beta=False, alpha=False)
        self._test_addr_vs_numpy(device, dtype, beta=True, alpha=True)

    @dtypes(*integral_types())
    def test_addr_integral(self, device, dtype):
        with self.assertRaisesRegex(RuntimeError,
                                    'argument beta must not be a floating point number.'):
            self._test_addr_vs_numpy(device, dtype, beta=2., alpha=1)
        with self.assertRaisesRegex(RuntimeError,
                                    'argument alpha must not be a floating point number.'):
            self._test_addr_vs_numpy(device, dtype, beta=2, alpha=1.)
        with self.assertRaisesRegex(RuntimeError,
                                    'Boolean beta only supported for Boolean results.'):
            self._test_addr_vs_numpy(device, dtype, beta=True, alpha=1)
        with self.assertRaisesRegex(RuntimeError,
                                    'Boolean alpha only supported for Boolean results.'):
            self._test_addr_vs_numpy(device, dtype, beta=2, alpha=True)

        # when beta is zero
        self._test_addr_vs_numpy(device, dtype, beta=0, alpha=2)
        # when beta is not zero
        self._test_addr_vs_numpy(device, dtype, beta=2, alpha=2)

    @precisionOverride({torch.bfloat16: 1e-1})
    @dtypes(*floating_and_complex_types_and(torch.half, torch.bfloat16))
    def test_addr_float_and_complex(self, device, dtype):
        with self.assertRaisesRegex(RuntimeError,
                                    'Boolean beta only supported for Boolean results.'):
            self._test_addr_vs_numpy(device, dtype, beta=True, alpha=1)
        with self.assertRaisesRegex(RuntimeError,
                                    'Boolean alpha only supported for Boolean results.'):
            self._test_addr_vs_numpy(device, dtype, beta=2, alpha=True)

        # when beta is zero
        self._test_addr_vs_numpy(device, dtype, beta=0., alpha=2)
        # when beta is not zero
        self._test_addr_vs_numpy(device, dtype, beta=0.5, alpha=2)
        if dtype in complex_types():
            self._test_addr_vs_numpy(device, dtype, beta=(0 + 0.1j), alpha=(0.2 - 0.2j))

    @dtypes(*itertools.product(all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool),
                               all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool)))
    def test_outer_type_promotion(self, device, dtypes):
        a = torch.randn(5).to(device=device, dtype=dtypes[0])
        b = torch.randn(5).to(device=device, dtype=dtypes[1])
        for op in (torch.outer, torch.Tensor.outer, torch.ger, torch.Tensor.ger):
            result = op(a, b)
            self.assertEqual(result.dtype, torch.result_type(a, b))

    # don't use @dtypes decorator to avoid generating ~1700 tests per device
    def test_addr_type_promotion(self, device):
        for dtypes0, dtypes1, dtypes2 in product(all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool), repeat=3):
            a = make_tensor((5,), device=device, dtype=dtypes0, low=-2, high=2)
            b = make_tensor((5,), device=device, dtype=dtypes1, low=-2, high=2)
            m = make_tensor((5, 5), device=device, dtype=dtypes2, low=-2, high=2)

            desired_dtype = torch.promote_types(torch.promote_types(dtypes0, dtypes1),
                                                dtypes2)
            for op in (torch.addr, torch.Tensor.addr):
                result = op(m, a, b)
                self.assertEqual(result.dtype, desired_dtype)

    # Tests migrated from test_torch.py
    # 1) test the shape of the result tensor when there is empty input tensor
    # 2) test the Runtime Exception when there is scalar input tensor
    def test_outer_ger_addr_legacy_tests(self, device):
        for size in ((0, 0), (0, 5), (5, 0)):
            a = torch.rand(size[0], device=device)
            b = torch.rand(size[1], device=device)

            self.assertEqual(torch.outer(a, b).shape, size)
            self.assertEqual(torch.ger(a, b).shape, size)

            m = torch.empty(size, device=device)
            self.assertEqual(torch.addr(m, a, b).shape, size)

        m = torch.randn(5, 6, device=device)
        a = torch.randn(5, device=device)
        b = torch.tensor(6, device=device)
        self.assertRaises(RuntimeError, lambda: torch.outer(a, b))
        self.assertRaises(RuntimeError, lambda: torch.outer(b, a))
        self.assertRaises(RuntimeError, lambda: torch.ger(a, b))
        self.assertRaises(RuntimeError, lambda: torch.ger(b, a))
        self.assertRaises(RuntimeError, lambda: torch.addr(m, a, b))
        self.assertRaises(RuntimeError, lambda: torch.addr(m, b, a))

    # Tests torch.det and its alias, torch.linalg.det, vs. NumPy
    @skipCPUIfNoLapack
    @dtypes(torch.double, torch.cdouble)
    def test_det(self, device, dtype):
        tensors = (
            torch.randn((2, 2), device=device, dtype=dtype),
            torch.randn((129, 129), device=device, dtype=dtype),
            torch.randn((3, 52, 52), device=device, dtype=dtype),
            torch.randn((4, 2, 26, 26), device=device, dtype=dtype))

        ops = (torch.det, torch.Tensor.det,
               torch.linalg.det)
        for t in tensors:
            expected = np.linalg.det(t.cpu().numpy())
            for op in ops:
                actual = op(t)
                self.assertEqual(actual, expected)
                self.compare_with_numpy(op, np.linalg.det, t)

        # NOTE: det requires a 2D+ tensor
        t = torch.randn(1, device=device, dtype=dtype)
        with self.assertRaises(RuntimeError):
            op(t)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.double, torch.cdouble)
    def test_det_backward(self, device, dtype):
        # Regression test for #80761.
        input = torch.tensor([[0.]], device=device, dtype=dtype, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(torch.det, inputs=input))

        # When A has 0 elements (e.g. empty batch), backward should return a
        # zeros tensor with the same shape as A, not an undefined tensor.
        for shape in [(0, 3, 3), (2, 0, 0)]:
            A = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
            det = torch.linalg.det(A)
            det.backward(torch.ones_like(det))
            self.assertIsNotNone(A.grad)
            self.assertEqual(A.grad.shape, A.shape)
            self.assertEqual(A.grad, torch.zeros_like(A))

    @skipIfTorchDynamo("dynamo cannot trace the functorch transforms and autograd.functional used here")
    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_det_slogdet_solve_second_order_forward_ad(self, device, dtype):
        # Regression test for https://github.com/pytorch/pytorch/issues/192540:
        # the JVPs of det/slogdet/solve reused the saved non-differentiable LU,
        # so second derivatives taken through a JVP silently dropped the
        # A-dependence. Checks forward-over-forward against the autograd
        # Hessian and classic-API reverse-over-forward against jvp-of-grad,
        # neither of which routes through the fixed path.
        # Also covers https://github.com/pytorch/pytorch/issues/192521: under
        # torch.func the det backward must avoid the SVD-adjugate branch, whose
        # 1/(S_i^2 - S_j^2) terms are silently wrong for clustered singular
        # values and NaN for an exact tie.
        gen = torch.Generator(device=device).manual_seed(0)
        A = torch.randn(3, 3, generator=gen, device=device, dtype=dtype)
        A = A + 3 * torch.eye(3, device=device, dtype=dtype)
        V = torch.randn(3, 3, generator=gen, device=device, dtype=dtype)
        b = torch.randn(3, generator=gen, device=device, dtype=dtype)
        c = torch.randn(3, generator=gen, device=device, dtype=dtype)
        fns = (
            torch.linalg.det,
            lambda X: torch.linalg.slogdet(X).logabsdet,
            lambda X: c @ torch.linalg.solve(X, b),
        )
        for f in fns:
            H = torch.func.jacfwd(torch.func.jacfwd(f))(A)
            Href = torch.autograd.functional.hessian(f, A)
            self.assertEqual(H, Href, atol=1e-9, rtol=1e-7)
            Ag = A.clone().requires_grad_()
            with fwAD.dual_level():
                tangent = fwAD.unpack_dual(f(fwAD.make_dual(Ag, V)))[1]
            g = torch.autograd.grad(tangent, Ag)[0]
            g_ref = torch.func.jvp(torch.func.grad(f), (A,), (V,))[1]
            self.assertEqual(g, g_ref, atol=1e-9, rtol=1e-7)
        # Singular inputs raise in the differentiable recompute instead of
        # silently returning wrong finite numbers.
        S = torch.diag(torch.tensor([1.0, 0.0], device=device, dtype=dtype))
        Vs = torch.eye(2, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "singular"):
            torch.func.jvp(lambda X: torch.func.jvp(
                torch.linalg.det, (X,), (Vs,))[1], (S,), (Vs,))
        # Q has singular values approx (2, 2 - 9e-16, 1), a tight cluster; the
        # identity is an exact threefold tie.
        Q = torch.tensor(
            [[0.36499817017502284, -1.7968303440068301, -0.66579697838921992],
             [1.7322951423447641, 0.2662708516337266, -0.36118249842996208],
             [-0.37828499755800576, -0.82543622292798269, 1.0808549916157837]],
            device=device, dtype=dtype)
        for M in (Q, torch.eye(3, device=device, dtype=dtype)):
            H = torch.func.hessian(torch.linalg.det)(M)
            self.assertFalse(torch.isnan(H).any())
            Href = torch.autograd.functional.hessian(torch.linalg.det, M)
            self.assertEqual(H, Href, atol=1e-9, rtol=1e-7)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-4, torch.complex64: 1e-4})
    def test_eigh(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_matrix

        def run_test(shape, batch, uplo):
            matrix = random_hermitian_matrix(shape, *batch, dtype=dtype, device=device)
            expected_w, expected_v = np.linalg.eigh(matrix.cpu().numpy(), UPLO=uplo)
            actual_w, actual_v = torch.linalg.eigh(matrix, UPLO=uplo)
            self.assertEqual(actual_w, expected_w)
            # sign of eigenvectors is not unique and therefore absolute values are compared
            self.assertEqual(abs(actual_v), abs(expected_v))
            # additionally we can multiply the eigenvector with a phase factor e^{i\phi} and then compare the values
            # let's choose the convention that the first element of the eigenvectors from torch and numpy be the same
            # for real inputs, this phase factor is plus or minus one
            if matrix.numel() > 0:
                phase = torch.from_numpy(expected_v[..., 0, :]).to(device=device).div(actual_v[..., 0, :])
                actual_v_rotated = actual_v * phase.unsqueeze(-2).expand_as(actual_v)
                self.assertEqual(actual_v_rotated, expected_v)

            # check the out= variant
            out_w = torch.empty_like(actual_w)
            out_v = torch.empty_like(actual_v)
            ans_w, ans_v = torch.linalg.eigh(matrix, UPLO=uplo, out=(out_w, out_v))
            self.assertEqual(ans_w, out_w)
            self.assertEqual(ans_v, out_v)
            self.assertEqual(ans_w, actual_w)
            self.assertEqual(abs(ans_v), abs(actual_v))

        shapes = (0, 3, 5)
        batches = ((), (3, ), (2, 2))
        uplos = ["U", "L"]
        for shape, batch, uplo in itertools.product(shapes, batches, uplos):
            run_test(shape, batch, uplo)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-4, torch.complex64: 1e-4})
    def test_eigh_lower_uplo(self, device, dtype):
        def run_test(shape, batch, uplo):
            # check lower case uplo
            # use non-symmetric input to check whether uplo argument is working as intended
            matrix = torch.randn(shape, shape, *batch, dtype=dtype, device=device)
            expected_w, expected_v = np.linalg.eigh(matrix.cpu().numpy(), UPLO=uplo)
            actual_w, actual_v = torch.linalg.eigh(matrix, UPLO=uplo)
            self.assertEqual(actual_w, expected_w)
            self.assertEqual(abs(actual_v), abs(expected_v))

        uplos = ["u", "l"]
        for uplo in uplos:
            run_test(3, (2, 2), uplo)

    # Audit other batched cuSOLVER APIs for the batch-boundary failures seen
    # with XsyevBatched (see #166004 and #203815). Keep these small enough
    # for regular CUDA CI rather than relying on largeTensorTest.
    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float32)
    @parametrize("batch_size", [65535, 65536, 100000])
    def test_cusolver_gesvdj_batched_boundary(self, device, dtype, batch_size):
        # The small-matrix SVD path dispatches to gesvdjBatched.
        scales = torch.linspace(1.0, 2.0, batch_size, device=device, dtype=dtype)
        a = torch.zeros((batch_size, 2, 2), device=device, dtype=dtype)
        a[:, 0, 0] = 3 * scales
        a[:, 1, 1] = scales
        u, singular, vh = torch.linalg.svd(a)
        self.assertEqual(singular[:, 0], 3 * scales)
        self.assertEqual(singular[:, 1], scales)
        self.assertEqual(u @ torch.diag_embed(singular) @ vh, a, atol=1e-5, rtol=1e-5)

    @skipCPUIfNoLapack
    @skipCUDAIfRocm
    @skipCUDAIfNoCusolver
    @dtypes(torch.float32)
    @parametrize("batch_size", [65535, 65536, 100000])
    def test_cusolver_potrf_batched_boundary(self, device, dtype, batch_size):
        # potrfBatched already chunks at 65535; verify the pointer and info
        # offsets across the boundary and on the final partial chunk.
        scales = torch.linspace(1.0, 2.0, batch_size, device=device, dtype=dtype)
        a = torch.zeros((batch_size, 2, 2), device=device, dtype=dtype)
        a[:, 0, 0] = 9 * scales.square()
        a[:, 1, 1] = scales.square()
        factor, info = torch.linalg.cholesky_ex(a)
        self.assertEqual(info, torch.zeros_like(info))
        self.assertEqual(factor[:, 0, 0], 3 * scales, atol=1e-5, rtol=1e-5)
        self.assertEqual(factor[:, 1, 1], scales, atol=1e-5, rtol=1e-5)
        self.assertEqual(factor @ factor.mH, a, atol=1e-5, rtol=1e-5)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_eigh_errors_and_warnings(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_matrix

        # eigh requires a square matrix
        t = torch.randn(2, 3, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.linalg.eigh(t)

        # eigh requires 'uplo' parameter to be 'U' or 'L'
        t = torch.randn(3, 3, device=device, dtype=dtype)
        for uplo in ["a", "wrong"]:
            with self.assertRaisesRegex(RuntimeError, "be 'L' or 'U'"):
                torch.linalg.eigh(t, UPLO=uplo)
            with self.assertRaisesRegex(ValueError, "be 'L' or 'U'"):
                np.linalg.eigh(t.cpu().numpy(), UPLO=uplo)

        # if non-empty out tensor with wrong shape is passed a warning is given
        a = random_hermitian_matrix(3, dtype=dtype, device=device)
        real_dtype = a.real.dtype if dtype.is_complex else dtype
        out_w = torch.empty(7, 7, dtype=real_dtype, device=device)
        out_v = torch.empty(7, 7, dtype=dtype, device=device)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.eigh(a, out=(out_w, out_v))
            # Check warning occurs
            self.assertEqual(len(w), 2)
            self.assertTrue("An output with one or more elements was resized" in str(w[-2].message))
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should be safely castable
        out_w = torch.empty(0, dtype=real_dtype, device=device)
        out_v = torch.empty(0, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got int instead"):
            torch.linalg.eigh(a, out=(out_w, out_v))

        out_w = torch.empty(0, dtype=torch.int, device=device)
        out_v = torch.empty(0, dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got int instead"):
            torch.linalg.eigh(a, out=(out_w, out_v))

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out_w = torch.empty(0, device=wrong_device, dtype=dtype)
            out_v = torch.empty(0, device=device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.eigh(a, out=(out_w, out_v))
            out_w = torch.empty(0, device=device, dtype=dtype)
            out_v = torch.empty(0, device=wrong_device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.eigh(a, out=(out_w, out_v))

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double)
    def test_eigh_svd_illcondition_matrix_input_should_not_crash(self, device, dtype):
        # See https://github.com/pytorch/pytorch/issues/94772, https://github.com/pytorch/pytorch/issues/105359
        # This test crashes with `cusolver error: CUSOLVER_STATUS_EXECUTION_FAILED` on cuda 11.8,
        # but passes on cuda 12.1 update 1 or later.
        a = torch.ones(512, 512, dtype=dtype, device=device)
        a[0, 0] = 1.0e-5
        a[-1, -1] = 1.0e5

        eigh_out = torch.linalg.eigh(a)
        svd_out = torch.linalg.svd(a)

        # Matrix input a is too ill-conditioned.
        # We'll just compare the first two singular values/eigenvalues. They are 1.0e5 and 511.0
        # The precision override with tolerance of 1.0 makes sense since ill-conditioned inputs are hard to converge
        # to exact values.
        self.assertEqual(eigh_out.eigenvalues.sort(descending=True).values[:2], [1.0e5, 511.0], atol=1.0, rtol=1.0e-2)
        self.assertEqual(svd_out.S[:2], [1.0e5, 511.0], atol=1.0, rtol=1.0e-2)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-4, torch.complex64: 1e-4})
    def test_eigvalsh(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_matrix

        def run_test(shape, batch, uplo):
            matrix = random_hermitian_matrix(shape, *batch, dtype=dtype, device=device)
            expected_w = np.linalg.eigvalsh(matrix.cpu().numpy(), UPLO=uplo)
            actual_w = torch.linalg.eigvalsh(matrix, UPLO=uplo)
            self.assertEqual(actual_w, expected_w)

            # check the out= variant
            out = torch.empty_like(actual_w)
            ans = torch.linalg.eigvalsh(matrix, UPLO=uplo, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(ans, actual_w)

        shapes = (0, 3, 5)
        batches = ((), (3, ), (2, 2))
        uplos = ["U", "L"]
        for shape, batch, uplo in itertools.product(shapes, batches, uplos):
            run_test(shape, batch, uplo)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_eigvalsh_errors_and_warnings(self, device, dtype):
        # eigvalsh requires a square matrix
        t = torch.randn(2, 3, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.linalg.eigvalsh(t)

        # eigvalsh requires 'uplo' parameter to be 'U' or 'L'
        t = torch.randn(3, 3, device=device, dtype=dtype)
        for uplo in ["a", "wrong"]:
            with self.assertRaisesRegex(RuntimeError, "be 'L' or 'U'"):
                torch.linalg.eigvalsh(t, UPLO=uplo)
            with self.assertRaisesRegex(ValueError, "be 'L' or 'U'"):
                np.linalg.eigvalsh(t.cpu().numpy(), UPLO=uplo)

        # if non-empty out tensor with wrong shape is passed a warning is given
        real_dtype = t.real.dtype if dtype.is_complex else dtype
        out = torch.empty_like(t).to(real_dtype)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.eigvalsh(t, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should be safely castable
        out = torch.empty(0, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got int instead"):
            torch.linalg.eigvalsh(t, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, device=wrong_device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.eigvalsh(t, out=out)

    @dtypes(*floating_and_complex_types())
    def test_kron(self, device, dtype):

        def run_test_case(a_shape, b_shape):
            a = torch.rand(a_shape, dtype=dtype, device=device)
            b = torch.rand(b_shape, dtype=dtype, device=device)

            expected = np.kron(a.cpu().numpy(), b.cpu().numpy())
            result = torch.kron(a, b)
            self.assertEqual(result, expected)

            # check the out= variant
            out = torch.empty_like(result)
            ans = torch.kron(a, b, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(ans, result)

        shapes = [(4,), (2, 2), (1, 2, 3), (1, 2, 3, 3)]
        for a_shape, b_shape in itertools.product(shapes, reversed(shapes)):
            run_test_case(a_shape, b_shape)

    @dtypes(*floating_and_complex_types())
    def test_kron_empty(self, device, dtype):

        def run_test_case(empty_shape):
            a = torch.eye(3, dtype=dtype, device=device)
            b = torch.empty(empty_shape, dtype=dtype, device=device)
            result = torch.kron(a, b)
            expected = np.kron(a.cpu().numpy(), b.cpu().numpy())
            self.assertEqual(result, expected)

            # NumPy doesn't work if the first argument is empty
            result = torch.kron(b, a)
            self.assertEqual(result.shape, expected.shape)

        empty_shapes = [(0,), (2, 0), (1, 0, 3)]
        for empty_shape in empty_shapes:
            run_test_case(empty_shape)

    @dtypes(*floating_and_complex_types())
    def test_kron_errors_and_warnings(self, device, dtype):
        # if non-empty out tensor with wrong shape is passed a warning is given
        a = torch.eye(3, dtype=dtype, device=device)
        b = torch.ones((2, 2), dtype=dtype, device=device)
        out = torch.empty_like(a)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.kron(a, b, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should match
        out = torch.empty_like(a).to(torch.int)
        with self.assertRaisesRegex(RuntimeError, "can't be cast to the desired output type"):
            torch.kron(a, b, out=out)

    # This test confirms that torch.linalg.norm's dtype argument works
    # as expected, according to the function's documentation
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble, torch.bfloat16, torch.float16)
    def test_norm_dtype(self, device, dtype):
        make_arg = partial(make_tensor, dtype=dtype, device=device)

        def run_test_case(input_size, ord, keepdim, to_dtype):
            msg = (
                f'input_size={input_size}, ord={ord}, keepdim={keepdim}, '
                f'dtype={dtype}, to_dtype={to_dtype}')
            input = make_arg(input_size)
            result = torch.linalg.norm(input, ord, keepdim=keepdim)
            self.assertEqual(result.dtype, input.real.dtype, msg=msg)

            result_out = torch.empty((0), dtype=result.dtype, device=device)
            torch.linalg.norm(input, ord, keepdim=keepdim, out=result_out)
            self.assertEqual(result, result_out, msg=msg)

            result = torch.linalg.norm(input.to(to_dtype), ord, keepdim=keepdim)
            result_with_dtype = torch.linalg.norm(input, ord, keepdim=keepdim, dtype=to_dtype)
            self.assertEqual(result, result_with_dtype, msg=msg)

            result_out_with_dtype = torch.empty_like(result_with_dtype)
            torch.linalg.norm(input, ord, keepdim=keepdim, dtype=to_dtype, out=result_out_with_dtype)
            self.assertEqual(result_with_dtype, result_out_with_dtype, msg=msg)

        ord_vector = [0, 1, -1, 2, -2, 3, -3, 4.5, -4.5, inf, -inf, None]

        # In these orders we are computing the 10-th power and 10-th root of numbers.
        # We avoid them for half-precision types as it makes the tests above too badly conditioned
        if dtype != torch.float16 and dtype != torch.bfloat16:
            ord_vector.extend([0.1, -0.1])
        ord_matrix = ['fro', 'nuc', 1, -1, 2, -2, inf, -inf, None]
        S = 10

        if dtype == torch.cfloat:
            norm_dtypes = (torch.cfloat, torch.cdouble)
        elif dtype == torch.cdouble:
            norm_dtypes = (torch.cdouble,)
        elif dtype in (torch.float16, torch.bfloat16, torch.float):
            norm_dtypes = (torch.float, torch.double)
        elif dtype == torch.double:
            norm_dtypes = (torch.double,)
        else:
            raise RuntimeError("Unsupported dtype")

        for ord, keepdim, norm_dtype in product(ord_vector, (True, False), norm_dtypes):
            run_test_case((S,) , ord, keepdim, norm_dtype)

        for ord, keepdim, norm_dtype in product(ord_matrix, (True, False), norm_dtypes):
            if ord in [2, -2, 'nuc']:
                # We need torch.svdvals
                if dtype == torch.float16 or dtype == torch.bfloat16:
                    continue

                # We need LAPACK or equivalent
                if ((torch.device(device).type == 'cuda' and not torch.cuda.has_magma and not has_cusolver()) or
                   (torch.device(device).type == 'cpu' and not torch._C.has_lapack)):
                    continue
            run_test_case((S, S) , ord, keepdim, norm_dtype)

    # This test confirms torch.linalg.norm bfloat16 and half get right result.
    @dtypes(torch.bfloat16, torch.float16)
    def test_norm_bfloat16_and_half(self, device, dtype):
        make_arg = partial(make_tensor, dtype=dtype, device=device)

        def run_test_case(input_size, ord, keepdim):
            msg = (
                f'input_size={input_size}, ord={ord}, keepdim={keepdim}, '
                f'dtype={dtype}')
            input = make_arg(input_size).fill_(1)
            result_ref = torch.linalg.norm(input.float(), ord, keepdim=keepdim).to(dtype=dtype)
            result = torch.linalg.norm(input, ord, keepdim=keepdim)
            self.assertEqual(result_ref, result, msg=msg)

        ord_vector = [0, 1, -1, 2, -2, 3, -3, 4.5, -4.5, inf, -inf, None]
        for S, ord, keepdim in product((10, 2049), ord_vector, (True, False)):
            run_test_case((S,) , ord, keepdim, )

    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble, torch.bfloat16, torch.float16)
    def test_vector_norm(self, device, dtype):
        # have to use torch.randn(...).to(bfloat16) instead of
        # This test compares torch.linalg.vector_norm's output with
        # torch.linalg.norm given a flattened tensor
        ord_vector = [0, 0.9, 1, 2, 3, inf, -0.5, -1, -2, -3, -inf, 1 + 2j]
        input_sizes = [
            (1, ),
            (10, ),
            (4, 5),
            (3, 4, 5),
            (0, ),
            (0, 10),
            (0, 0),
            (10, 0, 10),
        ]

        def vector_norm_reference(input, ord, dim=None, keepdim=False, dtype=None):
            if dim is None:
                input_maybe_flat = input.flatten(0, -1)
            else:
                input_maybe_flat = input

            result = torch.linalg.norm(input_maybe_flat, ord, dim=dim, keepdim=keepdim, dtype=dtype)
            if keepdim and dim is None:
                result = result.reshape([1] * input.dim())
            return result

        def run_test_case(input, ord, dim, keepdim, norm_dtype):
            if isinstance(ord, complex):
                error_msg = "Expected a non-complex scalar"
                with self.assertRaisesRegex(RuntimeError, error_msg):
                    torch.linalg.vector_norm(input, ord, dim=dim, keepdim=keepdim, dtype=norm_dtype)
            elif (input.numel() == 0 and
                  (ord < 0. or ord == inf) and
                  (dim is None or input.shape[dim] == 0)):
                # The operation does not have an identity.
                error_msg = "linalg.vector_norm cannot compute"
                with self.assertRaisesRegex(RuntimeError, error_msg):
                    torch.linalg.vector_norm(input, ord, dim=dim, keepdim=keepdim)
            else:
                msg = (f'input.size()={input.size()}, ord={ord}, dim={dim}, '
                       f'keepdim={keepdim}, dtype={dtype}, norm_dtype={norm_dtype}')
                result_dtype_reference = vector_norm_reference(input, ord, dim=dim, keepdim=keepdim, dtype=norm_dtype)
                result_dtype = torch.linalg.vector_norm(input, ord, dim=dim, keepdim=keepdim, dtype=norm_dtype)
                if dtype.is_complex:
                    result_dtype_reference = result_dtype_reference.real
                self.assertEqual(result_dtype, result_dtype_reference, msg=msg)

                if norm_dtype is not None:
                    ref = torch.linalg.vector_norm(input.to(norm_dtype), ord, dim=dim, keepdim=keepdim)
                    actual = torch.linalg.vector_norm(input, ord, dim=dim, keepdim=keepdim, dtype=norm_dtype)
                    self.assertEqual(ref, actual, msg=msg)

        if dtype == torch.cfloat:
            norm_dtypes = (None, torch.cfloat, torch.cdouble)
        elif dtype == torch.cdouble:
            norm_dtypes = (None, torch.cdouble)
        elif dtype in (torch.float16, torch.bfloat16, torch.float):
            norm_dtypes = (None, torch.float, torch.double)
        elif dtype == torch.double:
            norm_dtypes = (None, torch.double)
        else:
            raise RuntimeError("Unsupported dtype")

        for amp in [False, True]:
            with torch.autocast(device_type=device, enabled=amp):
                for input_size, ord, keepdim, norm_dtype in product(input_sizes, ord_vector, [True, False], norm_dtypes):
                    input = make_tensor(input_size, dtype=dtype, device=device, low=-9, high=9)
                    for dim in [None, random.randint(0, len(input_size) - 1)]:
                        run_test_case(
                            input,
                            ord,
                            dim,
                            keepdim,
                            norm_dtype)

    def test_vector_norm_dim_tuple_arg(self, device):
        test_cases = [
            # input size, dim, error, error message
            ((4, ), (0, ), None, None),
            ((4, ), (1, ), IndexError, r'Dimension out of range'),
            ((4, ), (-2, ), IndexError, r'Dimension out of range'),
            ((4, 3), (0, -1), None, None),
            ((4, 3), (0, 0), RuntimeError, r'dim 0 appears multiple times in the list of dims'),
            ((4, 3), (0, -2), RuntimeError, r'dim 0 appears multiple times in the list of dims'),
            ((4, 3), (0, 1.0), TypeError, r"argument 'dim' must be tuple of ints"),
            ((4, 3), (None, ), TypeError, r"argument 'dim' must be tuple of ints"),
        ]
        for input_size, dim_tuple, error, error_msg in test_cases:
            input = torch.randn(input_size, device=device)
            # vector_norm should accept a tuple or a list for dim arg
            for dim in [dim_tuple, list(dim_tuple)]:
                if error is None:
                    torch.linalg.vector_norm(input, dim=dim)
                else:
                    with self.assertRaises(error, msg=error_msg):
                        torch.linalg.vector_norm(input, dim=dim)

    # This test compares torch.linalg.norm and numpy.linalg.norm to ensure that
    # their vector norm results match
    @dtypes(torch.float, torch.double)
    def test_norm_vector(self, device, dtype):
        def run_test_case(input, p, dim, keepdim):
            result = torch.linalg.norm(input, ord, dim, keepdim)
            input_numpy = input.cpu().numpy()
            result_numpy = np.linalg.norm(input_numpy, ord, dim, keepdim)

            msg = f'input.size()={input.size()}, ord={ord}, dim={dim}, keepdim={keepdim}, dtype={dtype}'
            self.assertEqual(result, result_numpy, msg=msg)

            result_out = torch.empty_like(result)
            torch.linalg.norm(input, ord, dim, keepdim, out=result_out)
            self.assertEqual(result, result_out, msg=msg)

        ord_vector = [0, 1, -1, 2, -2, 3, -3, 4.5, -4.5, inf, -inf]
        S = 10
        test_cases = [
            # input size, p settings, dim
            ((S, ), ord_vector, None),
            ((S, ), ord_vector, 0),
            ((S, S, S), ord_vector, 0),
            ((S, S, S), ord_vector, 1),
            ((S, S, S), ord_vector, 2),
            ((S, S, S), ord_vector, -1),
            ((S, S, S), ord_vector, -2),
        ]
        L = 1_000_000
        if dtype == torch.double:
            test_cases.append(((L, ), ord_vector, None))
        for keepdim in [True, False]:
            for input_size, ord_settings, dim in test_cases:
                input = torch.randn(*input_size, dtype=dtype, device=device)
                for ord in ord_settings:
                    run_test_case(input, ord, dim, keepdim)

    # This test compares torch.linalg.norm, torch.linalg.matrix_norm and numpy.linalg.norm to
    # ensure that their matrix norm results match.
    @skipMeta  # https://github.com/pytorch/pytorch/issues/54082
    @dtypes(torch.float, torch.double)
    @precisionOverride({torch.float32: 2e-4})
    def test_norm_matrix(self, device, dtype):
        make_arg = partial(make_tensor, dtype=dtype, device=device)

        def run_test_case(input, ord, dim, keepdim):
            msg = f'input.size()={input.size()}, ord={ord}, dim={dim}, keepdim={keepdim}, dtype={dtype}'
            result = torch.linalg.norm(input, ord, dim, keepdim)
            input_numpy = input.cpu().numpy()
            result_numpy = np.linalg.norm(input_numpy, ord, dim, keepdim)

            result = torch.linalg.norm(input, ord, dim, keepdim)
            self.assertEqual(result, result_numpy, msg=msg)
            if ord is not None and dim is not None:
                result = torch.linalg.matrix_norm(input, ord, dim, keepdim)
                self.assertEqual(result, result_numpy, msg=msg)

        ord_matrix = [1, -1, 2, -2, inf, -inf, 'nuc', 'fro']
        S = 10
        test_cases = [
            # input size, dim
            ((S, S), None),
            ((S, S), (0, 1)),
            ((S, S), (1, 0)),
            ((S, S, S, S), (2, 0)),
            ((S, S, S, S), (-1, -2)),
            ((S, S, S, S), (-1, -3)),
            ((S, S, S, S), (-3, 2)),
        ]

        for (shape, dim), keepdim, ord in product(test_cases, [True, False], ord_matrix):
            if ord in [2, -2, 'nuc']:
                # We need torch.svdvals
                if dtype == torch.float16 or dtype == torch.bfloat16:
                    continue
                # We need LAPACK or equivalent
                if ((torch.device(device).type == 'cuda' and not torch.cuda.has_magma and not has_cusolver()) or
                   (torch.device(device).type == 'cpu' and not torch._C.has_lapack)):
                    continue
            run_test_case(make_arg(shape), ord, dim, keepdim)

    @onlyAccelerator
    @dtypes(torch.bfloat16, torch.float16)
    @dtypesIfMPS(torch.float16)
    def test_norm_fused_type_promotion(self, device, dtype):
        x = torch.randn(10, device=device, dtype=dtype)

        def profile_and_check(fn, x, kwargs):
            with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,)) as p:
                fn(x, **kwargs, dtype=torch.float)
            # smoke check that profiler returned some events
            self.assertTrue("aten::linalg_vector_norm" in (e.name for e in p.events()))
            # test that there was no explicit copy
            self.assertFalse("aten::to" in (e.name for e in p.events()))

        for f, kwargs, in zip((torch.linalg.vector_norm, torch.norm), ({}, {"p" : 2})):
            profile_and_check(f, x, kwargs)

    @skipMeta  # https://github.com/pytorch/pytorch/issues/53739
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3})
    def test_cond(self, device, dtype):
        def run_test_case(input, p):
            result = torch.linalg.cond(input, p)
            result_numpy = np.linalg.cond(input.cpu().numpy(), p)
            self.assertEqual(result, result_numpy, rtol=1e-2, atol=self.precision, exact_dtype=False)
            self.assertEqual(result.shape, result_numpy.shape)

            # test out= variant
            out = torch.empty_like(result)
            ans = torch.linalg.cond(input, p, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(ans, result)

        norm_types = [1, -1, 2, -2, inf, -inf, 'fro', 'nuc', None]
        input_sizes = [(32, 32), (2, 3, 3, 3)]
        for input_size in input_sizes:
            input = torch.randn(*input_size, dtype=dtype, device=device)
            for p in norm_types:
                run_test_case(input, p)

        # test empty batch sizes
        input_sizes = [(0, 3, 3), (0, 2, 5, 5)]
        for input_size in input_sizes:
            input = torch.randn(*input_size, dtype=dtype, device=device)
            for p in norm_types:
                run_test_case(input, p)

        # test non-square input
        input_sizes = [(16, 32), (32, 16), (2, 3, 5, 3), (2, 3, 3, 5)]
        for input_size in input_sizes:
            input = torch.randn(*input_size, dtype=dtype, device=device)
            for p in [2, -2, None]:
                run_test_case(input, p)

        # test for singular input
        a = torch.eye(3, dtype=dtype, device=device)
        a[-1, -1] = 0  # make 'a' singular
        for p in norm_types:
            try:
                run_test_case(a, p)
            except np.linalg.LinAlgError:
                # Numpy may fail to converge for some BLAS backends (although this is very rare)
                # See the discussion in https://github.com/pytorch/pytorch/issues/67675
                pass

        # test for 0x0 matrices. NumPy doesn't work for such input, we return 0
        input_sizes = [(0, 0), (2, 5, 0, 0)]
        for input_size in input_sizes:
            input = torch.randn(*input_size, dtype=dtype, device=device)
            for p in ['fro', 2]:
                expected_dtype = a.real.dtype if dtype.is_complex else dtype
                expected = torch.zeros(input_size[:-2], dtype=expected_dtype, device=device)
                actual = torch.linalg.cond(input, p)
                self.assertEqual(actual, expected)

    @skipMeta  # https://github.com/pytorch/pytorch/issues/53739
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3})
    def test_cond_errors_and_warnings(self, device, dtype):
        norm_types = [1, -1, 2, -2, inf, -inf, 'fro', 'nuc', None]

        # cond expects the input to be at least 2-dimensional
        a = torch.ones(3, dtype=dtype, device=device)
        for p in norm_types:
            with self.assertRaisesRegex(RuntimeError, r'at least 2 dimensions'):
                torch.linalg.cond(a, p)

        # for some norm types cond expects the input to be square
        a = torch.ones(3, 2, dtype=dtype, device=device)
        norm_types = [1, -1, inf, -inf, 'fro', 'nuc']
        for p in norm_types:
            with self.assertRaisesRegex(RuntimeError, r'must be batches of square matrices'):
                torch.linalg.cond(a, p)

        # if non-empty out tensor with wrong shape is passed a warning is given
        a = torch.ones((2, 2), dtype=dtype, device=device)
        for p in ['fro', 2]:
            real_dtype = a.real.dtype if dtype.is_complex else dtype
            out = torch.empty(a.shape, dtype=real_dtype, device=device)
            with warnings.catch_warnings(record=True) as w:
                # Trigger warning
                torch.linalg.cond(a, p, out=out)
                # Check warning occurs
                self.assertEqual(len(w), 1)
                self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should be safely castable
        out = torch.empty(0, dtype=torch.int, device=device)
        for p in ['fro', 2]:
            with self.assertRaisesRegex(RuntimeError, "but got result with dtype Int"):
                torch.linalg.cond(a, p, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, dtype=dtype, device=wrong_device)
            for p in ['fro', 2]:
                with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                    torch.linalg.cond(a, p, out=out)

        # for batched input if at least one matrix in the batch is not invertible,
        # we can't get the result for all other (possibly) invertible matrices in the batch without an explicit for loop.
        # this should change when at::inverse works with silent errors
        # NumPy works fine in this case because it's possible to silence the error and get the inverse matrix results
        # possibly filled with NANs
        batch_dim = 3
        a = torch.eye(3, 3, dtype=dtype, device=device)
        a = a.reshape((1, 3, 3))
        a = a.repeat(batch_dim, 1, 1)
        a[1, -1, -1] = 0  # now a[1] is singular
        for p in [1, -1, inf, -inf, 'fro', 'nuc']:
            result = torch.linalg.cond(a, p)
            self.assertEqual(result[1], float('inf'))

        # check invalid norm type
        a = torch.ones(3, 3, dtype=dtype, device=device)
        for p in ['wrong_norm', 5]:
            with self.assertRaisesRegex(ValueError, f"linalg.cond got an invalid norm type: {p}"):
                torch.linalg.cond(a, p)

        # a complex scalar is not a valid order of norm
        # https://github.com/pytorch/pytorch/issues/137466
        a = torch.ones(3, 3, dtype=dtype, device=device)
        for p in [1j, 2 + 2j]:
            with self.assertRaisesRegex(ValueError, "Expected a non-complex scalar as the order of norm"):
                torch.linalg.cond(a, p)

    # This test calls torch.linalg.norm and numpy.linalg.norm with illegal arguments
    # to ensure that they both throw errors
    @dtypes(torch.float, torch.double)
    def test_norm_errors(self, device, dtype):
        def run_error_test_case(input, ord, dim, keepdim, error_type, error_regex):
            test_case_info = (
                f'test case input.size()={input.size()}, ord={ord}, dim={dim}, '
                f'keepdim={keepdim}, dtype={dtype}')

            with self.assertRaisesRegex(error_type, error_regex, msg=test_case_info):
                torch.linalg.norm(input, ord, dim, keepdim)

            input_numpy = input.cpu().numpy()

            msg = f'numpy does not raise error but pytorch does, for case "{test_case_info}"'
            with self.assertRaises(Exception, msg=test_case_info):
                np.linalg.norm(input_numpy, ord, dim, keepdim)

        S = 10
        error_test_cases = [
            # input size, p settings, dim, error type, error regex
            ((S, ), ['fro', 'nuc'], None, RuntimeError, r'A must have at least 2 dimensions'),
            ((S, S), [3.5], None, RuntimeError, r'matrix_norm: Order 3.5 not supported'),
            ((S, S), [0], None, RuntimeError, r'matrix_norm: Order 0 not supported'),
            ((S, S), ['fail'], None, RuntimeError, r'matrix_norm: Order fail not supported'),
            ((S, S), ['fro', 'nuc'], 0, RuntimeError, r'matrix_norm: dim must be a 2-tuple'),
            ((S, S), ['fro', 'nuc', 2], (0, 0), RuntimeError, r'dims must be different'),
            ((S, S), ['fro', 'nuc', 2], (-1, 1), RuntimeError, r'dims must be different'),
            ((S, S), ['fro', 'nuc', 2], (0, 4), IndexError, r'Dimension out of range'),
            ((S, ), [0], (4, ), IndexError, r'Dimension out of range'),
            ((S, ), [None], (0, 0), RuntimeError, r'dim 0 appears multiple times'),
            ((S, S, S), [1], (0, 1, 2), RuntimeError, r"If dim is specified, it must be of length 1 or 2."),
            ((S, S, S), [1], None, RuntimeError, r"If dim is not specified but ord is, the input must be 1D or 2D"),
        ]
        for keepdim in [True, False]:
            for input_size, ord_settings, dim, error_type, error_regex in error_test_cases:
                input = torch.randn(*input_size, dtype=dtype, device=device)
                for ord in ord_settings:
                    run_error_test_case(input, ord, dim, keepdim, error_type, error_regex)

    # Test complex number inputs for linalg.norm
    @skipCPUIfNoLapack
    @dtypes(torch.cfloat, torch.cdouble)
    @precisionOverride({torch.cfloat: 5e-4})
    def test_norm_complex(self, device, dtype):
        def gen_error_message(input_size, ord, keepdim, dim=None):
            return f"complex norm failed for input size {input_size}, ord={ord}, keepdim={keepdim}, dim={dim}"

        vector_ords = [None, 0, 1, 2, 3, inf, -1, -2, -3, -inf]
        matrix_ords = [None, 'fro', 'nuc', 1, 2, inf, -1, -2, -inf]

        # Test supported ords
        for keepdim in [False, True]:
            # vector norm
            x = torch.randn(25, device=device, dtype=dtype)
            xn = x.cpu().numpy()
            for ord in vector_ords:
                res = torch.linalg.norm(x, ord, keepdim=keepdim).cpu()
                expected = np.linalg.norm(xn, ord, keepdims=keepdim)
                msg = gen_error_message(x.size(), ord, keepdim)
                self.assertEqual(res.shape, expected.shape, msg=msg)
                self.assertEqual(res, expected, msg=msg, exact_dtype=False)

                res_out = torch.tensor([], device=device, dtype=res.dtype)
                torch.linalg.norm(x, ord, keepdim=keepdim, out=res_out)
                self.assertEqual(res_out.shape, expected.shape, msg=msg)
                self.assertEqual(res_out, expected, msg=msg)

            # matrix norm
            x = torch.randn(25, 25, device=device, dtype=dtype)
            xn = x.cpu().numpy()
            for ord in matrix_ords:
                res = torch.linalg.norm(x, ord, keepdim=keepdim).cpu()
                expected = np.linalg.norm(xn, ord, keepdims=keepdim)
                msg = gen_error_message(x.size(), ord, keepdim)
                self.assertEqual(res.shape, expected.shape, msg=msg)
                self.assertEqual(res, expected, msg=msg, exact_dtype=False)

                res_out = torch.tensor([], device=device, dtype=res.dtype)
                torch.linalg.norm(x, ord, keepdim=keepdim, out=res_out)
                self.assertEqual(res_out.shape, expected.shape, msg=msg)
                self.assertEqual(res_out, expected, msg=msg)

    # A running float32 sum stops growing once it reaches 2**24, so a norm that
    # accumulates linearly drops every small term after a large one (#65815).
    # At 4 threads only the dim=None cases are split across threads, which checks
    # how the per-thread sums are combined. The other cases have 2 or 32 outputs,
    # and each output is still reduced by a single thread. 32 columns are enough
    # for dim=0 to take the vectorized outer sum.
    @onlyCPU
    @dtypes(torch.float)
    def test_vector_norm_keeps_small_terms(self, device, dtype):
        norm, powsum = torch.linalg.vector_norm, torch.linalg._powsum
        n = 2**16
        num_threads = torch.get_num_threads()
        try:
            for threads in (1, 4):
                torch.set_num_threads(threads)
                for ord, first in ((1, 2.0**24), (2, 2.0**12)):
                    x = torch.ones(n + 1, dtype=dtype, device=device)
                    x[0] = first
                    cols = x.unsqueeze(1).repeat(1, 32)
                    for (t, dim), fn in product(((x, None), (cols, 0), (cols.t().contiguous(), 1)), (norm, powsum)):
                        result = fn(t, ord, dim=dim)
                        expected = 2.0**24 + n
                        if fn is norm and ord == 2:
                            expected = math.sqrt(expected)
                        msg = f"threads={threads}, {fn.__name__}, ord={ord}, dim={dim}"
                        self.assertEqual(result, torch.full_like(result, expected), atol=0, rtol=1e-5, msg=msg)
                # ord=0 counts the nonzeros, so it needs more than 2**24 elements.
                x = torch.ones((), dtype=dtype, device=device).expand(2**24 + n, 2)
                for t, dim in ((x, 0), (x[:, 0], None)):
                    result = torch.linalg.vector_norm(t, 0, dim=dim)
                    msg = f"threads={threads}, dim={dim}"
                    self.assertEqual(result, torch.full_like(result, 2.0**24 + n), atol=0, rtol=0, msg=msg)
        finally:
            torch.set_num_threads(num_threads)

    # Inputs longer than two vectors plus a tail, so ord 0, 1 and 2 run through the
    # vectorized maps; small integers keep the sums exact.
    @onlyCPU
    @dtypes(torch.float, torch.half, torch.bfloat16)
    def test_vector_norm_special_values(self, device, dtype):
        base = torch.tensor([-3.0, -0.0, 2.0, 0.0, -1.0, 1.0], dtype=torch.double).repeat(12)[:67]
        for (special, i), ord in product([(None, 0)] + list(product((nan, inf, -inf), (20, 65))), (0, 1, 2)):
            x = base.clone()
            if special is not None:
                x[i] = special
            for t, dim in ((x, None), (x.unsqueeze(1).repeat(1, 32), 0)):
                expected = torch.from_numpy(np.array(np.linalg.norm(t.numpy(), ord, axis=dim))).to(dtype)
                result = torch.linalg.vector_norm(t.to(dtype=dtype, device=device), ord, dim=dim)
                msg = f"ord={ord}, dim={dim}, x[{i}]={special}"
                self.assertEqual(result, expected, atol=0, rtol=0, exact_device=False, msg=msg)

    # Test that linal.vector_norm gives the same result as numpy when inputs
    # contain extreme values (inf, -inf, nan)
    def test_vector_norm_extreme_values(self, device):
        vector_ords = [0, 1, 2, 3, inf, -1, -2, -3, -inf]
        vectors = []
        for pair in itertools.product([inf, -inf, 0.0, nan, 1.0], repeat=2):
            vectors.append(list(pair))
        for vector in vectors:
            x = torch.tensor(vector, device=device)
            x_n = x.cpu().numpy()
            for ord in vector_ords:
                msg = f'ord={ord}, vector={vector}'
                result = torch.linalg.vector_norm(x, ord=ord)
                result_n = np.linalg.norm(x_n, ord=ord)
                self.assertEqual(result, result_n, msg=msg)

    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_vector_norm_reduce_over_1D_vector(self, device, dtype):
        input_sizes_and_dims = [
            ((6, 1), -1),
            ((3, 1, 2, 1), (1, 3)),
            ((1,), None),
        ]
        orders = [float('inf'), -float('inf'), 0, 1, -1, 2, -2]
        keepdims = [True, False]

        for input_size_and_dim, ord, keepdim in product(input_sizes_and_dims, orders, keepdims):
            input_size = input_size_and_dim[0]
            dim = input_size_and_dim[1]
            if type(dim) is tuple and ord == 0:
                # skip because np.linalg.norm raises 'ValueError: Invalid norm order for matrices.'
                continue
            input = make_tensor(input_size, dtype=dtype, device=device, low=-9, high=9)
            result = torch.linalg.vector_norm(input, ord, dim, keepdim)
            result_numpy = np.linalg.norm(input.cpu().numpy(), ord, dim, keepdim)

            msg = f'input.size()={input.size()}, ord={ord}, dim={dim}, keepdim={keepdim}, dtype={dtype}'
            self.assertEqual(result, result_numpy, msg=msg)

    @dtypes(torch.float, torch.double)
    def test_powsum(self, device, dtype):
        ords = [0.5, 1, 2, 3, 4.5, -1, -2, -0.5, 0, float('inf'), float('-inf')]
        input_sizes = [(10,), (4, 5), (3, 4, 5), (0,), (0, 10)]

        for input_size, ord in product(input_sizes, ords):
            x = make_tensor(input_size, dtype=dtype, device=device, low=0.1, high=0.9)
            for dim in [None, 0, -1]:
                if dim == -1 and len(input_size) <= 1:
                    continue
                for keepdim in [True, False]:
                    result = torch.linalg._powsum(x, ord, dim=dim, keepdim=keepdim)
                    expected = x.abs().pow(ord).sum(dim=dim, keepdim=keepdim)
                    self.assertEqual(result, expected)

    # The two reduced dims cannot be merged, so the sum is built from 2**14 partial
    # sums of 2. Adding those in half or bfloat16 would stop at 4096 or 512.
    @dtypes(torch.half, torch.bfloat16)
    def test_norm_reduced_precision_accumulates_in_float(self, device, dtype):
        x = torch.ones(2**14, 3, 2, dtype=dtype, device=device)
        for fn, ord, expected in (
            (torch.linalg._powsum, 1, 2.0**15),
            (torch.linalg._powsum, 2, 2.0**15),
            (torch.linalg.vector_norm, 0, 2.0**15),
            (torch.linalg.vector_norm, 1, 2.0**15),
            (torch.linalg.vector_norm, 2, 2.0**7.5),
        ):
            result = fn(x, ord, dim=(0, 2))
            expected = torch.full((3,), expected, dtype=dtype, device=device)
            self.assertEqual(result, expected, atol=0, rtol=0, msg=f"{fn.__name__}, ord={ord}")

    # A single-element output goes through the all-reduce branch of the cascade
    # sum, which adds up each thread's chunk in float. In the sliced x, the dims
    # can't be merged, so a chunk is summed row by row; doing that in half or
    # bfloat16 would stall far below the expected values.
    @onlyCPU
    @dtypes(torch.half, torch.bfloat16)
    def test_norm_reduced_precision_all_reduce(self, device, dtype):
        x = torch.full((2**16, 3, 2), 2.0**-4, dtype=dtype, device=device)
        # ord=0 counts the nonzeros; with one row in 8 left, their count (2**15)
        # stays below float16's max of 65504.
        sparse = x.clone()
        sparse[torch.arange(2**16, device=device) % 8 != 0] = 0
        # x[:, :2] has 2**18 elements of 2**-4.
        cases = (
            (x, torch.linalg._powsum, 1, 2.0**14),
            (x, torch.linalg._powsum, 2, 2.0**10),
            (sparse, torch.linalg.vector_norm, 0, 2.0**15),
            (x, torch.linalg.vector_norm, 1, 2.0**14),
            (x, torch.linalg.vector_norm, 2, 2.0**5),
        )
        num_threads = torch.get_num_threads()
        try:
            for threads in (1, 4):
                torch.set_num_threads(threads)
                for (inp, fn, ord, value), contiguous in product(cases, (False, True)):
                    t = inp[:, :2].contiguous() if contiguous else inp[:, :2]
                    expected = torch.tensor(value, dtype=dtype, device=device)
                    msg = f"threads={threads}, contiguous={t.is_contiguous()}, {fn.__name__}, ord={ord}"
                    self.assertEqual(fn(t, ord), expected, atol=0, rtol=0, msg=msg)
        finally:
            torch.set_num_threads(num_threads)

    # Adding the elements one by one in float stops at 2**24 for bfloat16 ones and
    # at 2**14 for half 2**-10; the cascade sum gets the exact totals. One thread,
    # because per-thread partial sums would keep a linear sum exact too.
    @onlyCPU
    @dtypes(torch.half, torch.bfloat16)
    def test_norm_reduced_precision_cascade(self, device, dtype):
        n = 2**24 + 2**18
        value = 2.0**-10 if dtype == torch.half else 1.0
        x = torch.full((), value, dtype=dtype, device=device)
        num_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            fns = (torch.linalg._powsum, torch.linalg.vector_norm)
            for fn, (t, dim) in product(fns, ((x.expand(n), None), (x.expand(n, 2), 0))):
                expected = torch.full(t.shape[1:], n * value, dtype=dtype, device=device)
                self.assertEqual(fn(t, 1, dim=dim), expected, atol=0, rtol=0, msg=f"{fn.__name__}, dim={dim}")
        finally:
            torch.set_num_threads(num_threads)

    # Reducing over a size-1 dim is no real reduction, so the cascade kernel adds
    # each mapped element in its elementwise loop. vector_norm handles size-1 dims
    # before the kernel, so only _powsum gets there; slicing keeps the other dims
    # from being merged.
    @onlyCPU
    @dtypes(torch.float, torch.double, torch.half, torch.bfloat16)
    def test_powsum_size_one_dim(self, device, dtype):
        x = torch.randn(4, 1, 6, dtype=dtype, device=device)[..., :3]
        for ord in (1, 2):
            expected = x.double().abs().pow(ord).sum(1).to(dtype)
            self.assertEqual(torch.linalg._powsum(x, ord, dim=1), expected, atol=0, rtol=0, msg=f"ord={ord}")

    # _powsum ord 0 counts every element (0**0 == 1), vector_norm ord 0 only the nonzeros.
    @onlyCPU
    @dtypes(torch.float, torch.double, torch.half, torch.bfloat16)
    def test_powsum_ord_zero_counts_zeros(self, device, dtype):
        x = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device)
        for t, dim in ((x, None), (x.unsqueeze(1).repeat(1, 2), 0)):
            self.assertEqual(torch.linalg._powsum(t, 0, dim=dim), torch.full_like(t.sum(dim), 3), msg=f"dim={dim}")
            self.assertEqual(torch.linalg.vector_norm(t, 0, dim=dim), torch.full_like(t.sum(dim), 1), msg=f"dim={dim}")

    @onlyAccelerator
    def test_powsum_dtype_kwarg(self, device):
        # Test dtype kwarg with bfloat16 input and float32 computation
        # This tests the dtype conversion path in the kernel
        ords = [0.5, 1, 2, 3]
        input_sizes = [(10,), (4, 5), (3, 4, 5)]

        for input_size, ord in product(input_sizes, ords):
            x = make_tensor(input_size, dtype=torch.bfloat16, device=device, low=0.1, high=0.9)
            for dim in [None, 0, -1]:
                if dim == -1 and len(input_size) <= 1:
                    continue
                for keepdim in [True, False]:
                    result = torch.linalg._powsum(x, ord, dim=dim, keepdim=keepdim, dtype=torch.float32)
                    # Expected: convert to float32 first, then compute
                    expected = x.to(torch.float32).abs().pow(ord).sum(dim=dim, keepdim=keepdim)
                    self.assertEqual(result.dtype, torch.float32)
                    self.assertEqual(result, expected)

    def test_powsum_dtype_kwarg_1d_reduction(self, device):
        # Test dtype kwarg with bfloat16 input and float32 computation
        # Tests both the 1D reduction path (explicit conversion) and larger reductions (kernel handles it)
        ords = [0.5, 1, 2, 3]

        # Test case where reduction dims have size > 1 (kernel handles dtype conversion)
        for input_size in [(10,), (4, 5), (3, 4, 5)]:
            for ord in ords:
                x = make_tensor(input_size, dtype=torch.bfloat16, device=device, low=0.1, high=0.9)
                for dim in [None, 0, -1]:
                    if dim == -1 and len(input_size) <= 1:
                        continue
                    for keepdim in [True, False]:
                        result = torch.linalg._powsum(x, ord, dim=dim, keepdim=keepdim, dtype=torch.float32)
                        expected = x.to(torch.float32).abs().pow(ord).sum(dim=dim, keepdim=keepdim)
                        self.assertEqual(result.dtype, torch.float32)
                        self.assertEqual(result, expected)

        # Test case where reduction dims have size 1 (explicit conversion path)
        x = make_tensor((1, 5), dtype=torch.bfloat16, device=device, low=0.1, high=0.9)
        for ord in ords:
            result = torch.linalg._powsum(x, ord, dim=0, keepdim=True, dtype=torch.float32)
            expected = x.to(torch.float32).abs().pow(ord).sum(dim=0, keepdim=True)
            self.assertEqual(result.dtype, torch.float32)
            self.assertEqual(result, expected)

    @dtypes(torch.float, torch.double)
    def test_foreach_powsum(self, device, dtype):
        ords = [0.5, 1, 2, 3, 4.5, -1, -2, 0]
        tensors = [make_tensor((10,), dtype=dtype, device=device, low=0.1, high=0.9) for _ in range(3)]
        for ord in ords:
            results = torch._foreach_powsum(tensors, ord)
            for t, r in zip(tensors, results):
                expected = t.abs().pow(ord).sum()
                self.assertEqual(r, expected)

    @onlyAccelerator
    def test_foreach_powsum_dtype_kwarg(self, device):
        # Test dtype kwarg with bfloat16 input and float32 computation
        # This tests the dtype conversion path in both slow and fast accelerator paths
        ords = [1, 2]  # Fast path for p=1 and p=2
        tensors = [make_tensor((10,), dtype=torch.bfloat16, device=device, low=0.1, high=0.9) for _ in range(3)]
        for ord in ords:
            results = torch._foreach_powsum(tensors, ord, dtype=torch.float32)
            for t, r in zip(tensors, results):
                # Expected: convert to float32 first, then compute
                expected = t.to(torch.float32).abs().pow(ord).sum()
                self.assertEqual(r.dtype, torch.float32)
                self.assertEqual(r, expected)

        # Also test slow path (p != 1, 2)
        for ord in [0.5, 3]:
            results = torch._foreach_powsum(tensors, ord, dtype=torch.float32)
            for t, r in zip(tensors, results):
                expected = t.to(torch.float32).abs().pow(ord).sum()
                self.assertEqual(r.dtype, torch.float32)
                self.assertEqual(r, expected)

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double)
    @precisionOverride({torch.float32: 2e-5})
    def test_matrix_norm(self, device, dtype):
        # Test only inputs for which torch.linalg.matrix_norm diverges from torch.linalg.norm
        A = make_tensor((2, 2, 2), dtype=dtype, device=device)

        with self.assertRaisesRegex(RuntimeError, r'linalg.matrix_norm:.*must have at least 2 dimensions.*'):
            torch.linalg.matrix_norm(make_tensor((2,), dtype=dtype, device=device))
        with self.assertRaisesRegex(RuntimeError, r'linalg.matrix_norm:.*must be a 2-tuple.*'):
            torch.linalg.matrix_norm(A, dim=(0,))
        with self.assertRaisesRegex(RuntimeError, r'.*not supported.*'):
            torch.linalg.matrix_norm(A, ord=0)
        with self.assertRaisesRegex(RuntimeError, r'.*not supported.*'):
            torch.linalg.matrix_norm(A, ord=3.0)
        with self.assertRaisesRegex(RuntimeError, "Expected a non-complex scalar"):
            torch.linalg.matrix_norm(A, ord=1 + 2j)

        # Test dim=None behavior
        ref = torch.linalg.norm(A, dim=(-2, -1))
        res = torch.linalg.matrix_norm(A)
        self.assertEqual(ref, res)

    # Test that linal.norm gives the same result as numpy when inputs
    # contain extreme values (inf, -inf, nan)
    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @unittest.skipIf(IS_MACOS, "Skipped on MacOS!")
    @skipCPUIfNoLapack
    def test_norm_extreme_values(self, device):
        vector_ords = [0, 1, 2, 3, inf, -1, -2, -3, -inf]
        # matrix_ords 'nuc', 2, -2 are skipped currently
        # See issue https://github.com/pytorch/pytorch/issues/71911
        matrix_ords = ['fro', 1, inf, -1, -inf]
        vectors = []
        matrices = []
        for pair in itertools.product([inf, -inf, 0.0, nan, 1.0], repeat=2):
            vectors.append(list(pair))
            matrices.append([[pair[0], pair[1]]])
            matrices.append([[pair[0]], [pair[1]]])
        for vector in vectors:
            x = torch.tensor(vector).to(device)
            x_n = x.cpu().numpy()
            for ord in vector_ords:
                msg = f'ord={ord}, vector={vector}'
                result = torch.linalg.norm(x, ord=ord)
                result_n = np.linalg.norm(x_n, ord=ord)
                self.assertEqual(result, result_n, msg=msg)

        # TODO: Remove this function once the broken cases are fixed
        def is_broken_matrix_norm_case(ord, x):
            if self.device_type != 'cpu':
                if x.size() == torch.Size([1, 2]):
                    if ord in ['nuc', 2, -2] and isnan(x[0][0]) and x[0][1] == 1:
                        # These cases are broken because of an issue with svd
                        # https://github.com/pytorch/pytorch/issues/43567
                        return True
                if ord in ['nuc', 2, -2]:
                    # These cases are broken because of another issue with svd
                    # https://github.com/pytorch/pytorch/issues/52633
                    return True
            return False

        for matrix in matrices:
            x = torch.tensor(matrix).to(device)
            x_n = x.cpu().numpy()
            for ord in matrix_ords:
                msg = f'ord={ord}, matrix={matrix}'
                if is_broken_matrix_norm_case(ord, x):
                    continue
                else:
                    result_n = np.linalg.norm(x_n, ord=ord)
                    result = torch.linalg.norm(x, ord=ord)
                    self.assertEqual(result, result_n, msg=msg)

    # Test degenerate shape results match numpy for linalg.norm vector norms
    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_norm_vector_degenerate_shapes(self, device, dtype):
        def run_test_case(input, ord, dim, keepdim):
            msg = f'input.size()={input.size()}, ord={ord}, dim={dim}, keepdim={keepdim}, dtype={dtype}'
            if (input.numel() == 0 and
                (ord < 0. or ord == inf) and
               (dim is None or input.shape[dim] == 0)):
                with self.assertRaises(RuntimeError):
                    torch.linalg.norm(input, ord, dim, keepdim)
            else:
                input_numpy = input.cpu().numpy()
                result_numpy = np.linalg.norm(input_numpy, ord, dim, keepdim)
                result = torch.linalg.norm(input, ord, dim, keepdim)
                self.assertEqual(result, result_numpy, msg=msg)

        ord_vector = [0, 0.5, 1, 2, 3, inf, -0.5, -1, -2, -3, -inf]
        S = 10
        test_cases = [
            # input size, dim
            ((0, ), None),
            ((0, S), 0),
            ((0, S), 1),
            ((S, 0), 0),
            ((S, 0), 1),
        ]
        for keepdim in [True, False]:
            for input_size, dim in test_cases:
                input = torch.randn(*input_size, dtype=dtype, device=device)
                for ord in ord_vector:
                    run_test_case(input, ord, dim, keepdim)

    # Test degenerate shape results match numpy for linalg.norm matrix norms
    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_norm_matrix_degenerate_shapes(self, device, dtype):
        new_numpy = tuple(int(x) for x in np.__version__.split('.')[:2]) >= (2, 3)

        def run_test_case(input, ord, dim, keepdim, should_error):
            msg = f'input.size()={input.size()}, ord={ord}, dim={dim}, keepdim={keepdim}, dtype={dtype}'
            input_numpy = input.cpu().numpy()
            ops = [torch.linalg.norm]
            if ord is not None and dim is not None:
                ops.append(torch.linalg.matrix_norm)

            if should_error == 'both':
                with self.assertRaises(ValueError):
                    np.linalg.norm(input_numpy, ord, dim, keepdim)
                for op in ops:
                    with self.assertRaises(IndexError):
                        op(input, ord, dim, keepdim)
            elif should_error == 'np_only':
                if new_numpy:
                    # numpy 2.3.0 fixed this — both now return a result
                    result_numpy = np.linalg.norm(input_numpy, ord, dim, keepdim)
                    for op in ops:
                        result = op(input, ord, dim, keepdim)
                        self.assertEqual(result, result_numpy, msg=msg)
                else:
                    with self.assertRaises(ValueError):
                        np.linalg.norm(input_numpy, ord, dim, keepdim)
                    for op in ops:
                        result = op(input, ord, dim, keepdim)
                        dim_ = dim
                        if dim_ is None:
                            dim_ = (0, 1)
                        expected_shape = list(input.shape)
                        if keepdim:
                            expected_shape[dim_[0]] = 1
                            expected_shape[dim_[1]] = 1
                        else:
                            del expected_shape[max(dim_)]
                            del expected_shape[min(dim_)]
                        expected = torch.zeros(expected_shape, dtype=dtype.to_real())
                        self.assertEqual(expected, result, msg=msg)
            else:
                result_numpy = np.linalg.norm(input_numpy, ord, dim, keepdim)
                for op in ops:
                    result = op(input, ord, dim, keepdim)
                    self.assertEqual(result, result_numpy, msg=msg)

        ord_matrix = ['fro', 'nuc', 1, 2, inf, -1, -2, -inf, None]
        S = 10
        test_cases = [
            # shape, error_ords, np_only_ords, dim
            ((0, 0), [-1, -2, -inf], [inf, 1, 2], None),
            ((0, S), [-2, -inf], [inf, 2], None),
            ((S, 0), [-1, -2], [1, 2], None),
            ((S, S, 0), [], [], (0, 1)),
            ((1, S, 0), [], [], (0, 1)),
            ((0, 0, S), [-1, -2, -inf], [inf, 1, 2], (0, 1)),
            ((0, 0, S), [-1, -2, -inf], [inf, 1, 2], (1, 0)),
        ]

        for keepdim in [True, False]:
            for input_size, error_ords, np_error_ords, dim in test_cases:
                input = torch.randn(*input_size, dtype=dtype, device=device)
                for ord in ord_matrix:
                    if ord in error_ords:
                        should_error = 'both'
                    elif ord in np_error_ords:
                        should_error = 'np_only'
                    else:
                        should_error = None
                    run_test_case(input, ord, dim, keepdim, should_error)

    def test_norm_fastpaths(self, device):
        x = torch.randn(3, 5, device=device)

        # slow path
        result = torch.linalg.norm(x, 4.5, 1)
        expected = torch.pow(x.abs().pow(4.5).sum(1), 1.0 / 4.5)
        self.assertEqual(result, expected)

        # fast 0-norm
        result = torch.linalg.norm(x, 0, 1)
        expected = (x != 0).type_as(x).sum(1)
        self.assertEqual(result, expected)

        # fast 1-norm
        result = torch.linalg.norm(x, 1, 1)
        expected = x.abs().sum(1)
        self.assertEqual(result, expected)

        # fast 2-norm
        result = torch.linalg.norm(x, 2, 1)
        expected = torch.sqrt(x.pow(2).sum(1))
        self.assertEqual(result, expected)

        # fast 3-norm
        result = torch.linalg.norm(x, 3, 1)
        expected = torch.pow(x.pow(3).abs().sum(1), 1.0 / 3.0)
        self.assertEqual(result, expected)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    # NumPy computes only in float64 and complex128 precisions
    # for float32 or complex64 results might be very different from float64 or complex128
    @dtypes(torch.float64, torch.complex128)
    def test_eig_numpy(self, device, dtype):
        def run_test(shape, *, symmetric=False):
            from torch.testing._internal.common_utils import random_symmetric_matrix

            if not dtype.is_complex and symmetric:
                # for symmetric real-valued inputs eigenvalues and eigenvectors have imaginary part equal to zero
                # unlike NumPy the result is not cast to float32 or float64 dtype in this case
                a = random_symmetric_matrix(shape[-1], *shape[:-2], dtype=dtype, device=device)
            else:
                a = make_tensor(shape, dtype=dtype, device=device)

            actual = torch.linalg.eig(a)

            # compare with NumPy
            # the eigenvalues are not necessarily ordered
            # so order of NumPy and PyTorch can be different
            expected = np.linalg.eig(a.cpu().numpy())

            # sort NumPy output
            ind = np.flip(np.argsort(expected[0], axis=-1), axis=-1)
            expected = (np.take_along_axis(expected[0], ind, axis=-1), np.take_along_axis(expected[1], ind[..., None, :], axis=-1))

            # sort PyTorch output
            # torch.argsort doesn't work with complex inputs, NumPy sorting on CPU is used instead
            # RuntimeError: _th_sort not supported on CUDAType for ComplexDouble
            # RuntimeError: "sorting_kernel_method_name" not implemented for 'ComplexDouble'
            ind = np.flip(np.argsort(actual[0].cpu().numpy(), axis=-1), axis=-1)
            actual_np = [x.cpu().numpy() for x in actual]
            sorted_actual = (
                np.take_along_axis(actual_np[0], ind, axis=-1),
                np.take_along_axis(actual_np[1], ind[..., None, :], axis=-1))

            self.assertEqual(expected[0], sorted_actual[0], exact_dtype=False)
            self.assertEqual(abs(expected[1]), abs(sorted_actual[1]), exact_dtype=False)

        shapes = [(0, 0),  # Empty matrix
                  (5, 5),  # Single matrix
                  (0, 0, 0), (0, 5, 5),  # Zero batch dimension tensors
                  (2, 5, 5),  # 3-dim tensors
                  (2, 1, 5, 5)]  # 4-dim tensors
        for shape in shapes:
            run_test(shape)
            run_test(shape, symmetric=True)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(*floating_and_complex_types())
    def test_eig_identity(self, device, dtype):

        def run_test(shape, *, symmetric=False):
            from torch.testing._internal.common_utils import random_symmetric_matrix

            if not dtype.is_complex and symmetric:
                # for symmetric real-valued inputs eigenvalues and eigenvectors have imaginary part equal to zero
                a = random_symmetric_matrix(shape[-1], *shape[:-2], dtype=dtype, device=device)
            else:
                a = make_tensor(shape, dtype=dtype, device=device)

            actual = torch.linalg.eig(a)

            # set tolerance for correctness check
            if dtype in [torch.float32, torch.complex64]:
                atol = 1e-3  # CuSolver gives less accurate results for single precision (1-2 larger than OOM NumPy)
            else:
                atol = 1e-13  # Same OOM for NumPy

            # check correctness using eigendecomposition identity
            w, v = actual
            a_for_identity = a.to(v.dtype)

            if a.numel() == 0 and v.numel() == 0 and w.numel() == 0:
                pass
            elif a.numel() == 0 or v.numel() == 0 or w.numel() == 0:
                raise RuntimeError("eig returned empty tensors unexpectedly")

            self.assertEqual(a_for_identity @ v, v * w.unsqueeze(-2), atol=atol, rtol=0)

            # calculate eigenvalues only and check all are returned
            w_only = torch.linalg.eigvals(a)
            self.assertEqual(w_only.shape, w.shape)

            if a.numel() != 0:
                # calculate distance matrix and find best matches
                match_min_diff, match_idx = (w.unsqueeze(-1) - w_only.unsqueeze(-2)).abs().min(-1)

                # check eigenvalues match within tolerance
                self.assertEqual(match_min_diff, torch.zeros_like(match_min_diff),
                                 atol=atol, rtol=0, msg="eigenvalues do not match within tolerance!")
                # check all eigenvalues have unique matches
                self.assertEqual(match_idx.sort(-1).values,
                                 torch.arange(0, match_idx.shape[-1]).expand_as(match_idx),
                                 atol=0, rtol=0, msg="some eigenvalues have multiple matches!")


        shapes = [(0, 0),  # Empty matrix
                  (5, 5),  # Single matrix
                  (0, 0, 0), (0, 5, 5),  # Zero batch dimension tensors
                  (2, 5, 5),  # 3-dim tensors
                  (2, 1, 5, 5)]  # 4-dim tensors
        for shape in shapes:
            run_test(shape)
            run_test(shape, symmetric=True)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(*floating_and_complex_types())
    def test_eigvals_out_variants(self, device, dtype):
        from torch.testing._internal.common_utils import random_symmetric_matrix

        def run_test(shape, *, symmetric=False):
            if not dtype.is_complex and symmetric:
                # for symmetric real-valued inputs eigenvalues and eigenvectors have imaginary part equal to zero
                a = random_symmetric_matrix(shape[-1], *shape[:-2], dtype=dtype, device=device)
            else:
                a = make_tensor(shape, dtype=dtype, device=device)

            expected = torch.linalg.eigvals(a)

            # check out= variant
            complex_dtype = dtype
            if not dtype.is_complex:
                complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
            out = torch.empty(0, dtype=complex_dtype, device=device)
            ans = torch.linalg.eigvals(a, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(expected.to(complex_dtype), out)

            # check non-contiguous out
            if a.numel() > 0:
                out = torch.empty(2 * shape[0], *shape[1:-1], dtype=complex_dtype, device=device)[::2]
                self.assertFalse(out.is_contiguous())
                ans = torch.linalg.eigvals(a, out=out)
                self.assertEqual(ans, out)
                self.assertEqual(expected.to(complex_dtype), out)

        shapes = [(0, 0),  # Empty matrix
                  (5, 5),  # Single matrix
                  (0, 0, 0), (0, 5, 5),  # Zero batch dimension tensors
                  (2, 5, 5),  # 3-dim tensors
                  (2, 1, 5, 5)]  # 4-dim tensors
        for shape in shapes:
            run_test(shape)
            run_test(shape, symmetric=True)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(*floating_and_complex_types())
    def test_eig_out_variants(self, device, dtype):
        from torch.testing._internal.common_utils import random_symmetric_matrix

        def run_test(shape, *, symmetric=False):
            if not dtype.is_complex and symmetric:
                # for symmetric real-valued inputs eigenvalues and eigenvectors have imaginary part equal to zero
                a = random_symmetric_matrix(shape[-1], *shape[:-2], dtype=dtype, device=device)
            else:
                a = make_tensor(shape, dtype=dtype, device=device)

            expected = torch.linalg.eig(a)

            # check out= variant
            complex_dtype = dtype
            if not dtype.is_complex:
                complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64

            # tuple of (eigenvalues, eigenvectors)
            out = (
                torch.empty(0, dtype=complex_dtype, device=device),
                torch.empty(0, dtype=complex_dtype, device=device),
            )
            ans = torch.linalg.eig(a, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(expected[0].to(complex_dtype), out[0])
            self.assertEqual(expected[1].to(complex_dtype), out[1])

            # check non-contiguous out
            if a.numel() > 0:
                # tuple of (eigenvalues, eigenvectors)
                out = (torch.empty(2 * shape[0], *shape[1:-1], dtype=complex_dtype, device=device)[::2],
                       torch.empty(2 * shape[0], *shape[1:], dtype=complex_dtype, device=device)[::2]
                       )
                self.assertFalse(out[0].is_contiguous())
                self.assertFalse(out[1].is_contiguous())
                ans = torch.linalg.eig(a, out=out)
                self.assertEqual(ans, out)
                self.assertEqual(expected[0].to(complex_dtype), out[0])
                self.assertEqual(expected[1].to(complex_dtype), out[1])

        shapes = [(0, 0),  # Empty matrix
                  (5, 5),  # Single matrix
                  (0, 0, 0), (0, 5, 5),  # Zero batch dimension tensors
                  (2, 5, 5),  # 3-dim tensors
                  (2, 1, 5, 5)]  # 4-dim tensors
        for shape in shapes:
            run_test(shape)
            run_test(shape, symmetric=True)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(*floating_and_complex_types())
    def test_eig_errors_and_warnings(self, device, dtype):
        # eig requires the input to be at least 2 dimensional tensor
        a = make_tensor(2, dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "must have at least 2 dimensions"):
            torch.linalg.eig(a)

        # eig requires a square matrix
        a = make_tensor((2, 3), dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.linalg.eig(a)

        # if out tensor with floating dtype is passed for complex output an error is thrown
        if not dtype.is_complex:
            # The characteristic equation is p(lambda) = lambda^2 - 2lambda + 5 = 0, with roots lambda = 1[+-]2i
            a = torch.tensor([[3., -2.], [4., -1.]], dtype=dtype, device=device)
            out0 = torch.empty(0, device=device, dtype=dtype)
            out1 = torch.empty(0, device=device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "Expected eigenvalues to be safely castable"):
                torch.linalg.eig(a, out=(out0, out1))

            out0 = torch.empty(0, device=device, dtype=torch.complex128)
            with self.assertRaisesRegex(RuntimeError, "Expected eigenvectors to be safely castable"):
                torch.linalg.eig(a, out=(out0, out1))

        # dtypes should be safely castable
        a = make_tensor((3, 3), dtype=dtype, device=device)
        out0 = torch.empty(0, dtype=torch.int, device=device)
        out1 = torch.empty(0, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got eigenvalues with dtype Int"):
            torch.linalg.eig(a, out=(out0, out1))

        out0 = torch.empty(0, dtype=torch.complex128, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got eigenvectors with dtype Int"):
            torch.linalg.eig(a, out=(out0, out1))

        # if non-empty out tensor with wrong shape is passed a warning is given
        a = make_tensor((3, 3), dtype=dtype, device=device)
        out0 = torch.empty(1, device=device, dtype=torch.complex128)
        out1 = torch.empty(1, device=device, dtype=torch.complex128)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.eig(a, out=(out0, out1))
            # Check warning occurs
            self.assertEqual(len(w), 2)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))
            self.assertTrue("An output with one or more elements was resized" in str(w[-2].message))

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out_w = torch.empty(0, device=wrong_device, dtype=torch.complex128)
            out_v = torch.empty(0, device=device, dtype=torch.complex128)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.eig(a, out=(out_w, out_v))
            out_w = torch.empty(0, device=device, dtype=torch.complex128)
            out_v = torch.empty(0, device=wrong_device, dtype=torch.complex128)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.eig(a, out=(out_w, out_v))

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(*floating_and_complex_types())
    def test_eig_with_nan(self, device, dtype):
        for val in [np.inf, np.nan]:
            for batch_dim in [(), (10,)]:
                a = make_tensor((*batch_dim, 5, 5), device=device, dtype=dtype)
                a[..., -1, -1] = val

                with self.assertRaisesRegex(RuntimeError, "torch.linalg.eig: input tensor should not"):
                    torch.linalg.eig(a)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(*floating_and_complex_types())
    def test_eig_does_not_modify_input(self, device, dtype):
        # https://github.com/pytorch/pytorch/issues/202629
        shapes = ((0, 0), (5, 5), (0, 5, 5), (2, 0, 0), (2, 5, 5))
        for shape, fn in itertools.product(shapes, (torch.linalg.eig, torch.linalg.eigvals)):
            column_major = make_tensor(shape, device=device, dtype=dtype).mT
            noncontiguous = make_tensor(shape, device=device, dtype=dtype, noncontiguous=True)
            for a in (column_major, noncontiguous):
                a_orig = a.clone()
                fn(a)
                self.assertEqual(a, a_orig)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    # NumPy computes only in float64 and complex128 precisions
    # for float32 or complex64 results might be very different from float64 or complex128
    @dtypes(torch.float64, torch.complex128)
    def test_eigvals_numpy(self, device, dtype):
        def run_test(shape, *, symmetric=False):
            from torch.testing._internal.common_utils import random_symmetric_matrix

            if not dtype.is_complex and symmetric:
                # for symmetric real-valued inputs eigenvalues and eigenvectors have imaginary part equal to zero
                # unlike NumPy the result is not cast to float32 or float64 dtype in this case
                a = random_symmetric_matrix(shape[-1], *shape[:-2], dtype=dtype, device=device)
            else:
                a = make_tensor(shape, dtype=dtype, device=device)

            actual = torch.linalg.eigvals(a)

            # compare with NumPy
            # the eigenvalues are not necessarily ordered
            # so order of NumPy and PyTorch can be different
            expected = np.linalg.eigvals(a.cpu().numpy())

            # sort NumPy output
            ind = np.flip(np.argsort(expected, axis=-1), axis=-1)
            expected = np.take_along_axis(expected, ind, axis=-1)

            # sort PyTorch output
            # torch.argsort doesn't work with complex inputs, NumPy sorting on CPU is used instead
            # RuntimeError: _th_sort not supported on CUDAType for ComplexDouble
            # RuntimeError: "sorting_kernel_method_name" not implemented for 'ComplexDouble'
            ind = np.flip(np.argsort(actual.cpu().numpy(), axis=-1), axis=-1)
            actual_np = actual.cpu().numpy()
            sorted_actual = np.take_along_axis(actual_np, ind, axis=-1)

            self.assertEqual(expected, sorted_actual, exact_dtype=False)

        shapes = [(0, 0),  # Empty matrix
                  (5, 5),  # Single matrix
                  (0, 0, 0), (0, 5, 5),  # Zero batch dimension tensors
                  (2, 5, 5),  # 3-dim tensors
                  (2, 1, 5, 5)]  # 4-dim tensors
        for shape in shapes:
            run_test(shape)
            run_test(shape, symmetric=True)


    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(*floating_and_complex_types())
    def test_eigvals_errors_and_warnings(self, device, dtype):
        # eig requires the input to be at least 2 dimensional tensor
        a = make_tensor(2, dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "must have at least 2 dimensions"):
            torch.linalg.eigvals(a)

        # eig requires a square matrix
        a = make_tensor((2, 3), dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.linalg.eigvals(a)

        # if out tensor with floating dtype is passed for complex output an error is thrown
        if not dtype.is_complex:
            # The characteristic equation is p(lambda) = lambda^2 - 2lambda + 5 = 0, with roots lambda = 1[+-]2i
            a = torch.tensor([[3., -2.], [4., -1.]], dtype=dtype, device=device)
            out = torch.empty(0, device=device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "Expected eigenvalues to be safely castable"):
                torch.linalg.eigvals(a, out=out)

        # dtypes should be safely castable
        a = make_tensor((3, 3), dtype=dtype, device=device)
        out = torch.empty(0, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got eigenvalues with dtype Int"):
            torch.linalg.eigvals(a, out=out)

        # if non-empty out tensor with wrong shape is passed a warning is given
        out = torch.empty(1, device=device, dtype=torch.complex128)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.eigvals(a, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out_w = torch.empty(0, device=wrong_device, dtype=torch.complex128)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.eigvals(a, out=out_w)

    @skipCPUIfNoLapack
    def test_norm_old(self, device):
        def gen_error_message(input_size, p, keepdim, dim=None):
            return f"norm failed for input size {input_size}, p={p}, keepdim={keepdim}, dim={dim}"

        # 'nuc' norm uses SVD, and thus its precision is much lower than other norms.
        # test_svd takes @precisionOverride({torch.float: 1e-4, torch.cfloat: 2e-4}),
        # and here we are doing the same thing for nuc norm.
        class PrecisionContext:
            def __init__(self, test, norm):
                self.norm = norm
                self.saved_overrides = getattr(test, 'precision_overrides', None)
                self.target_test = test

            def __enter__(self):
                if 'nuc' != self.norm:
                    return None
                self.target_test.precision_overrides = {torch.float: 1e-4, torch.cfloat: 2e-4}
                return self.target_test.precision_overrides

            def __exit__(self, type, value, tb) -> bool:
                if 'nuc' != self.norm:
                    return True
                if self.saved_overrides is None:
                    delattr(self.target_test, 'precision_overrides')
                else:
                    self.target_test.precision_overrides = self.saved_overrides
                return True

        for keepdim in [False, True]:
            # full reduction
            x = torch.randn(25, device=device)
            xn = x.cpu().numpy()
            for p in [0, 1, 2, 3, 4, inf, -inf, -1, -2, -3, 1.5]:
                res = x.norm(p, keepdim=keepdim).cpu()
                expected = np.linalg.norm(xn, p, keepdims=keepdim)
                self.assertEqual(res, expected, atol=1e-5, rtol=0, msg=gen_error_message(x.size(), p, keepdim))

            # one dimension
            x = torch.randn(25, 25, device=device)
            xn = x.cpu().numpy()
            for p in [0, 1, 2, 3, 4, inf, -inf, -1, -2, -3]:
                dim = 1
                res = x.norm(p, dim, keepdim=keepdim).cpu()
                expected = np.linalg.norm(xn, p, dim, keepdims=keepdim)
                msg = gen_error_message(x.size(), p, keepdim, dim)
                self.assertEqual(res.shape, expected.shape, msg=msg)
                self.assertEqual(res, expected, msg=msg)

            # matrix norm
            for p in ['fro', 'nuc']:
                res = x.norm(p, keepdim=keepdim).cpu()
                expected = np.linalg.norm(xn, p, keepdims=keepdim)
                msg = gen_error_message(x.size(), p, keepdim)
                with PrecisionContext(self, p):
                    self.assertEqual(res.shape, expected.shape, msg=msg)
                    self.assertEqual(res, expected, msg=msg)

            # zero dimensions
            x = torch.randn((), device=device)
            xn = x.cpu().numpy()
            res = x.norm(keepdim=keepdim).cpu()
            expected = np.linalg.norm(xn, keepdims=keepdim)
            msg = gen_error_message(x.size(), None, keepdim)
            self.assertEqual(res.shape, expected.shape, msg=msg)
            self.assertEqual(res, expected, msg=msg)

            # larger tensor sanity check
            self.assertEqual(
                2 * torch.norm(torch.ones(10000), keepdim=keepdim),
                torch.norm(torch.ones(40000), keepdim=keepdim))

            # matrix norm with non-square >2-D tensors, all combinations of reduction dims
            x = torch.randn(5, 6, 7, 8, device=device)
            xn = x.cpu().numpy()
            for p in ['fro', 'nuc']:
                for dim in itertools.product(*[list(range(4))] * 2):
                    if dim[0] == dim[1]:
                        continue
                    res = x.norm(p=p, dim=dim, keepdim=keepdim).cpu()
                    expected = np.linalg.norm(xn, ord=p, axis=dim, keepdims=keepdim)
                    msg = gen_error_message(x.size(), p, keepdim, dim)
                    with PrecisionContext(self, p):
                        self.assertEqual(res.shape, expected.shape, msg=msg)
                        self.assertEqual(res, expected, msg=msg)

    # Test that torch.norm with p=+/-inf propagates NaN
    def test_norm_old_nan_propagation(self, device):
        ords = [inf, -inf]
        for pair in itertools.product([0.0, nan, 1.0], repeat=2):
            x = torch.tensor(list(pair), device=device)
            for ord in ords:
                result = torch.norm(x, p=ord)
                result_check = torch.linalg.norm(x, ord=ord)
                self.assertEqual(result, result_check)

    @skipCPUIfNoLapack
    def test_norm_complex_old(self, device):
        def gen_error_message(input_size, p, keepdim, dim=None):
            return f"complex norm failed for input size {input_size}, p={p}, keepdim={keepdim}, dim={dim}"

        for keepdim in [False, True]:
            # vector norm
            x = torch.randn(25, device=device) + 1j * torch.randn(25, device=device)
            xn = x.cpu().numpy()
            for p in [0, 1, 2, 3, inf, -1, -2, -3, -inf]:
                res = x.norm(p, keepdim=keepdim).cpu()
                expected = np.linalg.norm(xn, p, keepdims=keepdim)
                msg = gen_error_message(x.size(), p, keepdim)
                self.assertEqual(res.shape, expected.shape, msg=msg)
                self.assertEqual(res, expected, msg=msg)

            # matrix norm
            x = torch.randn(25, 25, device=device) + 1j * torch.randn(25, 25, device=device)
            xn = x.cpu().numpy()
            for p in ['nuc', 'fro']:
                res = x.norm(p, keepdim=keepdim).cpu()
                expected = np.linalg.norm(xn, p, keepdims=keepdim)
                msg = gen_error_message(x.size(), p, keepdim)
                self.assertEqual(res.shape, expected.shape, msg=msg)
                self.assertEqual(res, expected, msg=msg, rtol=4e-6, atol=6e-4)

    # Ensure torch.norm with p='fro' and p=2 give the same results for mutually supported input combinations
    @dtypes(torch.float)
    def test_norm_fro_2_equivalence_old(self, device, dtype):
        input_sizes = [
            (0,),
            (10,),
            (0, 0),
            (4, 30),
            (0, 45),
            (100, 0),
            (45, 10, 23),
            (0, 23, 59),
            (23, 0, 37),
            (34, 58, 0),
            (0, 0, 348),
            (0, 3434, 0),
            (0, 0, 0),
            (5, 3, 8, 1, 3, 5)]

        for input_size in input_sizes:
            a = make_tensor(input_size, dtype=dtype, device=device, low=-9, high=9)

            # Try full reduction
            dim_settings = [None]

            # Try all possible 1-D reductions
            dim_settings += list(range(-a.dim(), a.dim()))

            def wrap_dim(dim, ndims):
                if not ((dim < ndims) and (dim >= -ndims)):
                    raise AssertionError(f"dim {dim} out of range for ndims={ndims}")
                if dim >= 0:
                    return dim
                else:
                    return dim + ndims

            # Try all possible 2-D reductions
            dim_settings += [
                (d0, d1) for d0, d1 in itertools.combinations(range(-a.dim(), a.dim()), 2)
                if wrap_dim(d0, a.dim()) != wrap_dim(d1, a.dim())]

            for dim in dim_settings:
                for keepdim in [True, False]:
                    a_norm_2 = torch.norm(a, p=2, dim=dim, keepdim=keepdim)
                    a_norm_fro = torch.norm(a, p='fro', dim=dim, keepdim=keepdim)
                    self.assertEqual(a_norm_fro, a_norm_2)

    @skipIfTorchDynamo("Not a TorchDynamo suitable test")
    @skipCPUIfNoLapack
    def test_nuclear_norm_axes_small_brute_force_old(self, device):
        def check_single_nuclear_norm(x, axes):
            if self.device_type != 'cpu' and randrange(100) < 95:
                return  # too many cpu <==> device copies

            a = np.asarray(x.cpu())
            expected = np.linalg.norm(a, "nuc", axis=axes)

            ans = torch.norm(x, "nuc", dim=axes)
            self.assertTrue(ans.is_contiguous())
            self.assertEqual(ans.shape, expected.shape)
            self.assertEqual(ans.cpu(), expected, rtol=1e-02, atol=1e-03, equal_nan=True)

            out = torch.zeros(expected.shape, dtype=x.dtype, device=x.device)
            ans = torch.norm(x, "nuc", dim=axes, out=out)
            self.assertIs(ans, out)
            self.assertTrue(ans.is_contiguous())
            self.assertEqual(ans.shape, expected.shape)
            self.assertEqual(ans.cpu(), expected, rtol=1e-02, atol=1e-03, equal_nan=True)

        for n in range(1, 3):
            for m in range(1, 3):
                for axes in itertools.permutations([0, 1], 2):
                    # 2d, inner dimensions C
                    x = torch.randn(n, m, device=device)
                    check_single_nuclear_norm(x, axes)

                    # 2d, inner dimensions Fortran
                    x = torch.randn(m, n, device=device).mT
                    check_single_nuclear_norm(x, axes)

                    # 2d, inner dimensions non-contiguous
                    x = torch.randn(n, 2 * m, device=device)[:, ::2]
                    check_single_nuclear_norm(x, axes)

                    # 2d, all dimensions non-contiguous
                    x = torch.randn(7 * n, 2 * m, device=device)[::7, ::2]
                    check_single_nuclear_norm(x, axes)

                for o in range(1, 3):
                    for axes in itertools.permutations([0, 1, 2], 2):
                        # 3d, inner dimensions C
                        x = torch.randn(o, n, m, device=device)
                        check_single_nuclear_norm(x, axes)

                        # 3d, inner dimensions Fortran
                        x = torch.randn(o, m, n, device=device).mT
                        check_single_nuclear_norm(x, axes)

                        # 3d, inner dimensions non-contiguous
                        x = torch.randn(o, n, 2 * m, device=device)[:, :, ::2]
                        check_single_nuclear_norm(x, axes)

                        # 3d, all dimensions non-contiguous
                        x = torch.randn(7 * o, 5 * n, 2 * m, device=device)[::7, ::5, ::2]
                        check_single_nuclear_norm(x, axes)

                    for r in range(1, 3):
                        for axes in itertools.permutations([0, 1, 2, 3], 2):
                            # 4d, inner dimensions C
                            x = torch.randn(r, o, n, m, device=device)
                            check_single_nuclear_norm(x, axes)

                            # 4d, inner dimensions Fortran
                            x = torch.randn(r, o, n, m, device=device).mT
                            check_single_nuclear_norm(x, axes)

                            # 4d, inner dimensions non-contiguous
                            x = torch.randn(r, o, n, 2 * m, device=device)[:, :, :, ::2]
                            check_single_nuclear_norm(x, axes)

                            # 4d, all dimensions non-contiguous
                            x = torch.randn(7 * r, 5 * o, 11 * n, 2 * m, device=device)[::7, ::5, ::11, ::2]
                            check_single_nuclear_norm(x, axes)

    def test_nuclear_norm_exceptions_old(self, device):
        for lst in [], [1], [1, 2]:
            x = torch.tensor(lst, dtype=torch.double, device=device)
            for axes in (), (0,):
                self.assertRaises(RuntimeError, torch.norm, x, "nuc", axes)
            self.assertRaises(RuntimeError, torch.norm, x, "nuc", (0, 1))

        x = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.double, device=device)
        self.assertRaisesRegex(RuntimeError, "must be different", torch.norm, x, "nuc", (0, 0))
        self.assertRaisesRegex(IndexError, "Dimension out of range", torch.norm, x, "nuc", (0, 2))

    @skipCPUIfNoLapack
    @dtypes(torch.double, torch.cdouble)
    @decorateIf(
        unittest.skip('linalg.svd of the projected complex128 matrix fails to converge on ROCm'),
        lambda p: torch.version.hip and torch.device(p['device']).type == 'cuda' and (p['dtype'] is torch.complex128),
    )
    def test_svd_lowrank(self, device, dtype):
        from torch.testing._internal.common_utils import random_lowrank_matrix, random_sparse_matrix

        if torch.version.hip and torch.device(device).type == "cuda" and dtype is torch.complex128:
            self.skipTest("linalg.svd of the projected complex128 matrix fails to converge on ROCm")

        def run_subtest(actual_rank, matrix_size, batches, device, svd_lowrank, **options):
            density = options.pop('density', 1)
            if isinstance(matrix_size, int):
                rows = columns = matrix_size
            else:
                rows, columns = matrix_size
            if density == 1:
                a_input = random_lowrank_matrix(actual_rank, rows, columns, *batches, device=device, dtype=dtype)
                a = a_input
            else:
                if batches != ():
                    raise AssertionError(f"batches should be () for density != 1, got {batches}")
                a_input = random_sparse_matrix(rows, columns, density, device=device, dtype=dtype)
                a = a_input.to_dense()

            q = min(*size)
            u, s, v = svd_lowrank(a_input, q=q, niter=3, **options)

            # check if u, s, v is a SVD
            u, s, v = u[..., :q], s[..., :q], v[..., :q]
            A = (u * s.unsqueeze(-2)).matmul(v.mH)
            self.assertEqual(A, a, rtol=1e-7, atol=2e-7)

            # check if svd_lowrank produces same singular values as linalg.svdvals
            U, S, Vh = torch.linalg.svd(a, full_matrices=False)
            V = Vh.mH
            self.assertEqual(s, S, rtol=5e-7, atol=1e-7)

            if density == 1:
                # actual_rank is known only for dense inputs
                #
                # check if pairs (u, U) and (v, V) span the same
                # subspaces, respectively
                u, v = u[..., :actual_rank], v[..., :actual_rank]
                U, V = U[..., :actual_rank], V[..., :actual_rank]
                expected_ones = u.mH.matmul(U).det().abs()
                self.assertEqual(expected_ones, torch.ones_like(expected_ones))
                self.assertEqual(v.mH.matmul(V).det().abs(), torch.ones_like(expected_ones))

        all_batches = [(), (1,), (3,), (2, 3)]
        for actual_rank, size, all_batches in [  # noqa: B020
                (2, (17, 4), all_batches),
                (4, (17, 4), all_batches),
                (4, (17, 17), all_batches),
                (10, (100, 40), all_batches),
                (7, (1000, 1000), [()]),
        ]:
            # dense input
            for batches in all_batches:
                run_subtest(actual_rank, size, batches, device, torch.svd_lowrank)
                if size != size[::-1]:
                    run_subtest(actual_rank, size[::-1], batches, device, torch.svd_lowrank)

        # sparse input
        for size in [(17, 4), (4, 17), (17, 17), (100, 40), (40, 100), (1000, 1000)]:
            for density in [0.005, 0.1]:
                run_subtest(None, size, (), device, torch.svd_lowrank, density=density)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @precisionOverride({torch.float: 1e-4, torch.cfloat: 2e-4})
    @setLinalgBackendsToDefaultFinally
    @dtypes(*floating_and_complex_types())
    @serialTest()
    def test_svd(self, device, dtype):
        # tests linalg.svd, svd, linalg.svdvals
        make_arg = partial(make_tensor, dtype=dtype, device=device)

        backends = ["default"]
        if torch.device(device).type == 'cuda':
            backends.append("cusolver")

        drivers = {
            "cpu": (None,),
            "cuda": (None, "gesvd", "gesvdj", "gesvda"),
            "xpu": (None,),
        }

        ns = (12, 4, 2, 0)
        batches = ((), (0,), (1,), (2,), (2, 1), (0, 2))

        def mul_svd_factors(U, S, Vh):
            return (U * S.to(dtype).unsqueeze(-2)) @ Vh

        for batch, m, n in product(batches, ns, ns):
            for backend, driver in product(backends, drivers[torch.device(device).type]):
                torch.backends.cuda.preferred_linalg_library(backend)

                shape = batch + (m, n)
                k = min(m, n)
                A = make_arg(shape)
                U, S, Vh = torch.linalg.svd(A, full_matrices=False, driver=driver)
                self.assertEqual(mul_svd_factors(U, S, Vh), A)

                U_f, S_f, Vh_f = torch.linalg.svd(A, full_matrices=True, driver=driver)
                self.assertEqual(S_f, S)
                self.assertEqual(mul_svd_factors(U_f[..., :k], S_f, Vh_f[..., :k, :]), A)

                S_s = torch.linalg.svdvals(A, driver=driver)
                self.assertEqual(S_s, S)

                U, S, V = torch.svd(A, some=True)
                self.assertEqual(mul_svd_factors(U, S, V.mH), A)

                U_f, S_f, V_f = torch.svd(A, some=False)
                self.assertEqual(S_f, S)
                self.assertEqual(mul_svd_factors(U_f[..., :k], S_f, V_f[..., :, :k].mH), A)

                S_s = torch.svd(A, compute_uv=False).S
                self.assertEqual(S_s, S)

    @parametrize("mode", ("real", "fake"))
    @parametrize("op", ("svd", "svd_out", "svdvals", "svdvals_out"))
    def test_svd_driver_validation(self, device, mode, op):
        with FakeTensorMode() if mode == "fake" else contextlib.nullcontext():
            for shape in ((2, 2), (0, 0), (2, 0), (0, 2), (0, 2, 2)):
                A = torch.empty(shape, device=device)
                for driver in ("invalid", ""):
                    with self.subTest(shape=shape, driver=driver):
                        with self.assertRaisesRegex(RuntimeError, "torch.linalg.svd: unknown svd driver"):
                            dict(self._svd_driver_calls(A, driver))[op]()

    @parametrize("mode", ("fake", "meta"))
    @dtypes(torch.float32, torch.complex64)
    def test_svd_driver_meta(self, device, dtype, mode):
        with FakeTensorMode() if mode == "fake" else contextlib.nullcontext():
            for shape in ((2, 2), (0, 0), (2, 0), (0, 2), (0, 2, 2)):
                A = torch.empty(shape, device="meta" if mode == "meta" else device, dtype=dtype)
                if mode == "meta":
                    # Meta ignores the device; test_svd_driver_validation covers the other modes.
                    for driver in ("invalid", ""):
                        with self.subTest(driver=driver):
                            self._assert_svd_driver_error(A, driver, "torch.linalg.svd: unknown svd driver")
                expected = [call() for _, call in self._svd_driver_calls(A, None)]
                for driver in ("gesvd", "gesvdj", "gesvda"):
                    for (op, call), result in zip(self._svd_driver_calls(A, driver), expected):
                        with self.subTest(shape=shape, driver=driver, op=op):
                            actual = call()
                            actual = actual if isinstance(actual, tuple) else (actual,)
                            result = result if isinstance(result, tuple) else (result,)
                            for tensor, reference in zip(actual, result):
                                self.assertEqual(tensor.shape, reference.shape)
                                self.assertEqual(tensor.dtype, reference.dtype)
                                self.assertEqual(tensor.stride(), reference.stride())

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float32, torch.complex64)
    def test_svd_driver_default(self, device, dtype):
        for shape in ((2, 2), (0, 0), (2, 0), (0, 2), (0, 2, 2)):
            A = (torch.diag(torch.tensor([2.0, 1.0], device=device, dtype=dtype))
                 if shape == (2, 2) else torch.empty(shape, device=device, dtype=dtype))
            U, S, Vh = torch.linalg.svd(A)
            k = min(shape[-2:])
            self.assertEqual((U[..., :k] * S.unsqueeze(-2)) @ Vh[..., :k, :], A)
            for op, call in self._svd_driver_calls(A, None):
                actual = self._call_without_rocm_driver_warning(call)
                self.assertEqual(actual, S if "svdvals" in op else (U, S, Vh))

    @skipCPUIfNoLapack
    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(torch.complex128)
    def test_invariance_error_spectral_decompositions(self, device, dtype):
        make_arg = partial(make_tensor, device=device, dtype=dtype, requires_grad=True)
        A = make_arg((3, 3))
        with self.assertRaisesRegex(RuntimeError, "ill-defined"):
            U, _, Vh = torch.linalg.svd(A, full_matrices=False)
            (U + Vh).sum().abs().backward()

        A = make_arg((3, 3))
        with self.assertRaisesRegex(RuntimeError, "ill-defined"):
            V = torch.linalg.eig(A).eigenvectors
            V.sum().abs().backward()

        A = make_arg((3, 3))
        A = A + A.mH
        with self.assertRaisesRegex(RuntimeError, "ill-defined"):
            Q = torch.linalg.eigh(A).eigenvectors
            Q.sum().abs().backward()

    # I don't know how much memory this test uses but on complex64 it needs at least 4GB
    @largeTensorTest("4GB")
    @serialTest()
    @precisionOverride({torch.float: 1e-4, torch.cfloat: 1e-4})
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_svd_memory_allocation(self, device, dtype):
        # test for https://github.com/pytorch/pytorch/issues/61949
        # the problem was that tensors of incorrect size were allocated and then narrowed
        m = 3
        n = 2**20
        a = make_tensor((m, n), dtype=dtype, device=device)
        # the following should run without errors
        S = torch.linalg.svdvals(a)
        result = torch.linalg.svd(a, full_matrices=False)
        self.assertEqual(result.S, S)

    def cholesky_solve_test_helper(self, A_dims, b_dims, upper, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        b = torch.randn(*b_dims, dtype=dtype, device=device)
        A = random_hermitian_pd_matrix(*A_dims, dtype=dtype, device=device)
        L = torch.linalg.cholesky(A, upper=upper)

        # L should be col-major
        self.assertTrue(L.mT.is_contiguous())

        yield b, A, L  # L is col-major
        yield b, A, L.contiguous()  # L is row-major

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_cholesky_solve(self, device, dtype):
        for (k, n), upper in itertools.product(zip([2, 3, 5], [3, 5, 7]), [True, False]):
            for b, A, L in self.cholesky_solve_test_helper((n,), (n, k), upper, device, dtype):
                x = torch.cholesky_solve(b, L, upper=upper)
                self.assertEqual(b, np.matmul(A.cpu(), x.cpu()))

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_cholesky_solve_batched(self, device, dtype):
        def cholesky_solve_batch_helper(A_dims, b_dims, upper):
            for b, A, L in self.cholesky_solve_test_helper(A_dims, b_dims, upper, device, dtype):
                x_exp_list = []
                for i in range(b_dims[0]):
                    x_exp_list.append(torch.cholesky_solve(b[i], L[i], upper=upper))
                x_exp = torch.stack(x_exp_list)  # Stacked output
                x_act = torch.cholesky_solve(b, L, upper=upper)  # Actual output
                self.assertEqual(x_act, x_exp)  # Equality check
                Ax = np.matmul(A.cpu(), x_act.cpu())
                self.assertEqual(b, Ax)  # Correctness check

        for upper, batchsize in itertools.product([True, False], [1, 3, 4]):
            cholesky_solve_batch_helper((5, batchsize), (batchsize, 5, 10), upper)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @skipIfRocmVersionInRange([7, 14], [10, 1], "rocBLAS trsm regression, fixed by rocm-libraries#10503")
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_cholesky_solve_batched_many_batches(self, device, dtype):
        for A_dims, b_dims in zip([(5, 256, 256), (5,)], [(5, 10), (512, 512, 5, 10)]):
            for upper in [True, False]:
                for b, A, L in self.cholesky_solve_test_helper(A_dims, b_dims, upper, device, dtype):
                    x = torch.cholesky_solve(b, L, upper)
                    Ax = torch.matmul(A, x)
                    self.assertEqual(Ax, b.expand_as(Ax))

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_cholesky_solve_batched_broadcasting(self, device, dtype):
        from numpy.linalg import solve
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        def run_test(A_dims, b_dims, upper):
            A_matrix_size = A_dims[-1]
            A_batch_dims = A_dims[:-2]
            A = random_hermitian_pd_matrix(A_matrix_size, *A_batch_dims,
                                           dtype=dtype, device='cpu')
            b = torch.randn(*b_dims, dtype=dtype, device='cpu')
            x_exp = torch.tensor(solve(A.numpy(), b.numpy()), dtype=dtype, device=device)
            A, b = A.to(dtype=dtype, device=device), b.to(dtype=dtype, device=device)
            L = torch.linalg.cholesky(A, upper=upper)
            x = torch.cholesky_solve(b, L, upper=upper)
            self.assertEqual(x, x_exp)
            # https://github.com/pytorch/pytorch/issues/42695
            x = torch.cholesky_solve(b, L, upper=upper, out=x)
            self.assertEqual(x, x_exp)

        # test against numpy.linalg.solve
        for upper in [True, False]:
            run_test((2, 1, 3, 4, 4), (2, 1, 3, 4, 6), upper)  # no broadcasting
            run_test((2, 1, 3, 4, 4), (4, 6), upper)  # broadcasting b
            run_test((4, 4), (2, 1, 3, 4, 2), upper)  # broadcasting A
            run_test((1, 3, 1, 4, 4), (2, 1, 3, 4, 5), upper)  # broadcasting A & b

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky_solve_out_errors_and_warnings(self, device, dtype):
        # dtypes should be safely castable
        a = torch.eye(2, dtype=dtype, device=device)
        b = torch.randn(2, 1, dtype=dtype, device=device)
        out = torch.empty(0, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got result with dtype Int"):
            torch.cholesky_solve(b, a, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, dtype=dtype, device=wrong_device)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.cholesky_solve(b, a, out=out)

        # if out tensor with wrong shape is passed a warning is given
        with warnings.catch_warnings(record=True) as w:
            out = torch.empty(1, dtype=dtype, device=device)
            # Trigger warning
            torch.cholesky_solve(b, a, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_cholesky_solve_backward(self, device, dtype):
        b_dims = (5, 2)
        L_dims = (5, 5)

        for test_L_grad in (False, True):
            b = torch.randn(*b_dims, dtype=dtype, device=device, requires_grad=True)
            L = torch.randn(*L_dims, dtype=dtype, device=device, requires_grad=test_L_grad)
            if test_L_grad:
                torch.autograd.gradcheck(lambda b, L: torch.cholesky_solve(b, torch.tril(L), upper=False), (b, L))
            else:
                torch.autograd.gradcheck(lambda b: torch.cholesky_solve(b, L, upper=False), (b,))

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_cholesky_solve_forward_ad(self, device, dtype):
        # Regression test for https://github.com/pytorch/pytorch/issues/196694:
        # b has the shape of L.shape[:-1], and the JVP read it as a batch of vectors
        def f(t):
            L = t.new_tensor([[[2, 0], [0, 3]], [[3, 0], [1, 2]]]) + t * t.new_tensor([[[0, 0], [1, 0]], [[0, 0], [2, 0]]])
            b = t.new_tensor([[1, 2], [-1, 3]])
            w = t.new_tensor([[[1, 2], [3, 4]], [[2, -1], [4, 3]]])
            return (torch.cholesky_solve(b, L, upper=False) * w).sum()

        t = torch.tensor(-7.0, dtype=dtype, device=device)
        _, actual = torch.func.jvp(f, (t,), (torch.ones_like(t),))
        self.assertEqual(actual, torch.func.grad(f)(t))

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 2e-3, torch.complex64: 2e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_inverse(self, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_arg = partial(make_fullrank, device=device, dtype=dtype)

        def run_test(torch_inverse, matrix, batches, n):
            matrix_inverse = torch_inverse(matrix)

            # Compare against NumPy output
            # NumPy uses 'gesv' LAPACK routine solving the equation A A_inv = I
            # But in PyTorch 'gertf' + 'getrs' is used. As such, there may be some element-wise differences
            expected = np.linalg.inv(matrix.cpu().numpy())
            self.assertEqual(matrix_inverse, expected, atol=self.precision, rtol=self.precision)

            # Additional correctness tests, check matrix*matrix_inverse == identity
            identity = torch.eye(n, dtype=dtype, device=device)
            self.assertEqual(identity.expand_as(matrix), np.matmul(matrix.cpu(), matrix_inverse.cpu()))
            self.assertEqual(identity.expand_as(matrix), np.matmul(matrix_inverse.cpu(), matrix.cpu()))

            # check the out= variant
            # prepare the expected out tensor
            matrix_inverse_out = torch.empty(*batches, n, n, dtype=dtype, device=device)
            matrix_inverse_out_t = matrix_inverse_out.mT.clone(memory_format=torch.contiguous_format)
            matrix_inverse_out = matrix_inverse_out_t.mT
            ans = torch_inverse(matrix, out=matrix_inverse_out)
            self.assertEqual(matrix_inverse_out, ans, atol=0, rtol=0)
            self.assertEqual(matrix_inverse_out, matrix_inverse, atol=0, rtol=0)

            # batched matrices: 3+ dimensional tensors, check matrix_inverse same as single-inverse for each matrix
            if matrix.ndim > 2 and batches[0] != 0:
                expected_inv_list = []
                p = int(np.prod(batches))  # use `p` instead of -1, so that the test works for empty input as well
                for mat in matrix.contiguous().view(p, n, n):
                    expected_inv_list.append(torch_inverse(mat))
                expected_inv = torch.stack(expected_inv_list).view(*batches, n, n)
                if self.device_type == 'cuda' and dtype in [torch.float32, torch.complex64]:
                    # single-inverse is done using cuSOLVER, while batched inverse is done using MAGMA
                    # individual values can be significantly different for fp32, hence rather high rtol is used
                    # the important thing is that torch_inverse passes above checks with identity
                    self.assertEqual(matrix_inverse, expected_inv, atol=1e-1, rtol=1e-2)
                else:
                    self.assertEqual(matrix_inverse, expected_inv)

        # helper function for testing torch.linalg.inv_ex
        def test_inv_ex(input, out=None):
            if out is not None:
                info = torch.empty(0, dtype=torch.int32, device=device)
                return torch.linalg.inv_ex(input, out=(out, info)).inverse
            return torch.linalg.inv_ex(input).inverse

        for torch_inverse in [torch.inverse, torch.linalg.inv, test_inv_ex]:
            for batches, n in itertools.product(
                [[], [0], [2], [2, 1]],
                [0, 5]
            ):
                matrices = make_arg(*batches, n, n)
                run_test(torch_inverse, matrices, batches, n)

                # test non-contiguous input
                run_test(torch_inverse, matrices.mT, batches, n)
                if n > 0:
                    run_test(
                        torch_inverse,
                        make_arg(*batches, 2 * n, 2 * n)
                        .view(-1, n * 2, n * 2)[:, ::2, ::2].view(*batches, n, n),
                        batches, n
                    )

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_inv_ex_info_device(self, device, dtype):
        A = torch.eye(3, 3, dtype=dtype, device=device)
        info = torch.linalg.inv_ex(A).info
        self.assertTrue(info.device == A.device)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_inv_ex_singular(self, device, dtype):
        # if the input matrix is not invertible, info with positive integer is returned
        A = torch.eye(3, 3, dtype=dtype, device=device)
        A[-1, -1] = 0  # Now A is singular
        info = torch.linalg.inv_ex(A).info
        self.assertEqual(info, 3)
        with self.assertRaisesRegex(torch.linalg.LinAlgError,
                                    r'diagonal element 3 is zero, the inversion could not be completed'):
            torch.linalg.inv_ex(A, check_errors=True)

        # if at least one matrix in the batch is not positive definite,
        # batched info with positive integer for the corresponding matrix is returned
        A = torch.eye(3, 3, dtype=dtype, device=device)
        A = A.reshape((1, 3, 3))
        A = A.repeat(5, 1, 1)
        A[3, -2, -2] = 0  # Now A[3] is singular
        info = torch.linalg.inv_ex(A).info

        expected_info = torch.zeros(A.shape[:-2], dtype=torch.int32, device=device)
        expected_info[3] = 2
        self.assertEqual(info, expected_info)
        with self.assertRaisesRegex(torch.linalg.LinAlgError, r'\(Batch element 3\): The diagonal element 2 is zero'):
            torch.linalg.inv_ex(A, check_errors=True)

    @slowTest
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 2e-3, torch.complex64: 2e-3,
                        torch.float64: 1e-5, torch.complex128: 1e-5})
    def test_inverse_many_batches(self, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_arg = partial(make_fullrank, device=device, dtype=dtype)

        def test_inverse_many_batches_helper(torch_inverse, b, n):
            matrices = make_arg(b, n, n)
            matrices_inverse = torch_inverse(matrices)

            # Compare against NumPy output
            expected = np.linalg.inv(matrices.cpu().numpy())
            self.assertEqual(matrices_inverse, expected, atol=self.precision, rtol=1e-3)

        for torch_inverse in [torch.inverse, torch.linalg.inv]:
            test_inverse_many_batches_helper(torch_inverse, 5, 256)
            test_inverse_many_batches_helper(torch_inverse, 3, 512)

    @skipCPUIfNoLapack
    @skipXLA  # TODO: XLA doesn't raise exception
    @dtypes(*floating_and_complex_types())
    @skipIfTorchDynamo("https://github.com/pytorch/pytorch/issues/129882")
    def test_inverse_errors(self, device, dtype):
        # inverse expects batches of square matrices as input
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.inverse(torch.randn(2, 3, 4, 3))

        # if input is not invertible, RuntimeError is raised mentioning the first non-invertible batch
        def run_test_singular_input(batch_dim, n):
            x = torch.eye(3, 3, dtype=dtype, device=device).reshape((1, 3, 3)).repeat(batch_dim, 1, 1)
            x[n, -1, -1] = 0
            with self.assertRaisesRegex(torch.linalg.LinAlgError, rf'\(Batch element {n}\): The diagonal element 3 is zero'):
                torch.inverse(x)

        for params in [(1, 0), (2, 0), (2, 1), (4, 0), (4, 2), (10, 2)]:
            run_test_singular_input(*params)

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Test fails for float64 on GPU (P100, V100) on Meta infra")
    @skipCPUIfNoLapack
    @skipXLA  # TODO: XLA doesn't raise exception
    @dtypes(*floating_and_complex_types())
    def test_inverse_errors_large(self, device, dtype):
        # Test batched inverse of singular matrices reports errors without crashing (gh-51930)
        x = torch.empty((8, 10, 616, 616), dtype=dtype, device=device)
        x[:] = torch.eye(616, dtype=dtype, device=device)
        x[..., 10, 10] = 0
        with self.assertRaisesRegex(torch.linalg.LinAlgError, r'\(Batch element 0\): The diagonal element 11 is zero'):
            torch.inverse(x)

    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3, torch.float64: 1e-7, torch.complex128: 1e-7})
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_pinv(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        def run_test_main(A, hermitian):
            # Testing against definition for pseudo-inverses
            A_pinv = torch.linalg.pinv(A, hermitian=hermitian)
            np_A = A.cpu().numpy()
            np_A_pinv = A_pinv.cpu().numpy()
            if A.numel() > 0:
                self.assertEqual(A, np_A @ np_A_pinv @ np_A, atol=self.precision, rtol=self.precision)
                self.assertEqual(A_pinv, np_A_pinv @ np_A @ np_A_pinv, atol=self.precision, rtol=self.precision)
                self.assertEqual(np_A @ np_A_pinv, (np_A @ np_A_pinv).conj().swapaxes(-2, -1))
                self.assertEqual(np_A_pinv @ np_A, (np_A_pinv @ np_A).conj().swapaxes(-2, -1))
            else:
                self.assertEqual(A.shape, A_pinv.shape[:-2] + (A_pinv.shape[-1], A_pinv.shape[-2]))

            # Check out= variant
            out = torch.empty_like(A_pinv)
            ans = torch.linalg.pinv(A, hermitian=hermitian, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(ans, A_pinv)

        def run_test_numpy(A, hermitian):
            # Check against NumPy output
            # Test float rcond, and specific value for each matrix
            rconds = [float(torch.rand(1)), ]
            # Test different types of rcond tensor
            for rcond_type in all_types():
                rconds.append(torch.rand(A.shape[:-2], dtype=torch.double, device=device).to(rcond_type))
            # Test broadcasting of rcond
            if A.ndim > 2:
                rconds.append(torch.rand(A.shape[-3], device=device))
            for rcond in rconds:
                actual = torch.linalg.pinv(A, rcond=rcond, hermitian=hermitian)
                torch_rtol = torch.linalg.pinv(A, rtol=rcond, hermitian=hermitian)
                self.assertEqual(actual, torch_rtol)
                numpy_rcond = rcond if isinstance(rcond, float) else rcond.cpu().numpy()
                expected = np.linalg.pinv(A.cpu().numpy(), rcond=numpy_rcond, hermitian=hermitian)
                self.assertEqual(actual, expected, atol=self.precision, rtol=1e-5)

        for sizes in [(5, 5), (3, 5, 5), (3, 2, 5, 5),  # square matrices
                      (3, 2), (5, 3, 2), (2, 5, 3, 2),  # fat matrices
                      (2, 3), (5, 2, 3), (2, 5, 2, 3),  # thin matrices
                      (0, 0), (0, 2), (2, 0), (3, 0, 0), (0, 3, 0), (0, 0, 3)]:  # zero numel matrices
            A = torch.randn(*sizes, dtype=dtype, device=device)
            hermitian = False
            run_test_main(A, hermitian)
            run_test_numpy(A, hermitian)

        # Check hermitian = True
        for sizes in [(5, 5), (3, 5, 5), (3, 2, 5, 5),  # square matrices
                      (0, 0), (3, 0, 0), ]:  # zero numel square matrices
            A = random_hermitian_pd_matrix(sizes[-1], *sizes[:-2], dtype=dtype, device=device)
            hermitian = True
            run_test_main(A, hermitian)
            run_test_numpy(A, hermitian)

    @skipCPUIfNoLapack
    @skipIfTorchDynamo("Device check tests interact poorly with Dynamo's tracing")
    @dtypes(*floating_and_complex_types())
    def test_pinv_errors_and_warnings(self, device, dtype):
        # pinv requires at least 2D tensor
        a = torch.randn(1, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "expected a tensor with 2 or more dimensions"):
            torch.linalg.pinv(a)

        # if non-empty out tensor with wrong shape is passed a warning is given
        a = torch.randn(3, 3, dtype=dtype, device=device)
        out = torch.empty(7, 7, dtype=dtype, device=device)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.pinv(a, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes of out and input should be safely castable
        out = torch.empty_like(a).to(torch.int)
        with self.assertRaisesRegex(RuntimeError, "but got result with dtype Int"):
            torch.linalg.pinv(a, out=out)

        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            # device of out and input should match
            out = torch.empty_like(a).to(wrong_device)
            with self.assertRaisesRegex(RuntimeError, "Expected result and input tensors to be on the same device"):
                torch.linalg.pinv(a, out=out)

            # device of rcond and input should match
            wrong_device = 'cpu' if self.device_type != 'cpu' else 'cuda'
            rcond = torch.full((), 1e-2, device=wrong_device)
            with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
                torch.linalg.pinv(a, rcond=rcond)

        # rcond can't be complex
        rcond = torch.full((), 1j, device=device)
        with self.assertRaisesRegex(RuntimeError, "rcond tensor of complex type is not supported"):
            torch.linalg.pinv(a, rcond=rcond)

        # atol can't be complex
        atol = torch.full((), 1j, device=device)
        with self.assertRaisesRegex(RuntimeError, "atol tensor of complex type is not supported"):
            torch.linalg.pinv(a, atol=atol)

        # rtol can't be complex
        rtol = torch.full((), 1j, device=device)
        with self.assertRaisesRegex(RuntimeError, "rtol tensor of complex type is not supported"):
            torch.linalg.pinv(a, rtol=rtol)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @skipIfTorchDynamo("https://github.com/pytorch/pytorch/issues/129882")
    def test_inv_errors_and_warnings(self, device, dtype):
        # inv expects batches of square matrices as input
        a = torch.randn(2, 3, 4, 3, dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.linalg.inv(a)

        # inv requires the input to be at least 2 dimensional tensor
        a = torch.randn(2, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "must have at least 2 dimensions"):
            torch.linalg.inv(a)

        # if input is not invertible, RuntimeError is raised mentioning the first non-invertible batch
        def run_test_singular_input(batch_dim, n):
            a = torch.eye(3, 3, dtype=dtype, device=device).reshape((1, 3, 3)).repeat(batch_dim, 1, 1)
            a[n, -1, -1] = 0
            with self.assertRaisesRegex(torch.linalg.LinAlgError, rf"\(Batch element {n}\): The diagonal element 3 is zero"):
                torch.linalg.inv(a)

        for params in [(1, 0), (2, 0), (2, 1), (4, 0), (4, 2), (10, 2)]:
            run_test_singular_input(*params)

        # dtypes should match
        a = torch.eye(2, dtype=dtype, device=device)
        out = torch.empty(0, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got int instead"):
            torch.linalg.inv(a, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, device=wrong_device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.inv(a, out=out)

        # if out tensor with wrong shape is passed a warning is given
        with warnings.catch_warnings(record=True) as w:
            a = torch.eye(2, dtype=dtype, device=device)
            out = torch.empty(1, dtype=dtype, device=device)
            # Trigger warning
            torch.linalg.inv(a, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # if out tensor in batched column major format but with wrong a warning is given
        with warnings.catch_warnings(record=True) as w:
            a = torch.eye(2, dtype=dtype, device=device)
            out = torch.empty(3, 3, dtype=dtype, device=device)
            out = out.mT.clone(memory_format=torch.contiguous_format)
            out = out.mT
            self.assertTrue(out.mT.is_contiguous())
            # Trigger warning
            torch.linalg.inv(a, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

    def solve_test_helper(self, A_dims, b_dims, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_A = partial(make_fullrank, device=device, dtype=dtype)

        b = torch.randn(*b_dims, dtype=dtype, device=device)
        A = make_A(*A_dims)
        return b, A

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3})
    def test_solve(self, device, dtype):
        def run_test(n, batch, rhs):
            A_dims = (*batch, n, n)
            b_dims = (*batch, n, *rhs)
            b, A = self.solve_test_helper(A_dims, b_dims, device, dtype)

            # Correctness test
            x = torch.linalg.solve(A, b)
            if rhs == ():
                Ax = np.matmul(A.cpu(), x.unsqueeze(-1).cpu())
                Ax.squeeze_(-1)
            else:
                Ax = np.matmul(A.cpu(), x.cpu())
            self.assertEqual(b.expand_as(Ax), Ax)

            # Check against NumPy
            if rhs == ():
                # In NumPy 2, "b" can no longer be a vector (i.e. rhs == ()) if has batch dimensions.
                # So, reshape it to a matrix and back. Related documentation:
                # https://numpy.org/doc/1.26/reference/generated/numpy.linalg.solve.html
                # https://numpy.org/doc/2.0/reference/generated/numpy.linalg.solve.html
                expected = np.linalg.solve(A.cpu().numpy(), b.cpu().numpy().reshape(*b.shape, 1)).reshape(b.shape)
            else:
                expected = np.linalg.solve(A.cpu().numpy(), b.cpu().numpy())
            self.assertEqual(x, expected)

        batches = [(), (0, ), (3, ), (2, 3)]
        ns = [0, 5, 32]
        nrhs = [(), (1, ), (5, )]
        for n, batch, rhs in itertools.product(ns, batches, nrhs):
            run_test(n, batch, rhs)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_solve_batched_broadcasting(self, device, dtype):
        from numpy.linalg import solve

        def run_test(A_dims, B_dims):
            A_matrix_size = A_dims[-1]
            A_batch_dims = A_dims[:-2]
            B, A = self.solve_test_helper(A_batch_dims + (A_matrix_size, A_matrix_size), B_dims, device, dtype)
            actual = torch.linalg.solve(A, B)
            expected = solve(A.cpu().numpy(), B.cpu().numpy())
            self.assertEqual(actual, expected)

        # test against numpy.linalg.solve
        run_test((5, 5), (2, 0, 5, 3))  # broadcasting with 0 batch dim
        run_test((2, 0, 5, 5), (5, 3))  # broadcasting with 0 batch dim
        run_test((2, 1, 3, 4, 4), (4, 6))  # broadcasting B
        run_test((4, 4), (2, 1, 3, 4, 2))  # broadcasting A
        run_test((1, 3, 1, 4, 4), (2, 1, 3, 4, 5))  # broadcasting A & B

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    @precisionOverride({torch.float: 1e-4, torch.cfloat: 1e-4})
    def test_tensorsolve(self, device, dtype):
        def run_test(a_shape, dims):
            a = torch.randn(a_shape, dtype=dtype, device=device)
            b = torch.randn(a_shape[:2], dtype=dtype, device=device)
            result = torch.linalg.tensorsolve(a, b, dims=dims)
            expected = np.linalg.tensorsolve(a.cpu().numpy(), b.cpu().numpy(), axes=dims)
            self.assertEqual(result, expected)

            # check the out= variant
            out = torch.empty_like(result)
            ans = torch.linalg.tensorsolve(a, b, dims=dims, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(ans, result)

        a_shapes = [(2, 3, 6), (3, 4, 4, 3)]
        dims = [None, (0, 2)]
        for a_shape, d in itertools.product(a_shapes, dims):
            run_test(a_shape, d)

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_tensorsolve_empty(self, device, dtype):
        # Check for empty inputs. NumPy does not work for these cases.
        a = torch.empty(0, 0, 1, 2, 3, 0, dtype=dtype, device=device)
        b = torch.empty(a.shape[:2], dtype=dtype, device=device)
        x = torch.linalg.tensorsolve(a, b)
        self.assertEqual(torch.tensordot(a, x, dims=len(x.shape)), b)

    @skipCPUIfNoLapack
    @dtypes(torch.float32)
    def test_tensorsolve_errors_and_warnings(self, device, dtype):
        # tensorsolve expects the input that can be reshaped to a square matrix
        a = torch.eye(2 * 3 * 4, dtype=dtype, device=device).reshape((2 * 3, 4, 2, 3, 4))
        b = torch.randn(8, 4, dtype=dtype, device=device)
        self.assertTrue(np.prod(a.shape[2:]) != np.prod(b.shape))
        with self.assertRaisesRegex(RuntimeError, r'Expected self to satisfy the requirement'):
            torch.linalg.tensorsolve(a, b)

        # if non-empty out tensor with wrong shape is passed a warning is given
        out = torch.empty_like(a)
        b = torch.randn(6, 4, dtype=dtype, device=device)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.tensorsolve(a, b, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should be safely castable
        out = torch.empty_like(a).to(torch.int)
        with self.assertRaisesRegex(RuntimeError, "but got result with dtype Int"):
            torch.linalg.tensorsolve(a, b, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, dtype=dtype, device=wrong_device)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.tensorsolve(a, b, out=out)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_tensorinv(self, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values

        def run_test(a_shape, ind):
            n = 1
            for s in a_shape[:ind]:
                n *= s
            a = make_fullrank(n, n, dtype=dtype, device=device).reshape(a_shape)
            a_numpy = a.cpu().numpy()
            result = torch.linalg.tensorinv(a, ind=ind)
            expected = np.linalg.tensorinv(a_numpy, ind=ind)
            self.assertEqual(result, expected)

            # check the out= variant
            out = torch.empty_like(result)
            ans = torch.linalg.tensorinv(a, ind=ind, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(ans, result)

        # compare to NumPy output
        if not torch.version.hip:
            # https://github.com/pytorch/pytorch/issues/174913
            # Skip one config due to regression on ROCm 7.2 for hipSolver.
            # Rather than skip entire unit test using @skipIfRocm
            # This happened on MI355, MI300, and MI200.
            # Mismatched elements: 1 / 144 (0.7%)
            # Greatest absolute difference: 0.00130462646484375 at index (1, 3, 6) (up to 0.001 allowed)
            # Greatest relative difference: 1.5133813576539978e-05 at index (1, 3, 6) (up to 1.3e-06 allowed)
            run_test((12, 3, 4), ind=1)
        run_test((3, 8, 24), ind=2)
        run_test((18, 3, 3, 2), ind=1)
        run_test((1, 4, 2, 2), ind=2)
        run_test((2, 3, 5, 30), ind=3)
        run_test((24, 2, 2, 3, 2), ind=1)
        run_test((3, 4, 2, 3, 2), ind=2)
        run_test((1, 2, 3, 2, 3), ind=3)
        run_test((3, 2, 1, 2, 12), ind=4)

    @skipMeta  # See https://github.com/pytorch/pytorch/issues/53739
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_tensorinv_empty(self, device, dtype):
        for ind in range(1, 4):
            # Check for empty inputs. NumPy does not work for these cases.
            a = torch.empty(0, 0, 1, 2, 3, 0, dtype=dtype, device=device)
            a_inv = torch.linalg.tensorinv(a, ind=ind)
            self.assertEqual(a_inv.shape, a.shape[ind:] + a.shape[:ind])

    @skipMeta  # See https://github.com/pytorch/pytorch/issues/53739
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_tensorinv_errors_and_warnings(self, device, dtype):

        def check_shape(a_shape, ind):
            # tensorinv requires the input to satisfy
            # prod(a.shape[ind:]) == prod(a.shape[:ind])
            a = torch.randn(a_shape, dtype=dtype, device=device)
            with self.assertRaisesRegex(RuntimeError, "Expected self to satisfy the requirement"):
                torch.linalg.tensorinv(a, ind=ind)

        def check_ind(a_shape, ind):
            a = torch.randn(a_shape, dtype=dtype, device=device)
            with self.assertRaisesRegex(RuntimeError, "Expected a strictly positive integer"):
                torch.linalg.tensorinv(a, ind=ind)

        def check_out(a_shape, ind):
            # if non-empty out tensor with wrong shape is passed a warning is given
            a = torch.randn(a_shape, dtype=dtype, device=device)
            out = torch.empty_like(a)
            with warnings.catch_warnings(record=True) as w:
                # Trigger warning
                torch.linalg.tensorinv(a, ind=ind, out=out)
                # Check warning occurs
                self.assertEqual(len(w), 1)
                self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

            # dtypes should be safely castable
            out = torch.empty(0, dtype=torch.int, device=device)
            with self.assertRaisesRegex(RuntimeError, "but got result with dtype Int"):
                torch.linalg.tensorinv(a, ind=ind, out=out)

            # device should match
            wrong_device = self._get_other_device(dtype=dtype)
            if wrong_device is not None:
                out = torch.empty(0, dtype=dtype, device=wrong_device)
                with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                    torch.linalg.tensorinv(a, ind=ind, out=out)

        # test for invalid shape
        check_shape((2, 3, 4), ind=1)
        check_shape((1, 2, 3, 4), ind=3)

        # test for invalid ind
        check_ind((12, 3, 4), ind=-1)
        check_ind((18, 3, 3, 2), ind=0)

        # test for invalid out tensor
        check_out((12, 3, 4), ind=1)
        check_out((3, 8, 24), ind=2)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_tensorinv_singular_input(self, device, dtype):

        def check_singular_input(a_shape, ind):
            prod_ind_end = np.prod(a_shape[ind:])
            a = torch.eye(prod_ind_end, dtype=dtype, device=device)
            a[-1, -1] = 0   # Now `a` is singular
            a = a.reshape(a_shape)
            with self.assertRaisesRegex(torch.linalg.LinAlgError, "The diagonal element"):
                torch.linalg.tensorinv(a, ind=ind)

        # test for non-invertible input
        check_singular_input((12, 3, 4), ind=1)
        check_singular_input((3, 6, 18), ind=2)

    def _test_dot_vdot_vs_numpy(self, device, dtype, torch_fn, np_fn):
        def check(x, y):
            # Compare with numpy
            res = torch_fn(x, y)
            if x.dtype == torch.bfloat16:
                ref = torch.from_numpy(np.array(np_fn(x.cpu().float().numpy(), y.cpu().float().numpy())))
            else:
                ref = torch.from_numpy(np.array(np_fn(x.cpu().numpy(), y.cpu().numpy())))
            if res.dtype == torch.bfloat16:
                self.assertEqual(res.cpu(), ref.bfloat16())
            else:
                self.assertEqual(res.cpu(), ref)

            # Test out variant
            out = torch.empty_like(res)
            torch_fn(x, y, out=out)
            self.assertEqual(out, res)

        # Empty
        x = torch.tensor([], dtype=dtype, device=device)
        y = torch.tensor([], dtype=dtype, device=device)
        check(x, y)

        # Contiguous
        x = 0.1 * torch.randn(5000, dtype=dtype, device=device)
        y = 0.1 * torch.randn(5000, dtype=dtype, device=device)
        check(x, y)

        # 0 strided
        y = 0.1 * torch.randn(1, dtype=dtype, device=device).expand(5000)
        check(x, y)

        # 2 strided
        check(x[::2], y[::2])

    @dtypes(torch.float, torch.cfloat, torch.bfloat16, torch.float16)
    @dtypesIfCUDA(torch.float, torch.cfloat)
    @precisionOverride({torch.cfloat: 1e-4, torch.float32: 5e-5, torch.bfloat16: 1e-0})
    def test_dot_vs_numpy(self, device, dtype):
        self._test_dot_vdot_vs_numpy(device, dtype, torch.dot, np.dot)

    @dtypes(torch.float, torch.cfloat)
    @precisionOverride({torch.cfloat: 1e-4, torch.float32: 5e-5})
    def test_vdot_vs_numpy(self, device, dtype):
        self._test_dot_vdot_vs_numpy(device, dtype, torch.vdot, np.vdot)

    def _test_dot_vdot_invalid_args(self, device, torch_fn, complex_dtypes=False):
        def check(x, y, regex):
            with self.assertRaisesRegex(RuntimeError, regex):
                torch_fn(x, y)

        if complex_dtypes:
            x = torch.randn(1, dtype=torch.cfloat, device=device)
            y = torch.randn(3, dtype=torch.cdouble, device=device)
        else:
            x = torch.randn(1, dtype=torch.float, device=device)
            y = torch.randn(3, dtype=torch.double, device=device)

        check(x, y, 'dot : expected both vectors to have same dtype')
        check(x.reshape(1, 1), y, '1D tensors expected')
        check(x.expand(9), y.to(x.dtype), 'inconsistent tensor size')

        if self.device_type != 'cpu':
            x_cpu = x.expand(3).cpu()
            check(x_cpu, y.to(x.dtype), 'Expected all tensors to be on the same device')

    def test_vdot_invalid_args(self, device):
        self._test_dot_vdot_invalid_args(device, torch.vdot)
        self._test_dot_vdot_invalid_args(device, torch.vdot, complex_dtypes=True)

    def test_dot_invalid_args(self, device):
        self._test_dot_vdot_invalid_args(device, torch.dot)
        self._test_dot_vdot_invalid_args(device, torch.dot, complex_dtypes=True)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_matrix_rank(self, device, dtype):
        matrix_rank = torch.linalg.matrix_rank

        def run_test(shape0, shape1, batch):
            a = torch.randn(*batch, shape0, shape1, dtype=dtype, device=device)
            rank_a = matrix_rank(a)

            self.assertEqual(rank_a, matrix_rank(a.mH))
            aaH = torch.matmul(a, a.mH)
            rank_aaH = matrix_rank(aaH)
            rank_aaH_hermitian = matrix_rank(aaH, hermitian=True)
            self.assertEqual(rank_aaH, rank_aaH_hermitian)
            aHa = torch.matmul(a.mH, a)
            self.assertEqual(matrix_rank(aHa), matrix_rank(aHa, hermitian=True))

            # check against NumPy
            self.assertEqual(rank_a, np.linalg.matrix_rank(a.cpu().numpy()))
            self.assertEqual(matrix_rank(a, 0.01), np.linalg.matrix_rank(a.cpu().numpy(), 0.01))

            self.assertEqual(rank_aaH, np.linalg.matrix_rank(aaH.cpu().numpy()))
            self.assertEqual(matrix_rank(aaH, 0.01), np.linalg.matrix_rank(aaH.cpu().numpy(), 0.01))

            # hermitian flag for NumPy was added in 1.14.0
            if np.lib.NumpyVersion(np.__version__) >= '1.14.0':
                self.assertEqual(rank_aaH_hermitian,
                                 np.linalg.matrix_rank(aaH.cpu().numpy(), hermitian=True))
                self.assertEqual(matrix_rank(aaH, 0.01, True),
                                 np.linalg.matrix_rank(aaH.cpu().numpy(), 0.01, True))

            # check out= variant
            out = torch.empty(a.shape[:-2], dtype=torch.int64, device=device)
            ans = matrix_rank(a, out=out)
            self.assertEqual(ans, out)
            self.assertEqual(ans, rank_a)

        shapes = (3, 13)
        batches = ((), (0, ), (4, ), (3, 5, ))
        for (shape0, shape1), batch in zip(itertools.product(shapes, reversed(shapes)), batches):
            run_test(shape0, shape1, batch)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_matrix_rank_atol(self, device, dtype):

        def run_test_atol(shape0, shape1, batch):
            a = make_tensor((*batch, shape0, shape1), dtype=dtype, device=device)
            # Check against NumPy output
            # Test float tol, and specific value for each matrix
            tolerances = [float(torch.rand(1)), ]
            # Test different types of tol tensor
            for tol_type in all_types():
                tolerances.append(make_tensor(a.shape[:-2], dtype=tol_type, device=device, low=0))
            # Test broadcasting of tol
            if a.ndim > 2:
                tolerances.append(make_tensor(a.shape[-3], dtype=torch.float32, device=device, low=0))
            for tol_ in tolerances:
                actual = torch.linalg.matrix_rank(a, atol=tol_)
                actual_tol = torch.linalg.matrix_rank(a, tol=tol_)
                self.assertEqual(actual, actual_tol)
                numpy_tol = tol_ if isinstance(tol_, float) else tol_.cpu().numpy()
                expected = np.linalg.matrix_rank(a.cpu().numpy(), tol=numpy_tol)
                self.assertEqual(actual, expected)

        shapes = (3, 13)
        batches = ((), (0, ), (4, ), (3, 5, ))
        for (shape0, shape1), batch in zip(itertools.product(shapes, reversed(shapes)), batches):
            run_test_atol(shape0, shape1, batch)

    @skipCPUIfNoLapack
    @dtypes(torch.float64)
    def test_matrix_rank_atol_rtol(self, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_arg = partial(make_fullrank, device=device, dtype=dtype)

        # creates a matrix with singular values rank=n and singular values in range [2/3, 3/2]
        # the singular values are 1 + 1/2, 1 - 1/3, 1 + 1/4, 1 - 1/5, ...
        n = 9
        a = make_arg(n, n)

        # test float and tensor variants
        for tol_value in [0.81, torch.tensor(0.81, device=device)]:
            # using rtol (relative tolerance) takes into account the largest singular value (1.5 in this case)
            result = torch.linalg.matrix_rank(a, rtol=tol_value)
            self.assertEqual(result, 2)  # there are 2 singular values above 1.5*0.81 = 1.215

            # atol is used directly to compare with singular values
            result = torch.linalg.matrix_rank(a, atol=tol_value)
            self.assertEqual(result, 7)  # there are 7 singular values above 0.81

            # when both are specified the maximum tolerance is used
            result = torch.linalg.matrix_rank(a, atol=tol_value, rtol=tol_value)
            self.assertEqual(result, 2)  # there are 2 singular values above max(0.81, 1.5*0.81)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_matrix_rank_empty(self, device, dtype):
        matrix_rank = torch.linalg.matrix_rank

        # NumPy doesn't work for input with no elements
        def run_test(shape0, shape1, batch):
            a = torch.randn(*batch, shape0, shape1, dtype=dtype, device=device)
            rank_a = matrix_rank(a)
            expected = torch.zeros(batch, dtype=torch.int64, device=device)

            self.assertEqual(rank_a, matrix_rank(a.mH))

            aaH = torch.matmul(a, a.mH)
            rank_aaH = matrix_rank(aaH)
            rank_aaH_hermitian = matrix_rank(aaH, hermitian=True)
            self.assertEqual(rank_aaH, rank_aaH_hermitian)

            aHa = torch.matmul(a.mH, a)
            self.assertEqual(matrix_rank(aHa), matrix_rank(aHa, hermitian=True))

            self.assertEqual(rank_a, expected)
            self.assertEqual(matrix_rank(a, 0.01), expected)

            self.assertEqual(rank_aaH, expected)
            self.assertEqual(matrix_rank(aaH, 0.01), expected)

            self.assertEqual(rank_aaH_hermitian, expected)
            self.assertEqual(matrix_rank(aaH, 0.01, True), expected)

        batches = ((), (4, ), (3, 5, ))
        for batch in batches:
            run_test(0, 0, batch)
            run_test(0, 3, batch)
            run_test(3, 0, batch)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_matrix_rank_out_errors_and_warnings(self, device, dtype):
        # dtypes should be safely castable
        a = torch.eye(2, dtype=dtype, device=device)
        out = torch.empty(0, dtype=torch.bool, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got result with dtype Bool"):
            torch.linalg.matrix_rank(a, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, dtype=dtype, device=wrong_device)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.matrix_rank(a, out=out)

        # if out tensor with wrong shape is passed a warning is given
        with warnings.catch_warnings(record=True) as w:
            out = torch.empty(3, dtype=dtype, device=device)
            # Trigger warning
            torch.linalg.matrix_rank(a, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_matrix_rank_basic(self, device, dtype):
        matrix_rank = torch.linalg.matrix_rank

        a = torch.eye(10, dtype=dtype, device=device)
        self.assertEqual(matrix_rank(a).item(), 10)
        self.assertEqual(matrix_rank(a, hermitian=True).item(), 10)

        a[5, 5] = 0
        self.assertEqual(matrix_rank(a).item(), 9)
        self.assertEqual(matrix_rank(a, hermitian=True).item(), 9)

    @dtypes(torch.double)
    # This tests only the cases where torch.chain_matmul differs from torch.linalg.multi_dot which this is an "alias" for.
    def test_chain_matmul(self, device, dtype):
        # chain_matmul accepts a single input tensor while multi_dot does not
        t = make_tensor((2, 2), dtype=dtype, device=device)
        self.assertEqual(t, torch.chain_matmul(t))
        with self.assertRaisesRegex(RuntimeError, r"chain_matmul\(\): Expected one or more matrices"):
            torch.chain_matmul()

        # chain_matmul expects all tensors to be 2D whereas multi_dot allows the first and last tensors to
        # be either 1D or 2D
        with self.assertRaisesRegex(RuntimeError, r"Tensor dimension is 1, expected 2 instead"):
            torch.chain_matmul(make_tensor(1, dtype=dtype, device=device), make_tensor(1, dtype=dtype, device=device))

    @dtypes(torch.double, torch.cdouble)
    def test_multi_dot(self, device, dtype):
        def check(*shapes):
            tensors = [make_tensor(shape, dtype=dtype, device=device) for shape in shapes]
            np_arrays = [tensor.cpu().numpy() for tensor in tensors]
            res = torch.linalg.multi_dot(tensors).cpu()
            ref = torch.from_numpy(np.array(np.linalg.multi_dot(np_arrays)))
            self.assertEqual(res, ref)

        # test for inputs with empty dimensions
        check([0], [0])
        check([2], [2, 0])
        check([1, 0], [0])
        check([0, 2], [2, 1])
        check([2, 2], [2, 0])
        check([2, 0], [0, 3])
        check([0, 0], [0, 1])
        check([4, 2], [2, 0], [0, 3], [3, 2])

        # test variable output shapes
        check([2], [2])
        check([1, 2], [2])
        check([2], [2, 1])
        check([1, 2], [2, 1])
        check([3, 2], [2, 4])

        # test multiple input tensors
        check([3], [3, 4], [4, 2], [2, 5], [5])
        check([1, 2], [2, 2], [2, 3], [3, 1])

        # test large tensors
        check([10, 100], [100, 5], [5, 50])
        check([10, 20], [20, 30], [30, 5])

    @dtypes(torch.float)
    def test_multi_dot_errors(self, device, dtype):
        def check(tensors, out, msg):
            with self.assertRaisesRegex(RuntimeError, msg):
                torch.linalg.multi_dot(tensors, out=out)

        a = make_tensor(2, dtype=dtype, device=device)

        check([], None, "expected at least 2 tensors")
        check([a], None, "expected at least 2 tensors")

        check([torch.tensor(1, device=device, dtype=dtype), a], None, "the first tensor must be 1D or 2D")
        check([a, torch.tensor(1, device=device, dtype=dtype)], None, "the last tensor must be 1D or 2D")

        check([a, a, a], None, "tensor 1 must be 2D")
        check([a, make_tensor((2, 2, 2), dtype=dtype, device=device), a], None, "tensor 1 must be 2D")

        check([a, make_tensor(2, dtype=torch.double, device=device)], None, "all tensors must have be the same dtype")
        check([a, a], torch.empty(0, device=device, dtype=torch.double), "expected out tensor to have dtype")

        if self.device_type != 'cpu':
            check([a, make_tensor(2, dtype=dtype, device="cpu")], None, "all tensors must be on the same device")
            check([a, a], torch.empty(0, dtype=dtype), "expected out tensor to be on device")

        check([a, make_tensor(3, dtype=dtype, device=device)], None, "cannot be multiplied")
        check([a, make_tensor((3, 2), dtype=dtype, device=device), a], None, "cannot be multiplied")

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_qr_vs_numpy(self, device, dtype):
        """
        test torch.linalg.qr vs numpy.linalg.qr
        """
        sizes_to_test = [
            (7, 5),
            (5, 7),
            (5, 0),    # empty
            (0, 5),    # empty
        ]
        for size in sizes_to_test:
            t = torch.randn(size, device=device, dtype=dtype)
            np_t = t.cpu().numpy()
            for mode in ['reduced', 'complete']:
                exp_q, exp_r = np.linalg.qr(np_t, mode=mode)
                q, r = torch.linalg.qr(t, mode=mode)
                self.assertEqual(q, exp_q)
                self.assertEqual(r, exp_r)
            #
            # for mode='r' we need a special logic because numpy returns only r
            exp_r = np.linalg.qr(np_t, mode='r')
            q, r = torch.linalg.qr(t, mode='r')
            # check that q is empty
            self.assertEqual(q.shape, (0,))
            self.assertEqual(q.dtype, t.dtype)
            self.assertEqual(q.device, t.device)
            # check r
            self.assertEqual(r, exp_r)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float)
    def test_linalg_qr_autograd(self, device, dtype):
        # Check differentiability for modes as specified in the docs.
        # Differentiability in all cases is only guaranteed if first k = min(m, n) columns are linearly independent.
        # Mode 'reduced' is always differentiable.
        # Mode 'r' is never differentiable.
        # Mode 'complete' is differentiable for m <= n.
        for mode in 'complete', 'reduced', 'r':
            for m, n in [(5, 7), (7, 5)]:
                # Random matrix inputs will effectively satisfy rank requirement of k = min(m, n) columns linearly
                # independent.
                inp = torch.randn((m, n), device=device, dtype=dtype, requires_grad=True)
                q, r = torch.linalg.qr(inp, mode=mode)
                b = torch.sum(r)
                if mode == 'complete' and m > n:
                    with self.assertRaisesRegex(RuntimeError,
                                                "The QR decomposition is not differentiable when mode='complete' and "
                                                "nrows > ncols"):
                        b.backward()
                elif mode == 'r':
                    # torch.linalg.qr(mode='r') returns only 'r' and discards 'q', but
                    # without 'q' you cannot compute the backward pass. Check that
                    # linalg_qr_backward complains cleanly in that case.
                    self.assertEqual(q.shape, (0,))  # empty tensor
                    with self.assertRaisesRegex(RuntimeError,
                                                "The derivative of linalg.qr depends on Q"):
                        b.backward()
                else:
                    b.backward()

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_qr_batched(self, device, dtype):
        """
        test torch.linalg.qr vs numpy.linalg.qr. We need some special logic
        because numpy does not support batched qr
        """
        def np_qr_batched(a, mode):
            """poor's man batched version of np.linalg.qr"""
            all_q = []
            all_r = []
            for matrix in a:
                result = np.linalg.qr(matrix, mode=mode)
                if mode == 'r':
                    all_r.append(result)
                else:
                    q, r = result
                    all_q.append(q)
                    all_r.append(r)
            if mode == 'r':
                return np.array(all_r)
            else:
                return np.array(all_q), np.array(all_r)

        t = torch.randn((3, 7, 5), device=device, dtype=dtype)
        np_t = t.cpu().numpy()
        for mode in ['reduced', 'complete']:
            exp_q, exp_r = np_qr_batched(np_t, mode=mode)
            q, r = torch.linalg.qr(t, mode=mode)
            self.assertEqual(q, exp_q)
            self.assertEqual(r, exp_r)
        # for mode='r' we need a special logic because numpy returns only r
        exp_r = np_qr_batched(np_t, mode='r')
        q, r = torch.linalg.qr(t, mode='r')
        # check that q is empty
        self.assertEqual(q.shape, (0,))
        self.assertEqual(q.dtype, t.dtype)
        self.assertEqual(q.device, t.device)
        # check r
        self.assertEqual(r, exp_r)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_polar(self, device, dtype):
        # Polar decomposition A = U @ H: U has orthonormal columns and H is
        # symmetric/Hermitian positive-semidefinite.
        def run_test(shape):
            A = make_tensor(shape, device=device, dtype=dtype, low=-2, high=2)
            U, H = torch.linalg.polar(A)

            m, n = shape[-2:]
            self.assertEqual(U.shape, A.shape)
            self.assertEqual(H.shape, (*shape[:-2], n, n))
            self.assertEqual(U.dtype, dtype)
            self.assertEqual(H.dtype, dtype)

            # Tolerance scales with the contraction dimension: the U @ H and
            # U^H @ U products accumulate O(m) rounding terms, which exceeds the
            # default tolerance at the larger sizes below. The complex CUDA path
            # (SVD-based, since cuSOLVER Xpolar is real-only) is the least tight,
            # so leave generous headroom.
            eps = torch.finfo(dtype).eps
            atol, rtol = 50 * m * eps, 50 * m * eps

            # Reconstruction A = U @ H.
            self.assertEqual(U @ H, A, atol=atol, rtol=rtol)
            # U has orthonormal columns.
            eye = torch.eye(n, device=device, dtype=dtype).expand(*shape[:-2], n, n)
            self.assertEqual(U.mH @ U, eye, atol=atol, rtol=rtol)
            # H is Hermitian.
            self.assertEqual(H, H.mH)

        for shape in [(4, 4), (7, 5), (1, 1), (16, 3)]:
            run_test(shape)
        # larger square + tall (exercises a non-trivial QDWH iteration count and
        # the real cuSOLVER workspace sizing, closer to the orthogonalization
        # use case)
        for shape in [(256, 256), (512, 128)]:
            run_test(shape)
        # batched
        for shape in [(3, 7, 5), (2, 4, 4, 4)]:
            run_test(shape)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.double, torch.cdouble)
    @parametrize("shape", [(4, 4), (5, 3)], name_fn=lambda shape: "x".join(map(str, shape)))
    def test_polar_autograd(self, device, dtype, shape):
        # Full column rank (distinct singular values) keeps A^H A positive-definite,
        # the regime where the decomposition is differentiable.
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        A = make_fullrank(*shape, device=device, dtype=dtype).requires_grad_(True)
        # check_undefined_grad=False: dynamo_wrapped traces backward with grad defined.
        self.assertTrue(torch.autograd.gradcheck(torch.linalg.polar, (A,), check_undefined_grad=False, check_forward_ad=True))
        self.assertTrue(torch.autograd.gradgradcheck(torch.linalg.polar, (A,), check_undefined_grad=False))

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double)
    def test_polar_ill_conditioned(self, device, dtype):
        # QDWH is designed to stay accurate on ill-conditioned inputs. Build a
        # matrix with a wide spread of singular values (cond ~ 1e8) and check
        # the polar factors still reconstruct it.
        n = 64
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        Q, _ = torch.linalg.qr(make_fullrank(n, n, device=device, dtype=dtype))
        s = torch.logspace(0, -8, n, device=device, dtype=dtype)
        A = (Q * s) @ Q.mH
        U, H = torch.linalg.polar(A)
        # Reconstruction error on an ill-conditioned input scales with the
        # condition number (~1e8), not eps, and the cuSOLVER QDWH and SVD
        # fallback (e.g. on ROCm) backends settle at slightly different points.
        # Bound the absolute error generously; a relative tolerance is
        # meaningless for the near-zero entries that dominate this matrix.
        atol = 1e-4 if dtype == torch.float else 1e-8
        self.assertEqual(U @ H, A, atol=atol, rtol=0)
        eye = torch.eye(n, device=device, dtype=dtype)
        self.assertEqual(U.mH @ U, eye, atol=atol, rtol=0)
        # H is symmetric/Hermitian positive-semidefinite.
        self.assertEqual(H, H.mH, atol=atol, rtol=0)
        self.assertGreaterEqual(torch.linalg.eigvalsh(H).min().item(), -atol)


    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float)
    def test_polar_error_cases(self, device, dtype):
        # Fewer rows than columns is unsupported.
        A = torch.randn((3, 5), device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "at least as many rows as columns"):
            torch.linalg.polar(A)
        # Must be a matrix.
        v = torch.randn(5, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "must have at least 2 dimensions"):
            torch.linalg.polar(v)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_polar_out(self, device, dtype):
        # The out= variant must work and produce the bitwise-same result as the
        # functional call: both must select the same algorithm (QDWH on CUDA,
        # SVD on CPU). A divergence here would mean eager and out=/compiled
        # paths disagree. Check both a single matrix (CUDA QDWH path) and a
        # batch (falls through to the SVD kernel on both call forms).
        for shape in [(8, 4), (3, 8, 4)]:
            A = make_tensor(shape, device=device, dtype=dtype, low=-2, high=2)
            U_exp, H_exp = torch.linalg.polar(A)
            U = torch.empty_like(U_exp)
            H = torch.empty_like(H_exp)
            ret = torch.linalg.polar(A, out=(U, H))
            self.assertEqual(ret[0].data_ptr(), U.data_ptr())
            self.assertEqual(ret[1].data_ptr(), H.data_ptr())
            self.assertEqual(U, U_exp, atol=0, rtol=0)
            self.assertEqual(H, H_exp, atol=0, rtol=0)
            self.assertEqual(U @ H, A)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float)
    def test_polar_out_validation(self, device, dtype):
        # out= must enforce the structured-op contract identically on every
        # backend: reject a dtype-mismatched output, and resize an empty one.
        # (The CUDA cuSOLVER override must not bypass these checks.)
        A = make_tensor((8, 4), device=device, dtype=dtype, low=-2, high=2)

        # Dtype mismatch -> error.
        wrong_dt = torch.float64 if dtype == torch.float else torch.float
        U = torch.empty((8, 4), device=device, dtype=wrong_dt)
        H = torch.empty((4, 4), device=device, dtype=wrong_dt)
        with self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            torch.linalg.polar(A, out=(U, H))

        # Empty outputs -> resized to the required shape. This is the supported
        # path (resizing a non-empty, wrong-shaped out is deprecated), and it
        # exercises the structured out= resize machinery.
        U = torch.empty(0, device=device, dtype=dtype)
        H = torch.empty(0, device=device, dtype=dtype)
        torch.linalg.polar(A, out=(U, H))
        self.assertEqual(U.shape, (8, 4))
        self.assertEqual(H.shape, (4, 4))
        self.assertEqual(U @ H, A)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double)
    def test_polar_noncontiguous(self, device, dtype):
        def check(A):
            U, H = torch.linalg.polar(A)
            self.assertEqual(U @ H, A)
            # Outputs follow the contiguous layout the meta function promises.
            self.assertTrue(U.is_contiguous())
            self.assertTrue(H.is_contiguous())

        # Column-major (transposed) input: one matrix dim still has unit stride.
        A = make_tensor((4, 8), device=device, dtype=dtype, low=-2, high=2).mT
        self.assertFalse(A.is_contiguous())
        check(A)

        # Fully non-dense input: a strided slice where neither matrix dim has a
        # unit stride, exercising the general (non-row/col-major) layout path.
        base = make_tensor((16, 8), device=device, dtype=dtype, low=-2, high=2)
        A = base[::2, ::2]  # (8, 4), strides (16, 2) -- no unit stride
        self.assertFalse(A.is_contiguous())
        self.assertNotIn(1, A.stride())
        check(A)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double)
    def test_polar_empty(self, device, dtype):
        # n == 0 (and m == 0) are degenerate but valid; U keeps A's shape and H
        # is (n, n). This exercises the aten fallthrough (the cuSOLVER override
        # declines empty inputs).
        for shape in [(4, 0), (0, 0)]:
            A = torch.randn(shape, device=device, dtype=dtype)
            U, H = torch.linalg.polar(A)
            self.assertEqual(U.shape, A.shape)
            self.assertEqual(H.shape, (shape[-1], shape[-1]))

    @skipCUDAIfNoCusolver
    @dtypes(torch.float, torch.double)
    def test_polar_meta_stride_consistency(self, device, dtype):
        # The eager output strides must match what the meta kernel declares,
        # otherwise compiled/exported graphs assume the wrong layout.
        A = make_tensor((8, 4), device=device, dtype=dtype, low=-2, high=2)
        U, H = torch.linalg.polar(A)
        Am = A.to(device="meta")
        Um, Hm = torch.ops.aten.linalg_polar(Am)
        self.assertEqual(U.stride(), Um.stride())
        self.assertEqual(H.stride(), Hm.stride())

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float)
    def test_qr_error_cases(self, device, dtype):
        t1 = torch.randn(5, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, 'linalg.qr: The input tensor A must have at least 2 dimensions.'):
            torch.linalg.qr(t1)
        t2 = torch.randn((5, 7), device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "qr received unrecognized mode 'hello'"):
            torch.linalg.qr(t2, mode='hello')

    def _check_einsum(self, *args, np_args=None):
        if np_args is None:
            np_args = [arg.cpu().numpy() if isinstance(arg, torch.Tensor) else arg for arg in args]
        ref = np.einsum(*np_args)
        res = torch.einsum(*args)
        self.assertEqual(ref, res)

        # Check that the other variations for opt_einsum work too
        if TEST_OPT_EINSUM:
            with opt_einsum.flags(enabled=False):
                res = torch.einsum(*args)
                self.assertEqual(ref, res)

            with opt_einsum.flags(enabled=True, strategy='greedy'):
                res = torch.einsum(*args)
                self.assertEqual(ref, res)

            with opt_einsum.flags(enabled=True, strategy='optimal'):
                res = torch.einsum(*args)
                self.assertEqual(ref, res)

    @dtypes(torch.double, torch.cdouble)
    def test_einsum(self, device, dtype):
        # Test cases from https://gist.github.com/rockt/15ee013889d65342088e9260a377dc8f
        x = make_tensor((5,), dtype=dtype, device=device)
        y = make_tensor((7,), dtype=dtype, device=device)
        A = make_tensor((3, 5), dtype=dtype, device=device)
        B = make_tensor((2, 5), dtype=dtype, device=device)
        C = make_tensor((2, 3, 5), dtype=dtype, device=device)
        D = make_tensor((2, 5, 7), dtype=dtype, device=device)
        E = make_tensor((7, 9), dtype=dtype, device=device)
        F = make_tensor((2, 3, 3, 5), dtype=dtype, device=device)
        G = make_tensor((5, 4, 6), dtype=dtype, device=device)
        H = make_tensor((4, 4), dtype=dtype, device=device)
        I = make_tensor((2, 3, 2), dtype=dtype, device=device)

        # Vector operations
        self._check_einsum('i->', x)                     # sum
        self._check_einsum('i,i->', x, x)                # dot
        self._check_einsum('i,i->i', x, x)               # vector element-wisem mul
        self._check_einsum('i,j->ij', x, y)              # outer

        # Matrix operations
        self._check_einsum("ij->ji", A)                  # transpose
        self._check_einsum("ij->j", A)                   # row sum
        self._check_einsum("ij->i", A)                   # col sum
        self._check_einsum("ij,ij->ij", A, A)            # matrix element-wise mul
        self._check_einsum("ij,j->i", A, x)              # matrix vector multiplication
        self._check_einsum("ij,kj->ik", A, B)            # matmul
        self._check_einsum("ij,ab->ijab", A, E)          # matrix outer product

        # Tensor operations
        self._check_einsum("Aij,Ajk->Aik", C, D)         # batch matmul
        self._check_einsum("ijk,jk->i", C, A)            # tensor matrix contraction
        self._check_einsum("aij,jk->aik", D, E)          # tensor matrix contraction
        self._check_einsum("abCd,dFg->abCFg", F, G)      # tensor tensor contraction
        self._check_einsum("ijk,jk->ik", C, A)           # tensor matrix contraction with double indices
        self._check_einsum("ijk,jk->ij", C, A)           # tensor matrix contraction with double indices
        self._check_einsum("ijk,ik->j", C, B)            # non contiguous
        self._check_einsum("ijk,ik->jk", C, B)           # non contiguous with double indices

        # Test diagonals
        self._check_einsum("ii", H)                      # trace
        self._check_einsum("ii->i", H)                   # diagonal
        self._check_einsum('iji->j', I)                  # non-contiguous trace
        self._check_einsum('ngrg...->nrg...', make_tensor((2, 1, 3, 1, 4), dtype=dtype, device=device))

        # Test ellipsis
        self._check_einsum("i...->...", H)
        self._check_einsum("ki,...k->i...", A.t(), B)
        self._check_einsum("k...,jk->...", A.t(), B)
        self._check_einsum('...ik, ...j -> ...ij', C, x)
        self._check_einsum('Bik,k...j->i...j', C, make_tensor((5, 3), dtype=dtype, device=device))
        self._check_einsum('i...j, ij... -> ...ij', C, make_tensor((2, 5, 2, 3), dtype=dtype, device=device))

        # torch.bilinear with noncontiguous tensors
        l = make_tensor((5, 10), dtype=dtype, device=device, noncontiguous=True)
        r = make_tensor((5, 20), dtype=dtype, device=device, noncontiguous=True)
        w = make_tensor((15, 10, 20), dtype=dtype, device=device)
        self._check_einsum("bn,anm,bm->ba", l, w, r)

        # with strided tensors
        self._check_einsum("bn,Anm,bm->bA", l[:, ::2], w[:, ::2, ::2], r[:, ::2])

        # test multiple inputs
        self._check_einsum("...,be,b...,beg,gi,bc...->bi...", A, B, C, D, E, F)

    @dtypes(torch.double, torch.cdouble)
    def test_einsum_sublist_format(self, device, dtype):
        x = make_tensor((5,), dtype=dtype, device=device)
        y = make_tensor((7,), dtype=dtype, device=device)
        A = make_tensor((3, 5), dtype=dtype, device=device)
        B = make_tensor((2, 5), dtype=dtype, device=device)
        C = make_tensor((2, 1, 3, 1, 4), dtype=dtype, device=device)

        self._check_einsum(x, [0])
        self._check_einsum(x, [0], [])
        self._check_einsum(x, [0], y, [1], [0, 1])
        self._check_einsum(A, [0, 1], [1, 0])
        self._check_einsum(A, [0, 1], x, [1], [0])
        self._check_einsum(A, [0, 1], B, [2, 1])
        self._check_einsum(A, [0, 1], B, [2, 1], [0, 2])
        self._check_einsum(C, [0, 1, 2, 1, Ellipsis], [0, 2, 1, Ellipsis])
        self._check_einsum(A.t(), [0, 1], B, [Ellipsis, 0])
        self._check_einsum(A.t(), [0, 1], B, [Ellipsis, 0], [1, Ellipsis])
        self._check_einsum(A.t(), [0, Ellipsis], B, [1, 0], [Ellipsis])

        # torch.bilinear with noncontiguous tensors
        l = make_tensor((5, 10), dtype=dtype, device=device, noncontiguous=True)
        r = make_tensor((5, 20), dtype=dtype, device=device, noncontiguous=True)
        w = make_tensor((15, 10, 20), dtype=dtype, device=device)
        self._check_einsum(l, [40, 41], w, [2, 41, 50], r, [40, 50], [40, 2])

    @dtypes(torch.double, torch.cdouble)
    def test_einsum_random(self, device, dtype):
        def convert_label(label):
            if label == ...:
                return '...'
            elif label < 26:
                return chr(ord('A') + label)
            else:
                return chr(ord('a') + label - 26)

        def convert_sublist(sublist):
            return ''.join(convert_label(label) for label in sublist)

        def test(n=10,                       # how many tests to generate
                 n_labels=5,                 # how many labels available
                 min_ops=1, max_ops=4,       # min and max number of operands per test
                 min_dims=1, max_dims=3,     # min and max number of dimensions per operand
                 min_size=1, max_size=8,     # min and max size of each dimension
                 max_out_dim=3,              # max number of dimensions for the output
                 enable_diagonals=True,      # controls if labels can be repeated for diagonals
                 ellipsis_prob=0.5,          # probability of including ellipsis in operand
                 broadcasting_prob=0.1):     # probability of turning some dim sizes 1 for broadcasting

            all_labels = torch.arange(52)

            if not (0 <= n):
                raise AssertionError(f"n should be >= 0, got {n}")
            if not (0 <= n_labels < len(all_labels)):
                raise AssertionError(f"n_labels should be in [0, {len(all_labels)}), got {n_labels}")
            if not (0 < min_ops <= max_ops):
                raise AssertionError(f"invalid min_ops={min_ops}, max_ops={max_ops}")
            if not (0 <= min_dims <= max_dims):
                raise AssertionError(f"invalid min_dims={min_dims}, max_dims={max_dims}")
            if not (0 <= min_size <= max_size):
                raise AssertionError(f"invalid min_size={min_size}, max_size={max_size}")
            if not (0 <= max_out_dim):
                raise AssertionError(f"max_out_dim should be >= 0, got {max_out_dim}")
            if not (enable_diagonals or max_dims <= n_labels):
                raise AssertionError(f"enable_diagonals is False but max_dims={max_dims} > n_labels={n_labels}")

            for _ in range(n):

                # Select a subset of labels for this test and give them random sizes
                possible_labels = all_labels[torch.randperm(len(all_labels))[:n_labels]]
                labels_size = torch.randint_like(all_labels, min_size, max_size + 1)
                ellipsis_shape = torch.randint(min_size, max_size + 1, (max_dims - min_dims,))

                operands = []
                sublists = []

                ell_size = 0
                valid_labels = set()

                # create random input operands
                for _ in range(random.randint(min_ops, max_ops)):
                    n_dim = random.randint(min_dims, max_dims)
                    labels_idx = torch.ones(len(possible_labels)).multinomial(n_dim, enable_diagonals)
                    labels = possible_labels[labels_idx]
                    valid_labels.update(labels.tolist())
                    shape = labels_size[labels]

                    # turn some dimensions to size 1 for testing broadcasting
                    mask = Binomial(probs=broadcasting_prob).sample((n_dim,))
                    broadcast_labels = torch.unique(labels[mask == 1])
                    shape[(labels[..., None] == broadcast_labels).any(-1)] = 1

                    labels = labels.tolist()
                    shape = shape.tolist()

                    # include ellipsis if not all dimensions were assigned a label already
                    if n_dim < max_dims and torch.rand(1) < ellipsis_prob:
                        ell_num_dim = random.randint(1, max_dims - n_dim)
                        ell_size = max(ell_size, ell_num_dim)
                        ell_shape = ellipsis_shape[-ell_num_dim:]
                        # again, turn some dimensions to size 1 for broadcasting
                        mask = Binomial(probs=broadcasting_prob).sample((ell_num_dim,))
                        ell_shape[mask == 1] = 1
                        ell_index = random.randint(0, n_dim)
                        shape[ell_index:ell_index] = ell_shape
                        labels.insert(ell_index, ...)

                    operands.append(make_tensor(shape, dtype=dtype, device=device))
                    sublists.append(labels)

                # NumPy has a bug with the sublist format so for now we compare PyTorch sublist
                # implementation against the equation format implementation of NumPy
                # see https://github.com/numpy/numpy/issues/10926
                np_operands = [op.cpu().numpy() for op in operands]

                # test equation format
                equation = ','.join(convert_sublist(l) for l in sublists)
                self._check_einsum(equation, *operands, np_args=(equation, *np_operands))

                # test sublist format
                args = list(itertools.chain.from_iterable(zip(operands, sublists)))
                self._check_einsum(*args, np_args=(equation, *np_operands))

                # generate an explicit output
                out_sublist = []
                num_out_labels = max(0, random.randint(0, min(max_out_dim, len(valid_labels))) - ell_size)
                if num_out_labels > 0:
                    out_labels_idx = torch.ones(len(valid_labels)).multinomial(num_out_labels)
                    out_sublist = torch.tensor(list(valid_labels))[out_labels_idx].tolist()
                out_sublist.insert(random.randint(0, num_out_labels), ...)

                # test equation format with explicit output
                equation += '->' + convert_sublist(out_sublist)
                self._check_einsum(equation, *operands, np_args=(equation, *np_operands))

                # test sublist format with explicit output
                args.append(out_sublist)
                self._check_einsum(*args, np_args=(equation, *np_operands))

        test(500)

    @dtypes(torch.float)
    def test_einsum_output_layout(self, device, dtype):
        batch, in_dim, out_dim = 2, 3, 5
        x = make_tensor((batch, in_dim), dtype=dtype, device=device)
        w = make_tensor((out_dim, in_dim), dtype=dtype, device=device)
        result = torch.einsum("fd,bd->bf", w, x)
        expected = x.matmul(w.t())
        self.assertEqual(result, expected)
        self.assertTrue(result.is_contiguous())
        self.assertEqual(result.stride(), expected.stride())


    def test_einsum_corner_cases(self, device):
        def check(equation, *operands, expected_output):
            tensors = [torch.tensor(operand, device=device, dtype=torch.float32) if not isinstance(operand, tuple)
                       else make_tensor(operand, dtype=torch.float32, device=device) for operand in operands]
            output = torch.einsum(equation, tensors)
            self.assertEqual(output, torch.tensor(expected_output, dtype=torch.float32, device=device))

        # Test equation variations
        check(' ', 1, expected_output=1)
        check(' -> ', 1, expected_output=1)
        check(' , ', 2, 2, expected_output=4)
        check(' , , ', 2, 2, 2, expected_output=8)
        check(' , -> ', 2, 2, expected_output=4)
        check(' i ', [1], expected_output=[1])
        check(' i -> ', [1], expected_output=1)
        check(' i -> i ', [1], expected_output=[1])
        check(' i , i ', [2], [2], expected_output=4)
        check(' i , i -> i ', [2], [2], expected_output=[4])

        # Test tensors with 0 size dimensions
        check('i', [], expected_output=[])
        check(' i j -> j', [[], []], expected_output=[])
        check('ij->i', [[], []], expected_output=[0., 0.])
        check(' i j k  ,  k  -> i j ', (3, 0, 6), (6,), expected_output=[[], [], []])

        # Test broadcasting
        check('i,j', [2], [1, 2], expected_output=[[2, 4]])
        check('i,ij->ij', [1, 2], [[1, 2, 3], [2, 3, 4]], expected_output=[[1, 2, 3], [4, 6, 8]])

        # Test ellipsis broadcasting
        check('...', 1, expected_output=1)
        check('...->', 1, expected_output=1)
        check('...->...', 1, expected_output=1)
        check('...', [1], expected_output=[1])
        check('...->', [1], expected_output=1)
        check('z...->z', [1], expected_output=[1])
        check('Z...->...Z', [1], expected_output=[1])
        check('...a->', [[2], [4]], expected_output=6)
        check('a...b->ab', [[[1], [2]], [[3], [4]]], expected_output=[[3], [7]])

    def test_einsum_error_cases(self, device):
        def check(*args, regex, exception=RuntimeError):
            with self.assertRaisesRegex(exception, r'einsum\(\):.*' + regex):
                torch.einsum(*args)

        x = make_tensor((2,), dtype=torch.float32, device=device)
        y = make_tensor((2, 3), dtype=torch.float32, device=device)

        check('', [], regex=r'at least one operand', exception=ValueError)
        check('. ..', [x], regex=r'found \'.\' for operand 0 that is not part of any ellipsis')
        check('... ...', [x], regex=r'found \'.\' for operand 0 for which an ellipsis was already found')
        check('1', [x], regex=r'invalid subscript given at index 0')
        check(',', [x], regex=r'fewer operands were provided than specified in the equation')
        check('', [x, x], regex=r'more operands were provided than specified in the equation')
        check('', [x], regex=r'the number of subscripts in the equation \(0\) does not match the number '
              r'of dimensions \(1\) for operand 0 and no ellipsis was given')
        check('ai', [x], regex=r'the number of subscripts in the equation \(2\) does not match the number '
              r'of dimensions \(1\) for operand 0 and no ellipsis was given')
        check('ai...', [x], regex=r'the number of subscripts in the equation \(2\) is more than the number '
              r'of dimensions \(1\) for operand 0')
        check('a->... .', [x], regex=r'found \'.\' for output but an ellipsis \(...\) was already found')
        check('a->..', [x], regex=r'found \'.\' for output that is not part of any ellipsis \(...\)')
        check('a->1', [x], regex=r'invalid subscript given at index 3')
        check('a->aa', [x], regex=r'output subscript a appears more than once in the output')
        check('a->i', [x], regex=r'output subscript i does not appear in the equation for any input operand')
        check('aa', [y], regex=r'subscript a is repeated for operand 0 but the sizes don\'t match, 3 != 2')
        check('...,...', [x, y], regex=r'does not broadcast')
        check('a,a', [x, make_tensor((3,), dtype=torch.float32, device=device)], regex=r'does not broadcast')
        check('a, ba', [x, y], regex=r'subscript a has size 3 for operand 1 which does not broadcast with previously'
              r' seen size 2')

        check(x, [-1], regex=r'not within the valid range \[0, 52\)', exception=ValueError)
        check(x, [52], regex=r'not within the valid range \[0, 52\)', exception=ValueError)

    # Tolerances dictated by widest acceptable range on CPU before failure
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3 if TEST_WITH_ROCM else 1e-1,
                        torch.float64: 1e-8,
                        torch.complex64: 1e-1,
                        torch.complex128: 1e-8})
    def test_linalg_solve_triangular(self, device, dtype):
        # This exercises the API + BLAS CPU + batched cuBLAS
        ks = (3, 1, 0)
        ns = (5, 0)
        bs = (1, 2, 0)

        gen_inputs = self._gen_shape_inputs_linalg_triangular_solve
        for b, n, k in product(bs, ns, ks):
            for A, B, left, upper, uni in gen_inputs((b, n, k), dtype, device, well_conditioned=True):
                self._test_linalg_solve_triangular(A, B, upper, left, uni)

    @onlyAccelerator
    @dtypes(torch.float32)
    def test_linalg_inv_large_batch(self, device, dtype):
        # The batched hipBLAS and rocSOLVER kernels launch nothing above 65536
        # matrices (https://github.com/pytorch/pytorch/issues/196745), so the
        # batch must exceed that to exercise the 65535-element chunking. Distinct
        # unitriangular matrices keep the results exact and expose a skipped chunk.
        batch = 2 * 65535 + 1
        a = torch.eye(3, device=device, dtype=dtype).repeat(batch, 1, 1)
        a[:, 0, 1] = torch.linspace(-1, 1, batch, device=device, dtype=dtype)
        b = torch.ones(batch, 3, 1, device=device, dtype=dtype)
        self.assertEqual(torch.linalg.inv(a), torch.linalg.inv(a.cpu()))
        self.assertEqual(torch.linalg.solve(a, b), torch.linalg.solve(a.cpu(), b.cpu()))

    @onlyCUDA
    @dtypes(torch.float32, torch.float64)
    @precisionOverride({torch.float32: 1e-4})
    def test_linalg_svd_large_batch(self, device, dtype):
        # rocSOLVER refuses batched launches above 65535 matrices
        # (https://github.com/pytorch/pytorch/issues/200879), so the batch must
        # exceed that to exercise the 65535-element chunking.
        batch = 2 * 65535 + 1
        a = torch.randn(batch, 3, 3, device=device, dtype=dtype)
        # Rank-deficient matrices also take the ill-conditioned SVD path on ROCm
        a_singular = a.clone()
        a_singular[..., 2] = a_singular[..., 1]
        for x in (a, a_singular):
            self.assertEqual(torch.linalg.svdvals(x), torch.linalg.svdvals(x.cpu()))
            U, S, Vh = torch.linalg.svd(x)
            self.assertEqual(U @ torch.diag_embed(S) @ Vh, x)

    @onlyCUDA
    @skipCUDAIfNotRocm  # cuSOLVER batched eigh limits differ, see #166004; drop once #203815 lands
    @dtypes(torch.float32, torch.float64)
    @precisionOverride({torch.float32: 1e-4})
    def test_linalg_eigh_large_batch(self, device, dtype):
        # See test_linalg_svd_large_batch
        batch = 2 * 65535 + 1
        a = torch.randn(batch, 3, 3, device=device, dtype=dtype)
        a = a @ a.mT
        self.assertEqual(torch.linalg.eigvalsh(a), torch.linalg.eigvalsh(a.cpu()))
        L, Q = torch.linalg.eigh(a)
        self.assertEqual(Q @ torch.diag_embed(L) @ Q.mT, a)

    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-2, torch.complex64: 1e-2,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_linalg_solve_triangular_broadcasting(self, device, dtype):
        make_arg = partial(make_tensor, dtype=dtype, device=device)

        sizes = (((2, 1, 3, 4, 4), (2, 1, 3, 4, 6)),
                 ((2, 1, 3, 4, 4), (4, 6)),
                 ((4, 4), (2, 1, 3, 4, 2)),
                 ((1, 3, 1, 4, 4), (2, 1, 3, 4, 5)))
        for size_A, size_B in sizes:
            for left, upper, uni in itertools.product([True, False], repeat=3):
                A = make_arg(size_A)
                if upper:
                    A.triu_()
                else:
                    A.tril_()
                diag = A.diagonal(0, -2, -1)
                if uni:
                    diag.fill_(1.)
                else:
                    diag[diag.abs() < 1e-6] = 1.
                B = make_arg(size_B)
                if not left:
                    B.transpose_(-2, -1)

                X = torch.linalg.solve_triangular(A, B, upper=upper, left=left, unitriangular=uni)
                if left:
                    B_other = A @ X
                else:
                    B_other = X @ A

                self.assertEqual(*torch.broadcast_tensors(B, B_other))

    def triangular_solve_test_helper(self, A_dims, b_dims, upper, unitriangular,
                                     device, dtype):
        triangle_function = torch.triu if upper else torch.tril
        b = torch.randn(*b_dims, dtype=dtype, device=device)
        A = torch.randn(*A_dims, dtype=dtype, device=device)
        # create positive definite matrix
        A = torch.matmul(A, A.mT)
        A_triangular = triangle_function(A)
        if unitriangular:
            A_triangular.diagonal(dim1=-2, dim2=-1).fill_(1.)
        return b, A_triangular

    @skipCPUIfNoLapack
    @skipIfTorchDynamo("flaky, needs investigation")
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_triangular_solve(self, device, dtype):
        ks = [0, 1, 3]
        ns = [0, 5]
        for k, n, (upper, unitriangular, transpose) in itertools.product(ks, ns,
                                                                         itertools.product([True, False], repeat=3)):
            b, A = self.triangular_solve_test_helper((n, n), (n, k), upper,
                                                     unitriangular, device, dtype)
            x = torch.triangular_solve(b, A, upper=upper, unitriangular=unitriangular, transpose=transpose)[0]
            if transpose:
                self.assertEqual(b, np.matmul(A.t().cpu(), x.cpu()))
            else:
                self.assertEqual(b, np.matmul(A.cpu(), x.cpu()))

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_triangular_solve_batched(self, device, dtype):
        def triangular_solve_batch_helper(A_dims, b_dims, upper, unitriangular, transpose):
            b, A = self.triangular_solve_test_helper(A_dims, b_dims, upper,
                                                     unitriangular, device, dtype)
            x_exp_list = []
            for i in range(b_dims[0]):
                x_exp_list.append(torch.triangular_solve(b[i], A[i], upper=upper,
                                                         unitriangular=unitriangular,
                                                         transpose=transpose)[0])
            x_exp = torch.stack(x_exp_list)  # Stacked output
            x_act = torch.triangular_solve(b, A, upper=upper,
                                           unitriangular=unitriangular,
                                           transpose=transpose)[0]  # Actual output
            self.assertEqual(x_act, x_exp)  # Equality check
            if transpose:
                A = A.mT

            Ax = np.matmul(A.cpu(), x_act.cpu())
            self.assertEqual(b, Ax)

        def triangular_solve_zero_batch_helper(A_dims, b_dims, upper, unitriangular, transpose):
            b, A = self.triangular_solve_test_helper(A_dims, b_dims, upper,
                                                     unitriangular, device, dtype)
            x = torch.triangular_solve(b, A, upper=upper,
                                       unitriangular=unitriangular,
                                       transpose=transpose)[0]
            self.assertTrue(x.shape == b.shape)

        for upper, unitriangular, transpose in itertools.product([True, False], repeat=3):
            batchsize = 3
            triangular_solve_batch_helper((batchsize, 5, 5), (batchsize, 5, 10),
                                          upper, unitriangular, transpose)

            # test empty input
            triangular_solve_batch_helper((batchsize, 0, 0), (batchsize, 0, 10),
                                          upper, unitriangular, transpose)
            triangular_solve_batch_helper((batchsize, 0, 0), (batchsize, 0, 0),
                                          upper, unitriangular, transpose)

            # test zero batch case
            batchsize = 0
            triangular_solve_zero_batch_helper((batchsize, 5, 5), (batchsize, 5, 10),
                                               upper, unitriangular, transpose)

    @slowTest
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_triangular_solve_batched_many_batches(self, device, dtype):
        for upper, transpose, unitriangular in itertools.product([True, False], repeat=3):
            # test batched A case
            b, A = self.triangular_solve_test_helper((256, 256, 5, 5), (5, 1),
                                                     upper, unitriangular, device, dtype)
            x, _ = torch.triangular_solve(b, A,
                                          upper=upper, transpose=transpose, unitriangular=unitriangular)
            if transpose:
                A = A.mT

            Ax = torch.matmul(A, x)

            rtol = 1e-2 if dtype in [torch.float32, torch.complex64] else self.precision
            self.assertEqual(Ax, b.expand_as(Ax), atol=self.precision, rtol=rtol)

            # test batched b case
            b, A = self.triangular_solve_test_helper((3, 3), (512, 512, 3, 1),
                                                     upper, unitriangular, device, dtype)
            x, _ = torch.triangular_solve(b, A, upper=upper, transpose=transpose,
                                          unitriangular=unitriangular)
            if transpose:
                A = A.mT

            self.assertEqual(torch.matmul(A, x), b)

    @skipCPUIfNoLapack
    @unittest.skipIf(not TEST_SCIPY, "SciPy not found")
    @skipIfTorchDynamo("flaky, needs investigation")
    @dtypes(*floating_and_complex_types())
    def test_triangular_solve_batched_broadcasting(self, device, dtype):
        from scipy.linalg import solve_triangular as tri_solve

        def scipy_tri_solve_batched(A, B, upper, trans, diag):
            batch_dims_A, batch_dims_B = A.shape[:-2], B.shape[:-2]
            single_dim_A, single_dim_B = A.shape[-2:], B.shape[-2:]
            expand_dims = tuple(torch._C._infer_size(torch.Size(batch_dims_A),
                                                     torch.Size(batch_dims_B)))
            expand_A = np.broadcast_to(A, expand_dims + single_dim_A)
            expand_B = np.broadcast_to(B, expand_dims + single_dim_B)
            flat_A = expand_A.reshape((-1,) + single_dim_A)
            flat_B = expand_B.reshape((-1,) + single_dim_B)
            flat_X = np.vstack([tri_solve(a, b, lower=(not upper), trans=int(trans), unit_diagonal=diag)
                                for a, b in zip(flat_A, flat_B)])
            return flat_X.reshape(expand_B.shape)

        def run_test(A_dims, b_dims, device, upper, transpose, unitriangular):
            b, A = self.triangular_solve_test_helper(A_dims, b_dims, upper,
                                                     unitriangular, device, dtype)
            x_exp = torch.as_tensor(scipy_tri_solve_batched(A.cpu().numpy(), b.cpu().numpy(),
                                                            upper, transpose, unitriangular))
            x = torch.triangular_solve(b, A, upper=upper, transpose=transpose, unitriangular=unitriangular)[0]

            self.assertEqual(x, x_exp.to(device))

        for upper, transpose, unitriangular in itertools.product([True, False], repeat=3):
            # test against scipy.linalg.solve_triangular
            run_test((2, 1, 3, 4, 4), (2, 1, 3, 4, 6), device, upper, transpose, unitriangular)  # no broadcasting
            run_test((2, 1, 3, 4, 4), (4, 6), device, upper, transpose, unitriangular)  # broadcasting b
            run_test((4, 4), (2, 1, 3, 4, 2), device, upper, transpose, unitriangular)  # broadcasting A
            run_test((1, 3, 1, 4, 4), (2, 1, 3, 4, 5), device, upper, transpose, unitriangular)  # broadcasting A & b

    @onlyAccelerator
    @dtypes(torch.float)
    @parametrize("bs", [1, 2])
    @parametrize("k", [524280, 524281, 524282])
    def test_triangular_solve_large(self, device, dtype, bs, k):
        # Repro for https://github.com/pytorch/pytorch/issues/79191
        # k > 524280 triggers the cuBLAS large-input workaround on CUDA < 12.1,
        # which returned silently wrong results for bs >= 2. See
        # https://github.com/pytorch/pytorch/pull/187717
        A = torch.randn(bs, 2, 2, device=device, dtype=dtype).tril_()
        B = torch.randn(bs, 2, k, device=device, dtype=dtype)
        X = torch.linalg.solve_triangular(A, B, upper=False)
        self.assertEqual(A @ X, B)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_triangular_solve_out_errors_and_warnings(self, device, dtype):
        # dtypes should be safely castable
        a = torch.eye(2, dtype=dtype, device=device)
        b = torch.randn(2, 1, dtype=dtype, device=device)
        out = torch.empty_like(b).to(torch.int)
        clone_a = torch.empty_like(a)
        with self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            torch.triangular_solve(b, a, out=(out, clone_a))

        out = torch.empty_like(b)
        clone_a = clone_a.to(torch.int)
        with self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            torch.triangular_solve(b, a, out=(out, clone_a))

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, dtype=dtype, device=wrong_device)
            clone_a = torch.empty_like(a)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.triangular_solve(b, a, out=(out, clone_a))
            out = torch.empty(0, dtype=dtype, device=device)
            clone_a = torch.empty_like(a).to(wrong_device)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.triangular_solve(b, a, out=(out, clone_a))

        # Trigger the WARN_ONCE deprecation error
        torch.triangular_solve(b, a)

        # if out tensor with wrong shape is passed a warning is given
        with warnings.catch_warnings(record=True) as w:
            out = torch.empty(1, dtype=dtype, device=device)
            clone_a = torch.empty(1, dtype=dtype, device=device)
            # Trigger warning
            torch.triangular_solve(b, a, out=(out, clone_a))
            # Check warning occurs
            self.assertEqual(len(w), 2)
            self.assertTrue("An output with one or more elements was resized" in str(w[0].message))
            self.assertTrue("An output with one or more elements was resized" in str(w[1].message))

    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_triangular_solve_forward_ad(self, device, dtype):
        # Regression test for https://github.com/pytorch/pytorch/issues/196707:
        # with unitriangular=True the JVP used the tangent of the diagonal
        def f(t):
            a = t.new_tensor([[[2, 0], [0, 3]], [[1, 1], [0, 4]]]) + t * t.new_tensor([[[1, 1 / 4], [0, -1]], [[2, -1 / 3], [0, 1]]])
            b = t.new_tensor([[[1, 2], [3, -1]], [[2, -2], [1, 4]]])
            w = t.new_tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
            x = torch.triangular_solve(b, a, upper=True, transpose=False, unitriangular=True)[0]
            return (x * w).sum()

        t = torch.tensor(-10.0, dtype=dtype, device=device)
        _, actual = torch.func.jvp(f, (t,), (torch.ones_like(t),))
        self.assertEqual(actual, torch.func.grad(f)(t))

    @dtypes(torch.float)
    @parametrize(
        "shape, stride",
        [
            ((4, 1, 8), (8, 32, 1)),
            ((1, 4, 8), (8, 8, 1)),
        ],
    )
    def test_matmul_folds_viewable_size_one_dim(self, device, dtype, shape, stride):
        x = torch.empty_strided(shape, stride, device=device, dtype=dtype).normal_()
        y = torch.randn((8, 5), device=device, dtype=dtype)

        self.assertEqual(x.shape, shape)
        self.assertEqual(x.stride(), stride)
        self.assertEqual(x.reshape(-1, x.shape[-1]).stride(), (8, 1))

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            result = torch.matmul(x, y)

        expected = x.reshape(-1, x.shape[-1]).mm(y).reshape(
            *x.shape[:-1], y.shape[-1]
        )
        self.assertEqual(result, expected)

        op_names = {event.key for event in prof.key_averages()}
        self.assertIn("aten::mm", op_names)
        self.assertNotIn("aten::bmm", op_names)

    @dtypesIfCUDA(torch.float, torch.complex64)  # Integer matmul just supported on CPU
    @dtypes(torch.int64, torch.float, torch.complex64)
    @expectedFailure("xpu", dtype=torch.int64)  # https://github.com/intel/torch-xpu-ops/issues/5331
    @setBlasBackendsToDefaultFinally
    def test_matmul_small_brute_force_1d_Nd(self, device, dtype):
        for backend in ["cublas", "cublaslt"]:
            if torch.device(device).type == 'cuda':
                torch.backends.cuda.preferred_blas_library(backend)

            make_arg = partial(make_tensor, device=device, dtype=dtype)

            for (size_x, size_y), nctg_x, nctg_y in product(self.gen_sizes_matmul(1), (True, False), (True, False)):
                x = make_arg(size_x, noncontiguous=nctg_x)
                y = make_arg(size_y, noncontiguous=nctg_y)
                self.check_single_matmul(x, y)

    @dtypesIfCUDA(torch.float, torch.complex64)  # Integer matmul just supported on CPU
    @dtypes(torch.int64, torch.float, torch.complex64)
    @expectedFailure("xpu", dtype=torch.int64)  # https://github.com/intel/torch-xpu-ops/issues/5331
    @setBlasBackendsToDefaultFinally
    def test_matmul_small_brute_force_2d_Nd(self, device, dtype):
        for backend in ["cublas", "cublaslt"]:
            if torch.device(device).type == 'cuda':
                torch.backends.cuda.preferred_blas_library(backend)

            make_arg = partial(make_tensor, device=device, dtype=dtype)

            for (size_x, size_y), nctg_x, nctg_y in product(self.gen_sizes_matmul(2), (True, False), (True, False)):
                x = make_arg(size_x, noncontiguous=nctg_x)
                y = make_arg(size_y, noncontiguous=nctg_y)
                self.check_single_matmul(x, y)

    @dtypesIfCUDA(torch.float, torch.complex64)  # Integer matmul just supported on CPU
    @dtypes(torch.int64, torch.float, torch.complex64)
    @expectedFailure("xpu", dtype=torch.int64)  # https://github.com/intel/torch-xpu-ops/issues/5331
    @setBlasBackendsToDefaultFinally
    def test_matmul_small_brute_force_3d_Nd(self, device, dtype):
        for backend in ["cublas", "cublaslt"]:
            if torch.device(device).type == 'cuda':
                torch.backends.cuda.preferred_blas_library(backend)

            make_arg = partial(make_tensor, device=device, dtype=dtype)

            for (size_x, size_y), nctg_x, nctg_y in product(self.gen_sizes_matmul(3), (True, False), (True, False)):
                x = make_arg(size_x, noncontiguous=nctg_x)
                y = make_arg(size_y, noncontiguous=nctg_y)
                self.check_single_matmul(x, y)


    @dtypes(torch.float, torch.complex64)
    def test_matmul_out_kernel_errors_with_autograd(self, device, dtype):
        a = torch.empty((256, 512), device=device, dtype=dtype, requires_grad=True).unsqueeze(0)
        b = torch.empty((4, 128, 512), device=device, dtype=dtype, requires_grad=True).transpose(-1, -2)
        c = torch.empty((256, 4, 128), device=device, dtype=dtype).movedim(1, 0)

        torch.matmul(a.detach(), b.detach(), out=c)

        with self.assertRaisesRegex(RuntimeError, "functions with out=... arguments don't support automatic differentiation"):
            torch.matmul(a, b, out=c)

        with torch.no_grad():
            torch.matmul(a, b, out=c)

    @dtypes(torch.float, torch.complex64)
    def test_matmul_vector_matrix_out(self, device, dtype):
        a = make_tensor((4,), device=device, dtype=dtype)
        b = make_tensor((4, 3), device=device, dtype=dtype)
        expected = a @ b

        out = torch.empty(3, device=device, dtype=dtype)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            torch.matmul(a, b, out=out)
        self.assertEqual(len(w), 0)
        self.assertEqual(out, expected)

        # A stepped out keeps its strides, and the elements between its entries are not touched.
        base = torch.zeros(6, device=device, dtype=dtype)
        out = base[::2]
        torch.matmul(a, b, out=out)
        self.assertEqual(out.stride(), (2,))
        self.assertEqual(base[::2], expected)
        self.assertEqual(base[1::2], torch.zeros(3, device=device, dtype=dtype))

    @dtypes(torch.float, torch.complex64)
    def test_tensordot_out_kernel_errors_with_autograd(self, device, dtype):
        a = torch.empty((4, 2), device=device, dtype=dtype, requires_grad=True)
        b = torch.empty((2, 4), device=device, dtype=dtype, requires_grad=True)
        c = torch.empty((2, 2), device=device, dtype=dtype, requires_grad=True)
        d = torch.empty((4, 4), device=device, dtype=dtype, requires_grad=False)
        err_msg = "the 'out' tensor was specified and requires gradients"

        with torch.set_grad_enabled(True), self.assertRaisesRegex(RuntimeError, err_msg):
            torch.tensordot(a, b, dims=([1], [0]), out=c)

        with torch.set_grad_enabled(True):
            torch.tensordot(a, b, dims=([1], [0]), out=d)

        with torch.set_grad_enabled(False), warnings.catch_warnings(record=True) as w:
            # Avoid in-place resize error on tensor requiring grad.
            c.requires_grad = False
            torch.tensordot(a, b, dims=([1], [0]), out=c)
            self.assertEqual(len(w), 1)

    # Uses ~1.55GB peak memory; 4GB gives ample headroom and @serialTest
    # prevents memory contention with parallel CI workers.
    @largeTensorTest('4GB')
    @serialTest()
    def test_large_bmm_mm_backward(self, device):
        A = torch.randn([1024, 2, 1024], device=device).mT.contiguous().mT
        B = torch.randn([1024, 65536], device=device, requires_grad=True)
        G = torch.randn([1024, 2, 65536], device=device)

        # Should not create an intermediary tensor of size [1024, 1024, 65536] (256GB of memory) and OOM
        (A @ B).backward(G)

    # Uses ~1.55GB peak memory; 4GB gives ample headroom and @serialTest
    # prevents memory contention with parallel CI workers.
    @largeTensorTest('4GB')
    @serialTest()
    def test_large_bmm_backward(self, device):
        A = torch.randn([1024, 2, 1024], device=device).mT.contiguous().mT
        B = torch.randn([1, 1024, 65536], device=device, requires_grad=True)
        G = torch.randn([1024, 2, 65536], device=device)

        # Should not create an intermediary tensor of size [1024, 1024, 65536] (256GB of memory) and OOM
        (A @ B).backward(G)

    def test_linear_algebra_scalar_raises(self, device) -> None:
        m = torch.randn(5, 5, device=device)
        v = torch.randn(5, device=device)
        s = torch.tensor(7, device=device)
        self.assertRaises(RuntimeError, lambda: torch.mv(m, s))
        self.assertRaises(RuntimeError, lambda: torch.addmv(v, m, s))

    @dtypes(torch.float32, torch.complex64)
    def test_cross(self, device, dtype):
        x = torch.rand(100, 3, 100, dtype=dtype, device=device)
        y = torch.rand(100, 3, 100, dtype=dtype, device=device)
        res1 = torch.cross(x, y)
        res2 = torch.tensor((), dtype=dtype, device=device)
        torch.cross(x, y, out=res2)
        self.assertEqual(res1, res2)

    @dtypes(torch.float32, torch.complex64)
    def test_linalg_cross(self, device, dtype):
        x = torch.rand(100, 3, 100, dtype=dtype, device=device)
        y = torch.rand(100, 3, 100, dtype=dtype, device=device)
        res1 = torch.linalg.cross(x, y, dim=1)
        res2 = torch.tensor((), dtype=dtype, device=device)
        torch.linalg.cross(x, y, dim=1, out=res2)
        self.assertEqual(res1, res2)

        # test for broadcastable inputs
        x = torch.rand(1, 3, 2, dtype=dtype, device=device)
        y = torch.rand(4, 3, 1, dtype=dtype, device=device)
        res1 = torch.linalg.cross(x, y, dim=1)
        res2 = torch.tensor((), dtype=dtype, device=device)
        torch.linalg.cross(x, y, dim=1, out=res2)
        self.assertEqual(res1, res2)

    @dtypes(torch.float32, torch.complex64)
    def test_cross_with_and_without_dim(self, device, dtype):
        x = torch.rand(100, 3, dtype=dtype, device=device)
        y = torch.rand(100, 3, dtype=dtype, device=device)
        res1 = torch.cross(x, y, dim=1)
        res2 = torch.cross(x, y, dim=-1)
        res3 = torch.cross(x, y)
        self.assertEqual(res1, res2)
        self.assertEqual(res1, res3)

    @dtypes(torch.float32, torch.complex64)
    def test_linalg_cross_with_and_without_dim(self, device, dtype):
        x = torch.rand(100, 3, dtype=dtype, device=device)
        y = torch.rand(100, 3, dtype=dtype, device=device)
        res1 = torch.linalg.cross(x, y, dim=1)
        res2 = torch.linalg.cross(x, y, dim=-1)
        res3 = torch.linalg.cross(x, y)
        self.assertEqual(res1, res2)
        self.assertEqual(res1, res3)

    def test_cross_error(self, device):
        x = torch.randn(4, 3, device=device)
        y = torch.randn(4, 3, device=device)
        with self.assertRaisesRegex(RuntimeError, "input tensor and the written-to tensor refer to a single memory location"):
            torch.cross(x, y, out=x)
        with self.assertRaisesRegex(RuntimeError, "input tensor and the written-to tensor refer to a single memory location"):
            torch.cross(y, x, out=x)
        with self.assertRaisesRegex(RuntimeError, "input tensor and the written-to tensor refer to a single memory location"):
            torch.linalg.cross(x, y, out=x)
        with self.assertRaisesRegex(RuntimeError, "input tensor and the written-to tensor refer to a single memory location"):
            torch.linalg.cross(y, x, out=x)

    def test_renorm(self, device):
        m1 = torch.randn(20, 20, device=device)  # big enough to exercise vectorized path
        res1 = torch.tensor((), device=device)

        def renorm(matrix, value, dim, max_norm):
            m1 = matrix.transpose(dim, 0).contiguous()
            # collapse non-dim dimensions.
            m2 = m1.clone().resize_(m1.size(0), int(math.floor(m1.nelement() / m1.size(0))))
            norms = m2.norm(value, 1, True)
            # clip
            new_norms = norms.clone()
            new_norms[torch.gt(norms, max_norm)] = max_norm
            new_norms.div_(norms.add_(1e-7))
            # renormalize
            m1.mul_(new_norms.expand_as(m1))
            return m1.transpose(dim, 0)

        # note that the axis fed to torch.renorm is different (2~=1)
        maxnorm = m1.norm(2, 1).mean()
        m2 = renorm(m1, 2, 1, maxnorm)
        m1.renorm_(2, 1, maxnorm)
        self.assertEqual(m1, m2, atol=1e-5, rtol=0)
        self.assertEqual(m1.norm(2, 0), m2.norm(2, 0), atol=1e-5, rtol=0)

        m1 = torch.randn(3, 4, 5, device=device)
        m2 = m1.transpose(1, 2).contiguous().clone().resize_(15, 4)
        maxnorm = m2.norm(2, 0).mean()
        m2 = renorm(m2, 2, 1, maxnorm)
        m1.renorm_(2, 1, maxnorm)
        m3 = m1.transpose(1, 2).contiguous().clone().resize_(15, 4)
        self.assertEqual(m3, m2)
        self.assertEqual(m3.norm(2, 0), m2.norm(2, 0))

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(*floating_and_complex_types())
    def test_ormqr(self, device, dtype):

        def run_test(batch, m, n, fortran_contiguous):
            A = make_tensor((*batch, m, n), dtype=dtype, device=device)
            reflectors, tau = torch.geqrf(A)
            if not fortran_contiguous:
                self.assertTrue(reflectors.mT.is_contiguous())
                reflectors = reflectors.contiguous()

            # Q is of size m x m
            Q, _ = torch.linalg.qr(A, mode='complete')
            C_right = make_tensor((*batch, m, n), dtype=dtype, device=device)
            C_left = make_tensor((*batch, n, m), dtype=dtype, device=device)

            expected = Q @ C_right
            actual = torch.ormqr(reflectors, tau, C_right, left=True, transpose=False)
            self.assertEqual(expected, actual)

            expected = C_left @ Q
            actual = torch.ormqr(reflectors, tau, C_left, left=False, transpose=False)
            self.assertEqual(expected, actual)

            expected = Q.mH @ C_right
            actual = torch.ormqr(reflectors, tau, C_right, left=True, transpose=True)
            self.assertEqual(expected, actual)

            expected = C_left @ Q.mH
            actual = torch.ormqr(reflectors, tau, C_left, left=False, transpose=True)
            self.assertEqual(expected, actual)

            # if tau is all zeros then the implicit matrix Q is the identity matrix
            # so the actual result should be C_right in this case
            zero_tau = torch.zeros_like(tau)
            actual = torch.ormqr(reflectors, zero_tau, C_right, left=True, transpose=False)
            self.assertEqual(C_right, actual)

        batches = [(), (0, ), (2, ), (2, 1)]
        ns = [5, 2, 0]
        for batch, (m, n), fortran_contiguous in product(batches, product(ns, ns), [True, False]):
            run_test(batch, m, n, fortran_contiguous)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_ormqr_errors_and_warnings(self, device, dtype):
        test_cases = [
            # input1 size, input2 size, input3 size, left, error regex
            ((10,), (2,), (2,), True, r"input must have at least 2 dimensions"),
            ((2, 2), (2,), (2,), True, r"other must have at least 2 dimensions"),
            ((6, 6), (5,), (5, 5), True, r"other.shape\[-2\] must be equal to input.shape\[-2\]"),
            ((1, 2, 2), (2, 2), (1, 2, 2), True, r"batch dimensions of tau to be equal to input.shape\[:-2\]"),
            ((1, 2, 2), (1, 2), (2, 2, 2), True, r"batch dimensions of other to be equal to input.shape\[:-2\]"),
            ((2, 4, 3), (2, 2), (2, 3, 10), True, r"torch.ormqr: other.shape\[-2\] must be equal to input.shape\[-2\]"),
            ((2, 4, 3), (2, 2), (2, 3, 10), False, r"torch.ormqr: other.shape\[-1\] must be equal to input.shape\[-2\]")
        ]
        for a_size, tau_size, c_size, left, error_regex in test_cases:
            a = make_tensor(a_size, dtype=dtype, device=device)
            tau = make_tensor(tau_size, dtype=dtype, device=device)
            c = make_tensor(c_size, dtype=dtype, device=device)
            with self.assertRaisesRegex(RuntimeError, error_regex):
                torch.ormqr(a, tau, c, left)

    def test_blas_empty(self, device):
        def fn(torchfn, *args, test_out=False, **kwargs):
            def call_torch_fn(*args, **kwargs):
                return torchfn(*tuple(torch.randn(shape, device=device) if isinstance(shape, tuple) else shape
                                      for shape in args), **kwargs)
            result = call_torch_fn(*args, **kwargs)
            if not test_out:
                return result
            else:
                out = torch.full_like(result, math.nan)
                out1 = call_torch_fn(*args, **kwargs, out=out)
                return out

        # mm, addmm
        self.assertEqual((0, 0), fn(torch.mm, (0, 0), (0, 0)).shape)
        self.assertEqual((0, 5), fn(torch.mm, (0, 0), (0, 5)).shape)
        self.assertEqual((5, 0), fn(torch.mm, (5, 0), (0, 0)).shape)
        self.assertEqual((3, 0), fn(torch.mm, (3, 2), (2, 0)).shape)
        self.assertEqual(torch.zeros((5, 6), device=device), fn(torch.mm, (5, 0), (0, 6)))
        self.assertEqual(torch.zeros((5, 6), device=device), fn(torch.mm, (5, 0), (0, 6), test_out=True))

        self.assertEqual((0, 0), fn(torch.addmm, (0, 0), (0, 0), (0, 0)).shape)
        self.assertEqual((0, 1), fn(torch.addmm, (1, ), (0, 17), (17, 1)).shape)
        t = torch.randn((5, 6), device=device)
        self.assertEqual(t, fn(torch.addmm, t, (5, 0), (0, 6)))
        self.assertEqual(t, fn(torch.addmm, t, (5, 0), (0, 6), test_out=True))

        # mv, addmv
        self.assertEqual((0,), fn(torch.mv, (0, 0), (0,)).shape)
        self.assertEqual((0,), fn(torch.mv, (0, 2), (2,)).shape)
        self.assertEqual(torch.zeros((3,), device=device), fn(torch.mv, (3, 0), (0,)))
        self.assertEqual(torch.zeros((3,), device=device), fn(torch.mv, (3, 0), (0,), test_out=True))

        self.assertEqual((0,), fn(torch.addmv, (0,), (0, 0), (0,)).shape)
        t = torch.randn((3,), device=device)
        self.assertEqual(t, fn(torch.addmv, t, (3, 0), (0,)))
        self.assertEqual(t, fn(torch.addmv, t, (3, 0), (0,), test_out=True))

        # bmm, baddbmm
        self.assertEqual((0, 0, 0), fn(torch.bmm, (0, 0, 0), (0, 0, 0)).shape)
        self.assertEqual((3, 0, 5), fn(torch.bmm, (3, 0, 0), (3, 0, 5)).shape)
        self.assertEqual((0, 5, 6), fn(torch.bmm, (0, 5, 0), (0, 0, 6)).shape)
        self.assertEqual(torch.zeros((3, 5, 6), device=device), fn(torch.bmm, (3, 5, 0), (3, 0, 6)))
        self.assertEqual(torch.zeros((3, 5, 6), device=device), fn(torch.bmm, (3, 5, 0), (3, 0, 6), test_out=True))

        self.assertEqual((0, 0, 0), fn(torch.baddbmm, (0, 0, 0), (0, 0, 0), (0, 0, 0)).shape)
        self.assertEqual((3, 0, 5), fn(torch.baddbmm, (3, 0, 5), (3, 0, 0), (3, 0, 5)).shape)
        self.assertEqual((0, 5, 6), fn(torch.baddbmm, (0, 5, 6), (0, 5, 0), (0, 0, 6)).shape)
        self.assertEqual((3, 5, 6), fn(torch.baddbmm, (3, 5, 6), (3, 5, 0), (3, 0, 6)).shape)
        c = torch.arange(30, dtype=torch.float32, device=device).reshape(3, 2, 5)
        self.assertEqual(-2 * c, fn(torch.baddbmm, c, (3, 2, 0), (3, 0, 5), beta=-2))  # Issue #33467
        self.assertEqual(-2 * c, fn(torch.baddbmm, c, (3, 2, 0), (3, 0, 5), beta=-2, test_out=True))  # Issue #33467

        # addbmm
        self.assertEqual((0, 0), fn(torch.addbmm, (0, 0), (0, 0, 0), (0, 0, 0)).shape)
        self.assertEqual((0, 5), fn(torch.addbmm, (0, 5), (3, 0, 0), (3, 0, 5)).shape)
        t = torch.randn((5, 6), device=device)
        self.assertEqual(t, fn(torch.addbmm, t, (0, 5, 0), (0, 0, 6)))
        self.assertEqual(t, fn(torch.addbmm, t, (0, 5, 0), (0, 0, 6), test_out=True))

        # matmul
        self.assertEqual(torch.tensor(0., device=device), fn(torch.matmul, (0,), (0,)))
        self.assertEqual(torch.tensor(0., device=device), fn(torch.matmul, (0,), (0,), test_out=True))
        self.assertEqual((0, 0), fn(torch.matmul, (0, 0), (0, 0)).shape)
        self.assertEqual((0, 0, 0), fn(torch.matmul, (0, 0, 0), (0, 0, 0)).shape)
        self.assertEqual((5, 0, 0), fn(torch.matmul, (5, 0, 0), (5, 0, 0)).shape)
        self.assertEqual(torch.zeros((5, 3, 4), device=device), fn(torch.matmul, (5, 3, 0), (5, 0, 4)))
        self.assertEqual(torch.zeros((5, 3, 4), device=device), fn(torch.matmul, (5, 3, 0), (5, 0, 4), test_out=True))

        # dot
        self.assertEqual(torch.tensor(0., device=device), fn(torch.dot, (0,), (0,)))
        self.assertEqual(torch.tensor(0., device=device), fn(torch.dot, (0,), (0,), test_out=True))

    @precisionOverride({torch.double: 1e-8, torch.float: 1e-4, torch.bfloat16: 0.6,
                        torch.half: 1e-1, torch.cfloat: 1e-4, torch.cdouble: 1e-8})
    @dtypesIfCUDA(*floating_and_complex_types_and(torch.half, torch.bfloat16))
    @dtypes(*all_types_and_complex_and(torch.bfloat16))
    @expectedFailure("xpu", dtype=torch.int16)  # https://github.com/intel/torch-xpu-ops/issues/5331
    @expectedFailure("xpu", dtype=torch.int32)
    @expectedFailure("xpu", dtype=torch.int64)
    def test_corner_cases_of_cublasltmatmul(self, device, dtype):
        # common case
        M = torch.randn(128, device=device).to(dtype)
        m1 = torch.randn(2048, 2400, device=device).to(dtype)
        m2 = torch.randn(128, 2400, device=device).to(dtype)
        torch.nn.functional.linear(m1, m2, M)
        # Ntrans_B has ld >> rows
        m1 = torch.rand([128, 2400]).to(dtype).to(device).t()
        m2 = torch.rand([2048, 25272]).to(dtype).to(device).t()[21940:24340]
        M = torch.rand([128]).to(dtype).to(device)
        torch.addmm(M, m2.t(), m1)
        # trans_A has ld >> rows
        m1 = torch.rand([128, 25272]).to(dtype).to(device)[:, 21940:24340].t()
        m2 = torch.randn(2048, 2400, device=device).to(dtype)
        M = torch.rand([128]).to(dtype).to(device)
        torch.addmm(M, m2, m1)
        # large tensor dim > 65535
        M = torch.randn(16, device=device).to(dtype)
        m1 = torch.randn(32, 131071 , device=device).to(dtype)
        m2 = torch.randn(16, 131071, device=device).to(dtype)
        torch.nn.functional.linear(m1, m2, M)

    @dtypesIfCUDA(*floating_and_complex_types_and(torch.half, torch.bfloat16))
    @dtypes(*all_types_and_complex_and(torch.bfloat16, torch.half))
    def test_blas_alpha_beta_empty(self, device, dtype):
        # ensure beta is respected
        value = 11
        input = torch.full((2,), value, dtype=dtype, device=device)
        mat = torch.ones((2, 0), dtype=dtype, device=device)
        vec = torch.ones((0,), dtype=dtype, device=device)
        out = torch.empty((2,), dtype=dtype, device=device)
        if dtype.is_complex:
            alpha = 6 + 7j
            beta = 3 + 4j
        else:
            alpha = 6
            beta = 3
        self.assertEqual(torch.full((2,), beta * value, dtype=dtype, device=device),
                         torch.addmv(input=input, mat=mat, vec=vec, alpha=alpha, beta=beta))
        self.assertEqual(torch.full((2,), beta * value, dtype=dtype, device=device),
                         torch.addmv(input=input, mat=mat, vec=vec, alpha=alpha, beta=beta, out=out))

        # torch.addmm
        input = torch.full((2, 3), value, dtype=dtype, device=device)
        mat2 = torch.ones((0, 3), dtype=dtype, device=device)
        out = torch.empty((2, 3), dtype=dtype, device=device)
        self.assertEqual(torch.full((2, 3), beta * value, dtype=dtype, device=device),
                         torch.addmm(input=input, mat1=mat, mat2=mat2, alpha=alpha, beta=beta))
        self.assertEqual(torch.full((2, 3), beta * value, dtype=dtype, device=device),
                         torch.addmm(input=input, mat1=mat, mat2=mat2, alpha=alpha, beta=beta, out=out))

    @dtypes(*floating_and_complex_types_and(torch.half, torch.bfloat16))
    def test_blas_nan_out(self, device, dtype):
        # These functions should work correctly with NaN filled outputs,
        # but need special handling, see [NOTE: cpu_zero]
        b = 3
        n = 5
        m = 7
        p = 11

        # torch.mv
        nm = torch.randn((m, n), device=device).t()
        _m = torch.randn((), device=device).expand(m)
        _m_out = torch.full((m,), float('nan'), device=device)
        self.assertEqual(torch.mv(nm, _m), torch.mv(nm, _m, out=_m_out))
        self.assertEqual(0, torch.isnan(torch.mv(nm, _m)).sum())

        # torch.mm
        mp = torch.randn((p, m), device=device).t()
        np_out = torch.full((n, p), float('nan'), device=device)
        self.assertEqual(torch.mm(nm, mp), torch.mm(nm, mp, out=np_out))

        # torch.bmm
        bnm = torch.randn((b, m, n), device=device).transpose(1, 2)
        bmp = torch.randn((b, p, m), device=device).transpose(1, 2)
        bnp_out = torch.full((b, n, p), float('nan'), device=device)
        self.assertEqual(torch.bmm(bnm, bmp), torch.bmm(bnm, bmp, out=bnp_out))

    def test_blas_mv_large_input(self, device):
        # This would previously fail if the allocated output had NaNs, see:
        # https://github.com/pytorch/pytorch/issues/31663 and [NOTE: cpu_zero]
        n = 3000
        m = 200

        nm = torch.randn((m, n), device=device).t()
        _m = torch.randn((), device=device).expand(m)
        _m_out = torch.full((m,), 0., device=device)

        self.assertEqual(torch.mv(nm, _m), torch.mv(nm, _m, out=_m_out))

    def test_renorm_ps(self, device):
        # full reduction
        x = torch.randn(5, 5, device=device)
        for p in [1, 2, 3, 4, inf]:
            res = x.renorm(p, 1, 1)
            expected = x / x.norm(p, 0, keepdim=True).clamp(min=1)
            self.assertEqual(res, expected, msg=lambda msg: f"{msg}\nrenorm failed for {p}-norm")

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @skipIfTorchDynamo("numpy.linalg.qr(mode='raw') is not supported by FakeTensor meta dispatcher")
    @dtypes(*floating_and_complex_types())
    def test_householder_product(self, device, dtype):
        def generate_reflectors_and_tau(A):
            """
            This function uses numpy.linalg.qr with mode "raw" to extract output of LAPACK's geqrf.
            There is torch.geqrf function but it doesn't work with complex-valued input.
            """
            if A.numel() > 0:
                A_cpu = A.cpu()
                flattened_batch_shape = [-1, *A_cpu.shape[-2:]]
                reflectors = torch.empty_like(A_cpu).view(*flattened_batch_shape)
                tau_shape = [*A_cpu.shape[:-2], A_cpu.shape[-1]]
                tau = torch.empty(tau_shape, dtype=dtype).view(-1, A_cpu.shape[-1])
                for A_i, reflectors_i, tau_i in zip(A_cpu.contiguous().view(*flattened_batch_shape), reflectors, tau):
                    reflectors_tmp, tau_i[:] = (
                        torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in np.linalg.qr(A_i, mode='raw')
                    )
                    reflectors_i[:] = reflectors_tmp.T
                reflectors = reflectors.view(*A_cpu.shape)
                tau = tau.view(tau_shape)
                return reflectors.to(A.device), tau.to(A.device)

            reflectors = torch.empty_like(A)
            tau = torch.empty(*A.shape[:-2], A.shape[-1], dtype=dtype, device=device)
            return reflectors, tau

        def run_test(shape):
            A = torch.randn(*shape, dtype=dtype, device=device)
            reflectors, tau = generate_reflectors_and_tau(A)
            expected, _ = torch.linalg.qr(A)
            actual = torch.linalg.householder_product(reflectors, tau)
            # torch.linalg.qr does not work correctly for zero batch dimension tensors
            # see https://github.com/pytorch/pytorch/issues/50576
            if (A.numel() > 0):
                self.assertEqual(expected, actual)
            else:
                self.assertTrue(actual.shape == shape)

            # if tau is empty and A is not the result should be a matrix with ones on the diagonal
            if (A.numel() > 0):
                tau_empty = torch.empty(*shape[:-2], 0, dtype=dtype, device=device)
                identity_mat = torch.zeros_like(reflectors)
                identity_mat.diagonal(dim1=-1, dim2=-2)[:] = 1
                actual = torch.linalg.householder_product(reflectors, tau_empty)
                self.assertEqual(actual, identity_mat)

            out = torch.empty_like(A)
            ans = torch.linalg.householder_product(reflectors, tau, out=out)
            self.assertEqual(ans, out)
            if (A.numel() > 0):
                self.assertEqual(expected, out)

        shapes = [(0, 0), (5, 0),  # Empty matrix
                  (5, 5), (5, 3),  # Single matrix
                  (0, 0, 0), (0, 5, 5), (0, 5, 3),  # Zero batch dimension tensors
                  (2, 5, 5), (2, 5, 3),  # 3-dim tensors
                  (2, 1, 5, 5), (2, 1, 5, 3)]  # 4-dim tensors
        for shape in shapes:
            run_test(shape)

    @skipCPUIfNoLapack
    @skipIfTorchDynamo("Device check tests interact poorly with Dynamo's tracing")
    def test_householder_product_errors_and_warnings(self, device):
        test_cases = [
            # input1 size, input2 size, error regex
            ((10,), (2,), r"input must have at least 2 dimensions"),
            ((10, 6), (20,), r"input.shape\[-1\] must be greater than or equal to tau.shape\[-1\]"),
            ((6, 10), (5,), r"input.shape\[-2\] must be greater than or equal to input.shape\[-1\]"),
        ]
        for a_size, tau_size, error_regex in test_cases:
            a = torch.rand(*a_size, device=device)
            tau = torch.rand(*tau_size, device=device)
            with self.assertRaisesRegex(RuntimeError, error_regex):
                torch.linalg.householder_product(a, tau)

        # if out tensor with wrong shape is passed a warning is given
        reflectors = torch.randn(3, 3, device=device)
        tau = torch.randn(3, device=device)
        out = torch.empty(2, 3, device=device)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.householder_product(reflectors, tau, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should be safely castable
        out = torch.empty_like(reflectors).to(torch.int)
        with self.assertRaisesRegex(RuntimeError, "but got result with dtype Int"):
            torch.linalg.householder_product(reflectors, tau, out=out)

        with self.assertRaisesRegex(RuntimeError, "tau dtype Int does not match input dtype"):
            torch.linalg.householder_product(reflectors, tau.to(torch.int))

        wrong_device = self._get_other_device()
        if wrong_device is not None:
            # device of out and input should match
            out = torch.empty_like(reflectors).to(wrong_device)
            with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
                torch.linalg.householder_product(reflectors, tau, out=out)

            # device of tau and input should match
            wrong_device = 'cpu' if self.device_type != 'cpu' else 'cuda'
            tau = tau.to(wrong_device)
            with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
                torch.linalg.householder_product(reflectors, tau)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float64)
    @parametrize("t_value", [-0.7, 0.0, 0.7, 1.0, 2.0])
    def test_householder_product_nested_jvp(self, device, dtype, t_value):
        def householder(t):
            a = torch.stack((torch.ones_like(t), t)).reshape(2, 1)
            tau = (2 / (1 + t * t)).reshape(1)
            return torch.linalg.householder_product(a, tau).sum()

        # Based on original repro described in
        # https://github.com/pytorch/pytorch/issues/196698
        def reference(t):
            return 1 - 2 * (1 + t) / (1 + t * t)

        def second_derivative(f, t):
            def first_derivative(x):
                return torch.func.jvp(f, (x,), (torch.ones_like(x),))[1]

            return torch.func.jvp(
                first_derivative, (t,), (torch.ones_like(t),)
            )[1]

        t = torch.tensor(t_value, device=device, dtype=dtype)
        self.assertEqual(
            second_derivative(householder, t),
            second_derivative(reference, t),
        )

    @precisionOverride({torch.float32: 1e-2, torch.complex64: 1e-2})
    @skipCUDAIfNoCusolver
    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/3951
    @skipIfTorchDynamo("Runtime error with torch._C._linalg.linalg_lu_factor")
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_linalg_lu_family(self, device, dtype):
        # Tests torch.lu
        #       torch.linalg.lu_factor
        #       torch.linalg.lu_factor_ex
        #       torch.lu_unpack
        #       torch.linalg.lu_solve
        #       torch.linalg.solve
        make_arg_full = partial(make_fullrank_matrices_with_distinct_singular_values, device=device, dtype=dtype)
        make_arg = partial(make_tensor, device=device, dtype=dtype)

        def run_test(A, pivot, singular, fn):
            k = min(A.shape[-2:])
            batch = A.shape[:-2]
            check_errors = (fn == torch.linalg.lu_factor)
            if singular and check_errors:
                # It may or may not throw as the LU decomposition without pivoting
                # may still succeed for singular matrices
                try:
                    LU, pivots = fn(A, pivot=pivot)
                except RuntimeError:
                    return
            else:
                LU, pivots = fn(A, pivot=pivot)[:2]

            self.assertEqual(LU.size(), A.shape)
            self.assertEqual(pivots.size(), batch + (k,))

            if not pivot:
                self.assertEqual(pivots, torch.arange(1, 1 + k, device=device, dtype=torch.int32).expand(batch + (k, )))

            P, L, U = torch.lu_unpack(LU, pivots, unpack_pivots=pivot)

            self.assertEqual(P @ L @ U if pivot else L @ U, A)

            PLU = torch.linalg.lu(A, pivot=pivot)
            self.assertEqual(P, PLU.P)
            self.assertEqual(L, PLU.L)
            self.assertEqual(U, PLU.U)

            if not singular and A.size(-2) == A.size(-1):
                nrhs = ((), (1,), (3,))
                for left, rhs in product((True, False), nrhs):
                    # Vector case when left = False is not allowed
                    if not left and rhs == ():
                        continue
                    if left:
                        shape_B = A.shape[:-1] + rhs
                    else:
                        shape_B = A.shape[:-2] + rhs + A.shape[-1:]
                    B = make_arg(shape_B)

                    # Test linalg.lu_solve. It does not support vectors as rhs
                    # See https://github.com/pytorch/pytorch/pull/74045#issuecomment-1112304913
                    if rhs != ():
                        for adjoint in (True, False):
                            X = torch.linalg.lu_solve(LU, pivots, B, left=left, adjoint=adjoint)
                            A_adj = A.mH if adjoint else A
                            if left:
                                self.assertEqual(B, A_adj @ X)
                            else:
                                self.assertEqual(B, X @ A_adj)

                    # Test linalg.solve
                    X = torch.linalg.solve(A, B, left=left)
                    X_ = X.unsqueeze(-1) if rhs == () else X
                    B_ = B.unsqueeze(-1) if rhs == () else B
                    if left:
                        self.assertEqual(B_, A @ X_)
                    else:
                        self.assertEqual(B_, X_ @ A)

        sizes = ((3, 3), (5, 5), (4, 2), (3, 4), (0, 0), (0, 1), (1, 0))
        batches = ((0,), (), (1,), (2,), (3,), (1, 0), (3, 5))
        pivots = (True, False) if self.device_type != "cpu" else (True,)
        fns = (partial(torch.lu, get_infos=True), torch.linalg.lu_factor, torch.linalg.lu_factor_ex)
        for ms, batch, pivot, singular, fn in itertools.product(sizes, batches, pivots, (True, False), fns):
            shape = batch + ms
            A = make_arg(shape) if singular else make_arg_full(*shape)
            # Just do one of them on singular matrices
            if A.numel() == 0 and not singular:
                continue
            run_test(A, pivot, singular, fn)

            # Reproducer of a magma bug,
            # see https://bitbucket.org/icl/magma/issues/13/getrf_batched-kernel-produces-nans-on
            # This is also a bug in cuSOLVER < 11.3
            if (dtype == torch.double
               and singular):
                A = torch.ones(batch + ms, dtype=dtype, device=device)
                run_test(A, pivot, singular, fn)

        # Info should be positive for rank deficient matrices
        A = torch.ones(5, 3, 3, device=device)
        self.assertTrue((torch.linalg.lu_factor_ex(A, pivot=True).info >= 0).all())

        if self.device_type == 'cpu':
            # Error checking, no pivoting variant on CPU
            fns = [torch.lu, torch.linalg.lu_factor, torch.linalg.lu_factor_ex, torch.linalg.lu]
            for f in fns:
                with self.assertRaisesRegex(RuntimeError, 'LU without pivoting is not implemented on the CPU'):
                    f(torch.empty(1, 2, 2), pivot=False)

    @precisionOverride({torch.float32: 1e-2, torch.complex64: 1e-2})
    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @setLinalgBackendsToDefaultFinally
    @dtypes(*floating_and_complex_types())
    def test_linalg_lu_solve(self, device, dtype):
        make_arg = partial(make_tensor, dtype=dtype, device=device)

        backends = ["default"]

        if torch.device(device).type == 'cuda':
            backends.append("cusolver")

        def gen_matrices():
            rhs = 3
            ns = (5, 2, 0)
            batches = ((), (0,), (1,), (2,), (2, 1), (0, 2))
            for batch, n in product(batches, ns):
                yield make_arg(batch + (n, n)), make_arg(batch + (n, rhs))
            # Shapes to exercise all the paths
            shapes = ((1, 64), (2, 128), (1025, 2))
            for b, n in shapes:
                yield make_arg((b, n, n)), make_arg((b, n, rhs))

        for A, B in gen_matrices():
            LU, pivots = torch.linalg.lu_factor(A)
            for backend in backends:
                torch.backends.cuda.preferred_linalg_library(backend)

                for left, adjoint in product((True, False), repeat=2):
                    B_left = B if left else B.mT
                    X = torch.linalg.lu_solve(LU, pivots, B_left, left=left, adjoint=adjoint)
                    A_adj = A.mH if adjoint else A
                    if left:
                        self.assertEqual(B_left, A_adj @ X)
                    else:
                        self.assertEqual(B_left, X @ A_adj)

    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_lu_unpack_check_input(self, device, dtype):
        x = torch.rand(5, 5, 5, device=device, dtype=dtype)
        lu_data, lu_pivots = torch.linalg.lu_factor(x)

        with self.assertRaisesRegex(RuntimeError, "torch.int32 dtype"):
            torch.lu_unpack(lu_data, lu_pivots.long())

        # mismatched LU_pivots shape must be rejected, not crash (see gh-177829)
        with self.assertRaisesRegex(ValueError, "Expected LU_pivots to have shape"):
            torch.lu_unpack(lu_data, torch.empty(0, dtype=torch.int32, device=device))
        with self.assertRaisesRegex(ValueError, "Expected LU_pivots to have shape"):
            torch.lu_unpack(lu_data, lu_pivots[..., :-1])

        # check that once flags are unset, Nones are returned
        p, l, u = torch.lu_unpack(lu_data, lu_pivots, unpack_data=False)
        self.assertTrue(l.numel() == 0 and u.numel() == 0)
        p, l, u = torch.lu_unpack(lu_data, lu_pivots, unpack_pivots=False)
        self.assertTrue(p.numel() == 0)
        p, l, u = torch.lu_unpack(lu_data, lu_pivots, unpack_data=False, unpack_pivots=False)
        self.assertTrue(p.numel() == 0 and l.numel() == 0 and u.numel() == 0)

    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_lobpcg_basic(self, device, dtype):
        self._test_lobpcg_method(device, dtype, 'basic')

    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_lobpcg_ortho(self, device, dtype):
        self._test_lobpcg_method(device, dtype, 'ortho')

    def _test_lobpcg_method(self, device, dtype, method):
        from torch.testing._internal.common_utils import random_symmetric_pd_matrix, random_sparse_pd_matrix
        from torch._linalg_utils import matmul, qform
        from torch._lobpcg import lobpcg

        def test_tracker(worker):
            k = worker.iparams['k']
            nc = worker.ivars['converged_count']

            # Regression test for PR #152789 (fixes issue #101075)
            # Ensure rerr is non-negative at each iteration
            rerr = worker.tvars['rerr']
            self.assertGreaterEqual(rerr.min(), 0.)

            if k <= nc:
                tol = worker.fparams['tol']
                rerr = worker.tvars['rerr']
                X = worker.X
                E = worker.E
                B = worker.B
                A = worker.A
                dtype = X.dtype
                device = X.device

                # Check convergence
                self.assertLessEqual(rerr[:k].max(), tol)

                # Check B-orthogonality
                I = torch.eye(k, k, dtype=dtype, device=device)
                self.assertEqual(qform(B, X[:, :k]), I)

                # Check block equation
                self.assertEqual(qform(A, X[:, :k]) / E[:k], I, atol=0.2, rtol=0)

        orig_lobpcg = lobpcg

        def lobpcg(*args, **kwargs):
            kwargs['tracker'] = test_tracker
            kwargs['niter'] = 1000
            kwargs['method'] = method
            kwargs['tol'] = 1e-8
            return orig_lobpcg(*args, **kwargs)
        prec = 5e-4
        mm = torch.matmul

        # Regression test for PR #152789 (fixes issue #101075)
        # https://github.com/pytorch/pytorch/issues/101075#issuecomment-1548483685
        # Demonstrates the original bug: negative residuals in the 2nd iteration
        A = torch.Tensor([
            [-0.56142016, 0.29639858, -0.16059532],
            [0.29639858, -0.69093563, 0.26248195],
            [-0.16059532, 0.26248195, -0.40236716]
        ])
        B = torch.Tensor([
            [1.89193057, -0.08174309, -0.3557846],
            [-0.08174309, 1.64589643, -0.46436347],
            [-0.3557846, -0.46436347, 1.67404367]
        ])
        X = torch.Tensor([[0.61591334, 0.63823109, 0.46185694]]).T
        E, V = lobpcg(A=A, B=B, X=X, k=1)
        self.assertEqual(matmul(A, V), mm(matmul(B, V), E.diag_embed()), atol=prec, rtol=0)

        # check dense input
        for batches in [(), (2,), (2, 3)]:
            for m, n, k in [
                    (9, 3, 1),
                    (9, 3, 2),
                    (9, 2, 2),
                    (100, 15, 5),
            ]:
                # skip tests that are known to fail with the basic
                # LOBPCG method due to calling cholesky on singular
                # input
                if method == 'basic' and (m, n, k) in [(9, 2, 2), (100, 15, 5)]:
                    continue
                A = random_symmetric_pd_matrix(m, *batches, device=device, dtype=dtype)
                B = random_symmetric_pd_matrix(m, *batches, device=device, dtype=dtype)

                # classical eigenvalue problem, smallest eigenvalues
                E, V = lobpcg(A, k=k, n=n, largest=False)
                self.assertEqual(E.shape, batches + (k,))
                self.assertEqual(V.shape, batches + (m, k))
                self.assertEqual(matmul(A, V), mm(V, E.diag_embed()), atol=prec, rtol=0)
                e = torch.linalg.eigvalsh(A)
                e_smallest = e[..., :k]
                self.assertEqual(E, e_smallest)

                # classical eigenvalue problem, largest eigenvalues
                E, V = lobpcg(A, k=k, n=n, largest=True)
                e_largest, _ = torch.sort(e[..., -k:], descending=True)
                self.assertEqual(E, e_largest, atol=prec, rtol=0)
                self.assertEqual(matmul(A, V), mm(V, E.diag_embed()), atol=prec, rtol=0)

                # generalized eigenvalue problem, smallest eigenvalues
                E, V = lobpcg(A, B=B, k=k, n=n, largest=False)
                self.assertEqual(matmul(A, V), mm(matmul(B, V), E.diag_embed()), atol=prec, rtol=0)

                # generalized eigenvalue problem, largest eigenvalues
                E, V = lobpcg(A, B=B, k=k, n=n, largest=True)
                self.assertEqual(matmul(A, V) / E.max(), mm(matmul(B, V), (E / E.max()).diag_embed()),
                                 atol=prec, rtol=0)

        # check sparse input
        for m, n, k, density in [
                (5, 1, 1, 0.8),
                (9, 3, 2, 0.5),
                (100, 1, 1, 0.1),
                (1000, 7, 3, 0.01),
        ]:
            # skip tests that are known to fail with the basic LOBCG
            # method due to insufficient accuracy
            if method == 'basic' and (m, n, k, density) == (1000, 7, 3, 0.01):
                continue
            A = random_sparse_pd_matrix(m, density=density, device=device, dtype=dtype)
            B = random_sparse_pd_matrix(m, density=density, device=device, dtype=dtype)
            A_eigenvalues = torch.arange(1, m + 1, dtype=dtype) / m
            e_smallest = A_eigenvalues[..., :k]
            e_largest, _ = torch.sort(A_eigenvalues[..., -k:], descending=True)

            # classical eigenvalue problem, smallest eigenvalues
            E, V = lobpcg(A, k=k, n=n, largest=False)
            self.assertEqual(E, e_smallest)
            self.assertEqual(matmul(A, V), mm(V, E.diag_embed()), atol=prec, rtol=0)

            # classical eigenvalue problem, largest eigenvalues
            E, V = lobpcg(A, k=k, n=n, largest=True)
            self.assertEqual(matmul(A, V), mm(V, E.diag_embed()), atol=prec, rtol=0)
            self.assertEqual(E, e_largest)

            # generalized eigenvalue problem, smallest eigenvalues
            E, V = lobpcg(A, B=B, k=k, n=n, largest=False)
            self.assertEqual(matmul(A, V), matmul(B, mm(V, E.diag_embed())), atol=prec, rtol=0)

            # generalized eigenvalue problem, largest eigenvalues
            E, V = lobpcg(A, B=B, k=k, n=n, largest=True)
            self.assertEqual(matmul(A, V) / E.max(), mm(matmul(B, V), (E / E.max()).diag_embed()),
                             atol=prec, rtol=0)

    @precisionOverride({torch.bfloat16: 1e-0, torch.half: 1e-3, torch.float: 1e-4, torch.double: 1e-8,
                        torch.cfloat: 1e-4, torch.cdouble: 1e-8})
    @dtypesIfCUDA(*floating_and_complex_types_and(
                  torch.bfloat16,
                  torch.half))
    @dtypes(torch.bfloat16, torch.half, torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_addmv(self, device, dtype):
        # have to use torch.randn(...).to(bfloat16) instead of
        # torch.randn(..., dtype=bfloat16). randn does not support
        # bfloat16 yet.
        # "*0.2" to reduce errors for low precision
        ts = [
            0.2 * torch.randn(50, device=device).to(dtype),
            0.2 * torch.randn(1, device=device).to(dtype).expand(50),
        ]
        vs = [
            0.2 * torch.randn(100, device=device).to(dtype),
            0.2 * torch.ones(1, device=device).to(dtype).expand(100),  # to reduce errors for low precision
        ]
        ms = [
            # 0d
            0.2 * torch.ones((), device=device).to(dtype).expand(50, 100),  # to reduce errors for low precision
            # 1d
            0.2 * torch.randn((1, 100), device=device).to(dtype).expand(50, 100),
            # this initialization reduces errors for low precision for broadcasted matrices
            # by making sure that intermediate and result values are exactly representable
            # in low precision type
            0.2 * torch.randint(3, (50, 1), dtype=torch.float, device=device).to(dtype).expand(50, 100),
            # 2d
            0.2 * torch.randn((50, 100), device=device).to(dtype),
            0.2 * torch.randn((100, 50), device=device).to(dtype).t(),
        ]
        for m, v, t in itertools.product(ms, vs, ts):
            self._test_addmm_addmv(torch.addmv, t, m, v)
        # Test beta=0, t=nan
        t = torch.full((50,), math.nan, device=device).to(dtype)
        for m, v in itertools.product(ms, vs):
            self._test_addmm_addmv(torch.addmv, t, m, v, beta=0)

    def test_addmv_mixed_types(self, device):
        ten = torch.rand([2], dtype=torch.float64)
        mat = torch.rand([2, 3], dtype=torch.complex128)
        vec = torch.rand([3], dtype=torch.complex128)
        self.assertRaises(RuntimeError, lambda: torch.addmv(ten, mat, vec))

    @dtypesIfCUDA(*floating_types_and(torch.bfloat16))
    @dtypes(torch.float, torch.double)
    def test_addmv_rowmajor_colmajor_incx_incy_lda(self, device, dtype):
        # tests (o, s)*(s).  o is output size, s is summed size.
        o = 5
        s = 3
        a_data = torch.arange(1, o * s + 1, device=device, dtype=dtype).view(o, s)
        x_data = torch.arange(1, s + 1, 1, device=device, dtype=dtype)
        y_data = torch.ones(o, device=device, dtype=dtype)
        control = torch.tensor([15., 33., 51., 69., 87.], device=device, dtype=dtype)

        def _test(row_major, incx, incy, lda_tail):
            if row_major:
                a_storage = torch.full((o, s + lda_tail), float('nan'), device=device, dtype=dtype)
            else:
                a_storage = torch.full((s, o + lda_tail), float('nan'), device=device, dtype=dtype).permute(1, 0)
            a = a_storage[:o, :s].copy_(a_data)

            x_storage = torch.full((s, incx), float('nan'), device=device, dtype=dtype)
            x = x_storage[:, 0].copy_(x_data)

            y_storage = torch.full((o, incy), float('nan'), device=device, dtype=dtype)
            y = y_storage[:, 0].copy_(y_data)

            self._test_addmm_addmv(torch.addmv, y, a, x)

        for row_major, incx, incy, lda_tail in itertools.product((False, True), (1, 2), (1, 2), (0, 1)):
            _test(row_major, incx, incy, lda_tail)

    @precisionOverride({torch.double: 1e-8, torch.float: 1e-4, torch.bfloat16: 0.6,
                        torch.half: 1e-1, torch.cfloat: 1e-4, torch.cdouble: 1e-8})
    @dtypesIfMPS(torch.float32)
    @dtypesIfCUDA(*floating_and_complex_types_and(torch.bfloat16))
    @dtypes(*floating_and_complex_types_and(torch.bfloat16, torch.half))
    @tf32_on_and_off(0.05)
    @reduced_f32_on_and_off(0.05)
    def test_addmm(self, device, dtype):
        self._test_addmm_impl(torch.addmm, None, device, dtype)

    @precisionOverride({torch.double: 1e-8, torch.float: 1e-4, torch.bfloat16: 5e-2,
                        torch.half: 5e-2, torch.cfloat: 1e-4, torch.cdouble: 1e-8})
    @dtypesIfCUDA(*floating_types_and(torch.bfloat16, torch.half))
    @dtypes(*floating_types_and(torch.bfloat16))
    @tf32_on_and_off(0.05)
    @reduced_f32_on_and_off(0.05)
    def test_addmm_relu(self, device, dtype):
        self._test_addmm_impl(torch._addmm_activation, "relu", device, dtype)

    @precisionOverride({torch.double: 1e-8, torch.float: 1e-4, torch.bfloat16: 5e-2,
                        torch.half: 5e-2, torch.cfloat: 1e-4, torch.cdouble: 1e-8})
    @dtypesIfCUDA(*floating_types_and(torch.bfloat16, torch.half))
    @dtypes(*floating_types_and(torch.bfloat16))
    @tf32_on_and_off(0.05)
    @reduced_f32_on_and_off(0.05)
    def test_addmm_gelu(self, device, dtype):
        self._test_addmm_impl(torch._addmm_activation, "gelu", device, dtype)

    @dtypes(torch.float, torch.double)
    @dtypesIfCUDA(*floating_and_complex_types())
    # K=8 random GEMM under E8M10 rounding has a worst-case bound of
    # ~sqrt(8) * 2^-10 * |A|_inf ~= 8e-3 for randn operands. NVIDIA TF32
    # (round-to-nearest) stays well under the prior 0.005 tolerance in
    # practice; CDNA3 XF32 uses round-down accumulation that saturates the
    # bound, so relax only on ROCm to preserve CUDA rigor.
    # See https://github.com/jeffdaily/tf32_analysis.
    @tf32_on_and_off(0.05 if TEST_WITH_ROCM else 0.005)
    @reduced_f32_on_and_off(0.05 if TEST_WITH_ROCM else 0.005)
    def test_addmm_sizes(self, device, dtype):
        for m in [0, 1, 25]:
            for n in [0, 1, 10]:
                for k in [0, 1, 8]:
                    M = torch.randn(n, m, device=device).to(dtype)
                    m1 = torch.randn(n, k, device=device).to(dtype)
                    m2 = torch.randn(k, m, device=device).to(dtype)
                    self._test_addmm_addmv(torch.addmm, M, m1, m2)

                    m1 = torch.randn(n, k + 1, device=device).to(dtype)
                    m2 = torch.randn(k, m, device=device).to(dtype)
                    self.assertRaisesRegex(RuntimeError, f"{n}x{k + 1}.*{k}x{m}", lambda: torch.addmm(M, m1, m2))
                    self.assertRaisesRegex(RuntimeError, f"{n}x{k + 1}.*{k}x{m}", lambda: torch.mm(m1, m2))

    @onlyAccelerator
    @precisionOverride({torch.double: 1e-8, torch.float: 1e-4,
                        torch.bfloat16: 5e-2, torch.half: 5e-2})
    @dtypes(*floating_types_and(torch.bfloat16, torch.half))
    @parametrize("beta", [1.0, 0.75, -2.0])
    @parametrize("alpha", [1.0, 0.5, 0.0])
    @parametrize("shape", [(64, 96, 32), (1, 8, 32)])
    @parametrize("transpose_mat1", [False, True])
    @parametrize("transpose_mat2", [False, True])
    @tf32_on_and_off(0.05)
    def test_addmm_out_distinct_c_and_d(self, device, dtype, beta, alpha, shape,
                                        transpose_mat1, transpose_mat2):
        # When `out` is a distinct tensor from `input`, addmm can hand C and D
        # to the GEMM backend as separate pointers instead of copying C into D first.
        # alpha == 0 and a skinny m are both covered on purpose: with no GEMM to
        # run, the backend may skip writing D and silently drop the beta * C term,
        # and whether it does depends on the shape and the algorithm chosen.
        m, n, k = shape
        mat1 = make_tensor((k, m) if transpose_mat1 else (m, k), dtype=dtype, device=device, low=-1, high=1)
        mat2 = make_tensor((n, k) if transpose_mat2 else (k, n), dtype=dtype, device=device, low=-1, high=1)
        if transpose_mat1:
            mat1 = mat1.t()
        if transpose_mat2:
            mat2 = mat2.t()
        inp = make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1)

        inp_before = inp.clone()
        # Deliberately not `empty`: a path that never writes D would otherwise be
        # able to pass on whatever the allocator happened to hand back.
        out = torch.full((m, n), 7.0, dtype=dtype, device=device)
        res = torch.addmm(inp, mat1, mat2, beta=beta, alpha=alpha, out=out)
        self.assertIs(res, out)
        ref = beta * inp.double() + alpha * (mat1.double() @ mat2.double())
        self.assertEqual(out, ref.to(dtype), exact_dtype=False)
        # `input` is the C operand, not scratch space
        self.assertEqual(inp, inp_before)

    @dtypes(torch.float32, torch.bfloat16)
    def test_addmm_out_padded_leading_dim(self, device, dtype):
        # The GEMM backend can consume a row-major operand whose rows are padded, so the
        # distinct-C/D path accepts a leading dimension larger than the width.
        m, n, k = 32, 48, 16
        mat1 = make_tensor((m, k), dtype=dtype, device=device, low=-1, high=1)
        mat2 = make_tensor((k, n), dtype=dtype, device=device, low=-1, high=1)
        mm = mat1.double() @ mat2.double()
        tol = 5e-2 if dtype is torch.bfloat16 else 1e-4

        wide_inp = make_tensor((m, 2 * n), dtype=dtype, device=device, low=-1, high=1)
        inp = wide_inp[:, :n]
        self.assertEqual(inp.stride(0), 2 * n)
        expected = (0.75 * inp.double() + mm).to(dtype)

        # padded C, contiguous D
        out = torch.empty((m, n), dtype=dtype, device=device)
        res = torch.addmm(inp, mat1, mat2, beta=0.75, out=out)
        self.assertEqual(res, expected, atol=tol, rtol=tol, exact_dtype=False)

        # padded C and padded D: the columns outside the view must be untouched
        wide_out = make_tensor((m, 2 * n), dtype=dtype, device=device, low=-1, high=1)
        untouched = wide_out[:, n:].clone()
        res = torch.addmm(inp, mat1, mat2, beta=0.75, out=wide_out[:, :n])
        self.assertEqual(res, expected, atol=tol, rtol=tol, exact_dtype=False)
        self.assertEqual(wide_out[:, n:], untouched)

    @dtypes(torch.float)
    def test_baddbmm_nan_input_with_zero_beta(self, device, dtype):
        for shape in [[3, 2, 2], [2, 20, 20]]:
            mat1, mat2 = (torch.randn(shape, dtype=dtype, device=device) for _ in range(2))
            inputs = [torch.randn(shape, dtype=dtype, device=device),
                      torch.randn(shape, dtype=dtype, device=device).fill_(torch.nan)]
            outs = [None, torch.randn(shape, dtype=dtype, device=device),
                    torch.randn(shape, dtype=dtype, device=device).fill_(torch.nan)]
            options = itertools.product(inputs, outs)
            for input, out in options:
                y_ref = torch.bmm(mat1, mat2)
                y = torch.baddbmm(input, mat1, mat2, beta=0.0, out=out)
                self.assertEqual(y_ref, y)

    @dtypes(torch.int16, torch.int32, torch.int64, torch.float16, torch.float32, torch.float64)
    def test_baddbmm_input_dtypes_compatibility(self, device, dtype):
        batch1 = torch.rand((1, 2, 2), dtype=torch.float32, device=device)
        batch2 = torch.rand((1, 2, 2), dtype=torch.float32, device=device)
        input_tensor = torch.rand((1, 2, 2), device=device).to(dtype)
        if dtype != torch.float32:
            with self.assertRaisesRegex(RuntimeError, "Input dtypes must be the same"):
                y = torch.baddbmm(input_tensor, batch1, batch2, beta=0.0)
        else:
            out = torch.randn((1, 2, 2), dtype=dtype, device=device).fill_(torch.nan)
            y_ref = torch.bmm(batch1, batch2)
            y = torch.baddbmm(input_tensor, batch1, batch2, beta=0.0, out=out)
            self.assertEqual(out, y_ref)

    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @onlyAccelerator
    def test_matmul_45724(self, device):
        # https://github.com/pytorch/pytorch/issues/45724
        a = torch.rand(65537, 22, 64, device=device, dtype=torch.half)
        b = torch.rand(65537, 64, 22, device=device, dtype=torch.half)
        c = torch.full((65537, 22, 22), math.nan, dtype=torch.half, device=device)
        cpu_result = torch.matmul(a.cpu().float(), b.cpu().float()).to(device=device, dtype=torch.half)
        torch.matmul(a, b, out=c)
        self.assertEqual(c, cpu_result)

    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @unittest.skipIf(SM90OrLater and not TEST_WITH_ROCM, "Expected failure on sm90")
    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @parametrize("k", [16, 32])
    @parametrize("n", [16, 32])
    @parametrize("use_transpose_a", [True, False])
    @parametrize("use_transpose_b", [True, False])
    @decorateIf(
        unittest.skip('xfail on CUDA 13 until cuBLAS adds the supported kernel'),
        lambda p: not TEST_WITH_ROCM and _get_torch_cuda_version() >= (13, 0) and (not p['use_transpose_a']) and (not p['use_transpose_b']),
    )
    def test__int_mm(self, device, k, n, use_transpose_a, use_transpose_b):
        def genf_int_float(x, y, use_transpose):
            if use_transpose:
                x, y = y, x
            x_int8 = torch.randint(-10, 10, (x, y), dtype=torch.int8, device=device)
            x_float = x_int8.to(torch.float32)
            if use_transpose:
                return x_int8.t(), x_float.t()
            return x_int8, x_float

        def _test(m, k, n, transpose_a, transpose_b, test_equal=True):
            a_int8, a_float = genf_int_float(m, k, transpose_a)
            b_int8, b_float = genf_int_float(k, n, transpose_b)
            c_int32 = torch._int_mm(a_int8, b_int8)
            self.assertTrue(c_int32.dtype is torch.int32)
            self.assertEqual(c_int32.device, torch.device(device))
            if test_equal:
                self.assertEqual(c_int32.float(), torch.mm(a_float, b_float))
            else:
                self.assertNotEqual(c_int32.float(), torch.mm(a_float, b_float))
            c_int32_result = c_int32.new_empty(c_int32.size())
            # Checking out variant
            torch._int_mm(a_int8, b_int8, out=c_int32_result)
            if test_equal:
                self.assertEqual(c_int32_result.float(), torch.mm(a_float, b_float))
            else:
                self.assertNotEqual(c_int32_result.float(), torch.mm(a_float, b_float))

        if self.device_type != "cuda":
            _test(17, k, n, use_transpose_a, use_transpose_b, True)
            return

        # Skip specific failing cases on CUDA 13.0
        if (not TEST_WITH_ROCM) and _get_torch_cuda_version() >= (13, 0):
            if not use_transpose_a and not use_transpose_b:
                self.skipTest("xfail on CUDA 13 until cuBLAS adds the supported kernel")

        # NOTE: We're just exercising terrible failures here.
        SM80OrLater = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
        SM70 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)
        SM75 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)

        if TEST_WITH_ROCM:
            for m in (1, 8, 16, 17):
                _test(m, k, n, use_transpose_a, use_transpose_b, True)
        else:
            if not use_transpose_a and use_transpose_b:
                if SM80OrLater or SM70 or SM75:
                    _test(17, k, n, use_transpose_a, use_transpose_b, True)
                else:
                    with self.assertRaisesRegex(RuntimeError,
                                                "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul"):
                        _test(17, k, n, use_transpose_a, use_transpose_b)

            if use_transpose_a and not use_transpose_b:
                with self.assertRaisesRegex(RuntimeError,
                                            "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul"):
                    _test(17, k, n, use_transpose_a, use_transpose_b)

            if use_transpose_a and use_transpose_b:
                with self.assertRaisesRegex(RuntimeError,
                                            "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul"):
                    _test(17, k, n, use_transpose_a, use_transpose_b)

            if not use_transpose_a and not use_transpose_b:
                if SM80OrLater or SM70 or SM75:
                    _test(17, k, n, use_transpose_a, use_transpose_b)
                else:
                    with self.assertRaisesRegex(RuntimeError,
                                                "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul"):
                        _test(17, k, n, use_transpose_a, use_transpose_b)

    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @skipIfTorchDynamo("Device check tests interact poorly with Dynamo's tracing")
    def test__int_mm_errors(self, device):

        def genf_int(x, y):
            return torch.empty((x, y), dtype=torch.int8, device=device)

        def _gen_pair(m, k, n):
            return genf_int(m, k), genf_int(k, n)

        common_cases = [
            (
                r"expected scalar type Char but found Float|Expected self dtype to be int8 or uint8 but got float",
                lambda: torch._int_mm(genf_int(17, 8).float(), genf_int(8, 32)),
            ),
            (
                r"expected scalar type Char but found Float|Expected mat2 dtype to be of type int8 but got float",
                lambda: torch._int_mm(genf_int(17, 8), genf_int(8, 32).float()),
            ),
            (
                r"Expected result dtype to be of type kInt but got float",
                lambda: torch._int_mm(genf_int(17, 8), genf_int(8, 32), out=genf_int(16, 32).float()),
            ),
            (
                r"Expected result.size\(0\) to be 17 but got 15",
                lambda: torch._int_mm(genf_int(17, 8), genf_int(8, 32), out=genf_int(15, 32).int()),
            ),
            (
                r"Expected result.size\(0\) to be 17 but got 16",
                lambda: torch._int_mm(genf_int(17, 8), genf_int(8, 32), out=genf_int(16, 31).int()),
            ),
        ]

        for regex, fn in common_cases:
            self.assertRaisesRegex(RuntimeError, regex, fn)

        if self.device_type == "cuda":
            if TEST_WITH_ROCM:
                self.assertEqual(torch._int_mm(*_gen_pair(0, 8, 32)).shape, (0, 32))
            else:
                self.assertRaisesRegex(
                    RuntimeError,
                    r"self.size\(0\) needs to be greater than 16, but got 16",
                    lambda: torch._int_mm(*_gen_pair(16, 8, 32)),
                )
            device_cases = [
                (
                    r"self.size\(1\) needs to be greater than 0 and a multiple of 8, but got 7",
                    lambda: torch._int_mm(*_gen_pair(17, 7, 32)),
                ),
                (
                    r"mat1 and mat2 shapes cannot be multiplied \(17x8 and 7x32\)",
                    lambda: torch._int_mm(genf_int(17, 8), genf_int(7, 32)),
                ),
                (
                    r"mat2.size\(1\) needs to be greater than 0 and a multiple of 8, but got 31",
                    lambda: torch._int_mm(*_gen_pair(17, 8, 31)),
                ),
            ]
        else:
            device_cases = [
                (
                    r"self.size\(1\) needs to match mat2.size\(0\) but got 8 and 7|mat1 and mat2 shapes cannot be multiplied \(17x8 and 7x32\)",
                    lambda: torch._int_mm(genf_int(17, 8), genf_int(7, 32)),
                ),
            ]

        for regex, fn in device_cases:
            self.assertRaisesRegex(RuntimeError, regex, fn)

    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @dtypesIfCUDA(torch.bfloat16)
    @dtypesIfCPU(torch.bfloat16, torch.float16, torch.float32)
    @dtypes(torch.bfloat16, torch.float16)
    @decorateIf(
        unittest.skip('XPU int4 dequant (used for M > 1) requires N % 16 == 0'),
        lambda p: p['n'] % 16 == 8 and torch.device(p['device']).type == 'xpu',
    )
    @decorateIf(
        skipIfTorchDynamo("dynamo's eager_noexcept backend rewraps the expected RuntimeError"),
        lambda p: p['n'] % 16 == 8,
    )
    @parametrize("m", [32, 64])
    @parametrize("k", [32, 64])
    @parametrize("n", [40, 48, 64])
    @decorateIf(
        unittest.skip('requires SM80 or later'),
        lambda p: torch.device(p['device']).type == 'cuda' and (not PLATFORM_SUPPORTS_BF16),
    )
    @decorateIf(
        unittest.skip('_convert_weight_to_int4pack_cuda is supported only for CDNA2 or later, or RDNA3 or later'),
        lambda p: TEST_WITH_ROCM and torch.device(p['device']).type == 'cuda' and (not (CDNA2OrLater() or RDNA3OrLater())),
    )
    def test__int4_mm(self, device, dtype, m, k, n):
        if self.device_type == 'cuda' and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("requires SM80 or later")

        if TEST_WITH_ROCM and self.device_type == 'cuda' and not (CDNA2OrLater() or RDNA3OrLater()):
            self.skipTest("_convert_weight_to_int4pack_cuda is supported only for CDNA2 or later, or RDNA3 or later")

        q_group = 32
        inner_k_tiles = 2

        torch.manual_seed(1)
        a_bf16 = torch.rand((m, k), dtype=torch.bfloat16, device=device)
        b_bf16 = torch.rand((k, n), dtype=torch.bfloat16, device=device)

        def convert_weight_to_int4pack(b):
            b_tmp, b_scales_and_zeros = _group_quantize_tensor(
                b,
                n_bit=4,
                q_group_size=q_group,
                reverse_nibble_order=(self.device_type == "xpu"),
            )
            if self.device_type == 'cpu':
                b_int4pack = torch._convert_weight_to_int4pack_for_cpu(
                    b_tmp, inner_k_tiles
                )
            else:
                b_int4pack = torch._convert_weight_to_int4pack(
                    b_tmp, inner_k_tiles
                )

            return b_int4pack, b_scales_and_zeros

        def weight_int4pack_mm(a, b_int4pack, b_scales_and_zeros):
            if self.device_type == 'cpu':
                self.assertTrue(b_int4pack.dtype is torch.uint8)
                self.assertTrue(b_int4pack.dim() == 2)
                c = torch._weight_int4pack_mm_for_cpu(
                    a, b_int4pack, q_group, b_scales_and_zeros
                )
                # test wrapper
                q_group_t = torch.tensor(q_group, dtype=torch.int64, device=device)
                c_2 = torch.ops.quantized.int4mm_packed_weight_cpu(
                    a, b_int4pack, q_group_t, b_scales_and_zeros
                )
                if not torch.equal(c, c_2):
                    raise AssertionError("c and c_2 should be equal")
                return c
            if self.device_type == 'xpu':
                self.assertTrue(b_int4pack.dtype is torch.int32)
                self.assertTrue(b_int4pack.dim() == 2)
                return torch._weight_int4pack_mm(
                    a, b_int4pack, q_group, b_scales_and_zeros
                )

            self.assertTrue(b_int4pack.dtype is torch.int32)
            self.assertTrue(b_int4pack.dim() == 4)
            return torch._weight_int4pack_mm(
                a, b_int4pack, q_group, b_scales_and_zeros
            )

        if self.device_type == 'cpu' and n % 16 != 0:
            with self.assertRaisesRegex(RuntimeError, "dividable by 16"):
                convert_weight_to_int4pack(b_bf16)
            return

        if TEST_WITH_ROCM and self.device_type == 'cuda' and n % 16 == 8:
            # ROCm packs N in 16-row tiles: the pack op rejects N % 16 in 1..8 and the mm op rejects an odd B.size(0)
            with self.assertRaisesRegex(RuntimeError, "N % 16 must be 0 or greater than 8"):
                convert_weight_to_int4pack(b_bf16)
            _, b_scales_and_zeros = _group_quantize_tensor(b_bf16, n_bit=4, q_group_size=q_group)
            b_int4pack = torch.zeros(
                (n // 8, k // (inner_k_tiles * 16), 32, inner_k_tiles // 2), dtype=torch.int32, device=device
            )
            with self.assertRaisesRegex(RuntimeError, r"B.size\(0\) must be even"):
                weight_int4pack_mm(a_bf16, b_int4pack, b_scales_and_zeros)
            return

        b_int4pack, b_scales_and_zeros_bf16 = convert_weight_to_int4pack(b_bf16)

        a = a_bf16.to(dtype=dtype)
        b = b_bf16.to(dtype=dtype)
        b_scales_and_zeros = b_scales_and_zeros_bf16.to(dtype=dtype)
        ref = torch.mm(a, b)
        res = weight_int4pack_mm(a, b_int4pack, b_scales_and_zeros)

        mean_err = ((res - ref).abs() / ref).mean()
        self.assertTrue(mean_err < 0.05)

    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @parametrize("m", [32, 64])
    @parametrize("k", [32, 64])
    @parametrize("n", [48, 64])
    @decorateIf(
        unittest.skip('requires SM80 or later'),
        lambda p: torch.device(p['device']).type == 'cuda' and (not PLATFORM_SUPPORTS_BF16),
    )
    @decorateIf(
        unittest.skip('_convert_weight_to_int4pack_cuda supported only for CDNA2 or later, or RDNA3 or later'),
        lambda p: TEST_WITH_ROCM and torch.device(p['device']).type == 'cuda' and (not (CDNA2OrLater() or RDNA3OrLater())),
    )
    def test_compile_int4_mm(self, device, m, k, n):
        if self.device_type == 'cuda' and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("requires SM80 or later")

        if TEST_WITH_ROCM and self.device_type == 'cuda' and not (CDNA2OrLater() or RDNA3OrLater()):
            self.skipTest("_convert_weight_to_int4pack_cuda supported only for CDNA2 or later, or RDNA3 or later")

        q_group = 32
        inner_k_tiles = 2

        torch.manual_seed(1)
        a = torch.rand((m, k), dtype=torch.bfloat16, device=device)
        b = torch.rand((k, n), dtype=torch.bfloat16, device=device)

        b_tmp, b_scales_and_zeros = _group_quantize_tensor(
            b,
            n_bit=4,
            q_group_size=q_group,
            reverse_nibble_order=(self.device_type == "xpu"),
        )

        @torch.compile
        def int4_mm(a, b_tmp, b_scales_and_zeros):
            if self.device_type == 'cpu':
                b_int4pack = torch._convert_weight_to_int4pack_for_cpu(
                    b_tmp, inner_k_tiles
                )
                self.assertTrue(b_int4pack.dtype is torch.uint8)
                self.assertTrue(b_int4pack.dim() == 2)
                return torch._weight_int4pack_mm_for_cpu(
                    a, b_int4pack, q_group, b_scales_and_zeros
                )
            if self.device_type == 'xpu':
                b_int4pack = b_tmp.view(torch.int32)
                self.assertTrue(b_int4pack.dtype is torch.int32)
                self.assertTrue(b_int4pack.dim() == 2)
                return torch._weight_int4pack_mm(
                    a, b_int4pack, q_group, b_scales_and_zeros
                )

            b_int4pack = torch._convert_weight_to_int4pack(
                b_tmp, inner_k_tiles
            )
            self.assertTrue(b_int4pack.dtype is torch.int32)
            self.assertTrue(b_int4pack.dim() == 4)
            return torch._weight_int4pack_mm(
                a, b_int4pack, q_group, b_scales_and_zeros
            )

        res = int4_mm(a, b_tmp, b_scales_and_zeros)
        ref = torch.mm(a, b)

        mean_err = ((res - ref).abs() / ref).mean()
        self.assertTrue(mean_err < 0.05)

    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @unittest.skipIf(TEST_WITH_ROCM and IS_REMOTE_GPU, "ROCM is unsupported")
    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/5332
    @parametrize("k", [64, 256])
    @parametrize("n", [32, 48, 64, 128])
    @decorateIf(
        unittest.skip('CUDA Backend is unsupported'),
        lambda p: torch.device(p['device']).type == 'cuda',
    )
    def test__dyn_quant_pack_4bit_weight(self, device, k, n):
        # TODO: Fix https://github.com/pytorch/pytorch/issues/131425 and use OpInfo instead
        # Weight shape is [K x N]
        if self.device_type == "cuda":
            self.skipTest("CUDA Backend is unsupported")

        torch.manual_seed(1)
        block_size = 32
        b = torch.rand((k, n), dtype=torch.bfloat16, device=device)
        in_features = b.size(0)
        out_features = b.size(1)
        b_uint8, b_scales_and_zeros = _group_quantize_tensor_symmetric(
            b, n_bit=4, groupsize=block_size
        )
        b_int4pack = torch._dyn_quant_pack_4bit_weight(
            b_uint8, b_scales_and_zeros, None, block_size, in_features, out_features
        )
        b_int4pack_meta = torch._dyn_quant_pack_4bit_weight(
            b_uint8, b_scales_and_zeros, None, block_size, in_features, out_features
        )
        self.assertEqual(b_int4pack.shape, b_int4pack_meta.shape)

    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @unittest.skipIf(TEST_WITH_ROCM and IS_REMOTE_GPU, "ROCM is unsupported")
    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/5332
    @parametrize("m", [1, 32])
    @parametrize("k", [64, 128])
    @parametrize("n", [4096, 11008])
    @decorateIf(
        unittest.skip('CUDA is unsupported'),
        lambda p: torch.device(p['device']).type == 'cuda',
    )
    def test__dyn_quant_matmul_4bit(self, device, m, k, n):
        if self.device_type == "cuda":
            self.skipTest("CUDA is unsupported")

        q_group = 32

        torch.manual_seed(1)
        a_float32 = torch.rand((m, k), dtype=torch.float32, device=device)
        b_float32 = torch.rand((k, n), dtype=torch.float32, device=device)
        in_features = b_float32.size(0)
        out_features = b_float32.size(1)

        def dyn_quant_pack_4bit_weight(b, in_features, out_features):
            b_uint8, b_scales_and_zeros = _group_quantize_tensor_symmetric(
                b, n_bit=4, groupsize=q_group
            )

            if q_group == in_features:
                b_scales_and_zeros = b_scales_and_zeros.to(torch.float)
            else:
                b_scales_and_zeros = b_scales_and_zeros.to(torch.bfloat16)
            b_int4pack = torch._dyn_quant_pack_4bit_weight(
                b_uint8, b_scales_and_zeros, None, q_group, in_features, out_features
            )

            return b_int4pack, b_scales_and_zeros

        def dyn_quant_matmul_4bit(
            a, b_int4pack, q_group, in_features, out_features
        ):
            return torch._dyn_quant_matmul_4bit(
                a,
                b_int4pack,
                q_group,
                in_features,
                out_features,
            )

        b_int4pack, b_scales_and_zeros = dyn_quant_pack_4bit_weight(
            b_float32, in_features, out_features
        )

        dtypes = [torch.float32]

        for dtype in dtypes:
            a = a_float32.to(dtype=dtype)
            b = b_float32.to(dtype=dtype)
            ref = torch.mm(a, b)
            res = dyn_quant_matmul_4bit(
                a,
                b_int4pack,
                q_group,
                in_features,
                out_features,
            )
            mean_err = ((res - ref).abs() / ref).mean()
            self.assertTrue(mean_err < 0.05)
            elementwise_diff = (res - ref).abs()
            elementwise_relative_error = elementwise_diff / ref.abs().clamp(
                min=torch.finfo(ref.dtype).eps
            )
            all_elements_within_threshold = torch.all(elementwise_relative_error < 0.06)
            self.assertTrue(
                all_elements_within_threshold, "Some elements have error >= 0.06"
            )

    @unittest.skipIf(IS_FBCODE and IS_REMOTE_GPU, "cublas runtime error")
    @unittest.skipIf(TEST_WITH_ROCM and IS_REMOTE_GPU, "ROCM is unsupported")
    @expectedFailureXPU  # https://github.com/intel/torch-xpu-ops/issues/5332
    @parametrize("m", [1, 32])
    @parametrize("k", [64, 128])
    @parametrize("n", [4096, 11008])
    @decorateIf(
        unittest.skip('CUDA is unsupported'),
        lambda p: torch.device(p['device']).type == 'cuda',
    )
    def test_compile_dyn_quant_matmul_4bit(self, device, m, k, n):
        if self.device_type == "cuda":
            self.skipTest("CUDA is unsupported")

        q_group = 32

        torch.manual_seed(1)
        a_float32 = torch.rand((m, k), dtype=torch.float32, device=device)
        b_float32 = torch.rand((k, n), dtype=torch.float32, device=device)
        in_features = b_float32.size(0)
        out_features = b_float32.size(1)

        b_uint8, b_scales_and_zeros = _group_quantize_tensor_symmetric(
            b_float32, n_bit=4, groupsize=q_group
        )

        if q_group == in_features:
            b_scales_and_zeros = b_scales_and_zeros.to(dtype=torch.float)
        else:
            b_scales_and_zeros = b_scales_and_zeros.to(dtype=torch.bfloat16)

        @torch.compile
        def dyn_quant_matmul_4bit(
            a, b_uint8, b_scales_and_zeros, q_group, in_features, out_features
        ):
            b_int4pack = torch._dyn_quant_pack_4bit_weight(
                b_uint8, b_scales_and_zeros, None, q_group, in_features, out_features
            )
            return torch._dyn_quant_matmul_4bit(
                a,
                b_int4pack,
                q_group,
                in_features,
                out_features,
            )

        res = dyn_quant_matmul_4bit(
            a_float32,
            b_uint8,
            b_scales_and_zeros,
            q_group,
            in_features,
            out_features,
        )
        ref = torch.mm(a_float32, b_float32)

        mean_err = ((res - ref).abs() / ref).mean()
        self.assertTrue(mean_err < 0.05)
        elementwise_diff = (res - ref).abs()
        elementwise_relative_error = elementwise_diff / ref.abs().clamp(
            min=torch.finfo(ref.dtype).eps
        )
        all_elements_within_threshold = torch.all(elementwise_relative_error < 0.06)
        self.assertTrue(
            all_elements_within_threshold, "Some elements have error >= 0.06"
        )

    @parametrize("m", [32, 64])
    @parametrize("k", [32, 64])
    @parametrize("n", [48, 64])
    @parametrize("compile", [True, False])
    @parametrize("slice", [True, False])
    def test__int8_mm(self, device, m, k, n, compile, slice):
        torch.manual_seed(1)
        if slice:
            # logits are generated from LLaMA LM head like this -
            # the activation to LM head is a slice of final hidden state
            # of shape (batch_size, sequence_length, hidden dim),
            # but is non-contiguous
            # Using arbitrary batch-size here, since it'd be converted to 2D
            batch_size = 4
            a = torch.rand((batch_size, m, k), dtype=torch.bfloat16, device=device)
            # Make a non-contiguous
            a = a[:, -1:, :]
            a = a.view(-1, a.size(-1))
        else:
            a = torch.rand((m, k), dtype=torch.bfloat16, device=device)

        b = torch.rand((n, k), dtype=torch.bfloat16, device=device)

        def convert_weight_to_int8pack(b):
            b_int8pack, b_scales, _ = _dynamically_quantize_per_channel(
                b, -128, 127, torch.int8
            )
            return b_int8pack, b_scales

        def weight_int8pack_mm(a, b_int8pack, b_scales):
            return torch._weight_int8pack_mm(
                a, b_int8pack, b_scales
            )

        b_int8pack, b_scales = convert_weight_to_int8pack(b)
        if compile:
            mod = torch.compile(weight_int8pack_mm)
        else:
            mod = weight_int8pack_mm
        res = mod(a, b_int8pack, b_scales)
        ref = torch.mm(a, b.transpose(0, 1))

        mean_err = ((res - ref).abs() / ref).mean()
        self.assertTrue(mean_err < 0.05)

    @slowTest
    # bfloat16 doesn't have sufficient precision to pass this test
    @dtypes(torch.half, torch.float32, torch.float64, torch.int32, torch.int64, torch.cfloat, torch.cdouble)
    @dtypesIfCUDA(torch.float32, torch.float64, torch.cfloat, torch.cdouble)
    @expectedFailure("xpu", dtype=torch.int32)  # https://github.com/intel/torch-xpu-ops/issues/5331
    @expectedFailure("xpu", dtype=torch.int64)
    @tf32_on_and_off(0.01)
    @reduced_f32_on_and_off(0.01)
    def test_mm(self, device, dtype):
        def _test_mm(n, m, p, dtype, genf):
            # helper function
            def matrixmultiply(mat1, mat2):
                n = mat1.size(0)
                m = mat1.size(1)
                p = mat2.size(1)
                dtype_ = torch.float if dtype == torch.half else dtype
                if dtype == torch.half:
                    mat1 = mat1.float()
                    mat2 = mat2.float()
                res = torch.zeros(n, p, dtype=dtype_, device=device)
                for i, j in iter_indices(res):
                    res[i, j] = sum(mat1[i, k] * mat2[k, j] for k in range(m))
                return res.half() if dtype == torch.half else res

            # contiguous case
            mat1 = genf(n, m)
            mat2 = genf(m, p)
            res = torch.mm(mat1, mat2)

            res2 = matrixmultiply(mat1, mat2)
            self.assertEqual(res, res2)

            # non contiguous case 1
            mat1 = genf(n, m)
            mat2 = genf(p, m).t()
            res = torch.mm(mat1, mat2)

            res2 = matrixmultiply(mat1, mat2)
            self.assertEqual(res, res2)

            # non contiguous case 2
            mat1 = genf(m, n).t()
            mat2 = genf(m, p)
            res = torch.mm(mat1, mat2)

            res2 = matrixmultiply(mat1, mat2)
            self.assertEqual(res, res2)

            # non contiguous case 3
            mat1 = genf(m, n).t()
            mat2 = genf(p, m).t()
            res = torch.mm(mat1, mat2)

            res2 = matrixmultiply(mat1, mat2)
            self.assertEqual(res, res2)

            # test with zero stride
            mat1 = genf(n, m)
            mat2 = genf(m, 1).expand(m, p)
            res = torch.mm(mat1, mat2)

            res2 = matrixmultiply(mat1, mat2)
            self.assertEqual(res, res2)

            # explicitly exercise the _out variant in torch.mm().
            # contiguous case
            mat1 = genf(n, m)
            mat2 = genf(m, p)
            res = genf(n, p)
            torch.mm(mat1, mat2, out=res)

            res2 = matrixmultiply(mat1, mat2)
            self.assertEqual(res, res2)

            # explicitly exercise the _out variant in torch.mm().
            # non contiguous case 3
            mat1 = genf(m, n).t()
            mat2 = genf(p, m).t()
            res = genf(n, p)
            torch.mm(mat1, mat2, out=res)

            res2 = matrixmultiply(mat1, mat2)
            self.assertEqual(res, res2)

        def genf_int(x, y):
            return torch.randint(0, 100, (x, y), dtype=dtype, device=device)

        def genf_bfloat(x, y):
            return torch.randn(x, y, dtype=torch.float32, device=device).to(dtype) * 0.1

        def genf_float(x, y):
            return torch.randn(x, y, dtype=dtype, device=device)

        def genf_Half(x, y):
            return torch.randn(x, y, dtype=dtype, device=device)

        for (n, m, p) in [(20, 10, 15), (15, 20, 10), (25, 18, 10)]:
            if (dtype == torch.int32) or (dtype == torch.int64):
                genf = genf_int
            elif (dtype == torch.bfloat16):
                genf = genf_bfloat
            elif (dtype == torch.half):
                genf = genf_Half
            else:
                genf = genf_float

            _test_mm(n, m, p, dtype, genf)

    def test_mm_bmm_non_memory_dense(self, device):
        def _slice(tensor, fn):
            return fn(tensor)[..., ::2]
        A = torch.randn(3, 6, dtype=torch.cfloat, device=device)
        B = torch.randn(3, 3, dtype=torch.cfloat, device=device)
        out = torch.empty(3, 3, device=device, dtype=torch.complex64).t()
        out1 = torch.empty(3, 3, device=device, dtype=torch.complex64).t()
        A_conj = _slice(A, torch.conj)
        A_conj_physical = _slice(A, torch.conj_physical)

        self.assertEqual(torch.mm(A_conj, B, out=out), torch.mm(A_conj_physical, B, out=out))
        self.assertEqual(torch.mm(A_conj.t(), B, out=out), torch.mm(A_conj_physical.t(), B, out=out))

        Ab = torch.randn(2, 3, 6, dtype=torch.cfloat, device=device)
        Bb = torch.randn(2, 3, 3, dtype=torch.cfloat, device=device)
        Bb_ = torch.randn(1, 3, 3, dtype=torch.cfloat, device=device).expand(2, 3, 3)
        out_b = torch.empty(2, 3, 3, device=device, dtype=torch.complex64).mT

        Ab_conj = _slice(Ab, torch.conj)
        Ab_conj_physical = _slice(Ab, torch.conj_physical)

        def t_b(tensor):
            return tensor.mT

        self.assertEqual(torch.bmm(Ab_conj, Bb, out=out_b), torch.bmm(Ab_conj_physical, Bb, out=out_b))
        self.assertEqual(torch.bmm(t_b(Ab_conj), Bb, out=out_b), torch.bmm(t_b(Ab_conj_physical), Bb, out=out_b))

        # test broadcasting
        self.assertEqual(torch.bmm(Ab_conj, Bb_, out=out_b), torch.bmm(Ab_conj_physical, Bb_, out=out_b))
        self.assertEqual(torch.bmm(t_b(Ab_conj), Bb_, out=out_b), torch.bmm(t_b(Ab_conj_physical), Bb_, out=out_b))

    def test_mm_conjtranspose(self, device):
        A = torch.randn(3, 3, dtype=torch.cfloat, device=device)
        B = torch.randn(3, 3, dtype=torch.cfloat, device=device)

        # A conjtranspose
        out1 = torch.mm(A.t().conj(), B)
        out1_ref = torch.mm(A.t().conj_physical(), B)
        self.assertEqual(out1, out1_ref)

        # B conjtranspose
        out1 = torch.mm(A, B.t().conj())
        out1_ref = torch.mm(A, B.t().conj_physical())
        self.assertEqual(out1, out1_ref)

        # A&B conjtranspose
        out1 = torch.mm(A.t().conj(), B.t().conj())
        out1_ref = torch.mm(A.t().conj_physical(), B.t().conj_physical())
        self.assertEqual(out1, out1_ref)

    def test_mm_empty_inputs_mixed_dtype_errors(self, device):
        a = torch.randint(0, 10, [1, 10], dtype=torch.int16, device=device)
        b = torch.randn(10, 20, dtype=torch.float32, device=device)
        with self.assertRaisesRegex(RuntimeError, "expected .* and .* to have the same dtype, but got:"):
            torch.mm(a, b)

    # Input shapes of the out_dtype overloads: (bias,) mat1, mat2. The bias broadcasts.
    _OUT_DTYPE_SHAPES = {
        "mm": [(5, 7), (7, 3)],
        "addmm": [(3,), (5, 7), (7, 3)],
        "bmm": [(2, 5, 7), (2, 7, 3)],
        "baddbmm": [(3,), (2, 5, 7), (2, 7, 3)],
    }

    @staticmethod
    def _call_matmul(name, *args, **kwargs):
        """Call `torch.<name>`, with beta=0.3 and alpha=1.7 for addmm and baddbmm.

        Neither is a power of two, so a scale applied before upcasting to out_dtype shows up as rounding error.

        Example:
            _call_matmul("addmm", bias, mat1, mat2, out_dtype=torch.float32)
            # -> torch.addmm(bias, mat1, mat2, out_dtype=torch.float32, beta=0.3, alpha=1.7)
        """
        if name in ("addmm", "baddbmm"):
            kwargs = {"beta": 0.3, "alpha": 1.7, **kwargs}
        return getattr(torch, name)(*args, **kwargs)

    @parametrize("name", list(_OUT_DTYPE_SHAPES))
    @dtypes(torch.bfloat16, torch.half, torch.float32, torch.complex64)
    def test_out_dtype_matmul_forward(self, device, dtype, name):
        if dtype == torch.bfloat16 and self.device_type == "cuda" and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bf16 GEMMs need bfloat16 support")

        # fp16/bf16 inputs can write fp32; other dtypes only allow out_dtype == dtype.
        out_dtype = torch.float32 if dtype in (torch.bfloat16, torch.half) else dtype
        shapes = self._OUT_DTYPE_SHAPES[name]
        inputs = [make_tensor(shape, dtype=dtype, device=device, low=-2, high=2) for shape in shapes]
        # A transposed mat2 covers a non-contiguous operand.
        inputs[-1] = inputs[-1].mT.contiguous().mT
        result = self._call_matmul(name, *inputs, out_dtype=out_dtype)

        # Upcasting fp16/bf16 is exact, so the reference is the regular op in out_dtype.
        expected = self._call_matmul(name, *[t.to(out_dtype) for t in inputs])
        self.assertEqual(result, expected)

        out = torch.full_like(result, float("nan"))
        self._call_matmul(name, *inputs, out_dtype=out_dtype, out=out)
        self.assertEqual(out, result)

        # An empty out= grows to the result's shape. CUDA's addmm and baddbmm need a full-size out=.
        if name in ("mm", "bmm"):
            empty_out = torch.empty(0, dtype=out_dtype, device=device)
            self._call_matmul(name, *inputs, out_dtype=out_dtype, out=empty_out)
            self.assertEqual(empty_out, result)

        # Strided mat1 and transposed out= exercise layout handling and CPU upcasting.
        strided_inputs = list(inputs)
        strided_mat1 = torch.empty((*inputs[-2].shape[:-1], inputs[-2].shape[-1] * 2), dtype=dtype, device=device)
        strided_mat1[..., ::2] = inputs[-2]
        strided_inputs[-2] = strided_mat1[..., ::2]
        transposed_out = torch.empty(result.mT.shape, dtype=out_dtype, device=device).mT
        self._call_matmul(name, *strided_inputs, out_dtype=out_dtype, out=transposed_out)
        self.assertEqual(transposed_out, expected)

        # Forward AD: the tangent has out_dtype, like the result. The second case makes only mat2 dual,
        # so the other inputs have zero tangents.
        tangents = [make_tensor(t.shape, dtype=dtype, device=device, low=-2, high=2) for t in inputs]
        for used_tangents in (tangents, [None] * (len(inputs) - 1) + tangents[-1:]):
            with fwAD.dual_level():
                duals = [
                    primal if tangent is None else fwAD.make_dual(primal, tangent)
                    for primal, tangent in zip(inputs, used_tangents)
                ]
                tangent = fwAD.unpack_dual(self._call_matmul(name, *duals, out_dtype=out_dtype)).tangent
            _, expected_tangent = torch.func.jvp(
                partial(self._call_matmul, name),
                tuple(t.to(out_dtype) for t in inputs),
                tuple(
                    (torch.zeros_like(primal) if tangent is None else tangent).to(out_dtype)
                    for primal, tangent in zip(inputs, used_tangents)
                ),
            )
            self.assertEqual(tangent, expected_tangent)

        if name in ("addmm", "baddbmm"):
            # A bias in out_dtype is accepted too, and beta=0 ignores it, NaN included.
            bias, *mats = inputs
            result = self._call_matmul(name, bias.to(out_dtype), *mats, out_dtype=out_dtype)
            self.assertEqual(result, expected)

            nan_bias = torch.full_like(bias, float("nan"))
            result = self._call_matmul(name, nan_bias, *mats, out_dtype=out_dtype, beta=0)
            self.assertEqual(result, self._call_matmul(name, *[t.to(out_dtype) for t in inputs], beta=0))

            # out= may be the bias itself. On CPU the bias may also broadcast (a row, a column or a strided
            # row), or be a broadcast view of out=: out= then grows to the result's shape. CUDA's
            # baddbmm.dtype_out needs a full-size out=.
            make_bias = partial(make_tensor, dtype=out_dtype, device=device, low=-2, high=2)
            full = make_bias(result.shape)
            # (bias, out=) pairs.
            bias_and_outs = [(full, full)]
            if self.device_type == "cpu":
                column_shape = (*result.shape[:-1], 1)
                row, column = make_bias(bias.shape), make_bias(column_shape)
                strided_row = make_bias(2 * result.shape[-1])[::2]
                column_out = make_bias(column_shape)
                bias_and_outs += [
                    (row, row),
                    (column, column),
                    (strided_row, strided_row),
                    (column_out.expand(result.shape), column_out),
                ]
            for bias_in, bias_out in bias_and_outs:
                expected_bias_out = self._call_matmul(name, bias_in, *[t.to(out_dtype) for t in mats])
                with warnings.catch_warnings():
                    # Resizing a non-empty out= warns.
                    warnings.filterwarnings(
                        "ignore",
                        message="An output with one or more elements was resized",
                    )
                    self._call_matmul(name, bias_in, *mats, out_dtype=out_dtype, out=bias_out)
                self.assertEqual(bias_out, expected_bias_out)

    def test_baddbmm_out_dtype_bias_aliases_out(self, device):
        # The bias is a view of out= that copying it into out= would overwrite while reading it.
        batch1 = make_tensor((2, 4, 3), dtype=torch.half, device=device, low=-2, high=2)
        batch2 = make_tensor((2, 3, 4), dtype=torch.half, device=device, low=-2, high=2)
        for make_bias in (lambda out: out.transpose(1, 2), lambda out: out[0].t()):
            out = make_tensor((2, 4, 4), dtype=torch.float32, device=device, low=-2, high=2)
            bias = make_bias(out)
            expected = self._call_matmul("baddbmm", bias.clone(), batch1.float(), batch2.float())
            self._call_matmul("baddbmm", bias, batch1, batch2, out_dtype=torch.float32, out=out)
            self.assertEqual(out, expected)

    @parametrize("name", list(_OUT_DTYPE_SHAPES))
    def test_out_dtype_matmul_errors(self, device, name):
        fp32_inputs = [make_tensor(shape, dtype=torch.float32, device=device) for shape in self._OUT_DTYPE_SHAPES[name]]
        msg = "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs"
        with self.assertRaisesRegex(RuntimeError, msg):
            self._call_matmul(name, *fp32_inputs, out_dtype=torch.bfloat16)

        half_inputs = [t.half() for t in fp32_inputs]
        out = torch.empty_like(self._call_matmul(name, *half_inputs))
        msg = "out_dtype must be the same as the dtype of the provided out tensor"
        with self.assertRaisesRegex(RuntimeError, msg):
            self._call_matmul(name, *half_inputs, out_dtype=torch.float32, out=out)

        if name in ("addmm", "baddbmm"):
            _, *half_mats = half_inputs
            double_bias = fp32_inputs[0].double()
            with self.assertRaisesRegex(RuntimeError, "self dtype must match either out_dtype or"):
                self._call_matmul(name, double_bias, *half_mats, out_dtype=torch.float32)

        if name == "baddbmm":
            # A bias that does not broadcast raises, also with beta=0, which does not read it.
            _, *half_batches = half_inputs
            bad_bias = make_tensor((4,), dtype=torch.float32, device=device)
            with self.assertRaisesRegex(RuntimeError, "must match the existing size"):
                self._call_matmul(name, bad_bias, *half_batches, out_dtype=torch.float32, beta=0)

    @parametrize("name", list(_OUT_DTYPE_SHAPES))
    @dtypes(torch.float64, torch.complex128)
    def test_out_dtype_matmul_gradcheck(self, device, dtype, name):
        inputs = [
            make_tensor(shape, dtype=dtype, device=device, requires_grad=True) for shape in self._OUT_DTYPE_SHAPES[name]
        ]

        def fn(*args):
            return self._call_matmul(name, *args, out_dtype=dtype)

        self.assertTrue(torch.autograd.gradcheck(fn, inputs, check_forward_ad=True))
        self.assertTrue(torch.autograd.gradgradcheck(fn, inputs, check_fwd_over_rev=True))

    @parametrize("name", list(_OUT_DTYPE_SHAPES))
    @dtypes(torch.bfloat16, torch.half)
    def test_out_dtype_matmul_double_backward(self, device, dtype, name):
        if dtype == torch.bfloat16 and self.device_type == "cuda" and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bf16 GEMMs need bfloat16 support")

        # First and second derivatives (create_graph=True) match the regular op on fp32 copies of the inputs.
        inputs = [
            make_tensor(shape, dtype=dtype, device=device, low=-2, high=2, requires_grad=True)
            for shape in self._OUT_DTYPE_SHAPES[name]
        ]
        fp32_inputs = [t.detach().float().requires_grad_() for t in inputs]
        result = self._call_matmul(name, *inputs, out_dtype=torch.float32)
        grad_out = make_tensor(result.shape, dtype=torch.float32, device=device, low=-2, high=2)
        # The loss is linear in the first gradients, so rounding them to dtype doesn't change the second ones.
        # Its weights are dtype values, so the backward through that rounding is exact too.
        loss_weights = [make_tensor(t.shape, dtype=dtype, device=device, low=-2, high=2).float() for t in inputs]

        def first_and_second_grads(args, out):
            first = torch.autograd.grad(out, args, grad_out, create_graph=True)
            loss = sum((grad * weight).sum() for grad, weight in zip(first, loss_weights))
            second = torch.autograd.grad(loss, args, materialize_grads=True)
            return first, second

        first, second = first_and_second_grads(inputs, result)
        expected_first, expected_second = first_and_second_grads(fp32_inputs, self._call_matmul(name, *fp32_inputs))
        self.assertEqual(first, [grad.to(dtype) for grad in expected_first])
        self.assertEqual(second, [grad.to(dtype) for grad in expected_second])

    @skipIfTorchDynamo("grad_dtype not supported in compile")
    @parametrize("name", list(_OUT_DTYPE_SHAPES))
    @dtypes(torch.bfloat16, torch.half)
    def test_out_dtype_matmul_backward_precision(self, device, dtype, name):
        if dtype == torch.bfloat16 and self.device_type == "cuda" and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bf16 GEMMs need bfloat16 support")

        # Backward runs in out_dtype (fp32). The activations share a large mean and the grad sums to
        # zero over tokens, so the weight gradient cancels: rounding the grad to bf16 first would give
        # ~6e-2 relative error.
        tokens, hidden, outputs = 256, 16, 8
        batch = (2,) if name in ("bmm", "baddbmm") else ()
        x = make_tensor(*batch, tokens, hidden, dtype=dtype, device=device, low=19, high=21, requires_grad=True)
        weight = make_tensor(*batch, hidden, outputs, dtype=dtype, device=device, low=-2, high=2, requires_grad=True)
        # Keep the weight gradient in fp32; x.grad uses the default, x's dtype.
        weight.grad_dtype = torch.float32
        has_bias = name in ("addmm", "baddbmm")
        inputs = (x, weight)
        if has_bias:
            # A full-size bias: its gradient is beta * grad_out, kept in fp32 like the weight's.
            bias = make_tensor(*batch, tokens, outputs, dtype=dtype, device=device, low=-2, high=2, requires_grad=True)
            bias.grad_dtype = torch.float32
            inputs = (bias, x, weight)

        grad_out = make_tensor(*batch, tokens, outputs, dtype=torch.float64, device=device, low=-2, high=2)
        grad_out = (grad_out - grad_out.mean(-2, keepdim=True)).float()
        self._call_matmul(name, *inputs, out_dtype=torch.float32).backward(grad_out)

        alpha = 1.7 if has_bias else 1
        expected_weight_grad = alpha * x.double().mT @ grad_out.double()
        self.assertEqual(weight.grad.dtype, torch.float32)
        relative_error = (weight.grad.double() - expected_weight_grad).norm() / expected_weight_grad.norm()
        self.assertLess(relative_error.item(), 1e-4)

        expected_x_grad = alpha * grad_out.double() @ weight.double().mT
        self.assertEqual(x.grad, expected_x_grad.to(dtype))

        if has_bias:
            self.assertEqual(bias.grad, 0.3 * grad_out)

    @unittest.skipIf(not torch._dynamo.is_dynamo_supported(), "requires dynamo")
    @skipIfTorchDynamo("calls torch.compile")
    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "bf16 GEMMs need bfloat16 support")
    @parametrize("name", list(_OUT_DTYPE_SHAPES))
    def test_out_dtype_matmul_compile(self, device, name):
        from torch.testing._internal.inductor_utils import HAS_CPU, HAS_TRITON

        if self.device_type == "cuda" and not HAS_TRITON:
            self.skipTest("Inductor CUDA requires Triton")
        if self.device_type == "cpu" and not HAS_CPU:
            self.skipTest("Inductor CPU requires a working C++ compiler")

        # K = 1 and the 1 x K x 1 shapes hit Inductor's mm/bmm pointwise rewrites.
        for m, k, n in [(4, 1, 3), (1, 8, 1), (5, 7, 3)]:
            shapes = {
                "mm": [(m, k), (k, n)],
                "addmm": [(n,), (m, k), (k, n)],
                "bmm": [(2, m, k), (2, k, n)],
                "baddbmm": [(n,), (2, m, k), (2, k, n)],
            }[name]
            with self.subTest(shapes=shapes):
                torch._dynamo.reset()
                inputs = [
                    make_tensor(shape, dtype=torch.bfloat16, device=device, requires_grad=True) for shape in shapes
                ]

                def fn(*args):
                    return self._call_matmul(name, *args, out_dtype=torch.float32)

                expected = fn(*inputs)
                expected_grads = torch.autograd.grad(expected.sum(), inputs)
                result = torch.compile(fn, backend="inductor", fullgraph=True)(*inputs)
                grads = torch.autograd.grad(result.sum(), inputs)
                self.assertEqual(result, expected)
                self.assertEqual(grads, expected_grads)

    @dtypes(torch.float32, torch.float64)
    def test_strided_mm_bmm(self, device, dtype):
        # Tests strided view case with stride smaller than corresponding dimension size
        x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=dtype, device=device)
        new_shape = [2, 2, 2]
        new_stride = [3, 1, 1]
        sx = torch.as_strided(x, size=new_shape, stride=new_stride)

        torch_fn = lambda x: torch.bmm(x, x)  # noqa: E731
        np_fn = lambda x: np.matmul(x, x)  # noqa: E731
        self.compare_with_numpy(torch_fn, np_fn, sx)

        torch_fn = lambda x: torch.mm(x, x)  # noqa: E731
        self.compare_with_numpy(torch_fn, np_fn, sx[0])

    @precisionOverride({torch.half: 0.05, torch.bfloat16: 0.05})
    @dtypes(*floating_and_complex_types_and(torch.bfloat16, torch.half))
    @tf32_on_and_off(0.05)
    @reduced_f32_on_and_off(0.05)
    def test_bmm(self, device, dtype):
        batch_sizes = [1, 10]
        M, N, O = 23, 15, 12
        numpy_dtype = dtype if dtype != torch.bfloat16 else torch.float32

        def invert_perm(p):
            d = {x: i for i, x in enumerate(p)}
            return (d[0], d[1], d[2])

        def generate_inputs(num_batches):
            # transposed tensors
            for perm1, perm2 in itertools.product(itertools.permutations((0, 1, 2)), repeat=2):
                b1 = make_tensor((num_batches, M, N), dtype=dtype, device=device, low=-0.1, high=0.1)
                b2 = make_tensor((num_batches, N, O), dtype=dtype, device=device, low=-0.1, high=0.1)
                b1 = b1.permute(perm1).contiguous().permute(invert_perm(perm1))
                b2 = b2.permute(perm2).contiguous().permute(invert_perm(perm2))
                yield b1, b2
            # broadcasting tensors
            for b1, b2, b3, b4, b5, b6 in itertools.product((True, False), repeat=6):
                shape1 = (num_batches if b1 else 1, M if b2 else 1, N if b3 else 1)
                shape2 = (num_batches if b4 else 1, N if b5 else 1, O if b6 else 1)
                b1 = make_tensor(shape1, dtype=dtype, device=device, low=-0.1, high=0.1).expand(num_batches, M, N)
                b2 = make_tensor(shape2, dtype=dtype, device=device, low=-0.1, high=0.1).expand(num_batches, N, O)
                yield b1, b2
            # zero-sized tensors
            for z1, z2, z3, z4 in itertools.product((True, False), repeat=4):
                shape1 = (num_batches if z1 else 0, M if z2 else 0, N if z3 else 0)
                shape2 = (num_batches if z1 else 0, N if z3 else 0, O if z4 else 0)
                b1 = torch.randn(shape1, dtype=dtype, device=device)
                b2 = torch.randn(shape2, dtype=dtype, device=device)
                yield b1, b2

        for num_batches in batch_sizes:
            for (b1, b2), perm3 in itertools.product(generate_inputs(num_batches), itertools.permutations((0, 1, 2))):
                res1 = torch.bmm(b1, b2)
                res2 = torch.full((num_batches, M, O), math.nan, dtype=dtype, device=device) \
                    .permute(perm3).contiguous().permute(invert_perm(perm3))
                torch.bmm(b1, b2, out=res2)
                expect = torch.from_numpy(
                    b1.to(numpy_dtype).cpu().numpy() @ b2.to(numpy_dtype).cpu().numpy()).to(device=device, dtype=dtype)
                self.assertEqual(expect, res1)
                self.assertEqual(expect, res2)

                if self.device_type != 'cpu':
                    self.assertRaises(RuntimeError, lambda: torch.bmm(b1, b2.cpu()))
                    self.assertRaises(RuntimeError, lambda: torch.bmm(b1.cpu(), b2))
                    self.assertRaises(RuntimeError, lambda: torch.bmm(b1, b2, out=res2.cpu()))

    def _test_addbmm_baddbmm(self, func, b1, b2, ref, out_tensor):
        getattr(out_tensor, func + "_")(b1, b2)
        self.assertEqual(out_tensor, ref)
        res3 = out_tensor.clone()

        with self.assertWarnsOnceRegex(
                UserWarning, f"This overload of {func}_ is deprecated"):
            getattr(out_tensor, func + "_")(1, b1, b2)
        self.assertEqual(out_tensor, ref * 2)
        getattr(res3, func + "_")(b1, b2, beta=1)
        self.assertEqual(out_tensor, res3)

        with self.assertWarnsOnceRegex(
                UserWarning, f"This overload of {func}_ is deprecated"):
            getattr(out_tensor, func + "_")(1., .5, b1, b2)
        self.assertEqual(out_tensor, ref * 2.5)
        getattr(res3, func + "_")(b1, b2, beta=1., alpha=.5)
        self.assertEqual(out_tensor, res3)

        with self.assertWarnsOnceRegex(
                UserWarning, f"This overload of {func} is deprecated"):
            self.assertEqual(out_tensor, getattr(torch, func)(1, out_tensor, 0, b1, b2))

        res4 = getattr(torch, func)(out_tensor, b1, b2, beta=1, alpha=.5)
        self.assertEqual(res4, ref * 3)

        nan = torch.full_like(out_tensor, math.nan)
        res5 = getattr(torch, func)(nan, b1, b2, beta=0, alpha=1)
        self.assertEqual(res5, ref)

        if b1.is_complex():
            res6 = getattr(torch, func)(out_tensor, b1, b2, beta=.1j, alpha=.5j)
            self.assertEqual(res6, out_tensor * .1j + .5j * ref)
        else:
            res6 = getattr(torch, func)(out_tensor, b1, b2, beta=.1, alpha=.5)
            self.assertEqual(res6, out_tensor * .1 + .5 * ref)

        res7 = torch.full_like(out_tensor, math.nan)
        getattr(torch, func)(nan, b1, b2, beta=0, out=res7)
        self.assertEqual(res7, ref)

    @precisionOverride({torch.half: 0.05, torch.bfloat16: 0.05})
    @dtypes(*floating_and_complex_types_and(torch.bfloat16, torch.half))
    @tf32_on_and_off(0.05)
    @reduced_f32_on_and_off(0.05)
    def test_addbmm(self, device, dtype):
        num_batches = 2
        M, N, O = 16, 17, 18

        if dtype == torch.bfloat16:
            if self.device_type == 'cpu':
                self.precision = 1  # 43 vs 43.75

        def invert_perm(p):
            d = {x: i for i, x in enumerate(p)}
            return (d[0], d[1], d[2])

        def generate_tensor():
            numpy_dtype = dtype if dtype != torch.bfloat16 else torch.float32
            # transposed tensors
            for perm1, perm2 in itertools.product(itertools.permutations((0, 1, 2)), repeat=2):
                for perm3 in itertools.permutations((0, 1)):
                    b1 = make_tensor((num_batches, M, N), dtype=dtype, device=device, low=-1, high=1) * 0.1
                    b2 = make_tensor((num_batches, N, O), dtype=dtype, device=device, low=-1, high=1) * 0.1
                    b1 = b1.permute(perm1).contiguous().permute(invert_perm(perm1))
                    b2 = b2.permute(perm2).contiguous().permute(invert_perm(perm2))
                    ref = torch.from_numpy(
                        b1.to(numpy_dtype).cpu().numpy() @ b2.to(numpy_dtype).cpu().numpy()
                    ).to(device=device, dtype=dtype).sum(0)
                    out_tensor = torch.zeros_like(ref).permute(perm3).contiguous().permute(perm3)
                    yield b1, b2, ref, out_tensor
            # broadcasting tensors
            for s1, s2, s3, s4, s5, s6 in itertools.product((True, False), repeat=6):
                shape1 = (num_batches if s1 else 1, M if s2 else 1, N if s3 else 1)
                shape2 = (num_batches if s4 else 1, N if s5 else 1, O if s6 else 1)
                b1 = make_tensor(shape1, dtype=dtype, device=device, low=-1, high=1).expand(num_batches, M, N) * 0.1
                b2 = make_tensor(shape2, dtype=dtype, device=device, low=-1, high=1).expand(num_batches, N, O) * 0.1
                ref = torch.from_numpy(
                    b1.to(numpy_dtype).cpu().numpy() @ b2.to(numpy_dtype).cpu().numpy()
                ).to(device=device, dtype=dtype).sum(0)
                out_tensor = torch.zeros_like(ref)
                yield b1, b2, ref, out_tensor
            # zero-sized tensors
            for z1, z2, z3, z4 in itertools.product((True, False), repeat=4):
                shape1 = (num_batches if z1 else 0, M if z2 else 0, N if z3 else 0)
                shape2 = (num_batches if z1 else 0, N if z3 else 0, O if z4 else 0)
                b1 = make_tensor(shape1, dtype=dtype, device=device, low=-1, high=1) * 0.1
                b2 = make_tensor(shape2, dtype=dtype, device=device, low=-1, high=1) * 0.1
                ref = torch.from_numpy(
                    b1.to(numpy_dtype).cpu().numpy() @ b2.to(numpy_dtype).cpu().numpy()
                ).to(device=device, dtype=dtype).sum(0)
                out_tensor = torch.zeros_like(ref)
                yield b1, b2, ref, out_tensor

        for b1, b2, ref, out_tensor in generate_tensor():
            self._test_addbmm_baddbmm("addbmm", b1, b2, ref, out_tensor)

    @precisionOverride({torch.half: 0.1, torch.bfloat16: 0.5})
    @dtypes(*floating_and_complex_types_and(torch.bfloat16, torch.half))
    @tf32_on_and_off(0.05)
    @reduced_f32_on_and_off(0.1)
    def test_baddbmm(self, device, dtype):
        num_batches = 10
        M, N, O = 12, 8, 50


        def invert_perm(p):
            d = {x: i for i, x in enumerate(p)}
            return (d[0], d[1], d[2])

        def generate_tensor():
            numpy_dtype = dtype if dtype not in [torch.bfloat16, torch.half] else torch.float32
            # transposed tensors
            for perm1, perm2, perm3 in itertools.product(itertools.permutations((0, 1, 2)), repeat=3):
                b1 = make_tensor((num_batches, M, N), dtype=dtype, device=device, low=-1, high=1)
                b2 = make_tensor((num_batches, N, O), dtype=dtype, device=device, low=-1, high=1)
                b1 = b1.permute(perm1).contiguous().permute(invert_perm(perm1))
                b2 = b2.permute(perm2).contiguous().permute(invert_perm(perm2))
                ref = torch.from_numpy(
                    b1.to(numpy_dtype).cpu().numpy() @ b2.to(numpy_dtype).cpu().numpy()).to(device=device, dtype=dtype)
                out_tensor = torch.zeros_like(ref)
                out_tensor = out_tensor.permute(perm3).contiguous().permute(invert_perm(perm3))
                yield b1, b2, ref, out_tensor
            # broadcasting tensors
            for s1, s2, s3, s4, s5, s6 in itertools.product((True, False), repeat=6):
                shape1 = (num_batches if s1 else 1, M if s2 else 1, N if s3 else 1)
                shape2 = (num_batches if s4 else 1, N if s5 else 1, O if s6 else 1)
                b1 = make_tensor(shape1, dtype=dtype, device=device, low=-1, high=1).expand(num_batches, M, N)
                b2 = make_tensor(shape2, dtype=dtype, device=device, low=-1, high=1).expand(num_batches, N, O)
                ref = torch.from_numpy(
                    b1.to(numpy_dtype).cpu().numpy() @ b2.to(numpy_dtype).cpu().numpy()).to(device=device, dtype=dtype)
                out_tensor = torch.zeros_like(ref)
                yield b1, b2, ref, out_tensor
            # zero-sized tensors
            for z1, z2, z3, z4 in itertools.product((True, False), repeat=4):
                shape1 = (num_batches if z1 else 0, M if z2 else 0, N if z3 else 0)
                shape2 = (num_batches if z1 else 0, N if z3 else 0, O if z4 else 0)
                b1 = make_tensor(shape1, dtype=dtype, device=device, low=-2, high=2)
                b2 = make_tensor(shape2, dtype=dtype, device=device, low=-2, high=2)
                ref = torch.from_numpy(
                    b1.to(numpy_dtype).cpu().numpy() @ b2.to(numpy_dtype).cpu().numpy()).to(device=device, dtype=dtype)
                out_tensor = torch.zeros_like(ref)
                yield b1, b2, ref, out_tensor

        for b1, b2, ref, out_tensor in generate_tensor():
            self._test_addbmm_baddbmm("baddbmm", b1, b2, ref, out_tensor)

    @precisionOverride({torch.float32: 5e-3, torch.complex64: 1e-3})
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_pinverse(self, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_arg = partial(make_fullrank, device=device, dtype=dtype)

        def run_test(M):
            # Testing against definition for pseudo-inverses
            MPI = torch.pinverse(M)
            MPI_ = MPI.cpu().numpy()
            M_ = M.cpu().numpy()
            if M.numel() > 0:
                self.assertEqual(M_, np.matmul(np.matmul(M_, MPI_), M_))
                self.assertEqual(MPI_, np.matmul(np.matmul(MPI_, M_), MPI_))
                self.assertEqual(np.matmul(M_, MPI_), np.matmul(M_, MPI_).swapaxes(-2, -1).conj())
                self.assertEqual(np.matmul(MPI_, M_), np.matmul(MPI_, M_).swapaxes(-2, -1).conj())
            else:
                self.assertEqual(M.shape, MPI.shape[:-2] + (MPI.shape[-1], MPI.shape[-2]))
        for sizes in [(5, 5), (3, 5, 5), (3, 7, 5, 5),  # square matrices
                      (3, 2), (5, 3, 2), (7, 5, 3, 2),  # fat matrices
                      (2, 3), (5, 2, 3), (7, 5, 2, 3),  # thin matrices
                      (0, 0), (0, 2), (2, 0), (3, 0, 0), (0, 3, 0), (0, 0, 3)]:  # zero numel matrices
            M = torch.randn(*sizes, dtype=dtype, device=device)
            run_test(M)

        # Test inverse and pseudo-inverse for invertible matrix
        for sizes in [(5, 5), (3, 5, 5), (3, 7, 5, 5)]:
            matsize = sizes[-1]
            batchdims = sizes[:-2]
            M = make_arg(*batchdims, matsize, matsize)
            self.assertEqual(torch.eye(matsize, dtype=dtype, device=device).expand(sizes), M.pinverse().matmul(M),
                             atol=1e-7, rtol=0, msg='pseudo-inverse for invertible matrix')

    @skipCPUIfNoLapack
    @dtypes(torch.double, torch.cdouble)
    def test_matrix_power_non_negative(self, device, dtype):
        def check(*size):
            t = make_tensor(size, dtype=dtype, device=device)
            for n in range(8):
                res = torch.linalg.matrix_power(t, n)
                ref = np.linalg.matrix_power(t.cpu().numpy(), n)
                self.assertEqual(res.cpu(), torch.from_numpy(ref))

        check(0, 0)
        check(1, 1)
        check(5, 5)
        check(0, 3, 3)
        check(2, 3, 3)

    @skipCPUIfNoLapack
    @dtypes(torch.double, torch.cdouble)
    def test_matrix_power_negative(self, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_arg = partial(make_fullrank, device=device, dtype=dtype)

        def check(*size):
            t = make_arg(*size)
            for n in range(-7, 0):
                res = torch.linalg.matrix_power(t, n)
                ref = np.linalg.matrix_power(t.cpu().numpy(), n)
                self.assertEqual(res.cpu(), torch.from_numpy(ref))

        check(0, 0)
        check(5, 5)
        check(2, 0, 0)
        check(0, 3, 3)
        check(2, 3, 3)
        check(2, 3, 5, 5)

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.complex64)
    def test_linalg_matrix_exp_utils(self, device, dtype):
        # test linear combination
        def run_test(coeff_shape, data_shape):
            coeffs = torch.rand(*coeff_shape, device=device, dtype=torch.float)
            x = torch.rand(coeff_shape[1], *data_shape, device=device, dtype=dtype)

            res1 = torch._compute_linear_combination(x, coeffs)
            res2 = (x.unsqueeze(0) * coeffs.view(*coeff_shape, *([1] * len(data_shape)))).sum(1)
            self.assertEqual(res1, res2, atol=1e-5, rtol=0.0)

            # check `out=` version
            res3 = torch.zeros(coeff_shape[0], *data_shape, device=device, dtype=dtype)
            torch._compute_linear_combination(x, coeffs, out=res3)
            self.assertEqual(res1, res3, atol=1e-5, rtol=0.0)

            res4 = torch.ones(coeff_shape[0], *data_shape, device=device, dtype=dtype)
            torch._compute_linear_combination(x, coeffs, out=res4)
            self.assertEqual(res1, res4 - 1.0, atol=1e-5, rtol=0.0)

            res5 = torch.ones(coeff_shape[0], *data_shape, device=device, dtype=dtype)
            res5_clone = res5.clone()
            torch._compute_linear_combination(x, coeffs, out=res5)
            self.assertEqual(res1, res5 - res5_clone, atol=1e-5, rtol=0.0)

        run_test([1, 3], [2, 2])
        run_test([3, 1], [2, 2])
        run_test([1, 10], [10, 10])
        run_test([10, 1], [10, 10])
        run_test([5, 3], [2, 2])
        run_test([5, 3], [100, 100])
        run_test([3, 4], [3, 3, 3])
        run_test([3, 4], [3, 3, 3, 3])

        # Regression test for https://github.com/pytorch/pytorch/issues/94124
        with self.assertRaises(RuntimeError):
            x = torch.rand([], device=device, dtype=dtype)
            coeffs = torch.rand([2, 2], device=device, dtype=dtype)
            res = torch._compute_linear_combination(x, coeffs)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.complex64)
    def test_linalg_matrix_exp_no_warnings(self, device, dtype):
        # this tests https://github.com/pytorch/pytorch/issues/80948
        with freeze_rng_state():
            torch.manual_seed(42)
            tens = 0.5 * torch.randn(10, 3, 3, dtype=dtype, device=device)
            tens = (0.5 * (tens.transpose(-1, -2) + tens))
            with warnings.catch_warnings(record=True) as w:
                tens.imag = torch.matrix_exp(tens.imag)
                w = [item for item in w if "Aten Op fallback" not in str(item.message)]
                self.assertFalse(len(w))

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_matrix_sqrth(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        for n, batch in itertools.product([0, 1, 5], [(), (3,), (2, 2)]):
            a = random_hermitian_pd_matrix(n, *batch, dtype=dtype, device=device)
            x = torch.linalg.matrix_sqrth(a)
            self.assertEqual(x, x.mH)
            self.assertEqual(x @ x, a, atol=2e-4, rtol=2e-4)

    @skipCPUIfNoLapack
    @dtypes(torch.double, torch.cdouble)
    def test_linalg_matrix_sqrth_autograd(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        # matrix_sqrth reads one triangle and assumes the input is Hermitian, so keep
        # the gradcheck input Hermitian via a + a.mH (which stays positive-definite).
        def f(a):
            return torch.linalg.matrix_sqrth(a + a.mH)

        a = random_hermitian_pd_matrix(4, dtype=dtype, device=device).requires_grad_(True)
        # check_undefined_grad=False: compiled autograd (dynamo_wrapped) traces the
        # backward with grad defined, so the None-cotangent probe hits a baked-in formula.
        self.assertTrue(torch.autograd.gradcheck(f, (a,), check_undefined_grad=False))
        self.assertTrue(torch.autograd.gradgradcheck(f, (a,), check_undefined_grad=False))

    @skipCPUIfNoLapack
    @dtypes(torch.double, torch.cdouble)
    def test_linalg_matrix_sqrth_grad_stable_at_degeneracy(self, device, dtype):
        # The Daleckii-Krein backward divides by sqrt(l_i) + sqrt(l_j) (a sum), so it
        # stays finite at repeated eigenvalues, where differentiating through eigh
        # (which divides by l_i - l_j) would blow up.
        n = 5
        q, _ = torch.linalg.qr(torch.randn(n, n, dtype=dtype, device=device))
        evals = torch.tensor([2.0, 2.0, 2.0, 5.0, 7.0], dtype=q.real.dtype, device=device)
        a = (q * evals.to(dtype)) @ q.mH
        a = (0.5 * (a + a.mH)).detach().requires_grad_(True)
        x = torch.linalg.matrix_sqrth(a)
        # An asymmetric upstream cotangent exercises the off-diagonal Loewner terms.
        x.backward(torch.randn(n, n, dtype=dtype, device=device))
        self.assertTrue(torch.isfinite(a.grad).all())

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.cfloat)
    def test_linalg_matrix_sqrth_errors(self, device, dtype):
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.linalg.matrix_sqrth(torch.randn(2, 3, device=device, dtype=dtype))

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_matrix_sqrth_psd_boundary(self, device, dtype):
        # A singular PSD input (a zero eigenvalue) is accepted: the roundoff clamp
        # keeps the result finite and X @ X reproduces A.
        a = torch.diag(torch.tensor([0.0, 4.0], device=device)).to(dtype)
        x = torch.linalg.matrix_sqrth(a)
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(x @ x, a, atol=2e-4, rtol=2e-4)

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.complex64, torch.complex128)
    def test_linalg_matrix_exp_boundary_cases(self, device, dtype):
        expm = torch.linalg.matrix_exp

        with self.assertRaisesRegex(RuntimeError, "Expected a floating point or complex tensor"):
            expm(torch.randn(3, 3).type(torch.int))

        with self.assertRaisesRegex(RuntimeError, "must have at least 2 dimensions"):
            expm(torch.randn(3))

        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            expm(torch.randn(3, 2, 1))

        # check 1x1 matrices
        x = torch.randn(3, 3, 1, 1)
        self.assertEqual(expm(x), x.exp())

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.complex64, torch.complex128)
    def test_matrix_exp_backward_input_validation(self, device, dtype):

        scalar_tensor = torch.tensor(1.0, dtype=dtype, device=device)
        grad_1d = torch.randn(1, dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "must have at least 2 dimensions"):
            torch.ops.aten.matrix_exp_backward(scalar_tensor, grad_1d)

        non_square = torch.randn(2, 3, dtype=dtype, device=device)
        grad_non_square = torch.randn(2, 3, dtype=dtype, device=device)
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.ops.aten.matrix_exp_backward(non_square, grad_non_square)

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.complex64, torch.complex128)
    def test_linalg_matrix_exp_perverse_nan_values(self, device, dtype):
        expm = torch.linalg.matrix_exp

        def with_nan(x):
            x[0, 0, 0] = torch.nan
            return x

        # Check small batches
        x = with_nan(torch.randn(1, 1, 1))
        self.assertTrue(torch.isnan(expm(x)).any())
        x = with_nan(torch.randn(1, 2, 2))
        for v in [1, 2, 3, 4, 5, 6, 7, 8, 9, 100, 1000]:
            self.assertTrue(torch.isnan(expm(x / v)).any())

        # Check large batches
        x = with_nan(torch.randn(2, 2, 2))
        self.assertTrue(torch.isnan(expm(x)).any())
        x = with_nan(torch.randn(4096, 2, 2))
        self.assertTrue(torch.isnan(expm(x)).any())

    @slowTest
    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_matrix_exp_analytic(self, device, dtype):
        expm = torch.linalg.matrix_exp
        # check zero matrix
        x = torch.zeros(20, 20, dtype=dtype, device=device)
        self.assertTrue((expm(x) == torch.eye(20, 20, dtype=dtype, device=device)).all().item())

        def normalize_to_1_operator_norm(sample, desired_norm):
            sample_norm, _ = sample.abs().sum(-2).max(-1)
            sample_to_1_norm = sample / sample_norm.unsqueeze(-1).unsqueeze(-1)
            return sample_to_1_norm * desired_norm

        def gen_good_cond_number_matrices(*n):
            """
            Generates a diagonally-domimant matrix
            with the eigenvalues centered at 1
            and the radii at most (n[-1] - 1) / (n[-2] ** 2)
            """
            identity = torch.eye(n[-2], n[-1], dtype=dtype, device=device).expand(*n)
            x = torch.rand(*n, dtype=dtype, device=device) / (n[-1] ** 2)
            x = (x - x * identity) + identity
            return x

        def run_test(*n):
            if dtype == torch.float:
                thetas = [
                    1.192092800768788e-07,  # deg 1
                    5.978858893805233e-04,  # deg 2
                    5.116619363445086e-02,  # deg 4
                    5.800524627688768e-01,  # deg 8
                    1.461661507209034e+00,  # deg 12
                    3.010066362817634e+00   # deg 18
                ]
            else:  # if torch.double
                thetas = [
                    2.220446049250313e-16,  # deg 1
                    2.580956802971767e-08,  # deg 2
                    3.397168839976962e-04,  # deg 4
                    4.991228871115323e-02,  # deg 8
                    2.996158913811580e-01,  # deg 12
                    1.090863719290036e+00   # deg 18
                ]

            # generate input
            q = gen_good_cond_number_matrices(*n)
            q_ = q.cpu().numpy()
            qinv = torch.inverse(q)
            qinv_ = qinv.cpu().numpy()
            d = torch.randn(n[:-1], dtype=dtype, device=device)
            x = torch.from_numpy(
                np.matmul(q_, np.matmul(torch.diag_embed(d).cpu().numpy(), qinv_))).to(device)
            x_norm, _ = x.abs().sum(-2).max(-1)

            # test simple analytic whatever norm generated
            mexp = expm(x)
            mexp_analytic = np.matmul(
                q_,
                np.matmul(
                    torch.diag_embed(d.exp()).cpu().numpy(),
                    qinv_
                )
            )
            self.assertEqual(mexp, mexp_analytic, atol=1e-3, rtol=0.0)

            # generate norms to test different degree expansions
            sample_norms = []
            for i in range(len(thetas) - 1):
                sample_norms.append(0.5 * (thetas[i] + thetas[i + 1]))
            sample_norms = [thetas[0] / 2] + sample_norms + [thetas[-1] * 2]

            # matrices to equal norm
            for sample_norm in sample_norms:
                x_normalized = normalize_to_1_operator_norm(x, sample_norm)

                mexp = expm(x_normalized)
                mexp_analytic = np.matmul(
                    q_,
                    np.matmul(
                        torch.diag_embed((d / x_norm.unsqueeze(-1) * sample_norm).exp()).cpu().numpy(),
                        qinv_
                    )
                )
                self.assertEqual(mexp, mexp_analytic, atol=1e-3, rtol=0.0)

        # single matrix
        run_test(2, 2)
        run_test(3, 3)
        run_test(4, 4)
        run_test(5, 5)
        run_test(100, 100)
        run_test(200, 200)

        # small batch of matrices
        run_test(3, 2, 2)
        run_test(3, 3, 3)
        run_test(3, 4, 4)
        run_test(3, 5, 5)
        run_test(3, 100, 100)
        run_test(3, 200, 200)

        # large batch of matrices
        run_test(3, 3, 2, 2)
        run_test(3, 3, 3, 3)
        run_test(3, 3, 4, 4)
        run_test(3, 3, 5, 5)
        run_test(3, 3, 100, 100)
        run_test(3, 3, 200, 200)

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_matrix_exp_small_rotation(self, device, dtype):
        # Regression test for https://github.com/pytorch/pytorch/issues/196592
        single = dtype in (torch.float, torch.cfloat)
        theta, scale = (0.5, 0.01) if single else (0.04, 0.001)
        forward_atol = 3e-7 if single else 2e-15
        backward_atol = 3e-9 if single else 2e-17

        a = torch.tensor([[0, -theta], [theta, 0]], device=device, dtype=dtype)
        c, s = math.cos(theta), math.sin(theta)

        expected = torch.tensor(
            [[c, -s], [s, c]],
            device=device,
            dtype=dtype,
        )

        # For G = scale I, L_exp(A^H, G) = scale exp(A^H).
        g = scale * torch.eye(2, device=device, dtype=dtype)
        expected_grad = scale * torch.tensor(
            [[c, s], [-s, c]],
            device=device,
            dtype=dtype,
        )

        for batch_shape in ((), (1,), (2,), (1, 2)):
            x = a.expand(*batch_shape, 2, 2)
            self.assertEqual(
                torch.linalg.matrix_exp(x),
                expected.expand_as(x),
                atol=forward_atol,
                rtol=0,
            )

            x = x.requires_grad_()
            (actual_grad,) = torch.autograd.grad(
                torch.linalg.matrix_exp(x),
                x,
                g.expand_as(x),
            )
            self.assertEqual(
                actual_grad,
                expected_grad.expand_as(x),
                atol=backward_atol,
                rtol=0,
            )

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double)
    def test_linalg_matrix_exp_batch(self, device, dtype):

        def run_test(*n):
            tensors_batch = torch.zeros(n, dtype=dtype, device=device)
            tensors_batch = tensors_batch.view(-1, n[-2], n[-1])

            num_matrices = tensors_batch.size(0)
            tensors_list = []
            for _ in range(num_matrices):
                tensors_list.append(torch.randn(n[-2], n[-1], dtype=dtype, device=device))

            for i in range(num_matrices):
                tensors_batch[i, ...] = tensors_list[i]

            tensors_exp_map = (torch.linalg.matrix_exp(x) for x in tensors_list)
            tensors_exp_batch = torch.linalg.matrix_exp(tensors_batch)

            for i, tensor_exp in enumerate(tensors_exp_map):
                self.assertEqual(tensors_exp_batch[i, ...], tensor_exp)

        # small batch of matrices
        run_test(3, 2, 2)
        run_test(3, 3, 3)
        run_test(3, 4, 4)
        run_test(3, 5, 5)

        # large batch of matrices
        run_test(3, 3, 2, 2)
        run_test(3, 3, 3, 3)
        run_test(3, 3, 4, 4)
        run_test(3, 3, 5, 5)

    @skipCPUIfNoLapack
    @dtypes(torch.float, torch.double, torch.cfloat, torch.cdouble)
    def test_linalg_matrix_exp_compare_with_taylor(self, device, dtype):

        def normalize_to_1_operator_norm(sample, desired_norm):
            sample_norm, _ = sample.abs().sum(-2).max(-1)
            sample_to_1_norm = sample / sample_norm.unsqueeze(-1).unsqueeze(-1)
            return sample_to_1_norm * desired_norm

        def gen_good_cond_number_matrices(*n):
            """
            Generates a diagonally-domimant matrix
            with the eigenvalues centered at 1
            and the radii at most (n[-1] - 1) / (n[-2] ** 2)
            """
            identity = torch.eye(n[-2], n[-1], dtype=dtype, device=device).expand(*n)
            x = torch.rand(*n, dtype=dtype, device=device) / (n[-1] ** 2)
            x = (x - x * identity) + identity
            return x

        def get_taylor_approximation(a, deg):
            a_ = a.cpu().numpy()
            identity = torch.eye(a.size(-2), a.size(-1), dtype=dtype, device=device).expand_as(a)
            res = identity.cpu().numpy()
            taylor_term = identity.cpu().numpy()

            for i in range(1, deg + 1):
                taylor_term = np.matmul(a_, taylor_term) / i
                res = res + taylor_term

            return res

        def scale_square(a, deg):
            if a.abs().pow(2).sum().sqrt() < 1.0:
                return get_taylor_approximation(a, 12)
            else:
                s = int(torch.log2(a.abs().pow(2).sum().sqrt()).ceil().item())
                b = a / (2 ** s)
                b = get_taylor_approximation(b, 18)
                for _ in range(s):
                    b = np.matmul(b, b)
                return torch.from_numpy(b).to(a.device)

        def run_test(*n):
            degs = [1, 2, 4, 8, 12, 18]
            if dtype == torch.float:
                thetas = [
                    1.192092800768788e-07,  # deg 1
                    5.978858893805233e-04,  # deg 2
                    5.116619363445086e-02,  # deg 4
                    5.800524627688768e-01,  # deg 8
                    1.461661507209034e+00,  # deg 12
                    3.010066362817634e+00   # deg 18
                ]
            else:  # if torch.double
                thetas = [
                    2.220446049250313e-16,  # deg 1
                    2.580956802971767e-08,  # deg 2
                    3.397168839976962e-04,  # deg 4
                    4.991228871115323e-02,  # deg 8
                    2.996158913811580e-01,  # deg 12
                    1.090863719290036e+00   # deg 18
                ]

            # generate norms to test different degree expansions
            sample_norms = []
            for i in range(len(thetas) - 1):
                sample_norms.append(0.5 * (thetas[i] + thetas[i + 1]))
            sample_norms = [thetas[0] / 2] + sample_norms + [thetas[-1] * 2]
            degs = [degs[0]] + degs

            for sample_norm, deg in zip(sample_norms, degs):
                x = gen_good_cond_number_matrices(*n)
                x = normalize_to_1_operator_norm(x, sample_norm)

                mexp = torch.linalg.matrix_exp(x)
                mexp_taylor = scale_square(x, deg)

                self.assertEqual(mexp, mexp_taylor, atol=1e-2, rtol=0.0)

        # single matrix
        run_test(2, 2)
        run_test(3, 3)
        run_test(4, 4)
        run_test(5, 5)

        # small batch of matrices
        run_test(3, 2, 2)
        run_test(3, 3, 3)
        run_test(3, 4, 4)
        run_test(3, 5, 5)

        # large batch of matrices
        run_test(3, 3, 2, 2)
        run_test(3, 3, 3, 3)
        run_test(3, 3, 4, 4)
        run_test(3, 3, 5, 5)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_slogdet(self, device, dtype):
        from torch.testing._internal.common_utils import (random_hermitian_matrix, random_hermitian_psd_matrix,
                                                          random_hermitian_pd_matrix, random_square_matrix_of_rank)

        # mat_chars denotes matrix characteristics
        # possible values are: hermitian, hermitian_psd, hermitian_pd, singular, non_singular
        def run_test(matsize, batchdims, mat_chars):
            num_matrices = np.prod(batchdims)
            list_of_matrices = []
            if num_matrices != 0:
                for idx in range(num_matrices):
                    mat_type = idx % len(mat_chars)
                    if mat_chars[mat_type] == 'hermitian':
                        list_of_matrices.append(random_hermitian_matrix(matsize, dtype=dtype, device=device))
                    elif mat_chars[mat_type] == 'hermitian_psd':
                        list_of_matrices.append(random_hermitian_psd_matrix(matsize, dtype=dtype, device=device))
                    elif mat_chars[mat_type] == 'hermitian_pd':
                        list_of_matrices.append(random_hermitian_pd_matrix(matsize, dtype=dtype, device=device))
                    elif mat_chars[mat_type] == 'singular':
                        list_of_matrices.append(torch.ones(matsize, matsize, dtype=dtype, device=device))
                    elif mat_chars[mat_type] == 'non_singular':
                        list_of_matrices.append(random_square_matrix_of_rank(matsize, matsize, dtype=dtype, device=device))
                full_tensor = torch.stack(list_of_matrices, dim=0).reshape(batchdims + (matsize, matsize))
            else:
                full_tensor = torch.randn(*batchdims, matsize, matsize, dtype=dtype, device=device)

            actual_value = torch.linalg.slogdet(full_tensor)
            expected_value = np.linalg.slogdet(full_tensor.cpu().numpy())
            self.assertEqual(expected_value[0], actual_value[0], atol=self.precision, rtol=self.precision)
            self.assertEqual(expected_value[1], actual_value[1], atol=self.precision, rtol=self.precision)

            # test out=variant
            sign_out = torch.empty_like(actual_value[0])
            logabsdet_out = torch.empty_like(actual_value[1])
            ans = torch.linalg.slogdet(full_tensor, out=(sign_out, logabsdet_out))
            self.assertEqual(ans[0], sign_out)
            self.assertEqual(ans[1], logabsdet_out)
            self.assertEqual(sign_out, actual_value[0])
            self.assertEqual(logabsdet_out, actual_value[1])

        for matsize, batchdims in itertools.product([0, 3, 5], [(0,), (3,), (5, 3)]):
            run_test(matsize, batchdims, mat_chars=['hermitian_pd'])
            run_test(matsize, batchdims, mat_chars=['singular'])
            run_test(matsize, batchdims, mat_chars=['non_singular'])
            run_test(matsize, batchdims, mat_chars=['hermitian', 'hermitian_pd', 'hermitian_psd'])
            run_test(matsize, batchdims, mat_chars=['singular', 'non_singular'])

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_slogdet_errors_and_warnings(self, device, dtype):
        # slogdet requires the input to be a square matrix or batch of square matrices
        a = torch.randn(2, 3, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, r'must be batches of square matrices'):
            torch.linalg.slogdet(a)

        # slogdet requires the input to be at least 2 dimensional tensor
        a = torch.randn(2, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, r'must have at least 2 dimensions'):
            torch.linalg.slogdet(a)

        a = torch.randn(2, 2, device=device, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, r'Low precision dtypes not supported'):
            torch.linalg.slogdet(a)

        # if non-empty out tensor with wrong shape is passed a warning is given
        a = torch.randn(2, 3, 3, device=device, dtype=dtype)
        sign_out = torch.empty(1, device=device, dtype=dtype)
        real_dtype = a.real.dtype if dtype.is_complex else dtype
        logabsdet_out = torch.empty(1, device=device, dtype=real_dtype)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.linalg.slogdet(a, out=(sign_out, logabsdet_out))
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            sign_out = torch.empty(0, device=wrong_device, dtype=dtype)
            logabsdet_out = torch.empty(0, device=wrong_device, dtype=real_dtype)
            with self.assertRaisesRegex(RuntimeError, "tensors to be on the same device"):
                torch.linalg.slogdet(a, out=(sign_out, logabsdet_out))

    # FIXME One of the backends of lu_factor fails in windows. I haven't investigated which or why
    # https://github.com/pytorch/pytorch/issues/75225
    @unittest.skipIf(IS_WINDOWS, "Skipped on Windows!")
    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_det_logdet_slogdet(self, device, dtype):
        def reference_slogdet(M):
            sdet, logabsdet = np.linalg.slogdet(M.detach().cpu().numpy())
            return M.new_tensor(sdet), M.new_tensor(logabsdet)

        def test_single_det(M, target, desc):
            target_sdet, target_logabsdet = target

            det = M.det()
            logdet = M.logdet()
            sdet, logabsdet = M.slogdet()
            linalg_sdet, linalg_logabsdet = torch.linalg.slogdet(M)

            # Test det
            self.assertEqual(det, target_sdet * target_logabsdet.exp(),
                             atol=1e-6, rtol=0, msg=lambda msg: f'{msg}\n{desc} (det)')

            # Test slogdet
            # Compare the overall value rather than individual parts because of
            # precision issues when det is near zero.
            self.assertEqual(sdet * logabsdet.exp(), target_sdet * target_logabsdet.exp(),
                             atol=1e-6, rtol=0, msg=lambda msg: f'{msg}\n{desc} (slogdet)')
            self.assertEqual(linalg_sdet * linalg_logabsdet.exp(), target_sdet * target_logabsdet.exp(),
                             atol=1e-6, rtol=0, msg=lambda msg: f'{msg}\n{desc} (linalg_slogdet)')

            # Test logdet
            # Compare logdet against our own pytorch slogdet because they should
            # be consistent, while it may behave slightly differently with other
            # slogdet implementations when det is near zero due to precision
            # issues.
            if sdet.item() < 0:
                self.assertTrue(logdet.item() != logdet.item(), lambda msg: f'{msg}\n{desc} (logdet negative case)')
            else:
                self.assertEqual(logdet.exp(), target_logabsdet.exp(),
                                 atol=1e-6, rtol=0, msg=lambda msg: f'{msg}\n{desc} (logdet non-negative case)')

        eye = torch.eye(5, dtype=dtype, device=device)
        test_single_det(eye, (torch.ones((), dtype=dtype, device=device), torch.zeros((), dtype=dtype, device=device)), 'identity')
        # Testing bug in #34061 (https://github.com/pytorch/pytorch/issues/34061)
        for n in range(250, 551, 100):
            mat = torch.randn(n, n, dtype=dtype, device=device)
            q, _ = torch.linalg.qr(mat)
            ref_det, ref_logabsdet = reference_slogdet(q)
            test_single_det(q, (ref_det, ref_logabsdet), 'orthogonal')

        def test(M):
            if M.size(0) < 5:
                raise AssertionError('this helper fn assumes M to be at least 5x5')
            M = M.to(device)

            ref_M_sdet, ref_M_logabsdet = reference_slogdet(M)

            test_single_det(M, (ref_M_sdet, ref_M_logabsdet), 'basic')
            if ref_M_logabsdet.exp().item() >= 1e-6:  # skip singular
                M_inv = M.inverse()
                test_single_det(M_inv, reference_slogdet(M_inv), 'inverse')

            test_single_det(M, (ref_M_sdet, ref_M_logabsdet), 'transpose')

            for x in [0, 2, 4]:
                for scale in [-2, -0.1, 0, 10]:
                    if scale > 0:
                        target = ref_M_sdet, ref_M_logabsdet + math.log(scale)
                    elif scale == 0:
                        target = torch.zeros_like(ref_M_sdet), torch.full_like(ref_M_logabsdet, -inf)
                    else:
                        target = ref_M_sdet.neg(), ref_M_logabsdet + math.log(-scale)

                    # dim 0
                    M_clone = M.clone()
                    M_clone[:, x] *= scale
                    test_single_det(M_clone, target, 'scale a row')
                    # dim 1
                    M_clone = M.clone()
                    M_clone[x, :] *= scale
                    test_single_det(M_clone, target, 'scale a column')

            for x1, x2 in [(0, 3), (4, 1), (3, 2)]:
                if x1 == x2:
                    raise AssertionError('x1 and x2 needs to be different for this test')
                target = torch.zeros_like(ref_M_sdet), torch.full_like(ref_M_logabsdet, -inf)
                # dim 0
                M_clone = M.clone()
                M_clone[:, x2] = M_clone[:, x1]
                test_single_det(M_clone, target, 'two rows are same')
                # dim 1
                M_clone = M.clone()
                M_clone[x2, :] = M_clone[x1, :]
                test_single_det(M_clone, target, 'two columns are same')

                for scale1, scale2 in [(0.3, -1), (0, 2), (10, 0.1)]:
                    det_scale = scale1 * scale2 * -1
                    if det_scale > 0:
                        target = ref_M_sdet, ref_M_logabsdet + math.log(det_scale)
                    elif det_scale == 0:
                        target = torch.zeros_like(ref_M_sdet), torch.full_like(ref_M_logabsdet, -inf)
                    else:
                        target = ref_M_sdet.neg(), ref_M_logabsdet + math.log(-det_scale)

                    # dim 0
                    M_clone = M.clone()
                    t = M_clone[:, x1] * scale1
                    M_clone[:, x1] += M_clone[:, x2] * scale2
                    M_clone[:, x2] = t
                    test_single_det(M_clone, target, 'exchanging rows')
                    # dim 1
                    M_clone = M.clone()
                    t = M_clone[x1, :] * scale1
                    M_clone[x1, :] += M_clone[x2, :] * scale2
                    M_clone[x2, :] = t
                    test_single_det(M_clone, target, 'exchanging columns')

        def get_random_mat_scale(n):
            # For matrices with values i.i.d. with 0 mean, unit variance, and
            # subexponential tail, we have:
            #   E[log det(A^2)] \approx log((n-1)!)
            #
            # Notice:
            #   log Var[det(A)] = log E[det(A^2)] >= E[log det(A^2)]
            #
            # So:
            #   stddev[det(A)] >= sqrt( (n-1)! )
            #
            # We use this as an intuitive guideline to scale random generated
            # matrices so our closeness tests can work more robustly:
            #   scale by sqrt( (n-1)! )^(-1/n) = ( (n-1)! )^(-1/(2n))
            #
            # source: https://arxiv.org/pdf/1112.0752.pdf

            # TODO: technically we need subexponential distn for this to hold,
            #       but we mostly use gaussian entries below. Consider switching
            #       to Chi-sq if this turns out not stable enough, since Chi-sq
            #       is easy enough to sample from.
            return math.factorial(n - 1) ** (-1.0 / (2 * n))

        for n in [5, 10, 25]:
            scale = get_random_mat_scale(n)
            test(torch.randn(n, n, dtype=dtype, device=device) * scale)
            r = torch.randn(n, n, dtype=dtype, device=device) * scale
            # symmetric psd
            test(r.mm(r.t()))
            # symmetric pd
            r = torch.randn(n, n, dtype=dtype, device=device) * scale
            test(r.mm(r.t()) + torch.eye(n, dtype=dtype, device=device) * 1e-6)
            # symmetric
            r = torch.randn(n, n, dtype=dtype, device=device) * scale
            for i in range(n):
                for j in range(i):
                    r[i, j] = r[j, i]
            test(r)
            # non-contiguous
            test((torch.randn(n, n, n + 1, dtype=dtype, device=device) * scale)[:, 2, 1:])
            # det = 0
            r = torch.randn(n, n, dtype=dtype, device=device) * scale
            u, s, v = r.svd()
            if reference_slogdet(u)[0] < 0:
                u = -u
            if reference_slogdet(v)[0] < 0:
                v = -v
            s[0] *= -1
            s[-1] = 0
            test(u.mm(s.diag()).mm(v))

        # Small values to test numerical stability. Note that we don't scale
        # this matrix.
        r = torch.randn(512, 512, dtype=dtype, device=device)
        u, s, v = r.svd()
        s.fill_(1. / (100 * s.numel()))
        test(u.mm(s.diag()).mm(v))

    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_det_logdet_slogdet_batched(self, device, dtype):
        from torch.testing._internal.common_utils import (random_symmetric_matrix, random_symmetric_psd_matrix,
                                                          random_symmetric_pd_matrix, random_square_matrix_of_rank)

        # mat_chars denotes matrix characteristics
        # possible values are: sym, sym_psd, sym_pd, sing, non_sym
        def run_test(matsize, batchdims, mat_chars):
            num_matrices = reduce(operator.mul, batchdims, 1)
            list_of_matrices = []

            for idx in range(num_matrices):
                mat_type = idx % len(mat_chars)
                if mat_chars[mat_type] == 'sym':
                    list_of_matrices.append(random_symmetric_matrix(matsize, dtype=dtype, device=device))
                elif mat_chars[mat_type] == 'sym_psd':
                    list_of_matrices.append(random_symmetric_psd_matrix(matsize, dtype=dtype, device=device))
                elif mat_chars[mat_type] == 'sym_pd':
                    list_of_matrices.append(random_symmetric_pd_matrix(matsize, dtype=dtype, device=device))
                elif mat_chars[mat_type] == 'sing':
                    list_of_matrices.append(torch.ones(matsize, matsize, dtype=dtype, device=device))
                elif mat_chars[mat_type] == 'non_sing':
                    list_of_matrices.append(random_square_matrix_of_rank(matsize, matsize, dtype=dtype, device=device))
            full_tensor = torch.stack(list_of_matrices, dim=0).reshape(batchdims + (matsize, matsize))
            # Scaling adapted from `get_random_mat_scale` in _test_det_logdet_slogdet
            full_tensor *= (math.factorial(matsize - 1) ** (-1.0 / (2 * matsize)))

            for fn in [torch.det, torch.logdet, torch.slogdet, torch.linalg.slogdet]:
                expected_value = []
                actual_value = fn(full_tensor)
                for full_idx in itertools.product(*(list(range(x)) for x in batchdims)):
                    expected_value.append(fn(full_tensor[full_idx]))

                if fn == torch.slogdet or fn == torch.linalg.slogdet:
                    sign_value = torch.stack([tup[0] for tup in expected_value], dim=0).reshape(batchdims)
                    expected_value = torch.stack([tup[1] for tup in expected_value], dim=0).reshape(batchdims)
                    self.assertEqual(sign_value, actual_value[0])
                    self.assertEqual(expected_value, actual_value[1])
                else:
                    expected_value = torch.stack(expected_value, dim=0).reshape(batchdims)
                    self.assertEqual(actual_value, expected_value)

        for matsize, batchdims in itertools.product([3, 5], [(3,), (5, 3)]):
            run_test(matsize, batchdims, mat_chars=['sym_pd'])
            run_test(matsize, batchdims, mat_chars=['sing'])
            run_test(matsize, batchdims, mat_chars=['non_sing'])
            run_test(matsize, batchdims, mat_chars=['sym', 'sym_pd', 'sym_psd'])
            run_test(matsize, batchdims, mat_chars=['sing', 'non_sing'])

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky_inverse(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        def run_test(shape, batch, upper, contiguous):
            A = random_hermitian_pd_matrix(shape, *batch, dtype=dtype, device=device)
            if A.numel() > 0 and not contiguous:
                A = A.mT
                self.assertFalse(A.is_contiguous())
            L = torch.linalg.cholesky(A)
            expected_inverse = torch.inverse(A)
            L = L.mH if upper else L
            actual_inverse = torch.cholesky_inverse(L, upper)
            self.assertEqual(actual_inverse, expected_inverse)

        shapes = (0, 3, 5)
        batches = ((), (0,), (3, ), (2, 2))
        for shape, batch, upper, contiguous in list(itertools.product(shapes, batches, (True, False), (True, False))):
            run_test(shape, batch, upper, contiguous)

        # check the out= variant
        A = random_hermitian_pd_matrix(3, 2, dtype=dtype, device=device)
        L = torch.linalg.cholesky(A)

        # There are two code paths currently for the out= variant
        # 1. When 'out' tensor is in Fortran (column-major) memory format
        # then the fast route is taken and the storage is reused directly in the computations
        # 2. When 'out' tensor is not in Fortran format then a temporary tensor is allocated internally
        # and the result is copied from the temporary tensor to 'out' tensor

        # This test checks the first code path
        out = torch.empty_like(A)
        out_t = out.mT.clone(memory_format=torch.contiguous_format)
        out = out_t.mT
        ans = torch.cholesky_inverse(L, out=out)
        self.assertEqual(ans, out)
        expected = torch.inverse(A)
        self.assertEqual(expected, out)

        # This test checks the second code path
        out = torch.empty_like(A)
        ans = torch.cholesky_inverse(L, out=out)
        self.assertEqual(ans, out)
        expected = torch.inverse(A)
        self.assertEqual(expected, out)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_cholesky_inverse_errors_and_warnings(self, device, dtype):
        # cholesky_inverse requires the input to be at least 2 dimensional tensor
        a = torch.randn(2, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "must have at least 2 dimensions"):
            torch.cholesky_inverse(a)

        # cholesky_inverse requires a square matrix
        a = torch.randn(2, 3, device=device, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.cholesky_inverse(a)

        # if non-empty out tensor with wrong shape is passed a warning is given
        a = torch.randn(3, 3, device=device, dtype=dtype)
        out = torch.empty(2, 3, device=device, dtype=dtype)
        with warnings.catch_warnings(record=True) as w:
            # Trigger warning
            torch.cholesky_inverse(a, out=out)
            # Check warning occurs
            self.assertEqual(len(w), 1)
            self.assertTrue("An output with one or more elements was resized" in str(w[-1].message))

        # dtypes should be safely castable
        out = torch.empty(*a.shape, dtype=torch.int, device=device)
        with self.assertRaisesRegex(RuntimeError, "but got result with dtype Int"):
            torch.cholesky_inverse(a, out=out)

        # device should match
        wrong_device = self._get_other_device(dtype=dtype)
        if wrong_device is not None:
            out = torch.empty(0, device=wrong_device, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
                torch.cholesky_inverse(a, out=out)

        # cholesky_inverse raises an error for invalid inputs on CPU
        # for example if at least one diagonal element is zero
        a = torch.randn(3, 3, device=device, dtype=dtype)
        a[1, 1] = 0
        if self.device_type == 'cpu':
            with self.assertRaisesRegex(torch.linalg.LinAlgError, r"cholesky_inverse: The diagonal element 2 is zero"):
                torch.cholesky_inverse(a)
        # cholesky_inverse on GPU does not raise an error for this case
        elif self.device_type == 'cuda':
            out = torch.cholesky_inverse(a)
            self.assertTrue(out.isinf().any() or out.isnan().any())

    def _select_broadcastable_dims(self, dims_full=None):
        # select full dimensionality
        if dims_full is None:
            dims_full = []
            ndims = random.randint(1, 4)
            dims_full = [random.randint(1, 8) for _ in range(ndims)]
        else:
            ndims = len(dims_full)

        # select actual dimensions for ops:
        # larger: full ndims, individual sizes may be reduced
        # smaller: possibly reduced ndims, sizes may be reduced
        smaller_ndims = random.randint(1, ndims)
        dims_small = []
        dims_large = []
        for i in range(ndims - 1, -1, -1):
            j = random.randint(1, 3)
            if j == 1:  # no reduced singleton dimension
                ds = dims_full[i]
                dl = dims_full[i]
            elif j == 2:  # larger may have reduced singleton dimension
                ds = dims_full[i]
                dl = 1 if len(dims_small) < smaller_ndims else dims_full[i]
            elif j == 3:  # smaller may have reduced singleton dimension
                ds = 1
                dl = dims_full[i]
            dims_large = [dl] + dims_large
            if len(dims_small) < smaller_ndims:
                dims_small = [ds] + dims_small
        return (dims_small, dims_large, dims_full)

    def test_broadcast_fused_matmul(self, device):
        fns = ["baddbmm", "addbmm", "addmm", "addmv", "addr"]

        for fn in fns:
            batch_dim = random.randint(1, 8)
            n_dim = random.randint(1, 8)
            m_dim = random.randint(1, 8)
            p_dim = random.randint(1, 8)

            def dims_full_for_fn():
                if fn == "baddbmm":
                    return ([batch_dim, n_dim, p_dim], [batch_dim, n_dim, m_dim], [batch_dim, m_dim, p_dim])
                elif fn == "addbmm":
                    return ([n_dim, p_dim], [batch_dim, n_dim, m_dim], [batch_dim, m_dim, p_dim])
                elif fn == "addmm":
                    return ([n_dim, p_dim], [n_dim, m_dim], [m_dim, p_dim])
                elif fn == "addmv":
                    return ([n_dim], [n_dim, m_dim], [m_dim])
                elif fn == "addr":
                    return ([n_dim, m_dim], [n_dim], [m_dim])
                else:
                    raise AssertionError("unknown function")

            (t0_dims_full, t1_dims, t2_dims) = dims_full_for_fn()
            (t0_dims_small, _, _) = self._select_broadcastable_dims(t0_dims_full)

            t0_small = torch.randn(*t0_dims_small, device=device).float()
            t1 = torch.randn(*t1_dims, device=device).float()
            t2 = torch.randn(*t2_dims, device=device).float()

            t0_full = t0_small.expand(*t0_dims_full).to(device)

            fntorch = getattr(torch, fn)
            r0 = fntorch(t0_small, t1, t2)
            r1 = fntorch(t0_full, t1, t2)
            self.assertEqual(r0, r1)

    # Random batched matmul under E8M10 rounding has a worst-case bound of
    # ~sqrt(K) * 2^-10 * |A|_inf ~= 8e-3 for randn operands at K=8. NVIDIA
    # TF32 (round-to-nearest) stays well under the prior 0.001 tolerance in
    # practice; CDNA3 XF32 uses round-down accumulation that saturates the
    # bound, so relax only on ROCm to preserve CUDA rigor.
    # See https://github.com/jeffdaily/tf32_analysis.
    @tf32_on_and_off(0.02 if TEST_WITH_ROCM else 0.001)
    @reduced_f32_on_and_off(0.02 if TEST_WITH_ROCM else 0.001)
    def test_broadcast_batched_matmul(self, device):
        n_dim = random.randint(1, 8)
        m_dim = random.randint(1, 8)
        p_dim = random.randint(1, 8)
        full_batch_dims = [random.randint(1, 3) for i in range(random.randint(1, 3))]
        (batch_dims_small, _, _) = self._select_broadcastable_dims(full_batch_dims)

        def verify_batched_matmul(full_lhs, one_dimensional):
            if not one_dimensional:
                lhs_dims = [n_dim, m_dim]
                rhs_dims = [m_dim, p_dim]
                result_dims = [n_dim, p_dim]
            else:
                lhs_dims = [n_dim, m_dim] if full_lhs else [m_dim]
                rhs_dims = [m_dim, p_dim] if not full_lhs else [m_dim]
                result_dims = [n_dim] if full_lhs else [p_dim]

            lhs_mat_dims = lhs_dims if len(lhs_dims) != 1 else [1, m_dim]
            rhs_mat_dims = rhs_dims if len(rhs_dims) != 1 else [m_dim, 1]
            full_mat_dims = lhs_mat_dims if full_lhs else rhs_mat_dims
            dim0_dims = rhs_dims if full_lhs else lhs_dims
            small_dims = batch_dims_small + (rhs_mat_dims if full_lhs else lhs_mat_dims)

            small = torch.randn(*(small_dims), device=device).float()
            dim0 = torch.randn(*(dim0_dims), device=device).float()
            full = torch.randn(*(full_batch_dims + full_mat_dims), device=device).float()
            if not one_dimensional:
                (lhsTensors, rhsTensors) = ((full,), (small, dim0)) if full_lhs else ((small, dim0), (full,))
            else:
                (lhsTensors, rhsTensors) = ((full,), (dim0,)) if full_lhs else ((dim0,), (full,))

            def maybe_squeeze_result(l, r, result):
                if len(lhs_dims) == 1 and l.dim() != 1:
                    return result.squeeze(-2)
                elif len(rhs_dims) == 1 and r.dim() != 1:
                    return result.squeeze(-1)
                else:
                    return result

            for lhs in lhsTensors:
                lhs_expanded = lhs.expand(*(torch.Size(full_batch_dims) + torch.Size(lhs_mat_dims)))
                lhs_expanded_matmul_fn = lhs_expanded.matmul
                for rhs in rhsTensors:
                    rhs_expanded = ((rhs if len(rhs_dims) != 1 else rhs.unsqueeze(-1)).
                                    expand(*(torch.Size(full_batch_dims) + torch.Size(rhs_mat_dims))))
                    truth = maybe_squeeze_result(lhs_expanded, rhs_expanded, lhs_expanded_matmul_fn(rhs_expanded))
                    for l in (lhs, lhs_expanded):
                        for r in (rhs, rhs_expanded):
                            l_matmul_fn = l.matmul
                            result = maybe_squeeze_result(l, r, l_matmul_fn(r))
                            self.assertEqual(truth, result)
                            # test torch.matmul function as well
                            torch_result = maybe_squeeze_result(l, r, torch.matmul(l, r))
                            self.assertEqual(truth, torch_result)
                            # test torch.matmul with out
                            out = torch.zeros_like(torch_result)
                            torch.matmul(l, r, out=out)
                            self.assertEqual(truth, maybe_squeeze_result(l, r, out))

                # compare to bmm
                bmm_result = (torch.bmm(lhs_expanded.contiguous().view(-1, *lhs_mat_dims),
                                        rhs_expanded.contiguous().view(-1, *rhs_mat_dims)))
                self.assertEqual(truth.view(-1, *result_dims), bmm_result.view(-1, *result_dims))

        for indices in itertools.product((True, False), repeat=2):
            verify_batched_matmul(*indices)

    def lu_solve_test_helper(self, A_dims, b_dims, pivot, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_A = partial(make_fullrank, device=device, dtype=dtype)

        b = torch.randn(*b_dims, dtype=dtype, device=device)
        A = make_A(*A_dims)
        LU_data, LU_pivots, info = torch.linalg.lu_factor_ex(A)
        self.assertEqual(info, torch.zeros_like(info))
        return b, A, LU_data, LU_pivots

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_lu_solve(self, device, dtype):
        def sub_test(pivot):
            for k, n in zip([2, 3, 5], [3, 5, 7]):
                b, A, LU_data, LU_pivots = self.lu_solve_test_helper((n, n), (n, k), pivot, device, dtype)
                x = torch.lu_solve(b, LU_data, LU_pivots)
                self.assertEqual(b, np.matmul(A.cpu(), x.cpu()))

        sub_test(True)
        if self.device_type != 'cpu':
            sub_test(False)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-3, torch.complex64: 1e-3,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_lu_solve_batched(self, device, dtype):
        def sub_test(pivot):
            def lu_solve_batch_test_helper(A_dims, b_dims, pivot):
                b, A, LU_data, LU_pivots = self.lu_solve_test_helper(A_dims, b_dims, pivot, device, dtype)
                x_exp_list = []
                for i in range(b_dims[0]):
                    x_exp_list.append(torch.lu_solve(b[i], LU_data[i], LU_pivots[i]))
                x_exp = torch.stack(x_exp_list)  # Stacked output
                x_act = torch.lu_solve(b, LU_data, LU_pivots)  # Actual output
                self.assertEqual(x_exp, x_act)  # Equality check
                Ax = np.matmul(A.cpu(), x_act.cpu())
                self.assertEqual(b, Ax)

            for batchsize in [1, 3, 4]:
                lu_solve_batch_test_helper((batchsize, 5, 5), (batchsize, 5, 10), pivot)

        # Tests tensors with 0 elements
        b = torch.randn(3, 0, 3, dtype=dtype, device=device)
        A = torch.randn(3, 0, 0, dtype=dtype, device=device)
        LU_data, LU_pivots = torch.linalg.lu_factor(A)
        self.assertEqual(torch.empty_like(b), b.lu_solve(LU_data, LU_pivots))

        sub_test(True)
        if self.device_type != 'cpu':
            sub_test(False)

    @slowTest
    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(*floating_and_complex_types())
    def test_lu_solve_batched_many_batches(self, device, dtype):
        def run_test(A_dims, b_dims):
            b, A, LU_data, LU_pivots = self.lu_solve_test_helper(A_dims, b_dims, True, device, dtype)
            x = torch.lu_solve(b, LU_data, LU_pivots)
            Ax = torch.matmul(A, x)
            self.assertEqual(Ax, b.expand_as(Ax))

        run_test((65536, 5, 5), (65536, 5, 10))
        run_test((262144, 5, 5), (262144, 5, 10))

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(*floating_and_complex_types())
    def test_lu_solve_batched_broadcasting(self, device, dtype):
        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        make_A = partial(make_fullrank, device=device, dtype=dtype)

        def run_test(A_dims, b_dims, pivot=True):
            A_matrix_size = A_dims[-1]
            A_batch_dims = A_dims[:-2]
            A = make_A(*A_batch_dims, A_matrix_size, A_matrix_size)
            b = make_tensor(b_dims, dtype=dtype, device=device)
            x_exp = np.linalg.solve(A.cpu(), b.cpu())
            LU_data, LU_pivots = torch.linalg.lu_factor(A)
            x = torch.lu_solve(b, LU_data, LU_pivots)
            self.assertEqual(x, x_exp)

        # test against numpy.linalg.solve
        run_test((2, 1, 3, 4, 4), (2, 1, 3, 4, 6))  # no broadcasting
        run_test((2, 1, 3, 4, 4), (4, 6))  # broadcasting b
        run_test((4, 4), (2, 1, 3, 4, 2))  # broadcasting A
        run_test((1, 3, 1, 4, 4), (2, 1, 3, 4, 5))  # broadcasting A & b

    @onlyAccelerator
    @dtypes(*floating_and_complex_types())
    # this tests https://github.com/pytorch/pytorch/issues/36921
    def test_lu_solve_large_matrices(self, device, dtype):
        def run_test(A_dims, b_dims):
            b, A, LU_data, LU_pivots = self.lu_solve_test_helper(A_dims, b_dims, True, device, dtype)
            x = torch.lu_solve(b, LU_data, LU_pivots)
            Ax = torch.matmul(A, x)
            self.assertEqual(Ax, b.expand_as(Ax))

        run_test((1, 1), (1, 1, 1025))

    @skipCPUIfNoLapack
    def test_pca_lowrank(self, device):
        from torch.testing._internal.common_utils import random_lowrank_matrix, random_sparse_matrix

        dtype = torch.double

        def run_subtest(guess_rank, actual_rank, matrix_size, batches, device, pca, **options):
            density = options.pop('density', 1)
            use_svd_lowrank = options.pop('use_svd_lowrank', False)
            if isinstance(matrix_size, int):
                rows = columns = matrix_size
            else:
                rows, columns = matrix_size
            if density == 1:
                a_input = random_lowrank_matrix(actual_rank, rows, columns, *batches, device=device, dtype=dtype)
                a = a_input
            else:
                a_input = random_sparse_matrix(rows, columns, density, device=device, dtype=dtype)
                a = a_input.to_dense()

            if use_svd_lowrank:
                m = a_input.mean(dim=-2, keepdim=True)
                u, s, v = pca(a_input, q=guess_rank, M=m, **options)
            else:
                u, s, v = pca(a_input, q=guess_rank, **options)

            self.assertEqual(s.shape[-1], guess_rank)
            self.assertEqual(u.shape[-2], rows)
            self.assertEqual(u.shape[-1], guess_rank)
            self.assertEqual(v.shape[-1], guess_rank)
            self.assertEqual(v.shape[-2], columns)

            A1 = u.matmul(s.diag_embed()).matmul(v.mT)
            ones_m1 = torch.ones(batches + (rows, 1), dtype=a.dtype, device=device)
            c = a.sum(axis=-2) / rows
            c = c.reshape(batches + (1, columns))
            A2 = a - ones_m1.matmul(c)
            self.assertEqual(A1, A2)

            if density == 1:
                # actual rank is known only for dense input
                detect_rank = (s.abs() > 1e-5).sum(axis=-1)
                self.assertEqual(actual_rank * torch.ones(batches, device=device, dtype=torch.int64), detect_rank)
                S = torch.linalg.svdvals(A2)
                self.assertEqual(s[..., :actual_rank], S[..., :actual_rank])

        all_batches = [(), (1,), (3,), (2, 3)]
        for actual_rank, size, all_batches in [  # noqa: B020
                (2, (17, 4), all_batches),
                (2, (100, 4), all_batches),
                (6, (100, 40), all_batches),
                (12, (1000, 1000), [()]),
        ]:
            for batches in all_batches:
                for guess_rank in [
                        actual_rank,
                        actual_rank + 2,
                        actual_rank + 6,
                ]:
                    if guess_rank <= min(*size):
                        run_subtest(guess_rank, actual_rank, size, batches, device, torch.pca_lowrank)
                        run_subtest(guess_rank, actual_rank, size[::-1], batches, device, torch.pca_lowrank)
                        run_subtest(guess_rank, actual_rank, size, batches, device, torch.svd_lowrank, use_svd_lowrank=True)
                        run_subtest(guess_rank, actual_rank, size[::-1], batches, device, torch.svd_lowrank, use_svd_lowrank=True)

        # sparse input
        for guess_rank, size in [
                (4, (17, 4)), (4, (4, 17)), (16, (17, 17)),
                (21, (100, 40)), (20, (40, 100)), (600, (1000, 1000))]:
            for density in [0.005, 0.1]:
                run_subtest(guess_rank, None, size, (), device, torch.pca_lowrank, density=density)

    # Ensure that nuclear_norm's out variant gives the same result as the non-out
    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(torch.float32, torch.float64)
    def test_nuclear_norm_out(self, device, dtype):
        test_cases = [
            # input size, dim
            ((25, 25), None),
            ((25, 25), (0, 1)),
            ((25, 25), (1, 0)),
            ((25, 25, 25), (2, 0)),
            ((25, 25, 25), (0, 1)),
        ]
        for keepdim in [False, True]:
            for input_size, dim in test_cases:
                msg = f'input_size: {input_size}, dim: {dim}, keepdim: {keepdim}'
                x = torch.randn(*input_size, device=device, dtype=dtype)
                result_out = torch.empty(0, device=device, dtype=dtype)
                if dim is None:
                    result = torch.nuclear_norm(x, keepdim=keepdim)
                    torch.nuclear_norm(x, keepdim=keepdim, out=result_out)
                else:
                    result = torch.nuclear_norm(x, keepdim=keepdim, dim=dim)
                    torch.nuclear_norm(x, keepdim=keepdim, dim=dim, out=result_out)
                self.assertEqual(result, result_out, msg=msg)

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_geqrf(self, device, dtype):

        def run_test(shape):
            # numpy.linalg.qr with mode = 'raw' computes the same operation as torch.geqrf
            # so this test compares against that function
            A = make_tensor(shape, dtype=dtype, device=device)

            # numpy.linalg.qr doesn't work with batched input
            m, n = A.shape[-2:]
            tau_size = "n" if m > n else "m"
            np_dtype = A.cpu().numpy().dtype
            ot = [np_dtype, np_dtype]
            numpy_geqrf_batched = np.vectorize(
                lambda x: np.linalg.qr(x, mode='raw'),
                otypes=ot,
                signature=f'(m,n)->(n,m),({tau_size})')

            expected = numpy_geqrf_batched(A.cpu())
            actual = torch.geqrf(A)

            # numpy.linalg.qr returns transposed result
            self.assertEqual(expected[0].swapaxes(-2, -1), actual[0])
            self.assertEqual(expected[1], actual[1])

        batches = [(), (0, ), (2, ), (2, 1)]
        ns = [5, 2, 0]
        for batch, (m, n) in product(batches, product(ns, ns)):
            run_test((*batch, m, n))

    @skipCUDAIfNoCusolver
    @skipCPUIfNoLapack
    def test_geqrf_out_empty_strides(self, device):
        for shape, strides in (
            ((5, 0), (1, 1)),
            ((0, 5), (5, 1)),
            ((0, 5, 5), (25, 5, 1)),
        ):
            input = torch.empty(shape, device=device)
            qr = torch.empty_strided(shape, strides, device=device)
            tau_shape = (*shape[:-2], min(shape[-2:]))
            tau = torch.empty(tau_shape, device=device)
            tau_strides = tau.stride()
            result = torch.geqrf(input, out=(qr, tau))
            self.assertIs(result[0], qr)
            self.assertIs(result[1], tau)
            self.assertEqual(qr.stride(), strides)
            self.assertEqual(tau.stride(), tau_strides)

    @skipCPUIfNoLapack
    def test_lapack_empty(self, device):
        # FIXME: these are just a selection of LAPACK functions -- we need a general strategy here.
        # The LAPACK functions themselves generally do NOT work with zero sized dimensions, although
        # numpy/sci often has a direct wrapper (e.g. lu_factor) and a wrapper that "does the right thing"
        # (e.g. lu).  We often name our functions identically to the lapack function, so it will take work
        # to name / migrate-to better wrappers.
        def fn(torchfn, *args):
            return torchfn(*tuple(torch.randn(shape, device=device) if isinstance(shape, tuple) else shape
                                  for shape in args))

        # inverse, pinverse
        self.assertEqual((0, 0), fn(torch.inverse, (0, 0)).shape)
        self.assertEqual((5, 0), fn(torch.pinverse, (0, 5)).shape)
        self.assertEqual((0, 5), fn(torch.pinverse, (5, 0)).shape)
        self.assertEqual((0, 0), fn(torch.pinverse, (0, 0)).shape)

        # det, logdet, slogdet
        self.assertEqual(torch.tensor(1., device=device), fn(torch.det, (0, 0)))
        self.assertEqual(torch.tensor(0., device=device), fn(torch.logdet, (0, 0)))
        self.assertEqual((torch.tensor(1., device=device), torch.tensor(0., device=device)),
                         fn(torch.slogdet, (0, 0)))

    # Random K=20 case reduces to (6, 20) @ (20, 42) GEMM. Measured:
    # ideal NV-TF32 5.2e-3 (marginally over old 0.005 — latent flake risk on
    # CUDA); ideal AMD-XF32 1.0e-2; MI300 TF32 1.3e-2. Bumped to 0.01 as a
    # vendor-agnostic floor and 0.02 on ROCm for the AMD XF32 envelope.
    # See https://github.com/jeffdaily/tf32_analysis.
    @tf32_on_and_off(0.02 if TEST_WITH_ROCM else 0.01)
    @reduced_f32_on_and_off(0.07, 0.005)
    def test_tensordot(self, device):
        a = torch.arange(60., device=device).reshape(3, 4, 5)
        b = torch.arange(24., device=device).reshape(4, 3, 2)
        c = torch.tensordot(a, b, dims=([1, 0], [0, 1])).cpu()
        cn = torch.from_numpy(np.tensordot(a.cpu().numpy(), b.cpu().numpy(),
                                           axes=([1, 0], [0, 1])))
        self.assertEqual(c, cn)

        cout = torch.zeros((5, 2), device=device)
        torch.tensordot(a, b, dims=([1, 0], [0, 1]), out=cout).cpu()
        self.assertEqual(c, cout)

        a = torch.randn(2, 3, 4, 5, device=device)
        b = torch.randn(4, 5, 6, 7, device=device)
        c = torch.tensordot(a, b, dims=2).cpu()
        cn = torch.from_numpy(np.tensordot(a.cpu().numpy(), b.cpu().numpy(),
                                           axes=2))

        with self.assertRaisesRegex(RuntimeError, "expects dims >= 0"):
            torch.tensordot(a, b, dims=-1)

        self.assertEqual(c, cn)
        c = torch.tensordot(a, b).cpu()
        cn = torch.from_numpy(np.tensordot(a.cpu().numpy(), b.cpu().numpy()))
        self.assertEqual(c, cn)

        a = torch.tensordot(torch.tensor(0.), torch.tensor(0.), 0)
        an = torch.from_numpy(np.tensordot(np.zeros((), dtype=np.float32), np.zeros((), dtype=np.float32), 0))
        self.assertEqual(a, an)

        # Testing the fast path introduced in #145936,
        # i.e. reduction to a scalar has to be of right dim.
        a = torch.rand(2, 2, device=device)
        a_dims = [-1, -2]
        b = torch.rand(2, 2, device=device)
        b_dims = [-2, -1]
        for res_ndim in range(5):
            res_torch = torch.tensordot(a, b, [a_dims, b_dims])
            self.assertEqual(res_torch.ndim, res_ndim)

            res_numpy = torch.from_numpy(np.tensordot(a.cpu().numpy(), b.cpu().numpy(), [a_dims, b_dims]))
            self.assertEqual(res_torch, res_numpy)

            if res_ndim % 2:
                b.unsqueeze_(0)
            else:
                a.unsqueeze_(0)

    @skipCPUIfNoLapack
    @skipIfTorchDynamo("flaky, needs investigation")
    @dtypes(*floating_and_complex_types())
    def test_ldl_factor(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        def run_test(shape, batch, hermitian):
            A = random_hermitian_pd_matrix(shape, *batch, dtype=dtype, device=device)
            actual_factors, actual_pivots, info = torch.linalg.ldl_factor_ex(A, hermitian=hermitian)
            actual_L = torch.tril(actual_factors, diagonal=-1)
            actual_L.diagonal(0, -2, -1).fill_(1.0)

            # This test is designed only for inputs with 1x1 block diagonal matrix D.
            # That is for positive definite input matrices, the pivots tensor is always > 0.
            # If negative pivots are encountered, it means that the input matrix is not positive definite.
            # And matrix D is a 2x2 block diagonal matrix.
            self.assertTrue((actual_pivots > 0).all())

            # Construct a 1x1 block diagonal matrix D from factors.
            actual_D = torch.diag_embed(actual_factors.diagonal(0, -2, -1))

            def T(x):
                return x.mH if hermitian else x.mT
            A_reconstructed = actual_L @ actual_D @ T(actual_L)

            def symmetric(A):
                return A.tril() + A.tril(-1).mT

            self.assertEqual(symmetric(A) if not hermitian else A, A_reconstructed)

            # Now test against SciPy implementation
            if TEST_SCIPY:
                from scipy.linalg import ldl as scipy_ldl
                A_np = A.cpu().numpy()
                np_dtype = A_np.dtype
                scipy_ldl_batched = np.vectorize(
                    lambda x: scipy_ldl(x, hermitian=hermitian, lower=True),
                    otypes=[np_dtype, np_dtype, np.dtype('int64')],
                    signature='(m,m)->(m,m),(m,m),(m)')

                expected = scipy_ldl_batched(A_np)
                expected_L, expected_D, expected_pivots = expected

                if expected_pivots.ndim > 1:
                    permuted_expected_L = np.stack(
                        [expected_L[i][expected_pivots[i], :] for i in range(expected_pivots.shape[0])]
                    )
                else:
                    permuted_expected_L = expected_L[expected_pivots, :]
                self.assertEqual(actual_L, permuted_expected_L)
                self.assertEqual(actual_D, expected_D)
            else:
                self.assertEqual(actual_factors.shape, A.shape)
                self.assertEqual(actual_pivots.shape, A.shape[:-1])
                self.assertEqual(info.shape, A.shape[:-2])

        # On ROCm, hermitian=True is tested only for complex inputs with MAGMA 2.5.4+
        magma_254_available = self.device_type == 'cuda' and _get_magma_version() >= (2, 5, 4)
        if (
            self.device_type == "cpu"
            or (self.device_type == "cuda" and not TEST_WITH_ROCM)
            or (dtype.is_complex and magma_254_available)
        ):
            hermitians = (True, False)
        else:
            hermitians = (False,)

        shapes = (5,)
        batches = ((), (4,),)
        for shape, batch, hermitian in itertools.product(shapes, batches, hermitians):
            run_test(shape, batch, hermitian)

    @skipCPUIfNoLapack
    @skipCUDAIf(
        TEST_WITH_ROCM and ROCM_VERSION < (7, 14),
        "hipsolverDnXsytrs requires ROCm >= 7.14"
    )
    @dtypes(*floating_and_complex_types())
    def test_ldl_solve(self, device, dtype):
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        def run_test(shape, batch, nrhs, hermitian):
            A = random_hermitian_pd_matrix(shape, *batch, dtype=dtype, device=device)
            B = make_tensor((*A.shape[:-1], nrhs), dtype=dtype, device=device)
            factors, pivots, info = torch.linalg.ldl_factor_ex(A, hermitian=hermitian)
            X = torch.linalg.ldl_solve(factors, pivots, B, hermitian=hermitian)

            def symmetric(A):
                return A.tril() + A.tril(-1).mT

            # verify A @ X == B
            expected_B = symmetric(A) @ X if not hermitian else A @ X
            self.assertEqual(B, expected_B)

        # hermitian=True is only supported on CPU (not supported on accelerators yet)
        hermitians = (True, False) if dtype.is_complex and self.device_type == 'cpu' else (False,)

        shapes = (5,)
        batches = ((), (4,), (2, 2))
        nrhss = (1, 7)
        for shape, batch, nrhs, hermitian in itertools.product(shapes, batches, nrhss, hermitians):
            run_test(shape, batch, nrhs, hermitian)

    @dtypes(torch.float, torch.half, torch.bfloat16)
    @parametrize("transpose_a", [True, False])
    @parametrize("transpose_b", [True, False])
    @parametrize("alpha", [0.0, 0.2, 1.0])
    @parametrize("beta", [0.0, 0.5, 1.0])
    def test_addmm_mv(self, device, dtype, transpose_a, transpose_b, alpha, beta):
        def gen_mat(w, h, use_transpose: bool = False):
            if not use_transpose:
                return torch.rand(w, h, dtype=dtype, device=device)
            return torch.rand(h, w, dtype=dtype, device=device).t()
        # Regression tests for https://github.com/pytorch/pytorch/issues/136299
        # Should only expose problems on aarch64, but let's be thorough
        m, n , k = 1, 8, 32
        A = gen_mat(m, k, transpose_a)
        B = gen_mat(k, n, transpose_b)
        C = torch.ones(m, n, dtype=dtype, device=device)
        rc = torch.addmm(C, A, B, alpha=alpha, beta=beta)
        ref = alpha * A @ B + beta * C
        self.assertEqual(rc, ref)

    @dtypes(torch.float, torch.half, torch.bfloat16)
    @largeTensorTest('16GB')
    @toleranceOverride({
        torch.float32: tol(atol=1e-05, rtol=1e-05),
        torch.float16: tol(atol=0.6, rtol=1e-03),
        torch.bfloat16: tol(atol=5.0, rtol=1e-03)
    })
    def test_matmul_mv(self, device, dtype):
        # Regression test for https://github.com/pytorch/pytorch/issues/150637
        # Such matrix will take more than 4Gb in memory

        # It is expected that we have very large errors when we are summing
        # 50,000 random numbers in low precision dtypes using 2 different
        # reduction paths so atol,rtol values above reflect this.
        n = 50_000
        A = torch.ones(n, n, dtype=dtype, device=device)
        B = torch.randn(n, dtype=dtype, device=device)

        if (
            torch.device(device).type == "cuda"
            and dtype == torch.float32
            and not TEST_WITH_ROCM
            and torch.cuda.get_device_capability(device) == (11, 0)
        ):
            # Remove this sentinel when zero-workspace cublasSgemv works on SM 11.0.
            previous_workspace_size = torch.backends.cuda.cublas_workspace_size()
            cublas_error = "CUBLAS_STATUS_NOT_SUPPORTED.*cublasSgemv"
            try:
                torch.backends.cuda.cublas_workspace_size(0)
                with self.assertRaisesRegex(RuntimeError, cublas_error):
                    torch.matmul(A, B)
            finally:
                torch.backends.cuda.cublas_workspace_size(previous_workspace_size)
                torch._C._cuda_clearCublasWorkspaces()

        C = torch.matmul(A, B)

        # Sanity Checks
        self.assertEqual(C.shape, (n,))
        self.assertEqual(C.dtype, dtype)
        self.assertFalse(torch.isnan(C).any())
        self.assertFalse(torch.isinf(C).any())

        self.assertEqual(C, B.sum().expand(B.shape))

    @onlyAccelerator
    @largeTensorTest("40GB")
    def test_triu_tril_large_matrix_64bit(self, device):
        """
        Test triu/tril with large matrices requiring 64-bit indexing.
        Regression test for https://github.com/pytorch/pytorch/issues/136611
        """
        # 100k x 100k matrix with 10B elements requires 64-bit indexing
        q_len = 100000
        causal_mask = torch.full((q_len, q_len), float('-inf'), device=device, dtype=torch.float32)
        causal_mask.triu_(1)

        # Verify row 42950 is correct (previously failed due to int32 overflow at row*col)
        row_42950 = causal_mask[42950]
        num_zeros = (row_42950 == 0.0).sum().item()
        expected_zeros = 42951
        self.assertEqual(num_zeros, expected_zeros)

        # Verify last row is correct
        last_row = causal_mask[-1]
        self.assertTrue((last_row == 0.0).all())

    @dtypes(*all_types_and_complex_and(torch.bool, torch.half, torch.bfloat16))
    def test_triu_tril_extreme_k_values(self, device, dtype):
        """
        Test triu/tril with extreme k values to verify overflow fix.
        Regression test for https://github.com/pytorch/pytorch/pull/153240
        """
        # Create test matrices
        a = make_tensor((5, 5), dtype=dtype, device=device)

        # Test extreme positive k value
        k_max = 9223372036854775807
        result_triu_max = torch.triu(a, k_max)
        result_tril_max = torch.tril(a, k_max)

        # With k = INT64_MAX, triu should return all zeros (since i + k will exceed matrix bounds for all i,j)
        # and tril should return the full matrix (since i + k + 1 will exceed matrix bounds for all i,j)
        expected_triu_max = torch.zeros_like(a)
        expected_tril_max = a.clone()
        self.assertEqual(result_triu_max, expected_triu_max)
        self.assertEqual(result_tril_max, expected_tril_max)

        # Test extreme negative k value
        k_min = -9223372036854775808
        result_triu_min = torch.triu(a, k_min)
        result_tril_min = torch.tril(a, k_min)

        # With k = INT64_MIN, triu should return the full matrix (since i + k will be negative for all i,j)
        # and tril should return all zeros (since i + k + 1 will be negative for all i,j)
        expected_triu_min = a.clone()
        expected_tril_min = torch.zeros_like(a)
        self.assertEqual(result_triu_min, expected_triu_min)
        self.assertEqual(result_tril_min, expected_tril_min)

    @dtypes(torch.float, torch.double)
    @precisionOverride({torch.float32: 1e-4})
    def test_1_sized_with_0_strided(self, device, dtype):
        a = make_tensor((8, 1, 64), dtype=dtype, device=device)
        a_strided = torch.as_strided(a, size=[8, 1, 64], stride=[64, 0, 1])
        b = make_tensor((8, 64, 512), dtype=dtype, device=device)
        b_strided = torch.as_strided(b, size=[8, 64, 512], stride=[64, 1, 512])
        res = torch.bmm(a_strided, b_strided)
        expect = torch.from_numpy(
            a_strided.cpu().numpy() @ b_strided.cpu().numpy()).to(device=device, dtype=dtype)
        self.assertEqual(expect, res)

    @onlyAccelerator
    def test_logaddexp_cpu_vs_accelerator_complex(self, device):
        # test logaddexp with complex values produce the same values (up to machine precision) on cpu and accelerator.
        input_real = torch.tensor([0.052, -0.2115, 0.6913], dtype=torch.float64)
        input_img = torch.tensor([-0.3229, -0.8374, 0.8391], dtype=torch.float64)
        input_complex = torch.complex(input_real, input_img).to(device)

        other_real = torch.tensor([0.2550, 0.8769, -0.4884], dtype=torch.float64)
        other_img = torch.tensor([0.6063, 0.4343, -1.4166], dtype=torch.float64)
        other_complex = torch.complex(other_real, other_img).to(device)

        out_accelerator = torch.logaddexp(input=input_complex, other=other_complex)
        out_cpu = torch.logaddexp(input=input_complex.cpu(), other=other_complex.cpu())

        torch.testing.assert_close(out_accelerator.cpu(), out_cpu, rtol=1e-12, atol=1e-14)

        # test extreme cases (infty, -infty, and nan) are handled the same between accelerator and cpu
        extreme_cases = [
            (float('inf'), float('inf'), float('inf'), float('inf')),
            (float('inf'), float('inf'), float('inf'), -float('inf')),
            (-float('inf'), float('inf'), float('inf'), float('inf')),
            (-float('inf'), float('inf'), -float('inf'), float('inf')),
            (-float('inf'), float('inf'), -float('inf'), 2.),
            (2., float('inf'), float('inf'), float('inf')),
            (float('nan'), float('inf'), float('inf'), float('inf')),
        ]
        for in_re, in_im, oth_re, oth_im in extreme_cases:
            input_complex = torch.complex(torch.tensor(in_re), torch.tensor(in_im)).to(device)
            other_complex = torch.complex(torch.tensor(oth_re), torch.tensor(oth_im)).to(device)
            out_accelerator = torch.logaddexp(input=input_complex, other=other_complex)
            out_cpu = torch.logaddexp(input=input_complex.cpu(), other=other_complex.cpu())
            self.assertEqual(out_accelerator.cpu(), out_cpu)


class TestLinalgSVDDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float32, torch.complex64)
    @parametrize("shape", [(8, 4), (4, 8)])
    def test_svd_small_scale(self, device, dtype, shape):
        scale = 1e-8
        A = torch.eye(*shape, dtype=dtype)
        Am = (A * scale).to(device)
        U, S, Vh = torch.linalg.svd(Am, full_matrices=False)
        eye = torch.eye(min(shape), dtype=dtype, device=device)
        self.assertEqual(U.mH @ U, eye, atol=1e-5, rtol=1e-5)
        self.assertEqual(Vh @ Vh.mH, eye, atol=1e-5, rtol=1e-5)
        self.assertEqual(((U * (S / scale).unsqueeze(-2)) @ Vh).cpu(), A, atol=1e-5, rtol=1e-5)
        pinv = torch.linalg.pinv(A)
        self.assertEqual(torch.linalg.pinv(Am).cpu() * scale, pinv, atol=1e-5, rtol=1e-5)
        B = torch.eye(shape[0], dtype=dtype, device=device)
        self.assertEqual(torch.linalg.lstsq(Am, B).solution.cpu() * scale, pinv, atol=1e-5, rtol=1e-5)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float32, torch.complex64)
    @parametrize("shape", [(3, 8, 2), (3, 2, 8)])
    def test_svd_full_matrices_diagonal(self, device, dtype, shape):
        A = torch.zeros(shape, dtype=dtype, device=device)
        A.diagonal(dim1=-2, dim2=-1).copy_(torch.arange(1, 3))
        U, S, Vh = torch.linalg.svd(A)
        self.assertEqual(U.mH @ U, torch.eye(U.size(-1), dtype=dtype, device=device).expand_as(U))
        self.assertEqual(Vh @ Vh.mH, torch.eye(Vh.size(-1), dtype=dtype, device=device).expand_as(Vh))
        self.assertEqual((U[..., :2] * S.unsqueeze(-2)) @ Vh[..., :2, :], A)

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(torch.float32, torch.float64, torch.complex64, torch.complex128)
    def test_svd_ill_conditioned(self, device, dtype):
        # Small columns must still undergo Jacobi rotations: skipping them at
        # an absolute epsilon cutoff breaks orthogonality and inflates sigma.
        q = torch.linalg.qr(torch.randn(16, 32, 32, dtype=dtype)).Q
        v = torch.linalg.qr(torch.randn(16, 32, 32, dtype=dtype)).Q
        A = (q * torch.logspace(-5, 0, 32, dtype=q.real.dtype)) @ v.mH
        cpu_s = torch.linalg.svdvals(A)
        U, S, Vh = (t.cpu() for t in torch.linalg.svd(A.to(device), full_matrices=False))
        eye = torch.eye(32, dtype=dtype).expand(16, 32, 32)
        self.assertEqual(U.mH @ U, eye, atol=1e-4, rtol=1e-4)
        self.assertEqual(Vh @ Vh.mH, eye, atol=1e-4, rtol=1e-4)
        self.assertEqual((U * S.unsqueeze(-2)) @ Vh, A, atol=1e-4, rtol=1e-4)
        self.assertEqual(S, cpu_s, atol=1e-5, rtol=1e-4)
        self.assertEqual(
            (S > 1e-4 * S[..., :1]).sum(-1),
            (cpu_s > 1e-4 * cpu_s[..., :1]).sum(-1),
        )

    @skipCPUIfNoLapack
    @skipCUDAIfNoCusolver
    @skipCUDAIfRocm(msg="ROCm SVD loses accuracy on inputs scaled by 1e-12/1e12")
    @dtypes(torch.float32, torch.complex64)
    @parametrize("scale", [1e-12, 1e12])
    def test_svd_scaled_entries(self, device, dtype, scale):
        q, v = (torch.linalg.qr(torch.randn(16, 32, 32, dtype=dtype)).Q for _ in range(2))
        A = (q * torch.logspace(0, -1, 32, dtype=q.real.dtype)) @ v.mH
        U, S, Vh = (t.cpu() for t in torch.linalg.svd((A * scale).to(device), full_matrices=False))
        self.assertEqual(U.mH @ U, torch.eye(32, dtype=dtype).expand(16, 32, 32), atol=1e-4, rtol=1e-4)
        self.assertEqual(S / scale, torch.linalg.svdvals(A), atol=1e-5, rtol=1e-4)
        self.assertEqual((U * (S / scale).unsqueeze(-2)) @ Vh, A, atol=1e-4, rtol=1e-4)

    @onlyCUDA
    @skipCUDAIfNoCusolver
    @dtypes(torch.float32, torch.float64, torch.complex64, torch.complex128)
    @parametrize("shape", [(3, 32, 32), (3, 40, 33), (3, 33, 40), (3, 5, 3)], name_fn=lambda shape: "x".join(map(str, shape)))
    @parametrize("full_matrices", [False, True])
    def test_svd_ill_conditioned_recompute(self, device, dtype, shape, full_matrices):
        # On ROCm, matrices whose singular values gesvdj cannot resolve are recomputed. kappa = 1e10 triggers
        # that in every precision; the first matrix is well-conditioned so the batch mixes both paths.
        b, m, n = shape
        k = min(m, n)
        ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
        q = torch.linalg.qr(torch.randn(b, m, k, dtype=ref_dtype)).Q
        v = torch.linalg.qr(torch.randn(b, n, k, dtype=ref_dtype)).Q
        sigma = torch.logspace(0, -10, k, dtype=torch.float64).repeat(b, 1)
        sigma[0] = torch.logspace(0, -1, k, dtype=torch.float64)
        A = ((q * sigma.unsqueeze(-2)) @ v.mH).to(dtype)
        ref = torch.linalg.svdvals(A.to(ref_dtype))
        # S_max = 1, so a backward-stable SVD is accurate to a small multiple of eps in absolute terms; the
        # orthogonality and reconstruction errors also grow with the dimension
        eps = torch.finfo(dtype).eps
        atol = 200 * eps
        vec_atol = 10 * max(m, n) * eps
        U, S, Vh = (t.cpu().to(ref_dtype) for t in torch.linalg.svd(A.to(device), full_matrices=full_matrices))
        self.assertEqual(S.real, ref, atol=atol, rtol=0)
        self.assertEqual(torch.linalg.svdvals(A.to(device)).cpu().double(), ref, atol=atol, rtol=0)
        self.assertEqual(U.mH @ U, torch.eye(U.shape[-1], dtype=ref_dtype).expand_as(U.mH @ U), atol=vec_atol, rtol=0)
        self.assertEqual(Vh @ Vh.mH, torch.eye(Vh.shape[-2], dtype=ref_dtype).expand_as(Vh @ Vh.mH), atol=vec_atol, rtol=0)
        self.assertEqual((U[..., :k] * S.unsqueeze(-2)) @ Vh[..., :k, :], A.to(ref_dtype), atol=vec_atol, rtol=0)


@unittest.skipIf(not torch.cuda.is_available(), 'CUDA required')
class TestLinalgCudaOnly(_TestLinalgMixin, TestCase):
    """CUDA/ROCm-specific linalg tests (TunableOp, backend library selection)."""
    hw_classification = HardwareClassification.CUDA

    @preserves_device_selection
    def setUp(self):
        super().setUp()

    @contextlib.contextmanager
    def _tunableop_ctx(self):
        # Initialize and then tear down TunableOp
        import glob
        import os
        prev_cublaslt_count = (
            torch.cuda.tunable.get_cublaslt_requested_algo_count()
            if torch.cuda.is_available()
            else None
        )
        self._set_tunableop_defaults()
        torch.cuda.tunable._clear_all()
        torch.cuda.tunable.enable(True)

        try:
            yield
        finally:
            # disables TunableOp
            torch.cuda.tunable.enable(False)
            torch.cuda.tunable.record_untuned_enable(False)
            if prev_cublaslt_count is not None:
                torch.cuda.tunable.set_cublaslt_requested_algo_count(
                    prev_cublaslt_count
                )

            # clean up, remove any files that were generated
            results_filename = torch.cuda.tunable.get_filename()
            results_filename_pattern, _, _ = results_filename.rpartition('.')
            untuned_filename = get_tunableop_untuned_filename()
            untuned_filename_pattern, _, _ = untuned_filename.rpartition('.')
            patterns = [f"{results_filename_pattern[:-1]}*.csv", f"{untuned_filename_pattern[:-1]}*.csv"]
            files = [f for pattern in patterns for f in glob.glob(pattern)]
            for file in files:
                try:
                    os.remove(file)
                except FileNotFoundError:
                    pass

            # undo all the environment variables set
            # loop through a list of potentially used
            # environment variables.
            env_list = ["PYTORCH_TUNABLEOP_BLAS_LOG",
                        "PYTORCH_TUNABLEOP_UNTUNED_FILENAME"]
            for env in env_list:
                try:
                    del os.environ[env]
                except KeyError:
                    pass

    def _set_tunableop_defaults(self):
        if not torch.cuda.is_available():
            # TunableOp not supported on CPU at this time.
            return

        # disable TunableOp and restore to default values
        torch.cuda.tunable.enable(False)
        # The results manager is a process-global initialized once, so entries
        # outlive the test that tuned them. Per-test filenames isolate the files
        # but not this, leaving tests that share a shape order-dependent.
        torch.cuda.tunable._clear_all()
        torch.cuda.tunable.record_untuned_enable(False)
        # Process-global, so leaving these on would change every later test.
        torch.cuda.tunable._nearest_match_enable(False)
        torch.cuda.tunable._record_borrowed_enable(False)
        torch.cuda.tunable.wildcard_fallback_enable(False)
        torch.cuda.tunable.tuning_enable(True)
        torch.cuda.tunable.set_max_tuning_duration(30)
        torch.cuda.tunable.set_max_tuning_iterations(100)
        torch.cuda.tunable.set_cublaslt_requested_algo_count(8)
        torch.cuda.tunable.set_rotating_buffer_size(-1)
        torch.cuda.tunable.set_numerical_check_tolerances(False)
        ordinal = torch.cuda.current_device()

        # Set filenames to be unique on a per test basis
        import os
        unique_id = self.id().split(".")[-1]
        torch.cuda.tunable.set_filename(f"tunableop_results_{unique_id}_{ordinal}.csv")
        # ordinal gets automatically appended
        os.environ["PYTORCH_TUNABLEOP_UNTUNED_FILENAME"] = f"tunableop_untuned_{unique_id}_.csv"

    def _compare_untuned_tuned_entries(self, untuned_filename=None, tuned_filename=None):
        # Compare the entries of untuned and tuned Tunableop results
        # file. Verify that for each Op+Param Signature in the untuned file
        # there is a matching one in the tuned results file.
        import csv
        ok = False
        ordinal = torch.cuda.current_device()
        if untuned_filename is None:
            untuned_filename = get_tunableop_untuned_filename()
        if tuned_filename is None:
            tuned_filename = torch.cuda.tunable.get_filename()

        with open(untuned_filename) as file1:
            with open(tuned_filename) as file2:
                untuned_reader = csv.reader(file1)
                untuned_csv_entries = {(row[0], row[1]) for row in untuned_reader}

                tuned_reader = csv.reader(file2)
                result_csv_entries = {
                    (row[0], row[1])
                    for row in tuned_reader
                    if row and row[0] != "Validator"
                }

                missing = untuned_csv_entries - result_csv_entries

                if missing:
                    ok = False
                else:
                    ok = True

        return ok

    @skipCUDAIfNotRocm  # Skipping due to SM89 OOM in CI, UT doesn't do much on NV anyways
    @dtypes(*floating_types_and(torch.half))
    @precisionOverride({torch.float16: 1e-1})  # TunableOp may occasionally find less precise solution
    def test_matmul_small_brute_force_tunableop(self, device, dtype):
        import os
        # disable tunableop buffer rotation for all tests everywhere, it can be slow
        # We set the TunableOp numerical check environment variable here because it is
        # possible to hit some invalid numerical solutions due to the small matrix sizes.

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            # Numerical check adds significant overhead, unsure if this is needed
            # or if there was a transient problem at the time.
            # if dtype is torch.half:
            #     os.environ["PYTORCH_TUNABLEOP_NUMERICAL_CHECK"] = "1"
            ordinal = torch.cuda.current_device()

            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            make_arg = partial(make_tensor, device=device, dtype=dtype)
            # Using gen_sizes_matmul(2) to ensure we cover
            # 'NN', 'TN', 'TT', and 'NN' cases.
            for (size_x, size_y), nctg_x, nctg_y in product(self.gen_sizes_matmul(2, y_dim=3),
                                                            (True, False), (True, False)):
                x = make_arg(size_x, noncontiguous=nctg_x)
                y = make_arg(size_y, noncontiguous=nctg_y)
                self.check_single_matmul(x, y)

            filename1 = torch.cuda.tunable.get_filename()
            unique_id = self.id().split(".")[-1]
            ordinal = torch.cuda.current_device()
            if filename1 != f"tunableop_results_{unique_id}_{ordinal}.csv":
                raise AssertionError(f"filename mismatch: {filename1}")
            if len(torch.cuda.tunable.get_results()) <= 0:
                raise AssertionError("expected tunable results to be non-empty")

            self.assertTrue(os.path.exists(filename1))
            # We need to reset the filename to the default value so we can properly
            # clean up intermediate files
            self._set_tunableop_defaults()

    @dtypes(torch.float)
    def test_rerun_rewrites_results_file_tunableop(self, device, dtype):
        import os
        # Each run deletes its results file on exit, so a rerun of the same test
        # in the same process must write a new one.
        for _ in range(2):
            with self._tunableop_ctx():
                torch.cuda.tunable.set_max_tuning_duration(1)
                torch.cuda.tunable.set_max_tuning_iterations(1)
                A = make_tensor((17, 17), device=device, dtype=dtype)
                torch.mm(A, A)
                self.assertTrue(os.path.exists(torch.cuda.tunable.get_filename()))

    @dtypes(torch.half)
    def test_matmul_offline_tunableop(self, device, dtype):
        import os
        # Main offline tunableop test
        # NOTE: The offline tuning does not support certain tensor
        # shapes as noted below. Submatrics / matrix slices are
        # not supported at all.

        def has_any_dim_size_one(tensor: torch.Tensor):
            """Check if any dimension of a PyTorch tensor has size 1."""
            return any(dim == 1 for dim in tensor.shape)

        def is_mm_compatible(A, B):
            """Check if two matrices A and B are compatible for torch.mm."""
            return A.dim() == 2 and B.dim() == 2 and A.shape[1] == B.shape[0]

        def is_bmm_compatible(A, B):
            """Check if two 3D tensors are compatible for torch.bmm."""
            return (
                A.dim() == 3 and B.dim() == 3 and
                A.shape[0] == B.shape[0] and  # Batch size must match
                A.shape[2] == B.shape[1]  # Inner dimensions must align
            )

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)

            ordinal = torch.cuda.current_device()

            # record GEMM
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)
            self.assertTrue(torch.cuda.tunable.record_untuned_is_enabled())

            make_arg = partial(make_tensor, device=device, dtype=dtype)
            # offline tuning only handles matmuls on two dimensional tensors
            # matmul that require broadcasting are
            # not supported either.
            # Below we check the different transA and transB combinations.
            for (size_x, size_y) in self.gen_sizes_matmul(x_dim=2, y_dim=2, matrix_size=4):
                x = make_arg(size_x, noncontiguous=False)
                y = make_arg(size_y, noncontiguous=False)

                if is_mm_compatible(x, y):
                    self.check_single_matmul(x, y)
                else:
                    continue

                if is_mm_compatible(x.t(), y):
                    self.check_single_matmul(x.t(), y)
                else:
                    continue

                if is_mm_compatible(x, y.t()):
                    self.check_single_matmul(x, y.t())
                else:
                    continue

                if is_mm_compatible(x.t(), y.t()):
                    self.check_single_matmul(x.t(), y.t())
                else:
                    continue

            # offline tuning only handles batched matmuls on
            # three dimensional tensors
            # matmul that require broadcasting are
            # not supported either.
            # Below we check the different transA and transB combinations.
            for (size_x, size_y) in self.gen_sizes_matmul(x_dim=3, y_dim=3, matrix_size=4):
                x = make_arg(size_x, noncontiguous=False)
                y = make_arg(size_y, noncontiguous=False)

                if has_any_dim_size_one(x) or has_any_dim_size_one(y):
                    continue

                if is_bmm_compatible(x, y):
                    self.check_single_matmul(x, y)
                else:
                    continue

                if is_bmm_compatible(x.transpose(1, 2), y):
                    self.check_single_matmul(x.transpose(1, 2), y)
                else:
                    continue

                if is_bmm_compatible(x, y.transpose(1, 2)):
                    self.check_single_matmul(x, y.transpose(1, 2))
                else:
                    continue

                if is_bmm_compatible(x.transpose(1, 2), y.transpose(1, 2)):
                    self.check_single_matmul(x.transpose(1, 2), y.transpose(1, 2))
                else:
                    continue

            self.assertTrue(torch.cuda.tunable.is_enabled())
            self.assertTrue(torch.cuda.tunable.tuning_is_enabled() is False)

            untuned_filename = get_tunableop_untuned_filename()

            # tuning the untuned GEMMs in file
            torch.cuda.tunable.tuning_enable(True)
            torch.cuda.tunable.record_untuned_enable(False)

            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            ref_results = len(torch.cuda.tunable.get_results())
            torch.cuda.tunable.tune_gemm_in_file(untuned_filename)
            new_results = len(torch.cuda.tunable.get_results())

            self.assertGreater(new_results - ref_results, 0)

            results_filename = torch.cuda.tunable.get_filename()
            self.assertTrue(os.path.exists(results_filename))

            # Compare Param Signature of untuned and tuned results
            ok = self._compare_untuned_tuned_entries()
            self.assertTrue(ok)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @dtypes(e4m3_type, e5m2_type)
    @decorateIf(unittest.skip("CUDA does not support e5m2 x e5m2 scaled GEMM"),
                lambda p: not TEST_WITH_ROCM and p["dtype"] is e5m2_type)
    def test_scaled_gemm_offline_tunableop(self, device, dtype):
        if not TEST_WITH_ROCM and dtype is e5m2_type:
            raise unittest.SkipTest("CUDA does not support e5m2 x e5m2 scaled GEMM")

        import os
        # This test is the offline version of test_scaled_gemm_tunableop

        with self._tunableop_ctx():
            ordinal = torch.cuda.current_device()
            torch.cuda.tunable.set_rotating_buffer_size(0)

            # record GEMM
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)
            self.assertTrue(torch.cuda.tunable.record_untuned_is_enabled())

            # Scaled GEMM parameters
            fillA = 0.25
            fillB = 0.75
            n = 16
            m = 32
            k = 64
            scaleA = torch.tensor(0.8, device=device)
            scaleB = torch.tensor(0.9, device=device)

            dtypeA = dtypeB = dtype
            matA = torch.full((m, k), fillA, dtype=dtypeA, device=device)
            matB = torch.full((n, k), fillB, dtype=dtypeB, device=device).t()

            # Summary of bias types that are supported:
            # - bias vector not supported when out_dtype = fp32
            # - bias_dtype allowed in PyTorch are Half or BFloat16
            # - bias_dtype in hipBLASLt restrictions can be found here:
            #   https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/api-reference.html
            fillbias = 0.10
            biasf16 = torch.full((n,), fillbias, dtype=torch.half, device=device)
            biasbf16 = torch.full((n,), fillbias, dtype=torch.bfloat16, device=device)

            # out_dtype = dtype
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=dtype)
            # out_dtype = dtype with bias vector
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=dtype, bias=biasf16)
            # out_dtype = float32
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.float32)
            # out_dtype = bfloat16
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16)
            # out_dtype = bfloat16 with bias vector
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16, bias=biasbf16)
            # out_dtype = float16
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.half)

            # rowwise scaling, only supported for this dtype combination
            if dtype is e4m3_type:
                scaleA = torch.ones((matA.shape[0], 1), device=device)
                scaleB = torch.ones((1, matB.shape[1]), device=device)
                torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16)

            self.assertTrue(torch.cuda.tunable.is_enabled())
            self.assertTrue(torch.cuda.tunable.tuning_is_enabled() is False)

            untuned_filename = get_tunableop_untuned_filename()

            # tuning the untuned GEMMs in file
            torch.cuda.tunable.tuning_enable(True)
            torch.cuda.tunable.record_untuned_enable(False)

            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            ref_results = len(torch.cuda.tunable.get_results())
            torch.cuda.tunable.tune_gemm_in_file(untuned_filename)
            new_results = len(torch.cuda.tunable.get_results())

            # This stores total number of cumulative results
            total_num_results = new_results - ref_results

            # Rowwise case will have an extra solution
            if dtype is e4m3_type:  # rowwise
                count = 7 if TEST_WITH_ROCM or IS_SM90 else 6
            else:
                count = 6
            self.assertEqual(total_num_results, count)

            results_filename = torch.cuda.tunable.get_filename()
            self.assertTrue(os.path.exists(results_filename))

            # Compare Param Signature of untuned and tuned results
            ok = self._compare_untuned_tuned_entries()
            self.assertTrue(ok)

    @unittest.skipIf(not TEST_MULTIGPU, "Requires at least 2 GPUs")
    @dtypes(torch.float)
    def test_matmul_offline_mgpu_tunableop(self, device, dtype):
        # Offline tuning with multiple GPUs.
        # Case where you record GEMMs on one GPU, but then tune
        # on multiple GPUs
        import os

        with self._tunableop_ctx():
            # Use all available GPUs for this test
            total_gpus = torch.cuda.device_count()

            ordinal = torch.cuda.current_device()

            # Untuned filename has unique id, but results file
            # does not because it is executed in a subprocess
            untuned_filename = get_tunableop_untuned_filename()
            torch.cuda.tunable.set_filename(f"tunableop_results{ordinal}.csv")

            #  turn on untuned GEMM recording and turn off tuning
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)

            # Choose matrix sizes that have not been used before
            m = n = k = 23

            # Create at least one GEMM per GPU, so when the GEMMs
            # are distributed to the GPUs there is at least one
            # GEMM per GPU.
            for g in range(1, total_gpus + 1):
                A = torch.rand(m * g, k * g, device=device, dtype=dtype)
                B = torch.rand(k * g, n * g, device=device, dtype=dtype)
                C = torch.matmul(A, B)

            # check the untuned file was written and make sure that it is not zero
            self.assertTrue(os.path.exists(untuned_filename))
            self.assertGreater(os.path.getsize(untuned_filename), 0)

            # Perform multi-GPU tuning
            torch.cuda.tunable.mgpu_tune_gemm_in_file(untuned_filename, total_gpus)

            # check the results files where written, one per gpu
            # Check that the results file is not empty and store
            # that in a local variable for the next loop.
            for i in range(total_gpus):
                result_filename = f"tunableop_results{i}.csv"
                self.assertTrue(os.path.exists(result_filename))
                self.assertGreater(os.path.getsize(result_filename), 0)
                if i == 0:  # Store for next loop
                    result_size = os.path.getsize(result_filename)

            # Check the full results files was written, one per gpu
            # check that the size of the full results file for
            # GPU 0 is greater than that of the individual results
            # for GPU 0.
            # Lastly, check that all tunableop_results_full{i} have
            # the same size as tunableop_results_full0.
            for i in range(total_gpus):
                result_full_filename = f"tunableop_results_full{i}.csv"
                self.assertTrue(os.path.exists(result_full_filename))
                if i == 0:  # Store for next subsequent iterations
                    result_full_size = os.path.getsize(result_full_filename)
                    self.assertGreater(result_full_size, result_size)
                self.assertEqual(os.path.getsize(result_full_filename), result_full_size)

    @dtypes(torch.float)
    def test_rotating_buffer_tunableop(self, device, dtype):
        # Test the TunableOp rotating buffer API
        # Test the default value, will return the l2_cache_size
        self._set_tunableop_defaults()
        l2_cache_size = torch.cuda.tunable.get_rotating_buffer_size()
        self.assertGreater(l2_cache_size, 0)
        # Test zero
        torch.cuda.tunable.set_rotating_buffer_size(0)
        self.assertEqual(torch.cuda.tunable.get_rotating_buffer_size(), 0)
        # Test one MB
        torch.cuda.tunable.set_rotating_buffer_size(1)
        self.assertEqual(torch.cuda.tunable.get_rotating_buffer_size(), 1024 * 1024)
        # Test negative value, which will return the l2 cache size
        torch.cuda.tunable.set_rotating_buffer_size(-1)
        self.assertEqual(torch.cuda.tunable.get_rotating_buffer_size(), l2_cache_size)

    @skipIfRocm
    @dtypes(torch.float)
    def test_cublaslt_requested_algo_count_tunableop(self, device, dtype):
        import os
        env_key = "PYTORCH_TUNABLEOP_CUBLASLT_REQUESTED_ALGO_COUNT"
        prev_env = os.environ.pop(env_key, None)
        self._set_tunableop_defaults()
        original = torch.cuda.tunable.get_cublaslt_requested_algo_count()
        try:
            torch.cuda.tunable.set_cublaslt_requested_algo_count(7)
            self.assertEqual(torch.cuda.tunable.get_cublaslt_requested_algo_count(), 7)
            torch.cuda.tunable.set_cublaslt_requested_algo_count(1)
            self.assertEqual(torch.cuda.tunable.get_cublaslt_requested_algo_count(), 1)
            torch.cuda.tunable.set_cublaslt_requested_algo_count(0)
            self.assertEqual(torch.cuda.tunable.get_cublaslt_requested_algo_count(), 1)
            torch.cuda.tunable.set_cublaslt_requested_algo_count(-7)
            self.assertEqual(torch.cuda.tunable.get_cublaslt_requested_algo_count(), 1)
        finally:
            torch.cuda.tunable.set_cublaslt_requested_algo_count(original)
            if prev_env is not None:
                os.environ[env_key] = prev_env

    @dtypes(torch.float)
    def test_bmm_tunableop(self, device, dtype):
        # buffer rotation (on by default) with strided batched gemm tunableop was causing a mem fault
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(10)
            # Make sure the rotating buffer is not zero, otherwise this test does nothing useful.
            rotating_buffer = torch.cuda.tunable.get_rotating_buffer_size()
            self.assertGreater(rotating_buffer, 0)
            # the following 3 cases cover all previous failure cases and are here to catch regressions
            B = 16
            N = M = K = 256
            dtype = torch.bfloat16
            device = torch.device("cuda:0")
            # case 1
            i1 = torch.randn((B, N, M), device=device, dtype=dtype)
            i2 = torch.randn((B, M, K), device=device, dtype=dtype)
            out = torch.bmm(i1, i2)
            # case 2
            i1 = torch.randn((B, N, M), device=device, dtype=dtype)
            i1 = torch.permute(i1, (1, 2, 0))
            i2 = torch.randn((B, M, K), device=device, dtype=dtype)
            i2 = torch.permute(i2, (1, 0, 2))
            out = torch.bmm(i1, i2)
            # case 3
            i1 = torch.randn((N, B, M), device=device, dtype=dtype)
            i1 = torch.permute(i1, (1, 0, 2))
            i2 = torch.randn((M, B, K), device=device, dtype=dtype)
            i2 = torch.permute(i2, (1, 2, 0))
            out = torch.bmm(i1, i2)
            # case 4
            input_tensor = torch.rand((1920, 1, 100), device=device, dtype=dtype)
            input_tensor = torch.as_strided(
                input_tensor, size=(1920, 1, 100), stride=(100, 100, 1)
            )
            batch1_tensor = torch.rand((1920, 256, 512), device=device, dtype=dtype)
            batch1_tensor = torch.as_strided(
                batch1_tensor, size=(1920, 256, 512), stride=(512, 983040, 1)
            )
            batch2_tensor = torch.rand((1920, 512, 100), device=device, dtype=dtype)
            batch2_tensor = torch.as_strided(
                batch2_tensor, size=(1920, 512, 100), stride=(51200, 100, 1)
            )
            out = torch.baddbmm(input_tensor, batch1_tensor, batch2_tensor)
            # case 5
            q = torch.randn([16, 16, 1024, 64], device=device, dtype=dtype)
            k = torch.randn([16, 16, 1024, 64], device=device, dtype=dtype)
            q_chunks = q.split(512, dim=-2)
            k_chunks = k.split(64, dim=-2)
            C = torch.matmul(q_chunks[0], k_chunks[0])

    @dtypes(torch.bfloat16)
    def test_numeric_check_leak_tunableop(self, device, dtype):
        from torch.testing._internal.common_utils import CudaMemoryLeakCheck
        # run operator first without tuning to ensure all libs are loaded,
        # otherwise false positive mem leak
        B = 5
        N = M = K = 29
        device = torch.device("cuda:0")
        i1 = torch.randn((B, N, M), device=device, dtype=dtype)
        i2 = torch.randn((B, M, K), device=device, dtype=dtype)
        out = torch.bmm(i1, i2)

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            # enable tunableop numeric check via API.
            torch.cuda.tunable.set_numerical_check_tolerances(True, 0.1, 0.1)

            ordinal = torch.cuda.current_device()

            iterations = torch.cuda.tunable.get_max_tuning_iterations()
            torch.cuda.tunable.set_max_tuning_iterations(10)
            with CudaMemoryLeakCheck(self):
                out = torch.bmm(i1, i2)
                torch.cuda.tunable.set_max_tuning_iterations(iterations)
                torch.cuda.tunable.enable(False)

    @skipCUDAIfNotRocm
    @dtypes(torch.float)
    def test_validator_tunableop_rocm(self, device, dtype):
        # Test that the validator on ROCM has exactly 5 lines
        # Format of the Validator is as follows:
        # Validator,PT_VERSION,X.Y.Z.
        # Validator,ROCBLAS_VERSION,X.Y,Z
        # Validator,HIPBLASLT_VERSION,X,Y.Z
        # Validator,ROCM_Version,X,Y.Z
        # Validator,GCN_ARCH_NAME,<architecture name>
        validator_num_lines = 5

        with self._tunableop_ctx():
            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_iterations(1)

            N = M = K = 4
            A = torch.randn(N, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            C = torch.matmul(A, B)
            self.assertEqual(len(torch.cuda.tunable.get_validators()), validator_num_lines)

            validators = get_tunableop_validators()
            # Check for rocBLAS and hipBLASLt
            self.assertTrue("ROCBLAS_VERSION" in validators)
            # format: [major].[minor].[patch].[tweak].[commit id]
            self.assertTrue(re.match(r'^\d+[a-z0-9.]+$', validators["ROCBLAS_VERSION"]))
            self.assertTrue("HIPBLASLT_VERSION" in validators)
            self.assertTrue(re.match(r'^\d+-[a-z0-9]+$', validators["HIPBLASLT_VERSION"]))

    @skipIfRocm
    @dtypes(torch.float)
    def test_validator_tunableop_cuda(self, device, dtype):
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            A = torch.randn(4, 4, device=device, dtype=dtype)
            B = torch.randn(4, 4, device=device, dtype=dtype)
            torch.matmul(A, B)

            validators = get_tunableop_validators()
            for key in ("PT_VERSION", "CUBLASLT_VERSION", "CUDA_DEVICE"):
                self.assertIn(key, validators)

            self.assertRegex(validators["CUBLASLT_VERSION"], r"^\d+$")
            self.assertRegex(validators["CUDA_DEVICE"], r"^\d+\.\d+:.+")

    @dtypes(torch.half)
    def test_minimum_tuning_iteration_tunableop(self, device, dtype):
        # Make sure that there is at least one tuning iteration occurs
        # when the max tuning duration and max tuning iteration are set
        # to zero.
        with self._tunableop_ctx():
            # Tune a single GEMM and verify that we get a new tuning result
            torch.cuda.tunable.set_max_tuning_duration(0)
            torch.cuda.tunable.set_max_tuning_iterations(0)

            # Reference number of results
            ref_num_results = len(torch.cuda.tunable.get_results())

            N = M = K = 8
            A = torch.randn(N, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            C = torch.matmul(A, B)

            # This stores total number of cumulative results
            total_num_results = len(torch.cuda.tunable.get_results())

            # There must be a new tuning result
            self.assertEqual((total_num_results - ref_num_results), 1)

    @dtypes(torch.half)
    def test_matmul_check_entries_tunableop(self, device, dtype):
        # Tune a couple of matrix multiplies
        # Verify we get the correct number of results
        with self._tunableop_ctx():
            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # Reference number of results
            ref_num_results = len(torch.cuda.tunable.get_results())

            # Execute matrix multiplies. We intentionally throw in M list the same index
            # twice. The CSV file should only get unique GEMMs
            count_matmul = 4
            K = 64
            for M in [32, 64, 32]:
                for N in [32, 64]:
                    A = torch.randn(N, K, device=device, dtype=dtype)
                    B = torch.randn(K, M, device=device, dtype=dtype)
                    C = torch.matmul(A, B)

            # This stores total number of cumulative results
            total_num_results = len(torch.cuda.tunable.get_results())

            # Take the difference to calculate the number of results from
            # the this test and verify that it agrees with the number of
            # GEMMs.
            self.assertEqual((total_num_results - ref_num_results), count_matmul)

    @skipIfRocm
    @dtypes(torch.bfloat16)
    def test_cublaslt_candidate_tunableop(self, device, dtype):
        if not torch.cuda.is_bf16_supported():
            raise unittest.SkipTest("bfloat16 not supported on this CUDA device")

        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        import textwrap

        # Create the results file in the parent so we can always clean it up,
        # even if the subprocess is killed before its own teardown runs.
        results_dir = tempfile.mkdtemp(prefix="tunableop_cublaslt_candidate_")
        results_filename = os.path.join(results_dir, "results.csv")

        script = textwrap.dedent(
            """
            import torch

            results_filename = {results_filename!r}
            try:
                torch.cuda.tunable.enable(False)
                torch.cuda.tunable.record_untuned_enable(False)
                torch.cuda.tunable.tuning_enable(True)
                torch.cuda.tunable.set_max_tuning_duration(1)
                torch.cuda.tunable.set_max_tuning_iterations(3)
                torch.cuda.tunable.set_cublaslt_requested_algo_count(8)
                torch.cuda.tunable.set_rotating_buffer_size(0)
                torch.cuda.tunable.set_numerical_check_tolerances(False)
                torch.cuda.tunable.set_filename(results_filename, False)
                torch.cuda.tunable.enable(True)

                device = {device!r}
                dtype = {dtype}

                A = torch.randn(128, 256, device=device, dtype=dtype)
                B = torch.randn(256, 96, device=device, dtype=dtype)
                torch.matmul(A, B)

                X = torch.randn(512, 512, device=device, dtype=dtype)
                W = torch.randn(512, 512, device=device, dtype=dtype)
                bias = torch.randn(512, device=device, dtype=dtype)
                torch.nn.functional.linear(X, W, bias)

                for b, m, k, n in (
                        (8, 128, 256, 192),
                        (16, 128, 256, 256),
                        (8, 256, 256, 256),
                        (2, 512, 512, 512)):
                    batch_A = torch.randn(b, m, k, device=device, dtype=dtype)
                    batch_B = torch.randn(b, k, n, device=device, dtype=dtype)
                    torch.bmm(batch_A, batch_B)
            finally:
                torch.cuda.tunable.enable(False)
            """
        ).format(results_filename=results_filename, device=device, dtype=dtype)

        env = os.environ.copy()
        env["PYTORCH_TUNABLEOP_VERBOSE"] = "3"
        env["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"] = "out"
        try:
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env=env,
                cwd=os.path.dirname(__file__),
                check=True,
            )
        finally:
            shutil.rmtree(results_dir, ignore_errors=True)

        tuned = parse_tunable_log(result.stdout)
        self.assertGreater(len(tuned), 0, result.stdout)
        self.assertTrue(any(key[0].startswith("GemmTunableOp") for key in tuned), tuned)
        self.assertTrue(
            any(key[0].startswith("GemmStridedBatchedTunableOp") for key in tuned),
            tuned,
        )
        self.assertTrue(any(key[0].startswith("GemmAndBiasTunableOp") for key in tuned), tuned)
        self.assertTrue(
            any(
                info["candidate_count"] > 1
                and any(c.startswith("Gemm_Cublaslt_") for c in info["tried"])
                and len(info["timings"]) > 1
                for info in tuned.values()
            ),
            (tuned, result.stdout),
        )

        for key, info in tuned.items():
            if not info["timings"]:
                continue
            self.assertIn(info["winner"], info["timings"], (key, info, result.stdout))
            winner_time = info["timings"][info["winner"]]
            fastest_time = min(info["timings"].values())
            self.assertEqual(winner_time, fastest_time, (key, info))

    @skipIfRocm
    @dtypes(torch.half)
    def test_invalid_cublaslt_candidate_fallback_tunableop(self, device, dtype):
        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.tuning_enable(False)

            results_filename = torch.cuda.tunable.get_filename()
            validators = torch.cuda.tunable.get_validators()
            with open(results_filename, "w") as file:
                file.writelines(f"Validator,{key},{value}\n" for key, value in validators)
                file.write(
                    "GemmTunableOp_Half_NN,nn_96_128_256_ld_96_256_96,"
                    "Gemm_Cublaslt_id_999999_tile_999999_stages_999999_"
                    "splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_0,0.1\n"
                )

            A = torch.randn(128, 256, device=device, dtype=dtype)
            B = torch.randn(256, 96, device=device, dtype=dtype)
            C = torch.matmul(A, B)
            self.assertEqual(C.shape, (128, 96))

    @skipIfRocm
    @dtypes(torch.bfloat16)
    @parametrize("allow_splitk", [True, False])
    @parametrize("wildcard", [False, True])
    def test_cublaslt_cached_solution_respects_reduction_flags_tunableop(self, device, dtype, allow_splitk, wildcard):
        if not torch.cuda.is_bf16_supported():
            raise unittest.SkipTest("bfloat16 not supported on this CUDA device")

        import subprocess
        import sys
        import tempfile
        import textwrap

        # Tuning under the default flags offers split-K solutions for this
        # shape, including ones that reduce in bf16.
        m, n, k = 64, 64, 8192
        with tempfile.TemporaryDirectory() as results_dir:
            script = textwrap.dedent(
                f"""
                import torch
                torch.cuda.tunable.set_filename({os.path.join(results_dir, "results.csv")!r}, False)
                torch.cuda.tunable.set_cublaslt_requested_algo_count(32)
                torch.cuda.tunable.set_max_tuning_iterations(1)
                torch.cuda.tunable.set_rotating_buffer_size(0)
                torch.cuda.tunable.enable(True)
                A = torch.randn({m}, {k}, device={device!r}, dtype={dtype})
                B = torch.randn({k}, {n}, device={device!r}, dtype={dtype})
                torch.mm(A, B)
                """
            )
            env = dict(os.environ, PYTORCH_TUNABLEOP_VERBOSE="3", PYTORCH_TUNABLEOP_VERBOSE_FILENAME="out")
            log = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True, env=env,
                cwd=os.path.dirname(__file__), check=True
            ).stdout
        (op_sig, params_sig), = parse_tunable_log(log)

        def forbidden(name):
            splitk, red = map(int, re.search(r"_splitk_(\d+)_red_(\d+)_", name).groups())
            # Without reduced precision only red_2 (COMPUTE_TYPE) split-K is allowed, and
            # without split-K no reduction scheme is.
            return splitk > 1 and red not in ((0, 2) if allow_splitk else (0,))

        # Candidates that failed to run during tuning would fall back on any build.
        unsupported = set(re.findall(r"unsupported .* (Gemm_Cublaslt_\S+)", log))
        names = sorted(n for n in set(re.findall(r"Gemm_Cublaslt_\S+", log)) - unsupported if forbidden(n))
        if not names:
            raise unittest.SkipTest(f"cuBLASLt offered no candidate that the flags forbid:\n{log}")
        params_key = re.sub(r"\d+", "*", params_sig) if wildcard else params_sig

        prev_bf16 = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k,
        )
        with self._tunableop_ctx(), blas_library_context("cublaslt"):
            torch.cuda.tunable.tuning_enable(False)
            try:
                torch.cuda.tunable.wildcard_fallback_enable(wildcard)
                with open(torch.cuda.tunable.get_filename(), "w") as file:
                    file.writelines(f"Validator,{key},{value}\n" for key, value in torch.cuda.tunable.get_validators())
                    file.write(f"{op_sig},{params_key},{names[0]},0.1\n")
                self.assertTrue(torch.cuda.tunable.read_file())

                A = torch.randn(m, k, device=device, dtype=dtype)
                B = torch.randn(k, n, device=device, dtype=dtype)
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, allow_splitk)
                # The forbidden solution must be rejected in favor of the untuned path.
                warning = f"TunableOp: the cuBLASLt solution {re.escape(names[0])} uses a reduction scheme"
                with self.assertWarnsOnceRegex(UserWarning, warning):
                    out = torch.mm(A, B)
                torch.cuda.tunable.enable(False)
                ref = torch.mm(A, B)
            finally:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_bf16
                torch.cuda.tunable.wildcard_fallback_enable(False)
        self.assertEqual(out, ref, atol=0, rtol=0, msg=names[0])

    @skipIfRocm
    @dtypes(torch.half)
    def test_cuda_graph_capture_skips_first_tuning_tunableop(self, device, dtype):
        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)
            ref_num_results = len(torch.cuda.tunable.get_results())

            A = torch.randn(64, 64, device=device, dtype=dtype)
            B = torch.randn(64, 64, device=device, dtype=dtype)
            C = torch.empty(64, 64, device=device, dtype=dtype)

            torch.cuda.tunable.enable(False)
            torch.mm(A, B, out=C)
            torch.cuda.synchronize()
            torch.cuda.tunable.enable(True)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.mm(A, B, out=C)
            graph.replay()
            torch.cuda.synchronize()

            self.assertEqual(len(torch.cuda.tunable.get_results()), ref_num_results)

    @dtypes(torch.float)
    def test_disable_tuning_tunableop(self, device, dtype):
        # Test that the Python API for disabling tuning stops
        # additional tunings even when TunableOp is enabled.
        # In other words, test that:
        # PYTORCH_TUNABLEOP_ENABLED=1
        # PYTORCH_TUNABLEOP_TUNING=0
        # is no longer tuning GEMMs.
        with self._tunableop_ctx():
            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # Reference number of results
            ref_num_results = len(torch.cuda.tunable.get_results())

            # Tune one GEMMs to make sure TunableOp is enabled
            M = 11
            N = 13
            K = 17
            A = torch.randn(N, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            C = torch.matmul(A, B)

            # This stores total number of cumulative results
            total_num_results = len(torch.cuda.tunable.get_results())

            # Take the difference to calculate the number of results from
            # this test. There should be one additional tuned GEMM
            self.assertEqual((total_num_results - ref_num_results), 1)

            # New total number of results becomes new reference result
            ref_num_results = total_num_results

            # Now disable further tuning, while keeping TunableOp Enabled
            torch.cuda.tunable.tuning_enable(False)

            # Try to tune one more GEMM
            M = 11
            N = 13
            K = 18
            A = torch.randn(N, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            C = torch.matmul(A, B)

            # Take the difference to calculate the number of results from
            # this test. There should be no change in the number of results
            # since tuning is disable.
            self.assertEqual((total_num_results - ref_num_results), 0)

    @dtypes(torch.float)
    @parametrize("trigger", ["tuning_enable", "enable", "record_untuned_enable", "set_filename"])
    def test_results_file_closed_when_writes_stop_tunableop(self, device, dtype, trigger):
        import os

        def tune(n):
            A = torch.randn(n, n + 1, device=device, dtype=dtype)
            B = torch.randn(n + 1, n + 2, device=device, dtype=dtype)
            torch.matmul(A, B)

        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)
            filename = torch.cuda.tunable.get_filename()
            other_filename = filename.replace(".csv", "_other.csv")
            setter, stop_arg, resume_arg = {
                "tuning_enable": (torch.cuda.tunable.tuning_enable, False, True),
                "enable": (torch.cuda.tunable.enable, False, True),
                "record_untuned_enable": (torch.cuda.tunable.record_untuned_enable, True, False),
                "set_filename": (torch.cuda.tunable.set_filename, other_filename, filename),
            }[trigger]

            tune(19)
            self.assertTrue(os.path.exists(filename))

            setter(stop_arg)
            os.remove(filename)
            setter(resume_arg)
            tune(23)

            self.assertTrue(os.path.exists(filename))
            with open(filename) as f:
                lines = [line for line in f.read().splitlines() if line]
            validators = [line for line in lines if line.startswith("Validator,")]
            self.assertEqual(len(validators), len(get_tunableop_validators()))
            self.assertEqual(len(lines) - len(validators), 1)

    @dtypes(torch.float)
    def test_dump_results_on_exit_tunableop(self, device, dtype):
        # Test that the TunableOp results file is created
        # and is NOT empty.
        # To test this we create a subprocess and then
        # execute a matmul from within the subprocess
        import os
        import multiprocessing as mp

        with self._tunableop_ctx():
            filename = torch.cuda.tunable.get_filename()

            # force=True needed according to:
            # https://docs.python.org/3/library/multiprocessing.html#multiprocessing.set_start_method
            # This is because a different test in this process could have
            # already set the start method
            mp.set_start_method("spawn", force=True)

            p = mp.Process(target=tunableop_matmul, args=(device, dtype, filename, False))
            p.start()
            p.join()

            # Make sure the results file exists and that it is not zero.
            self.assertTrue(os.path.exists(filename))
            self.assertTrue(os.path.getsize(filename) > 0)

    @dtypes(torch.bfloat16)
    def test_gemm_bias_tunableop(self, device, dtype):
        # Test GEMM and bias tuning
        with self._tunableop_ctx():
            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # Reference number of results
            ref_num_results = len(torch.cuda.tunable.get_results())

            m = 3
            n = 5
            k = 7
            # 'TN' case
            X = torch.rand(m, k, dtype=dtype, device=device)
            matA = torch.rand(n, k, dtype=dtype, device=device)
            bias = torch.rand(n, dtype=dtype, device=device)

            torch.nn.functional.linear(X, matA, bias)

            # 'NT' case
            X = torch.rand(k, m, dtype=dtype, device=device).t()
            matA = torch.rand(k, n, dtype=dtype, device=device).t()
            bias = torch.rand(n, dtype=dtype, device=device)

            torch.nn.functional.linear(X, matA, bias)

            # This stores total number of cumulative results
            total_num_results = len(torch.cuda.tunable.get_results())

            # There must be a new tuning result
            self.assertEqual((total_num_results - ref_num_results), 2)

    @dtypes(torch.bfloat16)
    def test_gemm_bias_offline_tunableop(self, device, dtype):
        import os
        # This test is the offline version of test_gemm_bias_tunableop
        ordinal = torch.cuda.current_device()

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)

            # record GEMM
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)
            self.assertTrue(torch.cuda.tunable.record_untuned_is_enabled())

            m = 5
            n = 7
            k = 9
            # 'TN' case
            X = torch.rand(m, k, dtype=dtype, device=device)
            matA = torch.rand(n, k, dtype=dtype, device=device)
            bias = torch.rand(n, dtype=dtype, device=device)

            torch.nn.functional.linear(X, matA, bias)

            # 'NT' case
            X = torch.rand(k, m, dtype=dtype, device=device).t()
            matA = torch.rand(k, n, dtype=dtype, device=device).t()
            bias = torch.rand(n, dtype=dtype, device=device)

            torch.nn.functional.linear(X, matA, bias)
            self.assertTrue(torch.cuda.tunable.is_enabled())
            self.assertTrue(torch.cuda.tunable.tuning_is_enabled() is False)

            untuned_filename = get_tunableop_untuned_filename()

            # tuning the untuned GEMMs in file
            torch.cuda.tunable.tuning_enable(True)
            torch.cuda.tunable.record_untuned_enable(False)

            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            ref_results = len(torch.cuda.tunable.get_results())
            torch.cuda.tunable.tune_gemm_in_file(untuned_filename)
            new_results = len(torch.cuda.tunable.get_results())

            # This stores total number of cumulative results
            total_num_results = new_results - ref_results

            # There must be a new tuning results
            self.assertEqual(total_num_results, 2)

            results_filename = torch.cuda.tunable.get_filename()
            self.assertTrue(os.path.exists(results_filename))

            # Compare Param Signature of untuned and tuned results
            ok = self._compare_untuned_tuned_entries()
            self.assertTrue(ok)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @dtypes(e4m3_type, e5m2_type)
    @decorateIf(unittest.skip("CUDA does not support e5m2 x e5m2 scaled GEMM"),
                lambda p: not TEST_WITH_ROCM and p["dtype"] is e5m2_type)
    def test_scaled_gemm_tunableop(self, device, dtype):
        # Test Scaled GEMM tuning.
        # We do not test the full set of scaled GEMM parameters, since
        # hipBLASLt does not support all combinations.
        # Here is a short list of extra parameters that are not tested
        # - amax
        # - use_fast_accum
        # - bias dtype that are different than torch.half
        #
        # Refer to test/test_matmul_cuda for support combinations that are
        # tested by PyTorch
        if not TEST_WITH_ROCM and dtype is e5m2_type:
            raise unittest.SkipTest("CUDA does not support e5m2 x e5m2 scaled GEMM")
        with self._tunableop_ctx():
            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # Reference number of results
            ref_num_results = len(torch.cuda.tunable.get_results())

            # Scaled GEMM parameters
            fillA = 0.25
            fillB = 0.75
            n = 64
            m = 16
            k = 32
            scaleA = torch.tensor(0.8, device=device)
            scaleB = torch.tensor(0.9, device=device)

            dtypeA = dtypeB = dtype
            matA = torch.full((m, k), fillA, dtype=dtypeA, device=device)
            matB = torch.full((n, k), fillB, dtype=dtypeB, device=device).t()

            # Summary of bias types that are supported:
            # - bias vector not supported when out_dtype = fp32
            # - bias_dtype allowed in PyTorch are Half or BFloat16
            # - bias_dtype in hipBLASLt restrictions can be found here:
            #   https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/api-reference.html
            fillbias = 0.10
            biasf16 = torch.full((n,), fillbias, dtype=torch.half, device=device)
            biasbf16 = torch.full((n,), fillbias, dtype=torch.bfloat16, device=device)

            # out_dtype = dtype
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=dtype)
            # out_dtype = dtype with bias vector
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=dtype, bias=biasf16)
            # out_dtype = float32
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.float32)
            # out_dtype = bfloat16
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16)
            # out_dtype = bfloat16 with bias vector
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16, bias=biasbf16)
            # out_dtype = float16
            torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.half)

            # rowwise scaling, only supported for this dtype combination
            if dtype is e4m3_type:
                scaleA = torch.ones((matA.shape[0], 1), device=device)
                scaleB = torch.ones((1, matB.shape[1]), device=device)
                torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16)

            # This stores total number of cumulative results
            total_num_results = len(torch.cuda.tunable.get_results())

            # Rowwise case will have an extra solution
            if dtype is e4m3_type:  # rowwise
                count = 7 if TEST_WITH_ROCM or IS_SM90 else 6
            else:
                count = 6
            self.assertEqual((total_num_results - ref_num_results), count)

    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @dtypes(torch.float)
    def test_bfx9_tunableop(self, device, dtype):
        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)
            a = torch.randn(37, 37, device=device, dtype=dtype)
            b = torch.randn(37, 37, device=device, dtype=dtype)

            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.mm(a, b)
            torch.backends.cuda.matmul.fp32_precision = "bfx9"
            torch.mm(a, b)

            results = torch.cuda.tunable.get_results()
            signatures = (
                ("GemmTunableOp_float_NN", "nn_37_37_37_ld_37_37_37"),
                (
                    "GemmTunableOp_bfx9_NN",
                    "nn_37_37_37_ld_37_37_37_compute_bf16x9_r",
                ),
            )
            for op_signature, params_signature in signatures:
                self.assertIsNotNone(
                    find_tunableop_result(results, op_signature, params_signature)
                )

    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @setBlasBackendsToDefaultFinally
    @dtypes(torch.bfloat16)
    def test_addmm_activation_signature_tunableop(self, device, dtype):
        # GemmAndBiasParams::Signature() must include the activation epilogue,
        # otherwise relu and gelu of one shape share a single TunableOp entry
        # and the kernel tuned for one is replayed for the other.
        if os.getenv("DISABLE_ADDMM_CUDA_LT") == "1":
            self.skipTest("DISABLE_ADDMM_CUDA_LT keeps addmm off the Lt path")
        with self._tunableop_ctx():
            torch.backends.cuda.preferred_blas_library("cublaslt")
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            M, K, N = 32, 64, 128
            x = torch.randn(M, K, device=device, dtype=dtype)
            w = torch.randn(K, N, device=device, dtype=dtype)
            bias = torch.randn(N, device=device, dtype=dtype)

            torch._addmm_activation(bias, x, w, use_gelu=False)
            torch._addmm_activation(bias, x, w, use_gelu=True)

            params_signatures = [
                result[1]
                for result in torch.cuda.tunable.get_results()
                if result[0].startswith("GemmAndBiasTunableOp")
            ]
            if not params_signatures:
                # CUDA always takes the Lt path here, so an empty result is a
                # real failure rather than an unsupported configuration.
                if torch.version.hip:
                    self.skipTest("_addmm_activation did not use the Lt GemmAndBias path")
                self.fail("_addmm_activation did not use the Lt GemmAndBias path")
            relu = [s for s in params_signatures if s.endswith("_act_RELU")]
            gelu = [s for s in params_signatures if s.endswith("_act_GELU")]
            self.assertEqual(
                (len(relu), len(gelu)), (1, 1),
                f"expected one entry per activation epilogue, got {params_signatures}")
            # Same shape, so the two keys may only differ in the epilogue name.
            self.assertEqual(
                relu[0][:-len("RELU")], gelu[0][:-len("GELU")])

            # A self that is not 1-D leaves the bias pointer null on CUDA: any
            # 2-D shape broadcastable to (M, N) once an epilogue is set, and a
            # contiguous (1, N) even without one. They pick a plain epilogue and
            # beta 1 instead of the _BIAS one. ROCm keeps a 2-D self off this path.
            if not torch.version.hip:
                torch._addmm_activation(
                    torch.randn(M, N, device=device, dtype=dtype), x, w, use_gelu=False)
                torch.addmm(torch.randn(1, N, device=device, dtype=dtype), x, w)
                no_bias = sorted(
                    result[1]
                    for result in torch.cuda.tunable.get_results()
                    if result[0].startswith("GemmAndBiasTunableOp")
                    and result[1].endswith("_bias_None")
                )
                # The no-activation one must not borrow the plain addmm key.
                self.assertEqual(
                    no_bias,
                    sorted([relu[0] + "_bias_None",
                            relu[0][:-len("_act_RELU")] + "_bias_None"]),
                    f"expected a bias-free entry with RELU and one without, got {no_bias}")

            # DynamicSignature() builds the wildcard key and has to carry the
            # epilogue too, so it keeps matching the concrete key token for token.
            with torch.cuda.tunable.dynamic_dims_mask(M=True):
                torch._addmm_activation(bias, x, w, use_gelu=True)
            wildcard = [
                result[1]
                for result in torch.cuda.tunable.get_results()
                if result[0].startswith("GemmAndBiasTunableOp") and "*" in result[1]
            ]
            self.assertEqual(len(wildcard), 1, f"expected one wildcard entry, got {wildcard}")
            self.assertTrue(wildcard[0].endswith("_act_GELU"), wildcard[0])

            # ... and the bias token, for the same reason.
            if not torch.version.hip:
                with torch.cuda.tunable.dynamic_dims_mask(M=True):
                    torch._addmm_activation(
                        torch.randn(M, N, device=device, dtype=dtype), x, w, use_gelu=True)
                wildcard_no_bias = [
                    result[1]
                    for result in torch.cuda.tunable.get_results()
                    if result[0].startswith("GemmAndBiasTunableOp")
                    and "*" in result[1] and result[1].endswith("_bias_None")
                ]
                # Both tokens, in order: a wildcard key that kept only one of
                # them would still be the wrong length to match its concrete key.
                self.assertEqual(
                    len(wildcard_no_bias), 1,
                    f"expected one bias-free wildcard entry, got {wildcard_no_bias}")
                self.assertTrue(
                    wildcard_no_bias[0].endswith("_act_GELU_bias_None"),
                    wildcard_no_bias[0])

    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @setBlasBackendsToDefaultFinally
    @dtypes(torch.bfloat16)
    def test_addmm_activation_offline_tunableop(self, device, dtype):
        # The offline tuner has to replay a recorded _addmm_activation GEMM with
        # its epilogue, not as a plain F.linear, or the recorded key never fills.
        if os.getenv("DISABLE_ADDMM_CUDA_LT") == "1":
            self.skipTest("DISABLE_ADDMM_CUDA_LT keeps addmm off the Lt path")
        with self._tunableop_ctx():
            torch.backends.cuda.preferred_blas_library("cublaslt")
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # Record without tuning: both epilogues, plus the bias-free keys on CUDA.
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)

            # nn.Linear-shaped operands. An NN-layout GemmAndBias record makes
            # the offline tuner raise on its transA != transB assertion, which
            # aborts the whole file; that predates this change.
            M, K, N = 32, 64, 128
            x = torch.randn(M, K, device=device, dtype=dtype)
            w = torch.randn(N, K, device=device, dtype=dtype)
            bias = torch.randn(N, device=device, dtype=dtype)
            torch._addmm_activation(bias, x, w.t(), use_gelu=False)
            torch._addmm_activation(bias, x, w.t(), use_gelu=True)
            expected_tokens = ["_act_GELU", "_act_RELU"]
            # A bias == nullptr record has to be replayed with a 2-D self too,
            # both with an epilogue and, for a (1, N) self, without one.
            if not torch.version.hip:
                torch._addmm_activation(
                    torch.randn(M, N, device=device, dtype=dtype), x, w.t(), use_gelu=False)
                torch._addmm_activation(
                    torch.randn(M, N, device=device, dtype=dtype), x, w.t(), use_gelu=True)
                torch.addmm(torch.randn(1, N, device=device, dtype=dtype), x, w.t())
                expected_tokens += [
                    "_act_RELU_bias_None", "_act_GELU_bias_None", "_bias_None"]

            # Check what was recorded rather than that anything was: the file is
            # made by the first untuned record of any op, so a run that fell off
            # the Lt path leaves it holding GemmTunableOp rows, which replay fine
            # and make _compare_untuned_tuned_entries() pass without reaching
            # this code.
            untuned_filename = get_tunableop_untuned_filename()
            recorded = []
            if os.path.exists(untuned_filename):
                with open(untuned_filename) as untuned_file:
                    recorded = [
                        line.strip().split(",")[1]
                        for line in untuned_file
                        if line.startswith("GemmAndBiasTunableOp")
                    ]
            if not recorded:
                # As above: on CUDA nothing recorded is a regression, not an
                # unsupported configuration.
                if torch.version.hip:
                    self.skipTest("_addmm_activation did not use the Lt GemmAndBias path")
                self.fail("_addmm_activation did not use the Lt GemmAndBias path")

            # Both tokens, so that _act_RELU_bias_None is not counted as either
            # _act_RELU or a bias-only record.
            def tokens_of(key):
                act = next((a for a in ("_act_RELU", "_act_GELU") if a in key), "")
                return act + ("_bias_None" if key.endswith("_bias_None") else "")
            self.assertEqual(
                sorted(tokens_of(key) for key in recorded), sorted(expected_tokens),
                f"unexpected set of recorded keys: {recorded}")

            # Tune them offline and check every recorded key got filled.
            torch.cuda.tunable.tuning_enable(True)
            torch.cuda.tunable.record_untuned_enable(False)
            torch.cuda.tunable.tune_gemm_in_file(untuned_filename)

            self.assertTrue(self._compare_untuned_tuned_entries())

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_msg)
    def test_scaled_gemm_blockwise_tunableop(self, device):
        # Exercise the block-scaled scaled GEMM recipes (MXFP8 and NVFP4)
        # through TunableOp. Both recipes dispatch to _scaled_gemm, which
        # routes to the ScaledGemm TunableOp when tuning is enabled. We parse
        # the verbose tuning log to confirm that non-Default candidates are
        # actually tried and timed, and that the fastest candidate wins.
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        import textwrap

        # Create the results file in the parent so we can always clean it up,
        # even if the subprocess is killed before its own teardown runs.
        results_dir = tempfile.mkdtemp(prefix="tunableop_scaled_gemm_blockwise_")
        results_filename = os.path.join(results_dir, "results.csv")

        script = textwrap.dedent(
            """
            import torch
            from torch.testing._internal.common_device_type import e4m3_type
            from torch.testing._internal.common_quantized import (
                _float32_to_float4_e2m1fn_x2, ceil_div, to_blocked,
            )

            results_filename = {results_filename!r}
            device = {device!r}
            m, n, k = 128, 64, 128

            def mxfp8_gemm():
                block = 32
                matA = torch.ones((m, k), dtype=torch.bfloat16, device=device).to(e4m3_type)
                matB = torch.ones((n, k), dtype=torch.bfloat16, device=device).to(e4m3_type)
                scaleA = to_blocked(torch.ones((m, ceil_div(k, block)), dtype=torch.float8_e8m0fnu, device=device))
                scaleB = to_blocked(torch.ones((n, ceil_div(k, block)), dtype=torch.float8_e8m0fnu, device=device))
                torch.nn.functional.scaled_mm(
                    matA, matB.t(),
                    scale_a=scaleA, scale_recipe_a=torch.nn.functional.ScalingType.BlockWise1x32,
                    scale_b=scaleB, scale_recipe_b=torch.nn.functional.ScalingType.BlockWise1x32,
                    swizzle_a=torch.nn.functional.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=torch.nn.functional.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                )

            def nvfp4_gemm():
                block = 16
                # fp4 packs two elements per byte, so the k dimension is halved on-device.
                matA = _float32_to_float4_e2m1fn_x2(torch.ones((m, k), dtype=torch.float32, device=device))
                matB = _float32_to_float4_e2m1fn_x2(torch.ones((n, k), dtype=torch.float32, device=device))
                scaleA = to_blocked(torch.ones((m, ceil_div(k, block)), dtype=e4m3_type, device=device))
                scaleB = to_blocked(torch.ones((n, ceil_div(k, block)), dtype=e4m3_type, device=device))
                global_scale = torch.ones((), dtype=torch.float32, device=device)
                swizzle = [torch.nn.functional.SwizzleType.SWIZZLE_32_4_4, torch.nn.functional.SwizzleType.NO_SWIZZLE]
                recipe = [torch.nn.functional.ScalingType.BlockWise1x16, torch.nn.functional.ScalingType.TensorWise]
                torch.nn.functional.scaled_mm(
                    matA, matB.t(),
                    scale_a=[scaleA, global_scale], scale_recipe_a=recipe,
                    scale_b=[scaleB, global_scale], scale_recipe_b=recipe,
                    swizzle_a=swizzle, swizzle_b=swizzle,
                    output_dtype=torch.bfloat16,
                )

            gemms = [mxfp8_gemm, nvfp4_gemm]
            try:
                torch.cuda.tunable.enable(False)
                torch.cuda.tunable.record_untuned_enable(False)
                torch.cuda.tunable.tuning_enable(True)
                torch.cuda.tunable.set_max_tuning_duration(1)
                torch.cuda.tunable.set_max_tuning_iterations(3)
                torch.cuda.tunable.set_cublaslt_requested_algo_count(8)
                torch.cuda.tunable.set_rotating_buffer_size(0)
                torch.cuda.tunable.set_numerical_check_tolerances(False)
                torch.cuda.tunable.set_filename(results_filename, False)
                torch.cuda.tunable.enable(True)

                for gemm in gemms:
                    gemm()
            finally:
                torch.cuda.tunable.enable(False)
            """
        ).format(results_filename=results_filename, device=device)

        env = os.environ.copy()
        env["PYTORCH_TUNABLEOP_VERBOSE"] = "3"
        env["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"] = "out"
        try:
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env=env,
                cwd=os.path.dirname(__file__),
                check=True,
            )
        finally:
            shutil.rmtree(results_dir, ignore_errors=True)

        tuned = parse_tunable_log(result.stdout)
        self.assertGreater(len(tuned), 0, result.stdout)
        self.assertTrue(
            any(key[0].startswith("ScaledGemmTunableOp") for key in tuned), tuned
        )
        self.assertTrue(
            any(
                info["candidate_count"] > 1
                and any(c.startswith("Gemm_Cublaslt_") for c in info["tried"])
                and len(info["timings"]) > 1
                for info in tuned.values()
            ),
            (tuned, result.stdout),
        )

        for key, info in tuned.items():
            if not info["timings"]:
                continue
            self.assertIn(info["winner"], info["timings"], (key, info, result.stdout))
            winner_time = info["timings"][info["winner"]]
            fastest_time = min(info["timings"].values())
            self.assertEqual(winner_time, fastest_time, (key, info))

    @dtypes(torch.float)
    def test_tf32_tunableop(self, device, dtype):
        with tf32_enabled():
            with self._tunableop_ctx():
                torch.cuda.tunable.set_rotating_buffer_size(0)

                # Reference number of results
                ref_num_results = len(torch.cuda.tunable.get_results())

                N = M = K = 37
                A = torch.randn(N, K, device=device, dtype=dtype)
                B = torch.randn(K, M, device=device, dtype=dtype)
                C = torch.matmul(A, B)

                # This stores total number of cumulative results
                total_num_results = len(torch.cuda.tunable.get_results())

                # There must be a new tuning result
                self.assertEqual((total_num_results - ref_num_results), 1)

                # The results must NOT be from rocBLAS
                # result can be either Default or Hipblaslt
                # Additionally, the Op Signature must be tf32
                last_result = torch.cuda.tunable.get_results()
                found_result = find_tunableop_result(last_result,
                                                     'GemmTunableOp_tf32_NN',
                                                     'nn_37_37_37_ld_37_37_37')
                self.assertTrue(found_result is not None)
                self.assertTrue('Rocblas' not in found_result)


                # Now disable TF32
                torch.backends.cuda.matmul.allow_tf32 = False

                # Update the number of reference results
                ref_num_results = total_num_results

                # Tune the same GEMM again
                C = torch.matmul(A, B)

                # This stores total number of cumulative results
                total_num_results = len(torch.cuda.tunable.get_results())

                # There must be a new tuning result
                self.assertEqual((total_num_results - ref_num_results), 1)

                # The new tuning result must be of type float
                last_result = torch.cuda.tunable.get_results()
                found_result = find_tunableop_result(last_result,
                                                     'GemmTunableOp_float_NN',
                                                     'nn_37_37_37_ld_37_37_37')
                self.assertTrue(found_result is not None)

    @dtypes(torch.float)
    def test_tf32_offline_tunableop(self, device, dtype):
        # This test is the offline version of test_tf32_tunableop
        import os

        with tf32_enabled():
            with self._tunableop_ctx():
                ordinal = torch.cuda.current_device()
                torch.cuda.tunable.set_rotating_buffer_size(0)

                # record GEMM
                torch.cuda.tunable.tuning_enable(False)
                torch.cuda.tunable.record_untuned_enable(True)
                self.assertTrue(torch.cuda.tunable.record_untuned_is_enabled())

                N = M = K = 41
                A = torch.randn(N, K, device=device, dtype=dtype)
                B = torch.randn(K, M, device=device, dtype=dtype)
                C = torch.matmul(A, B)

                # Now disable TF32
                torch.backends.cuda.matmul.allow_tf32 = False
                C = torch.matmul(A, B)

                untuned_filename = get_tunableop_untuned_filename()
                self.assertTrue(os.path.exists(untuned_filename))

                # tuning the untuned GEMMs in file
                torch.cuda.tunable.tuning_enable(True)
                torch.cuda.tunable.record_untuned_enable(False)

                # set these to single iterations to keep it short but still exercise the code
                torch.cuda.tunable.set_max_tuning_duration(1)
                torch.cuda.tunable.set_max_tuning_iterations(1)

                ref_results = len(torch.cuda.tunable.get_results())
                torch.cuda.tunable.tune_gemm_in_file(untuned_filename)
                new_results = len(torch.cuda.tunable.get_results())

                # This stores total number of cumulative results
                total_num_results = new_results - ref_results

                # There must be a new tuning results
                self.assertEqual(total_num_results, 2)

                last_result = torch.cuda.tunable.get_results()
                found_result = find_tunableop_result(last_result,
                                                     'GemmTunableOp_tf32_NN',
                                                     'nn_41_41_41_ld_41_41_41')
                self.assertTrue(found_result is not None)

                found_result = find_tunableop_result(last_result,
                                                     'GemmTunableOp_float_NN',
                                                     'nn_41_41_41_ld_41_41_41')
                self.assertTrue(found_result is not None)

                results_filename = torch.cuda.tunable.get_filename()
                self.assertTrue(os.path.exists(results_filename))

                # Compare Param Signature of untuned and tuned results
                ok = self._compare_untuned_tuned_entries()
                self.assertTrue(ok)

    @dtypes(torch.float16)
    def test_blaslog_tunableop(self, device, dtype):
        # Test that PYTORCH_TUNABLEOP_BLAS_LOG=1 gives
        # an additional column of data with the BLAS
        # parameters in offline and online tuning.
        #
        # We record GEMMs and then check that the
        # BLAS_PARAMS appear in
        # tunableop_untuned CSV file
        # and
        # tunableop_results CSV file
        #
        # NOTE: This is done in a subproceses
        # because in the main process
        # PYTORCH_TUNABLEOP_BLAS_LOG has already
        # been deactivated and its value is sticky
        import os
        import multiprocessing as mp

        with self._tunableop_ctx():
            os.environ["PYTORCH_TUNABLEOP_BLAS_LOG"] = "1"

            # TunableOp is running in a subprocess
            # online tuning needs filename set through API
            # offline tuning needs filename set through environment variable
            result_filename = torch.cuda.tunable.get_filename()
            untuned_filename = get_tunableop_untuned_filename()

            # Offline Tuning case in a subprocess

            # force=True needed according to:
            # https://docs.python.org/3/library/multiprocessing.html#multiprocessing.set_start_method
            # This is because a different test in this process could have
            # already set the start method
            mp.set_start_method("spawn", force=True)

            p = mp.Process(target=tunableop_matmul, args=(device, dtype, None, True))
            p.start()
            p.join()

            # Make sure the results file exists and that it is not zero
            self.assertTrue(os.path.exists(untuned_filename))
            self.assertTrue(os.path.getsize(untuned_filename) > 0)

            # Check that the BLAS PARAMS are in the CSV file
            import csv
            with open(untuned_filename) as file:
                reader = csv.reader(file)
                first_row = next(reader)
                # Check for extra column
                self.assertGreater(len(first_row), 3)
                # Check for YAML entry to the right of
                # BLAS PARAMS
                self.assertTrue("{ function:" in first_row[2])

            # Online tuning case in a subprocess

            # force=True needed according to:
            # https://docs.python.org/3/library/multiprocessing.html#multiprocessing.set_start_method
            # This is because a different test in this process could have
            # already set the start method
            mp.set_start_method("spawn", force=True)

            p = mp.Process(target=tunableop_matmul, args=(device, dtype, result_filename, False))
            p.start()
            p.join()

            # Make sure the results file exists and that it is not zero
            self.assertTrue(os.path.exists(result_filename))
            self.assertGreater(os.path.getsize(result_filename), 0)

            # Check that there BLAS PARAMS are in the CSV file
            with open(result_filename) as file:
                reader = csv.reader(file)
                first_row = next(row for row in reader if row[0] != "Validator")
                # Check for extra column
                self.assertGreater(len(first_row), 5)
                # Check for YAML entry to the right of
                # BLAS PARAMS
                self.assertTrue("{ function:" in first_row[4])

    @dtypes(torch.float)
    def test_mm_submatrix_offline_tunableop(self, device, dtype):
        import os
        # Test offline tuning with submatrices
        # Covers GEMM, ScaledGEMM, and GEMM+bias.
        ordinal = torch.cuda.current_device()

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # record GEMM
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)
            self.assertTrue(torch.cuda.tunable.record_untuned_is_enabled())

            lda = 12
            ldb = 10
            ldc = 14
            n = 8
            m = 4
            k = 2

            # Covers GEMM and Scaled GEMM cases
            # Scaled GEMM is a subset of GEMM cases
            # There might be less confusing ways create submatrices, but this works
            # just fine and covers the four transA, transB combinations.
            # 'TN'
            matA = torch.rand(ldc, lda, dtype=dtype, device=device)
            matB = torch.rand(ldc, ldb, dtype=dtype, device=device).t()
            subA = matA[:m, :k]
            subB = matB[:k, :n]
            torch.mm(subA, subB)

            # 'NN'
            matA = torch.rand(lda, ldc, dtype=dtype, device=device)
            matB = torch.rand(ldc, ldb, dtype=dtype, device=device)
            subA = matA[:m, :k]
            subB = matB[:k, :n]
            torch.mm(subA, subB)

            # 'NT'
            matA = torch.rand(ldc, lda, dtype=dtype, device=device).t()
            matB = torch.rand(ldc, ldb, dtype=dtype, device=device)
            subA = matA[:m, :k]
            subB = matB[:k, :n]
            torch.mm(subA, subB)

            # 'TT'
            matA = torch.rand(k, lda, dtype=dtype, device=device).t()
            matB = torch.rand(ldb, k, dtype=dtype, device=device).t()
            subA = matA[:k, :m]
            subB = matB[:n, :k]
            torch.mm(subA, subB)

            # Cover GEMM+bias case. Also mostly a subset of the regular
            # GEMM case but with a implicit transpose which makes code
            #  path slightly different.
            # 'TN'
            X = torch.rand(ldc, lda, dtype=dtype, device=device)
            matA = torch.rand(ldc, ldb, dtype=dtype, device=device)

            subX = X[:m, :k]
            subA = matA[:n, :k]
            bias = torch.rand(n, dtype=dtype, device=device)

            torch.nn.functional.linear(subX, subA, bias)

            # 'NT'
            X = torch.rand(ldc, lda, dtype=dtype, device=device).t()
            matA = torch.rand(ldc, ldb, dtype=dtype, device=device).t()

            subX = X[:m, :k]
            subA = matA[:n, :k]
            bias = torch.rand(n, dtype=dtype, device=device)

            torch.nn.functional.linear(subX, subA, bias)

            # Strided batch GEMM.
            # 'TN'
            b = 3
            matA = torch.rand(b, ldc, lda, dtype=dtype, device=device)
            matB = torch.rand(b, ldc, ldb, dtype=dtype, device=device).transpose(1, 2)
            subA = matA[:b, :m, :k]
            subB = matB[:b, :k, :n]
            torch.bmm(subA, subB)

            # 'NN'
            matA = torch.rand(b, lda, ldc, dtype=dtype, device=device)
            matB = torch.rand(b, ldc, ldb, dtype=dtype, device=device)
            subA = matA[:b, :m, :k]
            subB = matB[:b, :k, :n]
            torch.bmm(subA, subB)

            # 'NT'
            matA = torch.rand(b, ldc, lda, dtype=dtype, device=device).transpose(1, 2)
            matB = torch.rand(b, ldc, ldb, dtype=dtype, device=device)
            subA = matA[:b, :m, :k]
            subB = matB[:b, :k, :n]
            torch.bmm(subA, subB)

            # 'TT'
            matA = torch.rand(b, k, lda, dtype=dtype, device=device).transpose(1, 2)
            matB = torch.rand(b, ldb, k, dtype=dtype, device=device).transpose(1, 2)
            subA = matA[:b, :k, :m]
            subB = matB[:b, :n, :k]
            torch.bmm(subA, subB)

            self.assertTrue(torch.cuda.tunable.is_enabled())
            self.assertTrue(torch.cuda.tunable.tuning_is_enabled() is False)

            untuned_filename = get_tunableop_untuned_filename()

            # tuning the untuned GEMMs in file
            torch.cuda.tunable.tuning_enable(True)
            torch.cuda.tunable.record_untuned_enable(False)

            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            ref_results = len(torch.cuda.tunable.get_results())
            torch.cuda.tunable.tune_gemm_in_file(untuned_filename)
            new_results = len(torch.cuda.tunable.get_results())

            # This stores total number of cumulative results
            total_num_results = new_results - ref_results

            preferred_blas = str(torch.backends.cuda.preferred_blas_library())
            # With hipBLASLt preferred, the two linear/addmm+bias calls are
            # tracked as GemmAndBias tunables (+2). With rocBLAS preferred,
            # they fall back to regular GEMM signatures and don't add entries.
            expected_num_results = 10 if not TEST_WITH_ROCM or preferred_blas == "_BlasBackend.Cublaslt" else 8
            self.assertEqual(total_num_results, expected_num_results)

            results_filename = torch.cuda.tunable.get_filename()
            self.assertTrue(os.path.exists(results_filename))


            # Compare Param Signature of untuned and tuned results
            ok = self._compare_untuned_tuned_entries()
            self.assertTrue(ok)

    @skipCUDAIfNotRocm
    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @dtypes(torch.float)
    def test_addmm_lt_follows_blas_backend_switch(self, device, dtype):
        # The first addmm in a process ran under rocBLAS; switching to hipBLASLt afterwards must still route
        # linear+bias through the Lt GemmAndBias path (#186873). Run in a fresh process so this addmm is the first.
        import subprocess
        import sys
        import tempfile
        import textwrap

        script = textwrap.dedent(
            f"""
            import torch

            x = torch.rand(4, 2, device={device!r}, dtype={dtype})
            w = torch.rand(8, 2, device={device!r}, dtype={dtype})
            bias = torch.rand(8, device={device!r}, dtype={dtype})
            torch.backends.cuda.preferred_blas_library("cublas")
            torch.nn.functional.linear(x, w, bias)

            if torch.backends.cuda.preferred_blas_library("cublaslt") != torch._C._BlasBackend.Cublaslt:
                raise AssertionError("switching to hipBLASLt did not take effect")
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)
            torch.cuda.tunable.tuning_enable(True)
            torch.cuda.tunable.enable(True)
            torch.nn.functional.linear(x, w, bias)
            torch.cuda.tunable.enable(False)
            for result in torch.cuda.tunable.get_results():
                print(result[0])
            """
        )
        # DISABLE_ADDMM_CUDA_LT overrides the preferred backend, and PYTORCH_TUNABLEOP_*
        # override the tunable setters below (and can preload results), so keep them
        # out of the child.
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTORCH_TUNABLEOP_")}
        env.pop("DISABLE_ADDMM_CUDA_LT", None)
        # TunableOp writes its results file into the cwd at exit.
        cmd = [sys.executable, "-c", script]
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        op_sigs = result.stdout.split()
        self.assertTrue(any(sig.startswith("GemmAndBiasTunableOp") for sig in op_sigs), op_sigs)

    @dtypes(torch.float)
    def test_mm_submatrix_leading_dim_alias_offline_tunableop(self, device, dtype):
        # Regression test for https://github.com/ROCm/TheRock/issues/5553
        # When a sub-matrix's leading dimension coincides with one of the GEMM
        # dimensions (m, n, k), offline tuning used to misclassify it as a tight
        # (non-sub) matrix and silently tuned the wrong shape, dropping the
        # padded leading dimension. Here lda (== n == 6) is padded and differs
        # from its tight value (m == 4), so the recorded and tuned param
        # signatures must match (nt_6_4_2_ld_6_6_6). Before the fix the tuned
        # entry drifted to nt_6_4_2_ld_6_4_6 and this comparison failed.
        import os

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # record a sub-matrix GEMM whose leading dim aliases a GEMM dim
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)
            self.assertTrue(torch.cuda.tunable.record_untuned_is_enabled())

            # n > m so the padded lda (== n) differs from the tight lda (== m)
            n = 6
            m = 4
            k = 2

            # 'NT' -> records GemmTunableOp_<dtype>_NT, nt_6_4_2_ld_6_6_6
            matA = torch.rand(n, n, dtype=dtype, device=device).t()
            matB = torch.rand(n, n, dtype=dtype, device=device)
            subA = matA[:m, :k]
            subB = matB[:k, :n]
            torch.mm(subA, subB)

            untuned_filename = get_tunableop_untuned_filename()

            # tune the recorded GEMM
            torch.cuda.tunable.tuning_enable(True)
            torch.cuda.tunable.record_untuned_enable(False)
            torch.cuda.tunable.set_max_tuning_duration(1)
            torch.cuda.tunable.set_max_tuning_iterations(1)

            torch.cuda.tunable.tune_gemm_in_file(untuned_filename)

            results_filename = torch.cuda.tunable.get_filename()
            self.assertTrue(os.path.exists(results_filename))

            # Every recorded Op+Param signature must appear in the tuned results.
            ok = self._compare_untuned_tuned_entries()
            self.assertTrue(ok)

    @dtypes(torch.float32)
    def test_ops_append_to_existing_file_tunableop(self, device, dtype):
        """If a TunableOp results file already exists (with matching Validator),
        new results should be appended (not overwritten)."""

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)

            # Seed the existing results file with Validator lines + 1 result line
            results_filename = torch.cuda.tunable.get_filename()
            validators = torch.cuda.tunable.get_validators()  # Iterable[Tuple[str, str]]

            seed_lines = []
            # Each (k, v) becomes a "Validator" line
            for k, v in validators:
                seed_lines.append(f"Validator,{k},{v}")

            # One arbitrary, plausible matmul result line
            seed_lines.append(
                "GemmAndBiasTunableOp_float_TN,tn_768_32_1024_ld_1024_1024_768,"
                "Gemm_Hipblaslt_220580,0.0103395"
            )

            with open(results_filename, "w") as f:
                f.write("\n".join(seed_lines) + "\n")

            # Count initial (non-Validator) lines
            with open(results_filename) as f:
                initial_content = f.read()
            initial_lines = [
                l for l in initial_content.split("\n")
                if l and not l.startswith("Validator")
            ]
            initial_count = len(initial_lines)
            self.assertGreater(initial_count, 0)  # we seeded 1 result line

            # Perform ONE simple matmul
            A = torch.randn(27, 43, device=device, dtype=dtype)
            B = torch.randn(43, 39, device=device, dtype=dtype)
            _ = torch.matmul(A, B)

            # Verify that new results were appended to the same file
            with open(results_filename) as f:
                final_content = f.read()
            final_lines = [
                l for l in final_content.split("\n")
                if l and not l.startswith("Validator")
            ]
            final_count = len(final_lines)

            self.assertGreater(final_count, initial_count)

    @dtypes(torch.float32)
    def test_offline_tuning_append_to_existing_file_tunableop(self, device, dtype):
        """If an offline tuning untuned file already exists,
        new untuned GEMMs should be appended (not overwritten).
        """

        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)

            # Enable offline tuning recording mode (record untuned, no tuning)
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)
            self.assertTrue(torch.cuda.tunable.record_untuned_is_enabled())

            # Get the untuned file path
            untuned_filename = get_tunableop_untuned_filename()

            # Seed the existing untuned file with 1 entry
            seed_lines = [
                "GemmTunableOp_float_NT,nt_768_1024_512_ld_1024_1024_768"
            ]

            with open(untuned_filename, "w") as f:
                f.write("\n".join(seed_lines) + "\n")

            # Count initial entries
            with open(untuned_filename) as f:
                initial_content = f.read()
            initial_lines = [l.strip() for l in initial_content.split("\n") if l.strip()]
            initial_count = len(initial_lines)
            self.assertGreater(initial_count, 0)  # we seeded 1 entry

            # Perform a matmul with different dimensions
            A = torch.randn(41, 59, device=device, dtype=dtype)
            B = torch.randn(59, 31, device=device, dtype=dtype)
            _ = torch.matmul(A, B)

            # Verify that new untuned entries were appended to the same file
            with open(untuned_filename) as f:
                final_content = f.read()
            final_lines = [l.strip() for l in final_content.split("\n") if l.strip()]
            final_count = len(final_lines)

            # The file should have more entries (appended), not the same or fewer (overwritten)
            self.assertGreater(final_count, initial_count)

            # Verify the seeded entry is still present (proving it wasn't overwritten)
            self.assertIn(seed_lines[0], final_content)

    @dtypes(torch.float32)
    def test_matmul_empty_existing_file_tunableop(self, device, dtype):
        """ Test that if an existing results file is empty/corrupted, then the default behaviour should hold """
        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            results_filename = torch.cuda.tunable.get_filename()

            # Pre-create an empty results file
            with open(results_filename, 'w') as f:
                pass  # Empty file

            # Use unique random inputs for this test
            A = torch.randn(37, 53, device=device, dtype=dtype)
            B = torch.randn(53, 29, device=device, dtype=dtype)

            # Direct matmul
            C = torch.matmul(A, B)

            with open(results_filename) as f:
                content = f.read()
                self.assertIn("Validator", content)
                result_lines = [l for l in content.split('\n')
                                if l and not l.startswith('Validator')]
                self.assertGreater(len(result_lines), 0)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @dtypes(e4m3_type)
    def test_rowwise_scaled_gemm_numerics_tunableop(self, device, dtype):
        # Test Scaled GEMM rowwise numerics
        # Compute rowwise scaled_gemm via non-TunableOp code path
        # compare it with rowwise scaled_gemm via TunableOp Default
        # code path.
        n = m = k = 16
        matA = torch.randn((m, k), dtype=torch.half, device=device).to(dtype)
        matB = torch.randn((n, k), dtype=torch.half, device=device).to(dtype).t()

        scaleA = torch.randn((matA.shape[0], 1), device=device)
        scaleB = torch.randn((1, matB.shape[1]), device=device)
        ref_scaled_mm = torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16)

        with self._tunableop_ctx():
            # Deactivate Tuning so that rowwise scaledGEMM fallbacks to Default
            # code path in TunableOp.
            torch.cuda.tunable.tuning_enable(False)
            tuned_default_scaled_mm = torch._scaled_mm(matA, matB, scale_a=scaleA, scale_b=scaleB, out_dtype=torch.bfloat16)

        delta = tuned_default_scaled_mm - ref_scaled_mm
        self.assertTrue(torch.all(delta == 0))

    @dtypes(torch.float)
    def test_call_count_tunableop(self, device, dtype):
        # Test that after tuning a GEMM in TunableOp, we only call the GEMM kernel once
        # per PyTorch API invocation.
        # We use the torch profiler to get the call counts on the kernels

        # Supported only for: MM, batch MM, and GEMM with bias (linear)
        from torch.profiler import profile, ProfilerActivity, supported_activities

        if ProfilerActivity.CUDA not in supported_activities():
            self.skipTest("CUDA profiling is not supported")

        with self._tunableop_ctx():
            # set these to single iterations to keep it short but still exercise the code
            torch.cuda.tunable.set_max_tuning_iterations(1)

            b = 2
            M = 10

            # MM
            A = torch.rand(M, M, device=device)
            C = torch.mm(A, A)

            # Linear - GEMM BIAS
            X = torch.rand(M, M, device='cuda')
            bias = torch.rand(M, device='cuda')
            Y = torch.nn.functional.linear(X, A, bias)

            # BMM
            batch_A = torch.rand((b, M, M), device='cuda')
            batch_C = torch.bmm(batch_A, batch_A)

            kernel_count = 0
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                C = torch.mm(A, A)
                Y = torch.nn.functional.linear(X, A, bias)
                batch_C = torch.bmm(batch_A, batch_A)

            # Check that after tuning, there was only one kernel
            # launched per PyTorch API. The kernels have string
            # that always starts with `Cijk*`
            mm_key = 'Cijk' if TEST_WITH_ROCM else 'kernel'
            events = prof.events()
            for evt in events:
                if mm_key in evt.name:
                    self.assertEqual(evt.count, 1)
                    kernel_count = kernel_count + 1

            # There must be exactly three kernels only
            self.assertEqual(kernel_count, 3)

    @dtypes(torch.float16)
    def test_numerical_check_python_binding_tunableop(self, device, dtype):
        with self._tunableop_ctx():
            torch.cuda.tunable.enable(True)
            torch.cuda.tunable.set_numerical_check_tolerances(True)

            a = torch.randn(128, 128, device='cuda')
            b = torch.randn(128, 128, device='cuda')

            _ = a @ b

        with self._tunableop_ctx():
            torch.cuda.tunable.enable(True)
            with self.assertRaisesRegex(RuntimeError, r"positive"):
                torch.cuda.tunable.set_numerical_check_tolerances(True, -1e-5, 1e5)
            with self.assertRaisesRegex(RuntimeError, r"positive"):
                torch.cuda.tunable.set_numerical_check_tolerances(True, 1e-5, -1e5)
            with self.assertRaisesRegex(RuntimeError, r"positive"):
                torch.cuda.tunable.set_numerical_check_tolerances(True, -1e-5, -1e5)

    @dtypes(torch.float16)
    def test_reuse_pass_flags_python_binding_tunableop(self, device, dtype):
        # The nearest-match and record-borrowed helpers are private and driven
        # from Inductor, so this is the only coverage the bindings get. Both
        # must default to off: an ordinary run never borrows a neighbour's
        # solution, and never writes results outside a tuning pass.
        with self._tunableop_ctx():
            self.assertFalse(torch.cuda.tunable._nearest_match_is_enabled())
            self.assertFalse(torch.cuda.tunable._record_borrowed_is_enabled())

            # Both are process-global, so a failure between enabling and
            # disabling them would leave them on for every later test in this
            # process. The restore has to survive a failed assertion.
            try:
                torch.cuda.tunable._nearest_match_enable(True)
                torch.cuda.tunable._record_borrowed_enable(True)
                self.assertTrue(torch.cuda.tunable._nearest_match_is_enabled())
                self.assertTrue(torch.cuda.tunable._record_borrowed_is_enabled())
            finally:
                torch.cuda.tunable._nearest_match_enable(False)
                torch.cuda.tunable._record_borrowed_enable(False)

            self.assertFalse(torch.cuda.tunable._nearest_match_is_enabled())
            self.assertFalse(torch.cuda.tunable._record_borrowed_is_enabled())

            with self.assertRaisesRegex(RuntimeError, r"bool"):
                torch.cuda.tunable._nearest_match_enable("yes")
            with self.assertRaisesRegex(RuntimeError, r"bool"):
                torch.cuda.tunable._record_borrowed_enable("yes")

    @dtypes(torch.float16)
    def test_reuse_pass_kill_switch_tunableop(self, device, dtype):
        # Setting either var to 0 forces borrowing off for the process. Both are
        # read into a function-local static, so a fresh process is the only way
        # to exercise them.
        #
        # Covers the query accessors. The same kill switch inside LookupNearest
        # and RecordBorrowed is covered by the EnvKillSwitch case in
        # cuda_tunable_nearest_test.cpp, which needs no Python binding.
        import os
        import subprocess
        import sys

        script = (
            "import torch\n"
            # Read before anything sets them: a pristine process is the only
            # place the C++ defaults are visible, since the suite fixture
            # clears both before every in-process test.
            "print(torch.cuda.tunable._nearest_match_is_enabled(),\n"
            "      torch.cuda.tunable._record_borrowed_is_enabled())\n"
            "torch.cuda.tunable._nearest_match_enable(True)\n"
            "torch.cuda.tunable._record_borrowed_enable(True)\n"
            "print(torch.cuda.tunable._nearest_match_is_enabled(),\n"
            "      torch.cuda.tunable._record_borrowed_is_enabled())\n"
        )

        def run(env_overrides):
            env = os.environ.copy()
            # Clear both first: inheriting one already set in the ambient
            # environment would silently invalidate the control case below.
            env.pop("PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED", None)
            env.pop("PYTORCH_TUNABLEOP_RECORD_BORROWED_ENABLED", None)
            env.update(env_overrides)
            # The child resolves its own interpreter and modules; ours
            # describe this process and can leave it unable to import torch.
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
            out = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env=env,
                cwd=os.path.dirname(__file__),
                check=True,
            ).stdout.split()
            # Four values: the pristine defaults, then the post-enable pair.
            return (out[-4], out[-3]), (out[-2], out[-1])

        # Control: without the env vars the enable calls take effect, so a
        # False below is the kill switch and not some unrelated failure.
        defaults, enabled = run({})
        # Both off until a compile-time pass asks for them. The in-process
        # tests cannot see this -- _set_tunableop_defaults has already run.
        self.assertEqual(defaults, ("False", "False"))
        self.assertEqual(enabled, ("True", "True"))
        self.assertEqual(
            run({"PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED": "0"})[1], ("False", "True")
        )
        # Borrowing requires recording, so this var turns both off.
        self.assertEqual(
            run({"PYTORCH_TUNABLEOP_RECORD_BORROWED_ENABLED": "0"})[1],
            ("False", "False"),
        )
        # Only "0" vetoes. 1 means "leave it to the pass", which is what the
        # script then enables, and an unparsable value warns and does the same.
        self.assertEqual(
            run({"PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED": "1"})[1], ("True", "True")
        )
        self.assertEqual(
            run({"PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED": "no"})[1], ("True", "True")
        )

    def test_is_managed_tunableop(self, device):
        # Smoke test of the is_managed() binding. Only C++ serving code turns
        # managed mode on, so this process keeps the process-wide switch.
        self.assertFalse(torch.cuda.tunable.is_managed())
        with self._tunableop_ctx():
            self.assertTrue(torch.cuda.tunable.is_enabled())

    @dtypes(torch.float16, torch.float32)
    def test_numerical_check_accuracy_tunableop(self, device, dtype):
        shapes = [(127, 193, 61), (251, 317, 73), (89, 149, 41)]
        atol, rtol = 1e-2, 1e-1

        for (m, k, n) in shapes:
            a = torch.randn(m, k, device='cuda')
            b = torch.randn(k, n, device='cuda')
            torch.cuda.tunable.enable(False)
            torch.cuda.tunable.set_numerical_check_tolerances(False)
            C_baseline = a @ b
            with self._tunableop_ctx():
                torch.cuda.tunable.enable(True)
                torch.cuda.tunable.set_numerical_check_tolerances(True, atol, rtol)
                C_numeric = a @ b
            self.assertTrue(torch.allclose(C_baseline, C_numeric, atol=atol, rtol=rtol))

    @precisionOverride({torch.double: 1e-8, torch.float: 1e-4, torch.bfloat16: 5e-2,
                        torch.half: 5e-2, torch.cfloat: 1e-4, torch.cdouble: 1e-8})
    @dtypesIfCUDA(*floating_types_and(torch.bfloat16, torch.half))
    @dtypes(*floating_types_and(torch.bfloat16))
    @tf32_on_and_off(0.05)
    @reduced_f32_on_and_off(0.05)
    def test_addmm_relu_tunableop(self, device, dtype):
        with self._tunableop_ctx():
            torch.cuda.tunable.set_rotating_buffer_size(0)
            torch.cuda.tunable.set_max_tuning_iterations(1)
            self._test_addmm_impl(torch._addmm_activation, "relu", device, dtype)

    @skipCUDAIf(
        not TEST_WITH_ROCM and _get_torch_cuda_version() < (12, 8) and not torch.cuda.has_magma,
        "torch.linalg.eig requires MAGMA for CUDA versions < 12.8",
    )
    @dtypes(torch.float32, torch.float64)
    def test_eig_cuda_complex_eigenvectors(self, device, dtype):
        """Test CUDA eigenvector decoding with known ground truth, including batching."""

        # Test 1: Rotation matrix (complex eigenvalues - conjugate pairs)
        theta = math.pi / 4
        A_complex = torch.tensor([
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)]
        ], dtype=dtype, device=device)

        vals_complex, vecs_complex = torch.linalg.eig(A_complex)

        # Verify eigenvalues are e^(±iθ) for rotation by θ
        # For θ = π/4, eigenvalues are e^(±iπ/4) - a conjugate pair
        expected_eigenvalue = complex(math.cos(theta), math.sin(theta))
        expected_val = torch.tensor(
            expected_eigenvalue, dtype=vals_complex.dtype, device=device
        )
        expected_val_conj = torch.tensor(
            expected_eigenvalue.conjugate(), dtype=vals_complex.dtype, device=device
        )
        # Check both eigenvalues are present and form a conjugate pair
        match_0_pos = torch.allclose(vals_complex[0], expected_val, atol=1e-5, rtol=1e-5)
        match_0_neg = torch.allclose(vals_complex[0], expected_val_conj, atol=1e-5, rtol=1e-5)
        match_1_pos = torch.allclose(vals_complex[1], expected_val, atol=1e-5, rtol=1e-5)
        match_1_neg = torch.allclose(vals_complex[1], expected_val_conj, atol=1e-5, rtol=1e-5)
        # Valid if (vals[0]=λ AND vals[1]=λ*) OR (vals[0]=λ* AND vals[1]=λ)
        self.assertTrue(
            (match_0_pos and match_1_neg) or (match_0_neg and match_1_pos),
            lambda msg: f"{msg}\nExpected conjugate pair {{λ, λ*}}, got {vals_complex[0]}, {vals_complex[1]}"
        )

        # Verify output is complex type
        self.assertTrue(vals_complex.dtype in [torch.complex64, torch.complex128])
        self.assertTrue(vecs_complex.dtype in [torch.complex64, torch.complex128])

        # Verify Av = λv for all eigenpairs (vectorized)
        lhs = A_complex.to(vecs_complex.dtype) @ vecs_complex
        rhs = vals_complex.unsqueeze(-2) * vecs_complex
        self.assertEqual(lhs, rhs, atol=1e-5, rtol=1e-5)

        # Test 2: Diagonal matrix (all real eigenvalues)
        A_real = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=dtype, device=device))

        vals_real, vecs_real = torch.linalg.eig(A_real)

        # Output is still complex type, but imaginary parts should be ~zero
        self.assertTrue(torch.allclose(vals_real.imag, torch.zeros_like(vals_real.imag), atol=1e-6))
        # Real parts should match diagonal values
        self.assertTrue(torch.allclose(
            torch.sort(vals_real.real)[0],
            torch.tensor([1., 2., 3.], dtype=dtype, device=device),
            atol=1e-6, rtol=1e-6
        ))

        # Verify Av = λv for all eigenpairs (vectorized)
        lhs = A_real.to(vecs_real.dtype) @ vecs_real
        rhs = vals_real.unsqueeze(-2) * vecs_real
        self.assertEqual(lhs, rhs, atol=1e-5, rtol=1e-5)

        # Test 3: Batched - mix of real and complex eigenvalues
        A_batch = torch.stack([
            # Rotation (complex eigenvalues)
            torch.tensor([
                [math.cos(math.pi / 6), -math.sin(math.pi / 6)],
                [math.sin(math.pi / 6), math.cos(math.pi / 6)]
            ], dtype=dtype, device=device),
            # Diagonal (real eigenvalues)
            torch.diag(torch.tensor([4.0, 5.0], dtype=dtype, device=device)),
            # Another rotation (complex eigenvalues)
            torch.tensor([
                [math.cos(math.pi / 3), -math.sin(math.pi / 3)],
                [math.sin(math.pi / 3), math.cos(math.pi / 3)]
            ], dtype=dtype, device=device),
        ])

        vals_batch, vecs_batch = torch.linalg.eig(A_batch)

        # Verify Av = λv for all matrices in batch
        lhs = A_batch.to(vecs_batch.dtype) @ vecs_batch
        rhs = vals_batch.unsqueeze(-2) * vecs_batch
        self.assertEqual(lhs, rhs, atol=1e-5, rtol=1e-5)

    @unittest.skipIf(IS_LINUX or TEST_WITH_SLOW, "https://github.com/pytorch/pytorch/issues/150959")
    @slowTest
    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Test fails for float64 on GPU (P100, V100) on Meta infra")
    @dtypes(*floating_and_complex_types())
    @precisionOverride({torch.float32: 1e-2, torch.complex64: 1e-2,
                        torch.float64: 1e-8, torch.complex128: 1e-8})
    def test_linalg_solve_triangular_large(self, device, dtype):
        # Exercises magma and cublas
        magma = (9, 513, 1)
        iterative_cublas = (2, 64, 1)

        gen_inputs = self._gen_shape_inputs_linalg_triangular_solve
        for shape in (magma, iterative_cublas):
            for A, B, left, upper, uni in gen_inputs(shape, dtype, device, well_conditioned=True):
                self._test_linalg_solve_triangular(A, B, upper, left, uni)

    @slowTest
    @skipIfRocm
    @skipCUDAIfNoCusolver
    @setLinalgBackendsToDefaultFinally
    @parametrize("pivot", [True, False])
    @dtypes(*floating_and_complex_types())
    def test_linalg_batched_lu_stability_large_inputs(self, device, dtype, pivot):
        # Check whether LU factorization is stable.
        # We use the criterion from Netlib/MAGMA:
        # scaled_residul < K, where
        # scaled_residual = ||PLU - A|| / (||A|| * n * eps)
        # Netlib uses 1-norm, while MAGMA uses Frobenius norm.
        # NOTE: n <= 1024 decides between two panel factorization kernels
        if not dtype.is_complex:
            compute_dtype = torch.double
        else:
            compute_dtype = torch.cdouble
        eps = torch.finfo(dtype).eps

        # low batch regime shapes
        bsl = (4, 8) if pivot else (16,)
        nsl = (259, 513, 1024, 1027)

        # high batch regime shapes
        bsh = (150, 550)
        nsh = (257,)

        shapes = itertools.chain(itertools.product(bsl, nsl), itertools.product(bsh, nsh))

        def make_well_conditioned_system(*shape):
            t = torch.randn(*shape, device=device, dtype=dtype)
            u, _ = torch.linalg.qr(t)
            v, _ = torch.linalg.qr(t.mT)
            s = torch.rand(*shape[:-2], min(shape[-1], shape[-2]), device=device, dtype=dtype).real.add_(0.5)
            return (u * s.unsqueeze(-2)) @ v.mH

        if pivot:
            make_well_conditioned = make_well_conditioned_system
            make_ill_conditioned = partial(torch.randn, device=device, dtype=dtype)
        else:
            def make_diagonally_dominant(t):
                # This bounds the growth factor by 2
                *_, m, n = t.shape
                t_diag = t.diagonal(dim1=-2, dim2=-1).zero_()
                col_abs_sum = t.abs().sum(-2)
                t_diag.copy_(col_abs_sum[..., :min(m, n)])
                return t

            def make_well_conditioned(*shape):
                # Inspired by the tests in the HPL-AI benchmark, see
                # https://eprints.maths.manchester.ac.uk/2797/1/fahi20a.pdf, formula (2.2),
                # although we use dominance by cols.
                # Paragraph 2.1 of the aforementioned reference states these matrices
                # are extremely well conditioned, with inf-norm about 4 for large n.
                # Diagonal dominance limits the growth factor to be no larger than 2,
                # so that nopiv Gaussian elimination becomes stable.
                shift = 0.5 + 0.5j if dtype.is_complex else 0.5
                t = torch.rand(*shape, device=device, dtype=dtype).sub_(shift)
                return make_diagonally_dominant(t)

            def make_ill_conditioned(*shape):
                t = make_well_conditioned(*shape)
                t[..., :, :2].zero_()
                # This makes the input ill-conditioned (the condition number is at least 1e8),
                # but the growth factor is still limited by 2 (diagonal dominance), so
                # nopiv Gaussian elimination should be stable.
                t[..., 0, 0] = 1
                t[..., 1, 1] = 1e-8
                return t

        make_input_methods = (make_well_conditioned, make_ill_conditioned)
        matrix_norm = partial(torch.linalg.norm, dim=(-2, -1))

        # returns PLU - A
        def get_residual(A):
            P, L, U = torch.linalg.lu(A, pivot=pivot)
            A, P, L, U = (t.to(compute_dtype) for t in (A, P, L, U))
            residual = (P @ L @ U).sub_(A) if pivot else (L @ U).sub_(A)
            return residual

        torch.backends.cuda.preferred_linalg_library("cusolver")
        for (b, s), make_input in product(shapes, make_input_methods):
            buffer = make_input(b, s, s)
            mat_shapes = [(s, s // 2), (s // 2, s), (s, s)]
            for m, n in mat_shapes:
                A = buffer[:, :m, :n]
                residual = get_residual(A)

                # Netlib uses 1-norm, MAGMA uses Frobenius
                for norm in (partial(matrix_norm, ord=1), partial(matrix_norm, ord='fro')):
                    # Compute scaled residual
                    # ||PLU - A|| / (||A|| * n * eps)
                    scale = norm(A).mul_(n * eps)
                    scaled_residual = norm(residual).div_(scale)

                    # Very conservative - Netlib uses 30, and so is MAGMA, see:
                    #
                    # Netlib:
                    # https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/LIN/dget01.f
                    # https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/LIN/dchkge.f
                    # https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/dtest.in
                    #
                    # MAGMA:
                    # https://github.com/icl-utk-edu/magma/blob/master/testing/testing_zgetrf.cpp
                    # https://github.com/icl-utk-edu/magma/blob/master/testing/magma_util.cpp
                    K = 1.0
                    self.assertTrue((scaled_residual < K).all())

        # Check info vector. Note, it is 1-based
        for n in (300, 1024) + ((1030, 1050) if pivot else ()):
            A = make_well_conditioned(16, n, n)
            A[0, :, 150:] = 0
            A[2, :, :150] = 0
            A[4, :, 17] = 0
            LU, _, info = torch.linalg.lu_factor_ex(A, pivot=pivot)
            self.assertTrue(torch.isfinite(LU).all())
            self.assertEqual(info[0], 151)
            self.assertEqual(info[2], 1)
            self.assertEqual(info[4], 18)
            self.assertTrue(info[1] == info[3] == 0)

            # Check all NaN columns -- no swaps should occur
            if pivot:
                A.fill_(float("nan"))
                LU, pivots, _ = torch.linalg.lu_factor_ex(A, pivot=pivot)
                expected_pivots = torch.arange(1, n + 1, device=device, dtype=torch.int32)
                expected_pivots = expected_pivots.unsqueeze(0).expand(A.shape[0], n)
                self.assertEqual(pivots, expected_pivots)

    @skipIfRocm
    @skipCUDAIfNoCusolver
    @setLinalgBackendsToDefaultFinally
    @parametrize("pivot", [True, False])
    @dtypes(*floating_and_complex_types())
    def test_linalg_batched_lu_edge_cases(self, device, dtype, pivot):
        # Test the register-resident kernel for shapes n == i (mod 32)
        if not dtype.is_complex:
            compute_dtype = torch.double
        else:
            compute_dtype = torch.cdouble
        eps = torch.finfo(dtype).eps

        make_input = partial(make_fullrank_matrices_with_distinct_singular_values, device=device, dtype=dtype)
        norm = partial(torch.linalg.norm, dim=(-2, -1), ord='fro')

        # shape that dispatches to the register-resident kernel
        b = 16  # batch
        n = 256  # shape
        r = 32  # testing shapes n + i such that n == i (mod r)
        buffer = make_input(b, n + r, n + r)
        if not pivot:
            # strictly diagonally dominant systems for stability
            diag = buffer.abs().sum(-2)
            buffer.diagonal(dim1=-2, dim2=-1).zero_().copy_(diag)

        for i in range(1, r):
            for r, c in [(n + i, n), (n, n + i), (n + i, n + i)]:
                A = buffer[..., :r, :c]
                P, L, U = torch.linalg.lu(A, pivot=pivot)
                A, P, L, U = (t.to(compute_dtype) for t in (A, P, L, U))

                residual = P @ L @ U - A if pivot else L @ U - A
                # Compute scaled residual
                # ||PLU - A|| / (||A|| * n * eps)
                scale = norm(A).mul_(n * eps)
                scaled_residual = norm(residual).div_(scale)

                # see test_linalg_batched_lu_stability_large_inputs
                K = 1.0
                self.assertTrue((scaled_residual < K).all())

        # Check all NaN columns -- no swaps should occur
        if pivot:
            A = buffer
            A.fill_(float("nan"))
            LU, pivots, _ = torch.linalg.lu_factor_ex(A, pivot=pivot)
            expected_pivots = torch.arange(1, A.shape[-1] + 1, device=device, dtype=torch.int32)
            expected_pivots = expected_pivots.unsqueeze(0).expand(b, A.shape[-1])
            self.assertEqual(pivots, expected_pivots)

    @dtypes(torch.float32, torch.bfloat16)
    def test_addmm_out_distinct_c_and_d_fallbacks(self, device, dtype):
        # Shapes/layouts the distinct-C/D path declines must still be correct
        # through the copy-then-GEMM fallback.
        m, n, k = 32, 48, 16
        mat1 = make_tensor((m, k), dtype=dtype, device=device, low=-1, high=1)
        mat2 = make_tensor((k, n), dtype=dtype, device=device, low=-1, high=1)
        mm = mat1.double() @ mat2.double()
        tol = 5e-2 if dtype is torch.bfloat16 else 1e-4

        def check(inp, out=None, beta=0.75, alpha=1.0):
            if out is None:
                out = torch.empty((m, n), dtype=dtype, device=device)
            res = torch.addmm(inp, mat1, mat2, beta=beta, alpha=alpha, out=out)
            ref = beta * inp.double().expand(m, n) + alpha * mm
            self.assertEqual(res, ref.to(dtype), atol=tol, rtol=tol, exact_dtype=False)

        # 1D / broadcast `input` goes down the bias or expand path
        check(make_tensor((n,), dtype=dtype, device=device, low=-1, high=1))
        check(make_tensor((1, n), dtype=dtype, device=device, low=-1, high=1))
        check(make_tensor((m, 1), dtype=dtype, device=device, low=-1, high=1))
        # beta == 0 ignores `input` entirely
        check(make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1), beta=0.0)
        # strided (non row-major) `input` cannot be described by a leading dimension
        wide_inp = make_tensor((m, 2 * n), dtype=dtype, device=device, low=-1, high=1)
        check(wide_inp[:, ::2])
        # column-major `input`
        check(make_tensor((n, m), dtype=dtype, device=device, low=-1, high=1).t())
        # `input` aliasing `out`
        aliased = make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1)
        expected = 0.75 * aliased.double() + mm
        torch.addmm(aliased, mat1, mat2, beta=0.75, alpha=1.0, out=aliased)
        self.assertEqual(aliased, expected.to(dtype), atol=tol, rtol=tol, exact_dtype=False)

    @skipCUDAIfRocm
    @dtypes(torch.bfloat16, torch.half)
    def test_addmm_out_distinct_c_and_d_is_selected(self, device, dtype):
        # The point of the distinct-C/D path is that C is not copied into the
        # output first, so assert on the kernels actually launched: the fast
        # path is a lone GEMM, the fallback additionally copies C.
        from torch.profiler import profile, ProfilerActivity

        m, n, k = 256, 384, 128
        mat1 = make_tensor((m, k), dtype=dtype, device=device, low=-1, high=1)
        mat2 = make_tensor((k, n), dtype=dtype, device=device, low=-1, high=1)
        out = torch.empty((m, n), dtype=dtype, device=device)

        def kernel_count(inp):
            for _ in range(3):  # warm up autotuning/handle creation
                torch.addmm(inp, mat1, mat2, beta=0.75, out=out)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                torch.addmm(inp, mat1, mat2, beta=0.75, out=out)
                torch.cuda.synchronize()
            return sum(1 for e in prof.events()
                       if e.device_type.name == "CUDA" and e.self_device_time_total > 0)

        contiguous = make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1)
        padded = make_tensor((m, 2 * n), dtype=dtype, device=device, low=-1, high=1)[:, :n]
        # rejected by the guard: not row-major, so C must be copied first
        column_major = make_tensor((n, m), dtype=dtype, device=device, low=-1, high=1).t()

        contiguous_kernels = kernel_count(contiguous)
        self.assertEqual(contiguous_kernels, 1)
        self.assertEqual(kernel_count(padded), 1)
        self.assertGreater(kernel_count(column_major), contiguous_kernels)

    @skipCUDAIfRocm
    @dtypes(torch.bfloat16, torch.half)
    @parametrize("shape", [(2, 256, 1024), (18, 128, 128), (64, 96, 32), (256, 384, 128)])
    def test_addmm_out_distinct_c_and_d_no_less_accurate(self, device, dtype, shape):
        # Compare against the form this path replaces: with `out` aliasing `input`,
        # C is already in D and the GEMM runs in place, which is what
        # copy-then-GEMM produced.
        #
        # The two are not bit-identical. Handing cuBLASLt distinct C and D changes
        # which algorithm its heuristic returns, and on most of these shapes that
        # moves roughly 30% of the elements by an ulp or two. What has to hold is
        # that the new path is no *less* accurate, so both are measured against an
        # fp64 reference rather than against each other.
        m, n, k = shape
        mat1 = make_tensor((m, k), dtype=dtype, device=device, low=-1, high=1)
        mat2 = make_tensor((k, n), dtype=dtype, device=device, low=-1, high=1)
        inp = make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1)

        aliased = inp.clone()
        torch.addmm(aliased, mat1, mat2, beta=1.0, out=aliased)

        out = torch.full((m, n), 7.0, dtype=dtype, device=device)
        torch.addmm(inp, mat1, mat2, beta=1.0, out=out)

        ref = inp.double() + (mat1.double() @ mat2.double())
        err_distinct = (out.double() - ref).abs().amax()
        err_aliased = (aliased.double() - ref).abs().amax()
        # Slack, so a shape where the two are effectively tied cannot flake.
        self.assertLessEqual(err_distinct, err_aliased * 2 + 1e-6)

        # The drift must stay within GEMM rounding: this catches a genuine
        # divergence, as opposed to the last-bit algorithm difference above.
        tol = 5e-2 if dtype == torch.bfloat16 else 1e-2
        self.assertEqual(out, aliased, atol=tol, rtol=tol)

    @skipCUDAIfRocm
    @dtypes(torch.bfloat16, torch.half)
    def test_addmm_out_distinct_c_and_d_float_out_reduced_input(self, device, dtype):
        # Reduced-precision inputs with an fp32 output (the `out_dtype` overload)
        # go through a separate cuBLASLt entry point, and the distinct-C/D guard
        # requires C, D and mat1 to share a dtype. This combination must therefore
        # keep the pre-existing copy-then-GEMM behavior: correct, and launching
        # more than the single kernel the fast path does.
        from torch.profiler import profile, ProfilerActivity

        m, n, k = 64, 96, 32
        mat1 = make_tensor((m, k), dtype=dtype, device=device, low=-1, high=1)
        mat2 = make_tensor((k, n), dtype=dtype, device=device, low=-1, high=1)
        inp = make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1)

        def kernel_count(fn):
            for _ in range(3):  # warm up autotuning/handle creation
                fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn()
                torch.cuda.synchronize()
            return sum(1 for e in prof.events()
                       if e.device_type.name == "CUDA" and e.self_device_time_total > 0)

        same_out = torch.empty((m, n), dtype=dtype, device=device)
        same_dtype_kernels = kernel_count(
            lambda: torch.addmm(inp, mat1, mat2, beta=1.0, out=same_out))
        self.assertEqual(same_dtype_kernels, 1)

        float_out = torch.full((m, n), 7.0, dtype=torch.float32, device=device)
        mixed_kernels = kernel_count(
            lambda: torch.addmm(inp, mat1, mat2, torch.float32, beta=1.0, out=float_out))
        self.assertGreater(mixed_kernels, same_dtype_kernels)

        ref = inp.double() + (mat1.double() @ mat2.double())
        self.assertEqual(float_out, ref.to(torch.float32), atol=5e-2, rtol=5e-2,
                         exact_dtype=False)

    @skipCUDAIfRocm
    @dtypes(torch.float32, torch.double)
    def test_addmm_out_distinct_c_and_d_not_selected_for_fp32(self, device, dtype):
        # fp32/fp64 deliberately stay on copy-then-GEMM. Distinct C and D changes
        # the algorithm cuBLASLt picks, which shifts results by an ulp or two and
        # breaks tests requiring deterministic output; fp32/fp64 have little to
        # gain from the avoided copy, so they are not worth that trade.
        from torch.profiler import profile, ProfilerActivity

        m, n, k = 256, 384, 128
        mat1 = make_tensor((m, k), dtype=dtype, device=device, low=-1, high=1)
        mat2 = make_tensor((k, n), dtype=dtype, device=device, low=-1, high=1)
        inp = make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1)
        out = torch.empty((m, n), dtype=dtype, device=device)

        for _ in range(3):
            torch.addmm(inp, mat1, mat2, beta=1.0, out=out)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            torch.addmm(inp, mat1, mat2, beta=1.0, out=out)
            torch.cuda.synchronize()
        kernels = sum(1 for e in prof.events()
                      if e.device_type.name == "CUDA" and e.self_device_time_total > 0)
        self.assertGreater(kernels, 1)

    @precisionOverride({torch.float: 1e-4, torch.bfloat16: 5e-2, torch.half: 5e-2})
    @dtypes(torch.float32, torch.bfloat16, torch.half)
    @parametrize("beta", [0.0, 1.0, 1.5])
    @parametrize("alpha", [0.0, 1.0, -1.25])
    @parametrize(
        "shape",
        [
            (1, 8, 12, 6),
            (4, 16, 24, 12),
            (8, 3, 5, 7),
            (4, 1, 8, 16),
            (4, 8, 1, 16),
            (4, 8, 16, 1),
        ],
    )
    @parametrize("transpose_b1", [False, True])
    @parametrize("transpose_b2", [False, True])
    @tf32_on_and_off(0.05)
    def test_baddbmm_out_distinct_c_and_d(
        self, device, dtype, beta, alpha, shape, transpose_b1, transpose_b2
    ):
        b, m, n, k = shape
        b1 = make_tensor(
            (b, k, m) if transpose_b1 else (b, m, k),
            dtype=dtype,
            device=device,
            low=-1,
            high=1,
        )
        b2 = make_tensor(
            (b, n, k) if transpose_b2 else (b, k, n),
            dtype=dtype,
            device=device,
            low=-1,
            high=1,
        )
        if transpose_b1:
            b1 = b1.transpose(1, 2)
        if transpose_b2:
            b2 = b2.transpose(1, 2)
        inp = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)
        inp_before = inp.clone()
        out = torch.full((b, m, n), 7.0, dtype=dtype, device=device)

        res = torch.baddbmm(inp, b1, b2, beta=beta, alpha=alpha, out=out)
        self.assertIs(res, out)
        ref = beta * inp.double() + alpha * torch.bmm(b1.double(), b2.double())
        self.assertEqual(out, ref.to(dtype), exact_dtype=False)
        self.assertEqual(inp, inp_before)

        # Out-of-place baddbmm also allocates a distinct result tensor.
        out_oop = torch.baddbmm(inp, b1, b2, beta=beta, alpha=alpha)
        self.assertEqual(out_oop, ref.to(dtype), exact_dtype=False)
        self.assertEqual(inp, inp_before)

    @precisionOverride({torch.float32: 1e-4, torch.bfloat16: 5e-2})
    @dtypes(torch.float32, torch.bfloat16)
    def test_baddbmm_out_distinct_c_and_d_fallbacks(self, device, dtype):
        b, m, n, k = 4, 32, 48, 16
        b1 = make_tensor((b, m, k), dtype=dtype, device=device, low=-1, high=1)
        b2 = make_tensor((b, k, n), dtype=dtype, device=device, low=-1, high=1)
        bmm = torch.bmm(b1.double(), b2.double())

        def check(inp, out=None, beta=0.75, alpha=1.0):
            if out is None:
                out = torch.full((b, m, n), 7.0, dtype=dtype, device=device)
            res = torch.baddbmm(inp, b1, b2, beta=beta, alpha=alpha, out=out)
            ref = (
                alpha * bmm
                if beta == 0.0
                else beta * inp.double().expand(b, m, n) + alpha * bmm
            )
            self.assertEqual(res, ref.to(dtype), exact_dtype=False)

        # Broadcasted shapes and pre-expanded views fall back safely.
        check(make_tensor((1, m, n), dtype=dtype, device=device, low=-1, high=1))
        check(
            make_tensor((1, m, n), dtype=dtype, device=device, low=-1, high=1).expand(
                b, m, n
            )
        )
        check(make_tensor((m, n), dtype=dtype, device=device, low=-1, high=1))
        check(make_tensor((b, 1, n), dtype=dtype, device=device, low=-1, high=1))
        check(make_tensor((b, m, 1), dtype=dtype, device=device, low=-1, high=1))

        # beta == 0 ignores input entirely (even with NaN/Inf).
        nan_inp = torch.full((b, m, n), float("nan"), dtype=dtype, device=device)
        check(nan_inp, beta=0.0)

        # alpha underflowing to 0 in fp32 compute scale falls back safely.
        check(
            make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1),
            beta=1.0,
            alpha=1e-46,
        )

        # Fast-path non-default strides (non-16B offset, ::2 batch stride) and fallbacks.
        wide_inp = make_tensor(
            (b, m, 2 * n), dtype=dtype, device=device, low=-1, high=1
        )
        check(wide_inp[:, :, ::2])
        check(wide_inp[:, :, 1 : n + 1])
        strided_batch_inp = make_tensor(
            (2 * b, m, n), dtype=dtype, device=device, low=-1, high=1
        )[::2]
        strided_batch_out = torch.full(
            (2 * b, m, n), 7.0, dtype=dtype, device=device
        )
        check(strided_batch_inp, out=strided_batch_out[::2])
        check(
            make_tensor(
                (b, n, m), dtype=dtype, device=device, low=-1, high=1
            ).transpose(1, 2)
        )
        col_out = torch.full((b, n, m), 7.0, dtype=dtype, device=device).transpose(
            1, 2
        )
        check(
            make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1),
            out=col_out,
        )

        # Interleaved output (stride(0) < m * stride(1)): declined by batch-disjoint guard.
        interleaved_out = torch.full(
            (m, b, n), 7.0, dtype=dtype, device=device
        ).permute(1, 0, 2)
        check(
            make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1),
            out=interleaved_out,
        )

        # Overlapping batch planes in output still raise via copy_ overlap check.
        overlap_out = torch.empty((1, m, n), dtype=dtype, device=device).expand(
            b, m, n
        )
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            torch.baddbmm(
                make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1),
                b1,
                b2,
                beta=0.75,
                out=overlap_out,
            )

        # In-place aliasing self == out and distinct Tensor view aliasing self.
        aliased = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)
        expected = 0.75 * aliased.double() + bmm
        torch.baddbmm(aliased, b1, b2, beta=0.75, alpha=1.0, out=aliased)
        self.assertEqual(aliased, expected.to(dtype), exact_dtype=False)

        aliased_view = make_tensor(
            (b, m, n), dtype=dtype, device=device, low=-1, high=1
        )
        expected_v = 0.75 * aliased_view.double() + bmm
        torch.baddbmm(
            aliased_view, b1, b2, beta=0.75, alpha=1.0, out=aliased_view.view_as(aliased_view)
        )
        self.assertEqual(aliased_view, expected_v.to(dtype), exact_dtype=False)

        # A self that is a view of out (out[0].t()) is cloned before the copy into out,
        # for k > 0 and k == 0.
        for k_alias in (k, 0):
            lhs = make_tensor((b, m, k_alias), dtype=dtype, device=device, low=-1, high=1)
            rhs = make_tensor((b, k_alias, m), dtype=dtype, device=device, low=-1, high=1)
            out_alias = make_tensor((b, m, m), dtype=dtype, device=device, low=-1, high=1)
            self_alias = out_alias[0].t()
            ref_alias = 0.75 * self_alias.double() + torch.bmm(lhs.double(), rhs.double())
            torch.baddbmm(self_alias, lhs, rhs, beta=0.75, out=out_alias)
            self.assertEqual(out_alias, ref_alias.to(dtype), exact_dtype=False)

        # Broadcastable self resized in place via out=self (both k > 0 and k == 0).
        for bcast_shape in ((1, m, n), (m, n)):
            x_rs = make_tensor(bcast_shape, dtype=dtype, device=device, low=-1, high=1)
            ref_rs = 0.75 * x_rs.double().expand(b, m, n) + bmm
            torch.baddbmm(x_rs, b1, b2, beta=0.75, alpha=1.0, out=x_rs)
            self.assertEqual(x_rs.shape, (b, m, n))
            self.assertEqual(x_rs, ref_rs.to(dtype), exact_dtype=False)

        # self aliasing batch2 (Newton-Schulz pattern: baddbmm(X, A, X, out=out)).
        sq = make_tensor((b, m, m), dtype=dtype, device=device, low=-1, high=1)
        x = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)
        x_before = x.clone()
        out_ns = torch.full((b, m, n), 7.0, dtype=dtype, device=device)
        torch.baddbmm(x, sq, x, beta=1.5, alpha=-0.5, out=out_ns)
        ref_ns = 1.5 * x.double() - 0.5 * torch.bmm(sq.double(), x.double())
        self.assertEqual(out_ns, ref_ns.to(dtype), exact_dtype=False)
        self.assertEqual(x, x_before)

        # Empty reduction dimension (k == 0) with beta != 0, beta == 0, and resized out=self.
        z1 = torch.empty((b, m, 0), dtype=dtype, device=device)
        z2 = torch.empty((b, 0, n), dtype=dtype, device=device)
        inp_k0 = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)
        out_k0 = torch.full((b, m, n), 7.0, dtype=dtype, device=device)
        torch.baddbmm(inp_k0, z1, z2, beta=0.5, alpha=1.0, out=out_k0)
        self.assertEqual(out_k0, (0.5 * inp_k0.double()).to(dtype), exact_dtype=False)

        out_k0_b0 = torch.full((b, m, n), 7.0, dtype=dtype, device=device)
        torch.baddbmm(nan_inp, z1, z2, beta=0.0, alpha=1.0, out=out_k0_b0)
        self.assertEqual(out_k0_b0, torch.zeros_like(out_k0_b0))

        x_k0_rs = make_tensor((1, m, n), dtype=dtype, device=device, low=-1, high=1)
        ref_k0_rs = (0.5 * x_k0_rs.double().expand(b, m, n)).to(dtype)
        torch.baddbmm(x_k0_rs, z1, z2, beta=0.5, alpha=1.0, out=x_k0_rs)
        self.assertEqual(x_k0_rs, ref_k0_rs, exact_dtype=False)

    @skipCUDAIfRocm
    @dtypes(torch.bfloat16, torch.half)
    def test_baddbmm_out_distinct_c_and_d_is_selected(self, device, dtype):
        if os.getenv("DISABLE_ADDMM_CUDA_LT") == "1":
            self.skipTest("DISABLE_ADDMM_CUDA_LT keeps baddbmm off the Lt path")

        from torch.profiler import profile, ProfilerActivity

        b, m, n, k = 16, 128, 192, 64
        b1 = make_tensor((b, m, k), dtype=dtype, device=device, low=-1, high=1)
        b2 = make_tensor((b, k, n), dtype=dtype, device=device, low=-1, high=1)
        out = torch.empty((b, m, n), dtype=dtype, device=device)

        def cuda_event_names(inp, lhs=b1, rhs=b2, dst=out):
            for _ in range(3):
                torch.baddbmm(inp, lhs, rhs, beta=0.75, out=dst)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                torch.baddbmm(inp, lhs, rhs, beta=0.75, out=dst)
                torch.cuda.synchronize()
            return [
                e.name
                for e in prof.events()
                if e.device_type.name == "CUDA" and e.self_device_time_total > 0
            ]

        def has_copy_event(names):
            return any(
                "memcpy" in name.lower()
                or "copy" in name.lower()
                or "elementwise" in name.lower()
                for name in names
            )

        contiguous = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)
        padded = make_tensor((b, m, 2 * n), dtype=dtype, device=device, low=-1, high=1)[
            :, :, :n
        ]
        strided_b = make_tensor(
            (2 * b, m, n), dtype=dtype, device=device, low=-1, high=1
        )[::2]
        column_major = make_tensor(
            (b, n, m), dtype=dtype, device=device, low=-1, high=1
        ).transpose(1, 2)
        interleaved_out = torch.empty(
            (m, b, n), dtype=dtype, device=device
        ).permute(1, 0, 2)
        expanded_inp = make_tensor(
            (1, m, n), dtype=dtype, device=device, low=-1, high=1
        ).expand(b, m, n)
        sq = make_tensor((b, m, m), dtype=dtype, device=device, low=-1, high=1)
        x = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)

        # Match copy/memcpy kernel names instead of exact kernel count so
        # split-K cuBLASLt algorithms with a separate reduce kernel do not flake.
        for events in (
            cuda_event_names(contiguous),
            cuda_event_names(contiguous, dst=contiguous.view_as(contiguous)),
            cuda_event_names(padded),
            cuda_event_names(strided_b),
            cuda_event_names(x, lhs=sq, rhs=x),
        ):
            self.assertGreaterEqual(len(events), 1)
            self.assertFalse(has_copy_event(events), f"unexpected copy kernel: {events}")

        for events in (
            cuda_event_names(column_major),
            cuda_event_names(expanded_inp),
            cuda_event_names(contiguous, dst=interleaved_out),
        ):
            self.assertTrue(has_copy_event(events), f"expected copy fallback: {events}")

        # Verify fp16 compute-scale alpha underflow (1e-8 -> 0 in half) stays safe.
        if dtype == torch.half:
            orig_fp16_acc = torch.backends.cuda.matmul.allow_fp16_accumulation
            try:
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
                out_u = torch.full((b, m, n), 7.0, dtype=dtype, device=device)
                torch.baddbmm(contiguous, b1, b2, beta=1.0, alpha=1e-8, out=out_u)
                self.assertEqual(out_u, contiguous, atol=5e-2, rtol=5e-2)
            finally:
                torch.backends.cuda.matmul.allow_fp16_accumulation = orig_fp16_acc

    @precisionOverride({torch.float32: 1e-4, torch.bfloat16: 5e-2})
    @dtypes(torch.float32, torch.bfloat16)
    def test_baddbmm_out_padded_leading_dim(self, device, dtype):
        b, m, n, k = 4, 32, 48, 16
        b1 = make_tensor((b, m, k), dtype=dtype, device=device, low=-1, high=1)
        b2 = make_tensor((b, k, n), dtype=dtype, device=device, low=-1, high=1)
        bmm = torch.bmm(b1.double(), b2.double())

        wide_inp = make_tensor(
            (b, m, 2 * n), dtype=dtype, device=device, low=-1, high=1
        )
        inp = wide_inp[:, :, :n]
        expected = (0.75 * inp.double() + bmm).to(dtype)

        out = torch.empty((b, m, n), dtype=dtype, device=device)
        res = torch.baddbmm(inp, b1, b2, beta=0.75, out=out)
        self.assertEqual(res, expected, exact_dtype=False)

        wide_out = make_tensor(
            (b, m, 2 * n), dtype=dtype, device=device, low=-1, high=1
        )
        untouched = wide_out[:, :, n:].clone()
        res = torch.baddbmm(inp, b1, b2, beta=0.75, out=wide_out[:, :, :n])
        self.assertEqual(res, expected, exact_dtype=False)
        self.assertEqual(wide_out[:, :, n:], untouched)

    @skipCUDAIfRocm
    @dtypes(torch.bfloat16, torch.half)
    @parametrize("shape", [(4, 32, 64, 32), (16, 128, 256, 128)])
    def test_baddbmm_out_distinct_c_and_d_no_less_accurate(self, device, dtype, shape):
        b, m, n, k = shape
        b1 = make_tensor((b, m, k), dtype=dtype, device=device, low=-1, high=1)
        b2 = make_tensor((b, k, n), dtype=dtype, device=device, low=-1, high=1)
        inp = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)

        aliased = inp.clone()
        torch.baddbmm(aliased, b1, b2, beta=1.0, out=aliased)

        out = torch.full((b, m, n), 7.0, dtype=dtype, device=device)
        torch.baddbmm(inp, b1, b2, beta=1.0, out=out)

        ref = inp.double() + torch.bmm(b1.double(), b2.double())
        err_distinct = (out.double() - ref).abs().amax()
        err_aliased = (aliased.double() - ref).abs().amax()
        self.assertLessEqual(err_distinct, err_aliased * 2 + 1e-6)
        tol = 5e-2 if dtype == torch.bfloat16 else 1e-2
        self.assertEqual(out, aliased, atol=tol, rtol=tol)

    @skipCUDAIfRocm
    @dtypes(torch.float32, torch.double)
    def test_baddbmm_out_distinct_c_and_d_not_selected_for_fp32(self, device, dtype):
        from torch.profiler import profile, ProfilerActivity

        b, m, n, k = 8, 64, 96, 32
        b1 = make_tensor((b, m, k), dtype=dtype, device=device, low=-1, high=1)
        b2 = make_tensor((b, k, n), dtype=dtype, device=device, low=-1, high=1)
        inp = make_tensor((b, m, n), dtype=dtype, device=device, low=-1, high=1)
        out = torch.empty((b, m, n), dtype=dtype, device=device)

        for _ in range(3):
            torch.baddbmm(inp, b1, b2, beta=1.0, out=out)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            torch.baddbmm(inp, b1, b2, beta=1.0, out=out)
            torch.cuda.synchronize()
        kernels = sum(
            1
            for e in prof.events()
            if e.device_type.name == "CUDA" and e.self_device_time_total > 0
        )
        self.assertGreater(kernels, 1)

    @dtypes(torch.half)
    def test_addmm_baddbmm_overflow(self, device, dtype):
        orig = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        inp = torch.zeros(128, 128, dtype=torch.half, device=device)
        mat1 = torch.ones(128, 1000, dtype=torch.half, device=device) * 100
        mat2 = torch.ones(1000, 128, dtype=torch.half, device=device) * 100
        out = torch.addmm(inp, mat1, mat2, alpha=0.001, beta=0.)
        # just check for no overflow on ROCM
        if TEST_WITH_ROCM:
            self.assertFalse(out.isinf().any())
        else:
            self.assertTrue((out == 10000.).all())
        inp = torch.zeros(3, 128, 128, dtype=torch.half, device=device)
        mat1 = torch.ones(3, 128, 1000, dtype=torch.half, device=device) * 100
        mat2 = torch.ones(3, 1000, 128, dtype=torch.half, device=device) * 100
        out = torch.baddbmm(inp, mat1, mat2, alpha=0.001, beta=0.)
        if TEST_WITH_ROCM:
            self.assertFalse(out.isinf().any())
        else:
            self.assertTrue((out == 10000.).all())
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = orig

    @onlyCUDA
    @dtypes(torch.float)
    def test_nearest_match_borrow_tunableop(self, device, dtype):
        # An untuned shape borrows from a neighbour differing in one free dim, the
        # borrow is benchmarked against the default, and the winner is recorded.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # Tune the donor shape only.
            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)
            after_tuning = self._force_nondefault_donor()

            # Reuse pass: no tuning, borrow allowed, record the outcome.
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)
            self.assertTrue(torch.cuda.tunable._nearest_match_is_enabled())
            self.assertTrue(torch.cuda.tunable._record_borrowed_is_enabled())

            # Same K/transpose, smaller N: eligible to borrow from the tuned shape.
            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            # The decision is persisted, so the untuned shape now has its own entry.
            self.assertGreater(len(torch.cuda.tunable.get_results()), after_tuning)

    @onlyCUDA
    @dtypes(torch.float)
    def test_large_shape_borrow_tunableop(self, device, dtype):
        # A real model's ladder reaches a dim of 102400, well above the 18432 that
        # every bucket since the degenerate-stride fix has stayed under. Tuning at
        # that size must not abort or hang, and the bucket below must still borrow.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            # K stays small: the 102400 dim is under test, not the total footprint.
            K, N = 64, 32
            B = torch.randn(K, N, device=device, dtype=dtype)
            A = torch.randn(102400, K, device=device, dtype=dtype)
            torch.matmul(A, B)
            after_tuning = self._force_nondefault_donor()
            self.assertGreater(after_tuning, 0)

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)

            # The next bucket down the same ladder, which has no entry of its own.
            A2 = torch.randn(51200, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            self.assertGreater(len(torch.cuda.tunable.get_results()), after_tuning)

    @onlyCUDA
    @dtypes(torch.float)
    def test_record_borrowed_disabled_tunableop(self, device, dtype):
        # With recording off there is no borrow at all: measuring a donor the
        # deployed process would never get is worse than not borrowing.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)
            after_tuning = self._force_nondefault_donor()
            persisted = self._results_file_rows()

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(False)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            # Nothing borrowed, so nothing recorded in memory or on disk.
            self.assertEqual(len(torch.cuda.tunable.get_results()), after_tuning)
            self.assertEqual(self._results_file_rows(), persisted)

    @onlyCUDA
    @dtypes(torch.float)
    def test_borrow_verdict_not_revalidated_tunableop(self, device, dtype):
        # The verdict stands: the second call of the same shape is an exact
        # hit, since RecordBorrowed persisted the borrow. The caller's Lookup
        # guard protects this. Counted in a subprocess (VERBOSE is sticky).
        #
        # Tuned here rather than in the child: Default can win a one-iteration
        # tune of this shape, and LookupNearest skips Default donors, so the
        # child would have nothing to borrow and the count would depend on
        # which kernel happened to win. _force_nondefault_donor settles that,
        # and the child is handed the finished file.
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        import textwrap

        script = textwrap.dedent(
            """
            import torch

            results_filename = {results_filename!r}
            try:
                torch.cuda.tunable.enable(False)
                torch.cuda.tunable.record_untuned_enable(False)
                torch.cuda.tunable.tuning_enable(False)
                torch.cuda.tunable.set_filename(results_filename, False)
                torch.cuda.tunable.enable(True)
                assert torch.cuda.tunable.read_file(results_filename)

                torch.cuda.tunable._nearest_match_enable(True)
                torch.cuda.tunable._record_borrowed_enable({record_borrowed})

                device = {device!r}
                dtype = {dtype}
                # Same borrow shape twice: only the first may validate.
                B = torch.randn(64, 32, device=device, dtype=dtype)
                A2 = torch.randn(32, 64, device=device, dtype=dtype)
                torch.matmul(A2, B)
                torch.matmul(A2, B)
            finally:
                torch.cuda.tunable.enable(False)
            """
        )

        donor_dir = tempfile.mkdtemp(prefix="tunableop_borrow_donor_")
        donor_file = os.path.join(donor_dir, "donors.csv")
        try:
            with self._tunableop_ctx():
                torch.cuda.tunable.set_max_tuning_iterations(1)
                A = torch.randn(64, 64, device=device, dtype=dtype)
                B = torch.randn(64, 32, device=device, dtype=dtype)
                torch.matmul(A, B)
                self._force_nondefault_donor()
                shutil.copyfile(torch.cuda.tunable.get_filename(), donor_file)

            for record_borrowed in (True, False):
                with self.subTest(record_borrowed=record_borrowed):
                    # A private copy per run: the child appends its verdict,
                    # and the next run must start from the donor alone.
                    results_filename = os.path.join(
                        donor_dir, f"results_{record_borrowed}.csv"
                    )
                    shutil.copyfile(donor_file, results_filename)
                    env = os.environ.copy()
                    # An inherited kill switch would stop the borrow entirely.
                    env.pop("PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED", None)
                    env.pop("PYTORCH_TUNABLEOP_RECORD_BORROWED_ENABLED", None)
                    env["PYTORCH_TUNABLEOP_VERBOSE"] = "3"
                    env["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"] = "out"
                    # The child resolves its own interpreter and modules;
                    # ours describe this process and can leave it unable to
                    # import torch at all.
                    env.pop("PYTHONPATH", None)
                    env.pop("PYTHONHOME", None)
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            script.format(
                                results_filename=results_filename,
                                device=device,
                                dtype=dtype,
                                record_borrowed=record_borrowed,
                            ),
                        ],
                        capture_output=True,
                        text=True,
                        env=env,
                        cwd=os.path.dirname(__file__),
                        check=True,
                    )

                    # The child only borrows, so the single search it may log
                    # is the borrow's FindFastestAmong; the repeat must log
                    # nothing. Raw matches, not parse_tunable_log: that keys on
                    # (op_sig, param_sig), so a second validation of the same
                    # shape overwrites the first and the repeat goes unseen --
                    # which is the regression this test exists for. Two
                    # candidates means FindFastestAmong ran over Default and
                    # the donor, proof the donor was measured. With recording
                    # off nothing is borrowed.
                    validations = len(
                        re.findall(
                            r"finding fastest for .*out of 2 candidates",
                            result.stdout,
                        )
                    )
                    self.assertEqual(
                        validations, 1 if record_borrowed else 0, result.stdout
                    )
        finally:
            shutil.rmtree(donor_dir, ignore_errors=True)

    @onlyCUDA
    @dtypes(torch.float)
    def test_unusable_donor_is_never_benchmarked_tunableop(self, device, dtype):
        # The in-process twin, test_unusable_donor_records_nothing, cannot tell
        # the guard from its absence: without DonorIsUsable the benchmark
        # throws on the missing kernel, the catch in ResolveWithoutExactHit
        # swallows it, and get_results() is unchanged either way. The log is
        # the only place the two differ, so this one counts it in a subprocess.
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        import textwrap

        script = textwrap.dedent(
            """
            import torch

            results_filename = {results_filename!r}
            try:
                torch.cuda.tunable.enable(False)
                torch.cuda.tunable.record_untuned_enable(False)
                torch.cuda.tunable.tuning_enable(False)
                torch.cuda.tunable.set_filename(results_filename, False)
                torch.cuda.tunable.enable(True)
                assert torch.cuda.tunable.read_file(results_filename)

                torch.cuda.tunable._nearest_match_enable(True)
                torch.cuda.tunable._record_borrowed_enable(True)

                device = {device!r}
                dtype = {dtype}
                B = torch.randn(64, 32, device=device, dtype=dtype)
                A2 = torch.randn(32, 64, device=device, dtype=dtype)
                torch.matmul(A2, B)
            finally:
                torch.cuda.tunable.enable(False)
            """
        )

        donor_dir = tempfile.mkdtemp(prefix="tunableop_unusable_donor_")
        results_filename = os.path.join(donor_dir, "results.csv")
        try:
            with self._tunableop_ctx():
                torch.cuda.tunable.set_max_tuning_iterations(1)
                A = torch.randn(64, 64, device=device, dtype=dtype)
                B = torch.randn(64, 32, device=device, dtype=dtype)
                torch.matmul(A, B)
                filename = torch.cuda.tunable.get_filename()
                # Every row renamed to a kernel this build does not register,
                # the same way the in-process test builds its donor.
                self._rewrite_results_file(
                    filename,
                    lambda row: [row[0], row[1], "NoSuchKernel_xyz", row[3]],
                )
                shutil.copyfile(filename, results_filename)

            env = os.environ.copy()
            env.pop("PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED", None)
            env.pop("PYTORCH_TUNABLEOP_RECORD_BORROWED_ENABLED", None)
            env["PYTORCH_TUNABLEOP_VERBOSE"] = "3"
            env["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"] = "out"
            # The child resolves its own interpreter and modules; ours
            # describe this process and can leave it unable to import torch.
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script.format(
                        results_filename=results_filename,
                        device=device,
                        dtype=dtype,
                    ),
                ],
                capture_output=True,
                text=True,
                env=env,
                cwd=os.path.dirname(__file__),
                check=True,
            )
        finally:
            shutil.rmtree(donor_dir, ignore_errors=True)

        # Turned away before anything is benchmarked. Drop DonorIsUsable and
        # both appear: the search first, then the throw it runs into.
        self.assertNotIn("finding fastest", result.stdout, result.stdout)
        self.assertNotIn("borrow validation failed", result.stdout, result.stdout)

    @onlyCUDA
    @dtypes(torch.float)
    def test_nearest_match_off_by_default_tunableop(self, device, dtype):
        # Borrowing is off unless a compile-time pass turns it on: a runtime
        # process has no reason to pay a nearest-match scan and a validation
        # benchmark on every miss.
        with self._tunableop_ctx():
            # These pin the fixture, not the C++ default, which
            # _set_tunableop_defaults has already cleared -- and the fixture
            # is worth pinning, since every borrow test below starts from it.
            # The real default is checked in a pristine process, by
            # test_reuse_pass_kill_switch_tunableop.
            self.assertFalse(torch.cuda.tunable._nearest_match_is_enabled())
            self.assertFalse(torch.cuda.tunable._record_borrowed_is_enabled())

            torch.cuda.tunable.set_max_tuning_iterations(1)
            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)
            after_tuning = len(torch.cuda.tunable.get_results())

            # Lookup-only, no borrowing: an unseen shape stays unrecorded.
            torch.cuda.tunable.tuning_enable(False)
            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)
            self.assertEqual(len(torch.cuda.tunable.get_results()), after_tuning)

    @onlyCUDA
    @dtypes(torch.float)
    def test_borrow_suppresses_record_untuned_tunableop(self, device, dtype):
        # A recorded borrow persists the shape as an exact entry, leaving offline
        # tuning nothing to find, so the same shape must not also be reported as
        # untuned.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)
            after_tuning = self._force_nondefault_donor()
            self.assertEqual(get_tunableop_untuned_entry_count(), 0)

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)
            torch.cuda.tunable.record_untuned_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            self.assertGreater(len(torch.cuda.tunable.get_results()), after_tuning)
            self.assertEqual(get_tunableop_untuned_entry_count(), 0)

    @onlyCUDA
    @dtypes(torch.float)
    def test_record_untuned_when_borrow_unrecorded_tunableop(self, device, dtype):
        # The converse: without record_borrowed nothing is persisted, so the shape
        # is still a genuine gap and has to reach the untuned file.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)
            self._force_nondefault_donor()
            persisted = self._results_file_rows()

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            # Nothing persisted, so the shape is still a genuine gap.
            self.assertEqual(self._results_file_rows(), persisted)
            self.assertGreater(get_tunableop_untuned_entry_count(), 0)

    @onlyCUDA
    @dtypes(torch.float)
    def test_borrow_benchmarks_only_default_and_donor_tunableop(self, device, dtype):
        # The borrow is a restricted two-candidate race against the default, not a
        # full re-tune, so the winner can only ever be the donor's solution or
        # Default -- never some third solution the backend offers.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)

            before = {(r[0], r[1]): r[2] for r in torch.cuda.tunable.get_results()}
            donor_solutions = set(before.values())

            self._force_nondefault_donor()
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            after = {(r[0], r[1]): r[2] for r in torch.cuda.tunable.get_results()}
            new_entries = set(after) - set(before)
            self.assertEqual(len(new_entries), 1)
            borrowed_solution = after[next(iter(new_entries))]
            self.assertIn(borrowed_solution, donor_solutions | {"Default"})

    @onlyCUDA
    @dtypes(torch.float)
    def test_nearest_match_precedes_wildcard_fallback_tunableop(self, device, dtype):
        # Both mechanisms answer a concrete miss. With nearest match on, a
        # nearest donor is preferred over the wildcard and whichever is used is
        # benchmarked and persisted; with it off, a wildcard hit is served
        # unvalidated and records nothing. So with both enabled the borrow
        # takes the branch, which the new entry is evidence of.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            # Tuned under the mask so a wildcard row exists alongside the
            # concrete one: with no wildcard present there is nothing for
            # nearest match to take precedence over.
            with torch.cuda.tunable.dynamic_dims_mask(M=True):
                torch.matmul(A, B)
            after_tuning = self._force_nondefault_donor()
            rows = self._results_file_rows()
            self.assertTrue(any("*" in r[1] for r in rows), rows)
            self.assertTrue(any("*" not in r[1] for r in rows), rows)

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)
            torch.cuda.tunable.wildcard_fallback_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            self.assertGreater(len(torch.cuda.tunable.get_results()), after_tuning)

    @onlyCUDA
    @dtypes(torch.float)
    def test_wildcard_donor_validated_and_persisted_tunableop(self, device, dtype):
        # With no usable nearest donor but a wildcard entry present, the
        # wildcard kernel is validated against Default (not returned blindly),
        # and the verdict is persisted. Tunes under dynamic_dims_mask so the
        # wildcard entry really exists, then drops the concrete row so nearest
        # has no donor.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K = 64
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, 32, device=device, dtype=dtype)
            with torch.cuda.tunable.dynamic_dims_mask(M=True):
                torch.matmul(A, B)

            filename = torch.cuda.tunable.get_filename()
            # Keep only wildcard rows (param sig contains '*').
            self._force_nondefault_donor()
            self._rewrite_results_file(
                filename, lambda row: row if "*" in row[1] else None
            )
            torch.cuda.tunable._clear_all()
            self.assertTrue(torch.cuda.tunable.read_file(filename))
            before = len(torch.cuda.tunable.get_results())
            self.assertGreater(before, 0)
            before_rows = self._results_file_rows()

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)
            torch.cuda.tunable.wildcard_fallback_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            self.assertGreater(len(torch.cuda.tunable.get_results()), before)
            # "persisted" in the name: the verdict must reach the file, which
            # get_results() alone does not show.
            self.assertGreater(len(self._results_file_rows()), len(before_rows))

    @onlyCUDA
    @dtypes(torch.float)
    def test_unusable_donor_records_nothing_tunableop(self, device, dtype):
        # A donor naming an unregistered solution (e.g. a results file from a
        # build with more backends) is a miss, not a fault: nothing validated,
        # nothing recorded.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)

            filename = torch.cuda.tunable.get_filename()
            self._rewrite_results_file(
                filename, lambda row: [row[0], row[1], "NoSuchKernel_xyz", row[3]]
            )
            torch.cuda.tunable._clear_all()
            self.assertTrue(torch.cuda.tunable.read_file(filename))
            before = len(torch.cuda.tunable.get_results())
            self.assertGreater(before, 0)

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            self.assertEqual(len(torch.cuda.tunable.get_results()), before)

    def _results_file_rows(self):
        # What was actually persisted, as opposed to get_results(), which is
        # the in-memory map. Asserting on the file is what proves a borrow
        # reached disk rather than only memory.
        import csv
        import os
        filename = torch.cuda.tunable.get_filename()
        if not os.path.exists(filename):
            return []
        with open(filename) as f:
            return [r for r in csv.reader(f) if r and r[0] != "Validator"]

    def _force_nondefault_donor(self):
        """Make every tuned row a usable non-Default solution; skip if none.

        LookupNearest skips Default donors, so a tune that Default happens to
        win leaves nothing to borrow and a positive borrow test would pass
        while exercising none of the path. The substitute is taken from this
        run rather than invented: an unreachable name would be an unusable
        donor, which is a different case (see the unusable-donor test).
        Returns the entry count after reloading.
        """
        import csv
        filename = torch.cuda.tunable.get_filename()
        with open(filename) as f:
            rows = [r for r in csv.reader(f) if r and r[0] != "Validator"]
        usable = [r[2] for r in rows if r[2] != "Default"]
        if not usable:
            self.skipTest("tuning picked Default, so no donor can be borrowed")
        self._rewrite_results_file(
            filename, lambda row: [row[0], row[1], usable[0], row[3]]
        )
        torch.cuda.tunable._clear_all()
        self.assertTrue(torch.cuda.tunable.read_file(filename))
        return len(torch.cuda.tunable.get_results())

    def _rewrite_results_file(self, filename, transform):
        # Rewrite every non-Validator row of a results file through `transform`,
        # which takes and returns a [op_sig, param_sig, solution, time] row,
        # or None to drop the row. Tests mutate a *real* tuned entry rather
        # than hand-authoring signatures, so the entry stays exactly what the
        # runtime would emit.
        import csv
        with open(filename) as f:
            rows = [r for r in csv.reader(f) if r]
        with open(filename, "w", newline="") as f:
            # The reader splits on '\n', so csv's default '\r\n' leaves a stray
            # '\r' on the last field of every row -- which silently fails the
            # validator check and makes read_file return False.
            writer = csv.writer(f, lineterminator="\n")
            for row in rows:
                if row[0] == "Validator":
                    writer.writerow(row)
                else:
                    rewritten = transform(row)
                    if rewritten is not None:
                        writer.writerow(rewritten)

    @onlyCUDA
    @dtypes(torch.float)
    def test_borrow_skips_default_donor_tunableop(self, device, dtype):
        # A donor whose recorded result is Default must not be borrowed. Normal
        # tuning records Default when it wins, so such entries do sit in the map;
        # borrowing one would mask a farther specialized donor and make the
        # validator benchmark Default against Default.
        import os
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)

            filename = torch.cuda.tunable.get_filename()
            self.assertTrue(os.path.exists(filename))

            # Make the sole donor a Default winner, then reload so the manager
            # holds exactly that.
            self._rewrite_results_file(
                filename, lambda row: [row[0], row[1], "Default", row[3]]
            )
            torch.cuda.tunable._clear_all()
            self.assertTrue(torch.cuda.tunable.read_file(filename))
            before = len(torch.cuda.tunable.get_results())
            self.assertGreater(before, 0)

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)

            # Eligible on shape, but the only candidate is Default, so there is
            # nothing worth borrowing and nothing should be recorded.
            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            self.assertEqual(len(torch.cuda.tunable.get_results()), before)

    @onlyCUDA
    @dtypes(torch.float)
    def test_borrow_rejects_padded_leading_dim_tunableop(self, device, dtype):
        # A leading dim may only be treated as a function of m/n/k when it is
        # tight. A padded ld carries alignment the backend's algo choice depends
        # on, so a donor that differs in a padded ld must not be borrowed even
        # though its logical dims are otherwise eligible.
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)

            filename = torch.cuda.tunable.get_filename()

            def pad_lds(row):
                # Signature tail is ..._ld_<lda>_<ldb>_<ldc>[_suffix]. Widen each
                # ld past its logical extent so none of them is tight.
                parts = row[1].split("_")
                i = parts.index("ld")
                for off in (1, 2, 3):
                    parts[i + off] = str(int(parts[i + off]) + 8)
                return [row[0], "_".join(parts), row[2], row[3]]

            self._force_nondefault_donor()
            self._rewrite_results_file(filename, pad_lds)
            torch.cuda.tunable._clear_all()
            self.assertTrue(torch.cuda.tunable.read_file(filename))
            before = len(torch.cuda.tunable.get_results())
            self.assertGreater(before, 0)

            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            self.assertEqual(len(torch.cuda.tunable.get_results()), before)

    @onlyCUDA
    @dtypes(torch.float)
    def test_borrow_persists_with_record_untuned_tunableop(self, device, dtype):
        # record_untuned and record_borrowed are both on during a reuse pass:
        # the borrow suppresses the untuned record precisely so it can record the
        # decision instead. Nothing bulk-writes the results map at shutdown, so
        # the borrowed entry has to reach the file here or it is lost on exit.
        # Assert on file contents rather than get_results(), which would pass
        # even when nothing was written.
        import csv
        with self._tunableop_ctx():
            torch.cuda.tunable.set_max_tuning_iterations(1)

            K, M = 64, 32
            A = torch.randn(64, K, device=device, dtype=dtype)
            B = torch.randn(K, M, device=device, dtype=dtype)
            torch.matmul(A, B)

            filename = torch.cuda.tunable.get_filename()
            with open(filename) as f:
                before_rows = {(r[0], r[1]) for r in csv.reader(f) if r and r[0] != "Validator"}

            self._force_nondefault_donor()
            torch.cuda.tunable.tuning_enable(False)
            torch.cuda.tunable.record_untuned_enable(True)
            torch.cuda.tunable._nearest_match_enable(True)
            torch.cuda.tunable._record_borrowed_enable(True)

            A2 = torch.randn(32, K, device=device, dtype=dtype)
            torch.matmul(A2, B)

            with open(filename) as f:
                after_rows = {(r[0], r[1]) for r in csv.reader(f) if r and r[0] != "Validator"}

            self.assertEqual(len(after_rows - before_rows), 1)

    @setLinalgBackendsToDefaultFinally
    def test_preferred_linalg_library(self):
        # The main purpose of this test is to make sure these "backend" calls work normally without raising exceptions.
        x = torch.randint(2, 5, (2, 4, 4), device='cuda', dtype=torch.double)

        torch.backends.cuda.preferred_linalg_library('cusolver')
        out1 = torch.linalg.inv(x)

        torch.backends.cuda.preferred_linalg_library('default')
        # Although linalg preferred flags doesn't affect CPU currently,
        # we set this to make sure the flag can switch back to default normally.
        out_ref = torch.linalg.inv(x.cpu())

        self.assertEqual(out_ref, out1.cpu())

        if torch.cuda.has_magma:
            torch.backends.cuda.preferred_linalg_library('magma')
            out2 = torch.linalg.inv(x)
            self.assertEqual(out1, out2)

    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @setBlasBackendsToDefaultFinally
    def test_preferred_blas_library(self):
        # The main purpose of this test is to make sure these "backend" calls work normally without raising exceptions.
        m1 = torch.randint(2, 5, (2048, 2400), device='cuda', dtype=torch.float)
        m2 = torch.randint(2, 5, (128, 2400), device='cuda', dtype=torch.float)

        torch.backends.cuda.preferred_blas_library('cublaslt')
        out1 = torch.nn.functional.linear(m1, m2)

        torch.backends.cuda.preferred_blas_library('cublas')
        out2 = torch.nn.functional.linear(m1, m2)

        # Although blas preferred flags doesn't affect CPU currently,
        # we set this to make sure the flag can switch back to default normally.
        out_ref = torch.nn.functional.linear(m1.cpu(), m2.cpu())

        self.assertEqual(out1, out2)
        self.assertEqual(out_ref, out2.cpu())

    @skipIfRocmArch(NAVI_ARCH)
    @skipCUDAIfNotRocm
    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @setBlasBackendsToDefaultFinally
    def test_ck_blas_library(self):
        m1 = torch.randint(2, 5, (7168, 8192), device='cuda', dtype=torch.float)
        m2 = torch.randint(2, 5, (1280, 8192), device='cuda', dtype=torch.float)

        torch.backends.cuda.preferred_blas_library('ck')
        ck_out = torch.nn.functional.linear(m1, m2)

        cpu_out = torch.nn.functional.linear(m1.cpu(), m2.cpu())

        self.assertEqual(ck_out, cpu_out)

    @skipIfRocmArch(NAVI_ARCH)
    @skipCUDAIfNotRocm
    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @setBlasBackendsToDefaultFinally
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
    @decorateIf(
        unittest.skip('bfloat16 case skipped on gfx90a'),
        lambda p: p['dtype'] == torch.bfloat16 and isRocmArchAnyOf(MI200_ARCH),
    )
    def test_ck_blas_library_mm(self, dtype):
        if dtype == torch.bfloat16 and isRocmArchAnyOf(MI200_ARCH):
            self.skipTest("bfloat16 case skipped on gfx90a")
        device = 'cuda'
        shapes = [(7168, 8192, 1280), (1280, 8192, 7168), (8192, 8192, 1280)]
        for M, K, N in shapes:
            # Small integers keep every partial sum exact, even in float16.
            a = torch.randint(-2, 3, (M, K), device=device, dtype=torch.float32).to(dtype)
            b = torch.randint(-2, 3, (K, N), device=device, dtype=torch.float32).to(dtype)
            cpu_out = torch.mm(a.cpu().double(), b.cpu().double()).to(dtype)
            with blas_library_context("ck"):
                ck_out = torch.mm(a, b)
            self.assertEqual(ck_out, cpu_out)

    @skipIfRocmArch(NAVI_ARCH)
    @skipCUDAIfNotRocm
    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @setBlasBackendsToDefaultFinally
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_ck_blas_library_addmm(self, dtype):
        a = torch.randint(-2, 3, (256, 64), device="cuda").to(dtype)
        b = torch.randint(-2, 3, (64, 512), device="cuda").to(dtype)
        for bias_shape in [(256, 512), (512,)]:
            bias = torch.randint(-2, 3, bias_shape, device="cuda").to(dtype)
            for alpha, beta in [(1, 0), (2, 0), (1, 1), (2, 0.5)]:
                expected = torch.addmm(bias.cpu().double(), a.cpu().double(), b.cpu().double(), alpha=alpha, beta=beta)
                with blas_library_context("ck"):
                    out = torch.addmm(bias, a, b, alpha=alpha, beta=beta)
                self.assertEqual(out, expected.to(dtype))

    @skipIfRocmArch(NAVI_ARCH)
    @skipCUDAIfNotRocm
    @unittest.skipIf(not blaslt_supported_device(), "blasLt not supported on current device")
    @setBlasBackendsToDefaultFinally
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_ck_blas_library_unsupported_falls_back(self, dtype):
        def check(fn, *args, **kwargs):
            expected = fn(*(t.cpu().double() for t in args), **kwargs).to(dtype)
            with blas_library_context("ck"):
                self.assertEqual(fn(*args, **kwargs), expected)

        def make(*shape):
            return torch.randint(-2, 3, shape, device="cuda").to(dtype)

        # No CK GEMM instance accepts these shapes.
        for m, n, k in [(77, 129, 63), (128, 128, 130)]:
            check(torch.mm, make(m, k), make(k, n))
            check(torch.mm, make(k, m).t(), make(n, k).t())
        a, b, c = make(4, 128, 512), make(4, 96, 512).mT, make(4, 128, 96)
        for a_, b_ in [(a, b), (a.contiguous(), b.contiguous()), (a.mT.contiguous().mT, b)]:
            check(torch.bmm, a_, b_)
            # Batch strides that are not the packed m * k and k * n.
            check(torch.bmm, a_[:, :, :256], b_[:, :256])
            check(torch.baddbmm, c, a_, b_, alpha=0.5, beta=2)

    def _ldl_scaled_residuals(self, A, B, norms):
        # LDL has no factors to multiply out, so its backward stability is checked
        # through the solve, with the scaled residual of Netlib (see xSYT02) and MAGMA,
        # ||AX - B|| / (||A|| * ||X|| * n * eps). The solve runs on the CPU.
        compute_dtype = torch.cdouble if A.dtype.is_complex else torch.double
        eps = torch.finfo(A.dtype).eps
        n = A.shape[-1]
        LD, pivots = torch.linalg.ldl_factor(A, hermitian=True)
        A, B = A.cpu(), B.cpu()
        X = torch.linalg.ldl_solve(LD.cpu(), pivots.cpu(), B, hermitian=True)
        A, B, X = (t.to(compute_dtype) for t in (A, B, X))
        residual = (A @ X).sub_(B)
        return [norm(residual) / (norm(A) * norm(X) * n * eps) for norm in norms]

    def _check_ldl_factor_random(self, n, device, dtype):
        A = torch.randn(n, n, device=device, dtype=dtype)
        A = A + A.mH
        B = torch.randn(n, 3, device=device, dtype=dtype)
        norm = partial(torch.linalg.matrix_norm, ord='fro')
        [scaled_residual] = self._ldl_scaled_residuals(A, B, (norm,))
        # see test_linalg_ldl_factor_stability_large_inputs
        K = 1.0
        self.assertTrue(scaled_residual < K)

        # The last pivot is only checked, not factored. A zero last row/col is never
        # interchanged and gets only zero updates, so that pivot is exactly zero.
        A[-1, :] = A[:, -1] = 0
        _, pivots, info = torch.linalg.ldl_factor_ex(A, hermitian=True)
        self.assertEqual(pivots[-1].item(), n)
        self.assertEqual(info.item(), n)

    @slowTest
    @skipIfRocm
    @skipIfNoLapack
    @skipCUDAIfNoCusolver
    @dtypes(*complex_types())
    def test_linalg_ldl_factor_stability_large_inputs(self, device, dtype):
        # Check whether the LDL factorization (Bunch-Kaufman, hermitian=True) is
        # backward stable, as in test_linalg_batched_lu_stability_large_inputs but
        # through the solve (_ldl_scaled_residuals).
        # NOTE: panels of more than 2048 rows are factored by a cooperative kernel
        b = 2  # the batch is factored one matrix at a time
        ns = (259, 513, 1027, 2048, 2049, 4100)

        # Random Hermitian inputs are indefinite: about 60% of the pivots are 2x2
        # blocks, and about 20% are 1x1 with an interchange
        def make_well_conditioned(*shape):
            # Eigenvalues of both signs
            t = torch.randn(*shape, device=device, dtype=dtype)
            q, _ = torch.linalg.qr(t)
            s = torch.rand(*shape[:-1], device=device, dtype=dtype).real.add_(0.5)
            s[..., ::2] *= -1
            return (q * s.unsqueeze(-2)) @ q.mH

        def make_ill_conditioned(*shape):
            t = torch.randn(*shape, device=device, dtype=dtype)
            return t + t.mH

        make_input_methods = (make_well_conditioned, make_ill_conditioned)
        matrix_norm = partial(torch.linalg.matrix_norm, dim=(-2, -1))

        for n, make_input in product(ns, make_input_methods):
            A = make_input(b, n, n)
            B = torch.randn(b, n, 3, device=device, dtype=dtype)
            # Netlib uses 1-norm, MAGMA uses Frobenius
            norms = (partial(matrix_norm, ord=1), partial(matrix_norm, ord='fro'))
            for scaled_residual in self._ldl_scaled_residuals(A, B, norms):
                # Very conservative, see test_linalg_batched_lu_stability_large_inputs
                K = 1.0
                self.assertTrue((scaled_residual < K).all())

        # Check info vector. Note, it is 1-based
        for n in (300, 2049):
            A = make_well_conditioned(5, n, n)
            A[0, 0, :] = A[0, :, 0] = 0
            A[2, -1, :] = A[2, :, -1] = 0
            A[4].zero_()
            LD, _, info = torch.linalg.ldl_factor_ex(A, hermitian=True)
            self.assertTrue(torch.isfinite(LD).all())
            self.assertEqual(info.tolist(), [1, 0, n, 0, 1])

    @skipIfRocm
    @skipIfNoLapack
    @setLinalgBackendsToDefaultFinally
    @dtypes(*complex_types())
    def test_linalg_ldl_factor_edge_cases(self, device, dtype):
        # Empty inputs, in the matrix, the batch, or both
        for shape in ((0, 0), (2, 0, 0), (0, 5, 5), (0, 2, 5, 5), (2, 0, 5, 5), (0, 0, 0), (2, 0, 0, 0)):
            A = torch.empty(shape, device=device, dtype=dtype)
            LD, pivots, info = torch.linalg.ldl_factor_ex(A, hermitian=True)
            self.assertEqual(LD.shape, A.shape)
            self.assertEqual(pivots.shape, A.shape[:-1])
            self.assertEqual(info, torch.zeros(A.shape[:-2], device=device, dtype=torch.int32))

        # Small inputs, compared with LAPACK directly. n = 1 is not factored: the pivot is
        # the entry itself, and info flags it if it is zero, ignoring its imaginary part
        # as for any Hermitian diagonal. Up to n = 5, a single panel factors the matrix.
        def compare_with_cpu(A):
            LD, pivots, info = torch.linalg.ldl_factor_ex(A, hermitian=True)
            LD_ref, pivots_ref, info_ref = torch.linalg.ldl_factor_ex(A.cpu(), hermitian=True)
            self.assertEqual(LD, LD_ref)
            self.assertEqual(pivots, pivots_ref)
            self.assertEqual(info, info_ref)

        values = [2.0, 0.0] + ([3j, -2 + 1j] if dtype.is_complex else [])
        compare_with_cpu(torch.tensor(values, device=device, dtype=dtype).reshape(-1, 1, 1))
        for n in range(2, 6):
            t = torch.randn(5, n, n, device=device, dtype=dtype)
            A = t + t.mH
            A[1].diagonal().zero_()  # 2x2 pivots
            A[2, 0, :] = A[2, :, 0] = 0  # info = 1
            A[3, -1, :] = A[3, :, -1] = 0  # info = n
            A[4].zero_()  # info = 1
            compare_with_cpu(A)

        # The smallest shapes, and shapes around the panel boundaries. Panels end on
        # multiples of nb and so take 2 to nb + 1 columns (see ldl_factor_panels), where
        # nb depends on the dtype, the GPU and n (see ldl::panel_width and
        # test_linalg_ldl_factor_panel_widths).
        panel_widths = (16, 24, 32, 48, 64, 96, 128)
        ns = {1, 2, 3}
        for nb in panel_widths:
            ns |= {nb + i for i in (-1, 0, 1, 2)}
        for n in sorted(ns):
            self._check_ldl_factor_random(n, device, dtype)

        # Non-finite inputs. At n = 64 they also go through the trailing GEMM, as
        # ldl::panel_width gives nb <= 32 there.
        factor = partial(torch.linalg.ldl_factor_ex, hermitian=True)
        for n in (5, 64):
            t = torch.randn(n, n, device=device, dtype=dtype)
            A = t + t.mH

            # The imaginary part of a Hermitian diagonal is ignored, even when it is inf.
            # A's diagonal is already real, so A gives the expected result.
            A_inf = A.clone()
            A_inf.diagonal().imag.fill_(inf)
            self.assertEqual(factor(A_inf), factor(A), atol=0, rtol=0)

            # NaNs. The pivot search skips them, so in an all-NaN column it finds no row
            # to swap with and returns -1. The kernel has to keep that column in place
            # rather than swap it with row -1, out of bounds (see ilambda < 0 in
            # ldl_diagonal_panel_fused_kernel). Every pivot then has to be a valid row,
            # 1 <= |pivot| <= n. LAPACK pivots NaNs differently, so there is no CPU reference.
            A_nan = A.repeat(3, 1, 1)
            A_nan[0] = nan
            A_nan[1, 0, :] = A_nan[1, :, 0] = nan
            A_nan[2, n // 2, :] = A_nan[2, :, n // 2] = nan
            pivots = factor(A_nan).pivots.abs()
            self.assertTrue(((pivots >= 1) & (pivots <= n)).all())

        # cuSOLVER has no Hermitian LDL for complex inputs, so the cusolver backend
        # takes the custom kernel too, rather than raising
        torch.backends.cuda.preferred_linalg_library('cusolver')
        t = torch.randn(4, 5, 5, device=device, dtype=dtype)
        A = t + t.mH
        A[1].diagonal().zero_()  # 2x2 pivots
        A[2, -1, :] = A[2, :, -1] = 0  # info = 5
        A[3].zero_()  # info = 1
        compare_with_cpu(A)

    @skipIfRocm
    @skipIfNoLapack
    # One dtype keeps it fast, test_linalg_ldl_factor_stability_large_inputs covers both
    @dtypes(torch.complex64)
    def test_linalg_ldl_factor_batched_large_panels(self, device, dtype):
        # A non-slow subset of test_linalg_ldl_factor_stability_large_inputs. The edge cases
        # stop at n = 130, while n = 600 gives the single-block panel kernel more rows than
        # threads (256), and n = 2100 starts with panels of more than COOP_MIN_ROWS = 2048
        # rows, which the cooperative kernel factors. Both run on a batch of 2.
        b = 2
        norm = partial(torch.linalg.matrix_norm, ord='fro')
        for n in (600, 2100):
            t = torch.randn(b, n, n, device=device, dtype=dtype)
            A = t + t.mH
            B = torch.randn(b, n, 3, device=device, dtype=dtype)
            [scaled_residual] = self._ldl_scaled_residuals(A, B, (norm,))
            # see test_linalg_ldl_factor_stability_large_inputs
            K = 1.0
            self.assertTrue((scaled_residual < K).all())

    @skipIfRocm
    # Real inputs go to cuSOLVER (see ldl_factor_kernel)
    @dtypes(*complex_types())
    def test_linalg_ldl_factor_zero_row_col_info(self, device, dtype):
        # An exactly zero row/col makes the input singular, so info has to flag it. It stays
        # exactly zero only if its row of L moves along with it when it becomes the
        # curr_step + 1 partner of a 2x2 pivot that is not the first of its panel. That is
        # about a third of random inputs, so a batch of 32 all but surely hits it.
        b, n = 32, 300
        t = torch.randn(b, n, n, device=device, dtype=dtype)
        A = t + t.mH
        for i, k in enumerate(torch.linspace(1, n - 2, b).long().tolist()):
            A[i, k, :] = A[i, :, k] = 0
        info = torch.linalg.ldl_factor_ex(A, hermitian=True).info
        self.assertTrue((info > 0).all())

    @slowTest
    @skipIfRocm
    @skipIfNoLapack
    # nb grows with n (see ldl::panel_width). On H100, 4097, 8193 and 16385 are the first
    # n with nb = 64, 96 and 128 (complex64 skips 64).
    # On GB200, 16385 reaches the widest nb of complex64, and complex128 needs 20481.
    @parametrize("n", (4097, 8193, 16385, 20481))
    # A, LD and one temporary on the device
    @largeTensorTest(lambda self, device, dtype, n: 3 * n * n * dtype.itemsize, device="cuda")
    # A and LD in the CPU solve, in double precision
    @largeTensorTest(lambda self, device, dtype, n: 2 * n * n * (16 if dtype.is_complex else 8), device="cpu")
    @dtypes(*complex_types())
    def test_linalg_ldl_factor_panel_widths(self, device, dtype, n):
        if n == 20481 and dtype != torch.complex128:
            self.skipTest("Reaches no new panel width")
        self._check_ldl_factor_random(n, device, dtype)

    @skipCUDAIfNotRocm
    @serialTest()
    def test_eigh_workspace_growth_with_full_caching_allocator(self, device):
        # Warm up n=1024 so the rocBLAS GEMM code objects are loaded. Then
        # allocate until the device is full: 1 GiB blocks, then 64 MiB, 2 MiB,
        # and 256 KiB, so the leftover hole is under 256 KiB. Deleting those
        # tensors returns the blocks to the caching allocator without
        # empty_cache. rocBLAS hipMalloc still cannot grow the handle
        # workspace. The n=2048 syevd workspace is taken from that cache.
        def spd(n):
            a = torch.randn(4, n, n, device=device)
            return a @ a.mT + torch.eye(n, device=device)

        warmup = spd(1024)
        torch.linalg.eigh(warmup)
        torch.cuda.synchronize()
        del warmup

        chunks = []
        try:
            for size in (1 << 30, 64 << 20, 2 << 20, 256 << 10):
                try:
                    while True:
                        chunks.append(torch.empty(size, dtype=torch.uint8, device=device))
                except torch.OutOfMemoryError:
                    pass
            del chunks
            chunks = []
            values, _ = torch.linalg.eigh(spd(2048))
            torch.cuda.synchronize()
            # isnan on device would load a new kernel while the device is still
            # full. The copy is a memcpy of the finished eigenvalues.
            self.assertFalse(torch.isnan(values.cpu()).any())
        finally:
            del chunks
            torch.cuda.empty_cache()

    @skipIfRocm
    @skipCUDAIfNoCusolver
    @setLinalgBackendsToDefaultFinally
    @dtypes(torch.float32, torch.complex64)
    def test_svd_magma_backend(self, device, dtype):
        # CUDA svd always runs cuSOLVER, so the MAGMA backend must not change the Vh layout or reject driver=
        torch.backends.cuda.preferred_linalg_library("magma")
        for shape in ((3, 5, 4), (2, 40, 36)):
            A = make_tensor(shape, device=device, dtype=dtype)
            for driver in (None, "gesvd", "gesvdj"):
                U, S, Vh = torch.linalg.svd(A, full_matrices=False, driver=driver)
                self.assertEqual((U * S.unsqueeze(-2)) @ Vh, A, atol=1e-4, rtol=1e-4)

    @skipCUDAIfNoCusolver
    @skipCUDAIfNotRocm
    @dtypes(torch.float32, torch.complex64)
    def test_svd_driver_ignored_on_rocm(self, device, dtype):
        # These convergent controls check warnings and ignored selection, not fallback execution.
        for shape in ((2, 2), (0, 0), (2, 0), (0, 2), (0, 2, 2)):
            A = (torch.diag(torch.tensor([2.0, 1.0], device=device, dtype=dtype))
                 if shape == (2, 2) else torch.empty(shape, device=device, dtype=dtype))
            expected = [self._call_without_rocm_driver_warning(call)
                        for _, call in self._svd_driver_calls(A, None)]
            for driver in ("gesvd", "gesvdj", "gesvda"):
                for (op, call), result in zip(self._svd_driver_calls(A, driver), expected):
                    with self.subTest(shape=shape, driver=driver, op=op):
                        with self.assertWarnsOnceRegex(UserWarning, ".*driver.*ignored on ROCm"):
                            actual = call()
                        self.assertEqual(actual, result)

    @skipCUDAIfNoCusolver
    @skipIfNoNvmath
    @dtypes(torch.float, torch.double)
    def test_polar_matches_svd(self, device, dtype):
        # On CUDA with nvmath present, the cuSOLVER Xpolar path and the SVD-based
        # aten kernel should agree on the polar factors. Invoke the Xpolar kernel
        # directly so the comparison exercises it specifically, and check the
        # reported residual is small. A full-rank input makes the polar
        # decomposition unique, so the two algorithms must match exactly.
        from torch._native.ops.polar import nvmath_impl as nv
        from torch._native.ops.polar.impl import _check_nvmath

        # The test invokes the Xpolar kernel directly, bypassing the override's
        # runtime gate/fallback, so skip when the loaded cuSOLVER does not expose
        # Xpolar (e.g. a CUDA runtime older than the version that added it).
        if not _check_nvmath():
            self.skipTest("cuSOLVER runtime does not expose Xpolar")

        make_fullrank = make_fullrank_matrices_with_distinct_singular_values
        A = make_fullrank(32, 16, device=device, dtype=dtype)
        U, H, residual = nv.polar_xpolar(A, return_residual=True)
        self.assertLess(residual.item(), 1e-6)
        # SVD-based reference (the aten kernel that backs the CPU/fallback path).
        Up, S, Vh = torch.linalg.svd(A, full_matrices=False)
        U_ref = Up @ Vh
        H_ref = Vh.mH @ (S.unsqueeze(-1) * Vh)
        H_ref = 0.5 * (H_ref + H_ref.mH)
        self.assertEqual(U, U_ref)
        self.assertEqual(H, H_ref)


class TestLinalgCpuOnly(_TestLinalgMixin, TestCase):
    """CPU-specific linear algebra tests."""
    hw_classification = HardwareClassification.CPU

    @preserves_device_selection
    def setUp(self):
        super().setUp()

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_eigh_lwork_lapack(self, device, dtype):
        # test that the calculated lwork does not cause a crash, see https://github.com/pytorch/pytorch/issues/145801
        t = torch.rand(3000, 3000, device=device, dtype=dtype)
        y = torch.linalg.eigh(t)
        self.assertEqual(y.eigenvalues.shape, (3000,))

    def test_norm_complexhalf(self, device):
        def gen_error_message(input_size, ord, keepdim, dim=None):
            return f"complex norm failed for input size {input_size}, ord={ord}, keepdim={keepdim}, dim={dim}"

        vector_ords = [None, 0, 1, 2, 3, inf, -1, -2, -3, -inf]

        # Test supported ords
        for keepdim in [False, True]:
            # vector norm
            x = torch.randn(25, device=device, dtype=torch.chalf)
            x_cfloat = x.to(torch.cfloat)
            for ord in vector_ords:
                res = torch.linalg.norm(x, ord, keepdim=keepdim)
                res_float = torch.linalg.norm(x_cfloat, ord, keepdim=keepdim)
                msg = gen_error_message(x.size(), ord, keepdim)
                self.assertEqual(res.shape, res_float.shape, msg=msg)
                self.assertEqual(res.dtype, torch.half, msg=msg)
                self.assertEqual(res, res_float, msg=msg, exact_dtype=False)

                res_out = torch.tensor([], device=device, dtype=res.dtype)
                torch.linalg.norm(x, ord, keepdim=keepdim, out=res_out)
                self.assertEqual(res_out.shape, res_float.shape, msg=msg)
                self.assertEqual(res_out.dtype, torch.half, msg=msg)
                self.assertEqual(res_out, res_float, msg=msg, exact_dtype=False)

    @dtypes(*floating_and_complex_types())
    def test_linalg_lu_cpu_errors(self, device, dtype):
        # Square tests
        sample = torch.randn(3, 2, 2, device=device, dtype=dtype)
        B = torch.randn(3, 2, 2, device=device, dtype=dtype)
        LU, pivots = torch.linalg.lu_factor(sample)

        # This should run without issues
        torch.linalg.lu_solve(LU, pivots, B, adjoint=True)
        torch.lu_unpack(LU, pivots)

        pivots[0] = 0
        with self.assertRaisesRegex(RuntimeError, r"greater or equal to 1"):
            torch.linalg.lu_solve(LU, pivots, B, adjoint=True)
        with self.assertRaisesRegex(RuntimeError, r"between 1 and LU.size\(-2\)."):
            torch.lu_unpack(LU, pivots)

        pivots[0] = 3
        with self.assertRaisesRegex(RuntimeError, r"smaller or equal to LU.size\(-2\)"):
            torch.linalg.lu_solve(LU, pivots, B, adjoint=True)
        with self.assertRaisesRegex(RuntimeError, r"between 1 and LU.size\(-2\)."):
            torch.lu_unpack(LU, pivots)

        # Rectangular tests
        sample = torch.randn(3, 4, 2, device=device, dtype=dtype)
        B = torch.randn(3, 4, 2, device=device, dtype=dtype)
        LU, pivots = torch.linalg.lu_factor(sample)

        # This should run without issues
        torch.lu_unpack(LU, pivots)

        pivots[0] = 0
        with self.assertRaisesRegex(RuntimeError, r"between 1 and LU.size\(-2\)."):
            torch.lu_unpack(LU, pivots)

        pivots[0] = 5
        with self.assertRaisesRegex(RuntimeError, r"between 1 and LU.size\(-2\)."):
            torch.lu_unpack(LU, pivots)

        # Rectangular tests
        sample = torch.randn(2, 3, 5, device=device, dtype=dtype)
        B = torch.randn(2, 3, 5, device=device, dtype=dtype)
        LU, pivots = torch.linalg.lu_factor(sample)

        # This should run without issues
        torch.lu_unpack(LU, pivots)

        pivots[0] = 0
        with self.assertRaisesRegex(RuntimeError, r"between 1 and LU.size\(-2\)."):
            torch.lu_unpack(LU, pivots)

        pivots[0] = 4
        with self.assertRaisesRegex(RuntimeError, r"between 1 and LU.size\(-2\)."):
            torch.lu_unpack(LU, pivots)

    @unittest.skipIf(not TEST_SCIPY or (TEST_SCIPY and version.parse(scipy.__version__) < version.parse('1.4.1')),
                     "Scipy not found or older than 1.4.1")
    @skipCPUIfNoLapack
    @skipIfTorchDynamo("fails in tracing scipy.sparse.lobpcg")
    @dtypes(torch.double)
    def test_lobpcg_scipy(self, device, dtype):
        """Compare torch and scipy.sparse.linalg implementations of lobpcg
        """
        import time
        from torch.testing._internal.common_utils import random_sparse_pd_matrix
        from torch._linalg_utils import matmul as mm
        from scipy.sparse.linalg import lobpcg as scipy_lobpcg
        import scipy.sparse

        def toscipy(A):
            if A.layout == torch.sparse_coo:
                values = A.coalesce().values().cpu().numpy().copy()
                indices = A.coalesce().indices().cpu().numpy().copy()
                return scipy.sparse.coo_matrix((values, (indices[0], indices[1])), A.shape)
            return A.cpu().numpy().copy()

        niter = 1000
        repeat = 10
        m = 500   # size of the square matrix
        k = 7     # the number of requested eigenpairs
        A1 = random_sparse_pd_matrix(m, density=2.0 / m, device=device, dtype=dtype)
        B1 = random_sparse_pd_matrix(m, density=2.0 / m, device=device, dtype=dtype)
        X1 = torch.randn((m, k), dtype=dtype, device=device)

        A2 = toscipy(A1)
        B2 = toscipy(B1)
        X2 = toscipy(X1)

        lambdas1 = []

        def tracker(worker):
            lambdas1.append(worker.E[:])

        tol = 1e-8
        # tol for scipy lobpcg will be chosen so that the number of
        # iterations will be equal or very close to pytorch lobpcg
        # (that is around 170-180)

        # Standard eigenvalue problem
        E1, V1 = torch.lobpcg(A1, X=X1, niter=niter, largest=True, tracker=tracker, tol=tol)
        E2, V2, lambdas2 = scipy_lobpcg(A2, X2, maxiter=niter, largest=True, retLambdaHistory=True, tol=1.1 * tol)
        iters1 = len(lambdas1)
        iters2 = len(lambdas2)
        self.assertLess(abs(iters1 - iters2), 0.05 * max(iters1, iters2))

        E2a, V2a = scipy_lobpcg(A2, X2, maxiter=niter, largest=False)

        eq_err = torch.norm((mm(A1, V1) - V1 * E1), 2) / E1.max()
        eq_err_scipy = (abs(A2.dot(V2) - V2 * E2)**2).sum() ** 0.5 / E2.max()
        self.assertLess(eq_err, 1e-6)        # std
        self.assertLess(eq_err_scipy, 1e-6)  # std

        self.assertEqual(E1, torch.from_numpy(E2.copy()))

        # Generalized eigenvalue problem
        lambdas1 = []

        def tracker(worker):
            lambdas1.append(worker.E[:])

        E1, V1 = torch.lobpcg(A1, B=B1, X=X1, niter=niter, largest=True, tracker=tracker, tol=tol)
        E2, V2, lambdas2 = scipy_lobpcg(A2, X2, B=B2, maxiter=niter, largest=True, retLambdaHistory=True, tol=39 * tol)
        E2a, V2a = scipy_lobpcg(A2, X2, B=B2, maxiter=niter, largest=False)
        iters1 = len(lambdas1)
        iters2 = len(lambdas2)
        self.assertLess(abs(iters1 - iters2), 0.05 * max(iters1, iters2))

        eq_err = torch.norm((mm(A1, V1) - mm(B1, V1) * E1), 2) / E1.max()
        eq_err_scipy = (abs(A2.dot(V2) - B2.dot(V2) * E2)**2).sum() ** 0.5 / E2.max()
        self.assertLess(eq_err, 1e-6)        # general
        self.assertLess(eq_err_scipy, 1e-6)  # general

        self.assertEqual(E1, torch.from_numpy(E2.copy()))

        # Timings
        elapsed_ortho = 0
        elapsed_ortho_general = 0
        elapsed_scipy = 0
        elapsed_general_scipy = 0
        for _ in range(repeat):
            start = time.time()
            torch.lobpcg(A1, X=X1, niter=niter, method='ortho', tol=tol)
            end = time.time()
            elapsed_ortho += end - start

            start = time.time()
            torch.lobpcg(A1, X=X1, B=B1, niter=niter, method='ortho', tol=tol)
            end = time.time()
            elapsed_ortho_general += end - start

            start = time.time()
            scipy_lobpcg(A2, X2, maxiter=niter, tol=1.1 * tol)
            end = time.time()
            elapsed_scipy += end - start

            start = time.time()
            scipy_lobpcg(A2, X2, B=B2, maxiter=niter, tol=39 * tol)
            end = time.time()
            elapsed_general_scipy += end - start

        elapsed_ortho_ms = 1000.0 * elapsed_ortho / repeat
        elapsed_ortho_general_ms = 1000.0 * elapsed_ortho_general / repeat
        elapsed_scipy_ms = 1000.0 * elapsed_scipy / repeat
        elapsed_general_scipy_ms = 1000.0 * elapsed_general_scipy / repeat

        print(f'''
CPU timings: torch.lobpcg vs scipy.sparse.linalg.lobpcg
-------------------------------------------------------
              | standard    | generalized | method
torch.lobpcg  | {elapsed_ortho_ms:10.2f}  | {elapsed_ortho_general_ms:10.2f}  | ortho
scipy_lobpcg  | {elapsed_scipy_ms:10.2f}  | {elapsed_general_scipy_ms:10.2f}  | N/A
-(input size: {m:4}, eigenpairs:{k:2}, units: ms per call)-
        ''')

        # Handling of very small tolerance
        tol = 1e-100

        lambdas1 = []

        def tracker(worker):
            lambdas1.append(worker.E[:])

        E1, V1 = torch.lobpcg(A1, X=X1, niter=niter, largest=True, tracker=tracker, tol=tol)
        iters1 = len(lambdas1)
        eq_err = torch.norm((mm(A1, V1) - V1 * E1), 2) / E1.max()

        try:
            E2, V2, lambdas2 = scipy_lobpcg(A2, X2, maxiter=niter, largest=True, retLambdaHistory=True, tol=tol)
            iters2 = len(lambdas2)
            eq_err_scipy = (abs(A2.dot(V2) - V2 * E2)**2).sum() ** 0.5 / E2.max()
        except Exception as msg:
            print('Calling scipy_lobpcg failed [standard]:', msg)
            iters2 = -1
            eq_err_scipy = -1

        lambdas1 = []

        def tracker(worker):
            lambdas1.append(worker.E[:])

        E1, V1 = torch.lobpcg(A1, X=X1, B=B1, niter=niter, largest=True, tracker=tracker, tol=tol)
        iters1_general = len(lambdas1)
        eq_err_general = torch.norm((mm(A1, V1) - mm(B1, V1) * E1), 2) / E1.max()

        try:
            E2, V2, lambdas2 = scipy_lobpcg(A2, X2, B=B2, maxiter=niter, largest=True, retLambdaHistory=True, tol=tol)
            iters2_general = len(lambdas2)
            eq_err_general_scipy = (abs(A2.dot(V2) - B2.dot(V2) * E2)**2).sum() ** 0.5 / E2.max()
        except Exception as msg:
            print('Calling scipy_lobpcg failed [generalized]:', msg)
            iters2_general = -1
            eq_err_general_scipy = -1

        print(f'''\
Handling of small tol={tol:6.0e}: torch.lobpcg vs scipy.sparse.linalg.lobpcg
----------------------------------------------------------------------------
              | standard    | generalized |  niter | method
torch.lobpcg  | {eq_err:10.2e}  | {eq_err_general:10.2e}  | {iters1:6} | ortho
scipy_lobpcg  | {eq_err_scipy:10.2e}  | {eq_err_general_scipy:10.2e}  | {iters2:6} | N/A
---(input size: {m:4}, eigenpairs:{k:2}, units: relative error, maxiter={niter:4})---
''')

    @parametrize("m", [0, 8, 17])
    @parametrize("k", [0, 16, 32])
    @parametrize("n", [16, 32])
    @parametrize("use_transpose_a", [True, False])
    @parametrize("use_transpose_b", [True, False])
    @parametrize("non_contig_type", [0, 1, 2])
    @parametrize("x_dtype", [torch.int8, torch.uint8])
    def test__int_mm_cpu(self, device, m, k, n, use_transpose_a, use_transpose_b, non_contig_type, x_dtype):
        # non_contig_type:
        # 0: the whole data buffer is contiguous (can be transposed)
        # 1: stride of one dimension is 1, but the whole buffer is not contiguous
        # 2: Neither stride is 1

        def genf_int_float(x, y, use_transpose, non_contig_type, dtype):
            if use_transpose:
                x, y = y, x
            if non_contig_type != 0:
                y = y * 2
            dt_info = torch.iinfo(dtype)
            x_int8 = torch.randint(dt_info.min, dt_info.max, (x, y), dtype=dtype, device=device)
            x_float = x_int8.to(torch.float32)
            if non_contig_type == 1:
                x_int8 = x_int8[:, : y // 2]
                x_float = x_float[:, : y // 2]
            elif non_contig_type == 2:
                x_int8 = x_int8[:, ::2]
                x_float = x_float[:, ::2]
            if use_transpose:
                return x_int8.t(), x_float.t()
            return x_int8, x_float

        if non_contig_type != 0 and (m == 0 or k == 0):
            return
        a_int8, a_float = genf_int_float(m, k, use_transpose_a, non_contig_type, x_dtype)
        b_int8, b_float = genf_int_float(k, n, use_transpose_b, non_contig_type, torch.int8)
        c_int32 = torch._int_mm(a_int8, b_int8)
        self.assertTrue(c_int32.dtype is torch.int32)
        self.assertEqual(c_int32.device, torch.device(device))
        self.assertEqual(c_int32.float(), torch.mm(a_float, b_float))
        c_int32_result = c_int32.new_empty(c_int32.size())
        # Checking out variant
        torch._int_mm(a_int8, b_int8, out=c_int32_result)
        self.assertEqual(c_int32_result.float(), torch.mm(a_float, b_float))

    _int_mm_tiled_shapes = ((33, 1024, 256), (64, 257, 65))

    @parametrize(
        "shape",
        [(m, 33, 7) for m in range(1, 10)]
        + [(37, 257, 65), (9, 32, 7), *_int_mm_tiled_shapes],
    )
    @parametrize("broadcast_a", [False, True])
    def test__int_mm_cpu_signed_unit_k_stride(self, device, shape, broadcast_a):
        if shape in self._int_mm_tiled_shapes:
            # Keep the tiling threshold independent of the CI host's thread count.
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)

        m, k, n = shape
        values = torch.tensor([-128, 127, -1, 0, 1], dtype=torch.int8, device=device)
        rows = 1 if broadcast_a else m
        a_storage = torch.full((rows, k + 2), 127, dtype=torch.int8, device=device)
        w_storage = torch.full((n, k + 2), 127, dtype=torch.int8, device=device)
        a = a_storage[:, 1 : k + 1]
        w = w_storage[:, 1 : k + 1]
        a.copy_(values[torch.arange(rows * k, device=device).reshape(rows, k) % 5])
        w.copy_(values[torch.arange(n * k, device=device).reshape(n, k) % 5])
        # Two maximal positive products exceed the range of a signed int16.
        a[:, :2] = -128
        w[:, :2] = -128
        a = a.expand(m, k)
        b = w.t()
        expected = (a.to(torch.int64)[:, :, None] * b.to(torch.int64)).sum(dim=1)
        expected = expected.to(torch.int32)

        # Exercise the fallback even on hosts that would select oneDNN.
        with torch.backends.mkldnn.flags(enabled=False):
            self.assertEqual(torch._int_mm(a, b), expected)
            sentinel = -123456789
            out_storage = torch.full(
                (m * n + 2,), sentinel, dtype=torch.int32, device=device
            )
            out = out_storage[1:-1].view(m, n)
            self.assertIs(torch._int_mm(a, b, out=out), out)
            self.assertEqual(out, expected)
            self.assertEqual(out_storage[0].item(), sentinel)
            self.assertEqual(out_storage[-1].item(), sentinel)

    @parametrize("m", [1, 5])
    def test__int_mm_cpu_large_k_signed_unit_stride(self, device, m):
        if torch.backends.cpu.get_cpu_capability() not in ("AVX2", "AVX512"):
            self.skipTest("requires the AVX2 int_mm fallback")
        k = 131073
        a = torch.full((m, k), -128, dtype=torch.int8, device=device)
        w = torch.full((2, k), -128, dtype=torch.int8, device=device)
        # The scalar tail crosses the signed boundary in opposite directions.
        # The first output wraps and the second returns to the S32 range.
        w[1, -1] = 127
        w[0, -2] = -127
        reference = (a.to(torch.int64)[:, None, :] * w.to(torch.int64)).sum(-1)
        with torch.backends.mkldnn.flags(enabled=False):
            self.assertEqual(torch._int_mm(a, w.t()), reference.to(torch.int32))

    @parametrize("k", [16, 32])
    @parametrize("n", [16, 32])
    @parametrize("x_dtype", [torch.int8, torch.uint8])
    def test__int_mm_cpu_size1_dim_stride(self, device, k, n, x_dtype):
        # https://github.com/pytorch/pytorch/issues/195066
        def genf(rows, cols, dtype):
            info = torch.iinfo(dtype)
            return torch.randint(
                info.min, info.max, (rows, cols), dtype=dtype, device=device
            )

        def check(a, b):
            ref = torch.mm(a.float(), b.float())
            self.assertEqual(torch._int_mm(a, b).float(), ref)
            out = a.new_full((a.size(0), b.size(1)), 42, dtype=torch.int32)
            torch._int_mm(a, b, out=out)
            self.assertEqual(out.float(), ref)

        a, b = genf(1, k, x_dtype), genf(k, n, torch.int8)
        for a_stride in ((0, 1), (1, 1)):
            check(a.as_strided((1, k), a_stride), b)
        # with a size-1 contraction dim it is the other stride that is arbitrary
        check(genf(n, 1, x_dtype).as_strided((n, 1), (1, 0)), genf(1, n, torch.int8))

    @onlyCPU
    @unittest.skipIf(
        not (torch.backends.mkldnn.is_available() and torch.cpu._is_vnni_supported()),
        "_int_mm only dispatches to oneDNN gemm on x86 with AVX512-VNNI",
    )
    @parametrize("x_dtype", [torch.int8, torch.uint8])
    def test__int_mm_cpu_operand_layouts(self, device, x_dtype):
        # Operands oneDNN's gemm cannot read in place must be copied for it. The matmul
        # primitive computes with a reference kernel, so check oneDNN's verbose log
        m, k, n = 8, 32, 16
        mkldnn = torch.backends.mkldnn

        def genf(rows, cols, dtype=torch.int8):
            info = torch.iinfo(dtype)
            return torch.randint(
                info.min, info.max, (rows, cols), dtype=dtype, device=device
            )

        def int_mm_logged(a, b):
            # oneDNN flushes each verbose line to fd 1, so capture it at the fd level
            with tempfile.TemporaryFile() as log, warnings.catch_warnings(record=True) as warns:
                warnings.simplefilter("always")
                stdout = os.dup(1)
                os.dup2(log.fileno(), 1)
                try:
                    with mkldnn.verbose(mkldnn.VERBOSE_ON):
                        out = torch._int_mm(a, b)
                finally:
                    os.dup2(stdout, 1)
                    os.close(stdout)
                log.seek(0)
                execs = [line for line in log.read().decode().splitlines() if ",exec," in line]
            return out, execs, [str(w.message) for w in warns]

        cases = [
            # size-1 dims whose arbitrary stride is not 1
            (genf(1, 2 * k, x_dtype).as_strided((1, k), (0, 2)), genf(k, n)),
            (genf(m, 3, x_dtype).as_strided((m, 1), (3, 0)), genf(1, n)),
            (genf(m, k, x_dtype), genf(k, 3).as_strided((k, 1), (3, 0))),
            (genf(m, 1, x_dtype), genf(1, 3 * n).as_strided((1, n), (0, 3))),
            # no unit stride, broadcast, and overlapping operands
            (genf(m, 2 * k, x_dtype)[:, ::2], genf(k, 2 * n)[:, ::2]),
            (genf(k, 2 * m, x_dtype)[:, ::2].t(), genf(n, 2 * k)[:, ::2].t()),
            (genf(1, k, x_dtype).expand(m, k), genf(1, n).expand(k, n)),
            (genf(1, m + k, x_dtype).as_strided((m, k), (1, 1)), genf(k, n)),
        ]
        for a, b in cases:
            layout = f"{a.stride()} @ {b.stride()}"
            out, execs, warns = int_mm_logged(a, b)
            self.assertEqual(out.float(), torch.mm(a.float(), b.float()), msg=layout)
            # a gemm call oneDNN rejects is still logged, then falls back with a warning
            self.assertFalse(warns, msg=f"{layout} fell back from oneDNN: {warns}")
            self.assertTrue(len(execs) == 1 and ",cpu,gemm_api," in execs[0], msg=f"{layout} did not run oneDNN gemm: {execs}")

    @dtypes(torch.bfloat16, torch.float32, torch.float16)
    def test_grouped_mm_cpu_unaligned(self, device, dtype):
        m, n, k, n_groups = 16, 32, 64, 4

        base_a = torch.randn(m * k * n_groups + 1, device=device, dtype=dtype)
        a = base_a[1:].view(m, k * n_groups)

        base_b = torch.randn(n * k * n_groups + 1, device=device, dtype=dtype)
        b = base_b[1:].view(n, k * n_groups)

        self.assertNotEqual(a.data_ptr() % 16, 0)
        self.assertNotEqual(b.data_ptr() % 16, 0)

        offs = torch.arange(k, n_groups * k + 1, k, device=device, dtype=torch.int32)

        out = F.grouped_mm(a, b.t(), offs=offs, out_dtype=dtype)

        start = 0
        for i in range(n_groups):
            a_slice = a[:, start:offs[i]]
            b_slice = b[:, start:offs[i]]
            out_ref = torch.mm(a_slice, b_slice.t())
            self.assertEqual(out[i], out_ref)
            start = offs[i]

    @slowTest
    @largeTensorTest('12GB', device='cpu')
    def test__int8_mm_large_shape(self, device):
        torch.manual_seed(1)
        m = 65536
        k = 64
        n = 50400
        a = torch.rand((m, k), dtype=torch.bfloat16, device=device)
        b = torch.rand((n, k), dtype=torch.bfloat16, device=device)

        def convert_weight_to_int8pack(b):
            b_int8pack, b_scales, _ = _dynamically_quantize_per_channel(
                b, -128, 127, torch.int8
            )
            return b_int8pack, b_scales

        def weight_int8pack_mm(a, b_int8pack, b_scales):
            return torch._weight_int8pack_mm(
                a, b_int8pack, b_scales
            )

        b_int8pack, b_scales = convert_weight_to_int8pack(b)
        # should pass without segfault
        weight_int8pack_mm(a, b_int8pack, b_scales)

    @parametrize("m", [32, 35, 36, 40, 64])
    @parametrize("k", [32, 35, 36, 40, 64])
    # NOTE: This is intended to cover fp16_gemv_trans in
    # BlasKernel.cpp. Currently, bounds being divisible by 32, 8-but-not-32, and
    # 4-but-not-8 all matter.
    def test_fp16_mv_transposed_first_argument_arm_cpu(self, device, m, k):
        torch.manual_seed(1)
        a = torch.rand((m, k), dtype=torch.half, device=device)
        b = torch.rand((1, k), dtype=torch.half, device=device)

        prev = torch._C._get_cpu_allow_fp16_reduced_precision_reduction()
        try:
            torch._C._set_cpu_allow_fp16_reduced_precision_reduction(False)
            ref = torch.mm(a, b.t())
            try:
                torch._C._set_cpu_allow_fp16_reduced_precision_reduction(True)
            except RuntimeError as e:
                raise unittest.SkipTest from e
            res = torch.mm(a, b.t())
            torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
        finally:
            torch._C._set_cpu_allow_fp16_reduced_precision_reduction(prev)

    @skipCPUIfNoLapack
    @dtypes(torch.double)
    def test_linalg_lstsq_gelsy_jpvt_is_reset(self, device, dtype):
        a = torch.zeros(2, 3, 3, device=device, dtype=dtype)
        a[0] = torch.eye(3, device=device, dtype=dtype)
        a[1, 0, 1] = 1
        a[1, 1, 2] = 1

        b = torch.ones(2, 3, 1, device=device, dtype=dtype)

        result = torch.linalg.lstsq(a, b, driver='gelsy')
        expected_rank = torch.tensor([3, 2], device=device)
        self.assertEqual(result.rank, expected_rank)

    def test_svd_driver_cpu(self, device):
        msg = "keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend"

        for driver in ("gesvd", "gesvdj", "gesvda"):
            for shape in ((2, 2), (0, 0), (2, 0), (0, 2), (0, 2, 2)):
                self._assert_svd_driver_error(
                    torch.empty(shape, device=device), driver, msg)

    @skipCPUIfNoLapack
    @dtypes(*floating_and_complex_types())
    def test_ldl_solve_cpu_errors(self, device, dtype):
        # Regression test for https://github.com/pytorch/pytorch/issues/163450:
        # malformed pivots used to be passed straight to Lapack SYTRS which
        # would write past the end of the matrix and corrupt the heap; they
        # should now surface as a clean RuntimeError.
        from torch.testing._internal.common_utils import random_hermitian_pd_matrix

        hermitian = dtype.is_complex
        n = 5
        A = random_hermitian_pd_matrix(n, dtype=dtype, device=device)
        B = make_tensor((n, 1), dtype=dtype, device=device)
        LD, pivots, _ = torch.linalg.ldl_factor_ex(A, hermitian=hermitian)

        # Sanity: the factorization output round-trips.
        torch.linalg.ldl_solve(LD, pivots, B, hermitian=hermitian)

        # Lapack uses 1-based pivot indices, so zero is invalid.
        bad = pivots.clone()
        bad[0] = 0
        with self.assertRaisesRegex(RuntimeError, r"\|pivot\| >= 1"):
            torch.linalg.ldl_solve(LD, bad, B, hermitian=hermitian)

        # Out-of-range positive pivot.
        bad = pivots.clone()
        bad[0] = n + 1
        with self.assertRaisesRegex(RuntimeError, r"\|pivot\| <= LD\.size\(-2\)"):
            torch.linalg.ldl_solve(LD, bad, B, hermitian=hermitian)

        # Negative pivots encode 2x2 block pivots and are legal, but |pivot|
        # must still be <= N.
        bad = pivots.clone()
        bad[0] = -(n + 1)
        with self.assertRaisesRegex(RuntimeError, r"\|pivot\| <= LD\.size\(-2\)"):
            torch.linalg.ldl_solve(LD, bad, B, hermitian=hermitian)


_GROUPED_MM_CASES = [
    subtest(((16, 256), (32, 256), [64, 128, 192, 256], True), name="2d_2d_regular"),
    subtest(((24, 48), (69, 48), [17, 30, 38, 48], True), name="2d_2d_ragged"),
    subtest(((24, 40), (69, 32), [8, 20, 28], False), name="2d_2d_unequal_backing_k"),
    subtest(((16, 256), (32, 256), [0, 128, 128, 256], False), name="2d_2d_zero_size"),
    subtest(((64, 64), (4, 32, 64), [16, 32, 48, 64], True), name="2d_3d_regular"),
    subtest(((64, 64), (4, 32, 64), [32, 32, 48, 64], False), name="2d_3d_zero_size"),
    subtest(((48, 19), (4, 67, 19), [17, 30, 38, 48], True), name="2d_3d_ragged"),
    subtest(((1, 19), (4, 67, 19), [0, 0, 1, 1], True), name="2d_3d_gemv"),
    subtest(
        ((8, 535), (16, 67, 535), [0, 1, 1, 2, 3, 3, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8], True),
        name="2d_3d_sparse_decode", decorators=[toleranceOverride({torch.float32: tol(atol=1e-4, rtol=1e-5)})]),
    subtest(((8, 32), (8, 17, 32), [0, 8, 8, 8, 8, 8, 8, 8], True), name="2d_3d_skewed_decode"),
    subtest(((8, 19), (8, 67, 19), [0, 2, 2, 3, 3, 3, 3, 3], True), name="2d_3d_decode_unused_rows"),
    subtest(((32, 64), (32, 32, 64), [0] * 24 + [0, 0, 8, 12, 12, 16, 24, 32], True), name="2d_3d_batched_decode"),
    subtest(((4, 16, 64), (4, 32, 64), None, True), name="3d_3d"),
    subtest(((4, 16, 64), (128, 64), [32, 64, 96, 128], True), name="3d_2d_regular"),
    subtest(((4, 16, 64), (128, 64), [64, 64, 96, 128], False), name="3d_2d_zero_size"),
]

# ROCm ck_tile picks the tile config with the lowest load cost, so only shapes with more output tiles than CUs select
# the large ones. Together with _GROUPED_MM_CASES these select every gfx950 and gfx942 candidate config: 2d_3d cases
# run forward (b row-major) and dX (b column-major) configs, 2d_2d cases dW configs. Contractions stay small. The
# eight-wave configs see 1 to 7 K tiles, covering each FourWaveTailCompV3 path: no hot loop with an Odd tail
# (1 tile), no hot loop with an Even tail (2 tiles) and the hot loop (3 or more).
_GROUPED_MM_CK_TILE_CASES = [
    subtest(((256, 64), (2, 1024, 64), [128, 256], False), name="ck_tile_2d_3d_n1024"),
    subtest(((2048, 64), (2, 5120, 64), [1024, 2048], False), name="ck_tile_2d_3d_n5120"),
    subtest(((768, 64), (2, 8192, 64), [384, 768], False), name="ck_tile_2d_3d_n8192"),
    subtest(((1536, 64), (2, 2816, 64), [768, 1536], False), name="ck_tile_2d_3d_n2816"),
    subtest(((1536, 64), (2, 2880, 64), [768, 1536], False), name="ck_tile_2d_3d_n2880"),
    subtest(((512, 64), (2, 6144, 64), [256, 512], False), name="ck_tile_2d_3d_n6144"),
    subtest(((1536, 64), (2, 4864, 64), [768, 1536], False), name="ck_tile_2d_3d_n4864"),
    subtest(((256, 96), (2, 1024, 96), [128, 256], False), name="ck_tile_2d_3d_k96"),
    subtest(((2048, 32), (2, 8192, 32), [1024, 2048], False), name="ck_tile_2d_3d_k32"),
    subtest(((2048, 128), (2, 8192, 128), [1024, 2048], False), name="ck_tile_2d_3d_k128"),
    subtest(((256, 64), (2, 20, 64), [128, 256], True), name="ck_tile_2d_3d_n20"),
    subtest(((1024, 64), (2, 2048, 64), [512, 1024], False), name="ck_tile_2d_3d_n2048"),
    subtest(((512, 256), (512, 256), [96, 256], False), name="ck_tile_2d_2d_n512"),
    subtest(((2048, 256), (4096, 256), [96, 256], False), name="ck_tile_2d_2d_n4096"),
    subtest(((2048, 256), (4096, 256), [32, 256], False), name="ck_tile_2d_2d_n4096_k32"),
    subtest(((2048, 320), (4096, 320), [128, 320], False), name="ck_tile_2d_2d_n4096_k128_k192"),
    subtest(((2048, 256), (2880, 256), [96, 256], False), name="ck_tile_2d_2d_n2880"),
]

# Every ck_tile config of each arch as "A/B layout, tile, waves, warp tile, padded dims, 1-element C stores", which
# test_grouped_gemm_ck_tile_config_coverage requires the cases above to launch. RC is forward, RR dX and CR dW; each
# layout also has the unaligned config (C1). Keyed by (arch, CU count, dtype): each dtype has its own configs, and
# load_cost divides tiles by the CU count, so which configs the cases reach depends on it. Update this table when the
# configs in ck_tile_group_gemm.hip change.
_GROUPED_MM_CK_TILE_CONFIGS = {
    ("gfx950", 128, torch.bfloat16): {
        "RC 256x192x64 4w 32x32x16 -N-", "RC 256x128x64 4w 32x32x16 -N-", "RC 128x192x64 4w 32x32x16 -N-",
        "RC 128x128x64 4w 32x32x16 -N-", "RC 256x128x64 4w 16x16x32 MNK C1",
        "RR 256x256x32 8w 32x32x16 ---", "RR 256x128x64 4w 16x16x32 ---", "RR 256x128x64 4w 32x32x16 -N-",
        "RR 128x128x64 4w 32x32x16 -N-", "RR 256x128x64 4w 16x16x32 MNK C1",
        "CR 256x256x32 8w 32x32x16 --K", "CR 256x256x32 8w 32x32x16 MNK", "CR 256x128x32 4w 32x32x16 MNK",
        "CR 256x128x64 4w 16x16x32 MNK C1",
    },
    ("gfx950", 256, torch.bfloat16): {
        "RC 256x192x64 4w 32x32x16 -N-", "RC 256x128x64 4w 32x32x16 -N-", "RC 128x192x64 4w 32x32x16 -N-",
        "RC 128x128x64 4w 32x32x16 -N-", "RC 256x128x64 4w 16x16x32 MNK C1",
        "RR 256x256x32 8w 32x32x16 ---", "RR 256x128x64 4w 16x16x32 ---", "RR 256x128x64 4w 32x32x16 -N-",
        "RR 128x128x64 4w 32x32x16 -N-", "RR 256x128x64 4w 16x16x32 MNK C1",
        "CR 256x256x32 8w 32x32x16 --K", "CR 256x256x32 8w 32x32x16 MNK", "CR 256x128x32 4w 32x32x16 MNK",
        "CR 256x128x64 4w 16x16x32 MNK C1",
    },
    ("gfx942", 304, torch.bfloat16): {
        "RC 128x192x64 4w 32x32x16 -N-", "RC 128x128x64 4w 32x32x16 -N-", "RC 256x128x64 4w 32x32x16 -N-",
        "RC 256x192x64 4w 16x16x32 -N-", "RC 256x128x64 4w 16x16x32 MNK C1",
        "RR 256x64x64 4w 16x16x32 ---", "RR 256x256x32 8w 32x32x16 ---", "RR 128x128x64 4w 16x16x32 ---",
        "RR 256x128x32 4w 16x16x32 ---", "RR 128x64x64 4w 16x16x32 ---", "RR 256x128x32 4w 16x16x32 -N-",
        "RR 256x128x64 4w 16x16x32 MNK C1",
        "CR 128x128x64 4w 32x32x16 --K", "CR 256x128x64 4w 16x16x32 MNK", "CR 256x128x64 4w 16x16x32 MNK C1",
    },
    ("gfx950", 128, torch.float32): {
        "RC 256x256x16 8w 32x32x8 -N-", "RC 128x256x32 8w 16x16x16 -N-", "RC 128x128x32 8w 16x16x16 -N-",
        "RC 64x128x32 4w 16x16x16 -N-", "RC 128x128x16 4w 32x32x4 MNK C1",
        "RR 256x128x16 8w 16x16x16 -N-", "RR 128x128x16 8w 16x16x16 -N-", "RR 128x64x16 4w 32x32x4 -N-",
        "RR 128x128x16 4w 32x32x4 MNK C1",
        "CR 128x128x16 8w 16x16x16 MNK", "CR 128x128x16 4w 32x32x4 MNK C1",
    },
    ("gfx950", 256, torch.float32): {
        "RC 256x256x16 8w 32x32x8 -N-", "RC 128x256x32 8w 16x16x16 -N-", "RC 128x128x32 8w 16x16x16 -N-",
        "RC 64x128x32 4w 16x16x16 -N-", "RC 128x128x16 4w 32x32x4 MNK C1",
        "RR 256x128x16 8w 16x16x16 -N-", "RR 128x128x16 8w 16x16x16 -N-", "RR 128x64x16 4w 32x32x4 -N-",
        "RR 128x128x16 4w 32x32x4 MNK C1",
        "CR 128x128x16 8w 16x16x16 MNK", "CR 128x128x16 4w 32x32x4 MNK C1",
    },
    ("gfx942", 304, torch.float32): {
        "RC 128x64x64 4w 16x16x16 ---", "RC 128x128x32 8w 16x16x16 -N-", "RC 256x128x32 4w 16x16x16 -N-",
        "RC 128x128x16 4w 32x32x4 MNK C1",
        "RR 128x128x16 8w 16x16x16 ---", "RR 128x64x32 8w 16x16x16 ---", "RR 256x128x16 8w 16x16x16 ---",
        "RR 256x64x32 8w 16x16x16 ---", "RR 128x64x32 8w 16x16x16 -N-", "RR 128x128x16 4w 32x32x4 MNK C1",
        "CR 128x128x16 8w 16x16x16 --K", "CR 128x128x16 8w 16x16x16 MNK", "CR 128x128x16 4w 32x32x4 MNK C1",
    },
}


class TestGroupedMMDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @preserves_device_selection
    def setUp(self):
        super().setUp()
        # allow_tf32 writes both the legacy Float32MatmulPrecision enum and the
        # backend-specific fp32_precision, so snapshot and restore all of it.
        self._prev_fp32_state = _snapshot_fp32_precision()
        torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self):
        _restore_fp32_precision(self._prev_fp32_state)
        super().tearDown()

    def _make_grouped_mm_matrix(self, shape, row_major, device, dtype, strided=False):
        rows, cols = shape[-2:] if row_major else shape[-2:][::-1]
        alignment = 16 // dtype.itemsize
        stride = max(alignment, math.ceil(cols / alignment) * alignment) * (1 + strided)
        batch = (shape[0] * (1 + strided),) if len(shape) == 3 else ()
        matrix = torch.randn(*batch, rows, stride, device=device, dtype=dtype)[..., :cols]
        if batch:
            matrix = matrix[::(1 + strided)]
        return matrix if row_major else matrix.transpose(-2, -1)

    def grouped_mm_helper(self, a, b, offs=None, backward=True):
        a.requires_grad_(backward)
        b.requires_grad_(backward)
        out = F.grouped_mm(a, b.transpose(-2, -1), offs=offs, out_dtype=a.dtype)
        if backward:
            # Odd output widths need padded gradients to satisfy grouped_mm alignment.
            grad = self._make_grouped_mm_matrix(out.shape, True, out.device, out.dtype)
            out.backward(grad)
        ends = offs.cpu().tolist() if offs is not None else [0] * a.size(0)
        # MI200 fp16 backward GEMMs round inputs to bf16 (fp16_alt_impl), but only in some rocBLAS kernels, so the
        # grouped and per-group gradients can pick different kernels and differ by bf16 rounding.
        fp16_alt_impl = TEST_WITH_ROCM and a.is_cuda and isRocmArchAnyOf(MI200_ARCH) and a.dtype == torch.float16
        grad_tol = {"atol": 0.15, "rtol": 1e-2} if fp16_alt_impl else {}
        start = 0
        for group, end in enumerate(ends):
            span = slice(start, end)
            if a.dim() == b.dim():
                a_idx = b_idx = (slice(None), span) if a.dim() == 2 else group
                out_idx = group
            elif a.dim() == 2:
                a_idx, b_idx, out_idx = span, group, span
            else:
                a_idx, b_idx, out_idx = group, span, (slice(None), span)
            a_ref = a[a_idx].detach().clone().requires_grad_(backward)
            b_ref = b[b_idx].detach().clone().requires_grad_(backward)
            out_ref = torch.mm(a_ref, b_ref.t())
            self.assertEqual(out[out_idx], out_ref)
            if backward:
                out_ref.backward(grad[out_idx])
                self.assertEqual(a.grad[a_idx], a_ref.grad, **grad_tol)
                self.assertEqual(b.grad[b_idx], b_ref.grad, **grad_tol)
            start = end

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    @parametrize("strided", [False, True])
    @parametrize("a_row_major", [False, True])
    @parametrize("b_row_major", [False, True])
    @parametrize("a_shape,b_shape,offsets,backward", _GROUPED_MM_CASES)
    @dtypes(torch.bfloat16, torch.float32, torch.float16)
    # same as test_grouped_gemm_rocm_backend: ck_tile, on by default on ROCm, sums K in one fp32 accumulator
    @toleranceOverride({torch.float32: tol(atol=1e-4, rtol=1e-5)} if TEST_WITH_ROCM else {})
    @decorateIf(
        unittest.skip('Unaligned cases require the CUDA float32 fallback'),
        lambda p: torch.device(p["device"]).type == "cuda" and not torch.version.hip and p["dtype"] != torch.float32 and any(size % (16 // p["dtype"].itemsize) for size in p["a_shape"][-2:] + p["b_shape"][-2:] + tuple(p["offsets"] or ())),
    )
    def test_grouped_gemm(self, device, strided, a_row_major, b_row_major, a_shape, b_shape, offsets, backward, dtype):
        self._check_grouped_gemm(device, strided, a_row_major, b_row_major, a_shape, b_shape, offsets, backward, dtype)

    def _check_grouped_gemm(self, device, strided, a_row_major, b_row_major, a_shape, b_shape, offsets, backward, dtype):
        sizes = a_shape[-2:] + b_shape[-2:] + tuple(offsets or ())
        unaligned = any(size % (16 // dtype.itemsize) for size in sizes)
        if self.device_type == "cuda" and not torch.version.hip and dtype != torch.float32 and unaligned:
            self.skipTest("Unaligned cases require the CUDA float32 fallback")
        a = self._make_grouped_mm_matrix(a_shape, a_row_major, device, dtype, strided)
        b = self._make_grouped_mm_matrix(b_shape, b_row_major, device, dtype, strided)
        offs = None if offsets is None else torch.tensor(offsets, device=device, dtype=torch.int32)
        self.grouped_mm_helper(a, b, offs, backward=backward)

    # ROCM_ALLOW_GROUP_GEMM_CK_TILE=1 forces ck_tile; unset, a heuristic picks ck_tile or hipBLASLt per call.
    @onlyCUDA
    @skipCUDAIfNotRocm
    @parametrize("backend", ["ck_tile"])
    @parametrize("strided", [False, True])
    @parametrize("a_row_major", [False, True])
    @parametrize("b_row_major", [False, True])
    @parametrize("a_shape,b_shape,offsets,backward", _GROUPED_MM_CASES + _GROUPED_MM_CK_TILE_CASES)
    @dtypes(torch.bfloat16, torch.float16, torch.float32)
    # ck_tile sums K in one fp32 accumulator; on long K that has up to 2x the rounding error of hipBLASLt kernels that split K
    @toleranceOverride({torch.float32: tol(atol=1e-4, rtol=1e-5)})
    @decorateIf(
        unittest.skip('ck_tile grouped gemm is only dispatched on gfx942 and gfx950'),
        lambda p: p['backend'] == 'ck_tile' and (not isRocmArchAnyOf(MI300_ARCH + MI350_ARCH)),
    )
    def test_grouped_gemm_rocm_backend(self, device, backend, strided, a_row_major, b_row_major, a_shape, b_shape, offsets,
                                       backward, dtype):
        if backend == "ck_tile" and not isRocmArchAnyOf(MI300_ARCH + MI350_ARCH):
            self.skipTest("ck_tile grouped gemm is only dispatched on gfx942 and gfx950")
        env_var = {"ck": "ROCM_ALLOW_GROUP_GEMM_CK", "ck_tile": "ROCM_ALLOW_GROUP_GEMM_CK_TILE"}[backend]
        # Uninitialized memory filled with NaN: ck_tile allocates the 2D x 2D output with at::empty, so a group its
        # kernels leave unwritten (e.g. K == 0, which zero_empty_k_groups must zero) fails instead of passing on stale zeros.
        with mock.patch.dict(os.environ, {env_var: "1"}), DeterministicGuard(True, warn_only=True, fill_uninitialized_memory=True):
            self._check_grouped_gemm(device, strided, a_row_major, b_row_major, a_shape, b_shape, offsets, backward, dtype)

    @onlyCUDA
    @skipCUDAIfNotRocm
    @dtypes(torch.bfloat16)
    def test_grouped_gemm_ck_tile_large_stride_fallback(self, device, dtype):
        if not isRocmArchAnyOf(MI300_ARCH + MI350_ARCH):
            self.skipTest("ck_tile grouped gemm is only dispatched on gfx942 and gfx950")
        # A stride ck_tile can't hold in int32 must fall back rather than error; the size-one dim avoids huge storage.
        a = torch.randn(16, device=device, dtype=dtype).as_strided((1, 1, 16), (16, 2**32, 1))
        b = self._make_grouped_mm_matrix((17, 16), True, device, dtype)
        offs = torch.tensor([17], device=device, dtype=torch.int32)
        with mock.patch.dict(os.environ, {"ROCM_ALLOW_GROUP_GEMM_CK_TILE": "1"}):
            self.grouped_mm_helper(a, b, offs, backward=False)

    # test_grouped_gemm_rocm_backend only checks results. Check that its cases launch every ck_tile config of this arch,
    # read from the kernel names, so a retune or another CU count can't drop a config from coverage unnoticed.
    @onlyCUDA
    @skipCUDAIfNotRocm
    @dtypes(torch.bfloat16, torch.float32)
    @toleranceOverride({torch.float32: tol(atol=1e-4, rtol=1e-5)})  # same as test_grouped_gemm_rocm_backend
    def test_grouped_gemm_ck_tile_config_coverage(self, device, dtype):
        from torch.profiler import profile, ProfilerActivity

        if not isRocmArchAnyOf(MI300_ARCH + MI350_ARCH):
            self.skipTest("ck_tile grouped gemm is only dispatched on gfx942 and gfx950")
        props = torch.cuda.get_device_properties(device)
        arch_cus = (props.gcnArchName.split(":")[0], props.multi_processor_count)
        key = (*arch_cus, dtype)
        if key not in _GROUPED_MM_CK_TILE_CONFIGS:
            if any(k[:2] == arch_cus for k in _GROUPED_MM_CK_TILE_CONFIGS):
                self.fail(f"no expected ck_tile configs for {dtype} on {arch_cus}; add them to _GROUPED_MM_CK_TILE_CONFIGS")
            self.skipTest(f"ck_tile config coverage is not tracked for (arch, CUs) {arch_cus}")
        names = set()
        with mock.patch.dict(os.environ, {"ROCM_ALLOW_GROUP_GEMM_CK_TILE": "1"}):
            for a_shape, b_shape, offsets, backward in (c.arg_values for c in _GROUPED_MM_CASES + _GROUPED_MM_CK_TILE_CASES):
                for strided, a_row_major, b_row_major in itertools.product([False, True], repeat=3):
                    a = self._make_grouped_mm_matrix(a_shape, a_row_major, device, dtype, strided)
                    b = self._make_grouped_mm_matrix(b_shape, b_row_major, device, dtype, strided)
                    offs = None if offsets is None else torch.tensor(offsets, device=device, dtype=torch.int32)
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        self.grouped_mm_helper(a, b, offs, backward=backward)
                    names |= {e.name for e in prof.events() if "GroupedGemmKernel" in e.name}
        shape_re = (r"TileGemmShape<ck_tile::sequence<(\d+), (\d+), (\d+)>, ck_tile::sequence<(\d+), (\d+), 1>, "
                    r"ck_tile::sequence<(\d+), (\d+), (\d+)>")
        traits_re = r"TileGemmUniversalTraits<(\w+), (\w+), (\w+), \w+, ck_tile::tensor_layout::gemm::(\w)\w*, ck_tile::tensor_layout::gemm::(\w)"
        configs = set()
        for name in names:
            m, n, k, waves_m, waves_n, wm, wn, wk = re.search(shape_re, name).groups()
            pad_m, pad_n, pad_k, a_layout, b_layout = re.search(traits_re, name).groups()
            pads = "".join(d if p == "true" else "-" for d, p in zip("MNK", (pad_m, pad_n, pad_k)))
            c1 = " C1" if "NoSplitKEpilogue" in name else ""
            configs.add(f"{a_layout}{b_layout} {m}x{n}x{k} {int(waves_m) * int(waves_n)}w {wm}x{wn}x{wk} {pads}{c1}")
        self.assertEqual(configs, _GROUPED_MM_CK_TILE_CONFIGS[key])

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    @parametrize("a_shape,b_shape,offsets,a_row_major,b_row_major", [
        subtest(((25, 8192), (1, 1024, 8192), [25], True, False), name="rows_bn128"),
        subtest(((2, 49, 8192), (1024, 8192), [257, 1024], False, True), name="cols_bn256"),
    ])
    @dtypes(torch.float32)
    @toleranceOverride({torch.float32: tol(atol=2e-4, rtol=2e-4)})
    def test_grouped_gemm_wide_tiles(self, device, a_shape, b_shape, offsets, a_row_major, b_row_major, dtype):
        # Exercises MPS MPP BN128/BN256 kernels and partial tiles that smaller tests never reach:
        # dispatch requires N >= 1024 and at least 32 MiB of weights.
        a = self._make_grouped_mm_matrix(a_shape, a_row_major, device, dtype).div_(math.sqrt(a_shape[-1]))
        b = self._make_grouped_mm_matrix(b_shape, b_row_major, device, dtype)
        offs = torch.tensor(offsets, device=device, dtype=torch.int32)
        self.grouped_mm_helper(a, b, offs)

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    @dtypes(torch.bfloat16)
    def test_grouped_mm_large_stride_fallback(self, device, dtype):
        # Forces MPS's oversized-stride guard and jagged-column transposed fallback.
        # Ordinary strides fit int32; this size-one dimension triggers rejection without needing huge storage.
        a = torch.randn(16, device=device, dtype=dtype).as_strided((1, 1, 16), (16, 2**32, 1))
        b = self._make_grouped_mm_matrix((17, 16), True, device, dtype)
        offs = torch.tensor([17], device=device, dtype=torch.int32)
        self.grouped_mm_helper(a, b, offs, backward=False)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    def test_grouped_mm_mismatched_dtypes(self, device):
        a = torch.ones(8, 16, device=device, dtype=torch.float16)
        b = torch.ones(4, 16, 16, device=device, dtype=torch.bfloat16)
        offs = torch.tensor([2, 4, 6, 8], device=device, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "same dtype"):
            F.grouped_mm(a, b, offs=offs)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    @parametrize("a_shape,b_shape,offsets", [
        subtest(((16, 256), (32, 256), [0, 128, 128, 256]), name="2d_2d_zero_size"),
        subtest(((64, 64), (4, 32, 64), [16, 32, 48, 64]), name="2d_3d"),
        subtest(((4, 16, 64), (128, 64), [32, 64, 96, 128]), name="3d_2d"),
        subtest(((4, 16, 64), (4, 32, 64), None), name="3d_3d"),
    ])
    @dtypes(torch.bfloat16, torch.float32, torch.float16)
    def test_grouped_mm_out(self, device, a_shape, b_shape, offsets, dtype):
        a = self._make_grouped_mm_matrix(a_shape, True, device, dtype)
        b = self._make_grouped_mm_matrix(b_shape, True, device, dtype).transpose(-2, -1)
        offs = None if offsets is None else torch.tensor(offsets, device=device, dtype=torch.int32)
        expected = torch._grouped_mm(a, b, offs=offs)
        out_op = torch.ops.aten._grouped_mm.out
        mode = FakeTensorMode()
        fake_args = [mode.from_tensor(t) for t in (a, b, offs) if t is not None]
        shifted = torch.full((expected.numel() + 1,), math.nan, device=device, dtype=dtype)[1:]
        outs = {
            "empty": torch.empty(0, device=device, dtype=dtype),
            "contiguous": torch.full_like(expected, math.nan, memory_format=torch.contiguous_format),
            "column_major": torch.full_like(expected.mT, math.nan, memory_format=torch.contiguous_format).mT,
            "misaligned": shifted.view_as(expected),
        }
        for layout, out in outs.items():
            with self.subTest(layout=layout):
                fake_out = mode.from_tensor(out)
                with mode:
                    self.assertIs(out_op(*fake_args, out=fake_out), fake_out)
                stride, data_ptr = out.stride(), out.data_ptr()
                self.assertIs(out_op(a, b, offs, out=out), out)
                self.assertEqual(out, expected)
                self.assertEqual((fake_out.shape, fake_out.stride()), (out.shape, out.stride()))
                if layout != "empty":
                    self.assertEqual((out.stride(), out.data_ptr()), (stride, data_ptr))
        binding_out = torch.full_like(expected, math.nan, memory_format=torch.contiguous_format)
        self.assertIs(torch._grouped_mm(a, b, offs=offs, out=binding_out), binding_out)
        self.assertEqual(binding_out, expected)
        wrong_out = torch.empty(0, device=device, dtype=torch.bfloat16 if dtype == torch.float16 else torch.float16)
        fake_wrong_out = mode.from_tensor(wrong_out)
        with self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            out_op(a, b, offs, out=wrong_out)
        with mode, self.assertRaisesRegex(RuntimeError, "Expected out tensor to have dtype"):
            out_op(*fake_args, out=fake_wrong_out)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    def test_grouped_mm_out_unaligned_width(self, device):
        a = self._make_grouped_mm_matrix((2, 8, 32), True, device, torch.float32)
        b = self._make_grouped_mm_matrix((2, 17, 32), True, device, torch.float32).transpose(-2, -1)
        expected = torch._grouped_mm(a, b)
        # ROCm builds and XPU do not pad the functional result.
        if not torch.version.hip and torch.device(device).type != "xpu":
            self.assertFalse(expected.is_contiguous())
        with FakeTensorMode() as mode:
            fake = torch._grouped_mm(mode.from_tensor(a), mode.from_tensor(b))
        self.assertEqual(fake.stride(), expected.stride())
        out_op = torch.ops.aten._grouped_mm.out

        def flat(a, b, out):
            out_op(a, b, out=out)
            return out.view(-1)

        def flat_column_major(a, b, out):
            out_op(a, b, out=out)
            return out.mT.view(-1)

        def contiguous():
            return torch.empty(2, 8, 17, device=device)

        def column_major():
            return torch.empty(2, 17, 8, device=device).mT

        # The views above only work if out keeps its own strides instead of the padded ones.
        for fn, make_out in ((flat, contiguous), (flat_column_major, column_major)):
            with self.subTest(fn=fn.__name__):
                eager_out = make_out()
                eager_ret = fn(a, b, eager_out)
                self.assertEqual(eager_out, expected)
                out = make_out()
                self.assertEqual(torch.func.functionalize(fn)(a, b, out), eager_ret)
                self.assertEqual(out, eager_out)
        for backend in ("aot_eager", "inductor"):
            with self.subTest(backend=backend):
                out = contiguous()
                ret = torch.compile(flat, backend=backend, fullgraph=True)(a, b, out)
                self.assertEqual(ret, expected.flatten())
                self.assertEqual(out, expected)

        def resized(a, b):
            return out_op(a, b, out=torch.empty(0, device=a.device))

        self.assertEqual(torch.func.functionalize(resized)(a, b).stride(), resized(a, b).stride())

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    @parametrize("rows,cols", [(0, 16), (8, 0)])
    def test_grouped_mm_empty_result_strides(self, device, rows, cols):
        a = self._make_grouped_mm_matrix((2, rows, 32), True, device, torch.float32)
        b = self._make_grouped_mm_matrix((2, cols, 32), True, device, torch.float32).transpose(-2, -1)
        expected = torch._grouped_mm(a, b)
        with FakeTensorMode() as mode:
            fake = torch._grouped_mm(mode.from_tensor(a), mode.from_tensor(b))
        self.assertEqual(fake.stride(), expected.stride())

    @onlyCUDA
    @skipIfRocm(msg="ROCm builds do not pad the functional result")
    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    @dtypes(torch.bfloat16, torch.float32, torch.float16)
    def test_grouped_mm_out_writes_in_place(self, device, dtype):
        # With default settings, fp16 runs the fused cuBLASLt kernel where it is built and supported, bf16 runs the
        # fused CUTLASS kernel on SM90 and SM100, and the rest runs the fallback.
        prefer_cublaslt = torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm
        torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = False
        self.addCleanup(setattr, torch.backends.cuda.matmul, "prefer_cublaslt_grouped_gemm", prefer_cublaslt)
        if dtype == torch.float16:
            fused = bool(PLATFORM_SUPPORTS_CUBLASLT_GROUPED_GEMM)
        else:
            fused = dtype == torch.bfloat16 and torch.cuda.get_device_capability(device)[0] in (9, 10)

        def run(rows, width, row_width):
            a = self._make_grouped_mm_matrix((rows, 32), True, device, dtype)
            b = self._make_grouped_mm_matrix((4, width, 32), True, device, dtype).transpose(-2, -1)
            offs = torch.tensor([rows * (i + 1) // 4 for i in range(4)], device=device, dtype=torch.int32)
            expected = torch._grouped_mm(a, b, offs=offs)
            # Sentinels fill the rest of each row and 8 elements after the last row.
            buf = torch.full((rows * row_width + 8,), 7.0, device=device, dtype=dtype)
            rows_view = buf[:rows * row_width].view(rows, row_width)
            out = rows_view[:, :width]
            with torch.profiler.profile(record_shapes=True) as prof:
                torch.ops.aten._grouped_mm.out(a, b, offs, out=out)
            self.assertEqual(out, expected)
            # The fused kernels write the row padding, so their direct write into this out would change the sentinel.
            self.assertEqual(rows_view[:, width:], torch.full_like(rows_view[:, width:], 7))
            self.assertEqual(buf[-8:], torch.full_like(buf[-8:], 7))
            return [e for e in prof.events() if e.name == "aten::copy_" and e.input_shapes[0] == [rows, width]]

        # A width that needs no padding is written directly by every kernel.
        self.assertEqual(run(64, 16, 16), [])
        # With padding, the fallback still writes directly, while the fused kernel needs a temporary.
        for rows, row_width in ((64, 17), (64, 24), (1, 24)):
            full_copies = run(rows, 17, row_width)
            if fused:
                self.assertNotEqual(full_copies, [])
            else:
                self.assertEqual(full_copies, [])

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    def test_grouped_mm_out_internal_overlap(self, device):
        a = self._make_grouped_mm_matrix((8, 32), True, device, torch.float32)
        b = self._make_grouped_mm_matrix((8, 32), True, device, torch.float32).transpose(-2, -1)
        offs = torch.tensor([16, 32], device=device, dtype=torch.int32)
        out = torch.empty(8, 8, device=device).expand(2, 8, 8)
        with self.assertRaisesRegex(RuntimeError, "more than one element of the written-to tensor"):
            torch.ops.aten._grouped_mm.out(a, b, offs, out=out)

    @onlyCPU
    def test_grouped_mm_out_variant_lookup(self, device):
        check_out_variant(torch.ops.aten._grouped_mm.default, torch.ops.aten._grouped_mm.out)

    @onlyAccelerator
    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "Grouped gemm supported only on SM80 or greater")
    @serialTest()
    @largeTensorTest("6GB")
    @largeMPSBufferTest((2**31 + 64) * torch.bfloat16.itemsize)
    @dtypes(torch.bfloat16)
    def test_grouped_mm_u64_indexing(self, device, dtype):
        # Exercises MPS's combined extent/stride guard and 64-bit indexing. Strides fit int32,
        # but accessed offsets exceed it; the size-one stride test never accesses distant storage.
        stride = 2**30
        storage = torch.empty(2 * stride + 64, device=device, dtype=dtype)
        for row in range(3):
            storage[row * stride:row * stride + 64].normal_()
        a = self._make_grouped_mm_matrix((1, 3), False, device, dtype)
        b = storage.as_strided((8, 3), (1, stride))
        offs = torch.tensor([1, 3], device=device, dtype=torch.int32)
        self.grouped_mm_helper(a, b, offs, backward=False)
        a = self._make_grouped_mm_matrix((2, 8), True, device, dtype)
        b = storage.as_strided((2, 8, 8), (2 * stride, 8, 1))
        offs = torch.tensor([1, 2], device=device, dtype=torch.int32)
        self.grouped_mm_helper(a, b, offs, backward=False)

    def test__int8_mm_large_m(self, device):
        a = torch.randint(-8, 8, (2048, 2048), dtype=torch.float32, device=device)
        b_int8pack = torch.randint(-128, 128, (2048, 2048), dtype=torch.int8, device=device)
        b_scales = torch.randint(1, 4, (2048,), dtype=torch.float32, device=device)
        ref = torch.mm(a.cpu(), b_int8pack.cpu().float().t()) * b_scales.cpu()
        for _ in range(20):
            self.assertEqual(torch._weight_int8pack_mm(a, b_int8pack, b_scales), ref)


instantiate_device_type_tests(TestLinalgDevice, globals(), allow_xpu=True)
instantiate_device_type_tests(TestLinalgSVDDevice, globals(), allow_mps=True, allow_xpu=True)
instantiate_device_type_tests(TestLinalgCudaOnly, globals(), only_for=("cuda",))
instantiate_device_type_tests(TestLinalgCpuOnly, globals(), only_for=("cpu",))
instantiate_device_type_tests(TestGroupedMMDevice, globals(), allow_mps=True, allow_xpu=True)

if __name__ == '__main__':
    TestCase._default_dtype_check_enabled = True
    run_tests()
