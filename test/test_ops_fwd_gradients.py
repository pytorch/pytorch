# Owner(s): ["module: unknown"]

import platform
import unittest
from unittest import skipIf as skipif

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    ops,
    skip,
    skipOps,
    xfail,
)
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    IS_MACOS,
    run_tests,
    skipIfTorchInductor,
    TestCase,
    TestGradients,
    unMarkDynamoStrictTest,
)


# TODO: mitigate flaky issue on macOS https://github.com/pytorch/pytorch/issues/66033
# AFAIK, c10::ThreadPool looks correct in the way it uses condition_variable wait. The
# issue seems to point to macOS itself https://github.com/graphia-app/graphia/issues/33
if IS_MACOS:
    torch.set_num_threads(1)


def _gradcheck_ops(op_list):
    def decorator(test):
        test = ops(op_list, allowed_dtypes=[torch.double, torch.cdouble])(test)
        return decorateIf(
            unittest.skip("Skipped! Op doesn't support autograd for this dtype."),
            lambda p: p["dtype"] not in p["op"].supported_backward_dtypes(p["device"]),
        )(test)

    return decorator


# Device-agnostic skips migrated from OpInfo definitions (see #177259).
_fwd_grad_all = {
    skip("as_strided"),
    skip("as_strided_copy"),
    skip("round", variant_name="decimals_3"),
    skip("round", variant_name="decimals_neg_3"),
    skip("__rpow__"),
    skip("polygamma", variant_name="polygamma_n_1"),
    skip("polygamma", variant_name="polygamma_n_2"),
    skip("polygamma", variant_name="polygamma_n_3"),
    skip("polygamma", variant_name="polygamma_n_4"),
    xfail("bfloat16"),
    xfail("float"),
    xfail("half"),
    xfail("cfloat"),
    xfail("chalf"),
    # The gradient is the identity, like a plain dtype conversion's, which
    # finite differences across the rounding do not reproduce.
    xfail("_to_dtype_rounded"),
    skip("normal"),
    skip("normal", variant_name="number_mean"),
    skip("linalg.lstsq"),
}


@unMarkDynamoStrictTest
class TestFwdGradients(TestGradients):
    hw_classification = HardwareClassification.ACCELERATOR

    # Test that forward-over-reverse gradgrad is computed correctly
    @skipOps(
        _fwd_grad_all
        | {
            skip("cov"),
            skip("sparse.sampled_addmm"),
            skip("sparse.mm", variant_name="reduce"),
            xfail(
                "as_strided",
                variant_name="partial_views",
                dtypes=(torch.complex64, torch.complex128),
            ),
            skip("as_strided_scatter"),
            skip("svd_lowrank", dtypes=(torch.complex128,)),
            skip("pca_lowrank", dtypes=(torch.complex128,)),
            xfail("polar"),
            xfail("scatter_reduce", variant_name="prod"),
            xfail("linalg.norm", variant_name="subgradients_at_zero"),
        }
    )
    @_gradcheck_ops(op_db)
    def test_fn_fwgrad_bwgrad(self, device, dtype, op):
        self._skip_helper(op, device, dtype)

        if op.supports_fwgrad_bwgrad:
            self._check_helper(device, dtype, op, op.get_op(), "fwgrad_bwgrad")
        else:
            err_msg = r"Trying to use forward AD with .* that does not support it"
            hint_msg = (
                "Running forward-over-backward gradgrad for an OP that has does not support it did not "
                "raise any error. If your op supports forward AD, you should set supports_fwgrad_bwgrad=True."
            )
            with self.assertRaisesRegex(NotImplementedError, err_msg, msg=hint_msg):
                self._check_helper(device, dtype, op, op.get_op(), "fwgrad_bwgrad")

    def _forward_grad_helper(self, device, dtype, op, variant, is_inplace):
        # TODO: clean up how attributes are passed to gradcheck from OpInfos
        def call_grad_test_helper():
            check_batched_forward_grad = (
                op.check_batched_forward_grad and not is_inplace
            ) or (op.check_inplace_batched_forward_grad and is_inplace)
            self._grad_test_helper(
                device,
                dtype,
                op,
                variant,
                check_forward_ad=True,
                check_backward_ad=False,
                check_batched_grad=False,
                check_batched_forward_grad=check_batched_forward_grad,
            )

        if op.supports_forward_ad:
            call_grad_test_helper()
        else:
            err_msg = r"Trying to use forward AD with .* that does not support it"
            hint_msg = (
                "Running forward AD for an OP that has does not support it did not "
                "raise any error. If your op supports forward AD, you should set supports_forward_ad=True"
            )
            with self.assertRaisesRegex(NotImplementedError, err_msg, msg=hint_msg):
                call_grad_test_helper()

    @skipif(
        platform.machine() == "s390x",
        reason="Different precision of openblas functions: https://github.com/OpenMathLib/OpenBLAS/issues/4194",
    )
    @skipOps(
        _fwd_grad_all
        | {
            xfail("cov"),
            skip("sparse.sampled_addmm"),
            skip("sparse.mm", variant_name="reduce"),
            xfail("as_strided", variant_name="partial_views"),
            xfail("as_strided_scatter"),
            skip("native_layer_norm"),
            skip("native_batch_norm"),
            skip("_native_batch_norm_legit"),
            skip("_batch_norm_with_update"),
            skip("nn.functional.scaled_dot_product_attention"),
            xfail("bernoulli"),
            xfail("nn.functional.feature_alpha_dropout", variant_name="with_train"),
            skip("nn.functional.multi_head_attention_forward"),
            xfail("scatter_reduce", variant_name="prod"),
            xfail("linalg.norm", variant_name="subgradients_at_zero"),
        }
    )
    @_gradcheck_ops(op_db)
    def test_forward_mode_AD(self, device, dtype, op):
        self._skip_helper(op, device, dtype)

        self._forward_grad_helper(device, dtype, op, op.get_op(), is_inplace=False)

    @skipIfTorchInductor("to be fixed")
    @skipOps(
        _fwd_grad_all
        | {
            skip("abs", dtypes=(torch.cdouble,)),
            xfail("as_strided", variant_name="partial_views"),
            xfail("nn.functional.rrelu"),
            xfail("nn.functional.feature_alpha_dropout", variant_name="with_train"),
            xfail("scatter_reduce", variant_name="prod"),
        }
    )
    @_gradcheck_ops(
        [op for op in op_db if op.inplace_variant and op.supports_inplace_autograd]
    )
    def test_inplace_forward_mode_AD(self, device, dtype, op):
        self._skip_helper(op, device, dtype)

        if not op.inplace_variant or not op.supports_inplace_autograd:
            self.skipTest("Skipped! Operation does not support inplace autograd.")

        self._forward_grad_helper(
            device, dtype, op, self._get_safe_inplace(op.get_inplace()), is_inplace=True
        )

    def test_logcumsumexp_jvp_large_range(self, device):
        # Regression for #196705: early-prefix JVP must not underflow to 0 when
        # a later element along dim is much larger.
        dtype = torch.float64

        def f(t):
            x = torch.stack((t, 1 - t, 2 * t + 3, -t, t + 2, 3 * t - 1)).reshape(2, 3)
            w = torch.tensor([[1, 2, -1], [3, -2, 4]], dtype=t.dtype, device=t.device)
            return (torch.logcumsumexp(x, dim=-1) * w).sum()

        t = torch.tensor(-400.0, dtype=dtype, device=device)
        _, actual = torch.func.jvp(f, (t,), (torch.ones_like(t),))
        self.assertEqual(actual, torch.tensor(-5.0, dtype=dtype, device=device))

    def test_logcumsumexp_jvp_nan_tangent(self, device):
        # Pos/neg log-domain split must not drop NaN tangents.
        dtype = torch.float64
        x = torch.zeros(3, dtype=dtype, device=device)
        t = torch.tensor([float("nan"), 1.0, 1.0], dtype=dtype, device=device)
        _, j = torch.func.jvp(lambda y: y.logcumsumexp(0), (x,), (t,))
        self.assertEqual(j, torch.full_like(j, float("nan")))

    @dtypes(torch.float64, torch.complex128)
    def test_logcumsumexp_jvp_neginf_prefix(self, device, dtype):
        # An all -inf prefix has result -inf; its JVP must be 0, not NaN.
        inf = float("inf")
        x = torch.tensor([-inf, -inf, 0.0, 1.0], dtype=dtype, device=device)
        _, j = torch.func.jvp(lambda y: y.logcumsumexp(0), (x,), (torch.ones_like(x),))
        expected = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=dtype, device=device)
        self.assertEqual(j, expected)

    def test_logcumsumexp_jvp_zero_tangent_prefix_backward(self, device):
        # Reverse-over-forward with a leading zero tangent must not give NaN
        # primal gradients; complex must match the real path.
        def grad_wrt_primal(dtype):
            x = torch.tensor([0.3, -0.2, 0.5], dtype=dtype, device=device)
            x.requires_grad_()
            v = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device)
            _, j = torch.func.jvp(lambda y: y.logcumsumexp(0), (x,), (v,))
            j.real.sum().backward()
            return x.grad

        expected = grad_wrt_primal(torch.float64).to(torch.complex128)
        self.assertTrue(expected.isfinite().all())
        self.assertEqual(grad_wrt_primal(torch.complex128), expected)

    @dtypes(torch.float16, torch.float64)
    def test_logcumsumexp_jvp_very_negative_primal_backward(self, device, dtype):
        # x <= -16 plus a -65504 filler used to overflow to -inf in half,
        # giving NaN primal gradients under reverse-over-forward.
        x = torch.tensor([-20.0, -10.0], dtype=dtype, device=device)
        x.requires_grad_()
        v = torch.ones_like(x)
        _, j = torch.func.jvp(lambda y: y.logcumsumexp(0), (x,), (v,))
        j.sum().backward()
        self.assertTrue(x.grad.isfinite().all())


instantiate_device_type_tests(TestFwdGradients, globals(), allow_xpu=True)

if __name__ == "__main__":
    TestCase._default_dtype_check_enabled = True
    run_tests()
