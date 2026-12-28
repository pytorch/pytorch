# Owner(s): ["module: inductor"]

import torch
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize


LOWP_COMPARE_OPS = [torch.eq, torch.ne, torch.lt, torch.le, torch.gt, torch.ge]


def _compare_inputs(device, dtype):
    # The threshold is eager's own rounded sin(x), so an operand left in fp32
    # lands below or above it.
    x = torch.linspace(-3, 3, 4001, device=device).to(dtype)
    return x, torch.sin(x)


class TestLowpCompare(TestCase):
    @dtypes(torch.bfloat16, torch.float16)
    @parametrize("op", LOWP_COMPARE_OPS, name_fn=lambda op: op.__name__)
    @config.patch(
        emulate_precision_casts=False,
        emulate_precision_casts_on_saved_tensors=True,
    )
    def test_compare_fused_producer_matches_eager(self, device, dtype, op):
        def fn(x, t):
            return op(torch.sin(x), t)

        x, t = _compare_inputs(device, dtype)
        opt_fn = torch.compile(fn, backend="inductor", dynamic=False)
        self.assertEqual(opt_fn(x, t), fn(x, t))

    @dtypes(torch.bfloat16, torch.float16)
    @config.patch(
        emulate_precision_casts=False,
        emulate_precision_casts_on_saved_tensors=False,
    )
    def test_compare_operands_are_not_rounded_when_disabled(self, device, dtype):
        def fn(x, t):
            return torch.sin(x) >= t

        x, t = _compare_inputs(device, dtype)
        opt_fn = torch.compile(fn, backend="inductor", dynamic=False)
        self.assertTrue((opt_fn(x, t) != fn(x, t)).any())

    @dtypes(torch.bfloat16, torch.float16)
    @parametrize("reduction", ["amax", "amin"])
    @parametrize("shape_op", ["direct", "transposed", "alpha"])
    @config.patch(
        emulate_precision_casts=False,
        emulate_precision_casts_on_saved_tensors=True,
    )
    def test_amax_amin_backward_lowp_exact_compare(
        self, device, dtype, reduction, shape_op
    ):
        # The backward of amax/amin routes the gradient with an exact equality
        # mask against the saved reduction result.  The producer is recomputed in
        # backward, so it must be rounded before the comparison, also when a view
        # sits in between.  Otherwise every gradient becomes 0 / 0.
        def fn(x):
            if shape_op == "alpha":
                y = torch.add(torch.sin(x), x, alpha=2)
                return getattr(y, reduction)(dim=1)
            if shape_op == "transposed":
                return getattr(torch.sin(x).t(), reduction)(dim=0)
            return getattr(torch.sin(x), reduction)(dim=1)

        opt_fn = torch.compile(fn, backend="inductor", dynamic=False)

        torch.manual_seed(0)
        x = torch.randn(127, 33, device=device, dtype=dtype, requires_grad=True)
        grad_out = torch.ones(127, device=device, dtype=dtype)

        fn(x).backward(grad_out)
        expected, x.grad = x.grad.clone(), None
        _, codes = run_and_get_code(lambda: opt_fn(x).backward(grad_out))

        # sin is recomputed in the backward rather than saved.
        self.assertGreaterEqual(sum("sin(" in code for code in codes), 2)
        self.assertTrue(torch.isfinite(x.grad).all())
        # The fused sin + alpha keeps sin in fp32, so ties can resolve
        # differently from eager there; only the direct forms match it exactly.
        if shape_op != "alpha":
            torch.testing.assert_close(x.grad, expected, atol=1e-3, rtol=1e-3)


instantiate_device_type_tests(
    TestLowpCompare, globals(), only_for=("cpu", "cuda", "xpu"), allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
