# Owner(s): ["module: inductor"]

import re
from unittest.mock import patch

import torch
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import HardwareClassification, parametrize


LOWP_COMPARE_OPS = [torch.eq, torch.ne, torch.lt, torch.le, torch.gt, torch.ge]


# A cast to bf16/fp16 in Triton and in C++ generated code.
LOWP_ROUND = (
    r"\.to\(tl\.(bfloat16|float16)\)"
    r"|(c10|at::vec)::convert<at::(BFloat16|Half)(>|,1,float)"
)


def _compare_inputs(device, dtype):
    # The threshold is eager's own rounded sin(x), so an operand left in fp32
    # lands below or above it.
    x = torch.linspace(-3, 3, 4001, device=device).to(dtype)
    return x, torch.sin(x)


class TestLowpCompare(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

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
    @parametrize("op", LOWP_COMPARE_OPS, name_fn=lambda op: op.__name__)
    @parametrize("scalar", ["argument", "size"])
    @config.patch(
        emulate_precision_casts=False,
        emulate_precision_casts_on_saved_tensors=True,
    )
    def test_compare_symbolic_float_matches_eager(self, device, dtype, scalar, op):
        # A float known only at run time is not rounded by promote_constants,
        # while eager rounds it to the tensor's dtype.
        def fn(x, s):
            return op(x, x.shape[0] / 3 if scalar == "size" else s)

        opt_fn = torch.compile(fn, backend="inductor", dynamic=True)
        # 5 / 3 and 11 / 3 round in opposite directions, so each op can fail.
        for n in (5, 11):
            x = torch.full((n,), n / 3, device=device, dtype=dtype)
            self.assertEqual(opt_fn(x, n / 3), fn(x, n / 3))

    @dtypes(torch.bfloat16, torch.float16)
    @config.patch(
        emulate_precision_casts=False,
        emulate_precision_casts_on_saved_tensors=True,
    )
    def test_compare_float64_operand_matches_eager(self, device, dtype):
        if torch.device(device).type == "xpu":
            self.skipTest("XPU does not round float64 to dtype once yet")
        # A float64 just past the midpoint of two dtype values rounds to the
        # midpoint in float32, and rounding that again gives the other value.
        # A comparison and the select that reads it must round it once.
        # Compiled one at a time, so that one kernel's casts do not hide another's.
        fns = [
            lambda x, s: s == x,
            lambda x, s: s < x,
            lambda x, s: x < s,
            lambda x, s: s.to(x.dtype) == x,
            lambda x, s: torch.where(s < x, x, s),
            lambda x, s: torch.where(x < s, s, x),
            lambda x, s: torch.fmax(s, x),
            lambda x, s: torch.fmax(x, s),
            lambda x, s: torch.fmin(s, x),
            lambda x, s: torch.fmin(x, s),
        ]
        opt_fns = [torch.compile(fn, backend="inductor", dynamic=False) for fn in fns]
        eps = torch.finfo(dtype).eps
        # 47 elements, so CPU runs its vectorized loop and a tail.
        x = torch.tensor(
            [0.5, 1.0, 1 + eps, 1 + 2 * eps, float("nan"), 2.0],
            dtype=dtype,
            device=device,
        ).repeat(8)[:47]
        for midpoint, toward in ((1 + eps / 2, 2.0), (1 + 3 * eps / 2, 0.0)):
            s = torch.tensor(midpoint, dtype=torch.float64, device=device).nextafter(
                torch.tensor(toward, dtype=torch.float64, device=device)
            )
            for fn, opt_fn in zip(fns, opt_fns):
                self.assertEqual(
                    opt_fn(x, s), fn(x, s), rtol=0, atol=0, exact_dtype=True
                )
            # A 1-D float64 promotes bf16/fp16 to float64, so only the explicit
            # cast rounds it.
            vector = s.repeat(x.numel())
            self.assertEqual(
                opt_fns[3](x, vector), fns[3](x, vector), rtol=0, atol=0
            )

    @dtypes(torch.bfloat16, torch.float16)
    def test_float64_scalar_arithmetic_keeps_fp32(self, device, dtype):
        # Unlike a comparison, eager's mul and div read a float64 CPU scalar
        # through float32, not rounded to the tensor's dtype.
        x = torch.linspace(-3, 3, 1001, device=device).to(dtype)
        # s stays on the CPU, as a wrapped number would.
        s = torch.tensor(1 + torch.finfo(dtype).eps / 2, dtype=torch.float64)
        s = s.nextafter(torch.tensor(2.0, dtype=torch.float64))
        for fn in (lambda x, s: x * s, lambda x, s: x / s):
            opt_fn = torch.compile(fn, backend="inductor", dynamic=False)
            self.assertEqual(opt_fn(x, s), fn(x, s), rtol=0, atol=0)

    @dtypes(torch.bfloat16, torch.float16)
    @parametrize("enabled", [True, False])
    def test_compare_operand_rounding_follows_flag(self, device, dtype, enabled):
        def fn(x, t):
            return torch.sin(x) >= t

        x, t = _compare_inputs(device, dtype)
        with config.patch(
            emulate_precision_casts=False,
            emulate_precision_casts_on_saved_tensors=enabled,
        ):
            opt_fn = torch.compile(fn, backend="inductor", dynamic=False)
            _, codes = run_and_get_code(opt_fn, x, t)

        # sin is computed in fp32, so rounding it is a cast back to dtype.
        rounded = re.search(LOWP_ROUND, "".join(codes))
        self.assertEqual(rounded is not None, enabled)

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
            self.assertEqual(x.grad, expected)

    @dtypes(torch.bfloat16, torch.float16)
    @parametrize("layout", ["channels_last", "transposed"])
    @parametrize("functionalize_rng", [False, True])
    @parametrize("fallback_random", [False, True])
    def test_dropout_mask_is_not_rounded(
        self, device, dtype, layout, functionalize_rng, fallback_random
    ):
        # The sample reaches the threshold compare through a permute, and is
        # fp32 there.  Rounding it would change which elements are dropped.
        if functionalize_rng and torch.device(device).type != "cuda":
            self.skipTest("only the CUDA RNG can be functionalized")
        x = torch.ones(8, 16, 64, 64, device=device, dtype=dtype)
        if layout == "channels_last":
            x = x.to(memory_format=torch.channels_last)
        else:
            x = x.transpose(1, 3)
        x.requires_grad_(functionalize_rng)

        def mask(round_compares):
            torch._dynamo.reset()
            with config.patch(
                emulate_precision_casts=False,
                emulate_precision_casts_on_saved_tensors=round_compares,
                align_random_eager=True,
                fallback_random=fallback_random,
            ):
                opt_fn = torch.compile(
                    lambda x: torch.nn.functional.dropout(x, 0.5, True),
                    backend="inductor",
                    dynamic=False,
                )
                torch.manual_seed(1)
                return opt_fn(x) != 0

        with patch.object(
            torch._functorch.config, "functionalize_rng_ops", functionalize_rng
        ):
            self.assertEqual(mask(True), mask(False))


instantiate_device_type_tests(
    TestLowpCompare, globals(), except_for=("mps",), allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
