# Owner(s): ["module: autograd"]

import torch
from torch.autograd.gradcheck import _gradgradcheck_fwd_over_fwd, GradcheckError
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


@instantiate_parametrized_tests
class TestForwardOverForwardGradcheck(TestCase):
    @parametrize("fast_mode", [False, True])
    def test_conjugate_input_and_multiple_outputs(self, fast_mode):
        x = torch.tensor([[1 + 2j, -3j], [-2 + 1j, 3 - 4j]], dtype=torch.cdouble)
        x = x.T.conj().requires_grad_()
        before = x.clone()
        rng_state = torch.get_rng_state()

        def fn(x):
            self.assertTrue(x.is_conj())
            return x**3, x.abs().square(), x.real.to(torch.int64)

        self.assertTrue(_gradgradcheck_fwd_over_fwd(fn, x, fast_mode=fast_mode))
        self.assertEqual(x, before)
        self.assertEqual(torch.get_rng_state(), rng_state)
        self.assertIsNone(x.grad)

    @parametrize("fast_mode", [False, True])
    def test_wrong_second_derivative_with_correct_first_derivative(self, fast_mode):
        x = torch.tensor([1 + 2j, 2 - 3j], dtype=torch.cdouble, requires_grad=True)

        def fn(x):
            # Numerically this is abs(x)**2 and its first JVP is correct, but
            # the JVP's imaginary dependence is invisible to the second JVP.
            real, imag = x.real, x.imag
            detached = imag.detach()
            return real.square() + detached.square() + 2 * detached * (imag - detached)

        self.assertTrue(
            torch.autograd.gradcheck(
                fn,
                x,
                check_forward_ad=True,
                check_backward_ad=False,
                fast_mode=fast_mode,
            )
        )
        with self.assertRaisesRegex(GradcheckError, "Forward-over-forward AD"):
            _gradgradcheck_fwd_over_fwd(fn, x, fast_mode=fast_mode)

    @parametrize("fast_mode", [False, True])
    def test_empty_and_nondifferentiable_outputs(self, fast_mode):
        x = torch.empty(0, dtype=torch.double, requires_grad=True)
        self.assertTrue(_gradgradcheck_fwd_over_fwd(torch.sin, x, fast_mode=fast_mode))
        self.assertTrue(
            _gradgradcheck_fwd_over_fwd(lambda x: (x.long(),), x, fast_mode=fast_mode)
        )

    def test_invalid_inputs_and_outputs(self):
        x = torch.ones(2, dtype=torch.double, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "strided tensor inputs"):
            _gradgradcheck_fwd_over_fwd(torch.sin, x.to_sparse())
        for fn in (lambda x: None, lambda x: {"x": x}, lambda x: ((x,),)):
            with self.assertRaisesRegex(ValueError, "flat tuple/list of Tensors"):
                _gradgradcheck_fwd_over_fwd(fn, x)

    def test_custom_function_single_jvp_with_context_attribute(self):
        # This checker must not alter functorch's custom Function dispatch to
        # enable nested JVPs. A context-attribute JVP still works at one level.
        class Cube(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x**3

            @staticmethod
            def setup_context(ctx, inputs, output):
                (ctx.x,) = inputs

            @staticmethod
            def jvp(ctx, tangent):
                return 3 * ctx.x.square() * tangent

        x = torch.tensor([1.0, 2.0], dtype=torch.double)
        tangent = torch.tensor([3.0, 4.0], dtype=torch.double)
        primal, jvp = torch.func.jvp(Cube.apply, (x,), (tangent,))
        self.assertEqual(primal, x**3)
        self.assertEqual(jvp, 3 * x.square() * tangent)


if __name__ == "__main__":
    run_tests()
