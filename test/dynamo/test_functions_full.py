# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo.test_case
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class FullFillValueTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_full_with_tensor_fill_value(self):
        """Test that torch.full works correctly with dynamic tensor fill_value"""

        # Test with tensor fill_value (the bug case)
        def func_tensor(x):
            return torch.full((2,), x, dtype=torch.float64)

        func_compiled = torch.compile(func_tensor, backend="eager")

        # Test with different values
        x1 = torch.tensor(5.0, dtype=torch.float64)
        x2 = torch.tensor(10.0, dtype=torch.float64)

        result1 = func_compiled(x1)
        expected1 = torch.full((2,), x1, dtype=torch.float64)
        self.assertEqual(result1, expected1)

        # This is where the bug occurred - second call reused first value
        result2 = func_compiled(x2)
        expected2 = torch.full((2,), x2, dtype=torch.float64)
        self.assertEqual(result2, expected2)

        # Test with different dtypes
        for dtype in [torch.float32, torch.float64, torch.int32, torch.int64]:

            def func_typed(x):
                return torch.full((3,), x, dtype=dtype)

            func_typed_compiled = torch.compile(func_typed, backend="eager")
            x_typed = torch.tensor(7, dtype=dtype)
            result = func_typed_compiled(x_typed)
            expected = torch.full((3,), x_typed, dtype=dtype)
            self.assertEqual(result, expected)

        # Test with non-tensor fill_value (scalar) to ensure we didn't break existing behavior
        def func_scalar(size):
            return torch.full((size,), 42.0, dtype=torch.float32)

        func_scalar_compiled = torch.compile(func_scalar, backend="eager")

        result_scalar = func_scalar_compiled(5)
        expected_scalar = torch.full((5,), 42.0, dtype=torch.float32)
        self.assertEqual(result_scalar, expected_scalar)

        # Test with different scalar values
        def func_scalar_param():
            # Test multiple calls with different hardcoded scalar values
            a = torch.full((2,), 3.14, dtype=torch.float32)
            b = torch.full((2,), 2.71, dtype=torch.float32)
            return a, b

        func_scalar_param_compiled = torch.compile(func_scalar_param, backend="eager")
        result_a, result_b = func_scalar_param_compiled()

        self.assertEqual(result_a, torch.full((2,), 3.14, dtype=torch.float32))
        self.assertEqual(result_b, torch.full((2,), 2.71, dtype=torch.float32))

    def test_full_with_tensor_fill_value_infers_dtype(self):
        cases = (
            (torch.bool, True),
            (torch.int32, 5),
            (torch.int64, 5),
            (torch.float16, 2.5),
            (torch.float64, 2.5),
        )

        for fill_dtype, value in cases:
            with self.subTest(fill_dtype=fill_dtype):

                def func(fill_value):
                    return torch.full((2,), fill_value)

                fill_value = torch.tensor(value, dtype=fill_dtype)
                expected = func(fill_value)
                result = torch.compile(func, backend="eager", fullgraph=True)(
                    fill_value
                )
                self.assertEqual(result, expected)
                self.assertEqual(result.dtype, expected.dtype)

    def test_full_with_tensor_fill_value_explicit_dtype(self):
        def func(fill_value, dtype):
            return torch.full((2,), fill_value, dtype=dtype)

        fill_value = torch.tensor(5, dtype=torch.int32)
        for dtype in (None, torch.float64):
            with self.subTest(dtype=dtype):
                expected = func(fill_value, dtype)
                result = torch.compile(func, backend="eager", fullgraph=True)(
                    fill_value, dtype
                )
                self.assertEqual(result, expected)
                self.assertEqual(result.dtype, expected.dtype)

    def test_full_with_tensor_fill_value_out_dtype(self):
        def func(fill_value, out):
            return torch.full((2,), fill_value, out=out)

        fill_value = torch.tensor(5, dtype=torch.int32)
        for out_dtype in (None, torch.float64):
            with self.subTest(out_dtype=out_dtype):
                expected_out = (
                    None if out_dtype is None else torch.empty(2, dtype=out_dtype)
                )
                result_out = (
                    None if out_dtype is None else torch.empty(2, dtype=out_dtype)
                )
                expected = func(fill_value, expected_out)
                result = torch.compile(func, backend="eager", fullgraph=True)(
                    fill_value, result_out
                )
                self.assertEqual(result, expected)
                self.assertEqual(result.dtype, expected.dtype)

    def test_full_with_parameter_fill_value_raises(self):
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fill_value = torch.nn.Parameter(torch.tensor(2.5))

            def forward(self, x):
                return torch.full((x.shape[0], x.shape[1], 2), self.fill_value)

        mod = Mod()
        x = torch.randn(3, 4)

        with self.assertRaises(TypeError):
            mod(x)

        opt_mod = torch.compile(mod, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            opt_mod(x)

    def test_full_with_parameter_subclass_fill_value_raises(self):
        class MyParam(torch.nn.Parameter):
            pass

        def func(x):
            return torch.full((2,), x)

        x = MyParam(torch.tensor(2.5))

        with self.assertRaises(TypeError):
            func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            func_compiled(x)

    @parametrize("non_leaf", (False, True))
    def test_full_with_requires_grad_fill_value_raises(self, non_leaf):
        def func(x):
            return torch.full((2,), x * 2 if non_leaf else x)

        x = torch.tensor(2.5, requires_grad=True)

        with self.assertRaises(TypeError):
            func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            func_compiled(x)

        torch._dynamo.reset()
        with self.assertRaises(TypeError):
            torch.compile(func, backend="eager")(x)

    @parametrize("shape", ((1,), (1, 1)))
    def test_full_with_non_0d_fill_value_raises(self, shape):
        def func(x):
            return torch.full((2,), x)

        x = torch.ones(shape)

        with self.assertRaises(TypeError):
            func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            func_compiled(x)

        torch._dynamo.reset()
        with self.assertRaises(TypeError):
            torch.compile(func, backend="eager")(x)

    def test_full_with_non_leaf_fill_value_under_no_grad(self):
        def func(x):
            return torch.full((2,), x * 2)

        x = torch.tensor(2.5, requires_grad=True)
        with torch.no_grad():
            expected = func(x)
            result = torch.compile(func, backend="eager", fullgraph=True)(x)

        self.assertEqual(result, expected)

    def test_full_with_no_grad_parameter_fill_value(self):
        def func(x):
            return torch.full((2,), x)

        x = torch.nn.Parameter(torch.tensor(2.5), requires_grad=False)
        expected = func(x)

        result = torch.compile(func, backend="eager", fullgraph=True)(x)

        self.assertEqual(result, expected)
        self.assertFalse(result.requires_grad)

    def test_full_with_detached_fill_value(self):
        def func(x):
            return torch.full((2,), (x * 2).detach())

        x = torch.tensor(2.5, requires_grad=True)
        expected = func(x)

        result = torch.compile(func, backend="eager", fullgraph=True)(x)

        self.assertEqual(result, expected)
        self.assertFalse(result.requires_grad)

    def test_full_with_tensor_subclass_fill_value(self):
        class MyTensor(torch.Tensor):
            pass

        def func(x):
            return torch.full((2,), x)

        x = torch.tensor(5.0).as_subclass(MyTensor)
        expected = func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        result = func_compiled(x)

        self.assertEqual(result, expected)


instantiate_parametrized_tests(FullFillValueTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
