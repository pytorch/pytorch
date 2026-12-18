# Owner(s): ["module: dsl-native-ops"]

from __future__ import annotations

import torch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfNoCuteDSL,
    subtest,
    TestCase,
)


class TestNativeScalarCoercion(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "dtype,value,inplace",
        [(torch.float64, value, False) for value in (2.3, 1e20, -70000.0)]
        + [
            (dtype, 1.00000001, inplace)
            for dtype in (torch.float16, torch.bfloat16, torch.float32)
            for inplace in (False, True)
        ],
    )
    @parametrize("shape", ((), (3,)))
    def test_float_scalar_coercion_precision(
        self, dtype: torch.dtype, value: float, inplace: bool, shape: tuple[int, ...]
    ) -> None:
        from torch._native.registry import _scalar_arg_coercer

        expected_dtype = torch.float64
        op = torch.ops.aten.add_.Tensor if inplace else torch.ops.aten.add.Tensor
        args, result_dtype = _scalar_arg_coercer(op)(
            (torch.ones(shape, dtype=dtype), value)
        )
        self.assertEqual(
            args[1], torch.tensor(value, dtype=expected_dtype), atol=0, rtol=0
        )
        self.assertEqual(result_dtype, dtype)

    @parametrize("value", (7, 70000))
    def test_unsigned_scalar_wrap_preserves_the_value(self, value: int) -> None:
        from torch._native.registry import _scalar_arg_coercer

        args, _ = _scalar_arg_coercer(torch.ops.aten.add.Tensor)(
            (torch.empty(3, dtype=torch.uint16), value)
        )
        self.assertEqual(args[1].item(), value)
        self.assertTrue(torch._C._is_wrapped_number(args[1]))
        self.assertFalse(torch._C._is_wrapped_number(torch.tensor(value)))
        self.assertEqual(torch.result_type(*args), torch.uint16)

    @parametrize(
        "value",
        [1e100, -1e100, 3.4028235e38, -3.4028235e38]
        + [
            sign * ((1 << 62) + (1 << 38) + offset)
            for sign in (-1, 1)
            for offset in (-1, 0, 1)
        ],
    )
    @parametrize(
        "route",
        (
            "native",
            subtest("scalar", decorators=[skipIfNoCuteDSL]),
            subtest("cpu", decorators=[skipIfNoCuteDSL]),
        ),
    )
    def test_fp32_rounding_matches_direct_tensor_cast(
        self, value: int | float, route: str
    ) -> None:
        from torch._native.utils.scalar import f32

        dtype = torch.int64 if isinstance(value, int) else torch.float64
        expected = torch.tensor(value, dtype=dtype).float().item()
        actual = f32(value)
        if route != "native":
            from torch._native.cutedsl.dtypes import cpu_scalar_arg, scalar_arg

            actual = float(
                scalar_arg(value, torch.float32)
                if route == "scalar"
                else cpu_scalar_arg(torch.tensor(value, dtype=dtype), torch.float32)
            )
        self.assertEqual(actual, expected, atol=0, rtol=0)

    def test_integer_scalar_accepts_fraction_below_overflow(self) -> None:
        from torch._native.utils.scalar import check_scalar

        check_scalar(255.5, torch.uint8)
        self.assertEqual(torch.empty((), dtype=torch.uint8).fill_(255.5).item(), 255)
        with self.assertRaisesRegex(OverflowError, "overflows.*uint8"):
            check_scalar(256.0, torch.uint8)


instantiate_parametrized_tests(TestNativeScalarCoercion)

if __name__ == "__main__":
    run_tests()
