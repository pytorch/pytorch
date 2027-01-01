# Owner(s): ["module: onnx"]
"""Test the verification module."""

from __future__ import annotations

import json

import torch
from torch.onnx._internal.exporter import _verification
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import HardwareClassification


@common_utils.instantiate_parametrized_tests
class VerificationInfoTest(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_from_tensors(self):
        # Test with tensors
        expected = torch.tensor([1.0, 2.0, 3.0])
        actual = torch.tensor([1.0, 2.0, 3.0])
        verification_info = _verification.VerificationInfo.from_tensors(
            "test_tensor", expected, actual
        )
        self.assertEqual(verification_info.name, "test_tensor")
        self.assertEqual(verification_info.max_abs_diff, 0)
        self.assertEqual(verification_info.max_rel_diff, 0)
        torch.testing.assert_close(
            verification_info.abs_diff_hist[0], torch.tensor([3.0] + [0.0] * 8)
        )
        torch.testing.assert_close(
            verification_info.rel_diff_hist[0], torch.tensor([3.0] + [0.0] * 8)
        )
        self.assertEqual(verification_info.expected_dtype, torch.float32)
        self.assertEqual(verification_info.actual_dtype, torch.float32)

    def test_from_tensors_int(self):
        # Test with int tensors
        expected = torch.tensor([1])
        actual = 1
        verification_info = _verification.VerificationInfo.from_tensors(
            "test_tensor_int", expected, actual
        )
        self.assertEqual(verification_info.name, "test_tensor_int")
        self.assertEqual(verification_info.max_abs_diff, 0)
        self.assertEqual(verification_info.max_rel_diff, 0)
        torch.testing.assert_close(
            verification_info.abs_diff_hist[0], torch.tensor([1.0] + [0.0] * 8)
        )
        torch.testing.assert_close(
            verification_info.rel_diff_hist[0], torch.tensor([1.0] + [0.0] * 8)
        )
        self.assertEqual(verification_info.expected_dtype, torch.int64)
        self.assertEqual(verification_info.actual_dtype, torch.int64)

    @common_utils.parametrize(
        "dtype, expected_value, actual_value, expected_diff",
        [
            common_utils.subtest((torch.int8, 127, -128, 255.0), name="int8_extremes"),
            common_utils.subtest((torch.uint8, 0, 255, 255.0), name="uint8_extremes"),
            common_utils.subtest(
                (torch.int16, 32767, -32768, 65535.0), name="int16_extremes"
            ),
            common_utils.subtest(
                (torch.uint16, 0, 65535, 65535.0), name="uint16_extremes"
            ),
            common_utils.subtest(
                (torch.int32, 2147483647, -2147483648, 4294967295.0),
                name="int32_extremes",
            ),
            common_utils.subtest(
                (torch.uint32, 0, 4294967295, 4294967295.0),
                name="uint32_extremes",
            ),
            common_utils.subtest(
                (
                    torch.int64,
                    torch.iinfo(torch.int64).max,
                    torch.iinfo(torch.int64).min,
                    float(torch.iinfo(torch.int64).max)
                    - float(torch.iinfo(torch.int64).min),
                ),
                name="int64_extremes",
            ),
            common_utils.subtest(
                (torch.int64, 2**53 + 1, 2**53, 1.0), name="int64_adjacent_large"
            ),
            common_utils.subtest(
                (torch.uint64, 2**53 + 1, 2**53, 1.0), name="uint64_adjacent_large"
            ),
            common_utils.subtest(
                (torch.uint64, torch.iinfo(torch.uint64).max, 0, float(2**64 - 1)),
                name="uint64_max",
            ),
        ],
    )
    def test_from_tensors_integer_overflow(
        self, dtype, expected_value, actual_value, expected_diff
    ):
        # Integer subtraction must not wrap, and promotion must not hide
        # differences between adjacent int64/uint64 values above 2**53.
        expected = torch.tensor([expected_value], dtype=dtype)
        actual = torch.tensor([actual_value], dtype=dtype)
        verification_info = _verification.VerificationInfo.from_tensors(
            "integer_overflow", expected, actual
        )
        self.assertEqual(verification_info.max_abs_diff, expected_diff, atol=0, rtol=0)

    def test_from_tensors_mixed_integer_dtypes(self):
        # Mixed signed/unsigned comparisons must not raise during the mismatch
        # check. Values here are exactly representable in float64.
        cases = (
            (torch.int64, torch.uint64, 1, 2, 1.0),
            (torch.uint8, torch.int8, 200, -1, 201.0),
            (torch.int32, torch.uint32, -1, 1, 2.0),
            # These values collapse to the same float64 representation.
            (torch.int64, torch.uint64, 2**53 + 1, 2**53, 1.0),
            (torch.uint64, torch.int64, 2**53 + 1, 2**53, 1.0),
            # Equal bit patterns with different signed interpretations differ.
            (torch.int64, torch.uint64, -1, 2**64 - 1, float(2**64)),
        )
        for expected_dtype, actual_dtype, expected_value, actual_value, diff in cases:
            with self.subTest(expected_dtype=expected_dtype, actual_dtype=actual_dtype):
                info = _verification.VerificationInfo.from_tensors(
                    "mixed_integer_dtypes",
                    torch.tensor([expected_value], dtype=expected_dtype),
                    torch.tensor([actual_value], dtype=actual_dtype),
                )
                self.assertEqual(info.max_abs_diff, diff, atol=0, rtol=0)

    def test_asdict(self):
        # Test the asdict method
        expected = torch.tensor([1.0, 2.0, 3.0])
        actual = torch.tensor([1.0, 2.0, 3.0])
        verification_info = _verification.VerificationInfo.from_tensors(
            "test_tensor", expected, actual
        )
        asdict_result = verification_info.asdict()
        self.assertEqual(asdict_result["name"], "test_tensor")
        self.assertEqual(asdict_result["max_abs_diff"], 0)
        self.assertEqual(asdict_result["max_rel_diff"], 0)
        self.assertEqual(
            asdict_result["abs_diff_hist"],
            [
                [3.0] + [0.0] * 8,
                [0.0, 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 1000000.0],
            ],
        )
        self.assertEqual(
            asdict_result["rel_diff_hist"],
            [
                [3.0] + [0.0] * 8,
                [0.0, 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 1000000.0],
            ],
        )
        self.assertEqual(asdict_result["expected_dtype"], "torch.float32")
        self.assertEqual(asdict_result["actual_dtype"], "torch.float32")
        # Ensure it can be round tripped as json
        json_str = json.dumps(asdict_result)
        loaded_dict = json.loads(json_str)
        self.assertEqual(loaded_dict, asdict_result)


class VerificationInterpreterTest(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_interpreter_stores_correct_info(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                c = a + b
                return c - 1

        model = Model()
        args = (torch.tensor([1.0]), torch.tensor([2.0]))
        onnx_program = torch.onnx.export(model, args, dynamo=True, verbose=False)
        if onnx_program is None:
            raise AssertionError("onnx_program is None")
        interpreter = _verification._VerificationInterpreter(onnx_program)
        results = interpreter.run(args)
        torch.testing.assert_close(results, model(*args))
        verification_infos = interpreter.verification_infos
        self.assertEqual(len(verification_infos), 3)
        for info in verification_infos:
            self.assertEqual(info.max_abs_diff, 0)
            self.assertEqual(info.max_rel_diff, 0)


class VerificationFunctionsTest(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_verify_onnx_program(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                c = a + b
                return c - 1, c

        model = Model()
        args = (torch.tensor([1.0]), torch.tensor([2.0]))
        onnx_program = torch.onnx.export(model, args, dynamo=True, verbose=False)
        if onnx_program is None:
            raise AssertionError("onnx_program is None")
        verification_infos = _verification.verify_onnx_program(
            onnx_program, args, compare_intermediates=False
        )
        self.assertEqual(len(verification_infos), 2)

    def test_verify_onnx_program_with_compare_intermediates_true(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                c = a + b
                return c - 1, c

        model = Model()
        args = (torch.tensor([1.0]), torch.tensor([2.0]))
        onnx_program = torch.onnx.export(model, args, dynamo=True, verbose=False)
        if onnx_program is None:
            raise AssertionError("onnx_program is None")
        verification_infos = _verification.verify_onnx_program(
            onnx_program, args, compare_intermediates=True
        )
        self.assertEqual(len(verification_infos), 3)


if __name__ == "__main__":
    common_utils.run_tests()
