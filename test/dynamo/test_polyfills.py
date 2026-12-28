# Owner(s): ["module: dynamo"]

import _string
import re
import string

import torch
import torch._dynamo.testing
from torch._dynamo.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class TestGroupTensorsByDeviceAndDtype(TestCase):
    """Tests for the group_tensors_by_device_and_dtype polyfill."""

    hw_classification = HardwareClassification.GENERIC

    def test_polyfill_matches_cpp_single_list(self):
        """Test that polyfill matches C++ implementation for a single list."""
        from torch._dynamo.polyfills import group_tensors_by_device_and_dtype

        list1 = [
            torch.randn(4, dtype=torch.float32),
            torch.randn(4, dtype=torch.float64),
            torch.randn(4, dtype=torch.float32),
            torch.randn(4, dtype=torch.float64),
        ]
        tensorlistlist = [list1]

        cpp_result = torch._C._group_tensors_by_device_and_dtype(tensorlistlist, True)
        polyfill_result = group_tensors_by_device_and_dtype(
            tensorlistlist, with_indices=True
        )

        self.assertEqual(set(cpp_result), set(polyfill_result))
        for key in cpp_result:
            cpp_lists, cpp_indices = cpp_result[key]
            polyfill_lists, polyfill_indices = polyfill_result[key]
            self.assertEqual(len(cpp_lists), len(polyfill_lists))
            for cpp_l, polyfill_l in zip(cpp_lists, polyfill_lists):
                self.assertEqual(len(cpp_l), len(polyfill_l))
                for cpp_t, polyfill_t in zip(cpp_l, polyfill_l):
                    if cpp_t is None:
                        self.assertIsNone(polyfill_t)
                    else:
                        self.assertTrue(torch.equal(cpp_t, polyfill_t))
            self.assertEqual(cpp_indices, polyfill_indices)

    def test_polyfill_matches_cpp_multiple_lists(self):
        """Test that polyfill matches C++ implementation for multiple lists."""
        from torch._dynamo.polyfills import group_tensors_by_device_and_dtype

        list1 = [
            torch.randn(4, dtype=torch.float32),
            torch.randn(4, dtype=torch.float64),
            torch.randn(4, dtype=torch.float32),
        ]
        list2 = [torch.rand_like(t) for t in list1]
        list3 = [torch.rand_like(t) for t in list1]
        tensorlistlist = [list1, list2, list3]

        cpp_result = torch._C._group_tensors_by_device_and_dtype(tensorlistlist, True)
        polyfill_result = group_tensors_by_device_and_dtype(
            tensorlistlist, with_indices=True
        )

        self.assertEqual(set(cpp_result), set(polyfill_result))
        for key in cpp_result:
            cpp_lists, cpp_indices = cpp_result[key]
            polyfill_lists, polyfill_indices = polyfill_result[key]
            self.assertEqual(len(cpp_lists), len(polyfill_lists))
            for cpp_l, polyfill_l in zip(cpp_lists, polyfill_lists):
                self.assertEqual(len(cpp_l), len(polyfill_l))
                for cpp_t, polyfill_t in zip(cpp_l, polyfill_l):
                    if cpp_t is None:
                        self.assertIsNone(polyfill_t)
                    else:
                        self.assertTrue(torch.equal(cpp_t, polyfill_t))
            self.assertEqual(cpp_indices, polyfill_indices)

    def test_polyfill_matches_cpp_with_nones(self):
        """Test that polyfill matches C++ implementation with None values."""
        from torch._dynamo.polyfills import group_tensors_by_device_and_dtype

        list1 = [
            torch.randn(4, dtype=torch.float32),
            torch.randn(4, dtype=torch.float64),
            torch.randn(4, dtype=torch.float32),
        ]
        list2 = [None for _ in list1]
        list3 = [torch.rand_like(t) for t in list1]
        tensorlistlist = [list1, list2, list3]

        cpp_result = torch._C._group_tensors_by_device_and_dtype(tensorlistlist, True)
        polyfill_result = group_tensors_by_device_and_dtype(
            tensorlistlist, with_indices=True
        )

        self.assertEqual(set(cpp_result), set(polyfill_result))
        for key in cpp_result:
            cpp_lists, cpp_indices = cpp_result[key]
            polyfill_lists, polyfill_indices = polyfill_result[key]
            self.assertEqual(len(cpp_lists), len(polyfill_lists))
            for cpp_l, polyfill_l in zip(cpp_lists, polyfill_lists):
                self.assertEqual(len(cpp_l), len(polyfill_l))
                for cpp_t, polyfill_t in zip(cpp_l, polyfill_l):
                    if cpp_t is None:
                        self.assertIsNone(polyfill_t)
                    else:
                        self.assertTrue(torch.equal(cpp_t, polyfill_t))
            self.assertEqual(cpp_indices, polyfill_indices)

    def test_polyfill_matches_cpp_without_indices(self):
        """Test that polyfill matches C++ implementation without indices."""
        from torch._dynamo.polyfills import group_tensors_by_device_and_dtype

        list1 = [
            torch.randn(4, dtype=torch.float32),
            torch.randn(4, dtype=torch.float64),
        ]
        list2 = [torch.rand_like(t) for t in list1]
        tensorlistlist = [list1, list2]

        cpp_result = torch._C._group_tensors_by_device_and_dtype(tensorlistlist, False)
        polyfill_result = group_tensors_by_device_and_dtype(
            tensorlistlist, with_indices=False
        )

        self.assertEqual(set(cpp_result), set(polyfill_result))
        for key in cpp_result:
            cpp_lists, cpp_indices = cpp_result[key]
            polyfill_lists, polyfill_indices = polyfill_result[key]
            self.assertEqual(len(cpp_lists), len(polyfill_lists))
            for cpp_l, polyfill_l in zip(cpp_lists, polyfill_lists):
                self.assertEqual(len(cpp_l), len(polyfill_l))
                for cpp_t, polyfill_t in zip(cpp_l, polyfill_l):
                    if cpp_t is None:
                        self.assertIsNone(polyfill_t)
                    else:
                        self.assertTrue(torch.equal(cpp_t, polyfill_t))
            # When with_indices=False, indices should be empty
            self.assertEqual(cpp_indices, polyfill_indices)
            self.assertEqual(polyfill_indices, [])

    def test_polyfill_empty_input(self):
        """Test that polyfill handles empty input correctly."""
        from torch._dynamo.polyfills import group_tensors_by_device_and_dtype

        result = group_tensors_by_device_and_dtype([], with_indices=True)
        self.assertEqual(result, {})

        result = group_tensors_by_device_and_dtype([[]], with_indices=True)
        self.assertEqual(result, {})

    def test_polyfill_groups_correctly(self):
        """Test that polyfill groups tensors correctly by device and dtype."""
        from torch._dynamo.polyfills import group_tensors_by_device_and_dtype

        t_f32_0 = torch.randn(4, dtype=torch.float32)
        t_f32_1 = torch.randn(4, dtype=torch.float32)
        t_f64_0 = torch.randn(4, dtype=torch.float64)
        t_f64_1 = torch.randn(4, dtype=torch.float64)

        list1 = [t_f32_0, t_f64_0, t_f32_1, t_f64_1]
        tensorlistlist = [list1]

        result = group_tensors_by_device_and_dtype(tensorlistlist, with_indices=True)

        # Should have two groups: float32 and float64
        self.assertEqual(len(result), 2)

        device = torch.device("cpu")
        f32_key = (device, torch.float32)
        f64_key = (device, torch.float64)

        self.assertIn(f32_key, result)
        self.assertIn(f64_key, result)

        f32_lists, f32_indices = result[f32_key]
        f64_lists, f64_indices = result[f64_key]

        # Check float32 group
        self.assertEqual(len(f32_lists[0]), 2)
        self.assertTrue(torch.equal(f32_lists[0][0], t_f32_0))
        self.assertTrue(torch.equal(f32_lists[0][1], t_f32_1))
        self.assertEqual(f32_indices, [0, 2])

        # Check float64 group
        self.assertEqual(len(f64_lists[0]), 2)
        self.assertTrue(torch.equal(f64_lists[0][0], t_f64_0))
        self.assertTrue(torch.equal(f64_lists[0][1], t_f64_1))
        self.assertEqual(f64_indices, [1, 3])

    def test_group_tensors_traceable_with_compile(self):
        """Test that torch._C._group_tensors_by_device_and_dtype is traceable with torch.compile.

        This test verifies:
        1. The function can be compiled without graph breaks
        2. The frame is actually compiled (not skipped)
        3. There is tensor compute happening in the compiled graph
        """
        cnts = torch._dynamo.testing.CompileCounter()

        def fn(tensors, grads):
            # Group tensors by device and dtype (this uses the polyfill under compile)
            grouped = torch._C._group_tensors_by_device_and_dtype(
                [tensors, grads], True
            )

            # Perform some tensor computation to ensure the frame is not skipped
            # Sum up results for each dtype group
            total = torch.tensor(0.0)
            for grouped_tensors, _indices in grouped.values():
                tensor_list, grad_list = grouped_tensors
                for t, g in zip(tensor_list, grad_list):
                    if t is not None and g is not None:
                        # This adds tensor compute to ensure frame isn't skipped
                        total = total + (t + g).sum().float()
            return total

        tensors = [
            torch.randn(4, dtype=torch.float32),
            torch.randn(4, dtype=torch.float32),
            torch.randn(4, dtype=torch.float32),
        ]
        grads = [torch.randn_like(t) for t in tensors]

        # Run without compile to get expected result
        expected = fn(tensors, grads)

        # Run with compile
        compiled_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        result = compiled_fn(tensors, grads)

        # Verify correctness
        self.assertTrue(torch.allclose(result, expected))

        # Verify compilation happened (frame was not skipped)
        self.assertGreaterEqual(
            cnts.frame_count, 1, "Expected at least 1 frame to be compiled"
        )

        # Verify there was tensor compute (op_count > 0 means tensor ops were traced)
        self.assertGreater(cnts.op_count, 0, "Expected tensor operations to be traced")


def _drain(fn, s):
    out = []
    try:
        result = fn(s)
        if isinstance(result, tuple):
            out.append(result[0])
            result = result[1]
        # A loop, not extend(): keep the items yielded before an error.
        for item in result:
            out.append(item)  # noqa: PERF402
    except (TypeError, ValueError) as e:
        out.append((type(e), str(e)))
    return out


@instantiate_parametrized_tests
class TestStringPolyfills(TestCase):
    """Tests for the _string polyfills: compiled results, including errors
    raised during iteration, must match the C implementation."""

    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "s",
        [
            "",
            "abc",
            "a{{b}}c",
            "{0}{1.x}{a[2]}",
            "{0!r:>{1}}x",
            "{0[}]}",
            "ok{0}then{",
            "{0!}",
            "{0!rx}",
            "}",
            "{a{",
            "{0:{",
        ],
    )
    def test_formatter_parser(self, s):
        def fn(x, s):
            return x + 1, _drain(_string.formatter_parser, s)

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, s), fn(x, s)
        )

    @parametrize(
        "s",
        [
            "",
            "0",
            "abc",
            "0.x[1][key]",
            "\u0661.a",
            "a.",
            "a[]",
            "a[1",
            "a[1]b",
            "9" * 30,
        ],
    )
    def test_formatter_field_name_split(self, s):
        def fn(x, s):
            return x + 1, _drain(_string.formatter_field_name_split, s)

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, s), fn(x, s)
        )

    def test_non_str_raises_type_error(self):
        def fn(x):
            return x + 1, [
                _drain(_string.formatter_parser, 1),
                _drain(_string.formatter_field_name_split, b"x"),
            ]

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))


@instantiate_parametrized_tests
class TestRePatternPolyfills(TestCase):
    """Tests for re.Pattern.finditer and for sub/subn with a callable repl."""

    hw_classification = HardwareClassification.GENERIC

    @parametrize("pattern", ["a", "x*", "a|(x*)", "^", r"\b", "(?=a)"])
    @parametrize("count", [0, 1, -1])
    def test_sub_callable_repl(self, pattern, count):
        p = re.compile(pattern)

        def fn(x):
            def repl(m):
                return None if m.start() == 1 else f"<{m.group()}>"

            out = [p.sub(repl, "xabxa", count), p.subn(repl, "xabxa", count=count)]
            try:
                p.sub(lambda m: 1, "zaba")
            except TypeError as e:
                out.append(str(e))
            return x + 1, out

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_sub_callable_repl_bytes(self):
        p = re.compile(b"a")

        def fn(x):
            return x + 1, p.sub(lambda m: m.group().upper(), bytearray(b"bab"))

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_finditer(self):
        p = re.compile(r"a|(x*)")

        def fn(x):
            return x + 1, [(m.span(), m.group(1)) for m in p.finditer("xab")]

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_string_template(self):
        def fn(x):
            t = string.Template("$who likes ${what} $$")
            return x + 1, [
                t.substitute(who="tim", what="ham"),
                t.safe_substitute(who="tim"),
                t.get_identifiers(),
                t.is_valid(),
            ]

        x = torch.ones(1)
        # Run eagerly first: on 3.14 the first use of Template compiles and
        # caches Template.pattern on the class, which Dynamo cannot replay.
        expected = fn(x)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), expected)


if __name__ == "__main__":
    run_tests()
