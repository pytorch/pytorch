# Owner(s): ["module: dynamo"]
import enum
import importlib
import importlib.metadata
import importlib.util
import math
import operator
import random
import re
import typing

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class ConstantFoldingTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_constant_folded_class_call_raises_observed_exception(self):
        class Color(enum.Enum):
            RED = 1

        cases = {
            "enum": lambda: Color(3),
            "finfo": lambda: torch.finfo(torch.int32),
            "iinfo": lambda: torch.iinfo(torch.float32),
            "device": lambda: torch.device("not_a_device"),
            "size": lambda: torch.Size([1.5]),
        }
        for name, case in cases.items():

            def fn(x, case=case):
                try:
                    return case()
                except Exception as e:
                    return type(e), str(e)

            with self.subTest(name):
                opt = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(opt(torch.zeros(1)), fn(None))

    def test_explicit_method_wrapper_call_constant_folds(self):
        # Explicit dunder calls binding C slot wrappers on constant types
        # must keep constant-folding through call_method when the VT has no
        # dedicated slot impl (str subscript/concat, int.__bool__).
        def fn(x):
            a = "abc".__getitem__(1)
            b = "ab".__add__("cd")
            c = (7).__bool__()
            d = (7).__index__()
            return x + 1, a, b, c, d

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        self.assertEqual(opt(x), fn(x))

    def test_explicit_range_dunder_bool(self):
        # bool(range(...)) constant-folds before reaching the nb_bool slot, so
        # the explicit wrapper call is the only path into RangeVariable's slot.
        def fn(x):
            return x + 1, range(0).__bool__(), range(5).__bool__()

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        self.assertEqual(opt(x), fn(x))

    def test_builtin_class_method_constant_fold(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return (
                bool.__new__(bool),
                bool.__new__(bool, 1),
                bool.__new__(bool, 0),
                bool.from_bytes(b"\x00" * 8, "big"),
                bool.from_bytes(b"abcd", "little"),
                int.__new__(int),
                int.__new__(int, 42),
                int.from_bytes(b"\x00\x03", "big"),
                int.from_bytes(b"\xff", byteorder="big", signed=True),
                float.fromhex("0x1.ffffp10"),
                float.hex(1.5),
            )

        res = fn()
        self.assertIs(res[0], False)
        self.assertIs(res[1], True)
        self.assertIs(res[2], False)
        self.assertIs(res[3], False)
        self.assertIs(res[4], True)
        self.assertEqual(res[5], 0)
        self.assertEqual(res[6], 42)
        self.assertEqual(res[7], 3)
        self.assertEqual(res[8], -1)
        self.assertEqual(res[9], float.fromhex("0x1.ffffp10"))
        self.assertEqual(res[10], "0x1.8000000000000p+0")

    def test_builtin_numeric_unbound_method_constant_fold(self):
        def fn():
            out = [
                complex.__radd__(3j, 4.0),
                float.__rsub__(3.0, 1),
                float.__sub__(3.0, 1),
                float.__rpow__(2.0, 3),
                float.__radd__(3.0, "x"),
                int.__radd__(3, 4),
                int.__rsub__(3, 10),
                int.__radd__(3, 4.5),
                int.__pow__(3, 4, 5),
                int.__repr__(True),
                float.__round__(2.567, 1),
            ]
            try:
                float.__rtruediv__(0.0, 1)
            except ZeroDivisionError as e:
                out.append(str(e))
            try:
                int.__add__("a", 1)
            except TypeError as e:
                out.append(str(e))
            return out

        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(), fn())

    def test_builtin_constant_fold_str_conversions(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            s = hex(255) + oct(8) + bin(3) + ascii("hello") + format(42, "x")
            return x + len(s)

        x = torch.randn(4)
        res = fn(x)
        expected = hex(255) + oct(8) + bin(3) + ascii("hello") + format(42, "x")
        self.assertEqual(res, x + len(expected))

    def test_re_module_constant_fold(self):
        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_search(x):
            m = re.search(r"(\d+)", "abc123def")
            if m:
                return x + int(m.group(1))
            return x

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_match(x):
            m = re.match(r"hello", "hello world")
            if m:
                return x + 1
            return x

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_no_match(x):
            m = re.search(r"xyz", "hello world")
            if m:
                return x + 1
            return x

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_sub(x):
            s = re.sub(r"\d+", "0", "abc123def456")
            if s == "abc0def0":
                return x + 1
            return x

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_findall(x):
            matches = re.findall(r"\d+", "abc123def456")
            return x + len(matches)

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_split(x):
            parts = re.split(r"\s+", "hello world foo")
            return x + len(parts)

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_compile_and_search(x):
            pattern = re.compile(r"(\w+)")
            m = pattern.search("hello world")
            if m:
                return x + len(m.group(0))
            return x

        @torch.compile(backend=cnt, fullgraph=True)
        def fn_escape(x):
            s = re.escape("hello.world")
            if s == r"hello\.world":
                return x + 1
            return x

        t = torch.tensor(10)

        self.assertEqual(fn_search(t), torch.tensor(133))
        self.assertEqual(fn_match(t), torch.tensor(11))
        self.assertEqual(fn_no_match(t), torch.tensor(10))
        self.assertEqual(fn_sub(t), torch.tensor(11))
        self.assertEqual(fn_findall(t), torch.tensor(12))
        self.assertEqual(fn_split(t), torch.tensor(13))
        self.assertEqual(fn_compile_and_search(t), torch.tensor(15))
        self.assertEqual(fn_escape(t), torch.tensor(11))

    @parametrize("op", ["spec", "relative", "package", "escape", "version", "compile"])
    def test_constant_folded_stdlib_call_exception_is_catchable(self, op):
        call = {
            "spec": lambda: importlib.util.find_spec("os.path.nope"),
            "relative": lambda: importlib.util.find_spec(".x"),
            "package": lambda: importlib.util.find_spec(".nope", package="json"),
            "escape": lambda: re.escape(1),
            "version": lambda: importlib.metadata.version("no_such_dist"),
            "compile": lambda: re.compile("("),
        }[op]
        # PackageNotFoundError and re.error are defined in modules Dynamo skips,
        # so those graph break and run eagerly rather than raise in the graph.
        fullgraph = op not in ("version", "compile")

        def fn(x):
            try:
                call()
            except Exception as e:
                return x + 1, type(e).__name__, str(e)
            return x, None, None

        x = torch.zeros(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=fullgraph)
        self.assertEqual(opt_fn(x), fn(x))

    @parametrize("op", ["cast", "add", "neg", "truth", "sqrt"])
    def test_constant_fold_skips_unspecialized_float(self, op):
        # random.random() traces to an UnspecializedPythonVariable, which has no
        # constant value, so these must be traced rather than constant folded.
        call = {
            "cast": lambda: typing.cast(float, random.random()),
            "add": lambda: operator.add(random.random(), 1.0),
            "neg": lambda: operator.neg(random.random()),
            "truth": lambda: operator.truth(random.random()),
            "sqrt": lambda: math.sqrt(random.random()),
        }[op]

        def fn(x):
            return x * call()

        x = torch.ones(3)
        random.seed(0)
        ref = fn(x)
        random.seed(0)
        self.assertEqual(torch.compile(fn, backend="eager")(x), ref)


instantiate_parametrized_tests(ConstantFoldingTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
