# Owner(s): ["module: dynamo"]
"""Tests for ByteArrayVariable: bytearray support in Dynamo.

Ported from CPython's Lib/test/test_bytes.py (BaseBytesTest class).
"""

import itertools
import operator
import sys
import unittest

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    make_dynamo_test,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
)


# CPython's test_translate builds this table with item assignment, so build
# it once at import time instead.
_rosetta = bytearray(range(256))
_rosetta[ord("o")] = ord("e")


class Indexable:
    def __init__(self, value=0):
        self.value = value

    def __index__(self):
        return self.value


class BrokenIterable:
    def __iter__(self):
        raise ValueError("iter failed")


class _BadInt:
    def __index__(self):
        return 1 // 0


class _IndexAndIter:
    def __index__(self):
        return 3

    def __iter__(self):
        return iter([65, 66])


class _SeqWithoutIter:
    def __getitem__(self, idx):
        return (10, 20, 30)[idx]


class _ClearOnIndex:
    def __init__(self, target):
        self.target = target

    def __index__(self):
        self.target.clear()
        return 42


class _CustomBufferAndIter:
    def __buffer__(self, flags):
        return memoryview(b"OK")

    def __iter__(self):
        return iter([99, 99])


class ByteArrayTest(torch._dynamo.test_case.TestCase):
    """bytearray-specific tests, ported from CPython ByteArrayTest."""

    type2test = bytearray

    def setUp(self):
        self.old = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True
        super().setUp()

    def tearDown(self):
        torch._dynamo.config.enable_trace_unittest = self.old
        return super().tearDown()

    # -- Construction --

    @make_dynamo_test
    def test_basics(self):
        b = self.type2test()
        self.assertEqual(type(b), self.type2test)

    @make_dynamo_test
    def test_empty_sequence(self):
        b = self.type2test()
        self.assertEqual(len(b), 0)
        self.assertRaises(IndexError, lambda: b[0])
        self.assertRaises(IndexError, lambda: b[1])
        self.assertRaises(IndexError, lambda: b[-1])

    @make_dynamo_test
    def test_from_iterable(self):
        b = self.type2test(range(256))
        self.assertEqual(len(b), 256)
        self.assertEqual(list(b), list(range(256)))

    @make_dynamo_test
    def test_from_tuple(self):
        b = self.type2test(tuple(range(256)))
        self.assertEqual(len(b), 256)
        self.assertEqual(list(b), list(range(256)))

    @make_dynamo_test
    def test_from_list(self):
        b = self.type2test(list(range(256)))
        self.assertEqual(len(b), 256)
        self.assertEqual(list(b), list(range(256)))

    @make_dynamo_test
    def test_from_index(self):
        b = self.type2test([0, 1, 2, 255])
        self.assertEqual(list(b), [0, 1, 2, 255])

    @make_dynamo_test
    def test_from_int(self):
        b = self.type2test(0)
        self.assertEqual(b, self.type2test())
        b = self.type2test(10)
        self.assertEqual(b, self.type2test([0] * 10))

    # -- Error paths for constructor --

    @make_dynamo_test
    def test_constructor_negative_count(self):
        with self.assertRaises(ValueError):
            self.type2test(-1)

    @make_dynamo_test
    def test_constructor_value_out_of_range(self):
        with self.assertRaises(ValueError):
            self.type2test([256])

    @make_dynamo_test
    def test_constructor_string_without_encoding(self):
        with self.assertRaises(TypeError):
            self.type2test("abc")

    @make_dynamo_test
    def test_constructor_encoding_without_string(self):
        self.assertRaises(TypeError, self.type2test, 0, "ascii")
        self.assertRaises(TypeError, self.type2test, b"", "ascii")
        self.assertRaises(TypeError, self.type2test, encoding="ascii")
        self.assertRaises(TypeError, self.type2test, errors="ignore")

    def test_constructor_encoding_non_constant_source(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return bytearray(x, "utf-8")

        with self.assertRaises((TypeError, torch._dynamo.exc.Unsupported)):
            fn(torch.tensor(1))

    def test_constructor_encoding_non_constant_encoding(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(enc):
            return bytearray("hello", enc)

        with self.assertRaises((TypeError, torch._dynamo.exc.Unsupported)):
            fn(torch.tensor(1))

    @make_dynamo_test
    def test_from_iterators_and_sequences(self):
        self.assertEqual(self.type2test({42}), b"*")
        self.assertEqual(self.type2test(iter(range(5))), b"\x00\x01\x02\x03\x04")
        self.assertEqual(
            self.type2test(i for i in range(10) if i % 2), b"\x01\x03\x05\x07\x09"
        )
        self.assertEqual(self.type2test(_SeqWithoutIter()), b"\x0a\x14\x1e")
        self.assertEqual(
            self.type2test(source=(i for i in range(4))), b"\x00\x01\x02\x03"
        )

        it = iter([65, 66])
        self.assertEqual(self.type2test(it), b"AB")
        self.assertEqual(list(it), [])

        mapped = map(ord, "cd")
        self.assertEqual(self.type2test(mapped), b"cd")
        self.assertEqual(list(mapped), [])

    @make_dynamo_test
    def test_from_index_objects_and_errors(self):
        self.assertEqual(self.type2test(Indexable(3)), b"\x00\x00\x00")
        self.assertEqual(self.type2test(_IndexAndIter()), b"\x00\x00\x00")
        self.assertEqual(
            self.type2test([Indexable(), Indexable(1), Indexable(255)]),
            b"\x00\x01\xff",
        )
        self.assertRaises(ValueError, self.type2test, Indexable(-1))
        self.assertRaises(ValueError, self.type2test, [Indexable(-1)])
        self.assertRaises(ValueError, self.type2test, [Indexable(256)])
        self.assertRaises(ZeroDivisionError, self.type2test, _BadInt())
        self.assertRaises(ZeroDivisionError, self.type2test, [_BadInt()])
        self.assertRaises(ValueError, self.type2test, BrokenIterable())
        self.assertRaises(TypeError, self.type2test, Indexable("not an int"))
        self.assertRaises(TypeError, self.type2test, [Indexable("not an int")])
        self.assertRaises(TypeError, self.type2test, [object()])
        self.assertRaises(TypeError, self.type2test, object())

    @make_dynamo_test
    def test_from_iterator_stops_early_and_preserves_remainder(self):
        for it, expected_rest in (
            (iter([1, 256, 3]), [3]),
            (iter((1, 256, 3)), [3]),
            (reversed([3, 256, 1]), [3]),
            ((x for x in [1, 256, 3]), [3]),
        ):
            with self.assertRaises(ValueError):
                self.type2test(it)
            self.assertEqual(list(it), expected_rest)

        with self.assertRaises(ValueError):
            self.type2test(itertools.count())

    @make_dynamo_test
    def test_from_mutating_list_and_copy(self):
        a = []
        a.extend([_ClearOnIndex(a), _ClearOnIndex(a)])
        self.assertEqual(self.type2test(a), b"*")

        orig = self.type2test(b"abc")
        copied = self.type2test(orig)
        copied[0] = ord("z")
        self.assertEqual(orig, b"abc")
        self.assertEqual(copied, b"zbc")

    def test_constructor_dynamic_and_buffer_graph_breaks(self):
        def from_size(t):
            return t + 1, bytearray(t.size(0))

        opt_size = torch.compile(
            from_size, backend="eager", fullgraph=True, dynamic=True
        )
        for n in (3, 5):
            t = torch.ones(n)
            self.assertEqual(opt_size(t), from_size(t))

        def from_gen_symint(t):
            return t + 1, bytearray(x for x in [1, Indexable(t.size(0))])

        opt_gen = torch.compile(from_gen_symint, backend="eager", dynamic=True)
        for n in (3, 5):
            t = torch.ones(n)
            self.assertEqual(opt_gen(t), from_gen_symint(t))

        def from_tensor(t):
            return t + 1, bytearray(t)

        opt_tensor = torch.compile(from_tensor, backend="eager")
        t = torch.tensor(3)
        self.assertEqual(opt_tensor(t), from_tensor(t))

        if sys.version_info >= (3, 12):

            def from_custom_buffer(t):
                return t + 1, bytearray(_CustomBufferAndIter())

            opt_buf = torch.compile(from_custom_buffer, backend="eager")
            t = torch.ones(1)
            self.assertEqual(opt_buf(t), from_custom_buffer(t))

    # -- Comparison --

    @make_dynamo_test
    def test_compare(self):
        b1 = self.type2test([1, 2, 3])
        b2 = self.type2test([1, 2, 3])
        b3 = self.type2test([1, 3])

        self.assertEqual(b1, b2)
        self.assertTrue(b2 != b3)
        self.assertTrue(b1 <= b2)
        self.assertTrue(b1 <= b3)
        self.assertTrue(b1 < b3)
        self.assertTrue(b1 >= b2)
        self.assertTrue(b3 >= b2)
        self.assertTrue(b3 > b2)

        self.assertFalse(b1 != b2)
        self.assertFalse(b2 == b3)
        self.assertFalse(b1 > b2)
        self.assertFalse(b1 > b3)
        self.assertFalse(b1 >= b3)
        self.assertFalse(b1 < b2)
        self.assertFalse(b3 < b2)
        self.assertFalse(b3 <= b2)

    def test_compare_to_bytes(self):
        @torch.compile(backend="eager")
        def fn(ba, other):
            return ba == other, ba < other, ba <= other

        eq, lt, le = fn(bytearray(b"ab"), b"ab")
        self.assertTrue(eq)
        self.assertFalse(lt)
        self.assertTrue(le)

        eq, lt, le = fn(bytearray(b"ab"), b"b")
        self.assertFalse(eq)
        self.assertTrue(lt)
        self.assertTrue(le)

    def test_compare_to_str(self):
        import warnings

        @torch.compile(backend="eager")
        def fn(ba, s):
            return ba == s, ba != s

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BytesWarning)
            eq, ne = fn(bytearray(b"\0a\0b\0c"), "abc")
            self.assertFalse(eq)
            self.assertTrue(ne)

            eq, ne = fn(bytearray(), "")
            self.assertFalse(eq)
            self.assertTrue(ne)

    # -- Sequence ops --

    @make_dynamo_test
    def test_reversed(self):
        input_data = list(map(ord, "Hello"))
        b = self.type2test(input_data)
        output = list(reversed(b))
        input_data.reverse()
        self.assertEqual(output, input_data)

    @make_dynamo_test
    def test_getslice(self):
        b = self.type2test(b"Hello, world")
        self.assertEqual(b[:5], self.type2test(b"Hello"))
        self.assertEqual(b[1:5], self.type2test(b"ello"))
        self.assertEqual(b[5:7], self.type2test(b", "))
        self.assertEqual(b[7:], self.type2test(b"world"))
        self.assertEqual(b[7:12], self.type2test(b"world"))
        self.assertEqual(b[7:100], self.type2test(b"world"))
        self.assertEqual(b[:-7], self.type2test(b"Hello"))
        self.assertEqual(b[-11:-7], self.type2test(b"ello"))
        self.assertEqual(b[-7:-5], self.type2test(b", "))
        self.assertEqual(b[-5:], self.type2test(b"world"))
        self.assertEqual(b[-5:12], self.type2test(b"world"))
        self.assertEqual(b[-5:100], self.type2test(b"world"))
        self.assertEqual(b[-100:5], self.type2test(b"Hello"))

    @make_dynamo_test
    def test_extended_getslice(self):
        L = list(range(20))
        b = self.type2test(L)
        self.assertEqual(b[::2], self.type2test(L[::2]))
        self.assertEqual(b[1::2], self.type2test(L[1::2]))
        self.assertEqual(b[::-1], self.type2test(L[::-1]))
        self.assertEqual(b[3:10:3], self.type2test(L[3:10:3]))
        self.assertEqual(b[-1:-10:-1], self.type2test(L[-1:-10:-1]))
        self.assertEqual(b[0:0:1], self.type2test(L[0:0:1]))

    @make_dynamo_test
    def test_repeat(self):
        b = self.type2test(b"abc")
        self.assertEqual(b * 3, b"abcabcabc")
        self.assertEqual(b * 0, b"")
        self.assertEqual(b * -1, b"")
        self.assertRaises(TypeError, lambda: b * 3.14)
        self.assertRaises(TypeError, lambda: 3.14 * b)

    @make_dynamo_test
    def test_repeat_1char(self):
        self.assertEqual(self.type2test(b"x") * 100, self.type2test([ord("x")] * 100))

    @make_dynamo_test
    def test_contains(self):
        b = self.type2test(b"abc")
        self.assertIn(ord("a"), b)
        self.assertIn(int(ord("a")), b)
        self.assertNotIn(200, b)

    @make_dynamo_test
    def test_concat(self):
        b1 = self.type2test(b"abc")
        b2 = self.type2test(b"def")
        self.assertEqual(b1 + b2, b"abcdef")
        self.assertRaises(TypeError, lambda: b1 + "def")

    @make_dynamo_test
    def test_iter(self):
        b = self.type2test(b"abc")
        result = list(b)
        self.assertEqual(result, [97, 98, 99])

    @make_dynamo_test
    def test_iter_sum(self):
        b = self.type2test(b"abc")
        total = 0
        for byte_val in b:
            total += byte_val
        self.assertEqual(total, 97 + 98 + 99)

    @make_dynamo_test
    def test_truth(self):
        self.assertFalse(bool(self.type2test()))
        self.assertTrue(bool(self.type2test(b"a")))

    @make_dynamo_test
    def test_isinstance(self):
        b = self.type2test(b"abc")
        self.assertIsInstance(b, self.type2test)

    @make_dynamo_test
    def test_len(self):
        b = self.type2test(b"hello")
        self.assertEqual(len(b), 5)
        self.assertEqual(len(self.type2test()), 0)

    @make_dynamo_test
    def test_mod(self):
        b = self.type2test(b"hello, %b!")
        orig = b
        b = b % b"world"
        self.assertEqual(b, self.type2test(b"hello, world!"))
        self.assertEqual(orig, self.type2test(b"hello, %b!"))
        self.assertIs(type(b), self.type2test)

        b = self.type2test(b"%s / 100 = %d%%")
        a = b % (b"seventy-nine", 79)
        self.assertEqual(a, self.type2test(b"seventy-nine / 100 = 79%"))
        self.assertIs(type(a), self.type2test)

    @make_dynamo_test
    def test_inplace_mod(self):
        b = self.type2test(b"%d")
        b %= 5
        self.assertEqual(b, self.type2test(b"5"))

    @make_dynamo_test
    def test_count(self):
        b = self.type2test(b"mississippi")
        self.assertEqual(b.count(b"i"), 4)
        self.assertEqual(b.count(b"i", 6), 2)
        with self.assertRaises(TypeError):
            b.count("i")
        with self.assertRaisesRegex(ValueError, "byte must be in range"):
            b.count(256)
        # CPython 3.13 reformatted arity TypeErrors ("expected ... got ...");
        # 3.11 and 3.12 say "() takes ... (N given)". make_dynamo_test runs the
        # body eagerly before compiling, so accept either form, matching the
        # pattern used in test/cpython/v3_13/test_call.py.
        with self.assertRaisesRegex(
            TypeError,
            r"count\(\) takes at least 1 argument \(0 given\)"
            r"|count expected at least 1 argument, got 0",
        ):
            b.count()
        with self.assertRaisesRegex(
            TypeError,
            r"count\(\) takes at most 3 arguments \(4 given\)"
            r"|count expected at most 3 arguments, got 4",
        ):
            b.count(b"i", None, None, None)

    @make_dynamo_test
    def test_index(self):
        b = self.type2test(b"abcabc")

        self.assertEqual(b.index(b"b"), 1)
        self.assertEqual(b.index(b"b", 2), 4)

        with self.assertRaises(ValueError):
            b.index(b"x")
        with self.assertRaisesRegex(TypeError, "integer or bytes-like object"):
            b.index("b")
        with self.assertRaisesRegex(TypeError, "slice indices"):
            b.index(b"b", "x")

    @make_dynamo_test
    def test_rindex(self):
        b = self.type2test(b"abcabc")

        self.assertEqual(b.rindex(b"b"), 4)
        self.assertEqual(b.rindex(b"b", 0, 4), 1)

        with self.assertRaises(ValueError):
            b.rindex(b"x")
        with self.assertRaisesRegex(TypeError, "integer or bytes-like object"):
            b.rindex("b")

    @make_dynamo_test
    def test_split_rsplit(self):
        b = self.type2test(b"a,,b,c")
        parts = b.split(b",", maxsplit=2)
        self.assertEqual(
            parts,
            [self.type2test(b"a"), self.type2test(), self.type2test(b"b,c")],
        )
        self.assertIs(type(parts[0]), bytearray)
        self.assertEqual(
            b.rsplit(b",", maxsplit=2),
            [self.type2test(b"a,"), self.type2test(b"b"), self.type2test(b"c")],
        )
        self.assertEqual(
            b.split(self.type2test(b","), 1),
            [self.type2test(b"a"), self.type2test(b",b,c")],
        )
        whitespace = self.type2test(b"  a  b  ")
        self.assertEqual(whitespace.split(None, 0), [self.type2test(b"a  b  ")])
        self.assertEqual(whitespace.rsplit(None, 0), [self.type2test(b"  a  b")])
        self.assertRaisesRegex(ValueError, "^empty separator$", b.split, b"")
        self.assertRaisesRegex(
            TypeError, "^a bytes-like object is required, not 'str'$", b.rsplit, ","
        )
        self.assertRaisesRegex(
            OverflowError,
            "^Python int too large to convert to C ssize_t$",
            b.split,
            b",",
            sys.maxsize + 1,
        )
        self.assertRaisesRegex(
            OverflowError,
            "^Python int too large to convert to C ssize_t$",
            b.rsplit,
            b",",
            sys.maxsize + 1,
        )

    def test_input_bytearray_split_rsplit(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.split(b","), ba.rsplit(b",", 1)

        result = fn(bytearray(b"a,b,c"))
        self.assertEqual(
            result,
            (
                [bytearray(b"a"), bytearray(b"b"), bytearray(b"c")],
                [bytearray(b"a,b"), bytearray(b"c")],
            ),
        )
        for parts in result:
            for part in parts:
                self.assertIs(type(part), bytearray)

    def test_input_bytearray_split_rsplit_no_separator(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.split(b","), ba.rsplit(b",")

        ba = bytearray(b"abc")
        result = fn(ba)
        self.assertEqual(result, ([bytearray(b"abc")], [bytearray(b"abc")]))
        for parts in result:
            self.assertIs(type(parts[0]), bytearray)
            self.assertIsNot(parts[0], ba)
        self.assertIsNot(result[0][0], result[1][0])

    def test_input_bytearray_split_rsplit_after_mutation(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            ba += b",d"
            return ba.split(b","), ba.rsplit(b",", 1)

        ba = bytearray(b"a,b")
        self.assertEqual(
            fn(ba),
            (
                [bytearray(b"a"), bytearray(b"b"), bytearray(b"d")],
                [bytearray(b"a,b"), bytearray(b"d")],
            ),
        )
        self.assertEqual(ba, bytearray(b"a,b,d"))

    def test_input_bytearray_split_rsplit_mutate_results(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            results = ba.split(b","), ba.rsplit(b",")
            for parts in results:
                parts[0].append(ord("z"))
                parts[0] += b"y"
            return ba, results

        ba = bytearray(b"a,b")
        returned, results = fn(ba)
        self.assertIs(returned, ba)
        self.assertEqual(ba, bytearray(b"a,b"))
        for parts in results:
            self.assertEqual(parts, [bytearray(b"azy"), bytearray(b"b")])
            for part in parts:
                self.assertIs(type(part), bytearray)

    def test_input_bytearray_split_rsplit_nonconstant_separator(self):
        def fn(x, ba, sep):
            return x + 1, ba.split(sep), ba.rsplit(sep)

        args = torch.ones(1), bytearray(b"a,b,c"), memoryview(b",")
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Dynamo does not know how to trace method `split` of class `bytearray`",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(*args)
        result = torch.compile(fn, backend="eager")(*args)
        self.assertEqual(
            result,
            (
                torch.tensor([2.0]),
                [bytearray(b"a"), bytearray(b"b"), bytearray(b"c")],
                [bytearray(b"a"), bytearray(b"b"), bytearray(b"c")],
            ),
        )
        for parts in result[1:]:
            for part in parts:
                self.assertIs(type(part), bytearray)

    @make_dynamo_test
    def test_join(self):
        sep = bytearray(b",")
        self.assertEqual(sep.join([]), b"")
        self.assertEqual(sep.join([b"a", bytearray(b"b")]), b"a,b")
        self.assertEqual(sep.join((b"a", b"b")), b"a,b")
        self.assertEqual(sep.join(item for item in (b"a", b"b")), b"a,b")

    @make_dynamo_test
    def test_join_errors(self):
        sep = bytearray(b",")
        with self.assertRaisesRegex(TypeError, "can only join an iterable"):
            sep.join(0)
        with self.assertRaisesRegex(
            TypeError, "sequence item 1: expected a bytes-like object, str found"
        ):
            sep.join([b"a", "b"])

        with self.assertRaisesRegex(ValueError, "iter failed"):
            sep.join(BrokenIterable())

    def test_join_nonconstant_item_graph_break(self):
        cnt = CompileCounter()

        @torch.compile(backend=cnt)
        def f(sep, item, x):
            x = x + 1
            return sep.join([item, b"c"]), x * 2

        result = f(bytearray(b"-"), memoryview(b"ab"), torch.ones(1))
        self.assertEqual(result, (b"ab-c", torch.full((1,), 4.0)))
        self.assertEqual(cnt.frame_count, 2)

    def test_join_result_mutated_in_graph(self):
        def f(sep, ba, x):
            out = sep.join([ba, b"c"])
            out += b"!"
            single = sep.join([ba])
            single.append(ord("?"))
            return out, single, x + 1

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        sep, ba = bytearray(b"-"), bytearray(b"ab")
        self.assertEqual(
            compiled(sep, ba, torch.ones(1)),
            f(bytearray(b"-"), bytearray(b"ab"), torch.ones(1)),
        )
        self.assertEqual((sep, ba), (b"-", b"ab"))

    @make_dynamo_test
    def test_hex(self):
        b = self.type2test(b"\x01\x02\xff")
        self.assertEqual(b.hex(), "0102ff")
        self.assertEqual(b.hex(":", 2), "01:02ff")
        self.assertEqual(b.hex("-", -2), "0102-ff")
        with self.assertRaises(OverflowError):
            b.hex("-", 1 << 100)

    @make_dynamo_test
    def test_decode(self):
        b = self.type2test(b"foo\xc3\xa9")
        self.assertEqual(b.decode(), "foo\xe9")
        self.assertEqual(b.decode("utf-8", "strict"), "foo\xe9")

        invalid = self.type2test(b"\xffabc")
        self.assertEqual(invalid.decode(errors="replace"), "\ufffdabc")

    @make_dynamo_test
    def test_upper(self):
        b = self.type2test(b"hello world")
        self.assertEqual(b.upper(), self.type2test(b"HELLO WORLD"))
        # Non-ASCII bytes are unchanged (ASCII-only case mapping)
        b2 = self.type2test(b"\xff\xfeabc")
        self.assertEqual(b2.upper(), self.type2test(b"\xff\xfeABC"))
        self.assertRaises(TypeError, lambda: b.upper(1))

    @make_dynamo_test
    def test_lower(self):
        b = self.type2test(b"HELLO WORLD")
        self.assertEqual(b.lower(), self.type2test(b"hello world"))
        b2 = self.type2test(b"\xff\xfeABC")
        self.assertEqual(b2.lower(), self.type2test(b"\xff\xfeabc"))
        self.assertRaises(TypeError, lambda: b.lower(1))

    @make_dynamo_test
    def test_title(self):
        b = self.type2test(b"hello world")
        self.assertEqual(b.title(), self.type2test(b"Hello World"))
        b2 = self.type2test(b"they're bill's friends")
        self.assertEqual(b2.title(), self.type2test(b"They'Re Bill'S Friends"))
        self.assertRaises(TypeError, lambda: b.title(1))

    @make_dynamo_test
    def test_capitalize(self):
        b = self.type2test(b"hELLO wORLD")
        self.assertEqual(b.capitalize(), self.type2test(b"Hello world"))
        # Non-ASCII bytes are unchanged (ASCII-only case mapping)
        b2 = self.type2test(b"\xffABC")
        self.assertEqual(b2.capitalize(), self.type2test(b"\xffabc"))
        self.assertEqual(self.type2test().capitalize(), self.type2test())
        # The result is a new object and the input is unchanged
        self.assertIsNot(b.capitalize(), b)
        self.assertEqual(b, self.type2test(b"hELLO wORLD"))
        self.assertRaises(TypeError, lambda: b.capitalize(1))

    @make_dynamo_test
    def test_swapcase(self):
        b = self.type2test(b"HeLLo cOmpUteRs")
        self.assertEqual(b.swapcase(), self.type2test(b"hEllO CoMPuTErS"))
        b2 = self.type2test(b"\xff\xfeAbC")
        self.assertEqual(b2.swapcase(), self.type2test(b"\xff\xfeaBc"))
        self.assertEqual(self.type2test().swapcase(), self.type2test())
        self.assertIsNot(b.swapcase(), b)
        self.assertEqual(b, self.type2test(b"HeLLo cOmpUteRs"))
        self.assertRaises(TypeError, lambda: b.swapcase(1))

    def test_input_bytearray_capitalize_swapcase(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.capitalize(), ba.swapcase()

        ba = bytearray(b"hELLO wORLD")
        self.assertEqual(
            fn(ba),
            (bytearray(b"Hello world"), bytearray(b"Hello World")),
        )
        self.assertEqual(ba, bytearray(b"hELLO wORLD"))

    def test_input_bytearray_upper_lower_title(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.upper(), ba.lower(), ba.title()

        self.assertEqual(
            fn(bytearray(b"hello world")),
            (
                bytearray(b"HELLO WORLD"),
                bytearray(b"hello world"),
                bytearray(b"Hello World"),
            ),
        )

    @make_dynamo_test
    def test_isalnum(self):
        self.assertTrue(self.type2test(b"abc123").isalnum())
        self.assertFalse(self.type2test(b"abc 123").isalnum())
        self.assertFalse(self.type2test(b"").isalnum())
        # Classification is ASCII-only
        self.assertFalse(self.type2test(b"abc\xe9").isalnum())
        with self.assertRaisesRegex(
            TypeError, r"isalnum\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b"a").isalnum(1)
        with self.assertRaisesRegex(TypeError, "takes no keyword arguments"):
            self.type2test(b"a").isalnum(x=1)

    @make_dynamo_test
    def test_isalpha(self):
        self.assertTrue(self.type2test(b"abcXYZ").isalpha())
        self.assertFalse(self.type2test(b"abc1").isalpha())
        self.assertFalse(self.type2test(b"").isalpha())
        self.assertFalse(self.type2test(b"\xe9").isalpha())
        with self.assertRaisesRegex(
            TypeError, r"isalpha\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b"a").isalpha(1)

    @make_dynamo_test
    def test_isascii(self):
        self.assertTrue(self.type2test(b"abc \x00\x7f").isascii())
        self.assertFalse(self.type2test(b"abc\x80").isascii())
        # Unlike the other predicates, an empty bytearray is ASCII
        self.assertTrue(self.type2test(b"").isascii())
        with self.assertRaisesRegex(
            TypeError, r"isascii\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b"a").isascii(1)

    @make_dynamo_test
    def test_isdigit(self):
        self.assertTrue(self.type2test(b"0123456789").isdigit())
        self.assertFalse(self.type2test(b"12a").isdigit())
        self.assertFalse(self.type2test(b"").isdigit())
        self.assertFalse(self.type2test(b"\xb2").isdigit())
        with self.assertRaisesRegex(
            TypeError, r"isdigit\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b"1").isdigit(1)

    @make_dynamo_test
    def test_islower(self):
        self.assertTrue(self.type2test(b"abc 1!").islower())
        self.assertFalse(self.type2test(b"aBc").islower())
        # Needs at least one cased character
        self.assertFalse(self.type2test(b"123").islower())
        self.assertFalse(self.type2test(b"").islower())
        with self.assertRaisesRegex(
            TypeError, r"islower\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b"a").islower(1)

    @make_dynamo_test
    def test_isspace(self):
        self.assertTrue(self.type2test(b" \t\n\r\x0b\x0c").isspace())
        self.assertFalse(self.type2test(b" a ").isspace())
        self.assertFalse(self.type2test(b"").isspace())
        self.assertFalse(self.type2test(b"\xa0").isspace())
        with self.assertRaisesRegex(
            TypeError, r"isspace\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b" ").isspace(1)

    @make_dynamo_test
    def test_istitle(self):
        self.assertTrue(self.type2test(b"Hello World").istitle())
        self.assertTrue(self.type2test(b"A1 B2").istitle())
        self.assertFalse(self.type2test(b"Hello world").istitle())
        self.assertFalse(self.type2test(b"HEllo").istitle())
        self.assertFalse(self.type2test(b"").istitle())
        with self.assertRaisesRegex(
            TypeError, r"istitle\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b"A").istitle(1)

    @make_dynamo_test
    def test_isupper(self):
        self.assertTrue(self.type2test(b"ABC 1!").isupper())
        self.assertFalse(self.type2test(b"AbC").isupper())
        self.assertFalse(self.type2test(b"123").isupper())
        self.assertFalse(self.type2test(b"").isupper())
        with self.assertRaisesRegex(
            TypeError, r"isupper\(\) takes no arguments \(1 given\)"
        ):
            self.type2test(b"A").isupper(1)

    def test_input_bytearray_is_methods(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return (
                ba.isalnum(),
                ba.isalpha(),
                ba.isascii(),
                ba.isdigit(),
                ba.islower(),
                ba.isspace(),
                ba.istitle(),
                ba.isupper(),
            )

        for data in (b"Hello", b"abc123", b"   ", b"", b"\xff"):
            ba = bytearray(data)
            expected = (
                ba.isalnum(),
                ba.isalpha(),
                ba.isascii(),
                ba.isdigit(),
                ba.islower(),
                ba.isspace(),
                ba.istitle(),
                ba.isupper(),
            )
            self.assertEqual(fn(ba), expected)
            self.assertEqual(ba, bytearray(data))

    def test_bytearray_is_methods_after_mutation(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            ba = bytearray(b"abc")
            before = ba.isdigit()
            ba[:] = b"123"
            return before, ba.isdigit()

        self.assertEqual(fn(), (False, True))

    def test_find(self):
        b = self.type2test(b"mississippi")
        self.assertEqual(b.find(b"i"), 1)
        self.assertEqual(b.find(b"i", 5), 7)
        self.assertEqual(b.find(b"i", 5, 8), 7)
        self.assertEqual(b.find(b"is"), 1)
        self.assertEqual(b.find(b"pi"), 9)
        self.assertEqual(b.find(b"z"), -1)
        self.assertEqual(b.find(self.type2test(b"ss")), 2)
        self.assertEqual(b.find(b"i", -3), 10)
        with self.assertRaises(TypeError):
            b.find("i")
        with self.assertRaises(TypeError):
            b.find(b"i", "1")
        with self.assertRaisesRegex(ValueError, "byte must be in range"):
            b.find(-1)
        with self.assertRaisesRegex(ValueError, "byte must be in range"):
            b.find(256)
        with self.assertRaisesRegex(
            TypeError,
            r"find\(\) takes at least 1 argument \(0 given\)"
            r"|find expected at least 1 argument, got 0",
        ):
            b.find()
        with self.assertRaisesRegex(
            TypeError,
            r"find\(\) takes at most 3 arguments \(4 given\)"
            r"|find expected at most 3 arguments, got 4",
        ):
            b.find(b"i", None, None, None)

    def test_rfind(self):
        b = self.type2test(b"mississippi")
        self.assertEqual(b.rfind(b"i"), 10)
        self.assertEqual(b.rfind(b"i", 0, 6), 4)
        self.assertEqual(b.rfind(b"i", 0, 4), 1)
        self.assertEqual(b.rfind(b"is"), 4)
        self.assertEqual(b.rfind(b"z"), -1)
        self.assertEqual(b.rfind(b"i", 0, 9), 7)
        with self.assertRaises(TypeError):
            b.rfind("i")
        with self.assertRaisesRegex(ValueError, "byte must be in range"):
            b.rfind(256)
        with self.assertRaisesRegex(
            TypeError,
            r"rfind\(\) takes at least 1 argument \(0 given\)"
            r"|rfind expected at least 1 argument, got 0",
        ):
            b.rfind()
        with self.assertRaisesRegex(
            TypeError,
            r"rfind\(\) takes at most 3 arguments \(4 given\)"
            r"|rfind expected at most 3 arguments, got 4",
        ):
            b.rfind(b"i", None, None, None)

    @make_dynamo_test
    def test_startswith(self):
        b = self.type2test(b"hello")
        self.assertFalse(self.type2test().startswith(b"anything"))
        self.assertTrue(b.startswith(b"hello"))
        self.assertTrue(b.startswith(b"hell"))
        self.assertFalse(b.startswith(b"hello!"))
        self.assertFalse(b.startswith(b"ha"))
        self.assertTrue(b.startswith(self.type2test(b"he")))
        self.assertTrue(b.startswith((b"x", b"he")))
        self.assertFalse(b.startswith((b"x", b"y")))
        self.assertTrue(b.startswith(b"ll", 2))
        self.assertFalse(b.startswith(b"llo", 2, 4))
        self.assertTrue(b.startswith(b"lo", -2))
        self.assertTrue(b.startswith(b"", 5))
        self.assertFalse(b.startswith(b"", 6))
        self.assertEqual(b, b"hello")
        with self.assertRaisesRegex(TypeError, "bytes or a tuple of bytes"):
            b.startswith([b"h"])
        with self.assertRaisesRegex(TypeError, "bytes or a tuple of bytes"):
            b.startswith("h")
        with self.assertRaisesRegex(
            TypeError,
            r"startswith\(\) takes at least 1 argument \(0 given\)"
            r"|startswith expected at least 1 argument, got 0",
        ):
            b.startswith()

    @make_dynamo_test
    def test_endswith(self):
        b = self.type2test(b"hello")
        self.assertFalse(self.type2test().endswith(b"anything"))
        self.assertTrue(b.endswith(b"hello"))
        self.assertTrue(b.endswith(b"llo"))
        self.assertFalse(b.endswith(b"whello"))
        self.assertFalse(b.endswith(b"no"))
        self.assertTrue(b.endswith(self.type2test(b"lo")))
        self.assertTrue(b.endswith((b"x", b"lo")))
        self.assertFalse(b.endswith((b"x", b"y")))
        self.assertTrue(b.endswith(b"ll", 0, 4))
        self.assertFalse(b.endswith(b"lo", 0, -1))
        self.assertTrue(b.endswith(b"he", -5, 2))
        self.assertEqual(b, b"hello")
        with self.assertRaisesRegex(TypeError, "bytes or a tuple of bytes"):
            b.endswith([b"o"])
        with self.assertRaisesRegex(
            TypeError,
            r"endswith\(\) takes at most 3 arguments \(4 given\)"
            r"|endswith expected at most 3 arguments, got 4",
        ):
            b.endswith(b"o", None, None, None)

    def test_input_bytearray_startswith_endswith(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba, x):
            return ba.startswith(b"ab"), ba.endswith((b"z", b"bc")), x + 1

        x = torch.ones(1)
        self.assertEqual(fn(bytearray(b"abc"), x), (True, True, x + 1))
        self.assertEqual(fn(bytearray(b"xyz"), x), (False, True, x + 1))
        self.assertEqual(fn(bytearray(b"cab"), x), (False, False, x + 1))

    @make_dynamo_test
    def test_splitlines(self):
        b = self.type2test(b"a\r\nb\nc\rd")
        self.assertEqual(
            b.splitlines(),
            [
                self.type2test(b"a"),
                self.type2test(b"b"),
                self.type2test(b"c"),
                self.type2test(b"d"),
            ],
        )
        lines = b.splitlines(keepends=True)
        self.assertEqual(
            lines,
            [
                self.type2test(b"a\r\n"),
                self.type2test(b"b\n"),
                self.type2test(b"c\r"),
                self.type2test(b"d"),
            ],
        )
        for line in lines:
            self.assertIs(type(line), bytearray)

    @make_dynamo_test
    def test_partition_and_rpartition(self):
        b = self.type2test(b"a-b-c")
        self.assertEqual(
            b.partition(b"-"),
            (self.type2test(b"a"), self.type2test(b"-"), self.type2test(b"b-c")),
        )
        result = b.rpartition(b"-")
        self.assertEqual(
            result,
            (self.type2test(b"a-b"), self.type2test(b"-"), self.type2test(b"c")),
        )
        for part in result:
            self.assertIs(type(part), bytearray)
        self.assertEqual(
            self.type2test(b"abc").partition(b"-"),
            (self.type2test(b"abc"), self.type2test(), self.type2test()),
        )
        self.assertEqual(
            self.type2test(b"abc").rpartition(b"-"),
            (self.type2test(), self.type2test(), self.type2test(b"abc")),
        )

    @make_dynamo_test
    def test_partition_empty_separator_and_keyword(self):
        b = self.type2test(b"abc")
        for method in (b.partition, b.rpartition):
            with self.assertRaisesRegex(ValueError, "empty separator"):
                method(b"")
            with self.assertRaisesRegex(TypeError, "takes no keyword arguments"):
                method(sep=b"-")

    def test_input_bytearray_hex_decode(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.hex(), ba.decode("latin-1")

        self.assertEqual(
            fn(bytearray(b"abc")),
            ("616263", "abc"),
        )
        self.assertEqual(
            fn(bytearray(b"\xff\x00")),
            ("ff00", "\xff\x00"),
        )

    def test_input_bytearray_find_rfind(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.find(b"b"), ba.find(b"z"), ba.rfind(b"b")

        self.assertEqual(fn(bytearray(b"abcabc")), (1, -1, 4))
        self.assertEqual(fn(bytearray(b"xyz")), (-1, 2, -1))

    def test_input_bytearray_find_rfind_dynamic_start(self):
        # Non-constant start (SymInt) must take the non-const fallback: Dynamo
        # declines tracing bytearray.find/rfind and graph-breaks cleanly instead
        # of inlining the C method descriptor (internal AttributeError).
        @torch.compile(backend="eager", dynamic=True)
        def fn(ba, n):
            return ba.find(b"i", n), ba.rfind(b"i", n)

        self.assertEqual(fn(bytearray(b"mississippi"), 5), (7, 10))
        self.assertEqual(fn(bytearray(b"mississippi"), -3), (10, 10))

        # The values above would also hold if n were specialized to a constant,
        # so pin the fallback down: under fullgraph the non-constant start must
        # raise Unsupported instead of tracing. Check each method separately,
        # since tracing stops at the first graph break.
        for name in ("find", "rfind", "count"):

            @torch.compile(backend="eager", fullgraph=True, dynamic=True)
            def fn_fullgraph(ba, n, name=name):
                return getattr(ba, name)(b"i", n)

            with self.assertRaises(torch._dynamo.exc.Unsupported):
                fn_fullgraph(bytearray(b"mississippi"), 5)

    def test_input_bytearray_splitlines_partition_rpartition(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.splitlines(keepends=True), ba.partition(b"-"), ba.rpartition(b"-")

        result = fn(self.type2test(b"a-b\nc-d"))
        self.assertEqual(
            result,
            (
                [bytearray(b"a-b\n"), bytearray(b"c-d")],
                (bytearray(b"a"), bytearray(b"-"), bytearray(b"b\nc-d")),
                (bytearray(b"a-b\nc"), bytearray(b"-"), bytearray(b"d")),
            ),
        )
        for parts in result:
            for part in parts:
                self.assertIs(type(part), bytearray)

    @parametrize("method", ["splitlines", "partition", "rpartition"])
    @parametrize("data", [b"abc", b""])
    def test_input_bytearray_splitlines_partition_rpartition_no_separator(
        self, method, data
    ):
        args = () if method == "splitlines" else (b"-",)

        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return getattr(ba, method)(*args)

        ba = self.type2test(data)
        result = fn(ba)
        self.assertEqual(result, getattr(ba, method)(*args))
        self.assertIs(type(result), list if method == "splitlines" else tuple)
        for i, part in enumerate(result):
            self.assertIs(type(part), bytearray)
            self.assertIsNot(part, ba)
            for other in result[:i]:
                self.assertIsNot(part, other)

    @parametrize("method", ["splitlines", "partition", "rpartition"])
    def test_input_bytearray_splitlines_partition_rpartition_after_mutation(
        self, method
    ):
        args = () if method == "splitlines" else (b"-",)

        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            ba += b"-c\nd"
            return getattr(ba, method)(*args)

        ba = self.type2test(b"a-b")
        expected = self.type2test(b"a-b-c\nd")
        self.assertEqual(fn(ba), getattr(expected, method)(*args))
        self.assertEqual(ba, expected)

    @parametrize("method", ["splitlines", "partition", "rpartition"])
    def test_input_bytearray_splitlines_partition_rpartition_mutate_results(
        self, method
    ):
        args = () if method == "splitlines" else (b"-",)

        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            result = getattr(ba, method)(*args)
            part = result[0]
            part.append(ord("z"))
            part += b"y"
            return ba, result

        for _ in range(2):
            ba = self.type2test(b"abc")
            expected = getattr(ba, method)(*args)
            expected[0].extend(b"zy")
            returned, result = fn(ba)
            self.assertIs(returned, ba)
            self.assertEqual(ba, self.type2test(b"abc"))
            self.assertEqual(result, expected)
            for part in result:
                self.assertIs(type(part), bytearray)

    def test_input_bytearray_splitlines_partition_rpartition_nonconstant_args(self):
        def splitlines(x, ba, keepends):
            return x + 1, ba.splitlines(keepends=keepends)

        def partition(x, ba, sep):
            return x + 1, ba.partition(sep)

        def rpartition(x, ba, sep):
            return x + 1, ba.rpartition(sep)

        x = torch.ones(1)
        ba = self.type2test(b"a-b\nc-d")
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Dynamo does not know how to trace method `splitlines` of class `bytearray`",
        ):
            torch.compile(splitlines, backend="eager", fullgraph=True)(
                x, ba, torch.tensor(True)
            )
        self.assertEqual(
            torch.compile(splitlines, backend="eager")(x, ba, torch.tensor(True)),
            (torch.tensor([2.0]), [bytearray(b"a-b\n"), bytearray(b"c-d")]),
        )

        for method, expected in (
            (partition, (bytearray(b"a"), bytearray(b"-"), bytearray(b"b\nc-d"))),
            (rpartition, (bytearray(b"a-b\nc"), bytearray(b"-"), bytearray(b"d"))),
        ):
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                f"Dynamo does not know how to trace method `{method.__name__}` of class `bytearray`",
            ):
                torch.compile(method, backend="eager", fullgraph=True)(
                    x, ba, memoryview(b"-")
                )
            self.assertEqual(
                torch.compile(method, backend="eager")(x, ba, memoryview(b"-")),
                (torch.tensor([2.0]), expected),
            )

    def test_inplace_concat_arg_mutation(self):
        # Regression: missing sq_inplace_concat fell back to constant-folding
        # operator.iadd on the live bytearray, then skip-to-eager ran += again.
        @torch.compile(backend="eager")
        def f(ba, x):
            y = x + 1
            ba += b"z"
            return bytes(ba), y

        b = bytearray(b"ab")
        out_bytes, out_y = f(b, torch.ones(1))
        self.assertEqual(out_bytes, b"abz")
        self.assertEqual(bytes(b), b"abz")
        self.assertEqual(out_y, torch.ones(1) + 1)

    @make_dynamo_test
    def test_inplace_concat(self):
        b = self.type2test(b"ab")
        b += b"z"
        self.assertEqual(b, self.type2test(b"abz"))
        b += self.type2test(b"cd")
        self.assertEqual(b, self.type2test(b"abzcd"))

    def test_inplace_repeat_arg_mutation(self):
        # Same class of bug as += : missing sq_inplace_repeat rebinds a local
        # copy and never updates the caller's bytearray.
        @torch.compile(backend="eager", fullgraph=True)
        def f(ba, x):
            ba *= 2
            return len(ba), x + 1

        b = bytearray(b"ab")
        out_len, out_y = f(b, torch.ones(1))
        self.assertEqual(out_len, 4)
        self.assertEqual(bytes(b), b"abab")
        self.assertEqual(out_y, torch.ones(1) + 1)

    @make_dynamo_test
    def test_inplace_repeat(self):
        b = self.type2test(b"ab")
        b *= 2
        self.assertEqual(b, self.type2test(b"abab"))
        b *= 0
        self.assertEqual(b, self.type2test())

    @make_dynamo_test
    def test_append(self):
        b = self.type2test(b"hell")
        b.append(ord("o"))
        self.assertEqual(b, b"hello")
        self.assertEqual(b.append(100), None)
        b.append(Indexable(ord("A")))
        self.assertEqual(b, b"hellodA")
        self.assertRaises(TypeError, lambda: b.append(b"o"))
        self.assertRaises(ValueError, lambda: b.append(256))
        self.assertRaises(ValueError, lambda: b.append(-1))
        self.assertEqual(b, b"hellodA")

    @make_dynamo_test
    def test_extend(self):
        a = self.type2test(b"hello")
        a.extend(a)
        self.assertEqual(a, b"hellohello")
        a = self.type2test()
        a.extend(map(int, b"ab"))
        a.extend(int(x) for x in b"cd")
        a.extend([101, Indexable(102)])
        self.assertEqual(a, b"abcdef")
        self.assertRaises(ValueError, a.extend, [0, 1, 2, 256])
        self.assertRaises(ValueError, a.extend, map(int, "X"))
        self.assertEqual(a, b"abcdef")
        self.assertRaises(TypeError, a.extend, "def")
        with self.assertRaisesRegex(TypeError, "can't extend bytearray with float"):
            a.extend(1.0)

    def test_extend_consumes_iterator(self):
        def f(ba):
            it = iter([1, 2])
            ba.extend(it)
            return next(it, "done")

        b, expected = bytearray(b"a"), bytearray(b"a")
        out = torch.compile(f, backend="eager", fullgraph=True)(b)
        self.assertEqual(out, f(expected))
        self.assertEqual(b, expected)

    def test_extend_stops_at_first_out_of_range_byte(self):
        def f(ba):
            seen = []

            def gen():
                for x in (1, 300, 2):
                    seen.append(x)
                    yield x
                raise RuntimeError("drained past the bad byte")

            try:
                ba.extend(gen())
            except ValueError as e:
                return str(e), seen
            return None, seen

        self.assertEqual(
            torch.compile(f, backend="eager", fullgraph=True)(bytearray()),
            f(bytearray()),
        )

    def test_extend_leaves_iterator_tail_after_bad_byte(self):
        def f(x):
            y = x + 1
            it = iter([1, 300, 2])
            dst = bytearray()
            try:
                dst.extend(it)
            except ValueError:
                pass
            return y, next(it, "done"), dst

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(f, backend="eager", fullgraph=True)(x)[1:], f(x)[1:]
        )

    def test_extend_sees_list_growth_during_index(self):
        class Grow:
            def __init__(self, items):
                self.items = items

            def __index__(self):
                if len(self.items) < 3:
                    self.items.append(7)
                return 1

        def f(x):
            y = x + 1
            items = []
            items.append(Grow(items))
            dst = bytearray()
            dst.extend(items)
            return y, dst

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(f, backend="eager", fullgraph=True)(x)[1], f(x)[1]
        )

    def test_extend_bytes_subclass_reads_the_buffer(self):
        # CPython reads the buffer before it looks at __iter__.
        class Raw(bytes):
            def __iter__(self):
                return iter((9,))

        class RawArray(bytearray):
            def __iter__(self):
                return iter((9,))

            def __len__(self):
                return 1

        def f(x, value):
            y = x + 1
            dst = bytearray(b"q")
            dst.extend(value)
            return y, dst

        x = torch.ones(1)
        for value in (Raw(b"ab"), RawArray(b"ab")):
            self.assertEqual(
                torch.compile(f, backend="eager")(x, value)[1], f(x, value)[1]
            )

    def test_extend_asks_for_a_length_hint_first(self):
        class Items:
            def __iter__(self):
                return iter((1,))

            def __length_hint__(self):
                raise ValueError("hint failed")

        def f(x, items):
            y = x + 1
            dst = bytearray()
            try:
                dst.extend(items)
            except ValueError as e:
                return y, str(e)
            return y, dst

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(f, backend="eager", fullgraph=True)(x, Items())[1],
            f(x, Items())[1],
        )

    @make_dynamo_test
    def test_replace(self):
        b = self.type2test(b"mississippi")
        self.assertEqual(b.replace(b"i", b"a"), b"massassappa")
        self.assertEqual(b.replace(b"ss", b"x"), b"mixixippi")
        self.assertEqual(b.replace(b"i", b"a", 2), b"massassippi")
        self.assertEqual(b.replace(b"i", b"a", 0), b"mississippi")
        self.assertEqual(b.replace(b"i", b"a", -1), b"massassappa")
        self.assertEqual(b.replace(b"", b"-"), b"-m-i-s-s-i-s-s-i-p-p-i-")
        self.assertEqual(b.replace(b"x", b"y"), b"mississippi")
        self.assertEqual(b.replace(bytearray(b"ss"), b"x"), b"mixixippi")
        self.assertEqual(b, b"mississippi")
        self.assertIsInstance(b.replace(b"i", b"a"), self.type2test)

    @make_dynamo_test
    def test_replace_errors(self):
        b = self.type2test(b"a b")
        with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
            b.replace(32, b"")
        with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
            b.replace(b"a", 32)
        with self.assertRaisesRegex(
            TypeError, "'bytes' object cannot be interpreted as an integer"
        ):
            b.replace(b"a", b"b", b"0")

    @make_dynamo_test
    def test_removeprefix(self):
        b = self.type2test(b"spamspamspam")
        self.assertEqual(b.removeprefix(b"spam"), b"spamspam")
        self.assertEqual(b.removeprefix(b"spamspamspam"), b"")
        self.assertEqual(b.removeprefix(b"python"), b"spamspamspam")
        self.assertEqual(b.removeprefix(b"spider"), b"spamspamspam")
        self.assertEqual(b.removeprefix(b""), b"spamspamspam")
        self.assertEqual(b.removeprefix(bytearray(b"spam")), b"spamspam")
        self.assertEqual(self.type2test(b"").removeprefix(b"a"), b"")
        # Non-ASCII bytes are matched byte for byte
        self.assertEqual(self.type2test(b"\xffabc").removeprefix(b"\xff"), b"abc")
        self.assertEqual(b, b"spamspamspam")

    @make_dynamo_test
    def test_removesuffix(self):
        b = self.type2test(b"spamspamspam")
        self.assertEqual(b.removesuffix(b"spam"), b"spamspam")
        self.assertEqual(b.removesuffix(b"spamspamspam"), b"")
        self.assertEqual(b.removesuffix(b"python"), b"spamspamspam")
        self.assertEqual(b.removesuffix(b"blam"), b"spamspamspam")
        self.assertEqual(b.removesuffix(b""), b"spamspamspam")
        self.assertEqual(b.removesuffix(bytearray(b"spam")), b"spamspam")
        self.assertEqual(self.type2test(b"").removesuffix(b"a"), b"")
        self.assertEqual(self.type2test(b"abc\xff").removesuffix(b"\xff"), b"abc")
        self.assertEqual(b, b"spamspamspam")

    @make_dynamo_test
    def test_removeprefix_removesuffix_new_object(self):
        # Even when nothing is removed, the result is a new bytearray
        b = self.type2test(b"abc")
        for result in (b.removeprefix(b"x"), b.removesuffix(b"x")):
            self.assertIsInstance(result, self.type2test)
            self.assertIsNot(result, b)
            self.assertEqual(result, b"abc")

    @make_dynamo_test
    def test_removeprefix_removesuffix_errors(self):
        b = self.type2test(b"hello")
        for name in ("removeprefix", "removesuffix"):
            method = getattr(b, name)
            with self.assertRaisesRegex(
                TypeError, r"takes exactly one argument \(0 given\)"
            ):
                method()
            with self.assertRaisesRegex(
                TypeError, r"takes exactly one argument \(2 given\)"
            ):
                method(b"he", b"l")
            with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
                method("he")
            with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
                method(42)
            with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
                method((b"he", b"l"))

    def test_input_bytearray_removeprefix_removesuffix(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.removeprefix(b"he"), ba.removesuffix(b"llo")

        ba = bytearray(b"hello")
        prefix_result, suffix_result = fn(ba)
        self.assertIs(type(prefix_result), bytearray)
        self.assertIs(type(suffix_result), bytearray)
        self.assertEqual(prefix_result, bytearray(b"llo"))
        self.assertEqual(suffix_result, bytearray(b"he"))
        self.assertEqual(ba, bytearray(b"hello"))

    @parametrize("name", ["removeprefix", "removesuffix"])
    def test_input_bytearray_removeprefix_removesuffix_mutate_result(self, name):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            out = getattr(ba, name)(b"x")
            out[0] = ord("j")
            return out

        ba = bytearray(b"hello")
        out = fn(ba)
        self.assertIs(type(out), bytearray)
        self.assertEqual(out, bytearray(b"jello"))
        self.assertEqual(ba, bytearray(b"hello"))

    @parametrize("buffer_type", [bytes, bytearray])
    def test_maketrans(self, buffer_type):
        def f(x, source, target):
            return x + bytearray.maketrans(source, target)[ord("a")]

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.tensor(1)
        source, target = buffer_type(b"a"), buffer_type(b"z")
        self.assertEqual(compiled(x, source, target), f(x, source, target))

    @make_dynamo_test
    def test_maketrans_invalid_length(self):
        with self.assertRaises(ValueError):
            bytearray.maketrans(b"a", b"xy")

    @make_dynamo_test
    def test_fromhex(self):
        b = bytearray([0x1A, 0x2B, 0x30])
        self.assertEqual(bytearray.fromhex(""), bytearray())
        self.assertEqual(bytearray.fromhex("1a2B30"), b)
        self.assertEqual(bytearray.fromhex("  1A 2B  30   "), b)
        self.assertEqual(bytearray.fromhex(" 1A\n2B\t30\v"), b)
        self.assertIs(type(bytearray.fromhex("00")), bytearray)
        with self.assertRaisesRegex(TypeError, "takes exactly one argument"):
            bytearray.fromhex()
        with self.assertRaisesRegex(TypeError, "must be str"):
            bytearray.fromhex(1)
        if sys.version_info >= (3, 14):
            # gh-129349: 3.14 accepts ASCII bytes-like input.
            self.assertEqual(bytearray.fromhex(b"1B"), bytearray(b"\x1b"))
        else:
            with self.assertRaisesRegex(TypeError, "must be str, not bytes"):
                bytearray.fromhex(b"1B")
        with self.assertRaisesRegex(ValueError, "at position 3"):
            bytearray.fromhex("12 x4 56")
        # The message for an odd digit count differs between 3.13 and 3.14.
        with self.assertRaisesRegex(ValueError, r"fromhex\(\) arg"):
            bytearray.fromhex("a")

    def test_fromhex_result_is_mutable(self):
        def f(s, x):
            b = bytearray.fromhex(s)
            b.append(0xFF)
            b[0] = 0
            return b, x + 1

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for s in ("1a2b", "ff 00 10"):
            self.assertEqual(compiled(s, x), f(s, x))

    @make_dynamo_test
    def test_translate(self):
        b = self.type2test(b"hello")
        self.assertEqual(b.translate(_rosetta), b"helle")
        self.assertEqual(b.translate(_rosetta, b"l"), b"hee")
        self.assertEqual(b.translate(_rosetta, delete=b"l"), b"hee")
        self.assertEqual(b.translate(None, b"e"), b"hllo")
        self.assertEqual(b, b"hello")
        self.assertIsInstance(b.translate(_rosetta), self.type2test)
        with self.assertRaisesRegex(
            ValueError, "translation table must be 256 characters long"
        ):
            b.translate(bytes(range(255)))
        with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
            b.translate(_rosetta, 1)
        with self.assertRaisesRegex(
            TypeError, r"translate\(\) takes at least 1 positional argument \(0 given\)"
        ):
            b.translate()
        with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
            b.translate(None, None)

    def test_replace_translate_returns_new_bytearrays(self):
        def f(ba, table, x):
            return ba.replace(b"a", b"z"), ba.translate(table), x + 1

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        table = bytearray(range(256))
        ba = bytearray(b"ab")
        result = compiled(ba, table, torch.ones(1))
        self.assertEqual(result, f(bytearray(b"ab"), table, torch.ones(1)))
        self.assertIsNot(result[0], ba)
        self.assertIsNot(result[1], ba)
        self.assertIsNot(result[0], result[1])
        result[0][0] = ord("q")
        self.assertEqual(ba, b"ab")
        self.assertEqual(result[1], b"ab")

    def test_replace_translate_nonconstant_buffer_graph_break(self):
        class BytesSubclass(bytes):
            pass

        def replace(ba, arg):
            return ba.replace(arg, b"z")

        def translate(ba, arg):
            return ba.translate(arg)

        for fn, arg in ((replace, b"a"), (translate, _rosetta)):
            name = fn.__name__
            with self.subTest(method=name):
                args = bytearray(b"ab"), BytesSubclass(arg)
                torch._dynamo.reset()
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported,
                    f"Dynamo does not know how to trace method `{name}` of class `bytearray`",
                ):
                    torch.compile(fn, backend="eager", fullgraph=True)(*args)
                self.assertEqual(torch.compile(fn, backend="eager")(*args), fn(*args))

    def test_input_bytearray_replace_translate(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba, table):
            return ba.replace(b"a", b"z"), ba.translate(table, b"b")

        self.assertEqual(
            fn(bytearray(b"ab"), bytearray(range(256))),
            (bytearray(b"zb"), bytearray(b"a")),
        )

    @make_dynamo_test
    def test_center(self):
        b = self.type2test(b"abc")
        for fill_type in (bytes, bytearray):
            self.assertEqual(b.center(7, fill_type(b"-")), b"--abc--")
        self.assertEqual(b.center(6), b" abc  ")
        self.assertEqual(b.center(2), b"abc")
        self.assertEqual(b, b"abc")
        self.assertIsInstance(b.center(7), self.type2test)

    @make_dynamo_test
    def test_ljust(self):
        b = self.type2test(b"abc")
        for fill_type in (bytes, bytearray):
            self.assertEqual(b.ljust(7, fill_type(b"-")), b"abc----")
        self.assertEqual(b.ljust(6), b"abc   ")
        self.assertEqual(b.ljust(2), b"abc")
        self.assertEqual(b, b"abc")
        self.assertIsInstance(b.ljust(7), self.type2test)

    @make_dynamo_test
    def test_rjust(self):
        b = self.type2test(b"abc")
        for fill_type in (bytes, bytearray):
            self.assertEqual(b.rjust(7, fill_type(b"-")), b"----abc")
        self.assertEqual(b.rjust(6), b"   abc")
        self.assertEqual(b.rjust(2), b"abc")
        self.assertEqual(b, b"abc")
        self.assertIsInstance(b.rjust(7), self.type2test)

    @make_dynamo_test
    def test_xjust_errors(self):
        b = self.type2test(b"abc")
        with self.assertRaisesRegex(TypeError, "must be a byte string of length 1"):
            b.center(7, 32)
        with self.assertRaisesRegex(TypeError, "must be a byte string of length 1"):
            b.ljust(7, 32)
        with self.assertRaisesRegex(TypeError, "must be a byte string of length 1"):
            b.rjust(7, 32)
        with self.assertRaisesRegex(TypeError, "must be a byte string of length 1"):
            b.center(7, b"--")
        with self.assertRaisesRegex(TypeError, "cannot be interpreted as an integer"):
            b.ljust("7")
        with self.assertRaisesRegex(TypeError, "expected at least 1 argument, got 0"):
            b.rjust()

    def test_xjust_returns_new_bytearrays(self):
        def f(ba, x):
            return ba.center(2), ba.ljust(2), ba.rjust(2), x + 1

        ba = bytearray(b"abc")
        result = torch.compile(f, backend="eager", fullgraph=True)(ba, torch.ones(1))
        self.assertEqual(result, f(bytearray(b"abc"), torch.ones(1)))
        padded = result[:3]
        for i, p in enumerate(padded):
            self.assertIsNot(p, ba)
            p[0] = ord("x") + i
        self.assertEqual(padded, (b"xbc", b"ybc", b"zbc"))
        self.assertEqual(ba, b"abc")

    @parametrize("method", ["center", "ljust", "rjust"])
    def test_xjust_nonconstant_fill_graph_break(self, method):
        class BytesSubclass(bytes):
            pass

        def fn(ba, fill):
            return getattr(ba, method)(7, fill)

        args = bytearray(b"abc"), BytesSubclass(b"-")
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            f"Dynamo does not know how to trace method `{method}` of class `bytearray`",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(*args)
        self.assertEqual(torch.compile(fn, backend="eager")(*args), fn(*args))

    def test_input_bytearray_center_ljust_rjust(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba, fill):
            return ba.center(5, fill), ba.ljust(5, fill), ba.rjust(5, fill)

        self.assertEqual(
            fn(bytearray(b"abc"), bytearray(b"*")),
            (bytearray(b"*abc*"), bytearray(b"abc**"), bytearray(b"**abc")),
        )

    @make_dynamo_test
    def test_zfill(self):
        b = self.type2test(b"-12")
        self.assertEqual(b.zfill(5), b"-0012")
        self.assertEqual(self.type2test(b"+12").zfill(5), b"+0012")
        self.assertEqual(self.type2test(b"12").zfill(4), b"0012")
        self.assertEqual(self.type2test(b"").zfill(3), b"000")
        self.assertEqual(b.zfill(2), b"-12")
        self.assertEqual(b, b"-12")
        self.assertIsInstance(b.zfill(5), self.type2test)

    @make_dynamo_test
    def test_expandtabs(self):
        b = self.type2test(b"ab\tc\r\td\n\te")
        self.assertEqual(b.expandtabs(), b"ab      c\r        d\n        e")
        self.assertEqual(b.expandtabs(4), b"ab  c\r    d\n    e")
        self.assertEqual(b.expandtabs(tabsize=1), b"ab c\r d\n e")
        self.assertEqual(b.expandtabs(0), b"abc\rd\ne")
        self.assertEqual(b, b"ab\tc\r\td\n\te")
        self.assertIsInstance(b.expandtabs(), self.type2test)

    @make_dynamo_test
    def test_zfill_expandtabs_errors(self):
        b = self.type2test(b"abc")
        with self.assertRaisesRegex(TypeError, "takes exactly one argument"):
            b.zfill()
        with self.assertRaisesRegex(TypeError, "cannot be interpreted as an integer"):
            b.zfill("7")
        with self.assertRaisesRegex(TypeError, "takes at most 1 argument"):
            b.expandtabs(4, 4)
        with self.assertRaisesRegex(TypeError, "cannot be interpreted as an integer"):
            b.expandtabs(4.0)
        with self.assertRaises(OverflowError):
            b.zfill(2**63)

    @make_dynamo_test
    def test_strip_whitespace(self):
        b = self.type2test(b"   hello   ")
        self.assertEqual(b.strip(), b"hello")
        self.assertEqual(b.lstrip(), b"hello   ")
        self.assertEqual(b.rstrip(), b"   hello")
        self.assertEqual(b, b"   hello   ")
        # All six ASCII whitespace bytes are stripped
        ws = self.type2test(b" \t\n\r\x0b\x0cabc \t\n\r\x0b\x0c")
        self.assertEqual(ws.strip(), b"abc")
        self.assertEqual(ws.lstrip(), b"abc \t\n\r\x0b\x0c")
        self.assertEqual(ws.rstrip(), b" \t\n\r\x0b\x0cabc")
        # None means whitespace, same as no argument
        self.assertEqual(b.strip(None), b"hello")
        self.assertEqual(b.lstrip(None), b"hello   ")
        self.assertEqual(b.rstrip(None), b"   hello")
        # Non-ASCII bytes such as \xa0 are not whitespace
        self.assertEqual(self.type2test(b"\xa0a\xa0").strip(), b"\xa0a\xa0")
        self.assertEqual(self.type2test(b"").strip(), b"")

    @make_dynamo_test
    def test_strip_chars(self):
        b = self.type2test(b"xyzzyhelloxyzzy")
        self.assertEqual(b.strip(b"xyz"), b"hello")
        self.assertEqual(b.lstrip(b"xyz"), b"helloxyzzy")
        self.assertEqual(b.rstrip(b"xyz"), b"xyzzyhello")
        self.assertEqual(b.strip(bytearray(b"xyz")), b"hello")
        self.assertEqual(self.type2test(b"hello").strip(b"xyz"), b"hello")
        self.assertEqual(self.type2test(b"mississippi").strip(b"mississippi"), b"")
        # Only the ends are trimmed, not interior bytes
        self.assertEqual(self.type2test(b"mississippi").strip(b"i"), b"mississipp")
        # An empty argument strips nothing
        self.assertEqual(self.type2test(b" a ").strip(b""), b" a ")
        self.assertEqual(self.type2test(b"\xffa\xff").strip(b"\xff"), b"a")

    @make_dynamo_test
    def test_strip_returns_new_bytearray(self):
        b = self.type2test(b"abc")
        for result in (b.strip(), b.lstrip(b"x"), b.rstrip(b"x")):
            self.assertIsInstance(result, self.type2test)
            self.assertIsNot(result, b)
            self.assertEqual(result, b"abc")

    @make_dynamo_test
    def test_strip_errors(self):
        b = self.type2test(b" abc ")
        for name in ("strip", "lstrip", "rstrip"):
            method = getattr(b, name)
            with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
                method("ac")
            with self.assertRaisesRegex(TypeError, "a bytes-like object is required"):
                method(32)
            with self.assertRaisesRegex(
                TypeError, "expected at most 1 argument, got 2"
            ):
                method(b"a", b"b")
            with self.assertRaisesRegex(TypeError, "takes no keyword arguments"):
                method(bytes=b"a")

    def test_input_bytearray_strip(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba.strip(), ba.lstrip(b" a"), ba.rstrip(None)

        ba = bytearray(b" abc ")
        results = fn(ba)
        for result in results:
            self.assertIs(type(result), bytearray)
        self.assertEqual(
            results, (bytearray(b"abc"), bytearray(b"bc "), bytearray(b" abc"))
        )
        self.assertEqual(ba, bytearray(b" abc "))

    @parametrize("name", ["strip", "lstrip", "rstrip"])
    def test_input_bytearray_strip_mutate_result(self, name):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            out = getattr(ba, name)()
            out[0] = ord("j")
            return out

        ba = bytearray(b"hello")
        out = fn(ba)
        self.assertIs(type(out), bytearray)
        self.assertEqual(out, bytearray(b"jello"))
        self.assertEqual(ba, bytearray(b"hello"))

    @parametrize("method", ["strip", "lstrip", "rstrip"])
    def test_strip_nonconstant_chars_graph_break(self, method):
        class BytesSubclass(bytes):
            pass

        def fn(ba, chars):
            return getattr(ba, method)(chars)

        args = bytearray(b"-abc-"), BytesSubclass(b"-")
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            f"Dynamo does not know how to trace method `{method}` of class `bytearray`",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(*args)
        self.assertEqual(torch.compile(fn, backend="eager")(*args), fn(*args))

    @unittest.skipIf(sys.version_info < (3, 12), "__buffer__ needs Python 3.12+")
    @parametrize("method", ["removeprefix", "removesuffix", "strip", "split"])
    def test_buffer_subclass_arg_graph_break(self, method):
        # A str subclass is traced as a constant, but its __buffer__ is user
        # code. It must run on every call, not once at trace time.
        calls = []
        state = {"payload": b"he"}

        class BufferStr(str):
            __slots__ = ()

            def __buffer__(self, flags):
                calls.append(None)
                return memoryview(state["payload"])

        def fn(ba, arg, t):
            return getattr(ba, method)(arg), t + 1

        ba, t = bytearray(b"hello"), torch.ones(1)
        arg = BufferStr("x")
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            f"Dynamo does not know how to trace method `{method}` of class `bytearray`",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(ba, arg, t)

        torch._dynamo.reset()
        opt_fn = torch.compile(fn, backend="eager")
        for payload in (b"he", b"lo"):
            state["payload"] = payload
            calls.clear()
            self.assertEqual(opt_fn(ba, arg, t), fn(ba, arg, t))
            # Once in the compiled call and once in the eager call.
            self.assertEqual(len(calls), 2)

    def test_zfill_expandtabs_returns_new_bytearrays(self):
        def f(ba, x):
            return ba.zfill(1), ba.expandtabs(), x + 1

        ba = bytearray(b"abc")
        result = torch.compile(f, backend="eager", fullgraph=True)(ba, torch.ones(1))
        self.assertEqual(result, f(bytearray(b"abc"), torch.ones(1)))
        for i, p in enumerate(result[:2]):
            self.assertIsNot(p, ba)
            p[0] = ord("x") + i
        self.assertEqual(result[:2], (b"xbc", b"ybc"))
        self.assertEqual(ba, b"abc")

    def test_append_extend_arg_mutation(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(ba, x):
            ba.append(ord("c"))
            ba.extend(b"de")
            return len(ba), x + 1

        b = bytearray(b"ab")
        out_len, out_y = f(b, torch.ones(1))
        self.assertEqual(out_len, 5)
        self.assertEqual(b, bytearray(b"abcde"))
        self.assertEqual(out_y, torch.ones(1) + 1)

    def test_append_graph_break(self):
        cnt = CompileCounter()

        @torch.compile(backend=cnt)
        def f(ba, x):
            x = x + 1
            ba.append(1)
            x = x * 2
            torch._dynamo.graph_break()
            x = x + 3
            ba.extend(ba)
            return x - 1

        b = bytearray(b"a")
        self.assertEqual(f(b, torch.ones(1)), torch.full((1,), 6.0))
        self.assertEqual(b, bytearray(b"a\x01a\x01"))
        # One frame on each side of the explicit graph break: append and extend
        # are traced, and their mutations are replayed on the input. Each
        # mutation has a tensor op on both sides, so a graph break at either
        # one would split its frame and add a third.
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(cnt.op_count, 4)

    @make_dynamo_test
    def test_insert(self):
        b = self.type2test(b"msssspp")
        b.insert(1, ord("i"))
        b.insert(4, ord("i"))
        b.insert(-2, ord("i"))
        b.insert(1000, ord("i"))
        self.assertEqual(b, b"mississippi")
        b.insert(Indexable(0), Indexable(ord("A")))
        self.assertEqual(b, b"Amississippi")
        self.assertRaises(TypeError, lambda: b.insert(0, b"1"))
        self.assertRaises(TypeError, lambda: b.insert("0", 1))
        self.assertRaises(ValueError, lambda: b.insert(0, 256))
        self.assertRaises(TypeError, lambda: b.insert(0))
        self.assertRaises(OverflowError, lambda: b.insert(2**64, 1))
        self.assertEqual(b, b"Amississippi")

    @make_dynamo_test
    def test_pop(self):
        b = self.type2test(b"world")
        self.assertEqual(b.pop(), ord("d"))
        self.assertEqual(b.pop(0), ord("w"))
        self.assertEqual(b.pop(Indexable(-2)), ord("r"))
        self.assertEqual(b, b"ol")
        self.assertRaises(IndexError, lambda: b.pop(10))
        self.assertRaises(IndexError, lambda: self.type2test().pop())
        self.assertRaises(TypeError, lambda: b.pop("0"))
        self.assertRaises(OverflowError, lambda: b.pop(2**64))
        self.assertEqual(self.type2test(b"\xff").pop(), 0xFF)

    def test_insert_pop_arg_mutation(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(ba, x):
            ba.insert(0, ord("a"))
            return ba.pop(), x + 1

        b = bytearray(b"bc")
        out, out_y = f(b, torch.ones(1))
        self.assertEqual(out, ord("c"))
        self.assertEqual(b, bytearray(b"ab"))
        self.assertEqual(out_y, torch.ones(1) + 1)

    @make_dynamo_test
    def test_remove(self):
        b = self.type2test(b"hello")
        self.assertEqual(b.remove(ord("l")), None)
        self.assertEqual(b, b"helo")
        b.remove(ord("l"))
        self.assertEqual(b, b"heo")
        with self.assertRaisesRegex(ValueError, "value not found in bytearray"):
            b.remove(ord("l"))
        for value in (-1, 256, 2**64):
            with self.assertRaisesRegex(ValueError, "byte must be in range"):
                b.remove(value)
        for value in ("e", b"e", 1.0):
            with self.assertRaisesRegex(
                TypeError, "cannot be interpreted as an integer"
            ):
                b.remove(value)
        with self.assertRaisesRegex(TypeError, "takes exactly one argument"):
            b.remove()
        self.assertEqual(b, b"heo")
        b.remove(ord("o"))
        b.remove(ord("h"))
        b.remove(Indexable(ord("e")))
        self.assertEqual(b, b"")
        b = self.type2test([0, 1, 126, 127, 128, 255])
        b.remove(True)
        b.remove(127)
        b.remove(255)
        self.assertEqual(b, bytes([0, 126, 128]))

    @make_dynamo_test
    def test_clear(self):
        b = self.type2test(b"python")
        it = iter(b)
        next(it)
        self.assertEqual(b.clear(), None)
        self.assertEqual(b, b"")
        self.assertEqual(list(it), [])
        b.clear()
        self.assertEqual(b, b"")
        with self.assertRaisesRegex(TypeError, "takes no arguments"):
            b.clear(1)
        b.append(ord("p"))
        self.assertEqual(b, b"p")

    def test_remove_clear_arg_mutation(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(a, b, x):
            a.remove(ord("b"))
            b.clear()
            return len(a), len(b), x + 1

        x = torch.ones(1)
        a, b = bytearray(b"abcb"), bytearray(b"xyz")
        self.assertEqual(f(a, b, x), (3, 0, x + 1))
        self.assertEqual(a, b"acb")
        self.assertEqual(b, b"")

    def test_remove_clear_unbound_subclass(self):
        class Sub(bytearray):
            pass

        def remove(value, x):
            y = x + 1
            bytearray.remove(value, ord("b"))
            return y

        def clear(value, x):
            y = x + 1
            bytearray.clear(value)
            return y

        # One method per frame: a graph break in one must not hide the other.
        x = torch.ones(1)
        for f in (remove, clear):
            value, expected = Sub(b"abc"), Sub(b"abc")
            self.assertEqual(
                torch.compile(f, backend="eager")(value, x), f(expected, x)
            )
            self.assertEqual(value, expected)

    @make_dynamo_test
    def test_reverse(self):
        b = self.type2test(b"hello")
        alias = b
        it = iter(b)
        next(it)
        self.assertEqual(b.reverse(), None)
        self.assertEqual(b, b"olleh")
        self.assertIs(alias, b)
        self.assertEqual(alias, b"olleh")
        self.assertEqual(bytes(list(it)), b"lleh")
        b.append(ord("1"))
        b.reverse()
        self.assertEqual(b, b"1hello")
        with self.assertRaisesRegex(TypeError, "takes no arguments"):
            b.reverse(1)
        with self.assertRaisesRegex(TypeError, "takes no keyword arguments"):
            b.reverse(x=1)
        self.assertEqual(b, b"1hello")
        b = self.type2test()
        b.reverse()
        self.assertEqual(b, b"")

    @make_dynamo_test
    def test_copy(self):
        b = self.type2test(b"abc")
        c = b.copy()
        self.assertIs(type(c), bytearray)
        self.assertEqual(c, b"abc")
        self.assertIsNot(b, c)
        c.append(ord("d"))
        self.assertEqual(b, b"abc")
        b.reverse()
        self.assertEqual(b, b"cba")
        self.assertEqual(c, b"abcd")
        self.assertEqual(self.type2test().copy(), b"")
        with self.assertRaisesRegex(TypeError, "takes no arguments"):
            b.copy(1)
        with self.assertRaisesRegex(TypeError, "takes no keyword arguments"):
            b.copy(x=1)

    def test_input_bytearray_copy(self):
        # copy() of an input bytearray graph breaks, see
        # test_copy_existing_bytearray_with_export.
        @torch.compile(backend="eager")
        def f(a, x):
            c = a.copy()
            c.reverse()
            c.append(ord("!"))
            a.append(ord("d"))
            return c, c, x + 1

        x = torch.ones(1)
        for data in (b"abc", b"xyz"):
            a = bytearray(data)
            c, c2, y = f(a, x)
            self.assertEqual(c, data[::-1] + b"!")
            self.assertIs(c, c2)
            self.assertEqual(a, data + b"d")
            self.assertEqual(y, x + 1)

    @skipIfTorchDynamo("Not a suitable dynamo wrapped test")
    def test_reverse_existing_bytearray_with_export(self):
        def f(value, tensor):
            value.reverse()
            return tensor + 1

        def run(fn):
            value = bytearray(b"\x01\x02\x03")
            tensor = torch.frombuffer(value, dtype=torch.uint8)
            return fn(value, tensor), value

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            r"bytearray method on an existing bytearray(.|\n)*bytearray.reverse\(\)",
        ):
            run(torch.compile(f, backend="eager", fullgraph=True))
        # The tensor shares the buffer, so the graph must read the new bytes.
        self.assertEqual(run(torch.compile(f, backend="eager")), run(f))

    @skipIfTorchDynamo("Not a suitable dynamo wrapped test")
    def test_copy_existing_bytearray_with_export(self):
        def f(value, tensor):
            tensor.add_(1)
            return value.copy()

        def run(fn):
            value = bytearray(b"\x01\x02\x03")
            tensor = torch.frombuffer(value, dtype=torch.uint8)
            return fn(value, tensor), value

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            r"bytearray method on an existing bytearray(.|\n)*bytearray.copy\(\)",
        ):
            run(torch.compile(f, backend="eager", fullgraph=True))
        # The graph writes the shared buffer, so copy() must see the new bytes.
        self.assertEqual(run(torch.compile(f, backend="eager")), run(f))

    def test_reverse_copy_subclass(self):
        class Sub(bytearray):
            pass

        def reverse(value, x):
            return value.reverse(), x + 1

        def copy(value, x):
            return value.copy(), x + 1

        def unbound_reverse(value, x):
            return bytearray.reverse(value), x + 1

        def unbound_copy(value, x):
            return bytearray.copy(value), x + 1

        x = torch.ones(1)
        for f in (reverse, copy, unbound_reverse, unbound_copy):
            value, expected = Sub(b"abc"), Sub(b"abc")
            out, y = torch.compile(f, backend="eager")(value, x)
            expected_out, expected_y = f(expected, x)
            self.assertEqual(out, expected_out)
            # Like CPython, copy() of a subclass returns a plain bytearray.
            self.assertIs(type(out), type(expected_out))
            self.assertEqual(y, expected_y)
            self.assertIs(type(value), Sub)
            self.assertEqual(value, expected)

    def test_repr(self):
        @torch.compile(backend="eager")
        def fn():
            return bytearray(b"abc")

        self.assertEqual(repr(fn()), "bytearray(b'abc')")

    def test_repr_empty(self):
        @torch.compile(backend="eager")
        def fn():
            return bytearray()

        self.assertEqual(repr(fn()), "bytearray(b'')")

    @make_dynamo_test
    def test_unhashable(self):
        self.assertRaises(TypeError, hash, self.type2test(b"abc"))

    # -- builder.py input path: pass bytearray as argument to compiled fn --

    def test_input_bytearray_basic(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return len(ba)

        self.assertEqual(fn(bytearray(b"hello")), 5)

    def test_input_bytearray_index(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba[0], ba[2]

        self.assertEqual(fn(bytearray(b"abc")), (97, 99))

    def test_input_bytearray_iter(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return list(ba)

        self.assertEqual(fn(bytearray(b"abc")), [97, 98, 99])

    def test_input_bytearray_contains(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return 97 in ba

        self.assertTrue(fn(bytearray(b"abc")))

    @make_dynamo_test
    def test_contains_out_of_range(self):
        b = bytearray(b"abc")
        with self.assertRaises(ValueError):
            _ = 300 in b

    def test_input_bytearray_slice(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(ba):
            return ba[1:3]

        self.assertEqual(fn(bytearray(b"abcd")), bytearray(b"bc"))

    def test_large_bytearray_constructor(self):
        n = 1 << 20

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return len(bytearray(n))

        self.assertEqual(fn(), n)

    @make_dynamo_test
    def test_setitem(self):
        value = bytearray(b"abc")
        value[0] = 0
        value[-1] = 255
        self.assertEqual(value, b"\x00b\xff")

        with self.assertRaises(IndexError):
            value[3] = 0
        with self.assertRaises(ValueError):
            value[0] = 256
        with self.assertRaises(ValueError):
            value[0] = -1
        with self.assertRaises(TypeError):
            value[0] = b"x"
        with self.assertRaises(TypeError):
            value["0"] = 0

    @make_dynamo_test
    def test_delitem(self):
        value = bytearray(b"abc")
        del value[-1]
        del value[0]
        self.assertEqual(value, b"b")
        with self.assertRaises(IndexError):
            del value[1]

    @make_dynamo_test
    def test_setslice(self):
        value = bytearray(b"abcd")
        value[1:2] = [ord("X"), ord("Y")]
        self.assertEqual(value, b"aXYcd")
        value[::2] = bytearray(b"123")
        self.assertEqual(value, b"1X2c3")

        with self.assertRaises(ValueError):
            value[::2] = b"x"
        with self.assertRaises(ValueError):
            value[::0] = b""
        with self.assertRaises(TypeError):
            value[1:2] = "x"

    @make_dynamo_test
    def test_delslice(self):
        value = bytearray(b"abcdef")
        del value[::2]
        self.assertEqual(value, b"bdf")
        del value[1:2]
        self.assertEqual(value, b"bf")
        with self.assertRaises(ValueError):
            del value[::0]

    @skipIfTorchDynamo("Not a suitable dynamo wrapped test")
    def test_store_to_new_bytearray(self):
        def f(output, x):
            value = bytearray(b"abc")
            output.append(value)
            value[1:2] = b"XY"
            del value[-1]
            return value, x + 1

        counter = CompileCounter()
        compiled = torch.compile(f, backend=counter, fullgraph=True)
        output = []
        value, x = compiled(output, torch.ones(1))
        self.assertEqual(value, b"aXY")
        self.assertIs(output[0], value)
        self.assertEqual(x, torch.full((1,), 2.0))
        self.assertEqual(counter.frame_count, 1)

    def test_delete_from_existing_bytearray(self):
        def f(value, x):
            del value[::2]
            return x + 1

        value = bytearray(b"abcd")
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "bytearray store to an existing bytearray"
        ):
            torch.compile(f, backend="eager", fullgraph=True)(value, torch.ones(1))
        self.assertEqual(value, b"abcd")
        torch.compile(f, backend="eager")(value, torch.ones(1))
        self.assertEqual(value, b"bd")

    def test_store_to_existing_bytearray_with_export(self):
        def f(value, tensor, view, x):
            value[0] = 9
            try:
                value[1:2] = b"XY"
            except BufferError as e:
                return tensor.sum(), view[0], str(e), x + 1
            return tensor.sum(), view[0], None, x + 1

        @torch._dynamo.disable(recursive=False)
        def run(fn):
            value = bytearray(b"\x01\x02")
            tensor = torch.frombuffer(value, dtype=torch.uint8)
            with memoryview(value) as view:
                return fn(value, tensor, view, torch.ones(1)), value

        self.assertEqual(run(torch.compile(f, backend="eager")), run(f))
        reasons = [
            *torch._dynamo.utils.counters["graph_break"],
            *torch._dynamo.utils.counters["unimplemented"],
        ]
        self.assertTrue(
            any(
                "bytearray store to an existing bytearray" in reason
                for reason in reasons
            ),
            reasons,
        )

    def test_iterator_length_hint(self):
        def f(x):
            value = bytearray(b"abc")
            iterator = iter(value)
            hints = [operator.length_hint(iterator)]
            next(iterator)
            hints.append(iterator.__length_hint__())
            value.append(100)
            hints.append(operator.length_hint(iterator))
            del value[:]
            hints.append(operator.length_hint(iterator))
            value.extend(b"abc")
            hints.append(operator.length_hint(iterator))
            list(iterator)
            hints.append(operator.length_hint(iterator))
            value.append(100)
            hints.append(operator.length_hint(iterator))
            return hints, x + 1

        @torch._dynamo.disable
        def eager(x):
            return f(x)

        self.assertEqual(
            torch.compile(f, backend="eager", fullgraph=True)(torch.ones(1)),
            eager(torch.ones(1)),
        )

    @parametrize("data", [b"", b"abc", b"\x00\xff"])
    def test_reduce(self, data):
        def f(value, x):
            return value.__reduce__(), x + 1

        @torch._dynamo.disable
        def eager(value, x):
            return f(value, x)

        value = bytearray(data)
        reduced, result = torch.compile(f, backend="eager", fullgraph=True)(
            value, torch.ones(1)
        )
        self.assertEqual((reduced, result), eager(value, torch.ones(1)))
        restored = reduced[0](*reduced[1])
        self.assertEqual(restored, value)
        self.assertIsNot(restored, value)
        restored.append(1)
        self.assertEqual(value, data)

    @parametrize("data", [b"", b"abc"])
    @parametrize("consumed", [0, 1, 3, 4])
    def test_iterator_reduce(self, data, consumed):
        def f(x):
            value = bytearray(data)
            iterator = iter(value)
            for _ in range(consumed):
                next(iterator, None)
            return iterator.__reduce__(), value, x + 1

        @torch._dynamo.disable
        def eager(x):
            return f(x)

        @torch._dynamo.disable(recursive=False)
        def check_reduction(reduced, value):
            restored = reduced[0](*reduced[1])
            if len(reduced) == 3:
                self.assertIs(reduced[1][0], value)
                restored.__setstate__(reduced[2])
                value.append(100)
                self.assertEqual(list(restored), list(value[consumed:]))
            else:
                value.append(100)
                self.assertEqual(list(restored), [])

        actual = torch.compile(f, backend="eager", fullgraph=True)(torch.ones(1))
        self.assertEqual(actual, eager(torch.ones(1)))
        check_reduction(actual[0], actual[1])

    # -- reconstruct: force a graph break with a live bytearray --

    def test_reconstruct_graph_break(self):
        cnt = CompileCounter()

        @torch.compile(backend=cnt)
        def fn(ba):
            a = ba[0]
            torch._dynamo.graph_break()
            return a + ba[1]

        result = fn(bytearray(b"abc"))
        self.assertEqual(result, 97 + 98)

    def test_iterator_graph_break(self):
        @torch.compile(backend="eager")
        def fn(b):
            it = iter(b)
            x0 = next(it)
            torch._dynamo.graph_break()
            x1 = next(it)
            x2 = next(it)
            return x0, x1, x2

        self.assertEqual(fn(bytearray(b"abc")), (97, 98, 99))

    def test_reversed_iterator_graph_break(self):
        @torch.compile(backend="eager")
        def fn(b):
            it = reversed(b)
            x0 = next(it)
            torch._dynamo.graph_break()
            x1 = next(it)
            x2 = next(it)
            return x0, x1, x2

        self.assertEqual(fn(bytearray(b"abc")), (99, 98, 97))


instantiate_parametrized_tests(ByteArrayTest)


if __name__ == "__main__":
    run_tests()
