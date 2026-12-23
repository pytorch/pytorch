# Owner(s): ["module: dynamo"]

import keyword
import operator
import sys
from unittest import mock

import torch
import torch._dynamo
from torch._dynamo.comptime import comptime
from torch._dynamo.source import ConstantSource
from torch._dynamo.test_case import run_tests, TestCase
from torch._dynamo.testing import CompileCounter, same
from torch._dynamo.variables.base import SourceLocation, VariableTracker
from torch._dynamo.variables.constant import ConstantVariable
from torch._dynamo.variables.lazy import (
    ComputedLazyCache,
    LazyCache,
    LazySymNodeFormatString,
    LazyVariableTracker,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


_constant_vt_capture: list[VariableTracker] = []


class _StrSubclass(str):  # noqa: SLOT000
    pass


class _IntSubclass(int):
    pass


class _FloatSubclass(float):
    pass


_GLOBAL_STR_SUBCLASS = _StrSubclass("g")
_GLOBAL_INT_SUBCLASS = _IntSubclass(3)


def _capture_constant_vt(ctx) -> None:
    tx = ctx._i_will_not_complain_if_bc_breaks_InstructionTranslator()
    flag_vt = tx.symbolic_locals.get("flag")
    if flag_vt is None:
        raise AssertionError("flag VariableTracker was not found")
    _constant_vt_capture.append(flag_vt)


@instantiate_parametrized_tests
class CachedConstantSourceLocationTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "value",
        (None, True, False, NotImplemented),
        name_fn=lambda value: repr(value).lower(),
    )
    def test_cached_singleton_source_location_cow(self, value):
        prototype = ConstantVariable.create(value)
        self.assertIs(prototype, ConstantVariable.create(value))
        self.assertEqual(prototype.get_id(None), id(value))
        self.assertIsNone(prototype.source)
        self.assertIsNone(prototype.source_location)
        self.assertIsNone(prototype.mutation_type)
        self.assertIsNone(prototype.dict_vt)

        location = SourceLocation("constant.py", 1)
        located = prototype.with_source_location(location)
        self.assertIsNot(located, prototype)
        self.assertEqual(located.source_location, location)
        self.assertIsNone(prototype.source_location)

        source = ConstantSource("constant")
        sourceful = ConstantVariable.create(value, source=source)
        self.assertIsNot(sourceful, prototype)
        self.assertEqual(sourceful.source, source)
        self.assertIs(
            ConstantVariable.create(value, source_location=location).source_location,
            location,
        )

    def test_cached_true_source_location_across_compilations(self):
        _constant_vt_capture.clear()
        self.addCleanup(_constant_vt_capture.clear)
        namespace = {
            "_capture_constant_vt": _capture_constant_vt,
            "comptime": comptime,
        }
        exec(
            compile(
                "def first(x):\n"
                "    flag = True\n"
                "    comptime(_capture_constant_vt)\n"
                "    return x + 1, flag\n",
                "first_file.py",
                "exec",
            ),
            namespace,
        )
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(namespace["first"], backend="eager", fullgraph=True)(x),
            (x + 1, True),
        )

        torch._dynamo.reset()
        exec(
            compile(
                "def second(x):\n"
                "    flag = True\n"
                "    comptime(_capture_constant_vt)\n"
                "    return x + 2, flag\n",
                "second_file.py",
                "exec",
            ),
            namespace,
        )
        self.assertEqual(
            torch.compile(namespace["second"], backend="eager", fullgraph=True)(x),
            (x + 2, True),
        )

        self.assertEqual(len(_constant_vt_capture), 2)
        first_vt, second_vt = _constant_vt_capture
        self.assertIsNot(first_vt, second_vt)
        self.assertEqual(first_vt.source_location.filename, "first_file.py")
        self.assertEqual(second_vt.source_location.filename, "second_file.py")
        self.assertIsNone(ConstantVariable.create(True).source_location)

    @parametrize(
        "cache_kind,attach_before_realize",
        (
            ("lazy", True),
            ("lazy", False),
            ("computed", True),
            ("computed", False),
        ),
        name_fn=lambda cache_kind, attach_before_realize: (
            f"{cache_kind}_{'before' if attach_before_realize else 'after'}"
        ),
    )
    def test_lazy_source_location_cow(self, cache_kind, attach_before_realize):
        prototype = ConstantVariable.create(True)
        location = SourceLocation("lazy.py", 1)
        if cache_kind == "lazy":
            cache = LazyCache(object(), object())
        else:
            cache = ComputedLazyCache(True, [], [], operator.add, 1)
        lazy = LazyVariableTracker(cache)

        if attach_before_realize:
            self.assertIs(lazy.with_source_location(location), lazy)

        from torch._dynamo import variables
        from torch._dynamo.symbolic_convert import InstructionTranslator

        with (
            mock.patch.object(
                InstructionTranslator, "current_tx", return_value=object()
            ),
            mock.patch.object(variables.builder, "VariableBuilder") as variable_builder,
        ):
            variable_builder.return_value.return_value = prototype
            realized = lazy.realize()

        if not attach_before_realize:
            self.assertIs(realized, prototype)
            self.assertIs(lazy.with_source_location(location), lazy)

        self.assertIsNot(lazy.realize(), prototype)
        self.assertEqual(lazy.realize().source_location, location)
        self.assertIsNone(prototype.source_location)


@instantiate_parametrized_tests
class LazyCacheTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("raises", (False, True))
    def test_init_does_not_access_dunder_class(self, raises):
        calls = []

        class Cache:
            @property
            def __class__(self):
                calls.append("hook")
                if raises:
                    raise RuntimeError("class-hook")
                return Cache

        def fn(x, values):
            return x + len(values)

        obj = Cache()
        values = [obj]
        x = torch.ones(1)
        expected = fn(x, values)
        self.assertEqual(calls, [])

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(compiled(x, values), expected)
        self.assertEqual(calls, [])
        self.assertIs(values[0], obj)
        self.assertEqual(counter.frame_count, 1)

    def test_init_source(self):
        value = object()
        source = ConstantSource("value")
        cache = LazyCache(value, source)
        self.assertIs(cache.value, value)
        self.assertIs(cache.source, source)
        with self.assertRaisesRegex(AssertionError, "source is required"):
            LazyCache(value, None)

        class FormatStringSubclass(LazySymNodeFormatString):
            pass

        for cls in (LazySymNodeFormatString, FormatStringSubclass):
            with self.subTest(cls=cls):
                value = object.__new__(cls)
                cache = LazyCache(value, None)
                self.assertIs(cache.value, value)
                self.assertIsNone(cache.source)


@instantiate_parametrized_tests
class LazyConstantVariableTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "payloads",
        (([42], [43]), ({"number": 42}, {"number": 43})),
        name_fn=lambda payloads: type(payloads[0]).__name__,
    )
    @parametrize("ngb", (False, True))
    @torch._dynamo.config.patch(specialize_int=True)
    def test_constructed_tuple_local_does_not_recompile(self, payloads, ngb):
        def fn(x, payload):
            box = (payload,)
            y = x + 1
            torch._dynamo.graph_break()
            return y + 1, box, box

        first_payload, second_payload = payloads
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        x = torch.ones(2)
        with torch._dynamo.config.patch(nested_graph_breaks=ngb):
            first = compiled(x, first_payload)
            frame_count = counter.frame_count
            second = compiled(x, second_payload)
        self.assertGreater(frame_count, 0)
        self.assertEqual(counter.frame_count, frame_count)
        self.assertEqual(first, fn(x, first_payload))
        self.assertEqual(second, fn(x, second_payload))
        self.assertIs(first[1][0], first_payload)
        self.assertIs(second[1][0], second_payload)
        self.assertIs(first[1], first[2])
        self.assertIs(second[1], second[2])
        self.assertIsNot(first[1], second[1])

    @parametrize(
        "payloads",
        (([42], [43]), ({"number": 42}, {"number": 43})),
        name_fn=lambda payloads: type(payloads[0]).__name__,
    )
    @parametrize("ngb", (False, True))
    @torch._dynamo.config.patch(specialize_int=True)
    def test_returned_closures_do_not_recompile(self, payloads, ngb):
        def fn(x, payload):
            def inner():
                return payload

            return x + 1, inner, inner

        first_payload, second_payload = payloads
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(2)
        with torch._dynamo.config.patch(nested_graph_breaks=ngb):
            first = compiled(x, first_payload)
            frame_count = counter.frame_count
            second = compiled(x, second_payload)
        self.assertGreater(frame_count, 0)
        self.assertEqual(counter.frame_count, frame_count)
        eager_first = fn(x, first_payload)
        eager_second = fn(x, second_payload)
        self.assertEqual((first[0], first[1]()), (eager_first[0], eager_first[1]()))
        self.assertEqual((second[0], second[1]()), (eager_second[0], eager_second[1]()))
        self.assertIs(first[1](), first_payload)
        self.assertIs(second[1](), second_payload)
        self.assertIs(first[1], first[2])
        self.assertIs(second[1], second[2])
        self.assertIsNot(first[1], second[1])

    def _assert_compile_count(self, fn, arg_sets, expected_frames):
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        for args in arg_sets:
            eager = fn(*args)
            compiled = opt_fn(*args)
            self.assertTrue(same(eager, compiled))

        self.assertEqual(counter.frame_count, expected_frames)

    def test_passthrough_python_constants_do_not_guard(self):
        tensor_input = torch.ones(2)
        cases = [
            ("str", "alpha", "beta"),
            ("bool", True, False),
            ("float", 2.5, -3.0),
            ("int", 11, 42),
        ]

        for name, first, second in cases:
            with self.subTest(name=name):

                def fn(t, constant):
                    return t.sin() + 1, constant

                self._assert_compile_count(
                    fn,
                    [(tensor_input, first), (tensor_input, second)],
                    expected_frames=1,
                )

    def test_branching_on_constant_recompiles(self):
        tensor_input = torch.randn(2)

        def fn(t, token):
            if token == "neg":
                return t - 1
            return t + 1

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        eager0 = fn(tensor_input, "neg")
        compiled0 = opt_fn(tensor_input, "neg")
        self.assertTrue(same(eager0, compiled0))

        eager1 = fn(tensor_input, "pos")
        compiled1 = opt_fn(tensor_input, "pos")
        self.assertTrue(same(eager1, compiled1))

        self.assertGreater(counter.frame_count, 1)

    def test_numeric_constant_participating_in_math_recompiles(self):
        tensor_input = torch.randn(3)

        def fn(t, scale):
            return t * scale

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        eager0 = fn(tensor_input, 0.1)
        compiled0 = opt_fn(tensor_input, 0.1)
        self.assertTrue(same(eager0, compiled0))

        eager1 = fn(tensor_input, 2.0)
        compiled1 = opt_fn(tensor_input, 2.0)
        self.assertTrue(same(eager1, compiled1))

        self.assertGreater(counter.frame_count, 1)

    @torch._dynamo.config.patch(specialize_int=False, assume_static_by_default=False)
    def test_lazy_constant_int_comparison_becomes_symnode(self):
        """Test that comparing lazy constant ints works when they realize to
        SymNodeVariable.

        The compare_by_value handler assumes ConstantVariable args (.value
        access).  When specialize_int=False makes the lazy int resolve to
        SymNodeVariable, the lazy_constant_handler must re-dispatch to the
        symbolic comparison path.
        """

        def fn(x, n):
            if n == 2:
                return x.sum()
            return x.mean()

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(3, 4)

        eager = fn(x, 2)
        compiled = opt_fn(x, 2)
        self.assertTrue(same(eager, compiled))

    def test_slice_indices_unspecialized_ints(self):
        """Test that slice indices work with unspecialized ints.

        This tests that LazyConstantVariable properly interacts with the
        unspecialized int (symint) codepath. When specialize_int=False,
        integers become symbolic, and slice objects containing these
        symbolic ints should still work correctly.
        """
        layers = list(range(10))

        def getitem(a, idx):
            if isinstance(idx, slice):
                return (
                    torch.zeros(1),
                    a[idx]
                    + [
                        100,
                    ],
                )
            return (torch.zeros(1), a[idx])

        cnts = CompileCounter()

        with torch._dynamo.config.patch(
            assume_static_by_default=False,
            specialize_int=False,
            specialize_float=True,
        ):
            opt_getitem = torch.compile(getitem, backend=cnts, fullgraph=True)
            ref0 = getitem(layers, slice(0, 2, 1))
            ref1 = getitem(layers, 2)
            ref2 = getitem(layers, slice(3, 8, 2))

            res0 = opt_getitem(layers, slice(0, 2, 1))
            res1 = opt_getitem(layers, 2)
            res2 = opt_getitem(layers, slice(3, 8, 2))

        self.assertEqual(ref0, res0)
        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)

    def test_range_iteration_with_unspec_ints(self):
        def make_fn():
            keys = range(10)
            allowed = [0, 1, 2, 3]

            def fn(x):
                x = x + 1
                torch._dynamo.graph_break()
                key = [key for key in keys if key in allowed]
                return x + key[0]

            return fn

        fn = make_fn()
        tensor_input = torch.ones(3)
        with torch._dynamo.config.patch(
            assume_static_by_default=False, specialize_int=False
        ):
            opt_fn = torch.compile(fn, backend="eager")
            self.assertTrue(same(fn(tensor_input), opt_fn(tensor_input)))

    def test_keyword_iskeyword(self):
        """Test that keyword.iskeyword is properly traced."""

        def fn(x, word):
            if keyword.iskeyword(word):
                return x + 1
            return x - 1

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        tensor_input = torch.randn(3)

        # "if" is a Python keyword
        eager_kw = fn(tensor_input, "if")
        compiled_kw = opt_fn(tensor_input, "if")
        self.assertTrue(same(eager_kw, compiled_kw))

        # "foo" is not a keyword
        eager_not_kw = fn(tensor_input, "foo")
        compiled_not_kw = opt_fn(tensor_input, "foo")
        self.assertTrue(same(eager_not_kw, compiled_not_kw))

        # Both should cause recompilation since they branch differently
        self.assertGreater(counter.frame_count, 1)

    def test_keyword_iskeyword_no_branch(self):
        """Test keyword.iskeyword without branching on result.

        Even though we don't branch on the result, iskeyword() needs the
        actual string value to compute its result, so different strings
        will still cause recompilation.
        """

        def fn(x, word):
            result = keyword.iskeyword(word)
            return x + 1, result

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        tensor_input = torch.randn(3)

        eager0 = fn(tensor_input, "class")
        compiled0 = opt_fn(tensor_input, "class")
        self.assertEqual(eager0[1], compiled0[1])
        self.assertTrue(same(eager0[0], compiled0[0]))

        eager1 = fn(tensor_input, "notakeyword")
        compiled1 = opt_fn(tensor_input, "notakeyword")
        self.assertEqual(eager1[1], compiled1[1])
        self.assertTrue(same(eager1[0], compiled1[0]))

        # Recompiles because iskeyword needs the actual value
        self.assertGreater(counter.frame_count, 1)

    def test_frozenset_contains(self):
        """Test that frozenset.__contains__ is properly traced."""
        valid_options = frozenset({"alpha", "beta", "gamma"})

        def fn(x, option):
            if option in valid_options:
                return x + 1
            return x - 1

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        tensor_input = torch.randn(3)

        # "alpha" is in the frozenset
        eager_in = fn(tensor_input, "alpha")
        compiled_in = opt_fn(tensor_input, "alpha")
        self.assertTrue(same(eager_in, compiled_in))

        # "delta" is not in the frozenset
        eager_not_in = fn(tensor_input, "delta")
        compiled_not_in = opt_fn(tensor_input, "delta")
        self.assertTrue(same(eager_not_in, compiled_not_in))

        # Both should cause recompilation since they branch differently
        self.assertGreater(counter.frame_count, 1)

    def test_frozenset_contains_no_branch(self):
        """Test frozenset.__contains__ without branching on result.

        Even though we don't branch on the result, the `in` operator needs
        the actual value to check membership, so different values will
        still cause recompilation.
        """
        valid_options = frozenset({1, 2, 3})

        def fn(x, value):
            result = value in valid_options
            return x + 1, result

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        tensor_input = torch.randn(3)

        eager0 = fn(tensor_input, 2)
        compiled0 = opt_fn(tensor_input, 2)
        self.assertEqual(eager0[1], compiled0[1])
        self.assertTrue(same(eager0[0], compiled0[0]))

        eager1 = fn(tensor_input, 5)
        compiled1 = opt_fn(tensor_input, 5)
        self.assertEqual(eager1[1], compiled1[1])
        self.assertTrue(same(eager1[0], compiled1[0]))

        # Recompiles because `in` needs the actual value
        self.assertGreater(counter.frame_count, 1)

    def test_tensor_method_with_lazy_kwargs(self):
        """Test that tensor methods work when kwargs contain lazy constants."""

        def fn(x, dim):
            # sum() with dim kwarg - the dim value goes through as lazy constant
            return x.sum(dim=dim)

        tensor_input = torch.randn(3, 4, 5)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        # Different dim values should cause recompile since dim affects the output
        eager0 = fn(tensor_input, 0)
        compiled0 = opt_fn(tensor_input, 0)
        self.assertTrue(same(eager0, compiled0))

        eager1 = fn(tensor_input, 1)
        compiled1 = opt_fn(tensor_input, 1)
        self.assertTrue(same(eager1, compiled1))

        # This should recompile because dim is used in the computation
        self.assertGreater(counter.frame_count, 1)

    def test_global_constant_passthrough(self):
        """Test that global constants benefit from lazy constant optimization.

        When a global/closure constant is just passed through without being
        used in control flow or math, changing its value should not cause
        recompilation.
        """
        tensor_input = torch.randn(3)

        # Use a mutable container to allow modifying the "global" value
        global_holder = {"value": "hello"}

        def fn(t):
            return t.sin() + 1, global_holder["value"]

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        # First call
        result1 = opt_fn(tensor_input)
        self.assertEqual(result1[1], "hello")
        self.assertEqual(counter.frame_count, 1)

        # Modify the global and call again - should NOT recompile
        global_holder["value"] = "world"
        result2 = opt_fn(tensor_input)
        self.assertEqual(result2[1], "world")
        self.assertEqual(counter.frame_count, 1)  # No recompile!

        # Also test with int
        int_holder = {"value": 42}

        def fn_int(t):
            return t.cos() + 1, int_holder["value"]

        counter2 = CompileCounter()
        opt_fn2 = torch.compile(fn_int, backend=counter2)

        result3 = opt_fn2(tensor_input)
        self.assertEqual(result3[1], 42)
        self.assertEqual(counter2.frame_count, 1)

        int_holder["value"] = 100
        result4 = opt_fn2(tensor_input)
        self.assertEqual(result4[1], 100)
        self.assertEqual(counter2.frame_count, 1)  # No recompile!

    def test_type_change_does_not_recompile(self):
        tensor_input = torch.randn(3)

        def fn(t, val):
            # Just pass through - should not guard on value, only type
            return t + 1, val

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        # First call with int
        eager1 = fn(tensor_input, 42)
        compiled1 = opt_fn(tensor_input, 42)
        self.assertTrue(same(eager1[0], compiled1[0]))
        self.assertEqual(eager1[1], compiled1[1])
        self.assertEqual(counter.frame_count, 1)

        # Second call with different int value - should NOT recompile
        eager2 = fn(tensor_input, 100)
        compiled2 = opt_fn(tensor_input, 100)
        self.assertTrue(same(eager2[0], compiled2[0]))
        self.assertEqual(eager2[1], compiled2[1])
        self.assertEqual(counter.frame_count, 1)  # Still 1, no recompile

        # Third call with string
        eager3 = fn(tensor_input, "hello")
        compiled3 = opt_fn(tensor_input, "hello")
        self.assertTrue(same(eager3[0], compiled3[0]))
        self.assertEqual(eager3[1], compiled3[1])
        self.assertEqual(counter.frame_count, 1)

        # Fourth call with different string
        eager4 = fn(tensor_input, "world")
        compiled4 = opt_fn(tensor_input, "world")
        self.assertTrue(same(eager4[0], compiled4[0]))
        self.assertEqual(eager4[1], compiled4[1])
        self.assertEqual(counter.frame_count, 1)

    def test_type_does_not_recompile_on_value_change(self):
        """Test that type() checks do NOT trigger recompilation on value change.

        When type() is called on a LazyConstantVariable, it only installs a
        TYPE_MATCH guard (not CONSTANT_MATCH), so different values of the same type
        do not cause recompilation. This is similar to isinstance() behavior but
        tests a different code path.

        Note: We use string values here because with specialize_int=False (the default),
        int values must be realized during handler dispatch to determine if they become
        ConstantVariable or SymNodeVariable. Strings always become ConstantVariable.
        """
        tensor_input = torch.randn(3)

        def fn(t, val):
            if type(val) is str:
                return t + 1
            return t - 1

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        # First call with string
        eager1 = fn(tensor_input, "hello")
        compiled1 = opt_fn(tensor_input, "hello")
        self.assertTrue(same(eager1, compiled1))
        self.assertEqual(counter.frame_count, 1)

        # Second call with different string - should NOT recompile since
        # type() only installs TYPE_MATCH guard
        eager2 = fn(tensor_input, "world")
        compiled2 = opt_fn(tensor_input, "world")
        self.assertTrue(same(eager2, compiled2))
        self.assertEqual(counter.frame_count, 1)  # No recompilation!

        # Third call with int - should recompile due to type change
        eager3 = fn(tensor_input, 42)
        compiled3 = opt_fn(tensor_input, 42)
        self.assertTrue(same(eager3, compiled3))
        self.assertEqual(counter.frame_count, 2)  # Recompile for type change

    def test_isinstance_does_not_recompile_on_value_change(self):
        """Test that isinstance checks do NOT trigger recompilation on value change.

        When isinstance() is called on a LazyConstantVariable, it only installs a
        TYPE_MATCH guard (not CONSTANT_MATCH), so different values of the same type
        do not cause recompilation.

        Note: We use string values here because with specialize_int=False (the default),
        int values must be realized during handler dispatch to determine if they become
        ConstantVariable or SymNodeVariable. Strings always become ConstantVariable.
        """
        tensor_input = torch.randn(3)

        def fn(t, val):
            if isinstance(val, str):
                return t + 1
            return t - 1

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)

        # First call with string
        eager1 = fn(tensor_input, "hello")
        compiled1 = opt_fn(tensor_input, "hello")
        self.assertTrue(same(eager1, compiled1))
        self.assertEqual(counter.frame_count, 1)

        # Second call with different string - should NOT recompile since
        # isinstance only installs TYPE_MATCH guard
        eager2 = fn(tensor_input, "world")
        compiled2 = opt_fn(tensor_input, "world")
        self.assertTrue(same(eager2, compiled2))
        self.assertEqual(counter.frame_count, 1)  # No recompilation!

        # Third call with int - should recompile due to type change
        eager3 = fn(tensor_input, 42)
        compiled3 = opt_fn(tensor_input, 42)
        self.assertTrue(same(eager3, compiled3))
        self.assertEqual(counter.frame_count, 2)  # Recompile for type change

    def test_container_with_lazy_constant_no_recompile(self):
        """Test that returning containers with LazyConstantVariables works without realization.

        LazyConstantVariables inside returned containers (list, tuple) should stay
        lazy and not cause recompilation when the constant value changes.
        """
        tensor_input = torch.randn(3)

        # Test returning a list with constants
        def fn_list(t, val):
            return [t + 1, val]

        counter_list = CompileCounter()
        opt_fn_list = torch.compile(fn_list, backend=counter_list)

        eager1 = fn_list(tensor_input, 42)
        compiled1 = opt_fn_list(tensor_input, 42)
        self.assertTrue(same(eager1[0], compiled1[0]))
        self.assertEqual(eager1[1], compiled1[1])
        self.assertEqual(counter_list.frame_count, 1)

        # Different value should NOT recompile
        eager2 = fn_list(tensor_input, 100)
        compiled2 = opt_fn_list(tensor_input, 100)
        self.assertTrue(same(eager2[0], compiled2[0]))
        self.assertEqual(eager2[1], compiled2[1])
        self.assertEqual(counter_list.frame_count, 1)

        # Test returning a tuple with constants
        def fn_tuple(t, val):
            return (t + 1, val)

        counter_tuple = CompileCounter()
        opt_fn_tuple = torch.compile(fn_tuple, backend=counter_tuple)

        eager3 = fn_tuple(tensor_input, "hello")
        compiled3 = opt_fn_tuple(tensor_input, "hello")
        self.assertTrue(same(eager3[0], compiled3[0]))
        self.assertEqual(eager3[1], compiled3[1])
        self.assertEqual(counter_tuple.frame_count, 1)

        # Different string should NOT recompile
        eager4 = fn_tuple(tensor_input, "world")
        compiled4 = opt_fn_tuple(tensor_input, "world")
        self.assertTrue(same(eager4[0], compiled4[0]))
        self.assertEqual(eager4[1], compiled4[1])
        self.assertEqual(counter_tuple.frame_count, 1)

        # Test returning list with multiple constants
        def fn_multi(t, val1, val2):
            return [t + 1, val1, val2]

        counter_multi = CompileCounter()
        opt_fn_multi = torch.compile(fn_multi, backend=counter_multi)

        eager5 = fn_multi(tensor_input, 1, "a")
        compiled5 = opt_fn_multi(tensor_input, 1, "a")
        self.assertTrue(same(eager5[0], compiled5[0]))
        self.assertEqual(eager5[1], compiled5[1])
        self.assertEqual(eager5[2], compiled5[2])
        self.assertEqual(counter_multi.frame_count, 1)

        # Different values should NOT recompile
        eager6 = fn_multi(tensor_input, 2, "b")
        compiled6 = opt_fn_multi(tensor_input, 2, "b")
        self.assertTrue(same(eager6[0], compiled6[0]))
        self.assertEqual(eager6[1], compiled6[1])
        self.assertEqual(eager6[2], compiled6[2])
        self.assertEqual(counter_multi.frame_count, 1)

    def test_lazy_constant_before_tensor_in_container_no_recompile(self):
        t = torch.ones(2)
        cases = [
            (lambda t, c: (c, t.sin()), "abc"),
            (lambda t, c: (t.sin(), (c, 1)), "abc"),
            (lambda t, c: [c, t.sin()], "abc"),
            (lambda t, c: {"k": c, "t": t.sin()}, "abc"),
            (lambda t, c: ((c, 1), t.sin()), [3, 4, 5]),
        ]
        for i, (fn, values) in enumerate(cases):
            with self.subTest(case=i):
                torch._dynamo.reset()
                arg_sets = [(t, v) for v in values]
                self._assert_compile_count(fn, arg_sets, expected_frames=1)

    def test_lazy_constant_in_reconstructed_container_no_recompile(self):
        t = torch.ones(2)

        def fn_graph_break(t, c):
            pair = (c, t.sin())
            torch._dynamo.graph_break()
            return pair, t.cos()

        # One graph on each side of the break
        arg_sets = [(t, c) for c in "abc"]
        self._assert_compile_count(fn_graph_break, arg_sets, expected_frames=2)

        def fn_mutation(t, lst, c):
            lst.extend([c, t.sin()])
            return t.cos()

        counter = CompileCounter()
        opt_fn = torch.compile(fn_mutation, backend=counter, fullgraph=True)
        for c in "abc":
            lst = []
            self.assertEqual(opt_fn(t, lst, c), t.cos())
            self.assertEqual(lst, [c, t.sin()])
        self.assertEqual(counter.frame_count, 1)

    def test_lazy_constant_returned_from_export(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.name = "modattr"

            def forward(self, x):
                return x.sin(), self.name, (self.name, 1), "p" + self.name

        x = torch.ones(2)
        gm, _ = torch._dynamo.export(M())(x)
        self.assertEqual(gm(x), M()(x))
        ep = torch.export.export(M(), (x,), strict=True)
        self.assertEqual(ep.module()(x), M()(x))


class ComputedLazyConstantTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _check(self, fn, arg_sets, expected_frames, fullgraph=False):
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=fullgraph)
        for args in arg_sets:
            eager = fn(*args)
            compiled = opt_fn(*args)
            self.assertTrue(same(eager, compiled))
        self.assertEqual(counter.frame_count, expected_frames)

    def test_unused_computed_int_does_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), a + b

        self._check(fn, [(t, 1, 2), (t, 3, 4), (t, 100, -5)], expected_frames=1)

    def test_unused_computed_ops_do_not_recompile(self):
        t = torch.ones(2)
        cases = [
            (lambda t, a, b: (t.sin(), a - b), [(t, 5, 2), (t, 9, 3)]),
            (lambda t, a, b: (t.sin(), a * b), [(t, 5, 2), (t, 9, 3)]),
            (lambda t, a, b: (t.sin(), a + b), [(t, "x", "y"), (t, "p", "q")]),
            (lambda t, a, b: (t.sin(), a & b), [(t, 6, 3), (t, 12, 10)]),
            (lambda t, a, b: (t.sin(), a | b), [(t, 6, 3), (t, 12, 10)]),
            (lambda t, a, b: (t.sin(), a ^ b), [(t, 6, 3), (t, 12, 10)]),
            (lambda t, a, b: (t.sin(), a == b), [(t, 1, 1), (t, 1, 2)]),
            (lambda t, a, b: (t.sin(), a != b), [(t, 1, 1), (t, 1, 2)]),
            (lambda t, a, b: (t.sin(), a < b), [(t, 1, 2), (t, 3, 2)]),
            (lambda t, a, b: (t.sin(), a <= b), [(t, 1, 2), (t, 3, 2)]),
            (lambda t, a, b: (t.sin(), a > b), [(t, 1, 2), (t, 3, 2)]),
            (lambda t, a, b: (t.sin(), a >= b), [(t, 1, 2), (t, 3, 2)]),
            (lambda t, a, b: (t.sin(), a < b), [(t, "x", "y"), (t, "p", "q")]),
        ]
        for i, (fn, arg_sets) in enumerate(cases):
            with self.subTest(case=i):
                torch._dynamo.reset()
                self._check(fn, arg_sets, expected_frames=1)

    def test_unused_computed_inplace_op_does_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a, b):
            a += b
            return t.sin(), a

        self._check(fn, [(t, 1, 2), (t, 3, 4)], expected_frames=1)

    def test_unused_computed_inplace_bitwise_does_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a, b):
            a &= b
            return t.sin(), a

        self._check(fn, [(t, 6, 3), (t, 12, 10)], expected_frames=1)

    def test_unused_computed_inplace_division_does_not_recompile(self):
        t = torch.ones(2)

        def floordiv(t, a):
            a //= 2
            return t.sin(), a

        def mod(t, a):
            a %= 4
            return t.sin(), a

        def truediv(t, a):
            a /= 2.0
            return t.sin(), a

        cases = [
            (floordiv, [(t, 7), (t, 9)]),
            (mod, [(t, 7), (t, 9)]),
            (truediv, [(t, 7.0), (t, 9.0)]),
        ]
        for fn, arg_sets in cases:
            with self.subTest(name=fn.__name__):
                torch._dynamo.reset()
                self._check(fn, arg_sets, expected_frames=1)

    def test_unused_unary_ops_do_not_recompile(self):
        t = torch.ones(2)
        cases = [
            ("neg_int", lambda t, a: (t.sin(), -a), [(t, 5), (t, 9)]),
            ("pos_int", lambda t, a: (t.sin(), +a), [(t, 5), (t, 9)]),
            ("abs_int", lambda t, a: (t.sin(), abs(a)), [(t, -5), (t, 9)]),
            ("not_int", lambda t, a: (t.sin(), not a), [(t, 5), (t, 0)]),
            ("invert_int", lambda t, a: (t.sin(), ~a), [(t, 5), (t, 9)]),
            ("neg_float", lambda t, a: (t.sin(), -a), [(t, 5.5), (t, -9.25)]),
            ("neg_bool", lambda t, a: (t.sin(), -a), [(t, True), (t, False)]),
            ("not_bool", lambda t, a: (t.sin(), not a), [(t, True), (t, False)]),
            ("not_str", lambda t, a: (t.sin(), not a), [(t, "x"), (t, "")]),
        ]
        for name, fn, arg_sets in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()
                self._check(fn, arg_sets, expected_frames=1)

    @torch._dynamo.config.patch(specialize_int=False, assume_static_by_default=False)
    def test_unary_symbolic_operand_realizes(self):
        t = torch.ones(3)
        cases = [
            ("neg", lambda t, a: t * (-a)),
            ("pos", lambda t, a: t * (+a)),
            ("abs", lambda t, a: t * abs(a)),
            ("not", lambda t, a: t * (not a)),
            ("invert", lambda t, a: t * (~a)),
        ]
        for name, fn in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()
                self._check(fn, [(t, 5), (t, 7)], expected_frames=1)

    def test_unary_type_error_surfaces(self):
        t = torch.ones(2)
        cases = [("neg", lambda a: -a), ("pos", lambda a: +a), ("abs", abs)]
        for name, unary in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()

                def fn(t, a):
                    return t.sin(), unary(a)

                opt_fn = torch.compile(fn, backend="eager")
                with self.assertRaisesRegex(TypeError, "bad operand type"):
                    opt_fn(t, "x")

    def test_unused_builtin_fns_do_not_recompile(self):
        t = torch.ones(2)
        cases = [
            ("len_str", lambda t, a: (t.sin(), len(a)), [(t, "xy"), (t, "pqr")]),
            ("str_int", lambda t, a: (t.sin(), str(a)), [(t, 5), (t, 9)]),
            ("bool_int", lambda t, a: (t.sin(), bool(a)), [(t, 5), (t, 0)]),
            ("min_int", lambda t, a, b: (t.sin(), min(a, b)), [(t, 1, 2), (t, 9, 3)]),
            ("max_int", lambda t, a, b: (t.sin(), max(a, b)), [(t, 1, 2), (t, 9, 3)]),
        ]
        for name, fn, arg_sets in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()
                self._check(fn, arg_sets, expected_frames=1)

    def test_min_max_mixed_types_recompile(self):
        t = torch.ones(2)

        def fn(t, flag):
            if isinstance(max(flag, 0.5), bool):
                return t + 1
            return t - 1

        self._check(fn, [(t, True), (t, False)], expected_frames=2)

    def test_str_on_symbolic_int_compiles(self):
        t = torch.ones(2)
        d = {str(i): i for i in range(4)}

        def fn(t, idx):
            return t.relu() * d[str(idx)]

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for idx in range(4):
            self.assertEqual(fn(t, idx), opt_fn(t, idx))
        self.assertGreater(counter.frame_count, 1)

    def test_builtin_fn_in_branch_recompiles(self):
        t = torch.ones(2)

        def fn(t, a):
            if len(a) > 2:
                return t + 1
            return t - 1

        self._check(fn, [(t, "xy"), (t, "pqrs")], expected_frames=2)

    def test_len_on_int_falls_back(self):
        t = torch.ones(2)

        def fn(t, a):
            try:
                return t.sin(), len(a)
            except TypeError:
                return t.cos(), 0

        self._check(fn, [(t, 1), (t, 2)], expected_frames=2)

    def test_unary_op_in_branch_recompiles(self):
        t = torch.ones(2)

        def fn(t, a):
            if -a < 0:
                return t + 1
            return t - 1

        self._check(fn, [(t, 5), (t, -5)], expected_frames=2)

    def test_chained_unary_binary_does_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), -(a + b) * 2

        self._check(fn, [(t, 1, 2), (t, 7, 5)], expected_frames=1)

    def test_unused_division_recompiles(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), a / b

        self._check(fn, [(t, 4, 2), (t, 9, 3)], expected_frames=2)

    def test_unused_constant_divisor_does_not_recompile(self):
        t = torch.ones(2)
        cases = [
            ("floordiv_int", lambda t, a: (t.sin(), a // 2), [(t, 7), (t, 9)]),
            ("mod_int", lambda t, a: (t.sin(), a % 4), [(t, 7), (t, 9)]),
            ("truediv_float", lambda t, a: (t.sin(), a / 2.0), [(t, 7.0), (t, 9.0)]),
            ("floordiv_float", lambda t, a: (t.sin(), a // 2.0), [(t, 7.5), (t, 9.5)]),
            ("mod_float", lambda t, a: (t.sin(), a % 2.0), [(t, 7.5), (t, 9.5)]),
            ("truediv_float_int", lambda t, a: (t.sin(), a / 2), [(t, 7.0), (t, 9.0)]),
            ("floordiv_sum", lambda t, a: (t.sin(), (a + 1) // 2), [(t, 7), (t, 9)]),
            ("floordiv_by_int", lambda t, a: (t.sin(), a // 2), [(t, 7.5), (t, 9.5)]),
            ("mod_by_int", lambda t, a: (t.sin(), a % 4), [(t, 7.5), (t, 9.5)]),
        ]
        for name, fn, arg_sets in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()
                self._check(fn, arg_sets, expected_frames=1)

    def test_unused_mixed_type_division_recompiles(self):
        t = torch.ones(2)
        cases = [
            ("floordiv", lambda t, a: (t.sin(), a // 2.0), [(t, 7), (t, 9)]),
            ("mod", lambda t, a: (t.sin(), a % 2.0), [(t, 7), (t, 9)]),
            ("bool", lambda t, a: (t.sin(), a // 2.0), [(t, True), (t, False)]),
        ]
        for name, fn, arg_sets in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()
                self._check(fn, arg_sets, expected_frames=2)

    def test_unused_int_truediv_recompiles(self):
        t = torch.ones(2)

        def fn(t, a):
            return t.sin(), a / 2

        self._check(fn, [(t, 7), (t, 9)], expected_frames=2)

    def test_unused_lazy_divisor_recompiles(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), a // b

        self._check(fn, [(t, 7, 2), (t, 7, 4)], expected_frames=2)

    def test_unused_computed_divisor_recompiles(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), a // (b + 1)

        self._check(fn, [(t, 7, 1), (t, 7, 3)], expected_frames=2)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_lazy_divisor_zero_raises_in_traced_handler(self):
        # a dynamic b sends 7 // 0 to eager (pre-existing); keep b static
        t = torch.ones(2)

        def fn(t, a, b):
            try:
                r = a // b
            except ZeroDivisionError:
                r = -1
            return t.sin(), r

        self._check(fn, [(t, 7, 2), (t, 7, 0)], expected_frames=2)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_lazy_int_overflow_raises_in_traced_handler(self):
        # a dynamic a falls back to eager; keep a static
        t = torch.ones(2)

        def truediv(t, a):
            try:
                r = a / 2
            except OverflowError:
                r = -1
            return t.sin(), r

        def floordiv(t, a):
            try:
                r = a // 2.0
            except OverflowError:
                r = -1
            return t.sin(), r

        for fn in (truediv, floordiv):
            with self.subTest(name=fn.__name__):
                torch._dynamo.reset()
                self._check(fn, [(t, 7), (t, 10**400)], expected_frames=2)

    def test_unused_comparison_does_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), a + 1 == b

        self._check(fn, [(t, 1, 2), (t, 3, 4), (t, 5, 0)], expected_frames=1)

    @torch._dynamo.config.patch(specialize_int=False, assume_static_by_default=False)
    def test_symbolic_operand_realizes(self):
        t = torch.ones(3)
        cases = [
            ("and", lambda t, a, b: t * (a & b)),
            ("or", lambda t, a, b: t * (a | b)),
            ("xor", lambda t, a, b: t * (a ^ b)),
            ("lt", lambda t, a, b: t * (a < b)),
            ("eq", lambda t, a, b: t * (a == b)),
            ("floordiv", lambda t, a, b: t * (a // 2)),
            ("mod", lambda t, a, b: t * (a % 4)),
        ]
        for name, fn in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()
                opt_fn = torch.compile(fn, backend="eager")
                for a, b in ((6, 3), (12, 12), (10, 20)):
                    self.assertTrue(same(fn(t, a, b), opt_fn(t, a, b)))

    @torch._dynamo.config.patch(specialize_float=False, assume_static_by_default=False)
    def test_symbolic_float_operand_realizes(self):
        t = torch.ones(3)
        cases = [
            ("truediv", lambda t, a: t * (a / 2.0)),
            ("floordiv", lambda t, a: t * (a // 2.0)),
            ("mod", lambda t, a: t * (a % 2.0)),
        ]
        for name, fn in cases:
            with self.subTest(name=name):
                torch._dynamo.reset()
                opt_fn = torch.compile(fn, backend="eager")
                for a in (6.5, 13.0, 10.25):
                    self.assertTrue(same(fn(t, a), opt_fn(t, a)))

    def test_operand_type_change_recompiles(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), a + b

        self._check(fn, [(t, 1, 2), (t, 3, 4), (t, 1.5, 2.5)], expected_frames=2)

    def test_operand_type_change_in_reconstructed_container_recompiles(self):
        # The tensor ahead of the computed constant keeps the container from
        # being loaded as a constant, so the constant is recomputed in output bytecode
        t = torch.ones(2)

        def to_str(a):
            try:
                return "p" + a
            except TypeError:
                return "int"

        def fn_extend(t, a, lst):
            lst.extend([t.sin(), to_str(a)])
            return t.cos()

        def fn_setitem(t, a, d):
            d["v"] = (t.sin(), to_str(a))
            return t.cos()

        for fn, make in [(fn_extend, list), (fn_setitem, dict)]:
            with self.subTest(fn=fn.__name__):
                torch._dynamo.reset()
                counter = CompileCounter()
                opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
                for a in ["x", "y", 1]:
                    eager_out, compiled_out = make(), make()
                    self.assertEqual(opt_fn(t, a, compiled_out), fn(t, a, eager_out))
                    self.assertEqual(compiled_out, eager_out)
                self.assertEqual(counter.frame_count, 2)

        def fn_graph_break(t, a):
            pair = (t.sin(), to_str(a))
            torch._dynamo.graph_break()
            return pair

        torch._dynamo.reset()
        self._check(fn_graph_break, [(t, "x"), (t, "y"), (t, 1)], expected_frames=2)

    def test_chained_computed_constants_do_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), (a + b) * 2 - a

        self._check(fn, [(t, 1, 2), (t, 7, 5)], expected_frames=1)

    def test_long_left_associated_chain_no_recursion_error(self):
        t = torch.ones(2)

        def fn(t, vals):
            total = 0
            for v in vals:
                total = total + v
            return t.sin(), total

        n = 300
        arg_sets = [(t, list(range(n))), (t, list(range(1, n + 1)))]
        self._check(fn, arg_sets, expected_frames=2)

    def test_recursion_limit_sized_chain_no_recursion_error(self):
        t = torch.ones(2)

        def fn(t, vals):
            total = 0
            for v in vals:
                total = total + v
            return t.sin(), total

        n = sys.getrecursionlimit()
        arg_sets = [(t, list(range(n))), (t, list(range(1, n + 1)))]
        self._check(fn, arg_sets, expected_frames=2)

    @torch._dynamo.config.patch(computed_lazy_constant_max_nodes=2)
    def test_over_budget_chain_falls_back_to_guards(self):
        t = torch.ones(2)

        def fn(t, a):
            return t.sin(), a + a + a + a

        self._check(fn, [(t, 1), (t, 2)], expected_frames=2)

    @torch._dynamo.config.patch(computed_lazy_constant_max_nodes=0)
    def test_disabled_computed_lazy_constant_installs_guards(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t.sin(), a + b

        self._check(fn, [(t, 1, 2), (t, 3, 4)], expected_frames=2)

    def test_sourceless_constant_subclass_operand_realizes(self):
        # Output bytecode cannot rebuild a subclass instance created in the
        # frame, so these fall back to guarding the lazy operand's value
        t = torch.ones(2)
        cases = [
            (lambda t, a: (t.sin(), _StrSubclass("p") + a), "xyz", 3),
            (lambda t, a: (t.sin(), a + _StrSubclass("p")), "xyz", 3),
            (lambda t, a: (t.sin(), (_StrSubclass("p") + a) + a), "xyz", 3),
            (lambda t, a: (t.sin(), _StrSubclass("p") == a), "xpz", 3),
            (lambda t, a: (t.sin(), _IntSubclass(2) * a), (5, 6, 7), 2),
            (lambda t, a: (t.sin(), _FloatSubclass(0.5) + a), (1.5, 2.5, 3.5), 2),
        ]
        for i, (fn, values, expected_frames) in enumerate(cases):
            with self.subTest(case=i):
                torch._dynamo.reset()
                arg_sets = [(t, v) for v in values]
                self._check(fn, arg_sets, expected_frames, fullgraph=True)

    def test_sourced_constant_subclass_operand_does_not_recompile(self):
        t = torch.ones(2)
        cases = [
            (lambda t, a: (t.sin(), _GLOBAL_STR_SUBCLASS + a), "xyz"),
            (lambda t, a: (t.sin(), _GLOBAL_INT_SUBCLASS * a), (5, 6, 7)),
        ]
        for i, (fn, values) in enumerate(cases):
            with self.subTest(case=i):
                torch._dynamo.reset()
                arg_sets = [(t, v) for v in values]
                self._check(fn, arg_sets, expected_frames=1, fullgraph=True)

    def test_unused_computed_before_tensor_in_container_does_not_recompile(self):
        t = torch.ones(2)
        cases = [
            (lambda t, a: ("p" + a, t.sin()), "abc"),
            (lambda t, a: (t.sin(), ("p" + a, 1)), "abc"),
            (lambda t, a: ["p" + a, t.sin()], "abc"),
            (lambda t, a: {"k": "p" + a, "t": t.sin()}, "abc"),
            (lambda t, a: ((a + 1, 1), t.sin()), [3, 4, 5]),
        ]
        for i, (fn, values) in enumerate(cases):
            with self.subTest(case=i):
                torch._dynamo.reset()
                arg_sets = [(t, v) for v in values]
                self._check(fn, arg_sets, expected_frames=1, fullgraph=True)

    def test_unused_computed_in_returned_closure_does_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a):
            b = "p" + a
            return (lambda: (a, b)), t.sin()

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for a in "abc":
            g, out = opt_fn(t, a)
            self.assertEqual(g(), (a, "p" + a))
            self.assertEqual(out, t.sin())
        self.assertEqual(counter.frame_count, 1)

    def test_computed_constant_in_branch_recompiles(self):
        t = torch.ones(2)

        def fn(t, a, b):
            if a + b > 5:
                return t + 1
            return t - 1

        self._check(fn, [(t, 1, 2), (t, 7, 5)], expected_frames=2)

    def test_division_in_branch_recompiles(self):
        t = torch.ones(2)

        def fn(t, a):
            if a // 2 > 3:
                return t + 1
            return t - 1

        self._check(fn, [(t, 7), (t, 9)], expected_frames=2)

    def test_computed_constant_in_tensor_math_recompiles(self):
        t = torch.ones(2)

        def fn(t, a, b):
            return t * (a + b)

        self._check(fn, [(t, 1.5, 2.0), (t, 3.25, 4.0)], expected_frames=2)

    def test_division_in_tensor_math_recompiles(self):
        t = torch.ones(2)

        def fn(t, a):
            return t * (a / 2.0)

        self._check(fn, [(t, 1.5), (t, 3.25)], expected_frames=2)

    def test_computed_constant_as_dict_key_realizes(self):
        t = torch.ones(2)

        def fn(t, a, b):
            d = {a + b: t}
            return d[a + b].sin()

        self._check(fn, [(t, 1, 2), (t, 3, 4)], expected_frames=2)

    def test_computed_constant_as_list_index_realizes(self):
        t = torch.ones(2)

        def fn(t, a, b):
            lst = [t, t + 1, t + 2]
            return lst[a + b]

        self._check(fn, [(t, 0, 1), (t, 1, 1)], expected_frames=2)

    def test_computed_constant_type_query_does_not_recompile(self):
        t = torch.ones(2)

        def fn(t, a, b):
            c = a + b
            if isinstance(c, str):
                return t.sin(), c
            return t.cos(), c

        self._check(fn, [(t, "a", "b"), (t, "c", "d")], expected_frames=1)


if __name__ == "__main__":
    run_tests()
