# Owner(s): ["module: dynamo"]
import collections
import enum
import functools
import operator
import random
import re
import types
import typing
import unittest
import weakref
from functools import cache
from unittest import mock

import numpy as np

import torch
import torch._dynamo
import torch._dynamo.config
import torch._dynamo.test_case
import torch._dynamo.testing
import torch._logging
from torch._dynamo.eval_frame import (
    _get_cache_entries_for_region,
    _get_total_cache_entry_count,
)
from torch._dynamo.exc import FailOnRecompileLimitHit
from torch._dynamo.types import FrameAction, FrameExecStrategy
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)
from torch.testing._internal.logging_utils import kwargs_to_settings, log_settings
from torch.utils._ordered_set import OrderedSet


device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)


class RecompileUxTests(torch._dynamo.test_case.TestCase):
    # TODO(whc) dynamo actually recompiles one more time than the cache limit
    cache_limit = 1

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._exit_stack.enter_context(
            torch._dynamo.config.patch("recompile_limit", cls.cache_limit)
        )

    def test_drop_cache_on_skip(self):
        def model(x, i):
            return x + i

        attached = False
        triggered = False

        def trigger():
            nonlocal triggered
            triggered = True

        def compiler(gm, input):
            nonlocal attached
            f = gm.forward
            if attached:
                raise AssertionError("Expected not attached")
            # NB: making this a weakref.ref causes the cycle to no
            # longer be promptly GC'ed
            weakref.finalize(f, trigger)
            attached = True
            return f

        x = torch.randn(2)
        for i in range(2):
            opt_model = torch.compile(model, backend=compiler)
            opt_model(x, i)

        self.assertTrue(triggered)

    def test_loop_torture(self):
        def loop_torture(input, iters):
            out = input
            # randint itself causes one graph break
            for _ in range(iters):
                out += input
            return out

        compile_counter = torch._dynamo.testing.CompileCounter()
        for _ in range(10):
            x = torch.randn(3)
            iters = torch.randint(low=0, high=1000, size=())
            opt_loop_torture = torch.compile(loop_torture, backend=compile_counter)
            opt_loop_torture(x, iters)

        # Currently, we recompile each time,
        # We'd probably like to bail out quickly and warn
        # TODO(whc) these checks fail on py37.  Why?
        # self.assertEqual(counters["frames"]["total"], 2 + self.cache_limit)
        # self.assertEqual(counters["frames"]["ok"], 1 + self.cache_limit)

        # compile_counter only sees frames that were fed to the backend compiler,
        # which is a subset of counters["frames"]["ok"] -- probably because
        # counters["frames"]["ok"] includes frames not containing torch ops?
        self.assertEqual(compile_counter.frame_count, self.cache_limit)

    @torch._dynamo.config.patch("automatic_dynamic_shapes", False)
    def test_dynamic_input(self):
        def model(input):
            return input + input

        expected_recompiles = 2
        compile_counter = torch._dynamo.testing.CompileCounter()
        with torch._dynamo.config.patch("recompile_limit", expected_recompiles):
            with self.assertLogs(logger="torch._dynamo", level="WARNING") as logs:
                for _ in range(10):
                    bsz = torch.randint(low=0, high=1000, size=())
                    x = torch.randn((bsz, 3, 4))
                    opt_model = torch.compile(model, backend=compile_counter)
                    opt_model(x)

        self.assertEqual(compile_counter.frame_count, expected_recompiles)
        self.assertEqual(len(logs.records), 1)
        print(logs.records[0])
        self.assertTrue(
            logs.records[0]
            .getMessage()
            .startswith("torch._dynamo hit config.recompile_limit")
        )

    @unittest.skipIf(
        not torch.cuda.is_available() and not torch.xpu.is_available(),
        "requires cuda or xpu",
    )
    def test_nvfuser_guards(self):
        # we may want to model dynamo's guards sufficiently after nvfuser's ProfilingExecutor guards
        # such that we ensure dynamo is in charge of all the recompilations at the top level,
        # and we could thus simplify the underlying torchscript executor
        def func(a, b, c):
            return a + b * c

        a = torch.rand(3, 4, 5, device=device_type)
        b = torch.rand(3, 4, 5, device=device_type)
        b_v = torch.rand(3, 5, 4, device=device_type).view(3, 4, 5)
        b_p = torch.rand(3, 5, 4, device=device_type).permute(0, 2, 1)
        c = torch.rand(3, 4, 5, device=device_type)
        compile_counter = torch._dynamo.testing.CompileCounter()

        with torch._dynamo.config.patch("recompile_limit", 2):
            opt_func = torch.compile(func, backend=compile_counter)
            opt_func(a, b, c)  # warmup
            self.assertEqual(compile_counter.frame_count, 1)

            opt_func(a, b, c)  # no guard fail or recompile
            self.assertEqual(compile_counter.frame_count, 1)

            opt_func(a, b_v, c)  # a view should not cause nvfuser recompile
            self.assertEqual(compile_counter.frame_count, 1)

            opt_func(a, b_p, c)  # a permutation should cause recompile
            self.assertEqual(compile_counter.frame_count, 2)

    def assert_single_log_contains(self, logs, contains_str):
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(
            logs.records[0].getMessage().find(contains_str) > 0,
            msg=lambda msg: f'{msg}\nExpected to find "{contains_str}" in log "{logs.records[0].getMessage()}"',
        )

    def test_verbose_tensor_check(self):
        def func(a):
            # Warning: choose a function here whose meta implementation lives
            # entirely in C++.  If you do a Python one, Dynamo will dive into
            # torch._refs which is OK but it will muddy up the warnings
            return torch.add(a, 4)

        def cache_fail_test(cached_input, missed_input, expected_failure):
            # TODO(whc) maybe its hacky to have a 'test within a test' but this seemed convenient
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            opt_func = torch.compile(func, backend="eager")
            # warmup
            opt_func(cached_input)

            with self.assertLogs(logger="torch._dynamo", level="WARNING") as logs:
                opt_func = torch.compile(func, backend="eager")
                opt_func(missed_input)
            self.assert_single_log_contains(logs, expected_failure)

        a = torch.rand(3, 4, 5)
        cache_fail_test(
            a,
            a[0:2, :, :],
            "tensor 'a' size mismatch at index 0. expected 3, actual 2",
        )
        cache_fail_test(
            a,
            a.clone().as_strided((3, 4, 5), stride=(1, 3, 12)),
            "tensor 'a' stride mismatch at index 0. expected 20, actual 1",
        )
        cache_fail_test(a, a[0, :, :], "tensor 'a' rank mismatch. expected 3, actual 2")
        cache_fail_test(a, a.to("meta"), "tensor 'a' dispatch key set mismatch.")
        cache_fail_test(
            a,
            a.to(torch.float16),
            "tensor 'a' dtype mismatch. expected Float, actual Half",
        )
        a_grad = a.clone()
        a_grad.requires_grad = True
        cache_fail_test(
            a,
            a_grad,
            "tensor 'a' requires_grad mismatch. expected requires_grad=0",
        )

    def test_mismatched_type(self):
        a = torch.rand(3, 4, 5)
        b = torch.rand(3, 4, 5)

        def func(a, b):
            return a + b

        opt_func = torch.compile(func, backend="eager")
        # warmup
        opt_func(a, b)

        with self.assertLogs(logger="torch._dynamo", level="WARNING") as logs:
            opt_func = torch.compile(func, backend="eager")
            opt_func(a, 1)
        self.assert_single_log_contains(
            logs,
            "expected type of 'b' to be <class 'torch.Tensor'>, but found <class 'int'>",
        )

    def test_mismatched_tensor_type(self):
        a = torch.rand(3, 4, 5)
        b_parameter = torch.nn.Parameter(torch.rand(3, 4, 5))
        b_tensor = torch.rand(3, 4, 5)

        def func(a, b):
            return a + b

        opt_func = torch.compile(func, backend="eager")
        # warmup
        opt_func(a, b_parameter)

        with self.assertLogs(logger="torch._dynamo", level="WARNING") as logs:
            opt_func = torch.compile(func, backend="eager")
            opt_func(a, b_tensor)
        self.assert_single_log_contains(
            logs,
            "expected type of 'b' to be <class 'torch.nn.parameter.Parameter'>, but found <class 'torch.Tensor'>",
        )

    @torch._dynamo.config.patch(recompile_limit=1, fail_on_recompile_limit_hit=True)
    def test_fail_on_recompile_limit_hit(self):
        @torch.compile(backend="eager")
        def func(b, a):
            if a:
                return b * 2
            else:
                return b + 1

        func(torch.randn(5), True)
        with self.assertRaises(FailOnRecompileLimitHit):
            func(torch.randn(5), False)

    @torch._dynamo.config.patch("recompile_limit", 32)
    def test_multiple_guard_fails(self):
        failure_reasons = []

        def guard_fail_fn(failure):
            failure_reasons.append(failure[0])

        def f(x):
            return torch.relu(x)

        opt_f = torch._dynamo.optimize(
            backend="eager", guard_fail_fn=guard_fail_fn, dynamic=False
        )(f)

        for i in range(5):
            failure_reasons.clear()
            opt_f(torch.randn(8 + i))

        failure_str = "\n".join(failure_reasons)
        for line in [
            "tensor 'x' size mismatch at index 0. expected 11, actual 12",
            "tensor 'x' size mismatch at index 0. expected 10, actual 12",
            "tensor 'x' size mismatch at index 0. expected 9, actual 12",
            "tensor 'x' size mismatch at index 0. expected 8, actual 12",
        ]:
            self.assertIn(
                line,
                failure_str,
            )

    @torch._dynamo.config.patch("recompile_limit", 32)
    def test_multiple_guard_fails_report_all(self):
        with log_settings(kwargs_to_settings(recompiles_verbose=True)):
            failure_reasons = []

            def guard_fail_fn(failure):
                failure_reasons.append(failure[0])

            def f(x):
                return torch.ones(len(x), x[-1])

            opt_f = torch._dynamo.optimize(
                backend="eager", guard_fail_fn=guard_fail_fn, dynamic=False
            )(f)

            opt_f([4, 5, 6])

            def filter_reasons():
                return "\n".join(
                    [
                        line
                        for line in "\n".join(failure_reasons).splitlines()
                        if not line.startswith("___check_type_id")
                    ]
                )

            failure_reasons.clear()
            opt_f([7, 8])

            for line in ["len(x) == 3"]:
                self.assertIn(line, filter_reasons())

            failure_reasons.clear()
            opt_f([9])

            for line in ["len(x) == 2", "len(x) == 3"]:
                self.assertIn(line, filter_reasons())

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_helper_forwarded_recompile_hint(self):
        reasons = []

        def fn(xs):
            return torch.stack(xs)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        compiled([torch.randn(3), torch.randn(3)])
        compiled([torch.randn(3)])

        self.assertEqual(len(reasons), 1)
        self.assertIn("Dynamo unrolled", reasons[0])
        self.assertIn("captured its positional layout", reasons[0])
        self.assertIn("Changing the length forces a recompile", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_container_subclass_recompile_hints(self):
        class MyTuple(tuple):
            __slots__ = ()

        class OtherTuple(tuple):
            __slots__ = ()

        class MyList(list):
            pass

        class OtherList(list):
            pass

        class MyDeque(collections.deque):
            pass

        class OtherDeque(collections.deque):
            pass

        class MySet(set):
            pass

        class OtherSet(set):
            pass

        class MyFrozenset(frozenset):
            pass

        class OtherFrozenset(frozenset):
            pass

        indexed = (
            "Dynamo unrolled 'a' positionally and captured its positional layout. "
            "For tensor indexing, this length is part of the result shape; otherwise "
            "the full-layout guard may be overconservative. Changing the length "
            "forces a recompile."
        )
        deque = (
            "Dynamo unrolled 'a' positionally and captured its positional layout. "
            "Changing the length forces a recompile, even when the compiled code "
            "uses only part of the deque."
        )
        snapshot = (
            "Dynamo snapshotted 'a' as a set. Adding or removing any item changes "
            "that snapshot and forces a recompile, even when the compiled code uses "
            "only part of the set."
        )
        cases = [
            (MyTuple((1, 2)), MyTuple((1, 2, 3)), indexed),
            (MyList([1, 2]), MyList([1, 2, 3]), indexed),
            (MyDeque([1, 2]), MyDeque([1, 2, 3]), deque),
            (MySet({1, 2}), MySet({1, 2, 3}), snapshot),
            (MyFrozenset({1, 2}), MyFrozenset({1, 2, 3}), snapshot),
            (
                MyTuple((1, 2)),
                OtherTuple((1, 2)),
                "Dynamo compiled this call for `a` as a `MyTuple`. Passing a "
                "different sequence type would change how items are indexed.",
            ),
            (
                MyList([1, 2]),
                OtherList([1, 2]),
                "Dynamo compiled this call for `a` as a `MyList`. Passing a "
                "different sequence type would change how items are indexed.",
            ),
            (
                MyDeque([1, 2]),
                OtherDeque([1, 2]),
                "Dynamo compiled this call for `a` as a `MyDeque`. Passing a "
                "different sequence type would change how items are indexed.",
            ),
            (
                MySet({1, 2}),
                OtherSet({1, 2}),
                "Dynamo compiled this call for `a` as a `MySet`. Passing a "
                "different set type would change how items are ordered and looked up.",
            ),
            (
                MyFrozenset({1, 2}),
                OtherFrozenset({1, 2}),
                "Dynamo compiled this call for `a` as a `MyFrozenset`. Passing a "
                "different set type would change how items are ordered and looked up.",
            ),
        ]

        def fn(x, a):
            return x + len(a)

        for first, second, hint in cases:
            with self.subTest(first=type(first).__name__, second=type(second).__name__):
                torch._dynamo.reset()
                reasons = []
                compiled = torch._dynamo.optimize(
                    "eager",
                    guard_fail_fn=lambda failure: reasons.append(failure.reason),
                )(fn)
                x = torch.randn(3)
                compiled(x, first)
                compiled(x, second)
                self.assertEqual(len(reasons), 1)
                self.assertIn(hint, reasons[0])

    @torch._dynamo.config.patch(recompile_limit=2)
    def test_stateful_object_recompile_hints(self):
        Color = enum.Enum("Color", "RED BLUE")
        FirstError = type("FirstError", (Exception,), {})
        SecondError = type("SecondError", (Exception,), {})

        cases = [
            (
                lambda: re.compile("a"),
                lambda: re.compile("b"),
                "exact regex object",
            ),
            (
                lambda: torch.profiler.record_function("first"),
                lambda: torch.profiler.record_function("second"),
                "profiler record object",
            ),
            (lambda: Color.RED, lambda: Color.BLUE, "enum-like value"),
            (
                lambda: typing.List,  # noqa: UP006
                lambda: typing.Dict,  # noqa: UP006
                "typing form",
            ),
            (
                lambda: torch.optim.SGD([torch.nn.Parameter(torch.randn(3))], lr=0.01),
                lambda: torch.optim.SGD([torch.nn.Parameter(torch.randn(3))], lr=0.02),
                "optimizer",
            ),
            (lambda: FirstError, lambda: SecondError, "exception class"),
            (
                lambda: random.Random(),
                lambda: random.SystemRandom(),
                "random-number-generator type",
            ),
            (
                lambda: property(lambda self: 1),
                lambda: classmethod(lambda cls: 1),
                "descriptor type",
            ),
            (
                lambda: types.SimpleNamespace(),
                lambda: object(),
                "user-defined object",
            ),
            (lambda: object(), lambda: 1, "plain `object` instance"),
            (lambda: torch.Event(), lambda: object(), "event type"),
            (
                lambda: torch._C.DispatchKeySet(torch._C.DispatchKey.CPU),
                lambda: torch._C.DispatchKeySet(torch._C.DispatchKey.AutogradCPU),
                "dispatch key set",
            ),
        ]

        for first_factory, second_factory, expected_hint in cases:
            with self.subTest(expected_hint):
                torch._dynamo.reset()
                reasons = []
                first = first_factory()

                def fn(x, obj):
                    return x + int(obj is first)

                compiled = torch._dynamo.optimize(
                    "eager",
                    guard_fail_fn=lambda failure: reasons.append(failure.reason),
                    dynamic=True,
                )(fn)
                x = torch.randn(3)
                compiled(x, first)
                compiled(x, second_factory())

                self.assertEqual(len(reasons), 1)
                self.assertIn(expected_hint, reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_list_tensor_index_recompile_hint(self):
        reasons = []

        def fn(x, idx):
            return x[idx]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.arange(12).reshape(4, 3)
        compiled(x, [0, 2])
        compiled(x, [0, 1, 2])

        self.assertEqual(len(reasons), 1)
        self.assertIn("For list/tuple tensor indexing", reasons[0])
        self.assertIn("part of the result shape", reasons[0])
        self.assertIn("positional layout", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_list_partial_use_recompile_hint(self):
        reasons = []

        def fn(x, items):
            return x + items[0]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        items = [1, 2]
        compiled(x, items)
        items.append(99)
        compiled(x, items)

        self.assertEqual(len(reasons), 1)
        self.assertIn("full-layout guard may be overconservative", reasons[0])
        self.assertIn("positional layout", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_alias_recompile_hint(self):
        reasons = []

        def fn(x, y):
            return x + y

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, x)
        compiled(x, torch.randn(3))

        self.assertEqual(len(reasons), 1)
        self.assertIn("used one tracked value for both", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_mapping_proxy_type_recompile_hint(self):
        reasons = []

        def fn(x, m):
            return x + m["a"]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, types.MappingProxyType({"a": 2}))
        compiled(x, {"a": 2})

        self.assertEqual(len(reasons), 1)
        self.assertIn("Dynamo traced", reasons[0])
        self.assertIn("`mappingproxy`", reasons[0])
        self.assertNotIn("keys", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_mapping_proxy_keys_recompile_hint(self):
        reasons = []

        def fn(x, m):
            return x + m["a"]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        mapping = {"a": 2, "b": 3}
        proxy = types.MappingProxyType(mapping)
        compiled(x, proxy)
        mapping["c"] = 4
        compiled(x, proxy)

        self.assertEqual(len(reasons), 1)
        self.assertIn("full-key guard may be overconservative", reasons[0])
        self.assertIn("please open a PyTorch issue", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_dict_subclass_unrelated_attribute_recompile_hint(self):
        reasons = []
        exported_guards = []

        class MyDict(dict):
            def __init__(self, *args, foo=1, **kwargs):
                super().__init__(*args, **kwargs)
                self.foo = foo

        def fn(x, d):
            return x + d.foo

        compiled = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
            guard_export_fn=lambda guards: exported_guards.extend(guards),
        )(fn)
        x = torch.randn(3)
        d = MyDict({"a": 1, "b": 2}, foo=3)
        compiled(x, d)
        d["unused"] = 99
        compiled(x, d)

        self.assertEqual(len(reasons), 1)
        self.assertIn("len(d) != 2", reasons[0])
        matching_hints = [
            guard.recompile_hint
            for guard in exported_guards
            if guard.recompile_hint is not None
            and "full mapping layout" in guard.recompile_hint
            and "unrelated attributes" in guard.recompile_hint
        ]
        self.assertEqual(len(matching_hints), 1)
        self.assertIn("with its key set", matching_hints[0])
        self.assertNotIn("with 2 keys", matching_hints[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_namedtuple_type_recompile_hint(self):
        reasons = []
        first = collections.namedtuple("A", ["x", "y"])
        second = collections.namedtuple("A", ["y", "x"])

        def fn(x, t):
            return x + t.x

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        tensor = torch.randn(3)
        compiled(tensor, first(1, 2))
        compiled(tensor, second(2, 1))

        self.assertEqual(len(reasons), 1)
        self.assertIn("exact namedtuple type/layout", reasons[0])
        self.assertIn("type/layout. Passing a different", reasons[0])
        self.assertIn("different namedtuple class", reasons[0])
        self.assertNotIn("with 2 fields", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_namedtuple_length_recompile_hint(self):
        reasons = []
        named = collections.namedtuple("A", ["x", "y"])

        def fn(x, t):
            return x + t[0]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        tensor = torch.randn(3)
        compiled(tensor, named(1, 2))
        compiled(tensor, (1, 2, 3))

        self.assertEqual(len(reasons), 1)
        self.assertIn("exact namedtuple type/layout", reasons[0])
        self.assertIn("type/layout. Passing a different", reasons[0])
        self.assertIn("different-length sequence", reasons[0])
        self.assertNotIn("with 2 fields", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_tuple_length_recompile_hint(self):
        reasons = []

        def fn(t):
            return t[0] + t[1]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        compiled((torch.randn(3), torch.randn(3)))
        compiled((torch.randn(3), torch.randn(3), torch.randn(3)))

        self.assertEqual(len(reasons), 1)
        self.assertIn("Dynamo unrolled", reasons[0])
        self.assertIn("positional layout", reasons[0])
        self.assertIn("full-layout guard may be overconservative", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_user_defined_tuple_layout_recompile_hint(self):
        reasons = []

        class MyTuple(tuple):
            __slots__ = ()

        def fn(x, items):
            return x + items[0]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, MyTuple((1, 2)))
        compiled(x, MyTuple((1, 2, 99)))

        self.assertEqual(len(reasons), 1)
        self.assertIn("positional layout", reasons[0])
        self.assertIn("full-layout guard may be overconservative", reasons[0])
        self.assertNotIn("2-item layout", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_user_defined_constant_repr_recompile_hint(self):
        reasons = []

        class LyingInt(int):
            def __repr__(self):
                raise RuntimeError("__repr__ should not be called")

        def fn(x, n):
            return x + n

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, LyingInt(1))
        compiled(x, LyingInt(2))

        self.assertEqual(len(reasons), 1)
        self.assertIn("constant-like LyingInt", reasons[0])
        self.assertIn("underlying primitive value", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_user_defined_list_layout_recompile_hint(self):
        reasons = []

        class MyList(list):
            pass

        def fn(x, items):
            return x + items[0]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        items = MyList([1, 2])
        compiled(x, items)
        items.append(99)
        compiled(x, items)

        self.assertEqual(len(reasons), 1)
        self.assertIn("positional layout", reasons[0])
        self.assertIn("full-layout guard may be overconservative", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_user_defined_deque_layout_recompile_hint(self):
        reasons = []

        class MyDeque(collections.deque):
            pass

        def fn(x, items):
            return x + items[0]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        items = MyDeque([1, 2])
        compiled(x, items)
        items.append(99)
        compiled(x, items)

        self.assertEqual(len(reasons), 1)
        self.assertIn("positional layout", reasons[0])
        self.assertIn("uses only part of the deque", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_user_defined_set_layout_recompile_hint(self):
        reasons = []

        class MySet(set):
            pass

        def fn(x, items):
            return x + (1 in items)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        items = MySet([1, 2])
        compiled(x, items)
        items.add(99)
        compiled(x, items)

        self.assertEqual(len(reasons), 1)
        self.assertIn("as a set", reasons[0])
        self.assertIn("uses only part of the set", reasons[0])

    @parametrize("set_type", [set, OrderedSet])
    @torch._dynamo.config.patch(recompile_limit=1)
    def test_exact_set_non_literal_layout_recompile_hint(self, set_type):
        reasons = []

        class Marker:
            pass

        marker = Marker()

        def fn(x, items):
            return x + int(marker in items)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        items = set_type((marker, Marker()))
        compiled(x, items)
        items.add(Marker())
        compiled(x, items)

        self.assertEqual(len(reasons), 1)
        self.assertIn("with its item layout", reasons[0])
        self.assertIn("different number of items", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_special_frozenset_layout_recompile_hint(self):
        reasons = []

        def fn(x, ops):
            if torch.add in ops:
                return x + 1
            return x + 2

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, frozenset([torch.add]))
        compiled(x, frozenset([torch.mul]))

        self.assertEqual(len(reasons), 1)
        self.assertIn("exact contents of the frozenset", reasons[0])
        self.assertIn("different frozenset", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_slice_range_type_recompile_hint(self):
        reasons = []

        def fn(x, value):
            return x + value.start + value.stop + value.step

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, range(0, 3, 1))
        compiled(x, slice(0, 3, 1))

        self.assertEqual(len(reasons), 1)
        self.assertIn("Dynamo traced", reasons[0])
        self.assertIn("as a 'range'", reasons[0])
        self.assertIn("Replacing it with a different type", reasons[0])
        self.assertNotIn("bounds", reasons[0])

    @parametrize(
        "first, next_calls, second, remaining, expected_items",
        [
            ((1, 2, 3), 0, (1, 2), 3, "3 items left"),
            ((1, 2, 3), 0, [1, 2, 3], 3, "3 items left"),
            ((1,), 0, (), 1, "1 item left"),
            ((1, 2, 3, 4), 1, (1, 2), 3, "3 items left"),
            # The extra next() clears the exhausted iterator's tuple reference.
            ((1, 2), 3, (1,), 0, "0 items left"),
        ],
    )
    def test_tuple_iterator_length_recompile_hint(
        self, first, next_calls, second, remaining, expected_items
    ):
        reasons = []

        def fn(t, x):
            if len(list(t)) > 2:
                return x * 2
            return x + 1

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        first_iter = iter(first)
        for _ in range(next_calls):
            next(first_iter, None)
        compiled(first_iter, x)
        compiled(iter(second), x)

        self.assertEqual(len(reasons), 1)
        self.assertIn(f"___tuple_iterator_len(t) == {remaining}", reasons[0])
        expected_hint = f"(HINT: Iterator t must be a tuple iterator with {expected_items}; Dynamo specialized the compiled code on the tuple iterator type and remaining count.)"
        self.assertIn(expected_hint, reasons[0])

    @parametrize("use_offset, empty", [(True, False), (False, False), (True, True)])
    @torch._dynamo.config.patch(recompile_limit=2)
    def test_tensor_storage_offset_recompile_hint(self, use_offset, empty):
        reasons = []

        def fn(x):
            offset = x.storage_offset()
            return x + (offset if use_offset else 1)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        base = torch.arange(5)
        first = base[:0] if empty else base[:3]
        second = base[1:1] if empty else base[1:4]
        compiled(first)
        self.assertEqual(compiled(second), fn(second))

        self.assertEqual(len(reasons), 1)
        self.assertIn("x.storage_offset() == 0", reasons[0])
        self.assertIn(
            "(HINT: Dynamo guards this tensor's storage offset because it traced",
            reasons[0],
        )
        self.assertIn("Even empty views can have different offsets", reasons[0])

    @parametrize(
        "use_classmethod,guard_code,hint",
        [
            subtest(
                (
                    False,
                    "type(obj).__mro__[1].SCALE == 2",
                    "(HINT: Dynamo read 'SCALE' through super() as a constant and used its value in the compiled code. It guards that 'type(obj).__mro__[1].SCALE' still has the same type and value, so changing either one recompiles.)",
                ),
                name="instance",
            ),
            subtest(
                (
                    True,
                    "obj.__mro__[1].SCALE == 2",
                    "(HINT: Dynamo read 'SCALE' through super() as a constant and used its value in the compiled code. It guards that 'obj.__mro__[1].SCALE' still has the same type and value, so changing either one recompiles.)",
                ),
                name="classmethod",
            ),
        ],
    )
    def test_super_constant_recompile_hint(self, use_classmethod, guard_code, hint):
        reasons = []

        class Base:
            SCALE = 2

        class Child(Base):
            SCALE = 10

            def scale(self, x):
                return x * super().SCALE

            @classmethod
            def scale_cls(cls, x):
                return x * super().SCALE

        def fn(x, obj):
            return obj.scale_cls(x) if use_classmethod else obj.scale(x)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.ones(3)
        obj = Child if use_classmethod else Child()
        self.assertEqual(compiled(x, obj), fn(x, obj))
        with mock.patch.object(Base, "SCALE", 3):
            self.assertEqual(compiled(x, obj), fn(x, obj))

        self.assertEqual(len(reasons), 1)
        self.assertIn(guard_code, reasons[0])
        self.assertIn(hint, reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_bytes_constant_recompile_hint(self):
        reasons = []

        def fn(x, tag):
            return x + len(tag)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, b"ab")
        compiled(x, b"abc")

        self.assertEqual(len(reasons), 1)
        self.assertIn("tag == b'ab'", reasons[0])
        self.assertIn(
            "Dynamo baked the exact value from `tag` into the graph",
            reasons[0],
        )
        self.assertIn(
            "Changing any part of it changes the traced computation",
            reasons[0],
        )

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_autograd_function_class_recompile_hint(self):
        reasons = []

        class AddOne(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x + 1

        class AddTwo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x + 2

        def fn(x, cls):
            return cls.apply(x)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, AddOne)
        compiled(x, AddTwo)

        self.assertEqual(len(reasons), 1)
        self.assertIn("___check_obj_id(cls", reasons[0])
        self.assertIn(
            "Dynamo traced `cls` as the exact autograd.Function class `AddOne`",
            reasons[0],
        )
        self.assertIn(
            "A different class changes forward/backward behavior",
            reasons[0],
        )

    @parametrize("dynamic,automatic", [(None, True), (False, True), (None, False)])
    @torch._dynamo.config.patch(specialize_int=False, recompile_limit=8)
    def test_static_int_hint_respects_dynamic_policy(self, dynamic, automatic):
        reasons = []
        counter = torch._dynamo.testing.CompileCounter()

        def fn(x, n):
            return x + n

        with torch._dynamo.config.patch(automatic_dynamic_shapes=automatic):
            compiled = torch._dynamo.optimize(
                counter,
                dynamic=dynamic,
                guard_fail_fn=lambda failure: reasons.append(failure.reason),
            )(fn)
            x = torch.randn(3)
            for n in (2, 3, 4):
                self.assertEqual(compiled(x, n), fn(x, n))

        promotes = automatic and dynamic is not False
        self.assertEqual(counter.frame_count, 2 if promotes else 3)
        self.assertIn("torch.compile(dynamic=True)", reasons[0])
        self.assertIn(
            "Automatic dynamic shapes can promote"
            if promotes
            else "Automatic dynamic shapes are disabled",
            reasons[0],
        )
        self.assertNotIn("set assume_static_by_default=False", reasons[0])

    @parametrize("closure", [False, True])
    @torch._dynamo.config.patch(recompile_limit=8)
    def test_dynamic_shapes_hint_for_noninput_integer(self, closure):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        reasons = []
        counter = torch._dynamo.testing.CompileCounter()
        n = 2
        namespace = {"n": n}
        if closure:

            def fn(x):
                return x + n
        else:
            exec("def fn(x): return x + n", namespace)
            fn = namespace["fn"]

        compiled = torch._dynamo.optimize(
            counter,
            dynamic_shapes={"x": TensorSpec([3])},
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(fn)
        x = torch.randn(3)
        self.assertEqual(compiled(x), x + 2)
        n = namespace["n"] = 3
        self.assertEqual(compiled(x), x + 3)
        self.assertEqual(counter.frame_count, 2)
        self.assertIn("pass the value as an input first", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_explicit_static_integer_spec_hint(self):
        reasons = []

        def fn(x, n):
            return x + n

        compiled = torch._dynamo.optimize(
            "eager",
            dynamic_shapes={"n": 2},
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(fn)
        x = torch.randn(3)
        self.assertEqual(compiled(x, 2), fn(x, 2))
        with self.assertRaisesRegex(
            torch._dynamo.exc.InternalTorchDynamoError, "declared.*as static"
        ):
            compiled(x, 3)
        self.assertIn("raises an error", reasons[0])

    @parametrize("changed_type", [False, True])
    @torch._dynamo.config.patch(recompile_limit=8)
    def test_bytearray_type_and_contents_hints(self, changed_type):
        reasons = []

        def fn(x, data):
            return x + data[0]

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, bytearray(b"ab"))
        data = b"ab" if changed_type else bytearray(b"cb")
        self.assertEqual(compiled(x, data), fn(x, data))
        if changed_type:
            self.assertIn("type bytearray", reasons[0])
            self.assertNotIn("captured the contents", reasons[0])
        else:
            self.assertIn("captured the contents", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_numpy_dtype_recompile_hint(self):
        reasons = []

        def fn(x, dtype):
            return x + 1, dtype

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, np.dtype("float32"))
        compiled(x, np.dtype("int64"))

        self.assertEqual(len(reasons), 1)
        self.assertIn(
            "Dynamo traced `dtype` as the NumPy dtype `Float32DType`",
            reasons[0],
        )
        self.assertIn(
            "Passing a different dtype changes the traced operation and result",
            reasons[0],
        )

    @torch._dynamo.config.patch(specialize_float=False, recompile_limit=8)
    def test_float_hint_for_torch_func_grad_tracking(self):
        reasons = []
        counter = torch._dynamo.testing.CompileCounter()

        def fn(x, scale):
            return (x * scale).sum()

        grad_fn = torch.func.grad(fn)
        compiled = torch._dynamo.optimize(
            counter,
            dynamic=True,
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(grad_fn)
        x = torch.ones(3)
        for scale in (1.0, 2.0):
            self.assertEqual(compiled(x, scale), grad_fn(x, scale))
        self.assertEqual(counter.frame_count, 2)
        self.assertIn("torch.func grad tracking", reasons[0])
        self.assertNotIn("grad-checking", reasons[0])

    def test_random_class_preserves_id_guard_metadata(self):
        entries = []

        def record(guards):
            entries.extend(guards)
            return [True] * len(guards)

        def fn(x, cls):
            return x + 1, cls

        compiled = torch.compile(
            fn, backend="eager", options={"guard_filter_fn": record}
        )
        x = torch.randn(3)
        self.assertEqual(compiled(x, random.Random), fn(x, random.Random))
        self.assertTrue(
            any(
                entry.guard_type == "ID_MATCH" and entry.value is random.Random
                for entry in entries
            )
        )

    @parametrize("automatic", [False, True])
    @torch._dynamo.config.patch(specialize_float=False, recompile_limit=8)
    def test_static_float_hint_respects_dynamic_policy(self, automatic):
        reasons = []
        counter = torch._dynamo.testing.CompileCounter()

        def fn(x, scale):
            return x * scale

        with torch._dynamo.config.patch(automatic_dynamic_shapes=automatic):
            compiled = torch._dynamo.optimize(
                counter, guard_fail_fn=lambda failure: reasons.append(failure.reason)
            )(fn)
            x = torch.randn(3)
            for scale in (2.0, 3.0, 4.0):
                self.assertEqual(compiled(x, scale), fn(x, scale))

        self.assertEqual(counter.frame_count, 2 if automatic else 3)
        self.assertIn(
            "Automatic dynamic shapes can promote"
            if automatic
            else "Automatic dynamic shapes are disabled",
            reasons[0],
        )
        self.assertNotIn("constant source", reasons[0])

    @parametrize("first", [float("nan"), float("inf")])
    @torch._dynamo.config.patch(specialize_float=False, recompile_limit=8)
    def test_nonfinite_python_float_recompile_hint(self, first):
        reasons = []
        counter = torch._dynamo.testing.CompileCounter()

        def fn(x, scale):
            return x * scale

        compiled = torch._dynamo.optimize(
            counter,
            dynamic=True,
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(fn)
        x = torch.ones(3)
        for scale in (first, float("-inf")):
            self.assertEqual(compiled(x, scale), fn(x, scale))
        self.assertEqual(counter.frame_count, 2)
        self.assertIn("NaN/Infinity and cudagraphs still specialize", reasons[0])
        self.assertNotIn("constant source", reasons[0])

    @parametrize("source_list", ["dynamic_sources", "unbacked_sources"])
    @torch._dynamo.config.patch(recompile_limit=8)
    def test_static_source_hint_explains_precedence(self, source_list):
        reasons = []

        def fn(x, n):
            return x + n

        with torch.compiler.config.patch(
            {"static_sources": "L['n']", source_list: "L['n']"}
        ):
            compiled = torch._dynamo.optimize(
                "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
            )(fn)
            x = torch.randn(3)
            compiled(x, 2)
            self.assertEqual(compiled(x, 3), fn(x, 3))

        self.assertIn(
            "entry and use `torch.compiler.config.dynamic_sources`", reasons[0]
        )
        self.assertIn('canonical source names from `TORCH_LOGS="guards"`', reasons[0])

    @torch._dynamo.config.patch(
        specialize_int=False, allow_unspec_int_on_nn_module=False, recompile_limit=8
    )
    def test_module_integer_hint_explains_dynamic_policy(self):
        reasons = []

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.n = 2

            def forward(self, x):
                return x + self.n

        module = Module()
        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(module)
        x = torch.randn(3)
        compiled(x)
        module.n = 3
        self.assertEqual(compiled(x), module(x))
        self.assertIn(
            "torch._dynamo.config.allow_unspec_int_on_nn_module=True", reasons[0]
        )
        self.assertIn("usual dynamic-shape policy still apply", reasons[0])

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_partial_layout_recompile_hint(self):
        reasons = []

        def target(*args):
            if len(args) == 1:
                return args[0] + 1
            return args[0] + args[1]

        def fn(x, p):
            return p()

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(fn)
        x = torch.randn(3)
        compiled(x, functools.partial(target, x))
        compiled(x, functools.partial(target, x, x))

        self.assertEqual(len(reasons), 1)
        self.assertIn(
            "Dynamo traced `p` as `functools.partial` with its positional "
            "arguments and keyword keys `[]`",
            reasons[0],
        )
        self.assertIn(
            "Changing the partial's type, argument count, or keyword set",
            reasons[0],
        )

    @torch._dynamo.config.patch(specialize_int=True, recompile_limit=1)
    def test_specialize_int_recompile_hint(self):
        reasons = []

        def fn(x, n):
            return x + n

        compiled = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
            dynamic=False,
        )(fn)
        x = torch.randn(3)
        compiled(x, 1)
        compiled(x, 2)

        self.assertEqual(len(reasons), 1)
        self.assertIn("because `torch._dynamo.config.specialize_int=True`", reasons[0])
        self.assertIn("these make the source symbolic", reasons[0])

    @torch._dynamo.config.patch(specialize_float=True, recompile_limit=1)
    def test_specialize_float_recompile_hint(self):
        reasons = []

        def fn(x, scale):
            return x * scale

        compiled = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
            dynamic=False,
        )(fn)
        x = torch.randn(3)
        compiled(x, 1.0)
        compiled(x, 2.0)

        self.assertEqual(len(reasons), 1)
        self.assertIn(
            "because `torch._dynamo.config.specialize_float=True`", reasons[0]
        )
        self.assertIn(
            "`torch.compiler.config.dynamic_sources`/`torch.compiler.config.unbacked_sources` do not apply",
            reasons[0],
        )

    @torch._dynamo.config.patch(specialize_float=True, recompile_limit=8)
    def test_specialize_float_overrides_dynamic_true(self):
        counter = torch._dynamo.testing.CompileCounter()

        def fn(x, scale):
            return x * scale

        compiled = torch._dynamo.optimize(backend=counter, dynamic=True)(fn)
        x = torch.randn(3)
        for scale in (1.0, 2.0, 3.0):
            self.assertEqual(compiled(x, scale), fn(x, scale))

        self.assertEqual(counter.frame_count, 3)

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_recompile_child_run_only(self):
        def f(x, n):
            if torch.compiler.is_compiling():
                x = x + 1
            x = g(x)
            return h(x) + n

        def g(x):
            if torch.compiler.is_compiling():
                return x + 2
            return x

        def h(x):
            if torch.compiler.is_compiling():
                return x + 4
            return x

        torch.compile(g, backend="eager")(torch.randn(3))
        inp = torch.randn(3)
        opt_f = torch.compile(f, backend="eager")
        opt_f(inp, 0)

        # expect f to run eager, g compiled (from previous invocatino), h eager
        res = opt_f(inp, 1)

        self.assertEqual(res, inp + 3)

    @parametrize("chained", [False, True])
    def test_constant_sources_do_not_install_recompile_hints(self, chained):
        from unittest import mock

        from torch._dynamo.guards import GuardBuilder
        from torch._dynamo.source import AttrSource, ConstantSource, is_constant_source
        from torch._dynamo.variables import builder as builder_module

        source = ConstantSource("constant")
        if chained:
            source = AttrSource(source, "value")
        self.assertTrue(is_constant_source(source))
        with self.assertRaises(NotImplementedError):
            source.make_guard(GuardBuilder.CONSTANT_MATCH)

        builder = object.__new__(builder_module.VariableBuilder)
        builder.source = source
        with mock.patch.object(builder_module, "install_guard") as install_guard:
            self.assertIsNone(
                builder.install_guards(
                    GuardBuilder.CONSTANT_MATCH, recompile_hint="unreachable"
                )
            )
        install_guard.assert_not_called()

    @parametrize("value", [2, 2.0, True, "ab"])
    @torch._dynamo.config.patch(specialize_int=True, specialize_float=True)
    def test_lazy_scalar_hint_formatting_is_deferred(self, value):
        from unittest import mock

        from torch._dynamo.source import LocalSource
        from torch._dynamo.variables import builder as builder_module
        from torch._dynamo.variables.builder import VariableBuilder
        from torch._dynamo.variables.constant import ConstantVariable
        from torch._dynamo.variables.lazy import LazyConstantVariable

        source = LocalSource("hint_value")
        builder = object.__new__(VariableBuilder)
        builder.source = source
        builder.allow_lazy_constant = True
        with (
            mock.patch.object(
                builder_module,
                "strip_local_scope",
                wraps=builder_module.strip_local_scope,
            ) as strip_local_scope,
            mock.patch.object(builder, "install_guards") as install_guards,
        ):
            lazy = builder.wrap_literal(value)
            self.assertIs(type(lazy), LazyConstantVariable)
            self.assertFalse(lazy.is_realized())
            self.assertEqual(lazy.original_value(), value)
            self.assertIs(lazy.original_source(), source)
            self.assertEqual(strip_local_scope.call_count, 0)
            install_guards.assert_not_called()

            builder.allow_lazy_constant = False
            constant = builder.wrap_literal(value)
            self.assertIs(
                type(constant), type(ConstantVariable.create(value, source=source))
            )
            self.assertEqual(constant.as_python_constant(), value)
            self.assertIs(constant.source, source)
            self.assertGreater(strip_local_scope.call_count, 0)
            install_guards.assert_called_once()
            hint = install_guards.call_args.kwargs["recompile_hint"]
            self.assertIn("Dynamo specialized", hint)
            self.assertIn("`hint_value`", hint)

    @parametrize("kind", ["bytes", "bytearray", "size", "module_tuple", "str"])
    @torch._dynamo.config.patch(specialize_int=True)
    def test_constant_payload_is_not_duplicated_in_hint(self, kind):
        hints = []
        prefixes = {
            "bytes": "Dynamo baked the exact value",
            "bytearray": "Dynamo captured the contents of bytearray",
            "size": "Dynamo specialized the torch.Size",
            "module_tuple": "Dynamo specialized the nn.Module tuple",
            "str": "Dynamo specialized the constant",
        }
        for length in (3, 1000):
            torch._dynamo.reset()
            guards = []
            payload = "a" * length
            if kind == "module_tuple":

                class Module(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.config = (payload,)

                    def forward(self, x):
                        return x + len(self.config[0])

                value = Module()

                def fn(x, value):
                    return value(x)
            else:
                value = {
                    "bytes": payload.encode(),
                    "bytearray": bytearray(payload.encode()),
                    "size": torch.Size([1] * length),
                    "str": payload,
                }[kind]

                def fn(x, value):
                    return x + len(value)

            compiled = torch._dynamo.optimize(
                "eager", guard_export_fn=lambda exported: guards.extend(exported)
            )(fn)
            x = torch.ones(3)
            self.assertEqual(compiled(x, value), fn(x, value))
            matching = [
                guard.recompile_hint
                for guard in guards
                if guard.recompile_hint
                and guard.recompile_hint.startswith(prefixes[kind])
            ]
            self.assertEqual(len(matching), 1)
            hints.append(matching[0])
        self.assertEqual(hints[0], hints[1])


class RecompileHintWorkaroundTests(torch._dynamo.test_case.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._exit_stack.enter_context(
            torch._dynamo.config.patch(
                recompile_limit=8, fail_on_recompile_limit_hit=True
            )
        )

    def _check_compilations(self, fn, x, values, expected_frames, hint=None, **kwargs):
        # Config changes do not invalidate cached graphs from the previous phase.
        torch._dynamo.reset()
        counter = torch._dynamo.testing.CompileCounter()
        reasons = []
        compiled = torch._dynamo.optimize(
            counter,
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
            **kwargs,
        )(fn)
        for i, value in enumerate(values):
            self.assertEqual(compiled(x, value), fn(x, value))
            if i == 0:
                self.assertEqual(counter.frame_count, 1)
        self.assertEqual(counter.frame_count, expected_frames)
        if hint is None:
            self.assertEqual(reasons, [])
        else:
            self.assertTrue(reasons)
            self.assertIn(hint, reasons[0])

    @torch._dynamo.config.patch(specialize_int=True)
    def test_dynamic_sources_override_int_specialization(self):
        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        self._check_compilations(
            fn, x, values, len(values), hint="dynamic_sources", dynamic=False
        )
        with torch.compiler.config.patch(dynamic_sources="L['n']"):
            self._check_compilations(fn, x, values, 1, dynamic=False)

    @torch._dynamo.config.patch(specialize_int=True)
    def test_dynamic_shapes_intvar_overrides_int_specialization(self):
        from torch.fx.experimental.dynamic_spec import (
            IntVar,
            ShapeVar,
            STATIC,
            TensorSpec,
        )

        def fn(x, n):
            return x + n

        x = torch.randn(4, 3)
        values = (2, 3, 4)
        self._check_compilations(
            fn, x, values, len(values), hint="IntVar/SymInt", dynamic=False
        )
        self._check_compilations(
            fn,
            x,
            values,
            1,
            dynamic_shapes={
                "x": TensorSpec([ShapeVar("batch"), STATIC]),
                "n": IntVar("size"),
            },
        )

    @torch._dynamo.config.patch(specialize_int=True)
    def test_tensor_scalar_avoids_int_specialization(self):
        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        self._check_compilations(
            fn, x, values, len(values), hint="tensor", dynamic=False
        )
        self._check_compilations(fn, x, [torch.tensor(n) for n in values], 1)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_dynamic_true_avoids_float_specialization(self):
        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            fn, x, values, len(values), hint="dynamic=True", dynamic=False
        )
        self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=True)
    def test_tensor_spec_avoids_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            fn, x, values, len(values), hint="TensorSpec([])", dynamic=False
        )
        self._check_compilations(
            fn,
            x,
            [torch.tensor(scale) for scale in values],
            1,
            dynamic_shapes={"scale": TensorSpec([])},
        )

    @torch._dynamo.config.patch(specialize_float=False)
    def test_nonfinite_tensor_scalar_avoids_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (float("nan"), float("inf"))
        self._check_compilations(
            fn, x, values, len(values), hint="NaN/Infinity", dynamic=True
        )
        self._check_compilations(
            fn,
            x,
            [torch.tensor(scale) for scale in values],
            1,
            dynamic_shapes={"scale": TensorSpec([])},
        )

    @parametrize("specialize", [False, True])
    @parametrize(
        "remedy",
        [
            "dynamic_true",
            "dynamic_sources",
            "unbacked_sources",
            "IntVar",
            "tensor",
            "TensorSpec",
        ],
    )
    def test_integer_hint_suggestions(self, specialize, remedy):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        with torch._dynamo.config.patch(specialize_int=specialize):
            self._check_compilations(
                fn, x, values, len(values), hint="Dynamo specialized", dynamic=False
            )
            if remedy == "dynamic_true":
                # dynamic=True cannot override specialize_int=True.
                with torch._dynamo.config.patch(specialize_int=False):
                    self._check_compilations(fn, x, values, 1, dynamic=True)
            elif remedy in ("dynamic_sources", "unbacked_sources"):
                with torch.compiler.config.patch({remedy: "L['n']"}):
                    self._check_compilations(fn, x, values, 1, dynamic=False)
            elif remedy == "IntVar":
                spec = IntVar("size")
                self._check_compilations(fn, x, values, 1, dynamic_shapes={"n": spec})
            else:
                kwargs = (
                    {"dynamic_shapes": {"n": TensorSpec([])}}
                    if remedy == "TensorSpec"
                    else {}
                )
                self._check_compilations(
                    fn, x, [torch.tensor(n) for n in values], 1, **kwargs
                )

    @parametrize("source_list", ["dynamic_sources", "unbacked_sources"])
    @torch._dynamo.config.patch(specialize_int=False)
    def test_static_source_hint_workaround(self, source_list):
        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        with torch.compiler.config.patch(
            {"static_sources": "L['n']", source_list: "L['n']"}
        ):
            self._check_compilations(
                fn, x, values, len(values), hint="entry and use", dynamic=False
            )
            with torch.compiler.config.patch(static_sources=""):
                self._check_compilations(fn, x, values, 1, dynamic=False)

    @parametrize("remedy", ["IntVar", "TensorSpec"])
    def test_explicit_static_spec_hint_workarounds(self, remedy):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        def fn(x, n):
            return x + n

        torch._dynamo.reset()
        reasons = []
        compiled = torch._dynamo.optimize(
            "eager",
            dynamic_shapes={"n": 2},
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(fn)
        x = torch.randn(3)
        self.assertEqual(compiled(x, 2), fn(x, 2))
        with self.assertRaisesRegex(
            torch._dynamo.exc.InternalTorchDynamoError, "declared.*as static"
        ):
            compiled(x, 3)
        self.assertIn("raises an error", reasons[0])
        values = (2, 3, 4)
        if remedy == "TensorSpec":
            spec = TensorSpec([])
            values = [torch.tensor(n) for n in values]
        else:
            spec = IntVar("size")
        self._check_compilations(fn, x, values, 1, dynamic_shapes={"n": spec})

    @parametrize("closure", [False, True])
    def test_noninput_integer_hint_workaround(self, closure):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        n = 2
        namespace = {"n": n}
        if closure:

            def fn(x):
                return x + n
        else:
            exec("def fn(x): return x + n", namespace)
            fn = namespace["fn"]
        torch._dynamo.reset()
        counter = torch._dynamo.testing.CompileCounter()
        reasons = []
        compiled = torch._dynamo.optimize(
            counter,
            dynamic_shapes={"x": TensorSpec([3])},
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(fn)
        x = torch.randn(3)
        self.assertEqual(compiled(x), x + 2)
        n = namespace["n"] = 3
        self.assertEqual(compiled(x), x + 3)
        self.assertEqual(counter.frame_count, 2)
        self.assertIn("pass the value as an input first", reasons[0])

        def fn_with_integer_input(x, n):
            return x + n

        self._check_compilations(
            fn_with_integer_input,
            x,
            (2, 3, 4),
            1,
            dynamic_shapes={"x": TensorSpec([3]), "n": IntVar("size")},
        )

    @torch._dynamo.config.patch(specialize_int=False)
    def test_module_integer_hint_workarounds(self):
        from torch.fx.experimental.dynamic_spec import ObjectSpec, TensorSpec

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.n = 2

            def forward(self, x):
                return x + self.n

        def fn(x, module):
            return module(x)

        def modules(tensor=False):
            module = Module()
            for n in (2, 3, 4):
                module.n = torch.tensor(n) if tensor else n
                yield module

        x = torch.randn(3)
        with torch._dynamo.config.patch(allow_unspec_int_on_nn_module=False):
            self._check_compilations(
                fn,
                x,
                modules(),
                3,
                hint="torch._dynamo.config.allow_unspec_int_on_nn_module=True",
                dynamic=True,
            )
        with torch._dynamo.config.patch(allow_unspec_int_on_nn_module=True):
            with torch._dynamo.config.patch(specialize_int=True):
                self._check_compilations(
                    fn,
                    x,
                    modules(),
                    3,
                    hint="torch._dynamo.config.specialize_int=True",
                    dynamic=True,
                )
            self._check_compilations(fn, x, modules(), 1, dynamic=True)
            self._check_compilations(
                fn, x, modules(), 3, hint="static by default", dynamic=False
            )
            self._check_compilations(
                fn,
                x,
                modules(),
                2,
                hint="Automatic dynamic shapes can promote",
            )
        with torch._dynamo.config.patch(allow_unspec_int_on_nn_module=False):
            self._check_compilations(fn, x, modules(tensor=True), 1)
            self._check_compilations(
                fn,
                x,
                modules(tensor=True),
                1,
                dynamic_shapes={"module": ObjectSpec({"n": TensorSpec([])})},
            )

    @torch._dynamo.config.patch(specialize_float=False)
    def test_stable_float_avoids_grad_tracking_specialization(self):
        def fn(x, scale):
            return (x * scale).sum()

        grad_fn = torch.func.grad(fn)
        x = torch.ones(3)
        self._check_compilations(
            grad_fn,
            x,
            (2.0, 3.0, 4.0),
            3,
            hint="torch.func grad tracking",
            dynamic=True,
        )
        self._check_compilations(grad_fn, x, (2.0, 2.0, 2.0), 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_tensor_scalar_avoids_grad_tracking_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return (x * scale).sum()

        grad_fn = torch.func.grad(fn)
        x = torch.ones(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            grad_fn,
            x,
            values,
            len(values),
            hint="torch.func grad tracking",
            dynamic=True,
        )
        tensors = [torch.tensor(scale) for scale in values]
        self._check_compilations(grad_fn, x, tensors, 1, dynamic=True)
        self._check_compilations(
            grad_fn, x, tensors, 1, dynamic_shapes={"scale": TensorSpec([])}
        )

    @torch._dynamo.config.patch(specialize_float=False)
    def test_moving_float_outside_grad_tracking_avoids_specialization(self):
        def fn(x, scale):
            return (x * scale).sum()

        grad_fn = torch.func.grad(fn)

        def grad_with_scale_outside(x, scale):
            return torch.func.grad(lambda t: t.sum())(x) * scale

        x = torch.ones(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            grad_fn,
            x,
            values,
            len(values),
            hint="torch.func grad tracking",
            dynamic=True,
        )
        for scale in values:
            self.assertEqual(grad_with_scale_outside(x, scale), grad_fn(x, scale))
        self._check_compilations(grad_with_scale_outside, x, values, 1, dynamic=True)

    def test_specialize_float_false_enables_symbolic_values(self):
        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        with torch._dynamo.config.patch(specialize_float=True):
            self._check_compilations(
                fn, x, values, len(values), hint="specialize_float", dynamic=True
            )
        with torch._dynamo.config.patch(specialize_float=False):
            self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_cudagraphs_preserve_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        with torch._inductor.config.patch("triton.cudagraphs", True):
            self._check_compilations(
                fn, x, values, len(values), hint="cudagraphs", dynamic=True
            )
            self._check_compilations(
                fn,
                x,
                [torch.tensor(scale) for scale in values],
                1,
                dynamic_shapes={"scale": TensorSpec([])},
            )
        with torch._inductor.config.patch("triton.cudagraphs", False):
            self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_source_lists_do_not_unspecialize_python_floats(self):
        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        for source_list in ("dynamic_sources", "unbacked_sources"):
            with self.subTest(source_list=source_list):
                with torch.compiler.config.patch({source_list: "L['scale']"}):
                    self._check_compilations(
                        fn, x, values, len(values), hint="do not apply", dynamic=False
                    )
                    self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False, automatic_dynamic_shapes=False)
    def test_dynamic_shapes_do_not_unspecialize_python_floats(self):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        for spec in (IntVar("scale"), TensorSpec([])):
            with self.subTest(spec_type=type(spec).__name__):
                self._check_compilations(
                    fn,
                    x,
                    values,
                    len(values),
                    hint="static on this path",
                    dynamic_shapes={"scale": spec},
                )
        self._check_compilations(
            fn,
            x,
            [torch.tensor(scale) for scale in values],
            1,
            dynamic_shapes={"scale": TensorSpec([])},
        )

    @parametrize("specialize", [False, True])
    def test_derived_symint_spec_avoids_int_specialization(self, specialize):
        from torch.fx.experimental.dynamic_spec import IntVar, SeqSpec

        def fn(x, n):
            return x + n[0] + n[1] * 0

        x = torch.randn(3)
        values = ((4, 3), (5, 4), (6, 5))
        with torch._dynamo.config.patch(specialize_int=specialize):
            self._check_compilations(
                fn, x, values, len(values), hint="Dynamo specialized", dynamic=False
            )
            base = IntVar("base")
            self._check_compilations(
                fn, x, values, 1, dynamic_shapes={"n": SeqSpec([base + 1, base])}
            )

    @torch._dynamo.config.patch(specialize_int=True)
    def test_torch_size_hint_workarounds(self):
        def fn(x, size):
            return x + size[0]

        x = torch.randn(3)
        values = [torch.Size([n, 3]) for n in (2, 3, 4)]
        self._check_compilations(fn, x, values, len(values), hint="whole-Size guard")
        with torch._dynamo.config.patch(specialize_int=False):
            self._check_compilations(
                fn, x, values, len(values), hint="static by default", dynamic=False
            )
            self._check_compilations(fn, x, values, 1, dynamic=True)
            lengths = [torch.Size([n] * n) for n in (2, 3, 4)]
            self._check_compilations(
                fn, x, lengths, len(lengths), hint="positional layout", dynamic=True
            )


class RecompileLimitKwargTests(torch._dynamo.test_case.TestCase):
    @staticmethod
    def _num_cache_entries(code):
        return len(torch._dynamo.eval_frame._debug_get_cache_entry_list(code))

    def test_recompile_limit_basic(self):
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x, y):
            return x + y

        opt_f = torch.compile(f, backend=cnt, recompile_limit=2)

        opt_f(torch.randn(3), torch.randn(3))
        self.assertEqual(self._num_cache_entries(f), 1)

        opt_f(torch.randn(3, dtype=torch.float64), torch.randn(3, dtype=torch.float64))
        self.assertEqual(self._num_cache_entries(f), 2)

        # Third dtype should NOT trigger recompilation (recompile_limit=2)
        opt_f(torch.randn(3, dtype=torch.float16), torch.randn(3, dtype=torch.float16))
        self.assertEqual(self._num_cache_entries(f), 2)

    def test_recompile_limit_none_uses_global(self):
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x, y):
            return x + y

        # Without recompile_limit kwarg, uses global config (default 8)
        opt_f = torch.compile(f, backend=cnt)

        for i in range(10):
            dtype = [
                torch.float32,
                torch.float64,
                torch.float16,
                torch.bfloat16,
                torch.int32,
                torch.int64,
                torch.int16,
                torch.int8,
                torch.uint8,
                torch.complex64,
            ][i]
            opt_f(torch.ones(3, dtype=dtype), torch.ones(3, dtype=dtype))

        self.assertEqual(
            self._num_cache_entries(f), torch._dynamo.config.recompile_limit
        )

    def test_recompile_limit_fullgraph_raises(self):
        """With fullgraph=True, hitting the recompile_limit kwarg raises
        FailOnRecompileLimitHit, consistent with the fullgraph contract."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_f = torch.compile(f, backend=cnt, fullgraph=True, recompile_limit=1)

        opt_f(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        with self.assertRaises(FailOnRecompileLimitHit):
            opt_f(torch.randn(3, dtype=torch.float64))

    @torch._dynamo.config.patch(automatic_dynamic_shapes=True)
    def test_recompile_limit_resume_function_auto_dynamic(self):
        """With automatic dynamic shapes and recompile_limit=2, the resume
        function recompiles via dimension changes on a global tensor while
        the main function gets cache hits. The resume function should stop
        at 2 entries and fall back to eager."""
        cnt = torch._dynamo.testing.CompileCounter()

        y_holder = {"tensor": torch.randn(4, 8, 2)}

        def f(x):
            x.sin()
            print("graph break")
            return y_holder["tensor"].cos()

        opt_f = torch.compile(f, backend=cnt, recompile_limit=2)

        # Call 1: static compile
        y_holder["tensor"] = torch.randn(4, 8, 2)
        opt_f(torch.randn(4, 8, 2))

        # Call 2: y dim0 changes -> f cache hit, resume recompiles
        y_holder["tensor"] = torch.randn(5, 8, 2)
        opt_f(torch.randn(4, 8, 2))
        frame_count_after_2 = cnt.frame_count

        # Call 3: y dim1 changes -> resume should NOT recompile
        # (resume already has 2 entries = recompile_limit)
        y_holder["tensor"] = torch.randn(5, 9, 2)
        opt_f(torch.randn(4, 8, 2))
        self.assertEqual(cnt.frame_count, frame_count_after_2)

        # Verify f has 1 entry, resume has 2
        num_f_entries = len(torch._dynamo.eval_frame._debug_get_cache_entry_list(f))
        self.assertEqual(num_f_entries, 1)

        from torch._dynamo.resume_execution import ContinueExecutionCache

        resume_codes = list(ContinueExecutionCache.cache[f.__code__].values())
        self.assertTrue(len(resume_codes) > 0, "No resume functions found")
        for resume_code in resume_codes:
            num_resume_entries = len(
                torch._dynamo.eval_frame._debug_get_cache_entry_list(resume_code)
            )
            self.assertEqual(num_resume_entries, 2)


def _count_graphs(graphs, node_op, target):
    return sum(
        any(n.op == node_op and n.target == target for n in gm.graph.nodes)
        for gm in graphs
    )


def _count_sin_graphs(graphs):
    # Graphs with a `call_method` "sin" node (`x.sin()`, the main frame).
    return _count_graphs(graphs, "call_method", "sin")


def _count_add_graphs(graphs):
    # Graphs with an `operator.add` call_function node (`a + 1`, the resume frame).
    return _count_graphs(graphs, "call_function", operator.add)


class IsolateRecompilesTests(torch._dynamo.test_case.TestCase):
    """Tests for isolate_recompiles=True on torch.compile().

    Each torch.compile() call with isolate_recompiles=True gets its own
    isolated cache bucket via the per-compile cache map in ExtraState.
    Without isolation, all compile calls on the same code object share a
    single cache — entries from one call interfere with another's lookup,
    recompile limit, and FrameExecStrategy.
    """

    @staticmethod
    def _num_cache_entries(code):
        return len(torch._dynamo.eval_frame._debug_get_cache_entry_list(code))

    # ===== Basic isolation: independent caches per compile call =====

    @torch._dynamo.config.patch(
        recompile_limit=1,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_basic(self):
        """Each isolated region has its own recompile limit: region A hitting
        its limit (recompile_limit=1) does not consume region B's budget."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)

        opt_a(torch.randn(3))
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_a(torch.randn(4))  # region A exhausts its own limit

        # Region B is unaffected: its own budget still allows one compile.
        opt_b(torch.randn(5))
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_a._isolate_recompiles_id)), 1
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(
        recompile_limit=1,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_same_function_different_regions(self):
        """Two compile calls on the same function get independent caches.
        Each can compile once without the other's entry causing a limit hit."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)

        opt_a(torch.randn(3))
        opt_b(torch.randn(4))

        self.assertEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch(
        recompile_limit=1,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_factory_pattern(self):
        """Factory creates multiple torch.compile wrappers around the same
        inner function. Each gets its own isolated cache bucket."""

        def core(x):
            return x.sum()

        @cache
        def factory(key):
            @torch.compile(fullgraph=True, dynamic=False, isolate_recompiles=True)  # noqa: UNSPECIFIED_BACKEND
            def frontend(x, n):
                return core(x) + n

            return frontend

        factory("foo")(torch.ones(3), 3)
        factory("bar")(torch.ones(4), 3)
        factory("baz")(torch.ones(5), 3)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_same_backend_different_regions(self):
        """Two isolated regions sharing the SAME CompileCounter backend.
        Without per-region bucketing, the second region would get a cache
        hit from the first (same backend, same guards). Verifies the
        per-region cache map routes entries to the correct bucket, that each
        region recompiles independently for a new shape, and that both produce
        correct outputs."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)

        x3 = torch.randn(3)
        x4 = torch.randn(4)

        self.assertEqual(opt_a(x3), f(x3))
        self.assertEqual(cnt.frame_count, 1)

        # Must compile again — different region, even though same backend + input
        self.assertEqual(opt_b(x3), f(x3))
        self.assertEqual(cnt.frame_count, 2)

        # Cache hits within each region for the same shape
        opt_a(x3)
        opt_b(x3)
        self.assertEqual(cnt.frame_count, 2)

        # A new shape recompiles per-region, independently in each bucket
        self.assertEqual(opt_a(x4), f(x4))
        self.assertEqual(cnt.frame_count, 3)
        self.assertEqual(opt_b(x4), f(x4))
        self.assertEqual(cnt.frame_count, 4)

    @parametrize("backend", ["eager", "aot_eager"])
    def test_isolate_recompiles_string_backends(self, backend):
        """Two isolated regions with the same string backend compile
        independently — verified by total cache entry count."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=backend, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=backend, isolate_recompiles=True)

        opt_a(torch.randn(3))
        self.assertEqual(self._num_cache_entries(f), 1)

        opt_b(torch.randn(3))
        self.assertEqual(self._num_cache_entries(f), 2)

        opt_a(torch.randn(3))
        opt_b(torch.randn(3))
        self.assertEqual(self._num_cache_entries(f), 2)

    # ===== Static vs dynamic: independent compilation strategies =====

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_static_and_dynamic(self):
        """Two regions on the same function: one static, one dynamic.
        isolate_recompiles keeps their cache entries separate so static
        recompiles don't count against the dynamic region."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sum()

        opt_static = torch.compile(
            f, backend=cnt, dynamic=False, isolate_recompiles=True
        )
        opt_dynamic = torch.compile(
            f, backend=cnt, dynamic=True, isolate_recompiles=True
        )

        opt_static(torch.randn(4, 8))
        self.assertEqual(cnt.frame_count, 1)

        opt_dynamic(torch.randn(5, 9))
        self.assertEqual(cnt.frame_count, 2)

        # Static cache hit
        opt_static(torch.randn(4, 8))
        self.assertEqual(cnt.frame_count, 2)

        # Dynamic cache hit with different shape
        opt_dynamic(torch.randn(6, 10))
        self.assertEqual(cnt.frame_count, 2)

        # Static recompile with new shape
        opt_static(torch.randn(5, 9))
        self.assertEqual(cnt.frame_count, 3)

        # Entries are bucketed per region, not pooled: the static region holds
        # its 2 shapes, the dynamic region its 1, and nothing leaked to the
        # default (-1) bucket.
        self.assertNotEqual(
            opt_static._isolate_recompiles_id, opt_dynamic._isolate_recompiles_id
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_static._isolate_recompiles_id)), 2
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_dynamic._isolate_recompiles_id)),
            1,
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_mark_dynamic_vs_static(self):
        """Two regions: one with mark_static, one with mark_dynamic.
        Their guards don't interfere across regions."""
        cnt_static = torch._dynamo.testing.CompileCounter()
        cnt_dynamic = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_static = torch.compile(f, backend=cnt_static, isolate_recompiles=True)
        opt_dynamic = torch.compile(f, backend=cnt_dynamic, isolate_recompiles=True)

        x_static = torch.randn(4, 8)
        torch._dynamo.mark_static(x_static, 0)
        opt_static(x_static)
        self.assertEqual(cnt_static.frame_count, 1)

        x_dynamic = torch.randn(4, 8)
        torch._dynamo.mark_dynamic(x_dynamic, 0)
        opt_dynamic(x_dynamic)
        self.assertEqual(cnt_dynamic.frame_count, 1)

        # Static cache hit — same shape
        x_static2 = torch.randn(4, 8)
        torch._dynamo.mark_static(x_static2, 0)
        opt_static(x_static2)
        self.assertEqual(cnt_static.frame_count, 1)

        # Dynamic cache hit — different shape, same dynamic dim
        x_dynamic2 = torch.randn(7, 8)
        opt_dynamic(x_dynamic2)
        self.assertEqual(cnt_dynamic.frame_count, 1)

        # Static recompile — different shape
        x_static3 = torch.randn(7, 8)
        torch._dynamo.mark_static(x_static3, 0)
        opt_static(x_static3)
        self.assertEqual(cnt_static.frame_count, 2)

        # Per-region buckets: static holds its 2 shapes, dynamic its 1, and the
        # default (-1) bucket stays empty.
        self.assertNotEqual(
            opt_static._isolate_recompiles_id, opt_dynamic._isolate_recompiles_id
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_static._isolate_recompiles_id)), 2
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_dynamic._isolate_recompiles_id)),
            1,
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=True)
    def test_isolate_recompiles_auto_dynamic_shared_pgo(self):
        """PGO (frame_state) is shared across isolated regions. Region B
        benefits from region A's shape observations — compiles with dynamic
        shapes immediately without redundant static-then-dynamic recompilation."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt_a, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt_b, isolate_recompiles=True)

        opt_a(torch.randn(3, 4))
        opt_a(torch.randn(5, 4))
        self.assertEqual(cnt_a.frame_count, 2)

        # Region B benefits from A's PGO — compiles dynamic immediately
        opt_b(torch.randn(7, 4))
        self.assertEqual(cnt_b.frame_count, 1)

        opt_b(torch.randn(9, 4))
        self.assertEqual(cnt_b.frame_count, 1)

        # PGO is shared, but cache entries are bucketed per region: region B's
        # single entry lives in its own bucket, not the default and not A's.
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_same_backend_different_dynamic_independent_limits(self):
        """Two regions with the same backend, one static and one dynamic.
        Each exhausts its recompile_limit independently."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_static = torch.compile(
            f, backend=cnt, dynamic=False, isolate_recompiles=True
        )
        opt_dynamic = torch.compile(
            f, backend=cnt, dynamic=True, isolate_recompiles=True
        )

        # Static region: two shapes fill recompile_limit=2
        opt_static(torch.randn(3))
        opt_static(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        # Dynamic region: compiles once, different shapes are cache hits
        opt_dynamic(torch.randn(5))
        self.assertEqual(cnt.frame_count, 3)
        opt_dynamic(torch.randn(6))
        self.assertEqual(cnt.frame_count, 3)

        # Static region hits its limit
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_static(torch.randn(5))

        # Dynamic region still works — independent limit
        opt_dynamic(torch.randn(7))
        self.assertEqual(cnt.frame_count, 3)

    # ===== Recompile limits: per-region and accumulated =====

    @torch._dynamo.config.patch(recompile_limit=1)
    def test_isolate_recompiles_fullgraph_raises(self):
        """With fullgraph=True, hitting a region's recompile limit raises
        FailOnRecompileLimitHit regardless of fail_on_recompile_limit_hit. The
        limit is per-region: region A raising does not stop region B from
        compiling its first graph."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", fullgraph=True, dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", fullgraph=True, dynamic=False, isolate_recompiles=True
        )
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)

        opt_a(torch.randn(3))
        with self.assertRaisesRegex(FailOnRecompileLimitHit, "fullgraph=True"):
            opt_a(torch.randn(4))

        # Region B has its own budget: its first compile must succeed, not raise.
        opt_b(torch.randn(5))
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    def test_isolate_recompiles_graph_break_independent_regions(self):
        """fullgraph=False with isolate_recompiles=True and a graph break:
        each region keeps independent buckets for both the main frame and
        the resume frame."""
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def f(x):
            a = x.sin()
            torch._dynamo.graph_break()
            return a + 1

        opt_a = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )

        x3 = torch.randn(3)
        x4 = torch.randn(4)
        expected3 = x3.sin() + 1
        expected4 = x4.sin() + 1

        self.assertEqual(opt_a(x3), expected3)
        self.assertEqual(opt_b(x3), expected3)
        self.assertEqual(opt_a(x4), expected4)
        self.assertEqual(opt_b(x4), expected4)

        # 8 graphs: 2 regions x 2 shapes x 2 frames (main + resume). Static
        # shapes (automatic_dynamic_shapes=False) make each new shape recompile.
        # Main frames trace `x.sin()`, resume frames trace `a + 1`.
        self.assertEqual(len(backend.graphs), 8)
        self.assertEqual(_count_sin_graphs(backend.graphs), 4)
        self.assertEqual(_count_add_graphs(backend.graphs), 4)

    @torch._dynamo.config.patch(recompile_limit=2, automatic_dynamic_shapes=False)
    def test_isolate_recompiles_graph_break_per_region_limit(self):
        """Graph-break function with two regions: each region independently
        tracks and limits both its main frame (sin) and its resume frame (add).
        Region a exhausts its per-region recompile_limit; region b continues
        compiling unaffected. Static shapes (automatic_dynamic_shapes=False)
        make each new shape recompile until the limit is hit."""
        backend = torch._dynamo.testing.EagerAndRecordGraphs()

        def f(x):
            a = x.sin()
            torch._dynamo.graph_break()
            return a + 1

        opt_a = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend=backend, dynamic=False, isolate_recompiles=True
        )

        # Fill region a up to its limit with 2 distinct shapes. Both frames
        # reach the limit: 2 main (sin) + 2 resume (add).
        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        self.assertEqual(len(backend.graphs), 4)
        self.assertEqual(_count_sin_graphs(backend.graphs), 2)
        self.assertEqual(_count_add_graphs(backend.graphs), 2)

        # Third shape in region a hits the per-region limit -> the main frame
        # goes RUN_ONLY and runs eagerly. The post-break code still executes
        # eagerly, but no compiled resume function is invoked, so neither frame
        # produces a new graph.
        opt_a(torch.randn(5))
        self.assertEqual(len(backend.graphs), 4)
        self.assertEqual(_count_sin_graphs(backend.graphs), 2)
        self.assertEqual(_count_add_graphs(backend.graphs), 2)

        # Region b is independent: both its main and resume frames compile.
        opt_b(torch.randn(3))
        self.assertEqual(len(backend.graphs), 6)
        self.assertEqual(_count_sin_graphs(backend.graphs), 3)
        self.assertEqual(_count_add_graphs(backend.graphs), 3)

    @torch._dynamo.config.patch(
        accumulated_recompile_limit=6,
        recompile_limit=4,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_accumulated_limit(self):
        """accumulated_recompile_limit is a global safety cap across all
        regions on the same code object. Three regions collectively contribute
        6 entries (2 each), hitting the global cap even though each region
        is below its per-region recompile_limit of 4. New shapes fall back
        to eager via RUN_ONLY."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_c = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )

        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id
        id_c = opt_c._isolate_recompiles_id

        # Region A: 2 compilations (total 2)
        opt_a(torch.randn(1))
        opt_a(torch.randn(2))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 0)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 0)
        self.assertEqual(_get_total_cache_entry_count(f), 2)

        # Region B: 2 compilations (total 4)
        opt_b(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 0)
        self.assertEqual(_get_total_cache_entry_count(f), 4)

        # Region C: 2 compilations (total 6 = accumulated_recompile_limit)
        opt_c(torch.randn(5))
        opt_c(torch.randn(6))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 2)
        self.assertEqual(_get_total_cache_entry_count(f), 6)

        # All three regions blocked — new shapes fall back to eager
        x7 = torch.randn(7)
        self.assertEqual(opt_a(x7), f(x7))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)

        x8 = torch.randn(8)
        self.assertEqual(opt_b(x8), f(x8))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)

        x9 = torch.randn(9)
        self.assertEqual(opt_c(x9), f(x9))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_c)), 2)
        self.assertEqual(_get_total_cache_entry_count(f), 6)

        # Existing cached shapes still hit cache
        x1 = torch.randn(1)
        self.assertEqual(opt_a(x1), f(x1))

    @torch._dynamo.config.patch(
        accumulated_recompile_limit=4,
        recompile_limit=8,
        automatic_dynamic_shapes=False,
        fail_on_recompile_limit_hit=True,
    )
    def test_isolate_recompiles_accumulated_limit_hard_fail(self):
        """With fail_on_recompile_limit_hit=True, exceeding accumulated_recompile_limit
        across isolated regions raises FailOnRecompileLimitHit."""

        def f(x):
            return x.cos()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )

        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id

        # 2 entries each = 4 total = accumulated_recompile_limit
        opt_a(torch.randn(1))
        opt_a(torch.randn(2))
        opt_b(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)

        with self.assertRaises(FailOnRecompileLimitHit):
            opt_a(torch.randn(5))
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_b(torch.randn(6))

    # ===== RUN_ONLY strategy: per-region persistence after limit hit =====

    @torch._dynamo.config.patch(
        recompile_limit=1,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_limit_does_not_skip_other_regions(self):
        """When one region hits its recompile limit and goes RUN_ONLY,
        other regions (both isolated and non-isolated) can still compile."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_default = torch.compile(f, backend="eager", dynamic=False)

        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id
        # The two regions and the default bucket are genuinely distinct.
        self.assertNotEqual(id_a, id_b)
        self.assertNotEqual(id_a, -1)

        # Region A compiles once, then hits limit
        opt_a(torch.randn(3))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)
        opt_a(torch.randn(4))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # Region B still compiles
        opt_b(torch.randn(5))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 1)

        # Default (non-isolated) region still compiles
        opt_default(torch.randn(6))
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 1)

    @torch._dynamo.config.patch(
        recompile_limit=1,
        automatic_dynamic_shapes=False,
    )
    def test_isolate_recompiles_region_run_only_persists(self):
        """After hitting the recompile limit, RUN_ONLY is persisted per-region
        in ExtraState.region_strategy_map. Subsequent calls skip the callback
        entirely (no repeated limit-hit warnings). Cached shapes still work."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id

        # Region A compiles shape 3
        opt_a(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # Region A hits limit — RUN_ONLY set for this region
        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # RUN_ONLY persists — callback not re-entered on new shapes
        opt_a(torch.randn(5))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 1)

        # Cached shape 3 still produces correct result
        x3 = torch.randn(3)
        self.assertEqual(opt_a(x3), f(x3))
        self.assertEqual(cnt.frame_count, 1)

        # Region B is unaffected
        opt_b(torch.randn(6))
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 1)

    # ===== Default strategy × region: SKIP inherited, RUN_ONLY not =====

    def test_isolate_recompiles_late_global_skip_overrides_region(self):
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        region = opt._isolate_recompiles_id
        self.assertNotEqual(region, -1)
        opt(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, region)), 1)

        torch._dynamo.eval_frame.skip_code(f.__code__)
        x = torch.randn(4)
        self.assertEqual(opt(x), f(x))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(len(_get_cache_entries_for_region(f, region)), 1)

    def test_isolate_recompiles_global_recursive_skip_precedence(self):
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            y = x.sin()
            torch._dynamo.graph_break()
            return y.cos()

        opt = torch.compile(f, backend=cnt, dynamic=False, isolate_recompiles=True)
        self.assertNotEqual(opt._isolate_recompiles_id, -1)
        opt(torch.randn(3))
        self.assertEqual(cnt.frame_count, 2)

        torch._dynamo.eval_frame.set_code_exec_strategy(
            f.__code__,
            FrameExecStrategy(FrameAction.DEFAULT, FrameAction.SKIP),
        )
        opt(torch.randn(4))

        self.assertEqual(cnt.frame_count, 3)

    def test_isolate_recompiles_inherits_default_skip(self):
        """Global SKIP (from skip_code / @torch._dynamo.skip / FX plumbing /
        TorchScript __init__ / etc.) is a correctness decision — the code
        must not be traced. Isolated regions inherit this SKIP, so neither
        the default nor isolated wrapper compiles a skip_code-marked code
        object. Only the automatic RUN_ONLY (from a prior non-isolated
        recompile-limit hit) is prevented from bleeding into regions."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        torch._dynamo.eval_frame.skip_code(f.__code__)

        opt_default = torch.compile(f, backend=cnt)
        opt_default(torch.randn(3))
        self.assertEqual(cnt.frame_count, 0)
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

        opt_iso = torch.compile(f, backend=cnt, isolate_recompiles=True)
        id_iso = opt_iso._isolate_recompiles_id
        # A genuine isolated region (distinct from the default bucket) that
        # nonetheless inherits the global SKIP.
        self.assertNotEqual(id_iso, -1)

        x = torch.randn(3)
        self.assertEqual(opt_iso(x), f(x))
        self.assertEqual(cnt.frame_count, 0)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_iso)), 0)

    def test_isolate_recompiles_ignores_default_run_only(self):
        """Regression for the RUN_ONLY-bleed case: a prior non-isolated
        recompile-limit hit sets RUN_ONLY on extra->strategy. A later
        isolated region on the same code object must not inherit that
        RUN_ONLY and must compile normally."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        # Trip the non-isolated recompile limit so RUN_ONLY is persisted
        # to extra->strategy (non-isolated bucket).
        with torch._dynamo.config.patch(
            recompile_limit=1, automatic_dynamic_shapes=False
        ):
            opt_default = torch.compile(f, backend=cnt, dynamic=False)
            opt_default(torch.randn(3))
            opt_default(torch.randn(4))  # hits limit → RUN_ONLY persisted
            opt_default(torch.randn(5))  # RUN_ONLY path, no compile
        self.assertEqual(cnt.frame_count, 1)

        # Isolated region must ignore the persisted RUN_ONLY.
        opt_iso = torch.compile(f, backend=cnt, isolate_recompiles=True)
        id_iso = opt_iso._isolate_recompiles_id
        opt_iso(torch.randn(6))
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(len(_get_cache_entries_for_region(f, id_iso)), 1)

    # ===== Cache internals: insertion order, fallback, shared bucket =====

    @torch._dynamo.config.patch(recompile_limit=2, automatic_dynamic_shapes=False)
    @torch._dynamo.testing.lru_cache_reordering(True)
    def test_isolate_recompiles_insertion_order_per_region(self):
        """New entries are added at the front of their region's list.
        Interleaved compilations across regions don't mix ordering.
        After hitting recompile_limit, entries are frozen."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id
        self.assertNotEqual(id_a, id_b)

        # Interleave compilations
        opt_a(torch.randn(3))
        opt_b(torch.randn(10))
        opt_a(torch.randn(4))
        opt_b(torch.randn(11))

        # 4 entries total across the two regions (2 each), not pooled into one.
        self.assertEqual(_get_total_cache_entry_count(f), 4)

        # Newest at front in each region
        entries_a = _get_cache_entries_for_region(f, id_a)
        self.assertEqual(len(entries_a), 2)
        self.assertGreater(
            entries_a[0].compile_id.frame_compile_id,
            entries_a[1].compile_id.frame_compile_id,
        )

        entries_b = _get_cache_entries_for_region(f, id_b)
        self.assertEqual(len(entries_b), 2)
        self.assertGreater(
            entries_b[0].compile_id.frame_compile_id,
            entries_b[1].compile_id.frame_compile_id,
        )

        # Both at limit — no new entries
        opt_a(torch.randn(5))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_a)), 2)
        opt_b(torch.randn(12))
        self.assertEqual(len(_get_cache_entries_for_region(f, id_b)), 2)

    @torch._dynamo.config.patch(automatic_dynamic_shapes=False)
    @torch._dynamo.testing.lru_cache_reordering(True)
    def test_isolate_recompiles_lru_move_to_front(self):
        """On a cache hit, the matched entry moves to the front of its
        region's list (LRU). Verify by inspecting compile_id ordering
        before and after the hit. Also verify cross-region independence."""

        def f(x):
            return x.sin()

        opt_a = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        opt_b = torch.compile(
            f, backend="eager", dynamic=False, isolate_recompiles=True
        )
        id_a = opt_a._isolate_recompiles_id
        id_b = opt_b._isolate_recompiles_id

        # Region A: compile shapes 3, 4, 5.
        # Insertion order (newest at front): [5, 4, 3]
        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        opt_a(torch.randn(5))

        entries_a = _get_cache_entries_for_region(f, id_a)
        self.assertEqual(len(entries_a), 3)
        ids_before = [e.compile_id for e in entries_a]

        # Region B: compile shapes 6, 7.
        opt_b(torch.randn(6))
        opt_b(torch.randn(7))
        entries_b = _get_cache_entries_for_region(f, id_b)

        # Hit region A with shape 3 (oldest entry, at back) — LRU moves to front
        opt_a(torch.randn(3))
        entries_a_after = _get_cache_entries_for_region(f, id_a)
        ids_after = [e.compile_id for e in entries_a_after]

        # shape-3 entry was last, now first
        self.assertEqual(ids_after[0], ids_before[-1])
        self.assertEqual(ids_after[1], ids_before[0])
        self.assertEqual(ids_after[2], ids_before[1])

        # No new entries — cache hit, not recompilation
        self.assertEqual(len(entries_a_after), 3)

        # Region B order unchanged — LRU on A doesn't affect B
        entries_b_after = _get_cache_entries_for_region(f, id_b)
        self.assertEqual(
            [e.compile_id for e in entries_b_after],
            [e.compile_id for e in entries_b],
        )

    def test_non_isolated_entries_visible_to_isolated(self):
        """Non-isolated entries (bucket -1) are visible to isolated regions
        via read-only fallback when the backend matches. BC friendly —
        isolated compiles reuse existing non-isolated compilations."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.exp()

        opt_global = torch.compile(f, backend=cnt)
        opt_global(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        opt_isolated = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_isolated(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        # The reuse is genuine cross-bucket fallback: opt_isolated is a real
        # region (not the default), it added no entry of its own, and the reused
        # entry lives in the default (-1) bucket.
        self.assertNotEqual(opt_isolated._isolate_recompiles_id, -1)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_isolated._isolate_recompiles_id)),
            0,
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 1)

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_isolate_recompiles_reasons_include_default_bucket(self):
        """Recompile-reason logging for an isolated region must also walk
        the default (-1) bucket. lookup() checks default entries as a
        fallback for isolated regions, so their guard failures are real
        and must not be dropped from the recompile-reason log."""
        default_fails: list[str] = []
        region_fails: list[str] = []

        def record_default(failure):
            default_fails.append(failure.reason)

        def record_region(failure):
            region_fails.append(failure.reason)

        def f(x):
            return x.sum()

        opt_default = torch._dynamo.optimize(
            "eager", guard_fail_fn=record_default, dynamic=False
        )(f)
        opt_isolated = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=record_region,
            dynamic=False,
            isolate_recompiles=True,
        )(f)

        # Populate default bucket with a shape-3 entry.
        opt_default(torch.randn(3))
        # Populate region bucket with a shape-4 entry.
        opt_isolated(torch.randn(4))
        # Recompile in the region: shape-5 misses both buckets.
        # The logging path must report guard failures for BOTH the
        # region's shape-4 entry and the default bucket's shape-3 entry.
        opt_isolated(torch.randn(5))

        self.assertTrue(
            region_fails,
            lambda msg: f"{msg}\nregion entries' guard failures missing: {region_fails}",
        )
        self.assertTrue(
            default_fails,
            lambda msg: f"{msg}\ndefault-bucket entries' guard failures dropped from "
            f"recompile reasons (bug): {default_fails}",
        )
        # Region and default are separate buckets: only shape-3 is in the
        # default bucket; the region holds its own shape-4/5 entries.
        self.assertNotEqual(opt_isolated._isolate_recompiles_id, -1)
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 1)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_isolated._isolate_recompiles_id)),
            2,
        )

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_non_isolated_reasons_unchanged(self):
        """Regression: recompile-reason logging for non-isolated compiles
        (id=-1) must still work. The split between cache_entries and
        cache_entries_for_reasons should not have changed this path."""
        fails: list[str] = []

        def f(x):
            return x.sum()

        opt = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=lambda failure: fails.append(failure.reason),
            dynamic=False,
        )(f)

        opt(torch.randn(3))
        opt(torch.randn(4))
        self.assertTrue(
            fails, lambda msg: f"{msg}\nno recompile reasons logged: {fails}"
        )

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_isolate_recompiles_reasons_include_all_default_entries(self):
        """When the default bucket has multiple entries, recompile-reason
        logging from an isolated region must report guard failures from
        each of them, not just one."""
        default_fails: list[str] = []

        def f(x):
            return x.sum()

        opt_default = torch._dynamo.optimize(
            "eager",
            guard_fail_fn=lambda failure: default_fails.append(failure.reason),
            dynamic=False,
        )(f)
        opt_default(torch.randn(3))
        opt_default(torch.randn(4))

        # Prime the region with one entry — recompile-reason logging only
        # fires on subsequent calls (is_recompilation requires the region
        # to already have ≥1 entry).
        opt_iso = torch._dynamo.optimize(
            "eager", dynamic=False, isolate_recompiles=True
        )(f)
        opt_iso(torch.randn(5))
        default_fails.clear()

        # Recompile in the region — shape 6 misses the region entry and
        # both default entries. All three should contribute guard-failure
        # reasons; default_fails must receive both default entries' fails.
        opt_iso(torch.randn(6))

        self.assertGreaterEqual(
            len(default_fails),
            2,
            lambda msg: f"{msg}\nexpected guard failures for both default entries, got {default_fails}",
        )
        # The two default entries (shapes 3, 4) stay in the default bucket; the
        # region's shape-5/6 entries live in its own bucket.
        self.assertNotEqual(opt_iso._isolate_recompiles_id, -1)
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 2)

    def test_isolate_recompiles_reset_clears_region_strategy(self):
        """torch._dynamo.reset() must clear region_strategy_map on
        ExtraState. Otherwise a RUN_ONLY persisted by a prior region
        would survive reset and prevent the new region from compiling."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        with torch._dynamo.config.patch(
            recompile_limit=1, automatic_dynamic_shapes=False
        ):
            opt_a = torch.compile(
                f, backend=cnt, dynamic=False, isolate_recompiles=True
            )
            opt_a(torch.randn(3))
            opt_a(torch.randn(4))  # hits limit → region RUN_ONLY persisted
            self.assertEqual(cnt.frame_count, 1)

        torch._dynamo.reset()

        opt_b = torch.compile(f, backend=cnt, isolate_recompiles=True)
        # Both are genuine isolated regions (distinct from the default bucket);
        # the RUN_ONLY persisted for opt_a's region must not survive reset.
        self.assertNotEqual(opt_a._isolate_recompiles_id, -1)
        self.assertNotEqual(opt_b._isolate_recompiles_id, -1)
        opt_b(torch.randn(5))
        self.assertEqual(cnt.frame_count, 2)

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_non_isolated_compiles_share_cache(self):
        """Without isolate_recompiles, two compile calls share bucket -1.
        They share cache hits AND recompile limits."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.exp()

        opt_a = torch.compile(f, backend=cnt, dynamic=False)
        opt_b = torch.compile(f, backend=cnt, dynamic=False)

        opt_a(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        # Cache hit from opt_a's entry
        opt_b(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)

        # New shape from opt_b counts toward shared limit
        opt_b(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        # Shared limit exceeded
        with self.assertRaises(FailOnRecompileLimitHit):
            opt_a(torch.randn(5))

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_different_backends_shared_cache_without_isolate(self):
        """Baseline: without isolate_recompiles, different backends share the
        cache. Entries from backend A count against backend B's limit."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sum()

        opt_a = torch.compile(f, backend=cnt_a, dynamic=False)
        opt_b = torch.compile(f, backend=cnt_b, dynamic=False)

        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 2)

        with self.assertRaises(FailOnRecompileLimitHit):
            opt_b(torch.randn(5))

    @torch._dynamo.config.patch(
        recompile_limit=2,
        fail_on_recompile_limit_hit=True,
        automatic_dynamic_shapes=False,
    )
    def test_different_backends_independent_with_isolate(self):
        """With isolate_recompiles, different backends get independent buckets."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sum()

        opt_a = torch.compile(f, backend=cnt_a, dynamic=False, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt_b, dynamic=False, isolate_recompiles=True)

        opt_a(torch.randn(3))
        opt_a(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 2)

        # B compiles independently
        opt_b(torch.randn(5))
        self.assertEqual(cnt_b.frame_count, 1)
        opt_b(torch.randn(6))
        self.assertEqual(cnt_b.frame_count, 2)

    # ===== Lifecycle: reset, resume functions, GC =====

    def test_isolate_recompiles_reset(self):
        """torch._dynamo.reset() clears all regions."""
        cnt_a = torch._dynamo.testing.CompileCounter()
        cnt_b = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.cos()

        opt_a = torch.compile(f, backend=cnt_a, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt_b, isolate_recompiles=True)

        opt_a(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 1)
        self.assertEqual(cnt_b.frame_count, 1)
        # Each region owns one entry; nothing leaked to the default bucket.
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_a._isolate_recompiles_id)), 1
        )
        self.assertEqual(
            len(_get_cache_entries_for_region(f, opt_b._isolate_recompiles_id)), 1
        )
        self.assertEqual(len(_get_cache_entries_for_region(f, -1)), 0)

        torch._dynamo.reset()

        opt_a(torch.randn(3))
        opt_b(torch.randn(4))
        self.assertEqual(cnt_a.frame_count, 2)
        self.assertEqual(cnt_b.frame_count, 2)

    @torch._dynamo.config.patch(recompile_limit=3)
    def test_isolate_recompiles_resume_function(self):
        """Resume functions from a graph break are bucketed by their region's
        isolate_recompiles_id, both for cache lookup and for the per-region
        recompile limit. Region A exhausting its resume-frame limit leaves
        region B free to compile the same main/resume frames independently
        (they share the backend, so without isolation B would cache-hit A)."""
        cnt = torch._dynamo.testing.CompileCounter()

        mode = {"value": "a"}

        def f(x):
            a = x.sin()
            torch._dynamo.graph_break()
            if mode["value"] == "a":
                return a.cos()
            elif mode["value"] == "b":
                return a.tan()
            elif mode["value"] == "c":
                return a.exp()
            else:
                return a + 1

        opt_a = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_b = torch.compile(f, backend=cnt, isolate_recompiles=True)
        self.assertNotEqual(opt_a._isolate_recompiles_id, opt_b._isolate_recompiles_id)

        # Region A, first call: main frame (sin) + resume frame (cos) = 2.
        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 2)

        # Each new mode recompiles only region A's resume frame (main cached).
        for m, expected in (("b", 3), ("c", 4)):
            mode["value"] = m
            opt_a(torch.randn(4))
            self.assertEqual(cnt.frame_count, expected)

        # Region A's resume frame has 3 entries = recompile_limit. A fourth
        # mode is blocked (runs eager), so no new compile.
        mode["value"] = "d"
        opt_a(torch.randn(4))
        self.assertEqual(cnt.frame_count, 4)

        # Region B is independent: mode "a" would cache-hit region A's main and
        # resume frames without isolation, but here both recompile (+2).
        mode["value"] = "a"
        opt_b(torch.randn(4))
        self.assertEqual(cnt.frame_count, 6)

    def test_isolate_recompiles_gc_wrapper(self):
        """When an isolated compile wrapper is GC'd, orphaned cache entries
        remain. A new torch.compile gets a fresh region and compiles
        independently. reset() clears everything including orphans."""
        import gc

        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opt_a = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_a(torch.randn(3))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(self._num_cache_entries(f), 1)

        del opt_a
        gc.collect()

        # Orphaned entry persists
        self.assertEqual(self._num_cache_entries(f), 1)

        # Fresh region compiles independently
        opt_b = torch.compile(f, backend=cnt, isolate_recompiles=True)
        opt_b(torch.randn(3))
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(self._num_cache_entries(f), 2)

        torch._dynamo.reset()
        self.assertEqual(self._num_cache_entries(f), 0)

    # ===== Debug / introspection =====

    def test_isolate_recompiles_debug_cache_entry_list_deterministic_order(self):
        """_debug_get_cache_entry_list returns entries sorted by
        isolate_recompiles_id for deterministic output."""
        cnt = torch._dynamo.testing.CompileCounter()

        def f(x):
            return x.sin()

        opts = [
            torch.compile(f, backend=cnt, isolate_recompiles=True) for _ in range(6)
        ]
        for opt in reversed(opts):
            opt(torch.randn(3))

        entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(f)
        self.assertEqual(len(entries), 6)

        ids = [e.isolate_recompiles_id for e in entries]
        self.assertEqual(ids, sorted(ids))


instantiate_parametrized_tests(RecompileUxTests)
instantiate_parametrized_tests(RecompileHintWorkaroundTests)
instantiate_parametrized_tests(IsolateRecompilesTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
