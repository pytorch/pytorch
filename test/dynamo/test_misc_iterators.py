# Owner(s): ["module: dynamo"]
import sys
import unittest.mock

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.testing import CompileCounter, same
from torch.testing._internal.common_utils import HardwareClassification


class IteratorTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_user_defined_iter(self):
        class Mod:
            def __init__(self) -> None:
                self.a = [torch.randn(2, 2), torch.randn(2, 2)]

            def __iter__(self):
                return iter(self.a)

        def f(mod):
            ret = []
            for x in mod:
                ret.append(x + 1)
            return ret

        mod = Mod()
        counts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(f, backend=counts, fullgraph=True)
        ref = f(mod)
        res = opt_fn(mod)
        res = opt_fn(mod)
        res = opt_fn(mod)
        res = opt_fn(mod)
        self.assertTrue(same(ref, res))
        self.assertEqual(counts.frame_count, 1)

        mod.a.append(torch.randn(2, 2))
        # `for x in mod` is inlined, where iter(m.a) creates a guard on the list length of m.a
        # Mutating length of mod.a causes a re-compilation.
        ref2 = f(mod)
        res2 = opt_fn(mod)
        res2 = opt_fn(mod)
        res2 = opt_fn(mod)
        res2 = opt_fn(mod)
        self.assertTrue(same(ref2, res2))
        self.assertEqual(counts.frame_count, 2)

    def test_tensor__iter__(self):
        def fn(x):
            it = x.__iter__()
            for y in it:
                y.add_(1.0)
            return y

        torch._dynamo.testing.standard_test(
            self,
            fn,
            1,
            expected_ops=20,
        )

    def test_tensor_iter(self):
        def fn(x):
            for y in x:
                y.add_(1.0)
            return y

        torch._dynamo.testing.standard_test(
            self,
            fn,
            1,
            expected_ops=20,
        )

    def test_range_input(self):
        def fn(a, rng):
            x = a
            for i in rng:
                x = x + i
            return x

        def fn1(a):
            return fn(a, rng=range(3))

        return torch._dynamo.testing.standard_test(
            self, fn=fn1, nargs=1, expected_ops=3
        )

    def test_range_iter_guards(self):
        @torch.compile(backend="eager")
        def func():
            @torch._dynamo.disable(recursive=False)
            def run(n):
                # For python <= 3.11, list comprehension is implemented by
                # desugaring to:
                # 1. creation of an iterator object
                # 2. calling a new `listcomp` function with (1)
                #
                # In this test we force Dynamo to trace through (2) as the root
                # frame, thereby ensuring we have the right guards for range
                # iterators.
                xs = [torch.ones(1) for i in range(n)]
                return torch.concat(xs)

            return run(2), run(3)

        res2, res3 = func()
        self.assertTrue(same(res2, torch.ones(2)))
        self.assertTrue(same(res3, torch.ones(3)))

    def test_range___iter__(self):
        def func(x):
            it = range(3).__iter__()
            return x + next(it)

        opt_func = torch.compile(func, backend="eager", fullgraph=True)
        x = torch.randn(3)
        self.assertTrue(same(func(x), opt_func(x)))

    def test_range_iter_side_effects(self):
        @torch.compile(backend="eager", fullgraph=True)
        def run(x, it):
            n = next(it)
            return x + n

        it = iter(range(1, 3))
        res = run(torch.zeros(1), it)
        self.assertTrue(same(res, torch.ones(1)))
        self.assertEqual(next(it), 2)

    def test_yield_from(self):
        def yield_from_fn(t_list, k):
            def yield_from_gen(l):
                l2 = [t * k for t in l]
                yield from l2

            return [t * k for t in yield_from_gen(t_list)]

        t_list = [torch.randn([2, 3]) for _ in range(3)]
        eager = yield_from_fn(t_list, 2)
        counter = CompileCounter()
        compiled = torch.compile(yield_from_fn, backend=counter)(t_list, 2)
        self.assertEqual(eager, compiled)
        self.assertEqual(counter.frame_count, 1)

    def test_yield_from_in_a_loop(self):
        def gen2():
            yield 1

        def gen1():
            for value in range(5):
                yield from gen2()

        def fn(x):
            c = 0
            for i in gen1():
                c = c + i
            return x + c

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.zeros(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_yield_send_to_subgenerator_graph_break(self):
        def subgenerator(tensor):
            multiplier = yield
            yield tensor * multiplier

        def main_generator(t_list):
            for tensor in t_list:
                subgen = subgenerator(tensor)
                next(subgen)
                yield from subgen.send(torch.tensor([10]))

        t_list = [torch.tensor([i]) for i in range(5)]
        eager = list(main_generator(t_list))

        counter = CompileCounter()
        compiled_fn = torch.compile(main_generator, backend=counter)
        compiled = list(compiled_fn(t_list))

        self.assertEqual(eager, compiled)
        self.assertEqual(counter.frame_count, 0)

    def test_iterator_limit(self):
        def fn(x):
            def gen():
                while True:
                    yield x

            return list(gen())

        x = torch.randn([0, 1, 2, 3, 4, 5])
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        # symbolic_convert imports the limit by value, so patch it there. A small
        # limit exercises the same bail-out without tracing 100k YIELD_VALUEs.
        with (
            unittest.mock.patch.object(
                torch._dynamo.symbolic_convert, "MAX_ITERATOR_LIMIT", 100
            ),
            self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "infinite generator"),
        ):
            compiled_fn(x)

    def test_iter_version(self):
        def fn(x):
            s = 0
            for i in torch.__version__:
                try:
                    s += int(i)
                except ValueError:
                    pass
            return (x + s).sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3, 3)
        self.assertEqual(fn(x), opt_fn(x))

    def test_iter_type(self):
        @torch.compile(fullgraph=True, backend="eager")
        def fn(y):
            x = iter([])
            if isinstance(x, list):
                return y + 1
            else:
                return y + 2

        res = fn(torch.ones(2))
        self.assertEqual(torch.ones(2) + 2, res)

    def test_sequence_iter_setstate_negative_clamps(self):
        # CPython iter_setstate clamps a negative index to 0.
        class Seq:
            def __getitem__(self, i):
                return i

        def fn():
            it = iter(Seq())
            it.__setstate__(-42)
            return next(it), next(it)

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), (0, 1))

    def test_sequence_iter_setstate_positive(self):
        class Seq:
            def __getitem__(self, i):
                return i

        def fn():
            it = iter(Seq())
            it.__setstate__(5)
            return next(it), next(it)

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), (5, 6))

    def test_sequence_iter_overflow(self):
        # CPython iter_iternext raises OverflowError once the index reaches
        # sys.maxsize (PY_SSIZE_T_MAX) and cannot advance further.
        class Seq:
            def __getitem__(self, i):
                return i

        def fn():
            it = iter(Seq())
            it.__setstate__(sys.maxsize - 2)
            vals = [next(it), next(it)]
            try:
                next(it)
            except OverflowError:
                vals.append("overflow")
            return vals

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), [sys.maxsize - 2, sys.maxsize - 1, "overflow"])

    def test_callable_iter_reentrant_exhaustion(self):
        # gh-101892: a two-argument iter() whose callable reentrantly exhausts
        # the iterator must raise StopIteration even when the outer call then
        # returns a non-sentinel value.
        HAS_MORE = 1
        NO_MORE = 2

        def fn():
            state = {"recursive": False, "it": None}

            def spam():
                if state["recursive"]:
                    return NO_MORE
                state["recursive"] = True
                list(state["it"])
                return HAS_MORE

            state["it"] = iter(spam, NO_MORE)
            try:
                next(state["it"])
            except StopIteration:
                return "stopped"
            return "no stop"

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), "stopped")


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
