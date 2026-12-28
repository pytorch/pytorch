# Owner(s): ["module: dynamo"]
import itertools
import operator
import random

import torch
import torch._inductor.test_case
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import counters
from torch.testing._internal.common_utils import HardwareClassification


class ItertoolsTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_itertools_islice(self):
        counters.clear()

        def fn(x):
            return itertools.islice(x, 2, 5, 2)

        x = torch.randn([0, 1, 2, 3, 4, 5])
        eager = fn(x)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x)

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_islice_default_step(self):
        counters.clear()

        def fn(x):
            return itertools.islice(x, 2, 5)

        x = torch.randn([0, 1, 2, 3, 4, 5])
        eager = fn(x)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x)

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_islice_default_end(self):
        counters.clear()

        def fn(x):
            return itertools.islice(x, 2)

        x = torch.randn([0, 1, 2, 3, 4, 5])
        eager = fn(x)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x)

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_repeat(self):
        counters.clear()

        def fn(x):
            r = itertools.repeat(100.0, 5)
            for i in r:
                x += i
            return x

        x = torch.randn([2, 5])
        eager = fn(x.clone())

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x.clone())

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_infinite_repeat(self):
        counters.clear()

        def fn(x):
            r = itertools.repeat(100.0)
            idx = 0
            for i in r:
                x += i
                idx = idx + 1
                if idx > 10:
                    break
            return x

        x = torch.randn([2, 5])
        eager = fn(x.clone())

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x.clone())

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_infinite_repeat_mutation(self):
        counters.clear()

        def fn(x):
            r = itertools.repeat(x)
            idx = 0
            for i in r:
                x += i
                i += 1
                idx = idx + 1
                if idx > 10:
                    break
            return x

        x = torch.randn([2, 5])
        eager = fn(x.clone())

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x.clone())

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_repeat_length_hint(self):
        def fn():
            return (
                operator.length_hint(itertools.repeat(None, 50)),
                operator.length_hint(itertools.repeat(None, 0)),
                operator.length_hint(itertools.repeat(None, -3)),
                operator.length_hint(itertools.repeat(None), 12),
            )

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(), compiled_fn())
        self.assertEqual(compiled_fn(), (50, 0, 0, 12))

    def test_itertools_repeat_repr(self):
        def fn():
            r = itertools.repeat("a", -1)
            bounded = repr(r)
            unbounded = repr(itertools.repeat(1 + 0j))
            return bounded, unbounded

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(), compiled_fn())
        self.assertEqual(compiled_fn(), ("repeat('a', 0)", "repeat((1+0j))"))

    def test_itertools_repeat_bounded_exhausts(self):
        def fn():
            return list(itertools.repeat("a", 3)) + list(itertools.repeat("b", -2))

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(), compiled_fn())
        self.assertEqual(compiled_fn(), ["a", "a", "a"])

    def test_itertools_repeat_partial_iteration(self):
        def fn():
            r = itertools.repeat("a", 3)
            next(r)
            return operator.length_hint(r), repr(r)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(), compiled_fn())
        self.assertEqual(compiled_fn(), (2, "repeat('a', 2)"))

    def test_itertools_infinite_count(self):
        for args in ([], [10], [5, -1]):
            counters.clear()

            def fn(x):
                r = itertools.count(*args)
                idx = 0
                for i in r:
                    x += i
                    idx = idx + 1
                    if idx > 10:
                        break
                return x

            x = torch.randn([2, 5])
            eager = fn(x.clone())

            compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
            compiled = compiled_fn(x.clone())

            self.assertEqual(list(eager), list(compiled))
            self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_count_from_uncompiled_region(self):
        counters.clear()
        counter = itertools.count()

        def fn(x):
            return x * (next(counter) + 1)

        x = torch.randn([2, 5])
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

        self.assertEqual(compiled_fn(x), x)
        self.assertEqual(compiled_fn(x), x * 2)
        self.assertEqual(next(counter), 2)
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_count_already_advanced(self):
        counters.clear()
        counter = itertools.count()
        # Advance the counter before entering the compiled region
        next(counter)  # 0
        next(counter)  # 1

        def fn(x):
            return x * (next(counter) + 1)

        x = torch.randn([2, 5])
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

        self.assertEqual(compiled_fn(x), x * 3)  # next(counter) = 2
        self.assertEqual(compiled_fn(x), x * 4)  # next(counter) = 3
        self.assertEqual(next(counter), 4)
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_count_kwargs(self):
        counters.clear()

        def fn():
            return (
                list(zip("abc", itertools.count(start=2, step=3))),
                list(zip("abc", itertools.count(step=-1))),
                list(zip("abc", itertools.count(2, step=3))),
            )

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled_fn(), fn())
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_count_repr(self):
        counters.clear()

        def fn():
            c = itertools.count(3)
            r0 = repr(c)
            next(c)
            r1 = repr(c)
            d = itertools.count(3, 5)
            r2 = repr(d)
            next(d)
            r3 = repr(d)
            # step==1 (int) is suppressed; a float step (even 1.0) is shown.
            r4 = repr(itertools.count(10.5, 1))
            r5 = repr(itertools.count(10, 1.0))
            return r0, r1, r2, r3, r4, r5

        expected = (
            "count(3)",
            "count(4)",
            "count(3, 5)",
            "count(8, 5)",
            "count(10.5)",
            "count(10, 1.0)",
        )
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled_fn(), fn())
        self.assertEqual(compiled_fn(), expected)
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_infinite_cycle(self):
        counters.clear()

        def fn(x):
            for iterator in (
                iter([]),
                iter([10, 11.0]),
                itertools.repeat(-1, 3),
                itertools.count(10),
            ):
                r = itertools.cycle(iterator)
                idx = 0
                x += 1
                for i in r:
                    x += i
                    idx = idx + 1
                    if idx > 10:
                        break
            return x

        x = torch.randn([2, 5])
        eager = fn(x.clone())

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x.clone())

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_cycle_reuses_initial_iterator(self):
        counters.clear()

        class Iterable:
            def __init__(self):
                self.calls = 0

            def __iter__(self):
                self.calls += 1
                return iter([self.calls, self.calls + 10])

        def fn(x):
            data = Iterable()
            values = itertools.cycle(data)
            return x + next(values) + next(values) + next(values), data.calls

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), (x + 13, 1))
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_accumulate_symint_default_sum(self):
        # https://github.com/pytorch/pytorch/issues/110287
        counters.clear()

        def fn(x):
            r = itertools.accumulate([x.size(0), x.size(1)])
            for i in r:
                x *= i
            return x

        x = torch.randn(2, 3)
        eager = fn(x.clone())

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x.clone())

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_accumulate_tensors_default_sum(self):
        counters.clear()

        def fn(a, b, c, d, x):
            l = [a, b, c, d, x]
            for i, t in enumerate(l):
                l[i] = t * x
            return itertools.accumulate(l)

        t_list = [torch.tensor([i + 1]) for i in range(4)]
        x = torch.tensor([[1, 2], [3, 4]])
        eager = fn(*t_list, x)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(*t_list, x)

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_accumulate_tensors_builtins(self):
        for builtin_op in [operator.mul, operator.sub, operator.pow]:
            counters.clear()

            def fn(a, b, c, d, x):
                l = [a, b, c, d, x]
                for i, t in enumerate(l):
                    l[i] = t * x
                return itertools.accumulate(l, builtin_op)

            t_list = [torch.tensor([i + 1]) for i in range(4)]
            x = torch.tensor([[1, 2], [3, 4]])
            eager = fn(*t_list, x)

            compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
            compiled = compiled_fn(*t_list, x)

            self.assertEqual(list(eager), list(compiled))
            self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_accumulate_tensors_kwargs(self):
        for kwargs in [
            {"func": operator.mul},
            {"initial": 100},
            {"func": operator.sub, "initial": -1},
        ]:
            counters.clear()

            def fn(a, b, c, d, x):
                l = [a, b, c, d, x]
                for i, t in enumerate(l):
                    l[i] = t * x
                return itertools.accumulate(l, **kwargs)

            t_list = [torch.tensor([i + 1]) for i in range(4)]
            x = torch.tensor([[1, 2], [3, 4]])

            compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
            compiled = compiled_fn(*t_list, x)
            eager = fn(*t_list, x)

            self.assertEqual(list(eager), list(compiled))
            self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_accumulate_tensors_user_defined(self):
        def udo_fn_0(a, b):
            return -1

        rando = random.randint(0, 1)

        def udo_fn_1(a, b):
            return a * rando + b * rando

        for udo_fn in [udo_fn_0, udo_fn_1]:
            counters.clear()
            torch._dynamo.reset()

            def fn(a, b, c, d, x):
                l = [a, b, c, d, x]
                for i, t in enumerate(l):
                    l[i] = t * x
                return itertools.accumulate(l, udo_fn)

            t_list = [torch.tensor([i]) for i in range(4)]
            x = torch.tensor([[1, 2], [3, 4]])
            eager = fn(*t_list, x)

            compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
            compiled = compiled_fn(*t_list, x)

            self.assertEqual(list(eager), list(compiled))
            self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_accumulate_tensors_user_defined_mutation(self):
        def udo_fn(a, b):
            a.sin_()
            return a + b

        def fn(a, b, c, d, x):
            l = [a, b, c, d, x]
            return itertools.accumulate(l, udo_fn)

        t_list = [torch.tensor([i]) for i in range(4)]
        x = torch.tensor([[1, 2], [3, 4]])
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

        with self.assertRaisesRegex(
            Unsupported,
            "Cannot reconstruct a generator with variable mutations",
        ):
            compiled_fn(*t_list, x)

    def test_itertools_accumulate_user_defined_generator_mutation(self):
        seen = []

        def gen(a):
            yield a
            seen.append(a)
            yield a + 1

        def udo_fn(a, b):
            return gen(a + b)

        def fn(a, b):
            l = [a, b]
            return itertools.accumulate(l, udo_fn)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

        with self.assertRaisesRegex(
            Unsupported,
            "Cannot reconstruct a generator with variable mutations",
        ):
            list(compiled_fn(torch.tensor([1]), torch.tensor([2])))

    def test_itertools_accumulate_user_defined_input_mutation(self):
        def fn(a, b, seen):
            def udo_fn(x, y):
                seen.append(x)
                return x + y

            return itertools.accumulate([a, b], udo_fn)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

        with self.assertRaisesRegex(
            Unsupported,
            "Cannot reconstruct a generator with variable mutations",
        ):
            compiled_fn(torch.tensor([1]), torch.tensor([2]), [])

    def test_itertools_accumulate_user_defined_closure_mutation(self):
        seen = []

        def udo_fn(a, b):
            seen.append(a)
            return a + b

        def fn(a, b):
            return itertools.accumulate([a, b], udo_fn)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

        with self.assertRaisesRegex(
            Unsupported,
            "Cannot reconstruct a generator with variable mutations",
        ):
            compiled_fn(torch.tensor([1]), torch.tensor([2]))
        self.assertEqual(seen, [])

    def test_itertools_accumulate_assume_constant_result_mutation(self):
        seen = []

        @torch._dynamo.assume_constant_result
        def get_seen():
            return seen

        def udo_fn(a, b):
            get_seen().append(a)
            return a + b

        def fn(a, b):
            return itertools.accumulate([a, b], udo_fn)

        with self.assertRaisesRegex(
            Unsupported,
            "Cannot reconstruct a generator with variable mutations",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.tensor([1]), torch.tensor([2])
            )
        self.assertEqual(seen, [])

    def test_itertools_accumulate_user_defined_local_mutation(self):
        def fn(a, b):
            seen = []

            def udo_fn(x, y):
                seen.append(x)
                return x + y * len(seen)

            return itertools.accumulate([a, b], udo_fn)

        eager = fn(torch.tensor([1]), torch.tensor([2]))
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(torch.tensor([1]), torch.tensor([2]))
        self.assertEqual(list(eager), list(compiled))

    def test_itertools_accumulate_user_defined_escaping_local_mutation(self):
        def fn(a, b):
            seen = []

            def udo_fn(x, y):
                seen.append(x)
                return x + y

            return itertools.accumulate([a, b], udo_fn), seen

        eager, seen = fn(torch.tensor([1]), torch.tensor([2]))
        self.assertEqual(seen, [])
        self.assertEqual(len(list(eager)), 2)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            Unsupported,
            "Cannot reconstruct a generator with variable mutations",
        ):
            compiled_fn(torch.tensor([1]), torch.tensor([2]))

    def test_pure_python_accumulate(self):
        def accumulate(iterable, func=lambda x, y: x + y):
            it = iter(iterable)
            try:
                # Initialize the accumulator with the first value from the iterable
                accumulator = next(it)
            except StopIteration:
                # If the iterable is empty, return an empty generator
                return
            yield accumulator

            for element in it:
                accumulator = func(accumulator, element)
                yield accumulator

        def fn(it):
            return accumulate(it)

        t_list = [torch.tensor([i]) for i in range(4)]
        eager = fn(t_list)

        counter = CompileCounter()
        compiled_fn = torch.compile(fn, backend=counter)
        compiled = compiled_fn(t_list)

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(counter.frame_count, 1)

    def test_itertools_groupby_pure_python_default_identify_func(self):
        counters.clear()

        def fn(l):
            return [(k, list(g)) for k, g in itertools.groupby(l)]

        l = [1, 2, 2, 3, 4, 4, 4, 1, 2]
        eager = fn(l)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(l)

        self.assertEqual(eager, compiled)
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_groupby_pure_python_key_func(self):
        counters.clear()

        def fn(l):
            return [(k, list(g)) for k, g in itertools.groupby(l, key=operator.neg)]

        l = [1, 2, -2, 3, 4, 4, -4, 0, -2]
        eager = fn(l)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(l)

        self.assertEqual(eager, compiled)
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_tee(self):
        counters.clear()

        def fn(l):
            a, b = itertools.tee(l)
            return list(a), list(b)

        l = [1, 2, 2, 3, 4, 4, 4, 1, 2]
        eager = fn(l)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(l)

        self.assertEqual(eager, compiled)
        self.assertEqual(len(counters["graph_break"]), 0)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
