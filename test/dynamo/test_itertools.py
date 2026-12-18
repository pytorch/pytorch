# Owner(s): ["module: dynamo"]
import itertools
import operator
import random
from unittest.mock import patch

import torch
import torch._inductor.test_case
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import counters
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)


try:
    from .utils import make_test, WithIndex
except ImportError:
    from utils import make_test, WithIndex


class ItertoolsTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_itertools_islice(self):
        counters.clear()

        def fn(x):
            return itertools.islice(x, 2, 5, 2)

        x = torch.arange(6.0)
        eager = fn(x)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x)

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_islice_default_step(self):
        counters.clear()

        def fn(x):
            return itertools.islice(x, 2, 5)

        x = torch.arange(6.0)
        eager = fn(x)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled = compiled_fn(x)

        self.assertEqual(list(eager), list(compiled))
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_itertools_islice_default_end(self):
        counters.clear()

        def fn(x):
            return itertools.islice(x, 2)

        x = torch.arange(6.0)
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

    @make_test
    def test_itertools_product(a, b):
        v = a
        for x, i in itertools.product([a, b], [1, 2]):
            v = v + x * i
        return v

    def test_itertools_product_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(*args, **kwargs):
            return torch.tensor(list(itertools.product(*args, **kwargs)))

        self.assertRaises(Unsupported, fn, [1, 2, 3], fake_arg=1)

    @parametrize("backend", ["eager", "aot_eager"])
    def test_itertools_product_zero_repeat_preserves_inputs(self, backend):
        def fn(x):
            first = iter([7, 8])
            second = iter([9, 10])
            product = list(itertools.product(first, second, repeat=0))
            return x + next(first, -1) + next(second, -1), product

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        self.assertEqual(fn(x), (x + 16, [()]))
        self.assertEqual(compiled(x), fn(x))

    def test_itertools_product_zero_repeat_does_not_call_iter(self):
        class Iterable:
            def __iter__(self):
                raise AssertionError("repeat=0 must not call iter")

        def fn(x):
            return x + len(list(itertools.product(Iterable(), repeat=0)))

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("repeat", ["index", "negative", "float", "str", "too_large"])
    def test_itertools_product_repeat_conversion(self, repeat):
        r = {
            "index": WithIndex(),
            "negative": -1,
            "float": 1.5,
            "str": "x",
            "too_large": 2**80,
        }[repeat]

        def fn(x):
            try:
                return x + len(list(itertools.product([1, 2], repeat=r))), None
            except (TypeError, ValueError, OverflowError) as e:
                return x, (type(e).__name__, str(e))

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_itertools_product_lazy(self):
        def fn(x):
            pool = [x, x + 1]
            it = itertools.product(pool, repeat=2)
            pool.clear()
            a, b = next(it)
            return a + b

        x = torch.tensor(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with patch("torch._dynamo.variables.iter.MAX_ITERATOR_LIMIT", 1):
            self.assertEqual(compiled(x), fn(x))

    def test_itertools_product_large_next(self):
        def fn(x):
            a, b, c = next(itertools.product(range(2000), repeat=3))
            return x + a + b + c

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("n", (2, 3))
    def test_itertools_product_unpack_limit(self, n):
        def fn(x):
            return x + len(tuple(itertools.product(range(n), repeat=2)))

        x = torch.tensor(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with patch("torch._dynamo.variables.iter.MAX_ITERATOR_LIMIT", 4):
            if n == 2:
                self.assertEqual(compiled(x), fn(x))
            else:
                with self.assertRaisesRegex(Unsupported, "iterator limit exceeded"):
                    compiled(x)

    def test_itertools_product_partial_unpack(self):
        def fn(x):
            it = itertools.product(range(2), repeat=2)
            match = {(0, 1)}.isdisjoint(it)
            return x + match, tuple(it), list(it)

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_itertools_product_reconstruct(self):
        def fn(x):
            it = itertools.product([x, x + 1], [2, 3], repeat=2)
            return next(it), it

        x = torch.tensor(1)
        first, it = torch.compile(fn, backend="eager", fullgraph=True)(x)
        expected_first, expected_it = fn(x)
        self.assertEqual(first, expected_first)
        self.assertIs(type(it), itertools.product)
        remaining = list(it)
        self.assertIs(remaining[0][0], x)
        self.assertEqual(remaining, list(expected_it))

    def test_itertools_product_graph_break(self):
        def fn(x):
            it = itertools.product([1, 2], [3, 4])
            first = next(it)
            y = x + first[1]
            torch._dynamo.graph_break()
            second = next(it)
            return y + second[1], first, second, list(it)

        x = torch.tensor(1)
        cnt = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=cnt)(x), fn(x))
        self.assertEqual(cnt.frame_count, 2)

    def test_itertools_product_comparisons(self):
        def fn(x):
            it = itertools.product([x])
            other = itertools.product([x])
            return (
                x + 1,
                iter(it) is it,
                it is not other,
                it == it,
                it != other,
                it == None,  # noqa: E711
            )

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_itertools_product_zero_repeat_generator(self):
        def fn(x):
            gen = (i for i in range(3))
            it = itertools.product(gen, repeat=0)
            return x + 1, list(it), list(gen)

        x = torch.tensor(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), (x + 1, [()], [0, 1, 2]))

    @parametrize("n", (0, 1))
    def test_itertools_product_exhausted(self, n):
        def fn(x):
            it = itertools.product(range(n), repeat=2)
            return x + 1, list(it), next(it, None), it

        x = torch.tensor(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result, items, default, it = compiled(x)
        self.assertEqual((result, items, default), fn(x)[:3])
        self.assertIs(type(it), itertools.product)
        self.assertEqual(list(it), [])

    def test_itertools_permutations_basic(self):
        def fn():
            return torch.tensor(list(itertools.permutations([1, 2, 3], 2)))

        actual = torch.compile(fn, backend="eager", fullgraph=True)()
        expected = fn()
        self.assertEqual(actual, expected)

    def test_itertools_permutations_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(*args, **kwargs):
            return torch.tensor(list(itertools.permutations(*args, **kwargs)))

        self.assertRaises(Unsupported, fn)
        self.assertRaises(Unsupported, fn, [1, 2, 3], 1, 2)
        self.assertRaises(Unsupported, fn, [1, 2, 3], fake_arg=1)
        self.assertRaises(Unsupported, fn, [1, 2, 3], -1)

    @make_test
    def test_itertools_filterfalse_basic(a, b):
        for x in itertools.filterfalse(lambda x: x > 0, [-0.5, 0, 0.5]):
            a += x
        return a

    @make_test
    def test_itertools_chain(a, b):
        v = a
        for x in itertools.chain([a, b], [1, 2]):
            v = v + x
        return v

    @make_test
    def test_itertools_chain_from_iterable(a, b):
        v = a
        for x in itertools.chain.from_iterable([[a, b], [1, 2]]):
            v = v + x
        return v

    def test_itertools_chain_fullgraph(self):
        def fn(a, b):
            result = a
            for x in itertools.chain([a, b], [1, 2], [3]):
                result = result + x
            return result

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        a, b = torch.tensor(1.0), torch.tensor(2.0)
        self.assertEqual(fn(a, b), opt_fn(a, b))

    def test_itertools_chain_from_iterable_fullgraph(self):
        def fn(a, b):
            result = a
            for x in itertools.chain.from_iterable([[a, b], [1, 2]]):
                result = result + x
            return result

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        a, b = torch.tensor(1.0), torch.tensor(2.0)
        self.assertEqual(fn(a, b), opt_fn(a, b))

    def test_itertools_chain_reconstruct(self):
        def fn(a):
            it = itertools.chain([a + 1, a + 2], [a + 3])
            result = next(it)
            return it, result

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        a = torch.tensor(0.0)
        it_ref, r_ref = fn(a)
        it_opt, r_opt = opt_fn(a)
        self.assertEqual(r_ref, r_opt)
        self.assertEqual(list(it_ref), list(it_opt))

    def test_itertools_reconstruct(self):
        def fn(a):
            it1 = itertools.repeat(1)
            it2 = itertools.count(2)
            for _ in range(3):
                a += next(it1)
                a += next(it2)
            return it1, it2, a

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        i1, i2, a = fn(torch.ones(3, 3))
        it1, it2, b = opt_fn(torch.ones(3, 3))
        self.assertEqual(next(i1), next(it1))
        self.assertEqual(next(i2), next(it2))
        self.assertEqual(a, b)

    def test_itertools_islice_basic_ops(self):
        # Test cases taken from the CPython test TestBasicOps.test_islice. That test has a lot of
        # cases that we can't realistically support, whence we copy the sensible cases here.
        # fn collects (actual, expected) pairs instead of asserting inline: tracing
        # TestCase.assertEqual costs seconds and tests nothing about islice.
        def fn():
            checks = []

            for args in [  # islice(args) should agree with range(args)
                (10, 20, 3),
                (10, 3, 20),
                (10, 20),
                (10, 10),
                (10, 3),
                (20,),
            ]:
                checks.append(
                    (list(itertools.islice(range(100), *args)), list(range(*args)))
                )

            for args, tgtargs in [  # Stop when seqn is exhausted
                ((10, 110, 3), ((10, 100, 3))),
                ((10, 110), ((10, 100))),
                ((110,), (100,)),
            ]:
                checks.append(
                    (list(itertools.islice(range(100), *args)), list(range(*tgtargs)))
                )

            # Test stop=None
            checks.append((list(itertools.islice(range(10), None)), list(range(10))))
            checks.append(
                (list(itertools.islice(range(10), None, None)), list(range(10)))
            )
            checks.append(
                (list(itertools.islice(range(10), None, None, None)), list(range(10)))
            )
            checks.append(
                (list(itertools.islice(range(10), 2, None)), list(range(2, 10)))
            )
            checks.append(
                (list(itertools.islice(range(10), 1, None, 2)), list(range(1, 10, 2)))
            )

            # Test number of items consumed     SF #1171417
            it = iter(range(10))
            checks.append((list(itertools.islice(it, 3)), list(range(3))))
            checks.append((list(it), list(range(3, 10))))

            it = iter(range(10))
            checks.append((list(itertools.islice(it, 3, 3)), []))
            checks.append((list(it), list(range(3, 10))))

            # Issue #10323:  Less islice in a predictable state
            c = itertools.count()
            checks.append((list(itertools.islice(c, 1, 3, 50)), [1]))
            checks.append((next(c), 3))

            return checks

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        for actual, expected in opt_fn():
            self.assertEqual(actual, expected)

    def test_itertools_islice_intlike(self):
        # CPython issue #30537: islice can accept integer-like objects as arguments.
        class IntLike:
            def __init__(self, val):
                self.val = val

            def __index__(self):
                return self.val

        def fn():
            return (
                list(itertools.islice(range(100), IntLike(10))),
                list(itertools.islice(range(100), IntLike(10), IntLike(50))),
                list(
                    itertools.islice(range(100), IntLike(10), IntLike(50), IntLike(5))
                ),
            )

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(
            opt_fn(), (list(range(10)), list(range(10, 50)), list(range(10, 50, 5)))
        )

    @parametrize(
        "name, args",
        (
            subtest(("islice", (1, 2)), name="islice_not_iterable"),
            subtest(("islice", ([1], -1)), name="islice_negative_stop"),
            subtest(("islice", ([1], 1.5)), name="islice_float_stop"),
            subtest(("islice", ([1], -1, 2)), name="islice_negative_start"),
            subtest(("islice", ([1], 0, 2, 0)), name="islice_zero_step"),
            subtest(("islice", ([1],)), name="islice_too_few_args"),
            subtest(("islice", ([1], 0, 1, 2, 3)), name="islice_too_many_args"),
            subtest(("islice", ([1], 2**100)), name="islice_huge_stop"),
            subtest(("islice", ([1], 2**100, 5)), name="islice_huge_start"),
            subtest(("dropwhile", (bool, 1)), name="dropwhile_not_iterable"),
            subtest(("takewhile", (bool, 1)), name="takewhile_not_iterable"),
            subtest(("starmap", (bool, 1)), name="starmap_not_iterable"),
            subtest(("permutations", ([1, 2], 1.5)), name="permutations_float_r"),
            subtest(("permutations", (1, 1.5)), name="permutations_not_iterable"),
            subtest(("combinations", ([1, 2], 1.5)), name="combinations_float_r"),
            subtest(("combinations", (1, 1.5)), name="combinations_float_r_first"),
            subtest(("combinations", ([1, 2], -1)), name="combinations_negative_r"),
            subtest(("combinations", (1, -1)), name="combinations_iterable_first"),
            subtest(
                ("combinations_with_replacement", ([1, 2], 1.5)), name="cwr_float_r"
            ),
            subtest(
                ("combinations_with_replacement", (1, 1.5)), name="cwr_float_r_first"
            ),
            subtest(
                ("combinations_with_replacement", ([1, 2], -1)), name="cwr_negative_r"
            ),
            subtest(
                ("combinations_with_replacement", (1, -1)), name="cwr_iterable_first"
            ),
            subtest(("tee", ([1], -1)), name="tee_negative_n"),
            subtest(("tee", (1, -1)), name="tee_n_first"),
            subtest(("tee", ([1], 1.5)), name="tee_float_n"),
        ),
    )
    def test_itertools_invalid_args_raise_at_call(self, name, args):
        itertools_fn = getattr(itertools, name)

        def fn(x):
            try:
                itertools_fn(*args)
            except (TypeError, ValueError) as exc:
                return x + 1, type(exc), str(exc)
            return x, None, None

        expected = fn(torch.zeros(1))
        self.assertIsNotNone(expected[1])
        actual = torch.compile(fn, backend="eager", fullgraph=True)(torch.zeros(1))
        self.assertEqual(actual, expected)

    def test_itertools_tee_zero_does_not_iterate(self):
        def fn():
            return itertools.tee(1, 0)

        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(), fn())

    @make_test
    def test_itertools_combinations(a, b):
        combs = []
        for size in itertools.combinations((1, 2, 3, 4), 2):
            combs.append(torch.ones(size))
        return combs

    def test_itertools_combinations_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(*args, **kwargs):
            return list(itertools.combinations(*args, **kwargs))

        self.assertRaises(Unsupported, fn)
        self.assertRaises(Unsupported, fn, [1, 2, 3], 1, 2)
        self.assertRaises(Unsupported, fn, [1, 2, 3], fake_arg=1)
        self.assertRaises(Unsupported, fn, [1, 2, 3], -1)

    @make_test
    def test_itertools_combinations_with_replacement(a, b):
        combs = []
        for size in itertools.combinations_with_replacement((1, 2, 3, 4), 2):
            combs.append(torch.ones(size))
        return combs

    @make_test
    def test_itertools_pairwise(a):
        pairs = []
        for size in itertools.pairwise((1, 2, 3, 4)):
            pairs.append(torch.ones(size))
        return pairs

    def test_itertools_compress(self):
        def fn():
            return itertools.compress("ABCDEF", [1, 0, 1, 0, 1, 1])

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertListEqual(list(opt_fn()), list(fn()))

    def test_itertools_compress_tensors(self):
        def fn():
            return itertools.compress(
                [torch.tensor([0]), torch.tensor([1]), torch.tensor([2])], [1, 0, 1]
            )

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertListEqual(list(opt_fn()), list(fn()))

    @make_test
    def test_zip_longest(x):
        list1 = [1, 2, 3]
        list2 = ["a", "b"]
        list3 = [True, False, True, False]
        return torch.sin(x + 1), list(
            itertools.zip_longest(list1, list2, list3, fillvalue=None)
        )

    @make_test
    def test_islice_chain(a, b):
        tmp1 = [a + 1, a + 2]
        tmp2 = [a + 3, a + 4]
        a, b = list(itertools.islice(itertools.chain(tmp1, tmp2), 1, 3))
        c = next(itertools.islice(tmp1, 1, None))
        return a - b / c


instantiate_parametrized_tests(ItertoolsTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
