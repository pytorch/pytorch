# Owner(s): ["module: dynamo"]
import collections

import torch
import torch._dynamo.test_case
from torch import sub
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)


try:
    from .utils import make_test
except ImportError:
    from utils import make_test


class FunctionSequenceTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_str_split_returns_mutable_list(self):
        # str.split/rsplit/splitlines return a fresh caller-owned mutable list;
        # in-place mutations on the result must be tracked (no graph break).
        def fn(t, s):
            words = s.split()
            words.sort(key=str.lower)
            words.append("zzz")
            rparts = s.rsplit(" ")
            rparts.reverse()
            lines = s.splitlines()
            lines.pop()
            return t + 1, words, rparts, lines

        s = "the Quick brown Fox"
        opt = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(torch.ones(3), s)
        res = opt(torch.ones(3), s)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1:], res[1:])

    @parametrize(
        "bounds",
        (
            subtest((0, 2**64), name="huge_stop"),
            subtest((2**64,), name="huge_start"),
            subtest((-2,), name="negative_start"),
            subtest((0, -1), name="negative_stop"),
            subtest((-(2**64),), name="huge_negative_start"),
            subtest((-1,), name="negative_start_past_item"),
            subtest((0, -2), name="negative_stop_before_item"),
            subtest((0.0,), name="float_zero_start"),
            subtest((0, 1.5), name="float_stop"),
        ),
    )
    def test_list_index_bounds_like_cpython(self, bounds):
        a, b, c = object(), object(), object()

        def fn(x):
            try:
                return x + [a, b, c].index(b, *bounds), None
            except (TypeError, ValueError) as exc:
                return x - 1, str(exc)

        x = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("bounds", ((1,), (0, 10), (-1,)))
    def test_list_index_sees_items_appended_during_search(self, bounds):
        class AppendOnEq:
            def __init__(self, lst, item):
                self.lst = lst
                self.item = item

            def __eq__(self, other):
                self.lst.append(self.item)
                return False

        def fn(x):
            t = object()
            lst = []
            lst.append(AppendOnEq(lst, t))
            lst.append(AppendOnEq(lst, t))
            try:
                return x + lst.index(t, *bounds)
            except ValueError:
                return x - 1

        x = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @make_test
    def test_tuple1(a, b):
        args = (a, b)
        return sub(*args)

    @make_test
    def test_tuple2(a, b):
        args = [a, b]
        return sub(*args)

    @make_test
    def test_tuple_map(a, b):
        t = tuple(map(torch.sin, [a, b]))
        return t[0] + t[1]

    @make_test
    def test_listarg1(a, b):
        return torch.cat([a, b])

    @make_test
    def test_listarg2(a, b):
        return torch.cat((a, b), dim=0)

    @make_test
    def test_listarg3(a, b):
        kwargs = {"tensors": (a, b), "dim": 0}
        return torch.cat(**kwargs)

    @make_test
    def test_listarg4(a, b):
        return torch.cat(tensors=[a, b], dim=0)

    @make_test
    def test_listarg5(a, b):
        args = [(a, b)]
        kwargs = {"dim": 0}
        return torch.cat(*args, **kwargs)

    def test_list_extend_set_and_dict_iterables(self):
        def fn(x):
            out = [x]
            out.extend({1, 2, 3})

            mapping = {"a": x + 1, "b": x + 2}
            out.extend(mapping)
            out.extend(mapping.keys())
            out.extend(mapping.values())
            out.extend(mapping.items())
            return out

        x = torch.ones(2, 2)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)

        self.assertEqual(actual[0], expected[0])
        self.assertEqual(set(actual[1:4]), {1, 2, 3})
        self.assertEqual(actual[4:], expected[4:])

    def test_list_slice(self):
        class Mock:
            def __init__(self):
                self.ets = []
                self.counter = 0

            @torch.compile(backend="eager")
            def run(self, x):
                self.ets = self.ets[-3:]
                self.ets.append(x)
                return torch.sin(x)

        mock = Mock()
        mock.run(torch.randn(4))
        self.assertEqual(len(mock.ets), 1)

    @make_test
    def test_deque(a, b):
        d = collections.deque([a, b])
        d.append(a + 1)
        d.extend([a, b])
        d.insert(0, "foo")
        tmp = d.pop()

        another_deque = collections.deque([tmp])
        d.extendleft(another_deque)
        another_deque.clear()
        d.extend(another_deque)

        d[2] = "setitem"
        d = d.copy()
        d.append(d.popleft())

        empty = collections.deque()
        d.extend(empty)

        return d

    @make_test
    def test_deque_reinit_resets_maxlen(a, b):
        # deque.__init__ resets maxlen; re-init with more items than the old
        # maxlen must not be clamped to the old maxlen.
        d = collections.deque([a, b], maxlen=2)
        d.__init__([a, b, a + 1, b + 1])
        return d, d.maxlen

    @make_test
    def test_unpack1(a):
        a, b = a[:5], a[5:]
        return a - b

    @make_test
    def test_unpack2(a):
        packed = [a[:5], a[5:]]
        a, b = packed
        return a - b

    @make_test
    def test_unpack3(a):
        packed = (a[:5], a[5:])
        a, b = packed
        return a - b

    @make_test
    def test_return_tuple1(a, b):
        return (a - b, b - a, a, b)

    @make_test
    def test_return_tuple2(x):
        return (torch.add(x, x), x)

    @make_test
    def test_list_compare_polyfill(x):
        for a, b, c in [
            [(1, 2, 3), (1, 2, 3), 7.77],
            [(1, 4, 3), (1, 2, 3), 3.33],
            [(1, 2), (1, 2, 3), 5.55],
            [(1, 2, 3), (1, 2), 11.11],
            [(1, -1, 3), (1, 2, 3), 13.33],
        ]:
            if a != b:
                x = x + 1 * c
            if a == b:
                x = x + 2 * c
            if a < b:
                x = x + 4 * c
            if a > b:
                x = x + 8 * c
            if a <= b:
                x = x + 16 * c
            if a >= b:
                x = x + 32 * c
        return x

    @make_test
    def test_list_compare_polyfill_non_lists(x):
        conds = []

        # Non-list instances only work for eq and ne
        for a, b, c in [
            [(1, 2, 3), "(1, 2, 3)", 7.77],
            [143, (143,), 3.33],
        ]:
            conds.append(a != b)
            if conds[-1]:
                x = x + 1 * c

            conds.append(a == b)
            if conds[-1]:
                x = x + 2 * c

        return x, conds

    @make_test
    def test_build_list_unpack(a, b):
        it1 = (x + 1 for x in (a, b))
        it2 = (x - 1 for x in (a, b))
        return torch.cat([*it1, *it2], dim=-1)

    @make_test
    def test_pop(a, b):
        ll = [a, b]
        ll.append(a + 1)
        ll.extend(
            [
                b + 2,
                a + b,
            ]
        )
        ll.pop(-1)
        ll.pop(0)
        ll.pop()
        v1, v2 = ll
        return v1 - v2

    @make_test
    def test_list_convert(a, b):
        ll = [a + 2, b]
        ll = tuple(ll)
        tmp = b + 3
        ll = list(ll)
        v1, v2 = ll
        return v1 - v2 + tmp

    @make_test
    def test_list_add(a, b):
        l1 = (a, b)
        l2 = ()  # being a LOAD_CONST in the bytecode
        l3 = l1 + l2
        return l3[0] + l3[1]

    @make_test
    def test_list_index_with_constant_tensor(a, b):
        l1 = [a, b, a + 1, b + 1]
        return l1[torch.as_tensor(2)]

    @make_test
    def test_tuple_iadd(a, b):
        output = (a, b)
        output += (a + b, a - b)
        return output

    @make_test
    def test_unpack_ex1(x):
        output = (x, x + 1, x + 2, x + 3)
        a, b, *cd = output
        return a - b / cd[0]

    @make_test
    def test_unpack_ex2(x):
        output = (x, x + 1, x + 2, x + 3)
        *ab, c, d = output
        return c - d / ab[0]

    @make_test
    def test_unpack_ex3(x):
        output = (x, x + 1, x + 2, x + 3)
        a, *bc, d = output
        return a - d / bc[0]

    @make_test
    def test_const_tuple_add1(x):
        output = (x, x + 1, x + 2, x + 3)
        output = () + output + ()
        return output[2] + output[3]

    @make_test
    def test_const_tuple_add2(x):
        output = (x, x + 1, x + 2, x + 3)
        output = (None,) + output + (None,)
        return output[2] + output[3]

    @make_test
    def test_list_truth(a, b):
        tmp = [1, 2, 3]
        if tmp:
            return a + b
        else:
            return a - b

    @make_test
    def test_list_reversed(a, b):
        tmp = [a + 1, a + 2, a + 3]
        return a + b + next(iter(reversed(tmp)))

    @make_test
    def test_list_sorted1(x):
        tmp = [1, 10, 3, 0]
        return (
            x + 1,
            sorted(tmp),
            sorted(tmp, key=None),
            sorted(tmp, reverse=True),
            sorted(tmp, key=None, reverse=True),
        )

    @make_test
    def test_list_sorted2(x):
        y = [
            ("john", "A", 8),
            ("jane", "B", 5),
            ("dave", "B", 10),
        ]
        return (
            x + 1,
            sorted(y),
            sorted(y, key=None),
            sorted(y, reverse=True),
            sorted(y, key=None, reverse=True),
            sorted(y, key=lambda student: student[2]),
            sorted(y, key=lambda student: student[2], reverse=True),
        )

    @make_test
    def test_tuple_sorted(x):
        tmp = (1, 10, 3, 0)
        return (
            x + 1,
            sorted(tmp),
            sorted(tmp, key=None),
            sorted(tmp, reverse=True),
            sorted(tmp, key=None, reverse=True),
        )

    @make_test
    def test_list_clear(a, b):
        tmp = [a + 1, a + 2]
        tmp.clear()
        tmp.append(a + b)
        return tmp

    @make_test
    def test_not_list(a):
        return not [a + 1]

    @make_test
    def test_slice_eq(a, b):
        tmp1 = [a + 1, b + 2]
        s = slice(1, 2)
        if isinstance(s, slice) and s == slice(None):
            return tmp1[s] * 2
        return tmp1[s] * 3

    @make_test
    def test_list_slice_assignment(x):
        m = [1, 2, 3, 4]
        m[1:] = [6] * (len(m) - 1)
        return x + 1

    @make_test
    def test_list_add_then_mutate(x):
        my_list = [1, x]
        y = x / 4.0
        my_list = my_list + [x / 2.0, 4]
        my_list.append(y)
        return sum(my_list)

    @make_test
    def test_list_expand_lhs(x):
        return sum(4 * [x])

    @make_test
    def test_in_not_in(x):
        mylist = [1, 2, 3, 4, 5, x]
        myotherlist = [1, 2, 3, 4, 5]
        assert 3 in mylist  # noqa: S101
        assert 6 not in myotherlist  # noqa: S101
        return sum(mylist)

    def test_list_setitem(self):
        def fn(a: int):
            some_array = [1, 2, 3]
            some_array[a] = 5
            return torch.ones(some_array)

        opt_fn = torch.compile(fullgraph=True, backend="eager", dynamic=True)(fn)
        self.assertEqual(opt_fn(0), fn(0))
        self.assertEqual(opt_fn(1), fn(1))

    def test_list_setitem_slice(self):
        def fn(a: int):
            some_array = [1, 2, 3]
            some_array[a : a + 1] = [5]
            return torch.ones(some_array)

        opt_fn = torch.compile(fullgraph=True, backend="eager", dynamic=True)(fn)
        self.assertEqual(opt_fn(0), fn(0))
        self.assertEqual(opt_fn(1), fn(1))


instantiate_parametrized_tests(FunctionSequenceTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
