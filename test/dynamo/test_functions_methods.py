# Owner(s): ["module: dynamo"]
import collections
import datetime
import functools
import math
import multiprocessing.reduction
import types

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo import decorators, trace_rules
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import expectedFailureDynamic
from torch._dynamo.variables import ConstantVariable
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


try:
    from .utils import make_test
except ImportError:
    from utils import make_test


class FunctionMethodTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @make_test
    def test_sourceless_build_method_type(a, b):
        cls = collections.namedtuple("Foo", ["x", "y"])  # sourceless variable

        # The type of `cls._make` is method type
        if callable(getattr(cls, "_make", None)):
            return a + b
        else:
            return a - b

    def test_bind_nested_function(self):
        class A:
            pass

        obj = A()

        def fn(t):
            p = functools.partial(torch.add, other=1)

            def method(self, x):
                return p(x)

            bound = method.__get__(obj, A)
            return bound(t), bound.__self__ is obj

        t = torch.randn(3)
        self.assertEqual(torch.compile(fn, fullgraph=True, backend="eager")(t), fn(t))

    def test_method_vt_not_a_function_vt(self):
        """Methods must not subclass UserFunctionVariable (CPython parity).

        In CPython, MethodType is not a subclass of FunctionType, and
        PyMethodObject composes im_func/im_self rather than extending the
        function type. The VTs mirror that.
        """
        from torch._dynamo.variables.functions import (
            BaseUserFunctionVariable,
            UserFunctionVariable,
            UserMethodVariable,
        )

        self.assertFalse(issubclass(types.MethodType, types.FunctionType))
        self.assertFalse(issubclass(UserMethodVariable, UserFunctionVariable))
        self.assertTrue(issubclass(UserMethodVariable, BaseUserFunctionVariable))
        self.assertTrue(issubclass(UserFunctionVariable, BaseUserFunctionVariable))

    def test_method_vt_composes_im_func_im_self(self):
        """UserMethodVariable holds im_func/im_self, mirroring PyMethodObject."""
        from torch._dynamo.variables.functions import (
            UserFunctionVariable,
            UserMethodVariable,
        )

        def f(self, x):
            return x

        im_self = ConstantVariable.create(1)
        im_func = UserFunctionVariable(f)
        method = UserMethodVariable(im_func, im_self)

        self.assertIs(method.im_func, im_func)
        self.assertIs(method.im_self, im_self)
        self.assertIs(method.get_function(), f)
        self.assertIs(method.get_code(), f.__code__)
        self.assertEqual(method.self_args(), [im_self])
        # the function VT carries the source, so the method needs no source_fn
        self.assertFalse(hasattr(method, "source_fn"))
        self.assertIs(method.get_source(), im_func.get_source())

    def test_bound_builtin_method_qualname_renamed_in_frame(self):
        class D(dict):
            pass

        inst_bound = D(t=torch.ones(1)).get
        cls_bound = D.fromkeys

        def fn(x):
            D.__qualname__ = "Renamed"
            return x + 1, inst_bound.__qualname__, cls_bound.__qualname__

        x = torch.ones(1)
        expected = fn(x)
        self.assertEqual(expected[1:], ("Renamed.get", "Renamed.fromkeys"))
        D.__qualname__ = "D"
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), expected)

    # generate_pycode cannot reconstruct a TensorPropertySource, which is what
    # a symbolic size input is sourced by; the dynamic_shapes variant therefore
    # cannot run this, with or without a method involved.
    @expectedFailureDynamic
    def test_method_vt_reconstruct_pycode(self):
        """A bound method live across a graph break must be codegen-able."""

        class Counter:
            def __init__(self, bias):
                self.bias = bias

            def m(self, x):
                return x + self.bias

        obj = Counter(10)

        def fn(x):
            bound = obj.m
            torch._dynamo.graph_break()
            return bound(x)

        x = torch.randn(3)
        with torch._dynamo.config.patch(generate_pycode=True):
            res = torch.compile(fn, backend="eager")(x)
        self.assertEqual(res, fn(x))

    def test_method_vt_identity_and_dunder_dict(self):
        """A bound method is not its function, but proxies __dict__ to it."""

        class Counter:
            def m(self, x):
                return x + 1

        obj = Counter()

        def fn(x):
            return (obj.m is Counter.m), (obj.m.__dict__ == Counter.m.__dict__), x + 1

        x = torch.randn(3)
        is_same, dict_eq, _ = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertFalse(is_same)
        self.assertTrue(dict_eq)

    def test_method_vt_richcompare(self):
        """method_richcompare: == on func+receiver, ordering is a TypeError."""

        class Counter:
            def m(self, x):
                return x + 1

            def n(self, x):
                return x + 2

        a, b = Counter(), Counter()

        def fn(x):
            return (
                a.m == a.m,  # same func, same receiver
                a.m is a.m,  # distinct objects every access
                a.m == b.m,  # same func, different receiver
                a.m == a.n,  # different func, same receiver
                a.m != a.m,
                x + 1,
            )

        x = torch.randn(3)
        got = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(got[:5], fn(x)[:5])
        self.assertEqual(got[:5], (True, False, False, False, False))

    def test_method_type_richcompare(self):
        # A types.MethodType(fn, obj) method compares like an attribute-bound one.
        class Counter:
            def m(self, x):
                return x + 1

            def n(self, x):
                return x + 2

        a, b = Counter(), Counter()

        def fn(x):
            made = types.MethodType(Counter.m, a)
            c1, c2 = Counter(), Counter()
            return (
                x + 1,
                made == a.m,
                a.m == made,
                made != a.m,
                made == types.MethodType(Counter.m, a),
                made == a.n,
                made == types.MethodType(Counter.m, b),
                made == 1,
                # Decided by the functions; c1 and c2 have no known identity.
                types.MethodType(Counter.m, c1) == types.MethodType(Counter.n, c2),
            )

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_method_vt_richcompare_ordering_is_type_error(self):
        class Counter:
            def m(self, x):
                return x + 1

        c = Counter()

        def fn(x):
            return c.m < c.m

        with self.assertRaises(TypeError):
            fn(torch.randn(3))
        # Ordering is NotImplemented on both operands, so Python raises. Dynamo
        # surfaces it as an observed exception, which becomes a TypeError again
        # once the graph break lets the comparison run in eager.
        opt_fn = torch.compile(fn, backend="eager")
        with self.assertRaises(TypeError):
            opt_fn(torch.randn(3))

    def test_method_vt_dunder_get_matches_eager(self):
        """method.__get__ follows the running interpreter and wrap_descr_get.

        3.10 and 3.13+ have method.__get__, which returns the method unchanged;
        3.11 and 3.12 do not, so the attribute forwards to __func__ and re-binds.
        Either way the arguments are checked as wrap_descr_get checks them.
        """

        class A:
            def m(self):
                return type(self).__name__

        class B:
            pass

        a, b = A(), B()

        def outcome(thunk):
            try:
                return thunk()
            except TypeError:
                return "TypeError"

        def fn(x):
            return (
                outcome(lambda: a.m.__get__(b)()),
                outcome(lambda: a.m.__get__(b, B)()),
                outcome(lambda: a.m.__get__(b).__self__ is a),
                outcome(lambda: a.m.__get__(None, B) is A.m),
                outcome(lambda: A.m.__get__(None, B) is A.m),
                outcome(lambda: a.m.__get__()),
                outcome(lambda: a.m.__get__(None)),
                outcome(lambda: a.m.__get__(None, None)),
                outcome(lambda: a.m.__get__(b, B, 3)),
                outcome(lambda: a.m.__get__(obj=b)),
                x + 1,
            )

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_method_still_inlines_after_vt_split(self):
        """Method calls, attribute access and reconstruction survive the split."""

        class Counter:
            def __init__(self, bias):
                self.bias = bias

            def add(self, x):
                return x + self.bias

        obj = Counter(3)

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            m = obj.add
            return m(x), m.__name__, isinstance(m, types.MethodType)

        x = torch.ones(3)
        out, name, is_method = fn(x)
        self.assertEqual(out, x + 3)
        self.assertEqual(name, "add")
        self.assertTrue(is_method)

    def test_types_method_type(self):
        class Foo:
            pass

        def add(self, x):
            return x + 1

        obj = Foo()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            m_user = types.MethodType(add, obj)
            m_lambda = types.MethodType(lambda s, y: y * 2, obj)
            m_builtin = types.MethodType(id, obj)
            obj.m = m_builtin
            out = (m_user(x), m_lambda(x), m_builtin() == id(obj))
            return out, m_user.__self__ is obj, m_builtin.__func__ is id, m_lambda

        x = torch.ones(3)
        (out_user, out_lambda, same_id), self_ok, func_ok, m_lambda = fn(x)
        self.assertEqual(out_user, x + 1)
        self.assertEqual(out_lambda, x * 2)
        self.assertTrue(same_id and self_ok and func_ok)
        self.assertIsInstance(obj.m, types.MethodType)
        self.assertEqual(obj.m(), id(obj))
        self.assertIsInstance(m_lambda, types.MethodType)
        self.assertIs(m_lambda.__self__, obj)
        self.assertEqual(m_lambda(x), x * 2)

    def test_types_method_type_none_instance(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            try:
                types.MethodType(id, None)
            except TypeError:
                return x + 1
            return x

        x = torch.ones(3)
        self.assertEqual(fn(x), x + 1)

    def test_disable_on_method_still_graph_breaks(self):
        """`torch.compiler.disable` on a method must keep skipping inlining.

        This reached its gate in symbolic_convert only because UserMethodVariable
        used to be a UserFunctionVariable subclass.
        """
        cnt = torch._dynamo.testing.CompileCounter()

        class M(torch.nn.Module):
            @torch.compiler.disable
            def helper(self, x):
                return x * 2

            def forward(self, x):
                return self.helper(x) + 1

        m = M()
        x = torch.ones(3)
        self.assertEqual(torch.compile(m, backend=cnt)(x), m(x))
        with self.assertRaises(Unsupported):
            torch.compile(m, backend="eager", fullgraph=True)(x)

    def test_bound_builtin_method_guard_distinguishes_equal_aliases(self):
        class Holder:
            target = (1).conjugate

        holder = Holder()

        def fn(x):
            return x + 1, holder.target.__name__, holder.target.__qualname__

        self.assertEqual(holder.target, (1).__trunc__)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.ones(1)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 1)

        holder.target = (1).__trunc__
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 2)

    def test_bound_builtin_method_qualname(self):
        class D(dict):
            pass

        d = D(t=torch.ones(1))
        inst_bound = d.get
        cls_bound = D.fromkeys
        exact_bound = [].append
        module_bound = types.ModuleType.__dir__.__get__(math)
        new_bound = tuple.__new__

        def fn(x):
            return (
                x + 1,
                inst_bound.__qualname__,
                cls_bound.__qualname__,
                exact_bound.__qualname__,
                module_bound.__qualname__,
                new_bound.__qualname__,
            )

        x = torch.ones(1)
        expected = fn(x)
        dq = D.__qualname__
        want = (
            f"{dq}.get",
            f"{dq}.fromkeys",
            "list.append",
            "__dir__",
            "tuple.__new__",
        )
        self.assertEqual(expected[1:], want)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), expected)

        # The owner qualname is read through a source and guarded, so a rename
        # is picked up.
        D.__qualname__ = "Renamed"
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x)[1:3], ("Renamed.get", "Renamed.fromkeys"))

    def test_bound_builtin_method_comparison(self):
        receiver = [1, 1]
        other_receiver = [1, 1]
        alias_left = (1).conjugate
        alias_right = (1).__trunc__

        def fn(x):
            left = list.count.__get__(receiver, list)
            same = list.count.__get__(receiver, list)
            other_self = list.count.__get__(other_receiver, list)
            other_method = list.index.__get__(receiver, list)
            fresh_receiver = [1, 1]
            fresh = list.count.__get__(fresh_receiver, list)
            fresh_same = list.count.__get__(fresh_receiver, list)
            fresh_other = list.count.__get__([1, 1], list)
            return (
                left == fresh,
                left == same,
                left != same,
                left == other_self,
                left != other_self,
                left == other_method,
                left != other_method,
                alias_left == alias_right,
                alias_left != alias_right,
                fresh == fresh_same,
                fresh != fresh_other,
                x + 1,
            )

        x = torch.tensor(1)
        expected = (
            False,
            True,
            False,
            False,
            True,
            False,
            True,
            True,
            False,
            True,
            True,
            x + 1,
        )
        self.assertEqual(fn(x), expected)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    def test_attribute_bound_container_method_comparison(self):
        # l.append on a list or dict VT is read through the VT's own methods.
        def fn(x, d):
            l, m = [], []
            return (
                x + 1,
                l.append == l.append,
                l.append != l.append,
                l.append == [].append,
                l.append == m.append,
                l.append == l.pop,
                d.get == d.get,
                d.get == d.pop,
                d.get == {}.get,
                l.append.__self__ is l,
                d.get.__self__ is d,
            )

        args = (torch.ones(1), {"a": 1})
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(*args), fn(*args))

    def test_bound_builtin_method_comparison_literal_receivers(self):
        def fn(x):
            int_descriptor = int.__dict__["conjugate"]
            str_descriptor = str.__dict__["upper"]
            int_left = int_descriptor.__get__(1, int)
            int_right = int_descriptor.__get__(1, int)
            str_left = str_descriptor.__get__("identical literal", str)
            str_right = str_descriptor.__get__("identical literal", str)
            return (
                int_left == int_right,
                int_left != int_right,
                int_left.__self__ is int_right.__self__,
                str_left == str_right,
                str_left != str_right,
                str_left.__self__ is str_right.__self__,
                x + 1,
            )

        x = torch.tensor(1)
        expected = (True, False, True, True, False, True, x + 1)
        self.assertEqual(fn(x), expected)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    def test_bound_builtin_method_comparison_aliased_receiver(self):
        def fn(x, a, b):
            equal = list.count.__get__(a, list) == list.count.__get__(b, list)
            return equal, x + 1

        x = torch.tensor(1)
        a = [1]
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, a, a), (True, x + 1))

    def test_bound_builtin_method_hash(self):
        receiver = [1, 1]
        source_backed = receiver.count

        def sourced(x):
            return x + hash(source_backed)

        x = torch.tensor(1)
        self.assertEqual(
            torch.compile(sourced, backend="eager", fullgraph=True)(x), sourced(x)
        )

        def newly_bound(x):
            return x + hash(list.count.__get__(receiver, list))

        with self.assertRaises(Unsupported):
            torch.compile(newly_bound, backend="eager", fullgraph=True)(x)
        torch._dynamo.reset()
        self.assertEqual(torch.compile(newly_bound, backend="eager")(x), newly_bound(x))

        def as_key(x):
            return x + len({list.count.__get__(receiver, list): 1})

        self.assertEqual(
            torch.compile(as_key, backend="eager", fullgraph=True)(x), as_key(x)
        )

    def test_prebound_method_descriptor_bypasses_subclass_override(self):
        class L(list):
            def count(self, value):
                return 99

        class D(dict):
            def get(self, key, default=None):
                return "override"

        obj = L([1, 1])
        bound = list.count.__get__(obj, L)
        dict_get = dict.get.__get__(D(a=1))

        def fn(x):
            return (
                x + bound(1),
                dict_get("a"),
                bound.__name__,
                bound.__qualname__,
                bound.__self__ is obj,
            )

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

        def across_graph_break(x):
            local = bound
            x = x + 1
            torch._dynamo.graph_break()
            return x + local(1)

        self.assertEqual(
            torch.compile(across_graph_break, backend="eager")(x),
            across_graph_break(x),
        )

        def call_raw(x):
            raw = list.__dict__["count"]
            unbound = raw.__get__(None, list)
            try:
                raw()
            except TypeError as exc:
                error = str(exc)
            return x + raw(obj, 1), unbound is raw, unbound.__name__, error

        self.assertEqual(
            torch.compile(call_raw, backend="eager", fullgraph=True)(x), call_raw(x)
        )

        class Direct(list):
            count = list.count

        direct_obj = Direct([1, 1])

        def direct(x):
            return x + direct_obj.count(1)

        self.assertEqual(
            torch.compile(direct, backend="eager", fullgraph=True)(x), direct(x)
        )

    def test_bound_builtin_method_reconstructed_after_graph_break(self):
        class L(list):
            def count(self, value):
                return 99

        class D(dict):
            @classmethod
            def fromkeys(cls, *args, **kwargs):
                return "override"

        obj = L([1, 1])
        raw_fromkeys = dict.__dict__["fromkeys"]

        def fn(x):
            count = list.count.__get__(obj)
            fromkeys = raw_fromkeys.__get__(None, D)
            x = x + 1
            torch._dynamo.graph_break()
            return x + count(1), count.__self__ is obj, type(fromkeys(("a",)))

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_forking_pickler_bound_method_reconstruction(self):
        def fn(x):
            return multiprocessing.reduction.ForkingPickler.dumps(x * 2)

        x = torch.ones(1, requires_grad=True)
        msg = "Cowardly refusing to serialize non-leaf tensor which requires_grad"
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.compile(fn, backend="eager")(x)

    @parametrize("disallowed", [False, True])
    def test_polyfilled_user_method_respects_disallow_in_graph(self, disallowed):
        def isoformat(self, /):
            return f"{self.year:0>4}-{self.month:0>2}-{self.day:0>2}"

        original = datetime.date.isoformat
        torch.compiler.substitute_in_graph(original)(isoformat)
        self.addCleanup(decorators._unregister_substitute_in_graph, original)
        if disallowed:
            self.addCleanup(
                lambda: trace_rules._allowed_callable_ids.remove(id(isoformat))
            )
            self.addCleanup(
                lambda: trace_rules._disallowed_callable_ids.remove(id(isoformat))
            )
            torch.compiler.allow_in_graph(isoformat)
            torch._dynamo.disallow_in_graph(isoformat)

        def fn(x, day):
            y = x.sin()
            return y + len(day.isoformat())

        args = (torch.ones(2), datetime.date(2026, 10, 26))
        strict_counter = torch._dynamo.testing.CompileCounter()
        strict_fn = torch.compile(fn, backend=strict_counter, fullgraph=True)
        if disallowed:
            with self.assertRaisesRegex(Unsupported, "marked as skipped"):
                strict_fn(*args)
            self.assertEqual(strict_counter.frame_count, 0)
        else:
            self.assertEqual(strict_fn(*args), fn(*args))
            self.assertEqual(strict_counter.frame_count, 1)

        counter = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=counter)(*args), fn(*args))
        self.assertEqual(counter.frame_count, 2 if disallowed else 1)

    @parametrize("use_subclass", (False, True))
    def test_bound_fromkeys_ordered_dict_input(self, use_subclass):
        class OD(collections.OrderedDict):
            pass

        dict_type = OD if use_subclass else collections.OrderedDict
        source = dict_type.fromkeys((1, 2))
        bound = dict.fromkeys

        def fn(x):
            return x + len(bound(source))

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))


instantiate_parametrized_tests(FunctionMethodTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
