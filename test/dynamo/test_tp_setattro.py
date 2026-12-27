# Owner(s): ["module: dynamo"]
"""Tests for tp_setattro: setattr()/delattr(), STORE_ATTR/DELETE_ATTR and the
__setattr__/__delattr__ slots."""

import collections
import ctypes
import enum
import functools
import sys
import unittest

import torch
from torch._dynamo.exc import Unsupported
from torch._dynamo.test_case import run_tests, TestCase
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    xfailIf,
)


class _Plain:
    def __init__(self, x):
        self.x = x


class _CustomSetattr:
    def __init__(self):
        object.__setattr__(self, "log", [])

    def __setattr__(self, name, value):
        self.log.append(f"set {name}")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        self.log.append(f"del {name}")
        object.__delattr__(self, name)


class _WithProperty:
    def __init__(self):
        self._v = 0

    @property
    def v(self):
        return self._v

    @v.setter
    def v(self, value):
        self._v = value + 1

    @v.deleter
    def v(self):
        self._v = -1


class _ReadOnlyProperty:
    @property
    def v(self):
        return 1


class _Cached:
    def __init__(self, x):
        self.x = x

    @functools.cached_property
    def y(self):
        return self.x + 1


class _Descriptor:
    def __set__(self, obj, value):
        obj.__dict__["k"] = value * 3

    def __delete__(self, obj):
        obj.__dict__["k"] = -1


class _WithDescriptor:
    f = _Descriptor()

    def __init__(self):
        self.__dict__["k"] = 0


class _SetOnly:
    def __set__(self, obj, value):
        obj.__dict__["k"] = value


class _WithSetOnly:
    f = _SetOnly()


class _SlottedUnset:
    __slots__ = ("a",)


class _WithMethodDefaults:
    def m(self, a=1, *, b=2):
        return "old"


class _Meta(type):
    def __setattr__(cls, name, value):
        type.__setattr__(cls, name, ("meta", value))


class _WithMeta(metaclass=_Meta):
    pass


_Point = collections.namedtuple("_Point", ["a", "b"])


class _Color(enum.Enum):
    RED = 1


class _StrSubclass(str):
    __slots__ = ()


class _Bag:
    pass


def _slot_target(a, b=1, *, c=2):
    return a + b + c


class TpSetattroTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        self.old = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True
        super().setUp()

    def tearDown(self):
        torch._dynamo.config.enable_trace_unittest = self.old
        return super().tearDown()

    def _check(self, fn, *args):
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(*args), compiled(*args))

    @parametrize("dunder", (False, True))
    def test_setattr_and_delattr(self, dunder):
        def fn(x):
            obj = _Plain(x)
            if dunder:
                obj.__setattr__("y", x + 1)
            else:
                setattr(obj, "y", x + 1)  # noqa: B010
            got = obj.y
            if dunder:
                obj.__delattr__("y")
            else:
                delattr(obj, "y")
            return got, hasattr(obj, "y")

        self._check(fn, torch.ones(3))

    def test_custom_setattr_is_traced(self):
        # A type that overrides tp_setattro traces its own __setattr__ rather
        # than the generic one.
        def fn(x):
            obj = _CustomSetattr()
            obj.a = x
            obj.b = 2
            del obj.b
            return obj.log, obj.a

        self._check(fn, torch.ones(3))

    def test_property_setter_and_deleter(self):
        def fn(x):
            obj = _WithProperty()
            obj.v = 41
            first = obj.v
            del obj.v
            return first, obj.v

        self._check(fn, torch.ones(3))

    def test_property_without_setter_or_deleter(self):
        def fn(x):
            obj = _ReadOnlyProperty()
            out = []
            try:
                obj.v = 3
            except AttributeError as e:
                out.append(type(e).__name__)
            try:
                del obj.v
            except AttributeError as e:
                out.append(type(e).__name__)
            return out

        self._check(fn, torch.ones(3))

    def test_property_setter_swap_recompiles(self):
        # The setter is reached through the descriptor's source, so it carries a
        # guard: swapping the property after tracing must recompile rather than
        # silently reuse the old fset.
        class Box:
            def __init__(self):
                self._v = 0

            @property
            def v(self):
                return self._v

            @v.setter
            def v(self, value):
                self._v = value + 1

        cnt = CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(box, x):
            box.v = 10
            return box._v + x

        x = torch.zeros(1)
        self.assertEqual(fn(Box(), x), torch.full((1,), 11.0))

        def new_setter(self, value):
            self._v = value + 100

        Box.v = property(Box.v.fget, new_setter)
        self.assertEqual(fn(Box(), x), torch.full((1,), 110.0))
        self.assertEqual(cnt.frame_count, 2)

    # 3.11's cached_property.__get__ enters an RLock, which Dynamo cannot trace.
    @xfailIf(sys.version_info < (3, 12))
    def test_cached_property_write(self):
        # functools.cached_property has no __set__, so the write must fall
        # through to the instance dict and shadow the cached value.
        def fn(x):
            obj = _Cached(2)
            first = obj.y
            obj.y = 100
            return first, obj.y

        self._check(fn, torch.ones(3))

    def test_readonly_descriptor(self):
        # namedtuple fields are _tuplegetter, a data descriptor that refuses
        # writes.  Dynamo's message for it does not match CPython's, so only the
        # exception type is compared.
        def fn(x):
            p = _Point(x, 2)
            try:
                p.a = 3
            except AttributeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    def test_python_descriptor(self):
        # A descriptor class written in Python: tp_descr_set is
        # slot_tp_descr_set, which dispatches back to __set__/__delete__.
        def fn(x):
            obj = _WithDescriptor()
            obj.f = 5
            first = obj.__dict__["k"]
            del obj.f
            return first, obj.__dict__["k"]

        self._check(fn, torch.ones(3))

    def test_python_descriptor_input(self):
        # Same, but the object comes in as an input so the descriptor is sourced
        # by walking the MRO rather than wrapped sourcelessly.
        def fn(x, obj):
            obj.f = 5
            return obj.__dict__["k"]

        self._check(fn, torch.ones(3), _WithDescriptor())

    def test_python_descriptor_without_delete(self):
        # Both halves share tp_descr_set, so a delete reaches slot_tp_descr_set
        # and fails looking up __delete__: a bare AttributeError('__delete__').
        def fn(x):
            obj = _WithSetOnly()
            try:
                del obj.f
            except AttributeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    def test_python_descriptor_dunder_set(self):
        def fn(x):
            obj = _WithDescriptor()
            _WithDescriptor.__dict__["f"].__set__(obj, 7)
            return obj.__dict__["k"]

        self._check(fn, torch.ones(3))

    def test_readonly_member(self):
        # slice.start is a READONLY PyMemberDef, so PyMember_SetOne raises
        # "readonly attribute".  MemberDescriptorVariable.tp_descr_set_impl
        # ignores the readonly flag and reports the getset message instead.
        def fn(x):
            s = slice(1, 2)
            try:
                s.start = 5
            except AttributeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    @unittest.expectedFailure
    def test_readonly_member_untracked_object(self):
        # Same readonly member write, but on a VT that does not support
        # attribute mutation: the unconditional store_attr trips an internal
        # assertion instead of raising AttributeError.
        def fn(x):
            def g(a, b=1):
                return a

            try:
                g.__code__.co_argcount = 7
            except AttributeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    def test_non_str_name(self):
        def fn(x):
            obj = _Plain(x)
            try:
                setattr(obj, 1, 2)
            except TypeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    def test_exception_attributes(self):
        def fn(x):
            e = ValueError("boom")
            e.args = ("bang",)
            e.attr = x + 1
            cause = KeyError("k")
            e.__cause__ = cause
            return e.args, e.attr, e.__cause__ is cause, e.__suppress_context__

        self._check(fn, torch.ones(3))

    # Blocked on the getattr side, not on setattr: `type(e)` wraps as
    # BuiltinVariable (is_builtin_callable wins over the exception-class branch
    # in trace_rules.lookup_callable), and BuiltinVariable.tp_getattro_impl
    # returns a blanket GetAttrVariable, so `type(e).args` never resolves to a
    # GetSetDescriptorVariable and tp_descr_set_impl is never reached.
    def test_getset_descriptor_dunder_set(self):
        # BaseException.args is a getset with a real C setter, reached here
        # through the descriptor rather than STORE_ATTR.
        def fn(x):
            e = ValueError("boom")
            type(e).args.__set__(e, ("bang",))
            return e.args

        self._check(fn, torch.ones(3))

    def test_class_assignment_is_unsupported(self):
        # object.__class__ has a C setter Dynamo does not model: the write must
        # graph break rather than raise AttributeError.
        class A:
            pass

        class B:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            o = A()
            o.__class__ = B
            return type(o) is B

        with self.assertRaises(Unsupported):
            fn(torch.ones(3))

    def test_tensor_requires_grad(self):
        # requires_grad is a getset with a real C setter that TensorVariable
        # does not model.  Whatever Dynamo does with the write, it must not
        # report it as a write to a read-only attribute.
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            x.requires_grad = True
            return x.sin()

        try:
            fn(torch.zeros(3))
        except Unsupported as e:
            self.assertNotIn("is not writable", str(e))

    def test_function_attributes(self):
        def fn(x):
            def g():
                pass

            g.attr = x + 1
            g.__annotations__ = {"a": int}
            got = (g.attr, g.__annotations__)
            del g.attr
            return got, hasattr(g, "attr")

        self._check(fn, torch.ones(3))

    def test_defaultdict_default_factory(self):
        def fn(x):
            d = collections.defaultdict(list)
            d.default_factory = set
            return d.default_factory, d["a"]

        self._check(fn, torch.ones(3))

    def test_tensor_grad(self):
        def fn(x):
            y = x + 1
            y.grad = x
            return y.grad, y._grad

        self._check(fn, torch.ones(3))

    def test_tensor_attribute(self):
        def fn(x):
            y = x + 1
            y.attr = 3
            return y.attr

        self._check(fn, torch.ones(3))

    @unittest.expectedFailure
    def test_tensor_unsupported_getset(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            y = x + 1
            y.real = x
            return y

        with self.assertRaisesRegex(Unsupported, "Failed to set tensor attribute"):
            fn(torch.ones(3))

    def test_nested_function_defaults_write(self):
        # gb_type "Write to unmodeled getset/member attribute".
        def fn(x):
            def g(a, b=1):
                return a + b

            g.__defaults__ = (5,)
            return g(1)

        self._check(fn, torch.ones(3))

    def test_nested_function_kwdefaults_write(self):
        def fn(x):
            def g(a, *, b=1):
                return a + b

            g.__kwdefaults__ = {"b": 5}
            return g(1), g.__kwdefaults__

        self._check(fn, torch.ones(3))

    @parametrize("slot", ("__defaults__", "__kwdefaults__", "__annotations__"))
    def test_sourced_function_slot_write_replays(self, slot):
        # The write must reach the real function after the graph, not just the
        # in-graph read.
        value = {"__defaults__": (10,), "__kwdefaults__": {"c": 20}}.get(
            slot, {"a": str}
        )

        def fn(x):
            setattr(_slot_target, slot, value)
            return x + 1, getattr(_slot_target, slot)

        def reset():
            _slot_target.__defaults__ = (1,)
            _slot_target.__kwdefaults__ = {"c": 2}
            _slot_target.__annotations__ = {"a": int}

        reset()
        expected = fn(torch.ones(3))
        expected_real = getattr(_slot_target, slot)

        reset()
        got = torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(3))
        self.assertEqual(expected, got)
        self.assertEqual(expected_real, getattr(_slot_target, slot))

    def test_sourced_function_defaults_write_affects_call(self):
        # Binding must use the pending write, not the stale slot.
        def fn(x):
            _slot_target.__defaults__ = (10,)
            _slot_target.__kwdefaults__ = {"c": 20}
            return x + 1, _slot_target(0)

        _slot_target.__defaults__, _slot_target.__kwdefaults__ = (1,), {"c": 2}
        expected = fn(torch.ones(3))

        _slot_target.__defaults__, _slot_target.__kwdefaults__ = (1,), {"c": 2}
        self.assertEqual(
            expected, torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(3))
        )

    def test_sourced_function_slot_write_bad_type(self):
        def fn(x):
            out = []
            try:
                _slot_target.__defaults__ = 1
            except TypeError as e:
                out.append(type(e).__name__)
            try:
                _slot_target.__kwdefaults__ = 1
            except TypeError as e:
                out.append(type(e).__name__)
            return out

        self._check(fn, torch.ones(3))

    # Failures found by adversarial probing of the tp_setattro protocol.  Each
    # is a compiled-vs-eager divergence; the comment names the responsible path.

    @unittest.expectedFailure
    def test_partial_input_attribute_write_replays(self):
        # object_generic_setattr_str registers a sourced non-UDO object with
        # track_attribute_mutation_new, so the write is never replayed.
        def fn(x, p):
            p.attr = 5
            return x + 1, dict(p.__dict__)

        p1, p2 = functools.partial(pow, 2), functools.partial(pow, 2)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(torch.ones(3), p1), compiled(torch.ones(3), p2))
        self.assertEqual(p1.__dict__, p2.__dict__)

    def test_sourced_function_defaults_delete(self):
        # `del f.__defaults__` stores a DeletedVariable that is never replayed;
        # CPython sets the slot to None.
        def fn(x):
            del _slot_target.__defaults__
            return x + 1

        _slot_target.__defaults__ = (1,)
        torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(3))
        try:
            self.assertIsNone(_slot_target.__defaults__)
        finally:
            _slot_target.__defaults__ = (1,)

    def test_sourced_function_defaults_set_none(self):
        # _set_defaults rejects ConstantVariable(None) with the tuple TypeError.
        def fn(x):
            _slot_target.__defaults__ = None
            return x + 1, _slot_target.__defaults__

        _slot_target.__defaults__ = (1,)
        try:
            self._check(fn, torch.ones(3))
        finally:
            _slot_target.__defaults__ = (1,)

    def test_object_setattr_unbound_on_input(self):
        # BuiltinVariable.call_method hands object_generic_setattr an unrealized
        # LazyVariableTracker, which reports "sourced but untracked".
        def fn(x, obj):
            object.__setattr__(obj, "y", 2)
            return obj.y + x

        self._check(fn, torch.ones(3), _Plain(1))

    @parametrize(
        "case, error",
        (
            ("setattr", r"setattr\(\) takes no keyword arguments"),
            ("object_setattr", r"wrapper __setattr__\(\) takes no keyword arguments"),
            ("object_delattr", r"wrapper __delattr__\(\) takes no keyword arguments"),
        ),
    )
    def test_setattr_rejects_keywords(self, case, error):
        def invalid(obj):
            if case == "setattr":
                setattr(obj, "x", 2, extra=1)  # noqa: B010
            elif case == "object_setattr":
                object.__setattr__(obj, "x", 2, extra=1)
            else:
                object.__delattr__(obj, "x", extra=1)

        with self.assertRaisesRegex(TypeError, error):
            invalid(_Plain(1))

        def fn(x):
            obj = _Plain(1)
            try:
                invalid(obj)
            except TypeError:
                return obj.x + x
            return x - 1

        self._check(fn, torch.ones(3))

    def test_dict_property_overrides_getset(self):
        # The class body's __dict__ property wins over the per-type __dict__
        # getset (type_ready adds the getset with SetDefault).
        class DictProperty:
            __slots__ = ("encoded",)

            @property
            def __dict__(self):
                return {"encoded": self.encoded}

            @__dict__.setter
            def __dict__(self, value):
                self.encoded = value["v"] * 2

        def fn(x):
            obj = DictProperty()
            obj.__dict__ = {"v": x + 1}
            return obj.encoded + x, obj.__dict__["encoded"]

        self._check(fn, torch.ones(1))

    def test_dict_property_getter_only(self):
        class DictGetter:
            @property
            def __dict__(self):
                return {"prop": 1}

        def fn(x):
            obj = DictGetter()
            obj.y = 2
            try:
                obj.__dict__ = {}
            except AttributeError as e:
                msg = str(e)
            else:
                msg = "no error"
            return x + obj.y, obj.__dict__["prop"], msg

        self._check(fn, torch.ones(1))
        self.assertIn("has no setter", fn(torch.ones(1))[2])

    @unittest.expectedFailure
    def test_object_delattr_unbound_on_input(self):
        def fn(x, obj):
            object.__delattr__(obj, "x")
            return hasattr(obj, "x"), x + 1

        self._check(fn, torch.ones(3), _Plain(1))

    def test_class_name_write(self):
        # type.__name__ lives on the metaclass; get_source_by_walking_mro walks
        # the class MRO and raises "not found in MRO".
        class K:
            pass

        def fn(x):
            K.__name__ = "KK"
            K.__module__ = "m"
            K.__doc__ = "d"
            return K.__name__, K.__module__, K.__doc__, x + 1

        self._check(fn, torch.ones(3))

    @unittest.expectedFailure
    def test_class_assignment_compatible_layout(self):
        # __class__ assignment is not modeled, so fullgraph graph-breaks.
        class A:
            pass

        class B(A):
            pass

        def fn(x, obj):
            try:
                obj.__class__ = B
                return type(obj).__name__
            except AttributeError as e:
                return type(e).__name__

        self._check(fn, torch.ones(3), A())

    def test_bound_method_write(self):
        # method.__doc__ is a readonly getset and method has no __dict__, so
        # neither write can succeed.
        def fn(x):
            obj = _WithMethodDefaults()
            out = []
            for name in ("__doc__", "__name__"):
                try:
                    setattr(obj.m, name, "x")
                except AttributeError as e:
                    out.append(type(e).__name__)
            return out

        self._check(fn, torch.ones(3))

    def test_readonly_member_raises_inside_region(self):
        def fn(x, f):
            try:
                f.__globals__ = {}
            except AttributeError:
                return "caught", x + 1
            return "not raised", x + 1

        self._check(fn, torch.ones(3), _slot_target)

    def test_immutable_type_setattr(self):
        def fn(x):
            msgs = []
            for cls in (int, object, type(None), collections.OrderedDict):
                try:
                    cls.x = 1
                except TypeError as e:
                    msgs.append(str(e))
            try:
                del int.real
            except TypeError as e:
                msgs.append(str(e))
            return msgs

        self._check(fn, torch.ones(3))

    def test_object_setattr_on_class(self):
        # eager: "can't apply this __setattr__ to type object".
        class K:
            pass

        def fn(x):
            try:
                object.__setattr__(K, "y", 1)
            except TypeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    def test_type_setattr_unbound(self):
        class K:
            pass

        def fn(x):
            type.__setattr__(K, "y", 7)
            got = K.y
            type.__delattr__(K, "y")
            return got, hasattr(K, "y"), x + 1

        self._check(fn, torch.ones(3))

    def test_delete_unset_slot(self):
        def fn(x, obj):
            out = []
            for o in (_SlottedUnset(), obj):
                try:
                    del o.a
                except AttributeError as e:
                    out.append(repr(e))
            return out

        self._check(fn, torch.ones(3), _SlottedUnset())

    def test_delete_slot_guards_input_state(self):
        def fn(x, obj):
            try:
                del obj.a
            except AttributeError:
                return x - 1
            return x + 1

        cnt = CompileCounter()
        opt = torch.compile(fn, backend=cnt, fullgraph=True)
        unset, filled = _SlottedUnset(), _SlottedUnset()
        filled.a = 1
        self.assertEqual(opt(torch.zeros(1), unset), torch.full((1,), -1.0))
        self.assertEqual(opt(torch.zeros(1), filled), torch.ones(1))
        self.assertFalse(hasattr(filled, "a"))
        self.assertEqual(cnt.frame_count, 2)

    def test_delete_slot_with_getattr_input(self):
        # __getattr__ can answer hasattr for an empty slot, so no HASATTR guard
        # is installed and __getattr__ is not called while tracing.
        calls = []

        class G:
            __slots__ = ("a",)

            def __getattr__(self, name):
                calls.append(name)
                raise AttributeError(name)

        def fn(x, obj):
            del obj.a
            return x + 1

        obj = G()
        obj.a = 1
        torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1), obj)
        self.assertNotIn("a", calls)
        with self.assertRaises(AttributeError):
            object.__getattribute__(obj, "a")

    def test_delete_attribute_twice(self):
        def fn(x, obj):
            out = []
            plain, slotted = _Plain(x), _SlottedUnset()
            plain.a = slotted.a = x
            for o in (plain, slotted, obj):
                for _ in range(2):
                    try:
                        del o.a
                        out.append("deleted")
                    except AttributeError as e:
                        out.append(repr(e))
            return out

        eager_obj, compiled_obj = _Plain(1), _Plain(1)
        eager_obj.a = compiled_obj.a = 1
        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(torch.ones(3), compiled_obj), fn(torch.ones(3), eager_obj))
        self.assertFalse(hasattr(compiled_obj, "a"))

    def test_super_delattr_uses_generic_delete(self):
        log = []

        class D:
            def __delattr__(self, name):
                log.append(name)
                super().__delattr__(name)

            @property
            def p(self):
                return 1

            @p.deleter
            def p(self):
                log.append("deleter")

        def fn(x, obj):
            out = []
            for name in ("a", "a", "missing", "p"):
                try:
                    delattr(obj, name)
                    out.append("deleted")
                except AttributeError as e:
                    out.append(repr(e))
            return out

        eager_obj, compiled_obj = D(), D()
        eager_obj.a = compiled_obj.a = 1
        expected = fn(torch.ones(3), eager_obj), list(log)
        log.clear()
        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual((opt(torch.ones(3), compiled_obj), log), expected)
        self.assertFalse(hasattr(compiled_obj, "a"))

    def test_module_delete_missing_attribute(self):
        def fn(x, mod):
            try:
                del mod.zzz
            except AttributeError as e:
                return type(e).__name__, x + 1
            return "no error", x + 1

        self._check(fn, torch.ones(3), torch.nn.Linear(1, 1))

    @unittest.expectedFailure
    def test_setattr_added_to_class_recompiles(self):
        # UserDefinedObjectVariable.tp_setattro_impl checks
        # type(value).__setattr__ is object.__setattr__ without a guard.
        class R:
            def __init__(self):
                self.x = 0

        cnt = CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(obj, x):
            obj.x = 5
            return obj.x + x

        x = torch.ones(1)
        self.assertEqual(fn(R(), x), torch.full((1,), 6.0))

        R.__setattr__ = lambda self, k, v: object.__setattr__(self, k, v * 100)
        obj = R()
        self.assertEqual(fn(obj, x), torch.full((1,), 501.0))
        self.assertEqual(obj.x, 500)
        self.assertEqual(cnt.frame_count, 2)

    def test_metaclass_setattr(self):
        def fn(x):
            _WithMeta.attr = 1
            return _WithMeta.attr, x + 1

        try:
            self._check(fn, torch.ones(3))
        finally:
            type.__delattr__(_WithMeta, "attr")

    def test_metaclass_setattr_delattr_hooks(self):
        log = []

        class Meta(type):
            def __setattr__(cls, name, value):
                if name == "frozen":
                    raise AttributeError("cannot reassign frozen")
                log.append(("set", name))
                super().__setattr__(name, value)

            def __delattr__(cls, name):
                if name == "frozen":
                    raise AttributeError("cannot delete frozen")
                log.append(("del", name))
                super().__delattr__(name)

        class C(metaclass=Meta):
            frozen = 1
            a = 1

        def fn(x):
            errors = []
            try:
                C.frozen = 2
            except AttributeError as e:
                errors.append(str(e))
            try:
                del C.frozen
            except AttributeError as e:
                errors.append(str(e))
            try:
                _Color.RED = 2
            except AttributeError as e:
                errors.append(str(e))
            C.b = 2
            C.a = 3
            del C.a
            # Added and deleted inside the region: nothing to replay.
            C.tmp = 4
            del C.tmp
            _Color.tmp = 5
            del _Color.tmp
            return x + 1, errors

        _, errors = torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(3))
        self.assertEqual(
            errors,
            [
                "cannot reassign frozen",
                "cannot delete frozen",
                "cannot reassign member 'RED'",
            ],
        )
        # Each hook runs once, during tracing; the replay must not rerun it.
        expected_log = [("set", "b"), ("set", "a"), ("del", "a")]
        self.assertEqual(log, expected_log + [("set", "tmp"), ("del", "tmp")])
        self.assertEqual((C.frozen, C.b, hasattr(C, "a")), (1, 2, False))
        self.assertFalse(hasattr(C, "tmp") or hasattr(_Color, "tmp"))
        self.assertEqual(_Color.RED.value, 1)

    def test_c_metaclass_setattr_replays(self):
        # PyCStructType implements tp_setattro in C, so the write is stored
        # generically and the hook runs when it is replayed.
        class S(ctypes.Structure):
            _fields_ = [("a", ctypes.c_int)]

        def fn(x):
            S.tag = 3
            return x + S.tag

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))
        self.assertEqual(result, torch.full((1,), 4.0))
        self.assertEqual(S.tag, 3)

    @unittest.expectedFailure
    def test_tensor_delete_missing_attribute(self):
        # object_generic_setattr_str asks get_dict_vt for the tensor, which
        # TensorVariable does not support.
        def fn(x):
            y = x + 1
            try:
                del y.meta
            except AttributeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    def test_object_setattr_grad_on_unused_input(self):
        def fn(t, g, x):
            object.__setattr__(t, "grad", g)
            return x + 1

        t, g = torch.randn(3), torch.ones(3)
        torch.compile(fn, backend="eager", fullgraph=True)(t, g, torch.zeros(3))
        self.assertIs(t.grad, g)

    def test_descriptor_swap_on_local_object_recompiles(self):
        def set_double(self, v):
            self._v = v * 2

        def set_triple(self, v):
            self._v = v * 3

        class P:
            a = property(None, set_double)

        def fn(x):
            obj = P()
            obj.a = x
            return obj._v + 1

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(2)
        self.assertEqual(compiled(x), fn(x))
        P.a = property(None, set_triple)
        self.assertEqual(compiled(x), fn(x))

    def test_class_assignment_in_try(self):
        class A:
            pass

        class B:
            pass

        def fn(obj, x):
            try:
                obj.__class__ = B
            except AttributeError:
                return x - 1
            return x + 1

        obj = A()
        result = torch.compile(fn, backend="eager")(obj, torch.zeros(1))
        self.assertEqual(result, torch.ones(1))
        self.assertIs(type(obj), B)

    def test_function_attr_delete_replays(self):
        def g():
            pass

        def fn(f, x):
            del f.tag
            return x + 1

        g.tag = 5
        torch.compile(fn, backend="eager", fullgraph=True)(g, torch.zeros(1))
        self.assertFalse(hasattr(g, "tag"))

    @unittest.expectedFailure
    def test_tensor_grad_delete_then_read(self):
        # _set_grad stores DeletedVariable, which the following read cannot
        # resolve to None.
        def fn(x):
            y = x + 1
            y.grad = x
            del y.grad
            return y.grad

        self._check(fn, torch.ones(3))

    def test_function_name_delete(self):
        # _set_name only rejects non-None non-str; eager raises
        # "__name__ must be set to a string object".
        def fn(x):
            def g():
                pass

            try:
                del g.__name__
            except TypeError as e:
                return type(e).__name__
            return "no error"

        self._check(fn, torch.ones(3))

    @unittest.expectedFailure
    def test_dict_order_after_attr_write_on_input(self):
        # Pending writes are listed before the existing keys of a sourced
        # instance dict.
        def fn(x, obj):
            obj.y = 5
            return list(obj.__dict__), x + 1

        self._check(fn, torch.ones(3), _Plain(1))

    def test_tensor_data_delete(self):
        # _set_data reads value.dtype before checking for deletion; eager raises
        # RuntimeError("Deleting tensor data is not allowed").
        def fn(x):
            try:
                del x.data
            except RuntimeError as e:
                return type(e).__name__, x + 1
            return "no error", x + 1

        self._check(fn, torch.ones(3))

    def test_str_subclass_attribute_name(self):
        # setattr keeps a str subclass name as the instance dict key, both for
        # a name from outside the graph and for one created in it.
        outer = _StrSubclass("a")

        def fn(x, obj):
            setattr(obj, outer, 1)
            setattr(obj, _StrSubclass("b"), 2)
            obj.a = 3
            keys = list(obj.__dict__)
            return x + 1, obj.a, obj.b, keys, [type(k) for k in keys]

        eager_obj, compiled_obj = _Bag(), _Bag()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(
            compiled(torch.ones(1), compiled_obj), fn(torch.ones(1), eager_obj)
        )
        self.assertEqual(
            [type(k) for k in compiled_obj.__dict__],
            [type(k) for k in eager_obj.__dict__],
        )

        def fn_delete(x, obj):
            delattr(obj, _StrSubclass("a"))
            return x + 1, list(obj.__dict__)

        eager_obj, compiled_obj = _Bag(), _Bag()
        for obj in (eager_obj, compiled_obj):
            obj.a, obj.b = 1, 2
        compiled = torch.compile(fn_delete, backend="eager", fullgraph=True)
        self.assertEqual(
            compiled(torch.ones(1), compiled_obj), fn_delete(torch.ones(1), eager_obj)
        )
        self.assertEqual(compiled_obj.__dict__, eager_obj.__dict__)


instantiate_parametrized_tests(TpSetattroTests)


if __name__ == "__main__":
    run_tests()
