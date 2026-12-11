# Owner(s): ["module: dynamo"]
# flake8: noqa: E731, C405, F811, C418, C417
import cmath
import collections
import collections.abc
import contextlib
import datetime
import decimal
import enum
import functools
import gc
import inspect
import io
import itertools
import keyword
import math
import multiprocessing.reduction
import operator
import os
import random
import re
import sys
import threading
import time
import traceback
import types
import typing
import unittest
import weakref
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar
from typing_extensions import NamedTuple
from unittest.mock import patch

import numpy as np

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch import sub
from torch._dynamo import config, decorators, precompile_package, trace_rules, utils
from torch._dynamo.comptime import comptime
from torch._dynamo.exc import InternalTorchDynamoError, PackageError, Unsupported
from torch._dynamo.source import GetItemSource, SkipGuardSource, TypeMROSource
from torch._dynamo.testing import (
    CompileCounterWithBackend,
    EagerAndRecordGraphs,
    expectedFailureDynamic,
    normalize_gm,
)
from torch._dynamo.utils import counters, ifdynstaticdefault, range_iterator, same
from torch._dynamo.variables import ConstantVariable, SkipFunctionVariable
from torch._dynamo.variables.functions import WrappedMethodDescriptorVariable
from torch._dynamo.variables.lists import RangeVariable
from torch._dynamo.variables.object_protocol import mro_attr_source
from torch.fx.experimental.dynamic_spec import ObjectSpec, SeqSpec
from torch.nn import functional as F
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
    xfailIfNoAcceleratorTriton,
)

# Defines all the kernels for tests
from torch.testing._internal.triton_utils import *  # noqa: F403
from torch.utils._ordered_set import OrderedSet


T = TypeVar("T")
_HASH_ESCAPE = "Conversion of compile-time-only hash value"
_RECEIVER_GUARD = "receiver identity guards"

d = torch.ones(10, 10)
e = torch.nn.Linear(10, 10)
flag = True


class CustomDictSubclass(collections.OrderedDict):
    pass


clip01 = functools.partial(torch.clip, min=0.0, max=1.0)


def constant3(a, b):
    return a - b + (1.0 + 2)


def call(f, *args, **kwargs):
    return f(*args, **kwargs)


_variable = 0


def update_global(x):
    global _variable
    _variable += 1
    # Check that updated global variable value is picked up
    return x * _variable


def pos_only_fn(*args, **kwargs):
    return _pos_only_fn(*args, **kwargs)


def _pos_only_fn(a, b=3, /, **kwargs):
    return (
        a * b + kwargs.get("a", -13) * kwargs.get("b", 42),
        "a" in kwargs,
        "b" in kwargs,
    )


@contextlib.contextmanager
def update_global_ctx(x):
    try:
        yield update_global(x)
    finally:
        pass


def func_with_default(a, b, some_default_arg=True):
    if some_default_arg:
        return a - b


def make_test(fn=None, expected_frame_count=1):
    if fn is None:
        return lambda fn: make_test(fn, expected_frame_count=expected_frame_count)

    nargs = len(inspect.signature(fn).parameters)

    def test_fn(self):
        return torch._dynamo.testing.standard_test(
            self,
            fn=fn,
            nargs=nargs,
            expected_frame_count=expected_frame_count,
        )

    return test_fn


class MyCls:
    a = 1


@torch.jit.script_if_tracing
def inline_script_if_tracing(x):
    return x + 1.2


@torch.jit.ignore
def inline_ignore(x):
    return x + 3.4


@torch.jit.unused
def inline_unused(x):
    return x + 5.6


@functools.lru_cache
def inline_lru_cache_fn_with_default_args(x, y, _=None):
    return torch.sin(x * y)


@torch.jit.script_if_tracing
def inline_script_if_tracing_fn_with_default_args(x, y, c=1.2):
    return torch.cos(x * y) + c


class WithLengthHint:
    def __init__(self, value):
        self.value = value

    def __length_hint__(self):
        if type(self.value) is type:
            raise self.value
        return self.value


class NoHint:
    pass


class LenRaisesTypeError:
    def __len__(self):
        raise TypeError

    def __length_hint__(self):
        return 7


class LenRaisesTypeErrorNoHint:
    def __len__(self):
        raise TypeError


class WithIndex:
    def __index__(self):
        return 5


class BadIndex:
    def __index__(self):
        raise RuntimeError("index failed")


def unbound_length_hint(obj):
    return type(obj).__length_hint__(obj)


def deque_length_hints():
    # (clean, unbound, after-mutation) hints for iter(deque) and
    # reversed(deque): a deque iterator reports 0 once it raised for a mutated
    # deque, and `type(it).__length_hint__(it)` must resolve for both types.
    hints = []
    for make_iter in (iter, reversed):
        d = collections.deque([1, 2, 3])
        it = make_iter(d)
        hints.append(operator.length_hint(it))
        hints.append(unbound_length_hint(it))
        next(it)
        d.append(4)
        try:
            next(it)
        except RuntimeError:
            pass
        hints.append(operator.length_hint(it))
    return tuple(hints)


class AlwaysEqualHashKey:
    def __init__(self, hash_value):
        self.hash_value = hash_value

    def __hash__(self):
        return self.hash_value

    def __eq__(self, other):
        return True


_KEY_NESTING = [(tuple, 0), (tuple, 1), (tuple, 2), (frozenset, 1), (frozenset, 2)]


class FunctionTests(torch._dynamo.test_case.TestCase):
    def _check_fallback(self, fn, inputs, error, *args, positive_frames=False):
        x = torch.ones(1)
        with self.assertRaisesRegex(Unsupported, error):
            torch.compile(fn, backend="eager", fullgraph=True)(x, inputs[0], *args)
        torch._dynamo.reset()
        counter = torch._dynamo.testing.CompileCounter()
        fallback = torch.compile(fn, backend=counter)
        for obj in inputs:
            self.assertEqual(fallback(x, obj, *args), fn(x, obj, *args))
        frames = counter.frame_count
        if positive_frames:
            self.assertGreater(frames, 0)
        for obj in inputs:
            self.assertEqual(fallback(x, obj, *args), fn(x, obj, *args))
        self.assertEqual(counter.frame_count, frames)

    def _check_reuse(self, fn, inputs, *args, frames=2, **options):
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True, **options)
        x = torch.ones(1)
        for value in inputs:
            self.assertEqual(compiled(x, value, *args), fn(x, value, *args))
        self.assertEqual(counter.frame_count, frames)
        return compiled, counter

    @parametrize("capture", ["ordinary", "aot", "cache"])
    def test_prebound_slot_wrapper_metadata(self, capture):
        fn = lambda x, method: (x + 1, method.__qualname__, method)
        receiver = OrderedDict()
        slots = (dict.__setitem__,) * 2 + (type(receiver).__setitem__, dict.__delitem__)
        methods = [slot.__get__(receiver) for slot in slots]

        class Spoof(types.SimpleNamespace):
            __class__ = types.MethodWrapperType
            __name__, __objclass__ = "__setitem__", dict

        if capture == "ordinary":
            methods.append(Spoof(__self__=receiver, __qualname__="spoof"))
        self._check_method_bindings(fn, methods, capture, frames=(1, 1, 2, 3, 4))

    @parametrize(
        "write",
        [
            lambda d, setter: setter("b", 3),
            lambda d, _: dict.__setitem__(d, "b", 3),
            lambda d, _: dict.update(d, b=3),
            lambda d, _: dict.setdefault(d, "b", 3),
            lambda d, _: dict.__ior__(d, {"b": 3}),
            lambda d, _: dict.clear(d),
            lambda d, _: dict.pop(d, "a"),
            lambda d, _: dict.popitem(d),
        ],
    )
    @parametrize("context", [nullcontext, type("UserContext", (nullcontext,), {})])
    @parametrize("filtered", [False, True])
    def test_prebound_dict_write_ordered_fallback(self, write, context, filtered):
        def fn(x, mapping, setter):
            with context():
                result = x + 1 + (write(mapping, setter) is mapping)
            return result, list(dict.items(mapping)), list(mapping) if mapping else []

        def run(run_fn, cls):
            d = cls(a=1)
            return run_fn(torch.ones(1), d, dict.__setitem__.__get__(d))

        backend, failures = torch._dynamo.testing.CompileCounter(), []
        hooks = {"guard_fail_fn": failures.append}
        if filtered:
            hooks["guard_filter_fn"] = torch.compiler.skip_all_guards_unsafe
        fallback = torch._dynamo.optimize(backend, **hooks)(fn)
        code, names = fallback._torchdynamo_orig_callable.__code__, set(fn.__globals__)
        manager = "torch._dynamo.convert_frame.CheckFunctionManager"
        with patch(manager, side_effect=ValueError) as build:
            self.assertEqual(run(fallback, OrderedDict), run(fn, OrderedDict))
            self.assertIn(code, [args[0] for args, _ in build.call_args_list])
        self.assertEqual(set(fn.__globals__), names)  # no leaked trace globals
        for cls in (OrderedDict, dict):
            self.assertEqual(run(fallback, cls), run(fn, cls))
            attempts = counters["frames"]["total"]
            self.assertEqual(run(fallback, cls), run(fn, cls))
            self.assertEqual(counters["frames"]["total"], attempts)
            if cls is OrderedDict:
                error = "storage mutation on OrderedDict"
                with torch._dynamo.error_on_graph_break(True):
                    unsafe = torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                    with unsafe, self.assertRaisesRegex(RuntimeError, "Recompilation"):
                        run(fallback, cls)
                    self.assertRaisesRegex(Unsupported, error, run, fallback, cls)
                strict = torch.compile(fn, backend=backend, fullgraph=True)
                self.assertRaisesRegex(Unsupported, error, run, strict, cls)
                failures.clear()
        self.assertEqual(backend.frame_count, 1)
        self.assertEqual([failure.orig_code for failure in failures], [code])

    @parametrize("observe", [lambda a, b: len({a: 1, b: 2}), operator.eq])
    @parametrize("capture", ["ordinary", "aot", "cache"])
    def test_prebound_wrapper_key_aliases(self, observe, capture):
        fn = lambda x, p: (x + observe(*p), len({p[0]}.intersection((p[1],))))
        first, bind = {}, dict.__setitem__.__get__
        cases = [(bind(first), bind(other)) for other in (first, {}, first)]
        if capture != "ordinary":
            return self._refuses_capture(fn, cases[1], capture, _RECEIVER_GUARD)
        compiled, _ = self._check_reuse(fn, cases)
        x = torch.ones(1)
        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            self.assertEqual([compiled(x, p) for p in cases], [fn(x, p) for p in cases])

    @parametrize(
        "kind, destination",
        [
            *itertools.product(
                ("plain", "getattr", "getattribute"), ("instance", "class", "base")
            ),
            *((k, "instance") for k in ("slot", "slot_getattr", "metadata")),
            *itertools.product(
                ("module", "specialized_module"), ("instance", "registry")
            ),
            ("dict_property", "class"),
            ("property", "class"),
            ("bases", "base"),
        ],
    )
    def test_defaulted_attribute_absence_invalidation(self, kind, destination):
        class Meta(type):
            def __getattribute__(cls, name):
                return 0 if name == "__dictoffset__" else super().__getattribute__(name)

        Base = type("Base", (), {"__slots__": ()})

        class Input(Base, metaclass=Meta if kind == "metadata" else type):
            if kind.startswith("slot"):
                __slots__ = ("scale", "reads")
            if kind in ("getattr", "slot_getattr"):

                def __getattr__(self, name):
                    if name == "scale":
                        self.reads += 1
                    raise AttributeError(name)
            elif kind == "getattribute":

                def __getattribute__(self, name):
                    return super().__getattribute__(name)
            elif kind == "property":

                @property
                def scale(self):
                    self.reads += 1
                    return self.reads
            elif kind == "dict_property":

                @property
                def __dict__(self):
                    raise AttributeError("__dict__")

        fn = lambda x, obj: (x + getattr(obj, "scale", 9), obj.reads)
        if kind in ("module", "specialized_module"):
            obj = torch.nn.Identity()
            obj.torchdynamo_force_dynamic = kind == "module"
        else:
            obj = Input()
        reads = int(kind in ("getattr", "slot_getattr", "property"))
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        expected = x + (1 if kind == "property" else 9)
        for _ in range(2):
            obj.reads = 0
            self.assertEqual(compiled(x, obj), (expected, reads))
            self.assertEqual(obj.reads, reads)
        self.assertEqual(counter.frame_count, 1)
        obj.reads = 0
        if kind == "bases":
            Input.__bases__ = (Base, type("Other", (), {"scale": 3}))
        elif destination == "registry":
            obj.register_buffer("scale", torch.tensor(3))
        else:
            target = {"instance": obj, "class": Input, "base": Base}[destination]
            target.scale = 3
        self.assertEqual(compiled(x, obj), (x + 3, 0))
        self.assertEqual(counter.frame_count, 2)

    @parametrize(
        "mutation, target, observed",
        [(op, "first", "alias") for op in ("read", "write", "delete")]
        + [(op, "alias", "first") for op in ("set_alias", "del_alias", "raw")]
        + [(op, "alias", "alias") for op in ("attribute", "namespace")],
        name_fn=lambda mutation, target, observed: f"mutation_{mutation}",
    )
    def test_defaulted_attribute_after_mutation(self, mutation, target, observed):
        class Holder:
            __slots__ = ("first", "second", "__dict__")

        slotted = mutation not in ("attribute", "namespace")

        def fn(x, obj):
            if mutation in ("write", "set_alias"):
                setattr(obj, target, 8)
            elif mutation in ("delete", "del_alias", "attribute"):
                delattr(obj, target)
            elif mutation == "raw":
                obj.__dict__[target] = 8
            elif mutation == "namespace":
                obj.__dict__ = {}
            return x + getattr(obj, observed, 1)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        obj, eager, x = Holder(), Holder(), torch.ones(1)
        bindings = (Holder.first, Holder.second, Holder.first) if slotted else (None, 3)
        for index, binding in enumerate(bindings):
            if binding is not None:
                Holder.alias = binding
            for holder in (obj, eager):
                holder.first, holder.second = 2, 3
                holder.__dict__["alias"] = 3
            self.assertEqual(compiled(x, obj), fn(x, eager))
            for name in ("first", "second", "alias"):
                self.assertEqual(getattr(obj, name, None), getattr(eager, name, None))
            self.assertEqual(vars(obj), vars(eager))
            frames = {"raw": 1, "read": ifdynstaticdefault(2, 1)}.get(mutation, 2)
            self.assertEqual(counter.frame_count, min(index + 1, frames))
        if mutation == "set_alias":
            for capture in ("aot", "cache"):
                self._refuses_capture(fn, obj, capture, "member descriptor binding")

    @parametrize("operation", ["read", "write", "delete"])
    def test_explicit_shadowed_slot(self, operation):
        class Base:
            __slots__ = ("field",)

        class Child(Base):
            __slots__ = ("field",)

        def fn(x, obj, slot):
            if operation == "delete":
                try:
                    slot.__delete__(obj)
                except AttributeError as exc:
                    return x + 2, exc.args
                return x + 1, ()
            if operation == "write":
                slot.__set__(obj, x + 7)
            return x + slot.__get__(obj)

        x = torch.ones(1)
        for strict, slot, other in (
            (True, Child.field, Base.field),
            (False, Child.field, Base.field),
            (False, Base.field, Child.field),
        ):
            torch._dynamo.reset()
            run = torch.compile(fn, backend="eager", fullgraph=strict)
            obj, ref = Child(), Child()
            for instance in (obj, ref):
                Base.field.__set__(instance, 2 * x)
                Child.field.__set__(instance, 3 * x)
            self.assertEqual(run(x, obj, slot), fn(x, ref, slot))
            self.assertEqual(other.__get__(obj), other.__get__(ref))
            if operation == "delete":
                self.assertRaises(AttributeError, slot.__get__, obj)
                self.assertEqual(run(x, obj, slot), fn(x, ref, slot))
            else:
                self.assertEqual(slot.__get__(obj), slot.__get__(ref))

    def test_explicit_slot_bypasses_attribute_hooks(self):
        class Holder:
            __slots__ = ("field",)

            def __getattribute__(self, name):
                if name == "field":
                    return 99
                return super().__getattribute__(name)

            def __delattr__(self, name):
                raise AssertionError("unexpected deletion hook")

        def fn(x, obj):
            value = Holder.field.__get__(obj)
            Holder.field.__delete__(obj)
            return x + value

        obj, x = Holder(), torch.ones(1)
        Holder.field.__set__(obj, x + 3)
        strict = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertRaisesRegex(
            Unsupported, "Write to unmodeled getset/member attribute", strict, x, obj
        )
        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, backend="eager")(x, obj), 2 * x + 3)
        self.assertRaises(AttributeError, Holder.field.__get__, obj)

    @parametrize("rebind_first", [False, True])
    def test_slot_write_and_class_rebind(self, rebind_first):
        class Holder:
            __slots__ = ("first", "second")

        first, second = Holder.first, Holder.second
        Holder.alias = first

        def fn(x, obj):
            if rebind_first:
                Holder.alias = second
            obj.alias = 7
            if not rebind_first:
                Holder.first = second
            return x + 1

        obj, x = Holder(), torch.ones(1)
        obj.first, obj.second = 2, 3
        strict = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertRaisesRegex(
            Unsupported, "Slot lookup after a class mutation", strict, x, obj
        )
        self.assertEqual((first.__get__(obj), second.__get__(obj)), (2, 3))
        self.assertIs(Holder.alias, first)
        self.assertIs(Holder.first, first)
        self.assertEqual(torch.compile(fn, backend="eager")(x, obj), x + 1)
        expected = (2, 7) if rebind_first else (7, 3)
        self.assertEqual((first.__get__(obj), second.__get__(obj)), expected)
        self.assertIs(Holder.alias if rebind_first else Holder.first, second)

    @parametrize("base", [dict, OrderedDict])
    def test_slot_presence_on_dict_subclasses(self, base):
        class Mapping(base):
            __slots__ = ("scale",)

        def fn(x, mapping):
            return x + getattr(mapping, "scale", 3)

        x, mapping = torch.ones(1), Mapping(a=1)
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(compiled(x, mapping), x + 3)
        mapping.scale = x + 6
        self.assertEqual(compiled(x, mapping), x + mapping.scale)
        del mapping.scale
        self.assertEqual(compiled(x, mapping), x + 3)
        self.assertEqual(counter.frame_count, 2)

    @parametrize("kind", ["instance", "class", "metaclass", "ordered"])
    def test_defaulted_getattr_invalidation(self, kind):
        class Meta(type):
            def __getattribute__(cls, name):
                return 99 if name == "tag" else super().__getattribute__(name)

        meta = Meta if kind == "metaclass" else type
        cls = OrderedSet if kind == "ordered" else meta("Input", (), {})

        def fn(x, obj):
            if kind == "metaclass":
                return x + getattr(cls(), "tag", 1)
            if kind != "ordered":
                return x + 1, getattr(obj, "tag", 1)
            try:
                return x + OrderedSet([1]).tag
            except AttributeError:
                return x + 1

        obj, x = cls(), torch.ones(1)
        owner = obj if kind == "instance" else cls
        compiled, counter = self._check_reuse(fn, [obj], frames=1)
        lazy = kind in ("instance", "class")
        values = ("a", "b") if lazy else (7, 8)
        with unittest.mock.patch.object(owner, "tag", create=True):
            for value in values:
                owner.tag = value
                self.assertEqual(compiled(x, obj), fn(x, obj))
                if value == values[0] or lazy:
                    self.assertEqual(counter.frame_count, 2)
            frames = counter.frame_count
        self.assertEqual(compiled(x, obj), fn(x, obj))
        self.assertEqual(counter.frame_count, frames)

    @parametrize("raises", [False, True])
    def test_defaulted_property_shadowed_dict_runs_once(self, raises):
        class Owner:
            __slots__ = ("calls",)

            @property
            def __dict__(self):
                return {}

            @property
            def child(self):
                self.calls += 1
                if raises:
                    raise AttributeError("child")
                return self.calls

        def fn(x):
            owner = Owner()
            owner.calls = 0
            return x + getattr(owner, "child", 7), owner.calls

        x = torch.ones(1)
        expected = (x + (7 if raises else 1), 1)
        self.assertEqual(fn(x), expected)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    def test_defaulted_property_shadowed_dict_on_input(self):
        calls = []

        class Owner:
            @property
            def __dict__(self):
                return {}

            @property
            def field(self):
                calls.append("field")
                raise AttributeError("field")

        def fn(x, obj):
            return x + getattr(obj, "field", 7)

        x, owner = torch.ones(1), Owner()
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            calls.clear()
            self.assertEqual(compiled(x, owner), x + 7)
            self.assertEqual(calls, ["field"])
        self.assertEqual(counter.frame_count, 1)
        Owner.field = property(lambda _: 5)
        self.assertEqual(compiled(x, owner), x + 5)
        self.assertEqual(calls, ["field"])
        self.assertEqual(counter.frame_count, 2)

    @parametrize("fallback_raises", [False, True])
    @parametrize("custom_getattribute", [False, True])
    def test_defaulted_descriptor_fallback(self, fallback_raises, custom_getattribute):
        class Owner:
            if custom_getattribute:

                def __getattribute__(self, name):
                    return object.__getattribute__(self, name)

            @property
            def scale(self):
                self.calls.append("property")
                raise AttributeError("scale")

            def __getattr__(self, name):
                self.calls.append(name)
                if fallback_raises:
                    raise AttributeError(name)
                return 5

        def fn(x, obj):
            return x + getattr(obj, "scale", 11)

        obj, x = Owner(), torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for call in (fn, compiled, compiled):
            obj.calls = []
            self.assertEqual(call(x, obj), x + (11 if fallback_raises else 5))
            self.assertEqual(obj.calls, ["property", "scale"])

    @parametrize("existing", [False, True])
    def test_descriptor_fallback_uses_pending_class_handler(self, existing):
        class Base:
            if existing:

                def __getattr__(self, name):
                    return 3

        class Owner(Base):
            @property
            def choice(self):
                raise AttributeError("choice")

        def replacement(self, name):
            return 7

        def fn(x, obj):
            Base.__getattr__ = replacement
            return x + getattr(obj, "choice", 13)

        original = vars(Base).get("__getattr__")
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for call in (fn, compiled, compiled):
            try:
                self.assertEqual(call(x, Owner()), x + 7)
            finally:
                if existing:
                    Base.__getattr__ = original
                elif "__getattr__" in vars(Base):
                    del Base.__getattr__

    @parametrize("context", [{}, {"name": None}, {"obj": "given"}, {"name": "other"}])
    def test_descriptor_fallback_attribute_error_context(self, context):
        class Owner:
            @property
            def scale(self):
                raise AttributeError("property")

            def __getattr__(self, name):
                error = AttributeError("fallback", **context)
                self.error = error
                raise error

        def fn(x, obj):
            try:
                _ = obj.scale
            except AttributeError as error:
                required = error.args, error.name, error.obj is obj
            try:
                object.__getattribute__(obj, "scale")
            except AttributeError as error:
                direct = error.args, error.name, error.obj is obj
            getattr(obj, "scale", 11)
            return x + 1, required, direct, obj.error.name, obj.error.obj is obj

        obj, x = Owner(), torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, obj), fn(x, obj))

    def test_missing_attribute_does_not_repeat_source_getter(self):
        watching = False

        class Holder:
            def __getattribute__(self, name):
                if name == "value" and watching:
                    raise AssertionError("missing lookup repeated holder.value")
                return super().__getattribute__(name)

        def toggle(_):
            nonlocal watching
            watching = not watching

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, holder):
            value = holder.value
            result = x + value
            comptime(toggle)
            with contextlib.suppress(AttributeError):
                value.missing
            comptime(toggle)
            return result

        holder, x = Holder(), torch.ones(1)
        holder.value = 7
        self.assertEqual(fn(x, holder), x + 7)

    @parametrize("subclass", [False, True])
    def test_defaulted_getattr_thread_local(self, subclass):
        calls = []

        class Local(threading.local):
            def __getattr__(self, name):
                if name == "value":
                    calls.append(name)
                raise AttributeError(name)

        obj = Local() if subclass else threading.local()

        def fn(x):
            return x + getattr(obj, "value", 1)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        self.assertEqual(compiled(x), x + 1)
        obj.value = 3
        self.assertEqual(compiled(x), x + 3)
        del obj.value
        self.assertEqual(compiled(x), x + 1)
        self.assertEqual(calls, ["value", "value"] if subclass else [])

    def test_defaulted_getattr_unrealized_thread_local_value(self):
        obj = threading.local()
        obj.value = 3

        def fn(x):
            return x + 1, getattr(obj, "value", None)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), (x + 1, 3))
        del obj.value
        self.assertEqual(compiled(x), (x + 1, None))
        obj.value = 4
        self.assertEqual(compiled(x), (x + 1, 4))

    def test_explicit_property_subclass_descriptor_falls_back(self):
        class Property(property):
            pass

        class Holder:
            @Property
            def value(self):
                return 3

        descriptor = Holder.__dict__["value"]

        def fn(x, obj):
            return x + property.__get__(descriptor, obj, Holder)

        x, obj = torch.ones(1), Holder()
        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x, obj), fn(x, obj))

    def test_explicit_weakref_subclass_hash_falls_back(self):
        class Referent:
            pass

        def fn(x, ref):
            return x + (weakref.ref.__hash__(ref) == hash(ref))

        x, target = torch.ones(1), Referent()
        ref = weakref.KeyedRef(target, lambda _: None, "key")
        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x, ref), fn(x, ref))

    def test_local_cpu_event_hasattr(self):
        def fn(x):
            event = torch.Event(device="cpu")
            return x + 1, hasattr(event, "query"), hasattr(event, "missing")

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_called_weakref_attribute(self):
        referent = torch.ones(1)
        fn = lambda x, ref: (x + ref(), hasattr(ref, "shape"))
        self._check_reuse(fn, [weakref.ref(referent)], frames=1)

    @parametrize(
        "kind",
        ["size", "pointer", "string", "weakref", "traceback", "constant", "wrapper"],
    )
    def test_sourceless_missing_attribute(self, kind):
        @torch._dynamo.assume_constant_result
        def constant():
            return MyCls()

        def fn(x):
            if kind == "wrapper":
                return x + 1, hasattr([].__len__, "__wrapped__")
            if kind == "traceback":
                try:
                    raise ValueError
                except ValueError as exc:
                    obj = traceback.extract_tb(exc.__traceback__)[-1]
            elif kind == "constant":
                obj = constant()
            elif kind == "weakref":
                obj = weakref.ref(x)
            elif kind == "string":
                obj = str.format("{}", x.size(0))
            else:
                obj = x.size(0) if kind == "size" else x.data_ptr()
            try:
                obj.foo
            except AttributeError as err:
                return (
                    x + getattr(obj, "foo", 3),
                    hasattr(obj, "foo"),
                    err.name,
                    err.obj is obj,
                )

        x = torch.ones(3)
        compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        self.assertEqual(compiled(x), fn(x))

    @parametrize("method", ["__getattr__", "__getattribute__", "replace", "value"])
    @parametrize("inherited", [False, True])
    @parametrize("slots", [None, (), ("value",)])
    def test_defaulted_getattr_guards_lookup_hook(self, method, inherited, slots):
        class Base:
            __slots__ = slots if inherited and slots else ()

        class Input(Base):
            if slots is not None:
                __slots__ = () if inherited else slots

                def __iter__(self):
                    return iter((1,))

        def getter(self, key):
            return 7 if key == "value" else object.__getattribute__(self, key)

        def fn(x, obj):
            if method == "__getattr__":
                return x + getattr(obj, "value", 1), hasattr(obj, "value")
            if method != "value":
                return x + getattr(obj, "value", 1)
            try:
                return x + obj.value
            except AttributeError:
                return x + 1

        obj, owner = Input(), Base if inherited else Input
        if method == "replace":
            method = "__getattribute__"
            owner.__getattribute__ = object.__getattribute__
        compiled, counter = self._check_reuse(fn, [obj], frames=1)

        def write_then_read(x, obj):
            setattr(owner, method, 7 if method == "value" else getter)
            return fn(x, obj)

        x = torch.ones(1)
        if slots:
            attempt = torch.compile(write_then_read, backend="eager", fullgraph=True)
            self.assertRaisesRegex(
                Unsupported, "Slot lookup after a class mutation", attempt, x, obj
            )
            if method == "__getattr__":
                obj.value = 5

                @torch.compile(backend="eager", fullgraph=True)
                def populated(x, obj):
                    owner.__getattr__ = getter
                    return x + obj.value, object.__getattribute__(obj, "value")

                self.assertEqual(populated(x, obj), (x + 5, 5))
                del obj.value
        write_then_read(x, obj)
        self.assertEqual(compiled(x, obj), fn(x, obj))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("base_lookup", ["unbound", "super"])
    def test_getattr_delegating_to_base_lookup(self, base_lookup):
        class Box:
            def __getattr__(self, name):
                self.calls.append(name)
                if name == "virtual":
                    return 5
                if base_lookup == "super":
                    return super().__getattribute__(name)
                return object.__getattribute__(self, name)

        @torch.compile(backend="eager", fullgraph=True)
        def compiled(x, box):
            return x + box.virtual, getattr(box, "missing", -1)

        obj, x = Box(), torch.ones(1)
        for expected, calls in ((-1, ["virtual", "missing"]), (7, ["virtual"])):
            obj.calls = []
            self.assertEqual(compiled(x, obj), (x + 5, expected))
            self.assertEqual(obj.calls, calls)
            obj.missing = 7

    @torch._dynamo.config.patch(specialize_int=True)
    def test_shared_mro_owner_base_replacement(self):
        class Base:
            scale = 1

        class Other:
            scale = 7

        class Left(Base):
            pass

        class Right(Base):
            pass

        def fn(x, left, right):
            return x + left.scale + right.scale

        left, right, x = Left(), Right(), torch.ones(1)
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(compiled(x, left, right), x + 2)
        Right.__bases__ = (Other,)
        self.assertEqual(compiled(x, left, right), x + 8)
        self.assertEqual(counter.frame_count, 2)

    def test_builtin_mro_in_metaclass_subclasscheck(self):
        class Meta(type):
            def __subclasscheck__(cls, sub):
                return int in sub.mro()

            def __instancecheck__(cls, value):
                return cls.__subclasscheck__(type(value))

        class Integer(metaclass=Meta):
            pass

        def fn(x):
            return x + isinstance(42, Integer), issubclass(float, Integer)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    @parametrize("delete", [False, True])
    def test_reparented_descriptor_write(self, delete):
        class Base:
            pass

        class Replacement:
            @property
            def field(self):
                return self.stored

            @field.setter
            def field(self, value):
                self.stored = value + 1

            @field.deleter
            def field(self):
                self.stored = -1

        class Child(Base):
            pass

        def fn(x, obj):
            if delete:
                del obj.field
            else:
                obj.field = 7
            return x + 1

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x, obj = torch.ones(1), Child()
        vars(obj)["field"] = 2
        self.assertEqual(compiled(x, obj), x + 1)
        Child.__bases__ = (Replacement,)
        actual, expected = Child(), Child()
        vars(actual)["field"] = vars(expected)["field"] = 2
        self.assertEqual(compiled(x, actual), fn(x, expected))
        self.assertEqual(vars(actual), vars(expected))
        self.assertEqual(counter.frame_count, 2)

    def test_mro_guards_pin_builtin_object_tail(self):
        class Base:
            scale = 1

        class Input(Base):
            pass

        def fn(x, obj):
            return x + obj.scale

        x, obj = torch.ones(1), Input()
        explanation = torch._dynamo.explain(fn)(x, obj)
        self.assertEqual(explanation.graph_count, 1)
        guards = {
            (guard.create_fn_name(), guard.originating_source)
            for guard in explanation.out_guards
        }
        mro_sources = {
            source
            for kind, source in guards
            if kind == "SEQUENCE_LENGTH" and isinstance(source, TypeMROSource)
        }
        self.assertEqual(len(mro_sources), 1)
        for guard in explanation.out_guards:
            if isinstance(guard.originating_source, TypeMROSource):
                self.assertNotIn("TYPE_MATCH", guard.guard_types or ())
        source = mro_sources.pop()
        self.assertIn(("CLASS_MATCH", GetItemSource(source, 2)), guards)

    @parametrize("initial_builtin", [False, True])
    def test_shared_mro_owner_non_object_tail(self, initial_builtin):
        class Tail:
            def f(self, x):
                return x + 1

        class OtherTail:
            def f(self, x):
                return x + 2

            def __format__(self, spec):
                return "changed"

        tail = object if initial_builtin else Tail

        class Meta(type):
            def mro(cls):
                return [cls, tail] if initial_builtin else [cls, object, tail]

        class LeftBase(metaclass=Meta):
            pass

        class RightBase(metaclass=Meta):
            pass

        class InitialBase:
            pass

        class Left(InitialBase):
            pass

        class Right(InitialBase):
            pass

        left, right = (Left, Right) if initial_builtin else (Left(), Right())
        Left.__bases__ = (LeftBase,)
        Right.__bases__ = (RightBase,)

        def fn(x, left, right):
            if initial_builtin:
                return x + (left.__format__ is right.__format__)
            return left.f(x) + right.f(x)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        self.assertEqual(compiled(x, left, right), fn(x, left, right))
        tail = OtherTail
        RightBase.__bases__ = (object,)
        self.assertEqual(compiled(x, left, right), fn(x, left, right))
        self.assertEqual(counter.frame_count, 2)

    def test_mro_guards_custom_metaclass_fallback(self):
        class Meta(type):
            def __getattribute__(cls, name):
                if name == "__mro__":
                    return ()
                return super().__getattribute__(name)

        class Input(metaclass=Meta):
            @property
            def scale(self):
                return 3

        def fn(x, obj):
            return x + obj.scale

        obj = Input()
        self.assertEqual(obj.scale, 3)
        self._check_fallback(fn, (obj,), "Custom metaclass metadata access")

    @parametrize("suppressed", ["context", "source"])
    @parametrize("change", ["bases", "shadow"])
    def test_mro_guards_after_suppressed_lookup(self, suppressed, change):
        class Base:
            scale = 1

        class Other:
            scale = 1

            def __getattribute__(self, name):
                if name == "scale":
                    return 7
                return super().__getattribute__(name)

        class Input(Base):
            pass

        def prime(ctx):
            obj = (
                ctx.get_local("obj")
                ._i_will_not_complain_if_bc_breaks_VariableTracker()
                .realize()
            )
            tx = ctx._i_will_not_complain_if_bc_breaks_InstructionTranslator()
            source = obj.cls_source
            if suppressed == "source":
                source = SkipGuardSource(source)
            with patch.object(
                torch._guards.TracingContext.get().guards_context,
                "skip_install",
                suppressed == "context",
            ):
                mro_attr_source(tx, obj.python_type(), source, "scale")

        def fn(x, obj):
            comptime(prime)
            return x + obj.scale

        def inputs():
            obj = Input()
            yield obj
            if change == "bases":
                Input.__bases__ = (Other,)
            else:
                Input.scale = 7
            self.assertEqual(obj.scale, 7)
            yield obj

        self._check_reuse(fn, inputs())

    hw_classification = HardwareClassification.GENERIC

    def test_skipped_builtin_recompile_hint(self):
        import time

        failures = []

        def fn(x):
            time.time()
            return x + 1

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        x = torch.ones(2)
        self.assertEqual(compiled(x), x + 1)
        with patch.object(time, "time", time.monotonic):
            self.assertEqual(compiled(x), x + 1)
        self.assertEqual(len(failures), 1)
        self.assertIn("___check_obj_id", failures[0])
        self.assertIn(".time as a C built-in", failures[0])
        self.assertIn("call's result is ignored", failures[0])

    def test_pytree_tree_is_leaf_type_guard_hint(self):
        from torch.utils._pytree import tree_is_leaf

        failures = []

        def fn(value):
            return tree_is_leaf(value)

        compiled = torch._dynamo.optimize(
            "eager", nopython=True, guard_fail_fn=lambda f: failures.append(f.reason)
        )(fn)
        self.assertTrue(compiled(1))
        self.assertTrue(compiled(2.0))
        self.assertEqual(len(failures), 1)
        self.assertIn("___check_type_id", failures[0])
        self.assertRegex(failures[0], r"resolved the type of '(value|args\[0\])'")
        self.assertIn("tracing torch.utils._pytree._get_node_type", failures[0])

    @make_test
    def test_inline_jit_annotations(x):
        x = inline_script_if_tracing(x)
        x = inline_ignore(x)
        x = inline_unused(x)
        return

    @make_test
    def test_inline_script_if_tracing_fn_with_default_args(a, b):
        return inline_script_if_tracing_fn_with_default_args(a, b)

    @make_test
    def test_inline_lru_cache_fn_with_default_args(a, b):
        return inline_lru_cache_fn_with_default_args(a, 2, b)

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

    def test_heapq_polyfill(self):
        # heapq is a C extension; Dynamo traces it via the pure-Python polyfill
        # (torch/_dynamo/polyfills/heapq.py). Counter.most_common(n) routes
        # through heapq.nlargest, so exercise it too.
        import heapq
        from collections import Counter

        def fn(t):
            h = [5, 3, 8, 1, 9, 2]
            heapq.heapify(h)
            heapq.heappush(h, 0)
            smallest = heapq.heappop(h)
            big = heapq.nlargest(3, [5, 3, 8, 1, 9, 2])
            small = heapq.nsmallest(2, [5, 3, 8, 1, 9, 2])
            common = Counter("abracadabra").most_common(2)
            return t + 1, smallest, sorted(h), big, small, common

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(torch.ones(3))
        res = opt(torch.ones(3))
        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1:], res[1:])

    def test_polyfill_constant_fold_raises_catchable(self):
        # Polyfilled constant-foldable functions (e.g. builtins.all) fold through
        # the original C function. A user exception raised during the fold must
        # surface as the real catchable exception, not an uncatchable
        # InternalTorchDynamoError.
        def fn(t):
            try:
                all(5)  # 'int' object is not iterable
                return t + 1
            except TypeError:
                return t - 1

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(torch.ones(3)), fn(torch.ones(3)))

    def test_lru_cache_warning_issued_during_tracing(self):
        import warnings
        from functools import lru_cache

        @lru_cache
        def foo(x):
            return x + 1

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            torch.compile(foo, backend="eager")(torch.randn(4))

        for warning in w:
            warning_message = str(warning.message)
            if (
                "Dynamo detected a call to a `functools.lru_cache`-wrapped"
                in warning_message
            ):
                break
        else:
            self.assertTrue(False, "Expected warning about lru_cache not found")

    @make_test
    def test_add(a, b):
        return a + b

    @make_test
    def test_add_(a, b):
        a_copy = torch.tensor(a)
        return a_copy.add_(b, alpha=5.0)

    @make_test
    def test_addcdiv(a, b, c):
        # dynamo decomposes this to avoid a graph break when
        # the value kwarg is populated
        return torch.addcdiv(a, b, c, value=5.0)

    @make_test
    def test_addcdiv_(a, b, c):
        a_copy = torch.tensor(a)
        return a_copy.addcdiv_(b, c, value=5.0)

    @make_test
    def test_is_not_null(a, b):
        if a is not None and b is not None:
            return a + b

    def test_foreach_lerp_(self):
        def fn(x, y, s):
            return torch._foreach_lerp_(x, y, s)

        cnt = torch._dynamo.testing.CompileCounter()

        fn_opt = torch.compile(backend=cnt, fullgraph=True)(fn)
        expected = fn(
            [torch.ones(2, 2) * 4.26, torch.ones(2, 2) * 3.14],
            [torch.ones(2, 2), torch.ones(2, 2)],
            torch.tensor(0.5),
        )

        actual = fn_opt(
            [torch.ones(2, 2) * 4.26, torch.ones(2, 2) * 3.14],
            [torch.ones(2, 2), torch.ones(2, 2)],
            torch.tensor(0.5),
        )
        self.assertTrue(same(expected, actual))

    def test_broadcast_foreach_pow(self):
        from torch._dynamo.utils import same

        def fn(x, y):
            return torch._foreach_pow(x, y)

        cnt = torch._dynamo.testing.CompileCounter()

        fn_opt = torch.compile(backend=cnt, fullgraph=True)(fn)
        inps = (torch.tensor(0.80), [torch.tensor(3.4), torch.tensor(7.8)])

        actual = fn_opt(*inps)
        expected = fn(*inps)
        self.assertTrue(same(actual, expected))
        self.assertTrue(cnt.frame_count, 1)

    def test_foreach_norm_inf_dynamic(self):
        def fn(tensors):
            return torch._foreach_norm(tensors, float("inf"))

        fn_opt = torch.compile(fn, fullgraph=True, dynamic=True, backend="eager")

        tensors = [torch.randn(10), torch.randn(20, 30)]

        expected = fn(tensors)
        actual = fn_opt(tensors)

        self.assertEqual(len(actual), len(expected))
        for a, e in zip(actual, expected):
            self.assertEqual(a, e)

    def test_addcmul_(self):
        from copy import deepcopy

        from torch._dynamo.utils import same

        def fn(x, y, z, s):
            return x.addcmul_(y, z, value=s)

        cnt = torch._dynamo.testing.CompileCounter()
        fn_opt = torch.compile(backend=cnt, fullgraph=True)(fn)
        inps = (
            torch.ones(2, 2),
            torch.ones(2, 2) + 1,
            torch.rand(2, 2),
            torch.tensor(0.3),
        )
        inps_2 = deepcopy(inps)
        actual = fn_opt(*inps)
        expected = fn(*inps_2)
        self.assertTrue(same(actual, expected))
        self.assertEqual(cnt.frame_count, 1)

    @make_test
    def test_functools_partial(a, b):
        return clip01(a + b)

    def test_functools_partial_from_unregistered_module(self):
        module_name = "test_dynamo_unregistered_module"
        self.assertNotIn(module_name, sys.modules)
        module = types.ModuleType(module_name)
        exec(
            """
import functools
import torch

def helper(x, scale):
    return torch.nn.functional.normalize(x, dim=-1) * scale

def fn(x, scale):
    return helper(x, scale)

partial_fn = functools.partial(fn, scale=2)
""",
            module.__dict__,
        )

        x = torch.randn(4, 4)
        compiled_fn = torch.compile(module.partial_fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled_fn(x), module.partial_fn(x))

    def test_functools_partial_nested_flattened(self):
        # functools.partial(partial(f, *a, **k), ...) is flattened into a
        # single partial of f, as in CPython's partial_new.
        def fn(x):
            p = functools.partial(functools.partial(capture_args, "asdf"), bar=True)
            return p.func is capture_args, p.args, p.keywords, p(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(1), fn(1))
        self.assertEqual(
            opt_fn(1),
            (True, ("asdf",), {"bar": True}, (("asdf", 1), {"bar": True})),
        )

    def test_functools_partial_nested_global_flattened(self):
        def fn(x):
            p = functools.partial(global_partial_capture_args, bar=True)
            return p.func is capture_args, p.args, p.keywords, p(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(1), fn(1))
        self.assertTrue(opt_fn(1)[0])
        # Guarding must not create the inner partial's __dict__, which would
        # stop eager from flattening it.
        self.assertIsNone(global_partial_capture_args.__reduce__()[2][3])

    def test_functools_partial_nested_with_attribute_not_flattened(self):
        # A partial with an instance __dict__ is wrapped, not flattened.
        def fn(inner, x):
            p = functools.partial(inner, bar=True)
            return p.func is inner, p.args, p.keywords, p(x.sin())

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3)
        inner = functools.partial(capture_args, "asdf")
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertFalse(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 1)

        inner.attr = "spam"
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 2)

    def test_functools_partial_nested_with_attribute_then_without(self):
        # The flatten decision is guarded both ways: code compiled for an inner
        # partial with an instance dict is not reused for one without.
        def fn(inner, x):
            p = functools.partial(inner, bar=True)
            return p.func is inner, p.args, p.keywords, p(x.sin())

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3)
        inner = functools.partial(capture_args, "asdf")
        inner.attr = "spam"
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 1)

        fresh = functools.partial(capture_args, "asdf")
        self.assertEqual(opt_fn(fresh, x), fn(fresh, x))
        self.assertFalse(opt_fn(fresh, x)[0])
        self.assertEqual(cnt.frame_count, 2)

        other = functools.partial(capture_args, "asdf")
        other.attr = "eggs"
        self.assertEqual(opt_fn(other, x), fn(other, x))
        self.assertEqual(cnt.frame_count, 2)

    def test_functools_partial_nested_subclass_flattened(self):
        # CPython also flattens a partial subclass instance without an instance
        # dict; before 3.13 only if the subclass keeps partial's __call__.
        class PartialSubclass(functools.partial):
            pass

        class PartialSubclassWithCall(functools.partial):
            def __call__(self, *args, **kwargs):
                return super().__call__(*args, **kwargs)

        class PartialSubclassWithReduce(functools.partial):
            def __reduce__(self):
                return (PartialSubclassWithReduce, (capture_args,))

        def fn(inner, x):
            p = functools.partial(inner, "b")
            return p.func is capture_args, p.args, x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        for cls in (
            PartialSubclass,
            PartialSubclassWithCall,
            PartialSubclassWithReduce,
        ):
            inner = cls(capture_args, "a")
            self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(PartialSubclass(capture_args, "a"), x)[0])

    @unittest.skipIf(sys.version_info < (3, 14), "functools.Placeholder is 3.14+")
    def test_functools_partial_nested_placeholder_not_flattened(self):
        # CPython fills the inner partial's Placeholder slots with the outer
        # args. Dynamo does not model Placeholder, so the inner partial is left
        # wrapped instead of being merged into (Placeholder, 1, 2).
        def fn(inner, x):
            p = functools.partial(inner, 2)
            return p.func is inner, p.args, x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        inner = functools.partial(capture_args, functools.Placeholder, 1)
        res = opt_fn(inner, torch.randn(3))
        self.assertTrue(res[0])
        self.assertEqual(res[1], (2,))

    def test_functools_partial_nested_merge_order(self):
        # Inner args come before outer args; outer keywords override inner ones.
        def fn(x):
            p = functools.partial(functools.partial(capture_args, "a"), "b")
            q = functools.partial(functools.partial(capture_args, k=1), k=2)
            return p.args, q.keywords, p(x), q(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(1), fn(1))
        self.assertEqual(opt_fn(1)[:2], (("a", "b"), {"k": 2}))

    def test_functools_partial_nested_flattened_returned(self):
        # Reconstructing a flattened partial gives the same object shape as eager.
        def fn(x):
            return functools.partial(
                functools.partial(capture_args, "a", k=1), "b", k=2
            ), x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        ref, _ = fn(x)
        res, _ = opt_fn(x)
        self.assertIs(ref.func, capture_args)
        self.assertIs(res.func, capture_args)
        self.assertEqual(res.args, ref.args)
        self.assertEqual(res.keywords, ref.keywords)
        self.assertEqual(res(1), ref(1))

    def test_functools_partial_nested_instance_reduce_ignored(self):
        # The dict state is read through partial's own __reduce__, so an
        # instance __reduce__ (which itself creates the dict) cannot hide it.
        def fn(inner, x):
            p = functools.partial(inner)
            return p.func is capture_args, p.args, x.sin()

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3)
        inner = functools.partial(capture_args, "a")
        saved = functools.partial.__reduce__(inner)
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(inner, x)[0])

        inner.__reduce__ = lambda: saved
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertFalse(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 2)

    @parametrize(
        "case",
        [
            "sourced_vars",
            "sourced_dict",
            "sourced_getattr",
            "sourced_hasattr",
            "created_vars",
            "created_hasattr",
        ],
    )
    def test_functools_partial_nested_vars_not_flattened(self, case):
        created = case.startswith("created")
        access = case.split("_")[1]

        def fn(inner, x):
            # Two ops establish a resumable checkpoint for LOAD_ATTR.
            y = x.sin().cos()
            if created:
                inner = functools.partial(capture_args, "held", mode=1)
            if access == "vars":
                state = vars(inner)
            elif access == "dict":
                state = inner.__dict__
            elif access == "getattr":
                state = getattr(inner, "__dict__")  # noqa: B009
            else:
                state = hasattr(inner, "__dict__")
            outer = functools.partial(inner, "outside", mode=2)
            metadata = outer.func is inner, outer.args, outer.keywords
            return inner, state, outer, metadata, y.cos()

        calls = []

        def backend(gm, inputs):
            index = len(calls)
            calls.append(0)

            def run(*args):
                calls[index] += 1
                return gm.forward(*args)

            return run

        opt_fn = torch.compile(fn, backend=backend)
        inner = None if created else functools.partial(capture_args, "held", mode=1)
        x = torch.randn(3)
        results = []
        expected_call = (("held", "outside", "later"), {"mode": 2, "extra": 3})
        for _ in range(2):
            result = opt_fn(inner, x)
            results.append(result)
            actual_inner, state, outer = result[:3]
            if not created:
                self.assertIs(actual_inner, inner)
            self.assertEqual(result[3], (True, ("outside",), {"mode": 2}))
            self.assertIs(outer.func, actual_inner)
            self.assertEqual(outer.args, ("outside",))
            self.assertEqual(outer("later", extra=3), expected_call)
            native_dict = functools.partial.__reduce__(actual_inner)[2][3]
            self.assertEqual(native_dict, {})
            if access == "hasattr":
                self.assertTrue(state)
            else:
                self.assertIs(state, native_dict)
        # LOAD_ATTR uses step-level fallback, leaving the tail eager.
        self.assertEqual(calls, [2] if access == "dict" else [2, 2])
        first_dict = functools.partial.__reduce__(results[0][0])[2][3]
        second_dict = functools.partial.__reduce__(results[1][0])[2][3]
        first_dict["marker"] = 3
        self.assertEqual(second_dict, {} if created else {"marker": 3})
        if access != "hasattr":
            self.assertEqual(results[0][1], {"marker": 3})

        strict_fn = torch.compile(fn, backend="eager", fullgraph=True)
        msg = "functools.partial instance dictionary"
        with self.assertRaisesRegex(Unsupported, msg):
            strict_fn(inner, x)

    def test_functools_partial_nested_vars_survives_resume(self):
        def fn(inner, x):
            vars(inner)
            y = x.sin()
            torch._dynamo.graph_break()
            outer = functools.partial(inner, "outside", mode=2)
            return outer, outer.func is inner, outer.args, outer.keywords, y.cos()

        calls = []

        def backend(gm, inputs):
            index = len(calls)
            calls.append(0)

            def run(*args):
                calls[index] += 1
                return gm.forward(*args)

            return run

        inner = functools.partial(capture_args, "held", mode=1)
        self.assertIsNone(functools.partial.__reduce__(inner)[2][3])
        opt_fn = torch.compile(fn, backend=backend)
        x = torch.randn(3)
        results = []
        expected_call = (("held", "outside", "later"), {"mode": 2, "extra": 3})
        for _ in range(2):
            result = opt_fn(inner, x)
            results.append(result)
            self.assertEqual(result[1:4], (True, ("outside",), {"mode": 2}))
            self.assertIs(result[0].func, inner)
            self.assertEqual(result[0].args, ("outside",))
            self.assertEqual(result[0]("later", extra=3), expected_call)
            self.assertEqual(functools.partial.__reduce__(inner)[2][3], {})
        self.assertEqual(calls, [2, 2])
        self.assertIs(results[0][0].func, results[1][0].func)

    def test_functools_partial_nested_subclass_func_property_not_flattened(self):
        # CPython merges the native fields, not a subclass's func property.
        # Dynamo models the property, so such a subclass is left wrapped, and
        # the returned partial still calls the stored function.
        def visible(*args, **kwargs):
            return "visible"

        class PartialWithFuncProperty(functools.partial):
            @property
            def func(self):
                return visible

        def fn(inner, x):
            return functools.partial(inner, "b"), x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        inner = PartialWithFuncProperty(capture_args, "a")
        ref, _ = fn(inner, x)
        res, _ = opt_fn(inner, x)
        self.assertEqual(res(1), ref(1))

    @parametrize("field", ("func", "args", "keywords"))
    def test_functools_partial_nested_native_fields(self, field):
        def stored(*args, **kwargs):
            return "stored", args, kwargs

        def changed(*args, **kwargs):
            return "changed", args, kwargs

        def visible(*args, **kwargs):
            return "visible", args, kwargs

        public = {
            "func": visible,
            "args": ("public",),
            "keywords": {"native": "public", "shared": "public"},
        }

        class Partial(functools.partial):
            def __getattribute__(self, name):
                if name in public:
                    return public[name]
                return super().__getattribute__(name)

            def __reduce__(self):
                raise AssertionError("The subclass reducer must not run")

        def fn(inner, x):
            p = functools.partial(inner, "outside", shared="outside")
            projections = inner.func is visible, inner.args, inner.keywords
            assumptions = (
                p.func is stored,
                p.args[0] == "inside",
                p.keywords["native"] == "before",
                "added" in p.keywords,
            )
            # Use the merged values, so they are value-guarded instead of kept
            # as lazy pass-through constants that never recompile.
            return p, projections, assumptions, x.sin() + sum(assumptions)

        graphs, runs, escaped = [], [], []

        def backend(gm, inputs):
            graphs.append(gm)

            def execute(*args):
                runs.append(1)
                return gm.forward(*args)

            return execute

        inner = Partial(stored, "inside", native="before", shared="inside")
        x = torch.ones(3)
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        stages = 3 if field == "keywords" else 2
        for stage in range(stages):
            if stage == 1:
                func, args, keywords, _ = functools.partial.__reduce__(inner)[2]
                if field == "func":
                    new_state = changed, args, keywords, None
                    functools.partial.__setstate__(inner, new_state)
                elif field == "args":
                    new_state = func, ("changed",), keywords, None
                    functools.partial.__setstate__(inner, new_state)
                else:
                    keywords["native"] = "after"
            elif stage == 2:
                functools.partial.__reduce__(inner)[2][2]["added"] = "new"

            for _ in range(2):
                ref, ref_public, ref_assumptions, _ = fn(inner, x)
                res, res_public, res_assumptions, _ = compiled(inner, x)
                self.assertIs(res.func, ref.func)
                self.assertEqual(res.args, ref.args)
                self.assertEqual(res.keywords, ref.keywords)
                self.assertEqual(res_public, ref_public)
                self.assertEqual(res_assumptions, ref_assumptions)
                if escaped:
                    self.assertIsNot(res, escaped[-1][0])
                escaped.append((res, ref()))
                self.assertIsNone(functools.partial.__reduce__(inner)[2][3])
            self.assertEqual((len(graphs), len(runs)), (stage + 1, 2 * (stage + 1)))

        for partial, result in escaped:
            self.assertEqual(partial(), result)

    def test_functools_partial_traced_setattr_not_flattened(self):
        # setattr creates the instance dict of a partial built while tracing,
        # so like CPython the outer partial must wrap it, not flatten it.
        def fn(x):
            inner = functools.partial(capture_args, "a")
            inner.attr = "spam"
            p = functools.partial(inner, bar=True)
            return (p.func is inner, p.func.attr, p.args, p.keywords), p(x.sin())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        ref = fn(x)
        self.assertEqual(ref[0], (True, "spam", (), {"bar": True}))
        self.assertEqual(opt_fn(x), ref)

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

    @make_test
    def test_itertools_product_various_iterators(a, b):
        itertools.product(
            [a, b],
            zip([1, 2], [3, 4]),
            map(lambda x: x, [1, 2]),
            filter(lambda x: True, [1, 2]),
        )
        return a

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
    def test_itertools_permutations_various_iterators(a, b):
        itertools.permutations([a, b])
        itertools.permutations(zip([1, 2], [3, 4]))
        itertools.permutations(map(lambda x: x, [1, 2]))
        itertools.permutations(filter(lambda x: True, [1, 2]))
        return a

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

    @parametrize("bounds", ((None,), (0, None), (None, 3), (None, None), (2,)))
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_bytearray_index_none_bounds(self, bounds):
        def fn(x):
            return bytearray(b"abcabc").index(x.item(), *bounds)

        x = torch.tensor(98)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_itertools_tee_zero_does_not_iterate(self):
        def fn():
            return itertools.tee(1, 0)

        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(), fn())

    def test_bin_oct_hex_index(self):
        # bin/oct/hex dispatch through __index__ (CPython PyNumber_ToBase).
        class Indexable:
            def __init__(self, val):
                self.val = val

            def __index__(self):
                return self.val

        def fn(t):
            obj = Indexable(255)
            return t + 1, bin(obj), oct(obj), hex(obj)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(torch.zeros(1))
        res = opt_fn(torch.zeros(1))
        self.assertEqual(res[1:], ("0b11111111", "0o377", "0xff"))
        self.assertEqual(ref[1:], res[1:])

    def test_hex_index_type_error(self):
        # hex on an object without __index__ raises TypeError, like CPython.
        class NoIndex:
            pass

        def fn(t):
            try:
                hex(NoIndex())
                return t + 1
            except TypeError:
                return t - 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(torch.zeros(1)), fn(torch.zeros(1)))

    def test_bin_oct_hex_require_index_not_int(self):
        # oct/hex/bin dispatch through __index__, not __int__: an object with
        # only __int__ must raise TypeError (CPython PyNumber_ToBase).
        class IntNoIndex:
            def __int__(self):
                return 5

        def fn(t):
            results = []
            for f in (bin, oct, hex):
                try:
                    f(IntNoIndex())
                    results.append(1)
                except TypeError:
                    results.append(0)
            return t + 1, tuple(results)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(torch.zeros(1))
        res = opt_fn(torch.zeros(1))
        self.assertEqual(res[1], (0, 0, 0))
        self.assertEqual(ref[1], res[1])

    def test_bin_oct_hex_index_int_subclass(self):
        # For an int subclass (incl. IntEnum/IntFlag members) __index__ is the
        # inherited int slot. hex/oct/bin/operator.index must const-fold to the
        # underlying int rather than re-dispatching into the slot, which would
        # recurse forever (regression for PR #191408).
        class MyInt(int):
            def __new__(cls, v):
                return super().__new__(cls, v)

        class Color(enum.IntEnum):
            RED = 1
            GREEN = 2

        class Perm(enum.IntFlag):
            R = 4
            W = 2

        for obj in (MyInt(10), Color.RED, Color.GREEN, Perm.R | Perm.W):

            def fn(t, obj=obj):
                return t + 1, bin(obj), oct(obj), hex(obj), operator.index(obj)

            torch._dynamo.reset()
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            ref = fn(torch.zeros(1))
            res = opt_fn(torch.zeros(1))
            self.assertEqual(res[1:], ref[1:])
            self.assertEqual(
                res[1:],
                (bin(int(obj)), oct(int(obj)), hex(int(obj)), int(obj)),
            )

    @make_test
    def test_obj_eq(a, b):
        v = a + b
        if MyCls() == None:  # noqa: E711
            return -1
        if MyCls() != None:  # noqa: E711
            v = v.sin()
        if MyCls() == MyCls():
            return -2
        if MyCls() != MyCls():
            return v + 1
        return -3

    @make_test
    def test_cls_eq(a, b):
        v = a + b
        if MyCls == None:  # noqa: E711
            return -1
        if MyCls != None:  # noqa: E711
            v = v.sin()
        if MyCls != MyCls:
            return -2
        if MyCls == MyCls:
            return v + 1
        return -3

    @make_test
    def test_obj_is(a, b):
        v = a + b
        if MyCls() is None:
            return -1
        if MyCls() is not None:
            v = v.sin()
        if MyCls() is MyCls():
            return -2
        if MyCls() is not MyCls():
            return v + 1
        return -3

    @make_test
    def test_cls_is(a, b):
        v = a + b
        if MyCls is None:
            return -1
        if MyCls is not None:
            v = v.sin()
        if MyCls is not MyCls:
            return -2
        if MyCls is MyCls:
            return v + 1
        return -3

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
    def test_itertools_combinations_various_iterators(a, b):
        itertools.combinations([a, b], 1)
        itertools.combinations(zip([1, 2], [3, 4]), 1)
        itertools.combinations(map(lambda x: x, [1, 2]), 1)
        itertools.combinations(filter(lambda x: True, [1, 2]), 1)
        return a

    @make_test
    def test_itertools_combinations_with_replacement(a, b):
        combs = []
        for size in itertools.combinations_with_replacement((1, 2, 3, 4), 2):
            combs.append(torch.ones(size))
        return combs

    if sys.version_info >= (3, 12):

        @make_test
        def test_itertools_batched(a):
            batches = []
            for size in itertools.batched((1, 2, 3, 4, 5), 2):
                batches.append(torch.ones(size))
            return batches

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
    def test_np_iinfo(a):
        max_dim = np.iinfo(np.int16).max
        return a + max_dim

    @make_test
    def test_np_finfo(a):
        min_dim = np.finfo(np.float32).min
        return a + min_dim

    @make_test
    def test_constant1(a, b, c):
        return a - b * c + 1.0

    @make_test
    def test_constant2(a, b, c):
        return a - b * c + 1

    @make_test
    def test_constant3(a):
        b = 1
        c = 2
        d = 3
        return b + c - d + a

    @make_test
    def test_constant4(a, b):
        c = 2
        d = 3
        if c > d:
            return a - b
        return b - a

    @make_test
    def test_cls_hasattr(self, x):
        if hasattr(MyCls, "a"):
            x = x + 1
        if hasattr(MyCls, "b"):
            x = x + 2
        return x

    @make_test
    def test_finfo(a, b):
        if torch.iinfo(torch.int32).bits == 32:
            return torch.finfo(a.dtype).min * b

    @make_test
    def test_globalfn(a, b):
        return sub(a, b)

    @make_test
    def test_viatorch(a, b):
        return torch.sub(a, b)

    @make_test
    def test_viamethod(a, b):
        return a.sub(b)

    @make_test
    def test_indirect1(a, b):
        t = a.sub
        return t(b)

    @make_test
    def test_indirect2(a, b):
        t = a.sub
        args = (b,)
        return t(*args)

    @make_test
    def test_indirect3(a, b):
        t = a.sub
        args = (b,)
        kwargs = {}
        return t(*args, **kwargs)

    @make_test
    def test_methodcall1(a, b, c):
        return constant3(a, b) * c

    @make_test
    def test_methodcall2(a, b):
        return constant3(a=b, b=a) + 1

    @make_test
    def test_methodcall3(a, b):
        return constant3(a, b=1.0) + b

    def test_is_integer(self):
        @torch.compile(backend="eager", fullgraph=True)
        def forward(t, m):
            return 2 * t if m.is_integer() else t

        t = torch.tensor([1])
        self.assertEqual(forward(t, 1.0).item(), 2)
        self.assertEqual(forward(t, 1.5).item(), 1)

    @parametrize(
        "method, num_type",
        (
            ("as_integer_ratio", int),
            ("bit_length", int),
            ("conjugate", int),
            ("as_integer_ratio", float),
            ("conjugate", float),
            ("hex", float),
            ("is_integer", float),
        ),
    )
    def test_number_method(self, method, num_type):
        def forward(t, m):
            return 2 * t if getattr(m, method)() else t

        wrapped = torch.compile(backend="eager", fullgraph=True)(forward)

        for i in (0, 1, 2.5):
            m = num_type(i)
            t = torch.tensor([1])
            actual = wrapped(t, m)
            expected = forward(t, m)
            self.assertEqual(actual, expected)

    @make_test
    def test_device_constant(a):
        return a + torch.ones(1)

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

    def test_size_tuple_add(self):
        def fn():
            size = torch.Size([])
            assert isinstance(size + size, torch.Size)  # noqa: S101
            assert isinstance(size + (), tuple)  # noqa: S101
            assert isinstance(size + (), torch.Size)  # noqa: S101

        fn()
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled_fn()

    @parametrize("dynamic", (False, True))
    @parametrize("reverse", (False, True))
    def test_infer_size_with_size_inputs(self, dynamic, reverse):
        def fn(x, y):
            a, b = (y, x) if reverse else (x, y)
            shape = torch._C._infer_size(a.shape[:-1], b.shape[:-1])
            return shape, torch.ones(shape, device=x.device)

        x = torch.randn(2, 1, 3)
        y = torch.randn(4, 3)

        expected = fn(x, y)
        cnt = torch._dynamo.testing.CompileCounter()
        compiled_fn = torch.compile(fn, backend=cnt, fullgraph=True, dynamic=dynamic)
        actual = compiled_fn(x, y)
        self.assertIsInstance(actual[0], torch.Size)
        self.assertEqual(actual, expected)
        if dynamic:
            x = torch.randn(5, 1, 3)
            y = torch.randn(7, 3)
            self.assertEqual(compiled_fn(x, y), fn(x, y))
        self.assertEqual(cnt.frame_count, 1)

    def test_infer_size_with_negative_one_dynamic_size(self):
        def fn(y):
            shape = torch._C._infer_size(
                torch.Size([-1, 1]), torch.Size([1]) + y.shape[:1]
            )
            return shape, y * shape[0] + shape[1]

        y = torch.randn(3)
        expected = fn(y)
        actual = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)(y)
        self.assertIsInstance(actual[0], torch.Size)
        self.assertEqual(actual[0], torch.Size([-1, 3]))
        self.assertEqual(actual, expected)

    @torch._dynamo.config.patch(specialize_int=True)
    def test_infer_size_with_direct_size_inputs(self):
        def fn(a, b):
            shape = torch._C._infer_size(a, b)
            return shape, torch.ones(shape)

        args = (torch.Size([2, 1]), torch.Size([1, 3]))
        expected = fn(*args)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(*args)
        self.assertIsInstance(actual[0], torch.Size)
        self.assertEqual(actual, expected)

    @parametrize(
        "case,exception_type,expected_message",
        (
            (
                "incompatible_shapes",
                RuntimeError,
                "The size of tensor a (3) must match the size of tensor b (5) "
                "at non-singleton dimension 1",
            ),
            ("first_arg_type", RuntimeError, "expected a torch.Size as argument 1"),
            ("second_arg_type", RuntimeError, "expected a torch.Size as argument 2"),
            ("arity", RuntimeError, "expected exactly 2 arguments"),
            ("kwargs", TypeError, "_infer_size() takes no keyword arguments"),
            ("mixed_overflow", ValueError, "Overflow when unpacking long long"),
            ("constant_overflow", ValueError, "Overflow when unpacking long long"),
        ),
    )
    def test_infer_size_error_parity(self, case, exception_type, expected_message):
        def fn(x):
            try:
                if case == "incompatible_shapes":
                    torch._C._infer_size(torch.Size([2, 3]), torch.Size([4, 5]))
                elif case == "first_arg_type":
                    torch._C._infer_size((1,), x.shape)
                elif case == "second_arg_type":
                    torch._C._infer_size(x.shape, (1,))
                elif case == "arity":
                    torch._C._infer_size(x.shape)
                elif case == "mixed_overflow":
                    torch._C._infer_size(x.shape, torch.Size([2**63, 1]))
                elif case == "constant_overflow":
                    torch._C._infer_size(torch.Size([1]), torch.Size([2**63]))
                else:
                    torch._C._infer_size(a=x.shape, b=x.shape)
            except exception_type as exc:
                return x + 1, str(exc)
            return x, "no error"

        x = torch.randn(2)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)(x)
        self.assertEqual(expected, (x + 1, expected_message))
        self.assertEqual(actual, expected)

    @parametrize("dynamic", (False, True))
    @parametrize("value", (2, True, False))
    def test_infer_size_with_tensor_backed_size(self, dynamic, value):
        def fn(x):
            shape = torch._C._infer_size(torch.Size([x]), torch.Size([1]))
            return shape, x + shape[0]

        x = torch.tensor(value)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True, dynamic=dynamic)(x)
        self.assertIsInstance(actual[0], torch.Size)
        self.assertEqual(actual, expected)

    @parametrize(
        "dtype,shape",
        (
            (torch.float32, ()),
            (torch.complex64, ()),
            (torch.int64, (2,)),
        ),
    )
    def test_infer_size_with_invalid_tensor_backed_size(self, dtype, shape):
        def fn(x):
            try:
                torch._C._infer_size(torch.Size([x]), torch.Size([1]))
            except TypeError as exc:
                return str(exc)
            return "no error"

        x = torch.ones(shape, dtype=dtype)
        expected = "torch.Size() takes an iterable of 'int' (item 0 is 'Tensor')"
        self.assertEqual(fn(x), expected)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)(x),
            expected,
        )

    @parametrize("value", (2**63 - 1, 2**63, 2**64 - 1))
    def test_infer_size_with_uint64_tensor_backed_size(self, value):
        def fn(x):
            try:
                torch._C._infer_size(torch.Size([x]), torch.Size([1]))
            except TypeError as exc:
                return torch.ones(()), str(exc)
            return torch.zeros(()), ""

        x = torch.tensor(value, dtype=torch.uint64)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager")(x)
        self.assertEqual(actual, expected)

    def test_infer_size_with_symbolic_size_overflow(self):
        def fn(x):
            try:
                torch._C._infer_size(torch.Size([x.item() * 2]), torch.Size([1]))
            except ValueError as exc:
                return torch.ones(()), str(exc)
            return torch.zeros(()), ""

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        for value in (2, 2**62, -(2**62) - 1):
            with self.subTest(value=value):
                x = torch.tensor(value, dtype=torch.int64)
                self.assertEqual(compiled_fn(x), fn(x))

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_infer_size_with_unhinted_size(self):
        def fn(x):
            shape = torch._C._infer_size(
                torch.Size([x.nonzero().shape[0]]), torch.Size([1])
            )
            return shape, torch.ones(shape)

        x = torch.tensor([0, 1, 0, 2])
        with self.assertRaisesRegex(
            Unsupported, "Unhinted data-dependent torch.Size element"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_infer_size_symbolic_error(self):
        def fn(x, y):
            shape = torch._C._infer_size(x.shape, y.shape)
            return x + shape[0]

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        with self.assertRaisesRegex(
            RuntimeError, "invalid broadcast shape at dimension 1"
        ):
            compiled_fn(torch.randn(2, 3), torch.randn(2, 5))

    @make_test
    def test_is_in_onnx_export(x, y):
        if torch.onnx.is_in_onnx_export():
            return x - 1
        else:
            return y + 1

    @make_test
    def test_is_fx_tracing(x, y):
        if torch.fx._symbolic_trace.is_fx_tracing():
            return x - 1
        else:
            return y + 1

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
    def test_slice1(a):
        return a[5]

    @make_test
    def test_slice2(a):
        return a[:5]

    @make_test
    def test_slice3(a):
        return a[5:]

    @make_test
    def test_slice4(a):
        return a[2:5]

    @make_test
    def test_slice5(a):
        return a[::2]

    @make_test
    def test_slice6(a):
        return torch.unsqueeze(a, 0)[:, 2:]

    @make_test
    def test_range1(a):
        return torch.tensor(range(a.size(0)))

    @make_test
    def test_range2(x, y):
        r = x + y
        for _ in range(x.size(0) + 2):
            r = r / y
        return r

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
    def test_fn_with_self_set(a, b):
        # avg_pool2d is an odd one with __self__ set
        return F.avg_pool2d(
            torch.unsqueeze(a, 0) * torch.unsqueeze(b, 1), kernel_size=2, padding=1
        )

    @make_test
    def test_return_tuple1(a, b):
        return (a - b, b - a, a, b)

    @make_test
    def test_globalvar(a, b):
        return a - b + d

    @make_test
    def test_globalmodule(x):
        return e(x)

    @make_test
    def test_inline_with_default(a, b, c):
        return func_with_default(a, b) * c

    @make_test
    def test_inner_function(x):
        def fn(x):
            return torch.add(x, x)

        return fn(x)

    @make_test
    def test_transpose_for_scores(x):
        new_x_shape = x.size()[:-1] + (2, 5)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1)

    @make_test
    def test_return_tuple2(x):
        return (torch.add(x, x), x)

    @make_test
    def test_load_global_bool(x):
        if flag:
            return torch.add(x, x)
        else:
            return x

    @make_test
    def test_len_tensor(x):
        z = len(x)
        return torch.add(x, z)

    @make_test
    def test_len_constant_list(x):
        z = len([1, 2, 3])
        return torch.add(x, z)

    @make_test
    def test_len_constant_dict(x):
        z = len({"foo": "bar"})
        return torch.add(x, z)

    @make_test
    def test_dict_copy(x):
        z = dict({"foo": x + 1})
        return z

    @make_test
    def test_dict_keys(x):
        d = {3: x}
        keys = d.keys()
        d[4] = x + 1
        d2 = {3: 2, 4: "aa"}
        return 3 in keys, 4 in keys, 5 in keys, d2.keys() == keys

    @make_test
    def test_dict_values(x):
        d = {3: x}
        values = d.values()
        d[3] = x + 1
        d[4] = x + 2
        return len(values)

    @make_test
    def test_dict_setdefault1(x):
        d = {"a": 1, "b": 2}
        d.setdefault("a", 10)
        if d["a"] == 1:
            return x + 1
        else:
            return x - 1

    @make_test
    def test_dict_setdefault2(x):
        d = {"a": 1, "b": 2}
        d.setdefault("c", 10)
        if d["c"] == 10:
            return x + 1
        else:
            return x - 1

    @make_test
    def test_dict_setdefault3(x):
        d = {"a": 1, "b": 2}
        d.setdefault("c")
        if d["c"] is None:
            return x + 1
        else:
            return x - 1

    @make_test
    def test_dict_update_kwargs(x):
        d = {"a": 2}
        d.update(b=4)
        return x * d["a"] * d["b"]

    @make_test
    def test_defaultdict_setdefault1(x):
        d = collections.defaultdict.fromkeys("a", "b")
        d["a"] = 1
        d["b"] = 2
        d.setdefault("a", 10)
        if d["a"] == 1:
            return x + 1
        else:
            return x - 1

    @make_test
    def test_defaultdict_setdefault2(x):
        d = collections.defaultdict.fromkeys("a", "b")
        d["a"] = 1
        d["b"] = 2
        d.setdefault("c", 10)
        if d["c"] == 10:
            return x + 1
        else:
            return x - 1

    @make_test
    def test_defaultdict_setdefault3(x):
        d = collections.defaultdict.fromkeys("a", "b")
        d["a"] = 1
        d["b"] = 2
        d.setdefault("c")
        if d["c"] is None:
            return x + 1
        else:
            return x - 1

    def test_dict_id_guard(self):
        d1 = collections.OrderedDict({"a": 2})
        d2 = d1

        def fn(x):
            # Iteration forces DictGuardManager
            for k in d1:
                x = x * d1[k] * d2[k]
            return x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    @make_test
    def test_callable_lambda(x):
        if callable(lambda x: True):
            return x + 1
        else:
            return x - 1

    @make_test
    def test_callable_torch(x):
        if callable(torch.abs):
            return x + 1
        else:
            return x - 1

    @make_test
    def test_callable_builtin(x):
        if callable(sum):
            return x + 1
        else:
            return x - 1

    def test_callable_class(self):
        class CallableClass:
            def __call__():
                pass

        class NotCallableClass:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn1(x, arg):
            if callable(arg):
                return x
            return x + 1

        @torch.compile(backend="eager", fullgraph=True)
        def fn2(x, arg):
            if callable(arg):
                return x * 2
            return x + 1

        input = torch.randn(4)

        for f in [fn1, fn2]:
            self.assertEqual(f(input, NotCallableClass()), input + 1)
            self.assertEqual(
                f(input, CallableClass()), input if f is fn1 else input * 2
            )

            # passing tensor and scalars
            self.assertEqual(f(input, 1), input + 1)
            self.assertEqual(f(input, 1.1), input + 1)
            self.assertEqual(f(input, True), input + 1)
            self.assertEqual(f(input, input), input + 1)

    def test_callable_list(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, arg):
            if callable(arg):
                return x
            return x + 1

        input = torch.randn(4)
        self.assertEqual(fn(input, [1, 2, 3]), input + 1)
        self.assertEqual(fn(input, (1, 2, 3)), input + 1)

    def test_pos_only_args_with_same_name_in_star_kwargs(self):
        opt_fn = torch.compile(pos_only_fn, backend="eager", fullgraph=True)
        a = torch.randn(4)
        b = torch.randn(4)
        x = torch.randn(4)
        y = torch.randn(4)
        self.assertEqual(pos_only_fn(a), opt_fn(a))
        self.assertEqual(pos_only_fn(a, a=x), opt_fn(a, a=x))
        self.assertEqual(pos_only_fn(a, b=y), opt_fn(a, b=y))
        self.assertEqual(pos_only_fn(a, b=b, a=x), opt_fn(a, b=b, a=x))
        self.assertEqual(pos_only_fn(a, a=x, b=y), opt_fn(a, a=x, b=y))
        self.assertEqual(pos_only_fn(a, b, a=x, b=y), opt_fn(a, b, a=x, b=y))

    @make_test
    def test_len_constant_misc_iterables(x):
        a = len((1, 2, 3))
        b = len("test str")
        c = a + b
        return torch.add(x, c)

    @make_test
    def test_dict_kwargs(x):
        z = dict(text_embed=x + 1, other=x + 2)
        return z

    @make_test
    def test_ordered_dict_kwargs(x):
        z = collections.OrderedDict(sample=torch.ones(10))
        return z

    @make_test
    def test_custom_dict_kwargs(x):
        z = CustomDictSubclass(sample=torch.ones(10))
        return z

    @make_test
    def test_float(x):
        y = float(1.2)  # noqa: UP018
        y += float("1.2")
        return torch.add(x, y)

    def test_float_or_complex_from_number(self):
        @make_test
        def _float_from_number_impl(x):
            y = float.from_number(10)
            return torch.add(x, y)

        @make_test
        def _complex_from_number_impl(x):
            y = complex.from_number(10)
            return torch.add(x, y)

        if sys.version_info < (3, 14):
            with self.assertRaises(AttributeError):
                _float_from_number_impl(self)
            with self.assertRaises(AttributeError):
                _complex_from_number_impl(self)
        else:
            _float_from_number_impl(self)
            _complex_from_number_impl(self)

    @make_test
    def test_is_floating_point(x):
        y = x + 1
        return torch.is_floating_point(y), torch.is_floating_point(input=y)

    @make_test
    def test_dtype(x):
        if x.dtype == torch.float32:
            return x + 1

    @make_test
    def test_get_default_dtype(x):
        if x.dtype == torch.get_default_dtype():
            return x + 1
        else:
            return x - 1

    @make_test
    def test_get_autocast_gpu_dtype(x):
        dtype = torch.get_autocast_gpu_dtype()
        return x.type(dtype)

    @make_test
    def test_is_any_autocast_enabled(x):
        if torch._C._is_any_autocast_enabled():
            return x + 1
        else:
            return x - 1

    @make_test
    def test_is_checkpoint_valid(x):
        if torch.autograd._is_checkpoint_valid():
            return x + 1
        else:
            return x - 1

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
    def test_promote_types(x):
        if x.dtype == torch.promote_types(torch.int32, torch.float32):
            return x + 1
        else:
            return x - 1

    @make_test
    def test_cublas_allow_tf32(x):
        if torch.backends.cuda.matmul.allow_tf32:
            return x.sin() + 1

        return x.cos() - 1

    @make_test
    def test_get_calculate_correct_fan(x):
        fan_in = torch.nn.init._calculate_correct_fan(x, "fan_in")
        return x + fan_in

    @make_test
    def test_is_complex(x):
        if torch.is_complex(x):
            return x + 1
        else:
            return x - 1

    @make_test
    def test_tensor_is_complex(x):
        if x.is_complex():
            return x + 1
        else:
            return x - 1

    @make_test
    def test_tensor_size(x):
        fn = torch.Tensor.size
        return fn(x + 1)

    @make_test
    def test_tensor_dim(x):
        fn = torch.Tensor.dim
        return fn(x + 1)

    def test_is_inference_recompilation(self):
        def fn(x):
            if x.is_inference():
                return x + 1
            else:
                return x - 1

        with torch.inference_mode():
            x_inference = torch.randn(2, 2)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=False)
        x = torch.randn(2, 2)

        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(cnts.frame_count, 1)

        self.assertEqual(fn(x_inference), opt_fn(x_inference))
        self.assertEqual(cnts.frame_count, 2)  # Recompiles

    def test_is_inference_mode_global_recompilation(self):
        def fn(x):
            if torch.is_inference_mode_enabled():
                return x + 1
            else:
                return x - 1

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=False)

        x = torch.randn(2, 2)

        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(cnts.frame_count, 1)

    @make_test
    def test_get_privateuse1_name(x):
        if torch._C._get_privateuse1_backend_name() == "privateuseone":
            return x + 1
        else:
            return x - 1

    @make_test
    def test_device(x):
        if x.device.type == "cpu":
            return x + 1

    @make_test
    def test_tensor_type(a, b):
        m = a.to(torch.float16)
        return b.type(m.type())

    @make_test
    def test_tensor_type3(a, b):
        m = a.type(torch.HalfTensor)
        return b.type(m.type())

    @make_test
    def test_tensor_type4(a, b):
        m = a.type("torch.HalfTensor")
        return b.type(m.type())

    @make_test
    def test_tensor_element_size(a):
        if a.element_size() > 1:
            return (a + a.element_size(), a - a.element_size())
        return (a - a.element_size(), a + a.element_size())

    @make_test
    def test_ndim(x):
        if x.ndim == 2 and x.ndimension() == 2 and x.dim() == 2:
            return x + 1

    @make_test
    def test_T(x):
        return torch.ones_like(x.T)

    @make_test
    def test_mT(x):
        return torch.ones_like(x.mT)

    @make_test
    def test_is_sparse(x):
        if not x.is_sparse:
            return x + 1

    @make_test
    def test_shape1(x):
        if x.shape[0] == 10:
            return x + 1

    @make_test
    def test_shape2(x):
        if x.size(1) == 10:
            return x + 1

    @make_test
    def test_del(a, b):
        c = a + 1
        d = c + 2
        del c, a
        return b + d

    @make_test
    def test_chunks1(x):
        chunk_size = 5
        assert x.shape[0] % chunk_size == 0  # noqa: S101
        assert x.shape[0] // chunk_size == 2  # noqa: S101
        return x[:chunk_size] - x[chunk_size:]

    @make_test
    def test_import1(x, y):
        import torch
        from torch import sub

        return sub(torch.add(x, y), y)

    @make_test
    def test_isinstance(x):
        results = []
        if isinstance([x], list):
            results.append(x.sin())
        else:
            results.append(x.cos())
        if isinstance([x], tuple):
            results.append(x.sin())
        else:
            results.append(x.cos())
        if isinstance([x], collections.abc.Sequence):
            results.append(x.sin())
        else:
            results.append(x.cos())
        if isinstance([x], typing.Sequence):
            results.append(x.sin())
        else:
            results.append(x.cos())
        if isinstance([x], (tuple, list, typing.Sequence)):
            results.append(x.sin())
        else:
            results.append(x.cos())
        if isinstance([x], list | tuple):
            results.append(x.sin())
        else:
            results.append(x.cos())
        return results

    @make_test
    def test_return_dict(x, y):
        z = [x + y, y, False]
        return {"x": x, "z": z, "a": x, "b": z, "c": x}

    @make_test
    def test_return_dict2(x, y):
        tmp = {"x": x}
        tmp["z"] = [x + y, y]
        tmp["y"] = y
        tmp["z"].append(False)
        return tmp

    @make_test
    def test_funcdef_closure(x, y):
        x = x + y + 1.0

        def inner(z):
            nonlocal x, y
            y = x + z + 20.0
            x = y + z + 10.0

        inner(2.0)
        inner(3.0)

        return x, y

    @make_test
    def test_module_constant(x, y):
        r = x + y
        for _ in range(torch._dynamo.testing.three):
            r = r / y
        return r

    @make_test
    def test_inline_softmax(x, y):
        # This is common in some huggingface models
        return torch.nn.Softmax(dim=-1)(x + y * 2)

    @make_test
    def test_dtype_compare(a, b):
        if a.dtype == torch.float16:
            return a + 10
        if a.dtype == torch.float32:
            return a - b * 32

    @make_test
    def test_build_list_unpack(a, b):
        it1 = (x + 1 for x in (a, b))
        it2 = (x - 1 for x in (a, b))
        return torch.cat([*it1, *it2], dim=-1)

    @make_test
    def test_tensor_len(a, b):
        return a + b + len(a) + b.__len__()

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
    def test_startswith(a, b):
        x = a + b
        if "foobar".startswith("foo") and "test" in constant3.__module__:
            x = x + 1
        return x

    @make_test
    def test_dict_ops(a, b):
        tmp = {"a": a + 1, "b": b + 2}
        assert tmp.get("zzz") is None  # noqa: S101
        v = tmp.pop("b") + tmp.get("a") + tmp.get("missing", 3) + tmp.pop("missing", 4)
        tmp.update({"d": 3})
        tmp["c"] = v + tmp["d"]
        if "c" in tmp and "missing" not in tmp:
            return tmp["c"] - tmp["a"] + len(tmp)

    @make_test
    def test_inline_jit__unwrap_optional(x):
        if torch.jit._unwrap_optional(x) is None:
            return torch.ones(2, 2)
        return x.sin()

    @make_test
    def test_zip_longest(x):
        list1 = [1, 2, 3]
        list2 = ["a", "b"]
        list3 = [True, False, True, False]
        return torch.sin(x + 1), list(
            itertools.zip_longest(list1, list2, list3, fillvalue=None)
        )

    def test_torch_size_as_dict_key(self):
        def fn(x, cached):
            if x.shape not in cached:
                cached[x.shape] = x
            return x + cached[x.shape]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x1 = torch.randn(2, 3)
        x2 = torch.randn(2, 3)
        cached = {}
        ref1 = fn(x1, cached)
        ref2 = fn(x2, cached)
        cached = {}
        res1 = opt_fn(x1, cached)
        res2 = opt_fn(x2, cached)
        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)

    def test_dict_param_keys(self):
        a_param = torch.nn.Parameter(torch.ones([4, 4]))

        def fn(a):
            tmp = {"a": a, a_param: 3}
            return tmp["a"] + tmp[a_param]

        test = make_test(fn)
        test(self)

    def test_dict_mutable_map(self):
        from collections.abc import MutableMapping

        class TensorDict(MutableMapping):
            def __init__(self) -> None:
                self._dict = {}

            def add(self, key, value):
                self._dict[key] = value

            def items(self):
                return self._dict.items()

            def __delitem__(self, key):
                del self._dict[key]

            def __getitem__(self, key):
                return self._dict[key]

            def __iter__(self):
                return iter(self._dict)

            def __len__(self):
                return len(self._dict)

            def __setitem__(self, key, value):
                self._dict[key] = value

        tensor_dict = TensorDict()
        tensor_dict.add("a", torch.ones(4) * 2)

        def fn(x):
            copy_tensordict = dict(tensor_dict)
            return x * copy_tensordict["a"]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)

        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_unpack_mutable_map(self):
        from collections.abc import MutableMapping

        class TensorDict(MutableMapping):
            def __init__(self) -> None:
                self._dict = {}

            def add(self, key, value):
                self._dict[key] = value

            def items(self):
                return self._dict.items()

            def __delitem__(self, key):
                del self._dict[key]

            def __getitem__(self, key):
                return self._dict[key]

            def __iter__(self):
                return iter(self._dict)

            def __len__(self):
                return len(self._dict)

            def __setitem__(self, key, value):
                self._dict[key] = value

        tensor_dict = TensorDict()
        tensor_dict.add("a", torch.ones(4) * 2)

        def gn(x, a=1):
            return x * a

        def fn(x):
            return gn(x, **tensor_dict)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.randn(4)

        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_mutable_mapping_property_setter_nested(self):
        """Test that property setters work correctly on nested MutableMapping objects.

        This tests the fix for a bug where property setters on newly created
        MutableMapping objects would fail when accessing nested objects.
        The issue was that property.__set__ is a slot wrapper (not a Python function),
        so Dynamo wasn't tracing the property setter (fset), causing the setter code
        to run on uninitialized example objects.

        See: https://github.com/pytorch/pytorch/issues/172000
        """
        from collections.abc import MutableMapping

        class Container(MutableMapping):
            def __init__(self, data=None, batch_size=None):
                self._data = data if data is not None else {}
                self._batch_size = batch_size if batch_size is not None else ()
                self._names = None

            def __getitem__(self, key):
                return self._data[key]

            def __setitem__(self, key, value):
                self._data[key] = value

            def __delitem__(self, key):
                del self._data[key]

            def __iter__(self):
                return iter(self._data)

            def __len__(self):
                return len(self._data)

            @property
            def batch_size(self):
                return self._batch_size

            @property
            def names(self):
                return self._names

            @names.setter
            def names(self, value):
                self._set_names(value)

            def _set_names(self, value):
                self._names = value
                for item in self._data.values():
                    if isinstance(item, Container):
                        child_size = len(item.batch_size)
                        item._names = list(value) + [None] * (child_size - len(value))

        # Test that both direct method call and property setter work identically
        @torch.compile(backend="eager", fullgraph=True)
        def using_method(x):
            nested = Container({"b": x}, (3,))
            root = Container({"nested": nested}, (3,))
            root._set_names(["time"])
            return root, x + 1

        @torch.compile(backend="eager", fullgraph=True)
        def using_property_setter(x):
            nested = Container({"b": x}, (3,))
            root = Container({"nested": nested}, (3,))
            root.names = ["time"]
            return root, x + 1

        x = torch.tensor(2.0)

        # Both should work without error
        result_method, _ = using_method(x)
        self.assertEqual(result_method._names, ["time"])
        self.assertEqual(result_method["nested"]._names, ["time"])

        result_property, _ = using_property_setter(x)
        self.assertEqual(result_property._names, ["time"])
        self.assertEqual(result_property["nested"]._names, ["time"])

    def _test_default_dict_helper(self, factory):
        dd = collections.defaultdict(factory)
        param = torch.nn.Parameter(torch.ones([2, 2]))

        def fn(x):
            dd["a"] = x + 1
            dd[param] = 123
            dd["c"] = x * 2
            return dd["b"], dd

        x = torch.randn(10, 10)
        ref = fn(x)
        opt_fn = torch._dynamo.optimize_assert("eager")(fn)
        res = opt_fn(x)

        self.assertTrue(same(ref[0], res[0]))
        self.assertTrue(same(ref[1]["a"], res[1]["a"]))
        self.assertTrue(same(ref[1]["c"], res[1]["c"]))
        self.assertTrue(same(ref[1][param], res[1][param]))

    def test_default_dict_dict(self):
        self._test_default_dict_helper(dict)

    def test_default_dict_list(self):
        self._test_default_dict_helper(list)

    def test_default_dict_tuple(self):
        self._test_default_dict_helper(tuple)

    def test_default_dict_set(self):
        self._test_default_dict_helper(set)

    def test_default_dict_lambda(self):
        self._test_default_dict_helper(lambda: dict())

    def test_default_dict_closure(self):
        def factory():
            return dict()

        self._test_default_dict_helper(factory)

    def test_class_dict(self):
        class A:
            x = 4
            y = 5

            def __init__(self) -> None:
                self.a = 6

        a = A()

        def fn(x):
            if "x" in type(a).__dict__:
                return x + 1
            return x + 2

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_function_dunder_class(self):
        # A function object's __class__ (types.FunctionType) under compile.
        def g(x):
            return x + 1

        def fn(x):
            return g(x), g.__class__

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_instance_dunder_class(self):
        # A user-defined instance's __class__ under compile.
        class A:
            def __init__(self) -> None:
                self.a = 6

        def fn(x):
            return x + 1, A().__class__

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_function_missing_attr_raises(self):
        # A missing attribute on a function must raise a catchable
        # AttributeError, not defer to a GetAttrVariable / graph break.
        def make():
            def g(x):
                return x

            return g

        def fn(x):
            g = make()
            try:
                return x + g.does_not_exist
            except AttributeError:
                return x + 100

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    @parametrize("wrapped", (False, True))
    def test_inspect_signature_skip_function(self, wrapped):
        def fn(x):
            target = torch.fx.Node.__init__
            if wrapped:
                target = torch.no_grad()(target)
            return x + 1, str(inspect.signature(target))

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.ones(1)
        self.assertEqual(fn(x), opt_fn(x))

        with patch.object(
            torch.fx.Node.__init__, "__signature__", inspect.Signature(), create=True
        ):
            self.assertEqual(fn(x), opt_fn(x))

        if wrapped:

            def user_fn(x):
                return x

            def identity_fn(x):
                target = torch.no_grad()(torch.fx.Node.__init__)
                alias = target
                other = torch.no_grad()(torch.fx.Node.__init__)
                user_target = torch.no_grad()(user_fn)
                return x + 1, (
                    target is alias,
                    target.__wrapped__ is torch.fx.Node.__init__,
                    target.__wrapped__ is target,
                    target is target.__wrapped__,
                    target is other,
                    target is user_target,
                    user_target is target,
                )

            opt_identity_fn = torch.compile(
                identity_fn, backend="eager", fullgraph=True
            )
            self.assertEqual(identity_fn(x), opt_identity_fn(x))

    @parametrize(
        "target",
        (
            torch.fx.Node.__init__,
            os.getpid,
            str.join,
            int.__add__,
            dict.__dict__["fromkeys"],
            slice.start,
            int.real,
        ),
        name_fn=lambda target: type(target).__name__,
    )
    def test_skip_function_missing_attr_error(self, target):
        def fn(x):
            try:
                target.__missing_attribute__
            except AttributeError as exc:
                return x + 1, exc.args, exc.name, exc.obj

        x = torch.ones(1)
        expected = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        actual = opt_fn(x)
        self.assertEqual(expected[:3], actual[:3])
        self.assertIs(expected[3], actual[3])

        def replacement():
            pass

        replacement.__missing_attribute__ = 1
        target = replacement
        self.assertIsNone(fn(x))
        self.assertIsNone(opt_fn(x))

    @parametrize(
        "target",
        (torch.fx.Node.__init__, os.getpid, str.join, int.__add__),
        name_fn=lambda target: type(target).__name__,
    )
    def test_wrapped_skip_function_metadata(self, target):
        def fn(x):
            wrapped = torch.no_grad()(target)
            return (
                x + 1,
                wrapped.__qualname__.upper(),
                wrapped.__module__.split("."),
                wrapped.__name__.startswith("__"),
                len(wrapped.__doc__),
            )

        counter = CompileCounterWithBackend("eager")
        fullgraph = hasattr(target, "__module__")
        opt_fn = torch.compile(fn, backend=counter, fullgraph=fullgraph)
        x = torch.ones(1)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(fn(x + 1), opt_fn(x + 1))
        if fullgraph:
            self.assertEqual(counter.frame_count, 1)

    @parametrize(
        "target",
        (torch.fx.Node.__init__, os.getpid, str.join, int.__add__),
        name_fn=lambda target: type(target).__name__,
    )
    def test_wrapped_skip_function_defaultdict(self, target):
        def fn(x):
            wrapped = torch.no_grad()(target)
            try:
                dd = collections.defaultdict(wrapped)
                result = len(dd), dd.default_factory is wrapped
            except TypeError:
                result = "TypeError"
            return x + 1, result

        x = torch.ones(1)
        self.assertEqual(fn(x), torch.compile(fn, backend="eager", fullgraph=True)(x))

    @parametrize("kind", ("function", "method", "nested"))
    def test_context_wrapped_function_families(self, kind):
        def function(x):
            return x.sin(), torch.is_grad_enabled()

        class Object:
            def method(self, x):
                return function(x)

        obj = Object()

        def fn(x):
            target = function
            if kind == "method":
                target = obj.method
            elif kind == "nested":

                def target(x):
                    return function(x)

            wrapped = torch.no_grad()(target)
            return wrapped(x), torch.is_grad_enabled()

        x = torch.ones(1, requires_grad=True)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertFalse(opt_fn(x)[0][0].requires_grad)
        self.assertEqual(fn(x + 1), opt_fn(x + 1))

    def test_wrapped_method_descriptor_call(self):
        target = str.join

        def fn(x):
            value = x + 1
            wrapped = torch.no_grad()(target)
            other = torch.no_grad()(target)
            nested = torch.no_grad()(wrapped)
            result = wrapped("-", ("a", "b"))
            missing = None
            try:
                wrapped.__missing_attribute__
            except AttributeError as exc:
                missing = exc.args, exc.name, exc.obj is wrapped
            try:
                wrapped(1, ())
            except TypeError:
                return (
                    value,
                    result,
                    nested("-", ("a", "b")),
                    missing,
                    torch.is_grad_enabled(),
                    (
                        wrapped.__wrapped__ is target,
                        wrapped is target,
                        wrapped is other,
                        nested.__wrapped__ is wrapped,
                    ),
                )

        x = torch.ones(1, requires_grad=True)
        with patch.object(
            WrappedMethodDescriptorVariable,
            "call_function",
            autospec=True,
            side_effect=WrappedMethodDescriptorVariable.call_function,
        ) as call_function:
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(fn(x), opt_fn(x))
            self.assertEqual(fn(x + 1), opt_fn(x + 1))
        call_function.assert_called()

    @parametrize("consumer", ("dict", "vars", "closure", "instancecheck"))
    def test_wrapped_skip_function_runtime_attributes(self, consumer):
        target = torch.fx.Node.__init__

        class Meta(type):
            def __instancecheck__(cls, obj):
                return obj is target

        class Marker(metaclass=Meta):
            pass

        def fn(x):
            result = x + 1
            wrapped = torch.no_grad()(target)
            if consumer in ("dict", "vars"):
                attributes = wrapped.__dict__ if consumer == "dict" else vars(wrapped)
                return result, len(attributes), "__wrapped__" in attributes
            if consumer == "closure":
                return result, wrapped.__closure__ is target.__closure__
            return result, isinstance(wrapped, Marker)

        counter = CompileCounterWithBackend("eager")
        opt_fn = torch.compile(
            fn, backend=counter, fullgraph=consumer == "instancecheck"
        )
        x = torch.ones(1)
        self.assertEqual(fn(x), opt_fn(x))
        if consumer == "instancecheck":
            self.assertEqual(counter.frame_count, 1)

    def test_wrapped_skip_function_missing_attr_recompile_hint(self):
        target = torch.fx.Node.__init__
        failures = []

        def fn(x):
            wrapped = torch.no_grad()(target)
            try:
                wrapped._dynamo_hint_probe
            except AttributeError:
                pass
            return x + 1

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        x = torch.ones(1)
        self.assertEqual(compiled(x), x + 1)
        with patch.object(target, "_dynamo_hint_probe", 1, create=True):
            self.assertEqual(compiled(x), x + 1)
        self.assertEqual(len(failures), 1)
        self.assertIn("not hasattr(", failures[0])
        self.assertIn("(HINT:", failures[0])
        self.assertIn("missing '_dynamo_hint_probe' attribute", failures[0])
        self.assertIn("wrapper is never called", failures[0])

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_wrapped_skip_function_metadata_in_helper(self):
        def helper(x, target):
            return x + 1 if target.__name__.startswith("__") else x - 1

        def fn(x):
            return helper(x, torch.no_grad()(torch.fx.Node.__init__))

        x = torch.ones(1)
        self.assertEqual(fn(x), torch.compile(fn, backend="eager", fullgraph=True)(x))

    def test_functools_wraps_name(self):
        # https://github.com/pytorch/pytorch/issues/201123
        def deco(func):
            @functools.wraps(func)
            def new_func(x):
                return func(x)

            return new_func

        @deco
        def add_(x):
            return x + 1

        def fn(x, method=add_):
            return x + len(method.__name__) + len(method.__qualname__)

        x = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_default_dict_constr(self):
        param = torch.nn.Parameter(torch.ones([2, 2]))

        def fn(x):
            dd = collections.defaultdict(lambda: dict())
            dd["a"] = x + 1
            dd[param] = 123
            dd["c"] = x * 2
            dd.update({"b": x * 3})
            dd.update([["d", x - 2], ("e", x + 2)])
            dd.update(zip("ab", [x + 3, x + 4]))
            return dd["b"], dd

        x = torch.randn(10, 10)
        ref = fn(x)
        opt_fn = torch._dynamo.optimize_assert("eager")(fn)
        res = opt_fn(x)

        self.assertTrue(same(ref[0], res[0]))
        self.assertTrue(same(ref[1]["a"], res[1]["a"]))
        self.assertTrue(same(ref[1]["b"], res[1]["b"]))
        self.assertTrue(same(ref[1]["c"], res[1]["c"]))
        self.assertTrue(same(ref[1]["d"], res[1]["d"]))
        self.assertTrue(same(ref[1]["e"], res[1]["e"]))
        self.assertTrue(same(ref[1][param], res[1][param]))

    def test_dict_tuple_lazy_guard(self):
        @torch.compile(backend="eager")
        def fn(x, y):
            return torch.sin(x) * y[1]

        fn(torch.randn(3), {1: 1, 2: 2})
        # Changing the value of other key should not causing recompilation
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn(torch.randn(3), {1: 1, 2: 3})

        fn(torch.randn(3), (1, 2, 3))
        # Changing the value of index 0, 2 (not 1) should not cause recompilation
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn(torch.randn(3), (11, 2, 13))

    @make_test
    def test_call_dict1(x):
        d1 = dict()
        d1["x"] = x + 1
        d2 = collections.OrderedDict()
        d2["x"] = x + 2
        return d1["x"] + d2["x"] + 1

    @make_test
    def test_call_dict2(x):
        d1 = dict()
        d1["x"] = x
        d2 = collections.OrderedDict(d1)
        if isinstance(d2, collections.OrderedDict):
            return x + 1
        else:
            return x - 1

    @make_test
    def test_call_dict3(x):
        my_list = [("a", x), ("b", x + 1), ("c", x + 2)]
        d1 = dict(my_list)
        d1["a"] = x + 10
        d2 = collections.OrderedDict(my_list)
        d2["c"] = x + 20
        return d1["a"] + d2["c"] + 1

    @make_test
    def test_call_dict4(x):
        my_list = (("a", x), ("b", x + 1), ("c", x + 2))
        d1 = dict(my_list)
        d1["a"] = x + 10
        d2 = collections.OrderedDict(my_list)
        d2["c"] = x + 20
        return d1["a"] + d2["c"] + 1

    @make_test
    def test_call_dict5(x):
        my_list = iter([("a", x), ("b", x + 1), ("c", x + 2)])
        d1 = dict(my_list)
        d1["a"] = x + 10
        d2 = collections.OrderedDict(my_list)
        d2["c"] = x + 20
        return d1["a"] + d2["c"] + 1

    @make_test
    def test_dict_fromkeys(x, y):
        lst = ["a", "b"]
        d = dict.fromkeys(lst)
        d1 = dict.fromkeys(d, x + 1)
        d2 = collections.defaultdict.fromkeys(iter(d1), x - 2)
        d3 = collections.OrderedDict.fromkeys(tuple(lst), value=y)
        return d1["a"] * d2["b"] + d2["a"] + d1["b"] + d3["a"] + d3["b"] + 1

    @make_test
    def test_dict_copy(x):
        my_list = [("a", x), ("b", x + 1), ("c", x + 2)]
        d1 = dict(my_list)
        d1["a"] = x + 10
        d2 = d1.copy()
        d2["a"] = x - 5
        d2["b"] = x + 3
        d3 = collections.OrderedDict(my_list)
        d3["c"] = x + 20
        d4 = d3.copy()
        d4["c"] = x - 10
        return d1["a"] * d2["a"] + d2["b"] + d3["c"] * d4["c"] + 1

    @make_test
    def test_dict_update(x, y, z):
        d = {"a": x, "b": y}
        d.update({"a": y - 1})
        d.update([("b", z + 1), ["c", z]])
        d.update(zip("ab", [z + 3, y + 2]))

        od = collections.OrderedDict(a=x * 3, b=y + 2)
        od.update({"a": y + 5})
        od.update([["b", z + 6], ("c", z - 7)])
        od.update(zip("ab", [z - 3, x + 2]))
        return d["a"] * od["a"] + od["c"] + d["b"] + od["b"] * d["c"]

    @make_test
    def test_min_max(a, b):
        c = a + b
        a = a.sum()
        b = b.sum()
        a = min(max(a, 0), 1)
        b = max(0, min(1, b))
        return max(a, b) - min(a, b) + c

    @make_test
    def test_symbool_to_int(x):
        # this is roughly the pattern found in einops.unpack()
        if sum(s == -1 for s in x.size()) == 0:
            return x + 1
        else:
            return x - 1

    @make_test
    def test_map_sum(a, b, c, d):
        return sum(map(lambda x: x + 1, [a, b, c, d]))

    @make_test
    def test_sum(a, b, c, d):
        return sum([a, b, c, d])

    @make_test
    def test_sum_with_start_arg(a, b, c, d):
        return sum([b, c, d], a)

    @make_test
    def test_sum_with_start_kwarg(a, b, c, d):
        return sum([b, c, d], start=a)

    @make_test(expected_frame_count=0)
    def test_sum_shortcut():
        return sum([0, 1.0, 2, 3.0])

    @make_test(expected_frame_count=0)
    def test_sum_shortcut_with_start_arg():
        return sum([0, 1.0, 2, 3.0], -10)

    @make_test(expected_frame_count=0)
    def test_sum_shortcut_with_start_kwarg():
        return sum([0, 1.0, 2, 3.0], start=-10)

    @make_test
    def test_reduce(a, b, c, d):
        return functools.reduce(operator.add, [a, b, c, d])

    @make_test
    def test_reduce_with_initial(a, b, c, d):
        return functools.reduce(operator.add, [b, c, d], a)

    @make_test
    def test_reduce_with_single(x):
        return functools.reduce(lambda a, b: (a, b), [x])

    @make_test(expected_frame_count=0)
    def test_reduce_with_single_with_initial(x, y):
        return functools.reduce(lambda a, b: (a, b), [y], x)

    @make_test(expected_frame_count=0)
    def test_reduce_with_none_initial(x):
        return functools.reduce(lambda a, b: (a, b), [x], None)

    @make_test
    def test_tuple_contains(a, b):
        v1 = "a"
        v2 = "b"
        v3 = "c"
        vals1 = (v1, v2, v3)
        vals2 = ("d", "e", "f")
        if "a" in vals1 and "b" not in vals2:
            return a + b
        return a - b

    @make_test
    def test_set_in_frozenset(x):
        var = set("abc")
        other = set([frozenset("abc")])
        if var in other:
            return x + 1
        else:
            return x - 1

    @make_test
    def test_set_update_bytecode(x):
        # This produces bytecode SET_UPDATE since python 3.9
        var = {"apple", "banana", "cherry"}
        if isinstance(var, set):
            return x + 1
        else:
            return x - 1

    @make_test
    def test_set_update_list_with_duplicated_items(x):
        list1 = ["apple", "banana", "apple"]
        list2 = ["orange", "banana"]
        if len({*list1, *list2}) == 3:
            return x + 1
        else:
            return x - 1

    def test_set_keys_view(self):
        from collections.abc import KeysView

        class StringKeys(KeysView):
            def __init__(self, keys):
                self.keys = keys

            def __getitem__(self, key):
                return self.keys.__getitem__(key)

            def __iter__(self):
                yield from self.keys

            def __repr__(self):
                return f"{type(self).__name__}({self.keys})"

            def __len__(self):
                return len(self.keys)

            def __contains__(self, item):
                return self.keys.__contains__(item)

        a = StringKeys([1, 2, 3, 3])

        def fn(x):
            set_a = set(a)
            return len(set_a) * x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.rand(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_constant_set(self):
        s = set([1, 2])

        def fn(x):
            return torch.cos(x) * len(s)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.rand(4)
        self.assertEqual(fn(x), opt_fn(x))

        # This should cause recompilation
        s.add(3)
        self.assertEqual(fn(x), opt_fn(x))

    def test_set_add(self):
        s = set([1, 2])

        def fn(x):
            s.add(3)
            return torch.cos(x) * len(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.rand(4)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(len(s), 3)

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
    def test_dict_sorted(x):
        tmp = {1: "D", 10: "B", 3: "E", 0: "F"}
        return (
            x + 1,
            sorted(tmp),
            sorted(tmp, key=None),
            sorted(tmp, reverse=True),
            sorted(tmp, key=None, reverse=True),
        )

    @make_test
    def test_dict_items_sorted(x):
        tmp = {1: "D", 10: "B", 3: "E", 0: "F"}
        return (
            x + 1,
            # ordered by (key, value) pair
            sorted(tmp.items()),
            sorted(tmp.items(), key=None),
            sorted(tmp.items(), reverse=True),
            sorted(tmp.items(), key=None, reverse=True),
            # ordered by key
            sorted(tmp.items(), key=operator.itemgetter(0)),
            sorted(tmp.items(), key=operator.itemgetter(0), reverse=True),
            # ordered by value
            sorted(tmp.items(), key=operator.itemgetter(1)),
            sorted(tmp.items(), key=operator.itemgetter(1), reverse=True),
        )

    @make_test
    def test_sorted_const_key_non_const_items(x, y):
        tmp = {1: x, 10: x - 1, 3: 2 * x, -1: y + 2, 0: torch.ones(3, 4)}
        return (
            sorted(tmp),
            sorted(tmp.items(), key=operator.itemgetter(0)),
            sorted(tmp.items(), key=operator.itemgetter(0), reverse=True),
        )

    def test_dict_hasattr(self):
        def fn(x):
            if hasattr(x, "to"):
                return x.to("cpu")
            if hasattr(x, "items"):
                return torch.cos(x["a"])
            return x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = dict(a=torch.randn(3))
        self.assertEqual(fn(x), opt_fn(x))

        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_union_type_hasattr(self):
        def fn(x, t):
            return x + 1, hasattr(t, "__name__"), hasattr(t, "__args__")

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        self.assertEqual(fn(x, int | None), opt_fn(x, int | None))

    def test_hasattr_caching_getattr(self):
        # Mirrors tempfile._TemporaryFileWrapper: __getattr__ caches into
        # __dict__, so guards must not call it while they are built.
        class Wrapper:
            def __init__(self):
                self.__dict__["file"] = io.BytesIO()

            def __getattr__(self, name):
                a = getattr(self.__dict__["file"], name)
                setattr(self, name, a)
                return a

        def fn(w, x):
            if hasattr(w, "seek"):
                return x + 1
            return x - 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        w = Wrapper()
        self.assertEqual(opt_fn(w, x), x + 1)
        self.assertIn("seek", w.__dict__)
        self.assertEqual(opt_fn(w, x), x + 1)

        # Found without __getattr__: hasattr must still guard on presence.
        def fn_tag(w, x):
            return x + 1 if hasattr(w, "tag") else x - 1

        opt_fn_tag = torch.compile(fn_tag, backend="eager", fullgraph=True)
        w = Wrapper()
        w.tag = 1
        self.assertEqual(opt_fn_tag(w, x), x + 1)
        del w.tag
        self.assertEqual(opt_fn_tag(w, x), x - 1)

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
    def test_islice_chain(a, b):
        tmp1 = [a + 1, a + 2]
        tmp2 = [a + 3, a + 4]
        a, b = list(itertools.islice(itertools.chain(tmp1, tmp2), 1, 3))
        c = next(itertools.islice(tmp1, 1, None))
        return a - b / c

    @make_test
    def test_slice_eq(a, b):
        tmp1 = [a + 1, b + 2]
        s = slice(1, 2)
        if isinstance(s, slice) and s == slice(None):
            return tmp1[s] * 2
        return tmp1[s] * 3

    @make_test
    def test_namedtuple(a, b):
        mytuple = collections.namedtuple("mytuple", ["x", "y", "xy"])
        tmp = mytuple(a, b, a + b)
        return mytuple(tmp.x, tmp[1], tmp.xy + b)

    @make_test
    def test_namedtuple_defaults(a, b):
        mytuple = collections.namedtuple(
            "mytuple", ["x", "y", "xy"], defaults=(None, 1, None)
        )
        tmp = mytuple(a, xy=b)
        return mytuple(tmp.x, tmp[1], tmp.xy + b)

    @make_test
    def test_namedtuple_replace_1(a, b):
        mytuple = collections.namedtuple("mytuple", ["x", "y"])
        t = mytuple(a, b)
        t._replace(x=b)
        return t.x + t.y

    @make_test
    def test_namedtuple_fields(a, b):
        mytuple = collections.namedtuple("mytuple", ["x", "y"])
        if mytuple._fields == ("x", "y"):
            return a + b
        else:
            return a - b

    class MyNamedTuple(NamedTuple):
        first: torch.Tensor
        second: torch.Tensor

        def add(self) -> torch.Tensor:
            return self.first + self.second

        @staticmethod
        def static_method() -> int:
            return 1

        @classmethod
        def class_method(cls) -> str:
            return cls.__name__

    class MyGenericNamedTuple(NamedTuple, Generic[T]):
        first: T
        second: T

        def add(self) -> T:
            return self.first + self.second

        @staticmethod
        def static_method() -> int:
            return 1

        @classmethod
        def class_method(cls) -> str:
            return cls.__name__

    class MyNamedTupleSubclass(MyNamedTuple):
        pass

    class MyGenericNamedTupleSubclass(MyGenericNamedTuple[T]):
        pass

    @make_test
    def test_namedtuple_user_methods(a, b):
        mytuple = FunctionTests.MyNamedTuple(a, b)
        return mytuple.add(), mytuple.static_method(), mytuple.class_method()

    @make_test
    def test_namedtuple_replace_2(a, b):
        mytuple = FunctionTests.MyNamedTuple(a, b)
        replaced = mytuple._replace(first=b)
        return mytuple.first + mytuple.second + replaced.first + replaced.second

    @make_test
    def test_generic_namedtuple_user_methods(a, b):
        mytuple = FunctionTests.MyGenericNamedTuple(a, b)
        return mytuple.add(), mytuple.static_method(), mytuple.class_method()

    @make_test
    def test_namedtuple_hasattr(a, b):
        mytuple = FunctionTests.MyNamedTuple(a, b)

        def isinstance_namedtuple(obj) -> bool:
            return (
                isinstance(obj, tuple)
                and hasattr(obj, "_asdict")
                and hasattr(obj, "_fields")
            )

        if isinstance_namedtuple(mytuple):
            return a + b
        else:
            return a - b

    @make_test
    def test_namedtuple_equality(a, b):
        mytuple_1 = FunctionTests.MyNamedTuple(a, b)
        mytuple_2 = FunctionTests.MyNamedTuple(a, b)

        if mytuple_1 == mytuple_2:
            return 1.0 + a + b
        else:
            return a + b

    @make_test
    def test_generic_namedtuple_hasattr(a, b):
        mytuple = FunctionTests.MyGenericNamedTuple(a, b)

        def isinstance_namedtuple(obj) -> bool:
            return (
                isinstance(obj, tuple)
                and hasattr(obj, "_asdict")
                and hasattr(obj, "_fields")
            )

        if isinstance_namedtuple(mytuple):
            return a + b
        else:
            return a - b

    @make_test
    def test_namedtuple_subclass(a, b):
        mytuple = FunctionTests.MyNamedTupleSubclass(a, b)
        mytuple.x = a
        mytuple.y = b
        mytuple.z = b
        mytuple.z = a
        return hasattr(mytuple, "x"), mytuple.x + mytuple.y, mytuple.z

    @make_test
    def test_generic_namedtuple_subclass(a, b):
        mytuple = FunctionTests.MyGenericNamedTupleSubclass(a, b)
        mytuple.x = a
        mytuple.y = b
        mytuple.z = b
        mytuple.z = a
        return hasattr(mytuple, "x"), mytuple.x + mytuple.y, mytuple.z

    @make_test
    def test_sourceless_build_method_type(a, b):
        cls = collections.namedtuple("Foo", ["x", "y"])  # sourceless variable

        # The type of `cls._make` is method type
        if callable(getattr(cls, "_make", None)):
            return a + b
        else:
            return a - b

    @make_test
    def test_torch_size_hasattr(x):
        if hasattr(x.shape, "_fields"):
            return x + 1
        else:
            return x - 1

    @make_test
    def test_is_quantized(a, b):
        if not a.is_quantized:
            return a + b

    @make_test
    def test_fstrings1(a, b):
        x = 1.229
        tmp = f"{x:.2f} bar"
        if tmp.startswith("1.23"):
            return a + b

    @make_test
    def test_fstrings2(x):
        tmp = f"{x.shape[0]} bar"
        if tmp.startswith("10"):
            return x + 1

    @make_test
    def test_fstrings3(x):
        tmp = f"{x.__class__.__name__} foo"
        if tmp.startswith("Tensor"):
            return x + 1

    @make_test
    def test_fstrings4(x):
        tmp = f"{x.shape[0]} bar"
        if "10" in tmp:
            return x + 1

    @make_test
    def test_fstrings5(x):
        tmp = f"{x.shape[0]} bar"
        if "10" in (tmp + "haha"):
            return x + 1

    @make_test
    def test_fstrings6(x):
        tmp = f"{x.shape[0] + x.shape[1]}"
        if "20" in tmp:
            return x + 1

    @make_test
    def test_tensor_new_with_size(x):
        y = torch.rand(5, 8)
        z = x.new(y.size())
        assert z.size() == y.size()  # noqa: S101

    @make_test
    def test_tensor_new_with_shape(x):
        y = torch.rand(5, 8)
        z = x.new(y.shape)
        assert z.size() == y.size()  # noqa: S101

    @make_test
    def test_jit_annotate(x):
        y = torch.jit.annotate(Any, x + 1)
        return y + 2

    @make_test
    def test_is_contiguous_memory_format(tensor):
        if torch.jit.is_scripting():
            return None
        elif tensor.is_contiguous(memory_format=torch.contiguous_format):
            return tensor + 1

    def test_is_contiguous_frame_counts(self):
        data = [
            torch.rand(10),
            torch.rand(2, 3, 32, 32),
            torch.rand(2, 3, 32, 32).contiguous(memory_format=torch.channels_last),
            torch.rand(10)[::2],
            torch.rand(12),
            torch.rand(2, 3, 24, 24).contiguous(memory_format=torch.channels_last),
            torch.rand(50)[::2],
            torch.rand(2, 3, 32, 32)[:, :, 2:-2, 3:-3],
        ]
        # dynamo should recompile for all inputs in static shapes mode
        expected_frame_counts_static = [1, 2, 3, 4, 5, 6, 7, 8]
        # dynamo should recompile for items 0, 1, 2, 6 in dynamic shapes mode
        expected_frame_counts_dynamic = [1, 2, 3, 4, 4, 4, 4, 5]
        expected_frame_counts = ifdynstaticdefault(
            expected_frame_counts_static, expected_frame_counts_dynamic
        )
        dynamic = ifdynstaticdefault(False, True)

        def func(x):
            if x.is_contiguous():
                return x + 1
            elif x.is_contiguous(memory_format=torch.channels_last):
                return x + 2
            else:
                return x + 3

        cnt = torch._dynamo.testing.CompileCounter()
        cfunc = torch._dynamo.optimize_assert(cnt, dynamic=dynamic)(func)

        if cnt.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt.frame_count}")
        for i, x in enumerate(data):
            expected = func(x)
            output = cfunc(x)
            self.assertTrue(same(output, expected))
            if cnt.frame_count != expected_frame_counts[i]:
                raise AssertionError(
                    f"Expected frame_count {expected_frame_counts[i]}, got {cnt.frame_count}"
                )

    @make_test
    def test_list_slice_assignment(x):
        m = [1, 2, 3, 4]
        m[1:] = [6] * (len(m) - 1)
        return x + 1

    @make_test
    def test_distributed_is_available(x):
        if torch.distributed.is_available():
            return x + 1
        else:
            return x - 1

    def test_backend_availability_predicates(self):
        def is_mps_available():
            return (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
                and torch.backends.mps.is_built()
            )

        def is_mtia_available():
            return hasattr(torch, "mtia") and torch.mtia.is_available()

        def clear_device_cache_like(x):
            if is_mps_available():
                return x + 1
            elif torch.mps.is_available():
                return x + 2
            elif is_mtia_available():
                return x + 3
            elif torch.cuda.is_available():
                return x + 4
            elif torch.xpu.is_available():
                return x + 5
            elif torch.accelerator.is_available():
                return x + 6
            return x - 1

        x = torch.randn(3)
        opt_fn = torch.compile(clear_device_cache_like, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), clear_device_cache_like(x))

        def top_level_predicates(x):
            if torch.mps.is_available():
                x = x + 7
            else:
                x = x - 7
            if torch.mtia.is_available():
                x = x + 11
            else:
                x = x - 11
            return x

        opt_fn = torch.compile(top_level_predicates, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), top_level_predicates(x))

    def test_backend_mps_is_built(self):
        def fn(x):
            if torch.backends.mps.is_built():
                return x + 1
            return x - 1

        x = torch.randn(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    @unittest.skipIf(
        not torch.distributed.is_available(), "requires distributed package"
    )
    @make_test
    def test_distributed_is_initialized(x):
        if torch.distributed.is_initialized():
            return x + 1
        else:
            return x - 1

    @make_test
    def test_torch_distributions_functions(x):
        normal = torch.distributions.Normal(x, torch.tensor(1))
        independent = torch.distributions.Independent(normal, 1)
        return independent.log_prob(x)

    @make_test
    def test_context_wrapping_nested_functions_no_closure(x):
        @torch.no_grad()
        def augment(x: torch.Tensor) -> torch.Tensor:
            return (x + 1) * 2

        return augment(x)

    @make_test
    def test_match_sequence(a):
        point = (5, 8)
        match point:
            case (0, 0):
                return a
            case (0, y):
                return a - y
            case (x, 0):
                return a + x
            case (x, y):
                return a + x - y

    @make_test
    def test_match_mapping_and_match_keys(x):
        param = {"a": 0.5}
        match param:
            case {"a": param}:
                return x * param
            case {"b": param}:
                return x / param

    # nn.GRU is traced as a DelayGraphBreakVariable, which has no python_type()
    def test_match_mapping_and_sequence_graph_break(self):
        def fn(m, x):
            match m:
                case {"a": _}:
                    return x + 1
                case [_, *_]:
                    return x + 2
                case _:
                    return x - 1

        gru = torch.nn.GRU(4, 4)
        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager")(gru, x), fn(gru, x))

    @parametrize("name, expected", (("ceil", 42), ("floor", 7), ("trunc", 3)))
    def test_math_ceil_floor_trunc_custom_object(self, name, expected):
        class C:
            def __ceil__(self):
                return 42

            def __floor__(self):
                return 7

            def __trunc__(self):
                return 3

        fn = getattr(math, name)

        @torch.compile(backend="eager", fullgraph=True)
        def func(x):
            return x + fn(C())

        x = torch.rand(10)
        self.assertEqual(func(x), x + expected)

    @parametrize("name", ("ceil", "floor", "trunc"))
    def test_math_ceil_floor_trunc_special_lookup(self, name):
        class C:
            def __ceil__(self):
                return 42

            __floor__ = __trunc__ = __ceil__

        obj = C()
        obj.__ceil__ = obj.__floor__ = obj.__trunc__ = lambda: 99
        fn = getattr(math, name)

        @torch.compile(backend="eager", fullgraph=True)
        def func(x):
            return x + fn(obj)

        x = torch.rand(10)
        self.assertEqual(func(x), x + 42)

    def test_math_ceil_floor_float_fallback(self):
        class FloatLike:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                return self.value

        @torch.compile(backend="eager", fullgraph=True)
        def func(x):
            return x + math.ceil(FloatLike(42.5)) + math.floor(FloatLike(41.9))

        x = torch.rand(10)
        self.assertEqual(func(x), x + 43 + 41)

    @parametrize("name", ("ceil", "floor"))
    @parametrize("value", (42, 2**53 + 1))
    def test_math_ceil_floor_index_fallback(self, name, value):
        class IndexLike:
            def __index__(self):
                return value

        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(IndexLike())

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor"))
    @parametrize("base", (int, float))
    def test_math_ceil_floor_conversion_subclass(self, name, base):
        class Number(base):
            def __float__(self):
                return 99.5

            def __ceil__(self):
                return 99

            __floor__ = __ceil__

        value = Number(42.5 if base is float else 42)

        class FloatLike:
            def __float__(self):
                return value

        class IndexLike:
            def __index__(self):
                return value

        obj = FloatLike() if base is float else IndexLike()
        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(obj)

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertWarns(DeprecationWarning):
            expected = func(x)
        self.assertEqual(opt(x), expected)

    @parametrize("name", ("ceil", "floor"))
    @parametrize("protocol", ("float", "index"))
    def test_math_ceil_floor_symbolic_fallback(self, name, protocol):
        class FloatLike:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                return self.value / 2

        class IndexLike:
            def __init__(self, value):
                self.value = value

            def __index__(self):
                return self.value

        cls = FloatLike if protocol == "float" else IndexLike
        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(cls(x.shape[0]))

        x = torch.rand(7)
        opt = torch.compile(func, backend="eager", fullgraph=True, dynamic=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor"))
    @parametrize(
        "protocol,value,error",
        (
            ("float", 1, TypeError),
            ("float", float("inf"), OverflowError),
            ("float", float("nan"), ValueError),
            ("index", 1.5, TypeError),
            ("index", 10**400, OverflowError),
        ),
    )
    # Unspecialized, 10**400 hits sym_float: RuntimeError, not OverflowError.
    @torch._dynamo.config.patch(specialize_int=True)
    def test_math_ceil_floor_invalid_conversion(self, name, protocol, value, error):
        class FloatLike:
            def __float__(self):
                return value

        class IndexLike:
            def __index__(self):
                return value

        obj = FloatLike() if protocol == "float" else IndexLike()
        fn = getattr(math, name)

        def func(x):
            try:
                fn(obj)
            except error as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor"))
    @parametrize("base", (object, str))
    def test_math_ceil_floor_non_numeric(self, name, base):
        class C(base):
            pass

        obj = C("2.5") if base is str else C()
        fn = getattr(math, name)

        def func(x):
            try:
                fn(obj)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor", "trunc"))
    @parametrize("call", ("extra", "keyword", "both"))
    def test_math_ceil_floor_trunc_invalid_arguments(self, name, call):
        class C:
            def __ceil__(self):
                raise AssertionError("special method must not be called")

            __floor__ = __trunc__ = __ceil__

        fn = getattr(math, name)

        def func(x):
            try:
                if call == "keyword":
                    fn(x=C())
                elif call == "both":
                    fn(C(), 0, x=C())
                else:
                    fn(C(), 0)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    def test_math_ceil_floor_trunc_unchanged(self):
        @torch.compile(backend="eager", fullgraph=True)
        def constant(x):
            return x + math.ceil(2.3) + math.floor(-2.3) + math.trunc(-2.3)

        x = torch.rand(10)
        self.assertEqual(constant(x), x + 3 - 3 - 2)

        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def symbolic(t):
            return t.new_zeros(math.ceil(t.shape[0] / 2))

        self.assertEqual(symbolic(torch.ones(7)).shape[0], 4)
        self.assertEqual(symbolic(torch.ones(9)).shape[0], 5)

    @parametrize("name", ("atan2", "copysign", "remainder"))
    def test_math_two_doubles_custom_object(self, name):
        class FloatLike:
            def __float__(self):
                return 2.5

        class IndexLike:
            def __index__(self):
                return 3

        class FloatSubclass(float):
            pass

        fn = getattr(math, name)
        sub_arg = FloatSubclass(1.5)

        def func(x):
            sub = fn(sub_arg, 2.0)
            return x + 1, fn(FloatLike(), 1.0), fn(1.0, IndexLike()), sub

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("atan2", "copysign", "remainder"))
    def test_math_two_doubles_conversion_order(self, name):
        class FloatLike:
            def __float__(self):
                self.converted = True
                return 2.5

        fn = getattr(math, name)

        def func(x, obj):
            try:
                fn("not a number", obj)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        eager_obj, opt_obj = FloatLike(), FloatLike()
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x, opt_obj), func(x, eager_obj))
        self.assertFalse(hasattr(eager_obj, "converted"))
        self.assertFalse(hasattr(opt_obj, "converted"))

    @parametrize("name", ("atan2", "copysign", "remainder"))
    @parametrize("call", ("non_numeric", "one_arg", "three_args", "keyword"))
    def test_math_two_doubles_invalid_arguments(self, name, call):
        class Bad:
            pass

        class C:
            def __float__(self):
                raise AssertionError("__float__ must not be called")

        fn = getattr(math, name)

        def func(x):
            try:
                if call == "non_numeric":
                    fn(Bad(), C())
                elif call == "one_arg":
                    fn(C())
                elif call == "three_args":
                    fn(C(), 1.0, 2.0)
                else:
                    fn(C(), y=1.0)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("atan2", "copysign", "remainder"))
    def test_math_two_doubles_symbolic(self, name):
        class FloatLike:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                return self.value / 2

        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(FloatLike(x.shape[0]), 2.0)

        opt = torch.compile(func, backend="eager", fullgraph=True, dynamic=True)
        for size in (7, 9, 11):
            x = torch.rand(size)
            self.assertEqual(opt(x), func(x))

    def test_math_remainder_domain_error(self):
        class FloatLike:
            def __float__(self):
                return 1.0

        def func(x):
            try:
                math.remainder(FloatLike(), 0.0)
            except ValueError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    def test_math_radians(self):
        def func(x, a):
            return x + math.radians(a)

        cnt = torch._dynamo.testing.CompileCounter()
        cfunc = torch._dynamo.optimize_assert(cnt)(func)

        if cnt.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt.frame_count}")
        x = torch.rand(10)
        expected = func(x, 12)
        output = cfunc(x, 12)
        self.assertTrue(same(output, expected))
        if cnt.frame_count != 1:
            raise AssertionError(f"Expected frame_count 1, got {cnt.frame_count}")

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_non_constant(self):
        class Seq:
            def __init__(self, n):
                self.i = 0
                self.n = n

            def __iter__(self):
                return self

            def __next__(self):
                if self.i == self.n:
                    raise StopIteration
                self.i += 1
                return self.i

        class Num:
            def __init__(self, v):
                self.v = v

            def __mul__(self, other):
                return Num(self.v * other.v)

            def __add__(self, other):
                return Num(self.v + other.v)

            def __radd__(self, other):
                return Num(other + self.v)

            def __eq__(self, other):
                return isinstance(other, Num) and self.v == other.v

        def func(x):
            nums = [Num(1), Num(2)]
            return (
                x + 1,
                math.sumprod(nums, nums),
                math.sumprod((i for i in range(4)), [1, 2, 3, 4]),
                math.sumprod(Seq(3), Seq(3)),
            )

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_float_iterables(self):
        # Plain float summation gives 0.0 here; CPython's sumprod gives 1.0.
        vals = [1e20, 1.0, -1e20]

        def func(x):
            return (
                x + 1,
                math.sumprod((v for v in vals), [1.0, 1.0, 1.0]),
                math.sumprod(iter(vals), (1, 1, 1)),
                math.sumprod(map(float, vals), iter([1.0, 1.0, 1.0])),
                math.sumprod([0.1] * 10, (v for v in [0.1] * 10)),
            )

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        expected = func(x)
        actual = opt(x)
        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1:], expected[1:], atol=0, rtol=0)

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_tensor_elements(self):
        def func(x):
            return math.sumprod([x.sum(), x.mean()], (v for v in [2.0, 3.0]))

        cnt = torch._dynamo.testing.CompileCounter()
        opt = torch.compile(func, backend=cnt, fullgraph=True)
        x = torch.rand(10)
        self.assertEqual(opt(x), func(x))
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_mixed_constant_and_tensor(self):
        # Documented divergence, same as the sum polyfill in polyfills/builtins.py:
        # a list with any non-constant element is accumulated plainly, so the
        # float constants lose CPython's extended precision (eager gives 1.0 for
        # them, compiled gives 0.0).
        def func(x):
            return math.sumprod([1e20, 1.0, -1e20, x.sum()], [1, 1, 1, 1])

        cnt = torch._dynamo.testing.CompileCounter()
        opt = torch.compile(func, backend=cnt, fullgraph=True)
        x = torch.rand(10)
        self.assertEqual(func(x), x.sum() + 1.0)
        self.assertEqual(opt(x), x.sum())
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    @parametrize("call", ("uneven", "raising_mul", "keyword"))
    def test_math_sumprod_errors(self, call):
        class BadMul:
            def __mul__(self, other):
                raise RuntimeError("bad mul")

        def func(x):
            try:
                if call == "uneven":
                    math.sumprod((i for i in range(3)), [1, 2])
                elif call == "raising_mul":
                    math.sumprod([BadMul()], [1])
                else:
                    math.sumprod(p=(i for i in range(3)), q=[1, 2, 3])
            except (ValueError, RuntimeError, TypeError) as exc:
                return x + 1, type(exc), str(exc)
            return x - 1, None, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @unittest.skipIf(sys.version_info < (3, 13), "math.fma introduced in python 3.13")
    def test_math_fma(self):
        def fma_func(a, b, c):
            return math.fma(a, b, c)

        # Test with scalar constants (constant folding path)
        cnt = torch._dynamo.testing.CompileCounter()
        cfma_scalars = torch._dynamo.optimize_assert(cnt)(fma_func)

        if cnt.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt.frame_count}")
        expected = fma_func(2.0, 3.0, 4.0)
        output = cfma_scalars(2.0, 3.0, 4.0)
        self.assertEqual(output, expected)
        if cnt.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt.frame_count}")

        # Test with tensors (Inductor path)
        cnt2 = torch._dynamo.testing.CompileCounter()
        cfma_tensors = torch._dynamo.optimize_assert(cnt2)(fma_func)

        if cnt2.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt2.frame_count}")
        x = torch.tensor(2.0)
        y = torch.tensor(3.0)
        z = torch.tensor(4.0)
        expected_tensors = x * y + z
        output_tensors = cfma_tensors(x, y, z)
        torch.testing.assert_close(output_tensors, expected_tensors)
        if cnt2.frame_count != 1:
            raise AssertionError(f"Expected frame_count 1, got {cnt2.frame_count}")

    @parametrize(
        "name",
        (
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atan",
            "atanh",
            "cos",
            "cosh",
            "exp",
            "isclose",
            "isfinite",
            "isinf",
            "isnan",
            "log",
            "log10",
            "phase",
            "polar",
            "rect",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
        ),
        name_fn=lambda name: name,
    )
    def test_cmath_constant_fold(self, name):
        args = {
            "acos": (0.3 + 0.4j,),
            "acosh": (0.3 + 0.4j,),
            "asin": (0.3 + 0.4j,),
            "asinh": (0.3 + 0.4j,),
            "atan": (0.3 + 0.4j,),
            "atanh": (0.3 + 0.4j,),
            "cos": (0.3 + 0.4j,),
            "cosh": (0.3 + 0.4j,),
            "exp": (0.3 + 0.4j,),
            "isclose": (0.3 + 0.4j, 0.3 + 0.4j),
            "isfinite": (0.3 + 0.4j,),
            "isinf": (0.3 + 0.4j,),
            "isnan": (0.3 + 0.4j,),
            "log": (0.3 + 0.4j,),
            "log10": (0.3 + 0.4j,),
            "phase": (0.3 + 0.4j,),
            "polar": (0.3 + 0.4j,),
            "rect": (1.0, 0.5),
            "sin": (0.3 + 0.4j,),
            "sinh": (0.3 + 0.4j,),
            "sqrt": (0.3 + 0.4j,),
            "tan": (0.3 + 0.4j,),
            "tanh": (0.3 + 0.4j,),
        }[name]
        fn = getattr(cmath, name)

        def call():
            return fn(*args)

        torch._dynamo.reset()
        cnt = torch._dynamo.testing.CompileCounter()
        opt_call = torch._dynamo.optimize_assert(cnt)(call)
        expected = fn(*args)
        actual = opt_call()
        self.assertEqual(actual, expected)
        self.assertEqual(cnt.frame_count, 0)

    @make_test
    def test_numpy_meshgrid(x, y):
        r1, r2 = np.meshgrid(x.numpy(), y.numpy())
        return torch.from_numpy(r1), torch.from_numpy(r2)

    @make_test
    def test_torch_from_numpy(x):
        a = x.numpy()
        b = torch.from_numpy(a)
        if b.size(0) == 1:
            return torch.tensor(True)
        else:
            return torch.tensor(False)

    @make_test
    def test_numpy_size(x):
        a = x.numpy()
        return a.size

    @make_test
    def test_numpy_attributes(x):
        a = x.numpy()
        return (
            a.itemsize,
            a.strides,
            a.shape,
            a.ndim,
            a.size,
            torch.from_numpy(a.T),
            torch.from_numpy(a.real),
            torch.from_numpy(a.imag),
        )

    @make_test
    def test_mean_sum_np(x: torch.Tensor):
        x_mean = np.mean(x.numpy(), 1)
        x_sum = np.sum(x_mean)
        x_sum_array = np.asarray(x_sum)
        return torch.from_numpy(x_sum_array)

    @make_test
    def test_return_numpy_ndarray(x):
        a = x.numpy()
        return a.T

    @make_test
    def test_return_multiple_numpy_ndarray(x):
        a = x.numpy()
        return a.T, a.imag, a.real

    @make_test
    def test_ndarray_method(x):
        a = x.numpy()
        return a.copy()

    @make_test
    def test_ndarray_transpose(x):
        a = x.numpy()
        return a.transpose(0, 1)

    @make_test
    def test_ndarray_reshape(x):
        a = x.numpy()
        return a.reshape([1, a.size])

    @make_test
    def test_ndarray_methods_returning_scalar(x):
        a = x.numpy()
        return a.max(axis=0), a.all(axis=0)

    @make_test
    def test_ndarray_builtin_functions(x):
        a = x.numpy()
        return a + a, a - a

    @make_test
    def test_numpy_dtype_argument_to_function(x):
        return np.ones_like(x, dtype=np.float64)

    @make_test
    def test_numpy_dtype_call_in_function(x):
        dt = np.dtype("float")
        return np.full_like(x, 2.4, dtype=dt)

    @make_test
    def test_numpy_linalg(x):
        return np.linalg.norm(x.numpy(), axis=0)

    @make_test
    def test_numpy_fft(x):
        return np.fft.fftshift(x.numpy())

    @make_test
    def test_numpy_random():
        x = np.random.randn(2, 2)
        return x - x

    @make_test
    def test_partials_torch_op_kwarg(x):
        par_mul = functools.partial(torch.mul, other=torch.ones(10, 10))
        return par_mul(x)

    @make_test
    def test_partials_torch_op_arg(x):
        par_mul = functools.partial(torch.mul, torch.ones(10, 10))
        return par_mul(x)

    @make_test
    def test_partials_udf_arg(x):
        par_mul = functools.partial(udf_mul, torch.ones(10, 10))
        return par_mul(x)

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

    @make_test
    def test_is(x, y):
        exc = ValueError("abcd")
        try:
            raise exc
        except Exception as e:
            assert e is exc  # noqa: S101
            return x + y

    @make_test
    def test_is_not(x, y):
        exc = ValueError("abcd")
        exc1 = TypeError("abc")
        try:
            raise exc
        except Exception as e:
            assert e is not exc1  # noqa: S101
            return x + y

    @make_test
    def test_are_functorch_transforms_active(x):
        if torch._C._are_functorch_transforms_active():
            return x + 1
        else:
            return x - 1

    @make_test
    def test_partials_udf_kwarg(x):
        par_mul = functools.partial(udf_mul, y=torch.ones(10, 10))
        return par_mul(x)

    @make_test
    def test_partials_udf_kwarg_module(x, y):
        par_mod = functools.partial(udf_module, mod=SmallNN())
        return par_mod(x=x, y=y)

    @make_test
    def test_partials_udf_kwarg_method(x, y):
        par_mod = functools.partial(udf_module, mod=SmallNN().forward)
        return par_mod(x=x, y=y)

    @make_test
    def test_partials_lambda(x):
        multiply = lambda x, y: x * y
        triple = functools.partial(multiply, y=3)
        return triple(x)

    @unittest.skipUnless(torch.distributed.is_available(), "requires torch.distributed")
    @make_test
    def test_flat_param_same_storage_size(x, y):
        import torch.distributed.fsdp._flat_param as flat_param

        if flat_param._same_storage_size(x, 100):
            x = x + 1
        else:
            x = x - 1
        if flat_param._same_storage_size(y, 123):
            y = y + 1
        else:
            y = y - 1
        return x, y

    @parametrize(
        "attr",
        (
            # True
            "__subclasshook__",
            "__lt__",
            "__hash__",
            "__ge__",
            "__le__",
            "__gt__",
            # __dict__ graph breaks: test_functools_partial_nested_vars_not_flattened
            "__getattribute__",
            "__setattr__",
            "__doc__",
            "__repr__",
            "__dir__",
            "__init__",
            "__new__",
            "__class__",
            "__eq__",
            "__delattr__",
            "__reduce__",
            "__module__",
            "__format__",
            "__str__",
            "__sizeof__",
            "__ne__",
            "__call__",
            "__reduce_ex__",
            "__init_subclass__",
            "args",
            "keywords",
            "func",
            # False
            "__code__",
            "__kwdefaults__",
            "__defaults__",
            "__name__",
            "__annotations__",
            "__get__",
            "__builtins__",
            "__qualname__",
            "__globals__",
            "__closure__",
        ),
    )
    def test_partials_hasattr(self, attr):
        def fn(t):
            f = lambda x, y: torch.sin(x) + torch.cos(y)
            p = functools.partial(f, y=t)
            if hasattr(p, attr):
                return p(t)
            else:
                return torch.zeros_like(t)

        t = torch.randn(3, 4)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fullgraph=True, backend=counter)(fn)
        self.assertEqual(opt_fn(t), fn(t))
        self.assertGreater(counter.frame_count, 0)

    @unittest.expectedFailure
    def test_partials_hasattr_set_attr(self):
        def fn(t):
            f = lambda x, y: torch.sin(x) + torch.cos(y)
            p = functools.partial(f, y=t)
            p.__name__ = "test"
            if hasattr(p, "__name__"):
                return p(t)
            else:
                return torch.zeros_like(t)

        t = torch.randn(3, 4)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fullgraph=True, backend=counter)(fn)
        self.assertEqual(opt_fn(t), fn(t))

    def test_filter(self):
        def fn(inputs):
            out = inputs[0]
            for inp in filter(lambda x: (x.requires_grad), inputs):
                out = out * inp
            return out

        input1 = torch.arange(2, dtype=torch.bfloat16)
        input2 = torch.arange(2, dtype=torch.bfloat16).requires_grad_(True)
        inputs = [input1, input2]

        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        self.assertEqual(opt_fn(inputs), fn(inputs))

    def test_filter_fallback(self):
        def fn(inputs):
            out = inputs[0]
            for inp in filter(lambda x: x[0] == 1, inputs):
                out = out * inp
            return out

        input1 = torch.ones(2, dtype=torch.bfloat16)
        input2 = torch.arange(2, dtype=torch.bfloat16)
        inputs = [input1, input2]

        opt_fn = torch.compile(backend="eager")(fn)
        self.assertEqual(opt_fn(inputs), fn(inputs))

        torch._dynamo.reset()

        with self.assertRaises(torch._dynamo.exc.Unsupported):
            opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
            opt_fn(inputs)

    def test_filter_infinite_iterator(self):
        def fn(x):
            x = x + 1
            return (
                x,
                list(zip(range(3), filter(lambda y: y < 10, itertools.count()))),
                list(zip(range(10, 12), filter(lambda y: y > 10, itertools.count()))),
            )

        inputs = torch.ones(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertTupleEqual(opt_fn(inputs), fn(inputs))

    def test_filter_reconstruct(self):
        def fn(a):
            return filter(lambda x: x[0] + x[1] < 10, zip([1, 2, 3], [1, 2, 3])), a + 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        m = opt_fn(torch.ones(3, 3))[0]
        n = fn(torch.ones(3, 3))[0]
        self.assertIsInstance(m, filter)
        self.assertEqual(list(m), list(n))

    def test_filter_graph_break_reconstruct(self):
        def fn(x, y):
            if x.sum() > 0:
                return x + y
            return x * y

        backend = EagerAndRecordGraphs()
        cnts = CompileCounterWithBackend(backend)
        opt_fn = torch.compile(fn, backend=cnts)
        a = torch.zeros(3)
        b = torch.ones(3)
        self.assertEqual(opt_fn(a, b), fn(a, b))

        if torch._dynamo.config.assume_static_by_default:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3]"):
        l_x_ = L_x_

        sum_1: "f32[]" = l_x_.sum();  l_x_ = None
        gt: "b8[]" = sum_1 > 0;  sum_1 = None
        return (gt,)
""",
            )
        else:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[s77]", s77: "Sym(s77)"):
        l_x_ = L_x_

        sum_1: "f32[]" = l_x_.sum();  l_x_ = None
        gt: "b8[]" = sum_1 > 0;  sum_1 = None
        return (gt,)
""",
            )

    def test_filter_with_graph_break(self):
        def f(a):
            a += 1

            def g(x):
                nonlocal a
                a += 1
                return x > 0

            m = filter(g, [1, 2, 3, 4, 5])
            a += next(m)  # won't graph break
            torch._dynamo.graph_break()
            a += next(m)  # will graph break
            return a

        cnts = torch._dynamo.testing.CompileCounter()
        opt_f = torch.compile(f, backend=cnts)
        self.assertEqual(f(torch.ones(3, 3)), opt_f(torch.ones(3, 3)))
        self.assertEqual(cnts.frame_count, 3)

    @make_test
    def test_getattr(x):
        def fn(y):
            return y + 1

        try:
            _exit = type(fn).__exit__
        except AttributeError:
            return x.sin()
        else:
            return x.cos()

    def test_getattr_metaclass(self):
        class Meta(type):
            def __getattr__(cls, name):
                return len(name)

        class C(metaclass=Meta):
            attr = 123

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            return t + C.attr + C.dynamic_attr

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, t + 123 + 12)

    @parametrize("disallowed", [False, True])
    def test_getattr_metaclass_respects_disallow_in_graph(self, disallowed):
        class Meta(type):
            def __getattr__(cls, name):
                if name == "dynamic_attr":
                    return len(name)
                raise AttributeError(name)

        class C(metaclass=Meta):
            pass

        callback = Meta.__getattr__
        if disallowed:
            self.addCleanup(
                lambda: trace_rules._allowed_callable_ids.remove(id(callback))
            )
            self.addCleanup(
                lambda: trace_rules._disallowed_callable_ids.remove(id(callback))
            )
            torch.compiler.allow_in_graph(callback)
            torch._dynamo.disallow_in_graph(callback)

        def fn(x):
            y = x.sin()
            # A tensor default avoids getattr's all-constant eager fallback.
            return y + getattr(C, "dynamic_attr", x)

        x = torch.ones(2)
        strict_counter = torch._dynamo.testing.CompileCounter()
        strict_fn = torch.compile(fn, backend=strict_counter, fullgraph=True)
        if disallowed:
            with self.assertRaisesRegex(Unsupported, "marked as skipped"):
                strict_fn(x)
            self.assertEqual(strict_counter.frame_count, 0)
        else:
            self.assertEqual(strict_fn(x), fn(x))
            self.assertEqual(strict_counter.frame_count, 1)

        counter = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=counter)(x), fn(x))
        self.assertEqual(counter.frame_count, 2 if disallowed else 1)

    def test_two_point_iter(self):
        def fn(x, y):
            it = map(lambda n: n + 1, range(6))
            for i in it:
                x = x + i
                y = y + next(it)
            return x, y

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(3)
        y = torch.ones(3)
        self.assertEqual(fn(x, y), opt_fn(x, y))

    # Test dict_keys passed along with the corresponding dict object
    def test_dict_key_set1(self):
        d = {"a": 1, "b": 2}

        def fn(x, d, keys):
            if "c" in keys:
                return x + d["c"]
            else:
                return x + 1

        x = torch.zeros(2, 3)
        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        self.assertEqual(opt_fn(x, d, d.keys()), fn(x, d, d.keys()))

        d.update({"c": 3})
        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        self.assertEqual(opt_fn(x, d, d.keys()), fn(x, d, d.keys()))

    # Test only dict_keys passed into the compiled region
    def test_dict_key_set2(self):
        d = {"a": 1, "b": 2}

        def fn(x, keys):
            if "c" in keys:
                return x - 1
            else:
                return x + 1

        x = torch.zeros(2, 3)
        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        self.assertEqual(opt_fn(x, d.keys()), fn(x, d.keys()))

        d.update({"c": 3})
        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        self.assertEqual(opt_fn(x, d.keys()), fn(x, d.keys()))

    def test_dict_key_set3(self):
        a = {
            "domains": {
                "d1": {"attr": 1},
                "d2": {"attr": 2},
            }
        }
        b = a["domains"].keys()

        def fn(x, a, b):
            for e in b:
                x += a["domains"][e]["attr"]
            return x

        x = torch.ones(2, 3)
        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        self.assertEqual(opt_fn(x, a, b), fn(x, a, b))

        a["domains"].update({"d3": {"attr": 3}})
        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        self.assertEqual(opt_fn(x, a, b), fn(x, a, b))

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

    def test_pow_int(self):
        def fn(a, b):
            return torch.pow(a, b)

        x = torch.ones(2, 2)
        opt_fn = torch.compile(fullgraph=True, backend="eager", dynamic=True)(fn)
        self.assertEqual(opt_fn(x, 2), fn(x, 2))

    def test_tensor_size_indexed_by_symint(self):
        def fn(x, y):
            index = x.shape[-1]
            return x + y.shape[index]

        x = torch.rand(10, 2)
        y = torch.rand(10, 8, 6)
        opt_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        self.assertEqual(opt_fn(x, y), fn(x, y))

    def test_partials_as_input_partials_lambda(self):
        def fn(f0, f1, x):
            return f0(x) * f1(x)

        multiply = lambda x, y: x * y
        lambda0 = functools.partial(multiply, y=3)
        lambda1 = functools.partial(multiply, y=2)

        cnts = torch._dynamo.testing.CompileCounter()
        torch.compile(fn, backend=cnts, fullgraph=True)(
            lambda0, lambda1, torch.randn(2, 2)
        )
        self.assertEqual(cnts.frame_count, 1)

    def test_partials_as_input_partials_mod(self):
        def fn(f0, f1, x):
            return f0(x) * f1(x)

        lambda0 = functools.partial(SmallNN(), y=torch.randn(2, 2))
        lambda1 = functools.partial(SmallNN(), y=torch.randn(2, 2))

        cnts = torch._dynamo.testing.CompileCounter()
        x = torch.randn(2, 2)
        dynamo_result = torch.compile(fn, backend=cnts, fullgraph=True)(
            lambda0, lambda1, x
        )
        self.assertEqual(cnts.frame_count, 1)

        eager_result = fn(lambda0, lambda1, x)
        self.assertEqual(eager_result, dynamo_result)

    def test_partials_as_input_UDF(self):
        def fn(f0, f1, x):
            return f0(x) * f1(x)

        lambda0 = functools.partial(udf_mul, y=torch.randn(2, 2))
        lambda1 = functools.partial(udf_mul, y=torch.randn(2, 2))

        cnts = torch._dynamo.testing.CompileCounter()
        x = torch.randn(2, 2)
        dynamo_result = torch.compile(fn, backend=cnts, fullgraph=True)(
            lambda0, lambda1, x
        )
        self.assertEqual(cnts.frame_count, 1)

        eager_result = fn(lambda0, lambda1, x)
        self.assertEqual(eager_result, dynamo_result)

    def test_partials_graph_break_reconstruct(self):
        def fn(udf_mul_0, udf_mul_1, x):
            lambda0 = functools.partial(udf_mul_0, y=x)
            lambda1 = functools.partial(udf_mul_1, y=x)

            print("break")
            return torch.mul(lambda0(x), lambda1(x))

        backend = EagerAndRecordGraphs()
        cnts = CompileCounterWithBackend(backend)
        x = torch.randn(2, 2)
        dynamo_result = torch.compile(fn, backend=cnts)(udf_mul, udf_mul, x)

        eager_result = fn(udf_mul, udf_mul, x)
        self.assertEqual(eager_result, dynamo_result)
        if torch._dynamo.config.assume_static_by_default:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_lambda0_keywords_y_: "f32[2, 2]"):
        l_lambda0_keywords_y_ = L_lambda0_keywords_y_

        mul: "f32[2, 2]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_
        mul_1: "f32[2, 2]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_;  l_lambda0_keywords_y_ = None

        mul_2: "f32[2, 2]" = torch.mul(mul, mul_1);  mul = mul_1 = None
        return (mul_2,)
""",
            )
        else:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_lambda0_keywords_y_: "f32[s9, s9]", s9: "Sym(s9)"):
        l_lambda0_keywords_y_ = L_lambda0_keywords_y_

        mul: "f32[s9, s9]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_
        mul_1: "f32[s9, s9]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_;  l_lambda0_keywords_y_ = None

        mul_2: "f32[s9, s9]" = torch.mul(mul, mul_1);  mul = mul_1 = None
        return (mul_2,)
""",
            )

    def test_partials_graph_break_reconstruct_mix(self):
        def fn(udf_mul_0, udf_add_1, x):
            lambda0 = functools.partial(udf_mul_0, y=x)
            lambda1 = functools.partial(udf_add_1, x)

            print("break")
            return torch.mul(lambda0(x), lambda1(x))

        backend = EagerAndRecordGraphs()
        cnts = CompileCounterWithBackend(backend)
        x = torch.randn(2, 2)
        dynamo_result = torch.compile(fn, backend=cnts)(udf_mul, udf_add, x)

        eager_result = fn(udf_mul, udf_add, x)
        self.assertEqual(eager_result, dynamo_result)
        if torch._dynamo.config.assume_static_by_default:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_lambda0_keywords_y_: "f32[2, 2]"):
        l_lambda0_keywords_y_ = L_lambda0_keywords_y_

        add: "f32[2, 2]" = l_lambda0_keywords_y_ + l_lambda0_keywords_y_

        mul: "f32[2, 2]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_;  l_lambda0_keywords_y_ = None

        mul_1: "f32[2, 2]" = torch.mul(mul, add);  mul = add = None
        return (mul_1,)
""",
            )
        else:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_lambda0_keywords_y_: "f32[s9, s9]", s9: "Sym(s9)"):
        l_lambda0_keywords_y_ = L_lambda0_keywords_y_

        add: "f32[s9, s9]" = l_lambda0_keywords_y_ + l_lambda0_keywords_y_

        mul: "f32[s9, s9]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_;  l_lambda0_keywords_y_ = None

        mul_1: "f32[s9, s9]" = torch.mul(mul, add);  mul = add = None
        return (mul_1,)
""",
            )

    def test_partials_graph_break_reconstruct_mix_no_source(self):
        def fn(udf_mul_0, x):
            udf_add_1 = lambda x, y: x + y

            lambda0 = functools.partial(udf_mul_0, y=x)
            lambda1 = functools.partial(udf_add_1, x)

            print("break")
            return torch.mul(lambda0(x), lambda1(x))

        backend = EagerAndRecordGraphs()
        cnts = CompileCounterWithBackend(backend)
        x = torch.randn(2, 2)
        dynamo_result = torch.compile(fn, backend=cnts)(udf_mul, x)

        eager_result = fn(udf_mul, x)
        self.assertEqual(eager_result, dynamo_result)
        if torch._dynamo.config.assume_static_by_default:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_lambda0_keywords_y_: "f32[2, 2]"):
        l_lambda0_keywords_y_ = L_lambda0_keywords_y_

        add: "f32[2, 2]" = l_lambda0_keywords_y_ + l_lambda0_keywords_y_

        mul: "f32[2, 2]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_;  l_lambda0_keywords_y_ = None

        mul_1: "f32[2, 2]" = torch.mul(mul, add);  mul = add = None
        return (mul_1,)
""",
            )
        else:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_lambda0_keywords_y_: "f32[s9, s9]", s9: "Sym(s9)"):
        l_lambda0_keywords_y_ = L_lambda0_keywords_y_

        add: "f32[s9, s9]" = l_lambda0_keywords_y_ + l_lambda0_keywords_y_

        mul: "f32[s9, s9]" = l_lambda0_keywords_y_ * l_lambda0_keywords_y_;  l_lambda0_keywords_y_ = None

        mul_1: "f32[s9, s9]" = torch.mul(mul, add);  mul = add = None
        return (mul_1,)
""",
            )

    def test_partials_graph_break_reconstruct_args_and_kwargs(self):
        def fn(udf_mul_0, x):
            lambda0 = functools.partial(udf_mul_0, x, 4, z=x)
            lambda1 = functools.partial(udf_mul_0, 4, z=x)

            return torch.mul(lambda0(), lambda1(5))

        backend = EagerAndRecordGraphs()
        cnts = CompileCounterWithBackend(backend)
        x = torch.randn(2, 2)
        dynamo_result = torch.compile(fn, backend=cnts)(udf_mul2, x)

        eager_result = fn(udf_mul2, x)
        self.assertEqual(eager_result, dynamo_result)
        if torch._dynamo.config.assume_static_by_default:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[2, 2]"):
        l_x_ = L_x_

        mul: "f32[2, 2]" = l_x_ * 4
        mul_1: "f32[2, 2]" = 20 * l_x_
        mul_2: "f32[2, 2]" = mul * l_x_;  mul = l_x_ = None

        mul_3: "f32[2, 2]" = torch.mul(mul_2, mul_1);  mul_2 = mul_1 = None
        return (mul_3,)
""",
            )
        else:
            self.assertExpectedInline(
                normalize_gm(backend.graphs[0].print_readable(print_output=False)),
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[s77, s77]", s77: "Sym(s77)"):
        l_x_ = L_x_

        mul: "f32[s77, s77]" = l_x_ * 4
        mul_1: "f32[s77, s77]" = 20 * l_x_
        mul_2: "f32[s77, s77]" = mul * l_x_;  mul = l_x_ = None

        mul_3: "f32[s77, s77]" = torch.mul(mul_2, mul_1);  mul_2 = mul_1 = None
        return (mul_3,)
""",
            )

    def test_partials_recompilation(self):
        def fn(f0, f1, x):
            return f0(x) * f1(x)

        lambda0 = functools.partial(udf_mul, y=torch.randn(2, 2))
        lambda1 = functools.partial(udf_mul, y=torch.randn(2, 2))

        cnts = torch._dynamo.testing.CompileCounter()

        x = torch.randn(2, 2)
        fn = torch.compile(fn, backend=cnts, fullgraph=True)
        fn(lambda0, lambda1, x)
        self.assertEqual(cnts.frame_count, 1)

        fn(lambda1, lambda0, x)
        self.assertEqual(
            cnts.frame_count, 1
        )  # No recompile! Tensor and udf_mul guarded

        lambda2 = functools.partial(udf_mul, y=torch.randn(3, 3))
        x = torch.randn(3, 3)
        fn(lambda2, lambda2, x)
        self.assertEqual(cnts.frame_count, 2)  # Recompile! Tensor size changed

        multiply = lambda x, y: x * y
        lambda3 = functools.partial(multiply, y=torch.randn(3, 3))
        x = torch.randn(3, 3)
        fn(lambda3, lambda3, x)

        self.assertEqual(cnts.frame_count, 3)  # Recompile! func id changed

        def fn2(f0, f1, args):
            return f0(*args) * f1(*args)

        cnts = torch._dynamo.testing.CompileCounter()

        x = torch.randn(2, 2)
        fn2 = torch.compile(fn2, backend=cnts, fullgraph=True)
        fn2(lambda0, lambda1, [x])
        self.assertEqual(cnts.frame_count, 1)  # start over

        lambda4 = functools.partial(multiply, y=3, x=torch.randn(3, 3))
        fn2(lambda4, lambda4, [])

        self.assertEqual(cnts.frame_count, 2)  # Recompile! Different kwarg keys

        lambda5 = functools.partial(multiply, 1)
        x = torch.randn(3, 3)
        fn2(lambda5, lambda5, [x])

        self.assertEqual(cnts.frame_count, 3)  # Recompile! Different arg keys

        lambda6 = lambda x: x + x
        fn2(lambda6, lambda6, [x])
        self.assertEqual(
            cnts.frame_count, 4
        )  # Recompile! input is no longer a functools partial

    def test_manual_seed(self):
        @torch.compile(backend="eager")
        def foo():
            torch.manual_seed(3)
            return torch.randint(0, 5, (5,))

        self.assertEqual(foo(), foo())
        self.assertEqual(foo(), foo())

    def test_partial_across_graph_break_uninvoked(self):
        from functools import partial

        def bar(x, **kwargs):
            return x + x

        @torch.compile(backend="eager", dynamic=True)
        def foo(x, i):
            def inner():
                print("this is a graph_break")
                return op(x)

            op = partial(bar, dim=10)
            x = inner()
            op = partial(bar, other=10)
            return inner() + x

        foo(torch.rand(1), 10)

    def test_no_recompile_inner_function(self):
        def forward(inp):
            def g(y):
                return inp + y

            print("graph break")
            return g(torch.rand([1]))

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(forward, backend=cnts)

        input = torch.rand([2])
        _ = opt_fn(input)
        _ = opt_fn(input)
        _ = opt_fn(input)
        # Should not have recompiled
        self.assertEqual(cnts.frame_count, 1)

    def test_no_recompile_inner_lambda(self):
        def forward(inp):
            g = lambda y: inp + y
            print("graph break")
            return g(torch.rand([1]))

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(forward, backend=cnts)

        input = torch.rand([2])
        _ = opt_fn(input)
        _ = opt_fn(input)
        _ = opt_fn(input)
        # Should not have recompiled
        self.assertEqual(cnts.frame_count, 1)

    @parametrize("use_hasattr", [False, True])
    @torch._dynamo.config.patch(allow_empty_graphs=True)
    def test_skipped_function_missing_attribute_recompile_hint(self, use_hasattr):
        @torch._dynamo.disable
        def helper():
            return 1

        def fn():
            if use_hasattr:
                return hasattr(helper, "setting")
            try:
                return helper.setting
            except AttributeError:
                return False

        failures = []
        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        self.assertEqual(compiled(), False)
        helper.setting = True
        self.assertEqual(compiled(), True)

        self.assertEqual(len(failures), 1)
        self.assertIn("not hasattr(", failures[0])
        self.assertIn(
            f"attribute 'setting' on function {helper.__qualname__!r}", failures[0]
        )
        self.assertIn("assumes this attribute remains absent", failures[0])

    def test_complex_closure(self):
        @torch.compile(backend="eager")
        def forward(y):
            def a():
                def x(z):
                    return y + z

                return x

            return a()

        input1 = torch.rand([2])
        input2 = torch.rand([2])
        res = forward(input1)(input2)
        self.assertTrue(same(res, input1 + input2))

    def test_non_inlined_closure(self):
        @torch.compile(backend="eager")
        def program(x, y):
            one = lambda x, y: x + y

            def inner():
                # Force no inlining
                torch._dynamo.graph_break()
                return one(x, y)

            res = inner()
            one = lambda x, y: x - y
            res += inner()
            return res

        input1 = torch.randn(1)
        input2 = torch.randn(1)

        self.assertTrue(same(program(input1, input2), input1 + input1))

    @parametrize("int_or_float", ("int", "float"))
    def test_np_constant_collections_as_input(self, int_or_float):
        info_func = getattr(np, f"{int_or_float[0]}info")
        dt_string_arg = f"{int_or_float}16"
        np_dt_attr = getattr(np, dt_string_arg)

        dt_args = [dt_string_arg, np_dt_attr]
        arg_variants_iter = itertools.chain(
            dt_args, map(np.dtype, dt_args), map(info_func, dt_args)
        )

        def func(a, b, info_or_dt):
            return a + info_func(info_or_dt).max

        opt_fn = torch.compile(func, backend="eager")

        a = torch.randn(2)
        b = torch.randn(2)
        eager_result = func(a, b, dt_args[0])

        for arg in arg_variants_iter:
            opt_result = opt_fn(a, b, arg)
            self.assertTrue(same(opt_result, eager_result))

    @parametrize(
        "typ, info_func",
        [
            (int, np.iinfo),
            (float, np.finfo),
        ],
        name_fn=lambda t, _: t.__name__,
    )
    def test_np_constant_collections_guards(self, typ, info_func):
        def func_info(a, info):
            return a + info.max

        def func_dtype(a, dt):
            return a + info_func(dt).max

        dt_args = [
            np.dtype(typ),
            np.ones((1,), dtype=typ).dtype,
            np.dtype(np.dtype(typ).name),
            np.dtype(typ.__name__),
        ]
        cnts_1 = torch._dynamo.testing.CompileCounter()
        opt_fn_dtype = torch.compile(func_dtype, backend=cnts_1)
        a = torch.zeros(3, dtype=typ)
        for arg in dt_args:
            opt_fn_dtype(a, arg)
        # each should produce an identical arg
        self.assertEqual(cnts_1.frame_count, 1)

        cnts_2 = torch._dynamo.testing.CompileCounter()
        opt_fn_info = torch.compile(func_info, backend=cnts_2)
        info_args = [info_func(dt) for dt in dt_args]
        for arg in info_args:
            opt_fn_info(a, arg)

        # each should produce an identical arg
        self.assertEqual(cnts_2.frame_count, 1)

        if typ is float:
            dt_extra = np.dtype(np.float16)
        else:
            dt_extra = np.dtype(np.int16)
        info_extra = info_func(dt_extra)

        eager_result_dtype = func_dtype(a, dt_extra)
        compile_result_dtype = opt_fn_dtype(a, dt_extra)
        self.assertEqual(cnts_1.frame_count, 2)
        self.assertEqual(eager_result_dtype, compile_result_dtype)

        eager_result_info = func_info(a, info_extra)
        compile_result_info = opt_fn_info(a, info_extra)
        self.assertEqual(cnts_2.frame_count, 2)
        self.assertEqual(eager_result_info, compile_result_info)

    def test_compare_constant_and_tensor(self):
        for op in [
            operator.lt,
            operator.le,
            operator.gt,
            operator.ge,
            operator.ne,
            operator.eq,
            operator.is_,
            operator.is_not,
        ]:
            with self.subTest(op=op):

                def fn(x):
                    return op(-10, x)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(10)
                self.assertEqual(opt_fn(x), fn(x))

    def test_pos(self):
        def fn(x, y):
            return operator.pos(x) * +y

        opt_fn = torch.compile(fullgraph=True, dynamic=True, backend="eager")(fn)

        def test(x, y):
            self.assertEqual(opt_fn(x, y), fn(x, y))

        test(torch.ones(4), 1)
        test(1, torch.ones(4))
        test(-1, -1)
        test(-1.1, 1.1)
        test(True, False)
        test(torch.ones(4, dtype=torch.float32), 1.1)

    def test_index(self):
        def fn(x, t):
            v = operator.index(x)
            torch.mul(t, v)

        def test(a, b):
            self.assertEqual(opt_fn(a, b), fn(a, b))

        for dynamic in [True, False]:
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, dynamic=dynamic, backend="eager")
            t = torch.ones(1)
            test(10, t)
            test(-100, t)
            test(10, t)
            test(False, t)
            test(True, t)

    def test_truth(self):
        def fn(x, y):
            return operator.truth(x) and bool(y)

        opt_fn = torch.compile(dynamic=False, backend="eager")(fn)

        def test(x, y):
            self.assertEqual(opt_fn(x, y), fn(x, y))

        test(1, 100)
        test(-1.1, True)
        test(-1.1, 1.1)
        test(True, False)
        test(torch.ones(1), 1)
        test(torch.zeros(1), 1)
        test(torch.ones(1), torch.ones(1))

    def test_unary_fold_op(self):
        for op in (operator.abs, abs, operator.neg, operator.pos, operator.truth):
            with self.subTest(op=op):

                def fn():
                    a = range(-10, 10)
                    return list(map(op, a))

                opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
                self.assertEqual(opt_fn(), fn())

    def test_unary_fold_op_seq(self):
        for op in (operator.length_hint,):
            with self.subTest(op=op):

                def fn():
                    a = [tuple(range(-10, i)) for i in range(10)]
                    return tuple(map(op, a))

                opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
                self.assertEqual(opt_fn(), fn())

    @parametrize(
        "name,call",
        (
            ("len", lambda: operator.length_hint([], 2)),
            ("iterator", lambda: operator.length_hint(iter([1, 2, 3]))),
            ("hint", lambda: operator.length_hint(WithLengthHint(2))),
            (
                "not_implemented_falls_back_to_default",
                lambda: operator.length_hint(WithLengthHint(NotImplemented), 4),
            ),
            (
                "type_error_falls_back_to_default",
                lambda: operator.length_hint(WithLengthHint(TypeError), 12),
            ),
            ("non_int_hint", lambda: operator.length_hint(WithLengthHint("abc"))),
            ("negative_hint", lambda: operator.length_hint(WithLengthHint(-2))),
            (
                "other_hint_error_propagates",
                lambda: operator.length_hint(WithLengthHint(LookupError)),
            ),
            ("bad_default", lambda: operator.length_hint(WithLengthHint(2), "abc")),
            (
                "overflowing_default",
                lambda: operator.length_hint(WithLengthHint(2), 2**200),
            ),
            (
                "index_default",
                lambda: operator.length_hint(WithLengthHint(2), WithIndex()),
            ),
            ("bad_index_default", lambda: operator.length_hint(NoHint(), BadIndex())),
            ("overflowing_hint", lambda: operator.length_hint(WithLengthHint(2**200))),
            ("no_hint", lambda: operator.length_hint(NoHint(), 10)),
            (
                "len_type_error_falls_back",
                lambda: operator.length_hint(LenRaisesTypeError()),
            ),
            (
                "len_type_error_no_hint_uses_default",
                lambda: operator.length_hint(LenRaisesTypeErrorNoHint(), 10),
            ),
            ("iterator_bound_hint", lambda: iter([1, 2, 3]).__length_hint__()),
            ("iterator_unbound_hint", lambda: unbound_length_hint(iter([1, 2, 3]))),
            (
                "range_iterator_unbound_hint",
                lambda: unbound_length_hint(iter(range(5))),
            ),
            ("deque_iterator_hints", deque_length_hints),
            ("too_many_args", lambda: operator.length_hint([], 1, 2)),
            ("keyword_default", lambda: operator.length_hint([], default=3)),
        ),
        name_fn=lambda name, call: name,
    )
    def test_operator_length_hint(self, name, call):
        def fn(x):
            try:
                return ("ok", call()), x + 1
            except Exception as e:
                return ("raise", type(e).__name__), x + 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(torch.ones(2)), fn(torch.ones(2)), msg=name)

    def test_operator_length_hint_type_error_subclass(self):
        # CPython's PyErr_ExceptionMatches catches TypeError subclasses when
        # deciding whether to fall back to the default, but Dynamo only tracks
        # ObservedTypeError for TypeError itself. Subclasses therefore propagate
        # instead of selecting the default; revisit if this shows up in practice.
        class MyTypeError(TypeError):
            pass

        class HintRaisesSubclass:
            def __length_hint__(self):
                raise MyTypeError("boom")

        def fn(x):
            try:
                return ("ok", operator.length_hint(HintRaisesSubclass(), 42)), x + 1
            except MyTypeError as e:
                return ("raise", type(e).__name__, str(e)), x + 1

        self.assertEqual(operator.length_hint(HintRaisesSubclass(), 42), 42)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(torch.ones(2))[0], ("raise", "MyTypeError", "boom"))

    def test_operator_length_hint_bool(self):
        # _operator.length_hint is declared -> Py_ssize_t and ends in
        # PyLong_FromSsize_t, so a bool from __length_hint__ arrives as an int.
        # assertEqual cannot show this: RelaxedBooleanPair treats 1 and True as
        # equal, so the type of the compiled result is what has to be checked.
        def fn(x):
            hint = operator.length_hint
            hints = tuple(hint(WithLengthHint(b)) for b in (True, False))
            return hints, x + 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        hints = opt_fn(torch.ones(2))[0]
        self.assertIs(type(hints), tuple)
        self.assertEqual(hints, fn(torch.ones(2))[0])
        for hint in hints:
            self.assertIs(type(hint), int)

    @parametrize("offset", (1, -5))
    def test_operator_length_hint_symbolic(self, offset):
        # A symbolic hint stays symbolic with its sign guarded; a symbolic
        # default is specialized.
        def fn(x):
            try:
                hint = operator.length_hint(WithLengthHint(x.shape[0] + offset))
                default = operator.length_hint(NoHint(), x.shape[0] + offset)
                return ("ok", hint, default), x + 1
            except Exception as e:
                return ("raise", type(e).__name__, str(e)), x + 1

        opt_fn = torch.compile(fn, backend="eager", dynamic=True, fullgraph=True)
        self.assertEqual(opt_fn(torch.ones(3)), fn(torch.ones(3)))

    def test_list_extend_symbolic_length_hint_no_recompile(self):
        class SizedHint:
            def __init__(self, t):
                self.t = t

            def __iter__(self):
                return iter([1, 2])

            def __length_hint__(self):
                return self.t.shape[0]

        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, dynamic=True, fullgraph=True)
        def fn(t):
            out = [0]
            out.extend(SizedHint(t))
            return t.sum() + len(out)

        for n in (3, 4, 5, 6):
            self.assertEqual(fn(torch.ones(n)), n + 3)
        self.assertEqual(cnt.frame_count, 1)

    def test_operator_length_hint_non_constant(self):
        # id() of an object created while tracing is a compile-time-only int
        # that is not a python constant. A non-constant hint is returned
        # unchecked, but the default (which PyObject_LengthHint converts to an
        # ssize_t up front, even when unused) cannot be converted here.
        def hint_fn(x):
            hint = operator.length_hint(WithLengthHint(id([1, 2])))
            return isinstance(hint, int), x + 1

        def default_fn(x):
            return operator.length_hint(NoHint(), id([1, 2])), x + 1

        x = torch.ones(3)
        opt_fn = torch.compile(hint_fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), hint_fn(x))

        opt_fn = torch.compile(default_fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            Unsupported, "length_hint with a non-constant default"
        ):
            opt_fn(x)

    def test_operator_concat(self):
        for seq_type in (list, tuple):
            with self.subTest(seq_type=seq_type):

                def fn(a, b):
                    return operator.concat(a, b)

                opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
                a = seq_type([1, 2, 3])
                b = seq_type([4, 5, 6])
                self.assertEqual(opt_fn(a, b), fn(a, b))

    def test_operator_iconcat(self):
        def fn(a, b):
            return operator.iconcat(a, b)

        opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(opt_fn([1, 2, 3], [4, 5, 6]), [1, 2, 3, 4, 5, 6])

    def test_operator_concat_iconcat_reduce(self):
        # Regression test for the functools.reduce pattern reported in #116396.
        def fn_concat(seqs):
            return functools.reduce(operator.concat, seqs, [])

        def fn_iconcat(seqs):
            return functools.reduce(operator.iconcat, seqs, [])

        seqs = [[1, 2], [3], [4, 5, 6]]
        for fn in (fn_concat, fn_iconcat):
            with self.subTest(fn=fn.__name__):
                opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
                self.assertEqual(opt_fn(seqs), fn(seqs))

    def test_operator_iconcat_inplace_mutation(self):
        # operator.iconcat mutates its first argument in place and returns it.
        def fn(a, b):
            return operator.iconcat(a, b)

        opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        a = [1, 2, 3]
        b = [4, 5]
        self.assertEqual(opt_fn(a, b), [1, 2, 3, 4, 5])
        self.assertEqual(a, [1, 2, 3, 4, 5])

    def test_operator_concat_iconcat_empty(self):
        def fn_concat(a, b):
            return operator.concat(a, b)

        def fn_iconcat(a, b):
            return operator.iconcat(a, b)

        for fn in (fn_concat, fn_iconcat):
            with self.subTest(fn=fn.__name__):
                opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
                self.assertEqual(opt_fn([], [1, 2]), [1, 2])
                self.assertEqual(opt_fn([1, 2], []), [1, 2])

    def test_attrgetter(self):
        for attrs in (
            ("shape",),
            ("data.shape",),
            ("device", "shape"),
            ("device", "shape", "data.shape"),
        ):
            with self.subTest(attrs=attrs):

                def fn(x, y):
                    getter = operator.attrgetter(*attrs)
                    return getter(x), getter(y)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(3, 4)
                y = torch.randn(3, 4)
                self.assertEqual(opt_fn(x, y), fn(x, y))

    def test_itemgetter(self):
        for items in (
            (0,),
            (slice(1, 3),),
            (0, 1),
            (slice(1, 3), 0, 1),
        ):
            with self.subTest(items=items):

                def fn(x, y):
                    getter = operator.itemgetter(*items)
                    return getter(x), getter(y)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(3, 4)
                y = torch.randn(3, 4)
                self.assertEqual(opt_fn(x, y), fn(x, y))

    def test_methodcaller(self):
        for name, args, kwargs in (
            ("size", (), {}),
            ("size", (0,), {}),
            ("add", (torch.randn(3, 4),), {}),
            ("add", (torch.randn(3, 4),), {"alpha": 2.0}),
        ):
            with self.subTest(name=name, args=args, kwargs=kwargs):

                def fn(x, y):
                    caller = operator.methodcaller(name, *args, **kwargs)
                    return caller(x), caller(y)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(3, 4)
                y = torch.randn(3, 4)
                self.assertEqual(opt_fn(x, y), fn(x, y))

    def gen_random_range_args(self):
        args_count = random.randint(1, 3)
        args = [random.randint(-10, 10) for _ in range(args_count)]
        if args_count == 3 and args[2] == 0:
            args[2] = 1
        return args

    def test_list_iterator_graph_break(self):
        @torch.compile(backend="eager")
        def fn(x):
            it = [1, 3, 5].__iter__()
            y = x + next(it)
            torch._dynamo.graph_break()
            return y + next(it) + next(it)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x + 1 + 3 + 5)

    def test_range_iterator_graph_break(self):
        @torch.compile(backend="eager")
        def fn(x):
            it = range(1, 7, 2).__iter__()
            y = x + next(it)
            torch._dynamo.graph_break()
            return y + next(it) + next(it)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x + 1 + 3 + 5)

    def test_range_iterator_graph_break_2(self):
        @torch.compiler.disable
        def g(y, it):
            return y + next(it) + next(it)

        @torch.compile(backend="eager")
        def fn(x):
            it = range(1, 10, 2).__iter__()
            y = x + next(it)
            z = g(y, it)
            k = next(it)
            assert k == 7  # noqa: S101
            return z + k

        x = torch.tensor([1.0])
        z = fn(x)
        self.assertEqual(z, x + 1 + 3 + 5 + 7)

    def test_disallow_instantiation_type_call(self):
        # C types with Py_TPFLAGS_DISALLOW_INSTANTIATION (NULL tp_new) raise a
        # catchable TypeError when called, matching CPython's type_call.
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            msgs = []
            for ty in (type(iter(range(3))), type(iter([]))):
                try:
                    ty(1, 3, 1)
                except TypeError as e:
                    msgs.append(str(e))
            return x + 1, msgs

        _, msgs = fn(torch.tensor([1.0]))
        self.assertEqual(
            msgs,
            [
                "cannot create 'range_iterator' instances",
                "cannot create 'list_iterator' instances",
            ],
        )

    @make_test
    def test_range_iterator(a, b):
        it = range(5).__iter__()
        if isinstance(it, range_iterator):
            return a + b
        return a - b

    @make_test
    def test_range_iterator_2(a, b):
        # should pass once we stop having three different paths on call_iter
        it = iter(range(5))
        if isinstance(it, range_iterator):
            return a + b
        return a - b

    def test_range_length(self):
        def test(*args, expected=None):
            r = range(*args)
            range_variable = RangeVariable([ConstantVariable.create(v) for v in args])

            self.assertEqual(len(r), range_variable.range_length())

            if expected is not None:
                self.assertEqual(len(r), expected)

        test(1, 1, 1, expected=0)
        test(1, 0, expected=0)
        test(-10, expected=0)

        test(4, expected=4)
        test(10, expected=10)

        # step >1
        test(1, 10, 2, expected=5)

        # negative step
        test(10, 1, -1, expected=9)
        test(10, 1, -3)

        # Fuzz testing
        for _ in range(100):
            args = self.gen_random_range_args()
            print("testing :", args)
            test(*args)

    def test_indexed_range(self):
        def test(range, index, expected=None):
            range_variable = RangeVariable(
                [
                    ConstantVariable.create(v)
                    for v in [range.start, range.stop, range.step]
                ]
            )

            self.assertEqual(
                range[index],
                range_variable.apply_index(None, index).as_python_constant(),
            )

            if expected is not None:
                self.assertEqual(range[index], expected)

        test(range(10), 1, expected=1)
        test(range(10, 20, 2), 1, expected=12)

        # Fuzz testing
        for _ in range(100):
            range_args = self.gen_random_range_args()
            r = range(*range_args)

            if len(r) == 0:
                continue

            index = random.randint(0, len(r) - 1)

            print("testing:", r, index)
            test(r, index)

    def test_sliced_range(self):
        def test(range, slice, expected=None):
            range_variable = RangeVariable(
                [
                    ConstantVariable.create(v)
                    for v in [range.start, range.stop, range.step]
                ]
            )

            self.assertEqual(
                range[slice],
                range_variable.apply_slice(slice).as_python_constant(),
            )

            if expected is not None:
                self.assertEqual(
                    range[slice],
                    expected,
                )

        test(range(10), slice(1, 10, 2), expected=range(1, 10, 2))
        test(range(10), slice(None, 10, None), expected=range(10))
        test(range(10), slice(-1, 7, None), expected=range(9, 7))
        test(range(10), slice(-1, 7, 2), expected=range(9, 7, 2))
        test(range(1, 10, 2), slice(3, 7, 2), expected=range(7, 11, 4))
        test(range(1, 10, 2), slice(-3, 7, 2), expected=range(5, 11, 4))
        test(range(-1, -5, -3), slice(5, None, -3), expected=range(-4, 2, 9))

        def rand_slice():
            def flip_coin():
                # 1 out of 10
                return random.randint(1, 10) == 5

            def r_item(allow_zero=True):
                i = random.randint(-10, 10)
                if not allow_zero and i == 0:
                    i = 1
                if flip_coin():
                    i = None
                return i

            arg_count = random.randint(1, 3)

            if arg_count == 1:
                return slice(r_item())
            elif arg_count == 2:
                return slice(r_item(), r_item())
            else:
                return slice(r_item(), r_item(), r_item(False))

        # Fuzz testing
        for _ in range(100):
            range_args = self.gen_random_range_args()
            r = range(*range_args)
            # generate random slice
            s = rand_slice()

            print("testing:", r, s)
            test(r, s)

    def test_range_with_slice_index(self):
        def fn(x):
            acc = 1
            for k in range(2)[1::2]:
                acc *= acc * k
            return x * acc

        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        x = torch.ones(1)
        self.assertEqual(opt_fn(x), fn(x))

    @parametrize("check", ["is_none", "is_ellipsis", "not_tuple", "bool_list"])
    def test_dynamic_slice_check_no_recompile(self, check):
        def fn(x, y):
            s = slice(y.shape[0], None)
            if check == "is_none" and s is None:
                return x
            if check == "is_ellipsis" and s is Ellipsis:
                return x
            if check == "not_tuple" and not (slice(None), s):
                return x
            if check == "bool_list" and not bool([slice(None), s]):
                return x
            return x[:, s]

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, dynamic=True, fullgraph=True)

        x = torch.randn(2, 32)
        for n in (5, 7, 9):
            y = torch.zeros(n)
            self.assertEqual(opt_fn(x, y), fn(x, y))
        self.assertEqual(cnt.frame_count, 1)

    def test_range_with_index(self):
        def fn(x):
            acc = 1
            acc *= acc * range(10, 20, 2)[2]
            return x * acc

        opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)
        x = torch.ones(1)
        self.assertEqual(opt_fn(x), fn(x))

    def test_rand_inlined(self):
        @torch.compile(backend="eager", dynamic=True)
        def fn():
            idx_size = [10]
            idx_size[random.randint(0, 0)] = random.randint(1, 8)
            t = tuple(idx_size)
            src_size = [random.randint(1, 5) + s for s in idx_size]  # noqa: F841
            idx = torch.empty(t)  # noqa: F841

        fn()

    def test_rand_tensor_partial(self):
        from collections import namedtuple
        from functools import partial

        SdpaShape = namedtuple(
            "Sdpa_Shape", ["batch", "num_heads", "seq_len", "head_dim"]
        )

        @torch.compile(backend="eager")
        def func():
            make_tensor = partial(torch.rand, dtype=torch.float16, requires_grad=True)

            bsz, num_heads, seq_len_q, seq_len_kv, head_dim = (16, 16, 128, 128, 16)
            make_q_tensor = partial(
                make_tensor, SdpaShape(bsz, num_heads, seq_len_q, head_dim)
            )
            make_kv_tensor = partial(
                make_tensor, SdpaShape(bsz, num_heads, seq_len_kv, head_dim)
            )
            t1 = make_q_tensor()
            t2 = make_kv_tensor()
            t3 = t1 + t2  # noqa: F841

        func()

    def test_to(self):
        @torch.compile(backend="eager")
        def fn():
            t = torch.ones(2)
            y = t.to("meta")  # noqa: F841

        fn()

    def test_elipsis(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(a, ind, val):
            a[ind] = val
            return a

        arr = np.zeros(4)
        self.assertEqual(fn(arr, np.s_[...], np.ones(4)), np.ones(4))

        arr = np.array([[1, 1], [2, 2]])
        self.assertEqual(
            fn(arr, np.s_[0, ...], np.zeros(2)), np.array([[0, 0], [2, 2]])
        )

        arr = np.array([[1, 1], [2, 2]])
        self.assertEqual(
            fn(arr, np.s_[1, ...], np.zeros(2)), np.array([[1, 1], [0, 0]])
        )

        arr = np.array([[1, 1], [2, 2]])
        self.assertEqual(
            fn(arr, np.s_[..., 0], np.array([3, 3])), np.array([[3, 1], [3, 2]])
        )

        arr = np.array([[1, 1], [2, 2]])
        self.assertEqual(
            fn(arr, np.s_[..., 1], np.array([3, 3])), np.array([[1, 3], [2, 3]])
        )

    def test_round_symint_negative_ndigits(self):
        # https://github.com/pytorch/pytorch/issues/198064
        def fn(x):
            n = x.shape[0]
            return x.new_full((round(n, -1),), round(n * 5, -1)), round(n, -2)

        cnt = CompileCounterWithBackend("inductor")
        opt_fn = torch.compile(fn, backend=cnt, dynamic=True, fullgraph=True)
        for n in (14, 15, 16, 25, 35, 105):
            x = torch.ones(n)
            self.assertEqual(opt_fn(x), fn(x))
        # The rounding is traced symbolically: no recompilation across sizes.
        self.assertEqual(cnt.frame_count, 1)

    def test_round(self):
        def fn(t):
            return t + round(1.00002000011, 7)

        t = torch.randn(2)
        e = fn(t)
        g = torch.compile(fn, backend="eager", fullgraph=True)(t)
        self.assertEqual(e, g)

    @unittest.skipIf(sys.platform == "darwin", "No mkldnn on MacOS")
    def test_quantize_per_tensor(self):
        def fn(t, scale, zero_point):
            return torch.quantize_per_tensor(t, scale, zero_point, torch.quint8)

        scale = torch.tensor(2.0)
        zero_point = torch.tensor(10.0)
        t = torch.rand((2, 2)) * scale + zero_point

        result = fn(t, scale, zero_point)
        compiled_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        compiled_result = compiled_fn(t, scale, zero_point)
        self.assertEqual(compiled_result, result)

    def test_map_return(self):
        def fn(a, b):
            return map(lambda x: x + 1, [a, b])

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        m = opt_fn(torch.randn(3, 3), torch.randn(3, 3))
        self.assertIsInstance(m, map)

    @make_test
    def test_map_max(a, b):
        return max(map(lambda x: x.sum(), [a, b]))

    @make_test
    def test_map_max_const(a):
        return max(map(lambda x: x, [1, 2, 3])), a + 1

    @make_test
    def test_map_list(a, b):
        return list(map(lambda x: x + 1, [a, b]))

    @make_test
    def test_map_tuple(a, b):
        return tuple(map(lambda x: x + 1, [a, b]))

    @make_test
    def test_map_iter(a, b):
        it = iter(map(lambda x: x + 1, [a, b]))
        return next(it)

    @make_test
    def test_map_zip_dict(a):
        d = dict(
            zip(
                map(lambda x: x + 1, [0, 1, 2]),
                [map(lambda x: x - 1, [y]) for y in [3, 4, 5]],
            )
        )
        return list(d[3])[0], a + 1  # noqa: RUF015

    @make_test
    def test_map_dict_fromkeys(a):
        return dict.fromkeys(map(lambda x: x + 1, [0, 1])), a + 1

    @make_test
    def test_map_set(a):
        return set(map(lambda x: x + 1, [0, 1])), a + 1

    # test_map_sum defined earlier

    @make_test
    def test_map_reduce(a, b):
        return functools.reduce(lambda x, y: x + y, map(lambda x: x + 1, [a, b]))

    @make_test
    def test_map_sorted(a):
        return sorted(map(lambda x: x + 1, [0, 4, 3, 1, 2])), a + 1

    @make_test
    def test_map_list_extend(a, b, c):
        l = [a]
        l.extend(map(lambda x: x + 1, [b, c]))
        return l

    @make_test
    def test_map_list_slice_assign(a, b, c, d, e):
        l = [a, b, c]
        l[1:2] = map(lambda x: x + 1, [d, e])
        return l

    @make_test
    def test_map_deque_extendleft(a, b, c):
        d = collections.deque([a])
        d.extendleft(map(lambda x: x + 1, [b, c]))
        return d

    @make_test
    def test_map_str_join(a):
        return "".join(map(lambda x: x, ["a", "b", "c"])), a + 1

    def test_map_with_graph_break(self):
        def f(a):
            a += 1

            def g(x):
                nonlocal a
                a += 1
                return x + 1

            m = map(g, [1, 2, 3, 4, 5])
            a += next(m)  # won't graph break
            torch._dynamo.graph_break()
            a += next(m)  # will graph break
            return a

        cnts = torch._dynamo.testing.CompileCounter()
        opt_f = torch.compile(f, backend=cnts)
        self.assertEqual(f(torch.ones(3, 3)), opt_f(torch.ones(3, 3)))
        self.assertEqual(cnts.frame_count, 3)

    def test_map_reconstruct(self):
        def fn(a):
            return map(lambda x: x[0] + x[1], zip([1, 2, 3], [1, 2, 3])), a + 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        m = opt_fn(torch.ones(3, 3))[0]
        self.assertIsInstance(m, map)
        self.assertEqual(list(m), list(fn(torch.ones(3, 3))[0]))

    def test_zip_reconstruct(self):
        def fn(a):
            return zip([1, 2, 3], map(lambda x: x + 1, [1, 2, 3])), a + 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        m = opt_fn(torch.ones(3, 3))[0]
        self.assertIsInstance(m, zip)
        self.assertEqual(list(m), list(fn(torch.ones(3, 3))[0]))

    @make_test
    def test_map_partial_unpack(a, b):
        y = 1

        def f(x):
            nonlocal y
            y += 1
            return x

        l = list(zip([a, b], map(f, [1, 2, 3, 4])))  # noqa: F841
        return a + y

    @make_test
    def test_map_call_function_ex(a, b):
        def f(x, y):
            return x + y

        return f(*map(lambda x: x + 1, [a, b]))

    @make_test
    def test_map_unpack_twice(a, b):
        m = map(lambda x: x + 1, [a, b])
        l1 = list(m)
        l2 = list(m)
        return l1, l2

    @make_test
    def test_enumerate(a, b):
        return list(enumerate([a, b], start=1)), a + 1

    @make_test
    def test_map_enumerate(a, b):
        return list(enumerate(map(lambda x: x + 1, [a, b]), start=1)), a + 1

    @make_test
    def test_map_infinite(a, b):
        return list(map(lambda x, y: x + y, [a, b], itertools.count(3)))

    @make_test
    def test_map_unpack_vars(a, b):
        x, y = map(lambda x: x + 1, [a, b])
        return x + y

    @make_test
    def test_map_list_extend_2(a):
        y = [1]

        def inner(z):
            return z + y[-1]

        y.extend(map(inner, range(3)))
        return a + 1, y

    @make_test
    def test_map_deque_extendleft(a):
        y = collections.deque([1])

        def inner(z):
            return z + y[0]

        y.extendleft(map(inner, range(3)))
        return a + 1, y

    def test_unsqueeze_inplace(self):
        def fn(x):
            return torch.Tensor.unsqueeze_(x, dim=1) + 1

        def self_fn(x):
            return x.unsqueeze_(dim=1) + 1

        v = torch.ones([3])
        # identical tensor since modify inplace
        v2 = torch.ones([3])
        opt_fn = torch.compile(fn, backend="eager")
        opt_self_fn = torch.compile(self_fn, backend="eager")
        self.assertEqual(v, v2)
        self.assertEqual(opt_fn(v), opt_self_fn(v2))

    def test_enumerate_custom(self):
        class MyClass:
            def __iter__(self):
                self.a = 1
                return self

            def __next__(self):
                if self.a > 3:
                    raise StopIteration
                self.a += 1
                return self.a

        def fn(x):
            for i, it in enumerate(MyClass()):
                x += i + it
            return x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(torch.ones(3, 3)), opt_fn(torch.ones(3, 3)))

    @unittest.skip("https://github.com/pytorch/pytorch/pull/146527 exposed a bug")
    def test_enumerate_reconstruct(self):
        def fn(a, b):
            return enumerate([a, b], start=1)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        inps = (torch.randn(3, 3), torch.randn(3, 3))
        it1 = fn(*inps)
        it2 = opt_fn(*inps)
        self.assertIsInstance(it2, enumerate)
        self.assertEqual(list(it1), list(it2))

    def test_returning_recursive_func(self):
        @torch.compile(backend="eager", fullgraph=True)
        def run(x):
            def f():
                return f

            return x + 1, f

        res, f = run(torch.zeros(1))
        self.assertTrue(same(res, torch.ones(1)))
        self.assertTrue(f is f())

    def test_functools_partial_binding(self):
        class Foo:
            def __init__(self, x):
                self.x = x

            @functools.lru_cache  # noqa: B019
            def incr(self, val):
                self.x += val

        def fn(x):
            f = Foo(4)
            f.incr(3)
            return x + f.x

        x = torch.randn(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_wrapper_user_function_hasattr(self):
        # WrapperUserFunctionVariable (e.g. lru_cache-wrapped fn) passed to a
        # decorator that calls functools.wraps at tracing time should not graph
        # break on hasattr(fn, '__dict__').
        @functools.lru_cache
        def cached_fn(x):
            return x * 2

        def retry(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)

            return wrapper

        def fn(x):
            return retry(cached_fn)(x)

        x = torch.tensor(2.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_wraps_on_lru_cache_preserves_name(self):
        # functools.wraps copies __name__ and __qualname__ from the wrapped fn;
        # when applied to an lru_cache-wrapped function at trace time,
        # WrapperUserFunctionVariable must expose those attributes.
        @functools.lru_cache
        def my_op(x):
            """my docstring"""
            return x + 1

        def apply_wraps(func):
            @functools.wraps(func)
            def inner(*args, **kwargs):
                return func(*args, **kwargs)

            return inner

        def fn(x):
            wrapped = apply_wraps(my_op)
            if wrapped.__name__ != "my_op":
                raise AssertionError(f"Expected 'my_op', got {wrapped.__name__!r}")
            if wrapped.__qualname__ != my_op.__qualname__:
                raise AssertionError(
                    f"Expected {my_op.__qualname__!r}, got {wrapped.__qualname__!r}"
                )
            if wrapped.__doc__ != "my docstring":
                raise AssertionError(
                    f"Expected 'my docstring', got {wrapped.__doc__!r}"
                )
            return wrapped(x)

        x = torch.tensor(1.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_wraps_on_lru_cache_copies_annotations(self):
        # functools.wraps should copy __annotations__ from an lru_cache-wrapped fn.
        @functools.lru_cache
        def annotated_fn(x: torch.Tensor) -> torch.Tensor:
            return x * 3

        def decorator(func):
            @functools.wraps(func)
            def inner(*args, **kwargs):
                return func(*args, **kwargs)

            return inner

        def fn(x):
            return decorator(annotated_fn)(x)

        x = torch.tensor(2.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_wraps_on_nested_fn(self):
        # functools.wraps applied to a locally defined (NestedUserFunctionVariable)
        # function should also work without graph breaks.
        def fn(x):
            def inner_op(t):
                """inner doc"""
                return t * 2

            @functools.wraps(inner_op)
            def wrapper(*args, **kwargs):
                return inner_op(*args, **kwargs)

            if wrapper.__name__ != "inner_op":
                raise AssertionError(f"Expected 'inner_op', got {wrapper.__name__!r}")
            if wrapper.__doc__ != "inner doc":
                raise AssertionError(f"Expected 'inner doc', got {wrapper.__doc__!r}")
            return wrapper(x)

        x = torch.tensor(3.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_wrapper_user_method_not_a_wrapper_user_function(self):
        """WrapperUserMethodVariable must not subclass WrapperUserFunctionVariable.

        In CPython, MethodType is not a subclass of FunctionType; the VTs
        should mirror that.
        """
        import types

        from torch._dynamo.variables.functions import (
            BaseUserFunctionVariable,
            FunctionWrapperVariable,
            WrapperUserFunctionVariable,
            WrapperUserMethodVariable,
        )

        self.assertFalse(
            issubclass(WrapperUserMethodVariable, WrapperUserFunctionVariable)
        )
        self.assertTrue(
            issubclass(WrapperUserFunctionVariable, BaseUserFunctionVariable)
        )
        self.assertTrue(issubclass(WrapperUserMethodVariable, BaseUserFunctionVariable))
        self.assertIs(WrapperUserMethodVariable._cpython_type, types.MethodType)
        self.assertIs(FunctionWrapperVariable._cpython_type, types.FunctionType)

    def test_wrapper_user_method_torchdynamo_inline(self):
        # Dynamo traces the _torchdynamo_inline target instead of meth, so the
        # targets return different values to prove that path was taken.
        def mod_inline(self, x):
            return x + 1

        def plain_inline(self, x):
            return x + 2

        class Mod(torch.nn.Module):
            def meth(self, x):
                return x + 100

        class Plain:
            def meth(self, x):
                return x + 200

        Mod.meth._torchdynamo_inline = mod_inline
        Plain.meth._torchdynamo_inline = plain_inline

        def fn(mod, plain, x):
            return mod.meth(x) + plain.meth(x)

        x = torch.randn(2, 2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(Mod(), Plain(), x), (x + 1) + (x + 2))

    def test_wraps_stacked_on_lru_cache(self):
        # Stacking two functools.wraps layers over an lru_cache-wrapped fn.
        @functools.lru_cache
        def base_fn(x):
            return x - 1

        def outer_decorator(func):
            @functools.wraps(func)
            def middle(*args, **kwargs):
                return func(*args, **kwargs)

            return middle

        def inner_decorator(func):
            @functools.wraps(func)
            def innermost(*args, **kwargs):
                return func(*args, **kwargs)

            return innermost

        def fn(x):
            return inner_decorator(outer_decorator(base_fn))(x)

        x = torch.tensor(5.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_builtin_dunder_attr_access(self):
        # Introspection attributes on a builtin (BuiltinVariable) must resolve to
        # real constants during tracing, and missing ones must raise
        # AttributeError, mirroring CPython getattr semantics.
        def fn(x):
            if max.__name__ != "max":
                raise AssertionError(max.__name__)
            if max.__module__ != "builtins":
                raise AssertionError(max.__module__)
            if not max.__doc__.startswith("max("):
                raise AssertionError(max.__doc__)
            try:
                max.__annotations__
                missing = False
            except AttributeError:
                missing = True
            if not missing:
                raise AssertionError("expected AttributeError for max.__annotations__")
            return x + 1

        x = torch.tensor(1.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_type_dunder_attr_access(self):
        # A builtin type exposes constant introspection attributes (including
        # __type_params__ as an empty tuple) that must resolve during tracing.
        def fn(x):
            if type.__name__ != "type":
                raise AssertionError(type.__name__)
            if not type.__doc__.startswith("type("):
                raise AssertionError(type.__doc__)
            if sys.version_info >= (3, 12):
                if type.__type_params__ != ():
                    raise AssertionError(type.__type_params__)
            return x + 1

        x = torch.tensor(1.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_update_wrapper_from_builtin(self):
        # functools.update_wrapper copying WRAPPER_ASSIGNMENTS from a builtin
        # onto a locally defined wrapper: __name__/__doc__ come from the builtin,
        # __annotations__ stays {} because the builtin lacks that attribute.
        def fn(x):
            def wrapper():
                pass

            functools.update_wrapper(wrapper, max)
            if wrapper.__name__ != "max":
                raise AssertionError(wrapper.__name__)
            if not wrapper.__doc__.startswith("max("):
                raise AssertionError(wrapper.__doc__)
            if wrapper.__annotations__ != {}:
                raise AssertionError(wrapper.__annotations__)
            return x + 1

        x = torch.tensor(1.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_wraps_decorator_from_builtin(self):
        # functools.wraps (which calls update_wrapper) applied with a builtin as
        # the wrapped object.
        def fn(x):
            @functools.wraps(max)
            def wrapper():
                pass

            if wrapper.__name__ != "max":
                raise AssertionError(wrapper.__name__)
            if not wrapper.__doc__.startswith("max("):
                raise AssertionError(wrapper.__doc__)
            return x + 1

        x = torch.tensor(1.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_lru_cache_dunder_name_access(self):
        # Accessing __name__ on an lru_cache-wrapped function during tracing
        # should return the original function's name as a constant.
        @functools.lru_cache
        def compute(x):
            return x + 10

        def fn(x):
            name = compute.__name__
            if name != "compute":
                raise AssertionError(f"Expected 'compute', got {name!r}")
            return compute(x)

        x = torch.tensor(1.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_lru_cache_dunder_doc_access(self):
        # Accessing __doc__ on an lru_cache-wrapped function during tracing.
        @functools.lru_cache
        def documented_fn(x):
            """returns x squared"""
            return x**2

        def fn(x):
            doc = documented_fn.__doc__
            if doc != "returns x squared":
                raise AssertionError(f"Expected 'returns x squared', got {doc!r}")
            return documented_fn(x)

        x = torch.tensor(3.0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_lru_cache_wrapper_attr_write_replayed(self):
        @functools.lru_cache
        def cached(x):
            return x + 1

        def fn(x):
            cached.foo = 1
            cached.__doc__ = "new"
            return x + 1

        torch.compile(fn, backend="eager", fullgraph=True)(torch.zeros(1))
        self.assertEqual(cached.foo, 1)
        self.assertEqual(cached.__doc__, "new")

    def test_lru_cache_wrapper_method_wrapper_identity(self):
        @functools.lru_cache
        def cached(x):
            return x + 1

        def fn(x):
            return x + 1, cached.__call__ is not None

        x = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_functools_cache_guard(self):
        class Foo:
            @functools.lru_cache  # noqa: B019
            def run(self, val, c=1.0):
                return val * c * 2

        f = Foo()

        def fn(x):
            return f.run(x)

        x = torch.randn(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_torch_get_device_module(self):
        def f1():
            mod1 = torch.get_device_module()
            mod2 = torch.get_device_module("cpu")
            mod3 = torch.get_device_module(torch.device("cpu"))
            return mod1, mod2, mod3

        self.assertEqual(f1(), torch.compile(f1, backend="eager", fullgraph=True)())

        @torch.compile(backend="eager", fullgraph=True)
        def f2():
            torch.get_device_module(foo="cpu")

        with self.assertRaises(Unsupported):
            f2()

        @torch.compile(backend="eager", fullgraph=True)
        def f3():
            torch.get_device_module("cpu", device="cpu")

        with self.assertRaises(Unsupported):
            f3()

        @torch.compile(backend="eager", fullgraph=True)
        def f4():
            torch.get_device_module("asdf")

        with self.assertRaises(Unsupported):
            f4()

    def test_torch_source(self):
        global torch

        g = torch.get_device_module

        @torch.compile(backend="eager", fullgraph=True)
        def f():
            return g()

        try:
            old_torch = torch
            torch = 1
            self.assertEqual(torch, 1)
            self.assertIsInstance(f(), types.ModuleType)
        finally:
            torch = old_torch

    def test_torch_op_overload_attr_recompiles(self):
        def fn(x, y):
            return torch.ops.aten.add.Tensor(x, y)

        compile_count = 0

        def backend(gm, _example_inputs):
            nonlocal compile_count
            compile_count += 1
            return torch.fx.Interpreter(gm).run

        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.tensor(2)
        y = torch.tensor(3)
        original = torch.ops.aten.add.Tensor
        try:
            self.assertEqual(fn(x, y), torch.tensor(5))
            self.assertEqual(compiled(x, y), torch.tensor(5))
            self.assertEqual(compile_count, 1)
            torch.ops.aten.add.Tensor = torch.ops.aten.mul.Tensor
            self.assertEqual(fn(x, y), torch.tensor(6))
            self.assertEqual(compiled(x, y), torch.tensor(6))
            self.assertEqual(compile_count, 2)
        finally:
            torch.ops.aten.add.Tensor = original

    def test_torch_op_overload_property_effects(self):
        calls = []

        class Packet(torch._ops.OpOverloadPacket):
            @property
            def member(self):
                calls.append("member")
                return torch.ops.aten.add.Tensor

        op = torch.ops.aten.add
        packet = Packet(op._qualified_op_name, op.__name__, op._op, op._overload_names)

        def fn(x):
            return packet.member(x, x)

        compile_count = 0

        def backend(gm, _example_inputs):
            nonlocal compile_count
            compile_count += 1
            return torch.fx.Interpreter(gm).run

        x = torch.tensor(3)
        self.assertEqual(fn(x), torch.tensor(6))
        self.assertEqual(calls, ["member"])
        calls.clear()
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        self.assertEqual(compiled(x), torch.tensor(6))
        self.assertEqual(calls, ["member"])
        self.assertEqual(compile_count, 1)

    def test_property_descriptor_on_instance(self):
        class Foo:
            def __init__(self, x):
                self._x = x

            @property
            def x(self):
                return self._x + 1

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            return obj.x

        self.assertEqual(fn(Foo(torch.tensor(5))), torch.tensor(6))

    def test_property_descriptor_on_class(self):
        class Foo:
            @property
            def x(self):
                return 42

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return isinstance(Foo.x, property)

        self.assertTrue(fn())

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_dynamic_class_attribute_raw_descriptor(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            class C:
                def foo(self):
                    return 1

                foo.__isabstractmethod__ = True
                foo = types.DynamicClassAttribute(foo)

            descriptor = C.__dict__["foo"]
            return descriptor.__isabstractmethod__, x + 1

        is_abstract, out = fn(torch.tensor(1))
        self.assertTrue(is_abstract)
        self.assertEqual(out, torch.tensor(2))

    def test_tuplegetter_on_instance(self):
        from collections import namedtuple

        Point = namedtuple("Point", ["x", "y"])

        @torch.compile(backend="eager", fullgraph=True)
        def fn(p):
            return p.x + p.y

        p = Point(torch.tensor(3), torch.tensor(4))
        self.assertEqual(fn(p), torch.tensor(7))

    def test_tuplegetter_doc_on_class(self):
        from collections import namedtuple

        Point = namedtuple("Point", ["x", "y"])

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return Point.x.__doc__

        self.assertIn("Alias", fn())

    def test_getset_descriptor_on_instance(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            return obj.__class__

        self.assertEqual(fn(42), int)
        self.assertEqual(fn("hello"), str)

    def test_type_getset_descriptor_metaclass_shadow(self):
        class Meta(type):
            @property
            def __dict__(cls):
                return {"shadow": 1}

            @property
            def __mro__(cls):
                return ("shadow",)

        class Foo(metaclass=Meta):
            marker = 7

        @torch.compile(backend="eager", fullgraph=True)
        def normal_lookup(x):
            return x + Foo.__dict__["shadow"] + len(Foo.__mro__)

        @torch.compile(backend="eager", fullgraph=True)
        def direct_descriptor_call(x):
            cls_dict = type.__dict__["__dict__"].__get__(Foo)
            cls_mro = type.__dict__["__mro__"].__get__(Foo)
            return x + cls_dict["marker"] + len(cls_mro)

        x = torch.tensor(1.0)
        self.assertEqual(normal_lookup(x), torch.tensor(3.0))
        self.assertEqual(direct_descriptor_call(x), torch.tensor(10.0))

    def test_member_descriptor_isinstance_on_class(self):
        class A:
            __slots__ = ("x",)

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return isinstance(A.x, types.MemberDescriptorType)

        self.assertTrue(fn())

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

    def test_bound_builtin_method_getset(self):
        class D(dict):
            pass

        d = D(a=torch.ones(1))
        s = {1}
        bounds = (d.get, s.add, (1,).count, dict.fromkeys, tuple.__new__)

        def fn(x):
            out = [x + 1, bounds[0].__self__ is d, bounds[1].__self__ is s]
            for b in bounds:
                out += [b.__name__, b.__qualname__, b.__doc__, b.__text_signature__]
            return out

        x = torch.ones(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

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

    def test_classmethod_descriptor_instance_attribute(self):
        class DictSubclass(dict):
            @classmethod
            def fromkeys(cls, *args, **kwargs):
                raise AssertionError("subclass override must not run")

        class Holder:
            def __init__(self):
                self._orig = dict.__dict__["fromkeys"]

        holder = Holder()

        def fn(x):
            bound = holder._orig.__get__(None, DictSubclass)
            exact = holder._orig.__get__(None, dict)
            inferred = holder._orig.__get__({}, None)
            return (
                exact(("a",), x)["a"] + inferred(("b",), x)["b"],
                bound.__name__,
                bound.__qualname__,
                bound.__self__ is DictSubclass,
            )

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

        def escape_bound(x):
            bound = holder._orig.__get__(None, dict)
            x = x + 1
            torch._dynamo.graph_break()
            d = bound(["a"], x)
            return d["a"], bound.__name__, bound.__qualname__, bound.__self__

        opt_escape_bound = torch.compile(escape_bound, backend="eager")
        self.assertEqual(opt_escape_bound(x), escape_bound(x))

        calls = []

        class Meta(type):
            @property
            def __name__(cls):
                calls.append(cls)
                return "SideEffect"

        class BadOwner(metaclass=Meta):
            pass

        def invalid_owner(x):
            try:
                holder._orig.__get__(None, BadOwner)
            except TypeError as e:
                return x + 1, type(e).__name__
            raise AssertionError("expected descriptor binding to fail")

        expected = invalid_owner(x)
        opt_invalid_owner = torch.compile(
            invalid_owner, backend="eager", fullgraph=True
        )
        self.assertEqual(opt_invalid_owner(x), expected)

        def dynamic_owner(owner):
            try:
                holder._orig.__get__(None, owner)
            except TypeError as e:
                return type(e).__name__
            raise AssertionError("expected descriptor binding to fail")

        opt_dynamic_owner = torch.compile(
            dynamic_owner, backend="eager", fullgraph=True
        )
        self.assertEqual(opt_dynamic_owner(x), dynamic_owner(x))

    def test_classmethod_descriptor_bound_to_subclass(self):
        # Explicit form of super().fromkeys, which graph-breaks on the super()
        # attribute.
        raw = dict.__dict__["fromkeys"]

        class Mid(dict):
            pass

        class D(Mid):
            pass

        def fn(x):
            result = raw.__get__(None, D)((1,), x)
            return result[1] + 1

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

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

    @parametrize("kind", ("getset", "method"))
    def test_assume_constant_result_tensor_descriptor(self, kind):
        @torch._dynamo.assume_constant_result
        def target():
            if kind == "getset":
                return torch.Tensor.shape.__get__
            return torch.Tensor.numel

        def fn(x):
            return x + 1, target()(x)

        x = torch.ones(2, 3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x + 2), fn(x + 2))

    @parametrize(
        "method", (torch.Tensor.dim, torch.Tensor.is_complex, torch.Tensor.sum)
    )
    def test_tensor_method_descriptor_guard(self, method):
        def fn(x, method):
            return x + 1, method(x)

        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for target in (torch.Tensor.numel, method, torch.Tensor.numel, method):
            self.assertEqual(opt_fn(x, target), fn(x, target))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("attribute", ("dtype", "device"))
    def test_tensor_getter_wrapper_guard(self, attribute):
        def fn(x, getter):
            return x + 1, getter(x)

        descriptors = (torch.Tensor.shape, getattr(torch.Tensor, attribute))
        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for descriptor in descriptors * 2:
            getter = descriptor.__get__
            self.assertEqual(opt_fn(x, getter), fn(x, getter))
        self.assertEqual(counter.frame_count, 2)

    def test_member_getter_wrapper_guard(self):
        class Holder:
            __slots__ = ("first", "second")

        holder = Holder()
        holder.first, holder.second = 3, 7

        def fn(x, getter):
            return x + getter(holder)

        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for descriptor in (Holder.first, Holder.second) * 2:
            getter = descriptor.__get__
            self.assertEqual(opt_fn(x, getter), fn(x, getter))
        self.assertEqual(counter.frame_count, 2)

    def test_member_wrapper_operation_guard(self):
        class Holder:
            __slots__ = ("value",)

        def fn(x, wrapper):
            return x + 1, wrapper.__name__

        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for name in ("__get__", "__delete__") * 2:
            wrapper = getattr(Holder.value, name)
            self.assertEqual(opt_fn(x, wrapper), fn(x, wrapper))
        self.assertEqual(counter.frame_count, 2)

    def test_unbound_method_descriptor_call(self):
        # list.count read off the type inside the frame is a method_descriptor;
        # calling it runs the C method even when the receiver's class overrides
        # the name, and plain receivers dispatch through their own tp_methods.
        class L(list):
            def count(self, value):
                return 99

        obj = L([1, 1])
        list_count = list.count

        def fn(x):
            acc = []
            list.append(acc, x)
            return (
                x + list.count(obj, 1),
                x + list.count([1, 1, 1], 1),
                x + list_count([1, 1, 1], 1),
                list.index([5, 6], 6),
                tuple.count((1, 1), 1),
                acc,
            )

        x = torch.ones(1)
        expected = fn(x)
        self.assertEqual(expected[0], x + 2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), expected)

    def test_method_descriptor_list_count_tensor_equality(self):
        def fn(x):
            try:
                count = list.count([torch.tensor([1, 2])], torch.tensor([1, 2]))
            except RuntimeError as exc:
                return x + 10, type(exc).__name__
            return x + count, type(count).__name__

        x = torch.tensor(1)
        self.assertEqual(fn(x), (x + 10, "RuntimeError"))
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_builtin_type_dict_mappingproxy_identity(self):
        def fn(x):
            first = list.__dict__
            second = list.__dict__
            alias = first
            return (
                x + 1,
                first is second,
                first is alias,
                first == second,
                first["count"] is list.count,
            )

        x = torch.tensor(1)
        expected = (x + 1, False, True, True, True)
        self.assertEqual(fn(x), expected)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(opt_fn(x), expected)

        def across_graph_break(x):
            proxy = list.__dict__
            x = x + 1
            torch._dynamo.graph_break()
            return x, proxy["count"] is list.count, proxy is list.__dict__

        expected_break = (x + 1, True, False)
        self.assertEqual(across_graph_break(x), expected_break)
        opt_break = torch.compile(across_graph_break, backend="eager")
        self.assertEqual(opt_break(x), expected_break)
        self.assertEqual(opt_break(x), expected_break)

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

    @parametrize("skip", [False, True])
    @parametrize("mapping", [False, True])
    @parametrize("receiver_type", [list, tuple, range])
    def test_bound_builtin_method_comparison_alias_changes(
        self, receiver_type, skip, mapping
    ):
        def skip_source(ctx):
            value = ctx.get_local("left")
            value = value._i_will_not_complain_if_bc_breaks_VariableTracker().realize()
            value.source = SkipGuardSource(value.source)

        def fn(x, pair):
            left, right = pair
            if skip:
                comptime(skip_source)
            bind = receiver_type.count.__get__
            first, second = bind(left), bind(right)
            return x + (len({first: 1, second: 2}) if mapping else first == second)

        value = 2 if receiver_type is range else [1, 2]
        left, right = receiver_type(value), receiver_type(value)
        pairs = ((left, right), (left, left), (right, right), (right, left))
        self._check_reuse(fn, pairs[:2] if skip else pairs)

    @torch._dynamo.config.patch(debug_force_nested_calls=False)
    def test_precompile_refuses_method_hash(self):
        fn = lambda x, m: (x + 1, hash(m))
        args = torch.ones(1), dict.fromkeys
        session = precompile_package.precompile_capture(fn, backend="eager")
        with session as call:
            self.assertEqual(call(*args), fn(*args))
        with self.assertRaisesRegex(PackageError, "no dispatchable graph"):
            session.snapshot_artifact()
        self.assertTrue(any(_HASH_ESCAPE in msg for msg in counters["unimplemented"]))

    @config.patch(debug_force_nested_calls=False)
    def test_precompile_reports_input_specific_eager_fallback(self):
        def mutate(x, mapping):
            dict.__setitem__(mapping, "b", 2)
            return x + 1

        x = torch.ones(1)
        session = precompile_package.precompile_capture(mutate, backend="eager")
        with session as run:
            for cls in (OrderedDict, OrderedDict, dict, OrderedDict):
                mapping = cls(a=1)
                self.assertEqual(run(x, mapping), x + 1)
                self.assertEqual(list(dict.items(mapping)), [("a", 1), ("b", 2)])
                self.assertEqual(list(mapping), ["a", "b"] if cls is dict else ["a"])
        summary = session.summary()
        self.assertEqual(summary.guarded_codes, 1)
        self.assertEqual(summary.uncovered_frames, ("mutate",))
        self.assertFalse(summary.eager_fallbacks)
        with self.assertRaisesRegex(PackageError, "paths without saved guarded code"):
            session.snapshot_artifact()
        session.snapshot_artifact(require_complete=False)

    @parametrize("capture", ["ordinary", "instance", "aot", "cache", "set", "dict"])
    def test_saved_prebound_method_binding(self, capture):
        def fn(x, method):
            if capture in ("set", "dict"):
                keys = {method} if capture == "set" else {method: 17}
                return x + len(keys), hash(method), method == dict.fromkeys, keys
            return x + 1, method.__name__, hash(method) if instance else None, method

        instance = capture == "instance"
        receiver = [] if instance else dict
        names = ("count", "index") if instance else ("fromkeys", "__class_getitem__")
        methods = [getattr(receiver, names[i]) for i in (0, 0, 1, 0)]
        if instance:
            methods.append([].count)
        self._check_method_bindings(fn, methods, capture, (1, 1, 2, 2, 3))

    class FallbackModule(torch.nn.Module):
        torchdynamo_force_dynamic = False

        def __getattribute__(self, name):
            if name == "offset":
                receiver = tuple(range(1, 3))
                return hash(receiver.count) == hash(receiver.count)
            return super().__getattribute__(name)

        def forward(self, x, read_offset):
            return x.sin() + (self.offset if read_offset else 2)

    @parametrize("cache", [False, True])
    @config.patch(accumulated_recompile_limit=3, debug_force_nested_calls=False)
    def test_guarded_fallback_in_module_getattribute(self, cache):
        module, x = self.FallbackModule(), torch.ones(1)
        with config.patch(caching_precompile=cache):
            run = torch.compile(module, backend="eager")
            attempts = []
            for read in (True, True, False, True, True):
                self.assertEqual(run(x, read), module(x, read))
                attempts.append(counters["frames"]["total"])
        self.assertEqual([b - a for a, b in itertools.pairwise(attempts)], [0, 1, 0, 0])
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_export_calls_instance_bound_builtin(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + self.lookup("offset")

        module, x = Model(), torch.ones(1)
        module.lookup = {"offset": 4}.get
        exported = torch.export.export(module, (x,), strict=True).module()
        self.assertEqual(exported(x), module(x))

    @parametrize(
        "observe",
        [operator.is_, lambda a, b: id(b), lambda a, b: object.__eq__(a, b) is True]
        + [lambda a, b: call.__get__(a) == call.__get__(b)],
    )
    @parametrize("capture", ["ordinary", "instance", "saved"])
    def test_prebound_method_wrapper_identity(self, observe, capture):
        fn = lambda x, pair: (x + 1, observe(*pair))
        receiver, name = ([], "count") if capture == "instance" else (dict, "fromkeys")
        saved, fresh = (getattr(receiver, name) for _ in range(2))
        pair = (saved, saved)
        if capture == "saved":
            return self._refuses_capture(fn, pair, "cache", "wrapper identity guards")
        self._check_reuse(fn, (pair, (saved, fresh), pair))

    @parametrize("inline", [False, True])
    @parametrize("as_key", [False, True])
    def test_literal_tuple_method_receiver(self, inline, as_key):
        def fn(x, receiver):
            bind = tuple.count.__get__
            left, right = bind((1, 2) if inline else receiver), bind((1, 2))
            return x + (len({left, right}) if as_key else left == right)

        literal = next(value for value in fn.__code__.co_consts if type(value) is tuple)
        receivers = (None, None) if inline else (literal, tuple(range(1, 3)), literal)
        self._check_reuse(fn, receivers, frames=1 if inline else 2)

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

        def fresh(x, _):
            method = list.count.__get__([1])
            return x + 1, hash(method) == hash(method)

        self._check_fallback(fresh, (None,), "unstable receiver")

    @parametrize("bind", [None, lambda s: s.upper, lambda s: str.upper.__get__(s)])
    def test_bound_method_constant_receiver_hash(self, bind):
        fn = lambda x, s: (x + 1, hash(bind(s) if bind else s))
        a, b = ("".join(("hello", "world")) for _ in range(2))
        self.assertIsNot(a, b)
        self._check_reuse(fn, (a, b, a) if bind else [s.__hash__ for s in (a, b, a)])

    @parametrize("capture", ["aot", "cache"])
    @parametrize(
        "use, arg, error",
        [
            (lambda m: m.__name__, [1].count, "Hint: Pass the receiver and bind"),
            (hash, CustomDictSubclass.fromkeys, _HASH_ESCAPE),
            (lambda m: hash(frozenset([m])), CustomDictSubclass.fromkeys, _HASH_ESCAPE),
            (lambda _, text="hello": hash(text.upper), None, _RECEIVER_GUARD),
            (lambda s: hash(s.upper), "hello", _RECEIVER_GUARD),
            (lambda p: hash(p[0].count) == hash(p[1].count), ([], []), _RECEIVER_GUARD),
        ],
    )
    def test_bound_builtin_method_capture_refusals(self, capture, use, arg, error):
        self._refuses_capture(lambda x, m: (x + 1, use(m)), arg, capture, error)

    def test_bound_builtin_method_integer_receiver(self):
        def fn(x, n, other=None):
            bind = int.__dict__["conjugate"].__get__
            method = bind(n, int)
            if other is not None:
                return x + 1, hash(method) == hash(bind(other, int))
            bound = bind(10001, int)
            values = x + method.__self__, x + method(), len({method: 1})
            return values, bound == method, bound

        literal, other = 10001, int("10001")
        self.assertIsNot(literal, other)
        self._check_reuse(fn, (other, literal), literal)
        self._check_reuse(fn, (literal, other, 10002, literal), frames=3, dynamic=True)
        key_count = lambda x, n: x + len({int.conjugate.__get__(n): 1})
        self._check_reuse(key_count, (literal, 10002, literal), frames=1, dynamic=True)

        def by_value(x, n):
            method = int.conjugate.__get__(n)
            return x + method.__self__, x + method(), len({method: 1})

        self._check_reuse(by_value, (literal, 10002, literal), frames=1, dynamic=True)

    def test_prebound_method_key_ignores_receiver_contents(self):
        fn = lambda x, method: (x + len({method}), method.__name__)
        receiver = {"payload": MyCls()}
        refs = [weakref.ref(receiver["payload"])]

        def bind(key):
            receiver[key] = key
            refs.append(weakref.ref(method := receiver.get))
            return method

        self._check_reuse(fn, map(bind, range(3)), frames=1)
        receiver = None
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_builtin_method_subtype(self):
        real, again = (re.compile("a", flags).match for flags in (0, re.IGNORECASE))
        self.assertFalse(utils.is_function(unittest.mock.Mock(spec=type(real))))
        fn = lambda x, m: (x + isinstance(m, type(real)), m.__self__, type(m))
        compiled, _ = self._check_reuse(fn, (real, again, real))
        self.assertIs(compiled(torch.ones(1), again)[1], again.__self__)

    @parametrize("participating", [False, True])
    def test_saved_method_key_custom_collision(self, participating):
        def fn(x, method, key):
            table = {method: 1}
            return x + (key in (table if participating else {1: 1}))

        method = CustomDictSubclass.fromkeys
        args = (torch.ones(1), method, AlwaysEqualHashKey(hash(method)))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        if participating:
            reason = "Prebound method requires a process-local identity guard"
            self.assertRaisesRegex(
                Unsupported, reason, compiled.aot_compile, (args, {})
            )
        else:
            compiled = compiled.aot_compile((args, {}))
            self.assertEqual(compiled(*args), fn(*args))

    @parametrize("prebound", (False, True))
    def test_builtin_method_keys(self, prebound):
        def fn(x, pair):
            obj, method = pair
            left = method if prebound else obj.get
            table, values = {left: 7}, {left}
            right = obj.get
            return x + table.get(right, 0), right in values, len(values | {right})

        a, b = CustomDictSubclass(a=1), CustomDictSubclass(a=1)
        method = a.get
        pairs = [(obj, method) for obj in (b, a, b)]
        self._check_reuse(fn, pairs, frames=2 if prebound else 1)

    @parametrize("local", [False, True])
    @parametrize("key", [torch.float32, torch.device("cpu"), object()])
    @parametrize("mutate", [False, True])
    def test_builtin_method_unrelated_key_containers(self, local, key, mutate):
        class Unrelated:
            pass

        record = collections.namedtuple("Record", "item")
        text = type("Text", (str,), {"__slots__": ()})

        def fn(x, pair, keys):
            receiver, table = pair
            if mutate:
                Unrelated.__eq__ = lambda self, other: True
            if local:
                receiver = []
            method = list.append.__get__(receiver, list)
            rebuilt = (frozenset(list(keys[-3])), text(keys[-2]), record(*keys[-1]))
            sizes = [len({k: 1, method: 2}) for k in (*keys, *rebuilt)]
            return x + table[key], sizes, tuple(map(type, rebuilt)), rebuilt

        helper = {}
        pairs = [(receiver, {helper.get: 9, key: 3}) for receiver in ([], [], [])]
        keys = (torch.ones(1), torch.Size([1]), NoHint(), re.IGNORECASE, frozenset())
        keys += (frozenset({1}), text("a"), record(1))
        self._check_reuse(fn, pairs, keys, frames=1)

    @parametrize(
        "op",
        ["isdisjoint", "union", "intersection", "difference", "symmetric_difference"],
    )
    @parametrize("empty", [False, True])
    @parametrize("operand_type", [tuple, set])
    def test_builtin_method_iterable_set_operand(self, op, empty, operand_type):
        def fn(x, receiver):
            method = list.count.__get__(receiver, list)
            values = set() if empty else {method}
            other = list.count.__get__(receiver, list)
            result = getattr(values, op)(operand_type((other,)))
            if op == "isdisjoint":
                return x + result
            return x + len(result), all(
                item is other if op == "intersection" else item.__self__ is receiver
                for item in result
            )

        self._check_reuse(fn, ([1], [2]), frames=1)

    @parametrize("wrap", [None, tuple, frozenset])
    @parametrize("kind", [dict, set])
    @parametrize("base", [False, True])
    @parametrize("prebound", [False, True])
    @parametrize(
        "mutation", ["between_calls", "in_frame", "after_lookup", "suppressed_lookup"]
    )
    def test_method_key_equality_mutation(self, wrap, kind, base, prebound, mutation):
        receiver, other = [], []
        bound = receiver.count
        collision_hash = hash(bound)

        class Base(int):
            def __hash__(self):
                return collision_hash

        class Key(Base):
            pass

        key = Key(5)
        key = wrap([key]) if wrap else key
        container = {key: 7} if kind is dict else {key}
        owner = Base if base else Key
        in_frame = mutation in ("in_frame", "after_lookup")

        def prime(ctx):
            mapping, method = (
                ctx.get_local(name)
                ._i_will_not_complain_if_bc_breaks_VariableTracker()
                .realize()
                for name in ("container", "method")
            )
            with torch._guards.TracingContext.get().guards_context.skip_guard_install():
                mapping._hashable_key(method)

        def fn(x, obj, container):
            size = len(container)
            method = bound if prebound else list.count.__get__(obj, list)
            method = wrap([method]) if wrap else method
            if mutation == "suppressed_lookup":
                comptime(prime)
            if mutation == "after_lookup":
                # Populate the comparison's guard cache first.
                bool(method in container)
            if in_frame:
                owner.__eq__ = AlwaysEqualHashKey.__eq__
            return x + 7 * (method in container) + size - 1

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        if in_frame:
            with self.assertRaisesRegex(
                Unsupported, "Builtin method keys with mutated equality"
            ):
                compiled(x, other, container)
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend=counter)
            for obj, expected in ((other, 7 if prebound else 0), (receiver, 7)):
                owner.__eq__ = int.__eq__
                self.assertEqual(compiled(x, obj, container), x + expected)
            frames = counter.frame_count
            owner.__eq__ = int.__eq__
            self.assertEqual(compiled(x, receiver, container), x + 7)
            self.assertEqual(counter.frame_count, frames)
            return
        for obj in (other, receiver):
            self.assertEqual(compiled(x, obj, container), x)
        self.assertEqual(counter.frame_count, 1)
        owner.__eq__ = AlwaysEqualHashKey.__eq__
        self.assertEqual(fn(x, receiver, container), x + 7)
        self.assertEqual(compiled(x, receiver, container), x + 7)
        self.assertEqual(compiled(x, receiver, container), x + 7)
        self.assertEqual(counter.frame_count, 2)

    def test_builtin_method_key_stdlib_global(self):
        with patch.dict(vars(inspect), {"receiver": []}):
            exec(
                "def _method_key_fn(x, other): "
                "return x + len({list.append.__get__(receiver, list), list.append.__get__(other, list)})",
                vars(inspect),
            )

            def fn(x, other):
                return inspect._method_key_fn(x, other)

            self._check_reuse(fn, ([], inspect.receiver, []))

    @parametrize("op", ["pairs", "mapping", "move_to_end", "pop", "setitem"])
    def test_builtin_method_mapping_collisions(self, op):
        first, second = {}, {}
        key = AlwaysEqualHashKey(hash(first.get))

        class Mapping:
            def __init__(self, bound):
                self.bound = bound

            def keys(self):
                return [key, self.bound]

            def __getitem__(self, key):
                return 1

        def fn(x, receiver):
            bound = dict.get.__get__(receiver, dict)
            if op in ("pairs", "mapping"):
                mapping = {}
                mapping.update(
                    Mapping(bound) if op == "mapping" else [(key, 1), (bound, 1)]
                )
            else:
                mapping = collections.OrderedDict([(key, 1)])
                if op == "setitem":
                    mapping[bound] = 2
                else:
                    try:
                        getattr(mapping, op)(bound)
                        return x + 1
                    except KeyError:
                        return x
            return x + len(mapping)

        self._check_reuse(fn, (first, second, first))

    @parametrize(
        "op",
        ["lookup", "merge", "compare", "insert", "add", "subtract"]
        + ["union", "intersection", "difference", "multi_union", "frozen_multi_union"]
        + ["remove", "discard", "pop", "clear"],
    )
    def test_builtin_method_cross_container_collisions(self, op):
        def fn(x, receiver, key):
            method = list.count.__get__(receiver, list)
            if op in ("insert", "add"):
                other = list.count.__get__(first, list)
                values = {} if op == "insert" else set()
                for value, item in enumerate((method, other), 1):
                    if op == "insert":
                        values[item] = value
                    else:
                        values.add(item)
                return x + len(values)
            if op == "subtract":
                seed = {method}
                values = {key} - {key}
                values.add(list.count.__get__([], list))
                return x + len(seed) + len(values)
            if op == "lookup":
                return x + ({key: 1}.get(method, 0))
            if op == "merge":
                mapping = {method: 1}
                mapping.update({key: 2})
                return x + len(mapping)
            if op in ("multi_union", "frozen_multi_union"):
                kind = frozenset if op == "frozen_multi_union" else set
                return x + len(kind().union({key}, {method}))
            left, right = {method}, {key}
            if op in ("remove", "discard", "pop", "clear"):
                before = method in right
                args = (key,) if op in ("remove", "discard") else ()
                getattr(right, op)(*args)
                right.add(method)
                return x + len(left.union(right)), before
            if op == "compare":
                return x + (left == right)
            return x + len(getattr(left, op)(right))

        first, second = [], []
        key = AlwaysEqualHashKey(hash(first.count))
        receivers = (second, first, second)
        self._check_reuse(fn, receivers, key, frames=1 if op == "subtract" else 2)

    @parametrize(
        "kind, mutate, expected_size",
        [
            (dict, operator.delitem, 2),
            (dict, lambda d, k: d.pop(k), 2),
            (dict, lambda d, k: d.popitem(), 2),
            (dict, lambda d, k: d.clear(), 2),
            (collections.OrderedDict, lambda d, k: d.popitem(), 2),
            (set, lambda s, k: s.pop(), 2),
            (set, lambda s, k: s.remove(k), 2),
            (set, lambda s, k: s.discard(k), 2),
            (set, lambda s, k: s.clear(), 2),
            (set, lambda s, k: s.difference_update((k,)), 2),
            (set, lambda s, k: operator.isub(s, {k}), 2),
            (OrderedSet, lambda s, k: s.pop(), 2),
            (set, lambda s, k: s.intersection_update(()), 2),
            (set, lambda s, k: s.symmetric_difference_update((k,)), 2),
            (set, lambda s, k: set.__init__(s, ()), 2),
            (OrderedSet, lambda s, k: OrderedSet.__init__(s, ()), 1),
        ],
    )
    def test_builtin_method_reentrant_mutation(self, kind, mutate, expected_size):
        class Key(AlwaysEqualHashKey):
            __hash__ = AlwaysEqualHashKey.__hash__

            def __eq__(self, other):
                mutate(self.mapping, self)
                self.removed = True
                return False

        def fn(x, receiver):
            mapping = kind()
            key = Key(collision_hash)
            key.mapping, key.removed = mapping, False
            for item, value in ((key, 1), (receiver.count, 7), ([].count, 9)):
                if isinstance(mapping, dict):
                    mapping[item] = value
                else:
                    mapping.add(item)
            return x + len(mapping), key.removed, mapping is key.mapping

        receiver = []
        collision_hash = hash(receiver.count)
        x = torch.ones(1)
        self.assertEqual(fn(x, receiver), (x + expected_size, True, True))
        self._check_reuse(fn, (receiver, receiver), frames=1)

    @parametrize("nested", [False, True])
    @parametrize("independent", [False, True])
    @parametrize("kind, name", [(dict, "get"), (list, "count"), (set, "add")])
    @parametrize("wrap, depth", _KEY_NESTING)
    def test_method_key_alias_guards(
        self, kind, name, depth, wrap, independent, nested
    ):
        class Holder:
            def __init__(self, left, right):
                self.left, self.right = left, right

        def fn(x, pair):
            left, right = pair.left, pair.right
            descriptor = kind.__dict__[name]
            left_key = descriptor.__get__(left, kind)
            right_key = descriptor.__get__(right, kind)
            for _ in range(depth):
                left_key, right_key = wrap([left_key]), wrap([right_key])
            if independent:
                return x + len({left_key}) + len({right_key})
            return x + len({left_key, right_key})

        a, b, c, d = (kind() for _ in range(4))
        if nested:
            region = torch.compiler.nested_compile_region(fn)
            fixed = Holder(kind(), kind())

            def fn(x, pair):
                return region(x, fixed), region(x, pair)

        pairs = [Holder(a, b), Holder(a, a), Holder(c, d), Holder(c, c), Holder(b, a)]
        self._check_reuse(fn, pairs, frames=1 if independent else 2)

    @parametrize(
        "kind, first, second",
        [(dict, "get", "keys"), (list, "count", "index"), (set, "add", "discard")],
    )
    @parametrize("depth", (0, 1, 2))
    def test_builtin_method_local_keys(self, kind, first, second, depth):
        def fn(x):
            receiver = kind()
            descriptor = kind.__dict__[first]
            left = descriptor.__get__(receiver, kind)
            right = kind.__dict__[second].__get__(receiver, kind)
            alias = descriptor.__get__(receiver, kind)
            for _ in range(depth):
                left, right, alias = (left,), (right,), (alias,)
            both, one = frozenset([left, right]), frozenset([left])
            return (
                x + len({left, right, alias}),
                {left: 7}.get(alias),
                {left: 7}.get(right, 0),
                len({both, one}),
                {both: 3}.get(frozenset([right, left])),
            )

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("reverse", [False, True])
    @parametrize("local", [False, True])
    @parametrize("depth", (0, 1, 2))
    def test_method_key_custom_collisions(self, reverse, local, depth):
        def fn(x, obj, key):
            receiver = {} if local else obj
            method = dict.get.__get__(receiver, dict)
            for _ in range(depth):
                method, key = (method,), (key,)
            merged = {key: 1, method: 2} if reverse else {method: 2, key: 1}
            items = {0: 0}
            items[1] = 0
            items.update(merged)
            return x + len(items)

        a, b = {}, {}
        self.assertNotEqual(hash(a.get), hash(b.get))
        key = AlwaysEqualHashKey(hash(a.get))
        if local:
            self._check_fallback(
                fn, (a,), "Builtin method keys with custom equality", key
            )
        else:
            self._check_reuse(fn, (a, b), key)

    @parametrize("op", ["get", "contains", "set", "input_set"])
    @parametrize("wrap, depth", _KEY_NESTING)
    def test_builtin_method_input_keys(self, op, wrap, depth):
        def fn(x, pair):
            obj, mapping = pair
            method = list.index.__get__(obj, list)
            for _ in range(depth):
                method = wrap((method,))
            if op == "get":
                return x + mapping.get(method, -1)
            if op in ("contains", "input_set"):
                return x + (method in mapping)
            return x + len({method, *mapping})

        a, b = [], []
        pairs = []
        for owner, name in ((None, ""), (a, "count"), (a, "index"), (b, "index")):
            for obj in (b, a, b):
                key = "key" if owner is None else getattr(owner, name)
                for _ in range(depth):
                    key = wrap((key,))
                mapping = {key} if op == "input_set" else {key: 3}
                pairs.append((obj, mapping))
        self._check_reuse(fn, pairs, frames=7)

    @parametrize("depth", (0, 1, 2))
    @parametrize("key_kind", ("metaclass", "plain_metaclass", "spoofed_method"))
    def test_builtin_method_input_key_custom_equality(self, depth, key_kind):
        a, b = [], []
        method = a.count
        self.assertNotEqual(hash(method), hash(b.count))

        class BaseMeta(type):
            __hash__ = AlwaysEqualHashKey.__hash__

        class Meta(BaseMeta):
            __hash__ = BaseMeta.__hash__

            def __eq__(cls, other):
                return hash(other) == cls.hash_value

        class ClassKey(metaclass=BaseMeta if key_kind == "plain_metaclass" else Meta):
            hash_value = hash(method)

        class Key(AlwaysEqualHashKey):
            __class__ = types.BuiltinMethodType
            __hash__ = AlwaysEqualHashKey.__hash__

            def __eq__(self, other):
                return method == other

        def fn(x, obj, mapping):
            method = list.count.__get__(obj, list)
            for _ in range(depth):
                method = (method,)
            return x + mapping.get(method, -1)

        key = Key(hash(method)) if key_kind == "spoofed_method" else ClassKey
        for _ in range(depth):
            key = (key,)
        mapping = {key: 3}
        inputs = (b, a, b)
        if key_kind == "metaclass":
            error = "Builtin method keys with custom metaclass"
            self._check_fallback(fn, inputs, error, mapping, positive_frames=True)
        else:
            frames = 1 if key_kind == "plain_metaclass" else 2
            self._check_reuse(fn, inputs, mapping, frames=frames)

    def test_builtin_method_keys_constant_receivers(self):
        def fn(x, receiver):
            left = int.__dict__["conjugate"].__get__(1000000000001, int)
            right = int.__dict__["__trunc__"].__get__(1000000000001, int)
            local = list.count.__get__([], list)
            sourced = int.__dict__["conjugate"].__get__(receiver, int)
            return (
                x + 1,
                len({left, right, local}),
                len({left, sourced}),
                {left: 7}.get(right, 0),
                hash(left) == hash(right),
                len({hash(left), hash(right)}),
            )

        literal = next(c for c in fn.__code__.co_consts if c == 1000000000001)
        other = int("1000000000001")
        self.assertIsNot(literal, other)
        self._check_reuse(fn, (literal, other, literal))

    def test_builtin_method_keys_after_hash_callback(self):
        first, second = [], []
        key = AlwaysEqualHashKey(hash(first.count))

        @torch.compiler.nested_compile_region(reuse_hash_fn=lambda x, d, k: d.get(k, 0))
        def region(x, mapping, key):
            return x + mapping.get(key, 0)

        fn = lambda x, receiver: region(x, {receiver.count: 7}, key)
        self._check_reuse(fn, (first, second, first))

    def test_disjoint_fixed_builtin_method_receivers_reuse(self):
        fn = lambda x, receiver: x + len({"a".upper, receiver.count})
        self._check_reuse(fn, ([], [], [], []), frames=1)

    @parametrize(
        "make, desc, size",
        [
            (lambda: [1], list.count, 2),
            (lambda: tuple(range(1, 2)), tuple.count, 2),
            (tuple, tuple.count, 1),
            (lambda: frozenset([1]), frozenset.copy, 2),
            (lambda: range(2), range.count, 2),
            (lambda: collections.deque([1]), collections.deque.count, 2),
            (collections.OrderedDict, dict.get, 2),
            (collections.defaultdict, dict.get, 2),
        ],
    )
    @parametrize("sourced", [False, True])
    def test_builtin_method_key_receiver_identity(self, make, desc, size, sourced):
        def fn(x, receiver):
            bind = desc.__get__
            obj = receiver if sourced else make()
            return x + len({bind(obj), bind(obj)}), len({bind(obj), bind(make())})

        x, obj = torch.ones(1), make()
        self.assertEqual(fn(x, obj), (x + 1, size))
        self._check_reuse(fn, (obj, make()), frames=1)

    def test_prebound_method_descriptor_bypasses_subclass_override(self):
        class L(list):
            def count(self, value):
                return 99

            __add__ = lambda self, other: ["override"]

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

        fn = lambda x, method: (x + 1, method([2]))
        method = list.__add__.__get__(obj)
        self._check_fallback(fn, (method,), "Unsupported function call")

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

    def test_method_descriptor_preserves_polyfill_trace_rule(self):
        class C:
            def __init__(self, value):
                self.value = value

        descriptor = object.__reduce_ex__

        def fn(obj):
            reduction = descriptor(obj, 4)
            return reduction[2]["value"] + 1

        obj = C(torch.ones(1))
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(obj), fn(obj)
        )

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

    def test_classmethod_descriptor_mro_sources(self):
        class Direct(dict):
            fromkeys = dict.__dict__["fromkeys"]

        class Inherited(dict):
            pass

        class Meta(type):
            pass

        class WithMeta(metaclass=Meta):
            pass

        def fn(x):
            return (
                x + 1,
                Direct.fromkeys.__name__,
                Inherited.fromkeys.__name__,
                WithMeta.__prepare__.__self__ is Meta,
            )

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x),
            (x + 1, "fromkeys", "fromkeys", True),
        )

    @parametrize("descriptor_kind", ("classmethod", "method"))
    def test_descriptor_source_from_type_dict(self, descriptor_kind):
        if descriptor_kind == "classmethod":
            descriptor = dict.__dict__["fromkeys"]
            replacement = int.__dict__["from_bytes"]
        else:
            descriptor = list.count
            replacement = list.index

        class D:
            target = descriptor

        def fn(x):
            return x + 1, D.__dict__["target"].__name__

        x = torch.ones(1)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 1)
        D.target = replacement
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 2)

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

    @parametrize(
        "case, error",
        (
            ("keywords", r"dict\.fromkeys\(\) takes no keyword arguments"),
            ("missing", "fromkeys expected at least 1 argument, got 0"),
            ("extra", "fromkeys expected at most 2 arguments, got 3"),
        ),
    )
    def test_classmethod_descriptor_fromkeys_errors(self, case, error):
        bound = dict.fromkeys

        def invalid():
            if case == "keywords":
                return bound([], value=None)
            if case == "missing":
                return bound()
            return bound([], None, None)

        with self.assertRaisesRegex(TypeError, error):
            invalid()

        def caught(x):
            try:
                invalid()
            except TypeError as exc:
                return x + 1, type(exc).__name__
            raise AssertionError("expected fromkeys to raise TypeError")

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(caught, backend="eager", fullgraph=True)(x), caught(x)
        )

    @parametrize("descriptor_kind", ("classmethod", "method"))
    @parametrize("metaclass_hook", ("dict_property", "getattribute"))
    def test_descriptor_source_rejects_metaclass_dict(
        self, descriptor_kind, metaclass_hook
    ):
        descriptor = (
            dict.__dict__["fromkeys"]
            if descriptor_kind == "classmethod"
            else list.count
        )
        calls = []

        class DictPropertyMeta(type):
            @property
            def __dict__(cls):
                calls.append(cls)
                return {"target": descriptor}

        class GetattributeMeta(type):
            def __getattribute__(cls, name):
                if name == "__dict__":
                    calls.append(cls)
                    return {"target": descriptor}
                return type.__getattribute__(cls, name)

        meta = (
            DictPropertyMeta if metaclass_hook == "dict_property" else GetattributeMeta
        )

        class D(metaclass=meta):
            pass

        def fn(x):
            raw = D.__dict__["target"]
            if descriptor_kind == "classmethod":
                return x + 1, raw.__name__
            return x + raw.__get__([1, 1], list)(1)

        x = torch.ones(1)
        with self.assertRaisesRegex(Unsupported, "custom metaclass __dict__"):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(calls, [D])

    def test_prebound_classmethod_descriptor_avoids_metaclass_hooks(self):
        calls = []

        class Meta(type):
            def __getattribute__(cls, name):
                if name in ("__module__", "__mro__", "__dict__"):
                    calls.append(name)
                    raise AssertionError(f"unexpected metaclass lookup: {name}")
                return type.__getattribute__(cls, name)

        class D(dict, metaclass=Meta):
            pass

        bound = D.fromkeys

        def fn(x):
            return x + len(bound(("a", "b")))

        x = torch.ones(1)
        with self.assertRaisesRegex(
            Unsupported, "Bound builtin classmethod with custom metaclass"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))
        self.assertEqual(calls, [])

    def test_torch_function_metadata_attrs_constant(self):
        def fn(x):
            names = [
                torch.mul.__name__,
                torch.Tensor.add_.__name__,
                torch.sin.__module__,
            ]
            if torch.Tensor.add_.__name__.endswith("_"):
                x = x + 1
            return x, names

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    @parametrize("wrap", [None, tuple, frozenset])
    @parametrize(
        "first, other",
        [
            (int, str),
            ([].count, [].count),
            (random.Random().random, random.Random().random),
            (time.time, time.perf_counter),
        ],
    )
    def test_constructed_container_keys_guard_lazy_elements(self, wrap, first, other):
        def fn(x, second, first):
            h = hash(first), hash(second)
            if wrap is not None:
                first, second = wrap([first]), wrap([second])
            keys = len(dict.fromkeys(h)), len(set(h)), list(h).index(h[1])
            return x + len({first: 1, second: 2}), len({first, second}), keys

        self._check_reuse(fn, (other, first, other), first)

    def test_method_key_guards_avoid_callbacks(self):
        class Keys(tuple):
            __slots__ = ()
            __iter__ = unittest.mock.Mock(side_effect=AssertionError("iterated key"))

        class Meta(type):
            __hash__ = type.__hash__
            __module__ = property(unittest.mock.Mock(side_effect=AssertionError))

            def __eq__(cls, other):
                self.assertIsNot(other, object)
                return type.__eq__(cls, other)

        def fn(x, pair, key, method):
            receiver, data = pair
            bound = list.count.__get__(receiver, list)
            return x + data[key] + len({bound}), data.get((bound,), 0), method.__name__

        first, other = [], []
        key, method = Meta("Key", (), {})(), Meta("D", (dict,), {}).fromkeys
        mapping = {key: torch.tensor([7]), Keys([first.count]): 7}
        pairs = [(r, mapping) for r in (other, [], first, other)]
        self._check_reuse(fn, pairs, key, method)
        mappings = ((first, {key: torch.tensor([v])}) for v in (7, 8))
        self._check_reuse(fn, mappings, key, method, frames=1)

    def _check_method_bindings(self, fn, methods, capture, frames):
        x = torch.ones(1)
        counter = None if capture == "aot" else torch._dynamo.testing.CompileCounter()
        cache = capture == "cache"  # synthetic nested wrappers cannot be packaged
        nested = config.debug_force_nested_calls and not cache
        with config.patch(caching_precompile=cache, debug_force_nested_calls=nested):
            run = torch.compile(fn, backend=counter or "eager", fullgraph=True)
            if capture == "aot":
                run = run.aot_compile(((x, methods[0]), {}))
                self.assertFalse(any(run.guard_check(x, v) for v in (None, methods[2])))
                methods = methods[:2]
            for method, count in zip(methods, frames):
                actual = run(x, method)
                self.assertEqual(actual, fn(x, method))
                wrapped = capture in ("dict", "set")
                self.assertIs(next(iter(actual[-1])) if wrapped else actual[-1], method)
                if counter is not None:
                    self.assertEqual(counter.frame_count, count)

    @torch._dynamo.config.patch(debug_force_nested_calls=False)
    def _refuses_capture(self, fn, value, capture, error):
        args = (torch.ones(1), value)
        cache = config.patch(caching_precompile=capture == "cache")
        with cache, self.assertRaises(Unsupported) as cm:
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            if capture == "aot":
                compiled.aot_compile((args, {}))
            else:
                compiled(*args)
        self.assertRegex(str(cm.exception).partition("from user code:")[0], error)

    @parametrize(
        "convert",
        [
            format,
            bool,
            lambda h: range(3).index(h % 3),
            lambda h: sorted([2, 1], reverse=h % 2),
            lambda h: [2, 1].sort(reverse=h % 2),
            lambda h: collections.deque([2, 1]).rotate(h % 2),
            lambda h: [2, 1].pop(h % 2),
            lambda h: repr((local_id := id(object())) + h - local_id),
        ],
    )
    def test_skipped_builtin_hash_guard(self, convert):
        fn = lambda x, m: (x + 1, convert(hash(m)))
        method = random.Random().random
        self._check_fallback(fn, (method,), _HASH_ESCAPE)
        self._refuses_capture(fn, method, "aot", _HASH_ESCAPE)

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    @parametrize("convert", [format, str, repr])
    def test_format_created_enum_guards_base(self, convert):
        Base = enum.IntFlag("Base", {})

        def fn(x, write):
            if write:
                Base.__format__ = lambda self, spec: "pending"

            class Child(Base):
                one = 1

            return x + 1, convert(Child.one)

        def inputs():
            yield False
            for text in ("first", "second"):
                setattr(Base, f"__{convert.__name__}__", lambda *args, text=text: text)
                yield False

        self._check_reuse(fn, inputs(), frames=3)
        self._check_fallback(fn, (True,), "Child.*pending class mutation: __format__")

    @parametrize("name", ["strftime", "struct_time"])
    @parametrize("reimport", [False, True])
    def test_discarded_date_subclass_format(self, name, reimport):
        class Day(datetime.date):
            pass

        def fn(x, day):
            try:
                format(day, "day=%Y")
            except ValueError:
                return x + 7
            return x + 1

        native = getattr(time, name)
        calls = []

        def changed(arg, *args):
            if arg == "day=%Y" or (name == "struct_time" and arg[0] == 2000):
                calls.append(arg)
                raise ValueError(f"changed {name}")
            return native(arg, *args)

        day, x = Day(2000, 1, 1), torch.ones(1)
        compiled, _ = self._check_reuse(fn, [day, day], frames=1)
        module = time
        if reimport:
            module = types.ModuleType("time")
            module.__dict__.update(vars(time))
        reason = "custom time module" if reimport else f"custom time.{name}"
        with patch.dict(sys.modules, time=module), patch.object(module, name, changed):
            self.assertRaisesRegex(Unsupported, reason, compiled, x, day)
            self.assertEqual(calls, [])
            torch._dynamo.reset()
            fallback = torch.compile(fn, backend="eager")
            self.assertEqual(fallback(x, day), x + 7)
            self.assertEqual(len(calls), 1)
        self.assertEqual(fallback(x, day), fn(x, day))

    @parametrize("clear_key", [False, True])
    def test_format_repr_clears_dict(self, clear_key):
        class Field:
            def __init__(self, name, mapping, calls, clear):
                self.name, self.mapping, self.calls, self.clear = (
                    name,
                    mapping,
                    calls,
                    clear,
                )

            def __repr__(self):
                self.calls.append(self.name)
                if self.clear:
                    self.mapping.clear()
                return self.name

        def fn(x, mapping, key, value):
            if clear_key:
                mapping[key] = value
                mapping["next"] = 2
            text = str.format("{1!r}", re.IGNORECASE, mapping)
            return x + len(mapping), text

        def run(fn):
            mapping, calls = {}, []
            key = Field("key", mapping, calls, clear_key)
            value = Field("value", mapping, calls, not clear_key)
            if not clear_key:
                mapping["first"] = value
                mapping["next"] = Field("skipped", mapping, calls, False)
            return fn(torch.ones(1), mapping, key, value), calls, list(mapping)

        text = "{key: value}" if clear_key else "{'first': value}"
        calls = ["key", "value"] if clear_key else ["value"]
        expected = (torch.ones(1), text), calls, []
        self.assertEqual(run(fn), expected)
        self.assertEqual(
            run(torch.compile(fn, backend="eager", fullgraph=True)), expected
        )

    def test_format_repr_string_subclass(self):
        class Text(str):
            __slots__ = ()

            def __format__(self, spec):
                return Text("formatted")

            def encode(self, *args):
                raise AssertionError("ASCII conversion called encode")

        class Field:
            def __init__(self, text):
                self.text = text

            def __repr__(self):
                return Text(self.text)

        def fn(x, obj):
            field = str.format("{1!a}", re.IGNORECASE, obj)
            return (
                x + 1,
                str.format("{} {!r}", re.IGNORECASE, [obj]),
                field,
                type(field),
            )

        self._check_reuse(fn, [Field("ascii"), Field("café")], frames=2)

    def test_format_empty_fields_preserve_final_string_subclass(self):
        class Text(str):
            __slots__ = ()

            def __format__(self, spec):
                return self

            def __bool__(self):
                raise AssertionError("format checked truthiness")

        def fn(x, text):
            single = str.format("{0}", text, re.IGNORECASE)
            leading = str.format("{0}{1}", "", text, re.IGNORECASE)
            trailing = str.format("{0}{1}", text, "", re.IGNORECASE)
            return x + 1, tuple(
                (type(s), s is text) for s in (single, leading, trailing)
            )

        self._check_reuse(fn, [Text("text"), Text("")])

    def test_format_enum_members_and_tensor_conversions(self):
        class Day(datetime.date):
            def __str__(self):
                torch.ones(1)
                self.calls.append("str")
                return "text"

        class Field(list):
            def __repr__(self):
                self.calls.append("repr")
                return "é"

            def __format__(self, spec):
                self.calls.append("width")
                return 3 if spec == "bad" else "3"

        number = enum.IntEnum("Number", {"one": 1}).one

        def fn(offset, pair):
            x, obj, day, amount = pair
            key, field, n = re.IGNORECASE, Field(), x.shape[0]
            spec = "{.name[0]:>4} {!r} {!s} {} {!r} {} {!a}"
            text = spec.format(key, x, x, type(key)(key.value), n, x.shape, [x])
            mixed = "{:>{}} {} {o} {o!r} {o!s} {o!a}".format(key, n, obj, o=obj)
            field.calls = day.calls = calls = []
            rendered = "{0} {2} {1!r:{1}} {1!s:{1}} {1!a:{1}}".format(key, field, day)
            spec = "{0:{1.shape[0]}} {1} {1.shape[0]} {2!s} {2:%Y} {3:.1f} {4}"
            native = spec.format(number, x, day, amount, [{0: obj}, (obj,), field])
            errors = []
            templates = ("{1!r}", "{0!é}", "{} {0.real}", "{0:{0:{}}}", "{obj:bad}")
            for case in (*templates, "{day.year}", obj, amount):
                try:
                    if isinstance(case, str):
                        errors.append(case.format(key, obj=field, day=day))
                    else:
                        format(case, "Q")
                        x.add_(7)
                except (ValueError, IndexError, TypeError) as exc:
                    errors.append((type(exc), exc.args))
            clocks = str.format("{0} {1:%H:%M} {2:%H:%M %Z} {2}", key, stamp, clock)
            output = (format(torch._C.DispatchKey.CPU), text, mixed, native, errors)
            return x + offset, output, rendered, tuple(calls), clocks, format(day, "%Y")

        class Callback:
            __repr__ = torch.compiler.disable(Field.__repr__)

            def __format__(self, spec):
                x.add_(1)
                return "after"

        day, amount = Day(2020, 1, 1), decimal.Decimal("1.25")
        stamp, clock = datetime.datetime.min, datetime.time(13, 45, tzinfo=datetime.UTC)
        inputs = [(torch.arange(n), MyCls(), day, amount) for n in (2, 4)]
        run, _ = self._check_reuse(fn, inputs, frames=1, dynamic=True)
        pair = SeqSpec([None, None, ObjectSpec({"year": 3})])
        shapes = {"pair": pair, "*args": [None, pair]}
        with self.assertRaisesRegex(InternalTorchDynamoError, "as static with value 3"):
            self._check_reuse(fn, inputs, dynamic_shapes=shapes)

        class Name(str):
            __slots__ = ()
            replace = unittest.mock.Mock(side_effect=AssertionError)

        clock = clock.replace(tzinfo=datetime.timezone(clock.utcoffset(), Name("Z")))
        args = torch.ones(1), inputs[-1]
        self.assertRaisesRegex(Unsupported, "tzinfo callback", run, *args)
        clock = clock.replace(tzinfo=None)
        day.strftime = lambda spec: "custom"
        self.assertRaisesRegex(Unsupported, "instance overrides strftime", run, *args)

        def pending_clock(x, obj):
            time.strftime = lambda *args: "custom"
            return x + 1, format(obj, "%Y")

        with patch.object(time, "strftime", time.strftime):
            self._check_fallback(pending_clock, (stamp,), "custom time.strftime")

        def ordered(x, first, second):
            y = x + 1
            text = str.format("{} {} {}", re.IGNORECASE, first, second)
            return y, text, str.format("{} {} {}", re.IGNORECASE, y.sin, y.split)

        field, x = Field(), torch.ones(1)
        for item, trace in ((Field(), True), (Callback(), False)):
            run = torch.compile(ordered, backend="eager", fullgraph=trace)
            for pair in (([item], field), (field, [item])):
                field.calls = item.calls = []
                expected = ordered(x, *pair)[1]
                field.calls.clear()
                y, text, method = run(x, *pair)
                self.assertEqual(text, expected)
                self.assertEqual(method, f"{re.IGNORECASE} {y.sin} {y.split}")
                calls = ["width", "repr"] if pair[0] is field else ["repr", "width"]
                self.assertEqual(field.calls, calls)

        x = torch.zeros(1)
        text = torch.compile(ordered, backend="eager")(x, [x], Callback())[1]
        self.assertIn("[tensor([0.])] after", text)
        self.assertEqual(x, torch.ones(1))

    @parametrize(
        "render",
        [format, str.format, "{!r}".format, "{!s}".format]
        + [lambda v: f"{v}", lambda v: f"{v!r}", lambda v: f"{v!s}"]
        + [lambda v: str.format("{}", [v]), lambda v: f"{[v]}"],
    )
    def test_format_pending_class_mutation(self, render):
        Label = type("Label", (), {})

        class Stable(Label):
            __str__ = __repr__ = __format__ = lambda *args: "shadowed"

        def fn(x, member):
            if render is str.format:
                Label.__format__ = lambda self, spec: "changed" + spec
                return x + 1, str.format("{{{v[label]:>8}}}", v={"label": member})
            Label.__str__ = Label.__repr__ = lambda self: "changed"
            Label.__float__ = lambda self: 42.0
            return x + 1, render(member)

        observe = format if render is str.format else repr
        error = r"pending class mutation: __(str|repr|format)__"
        self._check_fallback(fn, (Label(),), error)
        delattr(Label, f"__{observe.__name__}__")
        x = torch.ones(1)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, Stable())
        self.assertEqual(observe(Label()), "changed")
        self.assertEqual(result, fn(x, Stable()))
        self._check_reuse(fn, (re.IGNORECASE,), frames=1)
        if render is str.format:
            for base in (int, float, str):
                self._check_reuse(fn, (type("Value", (base,), {})(),), frames=1)

    @parametrize("convert", [bool, repr])
    def test_method_hash_conversion_preserves_compiled_prefix(self, convert):
        def fn(x, receiver):
            y = x.sin() + 1
            return y, convert(hash(receiver.count))

        x, receiver = torch.ones(1), [1]
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        self.assertEqual(compiled(x, receiver), fn(x, receiver))
        self.assertEqual(counter.frame_count, 1)
        self.assertEqual(counter.op_count, 2)

    @parametrize("method", ["append", "__add__"])
    def test_discarded_native_method_hash(self, method):
        def fn(x, discard):
            receiver = []
            bound = getattr(receiver, method)
            if discard:
                hash(bound)
                return x + 1
            return x + 1, hash(bound)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, True), fn(x, True))
        with self.assertRaisesRegex(Unsupported, "stable Python identity"):
            compiled(x, False)

    def test_native_method_hash_sort_key_is_observed(self):
        def fn(x):
            methods = [[].append, [].append]
            methods.sort(key=hash)
            return x + len(methods)

        x = torch.ones(1)
        self.assertEqual(fn(x), x + 2)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(Unsupported, "stable Python identity"):
            compiled(x)

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_nonempty_inherited_object_format(self):
        def fn(x):
            class Value:
                pass

            try:
                format(Value(), "s")
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, ""

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    @parametrize("format_hash", [False, True])
    def test_method_hash_fallback_preserves_other_branch(self, format_hash):
        def fn(x, escape):
            result = None
            if escape:
                result = hash((1, 2).count)
                if format_hash:
                    result = repr(result)
            return x + 1, result

        x = torch.ones(1)
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        self.assertEqual(compiled(x, True), fn(x, True))
        before = counter.frame_count
        for escape in (False, True, False):
            self.assertEqual(compiled(x, escape), fn(x, escape))
            self.assertEqual(counter.frame_count, before + 1)

    @parametrize("value", [CustomDictSubclass(a=1), time.time, {}.__setitem__])
    def test_bound_builtin_method_hash_cannot_escape(self, value):
        def fn(x, arg):
            method = arg.get if isinstance(arg, dict) else arg
            return x + 1, hash((frozenset((method,)),))

        inputs = (value, type(value)(value)) if isinstance(value, dict) else (value,)
        self._check_fallback(fn, inputs, _HASH_ESCAPE)


class FunctionTestsCudaOnly(torch._dynamo.test_case.TestCase):
    """Tests CUDA-only device properties unavailable on other accelerators."""

    hw_classification = HardwareClassification.CUDA

    def test_get_device_properties_tensor_device(self, device):
        def fn(a):
            x = a.to(device)
            prop = torch.cuda.get_device_properties(x.device)
            if prop.major == 8:
                return x + prop.multi_processor_count
            return x + prop.max_threads_per_multi_processor

        torch._dynamo.testing.standard_test(
            self, fn=fn, nargs=1, expected_frame_count=1
        )


class FunctionTestsXpuOnly(torch._dynamo.test_case.TestCase):
    """Tests XPU-only device properties unavailable on other accelerators."""

    hw_classification = HardwareClassification.XPU

    def test_get_device_properties_tensor_device(self, device):
        def fn(a):
            x = a.to(device)
            prop = torch.xpu.get_device_properties(x.device)
            return x + prop.xe_core_count

        torch._dynamo.testing.standard_test(
            self, fn=fn, nargs=1, expected_frame_count=1
        )


class FunctionTestsDevice(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_torch_get_device_module(self, device):
        def f():
            explicit = torch.get_device_module(torch.device(device))
            return torch.get_device_module(), explicit

        self.assertEqual(f(), torch.compile(f, backend="eager", fullgraph=True)())

    def test_torch_get_device_module_patched(self, device):
        # test for changing torch.get_device_module() (super rare case due to lru_cache)
        @torch.compile(backend="eager", fullgraph=True)
        def f5():
            return torch.get_device_module()

        self.assertEqual(f5(), torch.get_device_module(device))

        old_get_device_module = torch.get_device_module

        def new_get_device_module(dev=None):
            if dev:
                return old_get_device_module(dev)
            return torch.cpu

        # NOTE: torch.get_device_module.__wrapped__ is guarded on, but not
        # torch.get_device_module
        with patch("torch.get_device_module", new_get_device_module):
            self.assertEqual(f5(), torch.cpu)

    def test_torch_get_device_module_synchronize(self, device):
        # synchronize causes a graph break, so no fullgraph=True
        @torch.compile(backend="eager")
        def f6():
            mod = torch.get_device_module()
            mod.synchronize()
            return mod

        self.assertEqual(f6(), torch.get_device_module(device))

    def test_device_manual_seed(self, device):
        import torch._inductor.config as inductor_config

        device_mod = torch.get_device_module(device)
        seed_fns = (
            device_mod.manual_seed,
            device_mod.manual_seed_all,
            device_mod.random.manual_seed,
            device_mod.random.manual_seed_all,
        )

        with inductor_config.patch("fallback_random", True):
            for seed_fn in seed_fns:
                with self.subTest(seed_fn=f"{seed_fn.__module__}.{seed_fn.__name__}"):
                    torch._dynamo.reset()

                    @torch.compile  # noqa: UNSPECIFIED_BACKEND
                    def foo():
                        seed_fn(3)
                        return torch.rand(4, device=device)

                    self.assertEqual(foo(), foo())
                    self.assertEqual(foo(), foo())

    def test_tensor_type2(self, device):
        def fn(a, b):
            m = a.to(device)
            return m + b.type(m.type())

        torch._dynamo.testing.standard_test(
            self, fn=fn, nargs=2, expected_frame_count=1
        )

    def test_tensor_type5(self, device):
        def fn(a, b):
            m = a.to(device).half()
            return b.type(m.type())

        torch._dynamo.testing.standard_test(
            self, fn=fn, nargs=2, expected_frame_count=1
        )

    @xfailIfNoAcceleratorTriton
    def test_wrap_triton_handled_during_tracing(self, device):
        import triton
        import triton.language as tl

        @triton.jit
        def sin_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            tl.store(y_ptr + offsets, tl.sin(x), mask=mask)

        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            n_elements = x.numel()

            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            wrapped = torch.library.wrap_triton(sin_kernel)
            wrapped[grid](x, out, n_elements, BLOCK_SIZE=128)

            return out

        compiled = torch.compile(fn, fullgraph=True, backend="eager")

        x = torch.randn(1024, device=device)
        result = compiled(x)

        self.assertEqual(result, torch.sin(x))

    @xfailIfNoAcceleratorTriton
    def test_capture_triton_handled_during_tracing(self, device):
        import triton
        import triton.language as tl

        @triton.jit
        def sin_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            tl.store(y_ptr + offsets, tl.sin(x), mask=mask)

        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            n_elements = x.numel()

            grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            wrapped = torch._library.capture_triton(sin_kernel)
            wrapped[grid](x, out, n_elements, BLOCK_SIZE=128)

            return out

        compiled = torch.compile(fn, fullgraph=True, backend="eager")

        x = torch.randn(1024, device=device)
        result = compiled(x)

        self.assertEqual(result, torch.sin(x))


def udf_mul(x, y):
    return x * y


def udf_mul2(x, y, z):
    return x * y * z


def udf_add(x, y):
    return x + y


def capture_args(*args, **kwargs):
    return args, kwargs


global_partial_capture_args = functools.partial(capture_args, "asdf")


class SmallNN(torch.nn.Module):
    def forward(self, x, y):
        combined = torch.cat((x, y), dim=1)
        out = torch.nn.ReLU()(combined)
        out = torch.nn.ReLU()(out)
        return out


def udf_module(mod, x, y):
    return mod(x, y)


def global_func_with_default_tensor_args(
    x=torch.zeros((2, 2)), *, kw_x=torch.zeros((1, 2))
):
    x.add_(1)
    kw_x.add_(1)
    return x, kw_x


class ModuleWithDefaultTensorArgsMethod(torch.nn.Module):
    def forward(self, x=torch.zeros((2, 2)), *, kw_x=torch.zeros((1, 2))):
        x.add_(1)
        kw_x.add_(1)
        return x, kw_x


class WrapperModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.m = ModuleWithDefaultTensorArgsMethod()

    def forward(self):
        return self.m()


class DefaultsTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_func_default_tensor_args(self):
        """
        Tests that we indeed reference (and mutate) "the one" default tensor arg
        stored on the globally allocated function object, both from the orig and
        compiled function
        """

        f = global_func_with_default_tensor_args
        defaults = tuple(t.clone() for t in f.__defaults__)
        kwdefaults = {k: t.clone() for k, t in f.__kwdefaults__.items()}
        self.addCleanup(setattr, f, "__defaults__", defaults)
        self.addCleanup(setattr, f, "__kwdefaults__", kwdefaults)

        def func():
            return global_func_with_default_tensor_args()

        cnts = torch._dynamo.testing.CompileCounter()
        compiled_func = torch.compile(func, backend=cnts)
        for i in range(4):
            if i % 2 == 0:
                x, kw_x = func()
            else:
                x, kw_x = compiled_func()
            # the inner func mutates += 1 each call
            self.assertTrue(same(x, torch.ones_like(x) + i))
            self.assertTrue(same(kw_x, torch.ones_like(kw_x) + i))
        # Calling compiled_func twice does not recompile
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

        # But with a change to the guarded default tensor, we do recompile
        with patch.object(
            global_func_with_default_tensor_args,
            "__defaults__",
            (torch.ones((3, 4, 5)),),
        ):
            x, kw_x = compiled_func()
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 4)

        with patch.object(
            global_func_with_default_tensor_args,
            "__kwdefaults__",
            {"kw_x": torch.ones((3, 4, 5))},
        ):
            x, kw_x = compiled_func()
        self.assertEqual(cnts.frame_count, 3)
        self.assertEqual(cnts.op_count, 6)

    @torch._dynamo.config.patch(assume_dunder_attributes_remain_unchanged=False)
    def test_meth_default_tensor_args(self):
        """
        Tests that we indeed reference (and mutate) "the one" default tensor arg
        stored on the globally allocated function object, both from the orig and
        compiled function
        """
        fwd = ModuleWithDefaultTensorArgsMethod.forward
        defaults = tuple(t.clone() for t in fwd.__defaults__)
        kwdefaults = {k: t.clone() for k, t in fwd.__kwdefaults__.items()}
        self.addCleanup(setattr, fwd, "__defaults__", defaults)
        self.addCleanup(setattr, fwd, "__kwdefaults__", kwdefaults)
        mod = WrapperModule()
        cnts = torch._dynamo.testing.CompileCounter()
        compiled_mod = torch.compile(mod, backend=cnts)
        for i in range(4):
            if i % 2 == 0:
                x, kw_x = mod()
            else:
                x, kw_x = compiled_mod()
            # the inner func mutates += 1 each call
            self.assertTrue(same(x, torch.ones_like(x) + i))
            self.assertTrue(same(kw_x, torch.ones_like(kw_x) + i))
        # Calling compiled_func twice does not recompile
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

        # But with a change to the guarded default tensor, we do recompile
        with patch.object(
            ModuleWithDefaultTensorArgsMethod.forward,
            "__defaults__",
            (torch.ones((3, 4, 5)),),
        ):
            x, kw_x = compiled_mod()
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 4)

        with patch.object(
            ModuleWithDefaultTensorArgsMethod.forward,
            "__kwdefaults__",
            {"kw_x": torch.ones((3, 4, 5))},
        ):
            x, kw_x = compiled_mod()
        self.assertEqual(cnts.frame_count, 3)
        self.assertEqual(cnts.op_count, 6)

    def test_guard_on_constant_func_defaults(self):
        """
        When a compiled function is re-invoked with a closure whose
        __code__ is the same but __defaults__ differ (e.g. a different
        constant default arg), Dynamo must recompile instead of reusing
        the stale graph.
        """
        cnts = torch._dynamo.testing.CompileCounter()

        def make_adder(offset):
            def adder(x, _offset=offset):
                return x + _offset

            return adder

        @torch.compile(backend=cnts)
        def call_adder(x, fn):
            return fn(x)

        x = torch.ones(4)

        adder0 = make_adder(0)
        result0 = call_adder(x, adder0)
        self.assertEqual(result0, x + 0)
        self.assertEqual(cnts.frame_count, 1)

        # Same __code__, different __defaults__ → must recompile
        adder5 = make_adder(5)
        result5 = call_adder(x, adder5)
        self.assertEqual(result5, x + 5)
        self.assertEqual(cnts.frame_count, 2)

    def test_guard_on_pos_default_mapping(self):
        cnts = torch._dynamo.testing.CompileCounter()

        def target(x, b=1, c=2):
            return x + b

        @torch.compile(backend=cnts)
        def caller(x):
            return target(x, c=3)

        x = torch.ones(())
        self.assertEqual(caller(x), x + 1)
        self.assertEqual(cnts.frame_count, 1)

        with patch.object(target, "__defaults__", (1,)):
            expected_msg = "missing .* required positional argument: 'b'"
            self.assertRaisesRegex(Exception, expected_msg, caller, x)

    @parametrize(
        "new_defaults, expected_guard",
        [
            ((99, 2), r"len\([^)]*\.__defaults__\) == 1"),
            (None, r"___check_type_id\([^,]*\.__defaults__,"),
        ],
    )
    def test_pos_default_length_guard_hint(self, new_defaults, expected_guard):
        reasons = []

        def helper(a, b=2):
            return a + b

        def caller(x):
            return x + helper(1)

        compiled = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: reasons.append(failure.reason)
        )(caller)
        x = torch.ones(())
        self.assertEqual(compiled(x), x + 3)
        with patch.object(helper, "__defaults__", new_defaults):
            if new_defaults is None:
                self.assertRaises(TypeError, compiled, x)
            else:
                self.assertEqual(compiled(x), x + 3)

        self.assertEqual(len(reasons), 1)
        self.assertRegex(reasons[0], expected_guard)
        self.assertIn("Dynamo used a positional default", reasons[0])
        self.assertIn("count determines which parameter", reasons[0])

    def test_func_default_torch_args(self):
        """
        Tests other types of torch types as function default (size, dtype, device)
        """

        def func_with_default_torch_args(
            dt=torch.float16, ds=torch.Size((1, 2, 3)), dd=torch.device("cpu")
        ):
            return torch.ones(ds, dtype=dt, device=dd)

        def func():
            return func_with_default_torch_args()

        cnts = torch._dynamo.testing.CompileCounter()
        compiled_func = torch.compile(func, backend=cnts)
        out = func()
        compiled_out = compiled_func()
        self.assertEqual(out.dtype, compiled_out.dtype)
        self.assertEqual(out.device, compiled_out.device)
        self.assertEqual(out.size(), compiled_out.size())
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_shadowed_dataclass_field_property_matches_eager(self):
        @dataclass
        class Data:
            value: torch.Tensor
            edges: torch.Tensor

            @property
            def edges(self) -> torch.Tensor:
                return torch.randn(3)

        def fn(x):
            data = Data(value=x, edges=x)
            return data.value.sum()

        x = torch.randn(3)
        expected_msg = (
            r"(property 'edges' of .*Data' object has no setter"
            r"|can't set attribute(?: 'edges')?)"
        )
        self.assertRaisesRegex(AttributeError, expected_msg, fn, x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertRaisesRegex(Exception, expected_msg, opt_fn, x)

    def test_dataclass_factory(self):
        @dataclass
        class Output:
            scalar: int = 2
            named_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
            lists: list[torch.Tensor] = field(default_factory=list)

            def scale(self):
                return self.scalar * 2

        def fn(x):
            # Check default dict assignment
            a = Output(1)
            # Check that dataclass methods can be inlined
            scaled_value = a.scale()

            # Check that normal assignment works
            b = Output(5, named_tensors={"x": x})

            # Check default int assignment
            c = Output()

            # Check that the default members are properly initialized
            if isinstance(a.named_tensors, dict):
                x = torch.sin(x)

            # Change dataclass
            c.scalar = 6
            c.named_tensors["x"] = x

            # Return dataclaass as well to check reconstruction
            return c, torch.cos(x) * scaled_value + b.named_tensors["x"] + c.scalar

        cnts = torch._dynamo.testing.CompileCounter()
        compiled_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.randn(4)
        eager_dataclass, out = fn(x)
        compiled_dataclass, compiled_out = compiled_fn(x)
        self.assertEqual(eager_dataclass.scalar, compiled_dataclass.scalar)
        self.assertEqual(
            eager_dataclass.named_tensors["x"], compiled_dataclass.named_tensors["x"]
        )
        self.assertTrue(same(out, compiled_out))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 5)

    def test_dataclass_nested(self):
        @dataclass
        class Base:
            outer_a: int
            outer_b: int

        @dataclass
        class Derived(Base):
            inner_a: Any = field(default_factory=list)

        def fn(x):
            l = Derived(1, 2)
            return l.outer_a * x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        res = fn(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)

    def test_pydantic_dataclass_construction(self):
        @torch._dynamo.disable
        def populate(self, x, y):
            self.x = x
            self.y = y

        @dataclass(init=False)
        class Point:
            x: torch.Tensor
            y: torch.Tensor
            # Pydantic uses this sentinel on decorated dataclasses.
            __is_pydantic_dataclass__ = True

            def __init__(self, x, y):
                populate(self, x, y)

        def fn(x, y):
            p = Point(x=x, y=y)
            return p.x + p.y

        torch._dynamo.reset()
        counters.clear()
        cnts = torch._dynamo.testing.CompileCounter()
        compiled_fn = torch.compile(fn, backend=cnts)
        x = torch.randn(4)
        y = torch.randn(4)

        self.assertTrue(same(fn(x, y), compiled_fn(x, y)))
        self.assertEqual(cnts.frame_count, 0)
        self.assertEqual(cnts.op_count, 0)
        # Skipping the whole frame records a second follow-on graph break, so
        # assert on the specific pydantic entry rather than the raw count.
        self.assertEqual(
            [
                count
                for msg, count in counters["graph_break"].items()
                if "Pydantic dataclass constructor" in msg
            ],
            [1],
        )

    def test_listlike_of_tensors_contains_constant(self):
        for listlike in [set, list]:

            def fn(x):
                x.add_(1)
                s = listlike([x])
                res = 1 in s
                return res

            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            x = torch.randn(1)
            ref = opt_fn(x)
            res = fn(x)
            self.assertEqual(ref, res)

    def test_cast_tensor_single_elem(self):
        with torch._dynamo.config.patch({"capture_scalar_outputs": True}):
            for t, val in [
                (float, 1.0),
                (float, 1),
                (float, True),
                (int, 1),
                (int, False),
                # (int, 1.0), # fails due to a >= 0 comparison in sym_int
            ]:  # , bool, complex]: no casting for sym_bool, no sym_complex

                def fn(x):
                    x = x + 1
                    return t(x)

                opt_fn = torch.compile(
                    fn, backend="eager", fullgraph=True, dynamic=False
                )
                x = torch.tensor([val])
                res = fn(x)
                ref = opt_fn(x)
                self.assertEqual(ref, res)

                # Cannot handle non single-elem
                with self.assertRaises(ValueError):
                    fn(torch.tensor([val] * 2))
                with self.assertRaises(torch._dynamo.exc.TorchRuntimeError):
                    opt_fn(torch.tensor([val] * 2))

    def test_set_construction(self):
        def fn(x):
            y = x.add_(1)
            s = set({x})
            s.add(y)
            return len(s)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        res = fn(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)

    @parametrize("_type", [set, frozenset], name_fn=lambda t: t.__name__)
    def test_set_call___init__(self, _type):
        @make_test
        def fn(a, b):
            s = _type({"apple", "banana", "cherry"})
            s.__init__({"google", "microsoft", "apple"})
            # frozenset should remain the same while set gets updated
            if "banana" in s:
                return a + b
            else:
                return a - b

        fn(self)

    @parametrize(
        "method_name",
        [
            "copy",
            "difference",
            "intersection",
            "symmetric_difference",
            "union",
        ],
    )
    def test_frozenset_return_type(self, method_name):
        @make_test
        def fn(a, b):
            set1 = frozenset({"apple", "banana", "cherry"})
            set2 = frozenset({"google", "microsoft", "apple"})
            if method_name == "copy":
                result = set1.copy()
            else:
                result = getattr(set1, method_name)(set2)
            if type(result) is frozenset:
                x = a + b
            else:
                x = a - b
            return x

        fn(self)

    def test_frozenset_construction(self):
        def fn(x):
            s = frozenset({x})
            t = frozenset(s)
            return len(t)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        res = fn(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)

    def test_frozenset_reconstruction(self):
        d = {}
        f = frozenset()
        d[f] = torch.randn(4)

        def fn(x):
            k = frozenset()
            torch._dynamo.graph_break()
            return d[k] * x

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(4)
        res = fn(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)

    def test_frozenset_reconstruction2(self):
        def fn(x):
            s = frozenset([1, x])
            return x + 1, s

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        res = fn(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)

    def test_is_tensor_tensor(self):
        def fn(x, y):
            if x is y:
                return x * 2
            else:
                return x + y

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        x = torch.zeros(2)
        y = torch.ones(2)

        self.assertEqual(fn(x, y), fn_opt(x, y))
        self.assertEqual(fn(x, x), fn_opt(x, x))

    def test_is_not_tensor_tensor(self):
        def fn(x, y):
            if x is not y:
                return x * 2
            else:
                return x + y

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        x = torch.zeros(2)
        y = torch.ones(2)

        self.assertEqual(fn(x, y), fn_opt(x, y))
        self.assertEqual(fn(x, x), fn_opt(x, x))

    def test_is_mutated_tensor_tensor(self):
        def fn(x):
            y = x.add_(1)
            return x is y

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        z = torch.ones(4)

        self.assertEqual(fn(z), fn_opt(z))

    def test_is_mutated_tensor_tensor_across_graph_break(self):
        def fn(x):
            y = x.add_(1)
            cond = x is y
            x.add_(1)
            # The real tensor values are recovered when graph breaking.
            # Hence we recover the invariant.
            torch._dynamo.graph_break()
            x.add_(1)
            return x is y, cond

        fn_opt = torch.compile(backend="eager", dynamic=True)(fn)

        z = torch.ones(4)

        self.assertEqual(fn(z), fn_opt(z))

    def test_is_mutated_tensor_tensor(self):
        def fn(x):
            y = x.add_(1)
            return y is x

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        z = torch.ones(4, 1)

        self.assertEqual(fn(z), fn_opt(z))

    def test_is_init_in_compile_mutated_tensor_tensor(self):
        def fn(x):
            z = x.clone()
            y = z.add_(1)
            return y is z

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        z = torch.ones(4, 1)

        self.assertEqual(fn(z), fn_opt(z))

    def test_is_init_in_compile_vmapped_mutated_tensor_tensor(self):
        def fn(z):
            x = z.clone()
            y = torch.vmap(torch.Tensor.acos_)(x)
            _ = y is z
            return y is x

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        z = torch.ones(4, 1)

        self.assertEqual(fn(z), fn_opt(z))

    def test_is_vmapped_mutated_tensor_tensor(self):
        def fn(x):
            y = torch.vmap(torch.Tensor.acos_)(x)
            return y is x

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        z = torch.ones(4, 1)

        self.assertEqual(fn(z), fn_opt(z))

    def test_is_init_in_compile_vmapped_mutated_tensor_tensor_multi_arg(self):
        def fn(y, z):
            a = y.clone()
            b = z.clone()

            def g(a, b):
                return a.acos_(), b.acos_()

            c, d = torch.vmap(g)(a, b)
            return a is c is b is d

        fn_opt = torch.compile(backend="eager", fullgraph=True, dynamic=True)(fn)

        y = torch.ones(4, 2)
        z = torch.ones(4, 10)

        self.assertEqual(fn(y, z), fn_opt(y, z))
        self.assertEqual(fn(y, y), fn_opt(y, y))

    def test_in_set_would_fail_broadcast(self):
        param = torch.zeros(5)
        param2 = torch.zeros(5, 10)

        tensor_list = set()
        tensor_list.add(param2)
        if param in tensor_list:
            raise AssertionError("Expected param not in tensor_list")

        def fn(param, param2):
            param.add_(1)
            tensor_list = set([param2])
            return param in tensor_list

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        self.assertEqual(opt_fn(param, param2), fn(param, param2))
        self.assertEqual(cnts.frame_count, 1)
        # Test aliased
        self.assertEqual(opt_fn(param, param), fn(param, param))
        self.assertEqual(cnts.frame_count, 2)  # Recompiles

    def test_in_set_inplace(self):
        param = torch.zeros(5)
        param2 = torch.zeros(5, 10)

        tensor_list = set()
        tensor_list.add(param2)
        if param in tensor_list:
            raise AssertionError("Expected param not in tensor_list")

        def fn(param, param2):
            y = param.add_(1)  # Tensor method
            z = torch.Tensor.add_(y, 1)  # torch function
            tensor_list = set([param2])
            return y in tensor_list and z in tensor_list

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        self.assertEqual(opt_fn(param, param2), fn(param, param2))
        self.assertEqual(cnts.frame_count, 1)
        # Test aliased
        self.assertEqual(opt_fn(param, param), fn(param, param))
        self.assertEqual(cnts.frame_count, 2)  # Recompiles

    def test_reconstructed_name(self):
        lst = []

        @torch._dynamo.disable
        def disallowed(g):
            lst.append(g.__name__)

        def f():
            def g():
                return ()

            disallowed(g)

        opt_f = torch.compile(f, backend="eager")
        opt_f()
        f()
        self.assertEqual(len(lst), 2)
        self.assertEqual(lst[0], lst[1])

    def test_zip_strict(self):
        def fn(x, ys, zs):
            x = x.clone()
            for y, z in zip(ys, zs, strict=True):
                x += y * z
            return x, zip(ys, zs)

        opt_fn = torch.compile(fn, backend="eager")
        nopython_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.ones(3)
        ys = [1.0, 2.0, 3.0]
        zs = [2.0, 5.0, 8.0]

        ref = fn(x, ys, zs)
        res = opt_fn(x, ys, zs)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(list(ref[1]), list(res[1]))
        self.assertIsInstance(res[1], zip)

        # If nopython, should raise Unsupported
        with self.assertRaisesRegex(Unsupported, "zip()"):
            nopython_fn(x, ys[:1], zs)

        with self.assertRaisesRegex(Unsupported, "zip()"):
            nopython_fn(x, ys, zs[:1])

        # Should cause fallback if allow graph break
        with self.assertRaisesRegex(ValueError, "zip()"):
            opt_fn(x, ys[:1], zs)

        with self.assertRaisesRegex(ValueError, "zip()"):
            opt_fn(x, ys, zs[:1])

    def test_map_strict(self):
        def fn(x, ys, zs):
            x = x.clone()
            for y, z in map(lambda a, b: (a, b), ys, zs, strict=True):
                x += y * z
            return x, map(lambda a, b: a + b, ys, zs, strict=True)

        opt_fn = torch.compile(fn, backend="eager")
        nopython_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.ones(3)
        ys = [1.0, 2.0, 3.0]
        zs = [2.0, 5.0, 8.0]

        if sys.version_info < (3, 14):
            with self.assertRaises(TypeError):
                opt_fn(x, ys, zs)
            torch._dynamo.reset()
            with self.assertRaises((TypeError, torch._dynamo.exc.Unsupported)):
                nopython_fn(x, ys, zs)
            return

        ref = fn(x, ys, zs)
        res = opt_fn(x, ys, zs)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(list(ref[1]), list(res[1]))
        self.assertIsInstance(res[1], map)

        # If nopython, should raise UserError
        with self.assertRaisesRegex(Unsupported, "map()"):
            nopython_fn(x, ys[:1], zs)

        with self.assertRaisesRegex(Unsupported, "map()"):
            nopython_fn(x, ys, zs[:1])

        # Should cause fallback if allow graph break
        with self.assertRaisesRegex(ValueError, "map()"):
            opt_fn(x, ys[:1], zs)

        with self.assertRaisesRegex(ValueError, "map()"):
            opt_fn(x, ys, zs[:1])

        # Check strict is set by testing a map returned from dynamo
        opt_map_fn = torch.compile(
            lambda ys, zs: map(lambda a, b: a + b, ys, zs, strict=True), backend="eager"
        )
        strict_map_from_dynamo = opt_map_fn(ys[:1], zs)
        with self.assertRaises(ValueError):
            list(strict_map_from_dynamo)

    @unittest.skipIf(sys.version_info < (3, 14), "strict requires Python 3.14+")
    def test_map_strict_with_graph_break(self):
        def f(a):
            a += 1

            def g(x, y):
                nonlocal a
                a += 1
                return x + y

            m = map(g, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], strict=True)
            a += next(m)  # won't graph break
            torch._dynamo.graph_break()
            a += next(m)  # will graph break
            return a

        cnts = torch._dynamo.testing.CompileCounter()
        opt_f = torch.compile(f, backend=cnts)
        self.assertEqual(f(torch.ones(3, 3)), opt_f(torch.ones(3, 3)))
        self.assertEqual(cnts.frame_count, 3)

    def test_fn_with_attr(self):
        def fn(x):
            if fn.pred:
                return torch.relu(x * 2)
            else:
                return torch.abs(x + 3)

        t = torch.ones(3)
        counter = torch._dynamo.testing.CompileCounter()
        fn.pred = True
        opt_fn_0 = torch.compile(fullgraph=True, backend=counter)(fn)
        self.assertEqual(opt_fn_0(t), fn(t))
        self.assertEqual(counter.frame_count, 1)
        fn.pred = False
        opt_fn_1 = torch.compile(fullgraph=True, backend=counter)(fn)
        self.assertEqual(opt_fn_1(t), fn(t))
        self.assertEqual(counter.frame_count, 2)

    def test_del_defaults_sets_none(self):
        def h(a, b=1, *, k=1):
            return a + b + k

        def fn(x):
            del h.__defaults__
            del h.__kwdefaults__
            return x + 1, h.__defaults__, h.__kwdefaults__

        x = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(res, (x + 1, None, None))
        self.assertIsNone(h.__defaults__)
        self.assertIsNone(h.__kwdefaults__)

    @parametrize("name", ["__name__", "__qualname__"])
    def test_del_name_raises(self, name):
        def h():
            pass

        def fn(x):
            try:
                delattr(h, name)
            except TypeError:
                return x + 1
            return x

        x = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(res, x + 1)

    @unittest.skipIf(sys.version_info < (3, 14), "__annotate__ requires Python 3.14+")
    def test_manual_annotate(self):
        # CPython test_type_annotations.AnnotateTests.check_annotations, function case.
        def fn(x):
            def f():
                pass

            out = [f.__annotations__, f.__annotate__]
            try:
                f.__annotate__ = 42
            except TypeError as e:
                out.append(str(e))
            f.__annotate__ = lambda: 42
            try:
                f.__annotations__
            except TypeError as e:
                out.append("positional argument" in str(e))
            f.__annotate__ = lambda x: 42
            try:
                f.__annotations__
            except TypeError:
                out.append("raised")
            f.__annotate__ = lambda x: {"x": x}
            out.append(f.__annotations__)
            # Setting annotate to None does not invalidate the cached __annotations__
            f.__annotate__ = None
            out.append(f.__annotations__)
            # But setting it to a new callable does
            f.__annotate__ = lambda x: {"y": x}
            out.append(f.__annotations__)
            # Setting f.__annotations__ also clears __annotate__
            f.__annotations__ = {"z": 43}
            out.append(f.__annotate__)
            return x + 1, out

        x = torch.ones(2)
        ref = fn(x)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)
        self.assertEqual(
            ref[1],
            [
                {},
                None,
                "__annotate__ must be callable or None",
                True,
                "raised",
                {"x": 1},
                {"x": 1},
                {"y": 1},
                None,
            ],
        )

    @unittest.skipIf(sys.version_info < (3, 14), "__annotate__ requires Python 3.14+")
    def test_generated_annotate(self):
        # CPython test_type_annotations.DeferredEvaluationTests.test_generated_annotate,
        # function case. Format values: VALUE=1, FORWARDREF=3, STRING=4.
        def fn(x):
            def func(y: int):
                pass

            annotate = func.__annotate__
            out = [isinstance(annotate, types.FunctionType), annotate.__name__]
            for fmt in (3, 4):
                try:
                    annotate(fmt)
                except NotImplementedError:
                    out.append("NotImplementedError")
            try:
                annotate(None)
            except TypeError:
                out.append("TypeError")
            out.append(annotate(1))
            out.append(func.__annotations__)
            return x + 1, out

        x = torch.ones(2)
        ref = fn(x)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)
        self.assertEqual(
            ref[1],
            [
                True,
                "__annotate__",
                "NotImplementedError",
                "NotImplementedError",
                "TypeError",
                {"y": int},
                {"y": int},
            ],
        )

    @parametrize(
        "attr",
        [
            "__defaults__",
            "__kwdefaults__",
            "__closure__",
            "__annotations__",
            "__type_params__",
            "__globals__",
            "__code__",
            "__dict__",
            "__doc__",
        ],
    )
    def test_bound_method_getattr_forwards_to_func(self, attr):
        # method_getattro reads anything the method type lacks off __func__.
        if attr == "__type_params__" and sys.version_info < (3, 12):
            self.skipTest("__type_params__ needs 3.12+")

        class A:
            def m(self, a: int = 3, *, k=1):
                "doc"
                return a

        def fn(x, a):
            return x + 1 if getattr(a.m, attr) == getattr(A.m, attr) else x - 1

        x = torch.ones(2)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x, A())
        self.assertEqual(res, fn(x, A()))

    def test_more_defaults_than_params(self):
        # CPython binds parameter i to __defaults__[i - (argcount - ndefaults)].
        def g(a, b):
            return a * 10 + b

        g.__defaults__ = (1, 2, 3)

        def fn(x):
            def h(a):
                return a

            h.__defaults__ = (4, 5, 6)
            return x + g(), x + g(7), x + h()

        x = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(res, fn(x))

    def test_nested_defaults_set_to_none(self):
        def fn(x):
            def h(a, b=1, *, k=1):
                return a + b + k

            h.__defaults__ = None
            h.__kwdefaults__ = None
            out = [h(x, 2, k=3), h.__defaults__, h.__kwdefaults__]
            del h.__defaults__
            del h.__kwdefaults__
            out += [h(x, 4, k=5), h.__defaults__, h.__kwdefaults__]
            return out, h

        x = torch.zeros(1)
        ref_out, ref_h = fn(x)
        res_out, res_h = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(res_out, ref_out)
        self.assertEqual(res_h.__defaults__, ref_h.__defaults__)
        self.assertEqual(res_h.__kwdefaults__, ref_h.__kwdefaults__)

    # nested_graph_breaks routes the call through a polyfill instead.
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    @parametrize("nested", [False, True])
    def test_ctx_wrapped_fn_sees_defaults_write(self, nested):
        def outer_g(a, b=1):
            return a + b

        def fn(x):
            def inner_g(a, b=1):
                return a + b

            g = inner_g if nested else outer_g
            h = torch.no_grad()(g)
            g.__defaults__ = (5,)
            return h(x)

        x = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(res, x + 5)

    def test_del_doc_and_module_read_none(self):
        # __doc__/__module__ are T_OBJECT members: after del they read as None.
        def fn(x):
            def h():
                "hdoc"

            del h.__doc__
            delattr(h, "__module__")
            return x + 1, h.__doc__, h.__module__, h

        x = torch.zeros(1)
        ref = fn(x)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(res[:3], ref[:3])
        self.assertEqual((res[3].__doc__, res[3].__module__), (None, None))

    @unittest.skipIf(sys.version_info < (3, 12), "__type_params__ needs 3.12+")
    def test_type_params_invalid_write(self):
        def fn(x):
            def h(a):
                return a

            out = []
            try:
                h.__type_params__ = [1]
            except TypeError as e:
                out.append(str(e))
            try:
                del h.__type_params__
            except TypeError as e:
                out.append(str(e))
            return x + 1, out, h.__type_params__

        x = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(res, fn(x))

    @parametrize("attr", ["__name__", "__qualname__", "__doc__", "__module__"])
    def test_live_function_slot_read(self, attr):
        def g():
            pass

        @functools.wraps(g)
        def w():
            pass

        class A:
            def m(self):
                pass

        a = A()
        for f in (g, w, A.m):
            setattr(f, attr, "new")

        def fn(x):
            out = []
            for f in (g, w, a.m):
                out.append(x + 1 if getattr(f, attr) == "new" else x - 1)
            return out

        x = torch.ones(2)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        setattr(g, attr, "newer")
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 2)

    @parametrize("read_first", [False, True])
    def test_bound_method_sees_class_function_write(self, read_first):
        class A:
            def m(self, x=1):
                return x

        def fn(t, a):
            bm = a.m if read_first else None
            A.m.__defaults__ = (5,)
            return t + (bm or a.m)()

        a = A()
        t = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(t, a)
        A.m.__defaults__ = (1,)
        self.assertEqual(res, fn(t, a))

    def test_bound_method_read_keeps_allow_in_graph(self):
        @torch._dynamo.allow_in_graph
        def g(x):
            torch._dynamo.graph_break()
            return x + 1

        class A:
            pass

        A.g = g

        def fn(t, a):
            a.g
            return g(t)

        a = A()
        t = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(t, a)
        self.assertEqual(res, fn(t, a))

    @parametrize("wrap", [staticmethod, classmethod])
    def test_descriptor_on_new_instance_sees_func_write(self, wrap):
        def m(*args):
            pass

        class A:
            pass

        A.m = wrap(m)

        def fn(t):
            m.k = 5
            f = A().m
            return t + (f.k if wrap is staticmethod else f.__func__.k)

        t = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(t)
        m.k = 0
        self.assertEqual(res, fn(t))

    @parametrize(
        "attr", ["__annotations__", "__type_params__", "__code__", "__defaults__"]
    )
    def test_lru_cache_wrapper_attr(self, attr):
        def g(x: int = 1) -> int:
            return x

        w = functools.lru_cache(g)

        def fn(t):
            try:
                return t + 1, getattr(w, attr), hasattr(w, attr)
            except AttributeError:
                return t - 1, None, hasattr(w, attr)

        t = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(t), fn(t))

    def test_lru_cache_wrapper_type(self):
        w = functools.lru_cache(lambda x: x)

        def fn(t):
            return t + 1, isinstance(w, types.FunctionType), type(w) is type(w)

        t = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(t), fn(t))

    def test_lru_cache_wrapper_name_write(self):
        # __name__ lives in the wrapper's instance __dict__, so any value is
        # accepted (a function's __name__ setter would raise TypeError).
        def fn(t, w):
            try:
                w.__name__ = 5
                return t + 1, w.__name__
            except TypeError:
                return t - 1, None

        t = torch.zeros(1)
        w = functools.lru_cache(lambda: None)
        res = torch.compile(fn, backend="eager", fullgraph=True)(t, w)
        self.assertEqual(res, fn(t, functools.lru_cache(lambda: None)))

    def test_function_wrapper_name_write_type_check(self):
        # A torch.compile wrapper is a function: its __name__ setter rejects
        # non-str values.
        def fn(t, w):
            try:
                w.__name__ = 5
                return t + 1
            except TypeError:
                return t - 1

        t = torch.zeros(1)
        w = torch.compile(lambda: None, backend="eager")
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(t, w), fn(t, w))

    def test_str_handler_for_user_defined_object(self):
        """
        Confirms handler behaviour for `str` is the same between eager and dynamo.
        Compares a user defined object with custom `__str__` method and without.
        """

        class CustomStr:
            def __str__(self):
                return "ok"

        def foo_custom_str(x):
            a = CustomStr()
            return x, str(a)

        eager_custom_str = foo_custom_str(torch.ones(4))
        dynamo_custom_str = torch.compile(
            foo_custom_str, fullgraph=True, backend="eager"
        )(torch.ones(4))

        self.assertEqual(eager_custom_str[1], dynamo_custom_str[1])
        self.assertEqual(eager_custom_str[1], "ok")

        class DefaultStr:
            pass

        def foo_default_str(x):
            a = DefaultStr()
            return x, str(a)

        eager_default_str = foo_default_str(torch.ones(4))
        dynamo_default_str = torch.compile(
            foo_default_str, fullgraph=True, backend="eager"
        )(torch.ones(4))

        # Check that the tensor output from eager and dynamo modes are the same
        self.assertEqual(eager_default_str[0], dynamo_default_str[0])

        # Check that the class name (without memory address) is the same in both modes
        eager_class_name = eager_default_str[1].split(" object at")[0]
        dynamo_class_name = dynamo_default_str[1].split(" object at")[0]
        self.assertEqual(eager_class_name, dynamo_class_name)

    def test_pybind_object(self):
        def fn(x, pybind_obj):
            if pybind_obj.result:
                return torch.cos(x)
            return torch.sin(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        pybind_obj = torch._C._dynamo.guards.GuardDebugInfo(True, ["a==1"], 0)
        x = torch.randn(4)
        self.assertEqual(opt_fn(x, pybind_obj), fn(x, pybind_obj))

        pybind_obj = torch._C._dynamo.guards.GuardDebugInfo(False, ["a==1"], 1)
        x = torch.randn(4)
        self.assertEqual(opt_fn(x, pybind_obj), fn(x, pybind_obj))

    def test_tree_map(self):
        def fn(a, b, index):
            def call(index):
                mapped_attributes = torch.utils._pytree.tree_map_only(
                    torch.Tensor,
                    lambda x: x[index],
                    (a, b),
                )
                return mapped_attributes

            return call(index)

        a = torch.randn(4, 2, 5)
        b = torch.randn(4, 2, 5, 5)
        compiled_fn = torch.compile(fn, fullgraph=True, backend="eager")
        compiled_res = compiled_fn(a, b, torch.tensor([2]))
        reference_res = fn(a, b, torch.tensor([2]))
        self.assertTrue(same(compiled_res, reference_res))

    def test_fx_map_aggregate(self):
        def fn(inputs, f):
            return torch.fx.node.map_aggregate(inputs, f)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = [torch.randn(4), [torch.randn(4), torch.randn(4)]]

        def f(y):
            return y * 2

        ref = fn(x, f)
        res = opt_fn(x, f)
        self.assertEqual(ref, res)
        # Check type(res) is immutable_list
        self.assertTrue(type(ref) is type(res))

        x = {
            "a": torch.randn(4),
            "b": [torch.randn(4), torch.randn(4)],
        }
        ref = fn(x, f)
        res = opt_fn(x, f)
        self.assertEqual(ref, res)
        self.assertTrue(type(ref) is type(res))

    def test_fx_immutable_list_mutation_not_allowed(self):
        def fn(inputs, x, f=lambda x: x * 2):
            immutable_inputs = torch.fx.immutable_collections.immutable_list(inputs)
            try:
                immutable_inputs.append(x)
            except TypeError:
                pass
            return torch.fx.node.map_aggregate(immutable_inputs, f)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        inputs = [torch.randn(4), [torch.randn(4), torch.randn(4)]]
        x = torch.randn(4)

        self.assertEqual(fn(inputs, x), opt_fn(inputs, x))

    def test_udf_tuple(self):
        class MyTuple(tuple):  # noqa: SLOT001
            def len_mulitply_2(self):
                return len(self) * 2

            def __contains__(self, val):
                # Ensure that overridden method is traced
                self.checked = True
                return super().__contains__(val)

        def fn(x, tup):
            if 3 in tup:
                x = torch.cos(x)
            else:
                x = torch.sin(x)
            return x * tup.len_mulitply_2()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref_tup = MyTuple([1, 2, 3])
        ref = fn(x, ref_tup)
        res_tup = MyTuple([1, 2, 3])
        res = opt_fn(x, res_tup)
        self.assertEqual(ref, res)
        self.assertTrue(ref_tup.checked)
        self.assertTrue(res_tup.checked)

    def test_udf_tuple_construction(self):
        class MyTuple(tuple):  # noqa: SLOT001
            pass

        def fn(x):
            tup = MyTuple([1, 2, 3])
            if 3 in tup:
                x = torch.cos(x)
            else:
                x = torch.sin(x)
            return x, tup

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref_x, ref_tup = fn(x)
        res_x, res_tup = opt_fn(x)
        self.assertEqual(ref_x, res_x)
        self.assertEqual(ref_tup, res_tup)

    def test_udf_tuple_construction_custom_new(self):
        class MyTuple(tuple):  # noqa: SLOT001
            def __new__(cls, *args, **kwargs):
                return super().__new__(cls, [1, 2, 3])

        def fn(x):
            tup = MyTuple()
            if 3 in tup:
                x = torch.cos(x)
            else:
                x = torch.sin(x)
            return x, tup

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref_x, ref_tup = fn(x)
        res_x, res_tup = opt_fn(x)
        self.assertEqual(ref_x, res_x)
        self.assertEqual(ref_tup, res_tup)

    def test_udf_tuple_equality(self):
        class MyTuple(tuple):  # noqa: SLOT001
            def __new__(cls, items):
                return super().__new__(cls, items)

        def fn(x, my_tuple_1, my_tuple_2):
            """Returns different values based on equality check"""
            if my_tuple_1 != my_tuple_2:
                return x + 1.0
            else:
                return x - 1.0

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(1)
        my_tuple_1 = MyTuple([1, -1])
        my_tuple_2 = MyTuple([1, -1])
        ref_x = fn(x, my_tuple_1, my_tuple_2)
        res_x = opt_fn(x, my_tuple_1, my_tuple_2)
        self.assertEqual(ref_x, res_x)

    def test_udf_namedtuple(self):
        class MyTuple(NamedTuple):
            a: torch.Tensor
            b: torch.Tensor

        class PairTensor(MyTuple):
            def __new__(cls, a, b):
                return super().__new__(cls, a, b)

            def __add__(self, other):
                return PairTensor(self.a + other.a, self.b + other.b)

        def fn(pair1, pair2):
            return pair1 + pair2

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        pair1 = PairTensor(torch.randn(4), torch.randn(2, 8))
        pair2 = PairTensor(torch.randn(1), torch.randn(2, 1))
        ref = fn(pair1, pair2)
        res = opt_fn(pair1, pair2)
        self.assertEqual(ref.a, res.a)
        self.assertEqual(ref.b, res.b)

    def test_udf_tuple_reconstruction(self):
        class MyTuple(tuple):  # noqa: SLOT001
            pass

        def fn(x, klass):
            x = x * 2
            sc_tuple = tuple.__new__(klass, [x])
            if isinstance(sc_tuple, MyTuple):
                sc_tuple.attr = 3
            return sc_tuple

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref = fn(x, MyTuple)
        res = opt_fn(x, MyTuple)
        self.assertEqual(ref, res)
        self.assertTrue(isinstance(res, MyTuple))
        self.assertEqual(ref.attr, res.attr)

        ref = fn(x, tuple)
        res = opt_fn(x, tuple)
        self.assertEqual(ref, res)
        self.assertTrue(isinstance(res, tuple))

    def test_udf_list(self):
        class MyList(list):
            def len_mulitply_2(self):
                return len(self) * 2

            def __contains__(self, val):
                # Ensure that overridden method is traced
                self.checked = True
                return super().__contains__(val)

            def __getitem__(self, idx):
                # Tests that the reconstruction logic does not call the
                # overridden __getitem__ method.
                raise RuntimeError("Should not be called")

        def fn(x, lst):
            if 3 in lst:
                x = torch.cos(x)
            else:
                x = torch.sin(x)
            lst.append(4)
            return x * lst.len_mulitply_2()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref_lst = MyList([1, 2, 3])
        ref = fn(x, ref_lst)
        res_lst = MyList([1, 2, 3])
        res = opt_fn(x, res_lst)
        self.assertEqual(ref, res)
        self.assertEqual(len(ref_lst), len(res_lst))
        self.assertTrue(ref_lst.checked)
        self.assertTrue(res_lst.checked)

    def test_udf_list_slice(self):
        class MyList(list):
            def len_mulitply_2(self):
                return len(self) * 2

        def fn(x, lst):
            lst.append(4)
            return x * lst.len_mulitply_2() * sum(lst[1:3])

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref_lst = MyList([1, 2, 3])
        ref = fn(x, ref_lst)
        res_lst = MyList([1, 2, 3])
        res = opt_fn(x, res_lst)
        self.assertEqual(ref, res)
        self.assertEqual(len(ref_lst), len(res_lst))

    def test_udf_list_reconstruction(self):
        class MyList(list):
            # def __new__(cls, *args, **kwargs):
            #     return super().__new__(cls, *args, **kwargs)
            pass

        def fn(x, klass):
            x = x * 2
            sc_list = list.__new__(klass)
            sc_list.append(x)
            if isinstance(sc_list, MyList):
                sc_list.attr = 3
            return sc_list

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref = fn(x, MyList)
        res = opt_fn(x, MyList)
        self.assertEqual(ref, res)
        self.assertTrue(isinstance(res, MyList))
        self.assertEqual(ref.attr, res.attr)

        ref = fn(x, list)
        res = opt_fn(x, list)
        self.assertEqual(ref, res)
        self.assertTrue(isinstance(res, list))

    def test_sys_recursionlimit(self):
        def fn(x):
            return x.sin() * sys.getrecursionlimit()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_keyword(self):
        def fn(x, word):
            if keyword.iskeyword(word):
                return torch.sin(x)
            return torch.cos(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        word = "None"
        self.assertEqual(fn(x, word), opt_fn(x, word))
        word = "dynamo"
        self.assertEqual(fn(x, word), opt_fn(x, word))

    def test_func_attrs(self):
        def f(x=4, y=2):
            pass

        def fn(x):
            try:
                f.dynamo + 1
            except AttributeError:
                x = torch.sin(x)

            code = f.__code__
            defaults = f.__defaults__
            return x * len(defaults) * code.co_argcount

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_functional_compile(self):
        def get_torch_functional_functions():
            s = set()
            for name in torch.functional.__all__:
                method = getattr(torch.functional, name)
                s.add(method)
            return s

        functions = get_torch_functional_functions()
        self.assertTrue(len(functions) > 0)
        for func in functions:
            compiled_func = torch.compile(func, backend="eager")
            self.assertTrue(callable(compiled_func))

    def test_skip_function_call_very_weird_value(self):
        class weird:
            def __getattribute__(self, name):
                if name == "__qualname__":
                    raise AttributeError("test")

        w = weird()
        a = SkipFunctionVariable(value=w)
        with self.assertRaises(Unsupported):
            a.call_function(None, [], {})

    def test_unsupported_msg_in_bind_args_error(self):
        class BadClass:
            """Class that requires 'cls' argument."""

            def __init__(self, cls):
                self.cls = cls

        @contextlib.contextmanager
        def my_context():
            yield

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            with my_context():
                # Error: Missing required positional argument 'cls'
                obj = BadClass()  # This will raise TypeError
                return obj

        with self.assertRaisesRegex(Unsupported, "obj = BadClass()"):
            fn()

    def test_inspect_method_source(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def check(self, x):
                return x * 2

            def forward(self, x):
                return x * 2

        mod = Mod()

        def fn(x):
            inspect.signature(mod.check).parameters.items()
            return mod(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_property_class_transmute(self):
        class PropertyGetter:
            def __call__(self, obj):
                return True

        p = property(PropertyGetter())

        class Mod(torch.nn.Module):
            def forward(self, x):
                if self.p:
                    return x + 1
                else:
                    raise RuntimeError("whoops")

        mod = Mod()
        mod.__class__ = type(mod.__class__.__name__, (mod.__class__,), {"p": p})

        opt_mod = torch.compile(mod, backend="eager", fullgraph=True)
        x = torch.randn(1)
        self.assertEqual(opt_mod(x), x + 1)

    def test_type_dynamic_class_creation(self):
        def fn(x):
            cls = type("Generated", (), {"value": 1})
            return x + 1, cls

        def fullgraph_fn(x):
            cls = type("Generated", (), {"value": 1})
            return x + 1, cls

        def invalid_fn(x):
            try:
                type(comptime, (), {})
            except TypeError:
                return x + 1

        x = torch.ones(1)
        with self.assertRaisesRegex(Unsupported, "Dynamic class creation with type"):
            torch.compile(invalid_fn, backend="eager", fullgraph=True)(x)

        invalid_counter = torch._dynamo.testing.CompileCounter()
        self.assertEqual(
            torch.compile(invalid_fn, backend=invalid_counter)(x),
            x + 1,
        )
        self.assertEqual(invalid_counter.frame_count, 0)

        with self.assertRaisesRegex(Unsupported, "Dynamic class creation with type"):
            torch.compile(fullgraph_fn, backend="eager", fullgraph=True)(x)

        eager_cls = fn(x)[1]
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)
        num_calls = torch._dynamo.config.recompile_limit + 1
        classes = [opt_fn(x)[1] for _ in range(num_calls)]

        self.assertEqual(len(set(classes)), num_calls)
        self.assertEqual(counter.frame_count, 0)
        self.assertEqual(classes[0].__module__, eager_cls.__module__)
        self.assertEqual(classes[0].__qualname__, eager_cls.__qualname__)

    @parametrize("variant", ("name", "bases", "namespace", "keyword"))
    def test_type_dynamic_class_creation_subclasses_and_kwargs(self, variant):
        calls = []

        class Base:
            def __init_subclass__(cls, *, flag=None):
                calls.append(flag)
                cls.flag = flag

        class Name(str):
            __slots__ = ()

        class Bases(tuple):
            __slots__ = ()

        class Namespace(dict):
            pass

        name = Name("Generated") if variant == "name" else "Generated"
        bases = Bases((Base,)) if variant == "bases" else (Base,)
        namespace = Namespace(value=1) if variant == "namespace" else {"value": 1}
        kwargs = {"flag": True} if variant == "keyword" else {}

        def fn(x):
            return x + 1, type(name, bases, namespace, **kwargs)

        def fullgraph_fn(x):
            return x + 1, type(name, bases, namespace, **kwargs)

        x = torch.ones(1)
        with self.assertRaisesRegex(Unsupported, "Dynamic class creation with type"):
            torch.compile(fullgraph_fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(calls, [])

        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)
        results = [opt_fn(x) for _ in range(2)]
        classes = [result[1] for result in results]
        self.assertEqual([result[0] for result in results], [x + 1, x + 1])
        self.assertIsNot(classes[0], classes[1])
        self.assertEqual(counter.frame_count, 0)
        expected_flag = True if variant == "keyword" else None
        self.assertEqual(calls, [expected_flag, expected_flag])
        self.assertEqual([cls.flag for cls in classes], [expected_flag, expected_flag])

    def test_type_dynamic_class_creation_inlined(self):
        def fn(module, x):
            torch.nn.utils.parametrize._inject_new_class(module)
            return x + 1, type(module)

        x = torch.ones(1)
        eager_module = torch.nn.Linear(1, 1)
        fn(eager_module, x)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter)
        num_calls = torch._dynamo.config.recompile_limit + 1
        results = [opt_fn(torch.nn.Linear(1, 1), x) for _ in range(num_calls)]
        classes = [result[1] for result in results]
        self.assertEqual([result[0] for result in results], [x + 1] * num_calls)
        self.assertEqual(len(set(classes)), num_calls)
        self.assertEqual(counter.frame_count, 0)
        self.assertEqual(classes[0].__module__, type(eager_module).__module__)

    def test_property_functools_partial(self):
        def p_getter(obj, *, delta: int):
            # Use instance state + a bound constant
            return (getattr(obj, "flag", 0) + delta) > 0

        class Mod(torch.nn.Module):
            def __init__(self, flag: int):
                super().__init__()
                self.flag = flag

            # fget is a functools.partial object
            p = property(functools.partial(p_getter, delta=1))

            def forward(self, x):
                if self.p:  # calls p_getter(self, delta=1)
                    return x + 1
                else:
                    raise RuntimeError("whoops")

        mod = Mod(flag=1)

        opt_mod = torch.compile(mod, backend="eager", fullgraph=True)
        x = torch.randn(1)
        self.assertEqual(opt_mod(x), x + 1)

    def test_full_with_tensor_fill_value(self):
        """Test that torch.full works correctly with dynamic tensor fill_value"""

        # Test with tensor fill_value (the bug case)
        def func_tensor(x):
            return torch.full((2,), x, dtype=torch.float64)

        func_compiled = torch.compile(func_tensor, backend="eager")

        # Test with different values
        x1 = torch.tensor(5.0, dtype=torch.float64)
        x2 = torch.tensor(10.0, dtype=torch.float64)

        result1 = func_compiled(x1)
        expected1 = torch.full((2,), x1, dtype=torch.float64)
        self.assertEqual(result1, expected1)

        # This is where the bug occurred - second call reused first value
        result2 = func_compiled(x2)
        expected2 = torch.full((2,), x2, dtype=torch.float64)
        self.assertEqual(result2, expected2)

        # Test with different dtypes
        for dtype in [torch.float32, torch.float64, torch.int32, torch.int64]:

            def func_typed(x):
                return torch.full((3,), x, dtype=dtype)

            func_typed_compiled = torch.compile(func_typed, backend="eager")
            x_typed = torch.tensor(7, dtype=dtype)
            result = func_typed_compiled(x_typed)
            expected = torch.full((3,), x_typed, dtype=dtype)
            self.assertEqual(result, expected)

        # Test with non-tensor fill_value (scalar) to ensure we didn't break existing behavior
        def func_scalar(size):
            return torch.full((size,), 42.0, dtype=torch.float32)

        func_scalar_compiled = torch.compile(func_scalar, backend="eager")

        result_scalar = func_scalar_compiled(5)
        expected_scalar = torch.full((5,), 42.0, dtype=torch.float32)
        self.assertEqual(result_scalar, expected_scalar)

        # Test with different scalar values
        def func_scalar_param():
            # Test multiple calls with different hardcoded scalar values
            a = torch.full((2,), 3.14, dtype=torch.float32)
            b = torch.full((2,), 2.71, dtype=torch.float32)
            return a, b

        func_scalar_param_compiled = torch.compile(func_scalar_param, backend="eager")
        result_a, result_b = func_scalar_param_compiled()

        self.assertEqual(result_a, torch.full((2,), 3.14, dtype=torch.float32))
        self.assertEqual(result_b, torch.full((2,), 2.71, dtype=torch.float32))

    def test_full_with_tensor_fill_value_infers_dtype(self):
        cases = (
            (torch.bool, True),
            (torch.int32, 5),
            (torch.int64, 5),
            (torch.float16, 2.5),
            (torch.float64, 2.5),
        )

        for fill_dtype, value in cases:
            with self.subTest(fill_dtype=fill_dtype):

                def func(fill_value):
                    return torch.full((2,), fill_value)

                fill_value = torch.tensor(value, dtype=fill_dtype)
                expected = func(fill_value)
                result = torch.compile(func, backend="eager", fullgraph=True)(
                    fill_value
                )
                self.assertEqual(result, expected)
                self.assertEqual(result.dtype, expected.dtype)

    def test_full_with_tensor_fill_value_explicit_dtype(self):
        def func(fill_value, dtype):
            return torch.full((2,), fill_value, dtype=dtype)

        fill_value = torch.tensor(5, dtype=torch.int32)
        for dtype in (None, torch.float64):
            with self.subTest(dtype=dtype):
                expected = func(fill_value, dtype)
                result = torch.compile(func, backend="eager", fullgraph=True)(
                    fill_value, dtype
                )
                self.assertEqual(result, expected)
                self.assertEqual(result.dtype, expected.dtype)

    def test_full_with_tensor_fill_value_out_dtype(self):
        def func(fill_value, out):
            return torch.full((2,), fill_value, out=out)

        fill_value = torch.tensor(5, dtype=torch.int32)
        for out_dtype in (None, torch.float64):
            with self.subTest(out_dtype=out_dtype):
                expected_out = (
                    None if out_dtype is None else torch.empty(2, dtype=out_dtype)
                )
                result_out = (
                    None if out_dtype is None else torch.empty(2, dtype=out_dtype)
                )
                expected = func(fill_value, expected_out)
                result = torch.compile(func, backend="eager", fullgraph=True)(
                    fill_value, result_out
                )
                self.assertEqual(result, expected)
                self.assertEqual(result.dtype, expected.dtype)

    def test_full_with_parameter_fill_value_raises(self):
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fill_value = torch.nn.Parameter(torch.tensor(2.5))

            def forward(self, x):
                return torch.full((x.shape[0], x.shape[1], 2), self.fill_value)

        mod = Mod()
        x = torch.randn(3, 4)

        with self.assertRaises(TypeError):
            mod(x)

        opt_mod = torch.compile(mod, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            opt_mod(x)

    def test_full_with_parameter_subclass_fill_value_raises(self):
        class MyParam(torch.nn.Parameter):
            pass

        def func(x):
            return torch.full((2,), x)

        x = MyParam(torch.tensor(2.5))

        with self.assertRaises(TypeError):
            func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            func_compiled(x)

    @parametrize("non_leaf", (False, True))
    def test_full_with_requires_grad_fill_value_raises(self, non_leaf):
        def func(x):
            return torch.full((2,), x * 2 if non_leaf else x)

        x = torch.tensor(2.5, requires_grad=True)

        with self.assertRaises(TypeError):
            func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            func_compiled(x)

        torch._dynamo.reset()
        with self.assertRaises(TypeError):
            torch.compile(func, backend="eager")(x)

    @parametrize("shape", ((1,), (1, 1)))
    def test_full_with_non_0d_fill_value_raises(self, shape):
        def func(x):
            return torch.full((2,), x)

        x = torch.ones(shape)

        with self.assertRaises(TypeError):
            func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            func_compiled(x)

        torch._dynamo.reset()
        with self.assertRaises(TypeError):
            torch.compile(func, backend="eager")(x)

    def test_full_with_non_leaf_fill_value_under_no_grad(self):
        def func(x):
            return torch.full((2,), x * 2)

        x = torch.tensor(2.5, requires_grad=True)
        with torch.no_grad():
            expected = func(x)
            result = torch.compile(func, backend="eager", fullgraph=True)(x)

        self.assertEqual(result, expected)

    def test_full_with_no_grad_parameter_fill_value(self):
        def func(x):
            return torch.full((2,), x)

        x = torch.nn.Parameter(torch.tensor(2.5), requires_grad=False)
        expected = func(x)

        result = torch.compile(func, backend="eager", fullgraph=True)(x)

        self.assertEqual(result, expected)
        self.assertFalse(result.requires_grad)

    def test_full_with_detached_fill_value(self):
        def func(x):
            return torch.full((2,), (x * 2).detach())

        x = torch.tensor(2.5, requires_grad=True)
        expected = func(x)

        result = torch.compile(func, backend="eager", fullgraph=True)(x)

        self.assertEqual(result, expected)
        self.assertFalse(result.requires_grad)

    def test_full_with_tensor_subclass_fill_value(self):
        class MyTensor(torch.Tensor):
            pass

        def func(x):
            return torch.full((2,), x)

        x = torch.tensor(5.0).as_subclass(MyTensor)
        expected = func(x)

        func_compiled = torch.compile(func, backend="eager", fullgraph=True)
        result = func_compiled(x)

        self.assertEqual(result, expected)

    @parametrize("attr", ["__name__", "__qualname__"])
    def test_bound_method_name_readonly(self, attr):
        class A:
            def m(self):
                pass

        def fn(x, a, bm):
            out = []
            # a.m is built during tracing; bm is a bound method graph input.
            for m in (a.m, bm):
                try:
                    setattr(m, attr, "new")
                except AttributeError:
                    out.append(getattr(m, attr))
            return x + 1, out

        x = torch.ones(2)
        ref = fn(x, A(), A().m)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x, A(), A().m)
        self.assertEqual(ref, res)
        self.assertEqual(len(ref[1]), 2)

    def test_bound_method_setattr_delattr(self):
        class A:
            def m(self):
                pass

        def fn(x, a):
            out = []
            for name in ("__doc__", "__name__", "__defaults__", "__func__", "foo"):
                try:
                    setattr(a.m, name, 1)
                    out.append(False)
                except AttributeError:
                    out.append(True)
                try:
                    delattr(a.m, name)
                    out.append(False)
                except AttributeError:
                    out.append(True)
            return x + 1, out

        x = torch.ones(2)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x, A())
        self.assertEqual(res, fn(x, A()))

    @parametrize("kind", ["dict_iadd", "dict_setitem", "list_append", "list_extend"])
    def test_locally_defined_class_closure_mutation(self, kind):
        # Regression test for gh-197896
        state = {"n": 0} if kind.startswith("dict") else []

        class Helper:
            def touch(self):
                if kind == "dict_iadd":
                    state["n"] += 1
                elif kind == "dict_setitem":
                    state["k"] = 1
                elif kind == "list_append":
                    state.append(1)
                else:
                    state.extend([1])

        def f(x):
            Helper().touch()
            return x + 1

        expected_state = {
            "dict_iadd": {"n": 2},
            "dict_setitem": {"n": 0, "k": 1},
            "list_append": [1, 1],
            "list_extend": [1, 1],
        }[kind]
        g = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(g(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(g(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(state, expected_state)

    def test_locally_defined_context_manager_closure_mutation(self):
        # Locally defined context manager instantiated inside compiled function
        log = []

        class CM:
            def __enter__(self):
                log.append("enter")
                return self

            def __exit__(self, *a):
                log.append("exit")
                return False

        def f_cm(x):
            with CM():
                y = x + 1
            return y * 2

        g_cm = torch.compile(f_cm, backend="eager", fullgraph=True)
        res = g_cm(torch.ones(2))
        self.assertEqual(res, torch.full((2,), 4.0))
        self.assertEqual(log, ["enter", "exit"])

    def test_locally_defined_class_property_closure_mutation(self):
        # Locally defined class with @property mutating a closure variable
        prop_log = []

        class PropHelper:
            @property
            def val(self):
                prop_log.append("read")
                return 1

        def f_prop(x):
            return x + PropHelper().val

        g_prop = torch.compile(f_prop, backend="eager", fullgraph=True)
        self.assertEqual(g_prop(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(g_prop(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(prop_log, ["read", "read"])

    def test_locally_defined_method_nonlocal_rebind(self):
        n = 0

        class Helper:
            def touch(self):
                nonlocal n
                n += 1

        def fn(x):
            Helper().touch()
            return x + 1

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(n, 2)

    def test_locally_instantiated_method_rebind(self):
        # Rebinding a method, classmethod or __enter__ on the class of an object
        # built during tracing recompiles through that function's code guard.
        # Nothing here mutates captured state, so no other guard forces the
        # recompile.
        class Helper:
            def value(self):
                return 1

            @classmethod
            def cm_value(cls):
                return 10

        def new_value(self):
            return 2

        @classmethod
        def new_cm_value(cls):
            return 20

        class CM:
            def __enter__(self):
                return 100

            def __exit__(self, *args):
                return False

        def new_enter(self):
            return 200

        def fn(x):
            with CM() as v:
                return x + v + Helper().value() + Helper().cm_value()

        backend = torch._dynamo.testing.CompileCounterWithBackend("eager")
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.zeros(1)
        self.assertEqual(compiled(x), x + 111)
        self.assertEqual(compiled(x), x + 111)
        self.assertEqual(backend.frame_count, 1)
        Helper.value = new_value
        self.assertEqual(compiled(x), x + 112)
        self.assertEqual(backend.frame_count, 2)
        Helper.cm_value = new_cm_value
        self.assertEqual(compiled(x), x + 122)
        self.assertEqual(backend.frame_count, 3)
        CM.__enter__ = new_enter
        self.assertEqual(compiled(x), x + 222)
        self.assertEqual(backend.frame_count, 4)

    def test_lru_cache_method_closure_mutation(self):
        log = []

        class Helper:
            @functools.lru_cache(0)  # noqa: B019
            def touch(self):
                log.append("touch")

        def fn(x):
            Helper().touch()
            return x + 1

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(log, ["touch", "touch"])
        # touch's closure is sourced through Helper, so Dynamo guards on the
        # length of the captured log, as it does for any list it reads from a
        # source: the second call sees one more entry and recompiles.
        self.assertEqual(counter.frame_count, 2)

    def test_getattr_closure_mutation(self):
        log = []

        class Desc:
            def __get__(self, obj, objtype=None):
                log.append("desc")
                return 2

        class Helper:
            desc = Desc()

            def __getattr__(self, name):
                log.append(f"getattr:{name}")
                return 1

        def fn(x):
            return x + Helper().missing + Helper().desc

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([4.0]))
        self.assertEqual(log, ["getattr:missing", "desc"])

    def test_getattr_and_descriptor_get_rebind(self):
        # Rebinding __getattr__ or a descriptor's __get__ recompiles through
        # its code guard. Nothing here mutates captured state, so no other
        # guard forces the recompile.
        class Desc:
            def __get__(self, obj, objtype=None):
                return 2

        class Helper:
            desc = Desc()

            def __getattr__(self, name):
                return 1

        def new_get(self, obj, objtype=None):
            return 20

        def new_getattr(self, name):
            return 100

        def fn(x):
            return x + Helper().missing + Helper().desc

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.zeros(1)
        self.assertEqual(compiled(x), x + 3)
        self.assertEqual(compiled(x), x + 3)
        self.assertEqual(counter.frame_count, 1)
        Desc.__get__ = new_get
        self.assertEqual(compiled(x), x + 21)
        self.assertEqual(counter.frame_count, 2)
        Helper.__getattr__ = new_getattr
        self.assertEqual(compiled(x), x + 120)
        self.assertEqual(counter.frame_count, 3)

    def test_sourceless_inherited_class_attr_metaclass_shadow_recompiles(self):
        class Meta(type):
            @property
            def scale(cls):
                return 100

        class Base:
            scale = 2

        class Child(Base, metaclass=Meta):
            pass

        def fn(x):
            return x + Child().scale

        counter = torch._dynamo.testing.CompileCounterWithBackend("eager")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)

        self.assertEqual(Child.scale, 100)
        self.assertEqual(compiled(x), x + 2)
        self.assertEqual(compiled(x), x + 2)
        self.assertEqual(counter.frame_count, 1)

        Base.scale = 3
        self.assertEqual(compiled(x), x + 3)
        self.assertEqual(compiled(x), x + 3)
        self.assertEqual(counter.frame_count, 2)

    def test_locally_instantiated_init_staticmethod_compiled_closure_mutation(self):
        # __init__ runs through UserDefinedObjectVariable.call_method; the
        # staticmethod and the torch.compile-wrapped method go through
        # resolve_type_attr.
        log = []

        class Helper:
            def __init__(self):
                log.append("init")

            @staticmethod
            def touch():
                log.append("static")

            @torch.compile(backend="eager")
            def meth(self, x):
                log.append("compiled")
                return x + 1

        def fn(x):
            h = Helper()
            h.touch()
            return h.meth(x)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(log, ["init", "static", "compiled"] * 2)

    def test_locally_instantiated_init_staticmethod_rebind(self):
        class Helper:
            def __init__(self):
                self.v = 1

            @staticmethod
            def w():
                return 10

        def new_init(self):
            self.v = 2

        def new_w():
            return 20

        def fn(x):
            return x + Helper().v + Helper().w()

        counter = torch._dynamo.testing.CompileCounterWithBackend("eager")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.zeros(1)
        self.assertEqual(compiled(x), x + 11)
        self.assertEqual(compiled(x), x + 11)
        self.assertEqual(counter.frame_count, 1)

        Helper.__init__ = new_init
        self.assertEqual(compiled(x), x + 12)
        self.assertEqual(counter.frame_count, 2)

        Helper.w = staticmethod(new_w)
        self.assertEqual(compiled(x), x + 22)
        self.assertEqual(counter.frame_count, 3)

    def test_locally_instantiated_compiled_enter(self):
        # __enter__ is a torch.compile wrapper: Dynamo traces its
        # _torchdynamo_inline target, whose closure is not the wrapper's.
        log = []

        class CM:
            @torch.compile(backend="eager")
            def __enter__(self):
                log.append("enter")
                return self

            def __exit__(self, *args):
                return False

        def fn(x):
            with CM():
                return x + 1

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([2.0]))
        self.assertEqual(log, ["enter", "enter"])

    def test_locally_instantiated_compiled_dunder_methods(self):
        # The same for __exit__, __getattr__ and a descriptor's __get__.
        log = []

        class D:
            @torch.compile(backend="eager")
            def __get__(self, obj, objtype=None):
                log.append("get")
                return 2

        class Helper:
            d = D()

            def __enter__(self):
                return self

            @torch.compile(backend="eager")
            def __exit__(self, *args):
                log.append("exit")
                return False

            @torch.compile(backend="eager")
            def __getattr__(self, name):
                log.append(name)
                return 1

        def fn(x):
            with Helper():
                return x + Helper().missing + Helper().d

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([4.0]))
        self.assertEqual(compiled(torch.ones(1)), torch.tensor([4.0]))
        self.assertEqual(log, ["missing", "get", "exit"] * 2)

    def test_locally_instantiated_compiled_enter_rebind(self):
        class CM:
            @torch.compile(backend="eager")
            def __enter__(self):
                return 1

            def __exit__(self, *args):
                return False

        @torch.compile(backend="eager")
        def new_enter(self):
            return 2

        def fn(x):
            with CM() as v:
                return x + v

        counter = torch._dynamo.testing.CompileCounterWithBackend("eager")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.zeros(1)
        self.assertEqual(compiled(x), x + 1)
        self.assertEqual(compiled(x), x + 1)
        self.assertEqual(counter.frame_count, 1)

        CM.__enter__ = new_enter
        self.assertEqual(compiled(x), x + 2)
        self.assertEqual(counter.frame_count, 2)

    @parametrize("built_in_graph", [True, False])
    def test_compiled_method_held_across_graph_break(self, built_in_graph):
        # A bound torch.compile-wrapped method that is live at a graph break must
        # not be rebuilt from the unbound wrapper in Holder.__dict__["meth"],
        # which the resumed call would invoke without self.
        class Holder:
            def __init__(self):
                self.k = 1

            @torch.compile(backend="eager")
            def meth(self, x):
                return x + self.k

        def fn(h, x):
            if h is None:
                h = Holder()
            y = x * 2
            m = h.meth
            torch._dynamo.graph_break()
            return m(y)

        h = None if built_in_graph else Holder()
        x = torch.ones(2)
        counter = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=counter)(h, x), fn(h, x))
        if built_in_graph:
            # The method of an object built in the graph has no source, and
            # WrapperUserMethodVariable cannot reconstruct it, so Dynamo runs
            # the frame eagerly rather than rebuild it from the class dict.
            self.assertEqual(counter.frame_count, 0)
        else:
            # Passed in, the method is reconstructed from its attribute source
            # (h.meth): one graph before the break, one for the resumed call.
            self.assertEqual(counter.frame_count, 2)

    @parametrize("built_in_graph", [True, False])
    def test_compiled_classmethod_call_graph_breaks(self, built_in_graph):
        # A classmethod over a torch.compile wrapper binds the wrapper to the
        # class. Dynamo cannot inline that bound wrapper: it graph-breaks on the
        # call instead of failing internally, and the default mode falls back
        # to eager.
        class Helper:
            value = 3

            @classmethod
            @torch.compile(backend="eager")
            def method(cls, x):
                return x + cls.value

        def caller(h, x):
            if h is None:
                h = Helper()
            return h.method(x) * 2

        h = None if built_in_graph else Helper()
        x = torch.tensor([1.0, 2.0])
        self.assertEqual(
            torch.compile(caller, backend="eager")(h, x), torch.tensor([8.0, 10.0])
        )
        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported) as ctx:
            torch.compile(caller, backend="eager", fullgraph=True)(h, x)
        self.assertEqual(ctx.exception.gb_type, "Call to a wrapped bound method")


_FUNCTION_DEVICE_TEST_BASES = (
    FunctionTestsCudaOnly,
    FunctionTestsXpuOnly,
    FunctionTestsDevice,
)

instantiate_device_type_tests(FunctionTestsCudaOnly, globals(), only_for="cuda")
instantiate_device_type_tests(
    FunctionTestsXpuOnly, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    FunctionTestsDevice, globals(), except_for="cpu", allow_xpu=True
)


def get_function_device_test_classes():
    return [
        cls
        for cls in globals().values()
        if isinstance(cls, type)
        and cls not in _FUNCTION_DEVICE_TEST_BASES
        and issubclass(cls, _FUNCTION_DEVICE_TEST_BASES)
    ]


instantiate_parametrized_tests(FunctionTests)
instantiate_parametrized_tests(DefaultsTests)

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
