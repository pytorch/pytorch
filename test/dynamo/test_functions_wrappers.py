# Owner(s): ["module: dynamo"]
import collections
import functools
import os
import sys
from unittest.mock import patch

import torch
import torch._dynamo.test_case
from torch._dynamo.testing import CompileCounterWithBackend
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class FunctionWrapperTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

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


instantiate_parametrized_tests(FunctionWrapperTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
