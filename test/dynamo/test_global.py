# Owner(s): ["module: dynamo"]

import builtins
import contextlib
import importlib.util
import os
import sys
import tempfile
import unittest
import weakref
from unittest import mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.exc import UncapturedHigherOrderOpError, Unsupported
from torch._dynamo.testing import same
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


try:
    from . import utils
except ImportError:
    import utils


class Pair:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def Foo():
    return Pair(1, 1)


g_counter = 1
g_list = [0, 1, 2]
g_dict = {"a": 0, "b": 1}
g_object = Foo()
g_tensor = torch.zeros(10)


_name: int = 0


def fresh_name() -> str:
    """create a new unique name for a variable: v0, v1, v2"""
    global _name
    r = f"v{_name}"
    _name += 1
    return r


def reset_name():
    global _name
    _name = 0


class TestGlobals(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_store_global_1(self):
        def fn(x):
            global g_counter
            val = x + g_counter
            g_counter += 1
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        res2 = fn(x)
        self.assertTrue(same(res2 - res1, torch.ones(10)))

    def test_store_global_2(self):
        def fn(x):
            global g_counter
            val = x + g_counter
            g_counter += 1
            g_counter += 1
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        """Wrap the second call with torch._dynamo as well"""
        opt_fn = torch.compile(fn, backend=cnts)
        res2 = opt_fn(x)
        self.assertTrue(same(res2 - res1, 2 * torch.ones(10)))

    def test_store_global_new(self):
        def fn(x):
            # Test create a new global
            global g_counter_new
            g_counter_new = x + 1
            return x + g_counter_new

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        self.assertTrue(same(res1, x + x + 1))

    def test_store_global_new_shadows_builtin(self):
        def fn_input(x):
            global input
            input = x
            return torch.conj(input)

        def fn_list(x):
            global list
            list = x
            return torch.conj(list)

        def fn_type(x):
            global type
            type = x
            return torch.conj(type)

        try:
            for name, fn in (
                ("input", fn_input),
                ("list", fn_list),
                ("type", fn_type),
            ):
                with self.subTest(name=name):
                    self.assertNotIn(name, globals())
                    x = torch.randn(4, 4)
                    cnts = torch._dynamo.testing.CompileCounter()
                    opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
                    result = opt_fn(x)
                    self.assertTrue(same(result, torch.conj(x)))
                    self.assertIs(globals()[name], x)
                    self.assertEqual(cnts.frame_count, 1)
                    self.assertTrue(same(opt_fn(x), torch.conj(x)))
                    self.assertEqual(cnts.frame_count, 1)
        finally:
            for name in ("input", "list", "type"):
                globals().pop(name, None)

    @torch._dynamo.config.patch(replay_record_enabled=True)
    def test_store_global_new_shadows_builtin_with_replay_recording(self):
        bias = 0

        def fn_list(x):
            global list
            list = x
            return torch.conj(list) + bias

        self.assertIsNotNone(fn_list.__closure__)
        self.assertNotIn("list", globals())
        x = torch.randn(4, 4)
        try:
            result = torch.compile(fn_list, backend="eager", fullgraph=True)(x)
            self.assertTrue(same(result, torch.conj(x)))
            self.assertIs(globals()["list"], x)
        finally:
            globals().pop("list", None)

    @torch._dynamo.config.patch(replay_record_enabled=True)
    def test_store_global_new_nonbuiltin_with_replay_recording(self):
        bias = 0

        def fn(x):
            global stored_global
            stored_global = x
            return torch.conj(stored_global) + bias

        self.assertIsNotNone(fn.__closure__)
        self.assertNotIn("stored_global", globals())
        x = torch.randn(4, 4)
        try:
            result = torch.compile(fn, backend="eager", fullgraph=True)(x)
            self.assertTrue(same(result, torch.conj(x)))
            self.assertIs(globals()["stored_global"], x)
        finally:
            globals().pop("stored_global", None)

    def test_load_builtin_without_global(self):
        def fn_input():
            return input

        def fn_list(x):
            return list(iter((x,)))

        def fn_type(x):
            return type(x)

        for name in ("input", "list", "type"):
            self.assertNotIn(name, globals())

        self.assertIs(
            torch.compile(fn_input, backend="eager", fullgraph=True)(),
            builtins.input,
        )
        x = torch.randn(4, 4)
        self.assertIs(
            torch.compile(fn_list, backend="eager", fullgraph=True)(x)[0],
            x,
        )
        self.assertIs(
            torch.compile(fn_type, backend="eager", fullgraph=True)(x),
            torch.Tensor,
        )

    def test_store_global_list(self):
        def fn(x):
            global g_list
            val = x + g_list[1]
            """
            Strictly speaking, we are not testing STORE_GLOBAL
            here, since STORE_SUBSCR is actually used to store.
            """
            g_list[1] += 1
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        res2 = fn(x)
        self.assertTrue(same(res2 - res1, torch.ones(10)))

    def test_store_global_list_2(self):
        def fn(x):
            global g_list
            val = x + g_list[1]
            g_list = [x + 1 for x in g_list]
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        res2 = fn(x)
        self.assertTrue(same(res2 - res1, torch.ones(10)))

    def test_store_global_dict(self):
        def fn(x):
            global g_dict
            val = x + g_dict["b"]
            """
            Strictly speaking, we are not testing STORE_GLOBAL
            here, since STORE_SUBSCR is actually used to store.
            """
            g_dict["b"] += 1
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        res2 = fn(x)
        self.assertTrue(same(res2 - res1, torch.ones(10)))

    def test_store_global_dict_2(self):
        def fn(x):
            global g_dict
            g_dict = {key: value + 1 for key, value in g_dict.items()}
            val = x + g_dict["b"]
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        res2 = fn(x)
        self.assertTrue(same(res2 - res1, torch.ones(10)))

    def test_store_global_object(self):
        def fn(x):
            global g_object
            val = x + g_object.y
            g_object.y += 1
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        res2 = fn(x)
        self.assertTrue(same(res2 - res1, torch.ones(10)))

    def test_store_global_cross_file(self):
        def fn(x):
            val = x + utils.g_tensor_export
            utils.g_tensor_export = utils.g_tensor_export + 1
            return val

        x = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res1 = opt_fn(x)
        res2 = fn(x)
        self.assertTrue(same(res2 - res1, torch.ones(10)))

    def test_store_global_inline_1(self):
        # Borrowed from test_python_autograd.py
        class Variable:
            def __init__(self, value: torch.Tensor, name: str | None = None):
                self.value = value
                self.name = name or fresh_name()

        def fn(a, b):
            a = Variable(a)
            b = Variable(b)
            return a.value + b.value, a.name + b.name

        a = torch.randn(10)
        b = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        v0, s0 = opt_fn(a, b)
        self.assertEqual(s0, "v0v1")
        reset_name()

    def test_store_global_inline_2(self):
        # Borrowed from test_python_autograd.py
        class Variable:
            def __init__(self, value: torch.Tensor, name: str | None = None):
                self.value = value
                self.name = name or fresh_name()

            @staticmethod
            def constant(value: torch.Tensor, name: str | None = None):
                return Variable(value, name)

        def fn(a, b):
            a = Variable.constant(a)
            b = Variable.constant(b)
            return a.value + b.value, a.name + b.name

        a = torch.randn(10)
        b = torch.randn(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        v0, s0 = opt_fn(a, b)
        self.assertEqual(s0, "v0v1")
        reset_name()

    def test_store_global_crossfile_inline(self):
        try:
            from . import mock_store_global_crossfile_inline
        except ImportError:
            import mock_store_global_crossfile_inline

        @torch.compile(backend="eager")
        def fn(x):
            mock_store_global_crossfile_inline.set_flag_true()
            mock_store_global_crossfile_inline.set_flag_false()
            return x + 1

        @torch.compile(backend="eager")
        def fn_set_true(x):
            mock_store_global_crossfile_inline.set_flag_true()
            return x + 1

        fn_set_true(torch.ones(2, 2))
        self.assertTrue(mock_store_global_crossfile_inline.global_flag)
        fn(torch.ones(2, 2))
        self.assertFalse(mock_store_global_crossfile_inline.global_flag)

    def test_store_global_builtin_shadow_crossfile_inline(self):
        try:
            from . import mock_store_global_crossfile_inline as mock_module
        except ImportError:
            import mock_store_global_crossfile_inline as mock_module

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return mock_module.shadow_list(x)

        x = torch.randn(4, 4)
        root_list = object()
        self.assertNotIn("list", globals())
        globals()["list"] = root_list
        try:
            self.assertTrue(same(fn(x), torch.conj(x)))
            self.assertIs(mock_module.list, x)
            self.assertIs(globals()["list"], root_list)
        finally:
            mock_module.__dict__.pop("list", None)
            globals().pop("list", None)

    def test_store_delete_global_builtin_crossfile_inline(self):
        try:
            from . import mock_store_global_crossfile_inline as mock_module
        except ImportError:
            import mock_store_global_crossfile_inline as mock_module

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return mock_module.store_delete_read_builtin(x)

        x = torch.randn(4, 4)
        self.assertNotIn("list", mock_module.__dict__)
        try:
            self.assertTrue(same(fn(x), x + 2))
            self.assertNotIn("list", mock_module.__dict__)
        finally:
            mock_module.__dict__.pop("list", None)

    def test_store_delete_global_nonbuiltin_crossfile_inline(self):
        try:
            from . import mock_store_global_crossfile_inline as mock_module
        except ImportError:
            import mock_store_global_crossfile_inline as mock_module

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return mock_module.store_delete_read_nonbuiltin(x)

        x = torch.randn(4, 4)
        self.assertNotIn("deleted_global_for_test", mock_module.__dict__)
        try:
            self.assertTrue(same(fn(x), x + 1))
            self.assertNotIn("deleted_global_for_test", mock_module.__dict__)
        finally:
            mock_module.__dict__.pop("deleted_global_for_test", None)

    def test_store_global_builtin_shadow_same_module_inline(self):
        def helper(x):
            global list
            list = x

        def fn(x):
            helper(x)
            return torch.conj(list)

        x = torch.randn(4, 4)
        try:
            self.assertTrue(
                same(
                    torch.compile(fn, backend="eager", fullgraph=True)(x),
                    torch.conj(x),
                )
            )
            self.assertIs(globals()["list"], x)
        finally:
            globals().pop("list", None)

    def test_builtin_only_crossfile_inline(self):
        try:
            from . import mock_store_global_crossfile_inline as mock_module
        except ImportError:
            import mock_store_global_crossfile_inline as mock_module

        from torch._dynamo.guards import GuardBuilder

        builtin_helper = mock_module.builtin_only
        global_helper = mock_module.read_global_flag

        def fn(x):
            return builtin_helper(x)

        def fn_with_global(x):
            return global_helper(x)

        x = torch.randn(4, 4)
        explanation = torch._dynamo.explain(fn)(x)

        self.assertEqual(explanation.graph_count, 1)
        (graph_output,) = explanation.graphs[0](x)
        self.assertTrue(same(graph_output, x + 4))

        control = torch._dynamo.explain(fn_with_global)(x)
        self.assertEqual(control.graph_count, 1)
        (control_output,) = control.graphs[0](x)
        self.assertTrue(same(control_output, x))
        control_module_sources = [
            guard.originating_source
            for guard in control.out_guards
            if guard.inner_create_fn() is GuardBuilder.MODULE_MATCH
        ]
        self.assertTrue(control_module_sources)
        self.assertFalse(
            any(
                guard.inner_create_fn() is GuardBuilder.MODULE_MATCH
                and guard.originating_source in control_module_sources
                for guard in explanation.out_guards
            )
        )

    def test_unregistered_importlib_module_globals(self):
        module_name = "test_dynamo_unregistered_module_181243"
        self.assertNotIn(module_name, sys.modules)

        with tempfile.TemporaryDirectory() as tmpdir:
            module_path = os.path.join(tmpdir, f"{module_name}.py")
            with open(module_path, "w") as f:
                f.write(
                    """
import functools
import torch


def _helper(x, scale):
    return x.sin() * scale


def my_fn(x, scale):
    return _helper(x, scale)


fn = functools.partial(my_fn, scale=2)
"""
                )

            spec = importlib.util.spec_from_file_location(module_name, module_path)
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertNotIn(module_name, sys.modules)

            x = torch.randn(4, 4)
            compiled = torch.compile(mod.fn, backend="eager", fullgraph=True)
            self.assertTrue(same(compiled(x), mod.fn(x)))

    def test_store_global_in_unregistered_importlib_module(self):
        module_name = "test_dynamo_unregistered_store_global_181243"
        self.assertNotIn(module_name, sys.modules)

        with tempfile.TemporaryDirectory() as tmpdir:
            module_path = os.path.join(tmpdir, f"{module_name}.py")
            with open(module_path, "w") as f:
                f.write(
                    """
import functools


flag = 0


def my_fn(x, scale):
    global flag
    flag = scale
    return x + flag


fn = functools.partial(my_fn, scale=2)
"""
                )

            spec = importlib.util.spec_from_file_location(module_name, module_path)
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertNotIn(module_name, sys.modules)

            x = torch.randn(4, 4)
            with self.assertRaisesRegex(
                Unsupported, "STORE_GLOBAL in non-module globals"
            ):
                torch.compile(mod.fn, backend="eager", fullgraph=True)(x)

            mod.flag = 0
            compiled = torch.compile(mod.fn, backend="eager")
            self.assertTrue(same(compiled(x), x + 2))
            self.assertEqual(mod.flag, 2)


@contextlib.contextmanager
def crossfile_globals(**updates):
    try:
        from . import mock_store_global_crossfile_inline
    except ImportError:
        import mock_store_global_crossfile_inline

    with mock.patch.dict(mock_store_global_crossfile_inline.__dict__, updates):
        yield mock_store_global_crossfile_inline


def _delete_missing_fn(name):
    if name == "len":

        def fn(x):
            global len
            del len
            return x + 1

    else:

        def fn(x):
            global _dg_a
            del _dg_a
            return x + 1

    return fn


def _delete_twice_fn(prestore):
    if prestore:

        def fn(x):
            global _dg_a
            _dg_a = 1
            del _dg_a
            del _dg_a
            return x + 1

    else:

        def fn(x):
            global _dg_a
            del _dg_a
            del _dg_a
            return x + 1

    return fn


def _delete_then_read_fn(name):
    if name == "len":

        def fn(x):
            global len
            del len
            return x + len([1, 2])

    else:

        def fn(x):
            global _dg_a
            del _dg_a
            try:
                y = _dg_a * 2
            except NameError:
                y = x * 0
            return x + y

    return fn


@instantiate_parametrized_tests
class TestDeleteGlobal(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _assert_delete_missing_global(
        self, fn, name, args=(), still_bound=False, namespace=None
    ):
        if namespace is None:
            namespace = globals()
        with self.assertRaisesRegex(
            Unsupported, f"raised exception NameError.*name '{name}' is not defined"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(*args)
        if still_bound:
            self.assertIn(name, namespace)
        else:
            self.assertNotIn(name, namespace)
        torch._dynamo.reset()
        cnt = torch._dynamo.testing.CompileCounter()
        with self.assertRaisesRegex(NameError, f"name '{name}' is not defined"):
            torch.compile(fn, backend=cnt, fullgraph=False)(*args)
        self.assertEqual(cnt.frame_count, 0)

    def test_delete_global(self):
        with mock.patch.dict(globals(), {"_dg_a": 10}):

            def fn(x):
                global _dg_a
                del _dg_a
                return x + 1

            x = torch.ones(2, 2)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), x + 1)
            self.assertNotIn("_dg_a", globals())

    @parametrize("name", ("_dg_a", "len"))
    def test_delete_missing_global(self, name):
        with mock.patch.dict(globals()):
            self._assert_delete_missing_global(
                _delete_missing_fn(name), name, (torch.ones(2, 2),)
            )

    def test_delete_missing_global_caught_by_caller(self):
        with mock.patch.dict(globals()):

            def inner():
                global _dg_a
                del _dg_a

            def fn(x):
                try:
                    inner()
                except NameError:
                    pass
                return x + 1

            x = torch.ones(2, 2)
            for fullgraph in (True, False):
                with self.subTest(fullgraph=fullgraph):
                    torch._dynamo.reset()
                    cnt = torch._dynamo.testing.CompileCounter()
                    opt_fn = torch.compile(fn, backend=cnt, fullgraph=fullgraph)
                    self.assertEqual(opt_fn(x), x + 1)
                    self.assertEqual(cnt.frame_count, 1)

    # policy=error flags the zero-net store+delete as an unreplayed side
    # effect; the shape itself matches eager without the policy.
    def test_delete_global_created_then_deleted(self):
        with mock.patch.dict(globals()):
            with torch._dynamo.config.patch(side_effect_replay_policy="error"):

                def fn(x):
                    global _dg_a
                    _dg_a = 1
                    del _dg_a
                    return x + 1

                x = torch.ones(2, 2)
                with self.assertRaisesRegex(RuntimeError, "found certain side effects"):
                    torch.compile(fn, backend="eager", fullgraph=True)(x)
            self.assertNotIn("_dg_a", globals())

    @parametrize("preexisting", (True, False))
    def test_delete_global_twice(self, preexisting):
        with mock.patch.dict(globals(), {"_dg_a": 1} if preexisting else {}):
            self._assert_delete_missing_global(
                _delete_twice_fn(not preexisting),
                "_dg_a",
                (torch.ones(2, 2),),
                still_bound=preexisting,
            )
            if preexisting:
                self.assertNotIn("_dg_a", globals())

    # The re-bound name keeps its old __dict__ slot instead of appending
    # where eager re-inserts it.
    @unittest.expectedFailure
    def test_delete_global_then_store_matches_eager_dict_order(self):
        with mock.patch.dict(globals(), {"_dg_a": 1, "_dg_pad": 0}):

            def fn(x):
                global _dg_a
                del _dg_a
                _dg_a = 7
                return x + 1

            x = torch.ones(2, 2)
            torch.compile(fn, backend="eager", fullgraph=True)(x)
            compiled_position = list(globals()).index("_dg_a")
            globals()["_dg_a"] = 1
            fn(x)
            self.assertEqual(compiled_position, list(globals()).index("_dg_a"))

    def test_delete_global_read_write_chain(self):
        with mock.patch.dict(globals(), {"_dg_a": 1}):

            def fn(x):
                global _dg_a
                _dg_a = x + 1
                y = _dg_a * 2
                del _dg_a
                _dg_a = y + 5
                z = _dg_a * 3
                return x + y + z

            x = torch.ones(2, 2)
            expected = fn(x)
            expected_global = globals()["_dg_a"]
            globals()["_dg_a"] = 1

            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), expected)
            self.assertEqual(globals()["_dg_a"], expected_global)

    def test_delete_global_created_then_deleted_read(self):
        with mock.patch.dict(globals()):

            def fn(x):
                global _dg_a
                _dg_a = x + 1
                del _dg_a
                try:
                    y = _dg_a * 2
                except NameError:
                    y = x * 0
                return x + y

            x = torch.ones(2, 2)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), x)
            self.assertNotIn("_dg_a", globals())

    @parametrize("name", ("_dg_a", "len"))
    def test_delete_global_then_read(self, name):
        with mock.patch.dict(
            globals(),
            {"_dg_a": 1} if name == "_dg_a" else {"len": lambda _: "shadow"},
        ):
            x = torch.ones(2, 2)
            opt_fn = torch.compile(
                _delete_then_read_fn(name), backend="eager", fullgraph=True
            )
            self.assertEqual(opt_fn(x), x + 2 if name == "len" else x)
            self.assertNotIn(name, globals())

    def test_delete_tensor_global(self):
        with mock.patch.dict(globals()):

            def fn(x):
                global _dg_a
                y = _dg_a + 1
                del _dg_a
                return x + y

            x = torch.ones(2, 2)
            tensor = torch.ones(2, 2)
            globals()["_dg_a"] = tensor
            ref = weakref.ref(tensor)
            del tensor

            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), x + x + 1)
            self.assertNotIn("_dg_a", globals())
            self.assertIsNone(ref(), "deleting the global kept the tensor alive")

    def test_delete_global_crossfile_inline(self):
        with crossfile_globals(delete_value=True) as mod:

            @torch.compile(backend="eager", fullgraph=True)
            def fn(x):
                mod.delete_value_fn()
                return x + 1

            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x + 1)
            self.assertNotIn("delete_value", mod.__dict__)

    def test_delete_global_crossfile_missing(self):
        with crossfile_globals() as mod:

            def fn(x):
                mod.delete_missing_value_fn()
                return x + 1

            self._assert_delete_missing_global(
                fn,
                "delete_missing_value",
                (torch.ones(2, 2),),
                namespace=mod.__dict__,
            )

    def test_delete_global_crossfile_then_read(self):
        with crossfile_globals(delete_value=1) as mod:

            def fn(x):
                try:
                    mod.delete_value_fn()
                    y = mod.read_delete_value_fn()
                except NameError:
                    y = x * 0
                return x + y

            x = torch.ones(2, 2)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), x)
            self.assertNotIn("delete_value", mod.__dict__)

    def test_delete_global_crossfile_then_getattr(self):
        with crossfile_globals(delete_value=1) as mod:

            def fn(x):
                mod.delete_value_fn()
                try:
                    return x + mod.delete_value
                except AttributeError:
                    return x - 1

            x = torch.ones(2, 2)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), x - 1)
            self.assertNotIn("delete_value", mod.__dict__)

    def test_delete_global_crossfile_module_getattr(self):
        try:
            from . import mock_delete_global_pep562 as mod
        except ImportError:
            import mock_delete_global_pep562 as mod

        with mock.patch.dict(mod.__dict__):

            def fn(x):
                mod.create_delete_missing_value_fn()
                return x + 1

            x = torch.ones(2, 2)
            fn(x)
            self.assertNotIn("create_delete_missing_value", mod.__dict__)
            torch._dynamo.reset()
            with self.assertRaisesRegex(
                Unsupported, "DELETE_GLOBAL in module with __getattr__"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
            self.assertEqual(opt_fn(x), x + 1)
            self.assertNotIn("create_delete_missing_value", mod.__dict__)

    def test_delete_global_crossfile_pending_dict_write(self):
        with crossfile_globals() as mod:

            def fn(x):
                mod.__dict__["delete_missing_value"] = 9
                try:
                    mod.delete_missing_value_fn()
                except NameError:
                    return x + 2
                return x + 1

            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x + 1)
            self.assertNotIn("delete_missing_value", mod.__dict__)
            mod.__dict__.pop("delete_missing_value", None)
            torch._dynamo.reset()
            with self.assertRaisesRegex(
                Unsupported, "DELETE_GLOBAL with a module namespace access"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
            self.assertEqual(opt_fn(x), x + 1)
            self.assertNotIn("delete_missing_value", mod.__dict__)

    def test_delete_global_crossfile_pending_getattr(self):
        with crossfile_globals(delete_value=1) as mod:

            def fn(x):
                mod.__getattr__ = lambda name: 42
                mod.delete_value_fn()
                try:
                    return x + mod.delete_value
                except AttributeError:
                    return x - 1

            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x + 42)
            self.assertNotIn("delete_value", mod.__dict__)
            mod.__dict__.pop("__getattr__", None)
            mod.__dict__["delete_value"] = 1
            torch._dynamo.reset()
            with self.assertRaisesRegex(
                Unsupported, "DELETE_GLOBAL in module with __getattr__"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
            self.assertEqual(opt_fn(x), x + 42)
            self.assertNotIn("delete_value", mod.__dict__)

    # policy=error flags the zero-net store+delete as an unreplayed side
    # effect; the shape itself matches eager without the policy.
    def test_delete_global_crossfile_created_then_deleted(self):
        with crossfile_globals() as mod:
            with torch._dynamo.config.patch(side_effect_replay_policy="error"):

                @torch.compile(backend="eager", fullgraph=True)
                def fn(x):
                    mod.store_then_delete_missing_fn()
                    return x + 1

                x = torch.ones(2, 2)
                with self.assertRaisesRegex(RuntimeError, "found certain side effects"):
                    fn(x)
            self.assertNotIn("store_then_delete_missing_value", mod.__dict__)

    def test_delete_global_crossfile_created_then_deleted_replays_delete(self):
        with crossfile_globals() as mod:

            def fn(x):
                mod.store_then_delete_missing_fn()
                return x + 1

            x = torch.ones(2, 2)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), x + 1)
            self.assertNotIn("store_then_delete_missing_value", mod.__dict__)

    def test_delete_global_crossfile_read_write_chain(self):
        with crossfile_globals(store_read_delete_store_read_value=1) as mod:

            def fn(x):
                return mod.store_read_delete_store_read_value_fn(x) + x

            x = torch.ones(2, 2)
            expected = fn(x)
            expected_value = mod.store_read_delete_store_read_value
            mod.store_read_delete_store_read_value = 1

            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), expected)
            self.assertEqual(mod.store_read_delete_store_read_value, expected_value)

    @parametrize("preexisting", (True, False))
    def test_delete_global_presence_flip(self, preexisting):
        with mock.patch.dict(globals(), {"_dg_a": 1} if preexisting else {}):

            def fn(x):
                global _dg_a
                y = x + 1
                try:
                    del _dg_a
                except NameError:
                    y = y + 1
                return y

            x = torch.ones(2, 2)
            cnt = torch._dynamo.testing.CompileCounter()
            opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
            self.assertEqual(opt_fn(x), x + 1 if preexisting else x + 2)
            self.assertEqual(cnt.frame_count, 1)
            if preexisting:
                self.assertNotIn("_dg_a", globals())
                self.assertEqual(opt_fn(x), x + 2)
                self.assertEqual(cnt.frame_count, 2)
            else:
                globals()["_dg_a"] = 1
                self.assertEqual(opt_fn(x), x + 1)
                self.assertNotIn("_dg_a", globals())
                self.assertEqual(cnt.frame_count, 2)

    def test_delete_global_crossfile_presence_flip(self):
        with crossfile_globals() as mod:
            mod.__dict__.pop("flip_value")

            def fn(x):
                y = x + 1
                try:
                    mod.delete_flip_value_fn()
                except NameError:
                    y = y + 1
                return y

            x = torch.ones(2, 2)
            cnt = torch._dynamo.testing.CompileCounter()
            opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
            self.assertEqual(opt_fn(x), x + 2)
            self.assertEqual(cnt.frame_count, 1)

            mod.flip_value = 1
            self.assertEqual(opt_fn(x), x + 1)
            self.assertEqual(cnt.frame_count, 2)
            self.assertNotIn("flip_value", mod.__dict__)

    def test_delete_global_inside_hop(self):
        def true_fn(y):
            global _dg_hop
            del _dg_hop
            return y + 1

        def false_fn(y):
            return y - 1

        def fn(x):
            global _dg_hop
            _dg_hop = 1
            return torch.cond(x.sum() > 0, true_fn, false_fn, (x,))

        with mock.patch.dict(globals()):
            with self.assertRaisesRegex(
                UncapturedHigherOrderOpError, "HOP: Unsafe side effect"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(2, 2))
            self.assertNotIn("_dg_hop", globals())

        with mock.patch.dict(globals(), {"_dg_hop": 1}):

            def delete_existing_fn(y):
                global _dg_hop
                del _dg_hop
                return y + 1

            def delete_existing(x):
                return torch.cond(x.sum() > 0, delete_existing_fn, false_fn, (x,))

            with self.assertRaisesRegex(
                UncapturedHigherOrderOpError, "HOP: Unsafe side effect"
            ):
                torch.compile(delete_existing, backend="eager", fullgraph=True)(
                    torch.ones(2, 2)
                )
            self.assertIn("_dg_hop", globals())

    def test_clone_copies_deleted_globals_registry(self):
        from torch._dynamo.side_effects import SideEffects

        output_graph = mock.Mock()
        side_effects = SideEffects(output_graph=output_graph)
        namespace = {"__name__": "test_clone_registry"}
        side_effects.deleted_globals_by_dict[id(namespace)] = (namespace, {"x"})

        cloned = side_effects.clone()
        self.assertEqual(
            cloned.deleted_globals_by_dict, side_effects.deleted_globals_by_dict
        )
        self.assertIsNot(
            cloned.deleted_globals_by_dict[id(namespace)][1],
            side_effects.deleted_globals_by_dict[id(namespace)][1],
        )
        cloned.deleted_globals_by_dict[id(namespace)][1].add("y")
        self.assertNotIn("y", side_effects.deleted_globals_by_dict[id(namespace)][1])

    @parametrize("preexisting", (True, False))
    def test_delete_global_through_module_object(self, preexisting):
        me = sys.modules[__name__]
        with mock.patch.dict(globals(), {"_dg_a": 1} if preexisting else {}):

            def fn(x):
                global _dg_a
                me._dg_a = 5
                del _dg_a
                return x + 1

            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x + 1)
            self.assertNotIn("_dg_a", globals())
            torch._dynamo.reset()
            with self.assertRaisesRegex(
                Unsupported, "DELETE_GLOBAL with a module namespace access"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
            self.assertEqual(opt_fn(x), x + 1)
            self.assertNotIn("_dg_a", globals())

    def test_delete_global_stale_dict_replay(self):
        me = sys.modules[__name__]
        with mock.patch.dict(globals(), {"_dg_a": 1}):

            def fn(x):
                global _dg_a
                me.__dict__["_dg_b"] = 2
                del _dg_a
                return x + 1

            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x + 1)
            self.assertNotIn("_dg_a", globals())
            self.assertIn("_dg_b", globals())
            globals().pop("_dg_b")
            globals()["_dg_a"] = 1
            torch._dynamo.reset()
            with self.assertRaisesRegex(
                Unsupported, "DELETE_GLOBAL with a module namespace access"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
            torch._dynamo.reset()
            globals().pop("_dg_b", None)
            globals()["_dg_a"] = 1
            opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
            self.assertEqual(opt_fn(x), x + 1)
            self.assertNotIn("_dg_a", globals())
            self.assertIn("_dg_b", globals())

    def test_delete_global_created_then_store_read(self):
        with mock.patch.dict(globals()):

            def fn(x):
                global _dg_a
                _dg_a = 1
                del _dg_a
                _dg_a = 2
                return x + _dg_a

            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x + 2)
            self.assertEqual(globals()["_dg_a"], 2)
            globals().pop("_dg_a")
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x), x + 2)
            self.assertEqual(globals()["_dg_a"], 2)
            torch._dynamo.reset()
            globals().pop("_dg_a")
            opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
            self.assertEqual(opt_fn(x), x + 2)
            self.assertEqual(globals()["_dg_a"], 2)

    def test_delete_missing_global_read_after_caught_failed_del(self):
        with mock.patch.dict(globals()):

            def fn(x):
                global _dg_a
                try:
                    del _dg_a
                except NameError:
                    pass
                return x + _dg_a  # noqa: F821

            x = torch.ones(2, 2)
            with self.assertRaisesRegex(NameError, "name '_dg_a' is not defined"):
                fn(x)
            with self.assertRaisesRegex(Unsupported, "name '_dg_a' is not defined"):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
            torch._dynamo.reset()
            with self.assertRaisesRegex(NameError, "name '_dg_a' is not defined"):
                torch.compile(fn, backend="eager", fullgraph=False)(x)

    @parametrize(
        "shape",
        (
            "hasattr",
            "attr",
            "contains",
            "getattr",
            "getattr_default",
            "getattr_dict",
            "dir",
        ),
    )
    def test_delete_global_module_read_after(self, shape):
        me = sys.modules[__name__]

        def fn_hasattr(x):
            global _dg_a
            del _dg_a
            return x + (1 if hasattr(me, "_dg_a") else 0)

        def fn_attr(x):
            global _dg_a
            del _dg_a
            try:
                return x + me._dg_a
            except AttributeError:
                return x - 1

        def fn_contains(x):
            global _dg_a
            del _dg_a
            return x + (1 if "_dg_a" in me.__dict__ else 0)

        def fn_getattr(x):
            global _dg_a
            del _dg_a
            try:
                return x + getattr(me, "_dg_a")  # noqa: B009
            except AttributeError:
                return x - 1

        def fn_getattr_default(x):
            global _dg_a
            del _dg_a
            return x + getattr(me, "_dg_a", 0)

        def fn_dir(x):
            global _dg_a
            del _dg_a
            return x + (1 if "_dg_a" in dir(me) else 0)

        def fn_getattr_dict(x):
            global _dg_a
            del _dg_a
            return x + (1 if "_dg_a" in getattr(me, "__dict__") else 0)  # noqa: B009

        fn, expected = {
            "hasattr": (fn_hasattr, lambda x: x),
            "attr": (fn_attr, lambda x: x - 1),
            "contains": (fn_contains, lambda x: x),
            "getattr": (fn_getattr, lambda x: x - 1),
            "getattr_default": (fn_getattr_default, lambda x: x),
            "getattr_dict": (fn_getattr_dict, lambda x: x),
            "dir": (fn_dir, lambda x: x),
        }[shape]
        with mock.patch.dict(globals(), {"_dg_a": 1}):
            x = torch.ones(2, 2)
            self.assertEqual(fn(x), expected(x))
            self.assertNotIn("_dg_a", globals())
            for fullgraph in (True, False):
                torch._dynamo.reset()
                globals()["_dg_a"] = 1
                with self.subTest(fullgraph=fullgraph):
                    if fullgraph:
                        with self.assertRaisesRegex(
                            Unsupported,
                            "DELETE_GLOBAL with a module namespace access",
                        ):
                            torch.compile(fn, backend="eager", fullgraph=True)(x)
                    else:
                        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
                        self.assertEqual(opt_fn(x), expected(x))
                        self.assertNotIn("_dg_a", globals())

    def test_delete_global_module_getattr_other_name(self):
        me = sys.modules[__name__]

        def fn(x):
            global _dg_a
            del _dg_a
            return x + getattr(me, "_dg_b") + getattr(me, "_dg_missing", 3)  # noqa: B009

        x = torch.ones(2, 2)
        with mock.patch.dict(globals(), {"_dg_a": 1, "_dg_b": 2}):
            out = torch.compile(fn, backend="eager", fullgraph=True)(x)
            self.assertEqual(out, x + 5)
            self.assertNotIn("_dg_a", globals())

    @parametrize("shape", ("attr", "setitem", "update", "setdefault"))
    def test_delete_global_module_write_after(self, shape):
        me = sys.modules[__name__]

        def fn_attr(x):
            global _dg_a
            del _dg_a
            me._dg_a = 5
            return x + 1

        def fn_setitem(x):
            global _dg_a
            del _dg_a
            me.__dict__["_dg_a"] = 5
            return x + 1

        def fn_update(x):
            global _dg_a
            del _dg_a
            me.__dict__.update(_dg_a=5)
            return x + 1

        def fn_setdefault(x):
            global _dg_a
            del _dg_a
            me.__dict__.setdefault("_dg_a", 5)
            return x + 1

        fn, expected, g_after = {
            "attr": (fn_attr, lambda x: x + 1, 5),
            "setitem": (fn_setitem, lambda x: x + 1, 5),
            "update": (fn_update, lambda x: x + 1, 5),
            "setdefault": (fn_setdefault, lambda x: x + 1, 5),
        }[shape]
        with mock.patch.dict(globals(), {"_dg_a": 1}):
            x = torch.ones(2, 2)
            self.assertEqual(fn(x), expected(x))
            self.assertEqual(globals().get("_dg_a"), g_after)
            for fullgraph in (True, False):
                torch._dynamo.reset()
                globals()["_dg_a"] = 1
                with self.subTest(fullgraph=fullgraph):
                    if fullgraph:
                        with self.assertRaisesRegex(
                            Unsupported,
                            "DELETE_GLOBAL with a module namespace access",
                        ):
                            torch.compile(fn, backend="eager", fullgraph=True)(x)
                    else:
                        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
                        self.assertEqual(opt_fn(x), expected(x))
                        self.assertEqual(globals().get("_dg_a"), g_after)

    def test_delete_global_module_dict_alias_after(self):
        me = sys.modules[__name__]

        def fn(x):
            global _dg_a
            d = me.__dict__
            del _dg_a
            return x + (1 if "_dg_a" in list(d) else 0)

        with mock.patch.dict(globals(), {"_dg_a": 1}):
            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x)
            self.assertNotIn("_dg_a", globals())
            for fullgraph in (True, False):
                torch._dynamo.reset()
                globals()["_dg_a"] = 1
                with self.subTest(fullgraph=fullgraph):
                    if fullgraph:
                        with self.assertRaisesRegex(
                            Unsupported,
                            "DELETE_GLOBAL with a module namespace access",
                        ):
                            torch.compile(fn, backend="eager", fullgraph=True)(x)
                    else:
                        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
                        self.assertEqual(opt_fn(x), x)
                        self.assertNotIn("_dg_a", globals())

    def test_delete_global_module_dict_realized_before(self):
        me = sys.modules[__name__]

        def fn(x):
            global _dg_a
            d = me.__dict__
            d.get("_dg_pad")
            del _dg_a
            return x + (1 if "_dg_a" in list(d) else 0)

        with mock.patch.dict(globals(), {"_dg_a": 1, "_dg_pad": 0}):
            x = torch.ones(2, 2)
            self.assertEqual(fn(x), x)
            self.assertNotIn("_dg_a", globals())
            for fullgraph in (True, False):
                torch._dynamo.reset()
                globals()["_dg_a"] = 1
                globals()["_dg_pad"] = 0
                with self.subTest(fullgraph=fullgraph):
                    if fullgraph:
                        with self.assertRaisesRegex(
                            Unsupported,
                            "DELETE_GLOBAL with a module namespace access",
                        ):
                            torch.compile(fn, backend="eager", fullgraph=True)(x)
                    else:
                        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
                        self.assertEqual(opt_fn(x), x)
                        self.assertNotIn("_dg_a", globals())

    def test_delete_global_in_unregistered_importlib_module(self):
        module_name = "test_dynamo_unregistered_delete_global_181243"
        self.assertNotIn(module_name, sys.modules)

        with tempfile.TemporaryDirectory() as tmpdir:
            module_path = os.path.join(tmpdir, f"{module_name}.py")
            with open(module_path, "w") as f:
                f.write(
                    """
import functools


flag = 1


def my_fn(x):
    global flag
    del flag
    return x + 1


fn = functools.partial(my_fn)
"""
                )

            spec = importlib.util.spec_from_file_location(module_name, module_path)
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertNotIn(module_name, sys.modules)

            x = torch.randn(4, 4)
            with self.assertRaisesRegex(
                Unsupported, "DELETE_GLOBAL in non-module globals"
            ):
                torch.compile(mod.fn, backend="eager", fullgraph=True)(x)
            self.assertEqual(mod.flag, 1)
            with self.assertRaisesRegex(
                Unsupported, "DELETE_GLOBAL in non-module globals"
            ):
                torch.compile(mod.my_fn, backend="eager", fullgraph=True)(x)
            self.assertEqual(mod.flag, 1)

            compiled = torch.compile(mod.fn, backend="eager")
            self.assertTrue(same(compiled(x), x + 1))
            self.assertNotIn("flag", mod.__dict__)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
