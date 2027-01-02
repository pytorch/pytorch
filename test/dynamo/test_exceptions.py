# Owner(s): ["module: dynamo"]

import contextlib
import dataclasses
import gc
import operator
import random
import sys
import unittest

import torch
import torch._dynamo.config
import torch._dynamo.test_case
import torch._functorch.config
import torch.nn
import torch.utils.checkpoint
from torch._dynamo.bytecode_transformation import Instruction
from torch._dynamo.exc import get_dynamo_observed_exception, Unsupported
from torch._dynamo.symbolic_convert import SpeculationLog, SpeculationLogDivergence
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import common_constant_types
from torch.testing._internal.common_utils import (
    disable_gc,
    HardwareClassification,
    instantiate_parametrized_tests,
    make_dynamo_test,
    parametrize,
)


class CustomException(Exception):
    pass


class CustomExceptionMeta(type):
    def __instancecheck__(cls, instance):
        return True


class CustomExceptionWithInstanceCheck(Exception, metaclass=CustomExceptionMeta):
    pass


class CustomExceptionWithArgs(Exception):
    def __init__(self, a, b=None):
        self.a = a
        self.b = b


class MyException(OSError):
    pass


# The writable BaseException attributes live on the wrapped ExceptionVariable
# rather than in the instance __dict__, so both the in-region read and the
# object escaping the compiled region need explicit handling.
WRITABLE_BASE_EXCEPTION_ATTRS = [
    "args",
    "__cause__",
    "__context__",
    "__suppress_context__",
]


def exception_attr_value(attr):
    """A value valid for *attr*, built inside the traced region."""
    if attr == "args":
        return ("y",)
    if attr == "__suppress_context__":
        return True
    return ValueError("inner")


def comparable(value):
    """Exceptions compare by identity, so compare type and args instead."""
    if isinstance(value, BaseException):
        return type(value), value.args
    return value


class ExceptionTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_for_iter_propagates_index_error(self):
        class BadIter:
            def __iter__(self):
                return self

            def __next__(self):
                raise IndexError("bad iterator")

        def fn(x):
            try:
                for value in BadIter():
                    x = x + value
            except IndexError:
                return x + 1
            return x - 1

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_for_iter_getitem_index_error_ends_iteration(self):
        class SequenceOnly:
            def __getitem__(self, index):
                if index == 2:
                    raise IndexError
                return index + 1

        def fn(x):
            for value in SequenceOnly():
                x = x + value
            return x

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), x + 3)

    @parametrize(
        "exc_type",
        [BaseException, Exception, ValueError, RuntimeError, StopIteration, OSError],
        name_fn=lambda exc_type: exc_type.__name__,
    )
    def test_builtin_exception_keyword_arguments(self, exc_type):
        def fn():
            empty = exc_type().args
            positional = exc_type("hello", 42).args

            try:
                exc_type(a=1)
            except TypeError as error:
                keyword_error = str(error)

            try:
                exc_type("hello", a=1)
            except TypeError as error:
                mixed_error = str(error)

            return empty, positional, keyword_error, mixed_error

        expected = (
            (),
            ("hello", 42),
            f"{exc_type.__name__}() takes no keyword arguments",
            f"{exc_type.__name__}() takes no keyword arguments",
        )
        self.assertEqual(fn(), expected)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(), expected)

    @parametrize(
        "exc_type",
        [BaseExceptionGroup, ExceptionGroup],
        name_fn=lambda exc_type: exc_type.__name__,
    )
    def test_exception_group_keyword_validation_order(self, exc_type):
        def fn(x):
            try:
                exc_type("message", [], a=1)
            except ValueError:
                return x + 1
            except TypeError:
                return x + 2

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(fn(x), x + 1)
        self.assertEqual(compiled(x), x + 1)

    def test_custom_exception_keywords_from_exit(self):
        class MyError(Exception):
            def __init__(self, message, code=0):
                super().__init__(message)
                self.code = code

        class Context:
            def __enter__(self):
                return self

            def __exit__(self, typ, value, traceback):
                raise typ("wrapped", code=1)

        def fn(x):
            try:
                with Context():
                    raise MyError("original")
            except MyError as error:
                return x + error.code
            except TypeError:
                return x + 2

        x = torch.ones(1)
        self.assertEqual(fn(x), x + 1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), x + 1)

    @parametrize(
        "exc_type",
        [ImportError, ModuleNotFoundError, UnboundLocalError],
        name_fn=lambda exc_type: exc_type.__name__,
    )
    def test_exception_keyword_fallback(self, exc_type):
        def fn(x):
            try:
                error = exc_type("missing", name="target")
                return x + 1, error.name
            except TypeError:
                return x + 2, None

        x = torch.ones(1)
        self.assertEqual(fn(x), (x + 1, "target"))
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_exception_supported_keyword_arguments(self):
        def fn(x):
            attribute_error = AttributeError("missing", name="field", obj=x)
            name_error = NameError("missing", name="variable")
            return (
                x.sin(),
                attribute_error.args,
                attribute_error.name,
                attribute_error.obj,
                name_error.args,
                name_error.name,
            )

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    def test_exception(self):
        def fn(x):
            x = torch.cos(x)
            try:
                x = torch.sin(x)
                raise NotImplementedError
            except Exception:
                x = torch.sigmoid(x)

            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception2(self):
        def fn(x):
            x = torch.cos(x)
            try:
                x = torch.sin(x)
                raise NotImplementedError
            except (NotImplementedError, AttributeError):
                x = torch.sigmoid(x)

            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception3(self):
        def fn(x):
            x = torch.cos(x)
            try:
                x = torch.sin(x)
                raise NotImplementedError("Not implemented")
            except AssertionError:
                x = torch.sigmoid(x)
            except NotImplementedError:
                x = torch.cos(x)
            finally:
                x = torch.cos(x)

            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @unittest.skipIf(sys.version_info < (3, 12), "requires LOAD_FAST_CHECK")
    def test_exception_target_cleanup(self):
        def fn(x):
            try:
                raise ValueError
            except ValueError as exc:  # noqa: F841
                pass
            try:
                return exc  # noqa: F821
            except UnboundLocalError:
                return x + 1

        x = torch.ones(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_exception_target_cleanup_double_delete(self):
        def fn(x):
            try:
                raise ValueError
            except ValueError as exc:  # noqa: F841
                pass
            try:
                del exc  # noqa: F821
            except UnboundLocalError:
                return x + 1
            return x

        x = torch.ones(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    @unittest.skipIf(sys.version_info < (3, 12), "requires LOAD_FAST_CHECK")
    def test_exception_target_cleanup_graph_break(self):
        def fn(x):
            try:
                raise ValueError
            except ValueError as exc:  # noqa: F841
                pass
            x = x * 2
            torch._dynamo.graph_break()
            try:
                return exc  # noqa: F821
            except UnboundLocalError:
                return x + 1

        x = torch.ones(1)
        cnt = CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 2)

    def test_exception4(self):
        def fn(x):
            for i in range(10):
                if i == 5:
                    return x
                try:
                    x = torch.sin(x)
                    raise NotImplementedError
                except Exception:
                    x = torch.sigmoid(x)

            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_with_another_exception(self):
        def fn(x):
            x = torch.cos(x)
            try:
                x = torch.sin(x)
                raise NotImplementedError("Not implemented")
            except NotImplementedError:
                x = torch.sigmoid(x)
                try:
                    x = torch.cos(x)
                    raise AssertionError
                except AssertionError:
                    x = torch.cos(x)

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_with_vars(self):
        def fn(x):
            try:
                vars(42)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_vars_too_many_args_type_error(self):
        def fn(x):
            return x + 1, vars(1, 2)

        opt_fn = torch.compile(fn, backend="eager")
        with self.assertRaisesRegex(
            TypeError, "vars expected at most 1 argument, got 2"
        ):
            opt_fn(torch.ones(1))

    def test_vars_keyword_args_type_error(self):
        def fn(x):
            try:
                vars(obj=x)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_range_too_many_args_type_error(self):
        def fn(x):
            return x + 1, range(1, 2, 3, 4, 5, 6)

        opt_fn = torch.compile(fn, backend="eager")
        with self.assertRaisesRegex(
            TypeError, "range expected at most 3 arguments, got 6"
        ):
            opt_fn(torch.ones(1))

    def test_raise_non_exception_type_error(self):
        # PyExceptionClass_Check must reject non-exception builtins: they are
        # BuiltinVariables but not BaseException subclasses.
        def fn(x):
            try:
                raise int
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_raise_from_non_exception_type_error(self):
        def fn(x):
            try:
                raise ValueError("v") from dict
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_except_scalar_type_error(self):
        def fn(x):
            try:
                try:
                    raise ValueError("v")
                except 42:  # noqa: B030
                    pass
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    @parametrize("exc_type", [RuntimeError, ValueError])
    def test_except_tuple_with_bad_member_type_error(self, exc_type):
        # CPython validates every tuple member before matching, so the bad
        # member (42) raises TypeError even when ValueError matches first.
        def fn(x):
            try:
                try:
                    raise exc_type("v")
                except (ValueError, 42):  # noqa: B030
                    pass
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_except_instance_type_error(self):
        def fn(x):
            try:
                try:
                    raise ValueError("v")
                except object():
                    pass
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_except_exception_instance_type_error(self):
        def fn(x):
            try:
                try:
                    raise CustomException("v")
                except CustomException("target"):
                    pass
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_except_invalid_class_type_error(self):
        class MyFunction(torch.autograd.Function):
            pass

        def fn(x, target):
            try:
                try:
                    raise ValueError("v")
                except target:
                    pass
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        for target in (len, random.Random, (ValueError, MyFunction)):
            with self.subTest(target=target):
                self.assertEqual(fn(x, target), opt_fn(x, target))

    def test_except_allowed_in_graph(self):
        @torch._dynamo.allow_in_graph
        class AllowedError(Exception):
            pass

        class ChildError(AllowedError):
            pass

        def fn(x):
            try:
                raise ChildError
            except AllowedError:
                return x + 1

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_except_ignores_subclasscheck(self):
        class Meta(type):
            def __subclasscheck__(cls, subclass):
                return True

        class OtherError(Exception, metaclass=Meta):
            pass

        def fn(x):
            try:
                raise ValueError
            except OtherError:
                return x - 1
            except ValueError:
                return x + 1

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_except_string_type_error(self):
        def fn(x):
            try:
                try:
                    raise ValueError("v")
                except "string":  # noqa: B030
                    pass
            except TypeError as e:
                return x.sin(), str(e)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_skiptest_propagates_as_genuine_skip(self):
        # A unittest.SkipTest raised inside a fullgraph-compiled function and
        # left uncaught must propagate as a real SkipTest -- it is test-infra
        # control flow (e.g. @slowTest / skipIf bodies that CPythonTestCase
        # compiles), not an internal error to wrap as InternalTorchDynamoError.
        def fn(x):
            torch.sin(x)
            raise unittest.SkipTest("skip me")

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(unittest.SkipTest, "skip me"):
            opt_fn(torch.randn(4))

    def test_skiptest_subclass_propagates(self):
        class MySkip(unittest.SkipTest):
            pass

        def fn(x):
            torch.sin(x)
            raise MySkip("nope")

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaises(MySkip):
            opt_fn(torch.randn(4))

    def test_skiptest_default_mode_preserves_side_effects(self):
        # Under default torch.compile (fullgraph=False), a SkipTest must still
        # propagate, but via the normal graph-break -> eager-fallback path so
        # pre-raise side effects are preserved. The nopython re-raise must not
        # fire here (that would drop the side effect).
        log = []

        def fn(x):
            log.append(1)
            raise unittest.SkipTest("default mode")

        opt_fn = torch.compile(fn, backend="eager")
        with self.assertRaisesRegex(unittest.SkipTest, "default mode"):
            opt_fn(torch.randn(4))
        self.assertEqual(log, [1])

    def test_skiptest_caught_in_traced_frame(self):
        # A SkipTest caught by a handler inside the traced frame is handled by
        # the normal observed-exception path and must not escape.
        def fn(x):
            try:
                raise unittest.SkipTest("inner")
            except unittest.SkipTest:
                return torch.sin(x)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_builtin_arg_count_type_errors(self):
        def check(fn):
            x = torch.randn(4)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(fn(x), opt_fn(x))

        def len_no_args(x):
            try:
                len()
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def len_too_many_args(x):
            try:
                len(x, x)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def getitem_too_few_args(x):
            try:
                operator.getitem(x)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def getitem_no_args(x):
            try:
                operator.getitem()
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def getitem_too_many_args(x):
            try:
                operator.getitem(x, 0, 1)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def getitem_keyword_args(x):
            try:
                operator.getitem(a=x, b=0)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def next_no_args(x):
            try:
                next()
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def next_too_many_args(x):
            try:
                next(iter([x]), x, x)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def range_no_args(x):
            try:
                range()
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        def range_too_many_args(x):
            try:
                range(1, 2, 3, 4, 5, 6)
                raise RuntimeError("Should not be raised")
            except TypeError:
                return x.sin()

        check(len_no_args)
        check(len_too_many_args)
        check(getitem_no_args)
        check(getitem_too_few_args)
        check(getitem_too_many_args)
        check(getitem_keyword_args)
        check(next_no_args)
        check(next_too_many_args)
        check(range_no_args)
        check(range_too_many_args)

    def test_user_class_as_tensor_method_arg(self):
        class MyClass:
            pass

        def fn(x):
            try:
                y = x.new_full(MyClass, 3.14)
            except TypeError:
                y = x + 1.0
            return y

        x = torch.ones(4)
        ref = fn(x)
        res = torch.compile(fn, backend="eager")(x)
        self.assertEqual(ref, res)

    def test_autocast_with_exception(self):
        class Optimizer(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                raise NotImplementedError("Not implemented")

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out

        @torch.compile(backend="eager")
        def f(x: torch.Tensor):
            try:
                with torch.autocast(device_type="cpu", dtype=None):
                    Optimizer.apply(x)
            except NotImplementedError:
                return x + 1

        inp = torch.ones(3)
        out = f(inp)
        self.assertTrue(torch.equal(out, inp + 1))

    def test_observed_exception_with_non_string_args(self):
        class NonStringArgs:
            def __getitem__(self, key):
                raise KeyError(1)

        value = NonStringArgs()

        def fn(x):
            try:
                value[0]
            except KeyError:
                return x + 1
            return x

        common_constant_types.add(NonStringArgs)
        self.addCleanup(common_constant_types.discard, NonStringArgs)
        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    @make_dynamo_test
    def test_isinstance_CustomException(self):
        assert isinstance(CustomException, type)  # noqa: S101
        assert not isinstance(CustomException(), type)  # noqa: S101
        C = CustomExceptionWithInstanceCheck
        assert isinstance(C, C)  # noqa: S101
        assert isinstance(C(), C)  # noqa: S101

    @make_dynamo_test
    def test_propagate_exception_inside_ctx_manager(self):
        @contextlib.contextmanager
        def cm():
            try:
                yield
            except BaseException:
                raise ValueError  # noqa: B904

        @contextlib.contextmanager
        def nothing():
            try:
                yield
            finally:
                pass

        z = 0
        with nothing():
            try:
                with cm():
                    raise IndexError
            except ValueError:
                z = 1
            except IndexError:
                z = 2
            assert z == 1  # noqa: S101

    def test_exception_else(self):
        def gn(x):
            return torch.cos(x)

        def fn(x):
            x = torch.cos(x)
            try:
                x = torch.sin(x)
                x = gn(x)
            except Exception:
                x = torch.sigmoid(x)
            else:
                x = torch.cos(x)

            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @make_dynamo_test
    def test_raise_match(self):
        a = AttributeError
        b = BytesWarning
        c = ConnectionError
        d = DeprecationWarning
        e = Exception

        def fn(a, b):
            try:
                raise a
            finally:
                raise b

        def fix_exc_context(frame_exc, new_exc, old_exc):
            # slightly change from ExitStack.fix_exc_context function
            while 1:
                exc_context = new_exc.__context__
                if exc_context is None or exc_context is old_exc:
                    return
                if exc_context is frame_exc:
                    break
                new_exc = exc_context
            new_exc.__context__ = old_exc

        @contextlib.contextmanager
        def ctx():
            try:
                yield
            finally:
                frame_exc = prev_exc = sys.exc_info()
                args = [(d, c), (b, a)]
                for x, y in args:
                    try:
                        fn(x, y)
                    except BaseException:
                        new_exc = sys.exc_info()
                        fix_exc_context(frame_exc[1], new_exc[1], prev_exc[1])
                        prev_exc = new_exc

                try:
                    fixed_ctx = prev_exc[1].__context__
                    raise prev_exc[1]
                except BaseException:
                    prev_exc[1].__context__ = fixed_ctx
                    raise

        try:
            with ctx():
                raise e
        except Exception as exc:
            assert isinstance(exc, a)  # noqa: S101
            assert isinstance(exc.__context__, b)  # noqa: S101
            assert isinstance(exc.__context__.__context__, c)  # noqa: S101
            assert isinstance(exc.__context__.__context__.__context__, d)  # noqa: S101
            assert isinstance(exc.__context__.__context__.__context__.__context__, e)  # noqa: S101

    # TODO(anijain2305) - does not work with fullgraph=True
    def test_exception_with_another_exception2(self):
        def gn(x):
            try:
                x = torch.cos(x)
                raise NotImplementedError("Not implemented")
            except NotImplementedError:
                x = torch.sigmoid(x)
                raise

        def fn(x):
            try:
                x = torch.cos(x)
                gn(x)
            except Exception:
                pass
            return x

        x = torch.randn(4)
        fn(x)
        # Can't use fullgraph=True because RERAISE is not supported
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn(x)

    def test_exception_with_ctx_manager(self):
        def fn(x):
            x = torch.cos(x)
            try:
                with torch.no_grad():
                    x = torch.sin(x)
                    raise NotImplementedError("Not implemented")
            except NotImplementedError:
                x = torch.sigmoid(x)
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_raised_from_child(self):
        def gn():
            raise NotImplementedError("foo")

        def fn(x):
            x = torch.cos(x)
            try:
                x = torch.sin(x)
                gn()
                x = torch.sin(x)
            except Exception:
                x = torch.sigmoid(x)

            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_dynamo_undo_kw_names(self):
        def g(x, k=None):
            if k:
                raise TypeError("error")
            return x.sin()

        def fn(x):
            d = {"a": x}
            try:
                g(x, k=True)
            except Exception:
                y = 0
                for _, b in d.items():  # noqa: PERF102
                    y += b.sum()
            return y

        x = torch.randn(2, 3)
        expected = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        got = opt_fn(x)
        self.assertEqual(expected, got)

    def test_raise_custom_exception(self):
        class Exc(Exception):
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                raise Exc
            except Exc:
                return t.sin()
            except Exception:
                return t.cos()

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, t.sin())

    def test_raise_custom_exception_with_args(self):
        class Exc(Exception):
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                raise Exc(1, 2.0)
            except Exc as e:
                return t.sin() + e.args[0] + e.args[1]
            except Exception:
                return t.cos()

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, t.sin() + 1 + 2.0)

    @parametrize(
        "exc_args, expected",
        [((404,), "404"), (("code", 500), "('code', 500)")],
    )
    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_classdef_exception_nonstring_args(self, exc_args, expected):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:

                class A:
                    raise ValueError(*exc_args)
            except ValueError as e:
                return t.sin() + (1 if str(e) == expected else 0)
            return t.cos()

        t = torch.randn(2)
        self.assertEqual(fn(t), t.sin() + 1)

    def test_nn_module_getattr(self):
        class A:
            def __init__(self) -> None:
                self._b = 20

            def __getattr__(self, name):
                fixed_name = "_" + name
                if fixed_name in self.__dict__:
                    return self.__dict__[fixed_name]
                raise AttributeError(f"{name} absent")

        class B(A):
            def __init__(self) -> None:
                self.a = 10

            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return 30

        obj = B()

        def fn(x):
            return x * obj.a * obj.b * obj.c

        x = torch.ones(4)
        ref = fn(x)
        print(ref)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_custom_getattr_on_module_exception(self):
        class Foo(torch.nn.Module):
            def __init__(self, a=3):
                super().__init__()
                self.register_parameter("a", torch.nn.Parameter(torch.ones(4) * 2))

            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)  # defer to nn.Module's logic
                except AttributeError:
                    if name == "a_copy":
                        return self.a
                    raise

            def forward(self, x):
                return x * self.a * self.a_copy

        mod = Foo()
        opt_mod = torch.compile(mod, backend="eager", fullgraph=True)

        x = torch.ones(4)
        self.assertEqual(mod(x), opt_mod(x))

    def test_attribute_error_from_getattr(self):
        class Mock:
            def __init__(self):
                self.a = 5

            def __getattr__(self, name):
                if name != "a":
                    raise AttributeError("missing")
                return self.__dict__["a"]

        mock = Mock()

        def fn(x):
            if hasattr(mock, "b"):
                return torch.cos(x)
            return torch.sin(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_stop_iteration(self):
        def zip_longest(*iterables, fillvalue=None):
            # Get the iterators for each iterable
            iterators = [iter(it) for it in iterables]

            result = []
            while True:
                for it in iterators:
                    try:
                        value = next(it)
                    except StopIteration:
                        result.append(fillvalue)
                        return result
                    result.append(value)

        def fn(x, y):
            torch.cos(torch.randn(4))
            return tuple(zip_longest(x, y))

        x = [1, 2, 3, 4]
        y = [10, 11, 12]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(x, y)
        res = opt_fn(x, y)
        self.assertEqual(ref, res)

    def test_nn_reraise(self):
        class M(torch.nn.Module):
            def forward(self, x):
                raise ValueError("woof")
                return x + 2

        m = M()
        m.register_forward_pre_hook(lambda m, go: None)

        torch._dynamo.utils.clear_compilation_metrics()
        opt_call = torch.compile(lambda x: m(x), backend="eager")
        self.assertRaises(ValueError, lambda: opt_call(torch.randn(3)))
        metrics = torch._dynamo.utils.get_compilation_metrics()
        self.assertIn("Observed exception", metrics[0].fail_reason)

    def test_observed_exception_formats_fstring_message(self):
        from torch.utils._pytree import tree_map_with_path

        def check_tensor(path, x):
            if not isinstance(x, torch.Tensor):
                raise ValueError(f"Expected Tensor at {path=}")
            return x * 2

        def fn(tree):
            return tree_map_with_path(check_tensor, tree)

        tree = {"a": torch.randn(10), "b": 5}

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaises(Unsupported) as compiled_ctx:
            compiled_fn(tree)

        exc_str = str(compiled_ctx.exception)
        self.assertIn("Observed exception", exc_str)
        self.assertIn("Expected Tensor at path=(MappingKey(key='b'),)", exc_str)
        self.assertNotIn("Failed to trace builtin operator", exc_str)
        self.assertNotIn("StringFormatVariable", exc_str)
        self.assertNotIn("ConstantVariable(", exc_str)

    def test_key_error(self):
        def fn(x, d):
            try:
                a = d["b"]
            except KeyError:
                a = 2
            return x * a

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        d = {"a": 1}
        ref = fn(x, d)
        res = opt_fn(x, d)
        self.assertEqual(ref, res)

    def test_atrribute_error(self):
        class Mock:
            def __init__(self):
                self.a = 1

        mock = Mock()

        def fn(x):
            try:
                c = 2
                mock.b
            except AttributeError:
                c = 3
            return torch.sin(x) * c

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_tensor_attribute_error_in_try_except(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor([2.0]))

            def forward(self, x):
                try:
                    return x.this_attribute_does_not_exist
                except AttributeError:
                    return x * self.scale

        m = M()
        opt_m = torch.compile(m, backend="eager")
        x = torch.randn(4, 4)
        ref = m(x)
        res = opt_m(x)
        self.assertEqual(ref, res)

    def test_runtime_error_in_try_except(self):
        def fn(x):
            try:
                torch.linalg.inv(x)
            except RuntimeError:
                return x + 1
            return x

        opt_m = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(2, 3)
        ref = fn(x)
        res = opt_m(x)
        self.assertEqual(ref, res)

    def test_runtime_error_graph_break(self):
        cnt = CompileCounter()

        def fn(x):
            return torch.linalg.inv(x)

        opt_m = torch.compile(fn, backend=cnt)
        x = torch.randn(2, 3)
        with self.assertRaises(RuntimeError):
            opt_m(x)
        self.assertEqual(cnt.frame_count, 0)

    def test_raise_from_None(self):
        # Inspired from os.environ
        class MyMapping:
            def __init__(self, d):
                self._d = d

            def __getitem__(self, key):
                try:
                    value = self._d[key]
                except KeyError:
                    raise KeyError(key) from None
                return value

        d = MyMapping({"a": 10, "b": 20})

        def mapping_get(obj, key, value=None):
            try:
                return obj.__getitem__(key)
            except KeyError:
                return value

        def fn(x, d, key):
            x = torch.sin(x + 1)
            return x, mapping_get(d, key)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.rand(2, 3)
        ref = fn(x, d, "m")
        res = opt_fn(x, d, "m")
        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1], res[1])

    @make_dynamo_test
    def test_raise_from_None_2(self):
        def fn():
            try:
                raise ValueError
            except Exception:
                raise TypeError from None

        try:
            fn()
        except TypeError as e:
            assert e.__cause__ is None  # noqa: S101
            assert e.__suppress_context__ is True  # noqa: S101

    @make_dynamo_test
    def test_raise_from_other(self):
        def fn():
            try:
                raise ValueError
            except Exception as e:
                raise TypeError from e

        try:
            fn()
        except TypeError as e:
            assert isinstance(e.__cause__, ValueError)  # noqa: S101
            assert e.__suppress_context__ is True  # noqa: S101

    @make_dynamo_test
    def test_reraise_first_exc(self):
        def fn():
            try:
                raise ZeroDivisionError
            except ZeroDivisionError:
                try:
                    raise ValueError
                except ValueError:
                    pass
                raise

        try:
            fn()
        except ZeroDivisionError:
            pass
        assert sys.exc_info()[0] is None  # noqa: S101

    @make_dynamo_test
    def test_ensure_exception_is_active_after_try_except_block(self):
        try:
            try:
                raise ZeroDivisionError
            except ZeroDivisionError:
                for exc in (KeyError, IndexError):
                    try:
                        raise exc
                    except exc:
                        pass
                raise
        except ZeroDivisionError:
            pass
        assert sys.exc_info()[0] is None  # noqa: S101

    @make_dynamo_test
    def test_ensure_exception_is_active_inside_try_except_block(self):
        try:
            try:
                raise ZeroDivisionError
            except ZeroDivisionError:
                for exc in (KeyError, IndexError):
                    try:
                        raise exc
                    except exc as e:
                        assert isinstance(e.__context__, ZeroDivisionError)  # noqa: S101
                raise
        except ZeroDivisionError:
            pass
        assert sys.exc_info()[0] is None  # noqa: S101

    @make_dynamo_test
    def test_handle_all_exceptions(self):
        def cm():
            try:
                yield 1
            except ValueError:
                try:
                    raise TypeError
                finally:
                    pass

        try:
            gen = cm()
            next(gen)
            gen.throw(ValueError)
        except TypeError:
            pass
        assert sys.exc_info()[0] is None  # noqa: S101

    @make_dynamo_test
    def test_reraise(self):
        try:
            try:
                raise ValueError
            except ValueError:  # noqa: TRY203
                raise
        except ValueError:
            pass
        assert sys.exc_info()[0] is None  # noqa: S101

    @make_dynamo_test
    def test_raise_finally_simple(self):
        def fn():
            try:
                raise ValueError
            except ValueError:
                try:
                    raise TypeError
                finally:
                    pass

        try:
            fn()
        except TypeError:
            pass
        assert sys.exc_info()[0] is None  # noqa: S101

    def test_reconstruct___context__(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            v = ValueError(1, 2, 3)
            v.__context__ = TypeError()
            v.__cause__ = RuntimeError()
            return t.sin(), v

        t = torch.randn(2)
        y, v = fn(t)
        self.assertEqual(y, t.sin())
        self.assertIsInstance(v, ValueError)
        self.assertIsInstance(v.__context__, TypeError)
        self.assertIsInstance(v.__cause__, RuntimeError)
        self.assertTrue(v.__suppress_context__)

    def test_reconstruct_exception_2(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                raise ValueError(1, 2, 3)
            except Exception:
                try:
                    raise TypeError(4, 5) from None
                except Exception as e:
                    e.__cause__ = RuntimeError(6, 7)
                    return t.sin(), e

        t = torch.randn(2)
        y, v = fn(t)
        self.assertEqual(y, t.sin())
        self.assertIsInstance(v, TypeError)
        self.assertIsInstance(v.__context__, ValueError)
        self.assertIsInstance(v.__cause__, RuntimeError)

    def test_reconstruct_AttributeError(self):
        sentinel = object()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            return t.sin(), AttributeError("boom", name="myattr", obj=sentinel)

        t = torch.randn(2)
        y, v = fn(t)
        self.assertEqual(y, t.sin())
        self.assertIsInstance(v, AttributeError)
        self.assertEqual(v.args, ("boom",))
        self.assertEqual(v.name, "myattr")
        self.assertIs(v.obj, sentinel)

    def test_reconstruct_AttributeError_from_getattr(self):
        class Foo:
            bar = 1

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            obj = Foo()
            try:
                obj.missing
            except AttributeError as e:
                return t.sin(), e

        t = torch.randn(2)
        y, v = fn(t)
        self.assertEqual(y, t.sin())
        self.assertIsInstance(v, AttributeError)
        self.assertEqual(v.name, "missing")

    def test_reconstruct_NameError(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            return t.sin(), NameError("boom", name="myvar")

        t = torch.randn(2)
        y, v = fn(t)
        self.assertEqual(y, t.sin())
        self.assertIsInstance(v, NameError)
        self.assertEqual(v.args, ("boom",))
        self.assertEqual(v.name, "myvar")

    def test_reconstruct_NameError_from_undefined(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                undefined_name
            except NameError as e:
                return t.sin(), e

        t = torch.randn(2)
        y, v = fn(t)
        self.assertEqual(y, t.sin())
        self.assertIsInstance(v, NameError)
        self.assertEqual(v.name, "undefined_name")

    def test_reconstruct_StopIteration(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            return t.sin(), StopIteration(42)

        t = torch.randn(2)
        y, v = fn(t)
        self.assertEqual(y, t.sin())
        self.assertIsInstance(v, StopIteration)
        self.assertEqual(v.args, (42,))
        self.assertEqual(v.value, 42)

    def test_raise_GeneratorExit(self):
        # GeneratorExit does not inherit from Exception
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                raise GeneratorExit
            except Exception:
                return t.sin()
            except BaseException:
                return t.cos()

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, t.cos())

    def test_speculation_exception(self):
        log = SpeculationLog()
        log.next("fake", 555, "fake", Instruction(1, "fake", 1, 1))
        log.restart()
        with self.assertRaises(SpeculationLogDivergence):
            log.next("bad", 58, "bad", Instruction(2, "different", 2, 2))

    def test_dict_pop(self):
        # Pattern from inspect.bind
        def fn(dt, x):
            try:
                dt.pop("b")
            except KeyError:
                return torch.sin(x)
            else:
                return torch.cos(x)

        d = {"a": 1}
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.randn(4)
        self.assertEqual(fn(d, x), opt_fn(d, x))
        self.assertEqual(fn({"a": 1, "b": 2}, x), opt_fn({"a": 1, "b": 2}, x))

    def test_block_stack_cleanup(self):
        params = {
            "a": 3,
            "b": 4,
            "c": 5,
        }

        dt = {
            "c": 5,
        }

        def fn(x):
            for name in params:
                try:
                    x = x * dt[name]
                except KeyError:
                    x = x * torch.sin(x)
            return x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_set_cause_with_arg(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            err = TypeError("abcd")
            err.__cause__ = ValueError()
            return t.sin(), err

        t = torch.randn(2)
        _, e = fn(t)
        self.assertIsInstance(e.__cause__, ValueError)

    def test_set_cause_with_arg_error(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            err = TypeError("abcd")
            err.__cause__ = 2
            return t.sin(), err

        t = torch.randn(2)
        with self.assertRaisesRegex(Unsupported, "exception cause must be"):
            fn(t)

    @parametrize(
        "ex",
        [TypeError, CustomException],
        name_fn=lambda x: x.__name__,
    )
    @make_dynamo_test
    def test_set___cause__(self, ex):
        def fn():
            try:
                raise ex
            except ex:
                raise TypeError from None

        try:
            fn()
        except TypeError as e:
            assert isinstance(e.__context__, ex)  # noqa: S101
            assert e.__cause__ is None  # noqa: S101
            assert e.__suppress_context__ is True  # noqa: S101

    @parametrize(
        "ex",
        [RuntimeError, CustomException],
        name_fn=lambda x: x.__name__,
    )
    @make_dynamo_test
    def test_set___cause___error(self, ex):
        def fn():
            try:
                raise ex
            except Exception as e:
                e.__cause__ = 2
                raise

        z = 0

        try:
            fn()
        except TypeError as e:
            z = 1
            assert e.args == (  # noqa: S101
                "exception cause must be None or derive from BaseException",
            )
        except Exception:
            raise AssertionError from None

        assert z == 1  # noqa: S101

    def test_user_defined_exception_variable(self):
        def fn(t):
            z = 0
            try:
                raise CustomException
            except ValueError:
                z = 1
            except CustomException as e:
                # trying to call python_type on the
                # UserDefinedExceptionClassVariable
                cls = type(e)
                if type(cls) is type:
                    t = t + 1
                z = 2
            assert z == 2  # noqa: S101
            return t.sin()

        t = torch.randn(2)
        fn(t)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(t), opt_fn(t))

    def test_user_defined_exception_with_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            z = 0
            try:
                raise CustomExceptionWithArgs(2, b=3)
            except ValueError:
                z = 1
            except CustomExceptionWithArgs:
                z = 2
            assert z == 2  # noqa: S101

        t = torch.randn(2)
        fn(t)

    @make_dynamo_test
    def test_raise_set___context__(self):
        try:
            raise TypeError
        except TypeError as e:
            exc = e

        assert exc.__context__ is None  # noqa: S101

        try:
            raise ValueError
        except ValueError as e:
            exc2 = e

        assert exc2.__context__ is None  # noqa: S101

    @make_dynamo_test
    def test_exception_identity_compare(self):
        exc1 = Exception(1)
        exc2 = Exception(2)
        # Same object: `is` is True. Distinct objects of the same type: False.
        same_self = exc1 is exc1
        same_other = exc1 is exc2
        assert same_self  # noqa: S101
        assert not same_other  # noqa: S101
        assert exc1 is not exc2  # noqa: S101

        # Distinct exception types are never identical either.
        val = ValueError(1)
        assert exc1 is not val  # noqa: S101
        assert not (ValueError(1) is TypeError(1))  # noqa: S101, E714

        # Subclass VTs (StopIteration) follow the same rule.
        stop1 = StopIteration()
        stop2 = StopIteration()
        assert stop1 is not stop2  # noqa: S101
        assert not (stop1 is stop2)  # noqa: S101, E714

        # Distinct same-type exceptions read back out of a container.
        exc_list = [Exception(1), Exception(2)]
        a, b = exc_list[0], exc_list[1]
        assert not (a is b)  # noqa: S101, E714
        assert a is a  # noqa: S101

    def test_exception_kwargs(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            raise AttributeError(name="a")

        self.assertRaises(Unsupported, fn)

    def test_stack_trace_from_observed_exception(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(16, 16)

            def forward(self, x):
                # no attribute w on self.linear
                weight = self.linear.w
                return torch.nn.functional.linear(x, weight)

        x = (torch.randn(4, 16, requires_grad=True),)

        with self.assertRaisesRegex(Exception, "weight = self.linear.w"):
            torch._dynamo.functional_export.dynamo_graph_capture_for_export(Model())(x)

    def test_context_manager_preserves_exception_stack(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/167900
        # When an exception is raised inside a context manager and the context manager
        # doesn't suppress it, the error message should point to the original raise
        # location, not the context manager cleanup code.
        def g():
            assert False  # noqa: B011, S101

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            with torch.no_grad():
                g()
            return x

        with self.assertRaises(Unsupported) as ctx:
            f(torch.randn(1))

        # The error should point to "assert False" in g(), not "return x"
        self.assertIn("in g", str(ctx.exception))
        self.assertIn("assert False", str(ctx.exception))
        self.assertNotIn("return x", str(ctx.exception))

    def test_reraise_preserves_exception_stack(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/167900
        # When an exception is caught and re-raised, the error message should
        # point to the original raise location, not the reraise location.
        def g():
            raise Exception("Invalid")  # noqa: TRY002

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            try:
                g()
            except Exception:  # noqa: TRY203
                raise
            return x

        with self.assertRaises(Unsupported) as ctx:
            f(torch.randn(1))

        # The error should point to 'raise Exception("Invalid")' in g()
        self.assertIn("in g", str(ctx.exception))
        self.assertIn('raise Exception("Invalid")', str(ctx.exception))

    def test_str_repr_exception_no_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                raise ValueError
            except ValueError as e:
                return t.sin(), str(e), repr(e)

        t = torch.randn(2)
        y, s, r = fn(t)
        self.assertEqual(y, t.sin())
        self.assertEqual(s, "")
        self.assertEqual(r, "ValueError()")

    def test_str_repr_exception_single_arg(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                raise ValueError("test error")
            except ValueError as e:
                return t.sin(), str(e), repr(e)

        t = torch.randn(2)
        y, s, r = fn(t)
        self.assertEqual(y, t.sin())
        self.assertEqual(s, "test error")
        self.assertEqual(r, "ValueError('test error')")

    def test_str_repr_exception_multi_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                raise ValueError("hello", 42)
            except ValueError as e:
                return t.sin(), str(e), repr(e)

        t = torch.randn(2)
        y, s, r = fn(t)
        self.assertEqual(y, t.sin())
        self.assertEqual(s, str(("hello", 42)))
        self.assertEqual(r, "ValueError('hello', 42)")

    @parametrize(
        "args", [(), ("k",), ("",), ("it's a key",), (42,), (("k", 1),), ("k", 1)]
    )
    def test_str_keyerror(self, args):
        def fn(t):
            try:
                raise KeyError(*args)
            except KeyError as e:
                return t.sin(), str(e), f"key error: {e}", repr(e), e.args

        t = torch.randn(2)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(t), fn(t))

    @parametrize("key", ["missing", "", "it's a key", 42, ("k", 1)])
    def test_str_keyerror_dict_lookup(self, key):
        def fn(t):
            try:
                {}[key]
            except KeyError as e:
                return t.sin(), str(e), f"key error: {e}", repr(e), e.args

        t = torch.randn(2)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(t), fn(t))

    def test_str_keyerror_custom_key(self):
        class Key:
            def __str__(self):
                return "key str"

            def __repr__(self):
                return "key repr"

        def fn(t):
            try:
                raise KeyError(Key())
            except KeyError as e:
                return t.sin(), str(e), f"key error: {e}"

        t = torch.randn(2)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(t), fn(t))

    def test_str_repr_key_error(self):
        class Arg:
            def __repr__(self):
                return "Arg()"

        def fn(t, d):
            try:
                d["missing"]
            except KeyError as e:
                missing = e
            multi = KeyError("a", 1)
            mutated = KeyError("a")
            mutated.args = ("b",)
            excs = (missing, KeyError(), KeyError(1), multi, mutated)
            return t.sin(), [(str(e), repr(e)) for e in excs], repr(ValueError(Arg()))

        t = torch.randn(2)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(t, {}), fn(t, {})
        )

    def test_str_unbound_local_error(self):
        def fn(t):
            return t.sin(), str(UnboundLocalError("x"))

        t = torch.randn(2)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(t), fn(t))

    @unittest.skipIf(sys.version_info < (3, 12), "requires LOAD_FAST_CHECK")
    def test_str_unbound_local_error_from_deleted_local(self):
        def fn(t):
            value = 1
            del value
            try:
                _ = value  # noqa: F821
            except UnboundLocalError as e:
                return t.sin(), str(e)

        t = torch.randn(2)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(t), fn(t))

    def test_str_exception_subclass(self):
        class MyError(ValueError):
            def __str__(self):
                return "MyError: " + super().__str__()

        class MyKeyError(KeyError):
            def __str__(self):
                return "MyKeyError: " + super(KeyError, self).__str__()

        def fn(t):
            excs = (MyError("a"), MyKeyError("a"))
            return t.sin(), [(str(e), repr(e)) for e in excs]

        t = torch.randn(2)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(t), fn(t))

    def test_str_super_skips_builtin_exception_str(self):
        class PlainKeyError(KeyError):
            def base_str(self):
                return super(KeyError, self).__str__()

        class PlainSyntaxError(SyntaxError):
            def base_str(self):
                return super(SyntaxError, self).__str__()

        class PlainOSError(OSError):
            def base_str(self):
                return super(OSError, self).__str__()

        def fn(t):
            excs = (
                PlainKeyError("a"),
                PlainSyntaxError("m", ("f.py", 1, 1, "x")),
                PlainOSError(2, "nf"),
            )
            return t.sin(), [e.base_str() for e in excs]

        t = torch.randn(2)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(t), fn(t))

    def test_str_exception_unmodeled_graph_breaks(self):
        makers = [
            lambda: OSError("x"),
            lambda: OSError(2, "nf", "p"),
            lambda: FileNotFoundError("x"),
            lambda: ImportError("a"),
            lambda: SyntaxError(),
            lambda: SyntaxError("m", ("f.py", 3, 1, "x", 3, 2)),
            lambda: UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
            lambda: ExceptionGroup("eg", [ValueError(1)]),  # noqa: F821
        ]
        t = torch.randn(2)
        for make_exc in makers:

            def fn(t):
                return t.sin(), str(make_exc())

            torch._dynamo.reset()
            with self.assertRaisesRegex(Unsupported, "Unsupported exception __str__"):
                torch.compile(fn, backend="eager", fullgraph=True)(t)
            self.assertEqual(torch.compile(fn, backend="eager")(t), fn(t))

    def test_frozen_dataclass_setattr_raises(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: int

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            dc = TestDataClass(1)
            try:
                dc.x = 2
            except dataclasses.FrozenInstanceError:
                return t + 1
            except Exception:
                return t + 2
            return t + dc.x

        self.assertEqual(fn(torch.zeros(1)), 1)

    def test_exception_traceback_access(self):
        # Test that __traceback__ is accessible after raising/catching an exception
        def fn(x):
            try:
                raise ValueError("oops")
            except ValueError as e:
                tb = e.__traceback__
                if tb is not None:
                    x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_traceback_tb_next(self):
        # Test that tb_next can be accessed on a traceback
        def fn(x):
            try:
                raise ValueError("oops")
            except ValueError as e:
                tb = e.__traceback__
                if tb is not None:
                    # tb_next is None for a single-frame traceback
                    if tb.tb_next is None:
                        x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_traceback_tb_lineno(self):
        # Test that tb_lineno is accessible on a traceback
        def fn(x):
            try:
                raise ValueError("oops")
            except ValueError as e:
                tb = e.__traceback__
                if tb is not None and tb.tb_lineno > 0:
                    x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_with_traceback_method(self):
        # Test the with_traceback() method
        def fn(x):
            try:
                raise ValueError("first")
            except ValueError as e:
                tb = e.__traceback__
                try:
                    raise RuntimeError("second").with_traceback(tb) from None
                except RuntimeError as e2:
                    if e2.__traceback__ is not None:
                        x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_set_traceback(self):
        # Test assigning __traceback__ on an exception
        def fn(x):
            try:
                raise ValueError("first")
            except ValueError as e:
                tb = e.__traceback__
                try:
                    raise RuntimeError("second") from None
                except RuntimeError as e2:
                    e2.__traceback__ = tb
                    if e2.__traceback__ is not None:
                        x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_set_traceback_none(self):
        # Test assigning None to __traceback__
        def fn(x):
            try:
                raise ValueError("oops")
            except ValueError as e:
                e.__traceback__ = None
                if e.__traceback__ is None:
                    x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_traceback_tb_lasti_graph_break(self):
        # Accessing tb_lasti should cause a graph break
        def fn(x):
            try:
                raise ValueError("oops")
            except ValueError as e:
                tb = e.__traceback__
                if tb is not None:
                    _ = tb.tb_lasti
                    x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        # Should graph break but still produce correct results
        opt_fn = torch.compile(fn, backend="eager")
        res = opt_fn(x)
        self.assertEqual(ref, res)

        torch._dynamo.reset()
        with self.assertRaises(Unsupported) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        msg = str(cm.exception)
        self.assertIn("traceback.tb_lasti not supported", msg)
        # tb_lasti is a known-unsupportable attribute, not a Dynamo bug
        self.assertNotIn("Dynamo bug", msg)

    def test_exception_set_tb_next(self):
        # Test setting tb_next on a traceback
        def fn(x):
            try:
                raise ValueError("first")
            except ValueError as e:
                tb1 = e.__traceback__
                try:
                    raise RuntimeError("second") from None
                except RuntimeError as e2:
                    tb2 = e2.__traceback__
                    if tb2 is not None and tb1 is not None:
                        tb2.tb_next = None
                        x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_exception_traceback_chained(self):
        # Test traceback chaining through multiple frames
        def inner():
            raise ValueError("inner")

        def fn(x):
            try:
                inner()
            except ValueError as e:
                tb = e.__traceback__
                if tb is not None:
                    x = x + 1
                    # Walk the traceback chain
                    depth = 0
                    curr = tb
                    while curr is not None:
                        depth += 1
                        curr = curr.tb_next
                    if depth > 0:
                        x = x + 1
            return x

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @parametrize(
        "exc_type_1,exc_type_2",
        [
            (ValueError, TypeError),
            (CustomException, ValueError),
        ],
        name_fn=lambda exc1, exc2: f"{exc1.__name__}_to_{exc2.__name__}",
    )
    def test_exception_set_context(self, exc_type_1, exc_type_2):
        # Test explicitly assigning to __context__ attribute (reaches ExceptionVariable.__context__ assignment)
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            exc1 = exc_type_1("first")
            exc2 = exc_type_2("second")

            # This explicitly sets __context__ via call_setattr
            exc2.__context__ = exc1

            # Verify it was set correctly
            if exc2.__context__ is exc1:
                return t.sin()
            else:
                return t.cos()

        t = torch.randn(2)
        ref_result = t.sin()
        result = fn(t)
        self.assertEqual(result, ref_result)

    @parametrize(
        "exc_type_1,exc_type_2,exc_type_3",
        [
            (ValueError, TypeError, RuntimeError),
            (CustomException, ValueError, TypeError),
        ],
        name_fn=lambda exc1, exc2, exc3: (
            f"{exc1.__name__}_chain_{exc2.__name__}_{exc3.__name__}"
        ),
    )
    def test_exception_context_chain(self, exc_type_1, exc_type_2, exc_type_3):
        # Test chaining contexts through multiple exceptions
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            exc1 = exc_type_1("first")
            exc2 = exc_type_2("second")
            exc3 = exc_type_3("third")

            exc2.__context__ = exc1
            exc3.__context__ = exc2

            # Verify the chain
            if isinstance(exc3.__context__, exc_type_2) and isinstance(
                exc3.__context__.__context__, exc_type_1
            ):
                return t.sin()
            else:
                return t.cos()

        t = torch.randn(2)
        ref_result = t.sin()
        result = fn(t)
        self.assertEqual(result, ref_result)

    @make_dynamo_test
    def test_exception_custom_attribute(self):
        e = RuntimeError("boom")
        e.foo = 42
        assert e.foo == 42  # noqa: S101

    @make_dynamo_test
    def test_exception_set_args_from_iterable(self):
        e = RuntimeError("boom")
        e.args = [1, 2, 3]
        assert e.args == (1, 2, 3)  # noqa: S101

    @make_dynamo_test
    def test_exception_set_args_not_iterable(self):
        e = RuntimeError("boom")
        try:
            e.args = 2
        except TypeError as exc:
            assert "object is not iterable" in str(exc)  # noqa: S101
        else:
            raise AssertionError

    @make_dynamo_test
    def test_exception_setstate_dict(self):
        e = RuntimeError("boom")
        e.__setstate__({"foo": 7})
        assert e.foo == 7  # noqa: S101

    @make_dynamo_test
    def test_exception_setstate_none_noop(self):
        e = RuntimeError("boom")
        assert e.__setstate__(None) is None  # noqa: S101

    @make_dynamo_test
    def test_exception_setstate_not_dict(self):
        e = RuntimeError("boom")
        try:
            e.__setstate__(2)
        except TypeError as exc:
            assert "state is not a dictionary" in str(exc)  # noqa: S101
        else:
            raise AssertionError

    def test_exception_custom_attribute_side_effect_replayed(self):
        # The exception escapes the compiled region, so the custom attributes
        # set during tracing must be replayed onto the real object handed back
        # to eager (exercises the side-effects codegen, not just tracing).
        def fn(x):
            e = RuntimeError("boom")
            e.foo = 42
            e.__setstate__({"bar": 7})
            return e, x + 1

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        e, y = opt_fn(x)
        self.assertIsInstance(e, RuntimeError)
        self.assertEqual(e.foo, 42)
        self.assertEqual(e.bar, 7)
        self.assertEqual(y, x + 1)

    def test_exception_setstate_non_string_key(self):
        # BaseException.__setattr__ requires string names, so __setstate__
        # with a non-string key raises TypeError.
        def fn(x):
            e = RuntimeError("boom")
            try:
                e.__setstate__({1: 2})
            except TypeError as err:
                return x + 1, str(err)
            return x, ""

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    @parametrize("attr", WRITABLE_BASE_EXCEPTION_ATTRS)
    def test_exception_attr_read_after_write(self, attr):
        def fn(x):
            e = CustomException("x")
            setattr(e, attr, exception_attr_value(attr))
            return getattr(e, attr), x + 1

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(comparable(opt_fn(x)[0]), comparable(fn(x)[0]))

    @parametrize(
        "attr",
        [a for a in WRITABLE_BASE_EXCEPTION_ATTRS if a != "__suppress_context__"],
    )
    def test_exception_attr_write_survives_escape(self, attr):
        def fn(x):
            e = CustomException("x")
            setattr(e, attr, exception_attr_value(attr))
            return e

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        got, expected = getattr(opt_fn(x), attr), getattr(fn(x), attr)
        self.assertEqual(comparable(got), comparable(expected))

    @unittest.expectedFailure
    def test_exception_store_attr_survives_escape(self):
        # STORE_ATTR rather than the setattr builtin, and several writes at once.
        def fn(x):
            e = CustomException("x")
            e.args = ("y",)
            e.__suppress_context__ = True
            return e

        x = torch.randn(4)
        got = torch.compile(fn, backend="eager", fullgraph=True)(x)
        expected = fn(x)
        self.assertEqual(got.args, expected.args)
        self.assertEqual(got.__suppress_context__, expected.__suppress_context__)

    # ExceptionVariable.reconstruct skips any ConstantVariable-valued attribute,
    # so a deliberate write is indistinguishable from the untouched default.
    @unittest.expectedFailure
    def test_builtin_exception_constant_attr_survives_escape(self):
        def fn(x):
            e = ValueError("x")
            e.__suppress_context__ = True
            return e

        x = torch.randn(4)
        got = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(got.__suppress_context__, fn(x).__suppress_context__)

    def test_escaping_exception_defaults_unchanged(self):
        def fn(x):
            return CustomException("x")

        x = torch.randn(4)
        got = torch.compile(fn, backend="eager", fullgraph=True)(x)
        expected = fn(x)
        self.assertEqual(got.args, expected.args)
        self.assertEqual(got.__suppress_context__, expected.__suppress_context__)
        self.assertIsNone(got.__cause__)
        self.assertIsNone(got.__context__)

    def test_observed_exception_no_reference_cycle(self):
        # An ObservedException unwinding out of an inlined frame owns a
        # traceback spanning the whole Python stack, so a cycle through it pins
        # arbitrary user frames (and everything they reference) until the next
        # gc pass. Refcounting alone must be enough to reclaim it.
        class Boom(Exception):
            pass

        def inner():
            raise Boom

        def fn(x):
            inner()
            return x + 1

        observed_cls = get_dynamo_observed_exception(Boom)
        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(4)

        torch._dynamo.reset()
        gc.collect()
        with disable_gc():
            with self.assertRaises(Boom):
                opt_fn(x)
            alive = sum(type(o) is observed_cls for o in gc.get_objects())
        self.assertEqual(alive, 0)

    def test_exception_subclass_super_init_with_kwargs(self):
        class MyError(RuntimeError):
            def __init__(self, msg, *, context=None):
                super().__init__(msg)
                self.context = context

        def fn(x):
            try:
                raise MyError("bad", context="ctx")
            except MyError as e:
                return x + 1, e.args, e.context, str(e)

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_exception_subclass_specialized_super_init_unsupported(self):
        class MyError(OSError):
            def __init__(self, *args):
                super().__init__(*args)

        def fn(x):
            try:
                raise MyError(2, "nope", "/tmp/x")
            except MyError as e:
                return x + 1, e.args, e.errno, e.filename

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            Unsupported,
            "Attempted to call a super\\(\\) attribute that is not a function or method",
        ):
            opt_fn(torch.ones(2))


instantiate_parametrized_tests(ExceptionTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
