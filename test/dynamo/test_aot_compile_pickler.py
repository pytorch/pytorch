# Owner(s): ["module: dynamo"]

import io
import pickle
import sys
import threading
import typing
import unittest
from unittest.mock import patch

import torch
import torch._inductor.test_case
from torch.testing._internal.common_utils import HardwareClassification


try:
    from .utils import BottomlessReduce, skipIfCPicklerOverflowCrashes
except ImportError:
    from utils import BottomlessReduce, skipIfCPicklerOverflowCrashes


AOT_TEST_TYPEVAR = typing.TypeVar("AOT_TEST_TYPEVAR")


def _aot_pep695_generic(body="return x"):
    # `def inner[T](x: T) -> T`, built via exec so this file parses below 3.12.
    ns = {"__name__": __name__}
    exec(
        "def outer():\n"
        "    def inner[T](x: T) -> T:\n"
        f"        {body}\n"
        "    return inner\n",
        ns,
    )
    return ns["outer"]()


class WritesBackOnReduce:
    # Reducing it writes onto the function it is stashed on, while that
    # function's __dict__ is being walked.
    def __init__(self, fn):
        self.fn = fn

    def __reduce__(self):
        self.fn.added = 1
        raise TypeError("cannot pickle WritesBackOnReduce")


class TestAOTCompilePickler(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_pickler_carries_a_docstring(self):
        # A native docstring lives in the code object, one assigned after
        # definition does not; both travel in the pickle state. The old rebuild
        # (types.FunctionType over the code object) kept the native one and
        # dropped an assigned one; on this base a doc=None would drop both,
        # since _apply_function_state assigns __doc__ unconditionally.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x):
                """native"""
                return x

            def assigned(x):
                return x

            assigned.__doc__ = "assigned by a decorator"
            return inner, assigned

        fns = outer()
        buf = io.BytesIO()
        AOTCompilePickler({}, buf).dump(fns)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(
            [f.__doc__ for f in out], ["native", "assigned by a decorator"]
        )

    def test_pickler_prunes_an_unpicklable_docstring(self):
        # Nothing on the load path forces __doc__, so an unpicklable one is
        # dropped to None with a warning rather than failing the dump; carried
        # verbatim the dump fails on the lock.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x):
                """native docstring, so the pruned None has to override it"""
                return inner if x is None else x  # closes over itself: reduced twice

            inner.__doc__ = threading.Lock()
            return inner

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        (line,) = [l for l in logs.output if "dropping" in l]
        self.assertIn("inner.__doc__ (lock) from the artifact", line)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertIsNone(out.__doc__)
        self.assertEqual(out(5), 5)

    def test_pickler_keeps_an_external_modules_method_by_reference(self):
        # The receiver is external data, so it is the live object at load and
        # pickle's default getattr(receiver, name) resolves the method on it.
        # The shared bound-method reducer would instead carry __func__ (an
        # nn.Module defines __getattr__) and rebuild it by value, which for a
        # local subclass fails on the __class__ cell of its super() call.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def make():
            class LocalMod(torch.nn.Linear):
                def forward(self, x):
                    return super().forward(x) + 1

            return LocalMod(2, 2)

        mod = make()
        buf = io.BytesIO()
        AOTCompilePickler({"mod": mod}, buf).dump(mod.forward)
        out = AOTCompileUnpickler({"mod": mod}, io.BytesIO(buf.getvalue())).load()
        self.assertIs(out.__func__, type(mod).forward)
        self.assertIs(out.__self__, mod)

    def test_pickler_does_not_prune_an_unpicklable_kwdefault(self):
        # Unlike __doc__/annotations, __kwdefaults__ is never pruned: a function
        # cannot be called without it, so an unpicklable kwdefault fails loudly.
        from torch._dynamo.aot_compile import AOTCompilePickler

        def outer():
            def inner(*, k=threading.Lock()):
                return k

            return inner

        fn = outer()
        buf = io.BytesIO()
        with self.assertRaisesRegex((TypeError, pickle.PicklingError), "cannot pickle"):
            AOTCompilePickler({}, buf).dump(fn)

    def test_pickler_breaks_a_dict_cycle_between_nested_functions(self):
        # Nested functions whose __dict__ entries point at themselves and each
        # other re-enter _dumps_cleanly mid-probe. Without the in-flight
        # short-circuit the probe recurses until RecursionError, which it reads
        # as "unpicklable", and the pair loses picklable entries (here `g` and
        # `f.g` vanish); with it the cycle terminates, only the lock is pruned,
        # and the rebuilt pair still refers to itself.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def f(x):
                return x + 1

            def g(x):
                return x + 2

            def top(x):
                return x

            f.f, f.g, g.g, g.f, g.lock = f, g, g, f, threading.Lock()
            top.f, top.g = f, g
            return top

        top = outer()
        buf = io.BytesIO()
        AOTCompilePickler({}, buf).dump(top)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertIs(out.g.f, out.f)
        self.assertIs(out.f.g, out.g)
        self.assertIs(out.f.f, out.f)
        self.assertFalse(hasattr(out.g, "lock"))
        self.assertEqual((out.f(1), out.g(1)), (2, 3))

    def test_pickler_prunes_an_unmarked_module_from_a_nested_functions_dict(self):
        # persistent_id records an nn.Module rather than raising, so a Module
        # reached through a nested function's __dict__ would dump here and then
        # poison serialize(); _dumps_cleanly prunes it instead -- unless the user
        # marked it as external data, in which case it is kept by reference.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        mod = torch.nn.Linear(1, 1)

        def outer():
            def helper(x):
                return x

            helper.mod = mod
            return helper

        fn = outer()
        buf = io.BytesIO()
        pickler = AOTCompilePickler({}, buf)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            pickler.dump(fn)
        self.assertEqual(pickler.errors, {})
        (line,) = [l for l in logs.output if "dropping" in l]
        self.assertIn("not marked as external data (Linear)", line)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertFalse(hasattr(out, "mod"))
        buf = io.BytesIO()
        AOTCompilePickler({"mod": mod}, buf).dump(fn)
        out = AOTCompileUnpickler({"mod": mod}, io.BytesIO(buf.getvalue())).load()
        self.assertIs(out.mod, mod)

    def test_pickler_rebuilds_a_nested_function_faithfully(self):
        # The old rebuild passed __qualname__ where FunctionType wants __name__,
        # raised on an EMPTY cell, and dropped __kwdefaults__ (a reloaded
        # `def f(x, *, k=2)` failed with TypeError when called without k).
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            scale = None

            def inner(*, k=1):
                return unset, scale

            def scaled(x, *, k=2):
                return x * k

            inner.__name__ = "renamed"
            inner.__qualname__ = "reassigned.qualname"  # differs from co_qualname
            if inner is None:
                unset = 1  # never runs, so the cell inner closes over stays empty
            return inner, scaled

        fn, scaled = outer()
        cells = dict(zip(fn.__code__.co_freevars, fn.__closure__))
        with self.assertRaisesRegex(ValueError, "empty"):
            cells["unset"].cell_contents
        buf = io.BytesIO()
        AOTCompilePickler({}, buf).dump((fn, scaled))
        out, out_scaled = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__name__, "renamed")
        self.assertEqual(out.__qualname__, "reassigned.qualname")
        self.assertEqual(out.__kwdefaults__, {"k": 1})
        self.assertEqual(out_scaled(3), 6)
        cells = dict(zip(out.__code__.co_freevars, out.__closure__))
        with self.assertRaisesRegex(ValueError, "empty"):
            cells["unset"].cell_contents
        self.assertIsNone(cells["scale"].cell_contents)

    def test_pickler_carries_a_dict_entry(self):
        # A helper's __dict__ travels with it; a rebuild from the code object
        # alone starts with an empty one.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x):
                return x

            inner.tag = 2.0
            return inner

        fn = outer()
        buf = io.BytesIO()
        dumps = [0]
        real_dump = AOTCompilePickler.dump

        def counting_dump(self, obj):
            dumps[0] += 1
            return real_dump(self, obj)

        with patch.object(AOTCompilePickler, "dump", counting_dump):
            AOTCompilePickler({}, buf).dump(fn)
        self.assertEqual(dumps[0], 1)  # a literal entry is not probed
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.tag, 2.0)

    def test_pickler_warns_once_for_a_function_reduced_twice(self):
        # A function that closes over itself is reduced twice (the closure is a
        # reduce ARGUMENT, so the second pass finds it not yet memoized); the
        # real dump's per-function memo keeps the drop to one probe and one
        # warning.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x):
                return inner if x is None else x

            inner.lock = threading.Lock()
            return inner

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        (line,) = [l for l in logs.output if "dropping" in l]
        self.assertIn(
            "inner.lock (lock) from the artifact: it does not pickle (TypeError); pass it in external_data to keep it (function defined at",
            line,
        )
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertFalse(hasattr(out, "lock"))
        self.assertEqual(out(5), 5)

    def test_pickler_survives_a_reduce_that_writes_back_an_attribute(self):
        # A probe runs user __reduce__ code; one that writes onto the function's
        # __dict__ while it is being walked must not raise "dictionary changed
        # size during iteration" out of the dump. The walk is over a snapshot,
        # so the written entry is not carried either.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x):
                return x

            inner.hostile = WritesBackOnReduce(inner)
            return inner

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING"):
            AOTCompilePickler({}, buf).dump(fn)
        self.assertEqual(fn.added, 1)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__dict__, {})
        self.assertEqual(out(5), 5)

    def test_pickler_never_reuses_a_probes_attribute_set(self):
        # An attribute set computed inside a probe may be over-pruned, so only
        # the real dump's sets are memoized. a is unpicklable through a
        # kwdefault; probing a walks b, whose probe of c fails because c reaches
        # the in-flight a, so b's PROBE set is empty. The real dump computes b's
        # set afresh, after a is final: c re-probes clean (it drops only a), so
        # b keeps c. Reusing the probe's set would lose b.c silently.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def a(*, k=threading.Lock()):
                return k

            def b():
                return "b!"

            def c():
                return "c!"

            a.b, b.c, c.a = b, c, a

            def top(x):
                return x

            top.a, top.b = a, b  # a first: its probe is what over-prunes b
            return top

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING"):
            AOTCompilePickler({}, buf).dump(fn)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertFalse(hasattr(out, "a"))
        self.assertEqual(out.b.c(), "c!")
        self.assertFalse(hasattr(out.b.c, "a"))

    @skipIfCPicklerOverflowCrashes
    def test_pickler_prunes_an_entry_that_overflows_the_probe(self):
        # A recursion overflow inside the probe counts as unpicklable: the entry
        # is dropped with a warning and the save succeeds. The guard pickler
        # turns the same condition into a PackageError, since it has a bypass to
        # fall back to; this pickler does not, so the divergence is deliberate.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def helper(x):
                return x

            helper.deep = BottomlessReduce()
            return helper

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        (line,) = [l for l in logs.output if "dropping" in l]
        self.assertIn("helper.deep (BottomlessReduce)", line)
        self.assertIn("it does not pickle (RecursionError)", line)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertFalse(hasattr(out, "deep"))
        self.assertEqual(out(5), 5)

    def test_pickler_names_the_modules_inside_a_dropped_container(self):
        # A picklable container holding unmarked Modules is dropped whole; the
        # warning names the container's type and every Module inside it.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def helper(x):
                return x

            helper.mods = [torch.nn.Linear(1, 1), torch.nn.ReLU()]
            return helper

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        (line,) = [l for l in logs.output if "dropping" in l]
        self.assertIn("helper.mods (list)", line)
        self.assertIn("not marked as external data (Linear, ReLU)", line)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertFalse(hasattr(out, "mods"))

    def test_pickler_resolves_and_keeps_a_serializable_annotation(self):
        # A <locals> function's annotations are resolved to real values and
        # kept verbatim when they serialize, so the reloaded function carries
        # the same annotations it was captured with.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x: list[int]) -> int:
                return len(x)

            return inner

        fn = outer()
        buf = io.BytesIO()
        AOTCompilePickler({}, buf).dump(fn)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__annotations__, {"x": list[int], "return": int})
        self.assertEqual(out([1, 2, 3]), 3)

    def test_pickler_drops_an_unpicklable_annotation_and_keeps_the_rest(self):
        # A <locals> class resolves fine on every version but pickle cannot
        # reference it, so annotating with one used to fail the whole dump. It
        # is now dropped per value, and a serializable sibling annotation on the
        # same function survives, so the function still reloads and runs.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            class Cfg:
                pass

            def inner(x: Cfg, y: int) -> int:
                return y

            return inner

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        (line,) = [l for l in logs.output if "dropping" in l]
        self.assertIn("inner.__annotations__['x'] (type)", line)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__annotations__, {"y": int, "return": int})
        self.assertEqual(out(object(), 5), 5)

    def test_pickler_survives_a_reduce_that_writes_back_an_annotation(self):
        # A probe runs user __reduce__ code; one that writes onto the function's
        # __annotations__ while they are being walked must not raise
        # "dictionary changed size during iteration" out of the dump. The hazard
        # is pre-3.14 only (the 3.14 read returns a copy); there this checks no
        # more than that the write-back is harmless.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            class WritesBack:
                def __reduce__(self):
                    inner.__annotations__["added"] = int
                    raise TypeError("cannot pickle WritesBack")

            def inner(x: "WritesBack", y: int) -> int:
                return y

            inner.__annotations__["x"] = WritesBack()
            return inner

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING"):
            AOTCompilePickler({}, buf).dump(fn)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__annotations__, {"y": int, "return": int})

    def test_pickler_keeps_picklable_type_params(self):
        # __type_params__ is carried when its elements pickle: a module-level
        # TypeVar pickles by reference, so a helper handed one reloads with the
        # same object (a rebuild from the code object alone gives ()). Ungated:
        # below 3.12 the slot lives in __dict__ and the reducer's write has to
        # win over the carried dict; on 3.12+ it must not leak into __dict__.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x):
                return x

            inner.__type_params__ = (AOT_TEST_TYPEVAR,)
            return inner

        fn = outer()
        buf = io.BytesIO()
        AOTCompilePickler({}, buf).dump(fn)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertIs(out.__type_params__[0], AOT_TEST_TYPEVAR)
        if sys.version_info >= (3, 12):
            self.assertNotIn("__type_params__", out.__dict__)
        self.assertEqual(out(5), 5)

    @unittest.skipIf(sys.version_info < (3, 12), "PEP 695 type params are 3.12+")
    def test_pickler_keeps_pep695_type_params_given_as_external_data(self):
        # The realistic kept case: a PEP 695 TypeVar never pickles on its own,
        # but handed over as external data it is written by reference (the
        # probe pickler shares external_data), so the generic reloads with its
        # type params and annotations intact.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        fn = _aot_pep695_generic()
        (tv,) = fn.__type_params__
        buf = io.BytesIO()
        AOTCompilePickler({"T": tv}, buf).dump(fn)
        out = AOTCompileUnpickler({"T": tv}, io.BytesIO(buf.getvalue())).load()
        self.assertIs(out.__type_params__[0], tv)
        self.assertEqual(out.__annotations__, {"x": tv, "return": tv})
        self.assertEqual(out(5), 5)

    @unittest.skipIf(sys.version_info < (3, 12), "PEP 695 type params are 3.12+")
    def test_pickler_drops_unpicklable_type_params(self):
        # A PEP 695 function-scoped TypeVar pickles by name as typing.T and
        # fails pickle's identity check against it, so carrying the tuple
        # verbatim would abort the dump. The whole __type_params__ tuple is
        # dropped instead and the function still reloads and runs. Defined via
        # exec so this file still parses below 3.12.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        fn = _aot_pep695_generic()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        (line,) = [l for l in logs.output if "__type_params__" in l]
        self.assertIn("inner.__type_params__ (TypeVar)", line)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__type_params__, ())
        self.assertEqual(out(5), 5)

    @unittest.skipIf(sys.version_info < (3, 12), "PEP 695 type params are 3.12+")
    def test_pickler_warns_once_for_a_generic_reduced_twice(self):
        # The type_params memo, like the one for the attributes: a generic that
        # closes over itself is reduced twice, and the drop has to be probed and
        # warned once. The self-reference is the only closure cell here -- PEP
        # 695 compiles `T` into the hidden type-params scope, so it is not a
        # freevar of the body -- which is what a `T` the body itself reads would
        # change (a cell is never pruned, so that shape still fails the dump).
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        fn = _aot_pep695_generic(body="return inner if x is None else x")
        (cell,) = fn.__closure__
        self.assertIs(cell.cell_contents, fn)
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        (line,) = [l for l in logs.output if "__type_params__" in l]
        self.assertIn("inner.__type_params__ (TypeVar)", line)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__type_params__, ())
        self.assertEqual(out(5), 5)

    @unittest.skipIf(
        sys.version_info < (3, 14), "PEP 649 FORWARDREF annotations are 3.14+"
    )
    def test_pickler_drops_an_unresolvable_nested_annotation(self):
        # On 3.14 a TYPE_CHECKING-only name reads back as a ForwardRef even when
        # nested (list[Bar] -> list[ForwardRef('Bar')]), which pickle cannot
        # follow. Resolving raises, so the whole annotation set is dropped and
        # the function still reloads and runs.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def inner(x: list[Bar]):  # noqa: F821
                return x

            return inner

        fn = outer()
        buf = io.BytesIO()
        with self.assertLogs("torch._dynamo.aot_compile", level="DEBUG") as logs:
            AOTCompilePickler({}, buf).dump(fn)
        self.assertTrue(any("dropping the annotations of" in l for l in logs.output))
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out.__annotations__, {})
        self.assertEqual(out([1, 2]), [1, 2])

    def test_pickler_does_not_persist_a_wrong_false_across_an_inflight_seed(self):
        # An in-flight probe must not leave a wrong False in the shared cache.
        # f is unpicklable via an UNPRUNED slot (a Lock kwdefault); f and g
        # reference each other, and h carries g. Probing f seeds an optimistic
        # in-flight state, g re-enters f mid-probe, keeps g.f, dumps f, hits the
        # lock and raises -- which an earlier version cached as g being
        # unpicklable, so an UNRELATED h silently lost its .g and died at call
        # time. The in-flight result is no longer cached, so h keeps g.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            lock = threading.Lock()

            def f(*, k=lock):
                return k

            def g():
                return "g!"

            def h():
                return "h!"

            f.g = g
            g.f = f
            h.g = g

            def top(x):
                return x

            top.f = f  # inserted before h, so f probes (and taints) g first
            top.h = h
            return top

        fn = outer()
        buf = io.BytesIO()
        AOTCompilePickler({}, buf).dump(fn)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertTrue(hasattr(out.h, "g"))
        self.assertEqual(out.h.g(), "g!")

    def test_pickler_probes_a_cyclic_cluster_in_bounded_time(self):
        # Eight nested functions fully connected through __dict__, one of them
        # unpicklable through a kwdefault. Parking the leaned verdicts and
        # caching the outermost probe's keeps this to a few dozen probe dumps;
        # re-deriving a leaned False on every re-entry is exponential (hundreds
        # of thousands of dumps for this graph).
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        dumps = [0]
        real_dump = AOTCompilePickler.dump

        def counting_dump(self, obj):
            dumps[0] += 1
            return real_dump(self, obj)

        def outer():
            fns = [(lambda x, i=i: x + i) for i in range(8)]
            for f in fns:
                for i, g in enumerate(fns):
                    setattr(f, f"f{i}", g)
            fns[0].__kwdefaults__ = {"k": threading.Lock()}

            def top(x):
                return x

            for i, f in enumerate(fns):
                setattr(top, f"f{i}", f)
            return top

        top = outer()
        buf = io.BytesIO()
        with patch.object(AOTCompilePickler, "dump", counting_dump):
            AOTCompilePickler({}, buf).dump(top)
        self.assertLess(dumps[0], 32)  # 16 today; quadratic on 8 nodes is 64
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertFalse(hasattr(out, "f0"))
        self.assertFalse(hasattr(out.f1, "f0"))
        self.assertIs(out.f1.f2, out.f2)
        self.assertIs(out.f7.f1, out.f1)

    def test_pickler_handles_mutually_referencing_annotations(self):
        # Two <locals> functions annotated with each other form an annotation
        # cycle: probing whether one dumps cleanly re-probes the other, which
        # re-probes the first. A value whose probe is still in flight answers
        # True (recorded as a lean), so the re-entrant probe short-circuits
        # instead of recursing forever; pickle's own memo then serializes the
        # actual cycle.
        from torch._dynamo.aot_compile import AOTCompilePickler, AOTCompileUnpickler

        def outer():
            def a(x):
                return x

            def b(x):
                return x

            a.__annotations__ = {"x": b}
            b.__annotations__ = {"x": a}
            return a

        fn = outer()
        buf = io.BytesIO()
        AOTCompilePickler({}, buf).dump(fn)
        out = AOTCompileUnpickler({}, io.BytesIO(buf.getvalue())).load()
        self.assertEqual(out(5), 5)
        self.assertEqual(out.__annotations__["x"].__annotations__["x"], out)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
