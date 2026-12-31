# Owner(s): ["module: dynamo"]
import collections
import importlib
import inspect
import os
import sys
import types
import unittest
from contextlib import contextmanager

import torch
import torch._dynamo
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.aot_compile import ModelInput
from torch._dynamo.guards import CheckFunctionManager
from torch._dynamo.package import DynamoCache
from torch._dynamo.precompile_context import PrecompileContext
from torch._dynamo.utils import CleanupHook
from torch._inductor.runtime.runtime_utils import cache_dir
from torch.testing._internal.common_utils import IS_FBCODE


MyTuple = collections.namedtuple("MyTuple", ["a", "b", "ab"])


g_tensor_export = torch.ones(10)


tensor_for_import_testing = torch.ones(10, 10)


def inner_func():
    return torch.is_grad_enabled()


def outer_func(func):
    def wrapped(*args):
        a = func(*args)
        torch._dynamo.graph_break()
        return torch.sin(a + 1), inner_func()

    return wrapped


# Create a dummy python module and function to test skipfiles rules.
module_code = """
def add(x):
    return x + 1
"""


def add(x):
    return x + 1


def break_it(x):
    return x.sum().item()


def make_shape_source_backend(sources):
    """Record names of sources that contributed shape symbols during tracing."""

    def backend(gm, example_inputs):
        shape_env = torch._guards.TracingContext.get().fake_mode.shape_env
        for group in shape_env.var_to_sources.values():
            sources.update(source.name for source in group)
        return gm.forward

    return backend


def create_dummy_module_and_function():
    module = types.ModuleType("dummy_module")
    module.__spec__ = importlib.machinery.ModuleSpec(
        "dummy_module", None, origin=os.path.abspath(__file__)
    )
    exec(module_code, module.__dict__)
    sys.modules["dummy_module"] = module
    # Need to override the original function since its __code__.co_filename is not a regular python file name,
    # and the skipfiles rules use filename when checking SKIP_DIRS.
    module.add = add
    return module, module.add


@contextmanager
def install_guard_manager_testing_hook(hook_fn):
    old_value = torch._dynamo.guards.guard_manager_testing_hook_fn
    try:
        torch._dynamo.guards.guard_manager_testing_hook_fn = hook_fn
        yield
    finally:
        torch._dynamo.guards.guard_manager_testing_hook_fn = old_value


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


class WithIndex:
    def __index__(self):
        return 5


class BottomlessReduce:
    # Every save reduces to a fresh instance, so the pickler recurses without
    # bound on every Python version (3.14's C pickler no longer overflows on a
    # merely deep list).
    def __reduce__(self):
        return (BottomlessReduce, (BottomlessReduce(),))


# On fbcode's Python 3.14 an unbounded recursion through the C pickler can run
# past the interpreter's stack-address recursion guard and segfault the whole
# test process instead of raising RecursionError.
skipIfCPicklerOverflowCrashes = unittest.skipIf(
    IS_FBCODE and sys.version_info >= (3, 14),
    "C pickler stack overflow segfaults instead of raising RecursionError",
)


class AOTCompileTestCase(torch._inductor.test_case.TestCase):
    """Base of the AOT compile tests that compile and save: a fresh Dynamo for every
    test and a package path of its own. Subclasses turn on enable_aot_compile."""

    def path(self):
        path = os.path.join(cache_dir(), f"package_{self.id()}")
        os.makedirs(path, exist_ok=True)
        return os.path.join(path, "model.pt")

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        DynamoCache.clear()
        PrecompileContext.clear()

    def load_saved(self, **kwargs):
        with open(self.path(), "rb") as f:
            return torch.compiler.load_compiled_function(f, **kwargs)

    def save_and_load(self, compiled_fn, **kwargs):
        # Between the two, a fresh Dynamo, as in a new process.
        compiled_fn.save_compiled_function(self.path())
        torch._dynamo.reset()
        return self.load_saved(**kwargs)

    def _hide_leaked_dynamo_globals(self):
        # A capture in this process leaks Dynamo's synthetic globals into the
        # module dict of the code it compiles: the test's own module, or this
        # one for the models defined here. Pop every name at a _MINTED_PREFIXES
        # prefix from both for the duration of the test, and in cleanup strip
        # whatever the test added before putting the originals back. A test that
        # LOADS an artifact needs the __import_* half popped as well: its guards
        # are rooted at those aliases, so a leaked one resolves and hides the
        # seeding the test covers.
        hidden = []
        for g in (vars(sys.modules[type(self).__module__]), globals()):
            # Disown before popping: the hook that installed each name still
            # owns it and fires whenever its code object is collected, which
            # after the update below would take the restored name with it.
            leaked = {}
            for k in [k for k in g if k.startswith(_MINTED_PREFIXES)]:
                CleanupHook.disown(g, k)
                leaked[k] = g.pop(k)
            hidden.append((g, frozenset(g), leaked))

        def restore():
            torch._dynamo.reset()
            for g, preexisting, leaked in hidden:
                for k in [k for k in g if k not in preexisting]:
                    CleanupHook.disown(g, k)
                    del g[k]
                g.update(leaked)

        self.addCleanup(restore)

    def _model_with_stub_trees(self, *stubs, opt_out=False):
        # One ScaleModule result per stub, each swapped in for the real guard
        # tree and opted out when asked: the artifact the stub-tree tests share.
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        inputs = [ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[])]
        model._aot_compile(inputs * len(stubs))
        for result, stub in zip(model.forward.compiled_results, stubs):
            result._artifacts.guard_manager = stub
            if opt_out:
                result.disable_guard_check()
        return model

    def _aot_compile_dict_branches(self, *ds):
        # One DictBranchModule result per d: {} traces the `"foo" not in d`
        # branch (x * 2), whose DICT_NOT_CONTAINS guard RaisesOnCompare raises
        # through; None traces `d is None` (x * 5), whose guards never look inside d.
        x = torch.ones(3, 3)
        model = torch.compile(DictBranchModule(), fullgraph=True, backend="eager")
        inputs = [ModelInput(args=(x, d), kwargs={}, contexts=[]) for d in ds]
        model._aot_compile(inputs)
        return model, x


# The fixed-prefix families Dynamo mints through unique_id,
# unique_id_unbound_in and make_compiled_fn_name and binds into the module dict
# of the function being compiled -- this module's dict, for a function defined
# here -- plus the __import_* aliases a load seeds into its guard scope. Not
# every name a compile can bind: variables/builtin.py mints under the builtin's
# own __name__, which no literal tuple can enumerate. A leftover matters only
# when a later mint tries that exact name -- same prefix, at the index the
# counter is on -- which is what a test pre-binding the next minted name needs;
# an __import_* leftover reaches no counter, and is listed because it is
# indistinguishable from the alias a load has to bind; a ___unnamed_scope_* one,
# minted by install_global_by_id off id() and compile id rather than a counter,
# is listed for the same reason, bound to the live dict it stands in for the key
# a load has to seed.
_MINTED_PREFIXES = (
    "__import_",
    "__builtins_dict__",
    "___unnamed_scope",
    "__compiled_fn",
    "__resume_at",
    "__comprehension_",
    "__gen_rand_values",
    "__warnings_warn_wrapper",
)


class ScaleModule(torch.nn.Module):
    def forward(self, x):
        return x * 2


class NeverReChecked:
    """Base for a stub guard manager whose LAST check() raises in a test that
    builds a no-match report.

    The report never re-checks an entry whose last evaluation raised, so this
    check_verbose is unreachable today; a regression that reaches it fails on
    the message below, which names the re-check, rather than on an
    AttributeError the report's handler would dress up as the tree's own raise
    -- and aliasing check_verbose to check would print the raise line the test
    expects and let that regression pass. The same hazard shapes the other
    stubs: one that ANSWERS in dispatch and reaches the report defines its own
    check_verbose, so a regression there quotes its rejection rather than a
    dressed-up AttributeError; one on a serving path meets no report and needs
    neither."""

    def check_verbose(self, f_locals):
        raise RuntimeError("the report re-checked a tree that raised in dispatch")


class RaisingTree(NeverReChecked):
    # A stub guard manager whose every check raises RuntimeError(text): the
    # dispatch semantics it pins do not depend on how a tree raised.
    def __init__(self, text):
        self.text = text
        self.checks = 0

    def check(self, f_locals):
        self.checks += 1
        raise RuntimeError(self.text)


_ACCEPTED_IN_THE_REPORT = "<guards did not accept this call in dispatch and accepted it here: a guard that does not answer consistently, or guarded state that changed between those evaluations>"


def make_scaling_forward(scale):
    def forward(self, x):
        return x * scale

    return forward


def aot_compile_forward(mod, forward, *args):
    # Compiles `mod` for `forward` bound in place of its class's, so one module
    # can be compiled for several forwards; a class forward rebinds to itself.
    mod.forward = types.MethodType(forward, mod)
    model = torch.compile(mod, fullgraph=True, backend="eager")
    model._aot_compile([ModelInput(args=args, kwargs={}, contexts=[])])
    return model.forward.compiled_results[0]


def keep_global_guards(guard_entries):
    # Keep the global guards the default aot_compile filter drops wholesale, and
    # drop any guard whose type or derived type the serializer rejects. That is
    # stricter than the serializer, which lets TYPE_MATCH/BUILTIN_MATCH through
    # despite a derived ID_MATCH -- see keep_builtin_guards in test_aot_compile.py
    # -- and looser on a TYPE_MATCH the serializer refuses for a local class.
    unsupported = CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
    return [
        g.guard_type not in unsupported
        and not any(d in unsupported for d in g.derived_guard_types)
        for g in guard_entries
    ]


def compile_with_guard_filter(fn, guard_filter_fn):
    """torch.compile for the eager backend, with fullgraph=True and guard_filter_fn."""
    return torch.compile(
        fn,
        fullgraph=True,
        backend="eager",
        options={"guard_filter_fn": guard_filter_fn},
    )


class RaisesOnCompare:
    # Hashes into "foo"'s slot, so a guard's PyDict_Contains(d, "foo") has to
    # compare against this key; the raise leaves the exception set, which CPython
    # turns into SystemError at the pybind boundary of the guard tree. Every key
    # below reaches a raise through that leaf on purpose, so restoring its dead
    # `result == -1` branch turns their raises into ordinary mismatches and the
    # tests using them have to be rewritten.
    # `exc` picks the type: two raises at one index differ only by it, and it is
    # what the dedup key reads.
    def __init__(self, message="boom from __eq__", exc=ValueError):
        self.message = message
        self.exc = exc

    def __hash__(self):
        return hash("foo")

    def __eq__(self, other):
        raise self.exc(self.message)


class DictBranchModule(torch.nn.Module):
    def forward(self, x, d):
        if d is None:
            return x * 5
        if "foo" not in d:
            return x * 2
        return x * 3


class Accepts:
    # A stub guard manager that matches every call.
    def check(self, f_locals):
        return True


class Rejects:
    # A stub guard manager that refuses every call, with the check_verbose a
    # report path would quote.
    def check(self, f_locals):
        return False

    def check_verbose(self, f_locals):
        return types.SimpleNamespace(
            result=False, verbose_code_parts=["Rejects refuses every call"]
        )


class UnprintableError(RuntimeError):
    # A tree's exception is user code down to its __str__.
    def __str__(self):
        raise TypeError("str() of the tree's exception raised")


class RaisesUnprintable:
    # A stub guard manager whose every check raises an UnprintableError.
    def check(self, f_locals):
        raise UnprintableError("never printed")
