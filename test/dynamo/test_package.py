# Owner(s): ["module: dynamo"]

import builtins
import collections
import contextlib
import dataclasses
import functools
import gc
import importlib
import importlib.util
import inspect
import os
import pickle
import subprocess
import sys
import tempfile
import types
import typing
import unittest
from unittest.mock import patch

import torch
import torch._dynamo.testing
import torch._inductor.config
import torch._inductor.test_case
import torch.onnx.operators
import torch.utils.cpp_extension
from torch._C._dynamo.eval_frame import _debug_get_precompile_entries
from torch._dynamo._code_source import _lookup_code
from torch._dynamo.exc import PackageError, SkipFrame, Unsupported, UserError
from torch._dynamo.guards import _NamedTupleGuardClassUnavailable, CheckFunctionManager
from torch._dynamo.package import (
    _collapse_device_types,
    CompilePackage,
    DiskDynamoStore,
    DynamoCache,
    load_guards_state,
    SourceInfo,
)
from torch._dynamo.precompile_context import PrecompileContext
from torch._dynamo.precompile_package import default_guard_filter_fn
from torch._dynamo.replay_record import DummyModule, ExecutionRecorder
from torch._dynamo.source import ImportModuleSource
from torch._dynamo.symbolic_convert import (
    _import_module,
    InliningInstructionTranslator,
    UNNAMED_SCOPE_PREFIX,
)
from torch._dynamo.testing import reduce_to_scalar_loss
from torch._dynamo.utils import CleanupManager
from torch._functorch import config as functorch_config
from torch._inductor.runtime.runtime_utils import cache_dir
from torch._subclasses.fake_tensor import DynamicOutputShapeException, FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    subtest,
    TEST_WITH_TORCHDYNAMO,
)
from torch.utils._triton import has_triton


_requires_triton_for_inductor = decorateIf(
    unittest.skip("Requires Triton"),
    lambda params: params["device"] != "cpu"
    and params["backend"] == "inductor"
    and (not has_triton()),
)
_requires_triton_for_accelerator = decorateIf(
    unittest.skip("Requires Triton"),
    lambda params: params["device"] != "cpu" and (not has_triton()),
)


def import_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def hooked_forward(x, w):
    y = x.sin() * w
    torch._dynamo.graph_break()
    return y.cos().sum()


# Inlineable (GraphModule) saved tensors hooks whose pack is lossy, so packing a
# saved tensor twice changes the gradients.
def doubling_pack(x):
    return x * 2


def identity_unpack(x):
    return x


INLINEABLE_HOOKS = (
    torch.fx.symbolic_trace(doubling_pack),
    torch.fx.symbolic_trace(identity_unpack),
)


def compute_loss_helper(x):
    return reduce_to_scalar_loss(x)


def compiled_region_with_backend_id_for_package_test():
    return __compiled_fn_0_00000000_0000_0000_0000_000000000000()  # noqa: F821


class UnpicklableConfig:
    # Like ConfigThatCannotPickle, but the failure is not an AttributeError.
    scale = 2.0

    def __reduce__(self):
        raise RuntimeError("config cannot pickle")


def _bound_method_guard_target(self, x):
    return x


@functools.wraps(_bound_method_guard_target)
def _bound_method_guard_wrapper(self, x):
    return x * 3


class _BoundMethodGuardRecv:
    pass


class BoundMethodNameGuardModule(torch.nn.Module):
    # self.cb binds an fqn-mismatched function; the guard reads through its
    # __func__. Unless that function is seeded into guard_tree_values when the
    # method's guard manager is built, it is pruned to an fqn-mismatch _Missing
    # and the __name__ guard AttributeErrors at load (that reproduces with
    # self.cb alone). self.other pins the seed SITE: it reaches the same
    # function first, so a seed placed in the reducer, when it finally sees the
    # method, is too late -- pickle has memoized the function by then.
    def __init__(self):
        super().__init__()
        self.other = _bound_method_guard_wrapper  # must precede self.cb, see above
        self.cb = types.MethodType(_bound_method_guard_wrapper, _BoundMethodGuardRecv())

    def forward(self, x):
        if self.cb.__name__ == "_bound_method_guard_target":
            x = x + 1
        return x * 2


class ConfigThatCannotPickle:
    scale = 2.0

    def __reduce__(self):
        # AttributeError was the one exception the bypass mapped to a
        # PackageError before #196470 widened it; UnpicklableConfig covers the
        # rest.
        raise AttributeError("config cannot pickle")


class StaticParamModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(3))

    def forward(self, x, use_w=False):
        if use_w:
            return (x * self.w).sin()
        return x.sin()


class _DescriptorCodeOwner:
    @property
    def prop(self):
        def inner():
            return 1

        return inner

    @prop.setter
    def prop(self, value):
        pass

    @prop.deleter
    def prop(self):
        pass

    @functools.cached_property
    def cached(self):
        return 2


class _RaisingClassAttribute:
    def __get__(self, obj, owner=None):
        raise RuntimeError("not available on the class")


class _ClassWithRaisingAttribute:
    # Visited by the module search before _ExecGeneratedCodeOwner.
    value = _RaisingClassAttribute()


@dataclasses.dataclass
class _ExecGeneratedCodeOwner:
    x: int = 0

    @property
    def doubled(self):
        return self.x * 2


def _exec_without_renaming():
    namespace = {}
    exec(
        "def __create_fn__():\n    def f(self):\n        return 1\n    return f\n",
        globals(),
        namespace,
    )
    return namespace["__create_fn__"]()


class _UnrenamedExecOwner:
    # exec()'d like a dataclass __init__, but its __qualname__ is left as
    # "__create_fn__.<locals>.f", which is not a path from this module.
    f = _exec_without_renaming()


def _exec_function():
    namespace = {}
    exec("def g(self):\n    return 1\n", globals(), namespace)
    return namespace["g"]


def _closureless():
    return None


def _hold(fn):
    def holder():
        return fn

    # Found through holder's closure, but the recorded qualname leads to a
    # function with no closure, so replaying the path raises PackageError.
    holder.__qualname__ = "_closureless"
    return holder


_mislabeled_holder = _hold(_exec_function())


def _package_op(x):
    return x + 1


def _inlined_add(x):
    return x + 1


def _inlined_mul(x):
    return x * 2


def _inlined_layer(x):
    return _inlined_mul(_inlined_add(x)).sin()


@torch._dynamo.allow_in_graph
def _in_graph_leaf(x):
    return x * 3


@torch._dynamo.disable
def _opaque(y):
    return y + 0


def _dispatch(y, opaque_layers):
    # Traces whole for opaque_layers=0. For more, the graph break inside the loop
    # is one Dynamo cannot resume from, so it gives up on the code object.
    for _ in range(opaque_layers):
        y = _opaque(y)
    return y.sin()


@dataclasses.dataclass
class _GraphBreakingDataclass:
    x: torch.Tensor

    def __post_init__(self):
        torch._dynamo.graph_break()


# A dynamic dim on a module-level tensor is what makes a SHAPE_ENV guard read a
# global -- as a literal G['PKG_DYN_ROWS'] inside a Python lambda by default.
PKG_DYN_ROWS = torch.randn(4, 3)
torch._dynamo.mark_dynamic(PKG_DYN_ROWS, 0)

# namedtuple builds __new__ with exec into a namespace no module owns.
PkgRecord = collections.namedtuple("PkgRecord", ("value", "weight"))


class PkgTypingRecord(typing.NamedTuple):
    value: typing.Any
    weight: int


class PkgOuter:
    class Inner(typing.NamedTuple):
        value: typing.Any
        weight: int


class PkgScaledOuter:
    class Scaled(typing.NamedTuple):
        value: typing.Any
        SCALE = 3


class PkgRecordHolder:
    def __init__(self, cls):
        self.cls = cls


def _pkg_nt_global_fn(x):
    record = PkgRecord(x.sin(), 2)
    return record.value * record.weight


def _pkg_nt_local_arg_fn(cls, x):
    record = cls(x.sin(), 2)
    return record.value * record.weight


def _pkg_nt_attr_fn(holder, x):
    record = holder.cls(x.sin(), 2)
    return record.value * record.weight


def _pkg_nt_direct_new_fn(cls, x):
    record = cls.__new__(cls, x.sin(), 2)
    return record.value * record.weight


def _make_pkg_nt_closure_fn(cls):
    def closure_fn(x):
        record = cls(x.sin(), 2)
        return record.value * record.weight

    return closure_fn


_pkg_nt_closure_fn = _make_pkg_nt_closure_fn(PkgRecord)

_PKG_NON_GLOBAL_NT_CASES = (
    ("local_arg", (_pkg_nt_local_arg_fn, PkgRecord, (PkgRecord,))),
    ("attr", (_pkg_nt_attr_fn, PkgRecord, (PkgRecordHolder(PkgRecord),))),
    ("closure", (_pkg_nt_closure_fn, PkgRecord, ())),
    (
        "typing_namedtuple",
        (_pkg_nt_local_arg_fn, PkgTypingRecord, (PkgTypingRecord,)),
    ),
    ("nested", (_pkg_nt_local_arg_fn, PkgOuter.Inner, (PkgOuter.Inner,))),
    ("direct_new", (_pkg_nt_direct_new_fn, PkgRecord, (PkgRecord,))),
)

# Same name, fields and __new__ code as PkgRecord, but a distinct class.
PkgRecordTwin = collections.namedtuple("PkgRecord", ("value", "weight"))


def _pkg_nt_id_fn(cls, x):
    return x + id(cls) % 7


def _pkg_nt_hash_fn(cls, x):
    return x + hash(cls) % 7


def _pkg_nt_tuple_hash_fn(cls, x):
    return x + hash((cls,)) % 7


def _pkg_nt_frozenset_hash_fn(cls, x):
    return x + hash(frozenset({cls})) % 7


def _pkg_nt_method_hash_fn(cls, x):
    return x + hash(cls._make) % 7


class PkgHashesClass:
    def __init__(self, cls):
        self.cls = cls

    def __hash__(self):
        return hash(self.cls)


def _pkg_nt_user_hash_fn(cls, x):
    return x + hash(PkgHashesClass(cls)) % 7


def _pkg_nt_instance_fn(record):
    return record.value * record.weight


def _pkg_nt_dict_fn(cls, x):
    table = {cls: 2}
    return x * table[cls]


def _pkg_nt_set_fn(cls, x):
    seen = {cls}
    return x * 2 if cls in seen else x


def _pkg_class_name_fn(cls, x):
    return x * len(cls.__name__)


def _pkg_nt_scale_fn(cls, x):
    return x * cls.SCALE if len(cls._fields) == 1 else x + 1


class PkgRecordingNew:
    def __init__(self):
        self.owners = []

    def __get__(self, obj, owner):
        self.owners.append(owner)
        raise AssertionError("custom __new__ descriptor ran")


pkg_recording_new = PkgRecordingNew()


class PkgDescriptorRecord(PkgRecord):
    __slots__ = ()
    __new__ = pkg_recording_new


PKG_LOG_SCOPE = {"log": []}
exec("def scale(self, x):\n    log.append(1)\n    return x * 3\n", PKG_LOG_SCOPE)


class PkgLogger:
    scale = PKG_LOG_SCOPE["scale"]


PKG_LOGGER = PkgLogger()

PKG_FACTOR_SCOPE = {"factor": 3}
exec("def scale(self, x):\n    return x * factor\n", PKG_FACTOR_SCOPE)


class PkgScaler:
    scale = PKG_FACTOR_SCOPE["scale"]


PKG_SCALER = PkgScaler()

# scale reaches helper through the namespace itself, so helper's source is rooted
# at the unnamed scope key that stands for it.
PKG_CHAIN_SCOPE = {"factor": 3}
exec(
    "def helper(x):\n    return x * factor\n"
    "helpers = [helper]\n"
    "def scale(self, x):\n    return helpers[0](x)\n",
    PKG_CHAIN_SCOPE,
)


class PkgChainScaler:
    scale = PKG_CHAIN_SCOPE["scale"]


PKG_HANDLER_SCOPE = {"factor": 3}
exec("def scale(x):\n    return x * factor\n", PKG_HANDLER_SCOPE)
PKG_HANDLERS = [PKG_HANDLER_SCOPE["scale"]]
PKG_HANDLER_SET = {PKG_HANDLER_SCOPE["scale"]}

# Graph breaks whose bytecode loads names Dynamo binds in the module while
# tracing. The module lives in a file so that re-importing it gives a scope
# with none of them, as a process that only loads the package has.
PKG_GRAPH_BREAK_MODULE = """
from itertools import count

import torch


def range_iterator(x):
    steps = iter(range(1, 4))
    y = x.sin()
    torch._dynamo.graph_break()
    return y + next(steps)


def itertools_count(x):
    steps = count(1)
    y = x.sin()
    torch._dynamo.graph_break()
    return y + next(steps)
"""


@functorch_config.patch("bundled_autograd_cache", True)
@torch._dynamo.config.patch({"strict_precompile": True})
@instantiate_parametrized_tests
class TestPackage(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def path(self):
        path = os.path.join(cache_dir(), f"package_{self.id()}")
        os.makedirs(path, exist_ok=True)
        return path

    def count_backend_runs(self, fn, backends):
        """Wrap the backends install() put in fn's module; the list grows by one
        per run, so a served variant is told apart from an eager run."""
        module = sys.modules[fn.__module__]
        runs = []
        for backend_id in backends:
            installed = getattr(module, backend_id)

            @torch._dynamo.disable
            def run(*args, _installed=installed):
                runs.append(1)
                return _installed(*args)

            def restore(backend_id=backend_id, run=run, installed=installed):
                # uninstall() may already have removed the name; leave it gone.
                if vars(module).get(backend_id) is run:
                    setattr(module, backend_id, installed)

            self.addCleanup(restore)
            setattr(module, backend_id, run)
        return runs

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        DynamoCache.clear()
        PrecompileContext.clear()

    def _save_and_reload(self, expected_backends, expected_dynamo):
        """
        Serializes all artifacts, clears all caches, then reloads the serialized artifact
        Simulates a new process.

        Args:
            expected_backends: Expected number of precompile_aot_autograd_artifacts
            expected_dynamo: Expected number of precompile_dynamo_artifacts
        """
        debug_info = PrecompileContext.save_to_dynamo_cache()
        self.assertEqual(len(debug_info["dynamo"]), expected_dynamo)
        self.assertEqual(len(debug_info["backends"]), expected_backends)
        torch._dynamo.reset()
        PrecompileContext.clear()

    def test_collapse_device_types_prefers_an_accelerator(self):
        # The single string both callers record. Among several accelerators
        # one SystemInfo.check_compatibility checks wins: alphabetical order
        # would record "mps" for {"mps", "xpu"}, and a name outside CHECK_GPUS
        # skips every host check the way the old "cpu" did.
        self.assertEqual(_collapse_device_types(frozenset()), "cpu")
        self.assertEqual(_collapse_device_types(frozenset(("cpu",))), "cpu")
        self.assertEqual(_collapse_device_types(frozenset(("cpu", "cuda"))), "cuda")
        self.assertEqual(_collapse_device_types(frozenset(("cuda", "xpu"))), "cuda")
        self.assertEqual(_collapse_device_types(frozenset(("mps", "xpu"))), "xpu")
        self.assertEqual(_collapse_device_types(frozenset(("hpu", "mps"))), "hpu")

    def test_code_source_walk_skips_non_code_constants(self):
        # Python 3.10 has no co_qualname, so the walk visits every constant of the
        # module's functions. b"" and 2**61 - 1 both hash to 0, and putting both in
        # one set compares them: a BytesWarning, which CI's python -bb raises. (0
        # would too, but newer Pythons keep small ints out of co_consts.)
        source = """
def f():
    a = b""
    b = 2305843009213693951

    class C:
        def g(self):
            return a, b

    return C
"""
        script = """
import sys
from unittest import mock

import torch._dynamo._code_source as code_source
import bbmod

code = bbmod.f().g.__code__
with mock.patch.object(code_source.sys, "version_info", (3, 10, 0)):
    name, path = code_source._get_code_source(code)
print(eval(f"bbmod.{name}.{path}") is code)
"""
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "bbmod.py"), "w") as f:
                f.write(source)
            out = subprocess.run(
                [sys.executable, "-bb", "-c", script],
                cwd=d,
                capture_output=True,
                text=True,
            )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "True")

    def test_code_source_resolves_through_descriptors(self):
        # getattr on the class returns the descriptor, not the function it wraps.
        owner = vars(_DescriptorCodeOwner)
        prop = owner["prop"]
        getter = prop.fget.__code__
        inner = next(c for c in getter.co_consts if inspect.iscode(c))
        # The setter and deleter share the getter's qualname, so they are only
        # found after the search through fget comes back empty.
        codes = (getter, inner, prop.fset.__code__, prop.fdel.__code__)
        for code in (*codes, owner["cached"].func.__code__):
            package = CompilePackage(None)
            with package.code_context(code):
                pass
            self.assertIs(_lookup_code(package._codes[code]), code)

    def test_code_source_resolves_exec_generated_code_from_globals(self):
        # dataclasses exec() __init__, so its code names no source file and its
        # co_qualname is synthetic; only the frame's globals name its module.
        init = _ExecGeneratedCodeOwner.__init__
        code = init.__code__
        self.assertIsNone(inspect.getmodule(code))
        package = CompilePackage(None)
        with package.code_context(code, init.__globals__):
            pass
        entry = package._codes[code]
        self.assertIs(sys.modules[entry.python_module], inspect.getmodule(init))
        self.assertIs(_lookup_code(entry), code)

    def test_code_source_refuses_exec_generated_code_it_cannot_replay(self):
        fn = _UnrenamedExecOwner.f
        self.assertIsNone(inspect.getmodule(fn.__code__))
        package = CompilePackage(None)
        with self.assertRaisesRegex(PackageError, "Cannot resolve"):
            with package.code_context(fn.__code__, fn.__globals__):
                pass
        self.assertNotIn(fn.__code__, package._codes)

    def test_code_source_refuses_a_path_whose_replay_raises(self):
        fn = _mislabeled_holder()
        self.assertIsNone(inspect.getmodule(fn.__code__))
        package = CompilePackage(None)
        with self.assertRaisesRegex(
            PackageError, r"_closureless.*fails with PackageError"
        ) as cm:
            with package.code_context(fn.__code__, fn.__globals__):
                pass
        self.assertIsInstance(cm.exception.__cause__, PackageError)
        self.assertNotIn(fn.__code__, package._codes)

    def test_code_source_keeps_the_codes_own_module_over_its_globals(self):
        code = _closureless.__code__
        package = CompilePackage(None)
        with package.code_context(code, vars(functools)):
            pass
        entry = package._codes[code]
        self.assertEqual(entry.python_module, __name__)
        self.assertIs(_lookup_code(entry), code)

    def test_code_source_search_skips_class_attributes_that_raise(self):
        with self.assertRaises(RuntimeError):
            _ClassWithRaisingAttribute.value
        init = _ExecGeneratedCodeOwner.__init__
        package = CompilePackage(None)
        with package.code_context(init.__code__, init.__globals__):
            pass
        self.assertIs(_lookup_code(package._codes[init.__code__]), init.__code__)

    def test_dataclass_init_frame_saves_and_loads(self):
        # The graph break under the constructor makes the exec()'d __init__ a
        # frame of its own, which convert_frame records with its globals.
        ctx = DiskDynamoStore()

        def fn(x):
            return _GraphBreakingDataclass(x + 1).x * 2

        def guard_filter_fn(guards):
            # Identity guards on the globals are beside the point here.
            unsupported = CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
            return [guard.guard_type not in unsupported for guard in guards]

        x = torch.randn(3)
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            "eager", package=package, guard_filter_fn=guard_filter_fn
        )(fn)
        expected = compiled_fn(x)
        self.assertIn(_GraphBreakingDataclass.__init__.__code__, package._codes)
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        torch._dynamo.reset()
        with torch.compiler.set_stance("fail_on_recompile"):
            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(
                package=package, guard_filter_fn=guard_filter_fn
            )(fn)
            package.install(backends)
            self.assertEqual(expected, compiled_fn(x))

    def _reload_eager_package(self, fn, package, backends):
        ctx = DiskDynamoStore()
        for backend_id, backend in backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())
        torch._dynamo.reset()
        return ctx.load_package(fn, self.path())

    def test_an_eager_graph_reloads_as_traced(self):
        def writes_into_zeros(x):
            padded = torch.zeros(2, 4)
            padded[:, :3] = x
            return padded.flip(1)

        def calls_a_leaf(x):
            return _in_graph_leaf(x) + 1

        # GraphModule's own pickling retraces the graph's source at load. That
        # runs torch.zeros there, so flip reads a constant instead of what x is
        # written into, and it inlines the allow_in_graph leaf.
        x = torch.randn(2, 3)
        for fn in (writes_into_zeros, calls_a_leaf):
            package = CompilePackage(fn)
            expected = torch._dynamo.optimize("eager", package=package)(fn)(x)
            eager = dict(package.cached_backends)
            (traced,) = (backend.__self__.code for backend in eager.values())
            package, backends = self._reload_eager_package(fn, package, eager)
            (artifact,) = backends.values()
            # dill pickles a slice through its own loader, which a process
            # without dill cannot load.
            self.assertNotIn(b"dill", artifact.content)
            self.assertEqual(artifact.after_deserialization().__self__.code, traced)
            compiled_fn = torch._dynamo.optimize(package=package)(fn)
            package.install(backends)
            with torch.compiler.set_stance("fail_on_recompile"):
                self.assertEqual(compiled_fn(x), expected)
            package.uninstall()

    def test_refuse_callback_runs_a_miss_of_an_eager_fallback_frame_eagerly(self):
        from torch._dynamo.eval_frame import (
            _RecompileRefusedError,
            _RefuseRecompileCallback,
        )

        x = torch.randn(3)
        package = CompilePackage(_dispatch)
        compiled_fn = torch._dynamo.optimize("eager", package=package)(_dispatch)
        compiled_fn(x, 0)
        compiled_fn(x, 1)
        entry = package._codes[_dispatch.__code__]
        self.assertTrue(entry.eager_fallback)
        self.assertEqual(len(entry.guarded_codes), 1)
        # A reloaded package caches no backends, so keep the captured ones.
        eager = dict(package.cached_backends)
        package, backends = self._reload_eager_package(_dispatch, package, eager)

        # A plain install() (DynamoCache's) takes no hold for the flag: a miss
        # still reaches the callback.
        compiled_fn = torch._dynamo.optimize(package=package)(_dispatch)
        package.install(backends)
        with (
            torch.compiler.set_stance("fail_on_recompile"),
            self.assertRaisesRegex(RuntimeError, "Detected recompile"),
        ):
            compiled_fn(x, 1)
        package.uninstall()

        # An installed precompile artifact's callback serves the variant and runs
        # the miss eagerly; without the frame in eager_codes it refuses.
        for eager_codes in ([_dispatch.__code__], []):
            torch._dynamo.reset()
            package, backends = self._reload_eager_package(_dispatch, package, eager)
            context = torch._dynamo.optimize(package=package)
            context.callback = _RefuseRecompileCallback(context.callback, eager_codes)
            compiled_fn = context(_dispatch)
            package.install(backends)
            runs = self.count_backend_runs(_dispatch, backends)
            self.assertEqual(compiled_fn(x, 0), x.sin())
            self.assertEqual(len(runs), 1)
            if eager_codes:
                # The eager miss warns, once per frame.
                torch._logging._internal.warning_once.cache_clear()
                with self.assertLogs("torch._dynamo.eval_frame", "WARNING") as logs:
                    self.assertEqual(compiled_fn(x, 1), x.sin())
                    self.assertEqual(compiled_fn(x, 1), x.sin())
                self.assertEqual(len(logs.output), 1, logs.output)
                self.assertIn("no captured variant of _dispatch", logs.output[0])
                self.assertEqual(compiled_fn(x, 0), x.sin())
                self.assertEqual(len(runs), 2)
            else:
                msg = "Detected recompile of a frame whose callable refuses"
                with self.assertRaisesRegex(_RecompileRefusedError, msg):
                    compiled_fn(x, 1)
            package.uninstall()

    def test_a_suppressed_user_error_is_an_eager_fallback(self):
        def fn(x, branch):
            if branch:
                # Tracing this raises a UserError, which Dynamo suppresses and
                # skips the frame for, as for Unsupported; eager raises TypeError.
                try:
                    torch._dynamo.decorators.override_optimization_hint(x, 1)
                except TypeError:
                    pass
            return x.sin()

        package = CompilePackage(fn)
        # Unsupported is flagged too, so pin that this one is a UserError.
        flagged = []
        record = package.record_eager_fallback

        def spy(code):
            flagged.append(type(sys.exc_info()[1]))
            record(code)

        compiled_fn = torch._dynamo.optimize("eager", package=package)(fn)
        x = torch.randn(3)
        compiled_fn(x, False)
        with patch.object(package, "record_eager_fallback", spy):
            self.assertEqual(compiled_fn(x, True), x.sin())
        self.assertEqual(flagged, [UserError])
        entry = package._codes[fn.__code__]
        self.assertTrue(entry.eager_fallback)
        self.assertEqual(len(entry.guarded_codes), 1)

    def test_a_backend_skip_is_an_eager_fallback(self):
        compiled = []

        def backend(gm, example_inputs):
            if compiled:
                raise SkipFrame("declined")
            compiled.append(gm)
            return gm.forward

        def fn(x):
            return x.sin()

        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend, package=package)(fn)
        x = torch.randn(3)
        compiled_fn(x)
        compiled_fn(x.double())
        entry = package._codes[fn.__code__]
        self.assertTrue(entry.eager_fallback)
        self.assertEqual(len(entry.guarded_codes), 1)

    def test_a_backend_fallback_error_is_an_eager_fallback(self):
        # Dynamo turns this into a soft Unsupported for the whole frame.
        calls = []

        def backend(gm, example_inputs):
            calls.append(gm)
            raise DynamicOutputShapeException(torch.ops.aten.nonzero.default)

        def fn(x):
            return x.sin()

        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend, package=package)(fn)
        compiled_fn(torch.randn(3))
        compiled_fn(torch.randn(3))
        self.assertEqual(len(calls), 1)
        entry = package._codes[fn.__code__]
        self.assertTrue(entry.eager_fallback)
        self.assertEqual(entry.guarded_codes, [])

    def test_a_recompile_limit_hit_or_suppressed_error_is_not_an_eager_fallback(self):
        def fn(x):
            return x.sin()

        def failing_backend(gm, example_inputs):
            if example_inputs[0].dtype == torch.float64:
                raise RuntimeError("backend failed")
            return gm.forward

        x = torch.randn(3)
        # The limit sets RUN_ONLY and stays a coverage gap. A non-soft error
        # suppress_errors swallows skips the frame too, but is left unflagged so
        # the failure stays a gap rather than a silent eager fallback.
        for backend, config_patch in (
            ("eager", torch._dynamo.config.patch(recompile_limit=1)),
            (failing_backend, torch._dynamo.config.patch(suppress_errors=True)),
        ):
            torch._dynamo.reset()
            package = CompilePackage(fn)
            compiled_fn = torch._dynamo.optimize(backend, package=package)(fn)
            with config_patch:
                compiled_fn(x)
                self.assertEqual(compiled_fn(x.double()), x.double().sin())
            entry = package._codes[fn.__code__]
            self.assertEqual(len(entry.guarded_codes), 1)
            self.assertFalse(entry.eager_fallback)

    @parametrize("caching_precompile", (False, True))
    def test_module_function_guard_saves_unfiltered_and_reports_a_miss(
        self, caching_precompile
    ):
        # No guard_filter_fn: the CLOSURE_MATCH on _package_op is still saved,
        # as a FUNCTION_CODE_MATCH, and a rebinding names it in the refusal.
        ctx = DiskDynamoStore()

        def fn(x):
            return _package_op(x) * 2

        x = torch.randn(3)
        with torch._dynamo.config.patch(caching_precompile=caching_precompile):
            package = CompilePackage(fn)
            compiled_fn = torch._dynamo.optimize("eager", package=package)(fn)
            expected = compiled_fn(x)
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)
            ctx.save_package(package, self.path())

            torch._dynamo.reset()
            with torch.compiler.set_stance("fail_on_recompile"):
                package, backends = ctx.load_package(fn, self.path())
                compiled_fn = torch._dynamo.optimize(package=package)(fn)
                package.install(backends)
                self.assertEqual(expected, compiled_fn(x))
                with patch.dict(globals(), {"_package_op": lambda x: x - 1}):
                    with self.assertRaisesRegex(RuntimeError, "___check_function_code"):
                        compiled_fn(x)
                copy = types.FunctionType(_package_op.__code__.replace(), globals())
                self.assertIsNot(copy.__code__, _package_op.__code__)
                with patch.dict(globals(), {"_package_op": copy}):
                    self.assertEqual(expected, compiled_fn(x))

    @parametrize("caching_precompile", (False, True))
    def test_caching_precompile_rebound_global_function(self, caching_precompile):
        def fn(x):
            return _package_op(x)

        x = torch.ones(2)
        with (
            torch._dynamo.config.patch(caching_precompile=caching_precompile),
            patch.dict(globals(), {"_package_op": lambda t: t * 2}),
        ):
            self.assertEqual(torch.compile(fn, backend="eager")(x), x * 2)
            with patch.dict(globals(), {"_package_op": lambda t: t * 3}):
                self.assertEqual(torch.compile(fn, backend="eager")(x), x * 3)

    @parametrize("input_count", (1, 5))
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_caching_precompile_function_guard_cache_reuse(self, input_count):
        def fn(x):
            return _package_op(x)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        with patch.dict(globals(), {"_package_op": lambda t: t * 2}):
            for value in range(input_count):
                x = torch.full((2,), float(value + 1))
                self.assertEqual(compiled(x), x * 2)
            self.assertEqual(counter.frame_count, 1)
            with patch.dict(globals(), {"_package_op": lambda t: t * 3}):
                for value in range(input_count):
                    x = torch.full((2,), float(value + 1))
                    self.assertEqual(compiled(x), x * 3)
                self.assertEqual(counter.frame_count, 2)
            self.assertEqual(compiled(x), x * 2)
            self.assertEqual(counter.frame_count, 2)

    @parametrize("unportable", ("globals", "builtins"))
    @torch._dynamo.config.patch(caching_precompile=True, strict_precompile=False)
    def test_caching_precompile_unportable_function_guard_bypasses(self, unportable):
        def fn(x):
            return _package_op(x)

        code = (lambda t: t * 2).__code__
        if unportable == "globals":
            callee = types.FunctionType(code, dict(globals()))
        else:
            with patch.dict(globals(), {"__builtins__": dict(vars(builtins))}):
                callee = types.FunctionType(code, globals())

        x = torch.ones(2)
        counter = torch._dynamo.testing.CompileCounter()
        package = CompilePackage(fn)
        compiled = torch._dynamo.optimize(counter, package=package)(fn)
        ctx = DiskDynamoStore()
        with patch.dict(globals(), {"_package_op": callee}):
            with self.assertLogs("torch._dynamo", level="WARNING") as logs:
                self.assertEqual(compiled(x), x * 2)
            reason = "CLOSURE_MATCH guard cannot be serialized"
            self.assertTrue(any(reason in line for line in logs.output))
            entry = package._codes[fn.__code__]
            self.assertTrue(entry.bypassed)
            self.assertEqual(entry.guarded_codes, [])
            self.assertEqual(package.cached_backends, {})
            ctx.save_package(package, self.path())
            with patch.dict(globals(), {"_package_op": lambda t: t * 3}):
                self.assertEqual(compiled(x), x * 3)
            self.assertEqual(counter.frame_count, 2)

        torch._dynamo.reset()
        package, backends = ctx.load_package(fn, self.path())
        package.install(backends)
        self.assertEqual(len(_debug_get_precompile_entries(fn.__code__)), 0)

    @torch._dynamo.config.patch(caching_precompile=True, strict_precompile=False)
    def test_caching_precompile_native_forward_guard(self):
        mod = torch.nn.Module()
        mod.forward = torch.neg

        def fn(x):
            return mod(x)

        x = torch.ones(2)
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        with self.assertLogs("torch._dynamo", level="WARNING") as logs:
            self.assertEqual(compiled(x), -x)
        reason = "CLOSURE_MATCH guard cannot be serialized"
        self.assertTrue(any(reason in line for line in logs.output))
        mod.forward = torch.abs
        self.assertEqual(compiled(x), x)
        self.assertEqual(counter.frame_count, 2)

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_caching_precompile_keeps_aotautograd_guard_roots(self):
        # The guard filter drops every Dynamo guard, but AOTAutograd's
        # StorageOverlapPartition guard still reads x and y, so they must stay
        # in the saved scope.
        def fn(x, y):
            y.add_(1)
            return x + y

        opts = {"guard_filter_fn": torch.compiler.skip_all_guards_unsafe}
        torch.compile(fn, backend="inductor", options=opts)(
            torch.randn(4), torch.randn(4)
        )
        self._save_and_reload(expected_backends=1, expected_dynamo=1)

        compiled = torch.compile(fn, backend="inductor", options=opts)
        x, y = torch.randn(4), torch.zeros(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            out = compiled(x, y)
            self.assertEqual(out, x + 1)
            self.assertEqual(y, torch.ones(4))
            # The reloaded partition guard rejects overlapping inputs.
            base = torch.zeros(8)
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled(base[:4], base[2:6])

    @parametrize("saved_with", (False, True))
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_caching_precompile_misses_on_other_compile_on_one_rank(self, saved_with):
        # The cache keys on the function alone, so it has to miss a package
        # saved under the other setting: with compile_on_one_rank off, the
        # graphs bake in values of the rank that traced them.
        def fn(x):
            return x.sin() + x.cos()

        x = torch.randn(3, 2)
        with torch.compiler.config.patch(compile_on_one_rank=saved_with):
            expected = torch.compile(fn, backend="inductor")(x)
            self._save_and_reload(expected_backends=1, expected_dynamo=1)

        compiles = torch._dynamo.utils.counters["frames"]["total"]
        with torch.compiler.config.patch(compile_on_one_rank=not saved_with):
            self.assertEqual(torch.compile(fn, backend="inductor")(x), expected)
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], compiles + 1)

        torch._dynamo.reset()
        PrecompileContext.clear()
        with (
            torch.compiler.config.patch(compile_on_one_rank=saved_with),
            torch.compiler.set_stance("fail_on_recompile"),
        ):
            self.assertEqual(torch.compile(fn, backend="inductor")(x), expected)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @parametrize("dtensor_input", (False, True))
    @torch._dynamo.config.patch(caching_precompile=True)
    @torch.compiler.config.patch(compile_on_one_rank=False)
    def test_caching_precompile_misses_on_other_rank(self, dtensor_input):
        # With compile_on_one_rank off in both runs, the package still bakes in
        # the mesh coordinate of the rank that traced it, so it may only serve
        # that rank (#206141).
        import torch.distributed as dist
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Replicate, Shard
        from torch.testing._internal.distributed.fake_pg import FakeStore

        if dtensor_input:

            def fn(d):
                return d.redistribute(placements=[Shard(0)]).to_local()

        else:

            def fn(x, mesh):
                d = DTensor.from_local(x, mesh, [Replicate()], run_check=False)
                return d.redistribute(mesh, [Shard(0)]).to_local()

        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
        self.addCleanup(dist.destroy_process_group)
        x = torch.arange(4.0)
        mesh = DeviceMesh("cpu", [0, 1])
        other_rank_mesh = DeviceMesh("cpu", [0, 1], _rank=1)
        if dtensor_input:
            rank0_args = (DTensor.from_local(x, mesh, [Replicate()], run_check=False),)
            rank1_args = (
                DTensor.from_local(x, other_rank_mesh, [Replicate()], run_check=False),
            )
        else:
            rank0_args = (x, mesh)
            rank1_args = (x, other_rank_mesh)

        torch.compile(fn, backend="inductor")(*rank0_args)
        self._save_and_reload(expected_backends=1, expected_dynamo=1)

        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(torch.compile(fn, backend="inductor")(*rank0_args), x[:2])

        compiles = torch._dynamo.utils.counters["frames"]["total"]
        out = torch.compile(fn, backend="inductor")(*rank1_args)
        self.assertEqual(out, x[2:])
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], compiles + 1)

    def test_partial_guard_does_not_create_partial_dict(self):
        # Pickling the guards must not create a guarded partial's __dict__:
        # the guard on its dict state would be rebuilt from the changed value.
        ctx = DiskDynamoStore()

        def fn(inner, x):
            return x + 1, functools.partial(inner).func is inner

        x = torch.randn(3)
        captured = functools.partial(torch.add, 1)
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize("eager", package=package)(fn)
        self.assertEqual(compiled_fn(captured, x), fn(captured, x))
        self.assertIsNone(functools.partial.__reduce__(captured)[2][3])
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        torch._dynamo.reset()
        with torch.compiler.set_stance("fail_on_recompile"):
            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(package=package)(fn)
            package.install(backends)
            fresh = functools.partial(torch.add, 1)
            self.assertEqual(compiled_fn(fresh, x), fn(fresh, x))
            with_dict = functools.partial(torch.add, 1)
            with_dict.tag = 7
            with self.assertRaisesRegex(RuntimeError, "partial.__reduce__"):
                compiled_fn(with_dict, x)

    def test_package_records_the_devices_a_graph_names(self):
        # The recording side of the scan, which is what the artifact carries. A
        # stand-in for a dynamic-shape cuda capture, whose first meta value is a
        # SymInt with no device, has to record cuda: reading the first leaf
        # recorded "cpu", which skips every GPU check at load. Both graphs are
        # fake and never run, so this needs no accelerator.
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            cuda = torch.empty(2, device="cuda")
            s0 = shape_env.create_unbacked_symint()
            meta = torch.empty(2, device="meta")

        def fn(x):
            return x + 1

        graph = torch.fx.Graph()
        graph.placeholder("s0").meta["val"] = s0
        x = graph.placeholder("x")
        x.meta["val"] = cuda
        graph.call_function(torch.ops.aten.add.Tensor, (x, 1)).meta["val"] = cuda

        package = CompilePackage(fn)
        # A package that has scanned no graph starts at cpu, so the flip below
        # is this scan's answer rather than that initial value.
        self.assertEqual(package.cache_entry().device_type, "cpu")
        package.update_device_type(graph)
        self.assertEqual(package.cache_entry().device_type, "cuda")

        meta_graph = torch.fx.Graph()
        meta_graph.placeholder("x").meta["val"] = meta
        package = CompilePackage(fn)
        package.update_device_type(meta_graph)
        # Dropping meta leaves no device named, which reads as cpu rather than
        # as no answer.
        self.assertEqual(package.cache_entry().device_type, "cpu")

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_package_keeps_a_device_a_later_frame_does_not_name(self):
        # update_device_type runs once per compiled frame and a package spans
        # frames, so recording only the last answer let the cpu-only resume
        # frame of this cuda compile erase the cuda the first frame named. The
        # input is fake, so the compile needs no accelerator.
        def fn(x):
            _y = x.sin()
            torch._dynamo.graph_break()
            return torch.ones(2) + 1

        with FakeTensorMode(allow_non_fake_inputs=True):
            torch.compile(fn, backend="eager")(torch.randn(3, 2, device="cuda"))

        (entry,) = PrecompileContext._dynamo_cache_entries.values()
        names = [n for code in entry.codes for n in code.function_names]
        self.assertTrue(any("resume" in n for n in names))
        self.assertEqual(entry.device_type, "cuda")

    def test_package_keeps_a_loaded_device_a_recompile_does_not_name(self):
        # A package rebuilt from a saved entry keeps the entry's codes, so its
        # union has to start from the device those codes recorded: started at
        # frozenset(), one cpu-only recompile after a reload re-snapshotted the
        # entry as "cpu" and the cuda code still in it lost its GPU load check.
        # The graphs are fake and never run; is_available is patched so
        # check_versions accepts the cuda entry on a host without one. Save and
        # reload share the patch so both SystemInfo snapshots see the same
        # accelerator state.
        with FakeTensorMode():
            cuda = torch.empty(2, device="cuda")
            cpu = torch.empty(2)

        def fn(x):
            return x + 1

        cuda_graph = torch.fx.Graph()
        cuda_graph.placeholder("x").meta["val"] = cuda
        cpu_graph = torch.fx.Graph()
        cpu_graph.placeholder("x").meta["val"] = cpu

        package = CompilePackage(fn)
        package.update_device_type(cuda_graph)
        with patch.object(torch.cuda, "is_available", return_value=True):
            saved = pickle.loads(pickle.dumps(package.cache_entry()))
            self.assertEqual(saved.device_type, "cuda")
            package = CompilePackage(fn, dynamo=saved)
        self.assertEqual(package.cache_entry().device_type, "cuda")
        package.update_device_type(cpu_graph)
        self.assertEqual(package.cache_entry().device_type, "cuda")

    def test_guarded_code_records_backend_ids_from_bytecode(self):
        def fn(x):
            return x + 1

        (backend_id,) = (
            compiled_region_with_backend_id_for_package_test.__code__.co_names
        )
        package = CompilePackage(fn)
        with package.code_context(fn.__code__):
            package.add_guarded_code(
                b"", compiled_region_with_backend_id_for_package_test.__code__
            )

        cache_entry = package.cache_entry()
        self.assertEqual(cache_entry.codes[0].backend_ids, [backend_id])

    def test_bypass_drops_only_the_current_compiles_backend(self):
        # A bypass discards what the compile that failed to serialize registered
        # on its entry, not what earlier compiles of the same code object did.
        def fn(x):
            return x + 1

        first_code = compiled_region_with_backend_id_for_package_test.__code__
        (first_id,) = first_code.co_names
        second_id = "__compiled_fn_1_00000000_0000_0000_0000_000000000000"
        package = CompilePackage(fn)
        with package.code_context(fn.__code__):
            package.add_guarded_code(b"", first_code)
        with package.code_context(fn.__code__):
            package.add_backend_id(second_id, object())
            package.bypass_current_compile()

        entry = package.cache_entry().codes[0]
        self.assertFalse(entry.bypassed)
        self.assertEqual(entry.backend_ids, [first_id])
        self.assertEqual(len(entry.guarded_codes), 1)
        self.assertNotIn(second_id, package.cached_backends)

    def test_bypass_of_every_compile_marks_the_entry_bypassed(self):
        # With nothing installable the entry must NOT look like a trivial
        # function that install() would skip_code; a later compile that does
        # record a guarded code makes it installable again.
        def fn(x):
            return x + 1

        code = compiled_region_with_backend_id_for_package_test.__code__
        (backend_id,) = code.co_names
        package = CompilePackage(fn)
        with package.code_context(fn.__code__):
            package.add_backend_id(backend_id)
            package.bypass_current_compile()
        entry = package.cache_entry().codes[0]
        self.assertTrue(entry.bypassed)
        self.assertEqual(entry.backend_ids, [])
        with package.code_context(fn.__code__):
            package.add_guarded_code(b"", code)
            # A bypass used to stick to the entry and suppress this too.
            package.add_inlined_source([fn.__code__])
        self.assertFalse(entry.bypassed)
        self.assertEqual(entry.backend_ids, [backend_id])
        self.assertTrue(package.cache_entry().source_info.inlined_sources)

    def _count_add_code(self):
        calls = []
        original = SourceInfo.add_code

        def add_code(info, code):
            calls.append(code)
            return original(info, code)

        self.enterContext(patch.object(SourceInfo, "add_code", add_code))
        return calls

    def test_add_inlined_source_records_each_code_once(self):
        a, b = _inlined_add.__code__, _inlined_mul.__code__
        expected = SourceInfo(inlined_sources=set())
        for code in (a, b, a, a, b, b, a):
            expected.add_code(code)

        package = CompilePackage(_inlined_layer)
        calls = self._count_add_code()
        with package.code_context(_inlined_layer.__code__):
            package.add_inlined_source([a, b, a, a, b])
        with package.code_context(_inlined_layer.__code__):
            package.add_inlined_source([b, a])
        self.assertEqual(calls, [a, b])
        self.assertEqual(
            package.cache_entry().source_info.inlined_sources,
            expected.inlined_sources,
        )

    def test_add_inlined_source_equal_code_from_two_modules(self):
        # Code equality ignores co_filename, so equal functions from two files
        # must each be recorded.
        source = "def f(x):\n    return x + 1\n"
        codes = []
        with tempfile.TemporaryDirectory() as d:
            for name in ("_inlined_dedup_mod_a", "_inlined_dedup_mod_b"):
                path = os.path.join(d, f"{name}.py")
                with open(path, "w") as f:
                    f.write(source)
                self.addCleanup(sys.modules.pop, name, None)
                codes.append(import_from_path(name, path).f.__code__)
            a, b = codes
            self.assertEqual(a, b)
            self.assertIsNot(a, b)

            package = CompilePackage(_inlined_layer)
            calls = self._count_add_code()
            with package.code_context(_inlined_layer.__code__):
                package.add_inlined_source([a, b, a, b])
            self.assertEqual(len(calls), 2)
            self.assertIs(calls[0], a)
            self.assertIs(calls[1], b)
            modules = {
                s.module for s in package.cache_entry().source_info.inlined_sources
            }
            self.assertEqual(modules, {"_inlined_dedup_mod_a", "_inlined_dedup_mod_b"})

    @parametrize("config_cls", (ConfigThatCannotPickle, UnpicklableConfig))
    @torch._dynamo.config.patch(caching_precompile=True, strict_precompile=False)
    def test_bypassed_guards_keep_the_frames_earlier_variant(self, config_cls):
        # The title path: the second variant guards on a value whose __reduce__
        # raises, so serializing its guards bypasses the compile. The first
        # variant is still saved, installed on reload and hit; the second is
        # traced fresh. On main this tripped `check_fn.guards_state must not be
        # None` in convert_frame; a __reduce__ raising anything other than
        # AttributeError escaped as an internal error.
        def fn(x, cfg=None):
            if cfg is not None:
                return x.sin() * cfg.scale
            return x.sin()

        x = torch.randn(3)
        cfg = config_cls()
        compiled = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(compiled(x), fn(x))
        with self.assertLogs("torch._dynamo", level="WARNING") as logs:
            self.assertEqual(compiled(x, cfg), fn(x, cfg))
        self.assertTrue(any("config cannot pickle" in line for line in logs.output))
        # The bypassed compile's backend id is referenced by no entry, so the
        # written cache entry carries exactly the surviving compile's backend.
        compiles = torch._dynamo.utils.counters["frames"]["total"]
        info = PrecompileContext.save_to_dynamo_cache()
        (entry,) = info["dynamo"]
        self.assertEqual(len(entry["backend_ids"]), 1)
        written = DynamoCache.load(fn)
        self.assertEqual(list(written.backends), entry["backend_ids"])
        torch._dynamo.reset()
        PrecompileContext.clear()
        # Wrapping reloads from the on-disk DynamoCache (per-test fresh_cache dir).
        compiled = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(len(_debug_get_precompile_entries(fn.__code__)), 1)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled(x), fn(x))
        # Deliberate: re-triggers the bypass in the loading process against an
        # entry that already holds one installed guarded code. The installed
        # variant served the first call; only this one compiled (counted by
        # actual compiles, since FRAME_COUNTER also advances for an installed
        # entry and is zeroed by reset()).
        with self.assertLogs("torch._dynamo", level="WARNING") as logs:
            self.assertEqual(compiled(x, cfg), fn(x, cfg))
        self.assertTrue(any("config cannot pickle" in line for line in logs.output))
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], compiles + 1)

    @torch._dynamo.config.patch(
        caching_precompile=True, strict_precompile=False, prepare_freezing=True
    )
    def test_bypass_before_guards_keeps_the_frames_earlier_variant(self):
        # A bypass raised before guards are built (a graph holding a named
        # parameter under prepare_freezing) drops only that compile. It also
        # pins that convert_frame reads the package off the output graph, which
        # the bypass cleared: reading its own local instead records the bypassed
        # compile's guarded code and a backend id nothing cached, and the save
        # then fails or drops the whole frame.
        mod = StaticParamModule()
        torch._dynamo.mark_static_address(mod.w, guard=False)
        x = torch.randn(3)
        compiled = torch.compile(mod)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(compiled(x), mod(x))
        with self.assertLogs("torch._dynamo", level="WARNING") as logs:
            self.assertEqual(compiled(x, use_w=True), mod(x, use_w=True))
        self.assertTrue(any("named parameters" in line for line in logs.output))
        (entry,) = PrecompileContext.save_to_dynamo_cache()["dynamo"]
        self.assertEqual(len(entry["backend_ids"]), 1)
        torch._dynamo.reset()
        PrecompileContext.clear()
        compiled = torch.compile(mod)  # noqa: UNSPECIFIED_BACKEND
        code = StaticParamModule.forward.__code__
        self.assertEqual(len(_debug_get_precompile_entries(code)), 1)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled(x), mod(x))

    def _hooked_grads(self, fn, under_hooks):
        x = torch.linspace(0.1, 1.0, 4, requires_grad=True)
        w = torch.linspace(1.0, 2.0, 4, requires_grad=True)
        if under_hooks:
            with torch.autograd.graph.saved_tensors_hooks(*INLINEABLE_HOOKS):
                fn(x, w).backward()
        else:
            fn(x, w).backward()
        return x.grad, w.grad

    def _save_and_load_hooked_forward(self, guard_filter_fn=None):
        ctx = DiskDynamoStore()
        package = CompilePackage(hooked_forward)
        compiled_fn = torch._dynamo.optimize(
            "inductor", package=package, guard_filter_fn=guard_filter_fn
        )(hooked_forward)
        expected = self._hooked_grads(compiled_fn, under_hooks=True)
        ctx.save_package(package, self.path())

        torch._dynamo.reset()
        # Load outside any hooks context, the way setup code does.
        package, backends = ctx.load_package(hooked_forward, self.path())
        compiled_fn = torch._dynamo.optimize(
            package=package, guard_filter_fn=guard_filter_fn
        )(hooked_forward)
        package.install(backends)
        return compiled_fn, expected

    def test_loaded_graphs_do_not_rerun_inlined_saved_tensors_hooks(self):
        compiled_fn, expected = self._save_and_load_hooked_forward()
        with torch.compiler.set_stance("fail_on_recompile"):
            grads = self._hooked_grads(compiled_fn, under_hooks=True)
        self.assertEqual(grads, expected)

    @staticmethod
    def _drop_hooks_guard(guards):
        # Without its hooks guard, one loaded graph serves calls with and
        # without the hooks.
        return [g.guard_type != "AUTOGRAD_SAVED_TENSORS_HOOKS" for g in guards]

    def test_a_first_call_outside_the_hooks_still_disables_them_later(self):
        compiled_fn, expected = self._save_and_load_hooked_forward(
            self._drop_hooks_guard
        )
        with torch.compiler.set_stance("fail_on_recompile"):
            self._hooked_grads(compiled_fn, under_hooks=False)
            grads = self._hooked_grads(compiled_fn, under_hooks=True)
        self.assertEqual(grads, expected)

    def test_installed_shape_guard_on_a_global_reads_the_live_module_dict(self):
        # install() roots the guards at sys.modules[...].__dict__, and a package
        # keeps every guard, so the serialized scope holds the global as a
        # FakeTensor with the traced sizes. A SHAPE_ENV lambda over that scope
        # agreed with the artifact whatever the module bound: a one-row global
        # was served the graph built for 2 <= rows. The lambda has to read the
        # same dict the C++ tree does. Fresh tensors on both arms, since the
        # loaded TENSOR_MATCH rejects the marked original.
        ctx = DiskDynamoStore()

        def fn(x):
            return x * 2 + PKG_DYN_ROWS.sum(0)

        x = torch.randn(3)
        module_dict = sys.modules[__name__].__dict__
        self.addCleanup(module_dict.__setitem__, "PKG_DYN_ROWS", PKG_DYN_ROWS)

        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend="eager", package=package)(fn)
        compiled_fn(x)
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        torch._dynamo.reset()
        package, backends = ctx.load_package(fn, self.path())
        compiled_fn = torch._dynamo.optimize(package=package)(fn)
        package.install(backends)
        with torch.compiler.set_stance("fail_on_recompile"):
            module_dict["PKG_DYN_ROWS"] = torch.randn(7, 3)
            self.assertEqual(fn(x), compiled_fn(x))

            module_dict["PKG_DYN_ROWS"] = torch.randn(1, 3)
            # The stance message dumps the whole tree, LAMBDA_GUARD line included;
            # only the failed parts follow verbose_code_parts=.
            failed_part = r"verbose_code_parts=\[\"2 <= G\['PKG_DYN_ROWS'\]"
            with self.assertRaisesRegex(RuntimeError, failed_part):
                compiled_fn(x)

    def test_install_survives_stale_cleanup_hooks(self):
        # The first compile installs its generated functions -- and, on every
        # compile, a builtins-dict global (see install_builtins_dict_in_fglobals)
        # -- into the module globals behind a CleanupHook keyed on the generated
        # code object. install() rebinds __compiled_fn/__resume_at names to fresh
        # values, but leaves the builtins-dict binding alone when it's already
        # correct, since it's the same dict object on every compile in this
        # module. Either way, a hook firing afterwards must not delete the
        # binding install() is now responsible for.
        ctx = DiskDynamoStore()

        def fn(x):
            y = x + x.shape[0]
            if y.sum() > 0:  # data-dependent branch, forces a resume function
                return y * 2
            return y

        args = (torch.randn(3, 2),)
        expected = fn(*args)

        # Other tests in this file compile functions defined in this same
        # module, so ignore what they left behind in the shared globals, and
        # hold their code objects alive so ids stay unambiguous below.
        prefixes = ("__compiled_fn", "__resume_at", "__builtins_dict__")
        scope = fn.__globals__
        preexisting = {name for name in scope if name.startswith(prefixes)}
        # Plain loops with an explicit del, rather than a walrus in a list
        # comprehension: a walrus target leaks into this method's own frame,
        # which would pin the last code object seen and defeat the gc.collect()
        # below.
        others = []
        code = None
        for ref in list(CleanupManager.instance.refs.values()):
            code = ref()
            if code is not None:
                others.append(code)
        del code
        other_ids = {id(o) for o in others}

        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend="eager", package=package)(fn)
        compiled_fn(*args)
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        # Whether the hooks fire before or after install() is left to the
        # garbage collector, so pin the code objects they are keyed on to pick
        # the losing order deterministically.
        pinned = []
        code = None
        for idx, ref in list(CleanupManager.instance.refs.items()):
            if idx in other_ids:
                continue
            code = ref()
            if code is not None:
                pinned.append(code)
        del code
        pinned_ids = {id(p) for p in pinned}
        self.assertTrue(pinned_ids)

        torch._dynamo.reset()
        package, backends = ctx.load_package(fn, self.path())
        compiled_fn = torch._dynamo.optimize(package=package)(fn)
        package.install(backends)

        installed = {name for name in scope if name.startswith(prefixes)} - preexisting
        self.assertTrue(installed)

        del pinned
        gc.collect()

        # Without this the assert below can pass without any hook ever running.
        self.assertTrue(pinned_ids - set(CleanupManager.instance.refs))
        self.assertEqual(installed - set(scope), set())
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(expected, compiled_fn(*args))

    def _save_record_package(self, ctx):
        # Inlining PkgRecord.__new__ roots guards at the ___unnamed_scope_<id>_c<n>
        # key Dynamo mints for its globals. The key embeds an id() from the
        # compiling process, so a loading process has no binding for it and every
        # call misses on a KeyError unless install() seeds it.
        def fn(x):
            record = PkgRecord(x.sin(), 2)
            return record.value * record.weight

        return self._save_unnamed_scope_package(ctx, fn)

    def _save_unnamed_scope_package(
        self, ctx, fn, *args, guard_filter_fn=default_guard_filter_fn, packaged=None
    ):
        # packaged=True asserts fn's entry was packaged (not bypassed) with one
        # guarded code; None skips the check.
        package = CompilePackage(fn)
        optimize_kwargs = {"backend": "eager", "package": package}
        if guard_filter_fn is not None:
            optimize_kwargs["guard_filter_fn"] = guard_filter_fn
        torch._dynamo.optimize(**optimize_kwargs)(fn)(*(args or (torch.randn(4),)))
        if packaged:
            entry = package._codes[fn.__code__]
            self.assertFalse(entry.bypassed)
            self.assertEqual(len(entry.guarded_codes), 1)
        names = {
            name
            for entry in package.cache_entry().codes
            for guarded in entry.guarded_codes
            for name in load_guards_state(
                guarded.guards_state
            ).output_graph.global_scope
            if name.startswith(UNNAMED_SCOPE_PREFIX)
        }
        self.assertTrue(names)
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())
        return fn, names

    def _recorded_unnamed_scope_sources(self, package):
        return {
            name: source
            for entry in package.cache_entry().codes
            for guarded in entry.guarded_codes
            for name, source in load_guards_state(
                guarded.guards_state
            ).output_graph.unnamed_scope_sources.items()
        }

    def _install_unnamed_scope_package(
        self, ctx, fn, names, *, pop_import_sources=False
    ):
        # Drop the keys the save bound, as a fresh process would not have them.
        torch._dynamo.reset()
        scope = fn.__globals__
        for name in names:
            scope.pop(name, None)
        self.addCleanup(lambda: [scope.pop(name, None) for name in names])
        package, backends = ctx.load_package(fn, self.path())
        if pop_import_sources:
            saved_imports = {
                k: scope.pop(k) for k in list(scope) if k.startswith("__import_")
            }
            if saved_imports:
                self.addCleanup(scope.update, saved_imports)
            for entry in package.cache_entry().codes:
                for guarded in entry.guarded_codes:
                    for source in load_guards_state(
                        guarded.guards_state
                    ).output_graph.unnamed_scope_sources.values():
                        while hasattr(source, "base"):
                            source = source.base
                        self.assertIsInstance(source, ImportModuleSource)
                        imported = entry.import_sources.values()
                        self.assertNotIn(source.module_name, imported)
        compiled_fn = torch._dynamo.optimize(package=package)(fn)
        package.install(backends)
        self.addCleanup(package.uninstall)
        return package, backends, compiled_fn

    def test_install_seeds_unnamed_scope_globals(self):
        ctx = DiskDynamoStore()
        fn, names = self._save_record_package(ctx)
        package, backends, compiled_fn = self._install_unnamed_scope_package(
            ctx, fn, names
        )
        scope = fn.__globals__
        for name in names:
            self.assertIs(scope[name], PkgRecord.__new__.__globals__)
        x = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), fn(x))
        package.uninstall()
        self.assertFalse(names & scope.keys())

        # A binding someone else wrote is neither replaced nor removed.
        foreign = {name: {} for name in names}
        scope.update(foreign)
        package.install(backends)
        package.uninstall()
        for name in names:
            self.assertIs(scope.pop(name), foreign[name])

    def test_install_keeps_unnamed_scope_globals_of_a_live_compile(self):
        # The live compile bound the key behind a CleanupHook keyed on its
        # generated code. install() keeps that binding, and the hook firing
        # afterwards must not delete it from under the installed guards.
        ctx = DiskDynamoStore()
        # Hold the code objects already registered, so none is collected and its
        # id reused by a code object of the compile below.
        held = [ref() for ref in list(CleanupManager.instance.refs.values())]
        before = set(CleanupManager.instance.refs)
        fn, names = self._save_record_package(ctx)
        self.addCleanup(lambda: [fn.__globals__.pop(name, None) for name in names])
        # Pin the live compile's code objects so its hooks fire after install().
        pinned = [
            ref()
            for idx, ref in list(CleanupManager.instance.refs.items())
            if idx not in before
        ]
        pinned_ids = {id(p) for p in pinned if p is not None}
        self.assertTrue(pinned_ids)

        torch._dynamo.reset()
        live = {name: fn.__globals__[name] for name in names}
        package, backends = ctx.load_package(fn, self.path())
        compiled_fn = torch._dynamo.optimize(package=package)(fn)
        package.install(backends)
        self.addCleanup(package.uninstall)
        del pinned
        gc.collect()

        self.assertFalse(pinned_ids & set(CleanupManager.instance.refs))
        for name in names:
            self.assertIs(fn.__globals__[name], live[name])
        x = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), fn(x))
        # Taken over from the hook, so nothing would drop it if uninstall() didn't.
        package.uninstall()
        self.assertFalse(names & fn.__globals__.keys())
        del held

    def test_install_binds_unnamed_scope_globals_to_the_live_namespace(self):
        # The bytecode replays log.append through the key, so binding the
        # artifact's copy of the namespace would append to the copy.
        def fn(x):
            return PKG_LOGGER.scale(x.sin())

        # Trace against an empty list, and leave it empty for a rerun.
        log = PKG_LOG_SCOPE["log"]
        log.clear()
        self.addCleanup(log.clear)
        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(ctx, fn)
        _, _, compiled_fn = self._install_unnamed_scope_package(ctx, fn, names)
        for name in names:
            self.assertIs(fn.__globals__[name], PKG_LOG_SCOPE)
        # The guards want the list as it was while tracing; the save appended.
        log.clear()
        x = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), x.sin() * 3)
        self.assertEqual(log, [1])

    def test_installed_unnamed_scope_guards_check_the_live_namespace(self):
        # EQUALS_MATCH on factor must fail once the namespace changes; checking
        # the artifact's frozen copy would keep serving x * 3.
        def fn(x):
            return PKG_SCALER.scale(x.sin())

        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(ctx, fn)
        _, _, compiled_fn = self._install_unnamed_scope_package(ctx, fn, names)
        x = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), x.sin() * 3)
        PKG_FACTOR_SCOPE["factor"] = 5
        self.addCleanup(PKG_FACTOR_SCOPE.__setitem__, "factor", 3)
        self.assertEqual(compiled_fn(x), x.sin() * 5)

    @parametrize("handlers", ["emptied", "rebound"])
    def test_install_leaves_unbound_an_unnamed_scope_whose_source_raises(
        self, handlers
    ):
        # The namespace's source is G['PKG_HANDLERS'][0].__globals__. Against an
        # emptied or rebound list it raises IndexError or TypeError, and
        # install() must skip the key rather than fail partway through, leaving
        # a call that misses.
        def fn(x):
            return PKG_HANDLERS[0](x.sin())

        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(ctx, fn)
        stale = [] if handlers == "emptied" else None
        with patch.object(sys.modules[fn.__module__], "PKG_HANDLERS", stale):
            package, _, compiled_fn = self._install_unnamed_scope_package(
                ctx, fn, names
            )
        self.assertEqual(self._recorded_unnamed_scope_sources(package).keys(), names)
        self.assertFalse(names & fn.__globals__.keys())
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(torch.randn(4))

    def test_install_binds_an_unnamed_scope_reached_through_a_set(self):
        # The namespace's source goes through Dynamo's ___set_getitem helper,
        # which a bare eval of the source's name does not have.
        def fn(x):
            for handler in PKG_HANDLER_SET:
                return handler(x.sin())

        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(ctx, fn)
        package, _, compiled_fn = self._install_unnamed_scope_package(ctx, fn, names)
        sources = self._recorded_unnamed_scope_sources(package)
        self.assertIn("___set_getitem", "".join(s.name for s in sources.values()))
        for name in names:
            self.assertIs(fn.__globals__[name], PKG_HANDLER_SCOPE)
        x = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), x.sin() * 3)

    def test_install_binds_an_unnamed_scope_reached_through_builtins(self):
        # The namespace's source is rooted at the builtins dict key, which a
        # fresh process does not have either, so install() binds that first.
        builtins.pkg_builtin_scale = PKG_HANDLER_SCOPE["scale"]
        self.addCleanup(delattr, builtins, "pkg_builtin_scale")

        def fn(x):
            return pkg_builtin_scale(x.sin())  # noqa: F821

        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(ctx, fn)
        builtins_keys = {
            name for name in fn.__globals__ if name.startswith("__builtins_dict__")
        }
        self.assertTrue(builtins_keys)
        package, _, compiled_fn = self._install_unnamed_scope_package(
            ctx, fn, names | builtins_keys
        )
        sources = self._recorded_unnamed_scope_sources(package)
        self.assertIn("__builtins_dict__", "".join(s.name for s in sources.values()))
        for name in names:
            self.assertIs(fn.__globals__[name], PKG_HANDLER_SCOPE)
        x = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(x), x.sin() * 3)

    def test_install_leaves_unbound_an_unnamed_scope_reached_through_a_local(self):
        # The namespace is found through the frame's argument, which install()
        # does not have, so the key stays unbound and the call misses.
        def fn(scaler, x):
            return scaler.scale(x.sin())

        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(
            ctx, fn, PKG_SCALER, torch.randn(4)
        )
        package, _, compiled_fn = self._install_unnamed_scope_package(ctx, fn, names)
        self.assertFalse(self._recorded_unnamed_scope_sources(package))
        self.assertFalse(names & fn.__globals__.keys())
        x = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(PKG_SCALER, x)
        self.assertEqual(compiled_fn(PKG_SCALER, x), x.sin() * 3)

    @parametrize(
        "fn,record_cls,extra_args",
        [subtest(args, name=name) for name, args in _PKG_NON_GLOBAL_NT_CASES],
    )
    def test_install_seeds_unnamed_scope_for_non_global_namedtuple(
        self, fn, record_cls, extra_args
    ):
        # NamedTuple classes reached via a local argument, attribute, or closure
        # record an ImportModuleSource-rooted source to cls.__new__.__globals__,
        # so install() imports the module and seeds the ___unnamed_scope_* key.
        ctx = DiskDynamoStore()
        x = torch.randn(4)
        fn, names = self._save_unnamed_scope_package(ctx, fn, *extra_args, x)
        package, _, compiled_fn = self._install_unnamed_scope_package(
            ctx, fn, names, pop_import_sources=True
        )
        sources = self._recorded_unnamed_scope_sources(package)
        self.assertEqual(sources.keys(), names)
        for name in names:
            self.assertIs(fn.__globals__[name], record_cls.__new__.__globals__)
        x2 = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(*extra_args, x2), fn(*extra_args, x2))
        package.uninstall()
        self.assertFalse(names & fn.__globals__.keys())

    @torch._dynamo.config.patch(caching_precompile=True, strict_precompile=False)
    @parametrize(
        "fn,record_cls,extra_args",
        [
            subtest((_pkg_nt_global_fn, PkgRecord, ()), name="global"),
            *(subtest(args, name=name) for name, args in _PKG_NON_GLOBAL_NT_CASES),
        ],
    )
    def test_caching_precompile_namedtuple_constructors(
        self, fn, record_cls, extra_args
    ):
        # Under caching_precompile=True, CLOSURE_MATCH on namedtuple's
        # exec-built __new__ is rewritten to FUNCTION_CODE_MATCH rather than
        # bypassing packaging, so reloading hits the cache without recompiling.
        ctx = DiskDynamoStore()
        x = torch.randn(4)
        fn, names = self._save_unnamed_scope_package(
            ctx, fn, *extra_args, x, guard_filter_fn=None, packaged=True
        )
        # The global case records a source rooted at the class's global instead.
        package, _, compiled_fn = self._install_unnamed_scope_package(
            ctx, fn, names, pop_import_sources=fn is not _pkg_nt_global_fn
        )
        for name in names:
            self.assertIs(fn.__globals__[name], record_cls.__new__.__globals__)
        x2 = torch.randn(4)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(*extra_args, x2), fn(*extra_args, x2))
        package.uninstall()
        self.assertFalse(names & fn.__globals__.keys())

    def test_caching_precompile_namedtuple_in_main_script(self):
        # A script's namedtuple lives in __main__, which has no __spec__. Saving
        # and reloading in one process (the #204094 repro) and in a fresh run of
        # the same script must hit; a script whose __main__ lacks the class must
        # recompile instead of failing to load the package.
        script = """
import sys
from collections import namedtuple

import torch
from torch._dynamo.precompile_context import PrecompileContext

mode = sys.argv[1]
Point = namedtuple("Point", ["x"])
cls = Point
if mode == "missing":
    del Point
    cls = namedtuple("Point", ["x"])


def fn(cls, t):
    return t + cls(1).x


t = torch.ones(1)
with torch._dynamo.config.patch(caching_precompile=True):
    if mode == "save":
        torch.compile(fn)(cls, t)
        PrecompileContext.save_to_dynamo_cache()
        torch._dynamo.reset()
    stance = "default" if mode == "missing" else "fail_on_recompile"
    with torch.compiler.set_stance(stance):
        out = torch.compile(fn)(cls, t)
print(out.item(), torch._dynamo.utils.counters["frames"]["total"])
"""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "nt_script.py")
            with open(path, "w") as f:
                f.write(script)
            env = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": os.path.join(d, "cache")}
            results = {}
            for mode in ("save", "load", "missing"):
                out = subprocess.run(
                    [sys.executable, "-bb", path, mode],
                    cwd=d,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                self.assertEqual(out.returncode, 0, out.stderr)
                if mode == "missing":
                    self.assertNotIn("Failed to load entry from dynamo", out.stderr)
                results[mode] = out.stdout.split()
        self.assertEqual(results["save"], ["2.0", "1"])
        self.assertEqual(results["load"], ["2.0", "0"])
        self.assertEqual(results["missing"], ["2.0", "1"])

    @parametrize("case", ["locals_namedtuple", "locals_typing", "specless_module"])
    def test_non_importable_namedtuple_leaves_unnamed_scope_unbound(self, case):
        # A loading process cannot import these classes by name, so no
        # import-rooted source is recorded and the key stays unbound rather
        # than failing install().
        if case == "locals_namedtuple":
            # __module__ is this module, but no module-level name reaches it.
            record_cls = collections.namedtuple("PkgLocalRecord", ("value", "weight"))
        elif case == "locals_typing":

            class PkgLocalTypingRecord(typing.NamedTuple):
                value: typing.Any
                weight: int

            record_cls = PkgLocalTypingRecord
        else:
            # Resolves by name in this process, but the import system never
            # loaded the module (no __spec__), so a fresh process cannot.
            mod_name = "_pkg_nt_specless_module"
            mod = types.ModuleType(mod_name)
            record_cls = collections.namedtuple(
                "PkgSpeclessRecord", ("value", "weight"), module=mod_name
            )
            mod.PkgSpeclessRecord = record_cls
            sys.modules[mod_name] = mod
            self.addCleanup(sys.modules.pop, mod_name, None)

        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(
            ctx, _pkg_nt_local_arg_fn, record_cls, torch.randn(4)
        )
        package, _, compiled_fn = self._install_unnamed_scope_package(
            ctx, fn, names, pop_import_sources=True
        )
        self.assertFalse(self._recorded_unnamed_scope_sources(package))
        self.assertFalse(names & fn.__globals__.keys())
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(record_cls, torch.randn(4))

    @torch._dynamo.config.patch(caching_precompile=True, strict_precompile=False)
    def test_caching_precompile_keeps_namedtuple_classes_apart(self):
        self.assertIsNot(PkgRecordTwin, PkgRecord)
        self.assertEqual(PkgRecordTwin.__new__.__code__, PkgRecord.__new__.__code__)
        x = torch.randn(4)

        # Warm: the graph traced for PkgRecord is not reused for its twin.
        compiled_fn = torch._dynamo.optimize(backend="eager")(_pkg_nt_local_arg_fn)
        compiled_fn(PkgRecord, x)
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(PkgRecordTwin, x)

        # Reverse warm order: PkgRecordTwin (non-identifiable) before PkgRecord.
        torch._dynamo.reset()
        compiled_fn = torch._dynamo.optimize(backend="eager")(_pkg_nt_local_arg_fn)
        compiled_fn(PkgRecordTwin, x)
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(PkgRecord, x)

        # Cold: nor is the reloaded one.
        torch._dynamo.reset()
        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(
            ctx,
            _pkg_nt_local_arg_fn,
            PkgRecord,
            x,
            guard_filter_fn=None,
            packaged=True,
        )
        _, _, compiled_fn = self._install_unnamed_scope_package(
            ctx, fn, names, pop_import_sources=True
        )
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(PkgRecord, x), fn(PkgRecord, x))
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(PkgRecordTwin, x)

    @parametrize("strict_precompile", (False, True))
    @parametrize(
        "fn",
        [
            _pkg_nt_id_fn,
            _pkg_nt_hash_fn,
            _pkg_nt_tuple_hash_fn,
            _pkg_nt_frozenset_hash_fn,
            _pkg_nt_method_hash_fn,
            _pkg_nt_user_hash_fn,
        ],
        name_fn=lambda f: f.__name__,
    )
    def test_namedtuple_class_id_and_hash_bypass_package(self, fn, strict_precompile):
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(fn)
        x = torch.randn(4)
        with torch._dynamo.config.patch(strict_precompile=strict_precompile):
            if strict_precompile:
                with self.assertRaisesRegex(PackageError, "process-local"):
                    compiled_fn(PkgRecord, x)
            else:
                self.assertEqual(compiled_fn(PkgRecord, x), fn(PkgRecord, x))
                self.assertTrue(package._codes[fn.__code__].bypassed)

    @parametrize("where", ["nested", "main"])
    def test_reload_hits_with_a_namedtuple_instance(self, where):
        if where == "nested":
            cls = PkgOuter.Inner
        else:
            name = "PkgMainRecord"
            cls = collections.namedtuple(name, ("value", "weight"), module="__main__")
            patcher = patch.object(sys.modules["__main__"], name, cls, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

        fn = _pkg_nt_instance_fn
        ctx = DiskDynamoStore()
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(fn)
        compiled_fn(cls(torch.randn(4), 2))
        self.assertFalse(package._codes[fn.__code__].bypassed)
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        torch._dynamo.reset()
        package, backends = ctx.load_package(fn, self.path())
        compiled_fn = torch._dynamo.optimize(package=package)(fn)
        package.install(backends)
        self.addCleanup(package.uninstall)
        record = cls(torch.randn(4), 2)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(record), fn(record))

    @torch._dynamo.config.patch(strict_precompile=False)
    @parametrize("fn", [_pkg_nt_dict_fn, _pkg_nt_set_fn], name_fn=lambda f: f.__name__)
    def test_namedtuple_class_container_lookup_stays_packaged(self, fn):
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(fn)
        x = torch.randn(4)
        self.assertEqual(compiled_fn(PkgRecord, x), fn(PkgRecord, x))
        entry = package._codes[fn.__code__]
        self.assertFalse(entry.bypassed)
        self.assertEqual(len(entry.guarded_codes), 1)

    @torch._dynamo.config.patch(strict_precompile=False)
    def test_frozenset_hash_does_not_rerun_user_hash_or_fail_on_lazy_key(self):
        from typing import NamedTuple

        calls = [0]

        class CountingNT(NamedTuple):
            x: int

            def __hash__(self):
                calls[0] += 1
                return tuple.__hash__(self)

        def hash_nt_frozenset(t):
            fs = frozenset({CountingNT(1)})
            h1 = hash(fs)
            h2 = hash(fs)
            return t + calls[0] + (0 if h1 == h2 else 1)

        with torch._dynamo.config.patch(caching_precompile=True):
            compiled = torch.compile(hash_nt_frozenset, backend="eager", fullgraph=True)
            out = compiled(torch.zeros(1))
        self.assertEqual(out.item(), 1.0)
        self.assertEqual(calls[0], 1)

        class Obj:
            pass

        def hash_dict_frozenset(d, t):
            fs = frozenset(d)
            return t + (1 if hash(fs) != 0 else 0)

        d = {Obj.__subclasses__: 1}
        with torch._dynamo.config.patch(caching_precompile=True):
            compiled_d = torch.compile(
                hash_dict_frozenset, backend="eager", fullgraph=True
            )
            self.assertEqual(
                compiled_d(d, torch.zeros(1)), hash_dict_frozenset(d, torch.zeros(1))
            )

    def test_namedtuple_subclass_custom_new_precompile_cache_hit(self):
        from typing import NamedTuple

        class BaseNT(NamedTuple):
            x: torch.Tensor

        class SubNT(BaseNT):
            def __new__(cls, x):
                return super().__new__(cls, x)

        mod = types.ModuleType("_pkg_nt_sub_mod")
        mod.__spec__ = importlib.util.spec_from_loader(mod.__name__, loader=None)
        mod.SubNT = SubNT
        mod.BaseNT = BaseNT
        SubNT.__module__ = mod.__name__
        SubNT.__qualname__ = "SubNT"
        BaseNT.__module__ = mod.__name__
        BaseNT.__qualname__ = "BaseNT"
        sys.modules[mod.__name__] = mod
        self.addCleanup(sys.modules.pop, mod.__name__, None)

        def fn(cls, x):
            return cls(x + 1).x

        x = torch.randn(4)
        ctx = DiskDynamoStore()
        saved_fn, names = self._save_unnamed_scope_package(
            ctx, fn, SubNT, x, guard_filter_fn=None, packaged=True
        )
        self.assertTrue(names)
        _, _, reloaded_fn = self._install_unnamed_scope_package(
            ctx, saved_fn, names, pop_import_sources=True
        )
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(reloaded_fn(SubNT, x), fn(SubNT, x))

    def test_import_module_source_on_an_unavailable_module(self):
        source = ImportModuleSource("_pkg_nt_no_such_module")
        cache, errors = {}, []

        def on_error(failed_source, value, error):
            errors.append((failed_source, value, type(error)))

        with self.assertRaisesRegex(ModuleNotFoundError, "_pkg_nt_no_such_module"):
            source.get_value({}, {}, cache, on_error=on_error)
        self.assertEqual(errors, [(source, None, ModuleNotFoundError)])
        self.assertFalse(cache)

    @parametrize("kind", ["namedtuple", "plain_class"])
    def test_install_skips_only_the_variant_with_a_missing_module(self, kind):
        mod_name = "_pkg_nt_gone_module"
        mod = types.ModuleType(mod_name)
        mod.__spec__ = importlib.util.spec_from_loader(mod_name, loader=None)
        if kind == "namedtuple":
            gone_cls = collections.namedtuple("PkgGone", ("x",), module=mod_name)
            kept_cls = PkgRecord
        else:
            gone_cls = type("PkgGone", (), {"__module__": mod_name})
            kept_cls = PkgScaler
        mod.PkgGone = gone_cls
        sys.modules[mod_name] = mod
        self.addCleanup(sys.modules.pop, mod_name, None)

        fn = _pkg_class_name_fn
        x = torch.randn(4)
        ctx = DiskDynamoStore()
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(fn)
        compiled_fn(gone_cls, x)
        compiled_fn(kept_cls, x)
        self.assertEqual(len(package._codes[fn.__code__].guarded_codes), 2)
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        del sys.modules[mod_name]
        torch._dynamo.reset()
        package, backends = ctx.load_package(fn, self.path())
        compiled_fn = torch._dynamo.optimize(package=package)(fn)
        self.addCleanup(package.uninstall)
        error = (
            _NamedTupleGuardClassUnavailable
            if kind == "namedtuple"
            else ModuleNotFoundError
        )
        with self.assertRaisesRegex(error, mod_name):
            package.install(backends)
        package.install(backends, skip_missing_guard_modules=True)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled_fn(kept_cls, x), fn(kept_cls, x))
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(gone_cls, x)

    def test_install_skips_rebuilt_namedtuple_missing_custom_member(self):
        fn = _pkg_nt_scale_fn
        scaled_cls = PkgScaledOuter.Scaled
        x = torch.randn(4)
        ctx = DiskDynamoStore()
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(fn)
        compiled_fn(scaled_cls, x)
        compiled_fn(PkgRecord, x)
        self.assertEqual(len(package._codes[fn.__code__].guarded_codes), 2)
        for backend_id, backend in package.cached_backends.items():
            ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        # The rebuilt class has the fields of Scaled but not SCALE.
        with patch.object(PkgScaledOuter, "Scaled", None):
            torch._dynamo.reset()
            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(package=package)(fn)
            self.addCleanup(package.uninstall)
            with self.assertRaisesRegex(AttributeError, "SCALE"):
                package.install(backends, skip_missing_guard_modules=False)
            package.install(backends, skip_missing_guard_modules=True)
            with torch.compiler.set_stance("fail_on_recompile"):
                self.assertEqual(compiled_fn(PkgRecord, x), fn(PkgRecord, x))

    def test_namedtuple_lookup_does_not_call_module_getattr(self):
        mod_name = "_pkg_nt_getattr_module"
        mod = types.ModuleType(mod_name)
        mod.__spec__ = importlib.util.spec_from_loader(mod_name, loader=None)
        record_cls = collections.namedtuple(
            "PkgLazyRecord", ("value", "weight"), module=mod_name
        )
        requested = []

        def module_getattr(name):
            requested.append(name)
            if name == "PkgLazyRecord":
                return record_cls
            raise AttributeError(name)

        mod.__getattr__ = module_getattr
        sys.modules[mod_name] = mod
        self.addCleanup(sys.modules.pop, mod_name, None)

        lookup = InliningInstructionTranslator._unnamed_scope_source_from_new_cls
        results = []

        # Check only the lookup: guard pickling also runs during compile and
        # may call the module __getattr__.
        def checked_lookup(tx):
            before = len(requested)
            results.append(lookup(tx))
            self.assertEqual(requested[before:], [])
            return results[-1]

        package = CompilePackage(_pkg_nt_local_arg_fn)
        compiled_fn = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(_pkg_nt_local_arg_fn)
        with patch.object(
            InliningInstructionTranslator,
            "_unnamed_scope_source_from_new_cls",
            autospec=True,
            side_effect=checked_lookup,
        ):
            compiled_fn(record_cls, torch.randn(4))
        self.assertTrue(results)
        self.assertEqual(results, [None] * len(results))
        (guarded,) = package.cache_entry().codes[0].guarded_codes
        scope = load_guards_state(guarded.guards_state).output_graph.global_scope
        self.assertTrue(any(name.startswith(UNNAMED_SCOPE_PREFIX) for name in scope))
        self.assertFalse(self._recorded_unnamed_scope_sources(package))

    def test_namedtuple_lookup_does_not_run_a_new_descriptor(self):
        pkg_recording_new.owners.clear()
        scope = {"VAL": 5}
        exec("def helper(cls, x):\n    return x + VAL\n", scope)

        def fn(cls, x, helper):
            _ = cls.__name__  # realize cls before inlining helper
            return helper(cls, x)

        lookup = InliningInstructionTranslator._unnamed_scope_source_from_new_cls
        results = []

        def checked_lookup(tx):
            before = len(pkg_recording_new.owners)
            result = lookup(tx)
            results.append(result)
            self.assertEqual(pkg_recording_new.owners[before:], [])
            return result

        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            backend="eager", package=package, guard_filter_fn=default_guard_filter_fn
        )(fn)
        x = torch.ones(1)
        with patch.object(
            InliningInstructionTranslator,
            "_unnamed_scope_source_from_new_cls",
            autospec=True,
            side_effect=checked_lookup,
        ):
            out = compiled_fn(PkgDescriptorRecord, x, scope["helper"])
        self.assertEqual(out, fn(PkgDescriptorRecord, x, scope["helper"]))
        self.assertTrue(results)
        self.assertEqual(results, [None] * len(results))
        self.assertEqual(pkg_recording_new.owners, [])

    def test_install_records_no_source_rooted_at_an_unnamed_scope_key(self):
        # scale is reached through the frame's argument and helper through
        # G[<key>]['helpers'][0]. Recording the latter would bind the key through
        # itself, so neither is recorded and the key stays unbound.
        def fn(scaler, x):
            return scaler.scale(x.sin())

        ctx = DiskDynamoStore()
        fn, names = self._save_unnamed_scope_package(
            ctx, fn, PkgChainScaler(), torch.randn(4)
        )
        package, _, compiled_fn = self._install_unnamed_scope_package(ctx, fn, names)
        self.assertFalse(self._recorded_unnamed_scope_sources(package))
        self.assertFalse(names & fn.__globals__.keys())
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                compiled_fn(PkgChainScaler(), torch.randn(4))

    def test_uninstall_keeps_a_global_it_did_not_bind(self):
        # An aot_compile load seeds the __import_* aliases its kept guards are
        # rooted at into the live module scope those guards then hold BY
        # REFERENCE, and leaves an already-bound name alone. A package that
        # installs the same alias afterwards did not create the binding:
        # deleting it on uninstall() breaks the loaded artifact's guards for
        # good, since nothing re-seeds them.
        alias = "__import_torch_dot_nn_dot_modules_dot_module"
        module_name = "torch.test_package_alias_helper"
        # Calling through nn.Module.__call__ is what roots a kept guard at the
        # alias. The module lives in a file so that re-importing it gives a
        # scope with none of the names a load has to seed.
        source = """
import torch



class Child(torch.nn.Module):
    def forward(self, x):
        return x.sin()


CHILD = Child()


def fn(x):
    return CHILD(x)
"""

        def guard_filter_fn(guards):
            # Keep the global guards, which is what puts the alias in the
            # artifact, minus the types the serializer rejects.
            unsupported = CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
            return [
                guard.guard_type not in unsupported
                and not any(d in unsupported for d in guard.derived_guard_types)
                for guard in guards
            ]

        ctx = DiskDynamoStore()
        self.addCleanup(sys.modules.pop, module_name, None)
        with tempfile.TemporaryDirectory() as tmp_dir:
            helper_path = os.path.join(tmp_dir, "package_alias_helper.py")
            with open(helper_path, "w") as f:
                f.write(source)
            module = import_from_path(module_name, helper_path)
            args = (torch.randn(3),)
            expected = module.fn(*args)

            aot_path = os.path.join(tmp_dir, "aot_fn.pt")
            torch.compile(
                module.fn,
                fullgraph=True,
                backend="eager",
                options={"guard_filter_fn": guard_filter_fn},
            ).aot_compile((args, {})).save_compiled_function(aot_path)

            torch._dynamo.reset()
            package = CompilePackage(module.fn)
            compiled_fn = torch._dynamo.optimize(
                backend="eager", package=package, guard_filter_fn=guard_filter_fn
            )(module.fn)
            compiled_fn(*args)
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)
            ctx.save_package(package, self.path())

            torch._dynamo.reset()
            # A fresh import, as the loading process would see the module: the
            # alias is unbound there until the load seeds it.
            module = import_from_path(module_name, helper_path)
            scope = vars(module)
            self.assertNotIn(alias, set(scope))
            with open(aot_path, "rb") as f:
                loaded = torch.compiler.load_compiled_function(f, f_globals=scope)
            self.assertIn(alias, set(scope))

            package, backends = ctx.load_package(module.fn, self.path())
            # Not a vacuous test: install() really does write this alias.
            installs_alias = any(
                alias in entry.import_sources for entry in package._codes.values()
            )
            self.assertTrue(installs_alias)
            # The gate is scoped to the aliases: the backend ids go through
            # the default record_only_if_new=False, so they are recorded and
            # removed however the module scope looked beforehand.
            backend_ids = set(backends)
            self.assertTrue(backend_ids)
            self.assertEqual(backend_ids & set(scope), set())
            package.install(backends)
            self.assertIn(alias, set(scope))
            self.assertTrue(backend_ids <= set(scope))
            package.uninstall()
            self.assertIn(alias, set(scope))
            self.assertEqual(backend_ids & set(scope), set())
            self.assertEqual(loaded(*args), expected)

            # The other arm of the record, which needs a scope where the alias
            # is still unbound when install() runs: another fresh import gives
            # one, and there the package IS the first binder, so uninstall()
            # takes the alias back out.
            module = import_from_path(module_name, helper_path)
            unseeded_scope = vars(module)
            self.assertNotIn(alias, set(unseeded_scope))
            package, backends = ctx.load_package(module.fn, self.path())
            package.install(backends)
            self.assertIn(alias, set(unseeded_scope))
            package.uninstall()
            self.assertNotIn(alias, set(unseeded_scope))

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_bound_method_name_guard_survives_func_reached_first(self):
        # Regression: a guard on a bound method's __name__ where the method's
        # __func__ is ALSO reachable (self.other) and inserted first, so the
        # pickle memoizes the fqn-mismatched function as _Missing before it
        # reaches the method. Seeding the method's __func__ into
        # guard_tree_values makes the save order-independent; without it the
        # method's __func__ loads back as _Missing and the __name__ guard
        # AttributeErrors at torch.compile() wrap time in the reloading process.
        mod = BoundMethodNameGuardModule()
        keys = list(mod.__dict__)
        self.assertLess(keys.index("other"), keys.index("cb"))
        x = torch.randn(3)
        expected = mod(x)
        self.assertEqual(torch.compile(mod)(x), expected)  # noqa: UNSPECIFIED_BACKEND
        (entry,) = PrecompileContext.save_to_dynamo_cache()["dynamo"]
        self.assertEqual(len(entry["backend_ids"]), 1)
        torch._dynamo.reset()
        PrecompileContext.clear()
        compiled = torch.compile(mod)  # noqa: UNSPECIFIED_BACKEND
        code = BoundMethodNameGuardModule.forward.__code__
        self.assertEqual(len(_debug_get_precompile_entries(code)), 1)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled(x), expected)
            # The reloaded guard really reads __name__ off the rebuilt function.
            _bound_method_guard_wrapper.__name__ = "renamed"
            try:
                with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                    compiled(x)
            finally:
                _bound_method_guard_wrapper.__name__ = "_bound_method_guard_target"

    @torch._dynamo.config.patch(caching_precompile=True, strict_precompile=False)
    def test_unserializable_guard_bypasses_the_package(self):
        # A guarded value that cannot be pickled is a package bypass, not a
        # compile failure: the frame still compiles and runs, and its entry is
        # saved bypassed with no backend, so nothing is installed on reload.
        def fn(x, cfg=UnpicklableConfig()):
            if cfg.scale == 2.0:
                x = x + 1
            return x.sin()

        x = torch.randn(3)
        expected = fn(x)
        with self.assertLogs("torch._dynamo", level="WARNING") as logs:
            self.assertEqual(torch.compile(fn)(x), expected)  # noqa: UNSPECIFIED_BACKEND
        self.assertTrue(any("config cannot pickle" in line for line in logs.output))
        (entry,) = PrecompileContext.save_to_dynamo_cache()["dynamo"]
        self.assertEqual(entry["backend_ids"], [])
        torch._dynamo.reset()
        PrecompileContext.clear()
        # Wrapping is what reloads the cache; the bypassed entry installs nothing.
        compiled = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(len(_debug_get_precompile_entries(fn.__code__)), 0)
        with self.assertLogs("torch._dynamo", level="WARNING") as logs:
            self.assertEqual(compiled(x), expected)
        self.assertTrue(any("config cannot pickle" in line for line in logs.output))

    def test_import_alias_is_not_bound_to_a_non_module_import(self):
        # sys.modules accepts any object and __import__ hands it back verbatim.
        # IMPORT_NAME rejects it before import_source binds the alias, so the
        # traced globals never hold the non-module, and a later trace after a
        # real module has replaced the entry binds the alias to that module
        # rather than tracing it through a slot still holding the non-module.
        name = "torch_test_package_import_alias_non_module"
        alias = f"__import_{name}"
        module = types.ModuleType(name)
        module.VALUE = 1
        args = (torch.randn(3, 2),)

        def fn(x):
            import torch_test_package_import_alias_non_module as taken

            return x + taken.VALUE

        try:
            sys.modules[name] = object()
            with self.assertRaisesRegex(Unsupported, "Bad import result"):
                torch.compile(fn, backend="eager", fullgraph=True)(*args)
            self.assertNotIn(alias, fn.__globals__)
            torch._dynamo.reset()
            sys.modules[name] = module
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(fn(*args), compiled(*args))
            self.assertIs(fn.__globals__[alias], module)
        finally:
            sys.modules.pop(name, None)
            fn.__globals__.pop(alias, None)
            # The memo outlives the sys.modules entry: a same-process rerun would
            # otherwise resolve this run's module from it.
            _import_module.cache_clear()
            torch._dynamo.reset()

    @torch._dynamo.config.patch(caching_precompile=True)
    def test_a_poisoned_entry_is_reset_on_load_instead_of_growing(self):
        # A resume frame whose backend artifact is missing at save time is
        # written bypassed. install() skips it and the frame is traced fresh;
        # that compile used to append its guarded code to the stale one and
        # re-register the missing backend id, so every reload/save cycle
        # re-poisoned the entry and grew it. Loading a bypassed entry now drops
        # its stale codes and ids: the entry stops growing and the next save is
        # installable, so the third process hits without a recompile.
        def fn(x):
            y = x.sin()
            torch._dynamo.graph_break()
            return x.sin() + y

        x = torch.randn(3, 2)
        expected = torch.compile(fn)(x)  # noqa: UNSPECIFIED_BACKEND
        dynamo_entry = next(iter(PrecompileContext._dynamo_cache_entries.values()))
        for code in dynamo_entry.codes:
            if any("resume" in name for name in code.function_names):
                (backend,) = code.backend_ids
                del PrecompileContext._backend_artifacts_by_key[backend]
        self._save_and_reload(expected_backends=1, expected_dynamo=1)

        def resume_of(entry):
            (code,) = [
                c for c in entry.codes if any("resume" in n for n in c.function_names)
            ]
            return code

        def resume_entry():
            return resume_of(DynamoCache.load(fn).dynamo)

        self.assertTrue(resume_entry().bypassed)
        self.assertEqual(len(resume_entry().guarded_codes), 1)
        # Loading resets the package's copy, not the caller's entry.
        loaded = DynamoCache.load(fn).dynamo
        package = CompilePackage(fn, dynamo=loaded)
        self.assertEqual(len(resume_of(loaded).guarded_codes), 1)
        reset = resume_of(package.cache_entry())
        self.assertEqual(reset.guarded_codes, [])
        self.assertEqual(reset.backend_ids, [])
        # The containers the fresh compile writes to are detached as well.
        self.assertIsNot(reset.import_sources, resume_of(loaded).import_sources)
        self.assertIsNot(reset.function_names, resume_of(loaded).function_names)
        self.assertEqual(torch.compile(fn)(x), expected)  # noqa: UNSPECIFIED_BACKEND
        self._save_and_reload(expected_backends=2, expected_dynamo=1)
        # One guarded code and one backend id, not two of each; and installable:
        # the third process compiles nothing (FRAME_COUNTER also advances for
        # installed entries, so count actual compiles).
        self.assertFalse(resume_entry().bypassed)
        self.assertEqual(len(resume_entry().guarded_codes), 1)
        self.assertEqual(len(resume_entry().backend_ids), 1)
        compiles = torch._dynamo.utils.counters["frames"]["total"]
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(torch.compile(fn)(x), expected)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], compiles)

    def _serve_from_a_fresh_import(self, fn_name, sources):
        # sources maps module names to source code. The last module has the function.
        ctx = DiskDynamoStore()
        with tempfile.TemporaryDirectory() as tmp_dir:

            def import_fn():
                for module_name, source in sources.items():
                    helper_path = os.path.join(tmp_dir, f"{module_name}.py")
                    with open(helper_path, "w") as f:
                        f.write(source)
                    self.addCleanup(sys.modules.pop, module_name, None)
                    module = import_from_path(module_name, helper_path)
                return getattr(module, fn_name)

            fn = import_fn()
            x = torch.randn(3)
            expected = fn(x)
            package = CompilePackage(fn)
            compiled_fn = torch._dynamo.optimize("eager", package=package)(fn)
            self.assertEqual(compiled_fn(x), expected)
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)
            ctx.save_package(package, self.path())

            torch._dynamo.reset()
            # A fresh import, as the loading process would see the module.
            fn = import_fn()
            with torch.compiler.set_stance("fail_on_recompile"):
                package, backends = ctx.load_package(fn, self.path())
                compiled_fn = torch._dynamo.optimize(package=package)(fn)
                package.install(backends)
                self.assertEqual(compiled_fn(x), expected)

    @parametrize("fn_name", ("range_iterator", "itertools_count"))
    def test_an_iterator_rebuilt_at_a_graph_break_is_served(self, fn_name):
        # Rebuilding the iterator calls a builtin or a module attribute, loaded
        # through a global the loading process has to bind as well.
        sources = {"torch.test_package_graph_break_helper": PKG_GRAPH_BREAK_MODULE}
        self._serve_from_a_fresh_import(fn_name, sources)

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_same_code_after_a_graph_break_in_two_modules(self):
        # The code after the break is the same in both modules. The package still has
        # to tell the two resume functions apart.
        step = """
import torch

def step(x):
    x = x {} 1
    torch._dynamo.graph_break()
    return x * 2
"""
        fn = """
from _resume_mod_a import step as step_a

def fn(x):
    return step(step_a(x))
"""
        sources = {
            "_resume_mod_a": step.format("+"),
            "_resume_mod_b": step.format("-") + fn,
        }
        self._serve_from_a_fresh_import("fn", sources)

    def test_file_change(self):
        ctx = DiskDynamoStore()

        mock_module_add_original = """
def add(x, y):
    return x + y
"""

        mock_module_add_modified = """
def add(x, y):
    return x - y
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_module_add_original_path = os.path.join(
                tmp_dir, "mock_module_add_original.py"
            )
            mock_module_add_modified_path = os.path.join(
                tmp_dir, "mock_module_add_modified.py"
            )
            with open(mock_module_add_original_path, "w") as f:
                f.write(mock_module_add_original)
            with open(mock_module_add_modified_path, "w") as f:
                f.write(mock_module_add_modified)

            module = import_from_path(
                "torch.test_package_helper",
                mock_module_add_original_path,
            )

            def fn(x):
                return module.add(x, 1)

            args = (torch.randn(3, 2),)

            def guard_filter_fn(guards):
                return [
                    guard.guard_type
                    not in ("CLOSURE_MATCH", "FUNCTION_MATCH", "MODULE_MATCH")
                    for guard in guards
                ]

            # Saving
            package = CompilePackage(fn)
            compiled_fn = torch._dynamo.optimize(
                backend="eager", package=package, guard_filter_fn=guard_filter_fn
            )(fn)
            compiled_fn(*args)
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)
            ctx.save_package(package, self.path())

            module = import_from_path(
                "torch.test_package_helper",
                mock_module_add_modified_path,
            )
            with self.assertRaisesRegex(RuntimeError, "Source code changes detected"):
                ctx.load_package(fn, self.path())

            module = import_from_path(
                "torch.test_package_helper",
                mock_module_add_original_path,
            )
            ctx.load_package(fn, self.path())

    @parametrize("backend", ("eager", "inductor"))
    def test_reset_clears_installed_package(self, backend):
        # Regression test for https://github.com/pytorch/pytorch/issues/190664.
        # package.install() must register target_code in input_codes so that
        # torch._dynamo.reset() clears precompile entries on the installed code.
        from torch._C._dynamo.eval_frame import _debug_get_precompile_entries

        ctx = DiskDynamoStore()

        def fn(x):
            return x.sin() + x.cos()

        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend=backend, package=package)(fn)
        compiled_fn(torch.randn(3, 2))
        if backend == "eager":
            for backend_id, bknd in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, bknd)
        ctx.save_package(package, self.path())

        torch._dynamo.reset()
        package, backends = ctx.load_package(fn, self.path())
        package.install(backends)
        self.assertGreater(len(_debug_get_precompile_entries(fn.__code__)), 0)

        torch._dynamo.reset()
        self.assertEqual(len(_debug_get_precompile_entries(fn.__code__)), 0)

    def test_import_source_unpickle_without_trace(self):
        # Deserializing an ImportSource happens at torch.compile() time with no
        # active TracingContext (e.g. precompile warm-load). Reconstructing the
        # source must not install a guard (which would require a tracing
        # context), so the round-trip must not raise.
        import pickle

        from torch._dynamo.source import ImportSource

        source = ImportSource("torch")
        reloaded = pickle.loads(pickle.dumps(source))
        self.assertEqual(reloaded, source)

    def test_imported_module_attribute_mutation(self):
        name = "torch_test_package_imported_module_attribute_mutation"
        alias = f"__import_{name}"
        module = types.ModuleType(name)
        module.VALUE = 1

        def fn(x):
            import torch_test_package_imported_module_attribute_mutation as imported

            imported.VALUE = 42
            return x + imported.VALUE

        try:
            sys.modules[name] = module
            x = torch.randn(3, 2)
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            result = compiled(x)
            self.assertEqual(result, x + 42)
            self.assertEqual(module.VALUE, 42)

            module.VALUE = 1
            with torch.compiler.set_stance("fail_on_recompile"):
                result = compiled(x)
            self.assertEqual(result, x + 42)
            self.assertEqual(module.VALUE, 42)
        finally:
            sys.modules.pop(name, None)
            fn.__globals__.pop(alias, None)
            _import_module.cache_clear()
            torch._dynamo.reset()

    @parametrize("fullgraph", [False, True])
    def test_imported_replacement_module_attribute_mutation(self, fullgraph):
        name = "torch_test_package_imported_replacement_module"
        alias = f"__import_{name}"
        old = types.ModuleType(name)
        old.VALUE = 1
        replacement = types.ModuleType(name)
        replacement.VALUE = 10
        newest = types.ModuleType(name)
        newest.VALUE = 20

        def warm(x):
            import torch_test_package_imported_replacement_module as imported

            return x + imported.VALUE

        def fn(x, offset):
            import torch_test_package_imported_replacement_module as imported

            imported.VALUE += 1
            return x + imported.VALUE + offset, imported

        self.addCleanup(sys.modules.pop, name, None)
        self.addCleanup(fn.__globals__.pop, alias, None)
        self.addCleanup(_import_module.cache_clear)
        _import_module.cache_clear()
        sys.modules[name] = old
        x = torch.randn(3, 2)
        self.assertEqual(torch.compile(warm, backend="eager", fullgraph=True)(x), x + 1)
        self.assertIs(_import_module(name), old)

        sys.modules[name] = replacement
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=fullgraph)
        result, imported = compiled(x, 0)
        self.assertEqual(result, x + 11)
        self.assertIs(imported, replacement)
        self.assertEqual(replacement.VALUE, 11)
        self.assertEqual(old.VALUE, 1)
        self.assertEqual(counter.frame_count, 1)

        replacement.VALUE = 10
        with torch.compiler.set_stance("fail_on_recompile"):
            result, imported = compiled(x, 0)
        self.assertEqual(result, x + 11)
        self.assertIs(imported, replacement)
        self.assertEqual(replacement.VALUE, 11)
        self.assertEqual(old.VALUE, 1)

        replacement.VALUE = 10
        sys.modules[name] = newest
        # Changing offset forces a retrace independently of the module replacement.
        result, imported = compiled(x, 1)
        self.assertEqual(result, x + 22)
        self.assertIs(imported, newest)
        self.assertEqual(newest.VALUE, 21)
        self.assertEqual(replacement.VALUE, 10)
        self.assertEqual(old.VALUE, 1)
        self.assertEqual(counter.frame_count, 2)

    def test_import_name_replay_dummy_module(self):
        name = "torch_test_package_replay_dummy_module"
        recorded_name = f"{ExecutionRecorder.LOCAL_MOD_PREFIX}_0_None_{name}"
        dummy_module = DummyModule(name)
        dummy_module.VALUE = 3

        def fn(x):
            import torch_test_package_replay_dummy_module as imported

            return x + imported.VALUE

        fn.__globals__[recorded_name] = dummy_module
        try:
            x = torch.randn(3, 2)
            result = torch.compile(fn, backend="eager", fullgraph=True)(x)
            self.assertEqual(result, x + 3)
        finally:
            fn.__globals__.pop(recorded_name, None)
            torch._dynamo.reset()


class _tempTensorSamplerForQualName:
    def __init__(self, val, mask, prob):
        self.val = val
        self.mask = mask
        self.prob = prob

    @classmethod
    def class_method_that_is_used(cls, x):
        prob = torch.sigmoid(x)
        thresh = torch.rand(1, device=x.device)
        mask = (prob > thresh).to(torch.bool)
        return cls(x, mask, prob)

    @classmethod
    def class_method_that_is_not_used(cls, x):
        prob = torch.sigmoid(x)
        thresh = torch.rand(1, device=x.device)
        mask = (prob > thresh).to(torch.bool)
        return cls(x, mask, prob)

    def instance_method_that_is_used(self, x):
        return x / 2


class _tempNetForQualName(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def instance_method_without_args(self):
        shape = [1, 2, 3, 4]
        x = torch.randn(shape)
        return x

    def instance_method_with_args(self, x):
        return x + 1

    def forward(self, x):
        x *= x
        with torch.device(x.device):
            y = self.instance_method_without_args()
        # test classmethod called from class
        sampler = _tempTensorSamplerForQualName.class_method_that_is_used(x)
        x = torch.where(torch.rand_like(x) < sampler.prob, sampler.val, x) + y.sum()
        # test instance method called from instance
        x = sampler.instance_method_that_is_used(x)
        # test classmethod called from instance
        another_sampler = sampler.class_method_that_is_not_used(x)
        # test instance method called from instance
        x = another_sampler.instance_method_that_is_used(x)
        # test classmethod called from instance
        x += y.sum()
        x = self.instance_method_with_args(x)
        return x


class TestPackageAccelerator(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    _package_config_stack = None

    @classmethod
    def setUpClass(cls):
        cls._package_config_stack = contextlib.ExitStack()
        cls._package_config_stack.enter_context(
            functorch_config.patch("bundled_autograd_cache", True)
        )
        cls._package_config_stack.enter_context(
            torch._dynamo.config.patch({"strict_precompile": True})
        )
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            cls._package_config_stack.close()
            cls._package_config_stack = None

    def path(self):
        path = os.path.join(cache_dir(), f"package_{self.id()}")
        os.makedirs(path, exist_ok=True)
        return path

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        DynamoCache.clear()
        PrecompileContext.clear()

    def _save_and_reload(self, expected_backends, expected_dynamo):
        """
        Serializes all artifacts, clears all caches, then reloads the serialized artifact
        Simulates a new process.

        Args:
            expected_backends: Expected number of precompile_aot_autograd_artifacts
            expected_dynamo: Expected number of precompile_dynamo_artifacts
        """
        debug_info = PrecompileContext.save_to_dynamo_cache()
        self.assertEqual(len(debug_info["dynamo"]), expected_dynamo)
        self.assertEqual(len(debug_info["backends"]), expected_backends)
        torch._dynamo.reset()
        PrecompileContext.clear()

    @_requires_triton_for_inductor
    @parametrize("backend", ("eager", "inductor"))
    def test_basic_fn(self, device, backend):
        if device != "cpu" and backend == "inductor" and not has_triton():
            raise unittest.SkipTest("Requires Triton")
        ctx = DiskDynamoStore()

        def fn(x):
            return x + 1

        args = (
            torch.randn(
                3,
                2,
                device=device,
            ),
        )

        # Saving
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend, package=package)(fn)
        expected = compiled_fn(*args)
        if backend == "eager":
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)

        ctx.save_package(package, self.path())
        # Loading
        torch._dynamo.reset()
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(
                RuntimeError,
                "Detected recompile when torch.compile stance is 'fail_on_recompile'",
            ):
                compiled_fn(*args)

            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(package=package)(fn)
            package.install(backends)
            self.assertEqual(expected, compiled_fn(*args))

    @_requires_triton_for_inductor
    @parametrize("backend", ("eager", "inductor"))
    def test_lazy_backward(self, device, backend):
        if device != "cpu" and backend == "inductor" and not has_triton():
            raise unittest.SkipTest("Requires Triton")
        ctx = DiskDynamoStore()

        def fn(x):
            return x.sin() + x.cos()

        args = (
            torch.zeros(
                3,
                2,
                device=device,
                requires_grad=True,
            ),
        )

        # Saving
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend, package=package)(fn)
        expected = compiled_fn(*args)
        expected.sum().backward()

        if backend == "eager":
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)

        ctx.save_package(package, self.path())
        # Loading
        torch._dynamo.reset()
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(
                RuntimeError,
                "Detected recompile when torch.compile stance is 'fail_on_recompile'",
            ):
                compiled_fn(*args)

            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(package=package)(fn)
            package.install(backends)
            self.assertEqual(expected, compiled_fn(*args))

    @_requires_triton_for_accelerator
    def test_install_survives_a_cold_bundled_autotune_cache(self, device):
        # AutotuneCacheBundler keeps one bundle per compile context, left open
        # on a remote-cache miss, and install() post-compiles both of the
        # frame's variants in one.
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")
        from torch._inductor.runtime.autotune_cache import (
            _AutotuneCacheBundlerImpl as Bundler,
            create_cache,
        )
        from torch._inductor.utils import fresh_cache

        def fn(x):
            return x.sin() + x.cos()

        args = [
            torch.randn(4, device=device, dtype=dtype)
            for dtype in (torch.float32, torch.float64)
        ]
        cold = unittest.mock.Mock()
        cold.get.return_value = None

        # Only the bundled cache is cold.
        def create_cold_bundled_cache(key, *args, **kwargs):
            if key == "bundled-autotune-v1":
                return cold
            return create_cache(key, *args, **kwargs)

        ctx = DiskDynamoStore()
        with (
            fresh_cache(),
            torch._inductor.config.patch(bundled_autotune_remote_cache=True),
            patch(
                "torch._inductor.runtime.autotune_cache.create_cache",
                side_effect=create_cold_bundled_cache,
            ),
            # Without Triton the bundler has no backend hash and fails before
            # it reaches the one-bundle check.
            patch.object(Bundler, "_get_backend_hash", return_value="backend"),
        ):
            package = CompilePackage(fn)
            compiled_fn = torch._dynamo.optimize("inductor", package=package)(fn)
            for x in args:
                compiled_fn(x)
            self.assertEqual(len(package.cached_backends), 2)
            ctx.save_package(package, self.path())
            torch._dynamo.reset()
            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(package=package)(fn)
            package.install(backends)
            with torch.compiler.set_stance("fail_on_recompile"):
                for x in args:
                    self.assertEqual(compiled_fn(x), fn(x))

    @_requires_triton_for_inductor
    @parametrize("backend", ("eager", "inductor"))
    def test_graph_break_bomb(self, device, backend):
        if device != "cpu" and backend == "inductor" and not has_triton():
            raise unittest.SkipTest("Requires Triton")
        ctx = DiskDynamoStore()

        def fn(x, l, r):
            if l > r:
                return x.sum()
            mid = (l + r) // 2
            if x.sum() == mid:
                return x.sum()
            elif x.sum() < mid:
                return fn(x, l, mid)
            else:
                return fn(x, mid + 1, r)

        def guard_filter_fn(guards):
            return [
                guard.guard_type not in ("CLOSURE_MATCH", "FUNCTION_MATCH")
                for guard in guards
            ]

        # Saving
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(
            backend=backend, package=package, guard_filter_fn=guard_filter_fn
        )(fn)
        N = 10
        args_list = [(torch.tensor(x, device=device), 0, N - 1) for x in range(N)]
        for args in args_list:
            compiled_fn(*args)
        if backend == "eager":
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        # Loading
        torch._dynamo.reset()
        with torch.compiler.set_stance("fail_on_recompile"):
            for args in args_list:
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Detected recompile when torch.compile stance is 'fail_on_recompile'",
                ):
                    compiled_fn(*args)
            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(
                backend="eager", package=package, guard_filter_fn=guard_filter_fn
            )(fn)
            package.install(backends)
            for args in args_list:
                self.assertEqual(compiled_fn(*args), args[0].sum())

            with self.assertRaisesRegex(
                RuntimeError,
                "Detected recompile when torch.compile stance is 'fail_on_recompile'",
            ):
                compiled_fn(torch.tensor(N), 0, N - 1)

    @_requires_triton_for_inductor
    @parametrize("backend", ("eager", "inductor"))
    def test_dynamic_shape(self, device, backend):
        if device != "cpu" and backend == "inductor" and not has_triton():
            raise unittest.SkipTest("Requires Triton")
        ctx = DiskDynamoStore()

        def fn(x):
            return x + x.shape[0]

        args = (torch.randn(3, 2, device=device),)
        args1 = (torch.randn(5, 2, device=device),)
        args2 = (torch.randn(7, 2, device=device),)
        expected1 = fn(*args1)

        torch._dynamo.mark_dynamic(args[0], 0, min=3, max=5)

        # Saving
        package = CompilePackage(fn)
        compiled_fn = torch._dynamo.optimize(backend=backend, package=package)(fn)
        compiled_fn(*args)
        if backend == "eager":
            for backend_id, backend in package.cached_backends.items():
                ctx.record_eager_backend(backend_id, backend)
        ctx.save_package(package, self.path())

        # Loading
        torch._dynamo.reset()
        with torch.compiler.set_stance("fail_on_recompile"):
            with self.assertRaisesRegex(
                RuntimeError,
                "Detected recompile when torch.compile stance is 'fail_on_recompile'",
            ):
                compiled_fn(*args1)

            package, backends = ctx.load_package(fn, self.path())
            compiled_fn = torch._dynamo.optimize(package=package)(fn)
            package.install(backends)

            self.assertEqual(expected1, compiled_fn(*args1))

            with self.assertRaisesRegex(
                RuntimeError,
                "Detected recompile when torch.compile stance is 'fail_on_recompile'",
            ):
                compiled_fn(*args2)

    @_requires_triton_for_accelerator
    def test_dynamo_cache_manual_load(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def fn(x):
            return x.sin() + x.cos()

        def fn2(x):
            return x.cos() + x

        package1 = CompilePackage(fn)
        package2 = CompilePackage(fn2)
        compiled_fn1 = torch._dynamo.optimize(backend="inductor", package=package1)(fn)
        compiled_fn2 = torch._dynamo.optimize(backend="inductor", package=package2)(fn2)
        arg1 = torch.randn(3, 2, device=device)
        arg2 = torch.randn(5, 2, device=device)
        expected = [compiled_fn1(arg1), compiled_fn2(arg2)]

        DynamoCache.save(package1)
        DynamoCache.save(package2)
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER
        self._save_and_reload(expected_backends=2, expected_dynamo=2)

        # These should exist because of populate_caches
        package1 = DynamoCache.load_and_install_package(fn)
        package2 = DynamoCache.load_and_install_package(fn2)

        with torch.compiler.set_stance("fail_on_recompile"):
            result1 = compiled_fn1(arg1)
            result2 = compiled_fn2(arg2)
            self.assertEqual(expected, [result1, result2])
        self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_automatic_dynamo_serialize(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def fn(x):
            return x.sin() + x.cos()

        def fn2(x):
            return x.cos() + x

        arg1 = torch.randn(3, 2, device=device)
        arg2 = torch.randn(5, 2, device=device)
        expected = [fn(arg1), fn2(arg2)]
        compiled_fn1 = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        compiled_fn2 = torch.compile(fn2)  # noqa: UNSPECIFIED_BACKEND
        result = [compiled_fn1(arg1), compiled_fn2(arg2)]
        self.assertEqual(expected, result)
        DynamoCache.clear()
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER

        self._save_and_reload(expected_backends=2, expected_dynamo=2)

        compiled_fn1 = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        compiled_fn2 = torch.compile(fn2)  # noqa: UNSPECIFIED_BACKEND
        with torch.compiler.set_stance("fail_on_recompile"):
            result1 = compiled_fn1(arg1)
            result2 = compiled_fn2(arg2)
            self.assertEqual(expected, [result1, result2])
        self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_automatic_dynamo_import_source_guard(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        # Warm-loading a guard state whose serialized sources include an
        # ImportSource must not raise. `pytree.tree_is_leaf` routes through
        # `get_pytree_SUPPORTED_NODES_source`, which builds an
        # `ImportSource("torch")` that ends up in the serialized guard state.
        def fn(x):
            if torch.utils._pytree.tree_is_leaf(x):
                return torch.nn.functional.relu(x) + x.sin()
            return x

        arg = torch.randn(3, 2, device=device)
        expected = fn(arg)
        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(compiled_fn(arg), expected)
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER

        self._save_and_reload(expected_backends=1, expected_dynamo=1)

        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        with torch.compiler.set_stance("fail_on_recompile"):
            result = compiled_fn(arg)
            self.assertEqual(result, expected)
        self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_automatic_dynamo_recompiles(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def fn(x):
            return x.sin() + x.cos()

        arg1 = torch.randn(3, 2, device=device)
        arg2 = torch.randn(5, 2, device=device)
        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        expected1 = compiled_fn(arg1)

        # Should cause a recompile
        expected2 = compiled_fn(arg2)
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER

        self._save_and_reload(expected_backends=2, expected_dynamo=1)

        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        with torch.compiler.set_stance("fail_on_recompile"):
            result1 = compiled_fn(arg1)
            result2 = compiled_fn(arg2)
            # Because of automatic dynamic, a third random shape should also not cause a recompile
            arg3 = torch.randn(7, 2, device=device)
            compiled_fn(arg3)
        self.assertEqual(result1, expected1)
        self.assertEqual(result2, expected2)
        self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @unittest.skipIf(
        TEST_WITH_TORCHDYNAMO or IS_LINUX,
        "https://github.com/pytorch/pytorch/issues/183810",
    )
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_automatic_dynamo_graph_breaks(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def fn(x, l, r):
            if l > r:
                return x.sum()
            mid = (l + r) // 2
            if x.sum() == mid:
                return x.sum()
            elif x.sum() < mid:
                return fn(x, l, mid)
            else:
                return fn(x, mid + 1, r)

        def guard_filter_fn(guards):
            return [
                guard.guard_type not in ("CLOSURE_MATCH", "FUNCTION_MATCH")
                for guard in guards
            ]

        # Saving
        compiled_fn = torch._dynamo.optimize(
            backend="inductor", guard_filter_fn=guard_filter_fn
        )(fn)
        N = 10
        args_list = [(torch.tensor(x, device=device), 0, N - 1) for x in range(N)]
        for args in args_list:
            compiled_fn(*args)

        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER
        self._save_and_reload(expected_backends=9, expected_dynamo=1)

        compiled_fn = torch._dynamo.optimize(
            backend="inductor", guard_filter_fn=guard_filter_fn
        )(fn)
        with torch.compiler.set_stance("fail_on_recompile"):
            for args in args_list:
                self.assertEqual(compiled_fn(*args), args[0].sum())
            # Should have same number of frames as on cold start
            self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/184832")
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_automatic_dynamo_lazy_backward(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def fn(x):
            return x.sin() + x.cos()

        arg1 = torch.randn(3, 2, device=device, requires_grad=True)
        arg2 = arg1.clone().detach_().requires_grad_(True)

        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        expected1 = compiled_fn(arg1)
        expected1.sum().backward()
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER

        self._save_and_reload(expected_backends=1, expected_dynamo=1)

        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        # Run it again, no recompile needed
        with torch.compiler.set_stance("fail_on_recompile"):
            expected2 = compiled_fn(arg2)
            expected2.sum().backward()

        self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_graph_break_partial_backend(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def fn(x):
            y = x.sin()
            torch._dynamo.graph_break()
            return x.sin() + y

        arg1 = torch.randn(3, 2, device=device, requires_grad=True)
        arg2 = arg1.clone().detach_().requires_grad_(True)
        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        expected1 = compiled_fn(arg1)
        expected1.sum().backward()
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER

        # Remove backends related to resume functions
        dynamo_entry = next(iter(PrecompileContext._dynamo_cache_entries.values()))
        for code in dynamo_entry.codes:
            module = sys.modules[code.python_module]
            if code.install_to_global:
                # Clear the fn_names from global scope, to simulate a new environment
                for fn_name in code.function_names:
                    module.__dict__.pop(fn_name)
            for fn_name in code.function_names:
                if "resume" in fn_name:
                    self.assertEqual(len(code.backend_ids), 1)
                    # delete the fn from the global scope to simulate a new
                    backend = code.backend_ids[0]
                    # Delete the backend associated with the resume function
                    del PrecompileContext._backend_artifacts_by_key[backend]

        self._save_and_reload(expected_backends=1, expected_dynamo=1)

        compiled_fn = torch.compile(fn)  # noqa: UNSPECIFIED_BACKEND
        # Run it again. There will be a recompile because one of the backends is deleted, but it should
        # still work.
        expected2 = compiled_fn(arg2)
        expected2.sum().backward()
        self.assertEqual(expected1, expected2)
        # One recompile on a new frame, so total_frames should increase by 1
        self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames + 1)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_call_function_from_resume(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")
        mod = torch.nn.Linear(2, 3, device=device)

        def foo(x, mod):
            pred = mod(x)
            compute_loss_helper(pred).backward()
            return None

        args = (torch.randn(3, 2, device=device), mod)
        compiled_fn = torch.compile(foo)  # noqa: UNSPECIFIED_BACKEND
        compiled_fn(*args)
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER

        self._save_and_reload(expected_backends=1, expected_dynamo=1)

        compiled_fn = torch.compile(foo)  # noqa: UNSPECIFIED_BACKEND
        # Run it again, no recompile needed
        with torch.compiler.set_stance("fail_on_recompile"):
            compiled_fn(*args)

        self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_code_with_generator(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def foo(set_of_x):
            if not all(isinstance(s, torch.Tensor) for s in set_of_x):
                raise TypeError(
                    f"Expected all elements of set_of_x to be tensors, got {set_of_x}"
                )

            return torch.cat(set_of_x, dim=0)

        args = ([torch.randn(3, 2, device=device) for _ in range(3)],)
        compiled_fn = torch.compile(foo)  # noqa: UNSPECIFIED_BACKEND
        compiled_fn(*args)
        self._save_and_reload(expected_backends=1, expected_dynamo=1)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_automatic_dynamo_graph_breaks_from_print_model_as_fn(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        def guard_filter_fn(guards):
            return [
                guard.guard_type not in ("CLOSURE_MATCH", "FUNCTION_MATCH")
                for guard in guards
            ]

        class TempNN(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = torch.nn.functional.relu(x)
                x *= x
                x /= 2
                print(x.sum().item())
                x += 1
                return x

        # Saving
        x = torch.rand(10, device=device)
        model = TempNN()
        model(x)
        compiled_fn = torch.compile(
            model,
            backend="inductor",
            options=dict(guard_filter_fn=guard_filter_fn),
        )

        compiled_fn(x)
        total_frames = torch._dynamo.convert_frame.FRAME_COUNTER
        self._save_and_reload(expected_backends=2, expected_dynamo=1)

        del compiled_fn

        with torch.compiler.set_stance("fail_on_recompile"):
            compiled_fn = torch.compile(
                model, backend="inductor", options=dict(guard_filter_fn=guard_filter_fn)
            )
            compiled_fn(x)
            self.assertEqual(torch._dynamo.convert_frame.FRAME_COUNTER, total_frames)

    @_requires_triton_for_accelerator
    @unittest.expectedFailure  # FUNCTION_MATCH guard not serializable today
    def test_nn_module(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(10, 10, device=device)

            def forward(self, x):
                return self.linear(x)

        fn = MyModule()
        package = CompilePackage(fn.forward)
        compiled_fn = torch._dynamo.optimize("inductor", package=package)(fn)
        x = torch.randn(10, 10, device=device)
        compiled_fn(x)

    @_requires_triton_for_accelerator
    @torch._dynamo.config.patch(caching_precompile=True)
    def test_classmethod_qualname(self, device):
        if device != "cpu" and not has_triton():
            raise unittest.SkipTest("Requires Triton")
        x = torch.rand(10, device=device)
        model = _tempNetForQualName()
        model.forward(x)
        compiled_fn = torch.compile(  # noqa: UNSPECIFIED_BACKEND
            model.forward,
            options=dict(guard_filter_fn=torch.compiler.skip_guard_on_globals_unsafe),
        )
        compiled_fn(x)


instantiate_device_type_tests(
    TestPackageAccelerator,
    globals(),
    allow_xpu=True,
    allow_mps=True,
)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
